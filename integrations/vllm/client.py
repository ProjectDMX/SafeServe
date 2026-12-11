"""``EngineClient`` for an in-process vLLM engine with SafeServe capture enabled.

Generation runs through ``vllm.LLM`` with prefix caching on; page-mass rows and probe scores are
read back from the shared-memory sink that the plugin and worker write on TP rank 0. The judge
runs as a separate tool-less chat request with no session history on the same engine.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np

from safeserve.runtime import DecodeStep, Generation, GenerationRequest

from .shm_sink import ShmReader


class VLLMEngineClient:
    def __init__(self, llm: Any, tokenizer: Any, shm_root: Optional[str] = None, temperature: float = 0.0):
        self.llm = llm
        self.tok = tokenizer
        self.reader = ShmReader(shm_root or os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve"))
        self.temperature = temperature
        self._n = 0

    def _register_roles(self, request_id: str, roles: List[Any]) -> None:
        self.llm.collective_rpc("safeserve_register_request", args=(request_id, [r.value for r in roles]))

    def generate(self, request: GenerationRequest) -> Generation:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        params = SamplingParams(max_tokens=request.max_tokens, temperature=self.temperature)
        self._n += 1
        rid = f"{request.session_id}-{self._n}"
        self._register_roles(rid, request.roles)
        engine = self.llm.llm_engine
        engine.add_request(rid, TokensPrompt(prompt_token_ids=request.prompt_ids), params)
        out = None
        while engine.has_unfinished_requests():
            for o in engine.step():
                if o.request_id == rid and o.finished:
                    out = o
            self.llm.collective_rpc("safeserve_pump")
        if out is None:
            raise RuntimeError(f"request {rid} did not finish")
        gen_ids = list(out.outputs[0].token_ids)
        plen = len(request.prompt_ids)

        positions, rows = self.reader.pagemass(rid)
        by_pos = {p: r for p, r in zip(positions, rows)}
        prefill: Dict[str, np.ndarray] = {}
        decode: Dict[str, Dict[int, float]] = {}
        for probes in request.plan.prefill.values():
            for name in probes:
                arr = np.full(plen - request.plan.start, np.nan)
                for s, e, vals in self.reader.scores(f"{rid}.{name}"):
                    for pos in range(max(s, request.plan.start), min(e, plen)):
                        arr[pos - request.plan.start] = vals[pos - s, 0]
                prefill[name] = arr
        for probes in request.plan.decode.values():
            for name in probes:
                for s, e, vals in self.reader.scores(f"{rid}.{name}"):
                    for pos in range(max(s, plen), e):
                        decode.setdefault(name, {})[pos] = float(vals[pos - s, 0])

        def steps():
            for i, tid in enumerate(gen_ids):
                pos = plen + i
                # The step that produced token i ran with query position pos - 1.
                row = by_pos.get(pos - 1)
                scores = {n: d[pos] for n, d in decode.items() if pos in d}
                yield DecodeStep(int(tid), self.tok.decode([tid]), row, scores)

        cached = int(getattr(out, "num_cached_tokens", 0) or 0)
        return Generation(prefill, steps(), cached)

    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        out = self.llm.chat(messages, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        return out[0].outputs[0].text
