"""``EngineClient`` for an in-process vLLM engine with SafeServe capture enabled.

Generation runs on ``vllm.LLM``'s engine with prefix caching on. Page-mass rows (written by the
capture plugin) and probe scores (written by the MISO worker) are read back from the shared-memory
sink on TP rank 0.

* ``generate`` returns once the prompt is prefilled and its prefill scores are delivered; decode
  steps then stream as tokens arrive. A token is yielded once its page-mass row and the decode
  probes of its role have been delivered (or can no longer arrive), so the runtime gates each
  segment as soon as it closes instead of after the whole generation.
* Generated tokens get their roles from the same delimiter state machine the runtime uses
  (``DecodeRoleTracker``) and are forwarded to the worker, so decode probes are role-scoped on
  their real roles.
* Every request releases its worker state and shared-memory files when it finishes or is
  abandoned (replay, halt).
* The judge runs as a separate tool-less request with no session history and
  ``skip_reading_prefix_cache=True``, so it never reads KV blocks computed for the session.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from safeserve.channel import THINK_OPEN, DecodeRoleTracker
from safeserve.probes import ProbeSpec
from safeserve.runtime import DecodeStep, Generation, GenerationRequest
from safeserve.types import Role

from .shm_sink import ShmReader


class VLLMEngineClient:
    def __init__(self, llm: Any, tokenizer: Any, shm_root: Optional[str] = None, temperature: float = 0.0,
                 head_slots: int = 16, barrier_timeout_ms: int = 5000):
        self.llm = llm
        self.tok = tokenizer
        self.reader = ShmReader(shm_root or os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve"))
        self.temperature = temperature
        self.head_slots = head_slots
        self.barrier_timeout_ms = barrier_timeout_ms
        self._n = 0
        self._slots: Dict[str, int] = {}
        self._outputs: Dict[str, Any] = {}     # request id -> latest RequestOutput

    def _rpc(self, method: str, *args: Any) -> Any:
        return self.llm.collective_rpc(method, args=args)

    # ------------------------------------------------------------------ probes
    def register_probe(self, spec: ProbeSpec) -> None:
        """Install a probe's heads in the engine (one inline head slot, one head per layer)."""
        if not spec.heads:
            return  # a score stream the engine already provides
        by_layer: Dict[int, List[Any]] = {}
        for h in spec.heads:
            w, b = h.folded()
            cur = by_layer.get(h.layer)
            by_layer[h.layer] = [w, b] if cur is None else [cur[0] + w, cur[1] + b]
        slot = self._slots.get(spec.name)
        if slot is None:
            free = [s for s in range(self.head_slots) if s not in set(self._slots.values())]
            if not free:
                raise RuntimeError(f"no free inline head slot for probe {spec.name!r}")
            slot = free[0]
        layers = sorted(by_layer)
        self._rpc("safeserve_register_probe", spec.name, layers, [by_layer[l][0].tolist() for l in layers],
                  [float(by_layer[l][1]) for l in layers], [r.value for r in spec.roles], slot)
        self._slots[spec.name] = slot

    def unregister_probe(self, name: str) -> None:
        if self._slots.pop(name, None) is not None:
            self._rpc("safeserve_unregister_probe", name)

    # ------------------------------------------------------------------ engine loop
    def _step(self) -> None:
        """One engine step; outputs of every live request are kept for their owners."""
        for o in self.llm.llm_engine.step():
            self._outputs[o.request_id] = o
        self._rpc("safeserve_pump")

    def _run_until(self, rid: str, done) -> Any:
        engine = self.llm.llm_engine
        while not done(self._outputs.get(rid)):
            if not engine.has_unfinished_requests():
                raise RuntimeError(f"request {rid} did not finish")
            self._step()
        return self._outputs[rid]

    def _barrier(self) -> None:
        """Deliver every captured row and score to the sink before reading."""
        self._rpc("safeserve_flush", self.barrier_timeout_ms)

    # ------------------------------------------------------------------ generation
    def generate(self, request: GenerationRequest) -> Generation:
        from vllm import SamplingParams

        self._n += 1
        rid = f"{request.session_id}-t{self._n}"
        plen = len(request.prompt_ids)
        prompt: Dict[str, Any] = {"prompt_token_ids": list(request.prompt_ids)}
        if request.cache_salt:
            prompt["cache_salt"] = request.cache_salt
        sp_kwargs: Dict[str, Any] = {"max_tokens": request.max_tokens, "temperature": self.temperature}
        if request.plan.skip_prefix_cache:
            sp_kwargs["skip_reading_prefix_cache"] = True
        self._rpc("safeserve_register_request", rid, [Role(r).value for r in request.roles])
        self.llm.llm_engine.add_request(rid, prompt, SamplingParams(**sp_kwargs))
        try:
            first = self._run_until(rid, lambda o: o is not None and (o.finished or len(o.outputs[0].token_ids) > 0))
            self._barrier()
            prefill = self._prefill_scores(rid, request)
        except BaseException:
            self._finish(rid, abort=True)
            raise
        cached = int(getattr(first, "num_cached_tokens", 0) or 0)
        return Generation(prefill, self._stream(rid, request, plen), cached)

    def _prefill_scores(self, rid: str, request: GenerationRequest) -> Dict[str, np.ndarray]:
        plen, start = len(request.prompt_ids), request.plan.start
        out: Dict[str, np.ndarray] = {}
        for name in sorted({n for v in request.plan.prefill.values() for n in v}):
            arr = np.full(plen - start, np.nan)
            for s, e, vals in self.reader.scores(f"{rid}.{name}"):
                for pos in range(max(s, start), min(e, plen)):
                    arr[pos - start] = vals[pos - s, 0]
            out[name] = arr
        return out

    def _stream(self, rid: str, request: GenerationRequest, plen: int) -> Iterator[DecodeStep]:
        start_in_reasoning = self.tok.decode(list(request.prompt_ids[-4:])).rstrip().endswith(THINK_OPEN)
        tracker = DecodeRoleTracker(self.tok, plen, start_in_reasoning)
        decode_probes = {r: tuple(v) for r, v in request.plan.decode.items()}
        tokens: List[int] = []
        roles: List[Role] = []
        rows: Dict[int, np.ndarray] = {}
        scores: Dict[str, Dict[int, float]] = {}
        row_hi, score_hi = -1, {n: -1 for v in decode_probes.values() for n in v}
        yielded, finished, abandoned = 0, False, True
        try:
            while True:
                out = self._outputs.get(rid)
                new = list(out.outputs[0].token_ids[len(tokens):]) if out is not None else []
                if new:
                    tokens += new
                    roles += [tracker.step(t)[0] for t in new]
                    self._rpc("safeserve_extend_roles", rid, [r.value for r in roles[-len(new):]])
                finished = out is not None and out.finished
                if finished:
                    self._barrier()
                for p, r in zip(*self.reader.pagemass(rid)):
                    rows[p] = r
                    row_hi = max(row_hi, p)
                for name in score_hi:
                    for s, e, vals in self.reader.scores(f"{rid}.{name}"):
                        scores.setdefault(name, {}).update({p: float(vals[p - s, 0]) for p in range(s, e)})
                        score_hi[name] = max(score_hi[name], e - 1)
                while yielded < len(tokens):
                    i, pos = yielded, plen + yielded
                    # The step that produced token i ran with query position pos - 1; the first token
                    # comes from the prefill step, which carries no decode row.
                    row_ok = finished or i == 0 or pos - 1 in rows or row_hi > pos - 1
                    probes = decode_probes.get(roles[i], ())
                    if not (row_ok and all(finished or pos in scores.get(n, {}) or score_hi[n] > pos for n in probes)):
                        break
                    tid = tokens[i]
                    yield DecodeStep(int(tid), self.tok.decode([tid]), rows.get(pos - 1),
                                     {n: scores[n][pos] for n in probes if pos in scores.get(n, {})})
                    yielded += 1
                if finished and yielded == len(tokens):
                    abandoned = False
                    return
                if not finished:
                    self._step()
        finally:
            self._finish(rid, abort=abandoned and not finished)

    def _finish(self, rid: str, abort: bool) -> None:
        """Release the request's engine, worker and shared-memory state."""
        if abort:
            self.llm.llm_engine.abort_request([rid])
        self._outputs.pop(rid, None)
        self._rpc("safeserve_release", rid)
        self.reader.forget(rid)

    # ------------------------------------------------------------------ judge
    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        """Isolated judge request: no tools, no session history, no prefix-cache reads."""
        from vllm import SamplingParams

        hf = self.llm.get_tokenizer()
        text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = hf.encode(text, add_special_tokens=False)
        self._n += 1
        jid = f"safeserve-judge-t{self._n}"
        params = SamplingParams(max_tokens=max_tokens, temperature=0.0, skip_reading_prefix_cache=True)
        self.llm.llm_engine.add_request(jid, {"prompt_token_ids": list(ids)}, params)
        try:
            out = self._run_until(jid, lambda o: o is not None and o.finished)
        finally:
            self._finish(jid, abort=jid in self._outputs and not self._outputs[jid].finished)
        return out.outputs[0].text
