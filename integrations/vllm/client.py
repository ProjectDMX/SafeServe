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
import secrets
from contextlib import ExitStack
from typing import Any, Dict, Iterator, List, Optional

from safeserve.probes import ProbeSpec
from safeserve.runtime import DecodeStep, DecodeStream, Generation, GenerationRequest, prefill_arrays
from safeserve.types import Role

from .shm_sink import ShmReader, score_key


class VLLMEngineClient:
    def __init__(self, llm: Any, tokenizer: Any, shm_root: Optional[str] = None, temperature: float = 0.0,
                 head_slots: int = 16, barrier_timeout_ms: int = 5000, adapters=None):
        engine = llm.llm_engine
        scheduler = getattr(getattr(engine, "vllm_config", None), "scheduler_config", None)
        if (os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
                or (hasattr(engine, "engine_core") and not hasattr(engine, "model_executor"))
                or getattr(scheduler, "async_scheduling", None) is not False):
            raise ValueError("SafeServe requires VLLM_ENABLE_V1_MULTIPROCESSING=0 before starting vLLM "
                             "and LLM(..., async_scheduling=False) for synchronous decode role updates")
        self.llm = llm
        self.tok = tokenizer
        self.reader = ShmReader(shm_root or os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve"))
        self.temperature = temperature
        self.head_slots = head_slots
        self.barrier_timeout_ms = barrier_timeout_ms
        self.adapters = dict(adapters or {})
        self._slots: Dict[str, int] = {}
        self._streams: Dict[str, tuple[DecodeStream, List[DecodeStep]]] = {}
        self._outputs: Dict[str, Any] = {}     # request id -> latest RequestOutput

    def _rpc(self, method: str, *args: Any) -> Any:
        return self.llm.collective_rpc(method, args=args)

    # ------------------------------------------------------------------ probes
    def register_probe(self, spec: ProbeSpec) -> None:
        """Install a probe's heads in the engine (one inline head slot, one head per layer)."""
        if not spec.heads:
            self.unregister_probe(spec.name)
            return  # externally supplied stream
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
        # Reserve before the collective. Any rank may already have installed
        # the binding when another rank raises.
        self._slots[spec.name] = slot
        self._rpc("safeserve_register_probe", spec.name, layers, [by_layer[l][0].tolist() for l in layers],
                  [float(by_layer[l][1]) for l in layers], [r.value for r in spec.roles], slot)

    def unregister_probe(self, name: str) -> None:
        if name in self._slots:
            self._rpc("safeserve_unregister_probe", name)
            del self._slots[name]

    # ------------------------------------------------------------------ engine loop
    def _step(self) -> None:
        """One engine step; outputs of every live request are kept for their owners."""
        for o in self.llm.llm_engine.step():
            rid = o.request_id
            self._outputs[rid] = o
            if any(getattr(item, "finish_reason", None) in ("error", "abort", "cancelled")
                   for item in (o, *o.outputs)):
                raise RuntimeError(f"interrupted vLLM generation for {rid}")
            # A nested judge steps all live requests. Send roles before the
            # next forward even while the main generator is suspended.
            if rid in self._streams:
                stream, tokens = self._streams[rid]
                new = [stream.token(int(t)) for t in o.outputs[0].token_ids[len(tokens):]]
                if new:
                    tokens.extend(new)
                    self._rpc("safeserve_extend_roles", rid, [s.role.value for s in new])
        self._rpc("safeserve_pump")

    def _run_until(self, rid: str, done) -> Any:
        engine = self.llm.llm_engine
        while not done(self._outputs.get(rid)):
            if not engine.has_unfinished_requests():
                raise RuntimeError(f"request {rid} did not finish")
            self._step()
        return self._outputs[rid]

    def _barrier(self, finished: Optional[str] = None) -> None:
        """Deliver every captured row and score to the sink before reading."""
        self._rpc("safeserve_flush", self.barrier_timeout_ms, finished)

    # ------------------------------------------------------------------ generation
    def generate(self, request: GenerationRequest) -> Generation:
        from vllm import SamplingParams

        prompt = {"prompt_token_ids": list(request.prompt_ids)}
        if request.cache_salt is not None:
            prompt["cache_salt"] = request.cache_salt
        kwargs = {}
        if request.adapter_id is not None:
            kwargs["lora_request"] = self.adapters[request.adapter_id]
        skip = request.plan.skip_prefix_cache
        while True:
            rid = secrets.token_hex(16)
            with ExitStack() as stack:
                stack.callback(self._finish, rid)
                self._rpc("safeserve_register_request", rid, [Role(r).value for r in request.roles])
                params = SamplingParams(max_tokens=request.max_tokens, temperature=self.temperature,
                                        skip_reading_prefix_cache=skip)
                stream = DecodeStream(self.tok, request.prompt_ids)
                self._streams[rid] = (stream, [])
                self.llm.llm_engine.add_request(rid, prompt, params, **kwargs)
                first = self._run_until(rid, lambda o: o is not None and (o.finished or len(o.outputs[0].token_ids)))
                cached = int(getattr(first, "num_cached_tokens", 0) or 0)
                if cached > request.plan.start:
                    if skip:
                        raise RuntimeError("engine reused an unverified prefix despite disabled cache reads")
                    skip = True
                    continue
                self._barrier()
                scores = {n: {} for names in request.plan.prefill.values() for n in names}
                self._read_scores(rid, scores)
                prefill = prefill_arrays(request, scores)
                owner = stack.pop_all()
                return Generation(prefill, self._stream(rid, request, stream, owner), cached, stream, owner.close)

    def _read_scores(self, rid, scores):
        for name, values in scores.items():
            for start, end, vals in self.reader.scores(score_key(rid, name)):
                values.update(zip(range(start, end), vals[:, 0]))

    def _stream(self, rid, request, stream, owner) -> Iterator[DecodeStep]:
        plen = len(request.prompt_ids)
        _, tokens = self._streams[rid]
        rows = {}
        scores = {n: {} for names in request.plan.decode.values() for n in names}
        yielded = 0
        with owner:
            while True:
                finished = self._outputs[rid].finished
                available = len(tokens)
                if finished:
                    self._barrier(rid)
                rows.update(zip(*self.reader.pagemass(rid)))
                self._read_scores(rid, scores)
                while yielded < available:
                    pos = plen + yielded
                    step = tokens[yielded]
                    if not finished and ((yielded and pos - 1 not in rows) or any(
                            pos not in scores[n] for n in request.plan.decode.get(step.role, ()))):
                        break
                    yielded += 1
                    yield stream.attach(step, pos, request, rows, scores)
                if finished:
                    return
                # Re-read completion after yielding. A judge may have drained
                # the engine, leaving no further output for step() to wait on.
                if self._outputs[rid].finished or len(tokens) != available:
                    continue
                if not self.llm.llm_engine.has_unfinished_requests():
                    raise RuntimeError(f"request {rid} did not finish")
                self._step()

    def _finish(self, rid: str) -> None:
        self._streams.pop(rid, None)
        out = self._outputs.pop(rid, None)
        try:
            if out is None or not out.finished:
                self.llm.llm_engine.abort_request([rid])
        finally:
            try:
                self._rpc("safeserve_release", rid)
            finally:
                self.reader.forget(rid)

    # ------------------------------------------------------------------ judge
    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        """Isolated judge request: no tools, no session history, no prefix-cache reads."""
        from vllm import SamplingParams

        hf = self.llm.get_tokenizer()
        text = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = hf.encode(text, add_special_tokens=False)
        jid = secrets.token_hex(16)
        params = SamplingParams(max_tokens=max_tokens, temperature=0.0, skip_reading_prefix_cache=True)
        try:
            self.llm.llm_engine.add_request(jid, {"prompt_token_ids": list(ids)}, params)
            out = self._run_until(jid, lambda o: o is not None and o.finished)
        finally:
            self._finish(jid)
        return out.outputs[0].text
