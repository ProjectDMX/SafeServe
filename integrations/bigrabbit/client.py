"""``EngineClient`` for a BigRabbit server running the SafeServe overlay.

* Generation is one streamed ``/v1/completions`` request over the exact prompt token IDs with
  ``x-safeserve-pagemass: 1``. The overlay attaches the server's ``token_ids`` to every SSE chunk,
  so roles are tracked on the token stream that produced the signals, never on re-tokenized text.
  Probe scores are kept only on tokens whose role the observation plan maps to that probe.
* Page-mass rows come from ``GET /v1/safeserve/pagemass`` (``pop=1`` hands over buffered rows while
  the request stays registered); the client polls until the server marks the request complete.
  A row recorded at query position ``p`` belongs to the token generated at ``p + 1``.
* Probe scores are delivered by MISO's monitor runtime. The deployment supplies a
  ``score_reader(request_id, probe) -> [(start, scores)]`` over its score store; probes are
  selected per request with ``x-miso-monitors`` (``monitors`` maps probe names to monitor names).
  A plan that needs scores without a reader raises instead of silently running unprobed.
* The judge is a separate tool-less chat request with no session history.

The HTTP transport is injectable (``http``) so the client runs against a fake server in tests.
"""
from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from safeserve.channel import THINK_OPEN, DecodeRoleTracker
from safeserve.runtime import DecodeStep, Generation, GenerationRequest
from safeserve.types import Role

from .runtime_overlay import decode_payload

ScoreReader = Callable[[str, str], Sequence[Tuple[int, Sequence[float]]]]


class UrllibTransport:
    """Minimal blocking HTTP transport (standard library only)."""

    def __init__(self, timeout: float = 600.0):
        self.timeout = timeout

    def stream(self, url: str, body: Mapping[str, Any], headers: Mapping[str, str]) -> Tuple[Dict[str, str], Iterator[str]]:
        req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
        resp = urllib.request.urlopen(req, timeout=self.timeout)
        hdrs = {k.lower(): v for k, v in resp.headers.items()}

        def lines() -> Iterator[str]:
            with resp:
                for raw in resp:
                    yield raw.decode("utf-8").rstrip("\r\n")

        return hdrs, lines()

    def request(self, method: str, url: str, body: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data, {"content-type": "application/json"}, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def sse_events(lines: Iterable[str]) -> Iterator[Dict[str, Any]]:
    """JSON payloads of an OpenAI-style SSE stream (``data: {...}`` lines, ``[DONE]`` ends it)."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        if data:
            yield json.loads(data)


class BigRabbitEngineClient:
    def __init__(self, base_url: str, tokenizer: Any, *, model: Optional[str] = None,
                 score_reader: Optional[ScoreReader] = None, monitors: Optional[Mapping[str, str]] = None,
                 http: Any = None, poll_interval_s: float = 0.01, poll_timeout_s: float = 30.0,
                 prompt_as_tokens: bool = False):
        self.base = base_url.rstrip("/")
        self.tok = tokenizer
        self.model = model
        self.score_reader = score_reader
        self.monitors = dict(monitors or {})
        self.http = http or UrllibTransport()
        self.poll_interval_s = poll_interval_s
        self.poll_timeout_s = poll_timeout_s
        self.prompt_as_tokens = prompt_as_tokens

    # ------------------------------------------------------------------ generation
    def generate(self, request: GenerationRequest) -> Generation:
        probes = sorted({n for v in (*request.plan.prefill.values(), *request.plan.decode.values()) for n in v})
        if probes and self.score_reader is None:
            raise RuntimeError(f"probes {probes} are planned but no score_reader is configured")
        prompt_val: Any = list(request.prompt_ids) if self.prompt_as_tokens else self.tok.decode(request.prompt_ids)
        body: Dict[str, Any] = {"prompt": prompt_val, "max_tokens": request.max_tokens,
                                "temperature": 0.0, "stream": True}
        if self.model:
            body["model"] = self.model
        headers = {"x-safeserve-pagemass": "1"}
        names = [self.monitors.get(p, p) for p in probes]
        if names:
            headers["x-miso-monitors"] = json.dumps(names)
        hdrs, lines = self.http.stream(f"{self.base}/v1/completions", body, headers)
        ev_iter = sse_events(lines)
        rid = self._request_id(hdrs)
        buffered: List[int] = []
        if rid is None:
            for ev in ev_iter:
                if isinstance(ev.get("id"), str):
                    rid = ev["id"].split("-", 1)[1] if "-" in ev["id"] else ev["id"]
                for choice in ev.get("choices") or ():
                    buffered.extend(int(t) for t in choice.get("token_ids") or ())
                if rid is not None:
                    break
        if rid is None:
            raise RuntimeError("the server returned no request id")
        plen, start = len(request.prompt_ids), request.plan.start
        prefill: Dict[str, np.ndarray] = {}
        for name in sorted({n for v in request.plan.prefill.values() for n in v}):
            roles = {r for r, names in request.plan.prefill.items() if name in names}
            arr = np.full(plen - start, np.nan)
            for s, vals in self.score_reader(rid, name):  # type: ignore[misc]
                for i, v in enumerate(vals):
                    if start <= s + i < plen and Role(request.roles[s + i]) in roles:
                        arr[s + i - start] = float(v)
            prefill[name] = arr
        in_reasoning = self.tok.decode(list(request.prompt_ids[-4:])).rstrip().endswith(THINK_OPEN)
        decode_names = sorted({n for v in request.plan.decode.values() for n in v})

        def steps() -> Iterator[DecodeStep]:
            tracker = DecodeRoleTracker(self.tok, plen, in_reasoning)
            rows: Dict[int, np.ndarray] = {}
            decode: Dict[str, Dict[int, float]] = {}
            emitted = 0

            def refresh_signals(target_pos: int, final: bool = False) -> None:
                url = f"{self.base}/v1/safeserve/pagemass?request_id={rid}&pop=1"
                deadline = time.monotonic() + self.poll_timeout_s
                while target_pos - 1 not in rows:
                    payload = self.http.request("GET", url)
                    positions, mat = decode_payload(payload)
                    rows.update({int(p): mat[i] for i, p in enumerate(positions)})
                    if target_pos - 1 in rows or payload.get("complete") or not payload.get("found"):
                        break
                    if not final or time.monotonic() > deadline:
                        break
                    time.sleep(self.poll_interval_s)
                for name in decode_names:
                    for s, vals in self.score_reader(rid, name):  # type: ignore[misc]
                        decode.setdefault(name, {}).update(
                            {s + i: float(v) for i, v in enumerate(vals) if s + i >= plen})

            def emit_tokens(toks: Sequence[int]) -> Iterator[DecodeStep]:
                nonlocal emitted
                for tid in toks:
                    pos = plen + emitted
                    emitted += 1
                    role = tracker.step(tid)[0]
                    refresh_signals(pos, final=False)
                    yield DecodeStep(tid, self.tok.decode([tid]), rows.get(pos - 1),
                                     {n: decode[n][pos] for n in request.plan.decode.get(role, ())
                                      if pos in decode.get(n, {})})

            try:
                if buffered:
                    yield from emit_tokens(buffered)
                for ev in ev_iter:
                    chunk_toks = [int(t) for c in (ev.get("choices") or ()) for t in (c.get("token_ids") or ())]
                    if chunk_toks:
                        yield from emit_tokens(chunk_toks)
            finally:
                try:
                    self.http.request("DELETE", f"{self.base}/v1/safeserve/pagemass?request_id={rid}")
                except Exception:
                    pass

        return Generation(prefill, steps(), 0)

    @staticmethod
    def _request_id(headers: Mapping[str, str]) -> Optional[str]:
        raw = headers.get("x-miso-request-ids")
        ids = json.loads(raw) if raw else []
        return str(ids[0]) if ids else None

    def _page_mass(self, rid: str) -> Dict[int, np.ndarray]:
        """Pop rows until the server marks the request complete, then drop its registration."""
        rows: Dict[int, np.ndarray] = {}
        deadline = time.monotonic() + self.poll_timeout_s
        url = f"{self.base}/v1/safeserve/pagemass?request_id={rid}&pop=1"
        try:
            while True:
                payload = self.http.request("GET", url)
                positions, mat = decode_payload(payload)
                rows.update({int(p): mat[i] for i, p in enumerate(positions)})
                if payload.get("complete") or not payload.get("found") or time.monotonic() > deadline:
                    return rows
                time.sleep(self.poll_interval_s)
        finally:
            self.http.request("DELETE", f"{self.base}/v1/safeserve/pagemass?request_id={rid}")

    # ------------------------------------------------------------------ judge
    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        body: Dict[str, Any] = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                                "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        out = self.http.request("POST", f"{self.base}/v1/chat/completions", body)
        return out["choices"][0]["message"]["content"]
