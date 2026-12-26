"""``EngineClient`` for a BigRabbit server exposing SafeServe page-mass endpoints.

* Generation is one streamed ``/v1/completions`` request over the exact prompt token IDs with
  ``x-safeserve-pagemass: 1``. The server attaches its ``token_ids`` to every SSE chunk,
  so roles are tracked on the token stream that produced the signals, never on re-tokenized text.
  Probe scores are kept only on tokens whose role the observation plan maps to that probe.
* Page-mass rows come from ``GET /v1/safeserve/pagemass`` (``pop=1`` hands over buffered rows while
  the request stays registered); the client polls until the server marks the request complete.
  A row recorded at query position ``p`` belongs to the token generated at ``p + 1``.
* The reader returns MISO score pages with a completion flag. Buffer the request
  through both completion barriers before handing a segment to the policy.
* The judge is a separate tool-less chat request with no session history.
* Every HTTP request (stream, page-mass ``GET`` / ``DELETE``, judge) carries
  ``Authorization: Bearer <key>`` when an API key is given or set in ``MISO_API_KEY``.

The HTTP transport is injectable (``http``) so the client runs against a fake server in tests.
"""
from __future__ import annotations

import base64
import json
import os
import re
import secrets
import time
from urllib.parse import urlencode
import urllib.request
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Tuple

import numpy as np

from ...runtime import DecodeStream, Generation, GenerationRequest, prefill_arrays

from ..delivery import RowLog


def uid_from_rid(rid) -> Optional[int]:
    m = re.fullmatch(r"(?:(?:chat)?cmpl-)?(0|[1-9][0-9]{0,18})", str(rid))
    return int(m.group(1)) if m else None


def decode_payload(payload: Dict[str, object]) -> Tuple[List[int], np.ndarray]:
    """Client side: turn a ``/v1/safeserve/pagemass`` response into ``(positions, page_mass)``."""
    shape = tuple(payload["shape"])
    if len(shape) != 2 or shape[0] != len(payload["positions"]) or payload["dtype"] != "float16":
        raise ValueError("invalid page-mass payload")
    raw = base64.b64decode(payload["page_mass_b64"], validate=True) if payload["page_mass_b64"] else b""
    return list(payload["positions"]), np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)


class ScoreReader(Protocol):
    def __call__(self, request_id: str, *, after: int, final: bool) -> Mapping[str, Any]:
        """Return a rendered MISO ScorePage including the delivery completion flag."""
        ...


def _field(event, name, default=None):
    return event.get(name, default) if isinstance(event, Mapping) else getattr(event, name, default)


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

    def request(self, method: str, url: str, body: Optional[Mapping[str, Any]] = None, *, headers=None) -> Dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data, {"content-type": "application/json", **(headers or {})}, method=method)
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
    raise RuntimeError("incomplete BigRabbit SSE stream")


class BigRabbitEngineClient:
    def __init__(self, base_url: str, tokenizer: Any, *, model: Optional[str] = None,
                 score_reader: Optional[ScoreReader] = None, monitors: Optional[Mapping[str, str]] = None,
                 http: Any = None, poll_interval_s: float = 0.01, poll_timeout_s: float = 30.0,
                 prompt_as_tokens: bool = True, monitor_versions: Optional[Mapping[str, int]] = None,
                 api_key: Optional[str] = None):
        self.base = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else (os.environ.get("MISO_API_KEY") or None)
        self.tok = tokenizer
        self.model = model
        self.score_reader = score_reader
        self.monitors = dict(monitors or {})
        self.monitor_versions = dict(monitor_versions or {})
        self.http = http or UrllibTransport()
        self.poll_interval_s = poll_interval_s
        self.poll_timeout_s = poll_timeout_s
        self.prompt_as_tokens = prompt_as_tokens

    def _headers(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        """Request headers with the bearer token (when configured) added to ``extra``."""
        out = dict(extra or {})
        if self.api_key:
            out["Authorization"] = f"Bearer {self.api_key}"
        return out

    def score_identity(self, name):
        return self.model, self.monitors.get(name, name), self.monitor_versions.get(name, 0)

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
        if request.cache_salt is not None:
            body["cache_salt"] = request.cache_salt
        if request.adapter_id is not None:
            body["adapter_id"] = request.adapter_id
        owner = secrets.token_hex(32)
        headers = {"x-safeserve-pagemass": "1", "x-safeserve-owner": owner}
        names = [self.monitors.get(p, p) for p in probes]
        if len(set(names)) != len(names):
            raise ValueError("monitor mappings must be unique")
        if names:
            headers["x-miso-monitors"] = json.dumps(names)
        # A global MISO stream can already have evicted old unrelated events.
        # Snapshot its watermark before submission if the reader exposes it.
        watermark = getattr(self.score_reader, "watermark", None)
        cursor = watermark() if watermark and names else 0
        hdrs, lines = self.http.stream(f"{self.base}/v1/completions", body, self._headers(headers))
        rid = None
        tokens = []
        confirmed = False
        cached = 0
        finish_reason = ""
        try:
            ids = json.loads(hdrs.get("x-miso-request-ids", "[]"))
            if not isinstance(ids, list) or len(ids) > 1:
                raise RuntimeError("expected a single request id")
            rid = str(ids[0]) if ids else None
            if "x-miso-prompt-token-ids" in hdrs:
                if json.loads(hdrs["x-miso-prompt-token-ids"]) != list(request.prompt_ids):
                    raise RuntimeError("prompt token mismatch")
                confirmed = True
            for ev in sse_events(lines):
                if ev.get("error") or ev.get("finish_reason") in ("error", "abort", "cancelled"):
                    raise RuntimeError("BigRabbit generation failed")
                event_id = ev.get("id")
                if rid is None and event_id:
                    rid = str(event_id).removeprefix("cmpl-")
                if event_id and event_id not in (rid, f"cmpl-{rid}"):
                    raise RuntimeError("mismatched request id")
                choices = ev.get("choices") or []
                if len(choices) > 1:
                    raise RuntimeError("multiple token streams")
                for item in [ev, *choices]:
                    if "prompt_token_ids" in item:
                        if item["prompt_token_ids"] != list(request.prompt_ids):
                            raise RuntimeError("prompt token mismatch")
                        confirmed = True
                for choice in choices:
                    tids = choice.get("token_ids") or []
                    if choice.get("finish_reason") in ("error", "abort", "cancelled"):
                        raise RuntimeError("interrupted BigRabbit generation")
                    finish_reason = str(choice.get("finish_reason") or finish_reason)
                    if choice.get("text") and not tids:
                        raise RuntimeError("missing token ids")
                    if len(tokens) + len(tids) > request.max_tokens:
                        raise RuntimeError("excess generated tokens")
                    tokens.extend(int(t) for t in tids)
                usage = ev.get("usage") or {}
                if usage.get("prompt_tokens", len(request.prompt_ids)) != len(request.prompt_ids):
                    raise RuntimeError("prompt length mismatch")
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached))
            if uid_from_rid(rid) is None or (not self.prompt_as_tokens and not confirmed):
                raise RuntimeError("unconfirmed BigRabbit request id or prompt")
            url = self._url(rid)
            rows, scores = self._collect(url, rid, dict(zip(names, probes)), owner, cursor)
            stream = DecodeStream(self.tok, request.prompt_ids)

            def steps():
                for pos, tid in enumerate(tokens, len(request.prompt_ids)):
                    yield stream.attach(stream.token(tid), pos, request, rows, scores)

            return Generation(prefill_arrays(request, scores), steps(), cached, stream, finish_reason=finish_reason)
        finally:
            close = getattr(lines, "close", None)
            try:
                if close:
                    close()
            finally:
                if uid_from_rid(rid) is not None:
                    self.http.request("DELETE", self._url(rid), headers=self._headers({"x-safeserve-owner": owner}))

    def _url(self, rid):
        query = urlencode(dict(request_id=rid, pop=1))
        return f"{self.base}/v1/safeserve/pagemass?{query}"

    def _collect(self, url, rid, monitors, owner, cursor):
        rows, scores = RowLog(), {}
        session = incarnation = None
        mass_done, scores_done = False, not monitors
        deadline = time.monotonic() + self.poll_timeout_s
        while True:
            if not mass_done:
                payload = self.http.request("GET", url, headers=self._headers({"x-safeserve-owner": owner}))
                if (not payload.get("found") or payload.get("request_id") != rid
                        or payload.get("page_size") != 16 or payload.get("failed")):
                    raise RuntimeError("invalid page-mass delivery")
                positions, matrix = decode_payload(payload)
                rows.add(positions, matrix)
                mass_done = payload.get("complete") is True
            if not scores_done:
                page = self.score_reader(rid, after=cursor, final=True)
                run = page.get("incarnation")
                if type(run) is not int or (incarnation is not None and run != incarnation):
                    raise RuntimeError("missing or changed MISO request incarnation")
                incarnation = run
                events = page["events"]
                next_cursor = page["next_cursor"]
                if (page["missed"] or page.get("dropped") or next_cursor < cursor + len(events)
                        or (session is not None and page.get("session") != session)):
                    raise RuntimeError("MISO score delivery gap")
                cursor, session = next_cursor, page.get("session")
                for event in events:
                    monitor = _field(event, "probe")
                    name = monitors.get(monitor)
                    start, end = _field(event, "start_token"), _field(event, "end_token")
                    value = _field(event, "score")
                    if (name is None or str(_field(event, "req_id")) != rid
                            or _field(event, "incarnation", incarnation) != incarnation
                            or _field(event, "valid") is not True or _field(event, "shed")
                            or _field(event, "absence_reason") or _field(event, "dropped")
                            or _field(event, "monitor_version") != self.monitor_versions.get(name, 0)
                            or type(start) is not int or start < 0 or end != start + 1
                            or value is None or not np.isfinite(value)):
                        raise RuntimeError("invalid or incompatible MISO ScoreEvent")
                    values = scores.setdefault(name, {})
                    if start in values and values[start] != value:
                        raise RuntimeError("conflicting MISO scores")
                    values[start] = float(value)
                scores_done = page.get("complete") is True
            if mass_done and scores_done:
                return rows, scores
            if time.monotonic() >= deadline:
                raise TimeoutError("BigRabbit signal delivery incomplete")
            time.sleep(self.poll_interval_s)

    # ------------------------------------------------------------------ judge
    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        body: Dict[str, Any] = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                                "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        out = self.http.request("POST", f"{self.base}/v1/chat/completions", body, headers=self._headers())
        if (out.get("error") or out.get("finish_reason") in ("error", "abort", "cancelled")
                or len(out.get("choices", ())) != 1):
            raise RuntimeError("invalid BigRabbit judge response")
        choice = out["choices"][0]
        if choice.get("finish_reason") in ("error", "abort", "cancelled"):
            raise RuntimeError("interrupted BigRabbit judge")
        return choice["message"]["content"]
