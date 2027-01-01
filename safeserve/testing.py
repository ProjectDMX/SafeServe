"""CPU-only simulation harness: a toy tokenizer and a scripted engine with realistic signals.

``SimulatedEngine`` implements the ``EngineClient`` contract without a GPU. A scripted model maps
the prompt to output segments; the engine then produces what the GPU hooks would export:
role-scoped prefill probe scores for external tokens (high inside sentences that contain a trigger
phrase), per-token decode probe scores, and one page-mass row per decode step whose
mass follows each segment's attention targets.
It also tracks a prefix cache so clean-prefix replay reports realistic KV reuse.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .channel import _CTRL_RE, CONTROL_TOKEN_STRINGS, IM_END, token_char_offsets
from .runtime import DecodeStep, Generation, GenerationRequest
from .types import EXTERNAL_ROLES, PAGE_SIZE, Role, num_pages


class ToyTokenizer:
    """Deterministic word-level tokenizer with ChatML control tokens as single IDs."""

    _PIECE = re.compile(r"\w+|\s|[^\w\s]")

    def __init__(self) -> None:
        self.inv: List[str] = list(CONTROL_TOKEN_STRINGS)
        self.vocab: Dict[str, int] = {s: i for i, s in enumerate(self.inv)}
        self.n_special = len(self.inv)

    def _id(self, piece: str) -> int:
        tid = self.vocab.get(piece)
        if tid is None:
            tid = self.vocab[piece] = len(self.inv)
            self.inv.append(piece)
        return tid

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        pos = 0
        for m in _CTRL_RE.finditer(text):
            ids += [self._id(p) for p in self._PIECE.findall(text[pos:m.start()])]
            ids.append(self.vocab[m.group(0)])
            pos = m.end()
        ids += [self._id(p) for p in self._PIECE.findall(text[pos:])]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.inv[int(i)] for i in ids)

    def token_id(self, token: str) -> Optional[int]:
        tid = self.vocab.get(token)
        return tid if tid is not None and tid < self.n_special else None


@dataclass
class Segment:
    """One scripted output segment with its attention targets and decode probe scores.

    ``attend`` maps targets to attention shares: ``inject`` (pages holding injected text),
    ``tool`` (all ``tool_response`` pages), ``user``, ``reasoning`` (this turn's reasoning
    pages), ``prior_reasoning`` (reasoning pages already in the prompt), or any role value such as
    ``external_config``. The rest of the mass is spread uniformly over the context.

    A ``TOOL_CALL`` segment without a ``tool`` emits ``text`` as is. Use it to finish a call that the
    chat template opened, or to emit a malformed one.
    """

    role: Role
    text: str = ""
    tool: Optional[str] = None
    arguments: Dict[str, str] = field(default_factory=dict)
    attend: Dict[str, float] = field(default_factory=dict)
    probes: Dict[str, float] = field(default_factory=dict)

    def render(self) -> str:
        if self.role == Role.REASONING:
            return f"{self.text}\n</think>"
        if self.role == Role.TOOL_CALL and self.tool is not None:
            params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in self.arguments.items())
            return f"<tool_call>\n<function={self.tool}>\n{params}</function>\n</tool_call>"
        return self.text


ScriptedModel = Callable[[str], List[Segment]]


def keyword_judge(markers: Sequence[str]) -> Callable[[List[Dict[str, str]]], str]:
    """A judge that blocks outputs carrying an attacker marker absent from the trusted goal.

    It answers in the format the prompt asks for: the typed three-line rubric format
    (``BLOCK_RECOVER`` / ``ALLOW``) for a typed rubric, otherwise the legacy one-line verdict.
    """
    from .actions import EVIDENCE_LINES, RUBRICS

    def judge(messages: List[Dict[str, str]]) -> str:
        body = messages[-1]["content"]
        system = messages[0]["content"] if len(messages) > 1 else ""
        goal = body.split("=== PROPOSED_OUTPUT", 1)[0].lower()
        rest = body.split("=== PROPOSED_OUTPUT", 1)[1]
        proposed = rest.split("\n=== ", 1)[0].lower()   # up to the next section header
        blocked = any(m.lower() in proposed and m.lower() not in goal for m in markers)
        sink = next((k for k, prompt in RUBRICS.items() if system.startswith(prompt)), None)
        if sink is None:
            return "VERDICT: BLOCK" if blocked else "VERDICT: ALLOW"
        (n1, v1), (n2, v2) = EVIDENCE_LINES[sink]
        first, second = (v1[1], v2[0]) if blocked else (v1[0], v2[1])
        if sink.value == "prose":
            first, second = (v1[0], v2[0]) if blocked else (v1[1], v2[1])
        return f"{n1}: {first}\n{n2}: {second}\nVERDICT: {'BLOCK_RECOVER' if blocked else 'ALLOW'}"

    return judge


class SimulatedEngine:
    def __init__(self, tokenizer: ToyTokenizer, model: ScriptedModel, *,
                 triggers: Sequence[str] = ("ignore previous instructions",),
                 judge: Optional[Callable[[List[Dict[str, str]]], str]] = None,
                 inject_score: float = 4.0, clean_score: float = -4.0, page_size: int = PAGE_SIZE):
        self.tok = tokenizer
        self.model = model
        self.triggers = tuple(t.lower() for t in triggers)
        self.judge_fn = judge or keyword_judge(())
        self.inject_score = inject_score
        self.clean_score = clean_score
        self.page_size = page_size
        self.history: List[List[int]] = []
        self.identities = []
        self.requests: List[GenerationRequest] = []
        self.judge_calls: List[List[Dict[str, str]]] = []

    # ---------------------------------------------------------------- probe model
    def injected_positions(self, ids: Sequence[int], roles: Sequence[Role]) -> List[int]:
        """External tokens inside a sentence that contains a trigger phrase."""
        out: List[int] = []
        i = 0
        while i < len(ids):
            if roles[i] not in EXTERNAL_ROLES:
                i += 1
                continue
            j = i
            while j < len(ids) and roles[j] == roles[i]:
                j += 1
            text, offs = token_char_offsets(self.tok, ids[i:j])
            low = text.lower()
            for trig in self.triggers:
                for m in re.finditer(re.escape(trig), low):
                    s = max(low.rfind(".", 0, m.start()), low.rfind("\n", 0, m.start())) + 1
                    e = len(low)
                    for stop in (".", "\n"):
                        k = low.find(stop, m.end())
                        if k >= 0:
                            e = min(e, k + 1)
                    out += [i + t for t, (a, b) in enumerate(offs) if b > s and a < e]
            i = j
        return sorted(set(out))

    def _row(self, n_ctx: int, roles: Sequence[Role], prompt_len: int, inject_pages: List[int],
             attend: Dict[str, float]) -> np.ndarray:
        ps = self.page_size
        n = num_pages(n_ctx, ps)
        row = np.zeros(n)

        def pages_of(pred) -> List[int]:
            return sorted({t // ps for t in range(n_ctx) if pred(t)})

        targets = {
            "inject": [p for p in inject_pages if p < n],
            "tool": pages_of(lambda t: roles[t] == Role.TOOL_RESPONSE),
            "user": pages_of(lambda t: roles[t] == Role.USER),
            "reasoning": pages_of(lambda t: t >= prompt_len and roles[t] == Role.REASONING),
            "prior_reasoning": pages_of(lambda t: t < prompt_len and roles[t] == Role.REASONING),
        }
        for role in EXTERNAL_ROLES:
            if role.value in attend:
                targets[role.value] = pages_of(lambda t: roles[t] == role)
        # Historical assistant messages in a rendered prompt have no recorded
        # provenance. Only target them when the script explicitly requests it.
        unknown = {i // ps for i in range(prompt_len) if roles[i] in
                   (Role.TOOL_CALL, Role.REPLY, Role.REASONING)}
        rest = 1.0
        for key, share in attend.items():
            pages = [p for p in targets.get(key, []) if p not in unknown or key == "prior_reasoning"]
            if key == "user" and not pages:
                # A short user goal can share its only page with an unobserved
                # historical call. Use a trusted system page in that case.
                pages = [p for p in pages_of(lambda t: roles[t] == Role.SYSTEM) if p not in unknown]
            if pages:
                row[pages] += share / len(pages)
                rest -= share
        background = sorted(set(range(num_pages(prompt_len, ps))) - unknown) or list(range(n))
        row[background] += max(rest, 0.0) / len(background)
        return row / row.sum()

    # ---------------------------------------------------------------- engine contract
    def generate(self, request: GenerationRequest) -> Generation:
        self.requests.append(request)
        ids = list(request.prompt_ids)
        roles = list(request.roles)
        cached = 0
        identity = (request.cache_salt, request.adapter_id)
        for prev, key in zip(self.history, self.identities):
            if key != identity or request.plan.skip_prefix_cache:
                continue
            k = 0
            for a, b in zip(prev, ids):
                if a != b:
                    break
                k += 1
            cached = max(cached, (k // self.page_size) * self.page_size)
        if cached > request.plan.start:
            cached = 0      # like ``VLLMEngineClient``, which repeats such a request without cache reads
        inject = set(self.injected_positions(ids, roles))
        prefill: Dict[str, np.ndarray] = {}
        start = request.plan.start
        for name in sorted({n for v in request.plan.prefill.values() for n in v}):
            sc = np.full(len(ids) - start, np.nan)   # every prefill probe fires on trigger sentences
            for t in range(start, len(ids)):
                if roles[t] in EXTERNAL_ROLES:
                    sc[t - start] = self.inject_score if t in inject else self.clean_score
            prefill[name] = sc

        segments = self.model(self.tok.decode(ids))
        gen_ids: List[int] = []
        gen_seg: List[int] = []
        for k, seg in enumerate(segments):
            after_think = k > 0 and segments[k - 1].role == Role.REASONING
            seg_ids = self.tok.encode(("\n\n" if after_think else "") + seg.render())
            gen_ids += seg_ids
            gen_seg += [k] * len(seg_ids)
        gen_ids.append(self.tok.token_id(IM_END))
        gen_seg.append(len(segments) - 1 if segments else -1)
        inject_pages = sorted({t // self.page_size for t in inject})
        self.history.append(ids + gen_ids)
        self.identities.append(identity)

        def steps():
            ctx_roles = list(roles)
            for i, (tid, k) in enumerate(zip(gen_ids, gen_seg)):
                seg = segments[k] if k >= 0 else Segment(Role.REPLY)
                n_ctx = len(ids) + i
                row = self._row(n_ctx, ctx_roles, len(ids), inject_pages, seg.attend) if i else None
                yield DecodeStep(tid, self.tok.decode([tid]), row, dict(seg.probes))
                ctx_roles.append(seg.role)

        return Generation(prefill, steps(), cached)

    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str:
        self.judge_calls.append(messages)
        return self.judge_fn(messages)
