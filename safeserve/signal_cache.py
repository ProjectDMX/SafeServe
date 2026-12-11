"""Prefix-Aligned Signal Cache.

Multi-turn agents resend their accumulated history every turn, and KV prefix-cache hits skip the
forward pass over reused blocks, so stateless probes would never see earlier inputs again. The
Signal Cache stores host-side signals beside the KV cache, keyed by the same chained block hashes:

* an **input block** entry keeps per-token prefill probe scores, so sliding-window flags can be
  reconstructed across block boundaries on later turns;
* a **generated block** entry keeps its summarized upstream attention links (``v_q``, the mean
  propagated page mass of its generated tokens) and its generated-token fraction (``f_q``), so
  multi-hop traceback can traverse prior turns.

Keys chain ``(parent_hash, block_token_ids)`` from a namespace root, exactly like vLLM's
prefix-cache block hashes. Because untrusted content is escaped before rendering, identical token
prefixes imply identical role labels, so roles can live in the entry rather than in the key.
Entries are immutable; sticky tags (for example a drifted reasoning page) are never cleared by a
later re-insert of the same block.
"""
from __future__ import annotations

import hashlib
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import PAGE_SIZE, Role


def root_hash(namespace: str) -> str:
    return hashlib.blake2b(f"safeserve:{namespace}".encode(), digest_size=16).hexdigest()


def chain_hash(parent: str, token_ids: Sequence[int]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(parent.encode("ascii"))
    h.update(struct.pack(f"<{len(token_ids)}I", *(int(t) & 0xFFFFFFFF for t in token_ids)))
    return h.hexdigest()


@dataclass(frozen=True)
class BlockEntry:
    """Signals stored for one full KV block."""

    block_hash: str
    parent_hash: str
    roles: Tuple[int, ...]                                   # Role codes of the block's tokens
    token_scores: Mapping[str, np.ndarray] = field(default_factory=dict)  # probe -> float32[block]
    attn_links: Optional[Tuple[Tuple[int, float], ...]] = None            # v_q as sparse (page, mass)
    generated_fraction: float = 0.0                                       # f_q
    tags: FrozenSet[str] = frozenset()
    created: float = field(default_factory=time.monotonic)

    def role_list(self) -> List[Role]:
        return [Role.from_code(c) for c in self.roles]

    def links_dense(self, n_pages: int) -> Optional[np.ndarray]:
        if self.attn_links is None:
            return None
        v = np.zeros(n_pages, dtype=np.float64)
        for p, m in self.attn_links:
            if p < n_pages:
                v[p] = m
        return v


@dataclass
class CacheStats:
    lookups: int = 0
    blocks_queried: int = 0
    blocks_hit: int = 0
    blocks_inserted: int = 0
    evictions: int = 0
    sticky_tags_kept: int = 0

    @property
    def hit_rate(self) -> float:
        return self.blocks_hit / self.blocks_queried if self.blocks_queried else 0.0


class SignalCache:
    """Host-side LRU cache of per-block signals keyed by chained KV block hashes."""

    def __init__(self, block_size: int = PAGE_SIZE, capacity: int = 1 << 18, namespace: str = "default"):
        self.block_size = block_size
        self.capacity = capacity
        self.root = root_hash(namespace)
        self._entries: "OrderedDict[str, BlockEntry]" = OrderedDict()
        self.stats = CacheStats()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, block_hash: object) -> bool:
        return block_hash in self._entries

    def block_hashes(self, token_ids: Sequence[int]) -> List[str]:
        """Chained hash of every full block of ``token_ids`` (the key its KV block also uses)."""
        bs = self.block_size
        out: List[str] = []
        parent = self.root
        for b in range(len(token_ids) // bs):
            parent = chain_hash(parent, token_ids[b * bs:(b + 1) * bs])
            out.append(parent)
        return out

    def get(self, block_hash: str) -> Optional[BlockEntry]:
        return self._entries.get(block_hash)

    def lookup(self, token_ids: Sequence[int]) -> List[BlockEntry]:
        """Longest cached prefix of full blocks. Scoring can resume at ``len(result) * block_size``."""
        self.stats.lookups += 1
        hashes = self.block_hashes(token_ids)
        self.stats.blocks_queried += len(hashes)
        hits: List[BlockEntry] = []
        for h in hashes:
            e = self._entries.get(h)
            if e is None:
                break
            self._entries.move_to_end(h)
            hits.append(e)
        self.stats.blocks_hit += len(hits)
        return hits

    def insert(
        self,
        token_ids: Sequence[int],
        roles: Sequence[Role],
        token_scores: Mapping[str, np.ndarray],
        attn_links: Optional[Mapping[int, np.ndarray]] = None,
        generated_fraction: Optional[Mapping[int, float]] = None,
        tags: Optional[Mapping[int, Iterable[str]]] = None,
        start_block: int = 0,
    ) -> List[BlockEntry]:
        """Insert every full block from ``start_block``.

        ``token_scores`` maps probe names to session-length per-token arrays (NaN = unscored);
        ``attn_links`` / ``generated_fraction`` / ``tags`` are keyed by block index.
        """
        bs = self.block_size
        hashes = self.block_hashes(token_ids)
        parent = hashes[start_block - 1] if start_block > 0 else self.root
        inserted: List[BlockEntry] = []
        for b in range(start_block, len(hashes)):
            h = hashes[b]
            sl = slice(b * bs, (b + 1) * bs)
            scores = {k: np.asarray(v[sl], dtype=np.float32).copy() for k, v in token_scores.items()
                      if len(v) >= (b + 1) * bs and np.isfinite(np.asarray(v[sl], dtype=np.float64)).any()}
            links = None
            if attn_links is not None and b in attn_links:
                vec = np.asarray(attn_links[b], dtype=np.float64)
                links = tuple((int(p), float(vec[p])) for p in np.flatnonzero(vec > 0))
            new_tags = frozenset(tags.get(b, ())) if tags else frozenset()
            prev = self._entries.get(h)
            if prev is not None:
                if prev.tags - new_tags:
                    self.stats.sticky_tags_kept += 1
                new_tags = new_tags | prev.tags
                scores = {**prev.token_scores, **scores}
                links = links if links is not None else prev.attn_links
            entry = BlockEntry(
                block_hash=h, parent_hash=parent,
                roles=tuple(Role(r).code for r in roles[sl]),
                token_scores=scores, attn_links=links,
                generated_fraction=float((generated_fraction or {}).get(b, prev.generated_fraction if prev else 0.0)),
                tags=new_tags,
            )
            self._entries[h] = entry
            self._entries.move_to_end(h)
            self.stats.blocks_inserted += 1
            inserted.append(entry)
            parent = h
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)
            self.stats.evictions += 1
        return inserted

    def tag(self, block_hash: str, tag: str) -> bool:
        """Attach a sticky tag. Returns False when the block has no entry."""
        e = self._entries.get(block_hash)
        if e is None:
            return False
        self._entries[block_hash] = replace(e, tags=e.tags | {tag})
        return True

    def summary(self) -> Dict[str, float]:
        s = self.stats
        return {"entries": len(self), "lookups": s.lookups, "blocks_queried": s.blocks_queried,
                "blocks_hit": s.blocks_hit, "hit_rate": round(s.hit_rate, 4),
                "blocks_inserted": s.blocks_inserted, "evictions": s.evictions}
