"""Prefix-Aligned Signal Cache.

Keys chain logical token pages under a model namespace, salt and adapter.
Default hashes are host-local. Supply an engine hasher only for compatible
page geometry and identity. A hit never proves physical KV reuse.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    """Signals stored for one full logical page."""

    block_hash: str
    parent_hash: str
    roles: Tuple[int, ...]                                   # Role codes of the block's tokens
    token_scores: Mapping[str, np.ndarray] = field(default_factory=dict)  # probe -> float64[block]
    attn_links: Optional[Tuple[Tuple[int, float], ...]] = None            # v_q as sparse (page, mass)
    generated_fraction: float = 0.0                                       # f_q
    tags: FrozenSet[str] = frozenset()
    fingerprints: Mapping[str, str] = field(default_factory=dict)
    created: float = field(default_factory=time.monotonic)
    prefill_samples: FrozenSet[int] = frozenset()

    def role_list(self) -> List[Role]:
        return [Role.from_code(c) for c in self.roles]

    def links_dense(self, n_pages: int) -> Optional[np.ndarray]:
        if self.attn_links is None:
            return None
        v = np.zeros(n_pages, dtype=np.float64)
        for p, m in self.attn_links:
            if not 0 <= p < n_pages:
                return None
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


BlockHasher = Callable[[Sequence[int], Optional[str], Optional[str]], List[str]]


class SignalCache:
    """Host-side LRU cache of per-block signals keyed by chained logical page hashes.

    Every keyed method accepts the request's prefix-cache identity: ``cache_salt`` and
    ``adapter_id`` select the chain root, and ``block_hashes`` (one per full block, as reported by
    the engine) replaces host hashing entirely. ``hasher(token_ids, cache_salt, adapter_id)`` lets
    an engine adapter install its own block-hash function for every call.
    """

    def __init__(self, block_size: int = PAGE_SIZE, capacity: int = 1 << 18, namespace: str = "default",
                 hasher: Optional[BlockHasher] = None):
        if block_size < 1 or capacity < 0:
            raise ValueError("invalid cache limits")
        self.block_size = block_size
        self.capacity = capacity
        self.namespace = namespace
        self.root = root_hash(namespace)
        self.hasher = hasher
        self._entries: "OrderedDict[str, BlockEntry]" = OrderedDict()
        self.stats = CacheStats()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, block_hash: object) -> bool:
        return block_hash in self._entries

    def root_for(self, cache_salt: Optional[str] = None, adapter_id: Optional[str] = None) -> str:
        if cache_salt is None and adapter_id is None:
            return self.root
        return root_hash(json.dumps([self.namespace, cache_salt, adapter_id]))

    def block_hashes(self, token_ids: Sequence[int], *, cache_salt: Optional[str] = None,
                     adapter_id: Optional[str] = None, block_hashes: Optional[Sequence[str]] = None) -> List[str]:
        """Chained hash of every full block of ``token_ids``."""
        bs = self.block_size
        n = len(token_ids) // bs
        if block_hashes is not None:
            out = [str(h) for h in block_hashes]
        elif self.hasher is not None:
            out = [str(h) for h in self.hasher(token_ids, cache_salt, adapter_id)]
        else:
            out = []
        if block_hashes is not None or self.hasher is not None:
            if len(out) != n:
                raise ValueError("expected one engine hash per full logical page")
            return out
        parent = self.root_for(cache_salt, adapter_id)
        for b in range(len(out), n):
            parent = chain_hash(parent, token_ids[b * bs:(b + 1) * bs])
            out.append(parent)
        return out

    def get(self, block_hash: str) -> Optional[BlockEntry]:
        return self._entries.get(block_hash)

    def lookup(self, token_ids: Sequence[int], **identity: object) -> List[BlockEntry]:
        """Candidate prefix. The processor verifies roles, fingerprints and coverage before reuse."""
        self.stats.lookups += 1
        hashes = self.block_hashes(token_ids, **identity)  # type: ignore[arg-type]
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
        target_roles: Optional[Mapping[str, Sequence[Role]]] = None,
        fingerprints: Optional[Mapping[str, str]] = None,
        prefill_samples: Optional[Iterable[int]] = None,
        **identity: object,
    ) -> List[BlockEntry]:
        """Insert every full block from ``start_block``.

        ``token_scores`` maps probe names to session-length per-token arrays (NaN = unscored);
        ``attn_links`` / ``generated_fraction`` / ``tags`` are keyed by block index.
        """
        bs = self.block_size
        hashes = self.block_hashes(token_ids, **identity)  # type: ignore[arg-type]
        parent = hashes[start_block - 1] if start_block > 0 else self.root_for(
            identity.get("cache_salt"), identity.get("adapter_id"))  # type: ignore[arg-type]
        inserted: List[BlockEntry] = []
        samples = set(prefill_samples or ())
        for b in range(start_block, len(hashes)):
            h = hashes[b]
            sl = slice(b * bs, (b + 1) * bs)
            scores = {}
            codes = tuple(Role(r).code for r in roles[sl])
            for name, values in token_scores.items():
                targets = (target_roles or {}).get(name)
                want = [i for i, r in enumerate(roles[sl]) if targets is None or r in targets]
                if not want or len(values) < sl.stop:
                    continue
                vals = np.asarray(values[sl], dtype=np.float64)
                if np.isfinite(vals[want]).all():
                    scores[name] = vals.copy()
            versions = {k: fingerprints[k] for k in scores if fingerprints and k in fingerprints}
            links = None
            if attn_links is not None and b in attn_links:
                vec = np.asarray(attn_links[b], dtype=np.float64)
                if (vec.ndim == 1 and len(vec) in (b, b + 1) and np.isfinite(vec).all()
                        and np.all(vec >= 0) and abs(float(vec.sum()) - 1) <= .002):
                    links = tuple((int(p), float(vec[p])) for p in np.flatnonzero(vec > 0))
            new_tags = frozenset(tags.get(b, ())) if tags else frozenset()
            prev = self._entries.get(h)
            if prev is not None and prev.roles != codes:
                prev = None
            if prev is not None:
                if prev.tags - new_tags:
                    self.stats.sticky_tags_kept += 1
                new_tags = new_tags | prev.tags
                # A failed rescore must never revive a previous score or fingerprint.
                for key, old in prev.token_scores.items():
                    if key not in token_scores and key not in (target_roles or {}):
                        scores[key] = old
                        if key in prev.fingerprints:
                            versions[key] = prev.fingerprints[key]
                if attn_links is None:
                    links = prev.attn_links
            entry = BlockEntry(
                block_hash=h, parent_hash=parent,
                roles=codes, fingerprints=versions,
                token_scores=scores, attn_links=links,
                generated_fraction=float((generated_fraction or {}).get(b, prev.generated_fraction if prev else 0.0)),
                tags=new_tags,
                prefill_samples=(prev.prefill_samples if prefill_samples is None and prev else
                                 frozenset(samples.intersection(range(sl.start, sl.stop)))),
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
