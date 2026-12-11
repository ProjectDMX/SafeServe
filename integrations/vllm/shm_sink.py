"""Shared-memory transport between vLLM workers and the SafeServe host runtime.

Workers append fixed-format records to per-request files under a tmpfs root (``/dev/shm`` by
default); the host runtime tails them. One completion log carries compact ``(key, position)``
notifications so the reader polls a single file instead of every pending request.

Record formats (little endian):
  page mass  ``<IiI`` (magic, position, n_pages)  + float32[n_pages]
  scores     ``<IiiI`` (magic, start, end, n_cols) + float32[(end - start) * n_cols]
  completion ``<HiQ`` (key length, position, t_ns) + key bytes
"""
from __future__ import annotations

import os
import re
import struct
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

PM_MAGIC = 0x4D505353   # "SSPM"
SC_MAGIC = 0x43535353   # "SSSC"
_PM_HDR = struct.Struct("<IiI")
_SC_HDR = struct.Struct("<IiiI")
_DONE_HDR = struct.Struct("<HiQ")


def safe_key(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(key))[:200]


def encode_pagemass(pos: int, row: np.ndarray) -> bytes:
    r = np.ascontiguousarray(row, dtype=np.float32)
    return _PM_HDR.pack(PM_MAGIC, int(pos), r.shape[0]) + r.tobytes()


def decode_pagemass(buf: bytes, offset: int = 0) -> Tuple[List[int], List[np.ndarray], int]:
    """Decode complete page-mass records from ``offset``; returns ``(positions, rows, next_offset)``."""
    positions: List[int] = []
    rows: List[np.ndarray] = []
    while offset + _PM_HDR.size <= len(buf):
        magic, pos, n = _PM_HDR.unpack_from(buf, offset)
        if magic != PM_MAGIC:
            raise ValueError(f"bad page-mass record at offset {offset}")
        end = offset + _PM_HDR.size + 4 * n
        if end > len(buf):
            break
        positions.append(pos)
        rows.append(np.frombuffer(buf, np.float32, n, offset + _PM_HDR.size).copy())
        offset = end
    return positions, rows, offset


def encode_scores(start: int, end: int, rows: np.ndarray) -> bytes:
    r = np.ascontiguousarray(rows, dtype=np.float32).reshape(end - start, -1)
    return _SC_HDR.pack(SC_MAGIC, int(start), int(end), r.shape[1]) + r.tobytes()


def decode_scores(buf: bytes, offset: int = 0) -> Tuple[List[Tuple[int, int, np.ndarray]], int]:
    out: List[Tuple[int, int, np.ndarray]] = []
    while offset + _SC_HDR.size <= len(buf):
        magic, s, e, nc = _SC_HDR.unpack_from(buf, offset)
        if magic != SC_MAGIC:
            raise ValueError(f"bad score record at offset {offset}")
        n = (e - s) * nc
        end = offset + _SC_HDR.size + 4 * n
        if end > len(buf):
            break
        out.append((s, e, np.frombuffer(buf, np.float32, n, offset + _SC_HDR.size).reshape(e - s, nc).copy()))
        offset = end
    return out, offset


def encode_completion(key: str, pos: int, t_ns: Optional[int] = None) -> bytes:
    k = key.encode()
    return _DONE_HDR.pack(len(k), int(pos), int(t_ns if t_ns is not None else time.monotonic_ns())) + k


def decode_completions(buf: bytes, offset: int = 0) -> Tuple[List[Tuple[str, int, int]], int]:
    out: List[Tuple[str, int, int]] = []
    while offset + _DONE_HDR.size <= len(buf):
        n, pos, t = _DONE_HDR.unpack_from(buf, offset)
        end = offset + _DONE_HDR.size + n
        if end > len(buf):
            break
        out.append((buf[offset + _DONE_HDR.size:end].decode(), pos, t))
        offset = end
    return out, offset


class ShmSink:
    """Worker-side writer (TP rank 0). Append-only, one file per request and stream."""

    COMPLETIONS = "_completions.bin"

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self._fds: Dict[str, int] = {}

    def _fd(self, name: str) -> int:
        fd = self._fds.get(name)
        if fd is None:
            fd = os.open(os.path.join(self.root, name), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            self._fds[name] = fd
        return fd

    def _write(self, name: str, data: bytes) -> None:
        fd = self._fd(name)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]

    def append_pagemass(self, key: str, pos: int, row: np.ndarray) -> None:
        self._write(f"{safe_key(key)}.pm", encode_pagemass(pos, row))

    def append_scores(self, key: str, start: int, end: int, rows: np.ndarray) -> None:
        self._write(f"{safe_key(key)}.sc", encode_scores(start, end, rows))

    def notify(self, key: str, pos: int) -> None:
        self._write(self.COMPLETIONS, encode_completion(key, pos))

    def retire(self, key: str) -> None:
        for suffix in (".pm", ".sc"):
            name = f"{safe_key(key)}{suffix}"
            fd = self._fds.pop(name, None)
            if fd is not None:
                os.close(fd)
            try:
                os.unlink(os.path.join(self.root, name))
            except FileNotFoundError:
                pass

    def retire_prefix(self, key: str) -> int:
        """Close and unlink every file of request ``key`` (its page mass and per-probe scores)."""
        prefix = f"{safe_key(key)}."
        names = {n for n in self._fds if n.startswith(prefix)}
        try:
            names |= {n for n in os.listdir(self.root) if n.startswith(prefix)}
        except FileNotFoundError:
            pass
        for name in names:
            fd = self._fds.pop(name, None)
            if fd is not None:
                os.close(fd)
            try:
                os.unlink(os.path.join(self.root, name))
            except FileNotFoundError:
                pass
        return len(names)

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


class ShmReader:
    """Host-side reader: incremental decode of page-mass and score streams per request."""

    def __init__(self, root: str):
        self.root = root
        self._offsets: Dict[str, int] = {}
        self._done_offset = 0
        self.delivered: Dict[str, int] = {}

    def _read_from(self, name: str, offset: int) -> bytes:
        try:
            with open(os.path.join(self.root, name), "rb") as f:
                if offset:
                    f.seek(offset)
                return f.read()
        except FileNotFoundError:
            return b""

    def poll_completions(self) -> Dict[str, int]:
        """Highest delivered position per request since the last poll."""
        chunk = self._read_from(ShmSink.COMPLETIONS, self._done_offset)
        recs, consumed = decode_completions(chunk, 0)
        self._done_offset += consumed
        for key, pos, _ in recs:
            self.delivered[key] = max(self.delivered.get(key, -1), pos)
        return dict(self.delivered)

    def pagemass(self, key: str) -> Tuple[List[int], List[np.ndarray]]:
        name = f"{safe_key(key)}.pm"
        off = self._offsets.get(name, 0)
        pos, rows, consumed = decode_pagemass(self._read_from(name, off), 0)
        self._offsets[name] = off + consumed
        return pos, rows

    def scores(self, key: str) -> List[Tuple[int, int, np.ndarray]]:
        name = f"{safe_key(key)}.sc"
        off = self._offsets.get(name, 0)
        recs, consumed = decode_scores(self._read_from(name, off), 0)
        self._offsets[name] = off + consumed
        return recs

    def forget(self, key: str) -> None:
        """Drop the read offsets of request ``key`` once its files are retired."""
        prefix = f"{safe_key(key)}."
        for name in [n for n in self._offsets if n.startswith(prefix)]:
            del self._offsets[name]
        self.delivered.pop(key, None)
