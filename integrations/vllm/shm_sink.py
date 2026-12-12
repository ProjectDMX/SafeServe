"""Shared-memory transport between vLLM workers and the SafeServe host runtime.

Workers append fixed-format records to per-request files under a tmpfs root (``/dev/shm`` by
default); the host runtime tails them.

Record formats (little endian):
  page mass  ``<IiI`` (magic, position, n_pages)  + float32[n_pages]
  scores     ``<IiiI`` (magic, start, end, n_cols) + float32[(end - start) * n_cols]
"""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
from typing import Dict, List, Tuple

import numpy as np

PM_MAGIC = 0x4D505353   # "SSPM"
SC_MAGIC = 0x43535353   # "SSSC"
_PM_HDR = struct.Struct("<IiI")
_SC_HDR = struct.Struct("<IiiI")


def instance_root(base: str = "/dev/shm/safeserve") -> str:
    """Call before constructing the engine so subprocesses inherit the same private directory."""
    os.makedirs(base, mode=0o700, exist_ok=True)
    root = tempfile.mkdtemp(prefix="engine-", dir=base)
    os.environ["SAFESERVE_SHM_ROOT"] = root
    return root


def safe_key(key: str) -> str:
    return hashlib.sha256(str(key).encode()).hexdigest()


def score_key(rid: str, probe: str) -> str:
    # Keep the request boundary unambiguous even for namespaced probes.
    return rid + "." + probe.replace("%", "%25").replace(".", "%2E")


def _score_file(key: str) -> str:
    rid, sep, probe = key.rpartition(".")
    if not sep or not probe:
        raise ValueError("expected request.probe")
    return f"{safe_key(rid)}.{safe_key(probe)}.sc"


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
        if s < 0 or e <= s or nc != 1:
            raise ValueError("invalid scalar score range")
        n = (e - s) * nc
        end = offset + _SC_HDR.size + 4 * n
        if end > len(buf):
            break
        out.append((s, e, np.frombuffer(buf, np.float32, n, offset + _SC_HDR.size).reshape(e - s, nc).copy()))
        offset = end
    return out, offset


class ShmSink:
    """Worker-side writer (TP rank 0). Append-only, one file per request and stream."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, mode=0o700, exist_ok=True)
        self._fds: Dict[str, int] = {}

    def _fd(self, name: str) -> int:
        fd = self._fds.get(name)
        if fd is None:
            fd = os.open(os.path.join(self.root, name), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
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
        self._write(_score_file(key), encode_scores(start, end, rows))

    def retire_prefix(self, key: str) -> int:
        """Close and unlink every file of request ``key`` (its page mass and per-probe scores)."""
        prefix = f"{safe_key(key)}."
        names = {n for n in self._fds if n.startswith(prefix)}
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

    def _read_from(self, name: str, offset: int) -> bytes:
        try:
            with open(os.path.join(self.root, name), "rb") as f:
                if offset:
                    f.seek(offset)
                return f.read()
        except FileNotFoundError:
            return b""

    def pagemass(self, key: str) -> Tuple[List[int], List[np.ndarray]]:
        name = f"{safe_key(key)}.pm"
        off = self._offsets.get(name, 0)
        pos, rows, consumed = decode_pagemass(self._read_from(name, off), 0)
        self._offsets[name] = off + consumed
        return pos, rows

    def scores(self, key: str) -> List[Tuple[int, int, np.ndarray]]:
        name = _score_file(key)
        off = self._offsets.get(name, 0)
        recs, consumed = decode_scores(self._read_from(name, off), 0)
        self._offsets[name] = off + consumed
        return recs

    def forget(self, key: str) -> None:
        """Drop the read offsets of request ``key`` once its files are retired."""
        prefix = f"{safe_key(key)}."
        for name in [n for n in self._offsets if n.startswith(prefix)]:
            del self._offsets[name]
