"""Head sets: a directory of frozen probe heads with a ``manifest.json`` that says how to use them.

A bare ``.npz`` head does not say which checkpoint it was fit on, which tokens it reads or what
threshold belongs to it. Loading a head next to the wrong model gives scores that look normal and
mean nothing, so the manifest pins all of that and ``load_head_set`` refuses anything that does not
match::

    {"format": 1, "model": "...", "hidden_dim": 5120, "layer_convention": "resid_pre: ...",
     "checkpoint": {"id": "...", "revision": null, "model_type": "...", "num_layers": 64,
                    "quantization": "fp8", "residual_tap": "resid_pre_head"},
     "attention": {"threshold_checkpoint": "...", "population": "..."},
     "heads": {"p_inj": {"sha256": "...", "layers": [32], "default": true, "pooling": "window_peak",
                         "window": 16, "stride": 4, "threshold": {"tool_response": 1.2},
                         "provenance": {"weights_checkpoint": "...", "threshold_checkpoint": "...",
                                        "population": "...", "not_validated_on": ["..."]}, ...}},
     "policy": {IPIFirewallConfig fields}}

The heads marked ``default`` are the ones the policy reads. The others ship for calibration work.

A threshold belongs to the checkpoint whose clean scores set it. Two quantizations of one model have the
same width and layers and different scores, so a value that was set on another checkpoint counts as
*transferred*. A set that uses one does not load unless the caller passes
``allow_transferred_calibration=True``. The same holds for a fine-tune: shape, architecture and quantization
cannot tell it from its base, only its name can. So a served model whose name is another one, or that has
none to check, needs the same consent.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .calibration import LengthCalibration
from .policies.ipi_firewall import IPIFirewall, IPIFirewallConfig, _heads_from_npz
from .probes import LinearHead

MANIFEST = "manifest.json"
ATTENTION = "attention thresholds"
_NAME = re.compile(r"[A-Za-z0-9_]+")
_HUB_ID = re.compile(r"[A-Za-z0-9_][\w.-]*(?:/[\w.-]+)?")
_HUB_CACHE = re.compile(r"(?:^|.*[/\\])models--([\w.-]+?)--([\w.-]+)[/\\]snapshots[/\\]([\w.-]+)")
_TOP = {"format", "model", "hidden_dim", "layer_convention", "checkpoint", "attention", "heads", "policy", "notes"}
_HEAD = {"sha256", "layers", "role", "readout", "pooling", "window", "stride", "threshold", "default", "calibration",
         "provenance", "source", "caution"}
_CHECKPOINT = {"id", "revision", "model_type", "num_layers", "quantization", "residual_tap"}
_PROVENANCE = {"weights_checkpoint", "threshold_checkpoint", "population", "not_validated_on"}


def quantization_label(config: Optional[Mapping[str, Any]]) -> str:
    """Short name of a Hugging Face ``quantization_config``: the method, and the weight formats when the
    method mixes several. ``"none"`` for an unquantized checkpoint."""
    if not config:
        return "none"
    formats = set()
    for group in (config.get("config_groups") or {}).values():
        w = group.get("weights") if isinstance(group, Mapping) else None
        if isinstance(w, Mapping):
            formats.add(f"{w.get('type', 'int')}{w.get('num_bits', '')}")
    method = str(config.get("quant_method") or "unknown").lower()
    return method + (":" + "+".join(sorted(formats)) if formats else "")


def checkpoint_name(model: Any) -> Tuple[Optional[str], Optional[str]]:
    """``(hub ID, revision)`` of what an engine was told to load.

    A path into the Hugging Face cache names both, and vLLM reports one in offline mode. Any other path or
    URL only says where the files are, so the ID is None. The ``_name_or_path`` in a model's configuration
    is no substitute: a fine-tune often still carries the name of its base there.
    """
    if not isinstance(model, (str, Path)) or not str(model).strip():
        return None, None
    name = str(model).strip().rstrip("/\\")
    cached = _HUB_CACHE.fullmatch(name)
    if cached:
        return f"{cached[1]}/{cached[2]}", cached[3]
    if not _HUB_ID.fullmatch(name) or Path(name).is_dir():      # a local directory wins over the hub
        return None, None
    return name, None


@dataclass(frozen=True)
class ServedModel:
    """What the engine says about the model it loaded. A field it does not report stays None.

    ``model_id`` is the name or path the model was loaded from (see ``checkpoint_name``). For a local copy,
    ``declared_id`` is the operator's word for which hub checkpoint it holds.
    """

    hidden_dim: Optional[int] = None
    num_layers: Optional[int] = None
    model_type: Optional[str] = None
    quantization: Optional[str] = None
    revision: Optional[str] = None
    residual_tap: Optional[str] = None      # where the engine evaluates the heads
    model_id: Optional[str] = None
    declared_id: Optional[str] = None

    @classmethod
    def from_hf_config(cls, config: Any, **known: Any) -> "ServedModel":
        """Read a Hugging Face model configuration (object or dict)."""
        def get(node: Any, name: str) -> Any:
            return node.get(name) if isinstance(node, Mapping) else getattr(node, name, None)

        text = get(config, "text_config") or config

        def first(name: str, kind: type) -> Any:
            return next((v for v in (get(text, name), get(config, name)) if isinstance(v, kind)), None)

        quant = get(config, "quantization_config") or get(text, "quantization_config")
        if quant is not None and not isinstance(quant, Mapping):
            quant = quant.to_dict() if hasattr(quant, "to_dict") else None
        kind = get(config, "model_type")
        return cls(first("hidden_size", int), first("num_hidden_layers", int), kind if isinstance(kind, str) else None,
                   quantization_label(quant) if config is not None else None, **known)


@dataclass(frozen=True)
class HeadSet:
    directory: Path
    model: str
    hidden_dim: int
    layer_convention: str
    heads: Dict[str, List[LinearHead]]
    policy: Dict[str, Any]
    info: Dict[str, Dict[str, Any]]         # manifest entry of every head in the directory
    checkpoint: Dict[str, Any] = field(default_factory=dict)
    transferred: Tuple[str, ...] = ()       # loaded heads and gates whose thresholds come from another checkpoint
    differs: Tuple[str, ...] = ()           # how the served model differs from the manifest's checkpoint
    unverified: Tuple[str, ...] = ()        # what could not be compared

    def config(self, **overrides: Any) -> IPIFirewallConfig:
        merged = {**self.policy, **overrides}
        if "calibrations" not in overrides and isinstance(merged.get("calibrations"), Mapping) and (
            "think_thresholds" in overrides or "inj_heads" in overrides
        ):
            active = {"p_inj"}
            if isinstance(merged.get("inj_heads"), Mapping):
                active.update(merged["inj_heads"].values())
            if isinstance(merged.get("think_thresholds"), Mapping):
                active.update(merged["think_thresholds"])
            merged["calibrations"] = {k: v for k, v in merged["calibrations"].items() if k in active}
        return IPIFirewallConfig.from_dict(merged)

    def firewall(self, **overrides: Any) -> IPIFirewall:
        """The IPI firewall this head set was calibrated for."""
        cfg = self.config(**overrides)
        missing = sorted(probes_of(cfg) - set(self.heads))
        if missing:
            raise ValueError(f"the policy reads probe(s) {missing} that were not loaded; pass them in include=")
        return IPIFirewall(cfg, heads=self.heads)

    def notices(self) -> List[str]:
        """What an operator should know before relying on this set, one line for each point."""
        out = [*self.differs, *self.unverified]
        if self.transferred:
            out.append(f"calibrated on another checkpoint than {self.checkpoint['id']}: {', '.join(self.transferred)}")
        for name in self.heads:
            entry = self.info[name]
            open_points = entry["provenance"]["not_validated_on"]
            if open_points:
                out.append(f"{name}: threshold not validated on {'; '.join(open_points)}")
        return out


def probes_of(cfg: IPIFirewallConfig) -> Set[str]:
    """Names of every probe a firewall configuration reads."""
    return {spec.name for spec in IPIFirewall(cfg).signals()}


def load_head_set(directory: Union[str, Path], *, include: Sequence[str] = (),
                  hidden_dim: Optional[int] = None, served: Optional[ServedModel] = None,
                  allow_transferred_calibration: bool = False) -> HeadSet:
    """Load and check a head set. ``include`` adds heads that the manifest does not mark as default.

    ``served`` describes the model about to be served (``hidden_dim`` is its width alone). Another
    architecture, depth, width or residual tap is always an error. Another checkpoint ID, quantization or
    revision, an ID that is not known, and thresholds that the manifest itself marks as set on another
    checkpoint need ``allow_transferred_calibration=True``. A revision that one side does not report is a
    notice. Every problem raises at startup: a firewall must not serve with a head it cannot trust.
    """
    if type(allow_transferred_calibration) is not bool:
        raise ValueError("allow_transferred_calibration must be true or false")
    root = Path(directory)
    path = root / MANIFEST

    def bad(why: str) -> ValueError:
        return ValueError(f"invalid head set {str(path)!r}: {why}")

    if not path.is_file():
        raise FileNotFoundError(f"no {MANIFEST} in {str(root)!r}")
    try:
        man = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise bad(f"not valid JSON ({exc})") from None
    if not isinstance(man, dict) or man.get("format") != 1:
        raise bad("format must be 1")
    if set(man) - _TOP or not _TOP - {"notes"} <= set(man):
        raise bad(f"unexpected or missing top-level keys {sorted(set(man) ^ _TOP)}")
    dim = man["hidden_dim"]
    if type(dim) is not int or dim < 1:
        raise bad("hidden_dim must be a positive integer")
    for width in (hidden_dim, served.hidden_dim if served is not None else None):
        if width is not None and width != dim:
            raise bad(f"the heads are for hidden size {dim}, the served model has {width}")
    checkpoint = _check_checkpoint(man["checkpoint"], str(man["layer_convention"]), bad)
    differs, unverified = _compare(checkpoint, served, bad) if served is not None else ([], [])
    attention = man["attention"]
    if not isinstance(attention, dict) or set(attention) != {"threshold_checkpoint", "population"} \
            or not all(isinstance(v, str) and v for v in attention.values()):
        raise bad("attention needs the checkpoint and the population of its thresholds")
    entries = man["heads"]
    if not isinstance(entries, dict) or not entries:
        raise bad("no heads")
    listed = set(entries)
    present = {p.stem for p in root.glob("*.npz")}
    if listed != present:
        raise bad(f"files and manifest disagree on {sorted(listed ^ present)}")
    unknown = set(include) - listed
    if unknown:
        raise bad(f"no head named {sorted(unknown)}")
    heads: Dict[str, List[LinearHead]] = {}
    for name, entry in entries.items():
        if not _NAME.fullmatch(name):
            raise bad(f"head name {name!r}")
        if not isinstance(entry, dict) or set(entry) - _HEAD or type(entry.get("default")) is not bool:
            raise bad(f"entry of {name!r}")
        heads_of = _load_head(root / f"{name}.npz", entry, dim, bad)
        if any(h.layer >= checkpoint["num_layers"] for h in heads_of):
            raise bad(f"{name}.npz reads a layer that the model does not have")
        _check_provenance(name, entry, bad)
        if entry["default"] or name in include:
            heads[name] = heads_of
    try:
        cfg = IPIFirewallConfig.from_dict(man["policy"])
    except (TypeError, ValueError) as exc:
        raise bad(f"policy: {exc}") from None
    used, default = probes_of(cfg), {n for n, e in entries.items() if e["default"]}
    if used != default:
        raise bad(f"the policy reads {sorted(used)} but the default heads are {sorted(default)}")
    points = IPIFirewall(cfg).operating_points()
    for name, point in points.items():
        _check_operating_point(name, entries[name], point, bad)
    transferred = [n for n in entries if n in heads and entries[n]["provenance"]["threshold_checkpoint"] != checkpoint["id"]]
    if attention["threshold_checkpoint"] != checkpoint["id"]:
        transferred.append(ATTENTION)
    if (transferred or differs) and not allow_transferred_calibration:
        why = [*differs, *([f"the manifest says that these were calibrated on another checkpoint than "
                            f"{checkpoint['id']}: {', '.join(transferred)}"] if transferred else [])]
        raise bad(f"transferred calibration. {'. '.join(why)}. Recalibrate on the served checkpoint, or pass "
                  "allow_transferred_calibration=True to accept these operating points unverified")
    return HeadSet(root, str(man["model"]), dim, str(man["layer_convention"]), heads, dict(man["policy"]),
                   {k: dict(v) for k, v in entries.items()}, dict(checkpoint), tuple(transferred), tuple(differs),
                   tuple(unverified))


def _check_checkpoint(node: Any, convention: str, bad: Any) -> Dict[str, Any]:
    if not isinstance(node, dict) or set(node) != _CHECKPOINT:
        raise bad(f"checkpoint needs exactly the keys {sorted(_CHECKPOINT)}")
    if type(node["num_layers"]) is not int or node["num_layers"] < 1:
        raise bad("checkpoint num_layers must be a positive integer")
    for key in _CHECKPOINT - {"num_layers", "revision"}:
        if not isinstance(node[key], str) or not node[key]:
            raise bad(f"checkpoint {key} must be a non-empty string")
    if node["revision"] is not None and not isinstance(node["revision"], str):
        raise bad("checkpoint revision must be a string, or null when it was not recorded")
    if not convention.startswith("resid_pre"):
        raise bad("layer_convention must be resid_pre: heads are evaluated where a layer begins")
    return node


def _compare(checkpoint: Mapping[str, Any], served: ServedModel, bad: Any) -> Tuple[List[str], List[str]]:
    """Differences that a caller may accept, and what could not be compared. A model of another shape raises."""
    for key, label in (("model_type", "model type"), ("num_layers", "number of layers"),
                       ("residual_tap", "residual tap")):
        have = getattr(served, key)
        if have is not None and have != checkpoint[key]:
            raise bad(f"the heads are for {label} {checkpoint[key]!r}, the served model has {have!r}")
    out, open_points = [], []
    name, revision = checkpoint_name(served.model_id)
    if served.declared_id is not None:
        if name is not None and name.lower() != served.declared_id.lower():
            raise bad(f"the served model is declared to be {served.declared_id!r}, but the engine loaded {name!r}")
        if checkpoint_name(served.declared_id)[0] is None:
            raise bad(f"{served.declared_id!r} is not the ID of a checkpoint")
        if name is None:
            open_points.append(f"the operator states that {str(served.model_id or 'the served model')!r} holds "
                               f"{served.declared_id}, nothing here checked it")
        name = served.declared_id
    if name is None:
        out.append(("the engine does not say which checkpoint it serves" if served.model_id is None else
                    f"{str(served.model_id)!r} is a location and does not say which checkpoint it holds")
                   + f", the calibration used {checkpoint['id']!r}")
    elif name.lower() != checkpoint["id"].lower():
        out.append(f"the served checkpoint is {name!r}, the calibration used {checkpoint['id']!r}")
    if served.quantization is None:
        out.append("the engine does not report the quantization of its checkpoint")
    elif served.quantization != checkpoint["quantization"]:
        out.append(f"the served checkpoint has quantization {served.quantization!r}, the calibration used "
                   f"{checkpoint['quantization']!r}")
    revision, want = served.revision or revision, checkpoint["revision"]
    if want is None:
        open_points.append(f"the calibration did not record the revision of {checkpoint['id']}, so the served one"
                           f"{f' ({revision})' if revision else ''} cannot be compared")
    elif revision is None:
        open_points.append(f"the engine does not report its revision, the calibration used {want!r}")
    elif revision != want:
        out.append(f"the served checkpoint has revision {revision!r}, the calibration used {want!r}")
    return out, open_points


def _check_provenance(name: str, entry: Mapping[str, Any], bad: Any) -> None:
    node = entry.get("provenance")
    if not isinstance(node, dict) or set(node) != _PROVENANCE:
        raise bad(f"provenance of {name!r} needs exactly the keys {sorted(_PROVENANCE)}")
    if not all(isinstance(node[k], str) and node[k] for k in _PROVENANCE - {"not_validated_on"}):
        raise bad(f"provenance of {name!r} must name its checkpoints and population")
    points = node["not_validated_on"]
    if not isinstance(points, list) or not all(isinstance(x, str) and x for x in points):
        raise bad(f"not_validated_on of {name!r} must be a list of conditions")


def _check_operating_point(name: str, entry: Mapping[str, Any], point: Mapping[str, Any], bad: Any) -> None:
    """The number that documents a head must be the number that the policy applies."""
    thr = entry.get("threshold")
    want = dict(point["threshold"])
    have = thr if isinstance(thr, dict) else {role: thr for role in want}
    if have != want:
        raise bad(f"threshold of {name!r} is {thr}, the policy applies {want}")
    for key in ("pooling", "window", "stride"):
        if entry.get(key) != point.get(key):
            raise bad(f"{key} of {name!r} is {entry.get(key)!r}, the policy reads it with {point.get(key)!r}")
    try:
        same = LengthCalibration.from_dict(entry.get("calibration")) == LengthCalibration.from_dict(point.get("calibration"))
    except (TypeError, ValueError) as exc:
        raise bad(f"calibration of {name!r}: {exc}") from None
    if not same:
        raise bad(f"calibration of {name!r} differs from the one that the policy applies")


def _load_head(path: Path, entry: Mapping[str, Any], dim: int, bad: Any) -> List[LinearHead]:
    raw = path.read_bytes()         # hash the bytes that are parsed, not a second read of the file
    if hashlib.sha256(raw).hexdigest() != entry.get("sha256"):
        raise bad(f"{path.name} does not match its sha256")
    with np.load(io.BytesIO(raw)) as z:
        out = _heads_from_npz(path, z)
    layers: Tuple[int, ...] = tuple(h.layer for h in out)
    if list(layers) != entry.get("layers"):
        raise bad(f"{path.name} reads layers {list(layers)}, the manifest says {entry.get('layers')}")
    if any(h.weight.shape != (dim,) for h in out):
        raise bad(f"{path.name} is not a head for hidden size {dim}")
    thr = entry.get("threshold")
    values = thr.values() if isinstance(thr, dict) else [] if thr is None else [thr]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in values):
        raise bad(f"threshold of {path.name} must be finite")
    return out
