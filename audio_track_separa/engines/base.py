"""Engine abstraction: every separations backend implements ``SeparationEngine``.

The rest of the application (pipeline, jobs, HTTP API) only ever talks to this
interface, which is what makes the hybrid architecture possible: the classical
DSP engine ships in the box, the neural engines are optional adapters that are
probed at runtime.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Canonical internal stem identifiers (UI labels are localised separately).
CANONICAL_STEMS: Tuple[str, ...] = (
    "vocals",
    "instrumental",
    "drums",
    "bass",
    "other",
    "piano",
    "guitar",
    "lead_vocals",
    "backing_vocals",
)

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a selectable model / engine preset.

    ``sdr`` values are the published MUSDB18 per-stem SDR where available; they
    are informational only (used to rank models in the UI).
    """

    id: str
    engine: str
    arch: str
    friendly_name: str
    stems: Tuple[str, ...]
    size_mb: float = 0.0
    sdr: Dict[str, float] = field(default_factory=dict)
    license: str = "see upstream"
    source: str = ""
    notes: str = ""
    requires: Tuple[str, ...] = ()
    download_url: str = ""

    @property
    def max_sdr(self) -> float:
        return max(self.sdr.values()) if self.sdr else 0.0


@dataclass
class SeparationRequest:
    audio: np.ndarray  # (channels, samples) float32
    sample_rate: int
    stems: Tuple[str, ...] = ("vocals", "instrumental")
    params: Dict = field(default_factory=dict)
    progress: Optional[ProgressFn] = None
    should_cancel: Optional[CancelFn] = None
    #: inference device: "auto" lets the engine pick the best available one
    device: str = "auto"

    def report(self, fraction: float, stage: str = "") -> None:
        if self.progress is not None:
            try:
                self.progress(max(0.0, min(1.0, float(fraction))), stage)
            except Exception:  # progress must never break separation
                pass

    def cancelled(self) -> bool:
        if self.should_cancel is None:
            return False
        try:
            return bool(self.should_cancel())
        except Exception:
            return False


@dataclass
class StemOutput:
    name: str
    audio: np.ndarray  # (channels, samples) float32


@dataclass
class SeparationResult:
    stems: Dict[str, np.ndarray]
    sample_rate: int
    model: str
    engine: str
    elapsed: float = 0.0
    log: List[str] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)


class SeparationEngine(abc.ABC):
    """Contract implemented by all engines."""

    #: short unique name, used in the HTTP API / CLI
    name: str = "base"
    #: human readable label (Chinese UI string is fine here)
    label: str = "Base"
    #: importable module names that must exist for the engine to work
    requires: Tuple[str, ...] = ()

    # -- capability probing ------------------------------------------------
    @classmethod
    def probe(cls) -> Tuple[bool, str]:
        """Return ``(available, reason)`` without importing heavy modules."""
        for mod in cls.requires:
            try:
                __import__(mod)
            except Exception as exc:  # pragma: no cover - host dependent
                return False, f"缺少 Python 模块 '{mod}' ({exc.__class__.__name__})"
        return True, "ok"

    def models(self) -> List[ModelSpec]:
        """Selectable models exposed by this engine."""
        return []

    def default_model(self) -> Optional[str]:
        models = self.models()
        if not models:
            return None
        ranked = sorted(models, key=lambda m: m.max_sdr, reverse=True)
        return ranked[0].id

    # -- separation --------------------------------------------------------
    @abc.abstractmethod
    def separate(self, request: SeparationRequest, model_id: Optional[str] = None) -> SeparationResult:
        ...

    def describe(self) -> Dict:
        available, reason = self.probe()
        return {
            "name": self.name,
            "label": self.label,
            "available": available,
            "reason": reason,
            "requires": list(self.requires),
            "models": [
                {
                    "id": m.id,
                    "arch": m.arch,
                    "friendly_name": m.friendly_name,
                    "stems": list(m.stems),
                    "size_mb": m.size_mb,
                    "sdr": m.sdr,
                    "license": m.license,
                    "source": m.source,
                    "notes": m.notes,
                }
                for m in self.models()
            ],
        }


def stem_alias(name: str) -> str:
    """Map user facing / upstream stem names to our canonical identifiers."""
    n = name.strip().lower().replace("-", "_").replace(" ", "_")
    table = {
        "vocal": "vocals",
        "vocals": "vocals",
        "voice": "vocals",
        "人声": "vocals",
        "accompaniment": "instrumental",
        "instrumental": "instrumental",
        "inst": "instrumental",
        "no_vocals": "instrumental",
        "伴奏": "instrumental",
        "music": "instrumental",
        "drum": "drums",
        "drums": "drums",
        "鼓": "drums",
        "bass": "bass",
        "贝斯": "bass",
        "other": "other",
        "piano": "piano",
        "guitar": "guitar",
        "lead_vocal": "lead_vocals",
        "lead_vocals": "lead_vocals",
        "backing_vocal": "backing_vocals",
        "backing_vocals": "backing_vocals",
    }
    return table.get(n, n)


def normalise_stems(stems: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for s in stems:
        alias = stem_alias(s)
        if alias not in out:
            out.append(alias)
    return tuple(out)
