"""Engine registry and capability resolution.

The registry is the single place that knows which backends exist, whether they
are usable on this machine, and how a user facing "quality preset" maps onto a
concrete engine + model.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from .audiosep_engine import AudioSeparatorEngine
from .base import ModelSpec, SeparationEngine
from .classical import ClassicalEngine
from .demucs_engine import DemucsEngine

__all__ = [
    "EngineUnavailable",
    "get_registry",
    "list_engines",
    "resolve_device",
    "resolve_target",
    "Target",
    "QUALITY_PRESETS",
]

_ENGINE_CLASSES = (ClassicalEngine, DemucsEngine, AudioSeparatorEngine)


@dataclass(frozen=True)
class Target:
    """A concrete (engine, model) pair plus the inference parameters to use."""

    engine: str
    model: str
    params: Dict
    label: str

    def as_dict(self) -> Dict:
        return {"engine": self.engine, "model": self.model,
                "params": dict(self.params), "label": self.label}


class Registry:
    def __init__(self) -> None:
        self._engines: Dict[str, SeparationEngine] = {}
        for cls in _ENGINE_CLASSES:
            try:
                self._engines[cls.name] = cls()
            except Exception:  # pragma: no cover - defensive
                continue
        self._status: Dict[str, Tuple[bool, str]] = {}
        for name, eng in self._engines.items():
            try:
                self._status[name] = eng.probe()
            except Exception as exc:
                self._status[name] = (False, f"probe 失败: {exc}")

    # -- discovery ---------------------------------------------------------
    def engines(self) -> Dict[str, SeparationEngine]:
        return dict(self._engines)

    def get(self, name: str) -> SeparationEngine:
        if name not in self._engines:
            raise KeyError(f"未知引擎: {name}")
        return self._engines[name]

    def status(self, name: str) -> Tuple[bool, str]:
        return self._status.get(name, (False, "未知引擎"))

    def available_engines(self) -> List[str]:
        return [n for n, (ok, _) in self._status.items() if ok]

    # -- models ------------------------------------------------------------
    def all_models(self) -> List[Tuple[ModelSpec, bool, str]]:
        out: List[Tuple[ModelSpec, bool, str]] = []
        for eng in self._engines.values():
            ok, reason = self._status.get(eng.name, (False, ""))
            try:
                models = eng.models()
            except Exception:
                models = []
            for spec in models:
                out.append((spec, ok, reason))
        return out

    def find_model(self, model_id: str) -> Optional[ModelSpec]:
        for spec, _ok, _reason in self.all_models():
            if spec.id == model_id:
                return spec
        return None


_REGISTRY: Optional[Registry] = None


class EngineUnavailable(RuntimeError):
    """Raised when a requested engine exists but its runtime is not usable here.

    Callers (API / pipeline) treat this as recoverable: the pipeline falls back
    to the built-in engine instead of failing the whole job.
    """


def get_registry() -> Registry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = Registry()
    return _REGISTRY


@lru_cache(maxsize=1)
def resolve_device() -> str:
    """Best inference device for the engines (``auto`` -> cuda / mps when available)."""
    try:
        from ..config import detect_device

        return str(detect_device().get("device") or "cpu")
    except Exception:
        return "cpu"


def list_engines() -> List[Dict]:
    reg = get_registry()
    return [eng.describe() for eng in reg.engines().values()]


# --------------------------------------------------------------------------- #
# Quality presets & resolution
# --------------------------------------------------------------------------- #
#: Inference knobs per preset. These are the *shared* parameter names; every
#: engine picks the ones it understands and ignores the rest.
QUALITY_PRESETS: Dict[str, Dict] = {
    "fast": {
        "chunk_seconds": 30.0, "overlap_seconds": 1.0,
        "shifts": 1, "overlap": 0.15, "segment_size": 256,
        "aggression": 0.0, "mask_power": 1.0, "freq_smooth": 3,
        "repet_seconds": 1.6,
    },
    "balanced": {
        "chunk_seconds": 30.0, "overlap_seconds": 2.0,
        "shifts": 2, "overlap": 0.25, "segment_size": 256,
        "aggression": 0.0, "mask_power": 1.15, "freq_smooth": 3,
        "repet_seconds": 2.0,
    },
    "high": {  # default
        "chunk_seconds": 30.0, "overlap_seconds": 3.0,
        "shifts": 3, "overlap": 0.35, "segment_size": 256,
        "aggression": 0.0, "mask_power": 1.30, "freq_smooth": 3,
        "repet_seconds": 2.2,
    },
    "extreme": {
        "chunk_seconds": 30.0, "overlap_seconds": 4.0,
        "shifts": 5, "overlap": 0.5, "segment_size": 320,
        "aggression": 0.0, "mask_power": 1.40, "freq_smooth": 3,
        "repet_seconds": 2.6,
    },
}

#: Preference order used by ``engine="auto"``.
_AI_PREFERENCE = (
    ("audio-separator", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"),
    ("audio-separator", "vocals_mel_band_roformer.ckpt"),
    ("audio-separator", "UVR-MDX-NET-Inst_HQ_3.onnx"),
    ("demucs", "htdemucs_ft"),
    ("demucs", "htdemucs"),
)


def resolve_target(
    engine: str = "auto",
    model: Optional[str] = None,
    preset: str = "high",
    stems: Tuple[str, ...] = ("vocals", "instrumental"),
    overrides: Optional[Dict] = None,
) -> Target:
    """Resolve a user request into a concrete ``(engine, model, params)`` target."""
    reg = get_registry()
    params = dict(QUALITY_PRESETS.get(preset, QUALITY_PRESETS["high"]))
    if overrides:
        params.update({k: v for k, v in overrides.items() if v is not None})

    if stems and any(s not in ("vocals", "instrumental") for s in stems):
        # multi-stem requests need a model that actually predicts those stems
        need = set(stems)
        best: Optional[Tuple[ModelSpec, str]] = None
        for spec, ok, _reason in reg.all_models():
            if not ok:
                continue
            if need.issubset(set(spec.stems)) and spec.arch in ("demucs",):
                score = spec.max_sdr
                if best is None or score > best[0].max_sdr:
                    best = (spec, spec.engine)
        if best is not None:
            return Target(best[1], best[0].id, params,
                          f"{reg.get(best[1]).label} / {best[0].friendly_name}")
        if engine in ("auto", "", None):
            # fall back to the classical 4-stem approximation
            return Target("classical", "classical_stems4", params,
                          "经典 DSP 4-stem（近似）")

    if engine and engine not in ("auto", "", None):
        eng = reg.get(engine)
        ok, reason = reg.status(engine)
        if not ok:
            raise EngineUnavailable(f"引擎 '{engine}' 不可用: {reason}")
        model_id = model or eng.default_model()
        if model_id is None:
            raise EngineUnavailable(f"引擎 '{engine}' 没有可用模型")
        return Target(engine, model_id, params, f"{eng.label} / {model_id}")

    # auto: best available AI model, else the classical engine
    if model:
        spec = reg.find_model(model)
        if spec is not None:
            ok, _ = reg.status(spec.engine)
            if ok:
                return Target(spec.engine, spec.id, params,
                              f"{reg.get(spec.engine).label} / {spec.friendly_name}")

    device = resolve_device()
    preference = list(_AI_PREFERENCE)
    if device == "cpu":
        # On CPU the fine-tuned Demucs variant costs ~4x for a small gain, so
        # prefer the single-pass model and cap the shift ensemble.
        preference.sort(key=lambda item: 0 if item[1] == "htdemucs" else 1)
        params["shifts"] = 1

    for eng_name, model_id in preference:
        ok, _ = reg.status(eng_name)
        if not ok:
            continue
        eng = reg.get(eng_name)
        ids = {m.id for m in eng.models()}
        if model_id in ids:
            spec = reg.find_model(model_id)
            label = spec.friendly_name if spec else model_id
            return Target(eng_name, model_id, params, f"{eng.label} / {label}")

    classical_model = "classical_stems4" if len(stems) > 2 else "classical_center"
    return Target("classical", classical_model, params, "经典 DSP（零依赖内置引擎）")
