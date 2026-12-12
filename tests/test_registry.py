"""Registry / engine capability tests."""
from __future__ import annotations

import pytest

from audio_track_separa.engines.registry import (
    QUALITY_PRESETS,
    get_registry,
    list_engines,
    resolve_target,
)


def test_classical_always_available():
    reg = get_registry()
    ok, reason = reg.status("classical")
    assert ok, reason


def test_engines_describe_shape():
    for eng in list_engines():
        assert {"name", "label", "available", "models"} <= set(eng)
        for model in eng["models"]:
            assert {"id", "arch", "friendly_name", "stems"} <= set(model)


def test_all_models_have_unique_ids():
    reg = get_registry()
    ids = [spec.id for spec, _ok, _reason in reg.all_models()]
    assert len(ids) == len(set(ids))


def test_presets_complete():
    for name, params in QUALITY_PRESETS.items():
        assert "mask_power" in params and "repet_seconds" in params
        assert name in {"fast", "balanced", "high", "extreme"}


def test_resolve_multistem_prefers_real_model_or_classical():
    target = resolve_target(engine="auto", stems=("vocals", "drums", "bass", "other"))
    assert target.engine in {"classical", "demucs", "audio-separator"}


def test_resolve_explicit_model_by_id():
    reg = get_registry()
    spec = reg.find_model("classical_karaoke")
    assert spec is not None and spec.engine == "classical"
    target = resolve_target(engine="classical", model=spec.id)
    assert target.model == "classical_karaoke"


def test_demucs_probe_requires_demucs_runtime(monkeypatch):
    """``torch`` alone must not mark Demucs available (the 4% failure bug)."""
    import sys
    import types

    from audio_track_separa.engines.demucs_engine import DemucsEngine

    assert "demucs" in DemucsEngine.requires

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "demucs", None)  # import halts -> ImportError
    ok, reason = DemucsEngine.probe()
    assert not ok
    assert "demucs" in reason.lower()


def test_explicit_unavailable_engine_raises_clear_error(monkeypatch):
    reg = get_registry()
    monkeypatch.setattr(
        reg, "status",
        lambda name: (False, "缺少 demucs 运行时") if name == "demucs" else (True, "ok"),
    )
    with pytest.raises(RuntimeError) as exc:
        resolve_target(engine="demucs")
    assert "demucs" in str(exc.value)
