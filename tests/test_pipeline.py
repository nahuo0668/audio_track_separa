"""End-to-end pipeline tests (file in -> stems out)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from audio_track_separa.audio import io as audio_io
from audio_track_separa.engines.registry import get_registry, resolve_target
from audio_track_separa.pipeline.separator import SeparationRunner, SeparationSpec


@pytest.fixture()
def mix_file(tmp_path, smooth_mix):
    path = tmp_path / "mix.wav"
    audio_io.save(path, smooth_mix[0], 44100)
    return path


def test_writes_stems_and_metadata(mix_file, tmp_path):
    out_dir = tmp_path / "out"
    spec = SeparationSpec(input_path=str(mix_file), output_dir=str(out_dir),
                          engine="classical", model="classical_center",
                          postprocess={"normalise": "none"})
    out = SeparationRunner().run(spec)
    assert set(out.stems) == {"vocals", "instrumental"}
    for path in out.stems.values():
        assert Path(path).exists() and Path(path).stat().st_size > 1000
    meta = json.loads((out_dir / "separation.json").read_text(encoding="utf-8"))
    assert meta["meta"]["engine"] == "classical"
    assert len(out.peaks["mix"]) == 1200


def test_preview_trims(mix_file, tmp_path):
    spec = SeparationSpec(input_path=str(mix_file), output_dir=str(tmp_path / "prev"),
                          engine="classical", model="classical_center", preview_seconds=1.5)
    out = SeparationRunner().run(spec)
    assert out.duration <= 1.6 and ".preview" in out.stems["vocals"]
    assert audio_io.probe(out.stems["vocals"]).duration <= 1.6


def test_progress_monotonic(mix_file, tmp_path):
    seen = []
    SeparationRunner(progress=lambda f, s: seen.append(f)).run(
        SeparationSpec(input_path=str(mix_file), output_dir=str(tmp_path / "p"),
                       engine="classical", model="classical_center"))
    assert seen and seen[-1] == pytest.approx(1.0)
    assert all(b >= a - 1e-9 for a, b in zip(seen, seen[1:]))


def test_cancellation(mix_file, tmp_path):
    state = {"n": 0}

    def cancel() -> bool:
        state["n"] += 1
        return state["n"] > 3

    spec = SeparationSpec(input_path=str(mix_file), output_dir=str(tmp_path / "c"),
                          engine="classical", model="classical_center",
                          overrides={"chunk_seconds": 1.0, "overlap_seconds": 0.2})
    with pytest.raises(RuntimeError):
        SeparationRunner(should_cancel=cancel).run(spec)


def test_auto_target_is_classical_when_no_ai():
    reg = get_registry()
    target = resolve_target(engine="auto")
    if not reg.status("demucs")[0] and not reg.status("audio-separator")[0]:
        assert target.engine == "classical"


def test_unknown_engine_raises():
    with pytest.raises(KeyError):
        resolve_target(engine="does-not-exist")


def test_presets_differ():
    fast = resolve_target("classical", "classical_center", preset="fast")
    high = resolve_target("classical", "classical_center", preset="high")
    assert high.params["mask_power"] > fast.params["mask_power"]


def test_missing_engine_falls_back_instead_of_failing(mix_file, tmp_path, monkeypatch):
    """A broken AI runtime must degrade to the built-in engine, not fail the job."""
    reg = get_registry()
    monkeypatch.setattr(
        reg, "status",
        lambda name: (False, "缺少 demucs 运行时") if name == "demucs" else (True, "ok"),
    )
    out = SeparationRunner().run(
        SeparationSpec(input_path=str(mix_file), output_dir=str(tmp_path / "fb"),
                       engine="demucs", preset="fast")
    )
    assert out.engine == "classical"
    assert out.meta["fallback"]["from"] == "demucs"
    assert set(out.stems) == {"vocals", "instrumental"}
    assert any("回退" in line for line in out.log)


def test_engine_crash_mid_job_falls_back(mix_file, tmp_path, monkeypatch):
    """Runtime errors (OOM / missing weights) also degrade gracefully."""
    from audio_track_separa.engines.demucs_engine import DemucsEngine

    reg = get_registry()
    monkeypatch.setattr(reg, "status", lambda name: (True, "ok"))
    monkeypatch.setattr(
        DemucsEngine, "separate",
        lambda self, request, model_id=None: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    out = SeparationRunner().run(
        SeparationSpec(input_path=str(mix_file), output_dir=str(tmp_path / "crash"),
                       engine="demucs", preset="fast")
    )
    assert out.engine == "classical"
    assert "CUDA out of memory" in out.meta["fallback"]["reason"]
    assert set(out.stems) == {"vocals", "instrumental"}


def test_flac_output(mix_file, tmp_path):
    out = SeparationRunner().run(SeparationSpec(
        input_path=str(mix_file), output_dir=str(tmp_path / "flac"),
        engine="classical", model="classical_center", output_format="flac", preview_seconds=1.0))
    assert out.stems["vocals"].endswith(".flac")


def test_ensemble_two_models(mix_file, tmp_path):
    """Ensembling the classical engine with itself must still work."""
    spec = SeparationSpec(
        input_path=str(mix_file), output_dir=str(tmp_path / "ens"),
        engine="classical", model="classical_center", preview_seconds=1.0,
        ensemble_models=[("classical", "classical_karaoke")],
        ensemble_algorithm="avg_wave",
    )
    out = SeparationRunner().run(spec)
    assert set(out.stems) == {"vocals", "instrumental"}
    assert "+" in out.model
