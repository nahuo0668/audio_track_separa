"""Classical engine: quality, invariants, chunk consistency, variants."""
from __future__ import annotations

import numpy as np
import pytest

from audio_track_separa.engines.base import SeparationRequest
from audio_track_separa.engines.classical import ClassicalEngine
from metrics import sdr


def _run(audio, params=None, model="classical_center", stems=("vocals", "instrumental")):
    return ClassicalEngine().separate(
        SeparationRequest(audio=audio, sample_rate=44100, stems=stems, params=params or {}),
        model,
    )


def test_separation_beats_mixture(smooth_mix):
    mix, ref_v, ref_i = smooth_mix
    res = _run(mix)
    v, i = res.stems["vocals"], res.stems["instrumental"]
    assert sdr(v, ref_v) > 3.0, sdr(v, ref_v)
    assert sdr(i, ref_i) > 0.0, sdr(i, ref_i)
    assert sdr(v, ref_v) > sdr(mix, ref_v) + 3.0


def test_reconstruction_exact(smooth_mix):
    mix, _, _ = smooth_mix
    res = _run(mix)
    assert np.max(np.abs(res.stems["vocals"] + res.stems["instrumental"] - mix)) < 1e-4


def test_shapes_and_dtype(smooth_mix):
    mix, _, _ = smooth_mix
    for audio in _run(mix).stems.values():
        assert audio.shape == mix.shape and audio.dtype == np.float32
        assert np.isfinite(audio).all()


def test_aggression_monotonic(smooth_mix):
    mix, _, _ = smooth_mix
    low = _run(mix, {"aggression": -60}).stems["vocals"]
    high = _run(mix, {"aggression": 60}).stems["vocals"]
    assert np.sum(high ** 2) > np.sum(low ** 2)


def test_chunked_matches_single_pass():
    sr = 44100
    n = sr * 20
    t = np.arange(n) / sr
    vocal = (0.35 * np.sin(2 * np.pi * 261.63 * t) + 0.15 * np.sin(2 * np.pi * 523.25 * t))
    vocal = vocal * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) ** 2)
    acc = np.stack([
        0.30 * np.sin(2 * np.pi * 130.81 * t),
        0.30 * np.sin(2 * np.pi * 164.81 * t),
    ])
    long_mix = (acc + np.stack([vocal, vocal]) * 0.9).astype(np.float32)

    single = _run(long_mix, {"chunk_seconds": 10_000}).stems["vocals"]
    chunked = _run(long_mix, {"chunk_seconds": 10, "overlap_seconds": 2}).stems["vocals"]
    rel = float(np.sqrt(np.mean((single - chunked) ** 2)) / (np.sqrt(np.mean(single ** 2)) + 1e-9))
    assert rel < 0.05, rel


def test_small_chunks_are_clamped():
    """Chunks smaller than the REPET window must be widened, not corrupt output."""
    sr = 44100
    n = sr * 20
    t = np.arange(n) / sr
    mix = np.stack([0.3 * np.sin(2 * np.pi * 200 * t)] * 2).astype(np.float32)
    res = _run(mix, {"chunk_seconds": 1, "overlap_seconds": 0.5})
    assert np.max(np.abs(res.stems["vocals"] + res.stems["instrumental"] - mix)) < 1e-4


def test_karaoke_variant(smooth_mix):
    mix, _, _ = smooth_mix
    res = _run(mix, model="classical_karaoke")
    assert np.max(np.abs(res.stems["vocals"] + res.stems["instrumental"] - mix)) < 1e-4


def test_four_stem_variant(smooth_mix):
    mix, _, _ = smooth_mix
    res = _run(mix, model="classical_stems4",
               stems=("vocals", "instrumental", "drums", "bass", "other"))
    for name in ("vocals", "instrumental", "drums", "bass", "other"):
        assert res.stems[name].shape == mix.shape
    total = sum(res.stems[k] for k in ("drums", "bass", "other"))
    assert np.max(np.abs(total - res.stems["instrumental"])) < 1e-3


def test_mono_input():
    rng = np.random.default_rng(2)
    mono = (rng.standard_normal((1, 44100 * 2)) * 0.1).astype(np.float32)
    assert set(_run(mono, {"chunk_seconds": 10_000}).stems) >= {"vocals", "instrumental"}


def test_too_short_raises():
    with pytest.raises(ValueError):
        _run(np.zeros((2, 100), dtype=np.float32))
