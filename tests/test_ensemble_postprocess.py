"""Ensemble and post-processing tests."""
from __future__ import annotations

import numpy as np
import pytest

from audio_track_separa.pipeline import ensemble, postprocess


def _stems(scale: float, additive: float = 0.0, n: int = 4096) -> dict:
    rng = np.random.default_rng(0)
    base = rng.standard_normal((2, n)).astype(np.float32) * 0.1
    return {"vocals": (base * scale + additive).astype(np.float32),
            "instrumental": (base * (1 - scale)).astype(np.float32)}


def test_avg_wave():
    a, b = _stems(1.0), _stems(1.0, additive=0.1)
    out = ensemble.ensemble_stems([a, b], 44100, algorithm="avg_wave")
    assert np.allclose(out["vocals"], (a["vocals"] + b["vocals"]) / 2, atol=1e-5)


def test_weights():
    a, b = _stems(1.0), _stems(1.0, additive=1.0)
    out = ensemble.ensemble_stems([a, b], 44100, algorithm="avg_wave", weights=[0.0, 1.0])
    assert np.allclose(out["vocals"], b["vocals"], atol=1e-5)


@pytest.mark.parametrize("alg", ensemble.ALGORITHMS)
def test_every_algorithm_runs(alg):
    a, b = _stems(1.0), _stems(1.0, additive=0.2)
    out = ensemble.ensemble_stems([a, b], 44100, algorithm=alg)
    assert set(out) == {"vocals", "instrumental"}
    assert all(np.isfinite(v).all() for v in out.values())


def test_median_rejects_outlier():
    good = _stems(1.0)
    bad = {"vocals": np.full_like(good["vocals"], 5.0),
           "instrumental": np.zeros_like(good["instrumental"])}
    out = ensemble.ensemble_stems([good, bad, _stems(1.0)], 44100, algorithm="median_wave")
    assert np.allclose(out["vocals"], good["vocals"], atol=1e-6)


def test_length_mismatch():
    out = ensemble.ensemble_stems([_stems(1.0, n=4096), _stems(1.0, n=4000)], 44100)
    assert out["vocals"].shape[-1] == 4000


def test_enforce_sum():
    mix = np.random.default_rng(1).standard_normal((2, 1000)).astype(np.float32) * 0.2
    out = postprocess.enforce_sum({"vocals": mix * 0.4, "instrumental": mix * 0.1}, mix)
    assert np.allclose(out["vocals"] + out["instrumental"], mix, atol=1e-6)


def test_linked_gain_preserves_ratio():
    rng = np.random.default_rng(2)
    stems = {"vocals": rng.standard_normal((2, 1000)).astype(np.float32) * 2.0,
             "instrumental": rng.standard_normal((2, 1000)).astype(np.float32)}
    gain = postprocess.linked_gain(stems, ceiling=0.9)
    assert 0 < gain < 1
    out = {k: v * gain for k, v in stems.items()}
    assert max(float(np.abs(v).max()) for v in out.values()) <= 0.9 + 1e-6
    assert abs(stems["vocals"].std() / stems["instrumental"].std()
               - out["vocals"].std() / out["instrumental"].std()) < 1e-4


def test_default_chain_keeps_sum(smooth_mix):
    mix, _, _ = smooth_mix
    stems = {"vocals": (mix * 0.45).astype(np.float32), "instrumental": (mix * 0.4).astype(np.float32)}
    out, log = postprocess.apply_chain(stems, mix, 44100)
    assert np.max(np.abs(out["vocals"] + out["instrumental"] - mix)) < 1e-4
    assert any("enforce_sum" in line for line in log)


def test_denoise_reduces_noise(smooth_mix):
    _, ref_v, _ = smooth_mix
    noisy = ref_v + (np.random.default_rng(4).standard_normal(ref_v.shape) * 0.02).astype(np.float32)
    assert np.sum(postprocess.denoise(noisy, 44100, 0.6) ** 2) < np.sum(noisy ** 2)


def test_dereverb_runs(smooth_mix):
    _, ref_v, _ = smooth_mix
    out = postprocess.dereverb(ref_v, 44100, strength=0.5)
    assert out.shape == ref_v.shape and np.isfinite(out).all()


def test_reduce_bleed_runs(smooth_mix):
    _, ref_v, ref_i = smooth_mix
    out = postprocess.reduce_bleed(ref_i + 0.1 * ref_v, ref_v, 44100, amount=0.5)
    assert out.shape == ref_i.shape and np.isfinite(out).all()
