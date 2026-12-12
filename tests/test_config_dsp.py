"""Configuration, audio I/O and DSP helper tests."""
from __future__ import annotations

import numpy as np
import pytest

from audio_track_separa import config
from audio_track_separa.audio import dsp, io as audio_io


def test_settings_dirs_exist():
    s = config.get_settings()
    assert s.data_dir.exists() and s.uploads_dir.exists() and s.outputs_dir.exists()


def test_detect_device_shape():
    info = config.detect_device()
    assert info["device"] in {"cpu", "cuda", "mps", "directml"}
    assert isinstance(info["notes"], list)


def test_wav_roundtrip(tmp_path):
    sr = 44100
    x = (np.random.default_rng(0).standard_normal((2, sr)) * 0.1).astype(np.float32)
    path = tmp_path / "t.wav"
    audio_io.save(path, x, sr)
    y = audio_io.load(path, sr=sr)
    assert y.shape == x.shape
    assert np.max(np.abs(x - y)) < 1e-4
    info = audio_io.probe(path)
    assert abs(info.duration - 1.0) < 0.05 and info.channels == 2


def test_mono_to_stereo(tmp_path):
    sr = 44100
    mono = np.zeros((1, sr), dtype=np.float32)
    mono[0, 100] = 0.5
    path = tmp_path / "m.wav"
    audio_io.save(path, mono, sr)
    assert audio_io.load(path, sr=sr, channels=2).shape == (2, sr)


def test_resample_length():
    x = np.zeros((2, 1000), dtype=np.float32)
    assert abs(dsp.resample(x, 44100, 22050).shape[-1] - 500) <= 2


def test_sliding_median_shape():
    x = np.random.default_rng(1).standard_normal((5, 100)).astype(np.float32)
    assert dsp.sliding_median(x, 7, axis=-1).shape == x.shape


def test_soft_mask_monotonic():
    conf = np.linspace(0, 1, 11, dtype=np.float32)
    mask = dsp.soft_mask(conf, aggression=0)
    assert mask[0] < mask[-1] and 0 <= mask.min() and mask.max() <= 1


def test_limiter_limits():
    x = np.ones((2, 1000), dtype=np.float32) * 2.0
    assert np.max(np.abs(dsp.limiter(x, ceiling=0.9))) <= 0.95


def test_loudness_normalize_boosts():
    x = (np.random.default_rng(2).standard_normal((2, 4000)) * 0.01).astype(np.float32)
    y = dsp.loudness_normalize(x, target_lufs=-14, sr=44100)
    assert np.isfinite(y).all() and dsp.rms(y) > dsp.rms(x)


def test_mid_side_roundtrip():
    x = np.random.default_rng(3).standard_normal((2, 100)).astype(np.float32)
    mid, side = dsp.mid_side(x)
    assert np.allclose(dsp.from_mid_side(mid, side), x, atol=1e-6)
