"""STFT / iSTFT correctness and utility tests."""
from __future__ import annotations

import numpy as np
import pytest

from audio_track_separa.audio import stft as S


@pytest.mark.parametrize("n_fft,hop", [(2048, 512), (4096, 1024), (1024, 256)])
@pytest.mark.parametrize("channels,n", [(1, 40000), (2, 44100 * 2), (2, 5001)])
def test_roundtrip_exact(n_fft, hop, channels, n):
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((channels, n)) * 0.2).astype(np.float32)
    spec = S.stft(x, n_fft=n_fft, hop=hop)
    y = S.istft(spec, n_fft=n_fft, hop=hop, length=n)
    assert y.shape == x.shape
    assert np.max(np.abs(x - y)) < 1e-5


def test_short_signal():
    x = np.zeros((2, 100), dtype=np.float32)
    x[:, 42] = 1.0
    y = S.istft(S.stft(x, n_fft=4096, hop=1024), n_fft=4096, hop=1024, length=100)
    assert y.shape == (2, 100) and np.max(np.abs(x - y)) < 1e-5


def test_peak_envelope(smooth_mix):
    env = S.peak_envelope(smooth_mix[0], 400)
    assert len(env) == 400 and max(env) <= 1.0 and min(env) >= 0.0


def test_peak_envelope_short():
    assert len(S.peak_envelope(np.zeros((2, 10), dtype=np.float32), 64)) == 64


def test_istft_rejects_bad_bins():
    with pytest.raises(ValueError):
        S.istft(np.zeros((2, 100, 10), dtype=np.complex64), n_fft=4096, hop=1024)
