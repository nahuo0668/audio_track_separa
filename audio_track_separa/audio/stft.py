"""Short-time Fourier transform utilities - a self-contained NumPy implementation.

Why not librosa / torch.stft?

* the classical engine must work with nothing but NumPy installed, and
* we need a *guaranteed* perfect-reconstruction STFT/iSTFT pair because the
  separation pipeline relies on ``vocals + instrumental == mixture`` (see
  :mod:`audio_track_separa.pipeline.postprocess`).

The implementation is a standard weighted overlap-add (WOLA) design with a
periodic Hann analysis/synthesis window and a numerically computed window-sum
normalisation, which is exact for any ``hop <= n_fft / 2``.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "hann_window",
    "stft",
    "istft",
    "magnitude",
    "power",
    "peak_envelope",
    "next_pow2",
]


def hann_window(n_fft: int, periodic: bool = True) -> np.ndarray:
    """Hann window (periodic by default, matching the DFT periodic extension)."""
    if periodic:
        idx = np.arange(n_fft)
        return (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / n_fft)).astype(np.float32)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / (n_fft - 1))).astype(np.float32)


def next_pow2(n: int) -> int:
    return 1 << max(0, int(n - 1)).bit_length()


def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x[None, :], True
    if x.ndim == 2:
        return x, False
    raise ValueError(f"expected 1D or 2D audio, got shape {x.shape}")


def stft(
    x: np.ndarray,
    n_fft: int = 4096,
    hop: int = 1024,
    window: np.ndarray | None = None,
    center: bool = True,
    pad_mode: str = "reflect",
) -> np.ndarray:
    """Complex short-time Fourier transform.

    Parameters
    ----------
    x : (channels, samples) or (samples,) float array
    n_fft, hop : analysis parameters (hop = n_fft // 4 by convention here)
    center : pad ``n_fft // 2`` samples on both sides so frame centres align
        with sample indices (needed for a clean round trip).

    Returns
    -------
    spec : complex64 array of shape ``(channels, n_fft // 2 + 1, frames)``
    """
    x2, _ = _as_2d(x)
    if x2.shape[-1] == 0:
        raise ValueError("empty signal")
    if window is None:
        window = hann_window(n_fft)

    pad = n_fft // 2 if center else 0
    if pad:
        mode = pad_mode
        if mode == "reflect" and x2.shape[-1] <= pad:
            mode = "constant"
        x2 = np.pad(x2, ((0, 0), (pad, pad)), mode=mode)

    n = x2.shape[-1]
    if n < n_fft:
        x2 = np.pad(x2, ((0, 0), (0, n_fft - n)), mode="constant")
        n = n_fft

    frames = 1 + (n - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    framed = x2[:, idx] * window  # (ch, frames, n_fft)
    spec = np.fft.rfft(framed, n=n_fft, axis=-1)  # (ch, frames, bins)
    return np.ascontiguousarray(spec.transpose(0, 2, 1), dtype=np.complex64)


def istft(
    spec: np.ndarray,
    n_fft: int = 4096,
    hop: int = 1024,
    length: int | None = None,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    """Inverse STFT matching :func:`stft` (weighted overlap-add).

    ``length`` should be the original sample count; the output is trimmed to it
    when provided.
    """
    spec = np.asarray(spec)
    if spec.ndim != 3:
        raise ValueError(f"expected (channels, bins, frames), got {spec.shape}")
    if window is None:
        window = hann_window(n_fft)

    ch, n_bins, frames = spec.shape
    if n_bins != n_fft // 2 + 1:
        raise ValueError(f"spectrogram has {n_bins} bins, expected {n_fft // 2 + 1}")

    framed = np.fft.irfft(spec.transpose(0, 2, 1), n=n_fft, axis=-1)  # (ch, frames, n_fft)
    framed *= window

    out_len = n_fft + hop * (frames - 1)
    out = np.zeros((ch, out_len), dtype=np.float64)
    wsum = np.zeros(out_len, dtype=np.float64)
    win_sq = (window.astype(np.float64) ** 2)

    for t in range(frames):
        start = t * hop
        out[:, start:start + n_fft] += framed[:, t, :]
        wsum[start:start + n_fft] += win_sq

    wsum = np.where(wsum > 1e-8, wsum, 1.0)
    out /= wsum

    if center:
        pad = n_fft // 2
        out = out[:, pad:]
        if length is not None:
            out = out[:, :length]
            if out.shape[-1] < length:
                out = np.pad(out, ((0, 0), (0, length - out.shape[-1])), mode="constant")
    elif length is not None:
        if out.shape[-1] >= length:
            out = out[:, :length]
        else:
            out = np.pad(out, ((0, 0), (0, length - out.shape[-1])), mode="constant")

    return out.astype(np.float32)


def magnitude(spec: np.ndarray) -> np.ndarray:
    return np.abs(spec).astype(np.float32)


def power(spec: np.ndarray) -> np.ndarray:
    mag = np.abs(spec)
    return (mag * mag).astype(np.float32)


def peak_envelope(x: np.ndarray, n_points: int = 1600) -> list[float]:
    """Downsample an audio signal to ``n_points`` peak values in ``[0, 1]``.

    Used by the web UI to draw waveforms without shipping the whole PCM to the
    browser.
    """
    x2, _ = _as_2d(x)
    if x2.size == 0:
        return [0.0] * n_points
    mono = np.abs(x2).max(axis=0)
    n = mono.shape[0]
    if n <= n_points:
        env = np.interp(
            np.linspace(0, n - 1, n_points), np.arange(n), mono
        )
    else:
        pad = int(np.ceil(n / n_points) * n_points) - n
        if pad:
            mono = np.pad(mono, (0, pad), mode="constant")
        env = mono.reshape(-1, n_points).max(axis=0)
    peak = float(np.max(env)) or 1.0
    env = (env / peak).clip(0.0, 1.0)
    return [round(float(v), 4) for v in env]
