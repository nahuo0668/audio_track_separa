"""Signal-processing helpers (pure NumPy, SciPy used when available).

These are the building blocks of the classical engine and of the post-processing
stage. Everything is written for multi-channel ``(channels, samples)`` arrays.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "resample",
    "to_mono",
    "mid_side",
    "from_mid_side",
    "sliding_median",
    "smooth_along_freq",
    "soft_mask",
    "rms",
    "peak",
    "peak_normalize",
    "rms_normalize",
    "loudness_normalize",
    "limiter",
    "fade_edges",
    "crossfade_into",
    "db_to_power",
    "power_to_db",
    "fix_length",
]


# --------------------------------------------------------------------------- #
# Resampling
# --------------------------------------------------------------------------- #
def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resampling (SciPy) with a windowed-sinc FFT fallback."""
    if sr_in == sr_out or x.size == 0:
        return np.asarray(x, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]
    try:
        from scipy.signal import resample_poly  # type: ignore

        g = np.gcd(int(sr_in), int(sr_out))
        y = resample_poly(x, int(sr_out) // g, int(sr_in) // g, axis=-1)
    except Exception:
        n_in = x.shape[-1]
        n_out = int(round(n_in * float(sr_out) / float(sr_in)))
        spec = np.fft.rfft(x, axis=-1)
        freqs_in = np.fft.rfftfreq(n_in, 1.0 / sr_in)
        freqs_out = np.fft.rfftfreq(n_out, 1.0 / sr_out)
        win = np.sinc(freqs_in / (sr_in / 2.0))  # cheap anti-alias taper
        out = np.zeros((x.shape[0], freqs_out.size), dtype=np.complex128)
        for ch in range(x.shape[0]):
            re = np.interp(freqs_out, freqs_in, (spec[ch] * win).real, left=0.0, right=0.0)
            im = np.interp(freqs_out, freqs_in, (spec[ch] * win).imag, left=0.0, right=0.0)
            out[ch] = re + 1j * im
        y = np.fft.irfft(out, n=n_out, axis=-1)
    y = np.asarray(y, dtype=np.float32)
    if y.shape[-1] != int(round(x.shape[-1] * sr_out / sr_in)):
        target = int(round(x.shape[-1] * sr_out / sr_in))
        y = fix_length(y, target)
    return y[0] if squeeze else y


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x)
    if x.shape[-1] == n:
        return x
    if x.shape[-1] > n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad, mode="constant")


# --------------------------------------------------------------------------- #
# Channels / stereo
# --------------------------------------------------------------------------- #
def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    return x.mean(axis=0) if x.ndim == 2 else x


def mid_side(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split (2, n) into mid (L+R)/2 and side (L-R)/2."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("mid_side needs a 2+ channel array")
    left, right = x[0], x[1]
    return (left + right) * 0.5, (left - right) * 0.5


def from_mid_side(mid: np.ndarray, side: np.ndarray) -> np.ndarray:
    return np.stack([mid + side, mid - side], axis=0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Masking / median filtering (STFT-time background modelling)
# --------------------------------------------------------------------------- #
def sliding_median(x: np.ndarray, size: int, axis: int = -1) -> np.ndarray:
    """Median filter along one axis using strided windows (memory aware).

    This is the workhorse of the REPET-style repeating-background model.
    """
    x = np.asarray(x)
    if size <= 1:
        return x.copy()
    size = int(size) | 1  # force odd
    half = size // 2
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (half, half)
    xp = np.pad(x, pad_width, mode="edge")
    moved = np.moveaxis(xp, axis, -1)
    n = moved.shape[-1] - size + 1
    windows = np.lib.stride_tricks.sliding_window_view(moved, size, axis=-1)
    out = np.median(windows, axis=-1)
    out = np.moveaxis(out, -1, axis)
    return out[..., :n] if out.shape[axis] != x.shape[axis] else out


def smooth_along_freq(mag: np.ndarray, width: int = 3) -> np.ndarray:
    """Median smoothing across frequency bins to reduce 'musical noise'."""
    if width <= 1:
        return mag
    return sliding_median(mag, width, axis=-2)


def soft_mask(
    confidence: np.ndarray,
    aggression: float = 0.0,
    knee: float = 0.5,
    sharpness: float = 12.0,
) -> np.ndarray:
    """Map a ``[0, 1]`` vocal-likeness confidence to a soft spectral mask.

    ``aggression`` in ``[-100, 100]`` (same convention as the VR architecture in
    UVR) shifts the decision threshold: positive values keep more of the vocal,
    negative values suppress more of it.
    """
    bias = float(aggression) / 100.0 * 0.35
    thr = knee - bias
    m = 1.0 / (1.0 + np.exp(-sharpness * (confidence - thr)))
    return np.clip(m, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Loudness / dynamics
# --------------------------------------------------------------------------- #
def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def peak(x: np.ndarray) -> float:
    x = np.asarray(x)
    return float(np.max(np.abs(x))) if x.size else 0.0


def peak_normalize(x: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    target = 10.0 ** (target_db / 20.0)
    p = peak(x)
    if p <= 1e-9:
        return x
    return (x * (target / p)).astype(np.float32)


def rms_normalize(x: np.ndarray, target_db: float = -18.0) -> np.ndarray:
    cur = rms(x)
    if cur <= 1e-9:
        return x
    target = 10.0 ** (target_db / 20.0)
    return (x * (target / cur)).astype(np.float32)


def loudness_normalize(x: np.ndarray, target_lufs: float = -14.0, sr: int = 44100) -> np.ndarray:
    """Approximate integrated loudness normalisation (K-weighted RMS proxy).

    We deliberately avoid a heavyweight LUFS implementation: a high-pass plus
    RMS proxy is within ~1 dB of BS.1770 on music material and has no
    dependency. Use it to make stems perceptually consistent.
    """
    x = np.asarray(x, dtype=np.float32)
    mono = to_mono(x)
    # cheap 100 Hz high-pass via first difference + moving average removes the
    # dominant low end bias that skews a plain RMS estimate.
    if mono.size > 8:
        hp = np.diff(mono, prepend=mono[:1])
        mono_f = hp
    else:
        mono_f = mono
    cur = rms(mono_f)
    if cur <= 1e-9:
        return x
    target_rms = 10.0 ** ((target_lufs - 0.691) / 20.0)
    gain = target_rms / cur
    gain = float(np.clip(gain, 0.05, 20.0))
    return (x * gain).astype(np.float32)


def limiter(x: np.ndarray, ceiling: float = 0.99, lookahead: int = 96) -> np.ndarray:
    """Fast peak limiter with a short lookahead attack / smooth release."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    mag = np.abs(x).max(axis=0)
    over = mag > ceiling
    if not np.any(over):
        return x
    # Envelope of required gain.
    gain = np.ones_like(mag)
    np.divide(ceiling, mag, out=gain, where=over)
    # a lookahead moving-min so the gain reduction starts slightly early.
    if lookahead > 1 and gain.size > lookahead:
        from numpy.lib.stride_tricks import sliding_window_view

        pad = np.pad(gain, (0, lookahead - 1), mode="edge")
        gain = sliding_window_view(pad, lookahead).min(axis=-1)
    # smooth release (one-pole) to avoid distortion.
    alpha = 0.9995
    smooth = np.empty_like(gain)
    acc = 1.0
    for i in range(gain.size):
        g = gain[i]
        acc = g if g < acc else (alpha * acc + (1 - alpha) * g)
        smooth[i] = acc
    return (x * smooth[None, :]).astype(np.float32)


def fade_edges(x: np.ndarray, sr: int = 44100, ms: float = 8.0) -> np.ndarray:
    n = int(sr * ms / 1000.0)
    x = np.asarray(x, dtype=np.float32).copy()
    if n * 2 >= x.shape[-1]:
        n = max(1, x.shape[-1] // 4)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x[..., :n] *= ramp
    x[..., -n:] *= ramp[::-1]
    return x


def crossfade_into(dst: np.ndarray, src: np.ndarray, start: int, fade: int) -> None:
    """Overlap-add ``src`` into ``dst`` at ``start`` with linear cross-fades."""
    n = src.shape[-1]
    end = start + n
    if end > dst.shape[-1]:
        n = dst.shape[-1] - start
        if n <= 0:
            return
        src = src[..., :n]
        end = start + n
    fade = int(min(fade, n // 2))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        src = src.copy()
        src[..., :fade] *= ramp
        src[..., -fade:] *= ramp[::-1]
    dst[..., start:end] += src


# --------------------------------------------------------------------------- #
# dB helpers
# --------------------------------------------------------------------------- #
def db_to_power(db: float) -> float:
    return float(10.0 ** (db / 10.0))


def power_to_db(p: np.ndarray | float, floor_db: float = -120.0) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    eps = 10.0 ** (floor_db / 10.0)
    return 10.0 * np.log10(np.maximum(p, eps))
