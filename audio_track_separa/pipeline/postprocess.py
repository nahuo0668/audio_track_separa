"""Post-processing chain applied to separated stems.

Every step is an independent, self-implemented DSP routine so the behaviours are
inspectable and can be switched on/off from the UI:

* ``enforce_sum``      - keep ``vocals + instrumental`` reconstructing the mix
                         (removes any model drift / phase discontinuity).
* ``reduce_bleed``     - spectral subtraction of residual vocal energy from the
                         accompaniment using the vocal stem as a reference
                         (a soft, energy-gated version of the classic idea).
* ``denoise``          - spectral-gate noise reduction of the vocal stem.
* ``dereverb``         - single-channel spectral-subtraction de-reverberation.
* ``normalise``        - peak / loudness alignment + a smooth limiter.

The techniques are well documented in the literature (spectral subtraction:
Boll 1979, Berouti 1979; de-reverberation by spectral subtraction: Lebart 2001;
Wiener-style soft masking as in every modern separator).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..audio import dsp
from ..audio import stft as stft_mod

__all__ = [
    "enforce_sum",
    "reduce_bleed",
    "denoise",
    "dereverb",
    "normalise",
    "apply_chain",
]


def _ensure_stereo(x: np.ndarray, channels: int) -> np.ndarray:
    if x.ndim == 1:
        x = x[None, :]
    if x.shape[0] == channels:
        return x
    if channels == 1:
        return x.mean(axis=0, keepdims=True)
    if x.shape[0] == 1:
        return np.repeat(x, channels, axis=0)
    return x[:channels]


def enforce_sum(
    stems: Dict[str, np.ndarray], mix: np.ndarray, primary: str = "vocals", secondary: str = "instrumental"
) -> Dict[str, np.ndarray]:
    """Make ``primary + secondary == mix`` exactly (secondary is the residual)."""
    if primary not in stems or secondary not in stems:
        return stems
    n = mix.shape[-1]
    prim = dsp.fix_length(stems[primary], n)
    if prim.shape[0] != mix.shape[0]:
        prim = _ensure_stereo(prim, mix.shape[0])
    out = dict(stems)
    out[primary] = prim.astype(np.float32)
    out[secondary] = (mix - prim).astype(np.float32)
    return out


def reduce_bleed(
    instrumental: np.ndarray,
    vocals: np.ndarray,
    sr: int,
    amount: float = 0.35,
    n_fft: int = 4096,
    hop: int = 1024,
) -> np.ndarray:
    """Attenuate vocal leakage in the accompaniment.

    We compute a per-bin vocal energy envelope and subtract ``amount`` of it from
    the accompaniment magnitude, keeping the accompaniment phase. Gated so that
    bins without vocal energy are untouched (avoids hollowing out the mix).
    """
    if amount <= 0:
        return instrumental
    n = instrumental.shape[-1]
    ch = instrumental.shape[0]
    vocals = _ensure_stereo(dsp.fix_length(vocals, n), ch)

    si = stft_mod.stft(instrumental, n_fft=n_fft, hop=hop)
    sv = stft_mod.stft(vocals, n_fft=n_fft, hop=hop)
    mag_i = np.abs(si).mean(axis=0)
    mag_v = np.abs(sv).mean(axis=0)

    # Gate: only subtract where the vocal is actually loud relative to the mix,
    # and smooth over time so the gate does not chatter.
    rel = mag_v / (mag_i + mag_v + 1e-8)
    gate = np.clip((rel - 0.15) / 0.35, 0.0, 1.0)
    gate = dsp.sliding_median(gate, 5, axis=-1)

    reduction = np.clip(amount * gate * mag_v, 0.0, 0.9 * mag_i)
    scale = (mag_i - reduction) / (mag_i + 1e-8)
    out = stft_mod.istft(si * scale[None], n_fft=n_fft, hop=hop, length=n)
    return out.astype(np.float32)


def denoise(
    vocals: np.ndarray,
    sr: int,
    strength: float = 0.4,
    n_fft: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Spectral-gate denoiser (Boll / Berouti style over-subtraction)."""
    if strength <= 0:
        return vocals
    n = vocals.shape[-1]
    spec = stft_mod.stft(vocals, n_fft=n_fft, hop=hop)
    mag = np.abs(spec).mean(axis=0)
    # noise floor estimate: quiet 15th percentile of each frequency bin
    floor = np.percentile(mag, 15, axis=-1, keepdims=True)
    over = float(np.clip(strength, 0.0, 1.0)) * 2.0
    clean = mag - over * floor
    gain = np.clip(clean / (mag + 1e-9), 0.06, 1.0)
    gain = dsp.sliding_median(gain, 3, axis=-1)
    out = stft_mod.istft(spec * gain[None], n_fft=n_fft, hop=hop, length=n)
    return out.astype(np.float32)


def dereverb(
    vocals: np.ndarray,
    sr: int,
    strength: float = 0.3,
    tau_ms: float = 120.0,
    n_fft: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Light de-reverberation via spectral subtraction of a decaying envelope."""
    if strength <= 0:
        return vocals
    n = vocals.shape[-1]
    spec = stft_mod.stft(vocals, n_fft=n_fft, hop=hop)
    mag = np.abs(spec).mean(axis=0)
    alpha = float(np.exp(-hop / max(1.0, sr * tau_ms / 1000.0)))

    # Causal exponential-decay envelope per bin = estimate of the reverb tail.
    env = np.empty_like(mag)
    acc = np.zeros(mag.shape[0], dtype=np.float32)
    for t in range(mag.shape[-1]):
        acc = np.maximum(mag[:, t], alpha * acc)
        env[:, t] = acc
    # Shift by a few frames so the direct sound is not subtracted.
    shift = max(1, int(30e-3 * sr / hop))
    env = np.roll(env, shift, axis=-1)

    remove = np.clip(strength * env, 0.0, 0.85 * mag)
    gain = (mag - remove) / (mag + 1e-8)
    gain = np.clip(gain, 0.0, 1.0)
    out = stft_mod.istft(spec * gain[None], n_fft=n_fft, hop=hop, length=n)
    return out.astype(np.float32)


def normalise(
    stems: Dict[str, np.ndarray],
    sr: int,
    mode: str = "peak",
    target_peak_db: float = -1.0,
    target_lufs: float = -14.0,
    limiter_ceiling: float = 0.985,
) -> Dict[str, np.ndarray]:
    """Per-stem normalisation.

    NOTE: per-stem gains do **not** preserve ``vocals + instrumental == mix``.
    The default chain therefore uses the linked gain path in :func:`apply_chain`.
    """
    out: Dict[str, np.ndarray] = {}
    for name, audio in stems.items():
        x = np.asarray(audio, dtype=np.float32)
        if mode == "loudness":
            x = dsp.loudness_normalize(x, target_lufs=target_lufs, sr=sr)
        elif mode == "peak":
            peak = dsp.peak(x)
            if peak > 1e-6:
                target = 10.0 ** (target_peak_db / 20.0)
                if peak < target:
                    x = (x * (target / peak)).astype(np.float32)
        out[name] = dsp.limiter(x, ceiling=limiter_ceiling)
    return out


def linked_gain(
    stems: Dict[str, np.ndarray],
    ceiling: float = 0.985,
    names: tuple[str, ...] = ("vocals", "instrumental"),
) -> float:
    """A single attenuation gain that keeps every stem below ``ceiling``.

    Applied to the whole stem set it preserves the summing property (all stems
    are scaled by the same factor), which per-stem normalisation would destroy.
    """
    peak = 0.0
    for name in names:
        if name in stems:
            peak = max(peak, dsp.peak(stems[name]))
    if peak <= ceiling or peak <= 1e-9:
        return 1.0
    return float(ceiling / peak)


def apply_chain(
    stems: Dict[str, np.ndarray],
    mix: Optional[np.ndarray],
    sr: int,
    options: Optional[Dict] = None,
) -> tuple[Dict[str, np.ndarray], List[str]]:
    """Apply the enabled post-processing steps in a sensible order.

    Default chain keeps the *sum invariant* ``vocals + instrumental == mix``:
    optional per-stem cleanup -> enforce_sum -> one shared attenuation gain so
    nothing clips. Choosing ``normalise="peak"`` or ``"loudness"`` knowingly
    breaks the invariant in exchange for loudness matched stems.
    """
    opts = {
        "enforce_sum": True,
        "denoise": 0.0,
        "dereverb": 0.0,
        "reduce_bleed": 0.0,
        "normalise": "peak_linked",
        "target_peak_db": -1.0,
        "target_lufs": -14.0,
        "ceiling": 0.985,
    }
    if options:
        opts.update({k: v for k, v in options.items() if v is not None})

    log: List[str] = []
    out = {k: np.asarray(v, dtype=np.float32) for k, v in stems.items()}

    if opts["denoise"] and "vocals" in out:
        out["vocals"] = denoise(out["vocals"], sr, float(opts["denoise"]))
        log.append(f"denoise vocals strength={opts['denoise']}")
    if opts["dereverb"] and "vocals" in out:
        out["vocals"] = dereverb(out["vocals"], sr, float(opts["dereverb"]))
        log.append(f"dereverb vocals strength={opts['dereverb']}")
    if opts["reduce_bleed"] and "instrumental" in out and "vocals" in out:
        out["instrumental"] = reduce_bleed(
            out["instrumental"], out["vocals"], sr, float(opts["reduce_bleed"])
        )
        log.append(f"reduce_bleed instrumental amount={opts['reduce_bleed']}")

    if opts["enforce_sum"] and mix is not None and "vocals" in out and "instrumental" in out:
        out = enforce_sum(out, mix)
        log.append("enforce_sum (vocals + instrumental == mix)")

    mode = str(opts["normalise"]).lower()
    ceiling = float(opts["ceiling"])
    if mode in ("peak_linked", "linked", "safe"):
        gain = linked_gain(out, ceiling=ceiling)
        if gain < 1.0:
            out = {k: (np.asarray(v, dtype=np.float32) * gain).astype(np.float32) for k, v in out.items()}
            log.append(f"peak_linked shared gain={gain:.3f}（保持两轨相加=原曲）")
        else:
            log.append("peak_linked: 无需衰减（无削波风险）")
    elif mode in ("peak", "loudness"):
        out = normalise(
            out, sr, mode=mode,
            target_peak_db=float(opts["target_peak_db"]),
            target_lufs=float(opts["target_lufs"]),
            limiter_ceiling=ceiling,
        )
        log.append(f"normalise mode={mode}（注意：逐轨增益会破坏两轨相加=原曲）")
    else:
        log.append("normalise disabled")

    return out, log
