"""Multi-model ensemble combination.

Running two complementary models and combining the results is one of the most
reliable ways to squeeze out extra quality (a technique popularised by UVR and
``audio-separator``'s ensemble presets - see docs/RESEARCH.md).

We implement the combination algorithms ourselves in two domains:

wave domain
    ``avg_wave``    weighted mean          - robust, default
    ``median_wave`` per-sample median      - kills isolated artefacts
    ``min_wave``    energy-minimum stem    - most aggressive removal
    ``max_wave``    energy-maximum stem    - most complete capture

spectral domain (STFT magnitude combination, phase from the weighted mean)
    ``avg_fft``, ``min_fft``, ``max_fft``, ``median_fft``
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..audio import dsp
from ..audio import stft as stft_mod

__all__ = ["ALGORITHMS", "ensemble_stems"]

ALGORITHMS = (
    "avg_wave",
    "median_wave",
    "min_wave",
    "max_wave",
    "avg_fft",
    "min_fft",
    "max_fft",
    "median_fft",
)


def _weights(n: int, weights: Optional[Sequence[float]]) -> np.ndarray:
    if not weights:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(list(weights), dtype=np.float64)
        if w.size != n:
            w = np.ones(n, dtype=np.float64)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def _fix_all(arrays: List[np.ndarray], length: int, channels: int) -> List[np.ndarray]:
    out = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :]
        if a.shape[0] != channels:
            if a.shape[0] == 1:
                a = np.repeat(a, channels, axis=0)
            else:
                a = a[:channels]
        out.append(dsp.fix_length(a, length))
    return out


def _combine_wave(arrays: List[np.ndarray], w: np.ndarray, alg: str) -> np.ndarray:
    stack = np.stack(arrays, axis=0)  # (n_models, ch, samples)
    if alg == "avg_wave":
        return np.tensordot(w, stack, axes=(0, 0)).astype(np.float32)
    if alg == "median_wave":
        return np.median(stack, axis=0).astype(np.float32)
    if alg in ("min_wave", "max_wave"):
        energy = (stack.astype(np.float64) ** 2).mean(axis=(1, 2))
        idx = int(np.argmin(energy) if alg == "min_wave" else np.argmax(energy))
        return stack[idx].astype(np.float32)
    raise ValueError(f"unknown wave algorithm: {alg}")


def _combine_fft(
    arrays: List[np.ndarray], w: np.ndarray, alg: str, n_fft: int, hop: int, length: int
) -> np.ndarray:
    specs = [stft_mod.stft(a, n_fft=n_fft, hop=hop) for a in arrays]
    stack = np.stack(specs, axis=0)  # (n_models, ch, F, T)
    mags = np.abs(stack)
    weighted = np.tensordot(w, stack, axes=(0, 0))  # complex mean

    if alg == "avg_fft":
        combined = weighted
    else:
        if alg == "max_fft":
            mag = mags.max(axis=0)
        elif alg == "min_fft":
            mag = mags.min(axis=0)
        elif alg == "median_fft":
            mag = np.median(mags, axis=0)
        else:
            raise ValueError(f"unknown fft algorithm: {alg}")
        # keep the phase of the (weighted) complex mean
        phase = weighted / (np.abs(weighted) + 1e-12)
        combined = mag * phase
    return stft_mod.istft(combined, n_fft=n_fft, hop=hop, length=length)


def ensemble_stems(
    stem_sets: List[Dict[str, np.ndarray]],
    sample_rate: int,
    algorithm: str = "avg_wave",
    weights: Optional[Sequence[float]] = None,
    reference_length: Optional[int] = None,
    n_fft: int = 4096,
    hop: int = 1024,
) -> Dict[str, np.ndarray]:
    """Combine several ``{stem: audio}`` dictionaries into one.

    Only stems present in *every* input are combined; stems that appear in just
    one model are passed through unchanged.
    """
    if not stem_sets:
        raise ValueError("nothing to ensemble")
    if len(stem_sets) == 1:
        return {k: np.asarray(v, dtype=np.float32) for k, v in stem_sets[0].items()}
    if algorithm not in ALGORITHMS:
        algorithm = "avg_wave"

    common = set(stem_sets[0])
    for s in stem_sets[1:]:
        common &= set(s)
    if not common:
        raise ValueError("模型之间没有共同的可集成音轨")

    lengths = [v.shape[-1] for s in stem_sets for k, v in s.items() if k in common]
    # use the *shortest* stem so no model is zero-padded (which would bias the mix)
    length = reference_length or int(min(lengths))
    first = next(iter(s for s in stem_sets if common & set(s)))
    channels = np.asarray(first[next(iter(common))]).shape[0]
    if np.asarray(first[next(iter(common))]).ndim == 1:
        channels = 1

    w = _weights(len(stem_sets), weights)
    out: Dict[str, np.ndarray] = {}

    # pass-through stems that only exist in one model
    for k, v in stem_sets[0].items():
        if k not in common:
            out[k] = np.asarray(v, dtype=np.float32)

    for stem in sorted(common):
        arrays = _fix_all([s[stem] for s in stem_sets], length, channels)
        if algorithm.endswith("_wave"):
            out[stem] = _combine_wave(arrays, w, algorithm)
        else:
            out[stem] = _combine_fft(arrays, w, algorithm, n_fft, hop, length)

    return out
