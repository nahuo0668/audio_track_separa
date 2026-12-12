"""Shared metric helpers for tests and tools."""
from __future__ import annotations

import numpy as np


def sdr(est: np.ndarray, ref: np.ndarray) -> float:
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[..., :n].astype(np.float64), ref[..., :n].astype(np.float64)
    if est.ndim == 1:
        est, ref = est[None], ref[None]
    vals = []
    for ch in range(min(est.shape[0], ref.shape[0])):
        num = np.sum(ref[ch] ** 2)
        den = np.sum((ref[ch] - est[ch]) ** 2) + 1e-12
        vals.append(10 * np.log10((num + 1e-12) / den))
    return float(np.mean(vals))


def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    n = min(est.shape[-1], ref.shape[-1])
    est, ref = est[..., :n].astype(np.float64), ref[..., :n].astype(np.float64)
    if est.ndim == 1:
        est, ref = est[None], ref[None]
    vals = []
    for ch in range(min(est.shape[0], ref.shape[0])):
        e = est[ch] - est[ch].mean()
        r = ref[ch] - ref[ch].mean()
        alpha = np.dot(e, r) / (np.dot(r, r) + 1e-12)
        target = alpha * r
        noise = e - target
        vals.append(10 * np.log10((np.sum(target ** 2) + 1e-12) / (np.sum(noise ** 2) + 1e-12)))
    return float(np.mean(vals))
