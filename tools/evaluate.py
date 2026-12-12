"""Quality evaluation helper: SI-SDR / SDR between separated stems and references.

Usage:
    python tools/evaluate.py --est data/demo/out --ref data/demo --stems vocals,instrumental

This is also handy to benchmark engines on your own material: point ``--est`` at a
separation output folder and ``--ref`` at a folder containing ``ref_vocals.wav`` /
``ref_instrumental.wav``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio_track_separa.audio import io as audio_io  # noqa: E402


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--stems", default="vocals,instrumental")
    ap.add_argument("--sr", type=int, default=44100)
    args = ap.parse_args()

    est_dir, ref_dir = Path(args.est), Path(args.ref)
    print(f"{'stem':<14}{'SDR':>9}{'SI-SDR':>10}")
    for stem in args.stems.split(","):
        est_path = est_dir / f"{stem}.wav"
        ref_path = ref_dir / f"ref_{stem}.wav"
        if not est_path.exists() or not ref_path.exists():
            print(f"{stem:<14}{'-':>9}{'-':>10}  (missing file)")
            continue
        est = audio_io.load(est_path, sr=args.sr)
        ref = audio_io.load(ref_path, sr=args.sr)
        print(f"{stem:<14}{sdr(est, ref):>9.2f}{si_sdr(est, ref):>10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
