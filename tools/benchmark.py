#!/usr/bin/env python
"""
audio_track_separa :: benchmark
===============================

Evaluate engines and quality presets on a labelled folder.

Expected layout:
    <dir>/mix.wav, <dir>/ref_vocals.wav, <dir>/ref_instrumental.wav

Example:
    python tools/benchmark.py data/demo --presets fast,balanced,high
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from audio_track_separa.audio import io as audio_io  # noqa: E402
from audio_track_separa.engines.base import SeparationRequest  # noqa: E402
from audio_track_separa.engines.registry import get_registry, resolve_target  # noqa: E402
from metrics import sdr, si_sdr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--presets", default="fast,balanced,high")
    ap.add_argument("--engines", default="classical")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    mix = audio_io.load(data_dir / "mix.wav", sr=44100)
    refs = {}
    for stem in ("vocals", "instrumental"):
        path = data_dir / f"ref_{stem}.wav"
        if path.exists():
            refs[stem] = audio_io.load(path, sr=44100)[:, : mix.shape[-1]]

    reg = get_registry()
    header = f"{'engine':<12}{'preset':<10}{'vocSDR':>9}{'instSDR':>9}{'vocSI':>8}{'recon':>10}{'time':>8}"
    print(f"data: {data_dir}  dur={mix.shape[-1] / 44100:.1f}s")
    print(header)
    print("-" * len(header))

    for eng_name in [e for e in args.engines.split(",") if e]:
        ok, reason = reg.status(eng_name)
        if not ok:
            print(f"{eng_name:<12}unavailable: {reason}")
            continue
        eng = reg.get(eng_name)
        for preset in args.presets.split(","):
            target = resolve_target(eng_name, None, preset=preset)
            out = eng.separate(SeparationRequest(audio=mix, sample_rate=44100,
                                                stems=("vocals", "instrumental"),
                                                params=target.params), target.model)
            v, i = out.stems.get("vocals"), out.stems.get("instrumental")
            vs = sdr(v, refs["vocals"]) if v is not None and "vocals" in refs else float("nan")
            ins = sdr(i, refs["instrumental"]) if i is not None and "instrumental" in refs else float("nan")
            sv = si_sdr(v, refs["vocals"]) if v is not None and "vocals" in refs else float("nan")
            rec = float(np.max(np.abs(v + i - mix))) if v is not None and i is not None else float("nan")
            print(f"{eng_name:<12}{preset:<10}{vs:>9.2f}{ins:>9.2f}{sv:>8.2f}{rec:>10.1e}{out.elapsed:>7.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
