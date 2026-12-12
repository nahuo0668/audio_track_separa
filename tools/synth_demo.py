"""Generate a synthetic stereo "song" for demos and tests.

The mix contains a centred vocal-ish signal (vibrato sine + harmonics + noise
bursts, panned dead centre) and a wide accompaniment (chords panned left/right,
a kick and hats), which is exactly the situation the classical engine targets.

Usage:  python tools/synth_demo.py [out_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio_track_separa.audio import io as audio_io  # noqa: E402

SR = 44100


def _env(n: int, sr: int, attack=0.01, release=0.08, sustain=0.7) -> np.ndarray:
    a = max(1, int(attack * sr))
    r = max(1, int(release * sr))
    e = np.full(n, sustain, dtype=np.float32)
    e[:a] = np.linspace(0, sustain, a)
    e[-r:] = np.linspace(sustain, 0, r)
    return e


def _vibrato_note(freq: float, dur: float, sr: int, vib_hz=5.5, depth=0.012) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    f = freq * (1.0 + depth * np.sin(2 * np.pi * vib_hz * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    sig = np.sin(phase) + 0.45 * np.sin(2 * phase) + 0.22 * np.sin(3 * phase) + 0.1 * np.sin(4 * phase)
    return (sig * _env(len(t), sr, 0.02, 0.12, 0.8)).astype(np.float32)


def make_vocal(dur: float, sr: int) -> np.ndarray:
    n = int(dur * sr)
    out = np.zeros(n, dtype=np.float32)
    notes = [(0.0, 1.0, 261.63), (1.0, 0.6, 293.66), (1.7, 0.9, 329.63),
             (2.8, 0.8, 261.63), (3.7, 0.5, 349.23), (4.3, 1.2, 392.00),
             (5.7, 0.7, 329.63), (6.5, 1.0, 293.66), (7.6, 0.9, 261.63),
             (8.6, 1.3, 392.00), (10.0, 1.8, 440.00)]
    for start, length, f in notes:
        s = int(start * sr)
        if s >= n:
            continue
        seg = _vibrato_note(f, length, sr)
        e = min(n, s + len(seg))
        out[s:e] += seg[: e - s]
    # light sibilance / breath noise bursts to exercise the denoiser
    rng = np.random.default_rng(7)
    for start in (0.9, 2.7, 4.2, 6.4, 8.5, 10.4):
        s = int(start * sr)
        ln = int(0.06 * sr)
        if s + ln < n:
            out[s:s + ln] += (rng.standard_normal(ln).astype(np.float32) * 0.06)
    # a touch of reverb (simple feedback delay) so dereverb has something to do
    delay = int(0.09 * sr)
    tail = np.zeros_like(out)
    tail[delay:] = out[:-delay] * 0.22
    out = out + tail
    return out / (np.max(np.abs(out)) + 1e-9) * 0.8


def make_accompaniment(dur: float, sr: int) -> np.ndarray:
    n = int(dur * sr)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    # chord pad panned wide
    chords = [
        (0.0, 2.8, [130.81, 196.00, 246.94]),
        (2.8, 2.9, [146.83, 220.00, 293.66]),
        (5.7, 2.9, [164.81, 246.94, 329.63]),
        (8.6, 3.4, [130.81, 196.00, 261.63]),
    ]
    t_all = np.arange(n) / sr
    for start, length, freqs in chords:
        s, e = int(start * sr), min(n, int((start + length) * sr))
        seg_t = t_all[s:e]
        env = _env(e - s, sr, 0.15, 0.4, 0.55)
        for i, f in enumerate(freqs):
            wob = 1.0 + 0.25 * np.sin(2 * np.pi * 0.3 * seg_t + i)
            tone = np.sin(2 * np.pi * f * seg_t) * wob
            pan = 0.25 + 0.5 * (i / max(1, len(freqs) - 1))
            left[s:e] += (tone * (1.0 - pan) * env).astype(np.float32)
            right[s:e] += (tone * pan * env).astype(np.float32)

    # kick pattern (hard panned slightly right) + hats (left)
    rng = np.random.default_rng(3)
    for bar in range(int(dur / 0.5)):
        s = int(bar * 0.5 * sr)
        if bar % 2 == 0 and s < n:
            ln = int(0.18 * sr)
            e = min(n, s + ln)
            tt = np.arange(e - s) / sr
            kick = np.sin(2 * np.pi * (55 + 40 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 14)
            right[s:e] += (kick * 0.55).astype(np.float32)
        if s < n:
            ln = int(0.05 * sr)
            e = min(n, s + ln)
            hat = rng.standard_normal(e - s).astype(np.float32) * np.exp(-np.arange(e - s) / (0.01 * sr))
            left[s:e] += hat * 0.12

    st = np.stack([left, right], axis=0)
    peak = np.max(np.abs(st)) + 1e-9
    return (st / peak * 0.6).astype(np.float32)


def main(out_dir: str = "data/demo") -> Path:
    dur = 12.0
    vocal = make_vocal(dur, SR)
    acc = make_accompaniment(dur, SR)
    stereo_vocal = np.stack([vocal, vocal], axis=0)
    mix = np.clip(stereo_vocal * 0.9 + acc, -1.0, 1.0)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    audio_io.save(out / "mix.wav", mix, SR)
    audio_io.save(out / "ref_vocals.wav", stereo_vocal * 0.9, SR)
    audio_io.save(out / "ref_instrumental.wav", acc, SR)
    print(f"wrote {out / 'mix.wav'}  ({mix.shape[1] / SR:.1f}s stereo)")
    return out / "mix.wav"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/demo")
