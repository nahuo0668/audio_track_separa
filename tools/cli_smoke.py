"""CLI smoke test (no pytest required)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(args: list[str]) -> int:
    print("\n$ ats", " ".join(args))
    res = subprocess.run([sys.executable, "-m", "audio_track_separa", *args],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", cwd=str(ROOT))
    print(((res.stdout or "") + (res.stderr or ""))[-1400:])
    return res.returncode


def main() -> int:
    for args in (["--version"], ["engines"], ["models"], ["doctor"]):
        if run(args) != 0:
            return 1
    mix = ROOT / "data" / "demo" / "mix.wav"
    if mix.exists():
        out_dir = ROOT / "data" / "_cli_out"
        if run(["separate", str(mix), "-o", str(out_dir), "--preset", "fast"]) != 0:
            return 1
        files = sorted(out_dir.glob("*.wav"))
        print("outputs:", [p.name for p in files])
        if len(files) < 2:
            return 1
        if run(["eval", "--est", str(out_dir), "--ref", str(ROOT / "data" / "demo")]) != 0:
            return 1
    print("\nCLI OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
