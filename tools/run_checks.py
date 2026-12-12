"""Run the full self-check bundle."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(title: str, args: list[str]) -> bool:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)
    return subprocess.run(args, cwd=str(ROOT)).returncode == 0


def main() -> int:
    ok = step("pytest", [sys.executable, "-m", "pytest", "-q", "tests"])
    if (ROOT / "data" / "demo" / "mix.wav").exists():
        ok &= step("HTTP smoke", [sys.executable, "tools/server_smoke.py"])
        ok &= step("CLI smoke", [sys.executable, "tools/cli_smoke.py"])
    else:
        print("\n[skip] run tools/synth_demo.py first for the smoke tests")
    print("\nRESULT:", "ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
