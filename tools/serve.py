"""Dev server launcher."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio_track_separa.server.api import serve  # noqa: E402

if __name__ == "__main__":
    serve(host="127.0.0.1", port=8765, open_browser=True)
