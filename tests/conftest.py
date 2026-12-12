"""Session-level test config: isolate the data dir, provide synthetic audio."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "tests")):
    if path not in sys.path:
        sys.path.insert(0, path)

SR = 44100


@pytest.fixture(scope="session", autouse=True)
def isolated_data_dir(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("ats_data")
    os.environ["ATS_DATA_DIR"] = str(data_dir)
    os.environ["ATS_MODELS_DIR"] = str(data_dir / "models")
    os.environ.setdefault("ATS_MAX_WORKERS", "1")

    import audio_track_separa.config as cfg

    cfg.get_settings.cache_clear()
    cfg.detect_device.cache_clear()
    yield data_dir


@pytest.fixture(scope="session")
def smooth_mix():
    """Centred vocal (two tones, tremolo) over a wide stereo accompaniment."""
    sr = SR
    n = sr * 6
    t = np.arange(n) / sr
    vocal = 0.35 * np.sin(2 * np.pi * 261.63 * t) + 0.15 * np.sin(2 * np.pi * 523.25 * t)
    vocal = vocal * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) ** 2)
    acc = np.stack([
        0.30 * np.sin(2 * np.pi * 130.81 * t) + 0.18 * np.sin(2 * np.pi * 196.0 * t),
        0.30 * np.sin(2 * np.pi * 164.81 * t) + 0.18 * np.sin(2 * np.pi * 246.94 * t),
    ])
    voc_st = (np.stack([vocal, vocal]) * 0.9).astype(np.float32)
    mix = (acc + voc_st).astype(np.float32)
    return mix, voc_st, acc.astype(np.float32)
