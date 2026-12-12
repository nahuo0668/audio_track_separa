"""Global configuration, path resolution, hardware detection and capability probing.

Everything is overridable through environment variables so the app can run from
a source checkout, a wheel install or a frozen bundle without code changes.

Environment variables
---------------------
ATS_DATA_DIR      : where uploads / outputs / the job database live
ATS_MODELS_DIR    : where downloaded model weights live
ATS_FFMPEG        : absolute path to the ffmpeg binary
ATS_FFPROBE       : absolute path to the ffprobe binary
ATS_DEVICE        : force an inference device: cpu | cuda | mps | directml
ATS_MAX_WORKERS   : number of concurrent separation jobs (default: 1)
"""
from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Static constants
# --------------------------------------------------------------------------- #
DEFAULT_SAMPLE_RATE = 44_100

#: Container / codec extensions we accept as input.
AUDIO_EXTENSIONS = {
    ".wav", ".wave", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus",
    ".aiff", ".aif", ".aifc", ".wma", ".mp4", ".mkv", ".mov", ".avi", ".webm",
    ".m4v", ".3gp",
}

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".3gp"}

PROJECT_NAME = "audio_track_separa"

_PACKAGE_DIR = Path(__file__).resolve().parent
#: Repository / install root (the folder that contains the package directory).
PROJECT_ROOT = _PACKAGE_DIR.parent


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    """Resolved runtime settings (immutable in practice, built once)."""

    data_dir: Path
    models_dir: Path
    uploads_dir: Path
    outputs_dir: Path
    cache_dir: Path
    db_path: Path
    ffmpeg: Optional[str] = None
    ffprobe: Optional[str] = None
    device: str = "cpu"
    max_workers: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)

    # -- derived helpers ---------------------------------------------------
    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.models_dir,
            self.uploads_dir,
            self.outputs_dir,
            self.cache_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def has_ffmpeg(self) -> bool:
        return bool(self.ffmpeg)


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser().resolve() if raw else default


def _default_data_dir() -> Path:
    # Keep runtime data next to the project for a source checkout (portable),
    # fall back to the OS local app data dir for installed/frozen builds.
    if (PROJECT_ROOT / "pyproject.toml").exists():
        return PROJECT_ROOT / "data"
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / PROJECT_NAME
    return Path.home() / ".local" / "share" / PROJECT_NAME


def _find_binary(name: str, env_name: str) -> Optional[str]:
    explicit = os.environ.get(env_name)
    if explicit and Path(explicit).exists():
        return explicit
    found = shutil.which(name)
    if found:
        return found

    exe = name + ".exe" if sys.platform.startswith("win") else name
    candidates: List[Path] = []
    # Common Windows locations (winget / chocolatey / scoop / portable zips).
    for root in filter(None, [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                              os.environ.get("LOCALAPPDATA")]):
        candidates += [
            Path(root) / name / "bin" / exe,
            Path(root) / f"{name}" / exe,
        ]
    for root in filter(None, ["D:\\Program Files", "C:\\Program Files", "E:\\Program Files"]):
        base = Path(root)
        if not base.exists():
            continue
        try:
            for child in base.iterdir():
                low = child.name.lower()
                if name in low:
                    candidates += [child / "bin" / exe, child / exe]
        except OSError:
            continue
    for cand in candidates:
        try:
            if cand.is_file():
                return str(cand)
        except OSError:
            continue
    return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = _env_path("ATS_DATA_DIR", _default_data_dir())
    models_dir = _env_path("ATS_MODELS_DIR", data_dir / "models")
    settings = Settings(
        data_dir=data_dir,
        models_dir=models_dir,
        uploads_dir=data_dir / "uploads",
        outputs_dir=data_dir / "outputs",
        cache_dir=data_dir / "cache",
        db_path=data_dir / "jobs.db",
        ffmpeg=_find_binary("ffmpeg", "ATS_FFMPEG"),
        ffprobe=_find_binary("ffprobe", "ATS_FFPROBE"),
        device=os.environ.get("ATS_DEVICE", "auto").lower(),
        max_workers=int(os.environ.get("ATS_MAX_WORKERS", "1") or 1),
    )
    settings.ensure_dirs()
    return settings


# --------------------------------------------------------------------------- #
# Hardware / capability probing (all optional imports, never fatal)
# --------------------------------------------------------------------------- #
def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:  # pragma: no cover - depends on the host env
        return None


@lru_cache(maxsize=1)
def detect_device() -> Dict[str, Any]:
    """Return the best available inference device and the reasons why."""
    requested = get_settings().device
    info: Dict[str, Any] = {
        "device": "cpu",
        "requested": requested,
        "torch": None,
        "cuda": False,
        "cuda_name": None,
        "mps": False,
        "directml": False,
        "onnx_providers": [],
        "notes": [],
    }

    torch = _try_import("torch")
    if torch is not None:
        info["torch"] = getattr(torch, "__version__", "unknown")
        try:
            if torch.cuda.is_available():
                info["cuda"] = True
                try:
                    info["cuda_name"] = torch.cuda.get_device_name(0)
                except Exception:
                    info["cuda_name"] = "CUDA device"
        except Exception:
            pass
        try:
            mps = getattr(torch.backends, "mps", None)
            info["mps"] = bool(mps and mps.is_available())
        except Exception:
            pass
    else:
        info["notes"].append("PyTorch not installed: Demucs/RoFormer engines unavailable")

    ort = _try_import("onnxruntime")
    if ort is not None:
        try:
            info["onnx_providers"] = list(ort.get_available_providers())
        except Exception:
            info["onnx_providers"] = []
        if "DmlExecutionProvider" in info["onnx_providers"]:
            info["directml"] = True
    else:
        info["notes"].append("onnxruntime not installed: MDX-Net ONNX engine unavailable")

    # Resolve the effective device honouring an explicit override.
    if requested in {"cpu", "cuda", "mps", "directml"}:
        info["device"] = requested
    elif info["cuda"]:
        info["device"] = "cuda"
    elif info["mps"]:
        info["device"] = "mps"
    elif info["directml"]:
        info["device"] = "directml"
    else:
        info["device"] = "cpu"

    if info["device"] == "cuda" and info["cuda_name"]:
        info["notes"].append(f"Using CUDA device: {info['cuda_name']}")
    return info


def debug_info() -> Dict[str, Any]:
    """A consolidated snapshot used by ``ats doctor`` and ``/api/system``."""
    s = get_settings()
    dev = detect_device()
    return {
        "project": PROJECT_NAME,
        "data_dir": str(s.data_dir),
        "models_dir": str(s.models_dir),
        "outputs_dir": str(s.outputs_dir),
        "ffmpeg": s.ffmpeg,
        "ffprobe": s.ffprobe,
        "has_ffmpeg": s.has_ffmpeg,
        "has_scipy": _try_import("scipy") is not None,
        "device": dev,
    }
