"""Audio file input / output.

Decoding and encoding is delegated to **ffmpeg** when available (handles every
container, video files, exotic codecs) with a pure Python ``wave`` fallback so
WAV files always work even on a machine without ffmpeg.

Public API
----------
probe(path)            -> AudioInfo(duration, sample_rate, channels, codec)
load(path, sr, mono)   -> np.float32 array (channels, samples) at ``sr``
save(path, data, sr)   -> writes 24-bit WAV / FLAC / MP3 / ... (ffmpeg)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..config import AUDIO_EXTENSIONS, get_settings

__all__ = ["AudioInfo", "probe", "load", "save", "is_supported", "AudioIOError"]


class AudioIOError(RuntimeError):
    pass


@dataclass
class AudioInfo:
    duration: float
    sample_rate: int
    channels: int
    codec: Optional[str] = None

    @property
    def samples(self) -> int:
        return int(round(self.duration * self.sample_rate))


def is_supported(path: str | Path) -> bool:
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def _ffmpeg() -> Optional[str]:
    return get_settings().ffmpeg


def _ffprobe() -> Optional[str]:
    return get_settings().ffprobe


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #
def probe(path: str | Path) -> AudioInfo:
    path = str(path)
    ffprobe = _ffprobe()
    if ffprobe:
        cmd = [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,codec_name,bit_rate",
            "-show_entries", "format=duration", "-of", "json", path,
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, check=True, timeout=120)
            data = json.loads(out.stdout.decode("utf-8", "replace") or "{}")
            streams = data.get("streams") or [{}]
            st = streams[0]
            duration = float(data.get("format", {}).get("duration") or 0.0)
            return AudioInfo(
                duration=duration,
                sample_rate=int(st.get("sample_rate") or 0),
                channels=int(st.get("channels") or 0),
                codec=st.get("codec_name"),
            )
        except Exception:
            pass

    # Fallback: parse the ffmpeg banner.
    ffmpeg = _ffmpeg()
    if ffmpeg:
        try:
            out = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                                 capture_output=True, timeout=120)
            text = (out.stderr or b"").decode("utf-8", "replace")
            sr, ch, dur = 0, 0, 0.0
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("Duration:"):
                    hms = line.split("Duration:")[1].split(",")[0].strip()
                    try:
                        h, m, s = hms.split(":")
                        dur = int(h) * 3600 + int(m) * 60 + float(s)
                    except Exception:
                        pass
                if "Hz" in line and "Audio:" in line:
                    import re
                    m_sr = re.search(r"(\d+)\s*Hz", line)
                    m_ch = re.search(r"stereo|mono|(\d+)\s*channels", line)
                    if m_sr:
                        sr = int(m_sr.group(1))
                    if m_ch:
                        ch = 2 if m_ch.group(0) == "stereo" else (1 if m_ch.group(0) == "mono" else int(m_ch.group(1)))
            if sr and ch:
                return AudioInfo(duration=dur, sample_rate=sr, channels=ch)
        except Exception:
            pass

    if Path(path).suffix.lower() in {".wav", ".wave"}:
        with wave.open(path, "rb") as wf:
            return AudioInfo(
                duration=wf.getnframes() / float(wf.getframerate()),
                sample_rate=wf.getframerate(),
                channels=wf.getnchannels(),
                codec="pcm",
            )
    raise AudioIOError(f"cannot probe audio file: {path}")


# --------------------------------------------------------------------------- #
# Decoding
# --------------------------------------------------------------------------- #
def _decode_wav(path: str, target_sr: int, channels: int) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float32) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise AudioIOError(f"unsupported WAV sample width: {width} bytes")
    data = data.reshape(-1, n_ch).T
    if sr != target_sr:
        from .dsp import resample
        data = resample(data, sr, target_sr)
    return _match_channels(data, channels)


def _match_channels(data: np.ndarray, channels: int) -> np.ndarray:
    """data: (ch, n)"""
    cur = data.shape[0]
    if cur == channels:
        return data
    if channels == 1:
        return data.mean(axis=0, keepdims=True)
    if cur == 1:
        return np.repeat(data, channels, axis=0)
    if cur > channels:
        return data[:channels]
    reps = int(np.ceil(channels / cur))
    return np.tile(data, (reps, 1))[:channels]


def load(path: str | Path, sr: int = 44100, channels: int = 2) -> np.ndarray:
    """Load any supported file into a ``(channels, samples)`` float32 array."""
    path = str(path)
    ffmpeg = _ffmpeg()
    if ffmpeg:
        cmd = [
            ffmpeg, "-v", "error", "-nostdin", "-i", path,
            "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le",
            "-ar", str(sr), "-ac", str(channels), "-",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=3600)
            if proc.returncode == 0 and proc.stdout:
                data = np.frombuffer(proc.stdout, dtype="<f4")
                if data.size % channels != 0:
                    data = data[: data.size - (data.size % channels)]
                return data.reshape(-1, channels).T.astype(np.float32)
            err = (proc.stderr or b"").decode("utf-8", "replace")[-800:]
            raise AudioIOError(f"ffmpeg failed to decode {path}: {err}")
        except subprocess.SubprocessError as exc:  # pragma: no cover
            raise AudioIOError(str(exc)) from exc
    if Path(path).suffix.lower() in {".wav", ".wave"}:
        return _decode_wav(path, sr, channels).astype(np.float32)
    raise AudioIOError(
        "ffmpeg is not available and the input is not a WAV file; "
        "install ffmpeg or set ATS_FFMPEG"
    )


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
_CODEC_ARGS = {
    ".wav": ["-c:a", "pcm_s24le"],
    ".wave": ["-c:a", "pcm_s24le"],
    ".flac": ["-c:a", "flac"],
    ".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"],
    ".m4a": ["-c:a", "aac", "-b:a", "256k"],
    ".aac": ["-c:a", "aac", "-b:a", "256k"],
    ".ogg": ["-c:a", "libvorbis", "-q:a", "6"],
    ".opus": ["-c:a", "libopus", "-b:a", "192k"],
    ".aiff": ["-c:a", "pcm_s24be"],
    ".wma": ["-c:a", "wmav2"],
}


def _write_wav_fallback(path: str, data: np.ndarray, sr: int, bit_depth: int = 24) -> None:
    if bit_depth == 16:
        ints = np.clip(data, -1.0, 1.0) * 32767.0
        payload = ints.astype("<i2").tobytes()
        width = 2
    else:
        ints = np.clip(data, -1.0, 1.0) * float((1 << 23) - 1)
        ints = np.round(ints).astype(np.int32)
        ints = np.clip(ints, -(1 << 23), (1 << 23) - 1)
        packed = ints.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
        payload = packed.tobytes()
        width = 3
    with wave.open(path, "wb") as wf:
        wf.setnchannels(data.shape[0])
        wf.setsampwidth(width)
        wf.setframerate(sr)
        wf.writeframes(payload)


def save(
    path: str | Path,
    data: np.ndarray,
    sr: int = 44100,
    bit_depth: int = 24,
    loudness_tp: float | None = None,
) -> Path:
    """Write ``data`` ((channels, samples) float in [-1, 1]) to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if loudness_tp is not None:
        peak = float(np.max(np.abs(arr)) or 0.0)
        if peak > 0:
            arr = arr * (loudness_tp / peak)

    ext = path.suffix.lower() or ".wav"
    ffmpeg = _ffmpeg()
    if ffmpeg:
        codec = _CODEC_ARGS.get(ext, ["-c:a", "pcm_s24le"])
        cmd = [
            ffmpeg, "-v", "error", "-nostdin", "-y",
            "-f", "f32le", "-ar", str(sr), "-ac", str(arr.shape[0]), "-i", "-",
            *codec, str(path),
        ]
        proc = subprocess.run(cmd, input=arr.T.astype("<f4").tobytes(), capture_output=True)
        if proc.returncode == 0 and path.exists():
            return path
        err = (proc.stderr or b"").decode("utf-8", "replace")[-800:]
        if ext in {".wav", ".wave"}:
            _write_wav_fallback(str(path), arr, sr, bit_depth)
            return path
        raise AudioIOError(f"ffmpeg failed to encode {path}: {err}")

    if ext in {".wav", ".wave"}:
        _write_wav_fallback(str(path), arr, sr, bit_depth)
        return path
    raise AudioIOError(
        f"ffmpeg is required to write {ext} files; install ffmpeg or set ATS_FFMPEG"
    )


def concatenate(files: Sequence[str | Path], sr: int = 44100) -> np.ndarray:
    """Concatenate several audio files (used by tests / chunked exports)."""
    parts = [load(f, sr=sr) for f in files]
    return np.concatenate(parts, axis=1)
