"""Demucs v4 / HTDemucs adapter.

Wraps Meta / Kyutai's ``demucs`` package (MIT licensed code) without copying it:
we call its public Python API and normalise the output into our stem model.

Reference implementation (borrowed technology, re-integrated here):
    * Repository : https://github.com/adefossez/demucs  (MIT)
    * Paper      : Rouard, Massa, Defossez, "Hybrid Transformers for Music
                   Source Separation", ICASSP 2023 (arXiv:2211.08553)
    * API used   : ``demucs.api.Separator(model=..., device=..., shifts=..., overlap=...)``

Note on weight licensing: Demucs *code* is MIT, the *weights* are distributed by
Meta with an unclear / research-oriented licence - the user is responsible for
checking it for commercial use (documented in docs/RESEARCH.md).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..audio import dsp
from .base import ModelSpec, SeparationEngine, SeparationRequest, SeparationResult, normalise_stems

__all__ = ["DemucsEngine"]

MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        id="htdemucs_ft",
        engine="demucs",
        arch="demucs",
        friendly_name="Demucs v4 HTDemucs (fine-tuned)",
        stems=("drums", "bass", "other", "vocals", "instrumental"),
        size_mb=320.0,
        sdr={"vocals": 10.8, "drums": 10.1, "bass": 11.9, "other": 8.9},
        license="MIT (code) / weights: see upstream",
        source="https://github.com/adefossez/demucs",
        notes="4 次前向的微调版，质量最好但耗时约为 htdemucs 的 4 倍。",
    ),
    ModelSpec(
        id="htdemucs",
        engine="demucs",
        arch="demucs",
        friendly_name="Demucs v4 HTDemucs",
        stems=("drums", "bass", "other", "vocals", "instrumental"),
        size_mb=80.0,
        sdr={"vocals": 10.0, "drums": 9.4, "bass": 11.3},
        license="MIT (code) / weights: see upstream",
        source="https://github.com/adefossez/demucs",
        notes="官方默认模型，质量/速度平衡。",
    ),
    ModelSpec(
        id="htdemucs_6s",
        engine="demucs",
        arch="demucs",
        friendly_name="Demucs v4 6-Stem (含 guitar/piano)",
        stems=("drums", "bass", "other", "vocals", "guitar", "piano", "instrumental"),
        size_mb=80.0,
        sdr={"vocals": 9.7, "drums": 8.5, "bass": 10.0},
        license="MIT (code) / weights: CC-BY-NC 可能适用",
        source="https://github.com/adefossez/demucs",
        notes="piano 分离质量较弱（官方说明）。",
    ),
    ModelSpec(
        id="hdemucs_mmi",
        engine="demucs",
        arch="demucs",
        friendly_name="Demucs v3 Hybrid Demucs (MMI)",
        stems=("drums", "bass", "other", "vocals", "instrumental"),
        size_mb=80.0,
        sdr={"vocals": 10.3, "drums": 9.7, "bass": 12.0},
        license="MIT (code) / weights: see upstream",
        source="https://github.com/adefossez/demucs",
        notes="v3 重训版，低频表现好。",
    ),
    ModelSpec(
        id="mdx_extra",
        engine="demucs",
        arch="demucs",
        friendly_name="Demucs MDX-Extra (MDX Challenge Track B)",
        stems=("drums", "bass", "other", "vocals", "instrumental"),
        size_mb=80.0,
        sdr={"vocals": 8.5},
        license="MIT (code) / weights: see upstream",
        source="https://github.com/adefossez/demucs",
        notes="MDX 2021 竞赛 Track B 第 2 名模型。",
    ),
)

_STEM_OUT = {"drums": "drums", "bass": "bass", "other": "other", "vocals": "vocals",
             "guitar": "guitar", "piano": "piano"}


class DemucsEngine(SeparationEngine):
    name = "demucs"
    label = "Demucs v4（PyTorch）"
    requires = ("torch", "demucs")

    @classmethod
    def probe(cls) -> Tuple[bool, str]:
        """``torch`` alone is not enough - the ``demucs`` package (and its
        torchaudio based code paths) must import too, otherwise the engine shows
        up as available and then fails only when a job starts."""
        try:
            import torch  # noqa: F401
        except Exception:
            return False, "缺少 PyTorch，请先 `pip install torch`"
        try:
            import demucs.api  # noqa: F401
        except Exception as exc:
            return False, (
                f"缺少 demucs 运行时（{exc.__class__.__name__}: {exc}）。"
                "请先 `pip install torchaudio demucs`，并确认装到运行本服务的同一个 Python 环境"
            )
        return True, "ok"

    def models(self) -> List[ModelSpec]:
        return list(MODELS)

    # ------------------------------------------------------------------ #
    def separate(
        self, request: SeparationRequest, model_id: Optional[str] = None
    ) -> SeparationResult:
        ok, reason = self.probe()
        if not ok:
            raise RuntimeError(f"Demucs 引擎不可用: {reason}")
        try:
            import torch  # noqa: F401
            from demucs.api import Separator as DemucsSeparator
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"Demucs 引擎不可用：{exc.__class__.__name__}: {exc}。"
                "请先 `pip install torchaudio demucs`"
            ) from exc

        model_id = model_id or "htdemucs"
        params = request.params or {}
        shifts = int(params.get("shifts", 2))
        overlap = float(params.get("overlap", 0.35))
        segment = params.get("segment")
        device = self._resolve_device(request.device)

        audio = np.asarray(request.audio, dtype=np.float32)
        sr = int(request.sample_rate)
        if sr != 44100:
            request.report(0.02, f"重采样 {sr} -> 44100")
            audio = dsp.resample(audio, sr, 44100)
            sr = 44100
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        elif audio.shape[0] > 2:
            audio = audio[:2]

        request.report(0.05, f"加载模型 {model_id}（首次会下载权重）")
        started = time.time()
        kwargs = {"model": model_id, "device": device, "progress": False,
                  "shifts": shifts, "overlap": overlap}
        if segment:
            try:
                kwargs["segment"] = int(segment)
            except Exception:
                pass
        try:
            separator = DemucsSeparator(**kwargs)
        except TypeError:
            kwargs.pop("segment", None)
            separator = DemucsSeparator(**kwargs)

        request.report(0.15, "前向推理")
        wav = torch.from_numpy(audio)
        stems_t: Dict[str, "torch.Tensor"]
        try:
            _, stems_t = separator.separate_tensor(wav, sr=sr)
        except AttributeError:  # older demucs versions
            import tempfile, os
            from ..audio import io as audio_io

            request.report(0.15, "旧版 Demucs API（临时文件回退）")
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, "in.wav")
                audio_io.save(src, audio, sr, bit_depth=16)
                origin, files = separator.separate_audio(src)
                stems_t = {}
                for name, path in files.items():
                    stems_t[name] = torch.from_numpy(audio_io.load(path, sr=sr)[0])

        request.report(0.9, "整理输出")
        stems: Dict[str, np.ndarray] = {}
        for name, tensor in stems_t.items():
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            key = _STEM_OUT.get(name, name)
            stems[key] = arr
        self._build_instrumental(stems, request.audio.shape[-1])
        stems = self._post_fix(stems, request.audio, 44100)
        request.report(1.0, "完成")
        return SeparationResult(
            stems=stems,
            sample_rate=sr,
            model=model_id,
            engine=self.name,
            elapsed=time.time() - started,
            log=[f"demucs model={model_id} device={device} shifts={shifts} overlap={overlap}"],
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_device(requested: str) -> str:
        try:
            import torch

            requested = (requested or "auto").lower()
            if requested == "cuda" and torch.cuda.is_available():
                return "cuda"
            if requested == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
            if requested in ("", "auto", "gpu"):
                if torch.cuda.is_available():
                    return "cuda"
                if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    return "mps"
            return "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def _build_instrumental(stems: Dict[str, np.ndarray], length: int) -> None:
        if "instrumental" in stems:
            return
        parts = [stems[k] for k in ("drums", "bass", "other", "guitar", "piano") if k in stems]
        if parts:
            inst = np.sum(parts, axis=0).astype(np.float32)
            stems["instrumental"] = dsp.fix_length(inst, length)

    def _post_fix(self, stems: Dict[str, np.ndarray], mix: np.ndarray, sr: int) -> Dict[str, np.ndarray]:
        n = mix.shape[-1]
        out = {}
        for k, v in stems.items():
            v = dsp.fix_length(v, n)
            if v.shape[0] != mix.shape[0]:
                v = np.repeat(v[:1], mix.shape[0], axis=0) if v.shape[0] == 1 else v[: mix.shape[0]]
            out[k] = v.astype(np.float32)
        return out
