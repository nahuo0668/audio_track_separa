"""audio-separator adapter - the huge UVR model zoo (MDX-Net, VR arch, MDXC/RoFormer).

Wraps the excellent ``audio-separator`` package by Andrew Beveridge / nomadkaraoke
which itself is a programmatic extraction of Anjok07's Ultimate Vocal Remover
(UVR) inference code.  Both are MIT licensed.

References (borrowed technology, re-integrated here):
    * https://github.com/nomadkaraoke/python-audio-separator   (MIT)
    * https://github.com/Anjok07/ultimatevocalremovergui       (MIT)
    * MDX-Net : Kim et al., "MDX-GAN"/KUIELab TFC-TDF (MDX 2021 challenge)
    * VR arch : UVR's TFC/spectrogram UNet family (trained by Anjok07 / aufr33)
    * RoFormer: Lu et al., "BS-RoFormer" (arXiv:2309.02612),
                "Mel-Band RoFormer" (arXiv:2310.01809), lucidrains implementations

We do not vendor their code: the adapter loads models through the public
``Separator`` Python API and normalises the output into our canonical stem set.
"""
from __future__ import annotations

import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..audio import dsp
from ..audio import io as audio_io
from .base import ModelSpec, SeparationEngine, SeparationRequest, SeparationResult

__all__ = ["AudioSeparatorEngine"]

MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        id="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="BS-RoFormer (Viperx-1297) — 人声 SDR 12.9",
        stems=("vocals", "instrumental"),
        size_mb=640.0,
        sdr={"vocals": 12.9},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
        notes="当前公开指标最强的人声/伴奏模型之一（Band-Split RoFormer，Transformer）。",
    ),
    ModelSpec(
        id="model_bs_roformer_ep_368_sdr_12.9628.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="BS-RoFormer (Viperx-1296)",
        stems=("vocals", "instrumental"),
        size_mb=640.0,
        sdr={"vocals": 12.9},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
    ),
    ModelSpec(
        id="model_bs_roformer_ep_937_sdr_10.5309.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="BS-RoFormer (Viperx-1053, SDR 10.5)",
        stems=("vocals", "instrumental"),
        size_mb=640.0,
        sdr={"vocals": 10.5},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
        notes="BS-RoFormer 的另一款官方发布权重，适合在 1297/1296 效果不佳时对比。",
    ),
    ModelSpec(
        id="BS_Inst_EXP_VRL.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="BS-RoFormer Inst EXP Value-Residual (Unwa)",
        stems=("instrumental",),
        size_mb=640.0,
        sdr={},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/pcunwa/BS-Roformer-Inst-EXP-Value-Residual",
        notes="专门做伴奏提取的人声/伴奏分离变体，由 Unwa 训练。",
    ),
    ModelSpec(
        id="melband_roformer_inst_v1.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="MelBand RoFormer Kim | Inst V1 (Unwa)",
        stems=("instrumental",),
        size_mb=620.0,
        sdr={},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/pcunwa/Mel-Band-Roformer-Inst",
        notes="Kim Mel-Band RoFormer 的伴奏提取版本 V1。",
    ),
    ModelSpec(
        id="melband_roformer_inst_v2.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="MelBand RoFormer Kim | Inst V2 (Unwa)",
        stems=("instrumental",),
        size_mb=620.0,
        sdr={},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/pcunwa/Mel-Band-Roformer-Inst",
        notes="Kim Mel-Band RoFormer 的伴奏提取版本 V2。",
    ),
    ModelSpec(
        id="melband_roformer_instvoc_duality_v1.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="MelBand RoFormer Kim | InstVoc Duality V1 (Unwa)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/pcunwa/Mel-Band-Roformer-InstVoc-Duality",
        notes="人声与伴奏双轨联合训练的 MelBand RoFormer。",
    ),
    ModelSpec(
        id="melband_roformer_instvox_duality_v2.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="MelBand RoFormer Kim | InstVoc Duality V2 (Unwa)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/pcunwa/Mel-Band-Roformer-InstVoc-Duality",
        notes="人声与伴奏双轨联合训练的 MelBand RoFormer V2。",
    ),
    ModelSpec(
        id="MelBandRoformer.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="Mel-Band RoFormer | Vocals (KimberleyJSN 原版)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={"vocals": 12.6},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/KimberleyJSN/melbandroformer",
        notes="Kimberley Jensen 训练的原版 Mel-Band RoFormer 人声模型。",
    ),
    ModelSpec(
        id="vocals_mel_band_roformer.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="Mel-Band RoFormer | Vocals (Kimberley Jensen)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={"vocals": 12.6},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
        notes="Mel-Band RoFormer，人声细节与高频保留优秀。",
    ),
    ModelSpec(
        id="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="Mel-Band RoFormer Karaoke (aufr33 & viperx, SDR 10.2)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={"vocals": 10.2},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
        notes="卡拉OK导向的 Mel-Band RoFormer，主唱去除更彻底。",
    ),
    ModelSpec(
        id="mel_band_roformer_kim_ft_unwa.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="Mel-Band RoFormer Kim | FT by unwa",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={"vocals": 12.4},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
    ),
    ModelSpec(
        id="model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        engine="audio-separator",
        arch="mdxc",
        friendly_name="Mel-Band RoFormer (ep3005, SDR 11.4)",
        stems=("vocals", "instrumental"),
        size_mb=620.0,
        sdr={"vocals": 11.4},
        license="MIT (code) / weights: see UVR model repo",
        source="https://huggingface.co/",
    ),
    ModelSpec(
        id="UVR-MDX-NET-Inst_HQ_3.onnx",
        engine="audio-separator",
        arch="mdx",
        friendly_name="UVR MDX-Net Inst HQ 3",
        stems=("vocals", "instrumental"),
        size_mb=64.0,
        sdr={"vocals": 9.0},
        license="MIT (code) / weights: see UVR model repo",
        source="https://github.com/Anjok07/ultimatevocalremovergui",
        notes="ONNX MDX-Net，CPU 也能较快跑，伴奏干净。",
    ),
    ModelSpec(
        id="UVR_MDXNET_KARA_2.onnx",
        engine="audio-separator",
        arch="mdx",
        friendly_name="UVR MDX-Net Karaoke 2",
        stems=("vocals", "instrumental"),
        size_mb=64.0,
        sdr={"vocals": 8.0},
        license="MIT (code) / weights: see UVR model repo",
        source="https://github.com/Anjok07/ultimatevocalremovergui",
        notes="卡拉OK导向，主唱去除更彻底。",
    ),
    ModelSpec(
        id="5_HP-Karaoke-UVR.pth",
        engine="audio-separator",
        arch="vr",
        friendly_name="VR Arch 5 HP Karaoke",
        stems=("vocals", "instrumental"),
        size_mb=120.0,
        sdr={"vocals": 7.0},
        license="MIT",
        source="https://github.com/Anjok07/ultimatevocalremovergui",
        notes="VR 频谱 UNet，配合 aggression 参数调节；速度快。",
    ),
    ModelSpec(
        id="1_HP-UVR.pth",
        engine="audio-separator",
        arch="vr",
        friendly_name="VR Arch 1 HP（通用）",
        stems=("vocals", "instrumental"),
        size_mb=120.0,
        sdr={"vocals": 6.5},
        license="MIT",
        source="https://github.com/Anjok07/ultimatevocalremovergui",
    ),
)

_NAME_MAP = {
    "vocals": "vocals",
    "vocal": "vocals",
    "instrumental": "instrumental",
    "other": "other",
    "drums": "drums",
    "bass": "bass",
    "piano": "piano",
    "guitar": "guitar",
    "lead": "lead_vocals",
    "backing": "backing_vocals",
}


class AudioSeparatorEngine(SeparationEngine):
    name = "audio-separator"
    label = "UVR 模型库（MDX-Net / VR / RoFormer）"
    requires = ("audio_separator",)

    @classmethod
    def probe(cls) -> Tuple[bool, str]:
        """Deep import check.

        Importing the top-level package is not enough: ``audio-separator`` pulls
        a stack of transitive deps (audioread, torchvision, onnx2torch, ...) that
        may be missing or ABI-mismatched.  If only the top-level import is tested
        the engine looks "available" and then silently fails at separation time,
        which makes the pipeline fall back to the classical engine without the
        user noticing.  Import the real inference module here so the UI shows an
        accurate status.
        """
        try:
            from audio_separator.separator import Separator  # noqa: F401
        except Exception as exc:
            return False, (
                f"audio-separator 运行时不可用（{exc.__class__.__name__}: {exc}）。"
                "请先 `pip install audio-separator audioread`，并确认 torch/torchvision 版本配套"
            )
        try:
            import torch
        except Exception:
            return True, "ok（未检测到 torch，仅 ONNX 模型可用）"
        try:
            import torchvision  # noqa: F401
        except Exception as exc:  # torchvision ABI mismatch crashes torch loading
            return False, (
                f"torchvision 与 torch 版本不匹配（{exc.__class__.__name__}: {exc}）。"
                "请安装与 torch 配套的 torchvision（例如 torch 2.11 <-> torchvision 0.26）"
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
            raise RuntimeError(f"audio-separator 引擎不可用: {reason}")
        try:
            from audio_separator.separator import Separator
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "audio-separator 引擎不可用：请先 `pip install audio-separator`"
            ) from exc

        model_id = model_id or MODELS[0].id
        params = request.params or {}
        started = time.time()
        audio = np.asarray(request.audio, dtype=np.float32)
        sr = int(request.sample_rate)
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        if audio.shape[0] > 2:
            audio = audio[:2]

        request.report(0.05, f"加载模型 {model_id}（首次会下载权重）")
        mdx_params = {
            "hop_length": int(params.get("hop_length", 1024)),
            "segment_size": int(params.get("segment_size", 256)),
            "overlap": float(params.get("overlap", 0.35)),
            "batch_size": int(params.get("batch_size", 1)),
        }
        vr_params = {
            "batch_size": int(params.get("batch_size", 1)),
            "window_size": int(params.get("vr_window_size", 512)),
            "aggression": int(params.get("aggression", 5)),
            "enable_tta": bool(params.get("vr_tta", False)),
            "enable_post_process": bool(params.get("vr_post_process", False)),
            "post_process_threshold": float(params.get("vr_post_process_threshold", 0.2)),
            "high_end_process": bool(params.get("vr_high_end", False)),
        }
        mdxc_params = {
            "segment_size": int(params.get("segment_size", 256)),
            "override_model_segment_size": False,
            "batch_size": int(params.get("batch_size", 1)),
            "overlap": int(params.get("mdxc_overlap", 8)),
            "pitch_shift": int(params.get("pitch_shift", 0)),
        }

        with tempfile.TemporaryDirectory(prefix="ats_as_") as tmp:
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir, exist_ok=True)
            try:
                sep = Separator(
                    output_dir=out_dir,
                    output_format="WAV",
                    model_file_dir=str(_models_dir()),
                    mdx_params=mdx_params,
                    vr_params=vr_params,
                    mdxc_params=mdxc_params,
                    sample_rate=sr,
                )
            except TypeError:
                sep = Separator(output_dir=out_dir, output_format="WAV",
                                model_file_dir=str(_models_dir()))

            try:
                sep.load_model(model_filename=model_id)
            except Exception as exc:
                raise RuntimeError(
                    f"模型加载失败（可能是下载失败或缺少 torch/onnxruntime）: {exc}"
                ) from exc

            request.report(0.2, "前向推理")
            stems = self._run(sep, audio, sr, tmp, request)
            request.report(0.9, "整理输出")

        stems = {k: v for k, v in stems.items() if v is not None}
        if "instrumental" not in stems:
            parts = [v for k, v in stems.items() if k in ("drums", "bass", "other", "piano", "guitar")]
            if parts:
                stems["instrumental"] = np.sum(parts, axis=0).astype(np.float32)

        n = request.audio.shape[-1]
        fixed: Dict[str, np.ndarray] = {}
        for k, v in stems.items():
            v = dsp.fix_length(v, n)
            if v.shape[0] != request.audio.shape[0]:
                v = np.repeat(v[:1], request.audio.shape[0], axis=0) if v.shape[0] == 1 else v[: request.audio.shape[0]]
            fixed[k] = v.astype(np.float32)

        request.report(1.0, "完成")
        return SeparationResult(
            stems=fixed,
            sample_rate=sr,
            model=model_id,
            engine=self.name,
            elapsed=time.time() - started,
            log=[f"audio-separator model={model_id}"],
        )

    # ------------------------------------------------------------------ #
    def _run(self, sep, audio: np.ndarray, sr: int, tmp: str, request: SeparationRequest) -> Dict[str, np.ndarray]:
        # Preferred path: in-memory (no temp files) when the installed version supports it.
        if hasattr(sep, "separate_numpy"):
            try:
                result = sep.separate_numpy(audio.T, sample_rate=sr)
                out: Dict[str, np.ndarray] = {}
                for name, arr in result.items():
                    key = _NAME_MAP.get(str(name).strip().lower(), str(name).strip().lower())
                    arr = np.asarray(arr, dtype=np.float32)
                    out[key] = arr.T if arr.ndim == 2 else arr[None, :]
                return out
            except Exception as exc:
                request.report(0.25, f"separate_numpy 失败，回退到文件模式: {exc}")

        src = os.path.join(tmp, "input.wav")
        audio_io.save(src, audio, sr, bit_depth=24)
        files = sep.separate(src)
        if isinstance(files, str):
            files = [files]
        out = {}
        for path in files:
            name = _stem_from_filename(path)
            arr = audio_io.load(path, sr=sr)
            out[name] = arr
        return out


def _models_dir():
    from ..config import get_settings

    return get_settings().models_dir


def _stem_from_filename(path: str) -> str:
    base = os.path.basename(path).lower()
    for key, canon in _NAME_MAP.items():
        if f"({key})" in base or base.startswith(key) or f"_{key}" in base or f" {key}" in base:
            return canon
    tail = base.rsplit(".", 1)[0]
    for token in ("vocals", "instrumental", "drums", "bass", "other", "piano", "guitar"):
        if token in tail:
            return token
    return tail
