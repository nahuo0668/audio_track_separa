"""High level orchestration: request -> engine(s) -> post-processing -> files.

``SeparationRunner`` is the only class the job manager and CLI need. It hides
model resolution, optional ensembling, post-processing and file export.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..audio import dsp
from ..audio import io as audio_io
from ..audio import stft as stft_mod
from ..engines.base import SeparationRequest, normalise_stems
from ..engines.registry import get_registry, resolve_device, resolve_target
from . import ensemble as ensemble_mod
from . import postprocess

__all__ = ["SeparationSpec", "SeparationRunner", "RunnerOutput"]

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


@dataclass
class SeparationSpec:
    input_path: str
    output_dir: str
    stems: Tuple[str, ...] = ("vocals", "instrumental")
    engine: str = "auto"
    model: Optional[str] = None
    preset: str = "high"
    overrides: Dict = field(default_factory=dict)
    #: extra (engine, model) members for ensembling, e.g. [("demucs","htdemucs_ft")]
    ensemble_models: Optional[List[Tuple[str, str]]] = None
    ensemble_algorithm: str = "avg_wave"
    ensemble_weights: Optional[List[float]] = None
    postprocess: Dict = field(default_factory=dict)
    output_format: str = "wav"
    sample_rate: int = 44100
    preview_seconds: Optional[float] = None
    bit_depth: int = 24
    file_prefix: str = ""

    @classmethod
    def from_dict(cls, data: Dict) -> "SeparationSpec":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in known}
        if "stems" in clean and clean["stems"]:
            clean["stems"] = normalise_stems(clean["stems"])
        if clean.get("ensemble_models"):
            clean["ensemble_models"] = [tuple(x) for x in clean["ensemble_models"]]
        return cls(**clean)


@dataclass
class RunnerOutput:
    stems: Dict[str, str]           # name -> file path
    peaks: Dict[str, List[float]]   # name -> waveform envelope for the UI
    sample_rate: int
    duration: float
    engine: str
    model: str
    elapsed: float
    log: List[str] = field(default_factory=list)
    meta: Dict = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return {
            "stems": self.stems,
            "peaks": self.peaks,
            "sample_rate": self.sample_rate,
            "duration": self.duration,
            "engine": self.engine,
            "model": self.model,
            "elapsed": self.elapsed,
            "log": self.log,
            "meta": self.meta,
        }


class SeparationRunner:
    def __init__(self, progress: Optional[ProgressFn] = None, should_cancel: Optional[CancelFn] = None):
        self._progress = progress
        self._cancel = should_cancel
        self._log: List[str] = []

    # ------------------------------------------------------------------ #
    def _report(self, fraction: float, stage: str = "") -> None:
        if self._progress:
            try:
                self._progress(float(np.clip(fraction, 0.0, 1.0)), stage)
            except Exception:
                pass

    def _cancelled(self) -> bool:
        return bool(self._cancel and self._cancel())

    # ------------------------------------------------------------------ #
    def run(self, spec: SeparationSpec) -> RunnerOutput:
        started = time.time()
        out_dir = Path(spec.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self._report(0.01, "读取音频")
        info = audio_io.probe(spec.input_path)
        mix = audio_io.load(spec.input_path, sr=spec.sample_rate, channels=2)
        if mix.shape[-1] == 0:
            raise RuntimeError("输入音频为空")
        sr = spec.sample_rate

        preview = spec.preview_seconds is not None and spec.preview_seconds > 0
        if preview:
            n = int(min(mix.shape[-1], spec.preview_seconds * sr))
            mix = mix[:, :n]
            self._log.append(f"preview mode: first {n / sr:.1f}s only")

        duration = mix.shape[-1] / sr
        self._log.append(f"input: {info.codec or '?'} {info.sample_rate}Hz {info.channels}ch "
                         f"{info.duration:.2f}s -> {sr}Hz stereo {duration:.2f}s")

        stems = normalise_stems(spec.stems or ("vocals", "instrumental"))
        if "vocals" not in stems:
            stems = ("vocals",) + stems
        if "instrumental" not in stems:
            stems = stems + ("instrumental",)

        # ---- resolve the primary target --------------------------------
        self._report(0.04, "选择模型")
        reg = get_registry()
        fallback: Optional[Dict] = None
        try:
            target = resolve_target(
                engine=spec.engine, model=spec.model, preset=spec.preset,
                stems=stems, overrides=spec.overrides,
            )
            ok, reason = reg.status(target.engine)
            if not ok:
                raise RuntimeError(f"引擎 {target.engine} 不可用: {reason}")
        except Exception as exc:
            requested = (spec.engine or "auto").lower()
            if requested in ("", "auto", "classical"):
                raise
            # An explicitly requested engine that cannot start must not kill the
            # job - fall back to the built-in engine and say so loudly.
            self._log.append(f"请求的引擎 {spec.engine} 不可用: {exc}")
            fallback = {"from": spec.engine, "reason": str(exc)}
            target = resolve_target(engine="classical", preset=spec.preset,
                                    stems=stems, overrides=spec.overrides)
            self._log.append(f"已自动回退到内置引擎 classical/{target.model}")

        self._log.append(f"target: engine={target.engine} model={target.model} preset={spec.preset}")
        engine = reg.get(target.engine)

        params = dict(target.params)
        params.update({k: v for k, v in (spec.overrides or {}).items() if v is not None})

        # ---- run primary engine ----------------------------------------
        try:
            result_stems, used = self._run_engine(
                engine.name, target.model, params, mix, sr, stems, 0.06, 0.72
            )
        except Exception as exc:
            if self._cancelled() or target.engine == "classical":
                raise
            # Runtime failure (missing weights, OOM, broken runtime ...): retry
            # with the built-in engine so the user still gets usable stems.
            self._log.append(f"{target.engine}/{target.model} 运行失败: {exc}")
            fallback = {"from": f"{target.engine}:{target.model}", "reason": str(exc)}
            target = resolve_target(engine="classical", preset=spec.preset,
                                    stems=stems, overrides=spec.overrides)
            engine = reg.get(target.engine)
            params = dict(target.params)
            self._log.append(f"已自动回退到内置引擎 classical/{target.model}")
            result_stems, used = self._run_engine(
                engine.name, target.model, params, mix, sr, stems, 0.06, 0.72
            )

        # ---- optional ensemble -----------------------------------------
        if spec.ensemble_models:
            members = [(target.engine, target.model)]
            for eng_name, model_id in spec.ensemble_models:
                if (eng_name, model_id) in members:
                    continue
                try:
                    ok, reason = reg.status(eng_name)
                    if not ok:
                        self._log.append(f"跳过集成成员 {eng_name}/{model_id}: {reason}")
                        continue
                    extra_engine = reg.get(eng_name)
                    extra_params = dict(params)
                    base = 0.72
                    span = 0.16 / max(1, len(spec.ensemble_models))
                    sub_stems, _ = self._run_engine(
                        extra_engine.name, model_id, extra_params, mix, sr, stems,
                        base, base + span,
                    )
                    result_stems = ensemble_mod.ensemble_stems(
                        [result_stems, sub_stems], sr,
                        algorithm=spec.ensemble_algorithm,
                        weights=spec.ensemble_weights,
                        reference_length=mix.shape[-1],
                    )
                    members.append((eng_name, model_id))
                    self._log.append(f"ensembled with {eng_name}/{model_id} ({spec.ensemble_algorithm})")
                except Exception as exc:  # a failed extra member must not kill the job
                    self._log.append(f"集成成员 {eng_name}/{model_id} 失败: {exc}")
            used = "+".join(f"{e}:{m}" for e, m in members)

        if self._cancelled():
            raise RuntimeError("用户取消")

        # ---- post-processing -------------------------------------------
        self._report(0.9, "后处理")
        pp_opts = dict(spec.postprocess or {})
        result_stems, pp_log = postprocess.apply_chain(result_stems, mix, sr, pp_opts)
        self._log.extend(pp_log)

        # ---- export ----------------------------------------------------
        self._report(0.94, "写出文件")
        files: Dict[str, str] = {}
        peaks: Dict[str, List[float]] = {}
        ext = "." + spec.output_format.lower().lstrip(".")
        for name, audio in result_stems.items():
            if name not in stems and name not in ("vocals", "instrumental"):
                continue
            audio = np.nan_to_num(np.asarray(audio, dtype=np.float32))
            suffix = ".preview" if preview else ""
            path = out_dir / f"{spec.file_prefix}{name}{suffix}{ext}"
            try:
                audio_io.save(path, audio, sr, bit_depth=spec.bit_depth)
            except Exception as exc:
                self._log.append(f"写出 {name} 失败: {exc}")
                continue
            files[name] = str(path)
            peaks[name] = stft_mod.peak_envelope(audio, 1200)

        peaks["mix"] = stft_mod.peak_envelope(mix, 1200)

        meta = {
            "engine": target.engine,
            "model": target.model,
            "preset": spec.preset,
            "used": used,
            "params": params,
            "sample_rate": sr,
            "duration": duration,
            "preview": preview,
            "stems": list(files.keys()),
            "source": str(spec.input_path),
        }
        if fallback:
            meta["fallback"] = fallback
            self._log.append(
                f"注意：未能使用 {fallback.get('from')}，本次结果由内置经典引擎生成"
                f"（原因：{fallback.get('reason')}）"
            )
        (out_dir / "separation.json").write_text(
            json.dumps({"meta": meta, "files": files, "log": self._log},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        self._report(1.0, "完成")
        display_model = used if (used and "+" in used) else target.model
        return RunnerOutput(
            stems=files, peaks=peaks, sample_rate=sr, duration=duration,
            engine=target.engine, model=display_model,
            elapsed=time.time() - started, log=self._log, meta=meta,
        )

    # ------------------------------------------------------------------ #
    def _run_engine(
        self,
        engine_name: str,
        model_id: str,
        params: Dict,
        mix: np.ndarray,
        sr: int,
        stems: Tuple[str, ...],
        p0: float,
        p1: float,
    ) -> Tuple[Dict[str, np.ndarray], str]:
        reg = get_registry()
        engine = reg.get(engine_name)
        ok, reason = reg.status(engine_name)
        if not ok:
            raise RuntimeError(f"引擎 {engine_name} 不可用: {reason}")

        span = max(1e-6, p1 - p0)

        def _progress(frac: float, stage: str = "") -> None:
            self._report(p0 + span * frac, stage or engine.label)

        request = SeparationRequest(
            audio=mix,
            sample_rate=sr,
            stems=stems,
            params=params,
            progress=_progress,
            should_cancel=self._cancel,
            device=resolve_device(),
        )
        self._log.append(f"running {engine_name}/{model_id} on {request.device}")
        result = engine.separate(request, model_id=model_id)
        self._log.extend(result.log)

        # normalise to requested stems + force a coherent pair
        out: Dict[str, np.ndarray] = {}
        for name, audio in result.stems.items():
            out[name] = dsp.fix_length(np.asarray(audio, dtype=np.float32), mix.shape[-1])
        if "instrumental" not in out and "vocals" in out:
            out["instrumental"] = (mix - out["vocals"]).astype(np.float32)
        if "vocals" not in out and "instrumental" in out:
            out["vocals"] = (mix - out["instrumental"]).astype(np.float32)
        return out, f"{engine_name}:{model_id}"
