"""Classical, dependency-free separation engine.

This engine is a from-scratch re-implementation of well understood DSP
techniques (no model weights, no network, no GPU required):

1. **Stereo centre extraction** - lead vocals are almost always panned to the
   centre of the stereo field, so the ratio mid/(mid+side) energy per STFT bin is
   a strong vocal-likeness cue. Classic "karaoke" L-R subtraction is the hard
   gated degenerate case of this idea.
2. **REPET-style repeating background model** - accompaniment is repetitive,
   vocals are not. A running median across time, per frequency bin, estimates
   the repeating background; bins that strongly exceed that background are
   vocal evidence.  (Rafii & Pardo, "REpeating Pattern Extraction Technique",
   IEEE TASLP 2013; see docs/RESEARCH.md for attribution.)
3. **Soft Wiener-style masking** with mask smoothing across frequency (to avoid
   musical noise) and a complement mask, so the two stems sum back to the exact
   mixture.
4. Optional **HPSS** (Fitzgerald 2010 harmonic/percussive median filtering) on
   the accompaniment to derive approximate ``drums`` / ``bass`` / ``other``
   stems.

Long files are processed in overlapping chunks with complementary cross-fades so
peak memory stays bounded.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..audio import dsp, stft as stft_mod
from .base import ModelSpec, SeparationEngine, SeparationRequest, SeparationResult, normalise_stems

__all__ = ["ClassicalEngine"]

_DEFAULTS: Dict = {
    "n_fft": 4096,
    "hop": 1024,
    "aggression": 0.0,        # -100..100, VR-style convention
    "center_weight": 0.45,    # weight of the stereo centre cue
    "novelty_weight": 0.55,   # weight of the REPET novelty cue
    "repet_seconds": 2.20,    # running-median window for the background model
    "novelty_scale": 0.6,     # ratio -> confidence normaliser
    "freq_smooth": 3,         # median width across frequency bins
    "mask_power": 1.25,       # >1 sharpens the mask (more separation, more holes)
    "knee": 0.5,
    "chunk_seconds": 30.0,
    "overlap_seconds": 3.0,
    "hpss_harmonic": 31,      # median width along time (frames)
    "hpss_percussive": 9,     # median width along frequency (bins)
    "bass_cutoff_hz": 250.0,
}


def _median_odd(value: float) -> int:
    n = int(round(value))
    return n if n % 2 == 1 else n + 1


def _ola_add(dst: np.ndarray, src: np.ndarray, start: int, fade_in: int, fade_out: int) -> None:
    """Overlap-add ``src`` into ``dst`` at ``start`` with optional linear fades.

    Fade-in is skipped for the very first chunk, fade-out for the last one, so
    the head and tail of the audio are never attenuated.
    """
    end = min(start + src.shape[-1], dst.shape[-1])
    length = end - start
    if length <= 0:
        return
    seg = np.array(src[..., :length], dtype=np.float32, copy=True)
    if fade_in > 0:
        f = int(min(fade_in, length // 2))
        if f > 1:
            seg[..., :f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
    if fade_out > 0:
        f = int(min(fade_out, length // 2))
        if f > 1:
            seg[..., -f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
    dst[..., start:end] += seg


class ClassicalEngine(SeparationEngine):
    name = "classical"
    label = "经典 DSP（零依赖，内置）"
    requires: Tuple[str, ...] = ()

    # ------------------------------------------------------------------ #
    def models(self) -> List[ModelSpec]:
        return [
            ModelSpec(
                id="classical_center",
                engine=self.name,
                arch="dsp",
                friendly_name="Classic Center/REPET（人声+伴奏）",
                stems=("vocals", "instrumental"),
                sdr={"vocals": 4.0, "instrumental": 4.0},
                license="本项目自研 (MIT)",
                source="self",
                notes="立体声中心提取 + REPET 时间中值背景建模 + 软掩码；"
                      "完美重建（两轨相加等于原曲）。无需任何模型/网络/GPU。",
            ),
            ModelSpec(
                id="classical_karaoke",
                engine=self.name,
                arch="dsp",
                friendly_name="Classic Karaoke（L-R 相位抵消）",
                stems=("vocals", "instrumental"),
                sdr={"vocals": 3.0, "instrumental": 3.0},
                license="本项目自研 (MIT)",
                source="self",
                notes="经典 L-R 消人声，速度快、对中心人声有效，但会损失单声道低频。",
            ),
            ModelSpec(
                id="classical_stems4",
                engine=self.name,
                arch="dsp",
                friendly_name="Classic 4-Stem（人声/鼓/贝斯/其他，近似）",
                stems=("vocals", "instrumental", "drums", "bass", "other"),
                sdr={"vocals": 4.0},
                license="本项目自研 (MIT)",
                source="self",
                notes="在伴奏上用 HPSS 中值滤波近似拆分鼓/贝斯/其他，仅供快速预览。",
            ),
        ]

    # ------------------------------------------------------------------ #
    def separate(
        self, request: SeparationRequest, model_id: Optional[str] = None
    ) -> SeparationResult:
        started = time.time()
        model_id = model_id or "classical_center"
        params = dict(_DEFAULTS)
        params.update({k: v for k, v in (request.params or {}).items() if v is not None})

        mix = np.asarray(request.audio, dtype=np.float32)
        if mix.ndim == 1:
            mix = mix[None, :]
        sr = int(request.sample_rate)
        if mix.shape[-1] < sr // 10:
            raise ValueError("音频过短（< 0.1 秒），无法分离")
        if mix.shape[0] < 2:
            # duplicate mono so the centre cue degrades gracefully instead of crashing
            mix = np.repeat(mix, 2, axis=0)

        stems = normalise_stems(request.stems or ("vocals", "instrumental"))
        log: List[str] = []
        log.append(f"engine=classical model={model_id} sr={sr} ch={mix.shape[0]} "
                   f"dur={mix.shape[-1] / sr:.2f}s")

        if model_id == "classical_karaoke":
            result = self._karaoke(mix, sr, params, request)
        else:
            result = self._masked(mix, sr, params, request, model_id)

        if request.cancelled():
            raise RuntimeError("cancelled")

        # ---- guarantee a consistent, gap-free stem set -------------------
        vocals = result["vocals"]
        instrumental = result["instrumental"]
        vocals, instrumental = self._reconcile(vocals, instrumental, mix)
        out: Dict[str, np.ndarray] = {"vocals": vocals, "instrumental": instrumental}

        if model_id == "classical_stems4":
            drums, bass, other = self._hpss_split(instrumental, sr, params, request)
            out.update(drums=drums, bass=bass, other=other)
            log.append("HPSS derived drums/bass/other (approximate)")

        # keep only what was requested (but always keep both core stems)
        keep = set(stems) | {"vocals", "instrumental"}
        out = {k: v for k, v in out.items() if k in keep}

        missing = [s for s in stems if s not in out]
        if missing:
            log.append(f"警告: 该引擎无法生成 {missing}，已用伴奏/人声替代或忽略")

        request.report(1.0, "完成")
        return SeparationResult(
            stems=out,
            sample_rate=sr,
            model=model_id,
            engine=self.name,
            elapsed=time.time() - started,
            log=log,
            meta={"params": params},
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _karaoke(
        self, mix: np.ndarray, sr: int, p: Dict, req: SeparationRequest
    ) -> Dict[str, np.ndarray]:
        req.report(0.1, "L-R 相位抵消")
        left, right = mix[0], mix[1]
        instrumental = (left - right) * 0.5
        instrumental = np.repeat(instrumental[None, :], 2, axis=0)
        vocals = mix - instrumental
        req.report(0.9, "完成")
        return {"vocals": vocals.astype(np.float32), "instrumental": instrumental.astype(np.float32)}

    def _masked(
        self,
        mix: np.ndarray,
        sr: int,
        p: Dict,
        req: SeparationRequest,
        model_id: str,
    ) -> Dict[str, np.ndarray]:
        n = mix.shape[-1]
        chunk = int(p["chunk_seconds"] * sr)
        overlap = int(p["overlap_seconds"] * sr)
        n_fft = int(p["n_fft"])
        hop = int(p["hop"])

        # The REPET background is a running median over ``repet_seconds``; if the
        # chunk is not several times longer than that window, every chunk is
        # dominated by its (edge padded) boundaries and the chunked result drifts
        # away from a single-pass analysis. Clamp to a safe minimum.
        min_chunk = int(max(1.0, 4.0 * float(p["repet_seconds"])) * sr)
        if chunk < min_chunk:
            chunk = min_chunk
            p = dict(p)
            p["chunk_seconds"] = chunk / sr
        overlap = min(overlap, max(hop, chunk // 3))

        use_chunks = n > chunk
        if use_chunks:
            step = max(1, chunk - overlap)
            ramp = int(max(hop, min(overlap, chunk // 2)))
            out = {k: np.zeros_like(mix) for k in ("vocals", "instrumental")}
            starts = list(range(0, n, step))
            for i, start in enumerate(starts):
                if req.cancelled():
                    raise RuntimeError("cancelled")
                seg = mix[:, start:start + chunk]
                seg_stems = self._mask_segment(seg, sr, p, n_fft, hop)
                fade_in = ramp if i > 0 else 0
                fade_out = ramp if (start + chunk) < n else 0
                for k, v in seg_stems.items():
                    _ola_add(out[k], v, start, fade_in, fade_out)
                req.report(0.05 + 0.85 * (i + 1) / len(starts), f"分离分块 {i + 1}/{len(starts)}")
            return out

        req.report(0.15, "STFT 分析")
        if req.cancelled():
            raise RuntimeError("cancelled")
        seg_stems = self._mask_segment(mix, sr, p, n_fft, hop)
        if req.cancelled():
            raise RuntimeError("cancelled")
        req.report(0.85, "合成")
        return seg_stems

    def _mask_segment(
        self, mix: np.ndarray, sr: int, p: Dict, n_fft: int, hop: int
    ) -> Dict[str, np.ndarray]:
        length = mix.shape[-1]
        spec = stft_mod.stft(mix, n_fft=n_fft, hop=hop)  # (ch, F, T)
        mag = np.abs(spec)

        if spec.shape[0] >= 2:
            mid = (spec[0] + spec[1]) * 0.5
            side = (spec[0] - spec[1]) * 0.5
            pm = (np.abs(mid) ** 2).astype(np.float32)
            ps = (np.abs(side) ** 2).astype(np.float32)
            center = pm / (pm + ps + 1e-10)
            focus = np.abs(mid).astype(np.float32)
        else:
            center = None
            focus = mag[0]

        # ---- REPET style repeating background ---------------------------
        kernel = max(3, _median_odd(p["repet_seconds"] * sr / hop))
        # keep the running median on a coarse time grid for speed on long blocks
        if kernel >= focus.shape[-1]:
            kernel = _median_odd(max(3, focus.shape[-1] // 3))
        background = dsp.sliding_median(focus, kernel, axis=-1)
        ratio = (focus - background) / (background + 1e-7)
        novelty = np.clip(ratio / max(1e-3, float(p["novelty_scale"])), 0.0, 1.0)

        # ---- fuse cues ---------------------------------------------------
        if center is None:
            confidence = novelty.astype(np.float32)
        else:
            wc = float(p["center_weight"])
            wn = float(p["novelty_weight"])
            s = max(1e-6, wc + wn)
            confidence = (wc * center + wn * novelty) / s

        confidence = dsp.smooth_along_freq(confidence, int(p["freq_smooth"]))
        mask = dsp.soft_mask(
            confidence,
            aggression=float(p["aggression"]),
            knee=float(p["knee"]),
            sharpness=12.0,
        )
        if float(p["mask_power"]) != 1.0:
            mask = np.power(mask, float(p["mask_power"]))

        vocals = stft_mod.istft(
            spec * mask[None, :, :], n_fft=n_fft, hop=hop, length=length
        )
        instrumental = stft_mod.istft(
            spec * (1.0 - mask)[None, :, :], n_fft=n_fft, hop=hop, length=length
        )
        return {"vocals": vocals, "instrumental": instrumental}

    @staticmethod
    def _reconcile(
        vocals: np.ndarray, instrumental: np.ndarray, mix: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Force ``vocals + instrumental == mix`` exactly.

        The STFT/iSTFT pair is linear, so this mainly removes float drift and any
        edge discontinuity, and it makes the result impossible to de-synchronise.
        """
        n = mix.shape[-1]
        vocals = dsp.fix_length(vocals, n)
        instrumental = dsp.fix_length(instrumental, n)
        if vocals.shape[0] != mix.shape[0]:
            vocals = np.repeat(vocals[:1], mix.shape[0], axis=0)
        if instrumental.shape[0] != mix.shape[0]:
            instrumental = np.repeat(instrumental[:1], mix.shape[0], axis=0)
        vocals = np.nan_to_num(vocals, nan=0.0, posinf=0.0, neginf=0.0)
        instrumental = (mix - vocals).astype(np.float32)
        return vocals.astype(np.float32), instrumental

    def _hpss_split(
        self, instrumental: np.ndarray, sr: int, p: Dict, req: SeparationRequest
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Harmonic/percussive separation (Fitzgerald 2010) for rough 4-stem."""
        n_fft, hop = int(p["n_fft"]), int(p["hop"])
        n = instrumental.shape[-1]
        out_h = np.zeros_like(instrumental)
        out_p = np.zeros_like(instrumental)
        chunk = int(p["chunk_seconds"] * sr)
        overlap = int(p["overlap_seconds"] * sr)
        step = max(1, chunk - overlap) if n > chunk else n
        starts = list(range(0, n, step)) if n > chunk else [0]
        ramp = int(max(hop, min(overlap, chunk // 2)))

        for i, start in enumerate(starts):
            if req.cancelled():
                raise RuntimeError("cancelled")
            seg = instrumental[:, start:start + chunk]
            spec = stft_mod.stft(seg, n_fft=n_fft, hop=hop)
            mag = np.abs(spec).mean(axis=0)  # (F, T) mono decision surface
            H = dsp.sliding_median(mag, _median_odd(p["hpss_harmonic"]), axis=-1)
            P = dsp.sliding_median(mag, _median_odd(p["hpss_percussive"]), axis=-2)
            mh = H / (H + P + 1e-9)
            h = stft_mod.istft(spec * mh[None], n_fft=n_fft, hop=hop, length=seg.shape[-1])
            perc = (seg - h).astype(np.float32)
            fade_in = ramp if i > 0 else 0
            fade_out = ramp if (start + chunk) < n else 0
            _ola_add(out_h, h, start, fade_in, fade_out)
            _ola_add(out_p, perc, start, fade_in, fade_out)
            req.report(0.9 + 0.09 * (i + 1) / len(starts), "HPSS 拆分")

        drums = out_p
        bass = self._lowpass(out_h, sr, float(p["bass_cutoff_hz"]))
        other = (out_h - bass).astype(np.float32)
        return drums, bass, other

    @staticmethod
    def _lowpass(x: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
        n = x.shape[-1]
        # FFT brick-wall with a smooth roll-off (cheap, no SciPy requirement)
        spec = np.fft.rfft(x, axis=-1)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        trans = max(cutoff * 0.15, 10.0)
        gain = 1.0 / (1.0 + np.exp((freqs - cutoff) / trans))
        return np.fft.irfft(spec * gain, n=n, axis=-1).astype(np.float32)
