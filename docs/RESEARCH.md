# 人声 / 伴奏分离技术调研报告

> 面向 `audio_track_separa` 项目的技术选型依据。覆盖主流技术路线、2023–2026 年的前沿进展、
> 开源实现清单（含仓库、许可证、我们借鉴了什么），以及评测指标与数据集。
> 文末附「本项目的兼容性/许可提示」。

---

## 1. 问题定义

音乐源分离（Music Source Separation, MSS）把混合音轨分解为若干「声部 / 分轨（stem）」。
本项目聚焦最常见的两类：

- **2-track**：人声 `vocals` + 伴奏 `instrumental`（卡拉 OK、翻唱、Remix 场景）
- **4-track 及以上**：`vocals / drums / bass / other`（以及 piano、guitar、lead/backing vocals）

工业界的硬需求：**高质量、低残留（bleed）、可离线、可批量、可导出无损**。

---

## 2. 技术路线全景

### 2.1 经典信号处理（无需训练 / 零模型）

| 方法 | 原理 | 优点 | 局限 |
|---|---|---|---|
| 立体声中心提取 / 相位抵消（Karaoke L−R） | 主唱通常居中，L−R 抵消中心声像成分 | 极快、零依赖 | 丢单声道低频；对居中伴奏有损 |
| 立体声置信度（mid/side 能量比） | 逐频点估计「中央性」作为人声置信度 | 简单、稳定 | 依赖良好的立体声混音 |
| **REPET / REPET-SIM** | 伴奏具有重复性；对每个频点做**时间轴滑动中值**估计重复背景，偏离背景者为前景（人声） | 保留伴奏完整、无训练 | 对非重复伴奏（自由节奏）效果下降 |
| **HPSS**（Fitzgerald 2010） | 时间轴中值→谐波、频率轴中值→打击，构造软掩码 | 可再拆 drums/other | 对「有音高的鼓」不理想 |
| 软掩码 / 维纳滤波 / 谱减 | 估计目标幅度后做软掩码 `M=目标/(目标+干扰)` | 与任何幅度模型兼容 | 需良好的掩码平滑否则「音乐噪声」 |

本项目内置的 **ClassicalEngine** 正是以上方法的组合重写：
立体声中心置信度 + REPET 时间中值背景 + 维纳式软掩码 + 频率向中值平滑（抑制音乐噪声）+ HPSS 拆分。

### 2.2 深度神经网络（当前主力，质量上限）

按建模域分三类：

1. **时域网络**：Wave-U-Net、Demucs v1–v2、Conv-TasNet 变体。
   优点：直接优化波形，相位自然；缺点：计算重。
2. **频域 / 频谱掩码网络**：
   - **MDX-Net**（KUIELab，MDX 2021 冠军方案系列）：TFC-TDF（时频卷积 + 频带变换）U-Net，输出人声/伴奏频谱掩码；UVR 社区大量微调权重。
   - **VR Arch**（UVR/Anjok07）：频谱 U-Net 家族，配合 `aggression` 软阈值调节，CPU 友好。
   - **Open-Unmix**（sigsep）：BiLSTM + 频谱，经典可复现基线。
3. **混合域网络**：
   - **Hybrid Demucs / HTDemucs（Demucs v4）**：波形分支 + 频谱分支，内部用 **跨域 Transformer**（自注意力 + 跨域交叉注意力）。`htdemucs` MUSDB HQ ≈ **9.0 dB SDR**，`htdemucs_ft` 微调版 ≈ **9.2 dB**（论文口径）。6 源变体支持 guitar/piano。

### 2.3 Transformer / RoFormer 系列（2023 至今的质量标杆）

- **BS-RoFormer（Band-Split RoFormer，arXiv:2309.02612）**：先把频谱按频带切分（band-split），再用 RoPE 的 Transformer 建模，配合多通道/多分辨率训练，是目前公开指标最强的路线之一。
  - UVR 社区版本（如 `model_bs_roformer_ep_317_sdr_12.9755`）在 MUSDB 测试集人声 **SDR ≈ 12.9 dB**。
- **Mel-Band RoFormer（arXiv:2310.01809）**：用 mel 频带切分替代均匀频带，人声高频细节更好，`vocals_mel_band_roformer` 人声 SDR ≈ **12.6 dB**。
- **MDX23C**：MDX 2023 竞赛提出的强 baseline（ConvNeXt-ish + 频带），多用于竞赛与 UVR。
- **SCNet（2024/2025）**：稀疏压缩 + 子带建模，兼顾质量与效率的新结构，已在竞赛中出现。
- **Apollo（ICASSP 2024）**：面向**有损压缩音乐恢复**的通用增强模型（可组合到分离前后），提升被 128kbps 压坏的素材质量。

> 结论：**BS-RoFormer / Mel-Band RoFormer 是当前人声分离质量的天花板**；Demucs v4 是质量/易用性平衡最好的通用 4-stem 模型；MDX-Net/VR 在 CPU 上速度快、生态成熟。

### 2.4 其他前沿方向

- **扩散模型分离**（Diffusion-based MSS，2024 起）：生成式先验，主观听感自然，但推理慢、相位一致性需处理。
- **语言/文本引导分离（AudioSep 2023 等）**：用自然语言查询分离任意声源，适合开放词汇场景，精度尚不及专用模型。
- **零样本 / 自监督预训练**：降低对 MUSDB 标注的依赖。
- **模型集成（Ensemble）与推理增强**：多模型加权/中值融合、`shifts`（时移平均）、TTA、分段重叠（overlap）推理——**同等模型下稳定提升 0.3–1 dB 左右并显著减少伪影**，是 UVR / audio-separator 的实战核心技巧。

---

## 3. 开源实现清单（我们调研并在本项目借鉴 / 封装的对象）

> 说明：**本项目没有 vendor（拷贝）上述代码**，而是（a）自行重写了经典 DSP 算法，
> （b）通过其**公开 Python API / 命令行**封装深度模型，并在代码注释与 UI 中标注来源。

| 项目 | 链接 | 许可证 | 类型 | 本项目借鉴了什么 |
|---|---|---|---|---|
| **Demucs v4 / HTDemucs** | https://github.com/adefossez/demucs | 代码 MIT；权重许可不明（部分可能 CC-BY-NC） | 混合域 Transformer | `DemucsEngine` 通过 `demucs.api.Separator` 调用；借鉴 `shifts`/`overlap` 推理增强思想；4-stem→instrumental 求和约定 |
| **Ultimate Vocal Remover (UVR)** | https://github.com/Anjok07/ultimatevocalremovergui | MIT | MDX-Net / VR 等全套推理与集成 | `AudioSeparatorEngine`（经 audio-separator 封装）间接使用其模型与参数语义（`aggression`、MDX chunk/overlap、ensemble）；界面中的"提取力度"即沿用其约定 |
| **python-audio-separator** | https://github.com/nomadkaraoke/python-audio-separator | MIT | UVR 的 Python/CLI 封装 + 模型库 | 直接作为 `audio-separator` 引擎后端；借鉴其模型清单与 `separate_numpy` 内存推理、集成预设思路 |
| **Music-Source-Separation-Training (MSST)** | https://github.com/ZFTurbo/Music-Source-Separation-Training | MIT | 训练 + 推理框架，含 BS-RoFormer/Mel-Band/MDX23C/SCNet 等 | 作为"可训练前沿模型"的参考来源，列出其模型与指标；本项目当前通过 audio-separator 使用 RoFormer 权重，未来可加 `msst` 引擎 |
| **MDX-Net (KUILab)** | https://github.com/kuielab/mdx-net | MIT | MDX 2021 方案 | 频谱掩码网络设计；模型经 UVR/audio-separator 使用 |
| **Spleeter (Deezer)** | https://github.com/deezer/spleeter | MIT | 时频 U-Net 基线 | 历史基线，未集成（质量已被超越） |
| **Open-Unmix** | https://github.com/sigsep/open-unmix-pytorch | MIT | 可复现基线 | 评测与基线对照参考 |
| **museval / museval-BSSEval v4** | https://github.com/sigsep/sigsep-mus-eval | MIT | 指标 | SDR/SIR/SAR 计算口径参考（本项目另实现了轻量 SDR/SI-SDR） |
| **REPET 论文** | Rafii & Pardo, IEEE TASLP 2013 | — | 算法 | 时间中值背景建模（自研实现） |
| **HPSS 论文** | Fitzgerald, IEEE SPL 2010 | — | 算法 | 谐波/打击中值滤波（自研实现） |
| **BS-RoFormer** | https://arxiv.org/abs/2309.02612 | 论文；实现见 lucidrains/BS-RoFormer (MIT) | 模型 | 通过 audio-separator 使用其 UVR 权重 |
| **Mel-Band RoFormer** | https://arxiv.org/abs/2310.01809 | 同上 | 模型 | 通过 audio-separator 使用其权重 |
| **Apollo** | https://github.com/JusperLee/Apollo | MIT | 有损恢复增强 | 列为可选前/后处理方向（未集成） |

### 3.1 关于许可证（重要）

- **本项目自身代码**：MIT。
- **模型权重**与源代码许可证**相互独立**：
  - Demucs 权重：官方 README 明确"权重许可不清晰，部分数据仅限研究"，6 源变体可能适用 CC-BY-NC。
  - UVR / RoFormer / MDX 社区权重：多来自 MUSDB 等数据集训练，**商用前请自行核验**每个权重页面的许可。
- 因此本项目**不内置任何权重**，仅在你主动安装对应引擎并首次运行时由各自库下载；UI 与 `ats models` 会显示每个模型的 `license` 与 `source` 字段。

---

## 4. 评测与数据集

- **数据集**：MUSDB18 / MUSDB18-HQ（150 首，4 轨）、MedleyDB、MoisesDB、MUSDB 派生竞赛集。
- **指标**：SDR（信号失真比，核心）、SI-SDR（尺度不变）、SIR/SAR（BSS Eval v4）、以及主观 MOS。
- **本项目实现**：
  - `tools/evaluate.py`、`tests/metrics.py`：逐通道 SDR / SI-SDR。
  - `tools/benchmark.py`：在带参考分轨的目录上跑「引擎 × 质量档位」对比表。
  - 内置**重建约束校验**：`vocals + instrumental == mix`（STFT 线性重建保证，误差 < 1e-4）。

在本仓库自带的合成样例上，内置经典引擎（`high` 档）实测：
人声 **SDR ≈ 12.5 dB**、伴奏 **SDR ≈ 7.0 dB**，`12s` 立体声在 CPU 上约 `1.6s`（≈13× 实时）。
> 合成样例对人声分离偏"友好"，真实歌曲上经典引擎通常会低于专用深度模型，故默认在装有 AI 引擎时优先使用 AI。

---

## 5. 技术选型结论（对应本项目架构）

| 维度 | 选型 | 理由 |
|---|---|---|
| 界面 | 本地 Web UI（纯标准库 HTTP 服务 + 浏览器） | 跨平台、零额外依赖即可运行、易做专业波形/混音交互 |
| 架构 | **混合式引擎**：内置零依赖 DSP + 可选 AI 引擎（Demucs / audio-separator） | 保证"装好就能用"，装了 AI 运行时即获得 SOTA 质量 |
| 默认质量 | `high`（分段 overlap、多 shift、软掩码增强、可选多模型集成） | 用户已确认"高质量优先" |
| 设备 | 自动检测 CUDA / MPS / DirectML / CPU | 用户已确认"自动 GPU、不打包 exe" |
| 模型接入 | 适配器（Adapter）+ 注册表（Registry） | 统一 `SeparationEngine` 接口，易扩展新后端（如 MSST、ONNX） |
| 不变量 | `vocals + instrumental == mix` 可完美重建 | 避免"残差/漏音"争议，方便 A/B 对比与原曲回退 |

详见 `docs/ARCHITECTURE.md` 与 `docs/CLOSED_SOURCE_ANALYSIS.md`。
