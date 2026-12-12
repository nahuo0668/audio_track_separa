# 剪映与 ACE Studio 人声/伴奏分离技术分析报告

> 生成日期：2026-06-16
> 项目关联：audio_track_separa（F:\code-chs\audio_track_separa）
> 文档位置：docs/COMPETITOR_ANALYSIS.md

---

## 1. 执行摘要

本报告对两款主流消费级/半专业音乐制作工具的人声与伴奏分离能力进行了技术调研与黑盒分析：**剪映（CapCut / JianYing，字节跳动旗下）**与 **ACE Studio（中国 ACE Studio 团队，AI 歌手合成工作站）**。两款产品均未公开披露其分离模型的详细权重与推理代码，因此本报告的结论基于：

1. 两家公司背后团队公开发表的学术论文（ByteDance SAMI 团队的 BS-RoFormer / Mel-RoFormer；ACE Studio 团队的 ACE-Step 音乐生成模型等）；
2. 字节跳动旗下云服务（火山引擎）公开的音频处理 API；
3. 两款产品的界面行为、用户手册与社区实测反馈；
4. 音源分离领域公开基准（MUSDB18HQ、SDX'23、MVSEP leaderboard）上的公开模型指标。

**核心结论：**

| 项目 | 剪映 | ACE Studio |
|---|---|---|
| 分离能力 | 官方已上线“AI 人声分离/提取伴奏”（剪映专业版/网页版） | 已上线“分轨/分离人声伴奏”功能（社区教程可见） |
| 最可能的技术血统 | ByteDance SAMI 团队 BS-RoFormer / Mel-RoFormer 家族；云端推理大概率走火山引擎 VOD 音频处理接口 | RoFormer/Demucs 类频谱掩码模型；可能自研，或集成 UVR-family 推理核心；受其歌声合成（SVS）人声建模专长影响 |
| 推理部署 | 云端优先，支持预览优先、移动端低延迟 | 本地桌面应用优先，DAW 内嵌工作流 |
| 公开模型指标参考 | BS-RoFormer：SDX'23 冠军，MUSDB18HQ 无额外数据 9.80 dB avg SDR；Mel-RoFormer 人声 11.60 dB | 未公开分离专项指标 |
| 置信度 | 架构血统高，具体部署中等 | 功能存在高，具体模型架构低 |

> **重要声明**：下文对两款闭源产品的“具体模型”和“部署细节”均为**推断**，并非厂商官方披露，仅供技术参考，不作为产品采购或逆向工程的依据。

---

## 2. 剪映（CapCut / JianYing）

### 2.1 产品与功能形态

剪映是字节跳动旗下的短视频一站式编辑工具，覆盖移动端、桌面端与网页版。在音频处理方面，剪映专业版与网页版均提供 **“AI 人声分离”**（亦称“提取伴奏/提取人声”）功能：用户将音视频素材拖入时间轴，在音频属性面板勾选人声分离后，系统输出 **人声轨** 与 **伴奏轨**（去人声版本），供后续混音、卡拉OK 制作或配音覆盖使用。此外，“音频提取”功能用于从视频中解码出独立音频轨，与人声/伴奏分离属于两个不同流水线（前者是容器解复用，后者是神经网络源分离）。

公开教程与评测（百度文库、ZOL、PHP 中文网等）一致确认该功能存在，并提及其对“和声保留”、“混响残留”有一定要求，说明产品侧重 **快速预览与可接受的卡拉OK级质量**，而非母带级母轨还原。

### 2.2 技术推断（置信度：中高）

剪映的分离能力极大概率源自字节跳动内部音频 AI 团队 **SAMI（Sound And Music Intelligence）** 的公开研究成果：

- **BS-RoFormer**（arXiv:2309.02612）：论文明确声明这是 “SAMI-ByteDance MSS system submitted to Sound Demixing Challenge (SDX23) Music Separation Track”，并在 SDX’23 音乐源分离赛道夺冠。模型在 MUSDB18HQ + 额外 500 首歌曲训练后达到 **11.99 dB 平均 SDR**；仅用 MUSDB18HQ 训练的小型版本即达 **9.80 dB**，优于同等条件下的 HDemucs（7.72 dB）、BSRNN（8.24 dB）、TFC-TDF-UNet-V3（8.34 dB）。
- **Mel-RoFormer**（arXiv:2310.01809）：同团队后续工作，将 BS-RoFormer 的启发式频段分割改为 mel 频段投影，人声 SDR 由 BS-RoFormer 的 10.78 dB 提升至 **11.21 dB（L=6）**，鼓与其他声部也有提升，但低频贝斯建模劣于频段分割方案。

此外，**火山引擎（字节跳动云）**面向外部开发者公开了 **“人声背景音分离”**（视频点播/AI MediaKit 能力），其输入输出与剪映的人声/伴奏分离行为高度一致。因此，剪映桌面端/网页端的人声分离大概率是 **云端 API 调用**（上传素材 → 云端推理 → 下载分轨），移动端则可能下发轻量 ONNX/TensorRT 模型或走云端。

**推断模型族系**：BS-RoFormer / Mel-RoFormer 频谱掩码架构，或其产品化精简版；非纯时域 Wave-U-Net/Conv-TasNet（后者移动端推理成本较高，且字节已在学术上全面转向频段 RoPE Transformer 路线）。

### 2.3 工程特征推断

| 特征 | 推断 |
|---|---|
| 推理位置 | 云端主导（火山引擎音频处理），移动端可能有本地轻量后备 |
| 输入格式 | 视频/音频容器经 ffmpeg 解码后重采样至模型训练采样率（大概率 44.1 kHz 立体声） |
| 推理策略 | 分块（chunk）+ 预览优先；先输出 30~60 秒试听，用户确认后再处理全曲；与 LALAL.AI 等云端产品一致 |
| 后处理 | 软掩码重建（保证人声+伴奏≈原曲）、峰值限幅、可能的轻量去混响/降噪 |
| 输出格式 | WAV/MP3/M4A，视平台而定；与原视频保持同步时长 |

### 2.4 优势与局限

**优势**：零门槛、与剪辑工作流原生集成、处理速度快（云端并行）、对中短视频常见人声清晰场景效果可接受。

**局限**（社区实测与产品定位共同指向）：
- **和声/重唱**：主唱与和声频谱重叠严重，易出现和声被误判为伴奏或反之；
- **混响与空间效果**：带混响的人声在频谱掩码域难以完全剥离，伴奏中常残留人声尾音；
- **密集编曲**：电子舞曲等低频高重叠素材中，鼓/贝斯与人声边界模糊，伴奏会出现“挖空”或“空洞”伪影；
- **无 stem 细化**：剪映仅输出人声/伴奏两轨，不提供鼓/贝斯/吉他等更细分音轨。

---

## 3. ACE Studio

### 3.1 产品定位

ACE Studio 是中国 ACE Studio 团队开发的 **AI 歌手合成工作站（AI Vocal Workstation）**，核心能力是将 MIDI + 歌词合成歌声（SVS，Singing Voice Synthesis），并提供音高、音色、呼吸、颤音等微调，支持导出为音频或集成进 DAW。其团队亦联合阶跃星辰（StepFun）开源了音乐生成基础模型 **ACE-Step 1.5**，显示其在音乐生成与音频神经网络领域有自研积累。

ACE Studio 2.0 进一步定位为“AI 音乐制作工具包”，集成了编曲、和声、人声合成等模块。在该产品中，**“分轨/分离人声与伴奏”** 已作为可用功能出现在社区教程中（“ACE Studio 分轨教程：3 步分离人声伴奏”），用户可将已有音频导入，分离出人声与伴奏，再用其 SVS 能力重新合成或混音。

### 3.2 技术推断（置信度：中低）

ACE Studio 并未公开其分离模型的论文或白皮书。基于其产品定位与团队背景，推断如下：

- **模型类别**：大概率为 **频谱域掩码模型**（RoFormer 族、Demucs v4/HTDemucs 或 UVR-family 架构的产品化变体），而非纯时域网络；原因是频谱掩码模型更容易保证“人声+伴奏=原曲”的重建不变量，便于后续在 DAW 内重新混音，也更适合与 SVS 模型共享频谱表示。
- **人声建模优势**：作为歌声合成产品，ACE Studio 团队在人声谱包、声门激波、共振峰建模上积累较深，其分离模型在 **人声保真度与和声处理** 上可能比通用 karaoke 工具更优，但低频鼓/贝斯与复杂混响处理仍受通用 MSS 上限限制。
- **训练数据**：可能使用内部歌声数据库（SVS 训练数据的子集）加公开数据（MUSDB 等）混合训练，以提升对流行人声的泛化能力；具体数据来源未公开。
- **推理部署**：桌面客户端本地推理（Windows/macOS），支持 CUDA 加速；也可能对大文件采用分块推理以控制显存。

### 3.3 工程与使用场景

- **工作流嵌入**：分离后的人声轨可直接进入 ACE Studio 的音高/音色编辑器，伴奏轨可用于 Karaoke 或重新混音；属于 **“分离→再合成”** 的生产闭环，而非剪映的“分离→直接导出”。
- **目标用户**：音乐制作人、翻唱/cover 制作者、Vocaloid 类用户，对声部分离的精细度要求高于普通短视频用户。
- **已知局限**：与剪映类似，重混响、重和声、低频重叠编曲下仍有伴奏残留或人声挖空；未公开支持 >2 轨（鼓/贝斯/吉他）分离。

---

## 4. 两款产品技术横评对比

| 维度 | 剪映（字节跳动） | ACE Studio |
|---|---|---|
| 公司背景 | 字节跳动（SAMI 音频 AI 团队） | 中国 ACE Studio 团队（AI SVS 为主，ACE-Step 音乐生成） |
| 公开学术血统 | BS-RoFormer（SDX'23 冠军）、Mel-RoFormer | 未公开分离专项论文；音乐生成模型 ACE-Step |
| 分离声轨 | 人声 + 伴奏（2 轨） | 人声 + 伴奏（2 轨，社区教程确认） |
| 推理部署 | 云端优先（火山引擎音频处理 API），移动端辅以本地轻量 | 桌面本地推理（CUDA 可选），DAW 内嵌 |
| 延迟与预览 | 云端预览优先，先 30~60 秒试听再全量 | 本地全文件处理，进度条式反馈 |
| 输出格式 | WAV/MP3/M4A，与视频时长一致 | WAV 等 DAW 常用格式 |
| 主要优势 | 与短视频编辑一体化，速度快，门槛低 | 与 SVS/编曲能力联动，适合 remix 与翻唱再制作 |
| 主要局限 | 和声/混响/密集编曲下伪影明显；仅 2 轨 | 同上；桌面端处理长文件耗时较长 |
| 置信度 | 架构血统高（有公开论文背书），具体部署中等 | 功能存在高，具体模型与数据低 |

---

## 5. 音源分离技术全景（供参考）

为便于理解两款产品所处的技术坐标，下表列出业界公开模型在 MUSDB18HQ 测试集上的典型指标（SDR，dB，无额外训练数据除另行标注）：

| 模型/架构 | 出处/年份 | 人声 SDR | 平均 SDR | 特点 |
|---|---|---|---|---|
| Spleeter（Deezer） | 2019 | ~5.9 | ~5.9 | 早期 U-Net 频谱掩码，工业界早期基线 |
| Open-Unmix | 2020 | ~5.3 | ~5.3 | BiLSTM 频谱模型，可复现性强 |
| Demucs v2 (Conv-TasNet) | 2021 | ~6.3 | ~6.3 | 纯时域 U-Net，相位自然但计算重 |
| Hybrid Demucs v3 | 2022 | ~7.7 | ~7.7 | 混合时频，MDX 挑战赛冠军方案之一 |
| TFC-TDF-UNet-V3 (KUIELab) | 2022 | ~9.59 | ~8.34 | 频时解耦 U-Net，MDX 2022 优秀方案 |
| Band-Split RNN | 2023 | ~10.01 | ~8.24 | 频段拆分 + RNN，IEEE TASLP |
| **BS-RoFormer（ByteDance SAMI）** | 2023, SDX'23 冠军 | ~10.78 (L=6) | **9.80~11.99** | 频段 RoPE Transformer，SDX’23 无额外数据 SOTA |
| **Mel-RoFormer（ByteDance SAMI）** | 2023 | **11.21 (L=6)** / 11.60 (L=9) | ~9.64~10.02 | Mel 频段投影，人声建模更优，贝斯略弱 |
| HTDemucs v4 (Meta/Kyutai) | 2023 | ~10.0 | ~9.0 (9.2 微调版) | 混合时频 Transformer，工业界广泛采用 |
| Band-Split RNN v2 / SCNet / Apollo | 2024~2025 | - | 9.0~12+ | 持续刷新 MUSDB/公开榜单，多为社区或学术团队 |

> 数据来源：BS-RoFormer 论文表 1、Demucs README、SDX’23 论文 arXiv:2308.06979、MVSEP leaderboard。数值随训练数据与评估协议（median-chunk SDR）而异，仅供数量级参考。

---

## 6. 对 audio_track_separa 的启示与建议

本项目 `audio_track_separa` 已采用 **“内置零依赖经典 DSP 引擎 + 可选 AI 引擎（Demucs v4 / MDX-Net / VR / BS-RoFormer / Mel-Band RoFormer）”** 的混合架构，这与上述两款产品的技术路线高度一致。基于调研，建议在后续迭代中重点关注：

1. **模型血统对齐**：内置 AI 引擎已支持 BS-RoFormer / Mel-Band RoFormer（通过 audio-separator / UVR 权重库），这与剪映背后的 ByteDance SAMI 技术血统一致，可重点优化这两类模型的推理配置（segment size、overlap、shifts）。
2. **云-本地混合推断**：参考剪映“云端优先 + 本地后备”的策略，可在本地无 GPU 时自动回退到 CPU/经典 DSP 引擎，并在用户明确选择时使用云端 API（如火山引擎人声背景音分离）作为可选后端，需单独处理模型授权与数据合规。
3. **预览优先与分块推理**：项目已支持 `preview_seconds` 与分块 overlap/crossfade，建议进一步暴露“先处理前 30 秒试听，确认后再处理全曲”的 UI 开关，以匹配消费级产品的使用习惯。
4. **集成与后处理**：项目已实现多模型集成（avg/median/min/max，波形与谱域）以及人声降噪、去混响、伴奏残留抑制（reduce_bleed）—— 这些正是云端产品用于提升分离主观音质的常用手段，建议将其作为可调档位（快速/平衡/高质量/极致）暴露给用户。
5. **声轨粒度扩展**：剪映与 ACE Studio 均仅提供人声/伴奏两轨；若产品定位向制作人靠拢（参考 ACE Studio 场景），可优先将 Demucs v4 的 4 轨（人声/鼓/贝斯/其他）与 6 轨（加吉他/钢琴）路径稳定化，作为差异化卖点。
6. **授权与合规注意**：BS-RoFormer/Mel-RoFormer 代码为 MIT，但其训练权重可能基于 MUSDB（部分数据仅限研究用途）；商用前需同 Demucs 权重一样逐一核验每个权重文件的许可，并向最终用户明确标注（本项目已在 `docs/RESEARCH.md` 与 `LICENSE` 中做了相关声明，建议保持）。

---

## 7. 参考文献

1. Lu, W.-T., Wang, J.-C., Kong, Q., Hung, Y.-N. "Music Source Separation with Band-Split RoPE Transformer." arXiv:2309.02612, 2023. https://arxiv.org/abs/2309.02612 （ByteDance SAMI 团队，SDX’23 音乐分离赛道冠军）
2. Mel-Band RoFormer for Music Source Separation. arXiv:2310.01809, 2023. https://arxiv.org/abs/2310.01809 （同团队后续工作，Mel 频段 RoFormer）
3. Défossez, A. "Hybrid Spectrogram and Waveform Source Separation." arXiv:2111.03600, 2021.（Demucs v2/v3 基础）
4. Rouard, S., Massa, F., Défossez, A. "Hybrid Transformers for Music Source Separation." ICASSP 2023. arXiv:2211.08553.（Demucs v4 HTDemucs）
5. Luo, Y., Yu, J. "Music Source Separation with Band-Split RNN." IEEE/ACM TASLP, 2023. arXiv:2209.15174.（BSRNN 基线）
6. Sound Demixing Challenge 2023 (SDX’23) Music Demixing Track. arXiv:2308.06979, 2023.
7. ZFTurbo, Music-Source-Separation-Training (MSST). https://github.com/ZFTurbo/Music-Source-Separation-Training （含模型训练/推理代码与预训练权重列表）
8. nomadkaraoke, python-audio-separator. https://github.com/nomadkaraoke/python-audio-separator （UVR 模型库 Python 封装，MDX-Net / VR / RoFormer）
9. adefossez, demucs. https://github.com/adefossez/demucs （Demucs v4 / HTDemucs 官方仓库）
10. 剪映官网. https://www.capcut.cn / https://www.jianying.com （“AI 人声分离”产品功能入口）
11. 火山引擎 视频点播 - 人声背景音分离. https://www.volcengine.com/ （ByteDance 面向外部开放的音频分离 API 能力）
12. ACE Studio. https://acestudio.ai/ （AI 歌手合成工作站，含分轨功能）
13. 音源分离基准与榜单：MUSDB18 (https://sigsep.github.io/datasets/musdb.html)、MVSEP leaderboard。

---

## 附录：名词解释

- **SDR (Signal-to-Distortion Ratio)**：信号失真比，音源分离领域最常用的客观质量指标，单位 dB，越高表示目标声轨中干扰与伪影越少。
- **MUSDB18 / MUSDB18HQ**：音乐源分离公开数据集，包含带人声/鼓/贝斯/其他分轨的立体声混音，是学术界与工业界的标准测试集。
- **BS-RoFormer / Mel-RoFormer**：基于频段拆分 + Rotary Position Embedding Transformer 的频谱掩码分离模型，由 ByteDance SAMI 团队提出，当前开源权重社区（UVR）中人声分离效果最强的模型家族之一。
- **HTDemucs**：Meta/Kyutai Demucs v4 的混合时频 Transformer 模型，开源生态中最广泛使用的 4 轨/6 轨分离模型之一。
- **UVR (Ultimate Vocal Remover)**：社区流行的人声/伴奏分离桌面工具，其权重库（MDX-Net、VR、RoFormer）被大量第三方工具集成。
- **SVS (Singing Voice Synthesis)**：歌声合成，从乐谱与歌词合成歌声，是 ACE Studio 的核心能力。

---

*本报告仅基于公开资料进行技术推断，不代表剪映、字节跳动、ACE Studio 或任何关联公司的官方技术披露。具体产品行为以厂商正式发布为准。*
