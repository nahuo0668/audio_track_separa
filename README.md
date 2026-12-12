# audio_track_separa 🎚️

> 高质量人声 / 伴奏分离桌面工具 —— 内置零依赖经典 DSP 引擎，可选接入 Demucs v4 / BS-RoFormer / Mel-Band RoFormer / MDX-Net 等开源模型。本地运行，数据不出本机。

- 🎧 **开箱即用**：只需 Python + NumPy（+ ffmpeg），立即获得可用的两轨/多轨分离
- 🚀 **AI 增强（可选）**：安装 PyTorch 与 `audio-separator` 后，自动切换/选用 SOTA 模型（人声 SDR 可达 ~12.9 dB）
- 🧩 **混合式架构**：AI 引擎缺失时优雅降级到内置经典引擎，永不"打不开"
- 🎛️ **专业级 Web UI**：波形预览、多轨 A/B 试听、分轨音量/静音/独奏、进度与历史
- 🔁 **可完美重建**：`vocals + instrumental == 原曲`（误差 < 1e-4），支持多模型集成

---

## 快速开始

### 1) 环境

- Python 3.10+
- （推荐）ffmpeg：用于解码 MP3/M4A/FLAC/视频等、导出非 WAV 格式

```bash
# 仅核心依赖（经典 DSP 引擎，立即可用）
pip install numpy

# 推荐：更好的重采样
pip install scipy

# 可选：AI 引擎（高质量）
pip install torch torchaudio demucs
pip install audio-separator          # MDX-Net / VR / RoFormer 模型库
```

ffmpeg 安装：
- Windows：`winget install Gyan.FFmpeg`（或 choco/scoop）
- macOS：`brew install ffmpeg`
- Linux：`sudo apt install ffmpeg`
- 或设置环境变量 `ATS_FFMPEG` / `ATS_FFPROBE` 指向可执行文件

### 1.5) GPU 加速（可选但强烈推荐）

CPU 上 Demucs 约为 0.1~0.2 倍实时（一首 3 分钟的歌要半小时以上），装好 CUDA 版
PyTorch 后可到 2 倍实时以上：

```bash
# 确认驱动可用
nvidia-smi

# 装 CUDA 版（cu128 为例），注意 torch / torchaudio 版本必须配对
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
# 国内可用镜像：
#   pip install -f https://mirrors.aliyun.com/pytorch-wheels/cu128/ "torch==2.11.0+cu128" "torchaudio==2.11.0+cu128"

python -c "import torch; print(torch.cuda.is_available())"   # 必须输出 True
```

设备会自动选择（`ATS_DEVICE=cpu|cuda|mps` 可强制指定），任务日志里会显示
`running demucs/htdemucs_ft on cuda`。

> 建议把 GPU 相关的包装在项目虚拟环境里（`python -m venv .venv`，`start.bat`
> 会自动优先使用 `.venv\Scripts\python.exe`），避免 CUDA 版 torch（解压后
> 数 GB）把系统盘塞满。

> 若某个 AI 引擎的运行时缺失/损坏，任务不会失败：会自动回退到内置经典引擎，
> 并在结果里标注「已回退内置引擎」及具体原因。

### 2) 启动

```bash
# 方式 A：一行命令
python -m audio_track_separa serve
# 方式 B：Windows 双击
start.bat
# 方式 C：开发模式（源码目录）
python run.py
```

浏览器会自动打开 `http://127.0.0.1:8765`。

### 3) 使用

1. 拖入音频文件（或视频）
2. 选择输出模式（两轨 / 多轨）、引擎与模型、质量档位
3. 点击「开始分离」，等待进度完成
4. 试听、调节各轨音量、下载结果（WAV/FLAC/MP3）

---

## 命令行

```bash
# 查看引擎与模型
ats engines
ats models

# 自检环境
ats doctor

# 直接分离
ats separate song.mp3 --preset high --stems vocals,instrumental -o ./out
ats separate song.mp3 --stems vocals,drums,bass,other --preset balanced

# 生成合成演示音频并评测
ats demo
ats eval --est ./out --ref ./data/demo
```

> 未安装本包时，可用 `python -m audio_track_separa <命令>` 代替 `ats`。

---

## 质量档位

| 档位 | 说明 |
|---|---|
| `fast` | 极速预览（少 shift、低 overlap） |
| `balanced` | 速度与质量折中 |
| `high`（默认） | 高质量（多 shift、较高 overlap、软掩码增强） |
| `extreme` | 最干净（最慢，适合成品导出） |

> AI 引擎下 `shifts` / `overlap` 直接映射到模型推理增强；经典引擎下映射到分段重叠 + 掩码强度。

---

## 目录与数据

默认数据目录：`./data`（源码运行时），可用环境变量覆盖：

| 变量 | 作用 |
|---|---|
| `ATS_DATA_DIR` | 上传/输出/数据库所在目录 |
| `ATS_MODELS_DIR` | AI 模型权重下载目录 |
| `ATS_FFMPEG` / `ATS_FFPROBE` | 指定 ffmpeg/ffprobe |
| `ATS_DEVICE` | 强制设备：`cpu` / `cuda` / `mps` / `directml` |
| `ATS_MAX_WORKERS` | 并发任务数（默认 1，GPU 建议保持 1） |

---

## 项目结构（简）

```
audio_track_separa/       # 主包（引擎、流水线、任务队列、Web 服务）
server/static/            # 前端单页应用（index.html / styles.css / app.js）
docs/                     # 技术调研 / 闭源分析 / 架构文档
tests/                    # pytest 测试（STFT、引擎、流水线、API、前端契约）
tools/                    # 开发辅助（合成音频、评测、基准、冒烟测试）
```

详见 `docs/ARCHITECTURE.md`。

---

## 经典引擎算法（自研）

- **立体声中心提取**：主唱居中 → mid/side 能量比作为置信度
- **REPET 背景建模**：伴奏具有重复性 → 时间轴滑动中值估计重复背景，偏离者判为人声（Rafii & Pardo 2013）
- **维纳式软掩码** + 频率向中值平滑（抑制"音乐噪声"）→ 两轨相加严格等于原曲
- **HPSS**（Fitzgerald 2010）：谐波/打击中值滤波，近似拆分 drums/bass/other
- **分段重叠-叠加**：长文件分块推理，互补交叉淡出，峰值内存恒定

> 在仓库自带合成样例（`high` 档）上人声 SDR ≈ 12.5 dB；真实歌曲建议使用 AI 引擎。

---

## 技术调研与来源标注

- 主流与前沿分离技术综述：见 [`docs/RESEARCH.md`](docs/RESEARCH.md)
- 开源实现借鉴清单（含仓库地址、许可证、借鉴内容）：见 `docs/RESEARCH.md` 第 3 节
- 闭源竞品黑盒分析：见 [`docs/CLOSED_SOURCE_ANALYSIS.md`](docs/CLOSED_SOURCE_ANALYSIS.md)
- 架构与技术栈：见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

**核心开源依赖及其许可证：**

| 依赖 | 许可证 | 用途 |
|---|---|---|
| Demucs v4 (HTDemucs) | 代码 MIT，权重许可见上游 | 高质量 4-stem（可选） |
| python-audio-separator / UVR | MIT | MDX-Net / VR / RoFormer 模型库（可选） |
| MUSDB18 / MUSDB18-HQ | 见数据集页面 | 评测数据集（不随仓库分发） |

> ⚠️ **模型权重**的许可证独立于代码。部分权重（尤其是 6 源 Demucs、社区 RoFormer/MDX 权重）可能仅限研究或需署名，**商用前请逐一核验**对应权重页面。

---

## 测试

```bash
python -m pytest -q tests
# 或
python tools/run_checks.py          # pytest + HTTP 冒烟 + CLI 冒烟
python tools/synth_demo.py          # 生成合成样例
python tools/benchmark.py data/demo # 引擎 × 档位基准表
```

## 许可证

本项目代码采用 **MIT** 许可证（见 `LICENSE`）。第三方模型/库遵循各自许可证。

## 致谢

- Demucs: Alexandre Défossez / Meta & Kyutai
- Ultimate Vocal Remover: Anjok07 及社区
- python-audio-separator: Andrew Beveridge / nomadkaraoke
- BS-RoFormer / Mel-Band RoFormer / MDX-Net / HPSS / REPET 等论文作者与实现者

