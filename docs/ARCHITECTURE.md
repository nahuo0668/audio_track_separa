# audio_track_separa · 架构与技术栈

> 项目根目录：`F:\code-chs\audio_track_separa`
> 入口：`ats serve`（Web UI，默认 `http://127.0.0.1:8765`）或 `python -m audio_track_separa`。

---

## 1. 概览

```
输入音频
    │
    ▼
┌─────────────┐      ┌──────────────────┐      ┌─────────────────┐
│ Separation  │─────▶│  SeparationRunner│─────▶│   池化执行器     │
│ Spec（请求） │      │ （编排层）         │      │ JobManager+SQLite│
└─────────────┘      └──────────────────┘      └─────────────────┘
                                                    │
                                                    ▼
                                          ┌─────────────────┐
                                          │ SeparationEngine│
                                          │  (适配器模式)     │
                                          └────────┬────────┘
                                                   ├──────────┬──────────┬─────────┐
                                              ┌──▼──┐   ┌──▼──┐   ┌──▼──┐
                                              │classical│   │demucs │   │audio- │
                                              │  DSP  │   │ v4  │   │separator│
                                              └───────┘   └─────┘   └───────┘
                                                   │
                                                   ▼
                                          stems → postprocess → 导出 (WAV/FLAC/MP3)
```

核心设计原则：

- **混合式引擎**：内置零依赖经典 DSP（NumPy 即可运行）；PyTorch / ONNX / audio-separator 均为可选适配器，缺失时优雅降级。
- **适配器 + 注册表**：所有后端实现同一接口 `SeparationEngine`，上层（HTTP API / CLI / 任务队列）对模型来源无感知，易扩展新模型（如 MSST、ONNX、Diffusion）。
- **不变量**：默认后处理保持 `vocals + instrumental == mix`（可完美重建），便于 A/B 对比与原曲回退。
- **本机优先**：全流程在本机完成；Web 服务绑定 `127.0.0.1`，数据不离开本机。

---

## 2. 目录结构（源码层）

```
audio_track_separa/
├── __init__.py, __main__.py, cli.py        # 入口与命令行
├── config.py                               # 路径、设备探测、ffmpeg发现
├── audio/
│   ├── io.py      # ffmpeg 子进程解码/编码；wave 纯 Python 兜底
│   ├── stft.py    # 完美重建的 STFT/iSTFT（WOLA，汉宁窗，窗和归一化）
│   └── dsp.py     # 重采样、mid/side、滑动中值、软掩码、响度/限幅/淡入淡出
├── engines/
│   ├── base.py          # ModelSpec / SeparationRequest / Result / 注册契约
│   ├── registry.py      # 引擎注册表、可用性探测、质量档位、目标解析
│   ├── classical.py     # 中心提取 + REPET 时间中值背景 + 软掩码 + HPSS（自研）
│   ├── demucs_engine.py # Demucs v4 / HTDemucs 适配器（demucs.api）
│   └── audiosep_engine.py # UVR 模型库适配器（MDX-Net / VR / MDXC-RoFormer）
├── pipeline/
│   ├── separator.py   # 编排：模型解析 → 推理 → 多模型集成 → 后处理 → 导出
│   ├── ensemble.py    # 多模型融合（波形/谱域：avg/median/min/max）
│   └── postprocess.py # 降噪、去混响、伴奏残留抑制、重建约束、响度归一化
├── jobs/
│   ├── store.py       # SQLite 持久化（jobs 表，WAL 模式，线程安全）
│   └── manager.py     # ThreadPoolExecutor 队列、进度节流、取消、历史
└── server/
    ├── api.py      # 标准库 HTTP（ThreadingHTTPServer），JSON 合同，Range 音频流
    └── static/     # index.html / styles.css / app.js（前端单页应用）
```

运行时数据（可配置，默认 `F:\code-chs\audio_track_separa\data`）：

```
data/
├── jobs.db          # 任务元数据与结果
├── uploads/         # 用户上传的原始文件
├── outputs/         # 分离出的音轨，以 job id 为子目录
├── models/          # 下载的 AI 模型权重（不随仓库提交）
└── cache/
```

---

## 3. 技术栈（按优先级）

| 层 | 核心依赖 | 可选依赖（AI） |
|---|---|---|
| 运行期 | Python 3.10+, NumPy | — |
| 音频 I/O | ffmpeg（外部二进制，自动发现） | — |
| DSP | SciPy（推荐，更好的重采样） | — |
| AI 后端 | — | PyTorch, torchaudio, demucs, audio-separator, onnxruntime |
| Web | Python 标准库 `http.server`（始终可用） | fastapi + uvicorn（可选生产适配） |
| 持久化 | sqlite3 | — |
| 测试 | pytest | — |

启动顺序：`get_settings()`（探测 ffmpeg/设备）→ `get_job_manager()`（打开 SQLite，重置异常中断任务）→ `serve()`（绑定端口，浏览器自动打开）。

---

## 4. 接口契约

### 4.1 引擎层（Python）

```python
class SeparationEngine:
    name: str
    label: str
    requires: Tuple[str, ...]          # 需要导入的 Python 模块
    @classmethod
    def probe() -> (available: bool, reason: str)
    def models() -> List[ModelSpec]
    def separate(request, model_id=None) -> SeparationResult
```

`ModelSpec` 包含：`id, engine, arch, friendly_name, stems, size_mb, sdr, license, source, notes, download_url`。

### 4.2 HTTP API（供前端与外部脚本调用）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/system` | 版本、设备、引擎/模型/档位列表 |
| GET | `/api/engines` | 引擎可用性清单 |
| POST | `/api/upload?name=...` |  raw body 上传音频，返回路径与探测信息 |
| POST | `/api/jobs` | 创建分离任务，返回 `job_id` |
| GET | `/api/jobs` | 任务列表 |
| GET | `/api/jobs/{id}` | 任务状态、进度、结果（含 peaks、stems、log） |
| POST | `/api/jobs/{id}/cancel` | 取消任务 |
| DELETE | `/api/jobs/{id}` | 删除任务及产物 |
| GET | `/api/jobs/{id}/audio/{stem}` | 音频流（支持 `Range` 请求，可 seek），`?download=1` 强制下载 |

创建任务的 JSON 示例：

```json
{
  "input_path": "data/uploads/20240616-xxx.wav",
  "stems": ["vocals", "instrumental"],
  "engine": "auto",
  "model": null,
  "preset": "high",
  "overrides": {"aggression": 0},
  "postprocess": {"denoise": 0.4},
  "ensemble_models": [["audio-separator", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"]],
  "ensemble_algorithm": "avg_wave",
  "output_format": "wav",
  "preview_seconds": 30,
  "file_prefix": ""
}
```

### 4.3 CLI（`ats`）

```
ats serve [--host 127.0.0.1] [--port 8765] [--no-browser]
ats separate INPUT [-o OUT] [--engine auto] [--model ID] [--preset high]
                [--stems vocals,instrumental] [--format wav] [--preview N]
                [--aggression N] [--denoise N] [--dereverb N] [--reduce-bleed N]
ats engines | models | doctor | demo | eval --est DIR --ref DIR
```

示例：

```bash
ats separate song.mp3 --preset high --stems vocals,instrumental
ats doctor
ats models
```

---

## 5. 关键算法说明（本项目自行实现）

| 算法 | 位置 | 来源 |
|---|---|---|
| WOLA STFT/iSTFT（完美重建） | `audio/stft.py` | 经典加权叠加，汉宁窗 + 窗和归一化 |
| 中心声像置信度 | `engines/classical.py` | 立体声 mid/side 能量比 |
| REPET 背景建模 | `engines/classical.py` | Rafii & Pardo, IEEE TASLP 2013 |
| 软掩码 + 频率平滑 | `engines/classical.py` + `audio/dsp.py` | 维纳式软掩码，谱减（Boll 1979） |
| HPSS | `engines/classical.py` | Fitzgerald, IEEE SPL 2010 |
| 分段重叠-叠加推理 | `engines/classical.py` | 与 Demucs `shifts`/`overlap` 及 MDX 分块推理思想一致（自行实现） |
| 多模型集成 | `pipeline/ensemble.py` | UVR/audio-separator 集成预设思路（自行实现） |
| 降噪/去混响/残留抑制 | `pipeline/postprocess.py` | 谱减与光谱减重混响（Boll 1979；Lebart 2001） |

---

## 6. 性能与内存策略

- **分段处理**：长文件按 `chunk_seconds`（默认 30 s）切片，带互补交叉淡出重叠叠加，峰值内存与文件长度无关；
- **STFT 阶梯**：默认 `n_fft=4096, hop=1024`，对 44.1 kHz 立体声，12 分钟歌曲单次前向峰值内存约几百 MB（AI 引擎按其实际占用）；
- **单任务队列**：默认 `max_workers=1`（GPU 场景避免显存抢占）；可通过 `ATS_MAX_WORKERS` 调整；
- **进度节流**：HTTP 接口每 150 ms 刷新一次 SQLite，前端每 420 ms 轮询，避免 I/O 过频；
- **CPU 兜底**：未安装 PyTorch/onnxruntime 时，经典 DSP 引擎仍可完整运行，12 秒样例在本机 CPU 约 1.6 s（≈13× 实时）；AI 模型需按各自库说明安装 CUDA/ONNX 运行时。

---

## 7. 扩展指南

1. **新增 AI 后端**：继承 `SeparationEngine`，实现 `probe()`、`models()`、`separate()`，注册到 `engines/registry.py` 的 `_ENGINE_CLASSES` 即可自动出现在 `/api/engines` 与 UI 选项中。
2. **新增集成算法**：在 `pipeline/ensemble.py` 的 `ALGORITHMS` 与 `ensemble_stems` 中追加；前端下拉框自动从 `/api/system` 读取。
3. **前端**：修改 `audio_track_separa/server/static/` 下的三个静态文件，重启 `ats serve` 即生效，无需编译。

---

## 8. 兼容性提示

- **模型权重许可**：Demucs 权重许可不明（部分可能 CC-BY-NC）；UVR/RoFormer/MDX 社区权重商用前请核验；
- ** ffmpeg**：非 WAV 格式的解码/编码依赖 ffmpeg；Linux/macOS 可用包管理器安装，Windows 可用 winget/choco/scoop，或设置 `ATS_FFMPEG` 指定路径；
- **GPU**：自动检测 CUDA（PyTorch）/MPS/DirectML（ONNX）；若只需 CPU，保持默认即可。
