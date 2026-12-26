# Cohere Transcribe 2.0 + Whisper-VAD ASMR 字幕生成流水线

参照 [`TransWithAI/Faster-Whisper-TransWithAI-ChickenRice`](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice) 的交互与工程设计，基于 **`CohereLabs/cohere-transcribe-2.0`** 与 **`TransWithAI/Whisper-Vad-EncDec-ASMR-onnx`** 实测优化后的本地 / Colab 批量音视频转写工具。

## 流水线架构

```text
音视频输入 (WAV/MP3/FLAC/MP4/MKV...)
  ├─▶ 16 kHz 解码 & 50 ms 帧能量立体声相关性分析 (L/R Corr)
  │     ├─ mix 模式：左右平均混音
  │     └─ binaural 模式：若判为独立双耳语音，自动分轨跑 L / R
  ├─▶ TransWithAI Whisper-VAD (ASMR 专用 ONNX)
  │     └─ 默认 max_speech=25s / min_silence=500ms / speech_pad=100ms
  │        （消除 ASMR 连续喘息触发的自回归死循环，且不断句）
  ├─▶ Cohere Transcribe 2.0 (2B, Apache 2.0)
  │     └─ batch_size=1 安全分块、use_kernels=False、自动 bf16/fp16、10 ms 词级对齐
  └─▶ 后处理与导出
        ├─ 正则折叠残余重复循环 (LOOP_RE)
        ├─ 双耳居中台词去重合并 + [L] / [R] 同时说话标记
        └─ 导出 SRT / VTT / LRC / TXT / JSON（支持断点跳过）
```

## 快速上手（Windows 拖拽运行）

将音视频文件或整个文件夹直接**拖放到以下任意 `.bat` 脚本**上即可（默认在原文件同级目录生成字幕）：

| 启动脚本 | 适用场景 | 核心参数 |
|---|---|---|
| `运行(标准混音)(GPU).bat` | 一般日语/多语音频、单人或轻度重叠 | `--channel_mode mix --output_format srt,lrc` |
| `运行(双耳分轨)(GPU).bat` | **ASMR 双耳左右独立说话、3P/多人音声** | `--channel_mode binaural --output_format srt,lrc` |
| `运行(快速Nano)(GPU).bat` | 450M 轻量版极速转写（约 0.9 GB） | `--model CohereLabs/cohere-transcribe-2.0-nano` |
| `运行(无VAD直出)(GPU).bat` | 含高密度持续环境音/SE（如水声、BGM） | `--no-vad --channel_mode mix` |

> 双击任意 `.bat` 不拖入文件时，也会进入交互式路径提示界面。

## 环境安装（Python 3.11+）

```bash
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
```

- 需确保系统已安装 `ffmpeg`（用于 `.mp3`/`.mp4`/`.mkv` 解码；纯 `.wav`/`.flac`/`.ogg` 可直接通过 `soundfile` 读取）。
- **离线模型目录**：程序会自动检测并使用本项目的 `models/cohere-transcribe-2.0/` 与 `models/vad/`（或通过 `--model` / `--vad_model` 指定路径）；若本地不存在则自动从 Hugging Face Hub 下载。

## 命令行常用参数

```bash
python infer.py <文件或目录...> [选项]
```

| 参数 | 默认值 (`config.json`) | 说明 |
|---|---|---|
| `--model` | `CohereLabs/cohere-transcribe-2.0` | 模型 ID 或本地权重路径（可换 `cohere-transcribe-2.0-nano`） |
| `--language` | `ja` | 14 种支持语言代码之一，设为 `auto` 自动检测 |
| `--transcript_mode` | `verbatim` | `verbatim`（保留口语/感叹词）或 `clean`（剔除填充词） |
| `--channel_mode` | `mix` | `mix` / `binaural`（自动分轨合并）/ `left` / `right` |
| `--binaural_label` | `tag` | 双耳独有台词前缀：`tag`（`[L]`/`[R]`）、`dash`（`-`）或 `none` |
| `--ear_subdir` | `LR` | 双耳分轨模式下 L/R 单耳字幕存放子文件夹（位于各格式目录下，如 `srt/LR/`；设为 `none` 则不额外建 `LR` 目录） |
| `--split_ear_lr / --no-split_ear_lr` | `--split_ear_lr` | 在 `LR/` 下进一步拆分为 `L/` 与 `R/` 子目录（如 `srt/LR/L/`、`srt/LR/R/`） |
| `--vad / --no-vad` | `--vad` | 是否启用 `TransWithAI/Whisper-Vad-EncDec-ASMR-onnx` |
| `--vad_max_speech_s` | `25.0` | 单段最长秒数（25s 可兼顾防死循环与不断长句） |
| `--vad_min_silence_ms` | `500` | 切段最小静音时长 |
| `--timestamps / --no-timestamps` | `--timestamps` | 是否启用 10 ms 词级对齐细切字幕 |
| `--output_format` | `srt` | 逗号分隔：`srt,vtt,lrc,txt,json` |
| `--format_subdir / --no-format_subdir` | `--format_subdir` | 按字幕格式分目录存放（如 `<输出目录>/srt/`、`lrc/`、`vtt/`、`txt/`、`json/`） |
| `--output_dir` | `""` | 自定义输出目录（留空则放在原文件旁） |
| `--overwrite` | `False` | 强制重新转写并覆盖已存在的输出文件 |

## 云端 GPU 调用（三种方案）

当本地无 NVIDIA 显卡或显存不足时，项目已完整接入 3 套云端 GPU 方案（均内置 **16 kHz FLAC 本地预压缩上传** 以节省上传时间，并自动将生成字幕回写至原音频旁）：

### 方案 A：Google Colab CLI 一键批量跑（`colab_infer.py`）
需安装官方 `google-colab-cli` 并确保 `colab` 位于 `PATH` 中，或通过 `--colab_bin` 指定路径。
1. **首次授权**（仅需 1 次）：在终端运行 `colab sessions` 会自动打开浏览器完成 Google 账号 OAuth2 登录（或在无浏览器环境通过 `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` 后加 `--auth_mode adc`）。
2. **拖拽运行**：直接将音视频文件或文件夹拖到 `运行(Colab云端GPU).bat` 上，或命令行执行：
   ```bash
   python colab_infer.py "音频路径" --gpu T4 --channel_mode binaural --output_format srt,lrc
   ```
   > 免费版账户若申请 L4/A100 返回 400 配额错误，请保留默认 `--gpu T4`。

### 方案 B：Antigravity `colab-mcp`（对话内直接调用 Colab GPU）
可将 `colab-mcp` 注册到你的全局 MCP 配置（如 `~/.gemini/config/mcp_config.json` 中的 `"colab-mcp"`）。
- 重载或开启新对话后，先在 MCP 面板或终端完成一次 Google 账号授权，之后即可直接在对话里让我申请 Colab GPU、上传样本并执行本流水线。
- 也可在 VS Code / IDE 中直接打开 [`colab/cohere_transcribe_2_colab.ipynb`](colab/cohere_transcribe_2_colab.ipynb)，选择 **Colab Kernel** 运行。

### 方案 C：Modal Serverless GPU（`modal_infer.py`，参照 ChickenRice）
适合无配额/多卡（`T4` / `L4` / `A10G` / `A100` / `H100`）按秒计费的高并发批处理，内置持久化 Volume（`cohere-transcribe-asmr-cache`），Whisper-VAD 与 Cohere 2B 权重仅在首次下载一次后永久缓存：
1. **首次登录**（仅需 1 次）：
   ```bash
   python -m modal token new
   ```
2. **拖拽运行**：将文件或文件夹拖到 `运行(Modal云端GPU).bat`（默认 L4 双耳分轨）或 `运行(Modal云端GPU-混音).bat`（L4 标准混音）上，或执行：
   ```bash
   python -m modal run modal_infer.py --gpu L4 --channel-mode binaural --output-format srt,lrc --input-path "音频路径"
   ```

