"""Run Cohere-Transcribe-ASMR-Pipeline on Modal Serverless GPUs (modeled on ChickenRice)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

APP_NAME = "cohere-transcribe-asmr"
VOLUME_NAME = "cohere-transcribe-asmr-cache"

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install(
        "torch",
        "torchaudio",
        "transformers[audio] @ git+https://github.com/huggingface/transformers",
        "accelerate",
        "onnxruntime",
        "soundfile",
        "librosa",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(
        str(PROJECT_ROOT / "pipeline"),
        remote_path="/app/pipeline",
        ignore=["__pycache__", "*.pyc"],
    )
)


@app.cls(
    image=image,
    gpu="L4",
    timeout=1800,
    volumes={"/cache": cache_volume},
)
class CohereASMRWorker:
    """Modal remote GPU worker keeping VAD + Cohere models cached across files."""

    @modal.enter()
    def setup(self):
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        from pipeline.vad import WhisperVADSegmenter, resolve_vad_files

        self._vad_model = None
        self._vad_fn = (WhisperVADSegmenter, resolve_vad_files)
        self._asr_engines: dict[str, object] = {}

    def _get_vad(self, vad_repo: str, vad_threads: int):
        if self._vad_model is None:
            WhisperVADSegmenter, resolve_vad_files = self._vad_fn
            onnx_path, meta_path = resolve_vad_files("", vad_repo=vad_repo, project_root=Path("/app"))
            self._vad_model = WhisperVADSegmenter(onnx_path, metadata_path=meta_path, num_threads=vad_threads)
            cache_volume.commit()
        return self._vad_model

    def _get_asr(self, model_id: str):
        if model_id not in self._asr_engines:
            from pipeline.asr import CohereASREngine

            self._asr_engines[model_id] = CohereASREngine(
                model_id_or_path=model_id, device="auto", dtype="auto", project_root=Path("/app")
            )
            cache_volume.commit()
        return self._asr_engines[model_id]

    @modal.method()
    def process_audio(self, filename: str, audio_bytes: bytes, opts: dict) -> dict:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        from pipeline.audio import load_media_16k
        from pipeline.postprocess import merge_binaural_segments
        from pipeline.subtitles import export_subtitles

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_path = td_path / filename
            in_path.write_bytes(audio_bytes)
            out_dir = td_path / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            base_out = out_dir / in_path.stem

            channels, dur, stereo_info = load_media_16k(
                in_path, corr_threshold=float(opts.get("binaural_corr_threshold", 0.85))
            )

            mode = opts.get("channel_mode", "mix")
            if mode in ("left", "right") and mode not in channels:
                mode = "mix"
            elif mode == "binaural" and (not stereo_info["is_stereo"] or not stereo_info["is_binaural"]):
                mode = "mix"

            vad_seg = (
                self._get_vad(
                    opts.get("vad_repo", "TransWithAI/Whisper-Vad-EncDec-ASMR-onnx"),
                    int(opts.get("vad_threads", 4)),
                )
                if opts.get("vad_enabled", True)
                else None
            )
            asr_engine = self._get_asr(opts.get("model", "CohereLabs/cohere-transcribe-2.0"))

            lang = opts.get("language", "ja")
            if str(lang).lower() in ("auto", "none", ""):
                lang = None

            def run_ch(ch_name: str):
                arr = channels[ch_name]
                v_segs, v_stats = (None, None)
                if vad_seg is not None:
                    v_segs, v_stats = vad_seg.segment(
                        arr,
                        threshold=float(opts.get("vad_threshold", 0.5)),
                        min_speech_duration_ms=int(opts.get("vad_min_speech_ms", 250)),
                        min_silence_duration_ms=int(opts.get("vad_min_silence_ms", 500)),
                        speech_pad_ms=int(opts.get("vad_speech_pad_ms", 100)),
                        max_speech_duration_s=float(opts.get("vad_max_speech_s", 25.0)),
                    )
                res = asr_engine.transcribe_track(
                    arr,
                    vad_segments=v_segs,
                    language=lang,
                    transcript_mode=opts.get("transcript_mode", "verbatim"),
                    batch_size=int(opts.get("batch_size", 1)),
                    timestamps=bool(opts.get("timestamps", True)),
                    dedup_loops=bool(opts.get("dedup_loops", True)),
                )
                return res, v_stats

            formats = list(opts.get("output_formats", ["srt", "lrc"]))
            format_subdir = bool(opts.get("format_subdir", True))
            ear_subdir = opts.get("ear_subdir", "LR")
            split_ear_lr = bool(opts.get("split_ear_lr", True))
            written: list[Path] = []
            telemetry: dict = {"duration_sec": round(dur, 2), "effective_mode": mode, "stereo_info": stereo_info}

            if mode == "binaural":
                res_l, vad_l = run_ch("left")
                res_r, vad_r = run_ch("right")
                merged = merge_binaural_segments(
                    res_l["segments"], res_r["segments"], label_mode=opts.get("binaural_label", "tag")
                )
                meta = {
                    "file": filename,
                    "duration_sec": round(dur, 2),
                    "channel_mode": "binaural",
                    "stereo_info": stereo_info,
                    "vad_left": vad_l,
                    "vad_right": vad_r,
                }
                written.extend(
                    export_subtitles(merged, base_out, formats, meta=meta, format_subdir=format_subdir)
                )
                if opts.get("save_ear_subtitles", True):
                    ear_fmts = [f for f in formats if f in ("srt", "vtt", "lrc", "txt")] or ["srt"]
                    written.extend(
                        export_subtitles(
                            res_l["segments"],
                            base_out,
                            ear_fmts,
                            format_subdir=format_subdir,
                            ear_tag="L",
                            ear_subdir=ear_subdir,
                            split_ear_lr=split_ear_lr,
                        )
                    )
                    written.extend(
                        export_subtitles(
                            res_r["segments"],
                            base_out,
                            ear_fmts,
                            format_subdir=format_subdir,
                            ear_tag="R",
                            ear_subdir=ear_subdir,
                            split_ear_lr=split_ear_lr,
                        )
                    )
                telemetry["peak_vram_mb"] = max(res_l["peak_vram_mb"], res_r["peak_vram_mb"])
                telemetry["asr_sec"] = round(res_l["elapsed_sec"] + res_r["elapsed_sec"], 2)
            else:
                res, vad_stats = run_ch(mode)
                meta = {
                    "file": filename,
                    "duration_sec": round(dur, 2),
                    "channel_mode": mode,
                    "stereo_info": stereo_info,
                    "vad": vad_stats,
                }
                written.extend(
                    export_subtitles(
                        res["segments"],
                        base_out,
                        formats,
                        meta=meta,
                        full_text=res["text"],
                        format_subdir=format_subdir,
                    )
                )
                telemetry["peak_vram_mb"] = res["peak_vram_mb"]
                telemetry["asr_sec"] = res["elapsed_sec"]

            outputs = {p.relative_to(out_dir).as_posix(): p.read_text(encoding="utf-8") for p in written}
            return {"outputs": outputs, "telemetry": telemetry}


def build_modal_options(defaults: dict, **overrides) -> dict:
    opts = {
        "model": defaults.get("model", "CohereLabs/cohere-transcribe-2.0"),
        "language": defaults.get("language", "ja"),
        "transcript_mode": defaults.get("transcript_mode", "verbatim"),
        "channel_mode": defaults.get("channel_mode", "mix"),
        "binaural_corr_threshold": defaults.get("binaural_corr_threshold", 0.85),
        "binaural_label": defaults.get("binaural_label", "tag"),
        "save_ear_subtitles": defaults.get("save_ear_subtitles", True),
        "ear_subdir": defaults.get("ear_subdir", "LR"),
        "split_ear_lr": defaults.get("split_ear_lr", True),
        "vad_enabled": defaults.get("vad_enabled", True),
        "vad_repo": defaults.get("vad_repo", "TransWithAI/Whisper-Vad-EncDec-ASMR-onnx"),
        "vad_threshold": defaults.get("vad_threshold", 0.5),
        "vad_min_speech_ms": defaults.get("vad_min_speech_ms", 250),
        "vad_min_silence_ms": defaults.get("vad_min_silence_ms", 500),
        "vad_speech_pad_ms": defaults.get("vad_speech_pad_ms", 100),
        "vad_max_speech_s": defaults.get("vad_max_speech_s", 25.0),
        "vad_threads": defaults.get("vad_threads", 4),
        "timestamps": defaults.get("timestamps", True),
        "batch_size": defaults.get("batch_size", 1),
        "dedup_loops": defaults.get("dedup_loops", True),
        "output_formats": defaults.get("output_formats", ["srt", "lrc"]),
        "format_subdir": defaults.get("format_subdir", True),
    }
    opts.update({k: v for k, v in overrides.items() if v is not None})
    return opts


_MODAL_GPU_RATES_PER_HR = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100": 2.50,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
}
_MODAL_CPU_MEM_OVERHEAD_PER_HR = 0.07


def estimate_modal_cost(gpu: str, elapsed_sec: float) -> float:
    """Estimate Modal compute cost in USD from GPU type and active execution duration."""
    rate = _MODAL_GPU_RATES_PER_HR.get((gpu or "L4").upper(), 0.80) + _MODAL_CPU_MEM_OVERHEAD_PER_HR
    return rate * max(0.0, elapsed_sec) / 3600.0


def query_modal_billing_summary() -> dict | None:
    """Query current month billing summary from Modal safely without failing the run."""
    try:
        summary = modal.Workspace.from_context().billing.summary("this month")
        return {
            "metered_cost": float(summary.metered_cost),
            "billed_cost": float(summary.billed_cost),
        }
    except Exception:
        return None


def format_modal_quota_line(
    file_cost: float,
    session_cost: float,
    cur_summary: dict | None,
    initial_summary: dict | None,
    monthly_credit: float = 30.0,
) -> str:
    """Format a concise Chinese status line summarizing Modal per-file cost and remaining credit."""
    parts = [f"本曲估算约 ${file_cost:.4f}", f"本轮累计 ~${session_cost:.4f}"]
    if cur_summary is not None:
        base_metered = initial_summary["metered_cost"] if initial_summary is not None else cur_summary["metered_cost"]
        est_month_used = max(cur_summary["metered_cost"], base_metered + session_cost)
        parts.append(f"本月账面已用 ${est_month_used:.2f}（实扣 ${cur_summary['billed_cost']:.2f}）")
        if monthly_credit > 0:
            est_left = max(0.0, monthly_credit - est_month_used)
            parts.append(f"按月赠金 ${monthly_credit:.0f} 估算剩余 ~${est_left:.2f}")
    elif monthly_credit > 0:
        est_left = max(0.0, monthly_credit - session_cost)
        parts.append(f"未获取月度账单（按月赠金 ${monthly_credit:.0f} 扣减本轮剩余 ~${est_left:.2f}）")
    return "  [额度] " + " | ".join(parts)


def write_modal_outputs(
    outputs: dict[str, str],
    media_path: Path,
    output_dir: str,
    remote_stem: str = "upload",
    output_subdir: str = "",
) -> list[Path]:
    import infer as local_infer
    from pipeline.subtitles import map_remote_output_target

    base_out = local_infer.resolve_output_base(
        media_path, output_dir, output_subdir=output_subdir, create_dir=True
    )
    base_out.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for rel_path, content in outputs.items():
        target = map_remote_output_target(base_out, rel_path, remote_stem=remote_stem)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        written.append(target)
    return written


@app.local_entrypoint()
def main(
    input_path: str = "",
    gpu: str = "L4",
    model: str = "",
    language: str = "",
    transcript_mode: str = "",
    channel_mode: str = "binaural",
    binaural_label: str = "tag",
    ear_subdir: str = "",
    split_ear_lr: bool = True,
    vad: bool = True,
    vad_max_speech_s: float = 25.0,
    vad_min_silence_ms: int = 500,
    timestamps: bool = True,
    output_format: str = "srt,lrc",
    format_subdir: bool = True,
    output_dir: str = "",
    output_subdir: str = "auto",
    monthly_credit: float = 30.0,
    overwrite: bool = False,
    recursive: bool = True,
):
    """Submit local audio/video files to Modal GPU workers and write subtitles back locally."""
    import time
    import infer as local_infer
    from pipeline.audio import collect_media_files, prepare_cloud_upload

    if not input_path.strip():
        print("=" * 60)
        print("Cohere Transcribe 2.0 [Modal 云端 Serverless GPU 模式]")
        print("请拖入音频/视频文件或文件夹到此处，然后按回车（直接回车退出）:")
        try:
            input_path = input("> ").strip()
        except EOFError:
            input_path = ""
        if not input_path:
            return

    defaults = local_infer.load_config(PROJECT_ROOT / "config.json")
    formats = [f.strip().lower().lstrip(".") for f in output_format.split(",") if f.strip()] or ["srt"]
    opts = build_modal_options(
        defaults,
        model=model or None,
        language=language or None,
        transcript_mode=transcript_mode or None,
        channel_mode=channel_mode,
        binaural_label=binaural_label,
        ear_subdir=ear_subdir or None,
        split_ear_lr=split_ear_lr,
        vad_enabled=vad,
        vad_max_speech_s=vad_max_speech_s,
        vad_min_silence_ms=vad_min_silence_ms,
        timestamps=timestamps,
        output_formats=formats,
        format_subdir=format_subdir,
    )

    raw_items = [p for p in input_path.split(";") if p.strip()]
    media_files = collect_media_files(raw_items, recursive=recursive)
    if not media_files:
        print("[!] 未找到支持的音视频文件。")
        return

    effective_subdir = local_infer.resolve_effective_subdir(
        output_subdir,
        backend="modal",
        channel_mode=opts["channel_mode"],
        vad_enabled=opts["vad_enabled"],
        model=opts["model"],
        gpu=gpu,
    )

    pending = []
    for mp in media_files:
        base_out = local_infer.resolve_output_base(
            mp, output_dir, output_subdir=effective_subdir, create_dir=False
        )
        if not overwrite and local_infer.all_outputs_exist(
            base_out, formats, format_subdir=opts["format_subdir"]
        ):
            print(f"[SKIP] 已存在全部目标输出，跳过: {mp.name}")
        else:
            pending.append(mp)

    if not pending:
        print("[+] 所有文件均已处理完成。")
        return

    subdir_msg = f" | 输出子目录: {effective_subdir}" if (not output_dir and effective_subdir) else ""
    print(f"[*] 连接 Modal 云端 GPU ({gpu})，共 {len(pending)} 个待处理文件...{subdir_msg}")
    initial_billing = query_modal_billing_summary()
    session_cost = 0.0
    WorkerCls = CohereASMRWorker.with_options(gpu=gpu)
    worker = WorkerCls()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for idx, mp in enumerate(pending, 1):
            print(f"\n[{idx}/{len(pending)}] 本地预压缩并提交 Modal: {mp.name}")
            src_mb = mp.stat().st_size / (1024 * 1024)
            upload_path, remote_fname = prepare_cloud_upload(mp, td_path, stem="upload")
            payload = upload_path.read_bytes()
            up_mb = len(payload) / (1024 * 1024)
            if upload_path == mp:
                print(f"  原音频 ({src_mb:.2f} MB) 已小于 16k FLAC，直接原样上传 | 等待云端 {gpu} 推理...")
            else:
                print(f"  16k 16-bit FLAC 预压缩: {src_mb:.2f} MB -> {up_mb:.2f} MB | 等待云端 {gpu} 推理...")
            t_call0 = time.monotonic()
            res = worker.process_audio.remote(remote_fname, payload, opts)
            call_sec = time.monotonic() - t_call0
            saved = write_modal_outputs(
                res["outputs"],
                mp,
                output_dir,
                remote_stem="upload",
                output_subdir=effective_subdir,
            )
            tel = res["telemetry"]
            print(
                f"  [+] 完成: 时长 {tel['duration_sec']}s | ASR {tel['asr_sec']}s | "
                f"峰值显存 {tel['peak_vram_mb']} MB | 模式 {tel['effective_mode']}"
            )
            for sp in saved:
                print(f"      - {sp}")
            file_cost = estimate_modal_cost(gpu, call_sec)
            session_cost += file_cost
            cur_billing = query_modal_billing_summary()
            print(
                format_modal_quota_line(
                    file_cost,
                    session_cost,
                    cur_billing,
                    initial_billing,
                    monthly_credit=monthly_credit,
                )
            )
