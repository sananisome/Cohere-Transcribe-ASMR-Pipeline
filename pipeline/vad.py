"""TransWithAI/whisper-vad (Whisper-Vad-EncDec-ASMR-onnx) self-contained segmenter."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
from transformers import WhisperFeatureExtractor


def resolve_vad_files(
    vad_model_arg: str = "",
    vad_repo: str = "TransWithAI/Whisper-Vad-EncDec-ASMR-onnx",
    project_root: Optional[Path] = None,
) -> tuple[Path, Optional[Path]]:
    """Locate local Whisper-VAD ONNX files or download them from Hugging Face Hub."""
    candidates: list[Path] = []
    if vad_model_arg:
        p = Path(vad_model_arg)
        candidates.append(p / "model.onnx" if p.is_dir() else p)

    if project_root is not None:
        candidates.append(project_root / "models" / "vad" / "model.onnx")
        candidates.append(project_root.parent / "ASR Transcription Studio" / "models" / "vad" / "model.onnx")

    for onnx_path in candidates:
        if onnx_path.exists():
            meta_cand = onnx_path.with_name("model_metadata.json")
            if not meta_cand.exists():
                meta_cand = onnx_path.with_name(onnx_path.stem + "_metadata.json")
            return onnx_path, (meta_cand if meta_cand.exists() else None)

    from huggingface_hub import hf_hub_download

    # Check Hugging Face local cache (e.g. Modal persistent Volume /cache/hf) before hitting network
    try:
        onnx_cached = Path(hf_hub_download(repo_id=vad_repo, filename="model.onnx", local_files_only=True))
        meta_cached: Optional[Path] = None
        try:
            meta_cached = Path(
                hf_hub_download(repo_id=vad_repo, filename="model_metadata.json", local_files_only=True)
            )
        except Exception:
            meta_cached = None
        print(f"[*] 已复用缓存的 Whisper-VAD: {onnx_cached}")
        return onnx_cached, meta_cached
    except Exception:
        pass

    print(f"[*] 未在本地或缓存找到 Whisper-VAD，正在从 {vad_repo} 下载...")
    onnx_dl = Path(hf_hub_download(repo_id=vad_repo, filename="model.onnx"))
    meta_dl: Optional[Path] = None
    try:
        meta_dl = Path(hf_hub_download(repo_id=vad_repo, filename="model_metadata.json"))
    except Exception:
        meta_dl = None
    return onnx_dl, meta_dl


class WhisperVADSegmenter:
    """Silero-style hysteresis speech segmenter backed by Whisper-VAD ONNX."""

    def __init__(
        self,
        model_path: str | Path,
        metadata_path: str | Path | None = None,
        num_threads: int = 4,
    ):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if metadata_path and Path(metadata_path).exists():
            self.metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        else:
            self.metadata = {
                "frame_duration_ms": 20,
                "total_duration_ms": 30000,
            }

        # Use offline default WhisperFeatureExtractor (matches openai/whisper-base 80-mel 30s)
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=80,
            sampling_rate=16000,
            hop_length=160,
            chunk_length=30,
            n_fft=400,
            padding_value=0.0,
        )

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = max(1, num_threads)
        opts.intra_op_num_threads = max(1, num_threads)
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        self.sample_rate = 16000
        self.frame_duration_ms = int(self.metadata.get("frame_duration_ms", 20))
        self.chunk_duration_ms = int(self.metadata.get("total_duration_ms", 30000))
        self.chunk_samples = int(self.chunk_duration_ms * self.sample_rate / 1000)

    def forward_probs(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute 20 ms frame speech probabilities for the full 16 kHz mono waveform."""
        all_probs: list[np.ndarray] = []
        total_len = len(audio_16k)
        for start in range(0, total_len, self.chunk_samples):
            chunk = audio_16k[start : start + self.chunk_samples]
            if len(chunk) < self.chunk_samples:
                chunk = np.pad(chunk, (0, self.chunk_samples - len(chunk)), mode="constant")
            feats = self.feature_extractor(
                chunk, sampling_rate=self.sample_rate, return_tensors="np"
            ).input_features
            logits = self.session.run(self.output_names, {self.input_name: feats})[0][0]
            probs = 1.0 / (1.0 + np.exp(-logits))
            all_probs.append(probs)
        return np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)

    def segment(
        self,
        audio_16k: np.ndarray,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        speech_pad_ms: int = 100,
        max_speech_duration_s: float = 25.0,
    ) -> tuple[list[dict], dict]:
        """Extract speech intervals `[start, end]` (in seconds) with Silero-style hysteresis."""
        t0 = time.perf_counter()
        probs = self.forward_probs(audio_16k)
        audio_dur = len(audio_16k) / self.sample_rate
        if len(probs) == 0:
            return [], {
                "vad_elapsed_sec": round(time.perf_counter() - t0, 2),
                "num_segments": 0,
                "speech_sec": 0.0,
                "speech_ratio_pct": 0.0,
            }

        fd = self.frame_duration_ms
        min_speech_frames = int(min_speech_duration_ms / fd)
        min_silence_frames = int(min_silence_duration_ms / fd)
        pad_frames = int(speech_pad_ms / fd)
        max_speech_frames = (
            int(max_speech_duration_s * 1000 / fd)
            if max_speech_duration_s != float("inf")
            else len(probs)
        )
        neg_threshold = max(threshold - 0.15, 0.01)

        triggered = False
        speeches: list[dict] = []
        current: dict = {}
        current_probs: list[float] = []
        temp_end = 0

        for i, p in enumerate(probs):
            if triggered:
                current_probs.append(float(p))

            if p >= threshold and not triggered:
                triggered = True
                current["start"] = i
                current_probs = [float(p)]
                continue

            if triggered and "start" in current:
                if i - current["start"] > max_speech_frames:
                    current["end"] = current["start"] + max_speech_frames
                    if current_probs:
                        current["avg_prob"] = float(np.mean(current_probs))
                    speeches.append(current)
                    current = {}
                    current_probs = []
                    triggered = False
                    temp_end = 0
                    continue

            if p < neg_threshold and triggered:
                if not temp_end:
                    temp_end = i
                if i - temp_end >= min_silence_frames:
                    current["end"] = temp_end
                    if current["end"] - current["start"] >= min_speech_frames:
                        seg_p = current_probs[: temp_end - current["start"]]
                        if seg_p:
                            current["avg_prob"] = float(np.mean(seg_p))
                        speeches.append(current)
                    current = {}
                    current_probs = []
                    triggered = False
                    temp_end = 0
            elif p >= threshold and temp_end:
                temp_end = 0

        if triggered and "start" in current:
            current["end"] = len(probs)
            if current["end"] - current["start"] >= min_speech_frames:
                if current_probs:
                    current["avg_prob"] = float(np.mean(current_probs))
                speeches.append(current)

        # Apply padding and clamp to actual audio duration
        max_audio_frames = int(round(audio_dur * 1000 / fd))
        for idx, s in enumerate(speeches):
            s["start"] = max(0, s["start"] - pad_frames) if idx == 0 else max(speeches[idx - 1]["end"], s["start"] - pad_frames)
            if idx < len(speeches) - 1:
                s["end"] = min(speeches[idx + 1]["start"], s["end"] + pad_frames)
            else:
                s["end"] = min(max_audio_frames, s["end"] + pad_frames)

        segments: list[dict] = []
        for s in speeches:
            st = round(s["start"] * fd / 1000.0, 3)
            ed = round(min(audio_dur, s["end"] * fd / 1000.0), 3)
            if ed - st >= 0.1:
                segments.append(
                    {
                        "start": st,
                        "end": ed,
                        "avg_prob": round(float(s.get("avg_prob", 0.0)), 4),
                    }
                )

        total_speech = sum(s["end"] - s["start"] for s in segments)
        elapsed = time.perf_counter() - t0
        stats = {
            "vad_elapsed_sec": round(elapsed, 2),
            "num_segments": len(segments),
            "speech_sec": round(total_speech, 2),
            "speech_ratio_pct": round((total_speech / audio_dur * 100.0) if audio_dur > 0 else 0.0, 1),
        }
        return segments, stats
