"""CohereLabs/cohere-transcribe-2.0 inference wrapper with safe mini-batching & 10 ms timestamps."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .postprocess import collapse_repetition_loops, group_aligned_tokens

_NO_SPACE_LANGS = {"ja", "zh"}


def resolve_cohere_model_source(
    model_arg: str,
    project_root: Optional[Path] = None,
) -> tuple[str, bool]:
    """Return `(model_path_or_id, local_files_only)`, reusing local weights if present."""
    p = Path(model_arg)
    if p.exists():
        return str(p), True

    if model_arg == "CohereLabs/cohere-transcribe-2.0":
        candidates = []
        if project_root is not None:
            candidates.append(project_root / "models" / "cohere-transcribe-2.0")
            candidates.append(project_root.parent / "cohere_transcribe_v2_eval" / "hf_model")
        for cand in candidates:
            if (cand / "model.safetensors").exists() and (cand / "config.json").exists():
                return str(cand), True

    return model_arg, False


def select_device_and_dtype(device_arg: str = "auto", dtype_arg: str = "auto") -> tuple[str, torch.dtype]:
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    if dtype_arg == "auto":
        if device.startswith("cuda") and torch.cuda.is_available():
            cap = torch.cuda.get_device_capability(0)
            dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
        else:
            dtype = torch.float32
    else:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        dtype = mapping[dtype_arg.lower()]

    return device, dtype


class CohereASREngine:
    """Wrapper around CohereLabs/cohere-transcribe-2.0 supporting VAD segments and 10 ms alignment."""

    def __init__(
        self,
        model_id_or_path: str = "CohereLabs/cohere-transcribe-2.0",
        device: str = "auto",
        dtype: str = "auto",
        project_root: Optional[Path] = None,
    ):
        self.model_source, self.local_only = resolve_cohere_model_source(
            model_id_or_path, project_root=project_root
        )
        self.device_str, self.torch_dtype = select_device_and_dtype(device, dtype)

        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.model_source, local_files_only=self.local_only
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_source,
            dtype=self.torch_dtype,
            device_map=self.device_str,
            local_files_only=self.local_only,
            use_kernels=False,
        )
        self.model.eval()
        # Avoid per-chunk transformers warning when overriding max_new_tokens
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.max_length = None
        self.load_sec = round(time.perf_counter() - t0, 2)
        self.idle_vram_mb = (
            round(torch.cuda.memory_allocated() / (1024**2), 1)
            if self.device_str.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )

    def _infer_clip(
        self,
        clip_16k: np.ndarray,
        language: Optional[str],
        transcript_mode: str,
        batch_size: int,
        timestamps: bool,
        dedup_loops: bool,
        max_new_tokens: int,
        time_offset: float = 0.0,
    ) -> tuple[str, list[dict]]:
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
            CohereAsrV2AlignmentLogits,
        )

        clip_dur = len(clip_16k) / 16000.0
        inputs = self.processor.apply_transcription_request(
            clip_16k, language=language, transcript_mode=transcript_mode
        )
        chunk_index = inputs["audio_chunk_index"]
        n_chunks = len(chunk_index)

        chunk_texts: list[str] = []
        wt_list: list[torch.Tensor] = []
        wb_list: list[torch.Tensor] = []

        for start in range(0, n_chunks, batch_size):
            end = min(start + batch_size, n_chunks)
            mini = {
                k: (
                    v[start:end].to(device=self.model.device, dtype=self.model.dtype)
                    if torch.is_floating_point(v)
                    else v[start:end].to(device=self.model.device)
                )
                for k, v in inputs.items()
                if isinstance(v, torch.Tensor)
            }
            with torch.inference_mode():
                out = self.model.generate(
                    **mini,
                    max_new_tokens=max_new_tokens,
                    return_alignment_logits=timestamps,
                )
            seqs = out.sequences if timestamps else out
            for txt in self.processor.decode(seqs, skip_special_tokens=True):
                t = txt.strip()
                if dedup_loops:
                    t = collapse_repetition_loops(t)
                chunk_texts.append(t)

            if timestamps:
                wt_list.append(out.alignment_logits.word_timestamp_logits.cpu())
                if getattr(out.alignment_logits, "word_boundary_logits", None) is not None:
                    wb_list.append(out.alignment_logits.word_boundary_logits.cpu())
            del mini, out

        is_spaced = language is not None and language not in _NO_SPACE_LANGS
        sep = " " if is_spaced else ""
        full_text = sep.join(t for t in chunk_texts if t).strip()

        segments: list[dict] = []
        if timestamps and wt_list and full_text:
            try:
                combined = CohereAsrV2AlignmentLogits(
                    word_timestamp_logits=torch.cat(wt_list, dim=0),
                    word_boundary_logits=torch.cat(wb_list, dim=0) if wb_list else None,
                )
                aligned = self.processor.align_word_timestamps(
                    chunk_texts,
                    combined,
                    inputs["attention_mask"],
                    language=language,
                    audio_chunk_index=chunk_index,
                )
                entry = aligned[0] if isinstance(aligned, list) else aligned
                tokens = entry.get("chunks", [])
                segments = group_aligned_tokens(
                    tokens, time_offset=time_offset, is_spaced_lang=is_spaced
                )
            except Exception:
                segments = []

        if not segments and full_text:
            segments = [
                {
                    "start": round(time_offset, 3),
                    "end": round(time_offset + clip_dur, 3),
                    "text": full_text,
                }
            ]
        return full_text, segments

    def transcribe_track(
        self,
        audio_16k: np.ndarray,
        vad_segments: Optional[list[dict]] = None,
        language: Optional[str] = "ja",
        transcript_mode: str = "verbatim",
        batch_size: int = 1,
        timestamps: bool = True,
        dedup_loops: bool = True,
        max_new_tokens_short: int = 256,
        max_new_tokens_long: int = 448,
    ) -> dict:
        """Transcribe a full 16 kHz mono track (either VAD-segmented or whole-track)."""
        is_cuda = self.device_str.startswith("cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        dur = len(audio_16k) / 16000.0
        is_spaced = language is not None and language not in _NO_SPACE_LANGS
        sep = " " if is_spaced else ""

        if vad_segments is not None:
            texts: list[str] = []
            all_segs: list[dict] = []
            for seg in vad_segments:
                s_idx = int(seg["start"] * 16000)
                e_idx = int(seg["end"] * 16000)
                clip = audio_16k[s_idx:e_idx]
                if len(clip) < 1600:
                    continue
                seg_dur = len(clip) / 16000.0
                max_tok = max_new_tokens_long if seg_dur > 15.0 else max_new_tokens_short
                txt, segs = self._infer_clip(
                    clip,
                    language=language,
                    transcript_mode=transcript_mode,
                    batch_size=batch_size,
                    timestamps=timestamps,
                    dedup_loops=dedup_loops,
                    max_new_tokens=max_tok,
                    time_offset=float(seg["start"]),
                )
                if txt:
                    texts.append(txt)
                    all_segs.extend(segs)
            full_text = sep.join(texts).strip()
        else:
            full_text, all_segs = self._infer_clip(
                audio_16k,
                language=language,
                transcript_mode=transcript_mode,
                batch_size=batch_size,
                timestamps=timestamps,
                dedup_loops=dedup_loops,
                max_new_tokens=max_new_tokens_long,
                time_offset=0.0,
            )

        if is_cuda:
            torch.cuda.synchronize()
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        else:
            peak_vram_mb = 0.0

        elapsed = round(time.perf_counter() - t0, 2)
        rtfx = round(dur / elapsed, 2) if elapsed > 0 else 0.0
        return {
            "text": full_text,
            "segments": all_segs,
            "elapsed_sec": elapsed,
            "rtfx": rtfx,
            "peak_vram_mb": peak_vram_mb,
        }
