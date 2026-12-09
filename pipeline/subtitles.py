"""Multi-format subtitle and transcript exporters (SRT, VTT, LRC, TXT, JSON)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def _fmt_srt(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _fmt_lrc(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"[{m:02d}:{s:02d}.{cs:02d}]"


def _clean_segments(segments: list[dict]) -> list[dict]:
    cleaned = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        st = max(0.0, float(seg["start"]))
        ed = max(st + 0.05, float(seg["end"]))
        cleaned.append({**seg, "start": round(st, 3), "end": round(ed, 3), "text": text})
    return cleaned


def write_srt(segments: list[dict], out_path: Path) -> Path:
    segs = _clean_segments(segments)
    lines = [
        f"{i}\n{_fmt_srt(s['start'])} --> {_fmt_srt(s['end'])}\n{s['text']}\n"
        for i, s in enumerate(segs, 1)
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_vtt(segments: list[dict], out_path: Path) -> Path:
    segs = _clean_segments(segments)
    lines = ["WEBVTT\n"]
    for i, s in enumerate(segs, 1):
        lines.append(f"{i}\n{_fmt_vtt(s['start'])} --> {_fmt_vtt(s['end'])}\n{s['text']}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_lrc(segments: list[dict], out_path: Path) -> Path:
    segs = _clean_segments(segments)
    lines = [f"{_fmt_lrc(s['start'])}{s['text']}" for s in segs]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def write_txt(segments: list[dict], out_path: Path, full_text: str = "") -> Path:
    segs = _clean_segments(segments)
    content = "\n".join(s["text"] for s in segs) if segs else full_text.strip()
    out_path.write_text(content + ("\n" if content else ""), encoding="utf-8")
    return out_path


def write_json(segments: list[dict], out_path: Path, meta: Optional[dict] = None) -> Path:
    segs = _clean_segments(segments)
    payload = {
        **(meta or {}),
        "segments": segs,
        "text": "".join(s["text"] for s in segs) if not (meta or {}).get("text") else meta["text"],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def export_subtitles(
    segments: list[dict],
    base_path: Path,
    formats: list[str],
    meta: Optional[dict] = None,
    full_text: str = "",
) -> list[Path]:
    """Export segments to all requested formats (`srt`, `vtt`, `lrc`, `txt`, `json`)."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fmt in formats:
        f = fmt.strip().lower().lstrip(".")
        out_file = Path(f"{base_path}.{f}")
        if f == "srt":
            written.append(write_srt(segments, out_file))
        elif f == "vtt":
            written.append(write_vtt(segments, out_file))
        elif f == "lrc":
            written.append(write_lrc(segments, out_file))
        elif f == "txt":
            written.append(write_txt(segments, out_file, full_text=full_text))
        elif f == "json":
            written.append(write_json(segments, out_file, meta=meta))
    return written
