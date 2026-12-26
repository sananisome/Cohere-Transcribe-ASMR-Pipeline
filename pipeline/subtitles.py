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
    *,
    format_subdir: bool = True,
    ear_tag: str = "",
    ear_subdir: str = "LR",
    split_ear_lr: bool = True,
) -> list[Path]:
    """Export segments to all requested formats (`srt`, `vtt`, `lrc`, `txt`, `json`)."""
    written: list[Path] = []
    for fmt in formats:
        f = fmt.strip().lower().lstrip(".")
        if f not in ("srt", "vtt", "lrc", "txt", "json"):
            continue
        out_file = resolve_subtitle_path(
            base_path,
            f,
            format_subdir=format_subdir,
            ear_tag=ear_tag,
            ear_subdir=ear_subdir,
            split_ear_lr=split_ear_lr,
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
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


def resolve_subtitle_path(
    base_path: Path,
    fmt: str,
    *,
    format_subdir: bool = True,
    ear_tag: str = "",
    ear_subdir: str = "LR",
    split_ear_lr: bool = True,
) -> Path:
    """Build output subtitle path for one format (and optional single-ear track).

    Default layout:
    - Main: `<out>/<fmt>/<stem>.<fmt>`
    - Left: `<out>/<fmt>/LR/L/<stem>.L.<fmt>`
    - Right: `<out>/<fmt>/LR/R/<stem>.R.<fmt>`
    """
    f = fmt.strip().lower().lstrip(".")
    out_dir = base_path.parent
    if format_subdir:
        out_dir = out_dir / f
    if ear_tag:
        subdir = normalize_ear_subdir(ear_subdir)
        if subdir:
            out_dir = out_dir / subdir
        if split_ear_lr:
            out_dir = out_dir / ear_tag
        return out_dir / f"{base_path.name}.{ear_tag}.{f}"
    return out_dir / f"{base_path.name}.{f}"


def normalize_ear_subdir(ear_subdir: str | None) -> str:
    """Normalize `ear_subdir` ('none'/'flat'/'.'/empty -> '', otherwise cleaned relative subdir)."""
    val = (ear_subdir or "").strip().strip("/\\")
    if val.lower() in ("", "none", "flat", "."):
        return ""
    return val


def resolve_ear_output_base(
    base_out: Path,
    ear_tag: str,
    ear_subdir: str = "LR",
    split_ear_lr: bool = True,
) -> Path:
    """Return output base path for a single-ear subtitle (e.g. `<out>/LR/L/<stem>.L`)."""
    subdir = normalize_ear_subdir(ear_subdir)
    out_dir = base_out.parent / subdir if subdir else base_out.parent
    if split_ear_lr:
        out_dir = out_dir / ear_tag
    return out_dir / f"{base_out.name}.{ear_tag}"


def map_remote_output_target(
    base_out: Path,
    remote_rel_path: str,
    remote_stem: str = "input",
) -> Path:
    """Map a remote relative output path (e.g. `LR/input.L.srt`) to its local target path."""
    parts = [
        p
        for p in Path(remote_rel_path.replace("\\", "/")).parts
        if p not in ("", ".", "..", "/", "\\")
    ]
    if not parts:
        return base_out
    rel = Path(*parts)
    fname = rel.name
    suffix_part = fname[len(remote_stem):] if fname.startswith(remote_stem) else f".{fname}"
    target_name = f"{base_out.name}{suffix_part}"
    if rel.parent == Path("."):
        return base_out.parent / target_name
    return base_out.parent / rel.parent / target_name
