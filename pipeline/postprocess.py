"""Post-processing: repetition loop collapse, 10 ms token grouping, and binaural L/R merge."""
from __future__ import annotations

import difflib
import re
import unicodedata

# Collapse pathological repetition loops of 1-6 chars repeating 5+ times
LOOP_RE = re.compile(r"(.{1,6}?)\1{4,}")
# Also collapse comma/period-separated short loops (e.g. "もう、もう、もう、もう、もう")
SEP_LOOP_RE = re.compile(r"((?:[^、。！？\s]{1,4}[、。！？\s]+))\1{3,}")
_COMPARE_PUNCT_RE = re.compile(r"[\s\u3000、。，．！？!?,.;:\-\"'`~〜～…・♪♡（）()\[\]「」『』【】]+")


def collapse_repetition_loops(text: str) -> str:
    """Collapse runaway autoregressive repetition loops while keeping natural speech intact."""
    if not text:
        return ""
    cleaned = SEP_LOOP_RE.sub(r"\1\1", text)
    cleaned = LOOP_RE.sub(r"\1\1", cleaned)
    return cleaned.strip()


def _norm_for_compare(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    return _COMPARE_PUNCT_RE.sub("", t).lower()


def group_aligned_tokens(
    tokens: list[dict],
    time_offset: float = 0.0,
    max_gap: float = 0.45,
    max_chars: int = 24,
    max_duration: float = 7.0,
    is_spaced_lang: bool = False,
) -> list[dict]:
    """Group 10 ms word/token timestamps into readable subtitle segments."""
    if not tokens:
        return []

    hard_punct = ("。", "！", "？", "…", ".", "!", "?")
    soft_punct = ("、", "，", ",")
    joiner = " " if is_spaced_lang else ""

    segments: list[dict] = []
    cur: list[dict] = []

    def flush():
        if not cur:
            return
        text = joiner.join(t["text"] for t in cur).strip()
        if text:
            st = round(time_offset + float(cur[0]["timestamp"][0]), 3)
            ed = round(time_offset + float(cur[-1]["timestamp"][1]), 3)
            if ed <= st:
                ed = round(st + 0.05, 3)
            segments.append({"start": st, "end": ed, "text": text})
        cur.clear()

    for tok in tokens:
        if not cur:
            cur.append(tok)
            continue
        prev_end = float(cur[-1]["timestamp"][1])
        cur_start = float(tok["timestamp"][0])
        gap = cur_start - prev_end
        cur_dur = float(tok["timestamp"][1]) - float(cur[0]["timestamp"][0])
        cur_text = joiner.join(t["text"] for t in cur)
        prev_txt = str(cur[-1]["text"])

        if (
            gap > max_gap
            or prev_txt.endswith(hard_punct)
            or (len(cur_text) >= max_chars and (prev_txt.endswith(soft_punct) or not is_spaced_lang))
            or len(cur_text) >= max_chars + 10
            or cur_dur >= max_duration
        ):
            flush()
        cur.append(tok)

    flush()
    return segments


def _time_iou(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    if inter <= 0.0:
        return 0.0
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def _format_ear(text: str, ear: str, label_mode: str) -> str:
    if label_mode == "tag":
        return f"[{ear}] {text}"
    if label_mode == "dash":
        return f"- {text}"
    return text


def merge_binaural_segments(
    left_segs: list[dict],
    right_segs: list[dict],
    label_mode: str = "tag",
    iou_threshold: float = 0.25,
    sim_threshold: float = 0.72,
) -> list[dict]:
    """Merge L/R segments: deduplicate shared center speech, tag simultaneous L/R speech."""
    used_right: set[int] = set()
    merged: list[dict] = []

    for ls in left_segs:
        l_norm = _norm_for_compare(ls["text"])
        best_r_idx = -1
        best_score = 0.0

        for r_idx, rs in enumerate(right_segs):
            if r_idx in used_right:
                continue
            if rs["start"] > ls["end"] + 0.4:
                break
            if rs["end"] < ls["start"] - 0.4:
                continue
            iou = _time_iou(ls, rs)
            # Also handle when one segment is wholly inside another
            min_dur = max(0.05, min(ls["end"] - ls["start"], rs["end"] - rs["start"]))
            overlap_ratio = max(0.0, min(ls["end"], rs["end"]) - max(ls["start"], rs["start"])) / min_dur
            if iou < iou_threshold and overlap_ratio < 0.5:
                continue

            r_norm = _norm_for_compare(rs["text"])
            if not l_norm or not r_norm:
                continue
            sim = difflib.SequenceMatcher(None, l_norm, r_norm).ratio()
            if sim >= sim_threshold and sim > best_score:
                best_score = sim
                best_r_idx = r_idx

        if best_r_idx >= 0:
            rs = right_segs[best_r_idx]
            used_right.add(best_r_idx)
            chosen_text = ls["text"] if len(ls["text"]) >= len(rs["text"]) else rs["text"]
            merged.append(
                {
                    "start": round(min(ls["start"], rs["start"]), 3),
                    "end": round(max(ls["end"], rs["end"]), 3),
                    "channel": "C",
                    "text": chosen_text,
                }
            )
        else:
            merged.append(
                {
                    "start": ls["start"],
                    "end": ls["end"],
                    "channel": "L",
                    "text": _format_ear(ls["text"], "L", label_mode),
                }
            )

    for r_idx, rs in enumerate(right_segs):
        if r_idx not in used_right:
            merged.append(
                {
                    "start": rs["start"],
                    "end": rs["end"],
                    "channel": "R",
                    "text": _format_ear(rs["text"], "R", label_mode),
                }
            )

    merged.sort(key=lambda s: (s["start"], s["end"], s.get("channel", "")))
    return merged
