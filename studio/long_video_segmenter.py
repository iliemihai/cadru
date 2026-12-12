"""Module 1 (Master Plan v7.0): 2-Level Long-Video Segmenter & Adaptive Visual-State Selector.

Produces cached, bounded, anti-starvation leaf segments for 30m–4h videos:
  - Level 1: Genuine YouTube chapters (>=3 non-AD, non-auto-equal) OR 1-call Sonnet index
             over a compact 1-line-per-minute transcript index (failing open to pause-aligned chunks).
  - Level 2: Anti-starvation bounded leaves (T_max = 8m / 12m / 15m), splitting any chapter
             longer than 1.15 * T_max at the longest ASR silence gap within ±60s.
  - Adaptive Visual-State Frame Selection:
      * 2–4 frames (1 crisp 2x2 sheet) for pure talking-head leaves.
      * 8–12 distinct visual-state frames (2–3 crisp 1600px 2x2 sheets) for visual-heavy
        demo / slide / whiteboard / keynote leaves.
      * Perceptual dhash64 deduplication (Hamming <= 10, keeping sharpest by pure NumPy
        Laplacian variance) and demo-safe face-area gating (face_area_frac < 0.08 never
        penalized; duplicate talking-head frames with face_area_frac >= 0.12 and < 4 OCR
        lines collapsed to at most 1 representative).
      * 30px dark header strip strictly ABOVE each tile ([MM:SS]) so 0px of the frame is covered.
      * 100% verbatim leaf ASR text preserved with [MM:SS] markers (0 truncation, 0 raw OCR merged).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Strict Zero-Forbidden-Key JSON Schema
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

# Strict JSON Schema for Level 1 LLM chapter boundary detection.
# ZERO forbidden keys: no minimum, maximum, minItems, maxItems, minLength,
# maxLength, multipleOf, pattern, uniqueItems, or additionalProperties.
_CHAPTER_INDEX_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chapters": {
            "type": "array",
            "description": (
                "Ordered semantic topic chapters covering the video from 0 seconds "
                "to the end. Each entry marks where a genuinely new topic begins."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Concise descriptive topic title (3 to 8 words).",
                    },
                    "start_s": {
                        "type": "number",
                        "description": "Chapter start timestamp in seconds.",
                    },
                },
                "required": ["title", "start_s"],
            },
        }
    },
    "required": ["chapters"],
}

_AUTO_SECTION_RE = re.compile(
    r"^\s*(?:section|part|segment|chunk)\s+\d+"
    r"(?:\s*[\(\[]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[-–—]\s*\d{1,2}:\d{2}(?::\d{2})?\s*[\)\]])?"
    r"\s*$",
    re.IGNORECASE,
)
_GENERIC_CHAPTER_NUM_RE = re.compile(
    r"^\s*(?:chapter|section|part|segment|chunk)\s+\d+\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Small Deterministic Utilities
# ---------------------------------------------------------------------------


def _format_mmss(seconds: float) -> str:
    """Format timestamp as MM:SS (<1h) or H:MM:SS (>=1h)."""
    sec = max(0, int(round(float(seconds))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


def _norm_token_str(text: str) -> str:
    s = Path(text).stem if "." in text else text
    s = re.sub(r"^[0-9a-f]{8}_", "", s.lower())
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _clean_video_title(raw_title: str) -> str:
    title = str(raw_title or "").strip()
    for ext in VIDEO_EXTS:
        if title.lower().endswith(ext):
            title = title[: -len(ext)].strip()
            break
    return title


def _compute_t_max(duration_s: float) -> float:
    """Level 2 anti-starvation leaf upper bound."""
    if duration_s < 2700.0:
        return 480.0
    if duration_s <= 7200.0:
        return 720.0
    return 900.0


# ---------------------------------------------------------------------------
# Source Video Resolution
# ---------------------------------------------------------------------------


def find_source_video_path(session_dir: Path | str) -> Path | None:
    """Locate the original source video file for a session, if present on disk.

    Checks in order:
      1. session.json explicit paths (`source_ref`, `video_path`, `video.path`, etc.)
      2. Video files directly inside `session_dir` or `session_dir.parent`
      3. `runs/_eval/uploads/` and `runs/_eval/downloads/` matched cleanly by filename/slug
    """
    sdir = Path(session_dir)
    session_json = sdir / "session.json"
    session: dict[str, Any] = {}
    if session_json.is_file():
        try:
            session = json.loads(session_json.read_text(encoding="utf-8"))
        except Exception:
            session = {}

    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}

    # 1. Explicit paths in session.json
    candidate_refs = [
        session.get("source_ref"),
        session.get("video_path"),
        video_meta.get("path"),
        video_meta.get("source_path"),
        video_meta.get("file"),
    ]
    for ref in candidate_refs:
        if not ref or not isinstance(ref, str):
            continue
        ref_str = ref.strip()
        if not ref_str or ref_str.startswith(("http://", "https://")):
            continue
        p = Path(ref_str)
        for cand in (p, sdir / p, sdir.parent / p):
            try:
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand.resolve()
            except OSError:
                continue

    # 2. Local video file directly in run_dir or session_dir
    for local_dir in (sdir.parent, sdir):
        if not local_dir.is_dir():
            continue
        local_vids = sorted(
            [
                f
                for f in local_dir.iterdir()
                if f.is_file() and f.suffix.lower() in VIDEO_EXTS and f.stat().st_size > 0
            ],
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if local_vids:
            return local_vids[0].resolve()

    # 3. Search runs/_eval/uploads/ and runs/_eval/downloads/
    video_name = str(video_meta.get("name") or "").strip()
    slug = str(session.get("slug") or sdir.parent.name).strip()

    search_roots: list[Path] = []
    # Standard layout: <repo>/runs/<slug>/session -> <repo>/runs/_eval/{uploads,downloads}
    for base in (sdir.parent.parent, sdir.parent.parent.parent):
        for sub in ("_eval/uploads", "_eval/downloads", "runs/_eval/uploads", "runs/_eval/downloads"):
            cand_dir = base / sub
            if cand_dir.is_dir() and cand_dir not in search_roots:
                search_roots.append(cand_dir)

    if not search_roots:
        return None

    norm_name = _norm_token_str(video_name) if video_name else ""
    norm_slug = _norm_token_str(slug) if slug else ""
    name_tokens = {tok for tok in norm_name.split("_") if len(tok) >= 2}
    slug_tokens = {tok for tok in norm_slug.split("_") if len(tok) >= 2}

    best_match: tuple[float, float, Path] | None = None
    for root in search_roots:
        for f in root.iterdir():
            if not f.is_file() or f.suffix.lower() not in VIDEO_EXTS:
                continue
            try:
                st = f.stat()
                if st.st_size <= 0:
                    continue
            except OSError:
                continue

            fname_low = f.name.lower()
            fnorm = _norm_token_str(f.name)
            # Strip leading upload timestamp prefix like 20261208_212501_bcb0eb_
            fnorm_stripped = re.sub(r"^\d{8}_\d{6}_[0-9a-f]{4,8}_", "", fnorm)
            ftokens = {tok for tok in fnorm_stripped.split("_") if len(tok) >= 2}

            score = 0.0
            if video_name and (fname_low == video_name.lower() or fname_low.endswith(video_name.lower())):
                score = 100.0
            elif norm_name and len(norm_name) >= 8 and (norm_name in fnorm_stripped or fnorm_stripped in norm_name):
                score = 90.0
            elif norm_slug and len(norm_slug) >= 10 and (norm_slug in fnorm_stripped or fnorm_stripped.startswith(norm_slug)):
                score = 85.0
            else:
                for ref_toks in (name_tokens, slug_tokens):
                    if len(ref_toks) >= 2 and ftokens:
                        inter = len(ref_toks & ftokens)
                        union = len(ref_toks | ftokens)
                        jacc = inter / max(1, union)
                        cover = inter / max(1, len(ref_toks))
                        if jacc >= 0.60 or (cover >= 0.80 and inter >= 3):
                            score = max(score, 50.0 + 30.0 * jacc)

            if score >= 50.0:
                cand_key = (score, float(st.st_mtime), f.resolve())
                if best_match is None or cand_key[:2] > best_match[:2]:
                    best_match = cand_key

    return best_match[2] if best_match is not None else None


# ---------------------------------------------------------------------------
# Pure NumPy / Pillow Image Analysis (dhash64 & Laplacian Variance)
# ---------------------------------------------------------------------------


def _compute_dhash64(img_path: Path) -> int:
    """Compute 64-bit difference hash (dhash64) using Pillow + NumPy."""
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flat:
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _laplacian_variance(img_path: Path, max_width: int = 480) -> float:
    """Compute sharpness via 4-neighbor Laplacian variance in pure NumPy + Pillow."""
    with Image.open(img_path) as im:
        gray = im.convert("L")
        w, h = gray.size
        if w > max_width and w > 0:
            new_h = max(3, int(round(h * (max_width / float(w)))))
            gray = gray.resize((max_width, new_h), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32)

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0

    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    val = float(np.var(lap))
    return round(val if math.isfinite(val) else 0.0, 2)


def _image_metrics(img_path: Path) -> tuple[int, float]:
    """Compute (dhash64, laplacian_variance) in a single image open."""
    with Image.open(img_path) as im:
        gray = im.convert("L")
        # dhash64
        small = gray.resize((9, 8), Image.Resampling.BILINEAR)
        s_arr = np.asarray(small, dtype=np.int16)
        diff = s_arr[:, 1:] > s_arr[:, :-1]
        dhash = 0
        for v in diff.flat:
            dhash = (dhash << 1) | int(bool(v))

        # Laplacian variance on <=480px width for fast, comparable sharpness
        w, h = gray.size
        if w > 480 and w > 0:
            new_h = max(3, int(round(h * (480.0 / float(w)))))
            gray_sharp = gray.resize((480, new_h), Image.Resampling.BILINEAR)
        else:
            gray_sharp = gray
        arr = np.asarray(gray_sharp, dtype=np.float32)

    if arr.shape[0] < 3 or arr.shape[1] < 3:
        sharpness = 0.0
    else:
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        raw_var = float(np.var(lap))
        sharpness = round(raw_var if math.isfinite(raw_var) else 0.0, 2)
    return dhash, sharpness


# ---------------------------------------------------------------------------
# Session Parsing Helpers
# ---------------------------------------------------------------------------


def _normalize_transcript(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize session transcript supporting both (t_s, end_s) and (t, end) keys."""
    raw = session.get("transcript") or []
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out

    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        t_raw = item.get("t_s")
        if t_raw is None:
            t_raw = item.get("t")
        if t_raw is None:
            t_raw = item.get("start_s", item.get("start", 0.0))
        t_s = max(0.0, _safe_float(t_raw, 0.0))

        e_raw = item.get("end_s")
        if e_raw is None:
            e_raw = item.get("end")
        end_s = _safe_float(e_raw, t_s) if e_raw is not None else t_s
        if end_s < t_s:
            end_s = t_s

        speaker = item.get("speaker")
        speaker_str = str(speaker).strip() if speaker is not None and str(speaker).strip() else None
        out.append({"t_s": round(t_s, 3), "end_s": round(end_s, 3), "text": text, "speaker": speaker_str})

    out.sort(key=lambda u: (u["t_s"], u["end_s"]))
    # Fill degenerate zero-length end_s using next utterance start where sensible
    for i, u in enumerate(out):
        if u["end_s"] <= u["t_s"]:
            if i + 1 < len(out) and out[i + 1]["t_s"] > u["t_s"]:
                u["end_s"] = out[i + 1]["t_s"]
            else:
                u["end_s"] = round(u["t_s"] + 2.0, 3)
    return out


def _resolve_shot_paths(session_dir: Path, shot: dict[str, Any]) -> tuple[Path | None, Path | None]:
    """Return (hi_res_path, thumb_path) for a shot dict."""
    hi_res: Path | None = None
    thumb: Path | None = None

    def _try_resolve(val: Any, allow_frames_subdir: bool = True) -> Path | None:
        if not val or not isinstance(val, str):
            return None
        p = Path(val)
        cands = [p] if p.is_absolute() else [session_dir / p]
        if allow_frames_subdir and not p.is_absolute():
            cands.append(session_dir / "frames" / p.name)
        for c in cands:
            try:
                if c.is_file() and c.stat().st_size > 0:
                    return c.resolve()
            except OSError:
                continue
        return None

    for key in ("path", "frame_path", "frame_rel", "fname"):
        found = _try_resolve(shot.get(key), allow_frames_subdir=True)
        if found is not None:
            # Guard against a thumb path accidentally passed under `path`
            if found.parent.name == "thumbs":
                thumb = thumb or found
            else:
                hi_res = found
                break

    shot_id = str(shot.get("shot_id") or "").strip()
    if hi_res is None and shot_id:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = session_dir / "frames" / f"{shot_id}{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                hi_res = cand.resolve()
                break

    for key in ("thumb_path", "thumb_rel"):
        found = _try_resolve(shot.get(key), allow_frames_subdir=False)
        if found is not None:
            thumb = found
            break

    if thumb is None and shot_id:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            cand = session_dir / "thumbs" / f"{shot_id}{ext}"
            if cand.is_file() and cand.stat().st_size > 0:
                thumb = cand.resolve()
                break

    return hi_res, thumb


def _compute_face_area_frac(faces: Any) -> float:
    if not isinstance(faces, list):
        return 0.0
    total = 0.0
    for f in faces:
        if not isinstance(f, dict):
            continue
        w = max(0.0, _safe_float(f.get("w"), 0.0))
        h = max(0.0, _safe_float(f.get("h"), 0.0))
        total += w * h
    return round(total, 6)


def _count_ocr_lines(ocr_lines: Any) -> int:
    if not isinstance(ocr_lines, list):
        return 0
    cnt = 0
    for line in ocr_lines:
        if isinstance(line, dict):
            if str(line.get("t") or line.get("text") or "").strip():
                cnt += 1
        elif isinstance(line, str) and line.strip():
            cnt += 1
    return cnt


def _normalize_shots(session_dir: Path, session: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize session shots with hi-res and thumb paths, face_area_frac, and ocr_count."""
    raw = session.get("shots") or []
    out: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return out

    for shot in raw:
        if not isinstance(shot, dict):
            continue
        t_raw = shot.get("t_s")
        if t_raw is None:
            t_raw = shot.get("t")
        if t_raw is None:
            t_raw = shot.get("timestamp", shot.get("start_s"))
        if t_raw is None:
            continue
        t_s = max(0.0, _safe_float(t_raw, 0.0))

        hi_res, thumb = _resolve_shot_paths(session_dir, shot)
        if hi_res is None and thumb is None:
            continue

        faces = shot.get("faces") if isinstance(shot.get("faces"), list) else []
        ocr_lines = shot.get("ocr_lines") if isinstance(shot.get("ocr_lines"), list) else []
        face_area_frac = _compute_face_area_frac(faces)
        ocr_count = _count_ocr_lines(ocr_lines)
        out.append(
            {
                "shot_id": str(shot.get("shot_id") or ""),
                "t_s": round(t_s, 3),
                "hi_res_path": hi_res,
                "thumb_path": thumb,
                "faces": faces,
                "ocr_lines": ocr_lines,
                "face_area_frac": face_area_frac,
                "ocr_count": ocr_count,
            }
        )

    out.sort(key=lambda s: s["t_s"])
    return out


# ---------------------------------------------------------------------------
# Level 1: Semantic Chapters (YouTube / 1-Call Sonnet Index / Pause Fallback)
# ---------------------------------------------------------------------------


def _is_auto_equal_chapters(chapters: list[dict[str, Any]]) -> bool:
    """Deterministically detect synthetic equal-length auto-chunks like 'Section N (MM:SS–MM:SS)'."""
    if not chapters:
        return True

    titles = [str(ch.get("title") or "").strip() for ch in chapters]
    auto_title_hits = sum(1 for t in titles if _AUTO_SECTION_RE.match(t))
    if auto_title_hits >= max(1, math.ceil(0.6 * len(chapters))):
        return True

    # Secondary check: generic numbered titles (e.g. "Chapter 1", "Chapter 2") + equal durations
    generic_hits = sum(1 for t in titles if _GENERIC_CHAPTER_NUM_RE.match(t))
    if len(chapters) >= 3 and generic_hits >= math.ceil(0.6 * len(chapters)):
        durs = [
            max(0.0, _safe_float(ch.get("end_s"), 0.0) - _safe_float(ch.get("start_s"), 0.0))
            for ch in chapters[:-1]
        ]
        if durs:
            mean_d = sum(durs) / len(durs)
            spread = max(durs) - min(durs)
            if mean_d > 0 and spread <= max(3.0, 0.03 * mean_d):
                return True

    return False


def _extract_genuine_youtube_chapters(
    session: dict[str, Any], duration_s: float
) -> list[dict[str, Any]] | None:
    """Return normalized genuine non-AD chapters if >= 3 exist and are NOT auto-equal chunks."""
    raw = session.get("chapters") or []
    if not isinstance(raw, list) or len(raw) < 3:
        return None

    non_ad: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw, start=1):
        if not isinstance(ch, dict):
            continue
        if bool(ch.get("is_ad", False)):
            continue
        start_s = max(0.0, _safe_float(ch.get("start_s", ch.get("start_time", ch.get("start"))), 0.0))
        end_raw = ch.get("end_s", ch.get("end_time", ch.get("end")))
        end_s = _safe_float(end_raw, duration_s) if end_raw is not None else duration_s
        if duration_s > 0:
            end_s = min(duration_s, end_s)
        if end_s <= start_s + 1.0:
            continue
        title = str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}").strip()
        non_ad.append({"title": title, "start_s": round(start_s, 2), "end_s": round(end_s, 2)})

    if len(non_ad) < 3:
        return None

    non_ad.sort(key=lambda c: (c["start_s"], c["end_s"]))
    if _is_auto_equal_chapters(non_ad):
        return None

    # Snap very small leading offset to 0.0 so opening utterances aren't orphaned
    if 0.0 < non_ad[0]["start_s"] <= 5.0:
        non_ad[0]["start_s"] = 0.0

    # Ensure strictly non-overlapping bounds
    cleaned: list[dict[str, Any]] = []
    for ch in non_ad:
        if cleaned and ch["start_s"] < cleaned[-1]["end_s"]:
            ch["start_s"] = cleaned[-1]["end_s"]
        if ch["end_s"] > ch["start_s"] + 1.0:
            cleaned.append(ch)

    return cleaned if len(cleaned) >= 3 else None


def _build_minute_transcript_index(transcript: list[dict[str, Any]]) -> str:
    """Build compact 1-line-per-minute transcript index: `[MM:SS] first 20 words`."""
    buckets: dict[int, list[str]] = {}
    for u in transcript:
        minute_idx = int(max(0.0, u["t_s"]) // 60)
        words = u["text"].split()
        if not words:
            continue
        cur = buckets.setdefault(minute_idx, [])
        if len(cur) < 24:
            cur.extend(words[: 24 - len(cur)])

    lines: list[str] = []
    for m in sorted(buckets.keys()):
        snippet = " ".join(buckets[m][:20]).strip()
        if snippet:
            lines.append(f"[{_format_mmss(m * 60)}] {snippet}")
    return "\n".join(lines)


def _find_best_asr_split_point(
    transcript: list[dict[str, Any]],
    ideal_t: float,
    win_lo: float,
    win_hi: float,
) -> float:
    """Snap `ideal_t` within `[win_lo, win_hi]` to the longest ASR silence gap.

    Falls back to the cleanest sentence/utterance boundary if gaps are zero,
    or `round(ideal_t, 2)` if no ASR exists in the window.
    """
    if not transcript or win_hi <= win_lo:
        return round(ideal_t, 2)

    best_score: tuple[float, int, float] | None = None
    best_t: float | None = None

    for i in range(len(transcript) - 1):
        u0 = transcript[i]
        u1 = transcript[i + 1]
        if u1["t_s"] <= u0["t_s"]:
            continue
        gap = max(0.0, u1["t_s"] - u0["end_s"])
        boundary_t = round(0.5 * (u0["end_s"] + u1["t_s"]), 2) if gap > 0.02 else round(u1["t_s"], 2)
        # Ensure u0 stays strictly left and u1 stays strictly right
        boundary_t = min(u1["t_s"], max(u0["t_s"] + 0.01, boundary_t))

        if boundary_t < win_lo or boundary_t > win_hi:
            continue

        # Bucket gap to 0.05s precision so tiny timing jitter yields to sentence breaks & proximity
        gap_bucket = round(gap / 0.05) * 0.05
        sentence_end = 1 if u0["text"].rstrip().endswith((".", "?", "!", '"', "'")) else 0
        dist_penalty = -abs(boundary_t - ideal_t)
        score = (gap_bucket, sentence_end, dist_penalty)
        if best_score is None or score > best_score:
            best_score = score
            best_t = boundary_t

    return round(best_t, 2) if best_t is not None else round(ideal_t, 2)


def _build_pause_fallback_chapters(
    duration_s: float, transcript: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Build clean pause-aligned fallback chapters when YT chapters & LLM are unavailable."""
    dur = max(1.0, float(duration_s))
    t_max = _compute_t_max(dur)
    n_chunks = max(1, int(math.ceil(dur / t_max)))
    if n_chunks == 1:
        return [{"title": f"Part 1 ({_format_mmss(0.0)}–{_format_mmss(dur)})", "start_s": 0.0, "end_s": round(dur, 2)}]

    step = dur / n_chunks
    splits: list[float] = [0.0]
    for i in range(1, n_chunks):
        ideal_t = i * step
        win_lo = max(splits[-1] + 30.0, ideal_t - 60.0)
        win_hi = min(dur - 30.0, ideal_t + 60.0)
        if win_hi > win_lo:
            split_t = _find_best_asr_split_point(transcript, ideal_t, win_lo, win_hi)
        else:
            split_t = round(ideal_t, 2)
        splits.append(split_t)
    splits.append(round(dur, 2))

    chapters: list[dict[str, Any]] = []
    for idx in range(len(splits) - 1):
        s0, s1 = splits[idx], splits[idx + 1]
        if s1 <= s0 + 1.0:
            continue
        chapters.append(
            {
                "title": f"Part {len(chapters) + 1} ({_format_mmss(s0)}–{_format_mmss(s1)})",
                "start_s": round(s0, 2),
                "end_s": round(s1, 2),
            }
        )
    return chapters or [{"title": "Full Video", "start_s": 0.0, "end_s": round(dur, 2)}]


def _detect_chapters_via_llm(
    video_title: str,
    duration_s: float,
    transcript: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Make 1 fast Sonnet call over the 1-line-per-minute transcript index."""
    minute_index = _build_minute_transcript_index(transcript)
    if not minute_index.strip():
        return None

    try:
        from studio.claude_sdk_engine import query_claude_sdk_json
    except Exception as exc:
        logger.warning("Claude SDK engine unavailable for Level 1 chapters: %s", exc)
        return None

    target_lo = 3 if duration_s < 2700 else (5 if duration_s <= 7200 else 6)
    target_hi = 8 if duration_s < 2700 else (12 if duration_s <= 7200 else 16)

    system_prompt = (
        "You segment long videos into real semantic topic chapters from a 1-line-per-minute "
        "transcript index. Identify genuine topic transitions—never artificial equal-length slices. "
        "Return strict JSON matching the schema in English."
    )
    prompt = (
        f"Video title: {video_title}\n"
        f"Total duration: {round(duration_s, 1)} seconds ({_format_mmss(duration_s)})\n\n"
        f"Identify {target_lo} to {target_hi} real semantic chapters covering the full video from 0s "
        f"to {round(duration_s, 1)}s. Chapter 1 should start at 0.\n\n"
        "Minute-by-minute transcript index:\n"
        f"{minute_index}\n"
    )

    try:
        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=_CHAPTER_INDEX_SCHEMA,
            system_prompt=system_prompt,
            model="claude-sonnet-5-5",
            effort="low",
            timeout_s=60.0,
        )
    except Exception as exc:
        logger.warning("Level 1 LLM chapter indexing failed, failing open to pause fallback: %s", exc)
        return None

    payload = resp.get("result") if isinstance(resp, dict) and isinstance(resp.get("result"), dict) else resp
    raw_chs = payload.get("chapters") if isinstance(payload, dict) else None
    if not isinstance(raw_chs, list) or not raw_chs:
        return None

    parsed: list[tuple[float, str]] = []
    for item in raw_chs:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        start_s = _safe_float(item.get("start_s"), -1.0)
        if not title or start_s < 0.0 or start_s >= duration_s - 5.0:
            continue
        parsed.append((round(start_s, 2), title))

    if not parsed:
        return None

    parsed.sort(key=lambda x: x[0])

    # Deduplicate boundaries closer than 30s
    deduped: list[tuple[float, str]] = []
    for start_s, title in parsed:
        if deduped and start_s - deduped[-1][0] < 30.0:
            continue
        deduped.append((start_s, title))

    if not deduped:
        return None

    # Snap/cover start of video at 0.0
    if deduped[0][0] <= 60.0:
        deduped[0] = (0.0, deduped[0][1])
    else:
        deduped.insert(0, (0.0, "Introduction"))

    # Snap interior boundaries slightly (±25s) to ASR pause so chapters don't cut mid-sentence
    snapped: list[tuple[float, str]] = [deduped[0]]
    for idx in range(1, len(deduped)):
        s_raw, title = deduped[idx]
        prev_s = snapped[-1][0]
        next_limit = deduped[idx + 1][0] - 20.0 if idx + 1 < len(deduped) else duration_s - 20.0
        win_lo = max(prev_s + 20.0, s_raw - 25.0)
        win_hi = min(next_limit, s_raw + 25.0)
        s_clean = (
            _find_best_asr_split_point(transcript, s_raw, win_lo, win_hi)
            if win_hi > win_lo
            else s_raw
        )
        snapped.append((s_clean, title))

    chapters: list[dict[str, Any]] = []
    for idx, (s0, title) in enumerate(snapped):
        s1 = snapped[idx + 1][0] if idx + 1 < len(snapped) else round(duration_s, 2)
        if s1 <= s0 + 10.0:
            continue
        chapters.append({"title": title, "start_s": round(s0, 2), "end_s": round(s1, 2)})

    if len(chapters) < 2 and duration_s >= 240.0:
        return None
    return chapters or None


# ---------------------------------------------------------------------------
# Level 2: Anti-Starvation Bounded Leaves
# ---------------------------------------------------------------------------


def _split_chapters_into_bounded_leaves(
    chapters: list[dict[str, Any]],
    duration_s: float,
    transcript: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Split any chapter longer than 1.15 * T_max into k = ceil(dur / T_max) balanced leaves."""
    t_max = _compute_t_max(duration_s)
    split_threshold = t_max * 1.15

    leaves: list[dict[str, Any]] = []
    seg_counter = 0

    for ch in chapters:
        ch_id = ch["chapter_id"]
        ch_title = ch["title"]
        c_start = float(ch["start_s"])
        c_end = float(ch["end_s"])
        c_dur = max(0.0, c_end - c_start)

        if c_dur <= split_threshold:
            seg_counter += 1
            leaves.append(
                {
                    "seg_id": f"S{seg_counter:02d}",
                    "chapter_id": ch_id,
                    "chapter_title": ch_title,
                    "start_s": round(c_start, 2),
                    "end_s": round(c_end, 2),
                    "duration_s": round(c_dur, 2),
                }
            )
            continue

        k = max(2, int(math.ceil(c_dur / t_max)))
        step = c_dur / k
        bounds: list[float] = [round(c_start, 2)]
        for i in range(1, k):
            ideal_t = c_start + i * step
            win_lo = max(bounds[-1] + 30.0, ideal_t - 60.0)
            win_hi = min(c_end - 30.0, ideal_t + 60.0)
            if win_hi > win_lo:
                split_t = _find_best_asr_split_point(transcript, ideal_t, win_lo, win_hi)
            else:
                split_t = round(ideal_t, 2)
            bounds.append(split_t)
        bounds.append(round(c_end, 2))

        for j in range(len(bounds) - 1):
            s0, s1 = bounds[j], bounds[j + 1]
            if s1 <= s0 + 0.5:
                continue
            seg_counter += 1
            leaves.append(
                {
                    "seg_id": f"S{seg_counter:02d}",
                    "chapter_id": ch_id,
                    "chapter_title": ch_title,
                    "start_s": round(s0, 2),
                    "end_s": round(s1, 2),
                    "duration_s": round(s1 - s0, 2),
                }
            )

    return leaves


# ---------------------------------------------------------------------------
# Adaptive Visual-State Frame Selection & 2x2 Vision Sheet Builder
# ---------------------------------------------------------------------------


def _extract_extra_keyframes_for_leaf(
    video_path: Path,
    seg_id: str,
    start_s: float,
    end_s: float,
    extra_dir: Path,
) -> list[tuple[float, Path]]:
    """Fast keyframe extraction via `ffmpeg -skip_frame nokey` into `podcast_v7/extra_frames/`."""
    dur = max(1.0, end_s - start_s)
    extra_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale files for this seg_id if re-running with force=True
    for old in extra_dir.glob(f"{seg_id}_*.jpg"):
        try:
            old.unlink()
        except OSError:
            pass

    out_pattern = str(extra_dir / f"{seg_id}_%04d.jpg")
    interval_s = 12.0
    cmd_fast = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-skip_frame",
        "nokey",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(video_path),
        "-vf",
        "fps=1/12,scale=960:-2",
        "-q:v",
        "3",
        out_pattern,
    ]
    try:
        subprocess.run(cmd_fast, capture_output=True, text=True, timeout=60, check=False)
    except Exception as exc:
        logger.warning("Fast keyframe extraction failed for %s: %s", seg_id, exc)

    extracted = sorted(
        f for f in extra_dir.glob(f"{seg_id}_*.jpg") if f.is_file() and f.stat().st_size > 0
    )

    # Fallback without -skip_frame nokey if codec yielded 0 keyframes
    if not extracted:
        interval_s = 15.0
        cmd_fb = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(video_path),
            "-vf",
            "fps=1/15,scale=960:-2",
            "-q:v",
            "3",
            out_pattern,
        ]
        try:
            subprocess.run(cmd_fb, capture_output=True, text=True, timeout=60, check=False)
        except Exception as exc:
            logger.warning("Fallback frame extraction failed for %s: %s", seg_id, exc)
        extracted = sorted(
            f for f in extra_dir.glob(f"{seg_id}_*.jpg") if f.is_file() and f.stat().st_size > 0
        )

    results: list[tuple[float, Path]] = []
    for idx, fpath in enumerate(extracted):
        t = round(min(end_s, start_s + idx * interval_s), 2)
        results.append((t, fpath.resolve()))
    return results


def _select_temporally_balanced(
    candidates: list[dict[str, Any]],
    target_k: int,
    start_s: float,
    end_s: float,
) -> list[dict[str, Any]]:
    """Select `target_k` items maximizing temporal coverage + visual richness, sorted by t."""
    if len(candidates) <= target_k:
        return sorted(candidates, key=lambda c: c["t"])

    dur = max(1.0, end_s - start_s)
    bin_w = dur / target_k
    chosen: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    def _richness(c: dict[str, Any]) -> tuple[int, int, float]:
        return (
            1 if c["is_hi_res"] else 0,
            min(12, int(c.get("ocr_count", 0))),
            float(c.get("sharpness", 0.0)),
        )

    # Pass 1: pick best visual frame inside each temporal bin
    for b in range(target_k):
        b_lo = start_s + b * bin_w
        b_hi = end_s + 0.01 if b == target_k - 1 else start_s + (b + 1) * bin_w
        in_bin = [
            (idx, c)
            for idx, c in enumerate(candidates)
            if idx not in used_ids and b_lo <= c["t"] < b_hi
        ]
        if in_bin:
            best_idx, best_c = max(in_bin, key=lambda pair: _richness(pair[1]))
            used_ids.add(best_idx)
            chosen.append(best_c)

    # Pass 2: fill remaining slots with farthest-in-time + richest candidates
    while len(chosen) < target_k and len(used_ids) < len(candidates):
        best_pair: tuple[int, dict[str, Any]] | None = None
        best_key: tuple[int, float, int, float] | None = None
        for idx, c in enumerate(candidates):
            if idx in used_ids:
                continue
            min_dt = min((abs(c["t"] - ch["t"]) for ch in chosen), default=dur)
            key = (
                1 if c["is_hi_res"] else 0,
                round(min_dt, 1),
                min(12, int(c.get("ocr_count", 0))),
                float(c.get("sharpness", 0.0)),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_pair = (idx, c)
        if best_pair is None:
            break
        used_ids.add(best_pair[0])
        chosen.append(best_pair[1])

    chosen.sort(key=lambda c: c["t"])
    return chosen


def _load_sheet_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _build_2x2_sheet(
    frames: list[dict[str, Any]],
    out_path: Path,
    *,
    sheet_width: int = 1600,
    header_h: int = 30,
) -> Path:
    """Render up to 4 frames into a crisp 1600px 2x2 JPEG sheet.

    Each tile has a 30px dark header strip `[MM:SS]` strictly ABOVE the image area
    so 0 pixels of the frame are ever covered.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pad = 8
    gap = 8
    cols = 2
    rows = 1 if len(frames) <= 2 else 2

    tile_w = (sheet_width - 2 * pad - gap * (cols - 1)) // cols
    tile_h = int(round(tile_w * 9.0 / 16.0))
    cell_h = header_h + tile_h
    sheet_h = 2 * pad + rows * cell_h + gap * (rows - 1)

    canvas = Image.new("RGB", (sheet_width, sheet_h), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)
    font = _load_sheet_font(size=16)

    for idx, fr in enumerate(frames[:4]):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + gap)
        y0 = pad + r * (cell_h + gap)

        # 30px dark header strip strictly ABOVE the frame tile
        draw.rectangle(
            [x0, y0, x0 + tile_w - 1, y0 + header_h - 1],
            fill=(17, 24, 39),
        )
        label = f"[{_format_mmss(fr['t'])}]"
        draw.text((x0 + 10, y0 + 6), label, fill=(243, 244, 246), font=font)

        # Frame pasted strictly below header strip (y0 + header_h .. y0 + header_h + tile_h)
        img_y0 = y0 + header_h
        draw.rectangle(
            [x0, img_y0, x0 + tile_w - 1, img_y0 + tile_h - 1],
            fill=(0, 0, 0),
        )
        try:
            with Image.open(fr["path"]) as src:
                rgb = src.convert("RGB")
                fitted = ImageOps.contain(rgb, (tile_w, tile_h), method=Image.Resampling.LANCZOS)
                paste_x = x0 + (tile_w - fitted.width) // 2
                paste_y = img_y0 + (tile_h - fitted.height) // 2
                canvas.paste(fitted, (paste_x, paste_y))
        except Exception as exc:
            logger.warning("Failed to paste frame %s into sheet %s: %s", fr.get("path"), out_path, exc)

        # Subtle 1px cell hairline border (outside frame content)
        draw.rectangle(
            [x0, y0, x0 + tile_w - 1, y0 + cell_h - 1],
            outline=(55, 65, 81),
            width=1,
        )

    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp.jpg"
    canvas.save(tmp_path, format="JPEG", quality=90, subsampling=0, optimize=True)
    os.replace(tmp_path, out_path)
    return out_path.resolve()


def _select_adaptive_frames_and_sheets(
    seg_id: str,
    start_s: float,
    end_s: float,
    leaf_shots: list[dict[str, Any]],
    *,
    video_path: Path | None,
    out_dir: Path,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Select 2–12 distinct visual-state frames for a leaf and build crisp 2x2 Vision sheets."""
    candidates: list[dict[str, Any]] = []

    # 1. Existing session hi-res frames inside leaf
    hi_res_shots = [s for s in leaf_shots if s.get("hi_res_path") is not None]
    for s in hi_res_shots:
        candidates.append(
            {
                "t": s["t_s"],
                "path": s["hi_res_path"],
                "is_hi_res": True,
                "face_area_frac": s["face_area_frac"],
                "ocr_count": s["ocr_count"],
            }
        )

    # 2. Fast extra keyframe extraction if video_path exists and hi-res shots < 8
    if video_path is not None and video_path.is_file() and len(hi_res_shots) < 8:
        extra_dir = out_dir / "extra_frames"
        extra_frames = _extract_extra_keyframes_for_leaf(
            video_path, seg_id, start_s, end_s, extra_dir
        )
        for t, fpath in extra_frames:
            # Inherit nearest shot's face/OCR metadata if within ±4s (helpful for talking-head detection)
            near_face = 0.0
            near_ocr = 0
            best_dt = 4.01
            for s in leaf_shots:
                dt = abs(s["t_s"] - t)
                if dt < best_dt:
                    best_dt = dt
                    near_face = s["face_area_frac"]
                    near_ocr = s["ocr_count"]
            candidates.append(
                {
                    "t": t,
                    "path": fpath,
                    "is_hi_res": True,
                    "face_area_frac": near_face,
                    "ocr_count": near_ocr,
                }
            )

    # 3. Supplemental thumb candidates when hi-res count is small (< 12) so videos without local MP4
    #    still capture rich distinct visual states across the leaf (hi-res always wins in dedup).
    hi_res_count = len(candidates)
    if hi_res_count < 12:
        thumb_only = [s for s in leaf_shots if s.get("hi_res_path") is None and s.get("thumb_path") is not None]
        # Cap raw thumb scan per leaf to keep hashing super fast even on 1-hour leaves
        if len(thumb_only) > 120:
            step = len(thumb_only) / 120.0
            thumb_only = [thumb_only[int(i * step)] for i in range(120)]
        for s in thumb_only:
            candidates.append(
                {
                    "t": s["t_s"],
                    "path": s["thumb_path"],
                    "is_hi_res": False,
                    "face_area_frac": s["face_area_frac"],
                    "ocr_count": s["ocr_count"],
                }
            )

    if not candidates:
        return True, [], []

    # 4. Compute dhash64, Laplacian sharpness, and demo-safe talking-head flag
    enriched: list[dict[str, Any]] = []
    for c in candidates:
        try:
            dhash, sharpness = _image_metrics(c["path"])
        except Exception as exc:
            logger.debug("Skipping unreadable frame %s: %s", c["path"], exc)
            continue
        face_area = float(c.get("face_area_frac", 0.0))
        ocr_cnt = int(c.get("ocr_count", 0))
        # Demo-safe rule: face_area_frac < 0.08 is NEVER penalized;
        # talking-head frame requires face_area_frac >= 0.12 AND < 4 OCR lines.
        is_th_frame = (face_area >= 0.12) and (ocr_cnt < 4)
        enriched.append(
            {
                **c,
                "dhash": dhash,
                "sharpness": sharpness,
                "is_talking_head_frame": is_th_frame,
            }
        )

    if not enriched:
        return True, [], []

    # 5. Deduplicate visually identical states via dhash64 (Hamming <= 10),
    #    preferring hi-res over thumb and keeping sharpest by Laplacian variance.
    enriched.sort(key=lambda c: (0 if c["is_hi_res"] else 1, -c["sharpness"], c["t"]))
    distinct_states: list[dict[str, Any]] = []
    for cand in enriched:
        matched_idx: int | None = None
        for idx, rep in enumerate(distinct_states):
            if _hamming_distance(cand["dhash"], rep["dhash"]) <= 10:
                matched_idx = idx
                break
        if matched_idx is None:
            distinct_states.append(cand)
        else:
            # Already sorted by (hi_res desc, sharpness desc), so existing rep is at least as good.
            # Still preserve OCR/face richness signal if matched frame was richer.
            rep = distinct_states[matched_idx]
            if cand["ocr_count"] > rep["ocr_count"]:
                rep["ocr_count"] = cand["ocr_count"]
                if rep["ocr_count"] >= 4:
                    rep["is_talking_head_frame"] = False

    distinct_states.sort(key=lambda c: c["t"])

    # 6. Demo-safe talking-head collapse & adaptive leaf budget
    non_th_states = [c for c in distinct_states if not c["is_talking_head_frame"]]
    th_states = [c for c in distinct_states if c["is_talking_head_frame"]]

    is_talking_head_leaf = len(non_th_states) < 2

    # Collapse duplicate talking-head frames to at most 1 sharpest representative
    best_th = (
        [max(th_states, key=lambda c: (1 if c["is_hi_res"] else 0, c["sharpness"]))]
        if th_states
        else []
    )

    if is_talking_head_leaf:
        # Pure talking-head leaf budget: 2–4 frames (1 crisp 2x2 sheet)
        pool = sorted(non_th_states + best_th, key=lambda c: c["t"])
        if len(pool) < 2:
            # Ensure 2–4 temporally spread frames when leaf is purely talking-head
            # so the 1 sheet still shows visual continuity across the segment.
            extra_pool = [c for c in distinct_states if c not in pool]
            if not extra_pool:
                extra_pool = [c for c in enriched if c not in pool]
            need = min(4, max(2, len(pool) + len(extra_pool)))
            combined = sorted(pool + extra_pool, key=lambda c: c["t"])
            selected = _select_temporally_balanced(combined, min(4, need), start_s, end_s)
        else:
            selected = _select_temporally_balanced(pool, min(4, len(pool)), start_s, end_s)
    else:
        # Visual-heavy leaf budget: 8–12 distinct visual states (2–3 crisp 2x2 sheets)
        pool = sorted(non_th_states + best_th, key=lambda c: c["t"])
        target_k = min(12, len(pool))
        selected = _select_temporally_balanced(pool, target_k, start_s, end_s)

    # 7. Render crisp 1600px 2x2 JPEG sheets in podcast_v7/sheets/
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale sheets for this seg_id
    for old_sheet in sheets_dir.glob(f"{seg_id}_sheet_*.jpg"):
        try:
            old_sheet.unlink()
        except OSError:
            pass

    vision_sheets: list[str] = []
    for chunk_idx in range(0, len(selected), 4):
        batch = selected[chunk_idx : chunk_idx + 4]
        sheet_num = (chunk_idx // 4) + 1
        sheet_path = sheets_dir / f"{seg_id}_sheet_{sheet_num:02d}.jpg"
        saved_path = _build_2x2_sheet(batch, sheet_path, sheet_width=1600, header_h=30)
        vision_sheets.append(str(saved_path))

    out_frames = [
        {
            "t": round(float(fr["t"]), 2),
            "path": str(Path(fr["path"]).resolve()),
            "sharpness": round(float(fr["sharpness"]), 2),
        }
        for fr in selected
    ]
    return is_talking_head_leaf, out_frames, vision_sheets


# ---------------------------------------------------------------------------
# Verbatim ASR Assembly (Zero Truncation, Zero Raw OCR)
# ---------------------------------------------------------------------------


def _assemble_leaf_transcripts(
    leaves: list[dict[str, Any]],
    transcript: list[dict[str, Any]],
) -> list[str]:
    """Assign 100% verbatim ASR lines inside each leaf window with [MM:SS] markers.

    Guarantees every utterance inside covered chapter ranges belongs to exactly one leaf
    with zero dropping and zero duplication.
    """
    if not leaves:
        return []
    if not transcript:
        return ["" for _ in leaves]

    leaf_lines: list[list[str]] = [[] for _ in leaves]
    n_leaves = len(leaves)

    for u in transcript:
        t_s = float(u["t_s"])
        assigned = -1
        for idx, lf in enumerate(leaves):
            s0 = float(lf["start_s"])
            s1 = float(lf["end_s"])
            # Inclusive upper bound if last leaf OR next leaf does not start seamlessly at s1
            is_contiguous_next = (idx + 1 < n_leaves) and (
                abs(float(leaves[idx + 1]["start_s"]) - s1) <= 0.05
            )
            if is_contiguous_next:
                in_win = (s0 <= t_s < s1)
            else:
                in_win = (s0 <= t_s <= s1)
            if in_win:
                assigned = idx
                break

        if assigned >= 0:
            ts = _format_mmss(t_s)
            if u.get("speaker"):
                line = f"[{ts}] {u['speaker']}: {u['text']}"
            else:
                line = f"[{ts}] {u['text']}"
            leaf_lines[assigned].append(line)

    return ["\n".join(lines) for lines in leaf_lines]


# ---------------------------------------------------------------------------
# Public API 1: build_long_video_segments
# ---------------------------------------------------------------------------


def build_long_video_segments(
    session_dir: Path | str,
    *,
    video_path: Path | str | None = None,
    force: bool = False,
    use_llm: bool = True,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build (or load cached) 2-level bounded segments with adaptive 2–12 visual states per leaf.

    Args:
        session_dir: Path to `<run_dir>/session` containing `session.json`.
        video_path: Optional path to source video file for fast `-skip_frame nokey` keyframe extraction.
                    If omitted, automatically checked via `find_source_video_path(session_dir)`.
        force: If False and a valid schema_version==1 cache exists at `segments.json`, return it immediately.
        use_llm: Whether to allow the single fast Sonnet call for Level 1 chapter detection when genuine
                 YouTube chapters are missing (fails open to pause-aligned chunks if False or unavailable).
        out_dir: Optional override for output directory (defaults to `Path(session_dir).parent / "podcast_v7"`).
    """
    sdir = Path(session_dir).resolve()
    session_json_path = sdir / "session.json"
    if not session_json_path.is_file():
        raise FileNotFoundError(f"session.json not found in {sdir}")

    resolved_out_dir = Path(out_dir).resolve() if out_dir is not None else (sdir.parent / "podcast_v7")
    cache_path = resolved_out_dir / "segments.json"

    # Fast cache hit path
    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("schema_version") == SCHEMA_VERSION
                and isinstance(cached.get("segments"), list)
                and len(cached["segments"]) > 0
            ):
                return cached
        except Exception as exc:
            logger.warning("Ignoring corrupt segments.json cache %s: %s", cache_path, exc)

    session = json.loads(session_json_path.read_text(encoding="utf-8"))
    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}

    slug = str(session.get("slug") or sdir.parent.name).strip()
    raw_title = (
        session.get("title")
        or video_meta.get("title")
        or video_meta.get("name")
        or slug
    )
    video_title = _clean_video_title(str(raw_title))

    transcript = _normalize_transcript(session)
    shots = _normalize_shots(sdir, session)

    duration_s = _safe_float(video_meta.get("duration_s") or session.get("duration_s"), 0.0)
    if duration_s <= 0.0:
        max_t = 0.0
        if transcript:
            max_t = max(max_t, max(u["end_s"] for u in transcript))
        if shots:
            max_t = max(max_t, max(s["t_s"] for s in shots))
        raw_chs = session.get("chapters") or []
        if isinstance(raw_chs, list):
            for ch in raw_chs:
                if isinstance(ch, dict):
                    max_t = max(max_t, _safe_float(ch.get("end_s", ch.get("end_time", 0.0)), 0.0))
        duration_s = round(max(1.0, max_t), 2)
    else:
        duration_s = round(duration_s, 2)

    # Resolve source video path if available
    resolved_video: Path | None = None
    if video_path is not None:
        vp = Path(video_path)
        if vp.is_file() and vp.stat().st_size > 0:
            resolved_video = vp.resolve()
    if resolved_video is None:
        resolved_video = find_source_video_path(sdir)

    # ------------------------------------------------------------------
    # Level 1: Semantic Chapters
    # ------------------------------------------------------------------
    chapter_source = "youtube"
    raw_chapters = _extract_genuine_youtube_chapters(session, duration_s)

    if raw_chapters is None:
        if use_llm and transcript:
            llm_chapters = _detect_chapters_via_llm(video_title, duration_s, transcript)
            if llm_chapters:
                raw_chapters = llm_chapters
                chapter_source = "llm_index"

    if raw_chapters is None:
        raw_chapters = _build_pause_fallback_chapters(duration_s, transcript)
        chapter_source = "pause_fallback"

    chapters: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_chapters, start=1):
        chapters.append(
            {
                "chapter_id": f"C{idx:02d}",
                "title": str(ch["title"]).strip() or f"Chapter {idx}",
                "start_s": round(float(ch["start_s"]), 2),
                "end_s": round(float(ch["end_s"]), 2),
            }
        )

    # ------------------------------------------------------------------
    # Level 2: Anti-Starvation Bounded Leaves
    # ------------------------------------------------------------------
    leaves = _split_chapters_into_bounded_leaves(chapters, duration_s, transcript)
    leaf_texts = _assemble_leaf_transcripts(leaves, transcript)

    # ------------------------------------------------------------------
    # Adaptive Visual-State Selection + 2x2 Vision Sheets per Leaf
    # ------------------------------------------------------------------
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    segments: list[dict[str, Any]] = []
    n_leaves = len(leaves)

    for idx, lf in enumerate(leaves):
        s0 = float(lf["start_s"])
        s1 = float(lf["end_s"])
        is_contiguous_next = (idx + 1 < n_leaves) and (
            abs(float(leaves[idx + 1]["start_s"]) - s1) <= 0.05
        )
        leaf_shots = [
            sh
            for sh in shots
            if ((s0 <= sh["t_s"] < s1) if is_contiguous_next else (s0 <= sh["t_s"] <= s1))
        ]

        is_talking_head, selected_frames, vision_sheets = _select_adaptive_frames_and_sheets(
            seg_id=lf["seg_id"],
            start_s=s0,
            end_s=s1,
            leaf_shots=leaf_shots,
            video_path=resolved_video,
            out_dir=resolved_out_dir,
        )

        segments.append(
            {
                "seg_id": lf["seg_id"],
                "chapter_id": lf["chapter_id"],
                "chapter_title": lf["chapter_title"],
                "start_s": lf["start_s"],
                "end_s": lf["end_s"],
                "duration_s": lf["duration_s"],
                "is_talking_head": bool(is_talking_head),
                "text": leaf_texts[idx],
                "frames": selected_frames,
                "vision_sheets": vision_sheets,
            }
        )

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "slug": slug,
        "video_title": video_title,
        "duration_s": duration_s,
        "chapter_source": chapter_source,
        "chapters": chapters,
        "segments": segments,
    }
    _atomic_write_json(cache_path, result)
    return result


# ---------------------------------------------------------------------------
# Public API 2: extract_sharp_frame_on_demand
# ---------------------------------------------------------------------------


def _save_image_to_path(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    if src.suffix.lower() in {".jpg", ".jpeg"} and dst.suffix.lower() in {".jpg", ".jpeg"}:
        shutil.copyfile(src, tmp)
    else:
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            fmt = "PNG" if dst.suffix.lower() == ".png" else "JPEG"
            save_kwargs: dict[str, Any] = {"quality": 92} if fmt == "JPEG" else {}
            rgb.save(tmp, format=fmt, **save_kwargs)
    os.replace(tmp, dst)
    return dst.resolve()


def extract_sharp_frame_on_demand(
    video_path: Path | str | None,
    t_s: float,
    out_path: Path | str,
    *,
    session_dir: Path | str | None = None,
) -> Path | None:
    """Extract the sharpest frame near `t_s` on demand (video_path ±1.5s or session fallback).

    1. If `video_path` is a readable file on disk: extracts 3 candidates at
       `max(0, t_s - 1.5)`, `t_s`, `t_s + 1.5` via fast `ffmpeg -ss <t> -i video_path -frames:v 1 -q:v 2`,
       scores sharpness by Laplacian variance, saves the sharpest to `out_path`, and returns it.
    2. If `video_path` is None/missing or ffmpeg fails: finds the closest frame in
       `session_dir / "session.json"` (`shots`) / `session_dir / "frames/"` within ±30s
       (or closest overall), copies it to `out_path`, and returns it.
    """
    target_t = max(0.0, _safe_float(t_s, 0.0))
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Path A: Direct fast ffmpeg extraction from source video
    vp = Path(video_path) if video_path is not None else None
    if vp is not None and vp.is_file() and vp.stat().st_size > 0:
        cand_times: list[float] = []
        for dt in (-1.5, 0.0, 1.5):
            ct = round(max(0.0, target_t + dt), 3)
            if ct not in cand_times:
                cand_times.append(ct)

        with tempfile.TemporaryDirectory(prefix="v7_sharp_") as td:
            td_path = Path(td)
            best_cand: tuple[float, Path] | None = None
            for idx, ct in enumerate(cand_times):
                cand_jpg = td_path / f"cand_{idx}.jpg"
                cmd = [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{ct:.3f}",
                    "-i",
                    str(vp),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(cand_jpg),
                ]
                try:
                    subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
                except Exception as exc:
                    logger.debug("ffmpeg frame grab failed at %.2fs: %s", ct, exc)
                    continue

                if cand_jpg.is_file() and cand_jpg.stat().st_size > 0:
                    try:
                        sharp = _laplacian_variance(cand_jpg)
                    except Exception:
                        sharp = 0.0
                    if best_cand is None or sharp > best_cand[0]:
                        best_cand = (sharp, cand_jpg)

            if best_cand is not None:
                return _save_image_to_path(best_cand[1], dst)

    # Path B: Closest frame fallback from session_dir
    if session_dir is None:
        return None

    sdir = Path(session_dir)
    session_json = sdir / "session.json"
    shots: list[dict[str, Any]] = []
    if session_json.is_file():
        try:
            session = json.loads(session_json.read_text(encoding="utf-8"))
            shots = _normalize_shots(sdir, session)
        except Exception as exc:
            logger.warning("Failed reading session.json for frame fallback: %s", exc)

    if shots:
        hi_res_cands = [(abs(s["t_s"] - target_t), s["hi_res_path"]) for s in shots if s.get("hi_res_path")]
        all_cands = [
            (abs(s["t_s"] - target_t), s["hi_res_path"] or s["thumb_path"])
            for s in shots
            if (s.get("hi_res_path") or s.get("thumb_path")) is not None
        ]

        # 1. Closest hi-res frame within ±30s
        hi_within_30 = [c for c in hi_res_cands if c[0] <= 30.0]
        if hi_within_30:
            best_path = min(hi_within_30, key=lambda c: c[0])[1]
            return _save_image_to_path(best_path, dst)

        # 2. Any frame (hi-res or thumb) within ±30s
        any_within_30 = [c for c in all_cands if c[0] <= 30.0]
        if any_within_30:
            best_path = min(any_within_30, key=lambda c: c[0])[1]
            return _save_image_to_path(best_path, dst)

        # 3. Closest hi-res overall, else closest overall
        if hi_res_cands:
            best_path = min(hi_res_cands, key=lambda c: c[0])[1]
            return _save_image_to_path(best_path, dst)
        if all_cands:
            best_path = min(all_cands, key=lambda c: c[0])[1]
            return _save_image_to_path(best_path, dst)

    # Last resort: any image in session_dir / "frames/"
    frames_dir = sdir / "frames"
    if frames_dir.is_dir():
        imgs = sorted(
            f for f in frames_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS and f.stat().st_size > 0
        )
        if imgs:
            return _save_image_to_path(imgs[0], dst)

    return None


__all__ = [
    "build_long_video_segments",
    "extract_sharp_frame_on_demand",
    "find_source_video_path",
]
