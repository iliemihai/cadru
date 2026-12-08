"""Free Creative HTML+CSS+Inline SVG Mega-Infographic Compiler (Master Plan v6.3).

Transforms a video session + Approved Style Kit into an 840px-wide vertical editorial poster
with 100% free creative HTML+CSS+Inline SVG (zero rigid Python shape templates, zero white SaaS
card slop), grounded strictly in verified Data Ledger facts and Bucket-B diagram frames:

  Step 1/5 — Load Approved Style Kit (`session/approved_style_kit.json`, auto-generating +
             approving if absent), Bucket-B diagram refs, and verified `ledger.json`
             (enforcing T0 = 0 KPIs and ASR-primary conflict resolution).
  Step 2/5 — Grounded Narrative & Plate Plan (`claude-opus-5-5`, `effort="low"`, text-only,
             `timeout_s=75.0`) mapping selected chapters, transcript, ledger facts, and
             Bucket-B diagram refs into 3–4 narrative/visual plates + hero KPIs + footer.
  Step 3/5 — Parallel Creative Plate Authoring (`ThreadPoolExecutor(max_workers=4)`,
             `claude-sonnet-5-5`, `effort="low"`, `timeout_s=70.0` per plate) authoring
             `p_hero`, `p1..pN`, and `p_footer` with `style_ref_sheet.jpg` + optional
             Bucket-B diagram frame for native inline-SVG redrawing + strict sanitization.
  Step 4/5 — Stitch + Chromium Render (`dom_physics_kernel.render_html_poster_artifacts`) ->
             `infographic.png` (1680px 2x Retina) + vector `infographic.pdf` + DOM physics
             audit + 1x fast `Sonnet low` Vision Style-Check (`style_fidelity_gate`) +
             1 fail-open parallel surgical repair pass on flagged plates only.
  Step 5/5 — Self-contained interactive zoomable `infographic.html` with zoom/pan toolbar,
             PNG/PDF downloads, clickable `VIDEO JUMPS` rail (`seekVideo` postMessage),
             clickable `[data-t]` poster elements, and visible `style_match` badge.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextvars
import hashlib
import html
import inspect
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

from studio.browser_pool import build_active_fonts_css, extract_active_families
from studio.claude_sdk_engine import _fmt_mmss, _slugify, query_claude_sdk_json
from studio.font_truth import list_available_families
from studio.typst_harness import set_compile_status

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
POSTER_WIDTH_PX = 840

PLANNER_MODEL = "claude-opus-5-5"
AUTHOR_MODEL = "claude-sonnet-5-5"
REPAIR_MODEL = "claude-sonnet-5-5"

PLANNER_TIMEOUT_S = 75.0
PLATE_TIMEOUT_S = 70.0
REPAIR_TIMEOUT_S = 60.0
MAX_PARALLEL_WORKERS = 4
MAX_REPAIR_PLATES = 2
MAX_TRANSCRIPT_CHARS = 18_000

_SVG_AND_LEAK_VIOLATION_CODES: frozenset[str] = frozenset({
    "SVG_TEXT_OVERLAP",
    "SVG_HTML_COLLISION",
    "SVG_TEXT_CLIP",
    "TEMPLATE_LEAK",
})

CONTENT_SHAPES: tuple[str, ...] = (
    "ARGUMENT",
    "PROCESS",
    "CONVERSATION",
    "DECISIONS",
    "CHRONOLOGY",
    "COMPARISON",
    "SHOWCASE",
)

_SHAPE_ALIASES: dict[str, str] = {
    "EXPLAINER": "ARGUMENT",
    "ESSAY": "ARGUMENT",
    "LECTURE": "ARGUMENT",
    "TUTORIAL": "PROCESS",
    "HOWTO": "PROCESS",
    "HOW_TO": "PROCESS",
    "GUIDE": "PROCESS",
    "PODCAST": "CONVERSATION",
    "INTERVIEW": "CONVERSATION",
    "PANEL": "CONVERSATION",
    "MEETING": "DECISIONS",
    "STANDUP": "DECISIONS",
    "TIMELINE": "CHRONOLOGY",
    "HISTORY": "CHRONOLOGY",
    "RACE": "CHRONOLOGY",
    "VERSUS": "COMPARISON",
    "REVIEW": "COMPARISON",
    "BENCHMARK": "COMPARISON",
    "DEMO": "SHOWCASE",
    "LAUNCH": "SHOWCASE",
    "KEYNOTE": "SHOWCASE",
}

_CONTENT_SHAPE_HINTS: dict[str, str] = {
    "ARGUMENT": "Thesis -> Evidence / Mechanism -> Implications -> Verdict",
    "PROCESS": "Goal -> Ordered Workflow Steps / Checklist -> Execution Rule",
    "CONVERSATION": "Core Question -> Distinct Perspectives & Quotes -> Synthesis",
    "DECISIONS": "Context -> Key Decisions & Owners -> Next Checkpoints",
    "CHRONOLOGY": "Opening State -> Turning Points / Milestones -> Outcome",
    "COMPARISON": "Contenders -> Head-to-Head Tradeoffs -> Recommendation",
    "SHOWCASE": "Headline Reveal -> Capability Deep-Dives -> Call to Action",
}

# ==============================================================================
# Strict Lean JSON Schemas (0 forbidden keys, 0 huge enums)
# ==============================================================================

INFOGRAPHIC_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "core_thesis": {"type": "string"},
        "content_shape": {
            "type": "string",
            "enum": list(CONTENT_SHAPES),
        },
        "kpis": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "label": {"type": "string"},
                    "t_s": {"type": "number"},
                    "fact_id": {"type": "string"},
                },
                "required": ["value", "label", "t_s", "fact_id"],
                "additionalProperties": False,
            },
        },
        "plates": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "plate_id": {"type": "string"},
                    "section_tag": {"type": "string"},
                    "headline": {"type": "string"},
                    "beat_summary": {"type": "string"},
                    "diagram_brief": {"type": "string"},
                    "diagram_ref_shot_id": {"type": "string"},
                    "key_facts": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "transition_to_next": {"type": "string"},
                    "t_s": {"type": "number"},
                },
                "required": [
                    "plate_id",
                    "section_tag",
                    "headline",
                    "beat_summary",
                    "diagram_brief",
                    "diagram_ref_shot_id",
                    "key_facts",
                    "transition_to_next",
                    "t_s",
                ],
                "additionalProperties": False,
            },
        },
        "verdict": {"type": "string"},
        "takeaways": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "text": {"type": "string"},
                    "t_s": {"type": "number"},
                },
                "required": ["label", "text", "t_s"],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "title",
        "subtitle",
        "core_thesis",
        "content_shape",
        "kpis",
        "plates",
        "verdict",
        "takeaways",
    ],
    "additionalProperties": False,
}

INFOGRAPHIC_PLATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "plate_html": {"type": "string"},
        "plate_css": {"type": "string"},
    },
    "required": ["plate_html", "plate_css"],
    "additionalProperties": False,
}


# ==============================================================================
# General Utility & Data Normalization Helpers
# ==============================================================================

def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _parse_t_s(val: Any, dur_s: float = 0.0) -> float:
    """Parse float seconds or MM:SS / HH:MM:SS string into clamped 0.1s precision."""
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        t = max(0.0, float(val))
    elif isinstance(val, str):
        raw = val.strip()
        m = re.match(r"^(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d+))?$", raw)
        if m:
            h = int(m.group(1) or 0)
            mins = int(m.group(2) or 0)
            sec = int(m.group(3) or 0)
            frac = float(f"0.{m.group(4)}") if m.group(4) else 0.0
            t = h * 3600.0 + mins * 60.0 + sec + frac
        else:
            t = max(0.0, _safe_float(raw, 0.0))
    else:
        t = 0.0
    if dur_s > 0.0:
        t = min(t, dur_s)
    return round(t, 1)


def _normalize_content_shape(raw: Any) -> str:
    txt = re.sub(r"[^A-Z_]", "", str(raw or "").strip().upper())
    if txt in CONTENT_SHAPES:
        return txt
    if txt in _SHAPE_ALIASES:
        return _SHAPE_ALIASES[txt]
    return "ARGUMENT"


_SUPERSCRIPT_MAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_RAW_SCI_FLOAT_RE = re.compile(
    r"(?<![#A-Za-z0-9_.])([+-]?\d+(?:\.\d+)?)[eE]([+-]\d+|\d{2,})(?![A-Za-z0-9_])"
)


def _to_unicode_superscript(exp: int) -> str:
    return str(exp).translate(_SUPERSCRIPT_MAP)


def _fmt_compact_number(val: float) -> str:
    s = f"{val:.3g}"
    if "e" in s or "E" in s:
        s = f"{val:.0f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _humanize_scientific_match(m: re.Match[str]) -> str:
    try:
        val = float(f"{m.group(1)}e{m.group(2)}")
    except (ValueError, OverflowError):
        return m.group(0)
    if not math.isfinite(val) or val == 0.0:
        return m.group(0)
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e15:
        exp = int(math.floor(math.log10(av)))
        mant = av / (10.0 ** exp)
        if mant >= 9.995:
            mant /= 10.0
            exp += 1
        m_str = f"{mant:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{m_str} × 10{_to_unicode_superscript(exp)}"
    if 1e12 <= av < 1e15:
        return f"{sign}{_fmt_compact_number(av / 1e12)} trillion"
    if 1e9 <= av < 1e12:
        return f"{sign}{_fmt_compact_number(av / 1e9)} billion"
    if 1e6 <= av < 1e9:
        return f"{sign}{_fmt_compact_number(av / 1e6)} million"
    if 1e3 <= av < 1e6:
        rounded = int(round(av))
        if abs(av - rounded) < 1e-6:
            return f"{sign}{rounded:,}"
        return f"{sign}{_fmt_compact_number(av)}"
    if 0.0 < av < 1e-3:
        exp = int(math.floor(math.log10(av)))
        mant = av / (10.0 ** exp)
        if mant >= 9.995:
            mant /= 10.0
            exp += 1
        m_str = f"{mant:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{m_str} × 10{_to_unicode_superscript(exp)}"
    return m.group(0)


def _humanize_metric_text(text: Any) -> str:
    """Convert raw scientific float notation (`5.18e+14`, `5e+10`, `2.89e-13`) into editorial form."""
    s = str(text or "")
    if not s or ("e" not in s and "E" not in s):
        return s
    return _RAW_SCI_FLOAT_RE.sub(_humanize_scientific_match, s)


def _humanize_html_text_nodes(raw_html: str) -> str:
    """Humanize raw scientific floats inside visible HTML text nodes without touching tag attributes."""
    if not raw_html or ("e" not in raw_html and "E" not in raw_html):
        return raw_html
    parts = re.split(r"(<[^>]+>)", raw_html)
    for idx in range(0, len(parts), 2):
        if parts[idx]:
            parts[idx] = _humanize_metric_text(parts[idx])
    return "".join(parts)


def _load_json_safe(path: Path | None) -> dict[str, Any] | list[Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _normalize_pkg_and_session(
    pkg_data: dict[str, Any] | None,
    session_data: dict[str, Any] | None,
) -> tuple[dict[str, Any], str]:
    """Normalize Cadru ingest package, deck bundle.json, and/or session.json into unified dict."""
    pkg = dict(pkg_data or {})
    sess = session_data if isinstance(session_data, dict) else {}

    ctx_parts: list[str] = []
    for key, label in (("title", "Working title"), ("narrative_thesis", "Narrative thesis"), ("summary", "Summary")):
        if pkg.get(key):
            ctx_parts.append(f"{label}: {str(pkg[key])[:1200]}")

    if not pkg.get("video"):
        sv = sess.get("video") if isinstance(sess.get("video"), dict) else {}
        pkg["video"] = {
            "nume": str(
                sv.get("name")
                or sv.get("nume")
                or pkg.get("source_video")
                or pkg.get("title")
                or "video.mp4"
            ),
            "durata_s": _safe_float(
                sv.get("duration_s")
                if sv.get("duration_s") is not None
                else (sv.get("durata_s") if sv.get("durata_s") is not None else pkg.get("duration_s")),
                600.0,
            ),
        }

    if not pkg.get("capitole"):
        if pkg.get("chapters"):
            capitole: list[dict[str, Any]] = []
            for idx, ch in enumerate(pkg.get("chapters") or [], 1):
                if not isinstance(ch, dict):
                    continue
                idei: list[dict[str, Any]] = []
                for sec in ch.get("sections") or []:
                    if not isinstance(sec, dict):
                        continue
                    bullets = sec.get("bullets") or []
                    btxt = " ".join(
                        str(b.get("text") if isinstance(b, dict) else b) for b in bullets if b
                    )
                    idei.append({
                        "id": str(sec.get("id") or ""),
                        "titlu": str(sec.get("title") or ""),
                        "text": btxt,
                        "start_s": _safe_float(sec.get("start_s"), 0.0),
                    })
                capitole.append({
                    "nr": ch.get("nr", idx),
                    "titlu": str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}"),
                    "start_s": _safe_float(ch.get("start_s"), 0.0),
                    "end_s": _safe_float(ch.get("end_s"), 0.0),
                    "selected": ch.get("selected", True),
                    "is_ad": bool(ch.get("is_ad", False)),
                    "idei": idei,
                })
            pkg["capitole"] = capitole
        elif sess.get("chapters"):
            pkg["capitole"] = [
                {
                    "nr": ch.get("nr", idx),
                    "titlu": str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}"),
                    "start_s": _safe_float(ch.get("start_s"), 0.0),
                    "end_s": _safe_float(ch.get("end_s"), 0.0),
                    "selected": ch.get("selected", True),
                    "is_ad": bool(ch.get("is_ad", False)),
                    "idei": [],
                }
                for idx, ch in enumerate(sess.get("chapters") or [], 1)
                if isinstance(ch, dict)
            ]

    if not pkg.get("transcript"):
        if pkg.get("raw_transcript"):
            pkg["transcript"] = pkg["raw_transcript"]
        elif sess.get("transcript"):
            pkg["transcript"] = sess["transcript"]

    if not pkg.get("sarite"):
        raw_skips = pkg.get("skips") or sess.get("skips") or []
        pkg["sarite"] = [
            {
                "start_s": _safe_float(s.get("start_s"), 0.0),
                "end_s": _safe_float(s.get("end_s"), 0.0),
                "eticheta": str(s.get("label") or s.get("eticheta") or "skip"),
            }
            for s in raw_skips
            if isinstance(s, dict)
        ]

    if not pkg.get("slug") and sess.get("slug"):
        pkg["slug"] = str(sess["slug"])

    return pkg, "\n".join(ctx_parts)


def _filter_selected_chapters(
    chapters_list: list[dict[str, Any]],
    selected_chapters: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Filter out ads/unchecked chapters and restrict to user-selected chapters."""
    raw = [ch for ch in (chapters_list or []) if isinstance(ch, dict)]
    if not raw:
        return []

    filtered = [
        (idx, ch)
        for idx, ch in enumerate(raw, 1)
        if not ch.get("is_ad") and ch.get("selected") is not False
    ]
    if not selected_chapters:
        return [ch for _, ch in filtered]

    sel_nrs: set[int] = set()
    sel_titles: set[str] = set()
    for item in selected_chapters:
        if isinstance(item, dict):
            if item.get("selected") is False:
                continue
            if item.get("nr") is not None:
                try:
                    sel_nrs.add(int(item["nr"]))
                except (TypeError, ValueError):
                    pass
            t = str(item.get("title") or item.get("titlu") or "").strip().lower()
            if t:
                sel_titles.add(t)
        elif isinstance(item, (int, float)) and not isinstance(item, bool):
            sel_nrs.add(int(item))
        elif isinstance(item, str):
            s = item.strip()
            if s.isdigit():
                sel_nrs.add(int(s))
            elif s:
                sel_titles.add(s.lower())

    if sel_nrs or sel_titles:
        matched = []
        for idx, ch in filtered:
            nr = ch.get("nr")
            try:
                nr_int = int(nr) if nr is not None else idx
            except (TypeError, ValueError):
                nr_int = idx
            ct = str(ch.get("titlu") or ch.get("title") or "").strip().lower()
            if (nr_int in sel_nrs) or (ct and ct in sel_titles):
                matched.append(ch)
        if matched:
            return matched

    return [ch for _, ch in filtered]


def _in_chapter_windows(t_s: float, windows: list[tuple[float, float]]) -> bool:
    if not windows:
        return True
    return any((lo - 2.0) <= t_s <= (hi + 2.0) for lo, hi in windows)


def _seg_start_s(seg: dict[str, Any]) -> float:
    return _safe_float(
        seg.get("t")
        if seg.get("t") is not None
        else (seg.get("t_s") if seg.get("t_s") is not None else (seg.get("start_s") if seg.get("start_s") is not None else seg.get("start"))),
        0.0,
    )


def _sample_lines_to_budget(
    segs: list[dict[str, Any]],
    budget_chars: int,
    *,
    mode: str = "uniform",
) -> list[str]:
    if budget_chars <= 0 or not segs:
        return []
    formatted: list[str] = []
    for seg in segs:
        t_val = _seg_start_s(seg)
        txt = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        if txt:
            formatted.append(f"[{_fmt_mmss(t_val)}] {txt}")
    if not formatted:
        return []

    total_len = sum(len(ln) + 1 for ln in formatted)
    if total_len <= budget_chars:
        return formatted

    if mode == "head":
        picked: list[str] = []
        used = 0
        for ln in formatted:
            if used + len(ln) + 1 > budget_chars:
                break
            picked.append(ln)
            used += len(ln) + 1
        return picked or [formatted[0][: max(1, budget_chars)]]

    if mode == "tail":
        picked_rev: list[str] = []
        used = 0
        for ln in reversed(formatted):
            if used + len(ln) + 1 > budget_chars:
                break
            picked_rev.append(ln)
            used += len(ln) + 1
        return list(reversed(picked_rev)) if picked_rev else [formatted[-1][: max(1, budget_chars)]]

    avg_len = max(24.0, total_len / len(formatted))
    target_n = max(1, min(len(formatted), int(budget_chars / avg_len)))
    if target_n == 1:
        return [formatted[0][: max(1, budget_chars)]]

    chosen: list[int] = []
    seen_idx: set[int] = set()
    for i in range(target_n):
        idx = round(i * (len(formatted) - 1) / (target_n - 1))
        if idx not in seen_idx:
            seen_idx.add(idx)
            chosen.append(idx)

    picked = []
    used = 0
    for idx in chosen:
        ln = formatted[idx]
        if used + len(ln) + 1 > budget_chars:
            continue
        picked.append(ln)
        used += len(ln) + 1
    return picked or [formatted[0][: max(1, budget_chars)]]


def _condense_transcript(
    tr_list: list[Any],
    chapter_windows: list[tuple[float, float]] | None = None,
    max_chars: int = MAX_TRANSCRIPT_CHARS,
    *,
    chapters_list: list[dict[str, Any]] | None = None,
    dur_s: float = 0.0,
    session_data: dict[str, Any] | None = None,
    selected_chapters: list[Any] | None = None,
) -> str:
    """Build full-coverage stratified transcript across ALL chapters + opening 2 min + final 3 min."""
    max_chars = max(600, int(max_chars))
    segs = [seg for seg in (tr_list or []) if isinstance(seg, dict) and str(seg.get("text") or "").strip()]
    if not segs:
        return ""

    segs.sort(key=_seg_start_s)
    if chapter_windows:
        in_win = [seg for seg in segs if _in_chapter_windows(_seg_start_s(seg), chapter_windows)]
        if in_win:
            segs = in_win

    # Prefer shared v6.4 stratified builder when available
    try:
        from studio.video_brief import build_stratified_transcript_v64

        eff_dur = max(dur_s, max(_seg_start_s(s) for s in segs), 1.0)
        if session_data and isinstance(session_data, dict):
            sess_arg = dict(session_data)
            if chapter_windows or not sess_arg.get("transcript"):
                sess_arg["transcript"] = segs
        else:
            synth_chapters: list[dict[str, Any]] = []
            if chapters_list:
                for idx, ch in enumerate(chapters_list, 1):
                    if isinstance(ch, dict):
                        synth_chapters.append({
                            "nr": ch.get("nr", idx),
                            "title": str(ch.get("titlu") or ch.get("title") or f"Chapter {idx}"),
                            "start_s": _safe_float(ch.get("start_s"), 0.0),
                            "end_s": _safe_float(ch.get("end_s"), eff_dur),
                            "is_ad": bool(ch.get("is_ad", False)),
                        })
            elif chapter_windows:
                for idx, (lo, hi) in enumerate(chapter_windows, 1):
                    synth_chapters.append({
                        "nr": idx,
                        "title": f"Section {idx}",
                        "start_s": float(lo),
                        "end_s": float(hi),
                        "is_ad": False,
                    })
            sess_arg = {
                "duration_s": eff_dur,
                "chapters": synth_chapters,
                "transcript": segs,
            }
        res_v64 = build_stratified_transcript_v64(
            sess_arg,
            selected_chapters=selected_chapters,
            max_chars=max_chars,
        )
        if isinstance(res_v64, str) and res_v64.strip():
            return res_v64.strip()
    except Exception:
        pass

    # Inline proportional per-chapter stratification fallback (guarantees opening 2m + final 3m)
    min_t = _seg_start_s(segs[0])
    max_seg_t = max(_seg_start_s(s) for s in segs)
    eff_dur = max(dur_s, max_seg_t, 1.0)

    buckets: list[dict[str, Any]] = []
    if chapters_list:
        for idx, ch in enumerate(chapters_list, 1):
            if not isinstance(ch, dict) or ch.get("is_ad") or ch.get("selected") is False:
                continue
            st = _safe_float(ch.get("start_s"), 0.0)
            en = _safe_float(ch.get("end_s"), eff_dur)
            if en > st:
                buckets.append({
                    "title": str(ch.get("titlu") or ch.get("title") or f"Chapter {idx}").strip(),
                    "start_s": st,
                    "end_s": en,
                })
    elif chapter_windows:
        for idx, (lo, hi) in enumerate(chapter_windows, 1):
            if hi > lo:
                buckets.append({"title": f"Section {idx}", "start_s": float(lo), "end_s": float(hi)})

    if not buckets:
        span = max(1.0, eff_dur - min_t)
        n_b = 5 if span >= 300.0 else max(1, int(math.ceil(span / 120.0)))
        step_s = span / n_b
        for idx in range(n_b):
            st = min_t + idx * step_s
            en = eff_dur if idx == n_b - 1 else (min_t + (idx + 1) * step_s)
            buckets.append({"title": f"Segment {idx + 1}", "start_s": st, "end_s": en})

    hook_end_s = min(eff_dur, buckets[0]["start_s"] + 120.0)
    hook_segs = [s for s in segs if _seg_start_s(s) <= hook_end_s] or segs[:4]

    final_anchor_end = max(b["end_s"] for b in buckets)
    eff_final_end = max(final_anchor_end, max_seg_t)
    tail_start_s = max(min_t, eff_final_end - 180.0)
    tail_segs = [s for s in segs if _seg_start_s(s) >= tail_start_s] or segs[-6:]

    hook_budget = max(180, int(max_chars * 0.14))
    tail_budget = max(240, int(max_chars * 0.22))
    chapters_budget = max(240, max_chars - hook_budget - tail_budget - 160)

    hook_lines = _sample_lines_to_budget(hook_segs, hook_budget, mode="head")
    tail_lines = _sample_lines_to_budget(tail_segs, tail_budget, mode="tail")

    total_b_dur = sum(max(1.0, b["end_s"] - b["start_s"]) for b in buckets)
    min_per_b = min(180, chapters_budget // max(1, len(buckets)))
    distributable = max(0, chapters_budget - min_per_b * len(buckets))

    parts: list[str] = [
        f"=== OPENING HOOK ({_fmt_mmss(min_t)} - {_fmt_mmss(hook_end_s)}) ===",
        *hook_lines,
    ]
    for b in buckets:
        b_dur = max(1.0, b["end_s"] - b["start_s"])
        b_budget = min_per_b + int(distributable * (b_dur / total_b_dur))
        b_head = f"\n=== {b['title']} ({_fmt_mmss(b['start_s'])} - {_fmt_mmss(b['end_s'])}) ==="
        b_segs = [s for s in segs if (b["start_s"] - 1.0) <= _seg_start_s(s) <= (b["end_s"] + 1.0)]
        b_lines = _sample_lines_to_budget(b_segs, max(80, b_budget - len(b_head) - 2), mode="uniform")
        parts.append(b_head)
        parts.extend(b_lines or ["(no spoken dialogue in window)"])

    tail_head = f"\n=== FINAL 3 MINUTES / ENDING PAYOFF ({_fmt_mmss(tail_start_s)} - {_fmt_mmss(eff_final_end)}) ==="
    parts.append(tail_head)
    parts.extend(tail_lines)

    out = "\n".join(parts)
    if len(out) > max_chars:
        tail_block = "\n".join([tail_head, *tail_lines])
        keep_prefix = max(120, max_chars - len(tail_block) - 16)
        out = out[:keep_prefix].rstrip() + "\n...\n" + tail_block
        if len(out) > max_chars:
            out = out[:max_chars]
    return out


# ==============================================================================
# Step 1 Helpers — Approved Style Kit, Bucket-B Diagram Refs, Verified Ledger
# ==============================================================================

def _resolve_existing_path(raw_path: Any, *roots: Path | None) -> Path | None:
    if not raw_path:
        return None
    s = str(raw_path).strip()
    if not s:
        return None
    p = Path(s)
    if p.is_file():
        return p
    for root in roots:
        if root is None:
            continue
        cand = root / s.lstrip("/")
        if cand.is_file():
            return cand
        cand2 = root / Path(s).name
        if cand2.is_file():
            return cand2
    return None


def _build_fallback_kit(style_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Minimal deterministic fallback kit only used if called completely without a session_dir."""
    colors = (style_spec or {}).get("colors") if isinstance((style_spec or {}).get("colors"), dict) else {}
    bg = str(colors.get("bg_canvas") or "#f5f1e8")
    surface = str(colors.get("surface_alt") or colors.get("surface") or "#ebe4d6")
    dark = str(colors.get("dark_panel") or "#1c2434")
    ink = str(colors.get("ink_body") or "#1a1f2b")
    ink_dark = str(colors.get("ink_dark") or "#f7f4ec")
    accent = str(colors.get("accent_fill") or colors.get("accent_text") or "#b54434")
    fams = extract_active_families(style_spec)
    disp = fams[0] if fams else "Fraunces"
    body = fams[1] if len(fams) > 1 else "Inter"
    mono = fams[2] if len(fams) > 2 else "JetBrains Mono"
    tokens_css = f""":root {{
  --vb-bg: {bg};
  --vb-surface: {surface};
  --vb-dark: {dark};
  --vb-ink: {ink};
  --vb-ink-light: {ink_dark};
  --vb-accent: {accent};
  --vb-font-display: '{disp}', Georgia, serif;
  --vb-font-body: '{body}', sans-serif;
  --vb-font-mono: '{mono}', monospace;
}}
body {{
  background: var(--vb-bg);
  color: var(--vb-ink);
  font-family: var(--vb-font-body);
}}"""
    kit_hash = hashlib.sha256(tokens_css.encode("utf-8")).hexdigest()[:16]
    return {
        "approved": True,
        "kit_hash": kit_hash,
        "style_name": str((style_spec or {}).get("archetype_id") or "Editorial Video Style"),
        "aesthetic_notes": "Warm editorial composition with rich colored bands and custom inline SVG diagrams.",
        "tier": "TIER_3_MINIMAL_CAMERA",
        "font_families": list(dict.fromkeys([disp, body, mono, "STIX Two Math", "Noto Sans Symbols 2"])),
        "palette_hexes": [bg, surface, dark, accent, ink],
        "style_tokens_css": tokens_css,
        "preview_infographic_block_html": "",
        "style_ref_sheet_rel": "",
        "diagram_refs": [],
        "include_framed_photos": False,
    }


def _load_or_auto_approve_style_kit(
    session_dir: Path | None,
    *,
    include_framed_photos: bool | None = None,
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load `session/approved_style_kit.json` (0s!) or auto-run preview + approve if absent."""
    if session_dir is None or not Path(session_dir).is_dir():
        kit = _build_fallback_kit(style_spec)
        if include_framed_photos is not None:
            kit["include_framed_photos"] = bool(include_framed_photos)
        return kit

    sdir = Path(session_dir)
    from studio.style_preview_engine import (
        approve_style_kit,
        generate_unified_style_preview,
        load_approved_style_kit,
    )

    kit = load_approved_style_kit(sdir)
    if isinstance(kit, dict) and kit.get("style_tokens_css"):
        return kit

    # Auto-generate unified preview + approve seamlessly when user clicked Generate directly
    generate_unified_style_preview(
        sdir,
        include_framed_photos=bool(include_framed_photos) if include_framed_photos is not None else False,
    )
    approved = approve_style_kit(sdir, include_framed_photos=include_framed_photos)
    if isinstance(approved, dict) and approved.get("style_tokens_css"):
        return approved

    reloaded = load_approved_style_kit(sdir)
    if isinstance(reloaded, dict) and reloaded.get("style_tokens_css"):
        return reloaded

    return _build_fallback_kit(style_spec)


def _extract_anchor_infographic_html(kit: dict[str, Any]) -> str:
    for key in ("preview_infographic_block_html", "infographic_block_html", "preview_infographic_html"):
        val = kit.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    previews = kit.get("previews") if isinstance(kit.get("previews"), dict) else {}
    for key in ("infographic_html", "preview_infographic_block_html", "infographic_block_html"):
        val = previews.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _resolve_diagram_refs_and_style_sheet(
    session_dir: Path | None,
    session_data: dict[str, Any] | None,
    kit: dict[str, Any],
    chapter_windows: list[tuple[float, float]] | None = None,
) -> tuple[Path | None, list[dict[str, Any]]]:
    """Load Bucket-A `style_ref_sheet.jpg` and Bucket-B `diagram_refs` cleanly."""
    run_dir = session_dir.parent if session_dir is not None else None
    style_sheet = _resolve_existing_path(
        kit.get("style_ref_sheet_rel") or kit.get("style_ref_sheet_path"),
        session_dir,
        run_dir,
    )
    if style_sheet is None and session_dir is not None:
        cand = session_dir / "style_ref_sheet.jpg"
        if cand.is_file():
            style_sheet = cand

    raw_refs: list[Any] = []
    if isinstance(kit.get("diagram_refs"), list) and kit["diagram_refs"]:
        raw_refs = list(kit["diagram_refs"])
    elif session_dir is not None:
        djson = _load_json_safe(session_dir / "diagram_refs.json")
        if isinstance(djson, list):
            raw_refs = djson
        elif isinstance(djson, dict) and isinstance(djson.get("diagram_refs"), list):
            raw_refs = list(djson["diagram_refs"])

    if (not raw_refs or style_sheet is None) and session_dir is not None and isinstance(session_data, dict):
        try:
            from studio.frame_roles import separate_session_frames

            sep = separate_session_frames(session_dir, session_data)
            if isinstance(sep, dict):
                if style_sheet is None:
                    style_sheet = _resolve_existing_path(
                        sep.get("style_ref_sheet_path") or sep.get("style_ref_sheet"),
                        session_dir,
                        run_dir,
                    )
                if not raw_refs and isinstance(sep.get("diagram_refs"), list):
                    raw_refs = list(sep["diagram_refs"])
        except Exception:
            pass

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_refs:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("shot_id") or item.get("id") or "").strip()
        if not sid or sid in seen_ids:
            continue
        t_s = _parse_t_s(item.get("t_s") if item.get("t_s") is not None else item.get("start_s"))
        fpath = _resolve_existing_path(
            item.get("path") or item.get("frame_rel") or item.get("frame_path") or f"frames/{sid}.jpg",
            session_dir,
            run_dir,
        )
        ocr_text = re.sub(r"\s+", " ", str(item.get("ocr_text") or "")).strip()
        summary_hint = re.sub(r"\s+", " ", str(item.get("summary_hint") or "")).strip()
        seen_ids.add(sid)
        normalized.append({
            "shot_id": sid,
            "t_s": t_s,
            "path": str(fpath) if fpath else "",
            "ocr_text": ocr_text[:240],
            "summary_hint": summary_hint[:180],
        })

    if chapter_windows and normalized:
        in_win = [d for d in normalized if _in_chapter_windows(float(d["t_s"]), chapter_windows)]
        if in_win:
            normalized = in_win

    return style_sheet, normalized[:16]


def _extract_ledger_fact_anchor(fact: dict[str, Any]) -> tuple[float, str, bool, str, str]:
    """Return `(t_s, authoritative_text, has_conflict, spoken_text, visual_text)` honoring ASR-primary."""
    anchors = fact.get("anchors") if isinstance(fact.get("anchors"), dict) else {}
    spoken = anchors.get("spoken") if isinstance(anchors.get("spoken"), dict) else {}
    visual = anchors.get("visual") if isinstance(anchors.get("visual"), dict) else {}
    conflict = fact.get("conflict") if isinstance(fact.get("conflict"), dict) else {}

    has_conflict = bool(conflict.get("flag"))
    spoken_txt = str(conflict.get("spoken_text") or fact.get("display_text") or fact.get("raw_text") or "").strip()
    visual_txt = str(conflict.get("visual_text") or "").strip()

    # ASR is strictly authoritative on OCR-vs-ASR conflict!
    if has_conflict and spoken_txt:
        auth_text = spoken_txt
    else:
        auth_text = str(fact.get("display_text") or fact.get("raw_text") or spoken_txt or "").strip()

    auth_text = _humanize_metric_text(auth_text)
    spoken_txt = _humanize_metric_text(spoken_txt)
    visual_txt = _humanize_metric_text(visual_txt)

    jump_src = str(fact.get("primary_jump_source") or "spoken").lower()
    if jump_src == "visual" and visual.get("t_s") is not None:
        t_s = _parse_t_s(visual.get("t_s"))
    elif spoken.get("t_s") is not None:
        t_s = _parse_t_s(spoken.get("t_s"))
    elif visual.get("t_s") is not None:
        t_s = _parse_t_s(visual.get("t_s"))
    else:
        t_s = _parse_t_s(fact.get("t_s"))

    return t_s, auth_text, has_conflict, spoken_txt, visual_txt


def _index_ledger_facts(
    ledger: dict[str, Any] | None,
    chapter_windows: list[tuple[float, float]] | None = None,
) -> tuple[str, dict[str, dict[str, Any]], str]:
    """Return `(ledger_tier, facts_by_id, prompt_block)` enforcing T0 & ASR-primary conflicts."""
    if not isinstance(ledger, dict):
        return "", {}, "(No verified Data Ledger provided — cite only explicit facts from the transcript.)"

    tier = str(ledger.get("tier") or "").strip().upper()
    raw_facts = [f for f in (ledger.get("facts") or []) if isinstance(f, dict) and f.get("admissible") is not False]

    facts_by_id: dict[str, dict[str, Any]] = {}
    lines: list[str] = []
    for f in raw_facts:
        fid = str(f.get("fact_id") or "").strip()
        if not fid:
            continue
        t_s, auth_text, has_conflict, spoken_txt, visual_txt = _extract_ledger_fact_anchor(f)
        if chapter_windows and not _in_chapter_windows(t_s, chapter_windows):
            continue
        entity = str(f.get("entity") or "").strip()
        period = str(f.get("period") or "").strip()
        entry = {
            "fact_id": fid,
            "display_text": auth_text,
            "entity": entity,
            "period": period,
            "t_s": t_s,
            "has_conflict": has_conflict,
            "spoken_text": spoken_txt,
            "visual_text": visual_txt,
        }
        facts_by_id[fid] = entry
        if len(lines) < 48:
            meta = " | ".join(p for p in (entity, period) if p)
            conf_note = (
                f' [CONFLICT ASR-PRIMARY: use spoken "{spoken_txt}", ignore on-screen "{visual_txt}"]'
                if has_conflict
                else ""
            )
            lines.append(
                f"- {fid}: {auth_text}"
                f"{(' — ' + meta) if meta else ''} "
                f"@ {_fmt_mmss(t_s)} ({t_s:.1f}s){conf_note}"
            )

    if tier == "T0":
        header = (
            "LEDGER TIER: T0 (NO ADMISSIBLE QUANTITATIVE METRICS).\n"
            "HARD RULE: `kpis` MUST be an empty array `[]`. NEVER invent percentages, scores, or numbers."
        )
    else:
        header = (
            f"LEDGER TIER: {tier or 'T1'} ({len(facts_by_id)} verified admissible facts).\n"
            "HARD RULE: Every KPI value MUST match a verified fact below (`fact_id` + exact `t_s`). "
            "On any ASR-vs-OCR conflict, ALWAYS use the spoken ASR-primary value."
        )

    block = header + ("\n" + "\n".join(lines) if lines else "\n- (No numeric facts in selected chapters.)")
    return tier, facts_by_id, block


def _resolve_validated_font_families(kit: dict[str, Any], style_spec: dict[str, Any] | None = None) -> list[str]:
    """Validate kit font families against `fonts/manifest.json` so Chromium only loads bundled SIL-OFL fonts."""
    available = list_available_families()
    avail_by_low = {f.lower(): f for f in available}

    candidates: list[str] = []
    for f in (kit.get("font_families") or []):
        if isinstance(f, str) and f.strip():
            candidates.append(f.strip())
    if not candidates and style_spec:
        candidates.extend(extract_active_families(style_spec))

    resolved: list[str] = []
    seen: set[str] = set()
    for fam in candidates:
        canon = avail_by_low.get(fam.lower())
        if canon and canon.lower() not in seen:
            resolved.append(canon)
            seen.add(canon.lower())

    if not resolved:
        for d in ("Fraunces", "Inter", "JetBrains Mono"):
            if d.lower() in avail_by_low and d.lower() not in seen:
                resolved.append(avail_by_low[d.lower()])
                seen.add(d.lower())

    for fb in ("STIX Two Math", "Noto Sans Symbols 2"):
        if fb.lower() in avail_by_low and fb.lower() not in seen:
            resolved.append(avail_by_low[fb.lower()])
            seen.add(fb.lower())

    return resolved


def _load_or_build_visual_facts(session_dir: Path | None) -> dict[str, Any] | None:
    """Load cached `session/visual_facts.json` or fail-open build via `studio.visual_intel`."""
    if session_dir is None or not Path(session_dir).is_dir():
        return None
    sdir = Path(session_dir)
    try:
        from studio.visual_intel import extract_visual_facts, load_visual_facts

        vf = load_visual_facts(sdir)
        if isinstance(vf, dict):
            return vf
        if (sdir / "diagram_refs.json").is_file() or (sdir / "session.json").is_file():
            vf = extract_visual_facts(sdir)
            if isinstance(vf, dict):
                return vf
    except Exception:
        pass
    loaded = _load_json_safe(sdir / "visual_facts.json")
    return loaded if isinstance(loaded, dict) else None


def _load_or_build_video_brief(
    session_dir: Path | None,
    *,
    ledger: dict[str, Any] | None = None,
    visual_facts: dict[str, Any] | None = None,
    selected_chapters: list[Any] | None = None,
) -> dict[str, Any] | None:
    """Load cached `session/video_brief.json` or fail-open build via `studio.video_brief`."""
    if session_dir is None or not Path(session_dir).is_dir():
        return None
    sdir = Path(session_dir)
    try:
        from studio.video_brief import build_video_brief, load_video_brief

        vb = load_video_brief(sdir) if not selected_chapters else None
        if isinstance(vb, dict) and vb.get("narrative_spine"):
            return vb
        if (sdir / "session.json").is_file():
            vb = build_video_brief(
                sdir,
                ledger=ledger,
                visual_facts=visual_facts,
                selected_chapters=selected_chapters,
            )
            if isinstance(vb, dict):
                return vb
    except Exception:
        pass
    loaded = _load_json_safe(sdir / "video_brief.json")
    return loaded if isinstance(loaded, dict) else None


def _index_visual_facts(
    visual_facts: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(visual_facts, dict):
        return {}, []
    raw_list = visual_facts.get("frames") if isinstance(visual_facts.get("frames"), list) else visual_facts.get("items")
    items = [it for it in (raw_list or []) if isinstance(it, dict)]
    by_shot: dict[str, dict[str, Any]] = {}
    for it in items:
        sid = str(it.get("shot_id") or "").strip()
        if sid:
            by_shot[sid] = it
            by_shot[sid.upper()] = it
    return by_shot, items


def _find_matching_visual_fact(
    plate: dict[str, Any],
    vf_by_shot: dict[str, dict[str, Any]],
    vf_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    sid = str(plate.get("diagram_ref_shot_id") or "").strip()
    if sid:
        if sid in vf_by_shot:
            return vf_by_shot[sid]
        if sid.upper() in vf_by_shot:
            return vf_by_shot[sid.upper()]
    if not vf_items:
        return None
    pt_s = _safe_float(plate.get("t_s"), 0.0)
    best: dict[str, Any] | None = None
    best_dist = 45.0
    for it in vf_items:
        it_t = _safe_float(it.get("t_s"), -9999.0)
        dist = abs(it_t - pt_s)
        if dist <= best_dist:
            best_dist = dist
            best = it
    return best


def _format_visual_fact_for_prompt(vf_item: dict[str, Any] | None) -> str:
    if not isinstance(vf_item, dict):
        return ""
    lines: list[str] = []
    vkind = str(vf_item.get("visual_kind") or "diagram").strip()
    vtitle = str(vf_item.get("title") or "").strip()
    sid = str(vf_item.get("shot_id") or "").strip()
    tc = str(vf_item.get("timecode") or _fmt_mmss(_safe_float(vf_item.get("t_s"), 0.0))).strip()
    lines.append(f"- Source Shot: {sid or 'frame'} @ {tc} | kind={vkind}" + (f" | title={vtitle}" if vtitle else ""))
    exact = _humanize_metric_text(str(vf_item.get("exact_transcription") or "").strip())
    if exact:
        lines.append(f"- Exact On-Screen Transcription (equations/labels/text): {exact[:1100]}")
    headers = [str(h).strip() for h in (vf_item.get("table_headers") or []) if str(h).strip()]
    rows = vf_item.get("table_rows") or []
    if headers or rows:
        if headers:
            lines.append(f"- Table/Matrix Headers: {json.dumps(headers, ensure_ascii=False)}")
        clean_rows = [
            [_humanize_metric_text(c) for c in r]
            for r in rows[:8]
            if isinstance(r, list)
        ]
        if clean_rows:
            lines.append(f"- Table/Matrix Rows: {json.dumps(clean_rows, ensure_ascii=False)}")
    rels = [_humanize_metric_text(r) for r in (vf_item.get("relationships") or []) if str(r or "").strip()]
    if rels:
        lines.append(f"- Exact Relationships & Arrows: {json.dumps(rels[:10], ensure_ascii=False)}")
    nums = [_humanize_metric_text(n) for n in (vf_item.get("key_numbers") or []) if str(n or "").strip()]
    if nums:
        lines.append(f"- Key Verified On-Screen Values: {json.dumps(nums[:10], ensure_ascii=False)}")
    return "\n".join(lines)


def _format_narrative_spine_block(video_brief: dict[str, Any] | None) -> tuple[str, int, str]:
    """Return `(prompt_block, essential_beats_count, real_ending_payoff)`."""
    if not isinstance(video_brief, dict):
        return "", 0, ""
    spine = video_brief.get("narrative_spine") if isinstance(video_brief.get("narrative_spine"), dict) else {}
    core_thesis = _humanize_metric_text(str(video_brief.get("core_thesis") or "").strip())
    domain_kind = str(video_brief.get("domain_kind") or "").strip()
    hook = _humanize_metric_text(str(spine.get("hook") or "").strip())
    ending = _humanize_metric_text(str(spine.get("real_ending_payoff") or "").strip())
    beats = [b for b in (spine.get("beats") or []) if isinstance(b, dict)]
    disambig = [
        _humanize_metric_text(d)
        for d in (video_brief.get("entity_disambiguation") or [])
        if str(d or "").strip()
    ]

    essential_count = sum(1 for b in beats if b.get("is_essential", True))
    lines: list[str] = []
    if domain_kind:
        lines.append(f"DOMAIN KIND: {domain_kind}")
    if core_thesis:
        lines.append(f"CORE THESIS: {core_thesis}")
    if hook:
        lines.append(f"OPENING HOOK: {hook}")
    if beats:
        lines.append("ESSENTIAL NARRATIVE BEATS & CAUSAL BRIDGES (MUST preserve story progression):")
        for idx, b in enumerate(beats, 1):
            ess = " [ESSENTIAL]" if b.get("is_essential", True) else ""
            ct = str(b.get("chapter_title") or f"Beat {idx}").strip()
            tr = str(b.get("time_range") or "").strip()
            claim = _humanize_metric_text(str(b.get("core_claim") or "").strip())
            bridge = _humanize_metric_text(str(b.get("causal_bridge") or "").strip())
            lines.append(
                f"  {idx}. {ct} ({tr}){ess}: {claim}"
                + (f" -> CAUSAL BRIDGE: {bridge}" if bridge else "")
            )
    if ending:
        lines.append(f"REAL ENDING PAYOFF (VERDICT MUST DELIVER THIS OUTCOME): {ending}")
    if disambig:
        lines.append("ENTITY DISAMBIGUATION (NEVER treat these as separate entities):")
        for d in disambig[:8]:
            lines.append(f"  - {d}")
    return "\n".join(lines), essential_count, ending


# ==============================================================================
# Step 2 — Grounded Narrative & Plate Plan (`claude-opus-5-5`, `effort="low"`)
# ==============================================================================

def _build_planner_prompt(
    *,
    vid_name: str,
    dur_s: float,
    lang_label: str,
    chapters_block: str,
    condensed_tr: str,
    skips_hint: str,
    ledger_block: str,
    ledger_tier: str,
    diagram_refs: list[dict[str, Any]],
    kit: dict[str, Any],
    default_shape: str,
    context_hint: str,
    video_brief: dict[str, Any] | None = None,
    visual_facts: dict[str, Any] | None = None,
) -> str:
    vf_by_shot, _ = _index_visual_facts(visual_facts)
    diag_lines = []
    for d in diagram_refs:
        sid_str = str(d["shot_id"])
        vf_match = vf_by_shot.get(sid_str) or vf_by_shot.get(sid_str.upper())
        if vf_match:
            vf_hint = (
                f"[{vf_match.get('visual_kind') or 'diagram'}] {vf_match.get('title') or ''} — "
                f"{_humanize_metric_text(str(vf_match.get('exact_transcription') or '')[:160])}"
            ).strip()
        else:
            vf_hint = d.get("summary_hint") or d.get("ocr_text") or "(visual diagram frame)"
        diag_lines.append(
            f'- shot_id="{d["shot_id"]}" @ {_fmt_mmss(d["t_s"])} ({d["t_s"]:.1f}s): {vf_hint}'
        )
    diag_block = "\n".join(diag_lines) if diag_lines else "- (No Bucket-B diagram frames available; specify original conceptual SVG diagrams.)"

    spine_block, essential_count, ending_payoff = _format_narrative_spine_block(video_brief)
    is_long_or_dense = (dur_s >= 1500.0) or (essential_count >= 4)
    plate_count_rule = (
        "design **4 or 5** discrete visual/narrative plates (`plate_id`: `\"p1\"`, `\"p2\"`, `\"p3\"`, `\"p4\"`, optionally `\"p5\"`) "
        "so EVERY essential beat — including the final chapter and climax — gets dedicated space and is NEVER dropped!"
        if is_long_or_dense
        else "design **3 or 4** discrete visual/narrative plates (`plate_id`: `\"p1\"`, `\"p2\"`, `\"p3\"`, optionally `\"p4\"`)"
    )

    kpi_rule = (
        "kpis MUST be strictly `[]` (empty array) because Ledger Tier is T0!"
        if ledger_tier == "T0"
        else "kpis: 0 to 4 high-impact verified numeric metrics ONLY from the Data Ledger (exact `fact_id`, exact `t_s`, ASR-primary value). Format ALL values in human-readable editorial form (e.g. `518 trillion`, `50 billion`, `2.89 × 10⁻¹³`) — NEVER raw `5.18e+14` or `5e+10`! If fewer than 2 strong metrics exist, return fewer (or `[]`)."
    )

    verdict_rule = (
        f"5. `verdict`: 1 memorable closing synthesis sentence (<= 24 words) that MUST state the actual experimental/story outcome (`{ending_payoff[:180]}`), NEVER merely recycling intro bullets!"
        if ending_payoff
        else "5. `verdict`: 1 memorable closing synthesis sentence (<= 24 words) stating the actual experimental, mathematical, or story outcome from the video's ending — NEVER merely repeating the opening hook or intro bullets!"
    )

    return f"""Design a tight, visual-first Narrative & Plate Plan for ONE vertical 840px mega-infographic poster.
Respond strictly in {lang_label}. Output ONLY valid JSON matching the schema.

VIDEO: {vid_name} (Duration: {_fmt_mmss(dur_s)})
STYLE IDENTITY: {kit.get('style_name') or 'Video Native Style'} ({kit.get('tier') or 'TIER_1_RICH_VIDEO'})
AESTHETIC NOTES: {str(kit.get('aesthetic_notes') or '')[:350]}
DEFAULT CONTENT SHAPE HINT: {default_shape} ({_CONTENT_SHAPE_HINTS.get(default_shape, '')})
{('CONTEXT HINT: ' + context_hint[:800]) if context_hint else ''}
{('EXCLUDED SPONSORS/SKIPS (IGNORE COMPLETELY): ' + skips_hint) if skips_hint else ''}

{(f"<narrative_spine>{chr(10)}{spine_block}{chr(10)}</narrative_spine>{chr(10)}") if spine_block else ''}<selected_chapters>
{chapters_block}
</selected_chapters>

<verified_data_ledger>
{ledger_block}
</verified_data_ledger>

<bucket_b_diagram_refs>
{diag_block}
</bucket_b_diagram_refs>

<condensed_transcript>
{condensed_tr}
</condensed_transcript>

PLANNING RULES (STRICT):
1. `title` (<= 9 words), `subtitle` (<= 14 words), `core_thesis` (1 punchy sentence <= 22 words).
2. `content_shape`: pick the single best structural spine from {list(CONTENT_SHAPES)}.
3. {kpi_rule}
4. `plates`: {plate_count_rule} carrying the viewer cleanly from opening mystery/setup through every essential chapter to the real ending/climax:
   - **Proportional Full-Video Coverage:** Allocate plates proportionally across the full video duration so every non-AD chapter/act gets fair coverage (NEVER squeeze a 15-20 minute Q&A, proof, or ending arc into a single cluttered collage!).
   - Clean editorial `section_tag` labels ONLY (e.g., `I · THE QUESTION`, `THE CLIMB`) — NEVER put monospace timestamps (`ARGUMENT · 34:27`, `▶ 04:31`, `00:06`) or internal placeholders (`HERO`, `KEY STAT`, `short bar`, `click to seek`, `outcomes not legible`) in `section_tag`, `headline`, or copy! Keep timestamps strictly in `t_s`.
   - Each plate MUST have a concrete visual diagram/illustration blueprint in `diagram_brief` (describing exact spatial layout, shapes, curves, labels, arrows, equations, or comparative geometry so a creative HTML+SVG artist can draw it natively!). **NEVER specify fabricated numeric plots or invented axes** (e.g., an invented `-200..200` error curve): any numeric plot MUST use verified data points from `ledger.json` or `visual_facts.json`; otherwise specify a clean conceptual diagram without invented numeric axes!
   - Whenever a Bucket-B `shot_id` above shows a real video diagram relevant to that plate (e.g., mountain scale, wave diagram, payoff matrix, timeline, equation visual, scoreboard), set `diagram_ref_shot_id` to that EXACT `shot_id` so the downstream artist receives the full-res frame + exact transcription! Otherwise set `diagram_ref_shot_id` to `""`. Never reuse the same `shot_id` on two plates.
   - `beat_summary`: crisp 1–2 sentence takeaway (<= 26 words, ZERO text walls) carrying explicit causal continuity (`but / therefore / which forces`).
   - `key_facts`: 2–4 concise grounded bullets (<= 12 words each, citing exact verified numbers/terms in human-readable form — NEVER `5.18e+14` or `5e+10`!).
   - `transition_to_next`: 1 short explicit causal bridge phrase (`but / therefore / which forces`) linking to the next plate (`""` on the last plate) so consecutive plates build a continuous argument.
   - `t_s`: exact video timestamp in seconds (float) where that beat happens.
{verdict_rule}
6. `takeaways`: 0 to 3 crisp, actionable/memorable takeaways (`label` <= 4 words, `text` <= 12 words, exact `t_s`) grounded in the real ending & key evidence.
7. **STRICT SOURCE GROUNDING & CONCLUSION HONESTY:** NEVER state a stronger conclusion than the speaker! If data analysis is still ongoing (e.g., "still analyzing data"), the headline/verdict MUST say analysis is underway (NOT "Einstein Holds"). NEVER fabricate statistics from casual speech (`a minute` != `2 minutes`; NEVER invent `31 years` or fake chord/fretboard labels like `Town A/B/C`). NEVER include sponsor/ad segments. NEVER use raw scientific float strings like `5.18e+14`."""


def _sanitize_narrative_plan(
    raw_plan: dict[str, Any],
    *,
    vid_name: str,
    dur_s: float,
    default_shape: str,
    ledger_tier: str,
    facts_by_id: dict[str, dict[str, Any]],
    diagram_refs: list[dict[str, Any]],
    chapters_list: list[dict[str, Any]],
) -> dict[str, Any]:
    plan = dict(raw_plan or {})
    title = _humanize_metric_text(re.sub(r"\s+", " ", str(plan.get("title") or vid_name)).strip())[:120]
    subtitle = _humanize_metric_text(re.sub(r"\s+", " ", str(plan.get("subtitle") or "Visual Infographic Breakdown")).strip())[:160]
    core_thesis = _humanize_metric_text(re.sub(r"\s+", " ", str(plan.get("core_thesis") or "")).strip())[:260]
    content_shape = _normalize_content_shape(plan.get("content_shape") or default_shape)

    # KPIs: enforce T0 = 0 KPIs and ASR-primary conflict truth + exact ledger t_s
    clean_kpis: list[dict[str, Any]] = []
    if ledger_tier != "T0":
        for item in (plan.get("kpis") or [])[:4]:
            if not isinstance(item, dict):
                continue
            val = _humanize_metric_text(re.sub(r"\s+", " ", str(item.get("value") or "")).strip())[:36]
            lbl = _humanize_metric_text(re.sub(r"\s+", " ", str(item.get("label") or "")).strip())[:48]
            fid = str(item.get("fact_id") or "").strip()
            t_s = _parse_t_s(item.get("t_s"), dur_s)
            if fid and fid in facts_by_id:
                lf = facts_by_id[fid]
                t_s = _parse_t_s(lf["t_s"], dur_s)
                if lf.get("has_conflict"):
                    vis = str(lf.get("visual_text") or "").strip().lower()
                    spk = _humanize_metric_text(str(lf.get("spoken_text") or lf.get("display_text") or "").strip())
                    if spk and (not val or (vis and vis in val.lower())):
                        val = spk[:36]
                elif not val:
                    val = _humanize_metric_text(str(lf.get("display_text") or ""))[:36]
            if val and lbl:
                clean_kpis.append({
                    "value": val,
                    "label": lbl,
                    "t_s": t_s,
                    "fact_id": fid,
                })

    valid_shot_ids = {str(d["shot_id"]) for d in diagram_refs if d.get("shot_id")}
    used_shots: set[str] = set()
    clean_plates: list[dict[str, Any]] = []
    for idx, p in enumerate((plan.get("plates") or [])[:5], 1):
        if not isinstance(p, dict):
            continue
        pid = re.sub(r"[^a-zA-Z0-9_-]", "", str(p.get("plate_id") or f"p{idx}")) or f"p{idx}"
        if pid in ("p_hero", "p_footer") or any(cp["plate_id"] == pid for cp in clean_plates):
            pid = f"p{idx}"
        shot_id = str(p.get("diagram_ref_shot_id") or "").strip()
        if shot_id not in valid_shot_ids or shot_id in used_shots:
            shot_id = ""
        else:
            used_shots.add(shot_id)
        key_facts = [
            _humanize_metric_text(re.sub(r"\s+", " ", str(kf)).strip())[:140]
            for kf in (p.get("key_facts") or [])[:4]
            if str(kf or "").strip()
        ]
        clean_plates.append({
            "plate_id": pid,
            "section_tag": _humanize_metric_text(re.sub(r"\s+", " ", str(p.get("section_tag") or f"PART {idx:02d}")).strip())[:40],
            "headline": _humanize_metric_text(re.sub(r"\s+", " ", str(p.get("headline") or f"Key Beat {idx}")).strip())[:110],
            "beat_summary": _humanize_metric_text(re.sub(r"\s+", " ", str(p.get("beat_summary") or "")).strip())[:280],
            "diagram_brief": _humanize_metric_text(re.sub(r"\s+", " ", str(p.get("diagram_brief") or "Clean conceptual visual diagram.")).strip())[:500],
            "diagram_ref_shot_id": shot_id,
            "key_facts": key_facts,
            "transition_to_next": _humanize_metric_text(re.sub(r"\s+", " ", str(p.get("transition_to_next") or "")).strip())[:160],
            "t_s": _parse_t_s(p.get("t_s"), dur_s),
        })

    if not clean_plates:
        fallback_chs = chapters_list[:5] or [{"titlu": title, "start_s": 0.0}]
        for idx, ch in enumerate(fallback_chs, 1):
            clean_plates.append({
                "plate_id": f"p{idx}",
                "section_tag": f"PART {idx:02d}",
                "headline": _humanize_metric_text(str(ch.get("titlu") or ch.get("title") or f"Section {idx}"))[:90],
                "beat_summary": core_thesis or subtitle,
                "diagram_brief": "Structured visual flow illustrating the core concept and causal relationships.",
                "diagram_ref_shot_id": "",
                "key_facts": [],
                "transition_to_next": "",
                "t_s": _parse_t_s(ch.get("start_s"), dur_s),
            })

    if clean_plates:
        clean_plates[-1]["transition_to_next"] = ""

    verdict = _humanize_metric_text(re.sub(r"\s+", " ", str(plan.get("verdict") or core_thesis or subtitle)).strip())[:240]

    clean_takeaways: list[dict[str, Any]] = []
    for tk in (plan.get("takeaways") or [])[:3]:
        if not isinstance(tk, dict):
            continue
        lbl = _humanize_metric_text(re.sub(r"\s+", " ", str(tk.get("label") or "")).strip())[:48]
        txt = _humanize_metric_text(re.sub(r"\s+", " ", str(tk.get("text") or "")).strip())[:140]
        if lbl or txt:
            clean_takeaways.append({
                "label": lbl or "Takeaway",
                "text": txt or lbl,
                "t_s": _parse_t_s(tk.get("t_s"), dur_s),
            })

    return {
        "title": title,
        "subtitle": subtitle,
        "core_thesis": core_thesis,
        "content_shape": content_shape,
        "kpis": clean_kpis,
        "plates": clean_plates,
        "verdict": verdict,
        "takeaways": clean_takeaways,
    }


# ==============================================================================
# Step 3 — Sanitizer & Parallel Creative Plate Authoring (`claude-sonnet-5-5`)
# ==============================================================================

_RE_SCRIPT_BLOCK = re.compile(r"<script\b[^>]*>[\s\S]*?</script\s*>", re.IGNORECASE)
_RE_SCRIPT_SELF = re.compile(r"<script\b[^>]*/?>", re.IGNORECASE)
_RE_DANGEROUS_BLOCKS = re.compile(
    r"<(iframe|object|embed|form|style|head)\b[^>]*>[\s\S]*?</\1\s*>",
    re.IGNORECASE,
)
_RE_DANGEROUS_VOID = re.compile(
    r"</?(?:iframe|object|embed|link|meta|base|form)\b[^>]*>",
    re.IGNORECASE,
)
_RE_EVENT_ATTR = re.compile(
    r"""\s+on[a-zA-Z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)
_RE_JS_URI = re.compile(r"""javascript\s*:""", re.IGNORECASE)
_RE_EXTERNAL_ATTR_URL = re.compile(
    r"""\b(src|href|xlink:href|action|poster)\s*=\s*(["'])\s*https?://[^"']*\2""",
    re.IGNORECASE,
)
_RE_CSS_IMPORT = re.compile(r"@import\b[^;]*;?", re.IGNORECASE)
_RE_CSS_EXT_URL = re.compile(r"""url\(\s*(['"]?)\s*https?://[^)]*\1\s*\)""", re.IGNORECASE)
_RE_IMG_TAG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_RE_SVG_IMAGE_TAG = re.compile(r"<image\b[^>]*(?:/>|>[\s\S]*?</image\s*>)", re.IGNORECASE)
_RE_OUTER_SECTION = re.compile(r"^\s*<section\b([^>]*)>([\s\S]*)</section\s*>\s*$", re.IGNORECASE)


def sanitize_plate_html_css(
    plate_html: str,
    plate_css: str,
    plate_id: str,
    t_s: float,
    *,
    use_framed_photos: bool = False,
    framed_photo_data_uri: str | None = None,
) -> tuple[str, str]:
    """Sanitize LLM-authored plate HTML+CSS: strip scripts, external URLs, and raw <img> unless allowed."""
    clean_html = str(plate_html or "").strip()
    clean_css = str(plate_css or "").strip()

    # Extract any accidental inline <style> block into plate_css before stripping dangerous blocks
    inline_styles: list[str] = []

    def _pull_style(m: re.Match[str]) -> str:
        inline_styles.append(m.group(1))
        return ""

    clean_html = re.sub(r"<style\b[^>]*>([\s\S]*?)</style\s*>", _pull_style, clean_html, flags=re.IGNORECASE)
    if inline_styles:
        clean_css = ("\n".join(inline_styles) + "\n" + clean_css).strip()

    # Strip scripts, dangerous tags, inline event handlers, javascript: URIs
    clean_html = _RE_SCRIPT_BLOCK.sub("", clean_html)
    clean_html = _RE_SCRIPT_SELF.sub("", clean_html)
    clean_html = _RE_DANGEROUS_BLOCKS.sub("", clean_html)
    clean_html = _RE_DANGEROUS_VOID.sub("", clean_html)
    clean_html = _RE_EVENT_ATTR.sub("", clean_html)
    clean_html = _RE_JS_URI.sub("", clean_html)

    # Substitute framed photo placeholder if enabled
    if use_framed_photos and framed_photo_data_uri:
        clean_html = clean_html.replace("{{FRAMED_PHOTO_SRC}}", framed_photo_data_uri)

    # Strip external http(s):// URLs in attributes (preserves xmlns="http://www.w3.org/2000/svg")
    clean_html = _RE_EXTERNAL_ATTR_URL.sub(r'\1=""', clean_html)

    # Enforce strict pure-redrawn policy when use_framed_photos=False
    if not use_framed_photos:
        clean_html = _RE_IMG_TAG.sub("", clean_html)
        clean_html = _RE_SVG_IMAGE_TAG.sub("", clean_html)
    else:
        # Even when framed photos are enabled, disallow non-data-URI <img src="...">
        def _guard_img(m: re.Match[str]) -> str:
            tag = m.group(0)
            src_m = re.search(r"""\bsrc\s*=\s*(["'])([^"']*)\1""", tag, re.IGNORECASE)
            if not src_m:
                return ""
            src_val = src_m.group(2).strip()
            if src_val.startswith("data:image/"):
                return tag
            if framed_photo_data_uri:
                return re.sub(
                    r"""\bsrc\s*=\s*(["'])[^"']*\1""",
                    f'src="{framed_photo_data_uri}"',
                    tag,
                    count=1,
                    flags=re.IGNORECASE,
                )
            return ""

        clean_html = _RE_IMG_TAG.sub(_guard_img, clean_html)

    # Sanitize CSS: strip @import, external url(http...), </style> breakout, expression()
    clean_css = _RE_CSS_IMPORT.sub("", clean_css)
    clean_css = _RE_CSS_EXT_URL.sub("none", clean_css)
    clean_css = re.sub(r"</style\s*>", "", clean_css, flags=re.IGNORECASE)
    clean_css = re.sub(r"expression\s*\(", "", clean_css, flags=re.IGNORECASE)
    clean_css = _RE_JS_URI.sub("", clean_css)

    # Ensure root element is `<section class="vb-plate" data-plate-id="{plate_id}" data-t="{t_s:.1f}">`
    pid_esc = html.escape(plate_id, quote=True)
    t_str = f"{float(t_s):.1f}"
    m_sec = _RE_OUTER_SECTION.match(clean_html)
    if m_sec:
        attrs = m_sec.group(1) or ""
        inner = m_sec.group(2)
        # Preserve extra classes while guaranteeing vb-plate
        cls_m = re.search(r"""\bclass\s*=\s*(["'])([^"']*)\1""", attrs, re.IGNORECASE)
        extra_classes = ""
        if cls_m:
            cls_tokens = [c for c in cls_m.group(2).split() if c and c != "vb-plate"]
            extra_classes = (" " + " ".join(cls_tokens)) if cls_tokens else ""
            attrs = re.sub(r"""\bclass\s*=\s*(["'])[^"']*\1""", "", attrs, flags=re.IGNORECASE)
        attrs = re.sub(r"""\bdata-plate-id\s*=\s*(["'])[^"']*\1""", "", attrs, flags=re.IGNORECASE)
        attrs = re.sub(r"""\bdata-t\s*=\s*(["'])[^"']*\1""", "", attrs, flags=re.IGNORECASE)
        attrs = attrs.strip()
        attr_tail = (" " + attrs) if attrs else ""
        wrapped_html = (
            f'<section class="vb-plate{extra_classes}" data-plate-id="{pid_esc}" data-t="{t_str}"{attr_tail}>'
            f"{inner}</section>"
        )
    else:
        wrapped_html = (
            f'<section class="vb-plate" data-plate-id="{pid_esc}" data-t="{t_str}">'
            f"{clean_html}</section>"
        )

    wrapped_html = _humanize_html_text_nodes(wrapped_html)

    # Guarantee p_footer never clips vertically (`BOUNDS_CLIP (331 > 310)` fix)
    if plate_id == "p_footer":
        clean_css = (
            clean_css
            + '\n[data-plate-id="p_footer"] {\n'
            + '  height: auto !important;\n'
            + '  min-height: 0 !important;\n'
            + '  max-height: none !important;\n'
            + '  overflow: visible !important;\n'
            + '  padding-bottom: 40px !important;\n'
            + '}'
        ).strip()

    return wrapped_html, clean_css


def _encode_image_data_uri(img_path: Path | None) -> str | None:
    if img_path is None or not img_path.is_file():
        return None
    try:
        raw = img_path.read_bytes()
        if not raw or len(raw) > 2_000_000:
            return None
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    except OSError:
        return None


def _build_plate_system_prompt() -> str:
    return (
        "You are an elite Visual Journalist & Creative Art Director crafting bespoke HTML+CSS+Inline SVG "
        "editorial infographic plates (NYT Graphics / Veritasium / Kurzgesagt / Vox studio quality). "
        "You match the video's true visual identity — colors, organic/curved shapes, cast shadows, textures, "
        "typography, and arrow grammar — with ZERO generic white SaaS cards or corporate blue Bootstrap circles. "
        "Return ONLY valid JSON with `plate_html` and `plate_css`."
    )


def _common_style_context_block(
    *,
    plate_id: str,
    t_s: float,
    kit: dict[str, Any],
    active_families: list[str],
    all_bundled_families: list[str],
    anchor_html: str,
    use_framed_photos: bool,
    has_diagram_ref: bool,
) -> str:
    photo_rule = (
        "- FRAMED PHOTO MODE IS ON: If a Bucket-B diagram frame is attached as Image 2, you MAY optionally place ONE art-directed framed photo using `<img src=\"{{FRAMED_PHOTO_SRC}}\" alt=\"...\" />` styled with the video's frame border/shadow — OR redraw it natively in inline SVG."
        if use_framed_photos
        else "- PURE REDRAWN ART MODE (DEFAULT): NEVER emit `<img>` or raster `<image>` tags! If a Bucket-B diagram frame is attached as Image 2, REDRAW that exact diagram natively as crisp, rich inline `<svg>` in the video's style (matching its colors, organic curves, labels, arrows, and typography)!"
    )
    ref_note = (
        "- Image 1 is the video's `style_ref_sheet.jpg` (your visual style north star). Image 2 is the real Bucket-B video diagram frame to redraw natively in inline SVG!"
        if has_diagram_ref
        else "- Image 1 (if attached) is the video's `style_ref_sheet.jpg` (your visual style north star)."
    )
    anchor_snippet = anchor_html[:7500] if anchor_html else "(No preview anchor; follow style_tokens_css and style_ref_sheet closely.)"

    return f"""STYLE IDENTITY: {kit.get('style_name') or 'Video Style'} ({kit.get('tier') or 'TIER_1_RICH_VIDEO'})
AESTHETIC NOTES: {str(kit.get('aesthetic_notes') or '')[:400]}
APPROVED PALETTE HEXES: {json.dumps(kit.get('palette_hexes') or [])}
PRIMARY APPROVED FONT FAMILIES (use these!): {json.dumps(active_families)}
ALL BUNDLED LOCAL SIL-OFL FONTS (NEVER use external/Google fonts!): {json.dumps(all_bundled_families)}

<style_tokens_css>
{str(kit.get('style_tokens_css') or '')[:4500]}
</style_tokens_css>

<approved_preview_infographic_anchor_html>
{anchor_snippet}
</approved_preview_infographic_anchor_html>

NON-NEGOTIABLE ANTI-SLOP & PHYSICS CRAFT RULES:
{ref_note}
{photo_rule}
- 100% FREE CREATIVE HTML + CSS + INLINE SVG: Match the video's TRUE background fields, organic/curved shapes, cast shadows, subtle SVG grain/textures, callout arrows, and typography hierarchy.
- ZERO generic white `#ffffff` SaaS cards, ZERO hairline gray boxes, ZERO corporate blue Bootstrap circles, ZERO fake 2x2 or 4x1 KPI metric-tile grids on T0/narrative/science hero panels (unless every single stat is a ledger-verified domain constant), ZERO 3-column SaaS icon-circle feature cards. Let graphics and headlines sit boldly on rich colored fields matching the video.
- NO MONOSPACE TIMESTAMPS OR TEMPLATE LEAKS IN COPY: NEVER print monospace timestamps or timecodes (`ARGUMENT · 34:27`, `▶ 04:31 · board C01F3`, `00:06`, `32:14`) inside visual eyebrows, badges, pills, or inline copy — use clean editorial chapter labels (`I · THE QUESTION`, `THE CLIMB`) while keeping interactive timestamps strictly in `data-t` attributes for Studio click-to-seek! NEVER emit internal/template labels (`HERO`, `HERO ·`, `KEY STAT`, `short bar`, `click to seek`, `(click to seek)`, `outcomes not legible`, `TODO`, `TBD`).
- ANTI-HALLUCINATION, CONCLUSION HONESTY & NO FABRICATED PLOTS: NEVER invent numeric axes or fake data curves (e.g., an invented `-200..200` error curve): any numeric curve/axis MUST use verified numbers from the Data Ledger / `visual_fact_exact_transcription`; otherwise draw a clean conceptual diagram without invented numeric axes! NEVER claim a stronger conclusion than the speaker (if data analysis is still ongoing, headline/verdict MUST say analysis is underway, NOT "Einstein Holds"). NEVER invent stats from casual speech (`a minute` != `2 minutes`; never invent `31 years` or fake chord/fretboard labels like `Town A/B/C`).
- HUMAN-READABLE NUMBERS ONLY: NEVER output raw scientific float strings like `5.18e+14`, `5e+10`, or `9.19e+09` — ALWAYS write editorial forms (`518 trillion`, `50 billion`, `9.19 billion`, `2.89 × 10⁻¹³`).
- CANVAS WIDTH IS STRICTLY `840px` (`width: 840px; max-width: 840px; box-sizing: border-box;`). ZERO horizontal overflow!
- Wrap your root element strictly as:
  `<section class="vb-plate" data-plate-id="{plate_id}" data-t="{t_s:.1f}"> ... </section>`
- Put clickable `data-t="<seconds>"` attributes on KPIs, section headers, key diagram callouts, and takeaway items so clicking seeks the video (without printing raw timestamps in visible text!).
- Scope ALL CSS selectors in `plate_css` strictly under `[data-plate-id="{plate_id}"]` so sibling plates never collide!
- Every inline `<svg>` MUST declare explicit `viewBox="0 0 W H"` and visible width/height (`width="100%"` or explicit px matching viewBox) and contain rich, legible vector artwork — NEVER empty `<svg>`.
- ZERO `<script>` tags, ZERO inline `on*` handlers, ZERO external `http://` or `https://` URLs (except `xmlns="http://www.w3.org/2000/svg"`).
- SVG GEOMETRY HYGIENE & HIGH LEGIBILITY: Every HTML and `<svg> <text>` label must have generous clearance, zero overlapping bounding boxes, zero foreground SVG-over-HTML text collisions, `>= 10px` horizontal padding inside any rounded pill `<rect>`, zero text clipped outside `viewBox`, `aria-hidden="true"` on purely decorative backdrop SVGs, and strong WCAG contrast (`>= 4.5:1` body, `>= 3.0:1` display headings)."""


def _build_hero_plate_prompt(
    plan: dict[str, Any],
    *,
    dur_s: float,
    lang_label: str,
    style_ctx: str,
) -> str:
    kpis = plan.get("kpis") or []
    kpi_block = (
        json.dumps(kpis, ensure_ascii=False, indent=2)
        if kpis
        else "[] (ZERO KPIs — DO NOT render a KPI strip and DO NOT invent any metrics!)"
    )
    plate_titles = [
        {"plate_id": p["plate_id"], "section_tag": p["section_tag"], "headline": p["headline"], "t_s": p["t_s"]}
        for p in (plan.get("plates") or [])
    ]
    return f"""Author the **HERO HEADER + KEY FIGURES** plate (`plate_id="p_hero"`) for this 840px vertical mega-infographic in {lang_label}.

{style_ctx}

HERO CONTENT (USE ONLY THESE GROUNDED FACTS):
- Editorial Shape Kicker (do NOT append timestamps!): {plan['content_shape']}
- Title: {plan['title']}
- Subtitle: {plan['subtitle']}
- Core Thesis: {plan['core_thesis']}
- Verified Hero Figures (clickable `data-t` on each figure/callout):
{kpi_block}
- Story Roadmap (optional compact visual rhythm strip referencing these beats):
{json.dumps(plate_titles, ensure_ascii=False)}

DESIGN DIRECTION FOR `p_hero`:
- Create a striking, full-bleed 840px editorial poster header unmistakably inspired by Image 1 (`style_ref_sheet.jpg`) and the approved preview anchor.
- Include a bespoke decorative/thematic inline SVG motif (e.g., curved light beam, subtle geometric emblem, organic contour wave, or editorial rulework matching the video's visual language) that frames the typography WITHOUT overlapping any letters.
- ANTI-SLOP BAN ON `p_hero`: DO NOT render a 2x2 or 4x1 SaaS KPI metric-tile grid, rounded-rect metric boxes, internal labels (`HERO ·`, `KEY STAT`), or monospace timestamps (`ARGUMENT · 34:27`, `13:47`, `00:06`) in visual eyebrows or copy!
- If `kpis` is non-empty, integrate them natively in the video's aesthetic as bold typographic hero numbers, asymmetric cut-paper/chalkboard margin callouts, or ruled editorial stat callouts sitting directly on the poster field (each carrying clickable `data-t="<t_s>"` without pill-badge or timestamp clutter!). Format numbers editorially (e.g. `518 trillion`, NEVER `5.18e+14`). If `kpis` is empty, omit the figures row cleanly and give the core thesis extra typographic prominence.
- Target vertical height: ~280px–440px (height: auto, compact, punchy, zero wasted void)."""


def _build_narrative_plate_prompt(
    plate: dict[str, Any],
    plate_idx: int,
    total_plates: int,
    plan: dict[str, Any],
    *,
    lang_label: str,
    style_ctx: str,
    diagram_ref: dict[str, Any] | None,
    visual_fact: dict[str, Any] | None = None,
) -> str:
    ref_detail = ""
    if diagram_ref:
        ref_detail = (
            f"\nATTACHED BUCKET-B VIDEO DIAGRAM FRAME (Image 2): shot_id={diagram_ref['shot_id']} "
            f"@ {_fmt_mmss(diagram_ref['t_s'])} ({diagram_ref['t_s']:.1f}s)\n"
            f"OCR/Hint: {diagram_ref.get('ocr_text') or diagram_ref.get('summary_hint') or '(inspect Image 2 directly)'}\n"
            "Inspect Image 2 carefully and REDRAW its visual explanation / diagram / scale / geometry natively as crisp inline SVG in the video's style!"
        )
    vf_block = _format_visual_fact_for_prompt(visual_fact)
    vf_section = (
        f"\n<visual_fact_exact_transcription>\n{vf_block}\n"
        "CRITICAL DIAGRAM FIDELITY RULE: Copy ALL equations, matrix cells, node labels, inequalities, and arrow directions above VERBATIM into your redrawn inline SVG (preserving the visual structure seen in Image 2)!\n</visual_fact_exact_transcription>"
        if vf_block
        else ""
    )
    return f"""Author **NARRATIVE / VISUAL PLATE {plate_idx}/{total_plates}** (`plate_id="{plate['plate_id']}"`) for this 840px vertical mega-infographic in {lang_label}.

{style_ctx}

OVERALL POSTER TITLE: {plan['title']} ({plan['content_shape']})
THIS PLATE'S GROUNDED SPEC:
- `plate_id`: {plate['plate_id']}
- `section_tag`: {plate['section_tag']}
- `headline`: {plate['headline']}
- `beat_summary`: {plate['beat_summary']}
- `t_s`: {plate['t_s']:.1f} ({_fmt_mmss(plate['t_s'])})
- `key_facts`: {json.dumps(plate.get('key_facts') or [], ensure_ascii=False)}
- `diagram_brief`: {plate['diagram_brief']}
- `transition_to_next`: {plate.get('transition_to_next') or '(final narrative plate before verdict)'}
{ref_detail}{vf_section}

DESIGN DIRECTION FOR `{plate['plate_id']}`:
- Make the **custom inline SVG visual diagram** the dominant centerpiece (at least 55% of the plate's area, e.g., `viewBox="0 0 760 320"` or split visual+annotations at 840px width).
- Vary the compositional rhythm naturally (e.g., full-width diagram canvas, asymmetric editorial split, layered scale comparison, causal arc with curved SVG arrows) while staying 100% faithful to the approved video palette, fonts, shadows, and textures!
- Put clickable `data-t="{plate['t_s']:.1f}"` on the editorial section header (clean chapter label ONLY, e.g., `I · THE QUESTION` — NEVER print monospace timestamps like `04:31` or `ARGUMENT · 34:27` in visible text!) and key diagram callout elements.
- If `transition_to_next` is non-empty, include a sleek visual causal-bridge cue (organic curved connector arrow + short `but/therefore` transition phrase) at the bottom of the plate leading smoothly to the next beat.
- Target vertical height: `height: auto` (~380px–580px). ZERO text walls, ZERO overlapping SVG `<text>` elements, ZERO SVG-over-HTML collisions, ZERO clipped pill labels, ZERO fabricated numeric plots/axes, and ZERO raw `5.18e+14` notation."""


def _build_footer_plate_prompt(
    plan: dict[str, Any],
    *,
    dur_s: float,
    lang_label: str,
    style_ctx: str,
    real_ending_payoff: str = "",
) -> str:
    takeaways = plan.get("takeaways") or []
    payoff_line = (
        f"\n- Verified Ending Payoff (ensure VERDICT reflects this real outcome!): {real_ending_payoff}"
        if real_ending_payoff
        else ""
    )
    return f"""Author the **VERDICT & TAKEAWAYS FOOTER** plate (`plate_id="p_footer"`) for this 840px vertical mega-infographic in {lang_label}.

{style_ctx}

FOOTER CONTENT (USE ONLY THESE GROUNDED FACTS):
- Poster Title: {plan['title']} ({plan['content_shape']})
- Closing Verdict: {plan['verdict']}{payoff_line}
- Takeaways (0–3 items; attach clickable `data-t="<t_s>"` cleanly without pill badges or visible timestamps):
{json.dumps(takeaways, ensure_ascii=False, indent=2)}

DESIGN DIRECTION FOR `p_footer`:
- Create a bold, satisfying editorial closing band (matching the visual weight of the hero banner, e.g., deep signature accent or dark tonal field from the video's palette with crisp high-contrast ink).
- Highlight the `verdict` with authoritative display typography and a bespoke small inline SVG emblem/divider. Keep conclusion 100% honest to the speaker (never overstate unresolved results).
- ANTI-SLOP BAN ON `p_footer`: DO NOT render 3-column SaaS icon-circle feature cards, template labels (`KEY STAT`, `click to seek`), or monospace timestamp pills/copy (`32:14`, `00:06`)! Render takeaways as an integrated editorial closing ledger, ruled annotation rows, or typographic numbered notes in the video's native aesthetic, keeping interactive timestamps strictly in `data-t` attributes.
- ANTI-CLIPPING CSS RULE (MANDATORY): NEVER set a fixed `height` or `max-height` or `overflow: hidden` on `[data-plate-id="p_footer"]`! Explicitly use `height: auto; min-height: 0; overflow: visible; padding-bottom: 40px;` so the footer grows naturally around all text with generous bottom breathing room and ZERO vertical clipping!"""


def _fallback_plate_html_css(
    plate_id: str,
    t_s: float,
    title: str,
    summary: str,
    bullets: list[str],
    section_tag: str = "",
) -> tuple[str, str]:
    """Deterministic styled fallback plate if an individual parallel LLM call fails."""
    pid_esc = html.escape(plate_id, quote=True)
    tag_html = f'<div class="vb-fb-tag" data-t="{t_s:.1f}">{html.escape(section_tag)}</div>' if section_tag else ""
    bullet_html = "".join(f"<li>{html.escape(str(b))}</li>" for b in bullets[:4])
    ul_html = f'<ul class="vb-fb-list">{bullet_html}</ul>' if bullet_html else ""
    raw_html = f"""<section class="vb-plate" data-plate-id="{pid_esc}" data-t="{t_s:.1f}">
  <div class="vb-fb-wrap">
    {tag_html}
    <h2 class="vb-fb-title" data-t="{t_s:.1f}">{html.escape(title)}</h2>
    <p class="vb-fb-summary">{html.escape(summary)}</p>
    {ul_html}
    <svg class="vb-fb-svg" viewBox="0 0 760 64" width="760" height="64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
      <line x1="0" y1="32" x2="720" y2="32" stroke="currentColor" stroke-opacity="0.28" stroke-width="2" />
      <circle cx="16" cy="32" r="8" fill="var(--vb-accent, #b54434)" />
      <polygon points="720,24 748,32 720,40" fill="var(--vb-accent, #b54434)" />
    </svg>
  </div>
</section>"""
    raw_css = f"""[data-plate-id="{pid_esc}"] {{
  width: 840px;
  padding: 28px 40px;
  background: var(--vb-surface, #ece6da);
  color: var(--vb-ink, #1a1f2b);
  border-bottom: 2px solid rgba(0, 0, 0, 0.12);
}}
[data-plate-id="{pid_esc}"] .vb-fb-tag {{
  font-family: var(--vb-font-mono, monospace);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--vb-accent, #b54434);
  margin-bottom: 8px;
}}
[data-plate-id="{pid_esc}"] .vb-fb-title {{
  font-family: var(--vb-font-display, Georgia, serif);
  font-size: 28px;
  line-height: 1.2;
  margin-bottom: 10px;
}}
[data-plate-id="{pid_esc}"] .vb-fb-summary {{
  font-size: 15px;
  line-height: 1.5;
  margin-bottom: 12px;
}}
[data-plate-id="{pid_esc}"] .vb-fb-list {{
  padding-left: 20px;
  font-size: 14px;
  line-height: 1.5;
  margin-bottom: 12px;
}}
[data-plate-id="{pid_esc}"] .vb-fb-svg {{
  display: block;
  width: 100%;
  height: auto;
}}"""
    return raw_html, raw_css


def _author_single_plate(
    *,
    plate_id: str,
    t_s: float,
    prompt: str,
    image_files: list[Path],
    use_framed_photos: bool,
    framed_photo_data_uri: str | None,
    fallback_title: str,
    fallback_summary: str,
    fallback_bullets: list[str],
    fallback_tag: str,
) -> dict[str, Any]:
    """Author and sanitize one creative HTML+CSS+SVG plate via `claude-sonnet-5-5` (`effort="low"`)."""
    try:
        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=INFOGRAPHIC_PLATE_SCHEMA,
            system_prompt=_build_plate_system_prompt(),
            image_files=image_files or None,
            effort="low",
            model=AUTHOR_MODEL,
            timeout_s=PLATE_TIMEOUT_S,
        )
        res = resp.get("result") if isinstance(resp, dict) else None
        if isinstance(res, dict) and str(res.get("plate_html") or "").strip():
            clean_html, clean_css = sanitize_plate_html_css(
                str(res.get("plate_html") or ""),
                str(res.get("plate_css") or ""),
                plate_id=plate_id,
                t_s=t_s,
                use_framed_photos=use_framed_photos,
                framed_photo_data_uri=framed_photo_data_uri,
            )
            return {
                "plate_id": plate_id,
                "t_s": t_s,
                "plate_html": clean_html,
                "plate_css": clean_css,
                "fallback": False,
                "error": None,
            }
    except Exception as exc:
        fb_html, fb_css = _fallback_plate_html_css(
            plate_id, t_s, fallback_title, fallback_summary, fallback_bullets, fallback_tag
        )
        return {
            "plate_id": plate_id,
            "t_s": t_s,
            "plate_html": fb_html,
            "plate_css": fb_css,
            "fallback": True,
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }

    fb_html, fb_css = _fallback_plate_html_css(
        plate_id, t_s, fallback_title, fallback_summary, fallback_bullets, fallback_tag
    )
    return {
        "plate_id": plate_id,
        "t_s": t_s,
        "plate_html": fb_html,
        "plate_css": fb_css,
        "fallback": True,
        "error": "empty plate_html",
    }


# ==============================================================================
# Step 4 — Stitch, Chromium Render, Vision Style-Check & Surgical Repair
# ==============================================================================

_BASE_POSTER_LAYOUT_CSS = f"""
html, body {{
  width: {POSTER_WIDTH_PX}px;
  margin: 0;
  padding: 0;
  overflow-x: hidden;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
*, *::before, *::after {{
  box-sizing: border-box;
}}
.vb-poster-root {{
  width: {POSTER_WIDTH_PX}px;
  max-width: {POSTER_WIDTH_PX}px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}}
.vb-plate {{
  position: relative;
  width: {POSTER_WIDTH_PX}px;
  max-width: {POSTER_WIDTH_PX}px;
  overflow: hidden;
}}
.vb-plate[data-plate-id="p_footer"] {{
  height: auto !important;
  min-height: 0 !important;
  max-height: none !important;
  overflow: visible !important;
  padding-bottom: 40px;
}}
.vb-plate svg {{
  max-width: 100%;
  display: block;
}}
"""


def _stitch_plates_document(
    ordered_plates: list[dict[str, Any]],
    style_tokens_css: str,
    active_families: list[str],
) -> tuple[str, str, str]:
    """Return `(body_html, combined_extra_css, full_standalone_html)` via `dom_physics_kernel`."""
    from studio.dom_physics_kernel import build_standalone_html_doc

    body_html = (
        '<main class="vb-poster-root">\n'
        + "\n".join(str(p.get("plate_html") or "") for p in ordered_plates)
        + "\n</main>"
    )
    plate_css_chunks = [
        f"/* --- {p['plate_id']} --- */\n{p.get('plate_css') or ''}"
        for p in ordered_plates
        if str(p.get("plate_css") or "").strip()
    ]
    extra_css = _BASE_POSTER_LAYOUT_CSS + "\n" + "\n\n".join(plate_css_chunks)
    full_html = build_standalone_html_doc(
        body_html=body_html,
        style_tokens_css=style_tokens_css,
        active_families=active_families,
        width_px=POSTER_WIDTH_PX,
        height_px=None,
        extra_css=extra_css,
    )
    return body_html, extra_css, full_html


def _detect_extra_local_fonts(texts: list[str], base_families: list[str]) -> list[str]:
    """Merge any additional bundled SIL-OFL font families referenced in authored CSS/SVG."""
    available = list_available_families()
    avail_by_low = {f.lower(): f for f in available}
    out = list(base_families)
    seen = {f.lower() for f in out}
    blob = "\n".join(texts)
    for m in re.finditer(r"""font-family\s*(?:=\s*"([^"]+)"|:\s*([^;}"']+))""", blob, re.IGNORECASE):
        raw = m.group(1) or m.group(2) or ""
        for tok in raw.split(","):
            name = tok.strip().strip("'\"").lower()
            if name in avail_by_low and name not in seen:
                out.append(avail_by_low[name])
                seen.add(name)
    return out


def _map_defect_target_to_plate_id(raw_target: Any, plate_ids: list[str]) -> str | None:
    if not raw_target or not plate_ids:
        return None
    tok = str(raw_target).strip()
    if tok in plate_ids:
        return tok
    low = tok.lower()
    for pid in plate_ids:
        if pid.lower() == low:
            return pid
    if any(k in low for k in ("hero", "header", "top", "banner", "kpi", "tile_1", "tile 1", "slot_2")):
        return "p_hero" if "p_hero" in plate_ids else plate_ids[0]
    if any(k in low for k in ("footer", "verdict", "takeaway", "bottom")):
        return "p_footer" if "p_footer" in plate_ids else plate_ids[-1]
    m = re.search(r"(?:plate|p|section|tile)[_\s-]*(\d+)", low)
    if m:
        idx = int(m.group(1))
        cand = f"p{idx}"
        if cand in plate_ids:
            return cand
        narrative = [p for p in plate_ids if p not in ("p_hero", "p_footer")]
        if 1 <= idx <= len(narrative):
            return narrative[idx - 1]
    if "middle" in low or "mid" in low:
        narrative = [p for p in plate_ids if p not in ("p_hero", "p_footer")]
        if narrative:
            return narrative[len(narrative) // 2]
    mb = re.search(r"band[_\s-]*(\d+)", low)
    if mb:
        b_idx = int(mb.group(1))
        if b_idx <= 1:
            return plate_ids[0]
        if b_idx >= len(plate_ids):
            return plate_ids[-1]
        return plate_ids[b_idx - 1]
    return None


def _collect_flagged_plates(
    dom_audit: dict[str, Any],
    vision_check: dict[str, Any],
    plate_ids: list[str],
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
    """Identify up to `MAX_REPAIR_PLATES` specific plates flagged by DOM physics (incl. SVG/leak codes) or Vision gate."""
    dom_issues_by_plate: dict[str, list[str]] = {}
    vision_issues_by_plate: dict[str, list[str]] = {}
    svg_priority_plates: set[str] = set()

    for fid in (dom_audit.get("failing_ids") or []):
        mapped = _map_defect_target_to_plate_id(fid, plate_ids)
        if mapped:
            dom_issues_by_plate.setdefault(mapped, [])

    for v in (dom_audit.get("violations") or []):
        if not isinstance(v, dict):
            continue
        raw_id = v.get("plate_id") or v.get("target_id") or v.get("owner_id") or v.get("id")
        if not raw_id:
            sel_m = re.search(r'data-plate-id=["\']([^"\']+)["\']', str(v.get("selector") or ""))
            if sel_m:
                raw_id = sel_m.group(1)
        mapped = _map_defect_target_to_plate_id(raw_id, plate_ids)
        v_code = str(v.get("code") or v.get("kind") or v.get("type") or "").strip().upper()
        raw_msg = str(v.get("message") or v.get("issue") or v_code or "DOM violation").strip()
        msg = f"[{v_code}] {raw_msg}" if (v_code and not raw_msg.upper().startswith(v_code)) else raw_msg
        if mapped:
            dom_issues_by_plate.setdefault(mapped, []).append(msg[:220])
            if v_code in _SVG_AND_LEAK_VIOLATION_CODES:
                svg_priority_plates.add(mapped)

    vision_needs = bool(vision_check.get("needs_repair"))
    raw_defects = [d for d in (vision_check.get("defects") or []) if isinstance(d, dict)]
    if vision_needs or raw_defects:
        for d in raw_defects:
            mapped = _map_defect_target_to_plate_id(d.get("target_id"), plate_ids)
            issue = str(d.get("issue") or "").strip()
            fix = str(d.get("fix") or "").strip()
            line = f"{issue}{(' -> FIX: ' + fix) if fix else ''}".strip()
            if mapped and line:
                vision_issues_by_plate.setdefault(mapped, []).append(line[:260])

    # Prioritize plates with SVG/template-leak & DOM violations first, then Vision defect plates
    dom_ranked = sorted(
        dom_issues_by_plate.keys(),
        key=lambda pid: (
            0 if pid in svg_priority_plates else 1,
            -len(dom_issues_by_plate.get(pid) or []),
            plate_ids.index(pid),
        ),
    )
    vis_ranked = sorted(
        [pid for pid in vision_issues_by_plate.keys() if pid not in dom_issues_by_plate],
        key=lambda pid: (-len(vision_issues_by_plate.get(pid) or []), plate_ids.index(pid)),
    )

    flagged = (dom_ranked + vis_ranked)[:MAX_REPAIR_PLATES]
    return flagged, dom_issues_by_plate, vision_issues_by_plate


def _render_quality_rank(dom_audit: dict[str, Any], vision_check: dict[str, Any]) -> tuple[int, float, float, int]:
    """Comparable tuple where higher is strictly better (DOM pass > DOM score > Vision style score > fewer violations)."""
    dom_passed = 1 if dom_audit.get("passed") else 0
    dom_score = round(_safe_float(dom_audit.get("score"), 0.0), 2)
    raw_style = vision_check.get("style_match_score")
    style_score = round(float(raw_style), 2) if isinstance(raw_style, (int, float)) else 0.0
    vcount = len(dom_audit.get("violations") or [])
    return (dom_passed, dom_score, style_score, -vcount)


def _repair_single_plate(
    *,
    plate: dict[str, Any],
    dom_issues: list[str],
    vision_issues: list[str],
    saas_tells: list[str],
    kit: dict[str, Any],
    active_families: list[str],
    all_bundled_families: list[str],
    image_files: list[Path],
    use_framed_photos: bool,
    framed_photo_data_uri: str | None,
) -> dict[str, Any]:
    """Run 1 surgical repair call (`claude-sonnet-5-5`, `effort="low"`, `timeout_s=60.0`) on a flagged plate."""
    pid = plate["plate_id"]
    t_s = float(plate["t_s"])
    prompt = f"""Surgically repair ONLY infographic plate `{pid}` to fix every DOM physics and visual style defect below.

STYLE IDENTITY: {kit.get('style_name') or 'Video Style'}
APPROVED PALETTE HEXES: {json.dumps(kit.get('palette_hexes') or [])}
APPROVED FONT FAMILIES: {json.dumps(active_families)}
BUNDLED SIL-OFL FONTS: {json.dumps(all_bundled_families)}

<style_tokens_css>
{str(kit.get('style_tokens_css') or '')[:3500]}
</style_tokens_css>

DOM PHYSICS VIOLATIONS TO FIX ON `{pid}`:
{chr(10).join('- ' + x for x in dom_issues) if dom_issues else '- (none)'}

VISION STYLE DEFECTS TO FIX ON `{pid}`:
{chr(10).join('- ' + x for x in vision_issues) if vision_issues else '- (none)'}

OVERALL SAAS TELLS TO ELIMINATE:
{chr(10).join('- ' + str(x) for x in saas_tells[:5]) if saas_tells else '- (none)'}

CURRENT `plate_html`:
{str(plate.get('plate_html') or '')[:14000]}

CURRENT `plate_css`:
{str(plate.get('plate_css') or '')[:6000]}

REPAIR RULES:
- Fix EVERY listed HTML/SVG overlap (`SVG_TEXT_OVERLAP`, `SVG_HTML_COLLISION`), clipped SVG label (`SVG_TEXT_CLIP`, give pill `<rect>` >= 10px padding and keep text inside `viewBox`), horizontal overflow (> 840px), low WCAG contrast, empty SVG, template leak (`TEMPLATE_LEAK`: `HERO ·`, `KEY STAT`, `short bar`, `click to seek`, `outcomes not legible`), monospace timestamps in eyebrows/copy (`04:31`, `00:06`), fabricated numeric curves/axes, or SaaS-card/style drift defect.
- Preserve all grounded facts, numbers, and clickable `data-t` attributes.
- Keep root strictly `<section class="vb-plate" data-plate-id="{pid}" data-t="{t_s:.1f}">...</section>` and scope all CSS under `[data-plate-id="{pid}"]`.
- {'You may keep `<img src="{{FRAMED_PHOTO_SRC}}">`.' if use_framed_photos else 'ZERO `<img>` tags — pure HTML+CSS+Inline SVG only!'}
- ZERO `<script>` tags, ZERO external `http(s)://` URLs."""

    try:
        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=INFOGRAPHIC_PLATE_SCHEMA,
            system_prompt=_build_plate_system_prompt(),
            image_files=image_files or None,
            effort="low",
            model=REPAIR_MODEL,
            timeout_s=REPAIR_TIMEOUT_S,
        )
        res = resp.get("result") if isinstance(resp, dict) else None
        if isinstance(res, dict) and str(res.get("plate_html") or "").strip():
            clean_html, clean_css = sanitize_plate_html_css(
                str(res.get("plate_html") or ""),
                str(res.get("plate_css") or ""),
                plate_id=pid,
                t_s=t_s,
                use_framed_photos=use_framed_photos,
                framed_photo_data_uri=framed_photo_data_uri,
            )
            return {
                **plate,
                "plate_html": clean_html,
                "plate_css": clean_css,
                "repaired": True,
            }
    except Exception:
        pass
    return dict(plate)


def _snapshot_files(paths: list[Path]) -> dict[Path, bytes]:
    snap: dict[Path, bytes] = {}
    for p in paths:
        if p and p.is_file():
            try:
                snap[p] = p.read_bytes()
            except OSError:
                pass
    return snap


def _restore_files(snap: dict[Path, bytes]) -> None:
    for p, data in snap.items():
        try:
            p.write_bytes(data)
        except OSError:
            pass


def _slice_infographic_bands_for_vision(src_png: Path, out_dir: Path, max_bands: int = 4) -> list[Path]:
    """Slice rendered `infographic.png` into up to 4 crisp JPEG bands for Vision Pixel Critic."""
    from PIL import Image

    if not src_png or not Path(src_png).is_file() or Path(src_png).stat().st_size <= 0:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_png) as raw_im:
        raw_im.load()
        target_w = 1120 if raw_im.width >= 1120 else raw_im.width
        if raw_im.width != target_w:
            new_h = max(1, int(round(raw_im.height * (target_w / raw_im.width))))
            im = raw_im.resize((target_w, new_h), Image.Resampling.LANCZOS)
        else:
            im = raw_im.copy()
        if im.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")

    w, h = im.size
    if h <= 1050:
        n_bands = 1
    elif h <= 1900:
        n_bands = min(2, max_bands)
    elif h <= 2800:
        n_bands = min(3, max_bands)
    else:
        n_bands = min(4, max_bands)

    band_paths: list[Path] = []
    if n_bands == 1:
        out_p = out_dir / "vision_band_1.jpg"
        im.save(out_p, format="JPEG", quality=84, optimize=True)
        return [out_p]

    step = h / n_bands
    overlap = max(96, int(round(step * 0.12)))
    for i in range(n_bands):
        y0 = max(0, int(round(i * step)) - (overlap // 2 if i > 0 else 0))
        y1 = min(h, int(round((i + 1) * step)) + (overlap // 2 if i < n_bands - 1 else 0))
        if y1 <= y0:
            continue
        crop = im.crop((0, y0, w, y1))
        out_p = out_dir / f"vision_band_{i + 1}.jpg"
        crop.save(out_p, format="JPEG", quality=84, optimize=True)
        band_paths.append(out_p)
    return band_paths


def _invoke_vision_pixel_critic(
    image_paths: list[Path],
    *,
    kind: str,
    max_targets: int = 2,
    target_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fail-open bridge to WP1 `dom_physics_kernel.run_vision_pixel_critic`."""
    if not image_paths:
        return {"ok": False, "failing_targets": []}
    try:
        from studio import dom_physics_kernel

        critic_fn = getattr(dom_physics_kernel, "run_vision_pixel_critic", None)
        if not callable(critic_fn):
            return {"ok": False, "failing_targets": []}

        sig = inspect.signature(critic_fn)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if "kind" in params or has_varkw:
            kwargs["kind"] = kind
        if "max_targets" in params or has_varkw:
            kwargs["max_targets"] = max_targets
        if target_ids is not None and ("target_ids" in params or has_varkw):
            kwargs["target_ids"] = target_ids
        if target_ids and ("context_hint" in params or has_varkw):
            kwargs["context_hint"] = f"Valid plate IDs from top to bottom: {', '.join(target_ids)}"

        pos_params = [
            p for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if pos_params:
            res = critic_fn(image_paths, **kwargs)
        else:
            for key_cand in ("image_paths", "images", "paths", "band_paths"):
                if key_cand in params:
                    kwargs[key_cand] = image_paths
                    break
            res = critic_fn(**kwargs)

        if isinstance(res, dict):
            return res
    except Exception:
        pass
    return {"ok": False, "failing_targets": []}


# ==============================================================================
# Step 5 — Clickable Items & Self-Contained Interactive Zoomable `infographic.html`
# ==============================================================================

def _collect_clickable_items(plan: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for k in (plan.get("kpis") or []):
        if not isinstance(k, dict):
            continue
        t_s = _parse_t_s(k.get("t_s"))
        items.append({
            "kind": "kpi",
            "label": str(k.get("label") or ""),
            "value": str(k.get("value") or ""),
            "t_s": t_s,
            "ts": _fmt_mmss(t_s),
            "fact_id": str(k.get("fact_id") or ""),
        })
    for p in (plan.get("plates") or []):
        if not isinstance(p, dict):
            continue
        t_s = _parse_t_s(p.get("t_s"))
        items.append({
            "kind": "plate",
            "plate_id": str(p.get("plate_id") or ""),
            "label": str(p.get("headline") or p.get("section_tag") or "Section"),
            "t_s": t_s,
            "ts": _fmt_mmss(t_s),
        })
    for tk in (plan.get("takeaways") or []):
        if not isinstance(tk, dict):
            continue
        t_s = _parse_t_s(tk.get("t_s"))
        items.append({
            "kind": "takeaway",
            "label": str(tk.get("label") or tk.get("text") or "Takeaway"),
            "t_s": t_s,
            "ts": _fmt_mmss(t_s),
        })
    return items


def build_interactive_infographic_html(
    *,
    title: str,
    subtitle: str,
    slug: str,
    body_html: str,
    style_tokens_css: str,
    extra_css: str,
    active_families: list[str],
    out_html: Path,
    width_px: int,
    height_px: int,
    clickable_items: list[dict[str, Any]],
    content_shape: str,
    style_name: str,
    kit_hash: str,
    style_match_score: float | None,
) -> Path:
    """Write self-contained interactive zoomable `infographic.html` with VIDEO JUMPS + style_match badge."""
    fonts_css = build_active_fonts_css(active_families)
    base_w = POSTER_WIDTH_PX
    base_h = max(400, int(round(height_px / 2.0)) if width_px >= base_w * 1.5 else int(height_px or 1400))

    title_esc = html.escape(str(title or "Infographic"))
    sub_esc = html.escape(str(subtitle or ""))
    slug_esc = html.escape(str(slug or "video"))
    dl_bust = int(time.time() * 1000)

    if isinstance(style_match_score, (int, float)):
        score_badge = (
            f'<span class="style-match-badge" id="styleMatchBadge" data-style-match="{style_match_score:.1f}">'
            f"&#10022; Style Match {style_match_score:.1f}/10</span>"
        )
    else:
        score_badge = (
            f'<span class="style-match-badge" id="styleMatchBadge">'
            f"&#10022; {html.escape(style_name or 'Video Style')}</span>"
        )

    meta_parts = [
        p
        for p in (
            html.escape(content_shape),
            html.escape(style_name),
            f"kit:{html.escape(kit_hash[:10])}" if kit_hash else "",
        )
        if p
    ]
    meta_str = " &middot; ".join(meta_parts)

    jump_pills: list[str] = []
    for it in (clickable_items or [])[:16]:
        if not isinstance(it, dict):
            continue
        t_val = it.get("t_s")
        if isinstance(t_val, bool) or not isinstance(t_val, (int, float)) or not math.isfinite(float(t_val)):
            continue
        lbl = html.escape(str(it.get("value") or it.get("label") or "")[:44])
        ts = html.escape(str(it.get("ts") or _fmt_mmss(float(t_val))))
        jump_pills.append(
            f'<button type="button" class="jump-pill" data-t="{float(t_val):.1f}">'
            f'<span class="jp-ts">&#9654; {ts}</span> {lbl}</button>'
        )

    jump_rail_html = (
        '<nav class="jump-rail" id="jumpRail" aria-label="Video jumps">'
        '<span class="jump-rail-label">VIDEO JUMPS</span>'
        + "".join(jump_pills)
        + "</nav>"
        if jump_pills
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en" data-slug="{slug_esc}" data-engine="html_v6">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — Infographic</title>
<style id="vb-local-fonts">
{fonts_css}
</style>
<style id="vb-viewer-chrome">
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  min-height: 100%;
  background: #0c0e15;
  color: #f4f5fa;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif;
}}
.viewer-toolbar {{
  position: sticky;
  top: 0;
  z-index: 80;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 18px;
  background: rgba(12, 14, 21, 0.90);
  border-bottom: 1px solid rgba(255, 255, 255, 0.11);
  backdrop-filter: blur(12px);
}}
.tb-meta {{
  display: flex;
  flex-direction: column;
  min-width: 0;
  gap: 2px;
}}
.tb-title-row {{
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}}
.tb-title {{
  font-size: 14px;
  font-weight: 650;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.style-match-badge {{
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: rgba(34, 197, 94, 0.16);
  color: #86efac;
  border: 1px solid rgba(74, 222, 128, 0.38);
}}
.tb-sub {{
  font-size: 11px;
  color: rgba(244, 245, 250, 0.64);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.tb-controls {{
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}}
.tb-controls button, .tb-controls a {{
  background: rgba(255, 255, 255, 0.09);
  color: #f4f5fa;
  border: 1px solid rgba(255, 255, 255, 0.15);
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  text-decoration: none;
  transition: background 0.15s ease;
}}
.tb-controls button:hover, .tb-controls a:hover {{
  background: rgba(255, 255, 255, 0.18);
}}
.tb-controls .primary-btn {{
  background: #7c5cff;
  border-color: rgba(255, 255, 255, 0.24);
}}
.tb-controls .primary-btn:hover {{
  background: #6a49f0;
}}
.zoom-readout {{
  min-width: 46px;
  text-align: center;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: rgba(244, 245, 250, 0.88);
}}
.jump-rail {{
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  padding: 8px 18px;
  background: rgba(18, 21, 32, 0.94);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}}
.jump-rail-label {{
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
  color: rgba(244, 245, 250, 0.56);
  margin-right: 4px;
}}
.jump-pill {{
  background: rgba(255, 255, 255, 0.07);
  color: #f4f5fa;
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 11px;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease;
}}
.jump-pill:hover, .jump-pill.active {{
  background: rgba(124, 92, 255, 0.28);
  border-color: rgba(124, 92, 255, 0.72);
}}
.jp-ts {{
  font-family: ui-monospace, SFMono-Regular, 'JetBrains Mono', monospace;
  font-weight: 600;
  opacity: 0.92;
  margin-right: 4px;
}}
.viewer-viewport {{
  width: 100%;
  min-height: calc(100vh - 90px);
  overflow: auto;
  display: flex;
  justify-content: center;
  align-items: flex-start;
  padding: 28px 20px 68px;
  cursor: grab;
}}
.viewer-viewport.dragging {{
  cursor: grabbing;
  user-select: none;
}}
.poster-shell {{
  position: relative;
  width: {base_w}px;
  flex-shrink: 0;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.62), 0 0 0 1px rgba(255, 255, 255, 0.08);
}}
.poster-inner {{
  position: relative;
  width: {base_w}px;
  transform-origin: top left;
}}
.poster-inner [data-t] {{
  cursor: pointer;
}}
@media print {{
  .viewer-toolbar, .jump-rail {{ display: none !important; }}
  .viewer-viewport {{ padding: 0; background: transparent; }}
  .poster-shell {{ box-shadow: none; border-radius: 0; }}
}}
</style>
<style id="vb-style-tokens">
{style_tokens_css}
</style>
<style id="vb-plate-styles">
{extra_css}
/* Re-assert viewer body canvas so poster tokens do not override the dark outer stage */
html, body {{
  width: auto !important;
  background: #0c0e15 !important;
  color: #f4f5fa;
}}
</style>
</head>
<body>
<header class="viewer-toolbar">
  <div class="tb-meta">
    <div class="tb-title-row">
      <div class="tb-title">{title_esc}</div>
      {score_badge}
    </div>
    <div class="tb-sub">{sub_esc} &middot; {width_px}&times;{height_px}px Retina{(' &middot; ' + meta_str) if meta_str else ''}</div>
  </div>
  <div class="tb-controls">
    <button type="button" id="zoomOutBtn" title="Zoom Out (-)">&minus;</button>
    <span class="zoom-readout" id="zoomReadout">100%</span>
    <button type="button" id="zoomInBtn" title="Zoom In (+)">+</button>
    <button type="button" id="fitBtn" title="Fit Width (0)">Fit</button>
    <button type="button" id="actualBtn" title="100% (1)">1:1</button>
    <a href="infographic.png?v={dl_bust}" download="{slug_esc}_infographic.png">PNG</a>
    <a href="infographic.pdf?v={dl_bust}" download="{slug_esc}_infographic.pdf" class="primary-btn">PDF</a>
  </div>
</header>
{jump_rail_html}
<main class="viewer-viewport" id="viewport">
  <div class="poster-shell" id="posterShell">
    <div class="poster-inner" id="posterInner">
      {body_html}
    </div>
  </div>
</main>
<script>
(function() {{
  const BASE_W = {base_w};
  const FALLBACK_H = {base_h};
  const viewport = document.getElementById('viewport');
  const shell = document.getElementById('posterShell');
  const inner = document.getElementById('posterInner');
  const readout = document.getElementById('zoomReadout');
  let zoom = 1.0;

  function emitSeek(t) {{
    if (!Number.isFinite(t)) return;
    try {{
      window.parent?.postMessage({{ type: 'seekVideo', t_s: t }}, '*');
    }} catch (e) {{}}
  }}

  function measureBaseH() {{
    const h = inner ? inner.scrollHeight : FALLBACK_H;
    return Math.max(240, h || FALLBACK_H);
  }}

  function applyZoom(z) {{
    zoom = Math.max(0.35, Math.min(3.5, z));
    const bh = measureBaseH();
    inner.style.transform = 'scale(' + zoom + ')';
    shell.style.width = Math.round(BASE_W * zoom) + 'px';
    shell.style.height = Math.round(bh * zoom) + 'px';
    if (readout) readout.textContent = Math.round(zoom * 100) + '%';
  }}

  function fitWidth() {{
    const avail = Math.max(320, (window.innerWidth || 1200) - 56);
    applyZoom(Math.min(1.25, avail / BASE_W));
  }}

  document.querySelectorAll('.jump-pill').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const t = parseFloat(btn.getAttribute('data-t'));
      if (Number.isFinite(t)) {{
        document.querySelectorAll('.jump-pill.active').forEach(x => x.classList.remove('active'));
        btn.classList.add('active');
        emitSeek(t);
      }}
    }});
  }});

  let drag = false, moved = false, sx = 0, sy = 0, sl = 0, st = 0;
  viewport?.addEventListener('mousedown', e => {{
    if (e.button !== 0) return;
    drag = true;
    moved = false;
    sx = e.clientX; sy = e.clientY;
    sl = viewport.scrollLeft; st = viewport.scrollTop;
  }});
  window.addEventListener('mousemove', e => {{
    if (!drag || !viewport) return;
    const dx = e.clientX - sx, dy = e.clientY - sy;
    if (!moved && (Math.abs(dx) > 4 || Math.abs(dy) > 4)) {{
      moved = true;
      viewport.classList.add('dragging');
    }}
    if (moved) {{
      viewport.scrollLeft = sl - dx;
      viewport.scrollTop = st - dy;
    }}
  }});
  window.addEventListener('mouseup', () => {{
    drag = false;
    viewport?.classList.remove('dragging');
  }});

  inner?.addEventListener('click', e => {{
    if (moved) {{ moved = false; return; }}
    const el = e.target?.closest?.('[data-t]');
    if (!el) return;
    const t = parseFloat(el.getAttribute('data-t'));
    if (Number.isFinite(t)) emitSeek(t);
  }});

  document.getElementById('zoomInBtn')?.addEventListener('click', () => applyZoom(zoom * 1.18));
  document.getElementById('zoomOutBtn')?.addEventListener('click', () => applyZoom(zoom / 1.18));
  document.getElementById('fitBtn')?.addEventListener('click', fitWidth);
  document.getElementById('actualBtn')?.addEventListener('click', () => applyZoom(1.0));

  window.addEventListener('keydown', e => {{
    if (e.key === '+' || e.key === '=') {{ e.preventDefault(); applyZoom(zoom * 1.15); }}
    else if (e.key === '-' || e.key === '_') {{ e.preventDefault(); applyZoom(zoom / 1.15); }}
    else if (e.key === '0') {{ e.preventDefault(); fitWidth(); }}
    else if (e.key === '1') {{ e.preventDefault(); applyZoom(1.0); }}
  }});

  viewport?.addEventListener('wheel', e => {{
    if (e.ctrlKey || e.metaKey) {{
      e.preventDefault();
      applyZoom(zoom * (e.deltaY < 0 ? 1.1 : 0.91));
    }}
  }}, {{ passive: false }});

  window.addEventListener('resize', fitWidth);
  if (document.fonts?.ready) {{
    document.fonts.ready.then(() => applyZoom(zoom));
  }}
  fitWidth();
}})();
</script>
</body>
</html>"""

    out_html.write_text(doc, encoding="utf-8")
    return out_html


# ==============================================================================
# Public Entry Point — `compile_infographic_html_v6`
# ==============================================================================

def compile_infographic_html_v6(
    pkg_data: dict[str, Any],
    frame_images_b64: dict[str, str] | None = None,
    runs_root: Path | None = None,
    lang_label: str = "English",
    session_dir: Path | None = None,
    style_spec: dict[str, Any] | None = None,
    ledger: dict[str, Any] | None = None,
    style_spec_sha256: str | None = None,
    selected_chapters: list[Any] | None = None,
    job_id: str | None = None,
    include_framed_photos: bool | None = None,
    slug: str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compile a bespoke HTML+CSS+Inline SVG mega-infographic poster (Master Plan v6.3)."""
    t_start = time.time()
    runs_dir = Path(runs_root) if runs_root is not None else (WORKSPACE_ROOT / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Resolve session_dir & load session.json early so pkg_data can be minimal
    resolved_session_dir: Path | None = Path(session_dir) if session_dir is not None else None
    raw_pkg = dict(pkg_data or {})
    prelim_slug = str(slug or raw_pkg.get("slug") or "").strip()
    if resolved_session_dir is None and prelim_slug:
        cand = runs_dir / prelim_slug / "session"
        if cand.is_dir():
            resolved_session_dir = cand

    session_data_raw = _load_json_safe(resolved_session_dir / "session.json") if resolved_session_dir else None
    session_data = session_data_raw if isinstance(session_data_raw, dict) else None

    norm_pkg, context_hint = _normalize_pkg_and_session(raw_pkg, session_data)
    vid_info = norm_pkg.get("video") if isinstance(norm_pkg.get("video"), dict) else {}
    vid_name = str(vid_info.get("nume") or vid_info.get("name") or "video.mp4")
    dur_s = _safe_float(vid_info.get("durata_s") or vid_info.get("duration_s"), 600.0)

    final_slug = (
        prelim_slug
        or str(norm_pkg.get("slug") or "").strip()
        or (resolved_session_dir.parent.name if resolved_session_dir is not None else "")
        or _slugify(vid_name)
    )
    if resolved_session_dir is None:
        cand = runs_dir / final_slug / "session"
        if cand.is_dir():
            resolved_session_dir = cand
            s_raw = _load_json_safe(resolved_session_dir / "session.json")
            session_data = s_raw if isinstance(s_raw, dict) else None

    info_dir = (Path(output_dir).resolve() / "infographic") if output_dir is not None else (runs_dir / final_slug / "infographic")
    info_dir.mkdir(parents=True, exist_ok=True)

    # Optional fallback staging of caller-provided frames if no session frames exist
    staged_frames_dir = info_dir / "assets" / "frames"
    if frame_images_b64:
        staged_frames_dir.mkdir(parents=True, exist_ok=True)
        for fid, b64 in frame_images_b64.items():
            if not b64:
                continue
            clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(fid)) or "f01"
            try:
                (staged_frames_dir / f"{clean_id}.jpg").write_bytes(
                    base64.b64decode(str(b64).split(",", 1)[-1])
                )
            except Exception:
                continue

    try:
        # ------------------------------------------------------------------
        # Step 1/5 — Load Approved Style Kit, Bucket-B Diagram Refs & Ledger
        # ------------------------------------------------------------------
        set_compile_status(
            True, 1, 5, 10,
            "1/5 Loading Approved Style Kit & Bucket-B Diagram Refs",
            vid_name,
            job_id=job_id,
        )

        # Load frozen style_spec.json (optional metadata) + verified ledger.json
        active_style_spec = style_spec
        if active_style_spec is None and resolved_session_dir is not None:
            sp_loaded = _load_json_safe(resolved_session_dir / "style_spec.json")
            if isinstance(sp_loaded, dict):
                active_style_spec = sp_loaded

        active_ledger = ledger
        if active_ledger is None and resolved_session_dir is not None:
            ld_loaded = _load_json_safe(resolved_session_dir / "ledger.json")
            if isinstance(ld_loaded, dict):
                active_ledger = ld_loaded

        kit = _load_or_auto_approve_style_kit(
            resolved_session_dir,
            include_framed_photos=include_framed_photos,
            style_spec=active_style_spec,
        )

        # Resolve use_framed_photos: explicit param > kit preference > False default
        if include_framed_photos is not None:
            use_framed_photos = bool(include_framed_photos)
        elif kit.get("include_framed_photos") is not None:
            use_framed_photos = bool(kit.get("include_framed_photos"))
        else:
            use_framed_photos = False

        # Chapters & chapter time windows
        all_chapters = [ch for ch in (norm_pkg.get("capitole") or []) if isinstance(ch, dict)]
        chapters_list = _filter_selected_chapters(all_chapters, selected_chapters)
        chapter_windows: list[tuple[float, float]] = []
        if selected_chapters and chapters_list and len(chapters_list) < len(all_chapters):
            for ch in chapters_list:
                lo = _safe_float(ch.get("start_s"), 0.0)
                hi = _safe_float(ch.get("end_s"), dur_s)
                if hi > lo:
                    chapter_windows.append((lo, hi))

        style_ref_sheet_path, diagram_refs = _resolve_diagram_refs_and_style_sheet(
            resolved_session_dir,
            session_data,
            kit,
            chapter_windows=chapter_windows or None,
        )
        diagram_ref_by_id = {str(d["shot_id"]): d for d in diagram_refs}

        ledger_tier, facts_by_id, ledger_block = _index_ledger_facts(
            active_ledger,
            chapter_windows=chapter_windows or None,
        )

        # Load (or fail-open build) visual_facts.json & video_brief.json (Master Plan v6.4)
        visual_facts = _load_or_build_visual_facts(resolved_session_dir)
        vf_by_shot, vf_items = _index_visual_facts(visual_facts)
        video_brief = _load_or_build_video_brief(
            resolved_session_dir,
            ledger=active_ledger,
            visual_facts=visual_facts,
            selected_chapters=selected_chapters,
        )
        _, _, real_ending_payoff = _format_narrative_spine_block(video_brief)

        active_families = _resolve_validated_font_families(kit, active_style_spec)
        all_bundled_families = list_available_families()
        style_tokens_css = str(kit.get("style_tokens_css") or "")
        anchor_html = _extract_anchor_infographic_html(kit)
        style_name = str(kit.get("style_name") or (active_style_spec or {}).get("archetype_id") or "Video Native Style")
        style_tier = str(kit.get("tier") or "TIER_1_RICH_VIDEO")
        kit_hash = str(kit.get("kit_hash") or "")
        archetype_id = str((active_style_spec or {}).get("archetype_id") or style_name)
        spec_hash = str(style_spec_sha256 or (active_style_spec or {}).get("spec_hash") or kit_hash)
        default_shape = _normalize_content_shape((active_style_spec or {}).get("content_shape") or "ARGUMENT")

        # Format chapters, transcript, and skips for planner
        ch_lines: list[str] = []
        if chapters_list:
            for idx, ch in enumerate(chapters_list, 1):
                ct = str(ch.get("titlu") or ch.get("title") or f"Chapter {idx}")
                ch_lines.append(
                    f"{idx}. [{_fmt_mmss(_safe_float(ch.get('start_s'), 0.0))}–"
                    f"{_fmt_mmss(_safe_float(ch.get('end_s'), dur_s))}] {ct}"
                )
                for idea in (ch.get("idei") or [])[:5]:
                    if not isinstance(idea, dict):
                        continue
                    it = str(idea.get("titlu") or "").strip()
                    tx = str(idea.get("text") or "").strip()
                    if it or tx:
                        ch_lines.append(f"   - {it[:110]}{(': ' + tx[:180]) if tx else ''}")
        else:
            ch_lines.append(f"1. [00:00–{_fmt_mmss(dur_s)}] Full Video Overview")
        chapters_block = "\n".join(ch_lines)

        condensed_tr = _condense_transcript(
            norm_pkg.get("transcript") or [],
            chapter_windows=chapter_windows or None,
            max_chars=MAX_TRANSCRIPT_CHARS,
            chapters_list=chapters_list,
            dur_s=dur_s,
            session_data=session_data,
            selected_chapters=selected_chapters,
        )
        skips_hint = ", ".join(
            f"{_fmt_mmss(_safe_float(s.get('start_s'), 0.0))}-{_fmt_mmss(_safe_float(s.get('end_s'), 0.0))} "
            f"({s.get('eticheta') or s.get('label') or 'ad'})"
            for s in (norm_pkg.get("sarite") or [])
            if isinstance(s, dict)
        )

        # ------------------------------------------------------------------
        # Step 2/5 — Grounded Narrative & Plate Plan (`Opus low`, text-only)
        # ------------------------------------------------------------------
        set_compile_status(
            True, 2, 5, 25,
            "2/5 Planning Grounded Narrative & Visual Plates",
            f"Opus 5.5 low · {len(diagram_refs)} diagram refs · {len(facts_by_id)} ledger facts · {len(vf_items)} visual facts",
            job_id=job_id,
        )

        planner_prompt = _build_planner_prompt(
            vid_name=vid_name,
            dur_s=dur_s,
            lang_label=lang_label,
            chapters_block=chapters_block,
            condensed_tr=condensed_tr,
            skips_hint=skips_hint,
            ledger_block=ledger_block,
            ledger_tier=ledger_tier,
            diagram_refs=diagram_refs,
            kit=kit,
            default_shape=default_shape,
            context_hint=context_hint,
            video_brief=video_brief,
            visual_facts=visual_facts,
        )
        plan_resp = query_claude_sdk_json(
            prompt=planner_prompt,
            schema=INFOGRAPHIC_PLAN_SCHEMA,
            system_prompt=(
                "You are a Principal Visual Journalist (NYT Graphics / Information is Beautiful). "
                "Distill videos into crisp, grounded visual plates — zero prose walls, zero invented numbers."
            ),
            image_files=None,
            effort="low",
            model=PLANNER_MODEL,
            timeout_s=PLANNER_TIMEOUT_S,
        )
        raw_plan = plan_resp.get("result") if isinstance(plan_resp, dict) else {}
        plan = _sanitize_narrative_plan(
            raw_plan if isinstance(raw_plan, dict) else {},
            vid_name=vid_name,
            dur_s=dur_s,
            default_shape=default_shape,
            ledger_tier=ledger_tier,
            facts_by_id=facts_by_id,
            diagram_refs=diagram_refs,
            chapters_list=chapters_list,
        )
        (info_dir / "infographic_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        title = plan["title"]
        subtitle = plan["subtitle"]
        core_thesis = plan["core_thesis"]
        content_shape = plan["content_shape"]
        narrative_plates = plan["plates"]

        # ------------------------------------------------------------------
        # Step 3/5 — Parallel Creative Plate Authoring (`Sonnet low`, 4 workers)
        # ------------------------------------------------------------------
        total_author_plates = 2 + len(narrative_plates)
        set_compile_status(
            True, 3, 5, 45,
            f"3/5 Authoring {total_author_plates} Creative HTML+SVG Plates in Parallel",
            f"Sonnet 5.5 low · {style_name}",
            job_id=job_id,
        )

        base_images: list[Path] = [style_ref_sheet_path] if (style_ref_sheet_path and style_ref_sheet_path.is_file()) else []
        plate_jobs: list[dict[str, Any]] = []

        # Hero plate (`p_hero`)
        hero_t_s = _parse_t_s(
            (plan["kpis"][0]["t_s"] if plan["kpis"] else (narrative_plates[0]["t_s"] if narrative_plates else 0.0)),
            dur_s,
        )
        hero_style_ctx = _common_style_context_block(
            plate_id="p_hero",
            t_s=hero_t_s,
            kit=kit,
            active_families=active_families,
            all_bundled_families=all_bundled_families,
            anchor_html=anchor_html,
            use_framed_photos=use_framed_photos,
            has_diagram_ref=False,
        )
        plate_jobs.append({
            "plate_id": "p_hero",
            "t_s": hero_t_s,
            "prompt": _build_hero_plate_prompt(plan, dur_s=dur_s, lang_label=lang_label, style_ctx=hero_style_ctx),
            "image_files": list(base_images),
            "framed_photo_data_uri": None,
            "fallback_title": title,
            "fallback_summary": core_thesis or subtitle,
            "fallback_bullets": [f"{k['value']} — {k['label']}" for k in plan["kpis"]],
            "fallback_tag": content_shape,
        })

        # Narrative/Visual plates (`p1..pN`)
        plate_images_map: dict[str, list[Path]] = {"p_hero": list(base_images)}
        plate_photo_uri_map: dict[str, str | None] = {"p_hero": None}

        for idx, np_item in enumerate(narrative_plates, 1):
            pid = np_item["plate_id"]
            pt_s = float(np_item["t_s"])
            shot_id = str(np_item.get("diagram_ref_shot_id") or "")
            dref = diagram_ref_by_id.get(shot_id) if shot_id else None
            dref_path = Path(dref["path"]) if (dref and dref.get("path") and Path(dref["path"]).is_file()) else None

            vf_match = _find_matching_visual_fact(np_item, vf_by_shot, vf_items)
            if dref_path is None and vf_match:
                cand_vf_path = _resolve_existing_path(
                    vf_match.get("frame_path") or (f"frames/{vf_match.get('shot_id')}.jpg" if vf_match.get("shot_id") else ""),
                    resolved_session_dir,
                    resolved_session_dir.parent if resolved_session_dir else None,
                )
                if cand_vf_path is not None:
                    dref_path = cand_vf_path

            imgs = list(base_images)
            if dref_path is not None:
                imgs.append(dref_path)

            photo_uri = _encode_image_data_uri(dref_path) if (use_framed_photos and dref_path is not None) else None
            plate_images_map[pid] = imgs
            plate_photo_uri_map[pid] = photo_uri

            p_style_ctx = _common_style_context_block(
                plate_id=pid,
                t_s=pt_s,
                kit=kit,
                active_families=active_families,
                all_bundled_families=all_bundled_families,
                anchor_html=anchor_html,
                use_framed_photos=use_framed_photos and (photo_uri is not None),
                has_diagram_ref=(dref_path is not None),
            )
            plate_jobs.append({
                "plate_id": pid,
                "t_s": pt_s,
                "prompt": _build_narrative_plate_prompt(
                    np_item,
                    idx,
                    len(narrative_plates),
                    plan,
                    lang_label=lang_label,
                    style_ctx=p_style_ctx,
                    diagram_ref=dref,
                    visual_fact=vf_match,
                ),
                "image_files": imgs,
                "framed_photo_data_uri": photo_uri,
                "fallback_title": np_item["headline"],
                "fallback_summary": np_item["beat_summary"],
                "fallback_bullets": list(np_item.get("key_facts") or []),
                "fallback_tag": np_item["section_tag"],
            })

        # Footer plate (`p_footer`)
        footer_t_s = _parse_t_s(
            (plan["takeaways"][-1]["t_s"] if plan["takeaways"] else (narrative_plates[-1]["t_s"] if narrative_plates else dur_s)),
            dur_s,
        )
        footer_style_ctx = _common_style_context_block(
            plate_id="p_footer",
            t_s=footer_t_s,
            kit=kit,
            active_families=active_families,
            all_bundled_families=all_bundled_families,
            anchor_html=anchor_html,
            use_framed_photos=False,
            has_diagram_ref=False,
        )
        plate_images_map["p_footer"] = list(base_images)
        plate_photo_uri_map["p_footer"] = None
        plate_jobs.append({
            "plate_id": "p_footer",
            "t_s": footer_t_s,
            "prompt": _build_footer_plate_prompt(
                plan,
                dur_s=dur_s,
                lang_label=lang_label,
                style_ctx=footer_style_ctx,
                real_ending_payoff=real_ending_payoff,
            ),
            "image_files": list(base_images),
            "framed_photo_data_uri": None,
            "fallback_title": "Key Takeaways",
            "fallback_summary": plan["verdict"],
            "fallback_bullets": [f"{tk['label']}: {tk['text']}" for tk in plan["takeaways"]],
            "fallback_tag": "VERDICT",
        })

        authored_by_id: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_WORKERS) as pool:
            futures = []
            for job in plate_jobs:
                ctx = contextvars.copy_context()
                fut = pool.submit(
                    ctx.run,
                    _author_single_plate,
                    plate_id=job["plate_id"],
                    t_s=job["t_s"],
                    prompt=job["prompt"],
                    image_files=job["image_files"],
                    use_framed_photos=use_framed_photos and (job["framed_photo_data_uri"] is not None),
                    framed_photo_data_uri=job["framed_photo_data_uri"],
                    fallback_title=job["fallback_title"],
                    fallback_summary=job["fallback_summary"],
                    fallback_bullets=job["fallback_bullets"],
                    fallback_tag=job["fallback_tag"],
                )
                futures.append((job["plate_id"], fut))
            for pid, fut in futures:
                authored_by_id[pid] = fut.result()

        ordered_plate_ids = [j["plate_id"] for j in plate_jobs]
        ordered_plates = [authored_by_id[pid] for pid in ordered_plate_ids]

        # Auto-detect any extra local font families referenced by authored CSS/HTML
        active_families = _detect_extra_local_fonts(
            [style_tokens_css]
            + [str(p.get("plate_css") or "") for p in ordered_plates]
            + [str(p.get("plate_html") or "") for p in ordered_plates],
            active_families,
        )

        # ------------------------------------------------------------------
        # Step 4/5 — Stitch + Chromium Render + DOM Physics + Vision Gate + 1 Repair
        # ------------------------------------------------------------------
        set_compile_status(
            True, 4, 5, 68,
            "4/5 Rendering 2x Poster, DOM Physics & Vision Style Gate",
            title,
            job_id=job_id,
        )

        from studio.dom_physics_kernel import render_html_poster_artifacts
        from studio.style_fidelity_gate import run_fast_vision_style_check

        body_html, extra_css, full_html = _stitch_plates_document(
            ordered_plates, style_tokens_css, active_families
        )
        render_res = render_html_poster_artifacts(
            full_html,
            info_dir,
            active_families,
            width_px=POSTER_WIDTH_PX,
        )
        if not isinstance(render_res, dict) or not render_res.get("ok"):
            raise RuntimeError(f"Chromium poster render failed: {render_res}")

        png_path = Path(render_res.get("png_path") or (info_dir / "infographic.png"))
        pdf_path = Path(render_res.get("pdf_path") or (info_dir / "infographic.pdf"))
        dom_audit = render_res.get("dom_audit") if isinstance(render_res.get("dom_audit"), dict) else {
            "passed": True, "score": 100.0, "violations": [], "failing_ids": [], "fonts_loaded": []
        }

        try:
            vision_check = run_fast_vision_style_check(
                style_ref_sheet_path,
                [png_path],
                mode="infographic",
                target_ids=ordered_plate_ids,
            )
            if not isinstance(vision_check, dict):
                vision_check = {"ok": False, "style_match_score": None, "needs_repair": False, "defects": []}
        except Exception as exc:
            vision_check = {
                "ok": False,
                "style_match_score": None,
                "needs_repair": False,
                "defects": [],
                "error": str(exc)[:220],
            }

        best_plates = [dict(p) for p in ordered_plates]
        best_body_html = body_html
        best_extra_css = extra_css
        best_render = dict(render_res)
        best_dom_audit = dict(dom_audit)
        best_vision = dict(vision_check)
        best_rank = _render_quality_rank(best_dom_audit, best_vision)
        best_snapshot = _snapshot_files([png_path, pdf_path])

        repaired = False
        repaired_plate_ids: list[str] = []

        flagged_ids, dom_issues_map, vision_issues_map = _collect_flagged_plates(
            best_dom_audit, best_vision, ordered_plate_ids
        )
        if flagged_ids:
            set_compile_status(
                True, 4, 5, 80,
                f"4/5 Surgical Repair on {len(flagged_ids)} Flagged Plate(s)",
                ", ".join(flagged_ids),
                job_id=job_id,
            )
            try:
                plate_by_id = {p["plate_id"]: p for p in best_plates}
                saas_tells = list(best_vision.get("saas_tells") or [])
                repaired_map: dict[str, dict[str, Any]] = {}

                with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_WORKERS, len(flagged_ids))) as pool:
                    rep_futs = []
                    for pid in flagged_ids:
                        ctx = contextvars.copy_context()
                        fut = pool.submit(
                            ctx.run,
                            _repair_single_plate,
                            plate=plate_by_id[pid],
                            dom_issues=dom_issues_map.get(pid) or [],
                            vision_issues=vision_issues_map.get(pid) or [],
                            saas_tells=saas_tells,
                            kit=kit,
                            active_families=active_families,
                            all_bundled_families=all_bundled_families,
                            image_files=plate_images_map.get(pid) or list(base_images),
                            use_framed_photos=use_framed_photos and (plate_photo_uri_map.get(pid) is not None),
                            framed_photo_data_uri=plate_photo_uri_map.get(pid),
                        )
                        rep_futs.append((pid, fut))
                    for pid, fut in rep_futs:
                        repaired_map[pid] = fut.result()

                cand_plates = [repaired_map.get(p["plate_id"], p) for p in best_plates]
                cand_families = _detect_extra_local_fonts(
                    [style_tokens_css]
                    + [str(p.get("plate_css") or "") for p in cand_plates]
                    + [str(p.get("plate_html") or "") for p in cand_plates],
                    active_families,
                )
                cand_body_html, cand_extra_css, cand_full_html = _stitch_plates_document(
                    cand_plates, style_tokens_css, cand_families
                )
                cand_render = render_html_poster_artifacts(
                    cand_full_html,
                    info_dir,
                    cand_families,
                    width_px=POSTER_WIDTH_PX,
                )
                if isinstance(cand_render, dict) and cand_render.get("ok"):
                    cand_dom = cand_render.get("dom_audit") if isinstance(cand_render.get("dom_audit"), dict) else {
                        "passed": True, "score": 100.0, "violations": [], "failing_ids": [], "fonts_loaded": []
                    }
                    cand_png = Path(cand_render.get("png_path") or png_path)
                    try:
                        cand_vision = run_fast_vision_style_check(
                            style_ref_sheet_path,
                            [cand_png],
                            mode="infographic",
                            target_ids=ordered_plate_ids,
                        )
                        if not isinstance(cand_vision, dict):
                            cand_vision = dict(best_vision)
                    except Exception:
                        cand_vision = dict(best_vision)

                    cand_rank = _render_quality_rank(cand_dom, cand_vision)
                    if cand_rank >= best_rank:
                        best_plates = cand_plates
                        best_body_html = cand_body_html
                        best_extra_css = cand_extra_css
                        best_render = dict(cand_render)
                        best_dom_audit = dict(cand_dom)
                        best_vision = dict(cand_vision)
                        active_families = cand_families
                        repaired = True
                        repaired_plate_ids = [
                            pid for pid in flagged_ids if repaired_map.get(pid, {}).get("repaired")
                        ]
                    else:
                        _restore_files(best_snapshot)
                else:
                    _restore_files(best_snapshot)
            except Exception:
                # Fail-open guarantee: NEVER lose a working rendered poster!
                _restore_files(best_snapshot)

        # Vision-Guided Pixel Critic pass (WP1 fail-open): slice rendered poster into <= 4 bands
        # and surgically repair strictly <= 2 critical/high failing plates.
        vision_bands_dir = info_dir / "_vision_critic_bands"
        try:
            cur_png_path = Path(best_render.get("png_path") or png_path)
            band_paths = _slice_infographic_bands_for_vision(cur_png_path, vision_bands_dir, max_bands=4)
            pixel_critic = _invoke_vision_pixel_critic(
                band_paths,
                kind="infographic",
                max_targets=2,
                target_ids=ordered_plate_ids,
            )
            pixel_issues_by_plate: dict[str, list[str]] = {}
            pixel_plate_order: list[str] = []
            for item in (pixel_critic.get("failing_targets") or []):
                if not isinstance(item, dict):
                    continue
                sev = str(item.get("severity") or "").strip().lower()
                if sev not in ("critical", "high"):
                    continue
                mapped_pid = _map_defect_target_to_plate_id(item.get("id") or item.get("target_id"), ordered_plate_ids)
                if not mapped_pid or mapped_pid not in ordered_plate_ids:
                    continue
                defect = str(item.get("defect") or item.get("issue") or "").strip()
                fix = str(item.get("fix") or "").strip()
                line = f"[VISION PIXEL {sev.upper()}] {defect}{(' -> FIX: ' + fix) if fix else ''}".strip()
                if line:
                    pixel_issues_by_plate.setdefault(mapped_pid, []).append(line[:280])
                    if mapped_pid not in pixel_plate_order:
                        pixel_plate_order.append(mapped_pid)

            pixel_flagged_ids = pixel_plate_order[:MAX_REPAIR_PLATES]
            if pixel_flagged_ids:
                set_compile_status(
                    True, 4, 5, 88,
                    f"4/5 Vision Pixel Repair on {len(pixel_flagged_ids)} Plate(s)",
                    ", ".join(pixel_flagged_ids),
                    job_id=job_id,
                )
                pre_pixel_snapshot = _snapshot_files([png_path, pdf_path])
                try:
                    plate_by_id = {p["plate_id"]: p for p in best_plates}
                    saas_tells = list(best_vision.get("saas_tells") or [])
                    pixel_repaired_map: dict[str, dict[str, Any]] = {}

                    with ThreadPoolExecutor(max_workers=min(2, len(pixel_flagged_ids))) as pool:
                        p_futs = []
                        for pid in pixel_flagged_ids:
                            ctx = contextvars.copy_context()
                            fut = pool.submit(
                                ctx.run,
                                _repair_single_plate,
                                plate=plate_by_id[pid],
                                dom_issues=dom_issues_map.get(pid) or [],
                                vision_issues=pixel_issues_by_plate.get(pid) or [],
                                saas_tells=saas_tells,
                                kit=kit,
                                active_families=active_families,
                                all_bundled_families=all_bundled_families,
                                image_files=plate_images_map.get(pid) or list(base_images),
                                use_framed_photos=use_framed_photos and (plate_photo_uri_map.get(pid) is not None),
                                framed_photo_data_uri=plate_photo_uri_map.get(pid),
                            )
                            p_futs.append((pid, fut))
                        for pid, fut in p_futs:
                            pixel_repaired_map[pid] = fut.result()

                    cand_plates = [pixel_repaired_map.get(p["plate_id"], p) for p in best_plates]
                    cand_families = _detect_extra_local_fonts(
                        [style_tokens_css]
                        + [str(p.get("plate_css") or "") for p in cand_plates]
                        + [str(p.get("plate_html") or "") for p in cand_plates],
                        active_families,
                    )
                    cand_body_html, cand_extra_css, cand_full_html = _stitch_plates_document(
                        cand_plates, style_tokens_css, cand_families
                    )
                    cand_render = render_html_poster_artifacts(
                        cand_full_html,
                        info_dir,
                        cand_families,
                        width_px=POSTER_WIDTH_PX,
                    )
                    if isinstance(cand_render, dict) and cand_render.get("ok"):
                        cand_dom = cand_render.get("dom_audit") if isinstance(cand_render.get("dom_audit"), dict) else {
                            "passed": True, "score": 100.0, "violations": [], "failing_ids": [], "fonts_loaded": []
                        }
                        # Keep Vision-repaired poster unless DOM physics regresses
                        base_dom_rank = (
                            1 if best_dom_audit.get("passed") else 0,
                            round(_safe_float(best_dom_audit.get("score"), 0.0), 2),
                            -len(best_dom_audit.get("violations") or []),
                        )
                        cand_dom_rank = (
                            1 if cand_dom.get("passed") else 0,
                            round(_safe_float(cand_dom.get("score"), 0.0), 2),
                            -len(cand_dom.get("violations") or []),
                        )
                        if cand_dom_rank >= base_dom_rank:
                            best_plates = cand_plates
                            best_body_html = cand_body_html
                            best_extra_css = cand_extra_css
                            best_render = dict(cand_render)
                            best_dom_audit = dict(cand_dom)
                            active_families = cand_families
                            repaired = True
                            for pid in pixel_flagged_ids:
                                if pixel_repaired_map.get(pid, {}).get("repaired") and pid not in repaired_plate_ids:
                                    repaired_plate_ids.append(pid)
                        else:
                            _restore_files(pre_pixel_snapshot)
                    else:
                        _restore_files(pre_pixel_snapshot)
                except Exception:
                    _restore_files(pre_pixel_snapshot)
        except Exception:
            pass
        finally:
            shutil.rmtree(vision_bands_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Step 5/5 — Interactive Zoomable `infographic.html` + Metadata
        # ------------------------------------------------------------------
        set_compile_status(
            True, 5, 5, 92,
            "5/5 Writing Interactive Zoomable Infographic HTML",
            title,
            job_id=job_id,
        )

        clickable_items = _collect_clickable_items(plan)
        final_png_path = Path(best_render.get("png_path") or (info_dir / "infographic.png"))
        css_h = int(best_render.get("height_px") or 1400)
        width_px = int(best_render.get("width_px") or POSTER_WIDTH_PX) * 2
        height_px = css_h * 2
        if final_png_path.is_file():
            try:
                from PIL import Image

                with Image.open(final_png_path) as im:
                    width_px, height_px = im.size
            except Exception:
                pass
        raw_match = best_vision.get("style_match_score")
        style_match_score = round(float(raw_match), 1) if isinstance(raw_match, (int, float)) else None

        html_path = info_dir / "infographic.html"
        build_interactive_infographic_html(
            title=title,
            subtitle=subtitle,
            slug=final_slug,
            body_html=best_body_html,
            style_tokens_css=style_tokens_css,
            extra_css=best_extra_css,
            active_families=active_families,
            out_html=html_path,
            width_px=width_px,
            height_px=height_px,
            clickable_items=clickable_items,
            content_shape=content_shape,
            style_name=style_name,
            kit_hash=kit_hash,
            style_match_score=style_match_score,
        )

        # Persist full v6 state for inspection/debugging
        state_payload = {
            "engine": "html_v6",
            "slug": final_slug,
            "kit_hash": kit_hash,
            "style_name": style_name,
            "style_tier": style_tier,
            "font_families": active_families,
            "include_framed_photos": use_framed_photos,
            "style_tokens_css": style_tokens_css,
            "plates": [
                {
                    "plate_id": p["plate_id"],
                    "t_s": p["t_s"],
                    "plate_html": p["plate_html"],
                    "plate_css": p["plate_css"],
                    "fallback": bool(p.get("fallback")),
                    "repaired": bool(p.get("repaired")),
                }
                for p in best_plates
            ],
            "dom_audit": best_dom_audit,
            "vision_style_check": best_vision,
        }
        (info_dir / "infographic_v6_state.json").write_text(
            json.dumps(state_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        ts_bust = int(time.time() * 1000)
        result: dict[str, Any] = {
            "ok": True,
            "slug": final_slug,
            "title": title,
            "subtitle": subtitle,
            "core_thesis": core_thesis,
            "content_shape": content_shape,
            "archetype_id": archetype_id,
            "spec_hash": spec_hash,
            "kit_hash": kit_hash,
            "style_name": style_name,
            "style_tier": style_tier,
            "style_match_score": style_match_score,
            "width_px": width_px,
            "height_px": height_px,
            "seconds": round(time.time() - t_start, 1),
            "kpis": plan["kpis"],
            "clickable_items": clickable_items,
            "html_url": f"/runs/{final_slug}/infographic/infographic.html?v={ts_bust}",
            "png_url": f"/runs/{final_slug}/infographic/infographic.png?v={ts_bust}",
            "pdf_url": f"/runs/{final_slug}/infographic/infographic.pdf?v={ts_bust}",
            "engine": "html_v6",
            "ledger_tier": ledger_tier or None,
            "figures_count": len(narrative_plates),
            "plates_count": len(best_plates),
            "include_framed_photos": use_framed_photos,
            "repaired": repaired,
            "repaired_plates": repaired_plate_ids,
            "dom_audit": {
                "passed": bool(best_dom_audit.get("passed")),
                "score": best_dom_audit.get("score"),
                "violations_count": len(best_dom_audit.get("violations") or []),
                "failing_ids": list(best_dom_audit.get("failing_ids") or []),
                "fonts_loaded": list(best_dom_audit.get("fonts_loaded") or []),
            },
            "vision_style_check": {
                "ok": bool(best_vision.get("ok")),
                "style_match_score": style_match_score,
                "same_team_feel": best_vision.get("same_team_feel"),
                "saas_tells": list(best_vision.get("saas_tells") or [])[:6],
                "defects_count": len(best_vision.get("defects") or []),
            },
            "critic_verdict": "PASS" if (best_dom_audit.get("passed") and not best_vision.get("needs_repair")) else "WARN",
            "critic_score": style_match_score,
        }
        (info_dir / "infographic_meta.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        set_compile_status(False, 5, 5, 100, "Visual Infographic Ready!", title, job_id=job_id)
        return result
    finally:
        set_compile_status(False, 0, 5, 0, "Idle", "", job_id=job_id)
