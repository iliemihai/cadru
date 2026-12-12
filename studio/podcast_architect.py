"""Module 2A (Master Plan v7.0): Multimodal Map Workers & Central Podcast Architect.

Responsibilities:
  1. `run_multimodal_map_workers`:
     - Parallel (ThreadPoolExecutor, `max_workers=6`) multimodal understanding over all
       bounded leaf segments produced by `studio/long_video_segmenter.py`.
     - Copies `contextvars` across worker threads so live LLM trace logs stay intact.
     - Passes 100% verbatim leaf ASR + crisp `2x2` Vision sheets (`image_files`) to
       `claude-sonnet-5-5` (`effort="low"`), with ZERO raw OCR text injected.
     - Caches every leaf to `<out_dir>/understanding/<seg_id>.json`, enforces globally
       unique `fact_id` prefixes (`f"{seg_id}_F{i:02d}"`), and fails open per segment.
  2. `build_podcast_blueprint`:
     - Single Central Architect call (`claude-opus-5-5`, `effort="low"`, `timeout_s=150.0`)
       consuming ALL cached leaf understandings + compact `ledger.json` summary (if present).
     - Emits dynamic `3-7` Thematic Pillars, `narrative_mode`, `cold_open_hook`,
       `2-5` non-linear callbacks, and Single-Slide-Ownership `slides[]`
       (`V00` cover + `V01..V0K` 1 per pillar + `V_recap` recap).
  3. `validate_blueprint`:
     - Deterministic Python verification gate enforcing Single Slide Ownership, pruning/
       repairing invalid `fact_id`s, verifying strict backward callbacks + minimum time gap,
       and checking `Q1..Q4` quartile coverage. Triggers at most 1 targeted Architect retry
       when critical structural issues are found.
"""
from __future__ import annotations

import contextvars
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from studio.claude_sdk_engine import _llm_trace, query_claude_sdk_json

MAP_MODEL = "claude-sonnet-5-5"
ARCHITECT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
MAP_TIMEOUT_S = 90.0
ARCHITECT_TIMEOUT_S = 150.0

FORBIDDEN_SCHEMA_KEYS = frozenset({
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "multipleOf",
    "pattern",
    "uniqueItems",
    "additionalProperties",
})

SEGMENT_ROLES = [
    "intro",
    "core_concept",
    "demo",
    "evidence",
    "debate",
    "case_study",
    "transition",
    "recap",
    "other",
]

SLIDE_ARCHETYPES = [
    "concept_slide",
    "data_chart",
    "keyframe_spotlight",
]

CHART_KINDS = [
    "bar",
    "comparison_grid",
    "process_ladder",
]

NARRATIVE_MODES = [
    "causal_arc",
    "thematic_weave",
]

# ==============================================================================
# JSON Schemas (STRICTLY ZERO FORBIDDEN KEYS)
# ==============================================================================

MAP_UNDERSTANDING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "segment_role",
        "summary",
        "entities",
        "atomic_facts",
        "visual_highlights",
        "tensions",
        "notable_quotes",
    ],
    "properties": {
        "segment_role": {
            "type": "string",
            "enum": SEGMENT_ROLES,
            "description": "Primary narrative function of this segment in the video.",
        },
        "summary": {
            "type": "string",
            "description": "Concise 2-4 sentence English synthesis combining spoken content and on-screen visuals.",
        },
        "entities": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Key people, products, tools, concepts, organizations, or theorems introduced or discussed.",
        },
        "atomic_facts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["claim", "numbers", "t", "salience"],
                "properties": {
                    "claim": {
                        "type": "string",
                        "description": "Self-contained verifiable claim, metric, mechanism, or demo outcome.",
                    },
                    "numbers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exact figures/units mentioned or clearly visible on slides (empty list if none).",
                    },
                    "t": {
                        "type": "number",
                        "description": "Timestamp in seconds within this segment where this fact appears.",
                    },
                    "salience": {
                        "type": "integer",
                        "description": "Importance rating from 1 (minor detail) to 5 (core thesis/key breakthrough).",
                    },
                },
            },
            "description": "4-10 grounded atomic facts from this segment.",
        },
        "visual_highlights": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["t", "description"],
                "properties": {
                    "t": {
                        "type": "number",
                        "description": "Timestamp in seconds from the 2x2 contact sheet tile header.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Clear description of the slide, chart, UI demo, diagram, or visual state shown.",
                    },
                },
            },
            "description": "Notable visual moments read directly from the 2x2 contact sheets.",
        },
        "tensions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Open questions, tradeoffs, paradoxes, limitations, or debates raised in this segment.",
        },
        "notable_quotes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Short memorable verbatim quotes from the speaker (6-25 words).",
        },
    },
}

ARCHITECT_BLUEPRINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "narrative_mode",
        "episode_premise",
        "cold_open_hook",
        "pillars",
        "callbacks",
        "recap_takeaways",
        "slides",
    ],
    "properties": {
        "narrative_mode": {
            "type": "string",
            "enum": NARRATIVE_MODES,
            "description": "causal_arc (progressive story/argument) or thematic_weave (non-linear thematic synthesis).",
        },
        "episode_premise": {
            "type": "string",
            "description": "1-2 sentence editorial framing of what this podcast episode unpacks.",
        },
        "cold_open_hook": {
            "type": "string",
            "description": "High-intrigue cold open question, contrast, or surprising reveal to kick off Maya and Liam.",
        },
        "pillars": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "pillar_id",
                    "title",
                    "thesis",
                    "slide_slot_id",
                    "source_seg_ids",
                    "key_fact_ids",
                    "discussion_angles",
                    "visual_moment_ts",
                ],
                "properties": {
                    "pillar_id": {
                        "type": "string",
                        "description": "Sequential pillar identifier: P1, P2, ..., PK.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Crisp 3-8 word editorial title for this thematic pillar.",
                    },
                    "thesis": {
                        "type": "string",
                        "description": "1-2 sentence core insight or argument of this pillar.",
                    },
                    "slide_slot_id": {
                        "type": "string",
                        "description": "Matching slide slot ID: V01 for P1, V02 for P2, etc.",
                    },
                    "source_seg_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Segment IDs (e.g. S01, S02) synthesized into this pillar.",
                    },
                    "key_fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verified fact_ids (e.g. S01_F01) supporting this pillar.",
                    },
                    "discussion_angles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2-3 lively debate angles, viewer questions, or skeptical pushbacks for Maya & Liam.",
                    },
                    "visual_moment_ts": {
                        "type": "number",
                        "description": "Best source video timestamp in seconds representing this pillar visually.",
                    },
                },
            },
            "description": "3 to 7 natural thematic pillars covering the full arc of the video.",
        },
        "callbacks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "cb_id",
                    "from_pillar",
                    "recalls_pillar",
                    "source_fact_id",
                    "target_fact_id",
                    "bridge_idea",
                ],
                "properties": {
                    "cb_id": {
                        "type": "string",
                        "description": "Callback identifier: CB01, CB02, etc.",
                    },
                    "from_pillar": {
                        "type": "string",
                        "description": "The LATER pillar ID where the callback is spoken (e.g. P4).",
                    },
                    "recalls_pillar": {
                        "type": "string",
                        "description": "The EARLIER pillar ID being recalled (e.g. P1). Must precede from_pillar.",
                    },
                    "source_fact_id": {
                        "type": "string",
                        "description": "Verified fact_id from the LATER moment (higher timestamp) triggering the callback.",
                    },
                    "target_fact_id": {
                        "type": "string",
                        "description": "Verified fact_id from the EARLIER moment (lower timestamp) being recalled.",
                    },
                    "bridge_idea": {
                        "type": "string",
                        "description": "Sharp conversational insight linking the later breakthrough back to the earlier fact.",
                    },
                },
            },
            "description": "2-5 non-linear backward callbacks linking later pillars back to earlier pillars.",
        },
        "recap_takeaways": {
            "type": "array",
            "items": {"type": "string"},
            "description": "3-4 crisp closing takeaways synthesizing the entire video.",
        },
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "slot_id",
                    "pillar_id",
                    "archetype",
                    "kicker",
                    "headline",
                    "subtitle",
                    "bullets",
                    "fact_ids",
                    "frame_ts",
                    "chart_spec",
                ],
                "properties": {
                    "slot_id": {
                        "type": "string",
                        "description": "V00 for cover, V01..V0K matching pillars P1..PK, and V_recap for recap.",
                    },
                    "pillar_id": {
                        "type": "string",
                        "description": "COVER for V00, P1..PK for pillar slides, RECAP for V_recap.",
                    },
                    "archetype": {
                        "type": "string",
                        "enum": SLIDE_ARCHETYPES,
                        "description": "Visual archetype: concept_slide, data_chart, or keyframe_spotlight.",
                    },
                    "kicker": {
                        "type": "string",
                        "description": "Short 1-3 word editorial eyebrow label (no generic slop like HERO or KEY STAT).",
                    },
                    "headline": {
                        "type": "string",
                        "description": "Punchy 4-10 word display headline (zero raw timestamps).",
                    },
                    "subtitle": {
                        "type": "string",
                        "description": "Concise 1-sentence editorial subtitle.",
                    },
                    "bullets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2-4 crisp bullet points (each <= 14 words, grounded in verified facts).",
                    },
                    "fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verified fact_ids backing the numbers and claims on this slide.",
                    },
                    "frame_ts": {
                        "type": "number",
                        "description": "Source video timestamp in seconds for keyframe_spotlight (or 0.0 if unused).",
                    },
                    "chart_spec": {
                        "type": "object",
                        "required": ["kind", "title", "subtitle", "rows"],
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": CHART_KINDS,
                                "description": "Chart grammar: bar, comparison_grid, or process_ladder.",
                            },
                            "title": {
                                "type": "string",
                                "description": "Short chart title (empty string for non-chart slides).",
                            },
                            "subtitle": {
                                "type": "string",
                                "description": "Unit/scope subtitle (empty string for non-chart slides).",
                            },
                            "rows": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["label", "value", "display"],
                                    "properties": {
                                        "label": {
                                            "type": "string",
                                            "description": "Short category or step label.",
                                        },
                                        "value": {
                                            "type": "number",
                                            "description": "Numeric magnitude for bar scaling or step order.",
                                        },
                                        "display": {
                                            "type": "string",
                                            "description": "Human-formatted value string (e.g. '4,000 m', '3.2x', 'Step 1').",
                                        },
                                    },
                                },
                                "description": "2-6 verified rows for data_chart slides; empty list [] for non-chart slides.",
                            },
                        },
                    },
                },
            },
            "description": "Single-Slide-Ownership deck: V00 cover + V01..V0K (1 per pillar) + V_recap.",
        },
    },
}


# ==============================================================================
# Internal Utilities
# ==============================================================================

def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns() % 100000}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 3) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _fmt_ts(sec: float) -> str:
    s = max(0, int(round(_safe_float(sec, 0.0))))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{ss:02d}" if h > 0 else f"{m:02d}:{ss:02d}"


def _clamp_t(val: Any, start_s: float, end_s: float) -> float:
    mid = (start_s + end_s) / 2.0 if end_s >= start_s else max(0.0, start_s)
    t = _safe_float(val, mid)
    if end_s > start_s:
        if t < start_s - 2.0 or t > end_s + 2.0:
            # Handle occasional relative offset inside the segment
            if 0.0 <= t <= (end_s - start_s) + 2.0 and start_s > 2.0:
                t = start_s + t
        t = min(max(t, start_s), end_s)
    else:
        t = max(0.0, t)
    return round(t, 2)


def _clean_str(val: Any, max_chars: int | None = None) -> str:
    txt = re.sub(r"\s+", " ", str(val or "")).strip()
    if max_chars and len(txt) > max_chars:
        txt = txt[: max_chars - 1].rstrip() + "…"
    return txt


def _clean_str_list(items: Any, *, limit: int = 20, max_item_chars: int = 240) -> list[str]:
    if not isinstance(items, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        s = _clean_str(x, max_chars=max_item_chars)
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _invoke_progress(progress_cb: Callable | None, done: int, total: int, message: str) -> None:
    if not callable(progress_cb):
        return
    try:
        progress_cb(done, total, message)
    except TypeError:
        try:
            pct = int(round(100.0 * done / max(1, total)))
            progress_cb(pct, "podcast_architect", message)
        except Exception:
            pass
    except Exception:
        pass


def _extract_numeric_tokens(text: str) -> list[str]:
    found = re.findall(
        r"(?:[$€£]?\d[\d,]*(?:\.\d+)?(?:\s*(?:%|percent|x|k|m|b|million|billion|thousand|ms|s|sec|min|hr|hours|hz|khz|gb|mb|tb|km|m|ft|°|deg))?)",
        text or "",
        flags=re.IGNORECASE,
    )
    out: list[str] = []
    seen: set[str] = set()
    for tok in found:
        t = tok.strip()
        if not t or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
        if len(out) >= 6:
            break
    return out


def _parse_ts_marker(line: str, default_t: float) -> float:
    m = re.search(r"\[(\d{1,2}):(\d{2})(?::(\d{2}))?\]", line or "")
    if not m:
        return default_t
    if m.group(3) is not None:
        return float(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)))
    return float(int(m.group(1)) * 60 + int(m.group(2)))


# ==============================================================================
# Step 1: Parallel Multimodal Map Workers (claude-sonnet-5-5, effort="low")
# ==============================================================================

def _normalize_leaf_understanding(
    raw: dict[str, Any],
    seg: dict[str, Any],
    seg_id: str,
    *,
    is_fallback: bool = False,
) -> dict[str, Any]:
    start_s = round(_safe_float(seg.get("start_s"), 0.0), 2)
    end_s = round(_safe_float(seg.get("end_s"), start_s), 2)
    chapter_id = str(seg.get("chapter_id") or "")
    chapter_title = _clean_str(seg.get("chapter_title") or "")

    role = str(raw.get("segment_role") or "core_concept").strip().lower()
    if role not in SEGMENT_ROLES:
        role = "other"

    summary = _clean_str(raw.get("summary") or "")
    if not summary:
        summary = f"Segment {seg_id} ({chapter_title or _fmt_ts(start_s) + '-' + _fmt_ts(end_s)})."

    entities = _clean_str_list(raw.get("entities"), limit=18, max_item_chars=80)
    tensions = _clean_str_list(raw.get("tensions"), limit=8, max_item_chars=220)
    notable_quotes = _clean_str_list(raw.get("notable_quotes"), limit=6, max_item_chars=220)

    raw_facts = raw.get("atomic_facts") if isinstance(raw.get("atomic_facts"), list) else []
    atomic_facts: list[dict[str, Any]] = []
    for item in raw_facts:
        if not isinstance(item, dict):
            continue
        claim = _clean_str(item.get("claim") or "", max_chars=320)
        if not claim:
            continue
        fact_idx = len(atomic_facts) + 1
        nums = _clean_str_list(item.get("numbers"), limit=8, max_item_chars=48)
        sal = max(1, min(5, _safe_int(item.get("salience"), 3)))
        t_val = _clamp_t(item.get("t"), start_s, end_s)
        atomic_facts.append({
            "fact_id": f"{seg_id}_F{fact_idx:02d}",
            "claim": claim,
            "numbers": nums,
            "t": t_val,
            "salience": sal,
        })
        if len(atomic_facts) >= 14:
            break

    if not atomic_facts:
        atomic_facts.append({
            "fact_id": f"{seg_id}_F01",
            "claim": summary[:280],
            "numbers": _extract_numeric_tokens(summary),
            "t": round((start_s + end_s) / 2.0, 2),
            "salience": 3,
        })

    raw_visuals = raw.get("visual_highlights") if isinstance(raw.get("visual_highlights"), list) else []
    visual_highlights: list[dict[str, Any]] = []
    for v in raw_visuals:
        if not isinstance(v, dict):
            continue
        desc = _clean_str(v.get("description") or "", max_chars=240)
        if not desc:
            continue
        visual_highlights.append({
            "t": _clamp_t(v.get("t"), start_s, end_s),
            "description": desc,
        })
        if len(visual_highlights) >= 10:
            break

    doc: dict[str, Any] = {
        "schema_version": 1,
        "seg_id": seg_id,
        "chapter_id": chapter_id,
        "chapter_title": chapter_title,
        "start_s": start_s,
        "end_s": end_s,
        "segment_role": role,
        "summary": summary,
        "entities": entities,
        "atomic_facts": atomic_facts,
        "visual_highlights": visual_highlights,
        "tensions": tensions,
        "notable_quotes": notable_quotes,
    }
    if is_fallback:
        doc["is_fallback"] = True
    return doc


def _build_fallback_leaf_understanding(seg: dict[str, Any], seg_id: str, reason: str) -> dict[str, Any]:
    start_s = round(_safe_float(seg.get("start_s"), 0.0), 2)
    end_s = round(_safe_float(seg.get("end_s"), start_s), 2)
    text = str(seg.get("text") or "").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    plain_chunks = [re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", ln).strip() for ln in lines]
    plain_chunks = [c for c in plain_chunks if c]

    summary_text = " ".join(plain_chunks[:3])
    if len(summary_text) > 360:
        summary_text = summary_text[:357].rstrip() + "..."
    if not summary_text:
        ch_title = _clean_str(seg.get("chapter_title") or "")
        summary_text = (
            f"Segment {seg_id} covering {ch_title or 'video content'} "
            f"from {_fmt_ts(start_s)} to {_fmt_ts(end_s)}."
        )

    facts: list[dict[str, Any]] = []
    if lines:
        step = max(1, len(lines) // 4)
        for ln in lines[::step][:4]:
            t_val = _clamp_t(_parse_ts_marker(ln, (start_s + end_s) / 2.0), start_s, end_s)
            clean_ln = re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", ln).strip()
            if not clean_ln:
                continue
            facts.append({
                "claim": _clean_str(clean_ln, max_chars=260),
                "numbers": _extract_numeric_tokens(clean_ln),
                "t": t_val,
                "salience": 3,
            })

    visuals: list[dict[str, Any]] = []
    frames = seg.get("frames") if isinstance(seg.get("frames"), list) else []
    for fr in frames[:3]:
        if isinstance(fr, dict) and fr.get("t") is not None:
            t_val = _clamp_t(fr.get("t"), start_s, end_s)
            visuals.append({
                "t": t_val,
                "description": f"Captured keyframe at {_fmt_ts(t_val)} in {seg.get('chapter_title') or seg_id}.",
            })

    raw = {
        "segment_role": "intro" if start_s < 120.0 else "core_concept",
        "summary": summary_text,
        "entities": [],
        "atomic_facts": facts,
        "visual_highlights": visuals,
        "tensions": [],
        "notable_quotes": [plain_chunks[0][:180]] if plain_chunks else [],
    }
    doc = _normalize_leaf_understanding(raw, seg, seg_id, is_fallback=True)
    doc["fallback_reason"] = _clean_str(reason, max_chars=200)
    return doc


def _build_map_worker_prompt(
    seg: dict[str, Any],
    seg_id: str,
    video_title: str,
    duration_s: float,
    sheet_count: int,
) -> tuple[str, str]:
    start_s = _safe_float(seg.get("start_s"), 0.0)
    end_s = _safe_float(seg.get("end_s"), start_s)
    chapter_title = _clean_str(seg.get("chapter_title") or seg.get("chapter_id") or seg_id)
    verbatim_asr = str(seg.get("text") or "").strip()

    system_prompt = (
        "You are a precision multimodal video analyst producing structured English segment "
        "understandings for a podcast briefing pipeline. Be factual, concise, and domain-generic. "
        "Never invent numbers, quotes, or claims not directly supported by the transcript or attached frames. "
        "ASR transcript is the primary source of truth for spoken words; attached 2x2 contact sheets "
        "provide exact on-screen slide text, charts, formulas, UI demos, and product spellings."
    )

    vision_note = (
        f"Attached: {sheet_count} high-resolution 2x2 visual contact sheet(s) from this segment. "
        "Each tile has a dark [MM:SS] timestamp strip strictly above the image. Inspect them carefully "
        "for slides, charts, UI demos, equations, diagrams, and exact product/entity names."
        if sheet_count > 0
        else "No visual contact sheets are attached for this segment; rely strictly on the verbatim ASR transcript."
    )

    prompt = (
        f"VIDEO: {video_title} (total duration: {_fmt_ts(duration_s)} / {duration_s:.1f}s)\n"
        f"SEGMENT: {seg_id} | CHAPTER: {chapter_title} | WINDOW: [{_fmt_ts(start_s)} - {_fmt_ts(end_s)}] "
        f"({start_s:.1f}s to {end_s:.1f}s)\n"
        f"{vision_note}\n\n"
        "TASK:\n"
        "1. Synthesize what happens in this segment in `summary` (2-4 crisp English sentences).\n"
        "2. Extract 4-10 grounded `atomic_facts` (key claims, verified numbers/metrics, technical mechanisms, "
        "demo results). Set `t` to the exact timestamp in seconds within "
        f"[{start_s:.1f}, {end_s:.1f}], list exact `numbers` with units when present, and rate `salience` 1-5.\n"
        "3. Record crisp `visual_highlights` with exact tile timestamps `t` (in seconds) for any slides, "
        "charts, UI demos, equations, or notable visuals seen in the contact sheets.\n"
        "4. Extract `entities`, open `tensions` (debates, tradeoffs, limitations, paradoxes), and "
        "vivid short verbatim `notable_quotes`.\n"
        "5. Output English only.\n\n"
        "=== 100% VERBATIM ASR TRANSCRIPT FOR THIS SEGMENT ===\n"
        f"{verbatim_asr if verbatim_asr else '[No ASR transcript available for this window]'}\n"
    )
    return system_prompt, prompt


def _run_single_map_worker(
    seg: dict[str, Any],
    seg_id: str,
    video_title: str,
    duration_s: float,
    cache_path: Path,
) -> dict[str, Any]:
    raw_sheets = seg.get("vision_sheets") if isinstance(seg.get("vision_sheets"), list) else []
    image_files: list[Path] = []
    for p in raw_sheets:
        if not p:
            continue
        fp = Path(str(p))
        if fp.is_file() and fp.stat().st_size > 0:
            image_files.append(fp)

    system_prompt, prompt = _build_map_worker_prompt(
        seg=seg,
        seg_id=seg_id,
        video_title=video_title,
        duration_s=duration_s,
        sheet_count=len(image_files),
    )

    try:
        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=MAP_UNDERSTANDING_SCHEMA,
            system_prompt=system_prompt,
            image_files=image_files or None,
            effort=DEFAULT_EFFORT,
            model=MAP_MODEL,
            timeout_s=MAP_TIMEOUT_S,
        )
        raw_res = resp.get("result") if isinstance(resp, dict) else None
        if not isinstance(raw_res, dict) or not raw_res:
            raise RuntimeError("Empty map worker response")
        doc = _normalize_leaf_understanding(raw_res, seg, seg_id, is_fallback=False)
        _atomic_write_json(cache_path, doc)
        return doc
    except Exception as exc:
        _llm_trace(f"[podcast_architect:map] {seg_id} failed ({type(exc).__name__}: {str(exc)[:180]}) -> fallback")
        doc = _build_fallback_leaf_understanding(seg, seg_id, f"{type(exc).__name__}: {exc}")
        _atomic_write_json(cache_path, doc)
        return doc


def _is_valid_cached_understanding(data: Any, seg_id: str) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("is_fallback"):
        return False
    if str(data.get("seg_id") or "") != seg_id:
        return False
    if not isinstance(data.get("atomic_facts"), list) or not data.get("summary"):
        return False
    return True


def run_multimodal_map_workers(
    segments_doc: dict[str, Any],
    out_dir: Path | str,
    *,
    force: bool = False,
    max_workers: int = 6,
    progress_cb: Callable | None = None,
) -> list[dict[str, Any]]:
    """Run parallel multimodal Map workers over all leaf segments in `segments_doc`.

    - Uses `ThreadPoolExecutor(max_workers=max_workers)` with `contextvars.copy_context()`
      so LLM trace logs stay active inside every worker thread.
    - Caches each leaf understanding to `<out_dir>/understanding/<seg_id>.json`.
    - Passes 100% verbatim leaf ASR + `2x2` Vision contact sheets (`image_files`) to
      `claude-sonnet-5-5` (`effort="low"`), with ZERO raw OCR text.
    - Guarantees globally unique `fact_id` prefix (`f"{seg_id}_F{i:02d}"`) and fails open
      per segment so one worker error never crashes the pipeline.
    """
    out_path = Path(out_dir)
    u_dir = out_path / "understanding"
    u_dir.mkdir(parents=True, exist_ok=True)

    segments = segments_doc.get("segments") if isinstance(segments_doc, dict) else None
    if not isinstance(segments, list) or not segments:
        return []

    video_title = _clean_str(
        segments_doc.get("video_title") or segments_doc.get("slug") or "Untitled Video"
    )
    duration_s = _safe_float(segments_doc.get("duration_s"), 0.0)
    if duration_s <= 0.0:
        duration_s = max((_safe_float(s.get("end_s"), 0.0) for s in segments if isinstance(s, dict)), default=0.0)

    total = len(segments)
    results_by_idx: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, dict[str, Any], str, Path]] = []

    for idx, seg in enumerate(segments):
        if not isinstance(seg, dict):
            continue
        seg_id = str(seg.get("seg_id") or f"S{idx + 1:02d}").strip()
        cache_path = u_dir / f"{seg_id}.json"

        if not force and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if _is_valid_cached_understanding(cached, seg_id):
                    # Ensure fact_id uniqueness even on pre-existing caches
                    normalized = _normalize_leaf_understanding(cached, seg, seg_id, is_fallback=False)
                    results_by_idx[idx] = normalized
                    continue
            except Exception:
                pass
        pending.append((idx, seg, seg_id, cache_path))

    completed = len(results_by_idx)
    if completed > 0:
        _llm_trace(f"[podcast_architect:map] Reused {completed}/{total} cached leaf understandings")
        _invoke_progress(progress_cb, completed, total, f"Reused {completed}/{total} cached segments")

    if pending:
        worker_count = max(1, min(int(max_workers or 6), len(pending)))
        _llm_trace(
            f"[podcast_architect:map] Launching {len(pending)} map workers "
            f"(max_workers={worker_count}, model={MAP_MODEL}, effort={DEFAULT_EFFORT})"
        )
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_to_meta: dict[Any, tuple[int, dict[str, Any], str, Path]] = {}
            for item in pending:
                idx, seg, seg_id, cache_path = item
                ctx = contextvars.copy_context()
                fut = pool.submit(
                    ctx.run,
                    _run_single_map_worker,
                    seg,
                    seg_id,
                    video_title,
                    duration_s,
                    cache_path,
                )
                future_to_meta[fut] = item

            for fut in as_completed(future_to_meta):
                idx, seg, seg_id, cache_path = future_to_meta[fut]
                try:
                    doc = fut.result()
                except Exception as exc:
                    _llm_trace(f"[podcast_architect:map] Future error on {seg_id}: {exc}")
                    doc = _build_fallback_leaf_understanding(seg, seg_id, str(exc))
                    _atomic_write_json(cache_path, doc)
                results_by_idx[idx] = doc
                completed += 1
                _invoke_progress(progress_cb, completed, total, f"Understood segment {seg_id} ({completed}/{total})")

    ordered = [results_by_idx[i] for i in sorted(results_by_idx.keys())]
    return ordered


# ==============================================================================
# Step 2: Deterministic Blueprint Verification Gate (`validate_blueprint`)
# ==============================================================================

def _build_fact_lookup(understandings: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for u in understandings or []:
        if not isinstance(u, dict):
            continue
        seg_id = str(u.get("seg_id") or "")
        start_s = _safe_float(u.get("start_s"), 0.0)
        end_s = _safe_float(u.get("end_s"), start_s)
        for f in u.get("atomic_facts") or []:
            if not isinstance(f, dict):
                continue
            fid = str(f.get("fact_id") or "").strip()
            if not fid:
                continue
            lookup[fid] = {
                "fact_id": fid,
                "seg_id": seg_id,
                "chapter_title": str(u.get("chapter_title") or ""),
                "claim": str(f.get("claim") or ""),
                "numbers": list(f.get("numbers") or []),
                "t": _clamp_t(f.get("t"), start_s, end_s),
                "salience": max(1, min(5, _safe_int(f.get("salience"), 3))),
            }
    return lookup


def _quartile_of_t(t_s: float, duration_s: float) -> str:
    if duration_s <= 0.0:
        return "Q1"
    frac = max(0.0, min(1.0, t_s / duration_s))
    if frac < 0.25:
        return "Q1"
    if frac < 0.50:
        return "Q2"
    if frac < 0.75:
        return "Q3"
    return "Q4"


def _min_callback_gap_s(duration_s: float) -> float:
    if duration_s < 2700.0:
        return 180.0
    return max(300.0, 0.12 * duration_s)


def _normalize_chart_spec(raw_spec: Any, archetype: str) -> tuple[dict[str, Any], bool]:
    spec = raw_spec if isinstance(raw_spec, dict) else {}
    kind = str(spec.get("kind") or "bar").strip().lower()
    if kind not in CHART_KINDS:
        kind = "bar"
    title = _clean_str(spec.get("title") or "", max_chars=90)
    subtitle = _clean_str(spec.get("subtitle") or "", max_chars=120)

    raw_rows = spec.get("rows") if isinstance(spec.get("rows"), list) else []
    rows: list[dict[str, Any]] = []
    for r in raw_rows:
        if not isinstance(r, dict):
            continue
        label = _clean_str(r.get("label") or "", max_chars=60)
        display = _clean_str(r.get("display") or "", max_chars=40)
        val = _safe_float(r.get("value"), 0.0)
        if not label:
            continue
        if not display:
            display = f"{val:g}"
        rows.append({"label": label, "value": val, "display": display})
        if len(rows) >= 6:
            break

    if archetype != "data_chart":
        return {"kind": kind, "title": "", "subtitle": "", "rows": []}, True

    if len(rows) < 2:
        return {"kind": kind, "title": "", "subtitle": "", "rows": []}, False

    return {"kind": kind, "title": title, "subtitle": subtitle, "rows": rows}, True


def validate_blueprint(
    blueprint: dict[str, Any],
    understandings: list[dict[str, Any]],
    *,
    duration_s: float | None = None,
    video_title: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic Python verification & repair gate for the Central Architect blueprint.

    Returns `(repaired_blueprint, report)` where `report["critical_issues"]` lists any
    structural failures warranting an Architect retry.
    """
    bp = dict(blueprint) if isinstance(blueprint, dict) else {}
    fact_lookup = _build_fact_lookup(understandings)
    seg_lookup = {
        str(u.get("seg_id") or ""): u
        for u in (understandings or [])
        if isinstance(u, dict) and u.get("seg_id")
    }

    inferred_dur = max(
        (_safe_float(u.get("end_s"), 0.0) for u in (understandings or []) if isinstance(u, dict)),
        default=0.0,
    )
    eff_dur = _safe_float(duration_s if duration_s is not None else bp.get("duration_s"), inferred_dur)
    if eff_dur <= 0.0:
        eff_dur = inferred_dur

    eff_title = _clean_str(video_title or bp.get("video_title") or "Podcast Briefing")
    default_mode = "causal_arc" if eff_dur < 2700.0 else "thematic_weave"
    narrative_mode = str(bp.get("narrative_mode") or default_mode).strip().lower()
    if narrative_mode not in NARRATIVE_MODES:
        narrative_mode = default_mode

    issues: list[str] = []
    critical_issues: list[str] = []
    repairs: list[str] = []

    # 1. Normalize & validate pillars
    raw_pillars = bp.get("pillars") if isinstance(bp.get("pillars"), list) else []
    pillars: list[dict[str, Any]] = []
    pillar_id_remap: dict[str, str] = {}

    for idx, p in enumerate(raw_pillars[:7]):
        if not isinstance(p, dict):
            continue
        canonical_pid = f"P{len(pillars) + 1}"
        raw_pid = str(p.get("pillar_id") or canonical_pid).strip()
        pillar_id_remap[raw_pid] = canonical_pid
        pillar_id_remap[canonical_pid] = canonical_pid

        slot_id = f"V{len(pillars) + 1:02d}"
        src_segs = [s for s in _clean_str_list(p.get("source_seg_ids"), limit=12) if s in seg_lookup]

        raw_fids = _clean_str_list(p.get("key_fact_ids"), limit=16)
        valid_fids = [fid for fid in raw_fids if fid in fact_lookup]
        pruned_count = len(raw_fids) - len(valid_fids)
        if pruned_count > 0:
            repairs.append(f"{canonical_pid}: pruned {pruned_count} unknown key_fact_ids")

        # If all key_fact_ids were invalid, repair from source_seg_ids
        if not valid_fids and src_segs:
            for sid in src_segs:
                for f in seg_lookup[sid].get("atomic_facts") or []:
                    fid = str(f.get("fact_id") or "")
                    if fid in fact_lookup and fid not in valid_fids:
                        valid_fids.append(fid)
                    if len(valid_fids) >= 4:
                        break
                if len(valid_fids) >= 4:
                    break
            if valid_fids:
                repairs.append(f"{canonical_pid}: repaired key_fact_ids from source_seg_ids")

        # Infer source_seg_ids from valid_fids if missing
        if not src_segs and valid_fids:
            seen_s: set[str] = set()
            for fid in valid_fids:
                sid = fact_lookup[fid]["seg_id"]
                if sid and sid not in seen_s:
                    seen_s.add(sid)
                    src_segs.append(sid)

        fact_ts = [fact_lookup[fid]["t"] for fid in valid_fids if fid in fact_lookup]
        seg_starts = [_safe_float(seg_lookup[s].get("start_s"), 0.0) for s in src_segs if s in seg_lookup]
        seg_ends = [_safe_float(seg_lookup[s].get("end_s"), 0.0) for s in src_segs if s in seg_lookup]

        t_start = min(seg_starts) if seg_starts else (min(fact_ts) if fact_ts else 0.0)
        t_end = max(seg_ends) if seg_ends else (max(fact_ts) if fact_ts else eff_dur)
        vis_ts = _safe_float(p.get("visual_moment_ts"), -1.0)
        if vis_ts < 0.0 or (eff_dur > 0.0 and vis_ts > eff_dur + 2.0):
            vis_ts = fact_ts[0] if fact_ts else round((t_start + t_end) / 2.0, 2)

        pillars.append({
            "pillar_id": canonical_pid,
            "title": _clean_str(p.get("title") or f"Pillar {len(pillars) + 1}", max_chars=80),
            "thesis": _clean_str(p.get("thesis") or "", max_chars=260),
            "slide_slot_id": slot_id,
            "source_seg_ids": src_segs,
            "key_fact_ids": valid_fids,
            "t_start_s": round(t_start, 2),
            "t_end_s": round(t_end, 2),
            "discussion_angles": _clean_str_list(p.get("discussion_angles"), limit=4, max_item_chars=180),
            "visual_moment_ts": round(max(0.0, vis_ts), 2),
        })

    if len(raw_pillars) > 7:
        repairs.append(f"Trimmed pillars from {len(raw_pillars)} to 7")

    if len(pillars) < 3 and len(understandings) >= 2:
        critical_issues.append(f"Only {len(pillars)} pillars emitted (expected 3-7)")

    pillar_order = {p["pillar_id"]: i for i, p in enumerate(pillars)}

    # 2. Validate & repair slides[] (Strict Single Slide Ownership: V00 + V01..V0K + V_recap)
    raw_slides = bp.get("slides") if isinstance(bp.get("slides"), list) else []
    slide_by_pid: dict[str, dict[str, Any]] = {}
    slide_by_slot: dict[str, dict[str, Any]] = {}

    for sl in raw_slides:
        if not isinstance(sl, dict):
            continue
        raw_pid = str(sl.get("pillar_id") or "").strip()
        raw_slot = str(sl.get("slot_id") or "").strip()
        norm_pid = pillar_id_remap.get(raw_pid, raw_pid.upper() if raw_pid.upper() in ("COVER", "RECAP") else raw_pid)
        if norm_pid and norm_pid not in slide_by_pid:
            slide_by_pid[norm_pid] = sl
        if raw_slot and raw_slot not in slide_by_slot:
            slide_by_slot[raw_slot] = sl

    def _build_validated_slide(
        slot_id: str,
        pillar_id: str,
        raw_sl: dict[str, Any] | None,
        fallback_headline: str,
        fallback_subtitle: str,
        fallback_kicker: str,
        fallback_bullets: list[str],
        fallback_fids: list[str],
        fallback_ts: float,
    ) -> dict[str, Any]:
        sl = raw_sl if isinstance(raw_sl, dict) else {}
        if raw_sl is None:
            repairs.append(f"Synthesized missing slide {slot_id} for {pillar_id}")

        arch = str(sl.get("archetype") or "concept_slide").strip().lower()
        if arch not in SLIDE_ARCHETYPES:
            arch = "concept_slide"
        if pillar_id in ("COVER", "RECAP") and arch == "data_chart":
            arch = "concept_slide"

        chart_spec, chart_ok = _normalize_chart_spec(sl.get("chart_spec"), arch)
        if arch == "data_chart" and not chart_ok:
            arch = "concept_slide"
            repairs.append(f"{slot_id}: downgraded empty data_chart to concept_slide")

        raw_sfids = _clean_str_list(sl.get("fact_ids"), limit=12)
        valid_sfids = [fid for fid in raw_sfids if fid in fact_lookup]
        if len(raw_sfids) > len(valid_sfids):
            repairs.append(f"{slot_id}: pruned {len(raw_sfids) - len(valid_sfids)} invalid slide fact_ids")
        if not valid_sfids:
            valid_sfids = [fid for fid in fallback_fids if fid in fact_lookup][:4]

        frame_ts = _safe_float(sl.get("frame_ts"), -1.0)
        if frame_ts < 0.0 or (eff_dur > 0.0 and frame_ts > eff_dur + 2.0):
            frame_ts = fact_lookup[valid_sfids[0]]["t"] if valid_sfids else fallback_ts
        if arch == "keyframe_spotlight" and frame_ts <= 0.0 and fallback_ts > 0.0:
            frame_ts = fallback_ts

        kicker = _clean_str(sl.get("kicker") or fallback_kicker, max_chars=36)
        if kicker.upper() in ("HERO", "KEY STAT", "SLIDE", "OVERVIEW", "BULLETS"):
            kicker = fallback_kicker

        headline = _clean_str(sl.get("headline") or fallback_headline, max_chars=90)
        subtitle = _clean_str(sl.get("subtitle") or fallback_subtitle, max_chars=180)
        bullets = _clean_str_list(sl.get("bullets"), limit=4, max_item_chars=130)
        if not bullets:
            bullets = fallback_bullets[:3]

        return {
            "slot_id": slot_id,
            "pillar_id": pillar_id,
            "archetype": arch,
            "kicker": kicker,
            "headline": headline,
            "subtitle": subtitle,
            "bullets": bullets,
            "fact_ids": valid_sfids,
            "frame_ts": round(max(0.0, frame_ts), 2),
            "chart_spec": chart_spec,
        }

    top_fids = sorted(
        fact_lookup.keys(),
        key=lambda fid: (-fact_lookup[fid]["salience"], fact_lookup[fid]["t"]),
    )

    cover_raw = slide_by_pid.get("COVER") or slide_by_slot.get("V00")
    recap_takeaways = _clean_str_list(bp.get("recap_takeaways"), limit=5, max_item_chars=160)
    if not recap_takeaways:
        recap_takeaways = [p["thesis"] or p["title"] for p in pillars[:3]]

    slides: list[dict[str, Any]] = [
        _build_validated_slide(
            slot_id="V00",
            pillar_id="COVER",
            raw_sl=cover_raw,
            fallback_headline=eff_title,
            fallback_subtitle=_clean_str(bp.get("episode_premise") or bp.get("cold_open_hook") or "", max_chars=160),
            fallback_kicker="PODCAST BRIEFING",
            fallback_bullets=[p["title"] for p in pillars[:3]],
            fallback_fids=top_fids[:3],
            fallback_ts=fact_lookup[top_fids[0]]["t"] if top_fids else 0.0,
        )
    ]

    for p in pillars:
        pid = p["pillar_id"]
        slot_id = p["slide_slot_id"]
        raw_sl = slide_by_pid.get(pid) or slide_by_slot.get(slot_id)
        fb_bullets = [fact_lookup[fid]["claim"][:110] for fid in p["key_fact_ids"][:3] if fid in fact_lookup]
        if not fb_bullets and p["thesis"]:
            fb_bullets = [p["thesis"][:110]]
        slides.append(
            _build_validated_slide(
                slot_id=slot_id,
                pillar_id=pid,
                raw_sl=raw_sl,
                fallback_headline=p["title"],
                fallback_subtitle=p["thesis"],
                fallback_kicker=f"THEME {pid[1:]}",
                fallback_bullets=fb_bullets,
                fallback_fids=p["key_fact_ids"][:4],
                fallback_ts=p["visual_moment_ts"],
            )
        )

    recap_raw = slide_by_pid.get("RECAP") or slide_by_slot.get("V_recap")
    slides.append(
        _build_validated_slide(
            slot_id="V_recap",
            pillar_id="RECAP",
            raw_sl=recap_raw,
            fallback_headline="Key Takeaways",
            fallback_subtitle="How the core threads connect across the full session.",
            fallback_kicker="SYNTHESIS",
            fallback_bullets=recap_takeaways[:4],
            fallback_fids=top_fids[:4],
            fallback_ts=eff_dur * 0.85 if eff_dur > 0 else 0.0,
        )
    )

    # 3. Validate callbacks (strictly backward in pillars[] + valid facts + min_gap)
    min_gap_s = _min_callback_gap_s(eff_dur)
    raw_callbacks = bp.get("callbacks") if isinstance(bp.get("callbacks"), list) else []
    valid_callbacks: list[dict[str, Any]] = []
    dropped_callbacks: list[str] = []
    seen_cb_pairs: set[tuple[str, str, str, str]] = set()

    for idx, cb in enumerate(raw_callbacks):
        if not isinstance(cb, dict):
            continue
        raw_from = str(cb.get("from_pillar") or "").strip()
        raw_recalls = str(cb.get("recalls_pillar") or "").strip()
        from_p = pillar_id_remap.get(raw_from, raw_from)
        recalls_p = pillar_id_remap.get(raw_recalls, raw_recalls)
        src_fid = str(cb.get("source_fact_id") or "").strip()
        tgt_fid = str(cb.get("target_fact_id") or "").strip()
        bridge = _clean_str(cb.get("bridge_idea") or "", max_chars=240)

        if from_p not in pillar_order or recalls_p not in pillar_order:
            dropped_callbacks.append(f"CB#{idx+1}: unknown pillar ({from_p} -> {recalls_p})")
            continue
        if pillar_order[from_p] <= pillar_order[recalls_p]:
            dropped_callbacks.append(
                f"CB#{idx+1}: non-backward pillar order ({from_p} does not follow {recalls_p})"
            )
            continue
        if src_fid not in fact_lookup or tgt_fid not in fact_lookup:
            dropped_callbacks.append(f"CB#{idx+1}: invalid fact_id ({src_fid} -> {tgt_fid})")
            continue
        if src_fid == tgt_fid:
            dropped_callbacks.append(f"CB#{idx+1}: identical source and target fact_id ({src_fid})")
            continue

        src_t = fact_lookup[src_fid]["t"]
        tgt_t = fact_lookup[tgt_fid]["t"]
        gap_s = round(src_t - tgt_t, 2)
        if gap_s < min_gap_s:
            dropped_callbacks.append(
                f"CB#{idx+1}: insufficient backward time gap ({src_t:.1f}s - {tgt_t:.1f}s = {gap_s:.1f}s < {min_gap_s:.1f}s)"
            )
            continue

        dedup_key = (from_p, recalls_p, src_fid, tgt_fid)
        if dedup_key in seen_cb_pairs:
            continue
        seen_cb_pairs.add(dedup_key)

        valid_callbacks.append({
            "cb_id": f"CB{len(valid_callbacks) + 1:02d}",
            "from_pillar": from_p,
            "recalls_pillar": recalls_p,
            "source_fact_id": src_fid,
            "target_fact_id": tgt_fid,
            "bridge_idea": bridge or f"Connects {from_p} back to {recalls_p}.",
            "source_t_s": round(src_t, 2),
            "target_t_s": round(tgt_t, 2),
            "gap_s": gap_s,
        })
        if len(valid_callbacks) >= 5:
            break

    if dropped_callbacks:
        issues.extend(dropped_callbacks)

    # Check if valid callbacks are even feasible given the video's fact span
    all_fact_ts = [f["t"] for f in fact_lookup.values()]
    fact_time_span = (max(all_fact_ts) - min(all_fact_ts)) if len(all_fact_ts) >= 2 else 0.0
    if len(pillars) >= 3 and fact_time_span >= min_gap_s and len(valid_callbacks) == 0:
        critical_issues.append(
            f"0 valid backward callbacks (need 2-5 with from_pillar > recalls_pillar and source_t - target_t >= {min_gap_s:.0f}s)"
        )

    # 4. Quartile Coverage (Q1..Q4)
    input_quartiles = sorted({_quartile_of_t(f["t"], eff_dur) for f in fact_lookup.values()})
    covered_fids: set[str] = set()
    for p in pillars:
        covered_fids.update(p["key_fact_ids"])
    for sl in slides:
        covered_fids.update(sl["fact_ids"])
    quartiles_covered = sorted({
        _quartile_of_t(fact_lookup[fid]["t"], eff_dur)
        for fid in covered_fids
        if fid in fact_lookup
    })
    missing_quartiles = [q for q in ("Q1", "Q2", "Q3", "Q4") if q not in quartiles_covered]
    if len(input_quartiles) >= 3 and len(quartiles_covered) < 3:
        critical_issues.append(
            f"Weak quartile coverage: only {quartiles_covered} covered (missing {missing_quartiles})"
        )
    elif missing_quartiles and len(input_quartiles) == 4:
        issues.append(f"Missing quartile(s) in pillar citations: {missing_quartiles}")

    if fact_lookup and not covered_fids:
        critical_issues.append("Zero valid fact_ids referenced across pillars and slides")

    report = {
        "valid": len(critical_issues) == 0,
        "pillar_count": len(pillars),
        "slide_count": len(slides),
        "valid_callbacks": len(valid_callbacks),
        "dropped_callbacks": len(dropped_callbacks),
        "min_callback_gap_s": round(min_gap_s, 1),
        "quartiles_covered": quartiles_covered,
        "quartile_coverage_count": len(quartiles_covered),
        "missing_quartiles": missing_quartiles,
        "critical_issues": critical_issues,
        "issues": issues,
        "repairs": repairs,
    }

    repaired: dict[str, Any] = {
        "schema_version": 1,
        "video_title": eff_title,
        "duration_s": round(eff_dur, 2),
        "narrative_mode": narrative_mode,
        "episode_premise": _clean_str(bp.get("episode_premise") or f"A deep-dive podcast unpacking {eff_title}.", max_chars=320),
        "cold_open_hook": _clean_str(bp.get("cold_open_hook") or f"What is the real breakthrough behind {eff_title}?", max_chars=280),
        "pillars": pillars,
        "callbacks": valid_callbacks,
        "recap_takeaways": recap_takeaways,
        "slides": slides,
        "validation_report": report,
    }
    return repaired, report


# ==============================================================================
# Step 3: Central Architect (`claude-opus-5-5`, effort="low", timeout_s=150.0)
# ==============================================================================

def _load_compact_ledger_summary(session_dir: Path | str | None) -> str:
    if not session_dir:
        return ""
    ledger_path = Path(session_dir) / "ledger.json"
    if not ledger_path.is_file():
        return ""
    try:
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""

    facts = data.get("facts") if isinstance(data.get("facts"), list) else []
    if not facts:
        return ""

    tier = str(data.get("tier") or "")
    comp_groups = _safe_int(data.get("comparable_groups"), 0)
    lines = [
        f"Verified Numeric Ledger (tier={tier or 'unknown'}, admissible={len(facts)}, comparable_groups={comp_groups}):"
    ]
    for f in facts[:28]:
        if not isinstance(f, dict):
            continue
        disp = _clean_str(f.get("display_text") or f.get("raw_text") or "", max_chars=48)
        ent = _clean_str(f.get("entity") or f.get("metric") or "", max_chars=48)
        ctx = _clean_str(f.get("context") or f.get("sentence") or "", max_chars=90)
        t_s = _safe_float(f.get("t_s"), 0.0)
        if not disp:
            continue
        lines.append(f"  - [{_fmt_ts(t_s)}] {disp} ({ent or 'metric'}): {ctx}")
    return "\n".join(lines)


def _format_understandings_for_architect(understandings: list[dict[str, Any]], duration_s: float) -> str:
    blocks: list[str] = []
    for u in understandings:
        if not isinstance(u, dict):
            continue
        seg_id = str(u.get("seg_id") or "")
        ch_title = _clean_str(u.get("chapter_title") or "")
        s_t = _safe_float(u.get("start_s"), 0.0)
        e_t = _safe_float(u.get("end_s"), s_t)
        q_tag = _quartile_of_t((s_t + e_t) / 2.0, duration_s)
        role = str(u.get("segment_role") or "")
        summary = _clean_str(u.get("summary") or "", max_chars=420)
        entities = ", ".join((u.get("entities") or [])[:10])
        tensions = "; ".join((u.get("tensions") or [])[:4])
        quotes = " | ".join(f'"{q}"' for q in (u.get("notable_quotes") or [])[:2])

        lines = [
            f"### {seg_id} [{_fmt_ts(s_t)}-{_fmt_ts(e_t)} | {s_t:.0f}s-{e_t:.0f}s | {q_tag}] "
            f"({ch_title or 'Chapter'} · role={role})",
            f"Summary: {summary}",
        ]
        if entities:
            lines.append(f"Entities: {entities}")
        facts = u.get("atomic_facts") or []
        if facts:
            lines.append("Facts:")
            for f in facts[:10]:
                if not isinstance(f, dict):
                    continue
                fid = f.get("fact_id")
                t_val = _safe_float(f.get("t"), s_t)
                sal = _safe_int(f.get("salience"), 3)
                nums = f.get("numbers") or []
                num_str = f" [nums: {', '.join(nums)}]" if nums else ""
                lines.append(f"  - {fid} (t={t_val:.1f}s, sal={sal}): {f.get('claim')}{num_str}")
        visuals = u.get("visual_highlights") or []
        if visuals:
            lines.append("Visuals:")
            for v in visuals[:5]:
                if not isinstance(v, dict):
                    continue
                vt = _safe_float(v.get("t"), s_t)
                lines.append(f"  - [t={vt:.1f}s] {v.get('description')}")
        if tensions:
            lines.append(f"Tensions: {tensions}")
        if quotes:
            lines.append(f"Quotes: {quotes}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _build_architect_prompt(
    video_title: str,
    duration_s: float,
    understandings: list[dict[str, Any]],
    ledger_summary: str,
    retry_feedback: list[str] | None = None,
) -> tuple[str, str]:
    default_mode = "causal_arc" if duration_s < 2700.0 else "thematic_weave"
    min_gap_s = _min_callback_gap_s(duration_s)

    if duration_s < 2700.0:
        pillar_hint = "3-4 tight thematic pillars"
    elif duration_s <= 7200.0:
        pillar_hint = "4-6 rich thematic pillars"
    else:
        pillar_hint = "5-7 major thematic pillars"

    system_prompt = (
        "You are the Central Podcast & Presentation Architect for an acclaimed narrated "
        "podcast-video briefing studio. You synthesize an entire 15m-4h video into a cohesive "
        "episode blueprint with dynamic thematic pillars, non-linear callbacks, and a unified "
        "Single-Slide-Ownership deck (V00 Cover + V01..V0K 1 per pillar + V_recap Recap). "
        "Output crisp English only. Every fact_id MUST come verbatim from the provided segment facts."
    )

    feedback_block = ""
    if retry_feedback:
        bullets = "\n".join(f"  * {msg}" for msg in retry_feedback)
        feedback_block = (
            "\nCRITICAL REVISION FEEDBACK (FIX ALL OF THESE IN THIS RETRY):\n"
            f"{bullets}\n"
        )

    ledger_block = f"\n=== COMPACT NUMERIC LEDGER (CROSS-CHECK NUMBERS) ===\n{ledger_summary}\n" if ledger_summary else ""
    map_block = _format_understandings_for_architect(understandings, duration_s)

    prompt = (
        f"VIDEO TITLE: {video_title}\n"
        f"TOTAL DURATION: {_fmt_ts(duration_s)} ({duration_s:.1f} seconds)\n"
        f"RECOMMENDED NARRATIVE MODE: {default_mode} (you may override if the content strongly fits the other)\n"
        f"SUGGESTED PILLAR COUNT: {pillar_hint} (strictly between 3 and 7 pillars — choose the natural count!)\n"
        f"MINIMUM CALLBACK TIME GAP: {min_gap_s:.0f} seconds (source_t - target_t >= {min_gap_s:.0f}s)\n"
        f"{feedback_block}\n"
        "ARCHITECTURAL REQUIREMENTS:\n"
        "1. DYNAMIC PILLARS (3 to 7): Group the entire video into natural thematic pillars (P1..PK) "
        "covering ALL 4 temporal quartiles (Q1, Q2, Q3, Q4) so late breakthroughs are never neglected.\n"
        "   - Every pillar gets `slide_slot_id`: V01 for P1, V02 for P2, ..., V0K for PK.\n"
        "   - Cite ONLY exact `fact_id` strings from the segment facts below (e.g. `S01_F02`).\n"
        "   - Include 2-3 sharp `discussion_angles` for Maya (enthusiastic host) and Liam (analytical host).\n"
        "2. NON-LINEAR CALLBACKS (2 to 5): Emit 2-5 genuinely insightful callbacks in `callbacks[]`:\n"
        "   - `from_pillar` MUST come strictly AFTER `recalls_pillar` in `pillars[]` order (e.g. from P4 recalling P1).\n"
        "   - `source_fact_id` MUST be a valid fact from the LATER moment (timestamp `source_t`).\n"
        "   - `target_fact_id` MUST be a valid fact from the EARLIER moment (timestamp `target_t`).\n"
        f"   - STRICTLY enforce `source_t - target_t >= {min_gap_s:.0f}` seconds!\n"
        "3. SINGLE SLIDE OWNERSHIP (`slides[]`): Emit EXACTLY `K + 2` slides in order:\n"
        "   - `V00` (`pillar_id: COVER`, `archetype: concept_slide`)\n"
        "   - `V01` .. `V0K` (one slide per pillar `P1` .. `PK`)\n"
        "   - `V_recap` (`pillar_id: RECAP`, `archetype: concept_slide`)\n"
        "   - Choose diverse archetypes across pillars:\n"
        "     * `data_chart`: ONLY when a pillar has 2-6 verified numeric comparisons or ordered stages; "
        "populate `chart_spec` (`bar` | `comparison_grid` | `process_ladder`) with exact verified `rows`.\n"
        "     * `keyframe_spotlight`: When a pillar centers on a visual demo, diagram, slide, or stage reveal; "
        "set `frame_ts` to the exact timestamp `t` (seconds) from `Visuals:`.\n"
        "     * `concept_slide`: For conceptual/narrative pillars, cover, and recap (set `chart_spec.rows` to `[]`).\n"
        "   - Editorial craft: crisp newspaper-style headlines (4-10 words), concise bullets (<= 14 words), "
        "ZERO raw timestamps in headlines/bullets, ZERO cliché kickers like 'HERO' or 'KEY STAT'.\n"
        f"{ledger_block}\n"
        "=== ALL SEGMENT UNDERSTANDINGS (100% OF VIDEO) ===\n"
        f"{map_block}\n"
    )
    return system_prompt, prompt


def _build_deterministic_fallback_blueprint(
    understandings: list[dict[str, Any]],
    video_title: str,
    duration_s: float,
) -> dict[str, Any]:
    """Guaranteed non-crashing deterministic blueprint if the Architect LLM is unavailable."""
    n = len(understandings)
    target_k = max(1, min(5, max(3, math.ceil(n / 3)))) if n >= 3 else max(1, n)
    chunk_size = max(1, math.ceil(n / target_k))

    pillars: list[dict[str, Any]] = []
    slides: list[dict[str, Any]] = []
    all_fact_ids: list[str] = []

    for i in range(0, n, chunk_size):
        group = understandings[i : i + chunk_size]
        if not group:
            continue
        p_idx = len(pillars) + 1
        pid = f"P{p_idx}"
        slot_id = f"V{p_idx:02d}"
        title = _clean_str(group[0].get("chapter_title") or f"Key Theme {p_idx}", max_chars=70)
        thesis = _clean_str(group[0].get("summary") or f"Exploring {title}.", max_chars=220)
        seg_ids = [str(u.get("seg_id") or "") for u in group if u.get("seg_id")]
        fids: list[str] = []
        bullets: list[str] = []
        vis_ts = _safe_float(group[0].get("start_s"), 0.0)
        for u in group:
            for v in (u.get("visual_highlights") or [])[:1]:
                if isinstance(v, dict) and v.get("t") is not None:
                    vis_ts = _safe_float(v.get("t"), vis_ts)
                    break
            for f in (u.get("atomic_facts") or [])[:2]:
                if isinstance(f, dict) and f.get("fact_id"):
                    fids.append(str(f["fact_id"]))
                    all_fact_ids.append(str(f["fact_id"]))
                    if len(bullets) < 3:
                        bullets.append(_clean_str(f.get("claim") or "", max_chars=100))

        pillars.append({
            "pillar_id": pid,
            "title": title,
            "thesis": thesis,
            "slide_slot_id": slot_id,
            "source_seg_ids": seg_ids,
            "key_fact_ids": fids,
            "discussion_angles": [
                f"Why does {title} matter to viewers?",
                "What evidence or tradeoffs back this up?",
            ],
            "visual_moment_ts": round(vis_ts, 2),
        })
        slides.append({
            "slot_id": slot_id,
            "pillar_id": pid,
            "archetype": "concept_slide",
            "kicker": f"THEME {p_idx}",
            "headline": title,
            "subtitle": thesis[:140],
            "bullets": bullets or [thesis[:100]],
            "fact_ids": fids[:4],
            "frame_ts": round(vis_ts, 2),
            "chart_spec": {"kind": "bar", "title": "", "subtitle": "", "rows": []},
        })

    # Synthesize valid backward callbacks if fact timestamps allow
    fact_lookup = _build_fact_lookup(understandings)
    min_gap = _min_callback_gap_s(duration_s)
    callbacks: list[dict[str, Any]] = []
    if len(pillars) >= 2:
        for later_i in range(len(pillars) - 1, 0, -1):
            later_p = pillars[later_i]
            earlier_p = pillars[0]
            if not later_p["key_fact_ids"] or not earlier_p["key_fact_ids"]:
                continue
            src_fid = later_p["key_fact_ids"][-1]
            tgt_fid = earlier_p["key_fact_ids"][0]
            if src_fid in fact_lookup and tgt_fid in fact_lookup:
                if fact_lookup[src_fid]["t"] - fact_lookup[tgt_fid]["t"] >= min_gap:
                    callbacks.append({
                        "cb_id": f"CB{len(callbacks) + 1:02d}",
                        "from_pillar": later_p["pillar_id"],
                        "recalls_pillar": earlier_p["pillar_id"],
                        "source_fact_id": src_fid,
                        "target_fact_id": tgt_fid,
                        "bridge_idea": f"Ties {later_p['title']} back to the foundation set in {earlier_p['title']}.",
                    })
            if len(callbacks) >= 2:
                break

    raw_bp = {
        "video_title": video_title,
        "duration_s": duration_s,
        "narrative_mode": "causal_arc" if duration_s < 2700.0 else "thematic_weave",
        "episode_premise": f"Maya and Liam break down the core insights from {video_title}.",
        "cold_open_hook": f"What actually makes {video_title} worth paying attention to?",
        "pillars": pillars,
        "callbacks": callbacks,
        "recap_takeaways": [p["title"] for p in pillars[:3]],
        "slides": [
            {
                "slot_id": "V00",
                "pillar_id": "COVER",
                "archetype": "concept_slide",
                "kicker": "PODCAST BRIEFING",
                "headline": video_title[:80],
                "subtitle": f"Key themes and verified takeaways across {_fmt_ts(duration_s)}.",
                "bullets": [p["title"] for p in pillars[:3]],
                "fact_ids": all_fact_ids[:3],
                "frame_ts": 0.0,
                "chart_spec": {"kind": "bar", "title": "", "subtitle": "", "rows": []},
            },
            *slides,
            {
                "slot_id": "V_recap",
                "pillar_id": "RECAP",
                "archetype": "concept_slide",
                "kicker": "SYNTHESIS",
                "headline": "What Connects Everything",
                "subtitle": "The big takeaways to remember after listening.",
                "bullets": [p["title"] for p in pillars[:4]],
                "fact_ids": all_fact_ids[-4:],
                "frame_ts": 0.0,
                "chart_spec": {"kind": "bar", "title": "", "subtitle": "", "rows": []},
            },
        ],
    }
    validated, _ = validate_blueprint(raw_bp, understandings, duration_s=duration_s, video_title=video_title)
    validated["is_fallback"] = True
    return validated


def build_podcast_blueprint(
    session_dir: Path | str,
    segments_doc: dict[str, Any],
    understandings: list[dict[str, Any]],
    out_dir: Path | str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Run the Central Architect (`claude-opus-5-5`, `effort="low"`, `timeout_s=150.0`)
    to synthesize ALL leaf understandings into `blueprint.json`, verified by `validate_blueprint`.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_path = out_path / "blueprint.json"

    video_title = _clean_str(
        (segments_doc or {}).get("video_title")
        or (segments_doc or {}).get("slug")
        or "Podcast Briefing"
    )
    duration_s = _safe_float((segments_doc or {}).get("duration_s"), 0.0)
    if duration_s <= 0.0:
        duration_s = max(
            (_safe_float(u.get("end_s"), 0.0) for u in (understandings or []) if isinstance(u, dict)),
            default=0.0,
        )

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and not cached.get("is_fallback")
                and isinstance(cached.get("pillars"), list)
                and len(cached["pillars"]) >= 1
                and isinstance(cached.get("slides"), list)
                and len(cached["slides"]) >= 3
            ):
                _llm_trace(
                    f"[podcast_architect:blueprint] Reused cached blueprint.json "
                    f"({len(cached['pillars'])} pillars, {len(cached.get('callbacks') or [])} callbacks)"
                )
                return cached
        except Exception:
            pass

    if not understandings:
        fb = _build_deterministic_fallback_blueprint([], video_title, duration_s)
        _atomic_write_json(cache_path, fb)
        return fb

    ledger_summary = _load_compact_ledger_summary(session_dir)

    best_blueprint: dict[str, Any] | None = None
    best_score = -1
    retry_feedback: list[str] | None = None

    for attempt in range(2):
        system_prompt, prompt = _build_architect_prompt(
            video_title=video_title,
            duration_s=duration_s,
            understandings=understandings,
            ledger_summary=ledger_summary,
            retry_feedback=retry_feedback,
        )
        _llm_trace(
            f"[podcast_architect:blueprint] Attempt {attempt + 1}/2 "
            f"(model={ARCHITECT_MODEL}, effort={DEFAULT_EFFORT}, segments={len(understandings)})"
        )
        try:
            resp = query_claude_sdk_json(
                prompt=prompt,
                schema=ARCHITECT_BLUEPRINT_SCHEMA,
                system_prompt=system_prompt,
                effort=DEFAULT_EFFORT,
                model=ARCHITECT_MODEL,
                timeout_s=ARCHITECT_TIMEOUT_S,
            )
            raw_res = resp.get("result") if isinstance(resp, dict) else None
            if not isinstance(raw_res, dict) or not raw_res:
                raise RuntimeError("Empty Architect blueprint response")

            candidate, report = validate_blueprint(
                raw_res,
                understandings,
                duration_s=duration_s,
                video_title=video_title,
            )
            score = (
                (100 if report["valid"] else 0)
                + report["quartile_coverage_count"] * 10
                + min(5, report["valid_callbacks"]) * 8
                + (15 if 3 <= report["pillar_count"] <= 7 else 0)
            )
            if score > best_score:
                best_score = score
                best_blueprint = candidate

            _llm_trace(
                f"[podcast_architect:blueprint] Attempt {attempt + 1} validated: "
                f"valid={report['valid']} pillars={report['pillar_count']} "
                f"callbacks={report['valid_callbacks']} quartiles={report['quartiles_covered']}"
            )
            if report["valid"]:
                break

            retry_feedback = list(report["critical_issues"]) + list(report["issues"][:4])
        except Exception as exc:
            _llm_trace(
                f"[podcast_architect:blueprint] Attempt {attempt + 1} failed: "
                f"{type(exc).__name__}: {str(exc)[:200]}"
            )
            if attempt == 0:
                retry_feedback = [f"Previous call errored ({type(exc).__name__}); return clean valid JSON strictly following the schema."]

    if best_blueprint is None:
        _llm_trace("[podcast_architect:blueprint] Falling back to deterministic blueprint")
        best_blueprint = _build_deterministic_fallback_blueprint(understandings, video_title, duration_s)

    _atomic_write_json(cache_path, best_blueprint)
    return best_blueprint


__all__ = [
    "ARCHITECT_BLUEPRINT_SCHEMA",
    "ARCHITECT_MODEL",
    "FORBIDDEN_SCHEMA_KEYS",
    "MAP_MODEL",
    "MAP_UNDERSTANDING_SCHEMA",
    "build_podcast_blueprint",
    "run_multimodal_map_workers",
    "validate_blueprint",
]
