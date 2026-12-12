"""Module 2B (Master Plan v7.0): High-Freedom 2-Host Podcast Dialogue Writer.

Responsibilities:
  - Generates natural, lively, factually grounded 2-host podcast dialogue section-by-section
    (`COVER` -> `P1` -> `P2` -> ... -> `PK` -> `RECAP`) using `claude-sonnet-5-5` (`effort="low"`).
  - Locked Hosts:
      * `speaker: "A"` = Maya (Enthusiastic, curious, expressive female host)
      * `speaker: "B"` = Liam (Analytical, grounded, slightly skeptical male host)
  - Passes rolling memory of prior turns (all prior turns or last 14 turns + verbatim
    `spoken_anchors` from earlier pillars) so Maya and Liam can naturally riff, debate,
    interrupt, joke, and callback to exact earlier lines.
  - Enforces Deterministic Slide Sync: `visual_slot_id` is ALWAYS derived from `pillar_id`
    via `slide_of(pillar_id)`, and `callback_ref_pillar_id` / `callback_ref_slot_id` are
    strictly guarded in Python to be backward-only (`idx(callback_ref) < idx(current)`).
  - Runs a lightweight cliché detector and regenerates any section once if it produces
    `0` turns or hits `>= 2` banned podcast clichés.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from studio.claude_sdk_engine import _llm_trace, query_claude_sdk_json

DIALOGUE_MODEL = "claude-sonnet-5-5"
DEFAULT_EFFORT = "low"
SECTION_TIMEOUT_S = 90.0

HOSTS: dict[str, dict[str, str]] = {
    "A": {"name": "Maya", "role": "enthusiastic"},
    "B": {"name": "Liam", "role": "analytical"},
}

SPEECH_ACTS = [
    "hook",
    "explain",
    "question",
    "react",
    "challenge",
    "callback",
    "example",
    "synthesize",
    "joke",
]

# Light cliché detector: matches classic AI podcast slop (straight or curly apostrophes)
CLICHE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("welcome back", re.compile(r"\bwelcome\s+back\b", re.IGNORECASE)),
    ("let's dive deep", re.compile(r"\b(?:let['’]s\s+)?(?:dive\s+deep|dive\s+right\s+in|take\s+a\s+deep\s+dive)\b", re.IGNORECASE)),
    ("let's unpack", re.compile(r"\b(?:let['’]s\s+unpack|unpack\s+(?:this|that|it))\b", re.IGNORECASE)),
    ("that's a great point", re.compile(r"\b(?:that['’]s\s+a\s+|such\s+a\s+)?great\s+point\b", re.IGNORECASE)),
    ("buckle up", re.compile(r"\bbuckle\s+up\b", re.IGNORECASE)),
    ("without further ado", re.compile(r"\bwithout\s+further\s+ado\b", re.IGNORECASE)),
    ("game changer", re.compile(r"\bgame[\s-]+changer\b", re.IGNORECASE)),
    ("in today's episode", re.compile(r"\b(?:in\s+today['’]s\s+episode|on\s+today['’]s\s+(?:episode|show)|welcome\s+to\s+(?:today['’]s\s+)?(?:the\s+)?(?:show|episode|podcast))\b", re.IGNORECASE)),
]

# ==============================================================================
# JSON Schema (STRICTLY ZERO FORBIDDEN KEYS)
# ==============================================================================

SECTION_DIALOGUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["turns", "spoken_anchor"],
    "properties": {
        "turns": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "speaker",
                    "speech_act",
                    "text",
                    "cited_fact_ids",
                    "callback_ref_pillar_id",
                    "source_t_s",
                ],
                "properties": {
                    "speaker": {
                        "type": "string",
                        "enum": ["A", "B"],
                        "description": "A for Maya (enthusiastic female host), B for Liam (analytical male host).",
                    },
                    "speech_act": {
                        "type": "string",
                        "enum": SPEECH_ACTS,
                        "description": "Conversational function of this turn. Use react or challenge for quick interjections.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Natural spoken English dialogue turn (12-38 words, no markdown or stage directions).",
                    },
                    "cited_fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Verified fact_ids referenced in this turn (empty list if purely conversational).",
                    },
                    "callback_ref_pillar_id": {
                        "type": "string",
                        "description": "Earlier pillar ID (e.g. P1) ONLY when explicitly calling back to an earlier pillar; otherwise empty string.",
                    },
                    "source_t_s": {
                        "type": "number",
                        "description": "Approximate source video timestamp in seconds grounding this turn.",
                    },
                },
            },
            "description": "Ordered spoken dialogue turns for this section.",
        },
        "spoken_anchor": {
            "type": "string",
            "description": "One short memorable verbatim phrase from this section that hosts can call back to later.",
        },
    },
}


# ==============================================================================
# Deterministic Helpers (Exported & Directly Unit-Testable)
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


def _clean_str(val: Any, max_chars: int | None = None) -> str:
    txt = re.sub(r"\s+", " ", str(val or "")).strip()
    if max_chars and len(txt) > max_chars:
        txt = txt[: max_chars - 1].rstrip() + "…"
    return txt


def _invoke_progress(progress_cb: Callable | None, done: int, total: int, message: str) -> None:
    if not callable(progress_cb):
        return
    pct = int(round(100.0 * done / max(1, total)))
    try:
        progress_cb(pct, "Writing 2-host dialogue", message)
    except TypeError:
        try:
            progress_cb(message)
        except Exception:
            pass
    except Exception:
        pass


def clean_spoken_text(raw_text: str) -> str:
    """Strip accidental markdown formatting or bracketed stage directions before TTS."""
    txt = str(raw_text or "")
    # Remove bracketed/parenthesized stage cues like [laughs], (chuckles), *sighs*
    txt = re.sub(r"\[(?:laughs?|chuckles?|sighs?|pauses?|beats?|smiles?|nods?|applause)[^\]]*\]", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\((?:laughs?|chuckles?|sighs?|pauses?|beats?|smiles?|nods?)\)", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", txt)
    txt = re.sub(r"_{1,2}([^_]+)_{1,2}", r"\1", txt)
    txt = re.sub(r"`([^`]+)`", r"\1", txt)
    txt = re.sub(r"^\s*(?:Maya|Liam|Host\s*[AB])\s*:\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def detect_cliches(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect banned AI-podcast cliché phrases across a list of turn dicts."""
    hits: list[dict[str, Any]] = []
    for idx, t in enumerate(turns or []):
        text = str(t.get("text") or "") if isinstance(t, dict) else str(t or "")
        for label, pat in CLICHE_PATTERNS:
            for m in pat.finditer(text):
                hits.append({
                    "turn_local_idx": idx,
                    "phrase": label,
                    "match": m.group(0),
                    "snippet": text[:120],
                })
    return hits


def build_slide_slot_map(blueprint: dict[str, Any]) -> tuple[dict[str, str], dict[str, int]]:
    """Build deterministic `(slide_map, pillar_order)` lookup tables from `blueprint`.

    - `slide_map`: `{"COVER": "V00", "P1": "V01", ..., "RECAP": "V_recap"}`
    - `pillar_order`: `{"COVER": 0, "P1": 1, ..., "PK": K, "RECAP": K + 1}`
    """
    slide_map: dict[str, str] = {"COVER": "V00"}
    pillar_order: dict[str, int] = {"COVER": 0}

    pillars = blueprint.get("pillars") if isinstance(blueprint.get("pillars"), list) else []
    for idx, p in enumerate(pillars):
        if not isinstance(p, dict):
            continue
        pid = str(p.get("pillar_id") or f"P{idx + 1}").strip()
        slot_id = str(p.get("slide_slot_id") or f"V{idx + 1:02d}").strip()
        slide_map[pid] = slot_id
        pillar_order[pid] = idx + 1

    # Reconcile against slides[] if slides explicitly define slot_ids
    slides = blueprint.get("slides") if isinstance(blueprint.get("slides"), list) else []
    for sl in slides:
        if not isinstance(sl, dict):
            continue
        pid = str(sl.get("pillar_id") or "").strip()
        slot_id = str(sl.get("slot_id") or "").strip()
        if pid and slot_id:
            slide_map[pid] = slot_id

    if "RECAP" not in slide_map:
        slide_map["RECAP"] = "V_recap"
    pillar_order["RECAP"] = len(pillars) + 1
    return slide_map, pillar_order


def resolve_turn_visual_sync(
    pillar_id: str,
    raw_callback_ref_pillar_id: str | None,
    slide_map: dict[str, str],
    pillar_order: dict[str, int],
) -> tuple[str, str | None, str | None]:
    """Deterministically resolve `(visual_slot_id, callback_ref_pillar_id, callback_ref_slot_id)`.

    - `visual_slot_id` is ALWAYS derived from `pillar_id` via `slide_map`.
    - `callback_ref_pillar_id` is accepted ONLY when it names an earlier substantive pillar
      (`pillar_order[ref] < pillar_order[pillar_id]` and `ref not in ("COVER", "RECAP")`).
    - When valid, `callback_ref_slot_id = slide_map[callback_ref_pillar_id]`; else `(None, None)`.
    """
    cur_pid = str(pillar_id or "COVER").strip()
    visual_slot_id = slide_map.get(cur_pid)
    if not visual_slot_id:
        if cur_pid == "COVER":
            visual_slot_id = "V00"
        elif cur_pid == "RECAP":
            visual_slot_id = "V_recap"
        else:
            visual_slot_id = "V00"

    ref = str(raw_callback_ref_pillar_id or "").strip()
    if (
        ref
        and ref.upper() not in ("NONE", "NULL", "N/A", "COVER", "RECAP")
        and ref in pillar_order
        and cur_pid in pillar_order
        and ref in slide_map
        and pillar_order[ref] < pillar_order[cur_pid]
    ):
        return visual_slot_id, ref, slide_map[ref]

    return visual_slot_id, None, None


# ==============================================================================
# Fact Context & Section Budget Helpers
# ==============================================================================

def _build_fact_index(understandings: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    fact_index: dict[str, dict[str, Any]] = {}
    seg_index: dict[str, dict[str, Any]] = {}
    for u in understandings or []:
        if not isinstance(u, dict):
            continue
        seg_id = str(u.get("seg_id") or "")
        if seg_id:
            seg_index[seg_id] = u
        for f in u.get("atomic_facts") or []:
            if not isinstance(f, dict):
                continue
            fid = str(f.get("fact_id") or "").strip()
            if not fid:
                continue
            fact_index[fid] = {
                "fact_id": fid,
                "seg_id": seg_id,
                "claim": str(f.get("claim") or ""),
                "numbers": list(f.get("numbers") or []),
                "t": _safe_float(f.get("t"), _safe_float(u.get("start_s"), 0.0)),
                "salience": int(f.get("salience") or 3),
            }
    return fact_index, seg_index


def _section_turn_budget(section_kind: str, num_pillars: int) -> tuple[int, int, int]:
    """Return `(min_turns, max_turns, target_words)` calibrated to ~3.5-5.5 min (~600-900 words)."""
    if section_kind == "COVER":
        return (4, 5, 90)
    if section_kind == "RECAP":
        return (4, 5, 95)

    # Pillar budget scales dynamically with K in [3..7]
    k = max(1, num_pillars)
    if k <= 3:
        return (6, 8, 175)
    if k == 4:
        return (5, 7, 145)
    if k == 5:
        return (5, 6, 125)
    if k == 6:
        return (4, 5, 105)
    return (4, 5, 95)


def _format_rolling_memory(
    prior_turns: list[dict[str, Any]],
    spoken_anchors: list[dict[str, str]],
) -> str:
    parts: list[str] = []
    if spoken_anchors:
        anchor_lines = [
            f"  - [{a['pillar_id']} · {a['title']}]: \"{a['anchor']}\""
            for a in spoken_anchors
            if a.get("anchor")
        ]
        if anchor_lines:
            parts.append("EARLIER SPOKEN ANCHORS (exact lines hosts already said — great for natural callbacks):\n" + "\n".join(anchor_lines))

    if prior_turns:
        window = prior_turns[-14:]
        prefix = (
            f"PRIOR TRANSCRIPT (last {len(window)} of {len(prior_turns)} turns so far — continue seamlessly, do NOT re-introduce hosts):"
            if len(prior_turns) > 14
            else f"FULL PRIOR TRANSCRIPT ({len(window)} turns so far — continue seamlessly):"
        )
        t_lines = [
            f"  [{t['pillar_id']}] {t['speaker_name']} ({t['speaker']}): {t['text']}"
            for t in window
        ]
        parts.append(prefix + "\n" + "\n".join(t_lines))

    return "\n\n".join(parts)


def _gather_pillar_grounding(
    pillar: dict[str, Any],
    slide: dict[str, Any] | None,
    callbacks_here: list[dict[str, Any]],
    fact_index: dict[str, dict[str, Any]],
    seg_index: dict[str, dict[str, Any]],
) -> str:
    seen_fids: set[str] = set()
    facts_to_show: list[dict[str, Any]] = []

    def _add_fid(fid: str) -> None:
        if fid in fact_index and fid not in seen_fids:
            seen_fids.add(fid)
            facts_to_show.append(fact_index[fid])

    for fid in pillar.get("key_fact_ids") or []:
        _add_fid(str(fid))
    if isinstance(slide, dict):
        for fid in slide.get("fact_ids") or []:
            _add_fid(str(fid))
    for cb in callbacks_here:
        _add_fid(str(cb.get("source_fact_id") or ""))
        _add_fid(str(cb.get("target_fact_id") or ""))

    visuals: list[str] = []
    quotes: list[str] = []
    tensions: list[str] = []
    for sid in pillar.get("source_seg_ids") or []:
        u = seg_index.get(str(sid))
        if not u:
            continue
        for f in (u.get("atomic_facts") or [])[:5]:
            if isinstance(f, dict) and f.get("fact_id") and len(facts_to_show) < 12:
                _add_fid(str(f["fact_id"]))
        for v in (u.get("visual_highlights") or [])[:3]:
            if isinstance(v, dict) and v.get("description"):
                visuals.append(f"[t={_safe_float(v.get('t'), 0.0):.0f}s] {v['description']}")
        for q in (u.get("notable_quotes") or [])[:2]:
            quotes.append(str(q))
        for tn in (u.get("tensions") or [])[:2]:
            tensions.append(str(tn))

    lines: list[str] = []
    if facts_to_show:
        lines.append("VERIFIED FACTS (cite exact `fact_id` in `cited_fact_ids`; NEVER invent numbers):")
        for f in facts_to_show[:12]:
            nums = f" [nums: {', '.join(f['numbers'])}]" if f.get("numbers") else ""
            lines.append(f"  - {f['fact_id']} (t={f['t']:.1f}s): {f['claim']}{nums}")
    if visuals:
        lines.append("ON-SCREEN VISUALS/DEMOS:\n" + "\n".join(f"  - {v}" for v in visuals[:4]))
    if tensions:
        lines.append("TENSIONS / TRADEOFFS:\n" + "\n".join(f"  - {t}" for t in tensions[:3]))
    if quotes:
        lines.append("NOTABLE SPEAKER QUOTES:\n" + "\n".join(f'  - "{q}"' for q in quotes[:3]))
    if isinstance(slide, dict):
        lines.append(
            f"SLIDE ON SCREEN ({slide.get('slot_id')} · {slide.get('archetype')}): "
            f"{slide.get('headline')} — {slide.get('subtitle')}"
        )
        chart_rows = (slide.get("chart_spec") or {}).get("rows") or []
        if slide.get("archetype") == "data_chart" and chart_rows:
            row_str = "; ".join(f"{r.get('label')}: {r.get('display')}" for r in chart_rows)
            lines.append(f"CHART DATA ON SCREEN: {row_str}")
    return "\n".join(lines)


# ==============================================================================
# Section Prompt Builder & Generator
# ==============================================================================

def _build_section_prompt(
    *,
    section_id: str,
    section_title: str,
    blueprint: dict[str, Any],
    pillar: dict[str, Any] | None,
    slide: dict[str, Any] | None,
    callbacks_here: list[dict[str, Any]],
    earlier_pillars: list[dict[str, Any]],
    prior_turns: list[dict[str, Any]],
    spoken_anchors: list[dict[str, str]],
    fact_index: dict[str, dict[str, Any]],
    seg_index: dict[str, dict[str, Any]],
    num_pillars: int,
    cliche_retry_feedback: list[str] | None = None,
) -> tuple[str, str]:
    min_t, max_t, target_words = _section_turn_budget(
        section_id if section_id in ("COVER", "RECAP") else "PILLAR",
        num_pillars,
    )
    video_title = str(blueprint.get("video_title") or "this video")

    system_prompt = (
        "You are writing a razor-sharp, unscripted-feeling 2-host English podcast conversation "
        "between Maya (Host A) and Liam (Host B) synced to visual briefing slides.\n"
        "- Maya (A): Enthusiastic, curious, expressive female host. Asks the exact sharp question "
        "a smart listener is thinking, reacts genuinely, brings energy, spots surprising links, "
        "and sparks callbacks to earlier moments.\n"
        "- Liam (B): Analytical, grounded, slightly skeptical male host. Cites exact verified "
        "facts and numbers, cuts through hype, explains the real mechanism or tradeoff, and "
        "playfully pushes back when something sounds too good to be true.\n"
        "STYLE RULES:\n"
        "- High creative freedom: natural riffs, light humor, quick interruptions ('Wait—', 'Hold on,', 'Whoa,'), "
        "genuine pushback, expressive spoken punctuation (em-dashes, short punchy questions, natural exclamations "
        "that sound vivid when read aloud by TTS), and conversational callbacks to exact phrases said earlier.\n"
        "- SPECIFICITY & CLARITY (CRITICAL):\n"
        "  * NEVER anonymize named people, companies, or products ('A CEO steps down' -> 'Shantanu Narayen steps down at Adobe'). "
        "Name the actual person/product right in Turn 1!\n"
        "  * Briefly introduce demo presenters with 2-3 words on first mention (e.g. 'designer Elise', 'video creator Lucy') "
        "so a listener who never watched the video immediately knows who they are.\n"
        "  * Preserve exact verb tense and product status ('bringing native MCP support', 'in private beta' — NEVER overclaim "
        "an announced feature as 'already live everywhere').\n"
        "  * Keep ONE consistent canonical spelling for every proper noun across the entire episode.\n"
        "- Keep EVERY turn crisp and spoken: 12-38 words per turn. NEVER write lecture walls.\n"
        "- Balance Maya and Liam roughly 50/50 in word count, alternating naturally.\n"
        "- Use `speech_act: \"react\"` or `\"challenge\"` when a host jumps in quickly.\n"
        "- Zero markdown (*, _, #), zero stage cues like [laughs], zero robotic clichés "
        "(NEVER say 'welcome back', 'let's dive deep', 'let's unpack', 'that's a great point', "
        "'buckle up', 'without further ado', 'game changer', or 'in today's episode').\n"
        "- Factually grounded: NEVER invent numbers, stats, or quotes, and cite every fact_id you use."
    )

    memory_block = _format_rolling_memory(prior_turns, spoken_anchors)
    retry_block = ""
    if cliche_retry_feedback:
        retry_block = (
            "\nRETRY CORRECTION REQUIRED:\n"
            + "\n".join(f"  * {msg}" for msg in cliche_retry_feedback)
            + "\nRewrite this section completely fresh with zero banned phrases.\n"
        )

    earlier_list = ", ".join(f"{ep['pillar_id']} ({ep['title']})" for ep in earlier_pillars) or "None yet"

    if section_id == "COVER":
        top_facts = sorted(fact_index.values(), key=lambda f: (-f["salience"], f["t"]))[:5]
        facts_str = "\n".join(
            f"  - {f['fact_id']} (t={f['t']:.1f}s): {f['claim']}" for f in top_facts
        )
        section_brief = (
            f"SECTION: COVER (Cold Open Hook) for \"{video_title}\"\n"
            f"EPISODE PREMISE: {blueprint.get('episode_premise')}\n"
            f"COLD OPEN HOOK: {blueprint.get('cold_open_hook')}\n"
            f"UPCOMING THEMES: {', '.join(p.get('title', '') for p in (blueprint.get('pillars') or []))}\n"
            f"KEY ANCHOR FACTS:\n{facts_str}\n"
            "GOAL: Open IMMEDIATELY in-media-res with the hook contradiction, surprising number, or big question! "
            "No stiff radio intro. Set `callback_ref_pillar_id` to empty string \"\" on all COVER turns."
        )
    elif section_id == "RECAP":
        takeaways = "\n".join(f"  - {t}" for t in (blueprint.get("recap_takeaways") or []))
        top_facts = sorted(fact_index.values(), key=lambda f: (-f["salience"], -f["t"]))[:6]
        facts_str = "\n".join(
            f"  - {f['fact_id']} (t={f['t']:.1f}s): {f['claim']}" for f in top_facts
        )
        section_brief = (
            f"SECTION: RECAP (Closing Synthesis) for \"{video_title}\"\n"
            f"EARLIER PILLARS YOU MAY CALL BACK TO: {earlier_list}\n"
            f"CORE TAKEAWAYS:\n{takeaways}\n"
            f"KEY VERIFIED FACTS:\n{facts_str}\n"
            "GOAL: Synthesize the biggest takeaway that connects the whole episode. Feel free to "
            "callback once to an earlier pillar (tag `callback_ref_pillar_id` with e.g. \"P1\") "
            "and end on a sharp, memorable final line without cheesy sign-offs."
        )
    else:
        assert pillar is not None
        grounding = _gather_pillar_grounding(pillar, slide, callbacks_here, fact_index, seg_index)
        angles = "\n".join(f"  - {a}" for a in (pillar.get("discussion_angles") or []))
        cb_block = ""
        if callbacks_here:
            cb_lines = []
            for cb in callbacks_here:
                tgt_fact = fact_index.get(str(cb.get("target_fact_id") or ""))
                tgt_txt = f" — \"{tgt_fact['claim']}\"" if tgt_fact else ""
                cb_lines.append(
                    f"  - MUST WEAVE CALLBACK to earlier pillar `{cb['recalls_pillar']}`: "
                    f"{cb['bridge_idea']} (trigger `{cb['source_fact_id']}` -> recalls `{cb['target_fact_id']}`{tgt_txt}). "
                    f"On the exact turn where the host makes this callback, set `callback_ref_pillar_id` = \"{cb['recalls_pillar']}\" "
                    "and `speech_act` = \"callback\"!"
                )
            cb_block = "SCHEDULED NON-LINEAR CALLBACKS FOR THIS PILLAR:\n" + "\n".join(cb_lines) + "\n"

        section_brief = (
            f"SECTION: {section_id} — \"{section_title}\"\n"
            f"PILLAR THESIS: {pillar.get('thesis')}\n"
            f"EARLIER PILLARS AVAILABLE FOR BACKWARD CALLBACKS: {earlier_list}\n"
            f"DISCUSSION ANGLES:\n{angles}\n"
            f"{cb_block}"
            f"{grounding}\n"
            "GOAL: Have Maya & Liam unpack this pillar through lively back-and-forth, citing verified "
            "numbers/visuals naturally and debating the real tension. Only set `callback_ref_pillar_id` "
            "to an EARLIER pillar ID (from the list above) on turns that explicitly recall it; otherwise \"\"."
        )

    prompt = (
        f"TARGET FOR THIS SECTION: {min_t}-{max_t} punchy turns (~{target_words} words total; 12-38 words per turn).\n"
        f"{retry_block}\n"
        f"{section_brief}\n"
    )
    if memory_block:
        prompt += f"\n=== ROLLING CONVERSATION MEMORY ===\n{memory_block}\n"

    return system_prompt, prompt


def _normalize_section_turns(
    raw_turns: list[Any],
    *,
    section_id: str,
    slide_map: dict[str, str],
    pillar_order: dict[str, int],
    fact_index: dict[str, dict[str, Any]],
    default_t_s: float,
    callbacks_here: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in raw_turns or []:
        if not isinstance(item, dict):
            continue
        text = clean_spoken_text(str(item.get("text") or ""))
        if not text:
            continue
        speaker = str(item.get("speaker") or "A").strip().upper()
        if speaker not in ("A", "B"):
            speaker = "A" if len(normalized) % 2 == 0 else "B"
        speaker_name = HOSTS[speaker]["name"]

        speech_act = str(item.get("speech_act") or "explain").strip().lower()
        if speech_act not in SPEECH_ACTS:
            speech_act = "explain"

        raw_fids = item.get("cited_fact_ids") if isinstance(item.get("cited_fact_ids"), list) else []
        cited_fids: list[str] = []
        seen_f: set[str] = set()
        for fid in raw_fids:
            s_fid = str(fid or "").strip()
            if s_fid in fact_index and s_fid not in seen_f:
                seen_f.add(s_fid)
                cited_fids.append(s_fid)

        visual_slot_id, cb_pillar, cb_slot = resolve_turn_visual_sync(
            section_id,
            item.get("callback_ref_pillar_id"),
            slide_map,
            pillar_order,
        )

        if cited_fids:
            source_t_s = round(fact_index[cited_fids[0]]["t"], 2)
        else:
            raw_t = _safe_float(item.get("source_t_s"), default_t_s)
            source_t_s = round(max(0.0, raw_t), 2)

        normalized.append({
            "pillar_id": section_id,
            "visual_slot_id": visual_slot_id,
            "callback_ref_pillar_id": cb_pillar,
            "callback_ref_slot_id": cb_slot,
            "speaker": speaker,
            "speaker_name": speaker_name,
            "speech_act": speech_act,
            "text": text,
            "cited_fact_ids": cited_fids,
            "source_t_s": source_t_s,
        })

    # If a scheduled callback's target_fact_id was cited on a turn but callback_ref_pillar_id was left blank,
    # deterministically link it ONLY if strictly backward.
    if callbacks_here and normalized:
        has_cb = any(t["callback_ref_pillar_id"] is not None for t in normalized)
        if not has_cb:
            for cb in callbacks_here:
                recalls_p = str(cb.get("recalls_pillar") or "")
                tgt_fid = str(cb.get("target_fact_id") or "")
                src_fid = str(cb.get("source_fact_id") or "")
                for t in normalized:
                    if tgt_fid in t["cited_fact_ids"] or src_fid in t["cited_fact_ids"] or t["speech_act"] == "callback":
                        v_slot, cb_p, cb_s = resolve_turn_visual_sync(
                            section_id, recalls_p, slide_map, pillar_order
                        )
                        if cb_p and cb_s:
                            t["visual_slot_id"] = v_slot
                            t["callback_ref_pillar_id"] = cb_p
                            t["callback_ref_slot_id"] = cb_s
                            break

    return normalized


def _build_fallback_section_turns(
    *,
    section_id: str,
    section_title: str,
    blueprint: dict[str, Any],
    pillar: dict[str, Any] | None,
    callbacks_here: list[dict[str, Any]],
    slide_map: dict[str, str],
    pillar_order: dict[str, int],
    fact_index: dict[str, dict[str, Any]],
    default_t_s: float,
) -> list[dict[str, Any]]:
    """Deterministic grounded fallback turns if a section LLM call fails completely."""
    v_slot, _, _ = resolve_turn_visual_sync(section_id, None, slide_map, pillar_order)
    video_title = str(blueprint.get("video_title") or "this session")

    if section_id == "COVER":
        hook = _clean_str(blueprint.get("cold_open_hook") or f"What makes {video_title} worth watching closely?", max_chars=180)
        premise = _clean_str(blueprint.get("episode_premise") or f"There is a surprisingly clear structure underneath {video_title}.", max_chars=180)
        raw = [
            {"speaker": "A", "speech_act": "hook", "text": hook, "cited_fact_ids": [], "callback_ref_pillar_id": "", "source_t_s": default_t_s},
            {"speaker": "B", "speech_act": "explain", "text": premise, "cited_fact_ids": [], "callback_ref_pillar_id": "", "source_t_s": default_t_s},
        ]
    elif section_id == "RECAP":
        takeaways = blueprint.get("recap_takeaways") or [f"The core lessons from {video_title} fit together tightly."]
        first_p = (blueprint.get("pillars") or [{}])[0].get("pillar_id") or ""
        raw = [
            {
                "speaker": "A",
                "speech_act": "synthesize",
                "text": f"Stepping back from all of this, the biggest thread for me is: {takeaways[0]}",
                "cited_fact_ids": [],
                "callback_ref_pillar_id": first_p,
                "source_t_s": default_t_s,
            },
            {
                "speaker": "B",
                "speech_act": "explain",
                "text": takeaways[1] if len(takeaways) > 1 else "And once you see the data behind each piece, the whole narrative clicks.",
                "cited_fact_ids": [],
                "callback_ref_pillar_id": "",
                "source_t_s": default_t_s,
            },
        ]
    else:
        assert pillar is not None
        fids = [fid for fid in (pillar.get("key_fact_ids") or []) if fid in fact_index][:2]
        claim_txt = fact_index[fids[0]]["claim"] if fids else (pillar.get("thesis") or section_title)
        cb = callbacks_here[0] if callbacks_here else None
        raw = [
            {
                "speaker": "A",
                "speech_act": "question",
                "text": f"Okay, let's look at {section_title} — what actually surprised you most here, Liam?",
                "cited_fact_ids": [],
                "callback_ref_pillar_id": "",
                "source_t_s": default_t_s,
            },
            {
                "speaker": "B",
                "speech_act": "callback" if cb else "explain",
                "text": (
                    f"{claim_txt} And notice how that connects right back to {cb['recalls_pillar']}: {cb['bridge_idea']}"
                    if cb
                    else claim_txt
                ),
                "cited_fact_ids": fids[:1],
                "callback_ref_pillar_id": cb["recalls_pillar"] if cb else "",
                "source_t_s": fact_index[fids[0]]["t"] if fids else default_t_s,
            },
        ]

    turns = _normalize_section_turns(
        raw,
        section_id=section_id,
        slide_map=slide_map,
        pillar_order=pillar_order,
        fact_index=fact_index,
        default_t_s=default_t_s,
        callbacks_here=callbacks_here,
    )
    for t in turns:
        t["visual_slot_id"] = v_slot
    return turns


def _generate_one_section(
    *,
    section_id: str,
    section_title: str,
    blueprint: dict[str, Any],
    pillar: dict[str, Any] | None,
    slide: dict[str, Any] | None,
    callbacks_here: list[dict[str, Any]],
    earlier_pillars: list[dict[str, Any]],
    prior_turns: list[dict[str, Any]],
    spoken_anchors: list[dict[str, str]],
    slide_map: dict[str, str],
    pillar_order: dict[str, int],
    fact_index: dict[str, dict[str, Any]],
    seg_index: dict[str, dict[str, Any]],
    num_pillars: int,
    default_t_s: float,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Generate a single dialogue section, retrying once if 0 turns or >=2 cliché hits."""
    best_turns: list[dict[str, Any]] = []
    best_anchor = ""
    best_cliches = 999
    retry_feedback: list[str] | None = None

    for attempt in range(2):
        system_prompt, prompt = _build_section_prompt(
            section_id=section_id,
            section_title=section_title,
            blueprint=blueprint,
            pillar=pillar,
            slide=slide,
            callbacks_here=callbacks_here,
            earlier_pillars=earlier_pillars,
            prior_turns=prior_turns,
            spoken_anchors=spoken_anchors,
            fact_index=fact_index,
            seg_index=seg_index,
            num_pillars=num_pillars,
            cliche_retry_feedback=retry_feedback,
        )
        try:
            resp = query_claude_sdk_json(
                prompt=prompt,
                schema=SECTION_DIALOGUE_SCHEMA,
                system_prompt=system_prompt,
                effort=DEFAULT_EFFORT,
                model=DIALOGUE_MODEL,
                timeout_s=SECTION_TIMEOUT_S,
            )
            res = resp.get("result") if isinstance(resp, dict) else None
            if not isinstance(res, dict):
                raise RuntimeError("Empty dialogue section response")

            turns = _normalize_section_turns(
                res.get("turns") or [],
                section_id=section_id,
                slide_map=slide_map,
                pillar_order=pillar_order,
                fact_index=fact_index,
                default_t_s=default_t_s,
                callbacks_here=callbacks_here,
            )
            anchor = clean_spoken_text(str(res.get("spoken_anchor") or ""))
            if not anchor and turns:
                anchor = turns[-1]["text"][:140]

            cliche_hits = detect_cliches(turns)
            hit_count = len(cliche_hits)

            if turns and (not best_turns or hit_count < best_cliches):
                best_turns = turns
                best_anchor = anchor
                best_cliches = hit_count

            if len(turns) > 0 and hit_count < 2:
                return turns, anchor, False

            if attempt == 0:
                if len(turns) == 0:
                    retry_feedback = ["Previous draft returned 0 valid dialogue turns. Emit 4-6 crisp spoken turns."]
                else:
                    found_phrases = sorted({h["phrase"] for h in cliche_hits})
                    retry_feedback = [
                        f"Previous draft hit {hit_count} banned podcast cliché(s): {', '.join(found_phrases)}. "
                        "Eliminate ALL clichés and sound like two real smart humans talking."
                    ]
                _llm_trace(
                    f"[podcast_dialogue] Section {section_id} attempt 1 triggered single retry "
                    f"(turns={len(turns)}, cliches={hit_count})"
                )
        except Exception as exc:
            _llm_trace(
                f"[podcast_dialogue] Section {section_id} attempt {attempt + 1} error: "
                f"{type(exc).__name__}: {str(exc)[:180]}"
            )
            if attempt == 0:
                retry_feedback = ["Return valid JSON strictly matching the turns schema."]

    if best_turns:
        return best_turns, best_anchor, False

    fb_turns = _build_fallback_section_turns(
        section_id=section_id,
        section_title=section_title,
        blueprint=blueprint,
        pillar=pillar,
        callbacks_here=callbacks_here,
        slide_map=slide_map,
        pillar_order=pillar_order,
        fact_index=fact_index,
        default_t_s=default_t_s,
    )
    fb_anchor = fb_turns[-1]["text"][:140] if fb_turns else ""
    return fb_turns, fb_anchor, True


# ==============================================================================
# Public Entrypoint
# ==============================================================================

def generate_podcast_dialogue(
    blueprint: dict[str, Any],
    understandings: list[dict[str, Any]],
    out_dir: Path | str,
    *,
    force: bool = False,
    progress_cb: Callable | None = None,
) -> dict[str, Any]:
    """Generate the full 2-host Maya & Liam podcast script (`podcast_turns.json`).

    Runs section-by-section (`COVER` -> `P1..PK` -> `RECAP`) with `claude-sonnet-5-5`
    (`effort="low"`), rolling transcript memory + earlier `spoken_anchors`, deterministic
    `visual_slot_id` / backward-only `callback_ref_slot_id`, and single-retry cliché guard.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache_path = out_path / "podcast_turns.json"
    blueprint_hash = hashlib.sha256(
        json.dumps(blueprint or {}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and not cached.get("is_fallback")
                and cached.get("blueprint_hash") == blueprint_hash
                and isinstance(cached.get("turns"), list)
                and len(cached["turns"]) >= 4
            ):
                _llm_trace(
                    f"[podcast_dialogue] Reused cached podcast_turns.json ({len(cached['turns'])} turns, bp={blueprint_hash})"
                )
                return cached
        except Exception:
            pass

    video_title = _clean_str((blueprint or {}).get("video_title") or "Podcast Briefing")
    pillars = list((blueprint or {}).get("pillars") or [])
    slides = list((blueprint or {}).get("slides") or [])
    callbacks = list((blueprint or {}).get("callbacks") or [])

    slide_by_pid = {
        str(sl.get("pillar_id") or "").strip(): sl
        for sl in slides
        if isinstance(sl, dict) and sl.get("pillar_id")
    }
    slide_map, pillar_order = build_slide_slot_map(blueprint or {})
    fact_index, seg_index = _build_fact_index(understandings or [])

    sections: list[tuple[str, str, dict[str, Any] | None, float]] = [
        ("COVER", "Cold Open", None, 0.0)
    ]
    for idx, p in enumerate(pillars):
        if not isinstance(p, dict):
            continue
        pid = str(p.get("pillar_id") or f"P{idx + 1}").strip()
        ptitle = _clean_str(p.get("title") or f"Theme {idx + 1}")
        def_t = _safe_float(p.get("visual_moment_ts"), _safe_float(p.get("t_start_s"), 0.0))
        sections.append((pid, ptitle, p, def_t))

    duration_s = _safe_float((blueprint or {}).get("duration_s"), 0.0)
    sections.append(("RECAP", "Synthesis & Takeaways", None, round(duration_s * 0.9, 2)))

    total_sections = len(sections)
    all_turns: list[dict[str, Any]] = []
    spoken_anchors: list[dict[str, str]] = []
    earlier_pillars: list[dict[str, Any]] = []
    any_fallback = False

    _llm_trace(
        f"[podcast_dialogue] Generating dialogue across {total_sections} sections "
        f"(model={DIALOGUE_MODEL}, effort={DEFAULT_EFFORT}, hosts=Maya+Liam)"
    )

    for sec_idx, (sec_id, sec_title, pillar_obj, def_t) in enumerate(sections):
        callbacks_here = [
            cb for cb in callbacks
            if isinstance(cb, dict) and str(cb.get("from_pillar") or "").strip() == sec_id
        ]
        sec_turns, anchor, used_fb = _generate_one_section(
            section_id=sec_id,
            section_title=sec_title,
            blueprint=blueprint or {},
            pillar=pillar_obj,
            slide=slide_by_pid.get(sec_id),
            callbacks_here=callbacks_here,
            earlier_pillars=list(earlier_pillars),
            prior_turns=all_turns,
            spoken_anchors=spoken_anchors,
            slide_map=slide_map,
            pillar_order=pillar_order,
            fact_index=fact_index,
            seg_index=seg_index,
            num_pillars=len(pillars),
            default_t_s=def_t,
        )
        if used_fb:
            any_fallback = True
        all_turns.extend(sec_turns)

        if sec_id not in ("COVER", "RECAP"):
            if anchor:
                spoken_anchors.append({
                    "pillar_id": sec_id,
                    "title": sec_title,
                    "anchor": anchor,
                })
            if pillar_obj is not None:
                earlier_pillars.append({
                    "pillar_id": sec_id,
                    "title": sec_title,
                })

        _invoke_progress(
            progress_cb,
            sec_idx + 1,
            total_sections,
            f"Wrote dialogue section {sec_id} ({len(sec_turns)} turns)",
        )

    # Stamp sequential turn_idx & turn_id (T01, T02, ...) and re-verify deterministic sync
    final_turns: list[dict[str, Any]] = []
    for idx, t in enumerate(all_turns):
        v_slot, cb_p, cb_s = resolve_turn_visual_sync(
            t["pillar_id"],
            t.get("callback_ref_pillar_id"),
            slide_map,
            pillar_order,
        )
        final_turns.append({
            "turn_idx": idx,
            "turn_id": f"T{idx + 1:02d}",
            "pillar_id": t["pillar_id"],
            "visual_slot_id": v_slot,
            "callback_ref_pillar_id": cb_p,
            "callback_ref_slot_id": cb_s,
            "speaker": t["speaker"],
            "speaker_name": HOSTS[t["speaker"]]["name"],
            "speech_act": t["speech_act"],
            "text": t["text"],
            "cited_fact_ids": list(t.get("cited_fact_ids") or []),
            "source_t_s": round(_safe_float(t.get("source_t_s"), 0.0), 2),
        })

    doc: dict[str, Any] = {
        "schema_version": 1,
        "blueprint_hash": blueprint_hash,
        "video_title": video_title,
        "hosts": {
            "A": dict(HOSTS["A"]),
            "B": dict(HOSTS["B"]),
        },
        "turns": final_turns,
    }
    if any_fallback and len(final_turns) <= total_sections * 2:
        doc["is_fallback"] = True

    _atomic_write_json(cache_path, doc)

    total_words = sum(len(t["text"].split()) for t in final_turns)
    cb_turns = sum(1 for t in final_turns if t["callback_ref_slot_id"])
    _llm_trace(
        f"[podcast_dialogue] Done: {len(final_turns)} turns, {total_words} words, "
        f"{cb_turns} callback turn(s) -> {cache_path.name}"
    )
    return doc


__all__ = [
    "CLICHE_PATTERNS",
    "DIALOGUE_MODEL",
    "HOSTS",
    "SECTION_DIALOGUE_SCHEMA",
    "SPEECH_ACTS",
    "build_slide_slot_map",
    "clean_spoken_text",
    "detect_cliches",
    "generate_podcast_dialogue",
    "resolve_turn_visual_sync",
]
