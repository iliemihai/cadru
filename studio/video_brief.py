"""Pilonul 2 — Stratified Full-Video Transcript & Opus 5.5 Video Brief (`studio/video_brief.py`).

Synthesizes full-video understanding BEFORE slide/infographic/chart planning:
  1. `build_stratified_transcript_v64(session, selected_chapters=None, max_chars=20000)`:
     Allocates `max_chars` proportionally across ALL non-AD chapters from `00:00`
     through the final segment, strictly reserving space for the opening hook
     (`00:00-02:00`), every chapter, and the final 3 minutes (never truncates early).
  2. `build_video_brief(session_dir, *, ledger=None, visual_facts=None, selected_chapters=None, force=False)`:
     Feeds stratified transcript + `visual_facts["summary_text"]` + `ledger.json` summary
     to `claude-opus-5-5` (`effort="low"`, text-only) to produce `session/video_brief.json`
     with `domain_kind`, `core_thesis`, `narrative_spine`, `chart_strategy`,
     `entity_disambiguation`, and `recommended_visuals`. Strictly fail-open.
  3. `load_video_brief(session_dir)`:
     Loads cached `session/video_brief.json` if present and valid.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from studio import claude_sdk_engine
from studio.frame_roles import _atomic_write_json, _fmt_mmss, _resolve_session_duration_s
from studio.visual_intel import load_visual_facts

DOMAIN_KINDS = (
    "science_explainer",
    "math_theory",
    "sports_analytics",
    "finance_business",
    "product_keynote",
    "tutorial_demo",
    "documentary_film",
    "podcast_interview",
)

CHART_STRATEGIES = (
    "QUANTITATIVE_SERIES",
    "VISUAL_MATRICES_AND_STRUCTURES",
    "STORY_AND_PACING_TELEMETRY",
)

VIDEO_BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "domain_kind",
        "core_thesis",
        "narrative_spine",
        "chart_strategy",
        "chart_strategy_reason",
        "entity_disambiguation",
        "recommended_visuals",
    ],
    "properties": {
        "domain_kind": {
            "type": "string",
            "enum": list(DOMAIN_KINDS),
        },
        "core_thesis": {"type": "string"},
        "narrative_spine": {
            "type": "object",
            "additionalProperties": False,
            "required": ["hook", "beats", "real_ending_payoff"],
            "properties": {
                "hook": {"type": "string"},
                "beats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "chapter_idx",
                            "chapter_title",
                            "time_range",
                            "core_claim",
                            "causal_bridge",
                            "is_essential",
                        ],
                        "properties": {
                            "chapter_idx": {"type": "integer"},
                            "chapter_title": {"type": "string"},
                            "time_range": {"type": "string"},
                            "core_claim": {"type": "string"},
                            "causal_bridge": {"type": "string"},
                            "is_essential": {"type": "boolean"},
                        },
                    },
                },
                "real_ending_payoff": {"type": "string"},
            },
        },
        "chart_strategy": {
            "type": "string",
            "enum": list(CHART_STRATEGIES),
        },
        "chart_strategy_reason": {"type": "string"},
        "entity_disambiguation": {
            "type": "array",
            "items": {"type": "string"},
        },
        "recommended_visuals": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "title",
                    "visual_mode",
                    "source_shot_ids",
                    "fact_ids",
                    "why_substantive",
                ],
                "properties": {
                    "title": {"type": "string"},
                    "visual_mode": {"type": "string"},
                    "source_shot_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "why_substantive": {"type": "string"},
                },
            },
        },
    },
}

_VIDEO_BRIEF_SYSTEM_PROMPT = (
    "You are an expert editorial director and domain analyst synthesizing a complete video brief "
    "from a stratified full-video transcript (00:00 through the final 3 minutes), extracted "
    "high-res visual frame facts, and a verified numeric fact ledger. "
    "Never invent conclusions not grounded in the transcript or visual facts. "
    "Follow the chart_strategy rules strictly:\n"
    "- Pick QUANTITATIVE_SERIES ONLY when the video contains genuine empirical domain measurements/metrics "
    "(ledger tier T2, or T1 with >= 2 comparable domain measurements — e.g., physics experiments, "
    "lap/pit telemetry, financial revenue/EBITDA series, benchmark curves). Do NOT pick QUANTITATIVE_SERIES "
    "for casual offhand speech anecdotes (e.g., career years, rough practice minutes, informal hyperbole).\n"
    "- Pick VISUAL_MATRICES_AND_STRUCTURES for BOTH:\n"
    "  (a) conceptual, mathematical, scientific, software, or biological talks whose core artifacts are "
    "payoff matrices, algorithms, proofs, periodic tables, or architecture diagrams (e.g., open-source game theory); AND\n"
    "  (b) educational talks, lessons, masterclasses, tutorials, keynotes, and structured interviews (including T0 "
    "live-action/stage lessons WITHOUT chalkboard or table frames — e.g., a guitar lesson, coaching clinic, or "
    "craft masterclass) that teach repeatable principles, progressions, workflows, mental models, technique ladders, "
    "or explicit contrasts.\n"
    "- Pick STORY_AND_PACING_TELEMETRY STRICTLY for dynamic multi-cut narrative films, sports/live broadcasts "
    "without numeric tables, or chaptered documentaries where genuine visual cut cadence (>= 1.2 cuts/min), "
    "audio dynamics, or real semantic act proportions carry real signal. NEVER pick STORY_AND_PACING_TELEMETRY "
    "for a static/single-camera lesson or talk with auto-generated equal-duration chunks (`Section 1..N`)."
)


def _normalize_transcript_segments(session: dict[str, Any]) -> list[dict[str, Any]]:
    segs: list[dict[str, Any]] = []
    for s in session.get("transcript") or []:
        if not isinstance(s, dict):
            continue
        txt = re.sub(r"\s+", " ", str(s.get("text") or "")).strip()
        if not txt:
            continue
        raw_t = s.get("t_s") if s.get("t_s") is not None else (s.get("start_s") if s.get("start_s") is not None else s.get("start"))
        t_s = float(raw_t or 0.0)
        raw_e = s.get("end_s") if s.get("end_s") is not None else s.get("end")
        end_s = float(raw_e) if raw_e is not None else t_s
        segs.append({"t_s": t_s, "end_s": max(t_s, end_s), "text": txt})
    segs.sort(key=lambda x: x["t_s"])
    return segs


def _extract_ad_ranges(session: dict[str, Any], duration_s: float) -> list[tuple[float, float]]:
    ad_ranges: list[tuple[float, float]] = []
    for c in session.get("chapters") or []:
        if not isinstance(c, dict):
            continue
        st = float(c.get("start_s") if c.get("start_s") is not None else (c.get("start") or 0.0))
        en = float(c.get("end_s") if c.get("end_s") is not None else (c.get("end") or duration_s))
        if en <= st:
            continue
        title = str(c.get("title") or "")
        is_sponsor = bool(re.search(r"\b(sponsor|promo|ad\s+read)\b", title, re.IGNORECASE))
        if bool(c.get("is_ad")) or is_sponsor:
            ad_ranges.append((st, en))
    for sk in session.get("skips") or []:
        if isinstance(sk, dict):
            st = float(sk.get("start_s") if sk.get("start_s") is not None else (sk.get("start") or 0.0))
            en = float(sk.get("end_s") if sk.get("end_s") is not None else (sk.get("end") or 0.0))
            if en > st:
                ad_ranges.append((st, en))
        elif isinstance(sk, (list, tuple)) and len(sk) >= 2:
            st, en = float(sk[0]), float(sk[1])
            if en > st:
                ad_ranges.append((st, en))
    return ad_ranges


def _resolve_non_ad_chapters(
    session: dict[str, Any],
    selected_chapters: list[Any] | None,
    duration_s: float,
) -> list[dict[str, Any]]:
    raw_chapters = [c for c in (session.get("chapters") or []) if isinstance(c, dict)]
    non_ad: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_chapters, start=1):
        st = float(c.get("start_s") if c.get("start_s") is not None else (c.get("start") or 0.0))
        en = float(c.get("end_s") if c.get("end_s") is not None else (c.get("end") or duration_s))
        if en <= st:
            continue
        title = str(c.get("title") or f"Chapter {idx}").strip()
        is_sponsor = bool(re.search(r"\b(sponsor|promo|ad\s+read)\b", title, re.IGNORECASE))
        if bool(c.get("is_ad")) or is_sponsor:
            continue
        nr = c.get("nr") if c.get("nr") is not None else idx
        try:
            nr_int = int(nr)
        except (TypeError, ValueError):
            nr_int = idx
        non_ad.append({
            "nr": nr_int,
            "title": title,
            "start_s": st,
            "end_s": en,
            "selected": c.get("selected", True) is not False,
        })

    if selected_chapters is None:
        chosen = [c for c in non_ad if c["selected"]]
        result = chosen or non_ad
    elif not selected_chapters:
        result = non_ad
    else:
        wanted_nrs: set[int] = set()
        wanted_titles: set[str] = set()
        direct_dicts: list[dict[str, Any]] = []
        for idx, item in enumerate(selected_chapters, start=1):
            if isinstance(item, dict):
                if item.get("is_ad") or item.get("selected") is False:
                    continue
                nr_val = item.get("nr") if item.get("nr") is not None else item.get("index")
                if nr_val is not None:
                    try:
                        wanted_nrs.add(int(nr_val))
                    except (TypeError, ValueError):
                        pass
                t_val = str(item.get("title") or "").strip().lower()
                if t_val:
                    wanted_titles.add(t_val)
                st = float(item.get("start_s") if item.get("start_s") is not None else (item.get("start") or 0.0))
                en = float(item.get("end_s") if item.get("end_s") is not None else (item.get("end") or duration_s))
                if en > st:
                    direct_dicts.append({
                        "nr": int(nr_val) if isinstance(nr_val, (int, float)) else idx,
                        "title": str(item.get("title") or f"Chapter {idx}").strip(),
                        "start_s": st,
                        "end_s": en,
                        "selected": True,
                    })
            elif isinstance(item, (int, float)):
                wanted_nrs.add(int(item))
            elif isinstance(item, str):
                s_item = item.strip()
                if s_item.lstrip("-").isdigit():
                    wanted_nrs.add(int(s_item))
                elif s_item:
                    wanted_titles.add(s_item.lower())

        matched = [
            c for c in non_ad
            if (c["nr"] in wanted_nrs) or (c["title"].strip().lower() in wanted_titles)
        ]
        result = matched or direct_dicts or non_ad

    if not result:
        eff_dur = max(1.0, duration_s)
        win = max(120.0, eff_dur / 5.0)
        cur = 0.0
        idx = 1
        while cur < eff_dur:
            nxt = min(eff_dur, cur + win)
            result.append({
                "nr": idx,
                "title": f"Segment {idx}",
                "start_s": cur,
                "end_s": nxt,
                "selected": True,
            })
            cur = nxt
            idx += 1

    result.sort(key=lambda c: (c["start_s"], c["nr"]))
    return result


def _sample_segments_to_budget(
    segments: list[dict[str, Any]],
    budget_chars: int,
    *,
    mode: str = "uniform",
) -> list[str]:
    if not segments or budget_chars <= 0:
        return []

    formatted: list[str] = []
    for seg in segments:
        t_s = float(seg.get("t_s", 0.0) or 0.0)
        txt = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        if txt:
            formatted.append(f"[{_fmt_mmss(t_s)}] {txt}")
    if not formatted:
        return []

    total_len = sum(len(line) + 1 for line in formatted)
    if total_len <= budget_chars:
        return formatted

    if mode == "head":
        picked: list[str] = []
        used = 0
        for line in formatted:
            if used + len(line) + 1 > budget_chars:
                break
            picked.append(line)
            used += len(line) + 1
        if not picked:
            picked.append(formatted[0][: max(1, budget_chars)])
        return picked

    if mode == "tail":
        # Always include final segment and sample uniformly/backwards within budget
        if len(formatted) == 1:
            return [formatted[0][: max(1, budget_chars)]]
        picked_rev: list[str] = []
        used = 0
        for line in reversed(formatted):
            if used + len(line) + 1 > budget_chars:
                break
            picked_rev.append(line)
            used += len(line) + 1
        if not picked_rev:
            picked_rev.append(formatted[-1][: max(1, budget_chars)])
        return list(reversed(picked_rev))

    # Uniform sampling across start -> middle -> end, pinning first & last when budget allows
    avg_len = max(24.0, total_len / len(formatted))
    target_n = max(1, min(len(formatted), int(budget_chars / avg_len)))
    if target_n == 1:
        return [formatted[0][: max(1, budget_chars)]]

    chosen_indices: list[int] = []
    seen: set[int] = set()
    for i in range(target_n):
        idx = round(i * (len(formatted) - 1) / (target_n - 1))
        if idx not in seen:
            seen.add(idx)
            chosen_indices.append(idx)

    picked = []
    used = 0
    for idx in chosen_indices:
        line = formatted[idx]
        if used + len(line) + 1 > budget_chars:
            continue
        picked.append(line)
        used += len(line) + 1
    if not picked:
        picked.append(formatted[0][: max(1, budget_chars)])
    return picked


def build_stratified_transcript_v64(
    session: dict[str, Any],
    selected_chapters: list[Any] | None = None,
    max_chars: int = 20000,
) -> str:
    """Allocate `max_chars` proportionally across ALL non-AD chapters from 00:00 to final segment.

    Always reserves dedicated space for:
      - Opening hook (`00:00-02:00`)
      - Every selected non-AD chapter (proportional to duration; never breaks early)
      - The final 3 minutes of the video
    """
    max_chars = max(800, int(max_chars))
    segs = _normalize_transcript_segments(session)
    duration_s = max(_resolve_session_duration_s(session), max((s["end_s"] for s in segs), default=0.0), 1.0)
    ad_ranges = _extract_ad_ranges(session, duration_s)
    chapters = _resolve_non_ad_chapters(session, selected_chapters, duration_s)

    def _in_ad(seg: dict[str, Any]) -> bool:
        mid_t = 0.5 * (seg["t_s"] + max(seg["t_s"], seg["end_s"]))
        return any((st - 1.0) <= mid_t <= (en + 5.0) for st, en in ad_ranges)

    clean_segs = [s for s in segs if not _in_ad(s)]
    if not clean_segs:
        clean_segs = segs

    header = (
        f"VIDEO DURATION: {_fmt_mmss(duration_s)} ({duration_s:.1f}s) | "
        f"NON-AD CHAPTERS: {len(chapters)} | "
        f"AD RANGES EXCLUDED: {len(ad_ranges)}\n"
    )

    if not clean_segs:
        ch_lines = [
            f"=== CHAPTER {c['nr']} ({_fmt_mmss(c['start_s'])} - {_fmt_mmss(c['end_s'])}): {c['title']} ==="
            for c in chapters
        ]
        out = header + "\n".join(ch_lines) + "\n(No spoken transcript segments available.)"
        return out[:max_chars]

    # 1. Opening Hook (00:00 - 02:00)
    hook_end_s = min(duration_s, 120.0)
    hook_segs = [s for s in clean_segs if s["t_s"] <= hook_end_s]
    if not hook_segs:
        hook_segs = clean_segs[:4]

    # 2. Final 3 minutes of the video (and clean transcript tail)
    final_anchor = duration_s
    if selected_chapters:
        final_anchor = max(c["end_s"] for c in chapters)
    abs_final_start = max(0.0, final_anchor - 180.0)
    last_clean_t = clean_segs[-1]["t_s"]
    eff_final_start = min(abs_final_start, max(0.0, last_clean_t - 180.0))
    tail_segs = [s for s in clean_segs if s["t_s"] >= eff_final_start]
    if not tail_segs:
        tail_segs = clean_segs[-6:]

    remaining_budget = max(400, max_chars - len(header) - 120)
    hook_budget = max(180, int(remaining_budget * 0.13))
    tail_budget = max(240, int(remaining_budget * 0.19))
    chapters_budget = max(240, remaining_budget - hook_budget - tail_budget)

    hook_head = f"=== OPENING HOOK (00:00 - {_fmt_mmss(hook_end_s)}) ==="
    hook_lines = _sample_segments_to_budget(hook_segs, max(80, hook_budget - len(hook_head) - 2), mode="head")
    hook_block = "\n".join([hook_head, *hook_lines])

    tail_head = f"\n=== FINAL 3 MINUTES / ENDING PAYOFF ({_fmt_mmss(eff_final_start)} - {_fmt_mmss(final_anchor)}) ==="
    tail_lines = _sample_segments_to_budget(tail_segs, max(120, tail_budget - len(tail_head) - 2), mode="tail")
    tail_block = "\n".join([tail_head, *tail_lines])

    total_ch_dur = sum(max(1.0, c["end_s"] - c["start_s"]) for c in chapters)
    min_per_ch = min(140, chapters_budget // max(1, len(chapters)))
    distributable = max(0, chapters_budget - min_per_ch * len(chapters))

    chapter_blocks: list[str] = []
    for ch in chapters:
        ch_dur = max(1.0, ch["end_s"] - ch["start_s"])
        ch_budget = min_per_ch + int(distributable * (ch_dur / total_ch_dur))
        ch_segs = [s for s in clean_segs if ch["start_s"] <= s["t_s"] < ch["end_s"]]
        ch_head = f"\n=== CHAPTER {ch['nr']} ({_fmt_mmss(ch['start_s'])} - {_fmt_mmss(ch['end_s'])}): {ch['title']} ==="
        line_budget = max(60, ch_budget - len(ch_head) - 2)
        ch_lines = _sample_segments_to_budget(ch_segs, line_budget, mode="uniform")
        if ch_lines:
            chapter_blocks.append("\n".join([ch_head, *ch_lines]))
        else:
            chapter_blocks.append(f"{ch_head}\n(no spoken dialogue in window)")

    middle_block = "\n".join(chapter_blocks)
    out = f"{header}{hook_block}\n{middle_block}\n{tail_block}"

    if len(out) > max_chars:
        # Strictly preserve header + opening hook + final 3 minutes; proportionally compress middle
        fixed_len = len(header) + len(hook_block) + len(tail_block) + 12
        avail_mid = max(60, max_chars - fixed_len)
        if len(middle_block) > avail_mid:
            # Trim lines evenly from each chapter block before slicing
            per_ch_cap = max(50, avail_mid // max(1, len(chapter_blocks)))
            trimmed_chs = [blk[:per_ch_cap].rstrip() for blk in chapter_blocks]
            middle_block = "\n".join(trimmed_chs)
            if len(middle_block) > avail_mid:
                middle_block = middle_block[:avail_mid].rstrip()
        out = f"{header}{hook_block}\n{middle_block}\n{tail_block}"
        if len(out) > max_chars:
            keep_prefix = max(80, max_chars - len(tail_block) - 6)
            out = f"{header}{hook_block}"[:keep_prefix].rstrip() + "\n...\n" + tail_block
            if len(out) > max_chars:
                out = out[:max_chars]

    return out


def _selected_chapters_cache_key(selected_chapters: list[Any] | None) -> str:
    if selected_chapters is None:
        return "ALL"
    tokens: list[str] = []
    for item in selected_chapters:
        if isinstance(item, dict):
            if item.get("is_ad") or item.get("selected") is False:
                continue
            nr = item.get("nr") if item.get("nr") is not None else item.get("index")
            if nr is not None:
                tokens.append(f"nr:{nr}")
            elif item.get("title"):
                tokens.append(f"t:{str(item['title']).strip().lower()}")
        else:
            tokens.append(str(item).strip().lower())
    return ",".join(sorted(set(tokens))) if tokens else "ALL"


def _summarize_ledger(ledger: dict[str, Any] | None, max_facts: int = 28) -> str:
    if not isinstance(ledger, dict) or not ledger:
        return "Ledger: unavailable (tier=T0, comparable_groups=0, admissible_facts=0)"

    tier = str(ledger.get("tier") or "T0")
    groups = int(ledger.get("comparable_groups") or 0)
    raw_facts = [f for f in (ledger.get("facts") or []) if isinstance(f, dict) and f.get("admissible", True)]
    adm_count = int(ledger.get("admissible_count") or len(raw_facts))

    # Rank facts preferring visual-anchored and distinct units/entities
    def _fact_priority(f: dict[str, Any]) -> tuple[int, float]:
        anchors = f.get("anchors") or {}
        has_vis = 1 if anchors.get("visual") else 0
        t_s = float(
            (anchors.get("visual") or {}).get("t_s")
            or (anchors.get("spoken") or {}).get("t_s")
            or 0.0
        )
        return (-has_vis, t_s)

    sorted_facts = sorted(raw_facts, key=_fact_priority)[:max_facts]
    lines = [
        f"Ledger Tier: {tier} | Comparable Groups: {groups} | Admissible Facts: {adm_count}",
    ]
    for f in sorted_facts:
        fid = str(f.get("fact_id") or "")
        disp = str(f.get("display_text") or f.get("raw_text") or "").strip()
        ent = str(f.get("entity") or "").strip()
        unit = str(f.get("unit") or "").strip()
        src = str(f.get("primary_value_source") or "spoken")
        anchors = f.get("anchors") or {}
        t_s = float(
            (anchors.get("visual") or {}).get("t_s")
            or (anchors.get("spoken") or {}).get("t_s")
            or 0.0
        )
        parts = [f"- [{fid}] {disp}"]
        if unit:
            parts.append(f"unit={unit}")
        if ent:
            parts.append(f"entity={ent}")
        parts.append(f"t={_fmt_mmss(t_s)}")
        parts.append(f"src={src}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


_DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sports_analytics",
        re.compile(r"\b(formula\s*1|f1|grand\s+prix|pit\s+stop|lap\s+\d+|fastest\s+lap|qualifying|telemetry)\b", re.IGNORECASE),
    ),
    (
        "math_theory",
        re.compile(r"\b(game\s+theory|theorem|proof|lemma|payoff\s+matrix|g[oö]del|peano|linear\s+algebra|calculus)\b", re.IGNORECASE),
    ),
    (
        "science_explainer",
        re.compile(r"\b(relativity|quantum|atomic\s+clock|physics|biology|observatory|veritasium|frequency\s+comb|spacetime|gravity)\b", re.IGNORECASE),
    ),
    (
        "finance_business",
        re.compile(r"\b(revenue|ebitda|earnings|fiscal|guidance|operating\s+margin|investor)\b", re.IGNORECASE),
    ),
    (
        "product_keynote",
        re.compile(r"\b(keynote|product\s+launch|introducing|pricing|benchmark)\b", re.IGNORECASE),
    ),
    (
        "podcast_interview",
        re.compile(r"\b(podcast|interview|my\s+guest|fireside\s+chat)\b", re.IGNORECASE),
    ),
    (
        "tutorial_demo",
        re.compile(r"\b(tutorial|walkthrough|lesson|masterclass|clinic|workshop|guitar|how\s+to|coding|practice\s+routine)\b", re.IGNORECASE),
    ),
)

_AUTO_CHUNK_TITLE_RE = re.compile(
    r"^\s*(?:section|segment|part|chunk)\s+\d+(?:\b|\s*\()",
    re.IGNORECASE,
)

_CASUAL_SPOKEN_UNITS = {
    "",
    "years",
    "year",
    "yrs",
    "yr",
    "min",
    "mins",
    "minute",
    "minutes",
    "hr",
    "hrs",
    "hour",
    "hours",
    "%",
    "number",
}


def _are_auto_equal_chapters(chapters: list[dict[str, Any]]) -> bool:
    """Return True if chapters are auto-generated equal-duration chunks (`Section 1..N`)."""
    valid = [c for c in (chapters or []) if isinstance(c, dict)]
    if len(valid) < 2:
        return False
    auto_hits = sum(
        1 for c in valid if _AUTO_CHUNK_TITLE_RE.match(str(c.get("title") or "").strip())
    )
    if auto_hits / len(valid) < 0.8:
        return False
    durs = [
        max(0.0, float(c.get("end_s") or 0.0) - float(c.get("start_s") or 0.0))
        for c in valid
    ]
    durs = [d for d in durs if d > 0.0]
    if len(durs) < 2:
        return False
    avg_dur = sum(durs) / len(durs)
    if avg_dur > 0.0 and ((max(durs) - min(durs)) / avg_dur) < 0.08:
        return True
    total_dur = sum(durs)
    if total_dur > 0.0:
        shares = [100.0 * d / total_dur for d in durs]
        if (max(shares) - min(shares)) <= 0.5:
            return True
    return False


def _compute_avg_cpm(session: dict[str, Any], duration_s: float) -> float:
    shots = [s for s in (session.get("shots") or []) if isinstance(s, dict)]
    if not shots:
        return 0.0
    eff_min = max(1.0 / 60.0, float(duration_s or 0.0) / 60.0)
    return round(len(shots) / eff_min, 2)


def _infer_domain_kind(title: str, chapters_txt: str, visual_txt: str, transcript_txt: str) -> str:
    corpus = f"{title}\n{chapters_txt}\n{visual_txt}\n{transcript_txt[:5000]}"
    title_low = title.lower()
    best_kind = "documentary_film"
    best_score = 0
    for kind, pat in _DOMAIN_PATTERNS:
        hits = len(pat.findall(corpus))
        title_hits = len(pat.findall(title_low))
        score = hits + 3 * title_hits
        if score > best_score:
            best_score = score
            best_kind = kind
    return best_kind


def _build_fallback_video_brief(
    *,
    session: dict[str, Any],
    ledger: dict[str, Any] | None,
    visual_facts: dict[str, Any] | None,
    chapters: list[dict[str, Any]],
    stratified_transcript: str,
    selected_chapters_key: str,
    error_note: str = "",
) -> dict[str, Any]:
    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}
    title = str(video_meta.get("name") or session.get("title") or "Video").strip()
    ch_txt = " ".join(c["title"] for c in chapters)
    vf_summary = str((visual_facts or {}).get("summary_text") or "")
    domain_kind = _infer_domain_kind(title, ch_txt, vf_summary, stratified_transcript)

    vf_frames = [f for f in ((visual_facts or {}).get("frames") or []) if isinstance(f, dict)]
    matrix_or_struct = sum(
        1
        for f in vf_frames
        if f.get("chart_worthy")
        and f.get("visual_kind") in ("payoff_matrix", "equation_proof", "architecture_diagram", "data_table")
    )
    quant_frames = sum(
        1
        for f in vf_frames
        if f.get("chart_worthy") and f.get("visual_kind") in ("chart_on_screen", "sports_telemetry", "product_spec")
    )
    ledger_tier = str((ledger or {}).get("tier") or "T0")
    comparable_groups = int((ledger or {}).get("comparable_groups") or 0)
    duration_s = _resolve_session_duration_s(session)
    auto_equal_chunks = _are_auto_equal_chapters(chapters)
    avg_cpm = _compute_avg_cpm(session, duration_s)

    raw_facts = [
        f for f in ((ledger or {}).get("facts") or [])
        if isinstance(f, dict) and f.get("admissible", True)
    ]
    vis_fact_count = sum(
        1
        for f in raw_facts
        if f.get("primary_value_source") == "visual"
        or bool((f.get("anchors") or {}).get("visual"))
    )
    has_non_casual_unit = any(
        str(f.get("unit") or "").strip().lower() not in _CASUAL_SPOKEN_UNITS
        for f in raw_facts
    )
    has_empirical_domain_series = (
        ledger_tier == "T2"
        and comparable_groups >= 1
        and (vis_fact_count >= 1 or quant_frames >= 1 or has_non_casual_unit)
    )

    if domain_kind == "math_theory" or (matrix_or_struct >= 1 and quant_frames == 0 and not has_empirical_domain_series):
        chart_strategy = "VISUAL_MATRICES_AND_STRUCTURES"
        strategy_reason = "Conceptual/mathematical talk anchored by on-screen matrices, equations, and structural diagrams."
    elif has_empirical_domain_series and domain_kind not in ("podcast_interview", "documentary_film", "tutorial_demo"):
        chart_strategy = "QUANTITATIVE_SERIES"
        strategy_reason = f"Ledger tier {ledger_tier} with {comparable_groups} comparable quantitative series."
    elif has_empirical_domain_series and domain_kind == "tutorial_demo" and (quant_frames >= 1 or vis_fact_count >= 2):
        chart_strategy = "QUANTITATIVE_SERIES"
        strategy_reason = f"Empirical technical tutorial with visually anchored quantitative series ({vis_fact_count} visual facts)."
    elif matrix_or_struct >= 2 and domain_kind in ("science_explainer", "tutorial_demo", "product_keynote"):
        chart_strategy = "VISUAL_MATRICES_AND_STRUCTURES"
        strategy_reason = "Substantive structured matrices/diagrams extracted from on-screen frames."
    elif domain_kind in ("tutorial_demo", "product_keynote", "podcast_interview"):
        chart_strategy = "VISUAL_MATRICES_AND_STRUCTURES"
        strategy_reason = (
            "Educational lesson, masterclass, keynote, or structured interview — "
            "routing to Mode B+ conceptual frameworks, progressions, and comparison grids."
        )
    elif (auto_equal_chunks and avg_cpm < 1.2) or (ledger_tier == "T0" and auto_equal_chunks):
        chart_strategy = "VISUAL_MATRICES_AND_STRUCTURES"
        strategy_reason = (
            "Low-cut / auto-equal-chunked video without genuine act structure — "
            "routing to Mode B+ conceptual visual structures instead of degenerate pacing telemetry."
        )
    else:
        chart_strategy = "STORY_AND_PACING_TELEMETRY"
        strategy_reason = "Dynamic multi-cut narrative/documentary video with real pacing and act structure."

    segs = _normalize_transcript_segments(session)
    hook_txt = " ".join(s["text"] for s in segs[:4])[:280].strip() or f"Opening exploration of {title}."
    tail_txt = " ".join(s["text"] for s in segs[-4:])[:280].strip() or f"Closing synthesis of {title}."

    beats = []
    for idx, ch in enumerate(chapters, start=1):
        tr = f"{_fmt_mmss(ch['start_s'])} - {_fmt_mmss(ch['end_s'])}"
        beats.append({
            "chapter_idx": int(ch.get("nr") or idx),
            "chapter_title": ch["title"],
            "time_range": tr,
            "core_claim": f"Covers {ch['title']} ({tr}).",
            "causal_bridge": "Advances the central argument into the next stage." if idx < len(chapters) else "Leads directly into the concluding payoff.",
            "is_essential": True,
        })

    rec_visuals = []
    for f in vf_frames:
        if len(rec_visuals) >= 4:
            break
        if f.get("chart_worthy"):
            rec_visuals.append({
                "title": str(f.get("title") or f.get("shot_id") or "Visual diagram"),
                "visual_mode": str(f.get("visual_kind") or "other"),
                "source_shot_ids": [str(f.get("shot_id"))] if f.get("shot_id") else [],
                "fact_ids": [],
                "why_substantive": str(f.get("exact_transcription") or f.get("title") or "On-screen visual artifact.")[:200],
            })

    return {
        "schema_version": 1,
        "status": "fallback",
        "selected_chapters_key": selected_chapters_key,
        "domain_kind": domain_kind,
        "core_thesis": f"Analysis of {title} across {len(chapters)} non-AD chapters.",
        "narrative_spine": {
            "hook": hook_txt,
            "beats": beats,
            "real_ending_payoff": tail_txt,
        },
        "chart_strategy": chart_strategy,
        "chart_strategy_reason": strategy_reason,
        "entity_disambiguation": [],
        "recommended_visuals": rec_visuals,
        "error": error_note[:180] if error_note else None,
    }


def load_video_brief(session_dir: Path | str) -> dict[str, Any] | None:
    """Load `session/video_brief.json` if present and valid, else return None."""
    p = Path(session_dir) / "video_brief.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("domain_kind") and data.get("narrative_spine"):
            return data
    except Exception:
        return None
    return None


def build_video_brief(
    session_dir: Path | str,
    *,
    ledger: dict[str, Any] | None = None,
    visual_facts: dict[str, Any] | None = None,
    selected_chapters: list[Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build or load `session/video_brief.json` using Opus 5.5 (`effort="low"`, text-only).

    Strictly fail-open: returns a deterministic fallback brief if the LLM call fails.
    """
    sdir = Path(session_dir)
    out_path = sdir / "video_brief.json"
    sel_key = _selected_chapters_cache_key(selected_chapters)

    if not force:
        cached = load_video_brief(sdir)
        if cached is not None:
            cached_key = str(cached.get("selected_chapters_key") or "ALL")
            if cached_key == sel_key:
                return cached

    # Load session.json
    session: dict[str, Any] = {}
    sess_file = sdir / "session.json"
    if sess_file.is_file():
        try:
            loaded = json.loads(sess_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                session = loaded
        except Exception:
            session = {}

    if ledger is None:
        ledger_file = sdir / "ledger.json"
        if ledger_file.is_file():
            try:
                loaded_l = json.loads(ledger_file.read_text(encoding="utf-8"))
                if isinstance(loaded_l, dict):
                    ledger = loaded_l
            except Exception:
                ledger = None

    if visual_facts is None:
        visual_facts = load_visual_facts(sdir) or {}

    duration_s = _resolve_session_duration_s(session)
    chapters = _resolve_non_ad_chapters(session, selected_chapters, duration_s)
    stratified = build_stratified_transcript_v64(
        session,
        selected_chapters=selected_chapters,
        max_chars=20000,
    )
    vf_summary = str((visual_facts or {}).get("summary_text") or "").strip()
    if not vf_summary:
        # Lightweight fallback from diagram_refs.json if visual_facts.json has not been generated yet
        dref_file = sdir / "diagram_refs.json"
        if dref_file.is_file():
            try:
                djson = json.loads(dref_file.read_text(encoding="utf-8"))
                hints = [
                    f"[{d.get('shot_id')} @ {_fmt_mmss(float(d.get('t_s', 0.0) or 0.0))}] {d.get('summary_hint', '')}"
                    for d in (djson.get("diagram_refs") or [])[:12]
                    if isinstance(d, dict)
                ]
                vf_summary = "\n".join(hints)[:3000]
            except Exception:
                vf_summary = ""
    if not vf_summary:
        vf_summary = "(No extracted visual frame facts available.)"

    ledger_summary = _summarize_ledger(ledger)
    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}
    video_title = str(video_meta.get("name") or session.get("title") or sdir.parent.name or "Video").strip()

    chapter_lines = "\n".join(
        f"- Chapter {c['nr']} ({_fmt_mmss(c['start_s'])} - {_fmt_mmss(c['end_s'])}): {c['title']}"
        for c in chapters
    )
    auto_equal_flag = _are_auto_equal_chapters(chapters)
    avg_cpm_val = _compute_avg_cpm(session, duration_s)
    structure_diag = (
        f"STRUCTURE SIGNAL: chapters_are_equal_auto_chunks={auto_equal_flag} | "
        f"avg_cuts_per_min={avg_cpm_val:.2f} | total_shots={len(session.get('shots') or [])}"
    )

    prompt = (
        f"VIDEO TITLE: {video_title}\n"
        f"DURATION: {_fmt_mmss(duration_s)} ({duration_s:.1f}s)\n"
        f"{structure_diag}\n\n"
        f"<non_ad_chapters>\n{chapter_lines}\n</non_ad_chapters>\n\n"
        f"<stratified_transcript>\n{stratified}\n</stratified_transcript>\n\n"
        f"<visual_facts>\n{vf_summary}\n</visual_facts>\n\n"
        f"<ledger_summary>\n{ledger_summary}\n</ledger_summary>\n\n"
        "Synthesize the structured Video Brief JSON:\n"
        "1. `domain_kind`: classify the video into the single best matching category.\n"
        "2. `core_thesis`: 1-2 crisp sentences capturing the real thesis and payoff.\n"
        "3. `narrative_spine`: capture the opening `hook` (00:00-02:00), one beat per non-AD chapter "
        "(with causal 'but/therefore' `causal_bridge` linking to the next beat), and the `real_ending_payoff` "
        "grounded in the final 3 minutes (NEVER recycle the intro as the ending!).\n"
        "4. `chart_strategy`: choose:\n"
        "   - `QUANTITATIVE_SERIES` ONLY for genuine empirical domain measurements/metrics (NOT casual offhand career years or practice minutes);\n"
        "   - `VISUAL_MATRICES_AND_STRUCTURES` for conceptual/math/tech/bio talks with on-screen matrices/tables/proofs, "
        "AND for educational talks, lessons, masterclasses, tutorials, keynotes, and structured interviews that teach "
        "repeatable principles, progressions, workflows, mental models, or contrasts (even with zero chalkboard/table frames!);\n"
        "   - `STORY_AND_PACING_TELEMETRY` STRICTLY for dynamic multi-cut narrative films, sports broadcasts without numeric tables, "
        "or chaptered documentaries where cut cadence (>= 1.2 cuts/min) and real semantic acts carry genuine signal "
        "(NEVER choose this when chapters_are_equal_auto_chunks=True and avg_cuts_per_min < 1.2!).\n"
        "5. `entity_disambiguation`: list notes catching duplicate/rounded mentions of the SAME entity "
        "(e.g. '4,000 m rounded hook altitude and 4,326 m summit refer to the SAME mountain observatory — "
        "never compare them as two different places'). Return [] if none apply.\n"
        "6. `recommended_visuals`: 2-4 concrete, substantive visual/diagram/chart recommendations citing "
        "grounded `source_shot_ids` and `fact_ids`."
    )

    try:
        resp = claude_sdk_engine.query_claude_sdk_json(
            prompt=prompt,
            schema=VIDEO_BRIEF_SCHEMA,
            system_prompt=_VIDEO_BRIEF_SYSTEM_PROMPT,
            image_files=None,
            effort="low",
            model="claude-opus-5-5",
            timeout_s=75.0,
        )
        res = resp.get("result") if isinstance(resp, dict) else None
        if not isinstance(res, dict) or not res.get("core_thesis"):
            raise RuntimeError("Empty or malformed Video Brief response")

        brief = {
            "schema_version": 1,
            "status": "ok",
            "selected_chapters_key": sel_key,
            "domain_kind": res["domain_kind"] if res.get("domain_kind") in DOMAIN_KINDS else _infer_domain_kind(video_title, chapter_lines, vf_summary, stratified),
            "core_thesis": str(res.get("core_thesis") or "").strip(),
            "narrative_spine": res.get("narrative_spine") or {},
            "chart_strategy": res["chart_strategy"] if res.get("chart_strategy") in CHART_STRATEGIES else "STORY_AND_PACING_TELEMETRY",
            "chart_strategy_reason": str(res.get("chart_strategy_reason") or "").strip(),
            "entity_disambiguation": [str(x).strip() for x in (res.get("entity_disambiguation") or []) if str(x).strip()],
            "recommended_visuals": list(res.get("recommended_visuals") or [])[:4],
        }
    except Exception as exc:
        brief = _build_fallback_video_brief(
            session=session,
            ledger=ledger,
            visual_facts=visual_facts,
            chapters=chapters,
            stratified_transcript=stratified,
            selected_chapters_key=sel_key,
            error_note=str(exc).strip(),
        )

    try:
        _atomic_write_json(out_path, brief)
    except Exception:
        pass
    return brief


__all__ = [
    "CHART_STRATEGIES",
    "DOMAIN_KINDS",
    "VIDEO_BRIEF_SCHEMA",
    "build_stratified_transcript_v64",
    "build_video_brief",
    "load_video_brief",
]
