"""Anchor-First Parallel 1920x1080 HTML+CSS+Inline SVG Presentation Deck Engine (Master Plan v6.3).

Two public entry points:
  1. `compile_deck_html_v6(...) -> dict`
  2. `edit_deck_slide_html_v6(run_dir: Path, slide_num: int, instruction: str) -> dict`

Pipeline:
  Step 1/5 — Load Approved Style Kit (`approved_style_kit.json`, auto-generating + approving if missing),
             Data Ledger (`ledger.json`), session (`session.json`), and Bucket-B `diagram_refs.json`.
  Step 2/5 — Grounded Storyboard Plan (`claude-opus-5-5`, `effort="low"`, text-only, `timeout_s=75.0`).
  Step 3/5 — Parallel Creative Slide Batch Authoring (`ThreadPoolExecutor(max_workers=4)`,
             `claude-sonnet-5-5`, `effort="low"`, `timeout_s=75.0` per batch), anchored to the
             approved `style_tokens_css` + cover/content slide anchors + `style_ref_sheet.jpg`
             + Bucket-B diagram frames for native HTML+CSS+SVG redrawing.
  Step 4/5 — Single Chromium Batch Render + DOM Physics (`dom_physics_kernel.render_html_slides_artifacts`)
             + 1x Fast `Sonnet low` Vision Style-Check (`style_fidelity_gate.run_fast_vision_style_check`)
             + 1 Parallel Surgical Repair Pass on up to 4 failing slides (fail-open, keeps better version).
  Step 5/5 — Self-contained interactive 16:9 `deck.html` (embedded local SIL-OFL fonts, keyboard nav,
             speaker notes, bidirectional `postMessage` sync with `cadru.html`) + compatible metadata.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import base64
import hashlib
import html as _html
import inspect
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any

from studio.browser_pool import build_active_fonts_css
from studio.claude_sdk_engine import (
    get_llm_trace_file,
    query_claude_sdk_json,
    reset_llm_trace_file,
    set_llm_trace_file,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS_ROOT = WORKSPACE_ROOT / "runs"

_SVG_AND_LEAK_VIOLATION_CODES: frozenset[str] = frozenset({
    "SVG_TEXT_OVERLAP",
    "SVG_HTML_COLLISION",
    "SVG_TEXT_CLIP",
    "TEMPLATE_LEAK",
})

# ==============================================================================
# Lean JSON Schemas (0 forbidden keys, 0 huge enums)
# ==============================================================================

STORYBOARD_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "slides"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "slide_num",
                    "layout_role",
                    "chapter_title",
                    "title",
                    "key_points",
                    "primary_t_s",
                    "fact_ids",
                    "diagram_brief",
                    "diagram_ref_shot_id",
                    "speaker_note",
                ],
                "properties": {
                    "slide_num": {"type": "integer"},
                    "layout_role": {"type": "string"},
                    "chapter_title": {"type": "string"},
                    "title": {"type": "string"},
                    "key_points": {"type": "array", "items": {"type": "string"}},
                    "primary_t_s": {"type": "number"},
                    "fact_ids": {"type": "array", "items": {"type": "string"}},
                    "diagram_brief": {"type": "string"},
                    "diagram_ref_shot_id": {"type": "string"},
                    "speaker_note": {"type": "string"},
                },
            },
        },
    },
}

SLIDE_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["slides"],
    "properties": {
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slide_num", "slide_html", "slide_css"],
                "properties": {
                    "slide_num": {"type": "integer"},
                    "slide_html": {"type": "string"},
                    "slide_css": {"type": "string"},
                },
            },
        },
    },
}

SLIDE_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["slide_num", "slide_html", "slide_css"],
    "properties": {
        "slide_num": {"type": "integer"},
        "slide_html": {"type": "string"},
        "slide_css": {"type": "string"},
    },
}

SLIDE_EDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "layout_role", "speaker_note", "slide_html", "slide_css"],
    "properties": {
        "title": {"type": "string"},
        "layout_role": {"type": "string"},
        "speaker_note": {"type": "string"},
        "slide_html": {"type": "string"},
        "slide_css": {"type": "string"},
    },
}

# ==============================================================================
# General Helpers
# ==============================================================================


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _fmt_ts(t_s: float | None) -> str:
    if t_s is None or not math.isfinite(t_s) or t_s < 0:
        return "0:00"
    sec = int(round(t_s))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(name or "video")).strip("_").lower()
    return (s[:48] or "video")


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
    loaded = _read_json_safe(sdir / "visual_facts.json")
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
    loaded = _read_json_safe(sdir / "video_brief.json")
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
    slide_spec: dict[str, Any],
    vf_by_shot: dict[str, dict[str, Any]],
    vf_items: list[dict[str, Any]],
) -> dict[str, Any] | None:
    sid = str(slide_spec.get("diagram_ref_shot_id") or "").strip()
    if sid:
        if sid in vf_by_shot:
            return vf_by_shot[sid]
        if sid.upper() in vf_by_shot:
            return vf_by_shot[sid.upper()]
    if not vf_items:
        return None
    pt_s = _safe_float(slide_spec.get("primary_t_s"), 0.0) or 0.0
    best: dict[str, Any] | None = None
    best_dist = 35.0
    for it in vf_items:
        it_t = _safe_float(it.get("t_s"), -9999.0)
        if it_t is None:
            continue
        dist = abs(it_t - pt_s)
        if dist <= best_dist:
            best_dist = dist
            best = it
    return best


def _format_visual_fact_dict(vf_item: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(vf_item, dict):
        return None
    out: dict[str, Any] = {
        "shot_id": str(vf_item.get("shot_id") or "").strip(),
        "timecode": str(vf_item.get("timecode") or _fmt_ts(_safe_float(vf_item.get("t_s"), 0.0))).strip(),
        "visual_kind": str(vf_item.get("visual_kind") or "diagram").strip(),
        "title": _humanize_metric_text(str(vf_item.get("title") or "").strip()),
        "exact_transcription": _humanize_metric_text(str(vf_item.get("exact_transcription") or "").strip())[:1100],
    }
    headers = [str(h).strip() for h in (vf_item.get("table_headers") or []) if str(h).strip()]
    if headers:
        out["table_headers"] = headers
    rows = [
        [_humanize_metric_text(c) for c in r]
        for r in (vf_item.get("table_rows") or [])[:8]
        if isinstance(r, list)
    ]
    if rows:
        out["table_rows"] = rows
    rels = [_humanize_metric_text(r) for r in (vf_item.get("relationships") or []) if str(r or "").strip()]
    if rels:
        out["relationships"] = rels[:10]
    nums = [_humanize_metric_text(n) for n in (vf_item.get("key_numbers") or []) if str(n or "").strip()]
    if nums:
        out["key_numbers"] = nums[:10]
    return out


def _format_narrative_spine_block(video_brief: dict[str, Any] | None) -> tuple[str, str]:
    """Return `(prompt_block, real_ending_payoff)` from `video_brief`."""
    if not isinstance(video_brief, dict):
        return "", ""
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

    lines: list[str] = []
    if domain_kind:
        lines.append(f"DOMAIN KIND: {domain_kind}")
    if core_thesis:
        lines.append(f"CORE THESIS: {core_thesis}")
    if hook:
        lines.append(f"OPENING HOOK: {hook}")
    if beats:
        lines.append("ESSENTIAL NARRATIVE BEATS & CAUSAL BRIDGES (MUST cover every essential beat in order):")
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
        lines.append(f"REAL ENDING PAYOFF (FINAL SYNTHESIS SLIDE MUST DELIVER THIS OUTCOME): {ending}")
    if disambig:
        lines.append("ENTITY DISAMBIGUATION (NEVER compare these as distinct entities):")
        for d in disambig[:8]:
            lines.append(f"  - {d}")
    return "\n".join(lines), ending


def _set_status(
    active: bool,
    step: int = 0,
    total_steps: int = 5,
    pct: int = 0,
    stage: str = "",
    detail: str = "",
    job_id: str | None = None,
) -> None:
    try:
        from studio.typst_harness import set_compile_status

        set_compile_status(
            active,
            step=step,
            total_steps=total_steps,
            pct=pct,
            stage=stage,
            detail=detail,
            job_id=job_id,
        )
    except Exception:
        pass


def _read_json_safe(path: Path | None) -> dict[str, Any] | list[Any] | None:
    if not path or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _list_bundled_fonts() -> list[str]:
    try:
        from studio.font_truth import list_available_families

        fams = list_available_families()
        if fams:
            return fams
    except Exception:
        pass
    return [
        "Source Serif 4",
        "Newsreader",
        "Fraunces",
        "Plus Jakarta Sans",
        "Space Grotesk",
        "IBM Plex Sans",
        "Inter",
        "Oswald",
        "Barlow Condensed",
        "Fredoka",
        "JetBrains Mono",
        "STIX Two Math",
        "Noto Sans Symbols 2",
    ]


def _normalize_font_families(raw_fams: Any) -> list[str]:
    bundled = _list_bundled_fonts()
    bundled_map = {f.lower(): f for f in bundled}
    out: list[str] = []
    if isinstance(raw_fams, list):
        for item in raw_fams:
            name = str(item or "").strip().strip("'\"")
            if not name:
                continue
            canonical = bundled_map.get(name.lower())
            if canonical and canonical not in out:
                out.append(canonical)
    if not out:
        out = ["Source Serif 4", "Plus Jakarta Sans", "JetBrains Mono"]
    for util in ("STIX Two Math", "Noto Sans Symbols 2"):
        if util in bundled and util not in out:
            out.append(util)
    return out


# ==============================================================================
# Step 1 Helpers: Style Kit, Chapters, Transcript, Ledger & Bucket-B Diagram Refs
# ==============================================================================


def _resolve_session_and_kit(
    session_dir: Path | None,
    include_framed_photos: bool | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[dict[str, Any]], Path | None]:
    """Load (style_kit, session, ledger, diagram_refs, style_ref_sheet_path)."""
    session: dict[str, Any] = {}
    ledger: dict[str, Any] = {}
    diagram_refs: list[dict[str, Any]] = []
    kit: dict[str, Any] | None = None
    style_ref_sheet: Path | None = None

    if session_dir is not None and session_dir.is_dir():
        sess_raw = _read_json_safe(session_dir / "session.json")
        if isinstance(sess_raw, dict):
            session = sess_raw
        led_raw = _read_json_safe(session_dir / "ledger.json")
        if isinstance(led_raw, dict):
            ledger = led_raw

        # Load or auto-generate + approve the unified style kit
        try:
            from studio.style_preview_engine import (
                approve_style_kit,
                generate_unified_style_preview,
                load_approved_style_kit,
            )

            kit = load_approved_style_kit(session_dir)
            if not isinstance(kit, dict) or not kit.get("style_tokens_css"):
                generate_unified_style_preview(
                    session_dir,
                    include_framed_photos=bool(include_framed_photos) if include_framed_photos is not None else False,
                )
                kit = approve_style_kit(
                    session_dir,
                    include_framed_photos=include_framed_photos,
                )
        except Exception:
            # Fallback: try direct disk read if approved_style_kit.json was already created
            raw_kit = _read_json_safe(session_dir / "approved_style_kit.json")
            if isinstance(raw_kit, dict):
                kit = raw_kit

        # Load Bucket-B diagram refs
        dref_raw = _read_json_safe(session_dir / "diagram_refs.json")
        if isinstance(dref_raw, list):
            diagram_refs = [x for x in dref_raw if isinstance(x, dict)]
        elif isinstance(dref_raw, dict):
            inner = dref_raw.get("diagram_refs") or dref_raw.get("refs") or dref_raw.get("items") or []
            if isinstance(inner, list):
                diagram_refs = [x for x in inner if isinstance(x, dict)]

        if not diagram_refs and isinstance(kit, dict) and isinstance(kit.get("diagram_refs"), list):
            diagram_refs = [x for x in kit["diagram_refs"] if isinstance(x, dict)]

        if not diagram_refs and session:
            try:
                from studio.frame_roles import separate_session_frames

                sep = separate_session_frames(session_dir, session)
                if isinstance(sep, dict):
                    b_refs = sep.get("diagram_refs") or sep.get("bucket_b") or []
                    if isinstance(b_refs, list):
                        diagram_refs = [x for x in b_refs if isinstance(x, dict)]
            except Exception:
                pass

        # Locate style_ref_sheet.jpg
        candidates: list[Path] = []
        if isinstance(kit, dict):
            for key in ("style_ref_sheet_path", "style_ref_sheet_rel"):
                val = str(kit.get(key) or "").strip()
                if val:
                    p = Path(val)
                    candidates.append(p if p.is_absolute() else (session_dir / p))
                    if not p.is_absolute():
                        candidates.append(session_dir.parent / p)
        candidates.append(session_dir / "style_ref_sheet.jpg")
        for cand in candidates:
            if cand.is_file() and cand.stat().st_size > 0:
                style_ref_sheet = cand
                break

    if not isinstance(kit, dict):
        kit = {
            "approved": False,
            "kit_hash": "default",
            "style_name": "Editorial Studio",
            "aesthetic_notes": "Clean high-craft editorial visual identity with rich colored surfaces and crisp typography.",
            "tier": "TIER_3_MINIMAL_CAMERA",
            "font_families": ["Source Serif 4", "Plus Jakarta Sans", "JetBrains Mono"],
            "palette_hexes": ["#111521", "#F5F2EB", "#D95D39", "#2A6F97", "#E9C46A"],
            "style_tokens_css": (
                ":root {\n"
                "  --vb-bg: #111521;\n"
                "  --vb-surface: #1A2033;\n"
                "  --vb-ink: #F5F2EB;\n"
                "  --vb-muted: #B6BED4;\n"
                "  --vb-accent: #D95D39;\n"
                "  --vb-accent-2: #E9C46A;\n"
                "  --vb-font-display: 'Source Serif 4', Georgia, serif;\n"
                "  --vb-font-body: 'Plus Jakarta Sans', sans-serif;\n"
                "  --vb-font-mono: 'JetBrains Mono', monospace;\n"
                "}\n"
            ),
            "preview_cover_slide_html": "",
            "preview_content_slide_html": "",
            "include_framed_photos": False,
        }

    return kit, session, ledger, diagram_refs, style_ref_sheet


def _normalize_chapters(session: dict[str, Any], pkg_data: dict[str, Any] | None, duration_s: float) -> list[dict[str, Any]]:
    raw = session.get("chapters") or (pkg_data or {}).get("chapters") or []
    out: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for idx, ch in enumerate(raw, 1):
            if not isinstance(ch, dict):
                continue
            start_s = _safe_float(ch.get("start_s"), _safe_float(ch.get("start"), 0.0)) or 0.0
            end_s = _safe_float(ch.get("end_s"), _safe_float(ch.get("end"), None))
            out.append({
                "nr": _safe_int(ch.get("nr"), idx),
                "title": str(ch.get("title") or f"Chapter {idx}").strip(),
                "start_s": max(0.0, start_s),
                "end_s": end_s,
                "selected": bool(ch.get("selected", True)),
                "is_ad": bool(ch.get("is_ad", False)),
            })
    if out:
        out.sort(key=lambda c: c["start_s"])
        for i, ch in enumerate(out):
            if ch["end_s"] is None or ch["end_s"] <= ch["start_s"]:
                nxt = out[i + 1]["start_s"] if i + 1 < len(out) else max(duration_s, ch["start_s"] + 30.0)
                ch["end_s"] = max(ch["start_s"] + 1.0, nxt)
    else:
        out = [{
            "nr": 1,
            "title": "Full Video",
            "start_s": 0.0,
            "end_s": max(60.0, duration_s),
            "selected": True,
            "is_ad": False,
        }]
    return out


def _filter_selected_chapters(
    all_chapters: list[dict[str, Any]],
    selected_chapters: list[Any] | None,
) -> list[dict[str, Any]]:
    """Filter chapters respecting dicts with `selected`, ints (`nr`/index), or title strings."""
    non_ad = [c for c in all_chapters if not c.get("is_ad")]
    if not non_ad:
        non_ad = list(all_chapters)

    if selected_chapters is None:
        chosen = [c for c in non_ad if c.get("selected", True)]
        return chosen or non_ad

    if not isinstance(selected_chapters, list) or not selected_chapters:
        return non_ad

    # Inspect element types cleanly
    has_dicts = any(isinstance(x, dict) for x in selected_chapters)
    if has_dicts:
        wanted_nrs: set[int] = set()
        wanted_titles: set[str] = set()
        for item in selected_chapters:
            if not isinstance(item, dict):
                continue
            if item.get("is_ad"):
                continue
            if item.get("selected") is False:
                continue
            nr = _safe_int(item.get("nr"), -1)
            if nr > 0:
                wanted_nrs.add(nr)
            t = str(item.get("title") or "").strip().lower()
            if t:
                wanted_titles.add(t)
        matched = [
            c for c in non_ad
            if (c["nr"] in wanted_nrs) or (c["title"].strip().lower() in wanted_titles)
        ]
        if matched:
            return matched
        # If passed chapter dicts weren't in session, normalize them directly
        direct: list[dict[str, Any]] = []
        for idx, item in enumerate(selected_chapters, 1):
            if isinstance(item, dict) and item.get("selected", True) and not item.get("is_ad"):
                s = _safe_float(item.get("start_s"), _safe_float(item.get("start"), 0.0)) or 0.0
                e = _safe_float(item.get("end_s"), _safe_float(item.get("end"), s + 60.0)) or (s + 60.0)
                direct.append({
                    "nr": _safe_int(item.get("nr"), idx),
                    "title": str(item.get("title") or f"Chapter {idx}").strip(),
                    "start_s": max(0.0, s),
                    "end_s": max(s + 1.0, e),
                    "selected": True,
                    "is_ad": False,
                })
        return direct or non_ad

    wanted_ints: set[int] = set()
    wanted_strs: set[str] = set()
    for item in selected_chapters:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            wanted_ints.add(item)
        elif isinstance(item, str):
            s = item.strip()
            if s.isdigit():
                wanted_ints.add(int(s))
            elif s:
                wanted_strs.add(s.lower())

    matched = [
        c for idx, c in enumerate(non_ad, 1)
        if (c["nr"] in wanted_ints) or (idx in wanted_ints) or (c["title"].strip().lower() in wanted_strs)
    ]
    return matched or non_ad


def _time_in_chapters(t_s: float | None, chapters: list[dict[str, Any]], pad_s: float = 1.5) -> bool:
    if t_s is None or not chapters:
        return True
    for ch in chapters:
        if (ch["start_s"] - pad_s) <= t_s <= (ch["end_s"] + pad_s):
            return True
    return False


def _chapter_for_time(t_s: float | None, chapters: list[dict[str, Any]]) -> str:
    if not chapters:
        return "Overview"
    if t_s is None:
        return chapters[0]["title"]
    for ch in chapters:
        if ch["start_s"] - 1.0 <= t_s <= ch["end_s"] + 1.0:
            return ch["title"]
    best = min(chapters, key=lambda c: abs((c["start_s"] + c["end_s"]) * 0.5 - t_s))
    return best["title"]


def _condense_transcript_evenly(
    transcript: list[dict[str, Any]],
    selected_chapters: list[dict[str, Any]],
    max_chars: int = 20000,
    *,
    session_data: dict[str, Any] | None = None,
    raw_selected_chapters: list[Any] | None = None,
) -> str:
    """Condense transcript to <= max_chars with balanced per-chapter coverage + opening/ending."""
    if not transcript:
        return "(no transcript available)"

    # Prefer shared v6.4 stratified builder when available
    try:
        from studio.video_brief import build_stratified_transcript_v64

        if session_data and isinstance(session_data, dict):
            sess_arg = dict(session_data)
            if not sess_arg.get("transcript"):
                sess_arg["transcript"] = transcript
            res_v64 = build_stratified_transcript_v64(
                sess_arg,
                selected_chapters=raw_selected_chapters or selected_chapters,
                max_chars=max_chars,
            )
            if isinstance(res_v64, str) and res_v64.strip():
                return res_v64.strip()
    except Exception:
        pass

    # Bucket segments by selected chapter (deducting header overhead so final chapters never clip)
    buckets: list[tuple[dict[str, Any], list[str]]] = []
    for ch in selected_chapters:
        lines: list[str] = []
        for seg in transcript:
            if not isinstance(seg, dict):
                continue
            t = _safe_float(seg.get("t_s"), _safe_float(seg.get("t"), None))
            txt = re.sub(r"\s+", " ", str(seg.get("text") or "").strip())
            if not txt:
                continue
            if t is not None and (ch["start_s"] - 1.0 <= t <= ch["end_s"] + 1.0):
                lines.append(f"[{_fmt_ts(t)}|{t:.1f}s] {txt}")
        buckets.append((ch, lines))

    if not any(lines for _, lines in buckets):
        all_lines = []
        for seg in transcript:
            if not isinstance(seg, dict):
                continue
            t = _safe_float(seg.get("t_s"), _safe_float(seg.get("t"), 0.0)) or 0.0
            txt = re.sub(r"\s+", " ", str(seg.get("text") or "").strip())
            if txt:
                all_lines.append(f"[{_fmt_ts(t)}|{t:.1f}s] {txt}")
        if not all_lines:
            return "(no transcript available)"
        avg_l = max(24, sum(len(x) + 1 for x in all_lines) // len(all_lines))
        keep_n = max(6, max_chars // avg_l)
        if len(all_lines) <= keep_n:
            return "\n".join(all_lines)[:max_chars]
        picked_all = [all_lines[round(i * (len(all_lines) - 1) / (keep_n - 1))] for i in range(keep_n)]
        return "\n".join(picked_all)[:max_chars]

    headers = [f"### {ch['title']} ({_fmt_ts(ch['start_s'])} - {_fmt_ts(ch['end_s'])})" for ch, _ in buckets]
    overhead = sum(len(h) + 3 for h in headers)
    usable_chars = max(400, max_chars - overhead)
    total_dur = sum(max(1.0, (ch["end_s"] or 0.0) - ch["start_s"]) for ch, _ in buckets)
    min_per_ch = min(280, usable_chars // max(1, len(buckets)))
    distributable = max(0, usable_chars - min_per_ch * len(buckets))

    out_parts: list[str] = []
    for (ch, lines), hdr in zip(buckets, headers):
        ch_dur = max(1.0, (ch["end_s"] or 0.0) - ch["start_s"])
        ch_budget = min_per_ch + int(distributable * (ch_dur / total_dur))
        if not lines:
            out_parts.append(hdr + "\n(no spoken lines)")
            continue
        raw_block = "\n".join(lines)
        if len(raw_block) <= ch_budget:
            out_parts.append(hdr + "\n" + raw_block)
        else:
            avg_line = max(20, len(raw_block) // max(1, len(lines)))
            keep_n = max(4, ch_budget // (avg_line + 1))
            chosen: list[str] = []
            acc_len = 0
            for i in range(keep_n):
                idx = round(i * (len(lines) - 1) / max(1, keep_n - 1))
                ln = lines[idx]
                if acc_len + len(ln) + 1 > ch_budget and chosen:
                    break
                chosen.append(ln)
                acc_len += len(ln) + 1
            out_parts.append(hdr + "\n" + "\n".join(chosen))

    final_txt = "\n\n".join(out_parts)
    if len(final_txt) > max_chars:
        # Trim middle if needed, preserving first chapter hook + final chapter ending
        last_block = out_parts[-1]
        keep_head = max(120, max_chars - len(last_block) - 16)
        final_txt = final_txt[:keep_head].rstrip() + "\n...\n" + last_block
        if len(final_txt) > max_chars:
            final_txt = final_txt[:max_chars]
    return final_txt


def _extract_ledger_facts(
    ledger: dict[str, Any],
    selected_chapters: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    """Return (is_t0, admissible_facts_in_selected_chapters) respecting ASR-primary conflict rules."""
    tier = str(ledger.get("tier") or "").strip().upper()
    is_t0 = tier == "T0"
    raw_facts = ledger.get("facts") or []
    if is_t0 or not isinstance(raw_facts, list):
        return is_t0, []

    facts: list[dict[str, Any]] = []
    for f in raw_facts:
        if not isinstance(f, dict):
            continue
        if f.get("admissible") is False:
            continue
        anchors = f.get("anchors") if isinstance(f.get("anchors"), dict) else {}
        spoken = anchors.get("spoken") if isinstance(anchors.get("spoken"), dict) else {}
        visual = anchors.get("visual") if isinstance(anchors.get("visual"), dict) else {}
        conflict = f.get("conflict") if isinstance(f.get("conflict"), dict) else {}

        # Resolve primary timestamp & text (ASR-primary on conflict!)
        t_s: float | None = None
        if conflict.get("flag") and spoken.get("t_s") is not None:
            t_s = _safe_float(spoken.get("t_s"))
        else:
            pjs = str(f.get("primary_jump_source") or "spoken").lower()
            if pjs == "visual" and visual.get("t_s") is not None:
                t_s = _safe_float(visual.get("t_s"))
            elif spoken.get("t_s") is not None:
                t_s = _safe_float(spoken.get("t_s"))
            elif visual.get("t_s") is not None:
                t_s = _safe_float(visual.get("t_s"))

        if not _time_in_chapters(t_s, selected_chapters):
            continue

        disp = _humanize_metric_text(str(f.get("display_text") or f.get("raw_text") or "").strip())
        if conflict.get("flag") and conflict.get("spoken_text"):
            disp = _humanize_metric_text(str(conflict.get("spoken_text")).strip())
        if not disp:
            continue

        facts.append({
            "fact_id": str(f.get("fact_id") or "").strip(),
            "display_text": disp,
            "entity": str(f.get("entity") or "").strip(),
            "t_s": round(t_s, 1) if t_s is not None else 0.0,
            "shot_id": str(visual.get("shot_id") or "").strip() or None,
            "quote": _humanize_metric_text(str(spoken.get("quote") or "").strip())[:140],
        })
    return False, facts[:80]


def _resolve_diagram_ref_path(ref: dict[str, Any], session_dir: Path | None) -> Path | None:
    if session_dir is None:
        return None
    shot_id = str(ref.get("shot_id") or "").strip()
    cands: list[Path] = []
    for k in ("path", "frame_rel", "thumb_rel"):
        raw = str(ref.get(k) or "").strip()
        if raw:
            p = Path(raw)
            cands.append(p if p.is_absolute() else (session_dir / p))
            if not p.is_absolute():
                cands.append(session_dir.parent / p)
    if shot_id:
        cands.append(session_dir / "frames" / f"{shot_id}.jpg")
        cands.append(session_dir / "thumbs" / f"{shot_id}.jpg")
    for c in cands:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def _filter_diagram_refs(
    diagram_refs: list[dict[str, Any]],
    selected_chapters: list[dict[str, Any]],
    session_dir: Path | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ref in diagram_refs:
        if not isinstance(ref, dict):
            continue
        sid = str(ref.get("shot_id") or "").strip()
        if not sid or sid in seen:
            continue
        t_s = _safe_float(ref.get("t_s"), 0.0) or 0.0
        if not _time_in_chapters(t_s, selected_chapters):
            continue
        resolved = _resolve_diagram_ref_path(ref, session_dir)
        seen.add(sid)
        out.append({
            "shot_id": sid,
            "t_s": round(t_s, 1),
            "ocr_text": re.sub(r"\s+", " ", str(ref.get("ocr_text") or "").strip())[:220],
            "summary_hint": str(ref.get("summary_hint") or "").strip()[:160],
            "resolved_path": str(resolved) if resolved else "",
        })
    return out[:16]


def _compute_target_slide_count(selected_chapters: list[dict[str, Any]], duration_s: float) -> int:
    sel_dur = sum(max(0.0, (c["end_s"] or 0.0) - c["start_s"]) for c in selected_chapters)
    eff_dur = sel_dur if sel_dur > 30.0 else duration_s
    if eff_dur <= 300.0:
        base = 8
    elif eff_dur <= 600.0:
        base = 9
    elif eff_dur <= 1000.0:
        base = 10
    elif eff_dur <= 1500.0:
        base = 11
    elif eff_dur <= 2400.0:
        base = 12
    elif eff_dur <= 3300.0:
        base = 13
    elif eff_dur <= 4500.0:
        base = 14
    else:
        base = 15
    ch_floor = min(15, max(8, len(selected_chapters) + 2))
    return max(8, min(15, max(base, ch_floor)))


def _split_into_batches(slides: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split slides into 3-4 batches of 3-4 slides each (or 1-2 batches for tiny decks)."""
    n = len(slides)
    if n <= 3:
        return [slides] if slides else []
    if n <= 6:
        k = 2
    elif n <= 11:
        k = 3
    else:
        k = 4
    batches: list[list[dict[str, Any]]] = []
    q, r = divmod(n, k)
    start = 0
    for i in range(k):
        sz = q + (1 if i < r else 0)
        if sz > 0:
            batches.append(slides[start : start + sz])
            start += sz
    return batches


# ==============================================================================
# HTML/CSS Sanitizer, Scoper & Inline SVG ID Namespacer
# ==============================================================================

_STYLE_TAG_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.IGNORECASE | re.DOTALL)
_SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_DANGEROUS_TAG_RE = re.compile(
    r"<(iframe|object|embed|applet|link|meta|base)\b[^>]*?(?:/>|>.*?</\1>|>)",
    re.IGNORECASE | re.DOTALL,
)
_EVENT_ATTR_RE = re.compile(r"""\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_JS_URL_RE = re.compile(r"""(href|src|xlink:href)\s*=\s*(["'])\s*javascript:[^"']*\2""", re.IGNORECASE)
_EXT_ATTR_URL_RE = re.compile(
    r"""(?<!xmlns)(?<!xmlns:xlink)\b(src|href|xlink:href|poster)\s*=\s*(["'])\s*https?://[^"']*\2""",
    re.IGNORECASE,
)
_CSS_EXT_URL_RE = re.compile(r"""url\(\s*(['"]?)\s*https?://[^)]*\1\s*\)""", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(r"@import\b[^;]+;?", re.IGNORECASE)
_CSS_FONTFACE_RE = re.compile(r"@font-face\s*\{[^}]*\}", re.IGNORECASE | re.DOTALL)
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_SVG_IMAGE_TAG_RE = re.compile(r"<image\b[^>]*(?:/>|>.*?</image>)", re.IGNORECASE | re.DOTALL)
_SECTION_OPEN_RE = re.compile(r"^\s*<section\b([^>]*)>(.*)</section>\s*$", re.IGNORECASE | re.DOTALL)


def _namespace_svg_ids(html_str: str, prefix: str) -> str:
    """Prefix SVG element IDs & references inside a slide so multi-slide `<defs>` never collide."""
    if "<svg" not in html_str.lower():
        return html_str
    ids = set(re.findall(r'\bid\s*=\s*"([^"]+)"', html_str))
    ids.update(re.findall(r"\bid\s*=\s*'([^']+)'", html_str))
    if not ids:
        return html_str
    out = html_str
    for raw_id in sorted(ids, key=len, reverse=True):
        if raw_id.startswith(prefix):
            continue
        new_id = f"{prefix}{raw_id}"
        esc = re.escape(raw_id)
        out = re.sub(rf'\bid\s*=\s*"{esc}"', f'id="{new_id}"', out)
        out = re.sub(rf"\bid\s*=\s*'{esc}'", f"id='{new_id}'", out)
        out = re.sub(rf"url\(\s*#{esc}\s*\)", f"url(#{new_id})", out)
        out = re.sub(rf'(xlink:href|href)\s*=\s*"#{esc}"', rf'\1="#{new_id}"', out)
        out = re.sub(rf"(xlink:href|href)\s*=\s*'#{esc}'", rf"\1='#{new_id}'", out)
    return out


def _embed_local_img_if_allowed(tag: str, session_dir: Path | None) -> str:
    """When `use_framed_photos=True`, inline safe local session images as data URIs; drop external URLs."""
    m = re.search(r"""\bsrc\s*=\s*(["'])([^"']+)\1""", tag, re.IGNORECASE)
    if not m:
        return ""
    src = m.group(2).strip()
    if src.startswith("data:image/"):
        return tag
    if src.startswith(("http://", "https://", "//", "javascript:")):
        return ""
    if session_dir is not None:
        # Resolve only inside session_dir or session_dir.parent
        allowed_root = session_dir.parent.resolve()
        cands = [session_dir / src, session_dir.parent / src]
        for c in cands:
            try:
                rc = c.resolve()
                if rc.is_relative_to(allowed_root) and rc.is_file():
                    ext = rc.suffix.lower().lstrip(".") or "jpeg"
                    mime = "image/png" if ext == "png" else ("image/webp" if ext == "webp" else "image/jpeg")
                    b64 = base64.b64encode(rc.read_bytes()).decode("ascii")
                    return tag[: m.start(2)] + f"data:{mime};base64,{b64}" + tag[m.end(2) :]
            except Exception:
                continue
    return ""


def _sanitize_slide_html_and_extract_css(
    raw_html: str,
    slide_num: int,
    primary_t_s: float | None,
    *,
    use_framed_photos: bool = False,
    session_dir: Path | None = None,
) -> tuple[str, str]:
    """Sanitize a slide's HTML, extract any embedded `<style>`, enforce 1920x1080 `<section class="slide">`."""
    txt = str(raw_html or "").strip()
    # Strip markdown fences if LLM wrapped HTML
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()

    extracted_css_parts: list[str] = []

    def _collect_style(m: re.Match[str]) -> str:
        extracted_css_parts.append(m.group(1) or "")
        return ""

    txt = _STYLE_TAG_RE.sub(_collect_style, txt)
    txt = _SCRIPT_TAG_RE.sub("", txt)
    txt = _DANGEROUS_TAG_RE.sub("", txt)
    txt = _EVENT_ATTR_RE.sub("", txt)
    txt = _JS_URL_RE.sub(r'\1="#"', txt)
    txt = _EXT_ATTR_URL_RE.sub(r'\1=""', txt)
    txt = _CSS_EXT_URL_RE.sub("none", txt)

    if not use_framed_photos:
        txt = _IMG_TAG_RE.sub("", txt)
        txt = _SVG_IMAGE_TAG_RE.sub("", txt)
    else:
        txt = _IMG_TAG_RE.sub(lambda m: _embed_local_img_if_allowed(m.group(0), session_dir), txt)

    txt = _namespace_svg_ids(txt, f"s{slide_num:02d}_")

    t_val = round(float(primary_t_s), 1) if (primary_t_s is not None and math.isfinite(float(primary_t_s))) else 0.0
    t_str = f"{t_val:.1f}"

    m_sec = _SECTION_OPEN_RE.match(txt)
    extra_classes: list[str] = ["slide"]
    extra_inline_style = ""
    inner_html = txt
    if m_sec:
        attrs = m_sec.group(1) or ""
        inner_html = m_sec.group(2) or ""
        cm = re.search(r"""\bclass\s*=\s*(["'])([^"']*)\1""", attrs, re.IGNORECASE)
        if cm:
            for c in cm.group(2).split():
                if c and c not in extra_classes:
                    extra_classes.append(c)
        sm = re.search(r"""\bstyle\s*=\s*(["'])([^"']*)\1""", attrs, re.IGNORECASE)
        if sm:
            extra_inline_style = sm.group(2).strip().rstrip(";")

    base_style = "width:1920px;height:1080px;position:relative;overflow:hidden;"
    merged_style = f"{extra_inline_style};{base_style}" if extra_inline_style else base_style
    class_attr = " ".join(extra_classes)

    normalized = (
        f'<section class="{_html.escape(class_attr)}" '
        f'data-slide-num="{slide_num}" data-t="{t_str}" '
        f'style="{_html.escape(merged_style)}">\n'
        f"{inner_html.strip()}\n"
        f"</section>"
    )
    normalized = _humanize_html_text_nodes(normalized)
    return normalized, "\n".join(extracted_css_parts).strip()


def _extract_root_classes(slide_html: str) -> set[str]:
    m = re.match(r"^\s*<section\b([^>]*)>", str(slide_html or ""), re.IGNORECASE)
    if not m:
        return {"slide"}
    cm = re.search(r"""\bclass\s*=\s*(["'])([^"']*)\1""", m.group(1) or "", re.IGNORECASE)
    if not cm:
        return {"slide"}
    return {c.strip() for c in cm.group(2).split() if c.strip()}


def _sanitize_and_scope_css(
    raw_css: str,
    slide_num: int,
    root_classes: set[str] | list[str] | None = None,
) -> str:
    """Sanitize and scope per-slide CSS cleanly to `section.slide[data-slide-num="N"]`."""
    css = str(raw_css or "").strip()
    if not css:
        return ""
    if css.startswith("```"):
        css = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", css)
        css = re.sub(r"\s*```$", "", css).strip()
    css = _CSS_IMPORT_RE.sub("", css)
    css = _CSS_FONTFACE_RE.sub("", css)
    css = _CSS_EXT_URL_RE.sub("none", css)
    css = re.sub(r"expression\s*\([^)]*\)", "", css, flags=re.IGNORECASE)
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

    scope = f'section.slide[data-slide-num="{slide_num}"]'
    rclasses = {str(c).strip() for c in (root_classes or []) if str(c).strip() and str(c).strip() != "slide"}

    def _scope_selector_list(sel_text: str) -> str:
        parts: list[str] = []
        for raw_sel in sel_text.split(","):
            s = raw_sel.strip()
            if not s:
                continue
            if f'data-slide-num="{slide_num}"' in s or f"data-slide-num='{slide_num}'" in s:
                parts.append(s)
                continue
            if s in (":root", "html", "body", ".slide", "section.slide", "section"):
                parts.append(scope)
                continue
            m_lead = re.match(r"^(?:section)?\.slide(\b|[.:#\[>\s+~])(.*)$", s)
            if m_lead:
                tail = (m_lead.group(1) + m_lead.group(2))
                tail_s = tail.lstrip()
                if not tail_s:
                    parts.append(scope)
                elif tail and tail[0] in (".", ":", "#", "["):
                    parts.append(f"{scope}{tail}")
                else:
                    parts.append(f"{scope} {tail_s}")
                continue
            matched_root = False
            for rc in sorted(rclasses, key=len, reverse=True):
                m_rc = re.match(rf"^(?:section)?\.{re.escape(rc)}($|[.:#\[>\s+~])(.*)$", s)
                if m_rc:
                    tail = (m_rc.group(1) + m_rc.group(2))
                    tail_s = tail.lstrip()
                    if not tail_s:
                        parts.append(f"{scope}.{rc}")
                    elif tail and tail[0] in (".", ":", "#", "["):
                        parts.append(f"{scope}.{rc}{tail}")
                    else:
                        parts.append(f"{scope}.{rc} {tail_s}")
                    matched_root = True
                    break
            if matched_root:
                continue
            parts.append(f"{scope} {s}")
        return ", ".join(parts)

    out: list[str] = []
    i = 0
    n = len(css)
    while i < n:
        while i < n and css[i].isspace():
            i += 1
        if i >= n:
            break
        brace = css.find("{", i)
        if brace < 0:
            break
        header = css[i:brace].strip()
        # Find matching closing brace
        depth = 1
        j = brace + 1
        while j < n and depth > 0:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
            j += 1
        body = css[brace + 1 : j - 1].strip()
        i = j

        if not header or not body:
            continue
        low_h = header.lower()
        if low_h.startswith(("@keyframes", "@-webkit-keyframes", "@page")):
            # Skip @page overrides from slides; keep @keyframes
            if not low_h.startswith("@page"):
                out.append(f"{header} {{ {body} }}")
        elif low_h.startswith(("@media", "@supports")):
            inner_scoped = _sanitize_and_scope_css(body, slide_num, root_classes=rclasses)
            if inner_scoped:
                out.append(f"{header} {{\n{inner_scoped}\n}}")
        elif low_h.startswith("@"):
            continue
        else:
            scoped_h = _scope_selector_list(header)
            if scoped_h:
                out.append(f"{scoped_h} {{ {body} }}")

    return "\n".join(out)


def _build_fallback_slide(plan_item: dict[str, Any], kit: dict[str, Any]) -> tuple[str, str]:
    """Fail-safe 1920x1080 HTML+CSS slide using approved style tokens if an LLM batch omits a slide."""
    sn = _safe_int(plan_item.get("slide_num"), 1)
    title = _html.escape(str(plan_item.get("title") or f"Slide {sn}"))
    chapter = _html.escape(str(plan_item.get("chapter_title") or "Overview"))
    t_s = _safe_float(plan_item.get("primary_t_s"), 0.0) or 0.0
    pts = [str(p).strip() for p in (plan_item.get("key_points") or []) if str(p).strip()][:4]
    palette = kit.get("palette_hexes") or ["#141824", "#F5F2EB", "#D95D39"]
    bg_fallback = str(palette[0]) if len(palette) > 0 else "#141824"
    ink_fallback = str(palette[1]) if len(palette) > 1 else "#F5F2EB"
    acc_fallback = str(palette[2]) if len(palette) > 2 else "#D95D39"

    bullets_html = "".join(
        f'<li class="fb-pt" data-t="{t_s:.1f}"><span class="fb-dot"></span><span>{_html.escape(p)}</span></li>'
        for p in pts
    )
    slide_html = f"""<section class="slide fb-slide" data-slide-num="{sn}" data-t="{t_s:.1f}" style="width:1920px;height:1080px;position:relative;overflow:hidden;">
  <div class="fb-wrap">
    <div class="fb-kicker" data-t="{t_s:.1f}">{chapter}</div>
    <h1 class="fb-title">{title}</h1>
    <ul class="fb-list">{bullets_html}</ul>
    <div class="fb-foot">Slide {sn:02d}</div>
  </div>
</section>"""
    slide_css = f"""
.fb-slide {{
  background: var(--vb-bg, {bg_fallback});
  color: var(--vb-ink, {ink_fallback});
  font-family: var(--vb-font-body, 'Plus Jakarta Sans', sans-serif);
}}
.fb-wrap {{
  padding: 96px 128px;
  height: 100%;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.fb-kicker {{
  font-size: 24px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--vb-accent, {acc_fallback});
  font-weight: 700;
}}
.fb-title {{
  font-family: var(--vb-font-display, 'Source Serif 4', serif);
  font-size: 68px;
  line-height: 1.12;
  max-width: 1500px;
  margin: 24px 0 36px;
}}
.fb-list {{
  list-style: none;
  display: flex;
  flex-direction: column;
  gap: 28px;
  max-width: 1480px;
  flex: 1;
}}
.fb-pt {{
  display: flex;
  align-items: flex-start;
  gap: 22px;
  font-size: 32px;
  line-height: 1.42;
}}
.fb-dot {{
  width: 14px;
  height: 14px;
  border-radius: 50%;
  margin-top: 14px;
  flex-shrink: 0;
  background: var(--vb-accent, {acc_fallback});
}}
.fb-foot {{
  font-size: 22px;
  opacity: 0.72;
}}
"""
    return slide_html, slide_css


# ==============================================================================
# Step 2/5: Grounded Storyboard Plan (`claude-opus-5-5`, `effort="low"`)
# ==============================================================================


def _run_storyboard_plan(
    *,
    video_title: str,
    duration_s: float,
    lang_label: str,
    target_slides: int,
    selected_chapters: list[dict[str, Any]],
    transcript_condensed: str,
    is_t0: bool,
    ledger_facts: list[dict[str, Any]],
    diagram_refs: list[dict[str, Any]],
    kit: dict[str, Any],
    video_brief: dict[str, Any] | None = None,
    visual_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chapters_block = "\n".join(
        f"- Ch {c['nr']}: {c['title']} ({_fmt_ts(c['start_s'])} - {_fmt_ts(c['end_s'])}, {c['start_s']:.1f}s..{c['end_s']:.1f}s)"
        for c in selected_chapters
    )
    if is_t0 or not ledger_facts:
        facts_block = "(T0 / NO VERIFIED NUMERIC FACTS — do NOT invent statistics, percentages, or KPIs!)"
    else:
        facts_block = "\n".join(
            f"- {f['fact_id']} | {f['display_text']} | entity={f['entity']} | t={f['t_s']:.1f}s"
            + (f" | shot={f['shot_id']}" if f.get("shot_id") else "")
            for f in ledger_facts
        )
    vf_by_shot, _ = _index_visual_facts(visual_facts)
    if diagram_refs:
        dref_lines: list[str] = []
        for d in diagram_refs:
            sid_str = str(d["shot_id"])
            vf_m = vf_by_shot.get(sid_str) or vf_by_shot.get(sid_str.upper())
            if vf_m:
                vf_note = (
                    f" | VISUAL_FACT[{vf_m.get('visual_kind') or 'diagram'}]: "
                    f"{vf_m.get('title') or ''} — {_humanize_metric_text(str(vf_m.get('exact_transcription') or '')[:140])}"
                )
            else:
                vf_note = ""
            dref_lines.append(
                f"- {d['shot_id']} (t={d['t_s']:.1f}s): OCR=\"{d['ocr_text']}\" {d['summary_hint']}{vf_note}"
            )
        drefs_block = "\n".join(dref_lines)
    else:
        drefs_block = "(no Bucket-B diagram frames detected — design original conceptual SVG diagrams from transcript)"

    spine_block, real_ending_payoff = _format_narrative_spine_block(video_brief)
    spine_section = f"\nNARRATIVE SPINE & ENDING PAYOFF (MANDATORY COVERAGE):\n{spine_block}\n" if spine_block else ""
    ending_rule = (
        f"2. Slide 1 MUST be a dramatic `cover` / title opener; the final slide MUST be a `synthesis` / closing takeaway delivering the REAL ENDING PAYOFF (`{real_ending_payoff[:180]}`) — NEVER merely repeating the intro!"
        if real_ending_payoff
        else "2. Slide 1 MUST be a dramatic `cover` / title opener; the final slide MUST be a `synthesis` / closing takeaway stating the real ending/payoff — NEVER merely repeating the intro!"
    )

    system_prompt = (
        "You are a World-Class Editorial Presentation Architect planning a 1920x1080 widescreen visual deck "
        "faithfully grounded in a video's transcript, narrative spine, verified Data Ledger facts, and real video diagrams. "
        "Every slide must advance a cohesive narrative arc, cover ALL essential chapters through the real ending payoff, "
        "and assign relevant Bucket-B video diagrams (`diagram_ref_shot_id`) so downstream visual authors "
        "can redraw them natively in HTML+CSS+Inline SVG in the video's exact visual identity."
    )

    prompt = f"""Plan a {target_slides}-slide 1920x1080 presentation deck in {lang_label} for this video.

VIDEO: "{video_title}" (duration {_fmt_ts(duration_s)}, {duration_s:.1f}s)
APPROVED VISUAL IDENTITY: {kit.get('style_name', 'Editorial')} ({kit.get('tier', '')}) — {str(kit.get('aesthetic_notes') or '')[:320]}
{spine_section}
SELECTED CHAPTERS (MUST cover ALL of these evenly from start to finish!):
{chapters_block}

VERIFIED DATA LEDGER FACTS (ONLY use numbers from this list; cite `fact_ids` accurately):
{facts_block}

BUCKET-B VIDEO DIAGRAM REFS (assign exact `shot_id` to `diagram_ref_shot_id` on slides whose concept matches that real video diagram — leave `""` if no diagram ref fits):
{drefs_block}

CONDENSED TIMESTAMPED TRANSCRIPT:
{transcript_condensed}

RULES:
1. Return EXACTLY {target_slides} slides (numbered 1..{target_slides}), enforcing **proportional chapter coverage across the full duration** so every non-AD chapter/act gets fair slide budget proportional to its length and importance (NEVER squeeze a 15-20 minute Q&A, proof, or ending arc into a single cluttered collage slide!).
{ending_rule}
3. **Explicit Causal Bridges:** Write slide titles, `key_points`, and `speaker_note` transitions with explicit causal progression (`but / therefore / which forces / yet`) between consecutive slides so the deck reads as one continuous argument rather than disconnected fact cards.
4. Vary `layout_role` across slides (e.g., `cover`, `chapter-opener`, `diagram-explainer`, `split-insight`, `mechanism-flow`, `comparison`, `metric-spotlight`, `equation-breakdown`, `timeline`, `synthesis`).
5. Each slide's `title` should be punchy (<= 9 words), `key_points` should have 2-4 crisp bullets (<= 16 words each), `primary_t_s` MUST be a real timestamp in seconds from the transcript/chapter, and `diagram_brief` must give a concrete visual layout & inline-SVG diagram specification.
6. **STRICT SOURCE GROUNDING, CONCLUSION HONESTY & ZERO FABRICATED PLOTS:**
   - NEVER claim a stronger conclusion than the speaker! If experimental data analysis is still ongoing (e.g., "still analyzing data"), the headline/verdict MUST state that analysis is underway (e.g., "Analysis Underway"), NOT "Einstein Holds" or "Confirmed".
   - NEVER fabricate statistics or numbers from casual speech (`a minute` != `2 minutes`; NEVER invent `31 years`, percentages, or fake labels like `Town A/B/C` or invented fretboard/chord labels).
   - NEVER specify a fabricated numeric curve or invented axis range (e.g., an invented `-200..200` error plot) in `diagram_brief`: any numeric plot MUST use verified data points from `ledger.json` or `visual_facts.json`; otherwise specify a clean conceptual diagram without invented numeric axes!
   - NEVER put monospace timestamps (`ARGUMENT · 34:27`, `▶ 04:31`, `00:06`) or internal template placeholders (`HERO`, `KEY STAT`, `short bar`, `click to seek`, `outcomes not legible`) in `chapter_title`, `title`, or `key_points` — use clean editorial chapter labels (`I · THE QUESTION`, `THE CLIMB`) while keeping timestamps strictly in `primary_t_s`.
7. Strictly write all text in {lang_label}. Zero hallucinated numbers! NEVER use raw scientific float strings like `5.18e+14` or `5e+10` — always write human-readable forms (`518 trillion`, `50 billion`, `2.89 × 10⁻¹³`)."""

    resp = query_claude_sdk_json(
        prompt=prompt,
        schema=STORYBOARD_PLAN_SCHEMA,
        system_prompt=system_prompt,
        effort="low",
        model="claude-opus-5-5",
        timeout_s=75.0,
    )
    res = resp.get("result") or {}
    raw_slides = res.get("slides") if isinstance(res.get("slides"), list) else []
    if not raw_slides:
        raise RuntimeError("Storyboard planner returned empty slides list")

    # Normalize & bound slide count cleanly
    norm_slides: list[dict[str, Any]] = []
    valid_dref_ids = {d["shot_id"] for d in diagram_refs}
    for idx, sl in enumerate(raw_slides[:15], 1):
        if not isinstance(sl, dict):
            continue
        t_s = _safe_float(sl.get("primary_t_s"), 0.0) or 0.0
        t_s = max(0.0, min(duration_s, t_s)) if duration_s > 0 else max(0.0, t_s)
        dref_id = str(sl.get("diagram_ref_shot_id") or "").strip()
        if dref_id and dref_id not in valid_dref_ids:
            dref_id = ""
        norm_slides.append({
            "slide_num": idx,
            "layout_role": str(sl.get("layout_role") or ("cover" if idx == 1 else "diagram-explainer")).strip(),
            "chapter_title": str(sl.get("chapter_title") or _chapter_for_time(t_s, selected_chapters)).strip(),
            "title": _humanize_metric_text(str(sl.get("title") or f"Slide {idx}").strip()),
            "key_points": [_humanize_metric_text(str(p).strip()) for p in (sl.get("key_points") or []) if str(p).strip()][:5],
            "primary_t_s": round(t_s, 1),
            "fact_ids": [str(fid).strip() for fid in (sl.get("fact_ids") or []) if str(fid).strip()],
            "diagram_brief": _humanize_metric_text(str(sl.get("diagram_brief") or "").strip()),
            "diagram_ref_shot_id": dref_id,
            "speaker_note": _humanize_metric_text(str(sl.get("speaker_note") or "").strip()),
        })

    return {
        "title": _humanize_metric_text(str(res.get("title") or video_title).strip()),
        "summary": _humanize_metric_text(str(res.get("summary") or "").strip()),
        "slides": norm_slides,
        "model": resp.get("model") or "claude-opus-5-5",
    }


# ==============================================================================
# Step 3/5: Parallel Creative Slide Batch Authoring (`claude-sonnet-5-5`, `low`)
# ==============================================================================


def _author_slide_batch(
    *,
    batch_slides: list[dict[str, Any]],
    total_slides: int,
    deck_title: str,
    lang_label: str,
    kit: dict[str, Any],
    font_families: list[str],
    style_ref_sheet: Path | None,
    diagram_refs_by_id: dict[str, dict[str, Any]],
    facts_by_id: dict[str, dict[str, Any]],
    use_framed_photos: bool,
    session_dir: Path | None,
    trace_file: Path | None,
    visual_facts_by_shot: dict[str, dict[str, Any]] | None = None,
    visual_facts_items: list[dict[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Author a batch of 3-4 slides in 1920x1080 HTML+CSS+Inline SVG."""
    tok = set_llm_trace_file(trace_file) if trace_file is not None else None
    try:
        vf_by_shot = visual_facts_by_shot or {}
        vf_items = visual_facts_items or []
        image_files: list[Path] = []
        image_legend: list[str] = []
        if style_ref_sheet and style_ref_sheet.is_file():
            image_files.append(style_ref_sheet)
            image_legend.append(f"Image {len(image_files)}: ORIGINAL VIDEO STYLE REFERENCE SHEET (`{style_ref_sheet.name}`) — copy its exact palette, surfaces, shapes, cast shadows, textures, typography feel, and arrow style.")

        added_drefs: set[str] = set()
        for sl in batch_slides:
            sid = str(sl.get("diagram_ref_shot_id") or "").strip()
            vf_m = _find_matching_visual_fact(sl, vf_by_shot, vf_items)
            if not sid and vf_m:
                sid = str(vf_m.get("shot_id") or "").strip()
            if sid and sid not in added_drefs and len(added_drefs) < 4:
                dref = diagram_refs_by_id.get(sid)
                dp: Path | None = None
                t_val = _safe_float(sl.get("primary_t_s"), 0.0) or 0.0
                if dref and dref.get("resolved_path"):
                    dp = Path(dref["resolved_path"])
                    t_val = dref["t_s"]
                elif vf_m:
                    raw_fp = str(vf_m.get("frame_path") or f"frames/{sid}.jpg").strip()
                    p_cand = Path(raw_fp)
                    if not p_cand.is_absolute() and session_dir is not None:
                        p_cand = session_dir / raw_fp
                    dp = p_cand
                    t_val = _safe_float(vf_m.get("t_s"), t_val) or t_val
                elif session_dir is not None:
                    dp = session_dir / "frames" / f"{sid}.jpg"

                if dp is not None and dp.is_file():
                    image_files.append(dp)
                    added_drefs.add(sid)
                    image_legend.append(
                        f"Image {len(image_files)}: FULL-RES BUCKET-B DIAGRAM FRAME `{sid}` (for Slide {sl['slide_num']}, t={t_val:.1f}s) — "
                        "REDRAW this exact diagram natively as crisp Inline SVG + HTML/CSS in the approved video style, matching the slide's `visual_fact_transcription` verbatim! "
                        + ("You may optionally include a styled framed photo only if essential." if use_framed_photos else "NEVER use <img> to paste the raw screenshot!")
                    )

        style_tokens_css = str(kit.get("style_tokens_css") or "").strip()
        cover_anchor = str(kit.get("preview_cover_slide_html") or "").strip()[:3600]
        content_anchor = str(kit.get("preview_content_slide_html") or "").strip()[:3600]

        slides_spec_lines: list[str] = []
        for sl in batch_slides:
            cited_facts = []
            for fid in sl.get("fact_ids") or []:
                f = facts_by_id.get(fid)
                if f:
                    cited_facts.append(f"{fid}: {f['display_text']} ({f['entity']}, t={f['t_s']:.1f}s)")
            vf_m = _find_matching_visual_fact(sl, vf_by_shot, vf_items)
            vf_payload = _format_visual_fact_dict(vf_m)
            spec_obj: dict[str, Any] = {
                "slide_num": sl["slide_num"],
                "total_slides": total_slides,
                "layout_role": sl["layout_role"],
                "chapter_title": sl["chapter_title"],
                "title": sl["title"],
                "key_points": sl["key_points"],
                "primary_t_s": sl["primary_t_s"],
                "verified_facts": cited_facts,
                "diagram_brief": sl["diagram_brief"],
                "diagram_ref_shot_id": sl["diagram_ref_shot_id"],
            }
            if vf_payload:
                spec_obj["visual_fact_transcription"] = vf_payload
            slides_spec_lines.append(json.dumps(spec_obj, ensure_ascii=False))

        photo_rule = (
            "Framed photos are ENABLED only if genuinely helpful; still prefer native redrawn SVG diagrams."
            if use_framed_photos
            else "PURE REDRAWN ART MODE: NEVER output <img> or SVG <image> tags. Redraw every diagram, illustration, graph, or visual metaphor natively in HTML+CSS+Inline SVG!"
        )

        system_prompt = (
            "You are a Principal Presentation Art Director & HTML/CSS/SVG Craftsperson authoring 1920x1080 widescreen slides "
            "that look 100% created by the original video's own motion-design team. "
            "NEVER emit generic white SaaS cards, gray hairline boxes, Bootstrap blue circles, monospace timestamp badges/eyebrows, "
            "fake 2x2/4x1 KPI metric-tile grids, internal template labels, fabricated numeric plots, or cramped walls of text. "
            "Sit text directly on rich colored fields/organic shapes matching the approved style kit and anchor slides. "
            "Keep typography crisp, bold, and generous (>=48px titles, >=22px body) with zero SVG/HTML collisions."
        )

        prompt = f"""Author the following {len(batch_slides)} slide(s) for "{deck_title}" (language: {lang_label}) as pixel-exact 1920x1080 HTML+CSS+Inline SVG.

ATTACHED IMAGES:
{chr(10).join(image_legend) if image_legend else '(none — follow approved style_tokens_css and anchors strictly)'}

APPROVED STYLE TOKENS CSS (already loaded globally — USE these `var(--vb-...)` tokens & classes!):
```css
{style_tokens_css}
```

AVAILABLE LOCAL BUNDLED FONT FAMILIES (use ONLY these — zero Google Fonts / external links):
{", ".join(font_families)}

APPROVED COVER SLIDE ANCHOR (visual unity benchmark):
```html
{cover_anchor or '(follow style_tokens_css)'}
```

APPROVED CONTENT SLIDE ANCHOR (visual unity benchmark):
```html
{content_anchor or '(follow style_tokens_css)'}
```

SLIDES TO AUTHOR IN THIS BATCH:
{chr(10).join(slides_spec_lines)}

STRICT 1920x1080 CONTRACT:
1. Wrap EACH slide root in:
   `<section class="slide" data-slide-num="{{n}}" data-t="{{primary_t_s}}" style="width:1920px;height:1080px;position:relative;overflow:hidden;"> ... </section>`
2. ZERO `<script>`, ZERO external `http(s)://` URLs, ZERO `@import` / `@font-face`.
3. {photo_rule}
4. **ANTI-SLOP EYEBROWS, NO TIMESTAMPS IN COPY & NO TEMPLATE LEAKS:**
   - NEVER print monospace timestamps or timecodes (`ARGUMENT · 34:27`, `▶ 04:31 · board C01F3`, `00:06`, `13:47`) inside visible slide eyebrows, badges, pills, or inline copy! Use clean editorial chapter labels (e.g., `I · THE QUESTION`, `THE CLIMB`) while keeping interactive timestamps strictly in `data-t="{{seconds}}"` attributes for Studio click-to-seek!
   - NEVER render fake 2x2 or 4x1 KPI metric-tile grids on T0, narrative, or science hero panels unless every single figure is a ledger-verified domain constant in `verified_facts`.
   - NEVER print internal/template labels (`HERO`, `HERO ·`, `KEY STAT`, `short bar`, `click to seek`, `(click to seek)`, `outcomes not legible`, `TODO`, `TBD`) anywhere in visible HTML or SVG text.
5. **DIAGRAM FIDELITY, ANTI-HALLUCINATION & CONCLUSION HONESTY:**
   - Whenever a slide has `visual_fact_transcription` AND an attached Bucket-B frame, copy ALL chalkboard equations, payoff matrix rows/columns, exact labels, inequalities, and arrow directions VERBATIM into your inline `<svg>` / HTML diagram!
   - NEVER fabricate numeric plots, curves, or numeric axes (e.g., an invented `-200..200` error curve): any numeric curve or axis MUST use verified numbers from `verified_facts` / `visual_fact_transcription`; otherwise draw a clean conceptual diagram without invented numeric axes!
   - NEVER state a stronger conclusion than the speaker (if data analysis is still ongoing, headline/verdict MUST say analysis is underway, NOT "Einstein Holds"). NEVER invent stats from casual speech (`a minute` != `2 minutes`; never invent `31 years` or fake chord/fretboard labels like `Town A/B/C`).
   - HUMAN-READABLE NUMBERS ONLY: NEVER emit raw scientific float strings like `5.18e+14`, `5e+10`, or `9.19e+09` — ALWAYS format editorially (`518 trillion`, `50 billion`, `9.19 billion`, `2.89 × 10⁻¹³`).
6. **TYPOGRAPHY, NARRATIVE FLOW & SVG GEOMETRY HYGIENE:**
   - Carry explicit causal continuity (`but / therefore / which forces`) in subtitles/leads so slides flow as a continuous argument.
   - Slide titles >= 48px (cover titles 76-108px); body & bullet copy >= 22px (ideally 24-30px); labels >= 18px; generous margins (>= 64px safe inset) and strong WCAG contrast (>= 4.5:1 body, >= 3:1 large headings).
   - Inline SVG diagrams MUST have explicit `viewBox`, explicit non-zero `width`/`height`, crisp stroke widths, and legible labels (>= 18px). Keep generous separation between all `<svg> <text>` labels, arrows, and shapes; give every pill `<rect>` at least `12px` left+right padding around enclosed text; keep all SVG `<text>` strictly inside the `viewBox` (zero clipping); mark purely decorative backdrop SVGs with `aria-hidden="true"`; NEVER let foreground SVG icons/graphics overlap HTML titles, subtitles, or bullets!
7. Add clickable `data-t="{{seconds}}"` attributes on key callouts, chapter tags, and diagram annotations so clicking jumps the video player (without displaying raw timestamps in visible text!).
8. Return JSON `{{"slides": [{{"slide_num": int, "slide_html": string, "slide_css": string}}]}}` for ALL {len(batch_slides)} slides in this batch."""

        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=SLIDE_BATCH_SCHEMA,
            system_prompt=system_prompt,
            image_files=image_files or None,
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=75.0,
        )
        raw_list = (resp.get("result") or {}).get("slides") or []
        results: dict[int, dict[str, Any]] = {}
        plan_by_num = {s["slide_num"]: s for s in batch_slides}
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            sn = _safe_int(item.get("slide_num"), 0)
            if sn not in plan_by_num:
                continue
            plan_s = plan_by_num[sn]
            clean_html, inline_css = _sanitize_slide_html_and_extract_css(
                str(item.get("slide_html") or ""),
                sn,
                plan_s["primary_t_s"],
                use_framed_photos=use_framed_photos,
                session_dir=session_dir,
            )
            raw_css = "\n".join(filter(None, [str(item.get("slide_css") or "").strip(), inline_css]))
            scoped_css = _sanitize_and_scope_css(raw_css, sn, root_classes=_extract_root_classes(clean_html))
            results[sn] = {
                "slide_html": clean_html,
                "slide_css": raw_css,
                "scoped_css": scoped_css,
            }
        return results
    finally:
        if tok is not None:
            reset_llm_trace_file(tok)


# ==============================================================================
# Step 4/5: Surgical Repair Helpers
# ==============================================================================


def _parse_slide_num_from_id(raw_id: Any, max_slide: int) -> int | None:
    if isinstance(raw_id, bool) or raw_id is None:
        return None
    if isinstance(raw_id, int):
        return raw_id if 1 <= raw_id <= max_slide else None
    s = str(raw_id).strip()
    m = re.search(r"(\d+)", s)
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= max_slide else None


def _select_vision_sample_slides(slides: list[dict[str, Any]]) -> list[int]:
    n = len(slides)
    if n <= 3:
        return [s["slide_num"] for s in slides]
    s1 = slides[0]["slide_num"]
    # Prefer middle & late slides that have diagrams, falling back to midpoint & late slide
    mid_idx = n // 2
    late_idx = n - 2 if n >= 5 else n - 1
    mid_candidates = [i for i in range(1, max(2, n - 1)) if slides[i].get("diagram_ref_shot_id")]
    if mid_candidates:
        pick_mid = min(mid_candidates, key=lambda i: abs(i - mid_idx))
        late_pool = [i for i in mid_candidates if i != pick_mid and i > pick_mid]
        pick_late = late_pool[-1] if late_pool else late_idx
    else:
        pick_mid = mid_idx
        pick_late = late_idx
    chosen: list[int] = []
    for idx in (0, pick_mid, pick_late):
        sn = slides[max(0, min(n - 1, idx))]["slide_num"]
        if sn not in chosen:
            chosen.append(sn)
    return chosen[:3]


def _repair_single_slide(
    *,
    slide_obj: dict[str, Any],
    dom_issues: list[str],
    vision_issues: list[str],
    kit: dict[str, Any],
    font_families: list[str],
    style_ref_sheet: Path | None,
    current_png: Path | None,
    diagram_ref_path: Path | None,
    use_framed_photos: bool,
    session_dir: Path | None,
    trace_file: Path | None,
    visual_fact: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    tok = set_llm_trace_file(trace_file) if trace_file is not None else None
    try:
        sn = slide_obj["slide_num"]
        image_files: list[Path] = []
        legend: list[str] = []
        if style_ref_sheet and style_ref_sheet.is_file():
            image_files.append(style_ref_sheet)
            legend.append(f"Image {len(image_files)}: ORIGINAL VIDEO STYLE REFERENCE SHEET (`{style_ref_sheet.name}`).")
        if current_png and current_png.is_file():
            image_files.append(current_png)
            legend.append(f"Image {len(image_files)}: CURRENT RENDERED SLIDE {sn:02d} (showing the defects to fix).")
        if diagram_ref_path and diagram_ref_path.is_file():
            image_files.append(diagram_ref_path)
            legend.append(f"Image {len(image_files)}: ORIGINAL VIDEO DIAGRAM FRAME to redraw natively in SVG.")

        vf_payload = _format_visual_fact_dict(visual_fact)
        vf_block = (
            f"\nEXACT ON-SCREEN VISUAL FACT TRANSCRIPTION (preserve equations/labels/matrix cells verbatim!):\n{json.dumps(vf_payload, ensure_ascii=False)}\n"
            if vf_payload
            else ""
        )

        issues_block = "\n".join(
            [f"- [DOM PHYSICS] {x}" for x in dom_issues]
            + [f"- [VISION STYLE] {x}" for x in vision_issues]
        ) or "- Tighten layout breathing room, contrast, and style fidelity to match the video reference."

        prompt = f"""Surgically repair Slide #{sn} ("{slide_obj['title']}", role={slide_obj['layout_role']}) to eliminate ALL listed DOM physics and visual style defects while preserving all factual content and timestamps.

ATTACHED IMAGES:
{chr(10).join(legend) if legend else '(none)'}
{vf_block}
DEFECTS TO FIX ON SLIDE #{sn}:
{issues_block}

APPROVED STYLE TOKENS CSS:
```css
{str(kit.get('style_tokens_css') or '').strip()}
```

AVAILABLE LOCAL FONTS: {", ".join(font_families)}

CURRENT SLIDE HTML:
```html
{slide_obj['slide_html']}
```

CURRENT SLIDE CSS:
```css
{slide_obj['slide_css']}
```

REPAIR RULES:
1. Keep exact 1920x1080 fixed viewport `<section class="slide" data-slide-num="{sn}" data-t="{slide_obj['primary_t_s']:.1f}" style="width:1920px;height:1080px;position:relative;overflow:hidden;">`.
2. Eliminate ALL text overlap, SVG `<text>` overlap (`SVG_TEXT_OVERLAP`), foreground SVG-over-HTML collisions (`SVG_HTML_COLLISION`), clipped SVG labels (`SVG_TEXT_CLIP`, give pill `<rect>` >= 12px padding and keep text inside `viewBox`), clipping/overflow past 1920x1080, low WCAG contrast, broken/0px SVGs, template leaks (`HERO ·`, `KEY STAT`, `short bar`, `click to seek`, `outcomes not legible`), monospace timestamps in eyebrows/copy (`04:31`, `00:06`), fabricated numeric curves/axes, or generic SaaS boxes.
3. Preserve all `data-t` attributes and verified facts. NEVER output raw float strings like `5.18e+14` or `5e+10` — use human-readable forms (`518 trillion`, `50 billion`). Zero `<script>`, zero external URLs{', zero <img> tags' if not use_framed_photos else ''}.
4. Return JSON `{{"slide_num": {sn}, "slide_html": string, "slide_css": string}}`."""

        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=SLIDE_REPAIR_SCHEMA,
            system_prompt=(
                "You are a Surgical HTML+CSS+SVG Presentation Repair Specialist. "
                "Fix every DOM physics violation (overlap, clipping, contrast, SVG bounds) and style drift cleanly "
                "while keeping 1920x1080 proportions crisp and true to the video's visual identity."
            ),
            image_files=image_files or None,
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=60.0,
        )
        res = resp.get("result") or {}
        raw_h = str(res.get("slide_html") or "").strip()
        if not raw_h:
            return None
        clean_html, inline_css = _sanitize_slide_html_and_extract_css(
            raw_h,
            sn,
            slide_obj["primary_t_s"],
            use_framed_photos=use_framed_photos,
            session_dir=session_dir,
        )
        raw_css = "\n".join(filter(None, [str(res.get("slide_css") or "").strip(), inline_css]))
        scoped_css = _sanitize_and_scope_css(raw_css, sn, root_classes=_extract_root_classes(clean_html))
        return {
            "slide_html": clean_html,
            "slide_css": raw_css,
            "scoped_css": scoped_css,
        }
    except Exception:
        return None
    finally:
        if tok is not None:
            reset_llm_trace_file(tok)


def _kernel_summary(raw_render: dict[str, Any], slide_count: int) -> dict[str, Any]:
    kr = raw_render.get("kernel") if isinstance(raw_render.get("kernel"), dict) else {}
    sc = _safe_int(kr.get("slide_count"), slide_count) or slide_count
    ps = _safe_int(kr.get("passed_slides"), sc if kr.get("passed", True) else 0)
    viols = kr.get("violations", 0)
    viol_count = len(viols) if isinstance(viols, list) else _safe_int(viols, 0)
    score = _safe_float(kr.get("score"), round(100.0 * ps / max(1, sc), 1)) or 0.0
    per_slide = kr.get("per_slide") if isinstance(kr.get("per_slide"), list) else []
    failing = kr.get("failing_slides") if isinstance(kr.get("failing_slides"), list) else []
    return {
        "passed": bool(kr.get("passed", viol_count == 0 and ps >= sc)),
        "passed_slides": ps,
        "slide_count": sc,
        "violations": viol_count,
        "score": round(score, 1),
        "per_slide": per_slide,
        "failing_slides": failing,
    }


def _promote_staging_artifacts(staging_dir: Path, run_dir: Path) -> None:
    src_pngs = staging_dir / "slides_png"
    dst_pngs = run_dir / "slides_png"
    if src_pngs.is_dir():
        dst_pngs.mkdir(parents=True, exist_ok=True)
        for p in src_pngs.glob("*.png"):
            shutil.copy2(p, dst_pngs / p.name)
    src_pdf = staging_dir / "deck.pdf"
    if src_pdf.is_file():
        shutil.copy2(src_pdf, run_dir / "deck.pdf")


def _build_deck_contact_sheets_for_vision(slide_pngs: list[Path], out_dir: Path) -> list[Path]:
    """Build compact 2x2 slide contact sheets with dedicated 34px top header strips (0px slide overlap)."""
    from PIL import Image, ImageDraw, ImageFont

    valid_pngs = [Path(p) for p in slide_pngs if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    if not valid_pngs:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_w, cell_h = 840, 472
    header_h = 34
    slot_h = header_h + cell_h
    pad_x, pad_y = 20, 20
    sheet_w = pad_x * 3 + cell_w * 2
    sheet_h = pad_y * 3 + slot_h * 2

    font: Any = ImageFont.load_default()
    for cand in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(cand).is_file():
            try:
                font = ImageFont.truetype(cand, size=20)
                break
            except Exception:
                pass

    sheets: list[Path] = []
    for sheet_idx, start in enumerate(range(0, len(valid_pngs), 4), start=1):
        chunk = valid_pngs[start : start + 4]
        canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 24))
        draw = ImageDraw.Draw(canvas)
        for local_idx, spath in enumerate(chunk):
            m_num = re.search(r"(\d+)", spath.stem)
            slide_num = int(m_num.group(1)) if m_num else (start + local_idx + 1)
            col = local_idx % 2
            row = local_idx // 2
            x0 = pad_x + col * (cell_w + pad_x)
            y0 = pad_y + row * (slot_h + pad_y)

            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(22, 26, 38))
            draw.line([(x0, y0 + header_h - 1), (x0 + cell_w - 1, y0 + header_h - 1)], fill=(48, 56, 78), width=1)
            draw.text((x0 + 14, y0 + 6), f"SLIDE {slide_num:02d}", fill=(245, 247, 255), font=font)

            slide_y = y0 + header_h
            try:
                with Image.open(spath) as s_im:
                    s_im.load()
                    if s_im.mode in ("RGBA", "LA"):
                        bg = Image.new("RGB", s_im.size, (255, 255, 255))
                        bg.paste(s_im, mask=s_im.split()[3])
                        rgb = bg
                    else:
                        rgb = s_im.convert("RGB")
                    thumb = rgb.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x0, slide_y))
            except Exception:
                draw.rectangle([x0, slide_y, x0 + cell_w, slide_y + cell_h], outline=(90, 90, 110), width=2)

        out_p = out_dir / f"vision_sheet_{sheet_idx:02d}.jpg"
        canvas.save(out_p, format="JPEG", quality=82, optimize=True)
        sheets.append(out_p)
    return sheets


def _invoke_vision_pixel_critic(
    image_paths: list[Path],
    *,
    kind: str,
    max_targets: int = 3,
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
            kwargs["context_hint"] = f"Valid target IDs in order: {', '.join(target_ids)}"

        pos_params = [
            p for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if pos_params:
            res = critic_fn(image_paths, **kwargs)
        else:
            for key_cand in ("image_paths", "images", "paths", "sheet_paths"):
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
# Step 5/5: Self-Contained Interactive 16:9 `deck.html` Builder
# ==============================================================================


def _build_interactive_deck_html(
    *,
    title: str,
    slug: str,
    slides: list[dict[str, Any]],
    style_tokens_css: str,
    font_families: list[str],
    out_html: Path,
) -> Path:
    """Build self-contained responsive 1920x1080 `deck.html` with local fonts, keyboard nav & cadru.html sync."""
    fonts_css = build_active_fonts_css(font_families)
    all_scoped_css = "\n\n".join(s.get("scoped_css") or "" for s in slides if s.get("scoped_css"))

    slide_slots: list[str] = []
    meta_for_js: list[dict[str, Any]] = []
    for idx, sl in enumerate(slides, 1):
        t_s = _safe_float(sl.get("primary_t_s"), 0.0)
        prov = sl.get("provenance") if isinstance(sl.get("provenance"), dict) else {
            "primary_t_s": t_s,
            "kind": sl.get("layout_role") or "slide",
            "shot_id": sl.get("diagram_ref_shot_id") or None,
            "fact_ids": list(sl.get("fact_ids") or []),
        }
        note_text = str(sl.get("speaker_note") or "")
        meta_for_js.append({
            "slide": idx,
            "title": str(sl.get("title") or f"Slide {idx}"),
            "primary_t_s": t_s,
            "provenance": prov,
            "speaker_note": note_text,
        })
        active_cls = " active-slot" if idx == 1 else ""
        slide_slots.append(
            f'<div class="slide-slot{active_cls}" id="slide-{idx}" data-slide-idx="{idx}">\n'
            f'  <div class="slide-scale-wrap">\n'
            f'    {sl["slide_html"]}\n'
            f'  </div>\n'
            f'</div>'
        )

    title_esc = _html.escape(str(title or "Presentation"))
    slug_esc = _html.escape(str(slug or "deck"))
    slides_json = json.dumps(meta_for_js, ensure_ascii=False).replace("</", "<\\/")
    total = len(slides)

    doc = f"""<!DOCTYPE html>
<html lang="en" data-slug="{slug_esc}" data-engine="html_v6">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc}</title>
<style>
{fonts_css}
</style>
<style>
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  width: 100%;
  height: 100%;
  background: #0b0c11;
  color: #f4f5fa;
  overflow: hidden;
  font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.deck-viewport {{
  position: relative;
  width: 100vw;
  height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}}
.slide-slot {{
  display: none;
  position: relative;
  align-items: center;
  justify-content: center;
}}
.slide-slot.active-slot {{
  display: flex;
}}
.slide-scale-wrap {{
  width: 1920px;
  height: 1080px;
  transform-origin: center center;
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.55);
  overflow: hidden;
  position: relative;
  flex-shrink: 0;
}}
section.slide {{
  width: 1920px;
  height: 1080px;
  position: relative;
  overflow: hidden;
}}
section.slide [data-t] {{
  cursor: pointer;
}}
.deck-hud {{
  position: fixed;
  right: 22px;
  bottom: 18px;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 13px;
  border-radius: 999px;
  background: rgba(14, 16, 24, 0.86);
  border: 1px solid rgba(255, 255, 255, 0.16);
  backdrop-filter: blur(10px);
  z-index: 60;
  font-size: 13px;
  color: #eef1fa;
  user-select: none;
}}
body.is-embed .deck-hud {{
  display: none;
}}
.deck-hud button {{
  background: rgba(255, 255, 255, 0.10);
  color: #fff;
  border: 0;
  border-radius: 999px;
  padding: 5px 11px;
  cursor: pointer;
  font-size: 12px;
  font-weight: 600;
  transition: background 0.15s ease;
}}
.deck-hud button:hover {{
  background: rgba(255, 255, 255, 0.22);
}}
.deck-counter {{
  font-variant-numeric: tabular-nums;
  padding: 0 6px;
  opacity: 0.92;
}}
.speaker-notes-hud {{
  position: fixed;
  left: 24px;
  bottom: 20px;
  max-width: min(760px, 68vw);
  padding: 14px 20px;
  border-radius: 12px;
  background: rgba(14, 16, 24, 0.93);
  border: 1px solid rgba(255, 255, 255, 0.22);
  color: #f3f4fa;
  font-size: 14px;
  line-height: 1.5;
  z-index: 65;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
  display: none;
}}
.speaker-notes-hud.open {{
  display: block;
}}
.speaker-notes-hud .sn-head {{
  font-size: 11px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  opacity: 0.7;
  margin-bottom: 6px;
}}
@page {{
  size: 1920px 1080px;
  margin: 0;
}}
@media print {{
  html, body {{ height: auto; overflow: visible; background: transparent; }}
  .deck-viewport {{ display: block; width: 1920px; height: auto; }}
  .slide-slot {{ display: block !important; width: 1920px; height: 1080px; page-break-after: always; break-after: page; }}
  .slide-scale-wrap {{ transform: none !important; box-shadow: none; }}
  .deck-hud, .speaker-notes-hud {{ display: none !important; }}
}}
</style>
<style id="vb-style-tokens">
{style_tokens_css}
</style>
<style id="vb-slides-scoped">
{all_scoped_css}
</style>
</head>
<body>
<main class="deck-viewport" id="deckViewport" aria-label="{title_esc}">
{chr(10).join(slide_slots)}
</main>
<aside class="speaker-notes-hud" id="speakerNotesHud" aria-live="polite">
  <div class="sn-head">Speaker Notes (press N to hide)</div>
  <div id="speakerNotesBody"></div>
</aside>
<nav class="deck-hud" aria-label="Slide controls">
  <button type="button" id="btnPrev" title="Previous slide (Left Arrow)">&#8592;</button>
  <span class="deck-counter" id="slideCounter">01 / {total:02d}</span>
  <button type="button" id="btnNext" title="Next slide (Right Arrow)">&#8594;</button>
  <button type="button" id="btnNotes" title="Toggle speaker notes (N)">Notes</button>
  <button type="button" id="btnFs" title="Toggle fullscreen (F)">Full</button>
</nav>
<script>
(function () {{
  const META = {slides_json};
  const slots = Array.from(document.querySelectorAll('.slide-slot'));
  const total = slots.length;
  const counterEl = document.getElementById('slideCounter');
  const notesHud = document.getElementById('speakerNotesHud');
  const notesBody = document.getElementById('speakerNotesBody');
  const params = new URLSearchParams(window.location.search);
  if (params.get('embed') === '1') document.body.classList.add('is-embed');

  let curIdx = 0;

  function pad2(n) {{ return String(n).padStart(2, '0'); }}

  function fitScale() {{
    const vw = window.innerWidth || 1920;
    const vh = window.innerHeight || 1080;
    const scale = Math.min(vw / 1920, vh / 1080);
    slots.forEach(slot => {{
      const wrap = slot.querySelector('.slide-scale-wrap');
      if (wrap) wrap.style.transform = 'scale(' + scale.toFixed(5) + ')';
    }});
  }}

  function renderNotes(idx) {{
    const m = META[idx] || {{}};
    const txt = (m.speaker_note || '').trim();
    notesBody.textContent = txt || '(No speaker notes for this slide.)';
  }}

  function postSlideChanged(idx) {{
    const m = META[idx] || {{}};
    const pt = (m.primary_t_s != null && Number.isFinite(Number(m.primary_t_s))) ? Number(m.primary_t_s) : null;
    const prov = Object.assign({{ primary_t_s: pt }}, m.provenance || {{}});
    if (prov.primary_t_s == null && pt != null) prov.primary_t_s = pt;
    try {{
      if (window.parent && window.parent !== window) {{
        window.parent.postMessage({{
          type: 'deckSlideChanged',
          slide: idx + 1,
          primary_t_s: pt,
          provenance: prov
        }}, '*');
      }}
    }} catch (_) {{}}
  }}

  function goTo(nextIdx, notifyParent) {{
    if (!total) return;
    const clamped = Math.max(0, Math.min(total - 1, nextIdx | 0));
    curIdx = clamped;
    slots.forEach((slot, i) => slot.classList.toggle('active-slot', i === curIdx));
    if (counterEl) counterEl.textContent = pad2(curIdx + 1) + ' / ' + pad2(total);
    renderNotes(curIdx);
    try {{
      if (window.location.hash !== '#slide-' + (curIdx + 1)) {{
        history.replaceState(null, '', '#slide-' + (curIdx + 1));
      }}
    }} catch (_) {{}}
    if (notifyParent !== false) postSlideChanged(curIdx);
  }}

  function toggleNotes() {{
    notesHud.classList.toggle('open');
    renderNotes(curIdx);
  }}

  function toggleFullscreen() {{
    try {{
      if (!document.fullscreenElement) {{
        document.documentElement.requestFullscreen?.();
      }} else {{
        document.exitFullscreen?.();
      }}
    }} catch (_) {{}}
  }}

  document.getElementById('btnPrev')?.addEventListener('click', () => goTo(curIdx - 1, true));
  document.getElementById('btnNext')?.addEventListener('click', () => goTo(curIdx + 1, true));
  document.getElementById('btnNotes')?.addEventListener('click', toggleNotes);
  document.getElementById('btnFs')?.addEventListener('click', toggleFullscreen);

  document.addEventListener('keydown', (e) => {{
    if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{
      e.preventDefault();
      goTo(curIdx + 1, true);
    }} else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{
      e.preventDefault();
      goTo(curIdx - 1, true);
    }} else if (e.key === 'Home') {{
      e.preventDefault();
      goTo(0, true);
    }} else if (e.key === 'End') {{
      e.preventDefault();
      goTo(total - 1, true);
    }} else if (e.key === 'f' || e.key === 'F') {{
      e.preventDefault();
      toggleFullscreen();
    }} else if (e.key === 'n' || e.key === 'N') {{
      e.preventDefault();
      toggleNotes();
    }}
  }});

  // Click any [data-t] element to seek parent video player
  document.getElementById('deckViewport')?.addEventListener('click', (e) => {{
    const el = e.target?.closest?.('[data-t]');
    if (!el) return;
    const raw = el.getAttribute('data-t');
    if (raw == null || raw === '') return;
    const tVal = Number(raw);
    if (!Number.isFinite(tVal)) return;
    try {{
      if (window.parent && window.parent !== window) {{
        window.parent.postMessage({{ type: 'seekVideo', t_s: tVal }}, '*');
      }}
    }} catch (_) {{}}
  }});

  // Listen for parent navigation commands (`goToSlide`)
  window.addEventListener('message', (e) => {{
    const msg = e?.data;
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'goToSlide') {{
      const target = (Number(msg.slide) || 1) - 1;
      if (target !== curIdx) goTo(target, false);
    }}
  }});

  window.addEventListener('resize', fitScale);
  fitScale();

  // Initialize from #slide-N hash if present
  const mHash = String(window.location.hash || '').match(/slide-(\\d+)/i);
  const initIdx = mHash ? Math.max(0, Math.min(total - 1, parseInt(mHash[1], 10) - 1)) : 0;
  goTo(initIdx, false);
}})();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_html.with_suffix(".html.tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(out_html)
    return out_html


# ==============================================================================
# State & Metadata Persistence Helpers
# ==============================================================================


def _build_slides_meta(
    slides: list[dict[str, Any]],
    slug: str,
    ts_bust: int,
) -> list[dict[str, Any]]:
    meta: list[dict[str, Any]] = []
    for sl in slides:
        sn = int(sl["slide_num"])
        t_s = _safe_float(sl.get("primary_t_s"), 0.0)
        prov = sl.get("provenance") if isinstance(sl.get("provenance"), dict) else {
            "primary_t_s": t_s,
            "kind": sl.get("layout_role") or "slide",
            "shot_id": sl.get("diagram_ref_shot_id") or None,
            "fact_ids": list(sl.get("fact_ids") or []),
        }
        meta.append({
            "slide_num": sn,
            "num": sn,
            "title": str(sl.get("title") or f"Slide {sn}"),
            "layout_kind": str(sl.get("layout_role") or "slide"),
            "chapter_title": str(sl.get("chapter_title") or ""),
            "png_url": f"/runs/{slug}/slides_png/slide_{sn:02d}.png?v={ts_bust}",
            "primary_t_s": t_s,
            "timestamp_s": t_s,
            "timestamp": _fmt_ts(t_s),
            "provenance": prov,
        })
    return meta


def _persist_deck_state_and_compat_files(
    *,
    run_dir: Path,
    state: dict[str, Any],
    kernel: dict[str, Any],
    style_match_score: float | None,
) -> None:
    """Persist `deck_v6_state.json`, `kernel_report.json`, `eval.json`, and compatible `bundle.json`."""
    _write_json_atomic(run_dir / "deck_v6_state.json", state)
    _write_json_atomic(run_dir / "kernel_report.json", kernel)

    eval_payload = {
        "slug": state["slug"],
        "engine": "html_v6",
        "kit_hash": state.get("kit_hash") or "",
        "style_name": state.get("style_name") or "",
        "creative_score": kernel.get("score", 95.0),
        "style_match_score": style_match_score,
        "physics_pass_rate": round(100.0 * kernel.get("passed_slides", 0) / max(1, kernel.get("slide_count", 1)), 1),
    }
    _write_json_atomic(run_dir / "eval.json", eval_payload)

    # Keep a minimal compatible bundle.json so legacy `/api/runs` & `_edit_designer_slide` checks work seamlessly
    existing_bundle = _read_json_safe(run_dir / "bundle.json")
    bundle = existing_bundle if isinstance(existing_bundle, dict) else {}
    bundle.update({
        "engine": "html_v6",
        "slug": state["slug"],
        "title": state["title"],
        "summary": state["summary"],
        "kit_hash": state.get("kit_hash") or "",
        "slides_plan": [
            {
                "slide_num": sl["slide_num"],
                "title": sl["title"],
                "layout_kind": sl.get("layout_role") or "slide",
                "role": sl.get("layout_role") or "slide",
                "chapter_title": sl.get("chapter_title") or "",
                "primary_t_s": sl.get("primary_t_s"),
                "timestamp_s": sl.get("primary_t_s"),
                "timestamp": _fmt_ts(_safe_float(sl.get("primary_t_s"))),
                "speaker_note": sl.get("speaker_note") or "",
                "provenance": sl.get("provenance") or {},
            }
            for sl in state.get("slides") or []
        ],
    })
    _write_json_atomic(run_dir / "bundle.json", bundle)


# ==============================================================================
# Public Entry Point 1: `compile_deck_html_v6`
# ==============================================================================


def compile_deck_html_v6(
    pkg_data: dict[str, Any] | None = None,
    frame_images_b64: dict[str, str] | None = None,
    runs_root: Path | None = None,
    lang_label: str = "English",
    slug: str | None = None,
    session_dir: Path | None = None,
    style_spec_sha256: str | None = None,
    selected_chapters: list[Any] | None = None,
    job_id: str | None = None,
    include_framed_photos: bool | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compile an Anchor-First Parallel 1920x1080 HTML+CSS+Inline SVG Presentation Deck (v6.3)."""
    t_start = time.time()
    del frame_images_b64  # v6.3 draws natively from approved style kit + Bucket-B session diagram frames

    base_runs = Path(runs_root) if runs_root is not None else DEFAULT_RUNS_ROOT
    resolved_session = Path(session_dir) if session_dir is not None else None

    if resolved_session is None and slug:
        cand = base_runs / str(slug) / "session"
        if cand.is_dir():
            resolved_session = cand

    try:
        # ------------------------------------------------------------------
        # Step 1/5 — Load Approved Style Kit & Bucket-B Diagram Refs
        # ------------------------------------------------------------------
        _set_status(
            True, 1, 5, 10,
            "1/5 Loading approved video style kit & diagram references…",
            "Checking approved style anchors, Data Ledger, and Bucket-B diagram frames",
            job_id=job_id,
        )
        kit, session, ledger, raw_diagram_refs, style_ref_sheet = _resolve_session_and_kit(
            resolved_session,
            include_framed_photos,
        )

        # Resolve slug & run_dir
        video_info = session.get("video") or (pkg_data or {}).get("video") or {}
        video_title = str(
            video_info.get("name")
            or video_info.get("nume")
            or (pkg_data or {}).get("title")
            or slug
            or "Video Presentation"
        ).strip()
        duration_s = _safe_float(
            video_info.get("duration_s"),
            _safe_float(video_info.get("durata_s"), 600.0),
        ) or 600.0

        resolved_slug = str(slug or session.get("slug") or "").strip()
        if not resolved_slug:
            if resolved_session is not None:
                resolved_slug = resolved_session.parent.name
            else:
                digest = hashlib.sha1(video_title.encode("utf-8")).hexdigest()[:8]
                resolved_slug = f"{digest}_{_slugify(video_title)[:28]}"

        run_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (resolved_session.parent if (resolved_session is not None and not slug) else (base_runs / resolved_slug))
        )
        run_dir.mkdir(parents=True, exist_ok=True)

        # Resolve `use_framed_photos` (explicit param > kit preference > False default)
        if include_framed_photos is not None:
            use_framed_photos = bool(include_framed_photos)
        elif kit.get("include_framed_photos") is not None:
            use_framed_photos = bool(kit.get("include_framed_photos"))
        else:
            use_framed_photos = False

        # Filter chapters, transcript, ledger facts, and Bucket-B diagram refs
        all_chapters = _normalize_chapters(session, pkg_data, duration_s)
        sel_chapters = _filter_selected_chapters(all_chapters, selected_chapters)
        skips = session.get("skips") or (pkg_data or {}).get("skips") or []

        transcript_raw = session.get("transcript") or (pkg_data or {}).get("transcript") or []
        transcript_condensed = _condense_transcript_evenly(
            transcript_raw,
            sel_chapters,
            max_chars=20000,
            session_data=session,
            raw_selected_chapters=selected_chapters,
        )

        is_t0, ledger_facts = _extract_ledger_facts(ledger, sel_chapters)
        facts_by_id = {f["fact_id"]: f for f in ledger_facts if f.get("fact_id")}

        # Load (or fail-open build) visual_facts.json & video_brief.json (Master Plan v6.4)
        visual_facts = _load_or_build_visual_facts(resolved_session)
        vf_by_shot, vf_items = _index_visual_facts(visual_facts)
        video_brief = _load_or_build_video_brief(
            resolved_session,
            ledger=ledger,
            visual_facts=visual_facts,
            selected_chapters=selected_chapters,
        )

        diagram_refs = _filter_diagram_refs(raw_diagram_refs, sel_chapters, resolved_session)
        diagram_refs_by_id = {d["shot_id"]: d for d in diagram_refs}

        font_families = _normalize_font_families(kit.get("font_families"))
        style_tokens_css = str(kit.get("style_tokens_css") or "").strip()
        target_slides = _compute_target_slide_count(sel_chapters, duration_s)

        # ------------------------------------------------------------------
        # Step 2/5 — Grounded Storyboard Plan (`claude-opus-5-5`, `low`)
        # ------------------------------------------------------------------
        _set_status(
            True, 2, 5, 25,
            f"2/5 Planning {target_slides}-slide grounded storyboard…",
            f"Covering {len(sel_chapters)} chapter(s), {len(ledger_facts)} ledger facts, {len(diagram_refs)} diagram refs, {len(vf_items)} visual facts",
            job_id=job_id,
        )
        plan = _run_storyboard_plan(
            video_title=video_title,
            duration_s=duration_s,
            lang_label=lang_label,
            target_slides=target_slides,
            selected_chapters=sel_chapters,
            transcript_condensed=transcript_condensed,
            is_t0=is_t0,
            ledger_facts=ledger_facts,
            diagram_refs=diagram_refs,
            kit=kit,
            video_brief=video_brief,
            visual_facts=visual_facts,
        )
        deck_title = plan["title"]
        deck_summary = plan["summary"]
        planned_slides = plan["slides"]

        # ------------------------------------------------------------------
        # Step 3/5 — Parallel Creative Slide Batch Authoring (`Sonnet low`)
        # ------------------------------------------------------------------
        batches = _split_into_batches(planned_slides)
        _set_status(
            True, 3, 5, 45,
            f"3/5 Authoring {len(planned_slides)} slides across {len(batches)} parallel batches…",
            "Redrawing video diagrams natively in 1920x1080 HTML+CSS+Inline SVG",
            job_id=job_id,
        )
        active_trace = get_llm_trace_file()
        authored_by_num: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as ex:
            futs = [
                ex.submit(
                    _author_slide_batch,
                    batch_slides=b,
                    total_slides=len(planned_slides),
                    deck_title=deck_title,
                    lang_label=lang_label,
                    kit=kit,
                    font_families=font_families,
                    style_ref_sheet=style_ref_sheet,
                    diagram_refs_by_id=diagram_refs_by_id,
                    facts_by_id=facts_by_id,
                    use_framed_photos=use_framed_photos,
                    session_dir=resolved_session,
                    trace_file=active_trace,
                    visual_facts_by_shot=vf_by_shot,
                    visual_facts_items=vf_items,
                )
                for b in batches
            ]
            for fut in as_completed(futs):
                try:
                    batch_out = fut.result()
                    if isinstance(batch_out, dict):
                        authored_by_num.update(batch_out)
                except Exception:
                    # Fallback slides below ensure fail-open resilience
                    continue

        slides_state: list[dict[str, Any]] = []
        for sl in planned_slides:
            sn = sl["slide_num"]
            authored = authored_by_num.get(sn)
            if not authored or not authored.get("slide_html"):
                fb_html, fb_css = _build_fallback_slide(sl, kit)
                clean_html, inline_css = _sanitize_slide_html_and_extract_css(
                    fb_html,
                    sn,
                    sl["primary_t_s"],
                    use_framed_photos=use_framed_photos,
                    session_dir=resolved_session,
                )
                raw_css = "\n".join(filter(None, [fb_css, inline_css]))
                authored = {
                    "slide_html": clean_html,
                    "slide_css": raw_css,
                    "scoped_css": _sanitize_and_scope_css(raw_css, sn, root_classes=_extract_root_classes(clean_html)),
                }

            prov = {
                "primary_t_s": sl["primary_t_s"],
                "kind": sl["layout_role"],
                "shot_id": sl["diagram_ref_shot_id"] or None,
                "fact_ids": list(sl["fact_ids"]),
            }
            slides_state.append({
                **sl,
                "provenance": prov,
                "slide_html": authored["slide_html"],
                "slide_css": authored["slide_css"],
                "scoped_css": authored["scoped_css"],
            })

        state: dict[str, Any] = {
            "schema_version": "deck_v6.3",
            "slug": resolved_slug,
            "title": deck_title,
            "summary": deck_summary,
            "lang_label": lang_label,
            "kit_hash": str(kit.get("kit_hash") or style_spec_sha256 or ""),
            "style_name": str(kit.get("style_name") or "Video Style"),
            "aesthetic_notes": str(kit.get("aesthetic_notes") or ""),
            "tier": str(kit.get("tier") or ""),
            "font_families": font_families,
            "palette_hexes": list(kit.get("palette_hexes") or []),
            "style_tokens_css": style_tokens_css,
            "preview_cover_slide_html": str(kit.get("preview_cover_slide_html") or ""),
            "preview_content_slide_html": str(kit.get("preview_content_slide_html") or ""),
            "style_ref_sheet_path": str(style_ref_sheet) if style_ref_sheet else "",
            "session_dir": str(resolved_session) if resolved_session else "",
            "include_framed_photos": use_framed_photos,
            "chapters": sel_chapters,
            "skips": skips,
            "slides": slides_state,
        }
        _write_json_atomic(run_dir / "deck_v6_state.json", state)

        # ------------------------------------------------------------------
        # Step 4/5 — Chromium Batch Render + DOM Physics + Fast Vision + 1 Repair
        # ------------------------------------------------------------------
        _set_status(
            True, 4, 5, 72,
            "4/5 Rendering 1920x1080 PNGs + PDF, DOM Physics & Vision Style-Check…",
            "Single warm Chromium pass + fast Sonnet low visual craft inspection",
            job_id=job_id,
        )
        from studio.dom_physics_kernel import render_html_slides_artifacts
        from studio.style_fidelity_gate import run_fast_vision_style_check

        def _render_slides_to_dir(cur_slides: list[dict[str, Any]], target_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
            html_list = [s["slide_html"] for s in cur_slides]
            comb_css = style_tokens_css + "\n\n" + "\n\n".join(s["scoped_css"] for s in cur_slides if s.get("scoped_css"))
            res_r = render_html_slides_artifacts(html_list, comb_css, target_dir, font_families)
            return res_r, _kernel_summary(res_r, len(cur_slides))

        render_res, kernel = _render_slides_to_dir(slides_state, run_dir)

        # Sample up to 3 representative slides for Vision Style-Check
        sample_nums = _select_vision_sample_slides(slides_state)
        sampled_pngs: list[Path] = []
        sampled_ids: list[str] = []
        for sn in sample_nums:
            png_p = run_dir / "slides_png" / f"slide_{sn:02d}.png"
            if png_p.is_file():
                sampled_pngs.append(png_p)
                sampled_ids.append(f"slide_{sn:02d}")

        vision_gate: dict[str, Any] = {"ok": False, "style_match_score": None, "needs_repair": False, "defects": []}
        try:
            if sampled_pngs:
                vg = run_fast_vision_style_check(
                    style_ref_sheet,
                    sampled_pngs,
                    mode="deck",
                    target_ids=sampled_ids,
                )
                if isinstance(vg, dict):
                    vision_gate = vg
        except Exception as exc:
            vision_gate = {
                "ok": False,
                "style_match_score": None,
                "needs_repair": False,
                "defects": [],
                "error": str(exc)[:200],
            }

        style_match_score = _safe_float(vision_gate.get("style_match_score"), None)

        # Gather failing slides from DOM physics (including WP1 SVG & template-leak codes) + Vision defects (capped at 4 slides)
        dom_issues_by_slide: dict[int, list[str]] = {}
        priority_svg_slides: list[int] = []
        for raw_f in kernel.get("failing_slides") or []:
            sn = _parse_slide_num_from_id(raw_f, len(slides_state))
            if sn is not None:
                dom_issues_by_slide.setdefault(sn, [])
        for ps in kernel.get("per_slide") or []:
            if not isinstance(ps, dict):
                continue
            sn = _parse_slide_num_from_id(ps.get("slide") or ps.get("slide_num"), len(slides_state))
            if sn is None:
                continue
            if not ps.get("passed", True):
                dom_issues_by_slide.setdefault(sn, [])
            for v in ps.get("violations") or []:
                if isinstance(v, dict):
                    v_code = str(v.get("code") or v.get("kind") or v.get("type") or "violation").strip().upper()
                    v_msg = str(v.get("message") or v.get("detail") or v).strip()
                    msg = f"{v_code}: {v_msg}"
                    if v_code in _SVG_AND_LEAK_VIOLATION_CODES and sn not in priority_svg_slides:
                        priority_svg_slides.append(sn)
                else:
                    msg = str(v)
                dom_issues_by_slide.setdefault(sn, []).append(msg[:220])

        vision_issues_by_slide: dict[int, list[str]] = {}
        if vision_gate.get("needs_repair"):
            saas_tells = [str(x).strip() for x in (vision_gate.get("saas_tells") or []) if str(x).strip()]
            for d in vision_gate.get("defects") or []:
                if not isinstance(d, dict):
                    continue
                sn = _parse_slide_num_from_id(d.get("target_id"), len(slides_state))
                if sn is None and sample_nums:
                    sn = sample_nums[1] if len(sample_nums) > 1 else sample_nums[0]
                if sn is not None:
                    issue_txt = f"{d.get('issue', '')} -> Fix: {d.get('fix', '')}".strip()
                    vision_issues_by_slide.setdefault(sn, []).append(issue_txt[:260])
            if saas_tells and not vision_issues_by_slide and sample_nums:
                for sn in sample_nums[:2]:
                    vision_issues_by_slide.setdefault(sn, []).append(
                        "Eliminate generic SaaS tells: " + "; ".join(saas_tells[:4])
                    )

        failing_order: list[int] = []
        for sn in priority_svg_slides + list(dom_issues_by_slide.keys()) + list(vision_issues_by_slide.keys()):
            if sn not in failing_order:
                failing_order.append(sn)
        to_repair = failing_order[:4]

        if to_repair:
            _set_status(
                True, 4, 5, 84,
                f"4/5 Running 1 surgical repair pass on {len(to_repair)} slide(s)…",
                f"Slides: {', '.join(str(x) for x in to_repair)}",
                job_id=job_id,
            )
            repaired_map: dict[int, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=min(4, len(to_repair))) as ex:
                fut_map = {}
                for sn in to_repair:
                    sl_obj = slides_state[sn - 1]
                    dref = diagram_refs_by_id.get(str(sl_obj.get("diagram_ref_shot_id") or ""))
                    dref_p = Path(dref["resolved_path"]) if (dref and dref.get("resolved_path")) else None
                    vf_m = _find_matching_visual_fact(sl_obj, vf_by_shot, vf_items)
                    if dref_p is None and vf_m:
                        raw_fp = str(vf_m.get("frame_path") or f"frames/{vf_m.get('shot_id')}.jpg").strip()
                        cand_p = Path(raw_fp)
                        if not cand_p.is_absolute() and resolved_session is not None:
                            cand_p = resolved_session / raw_fp
                        if cand_p.is_file():
                            dref_p = cand_p
                    cur_png = run_dir / "slides_png" / f"slide_{sn:02d}.png"
                    fut_map[
                        ex.submit(
                            _repair_single_slide,
                            slide_obj=sl_obj,
                            dom_issues=dom_issues_by_slide.get(sn, []),
                            vision_issues=vision_issues_by_slide.get(sn, []),
                            kit=kit,
                            font_families=font_families,
                            style_ref_sheet=style_ref_sheet,
                            current_png=cur_png if cur_png.is_file() else None,
                            diagram_ref_path=dref_p if (dref_p and dref_p.is_file()) else None,
                            use_framed_photos=use_framed_photos,
                            session_dir=resolved_session,
                            trace_file=active_trace,
                            visual_fact=vf_m,
                        )
                    ] = sn
                for fut in as_completed(fut_map):
                    sn = fut_map[fut]
                    try:
                        rep = fut.result()
                        if isinstance(rep, dict) and rep.get("slide_html"):
                            repaired_map[sn] = rep
                    except Exception:
                        continue

            if repaired_map:
                cand_slides = [dict(s) for s in slides_state]
                for sn, rep in repaired_map.items():
                    cand_slides[sn - 1].update(rep)

                staging_dir = run_dir / "_repair_staging"
                try:
                    if staging_dir.exists():
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    _, cand_kernel = _render_slides_to_dir(cand_slides, staging_dir)

                    # Keep higher-scoring version (fail-open: never regress DOM physics!)
                    base_rank = (
                        kernel["passed_slides"],
                        -kernel["violations"],
                        kernel["score"],
                    )
                    cand_rank = (
                        cand_kernel["passed_slides"],
                        -cand_kernel["violations"],
                        cand_kernel["score"],
                    )
                    if cand_rank >= base_rank:
                        _promote_staging_artifacts(staging_dir, run_dir)
                        slides_state = cand_slides
                        kernel = cand_kernel
                        state["slides"] = slides_state
                        _write_json_atomic(run_dir / "deck_v6_state.json", state)
                except Exception:
                    # Fail-open: keep original working render cleanly
                    pass
                finally:
                    shutil.rmtree(staging_dir, ignore_errors=True)

        # Vision-Guided Pixel Critic pass (WP1 fail-open): inspect rendered slide contact sheets
        # and surgically repair strictly <= 3 critical/high failing slides.
        vision_sheets_dir = run_dir / "_vision_critic_sheets"
        try:
            rendered_pngs = [
                run_dir / "slides_png" / f"slide_{sl['slide_num']:02d}.png"
                for sl in slides_state
                if (run_dir / "slides_png" / f"slide_{sl['slide_num']:02d}.png").is_file()
            ]
            sheet_paths = _build_deck_contact_sheets_for_vision(rendered_pngs, vision_sheets_dir)
            pixel_critic = _invoke_vision_pixel_critic(
                sheet_paths,
                kind="deck",
                max_targets=3,
                target_ids=[f"slide_{sl['slide_num']:02d}" for sl in slides_state],
            )
            pixel_issues_by_slide: dict[int, list[str]] = {}
            pixel_order: list[int] = []
            for item in (pixel_critic.get("failing_targets") or []):
                if not isinstance(item, dict):
                    continue
                sev = str(item.get("severity") or "").strip().lower()
                if sev not in ("critical", "high"):
                    continue
                sn = _parse_slide_num_from_id(item.get("id") or item.get("target_id"), len(slides_state))
                if sn is None:
                    continue
                defect = str(item.get("defect") or item.get("issue") or "").strip()
                fix = str(item.get("fix") or "").strip()
                line = f"[VISION PIXEL {sev.upper()}] {defect}{(' -> Fix: ' + fix) if fix else ''}".strip()
                if line:
                    pixel_issues_by_slide.setdefault(sn, []).append(line[:280])
                    if sn not in pixel_order:
                        pixel_order.append(sn)

            pixel_to_repair = pixel_order[:3]
            if pixel_to_repair:
                _set_status(
                    True, 4, 5, 90,
                    f"4/5 Vision pixel repair on {len(pixel_to_repair)} slide(s)…",
                    f"Slides: {', '.join(str(x) for x in pixel_to_repair)}",
                    job_id=job_id,
                )
                pixel_repaired_map: dict[int, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=min(3, len(pixel_to_repair))) as ex:
                    p_fut_map = {}
                    for sn in pixel_to_repair:
                        sl_obj = slides_state[sn - 1]
                        dref = diagram_refs_by_id.get(str(sl_obj.get("diagram_ref_shot_id") or ""))
                        dref_p = Path(dref["resolved_path"]) if (dref and dref.get("resolved_path")) else None
                        vf_m = _find_matching_visual_fact(sl_obj, vf_by_shot, vf_items)
                        if dref_p is None and vf_m:
                            raw_fp = str(vf_m.get("frame_path") or f"frames/{vf_m.get('shot_id')}.jpg").strip()
                            cand_p = Path(raw_fp)
                            if not cand_p.is_absolute() and resolved_session is not None:
                                cand_p = resolved_session / raw_fp
                            if cand_p.is_file():
                                dref_p = cand_p
                        cur_png = run_dir / "slides_png" / f"slide_{sn:02d}.png"
                        p_fut_map[
                            ex.submit(
                                _repair_single_slide,
                                slide_obj=sl_obj,
                                dom_issues=dom_issues_by_slide.get(sn, []),
                                vision_issues=pixel_issues_by_slide.get(sn, []),
                                kit=kit,
                                font_families=font_families,
                                style_ref_sheet=style_ref_sheet,
                                current_png=cur_png if cur_png.is_file() else None,
                                diagram_ref_path=dref_p if (dref_p and dref_p.is_file()) else None,
                                use_framed_photos=use_framed_photos,
                                session_dir=resolved_session,
                                trace_file=active_trace,
                                visual_fact=vf_m,
                            )
                        ] = sn
                    for fut in as_completed(p_fut_map):
                        sn = p_fut_map[fut]
                        try:
                            rep = fut.result()
                            if isinstance(rep, dict) and rep.get("slide_html"):
                                pixel_repaired_map[sn] = rep
                        except Exception:
                            continue

                if pixel_repaired_map:
                    cand_slides = [dict(s) for s in slides_state]
                    for sn, rep in pixel_repaired_map.items():
                        cand_slides[sn - 1].update(rep)

                    staging_dir = run_dir / "_vision_repair_staging"
                    try:
                        if staging_dir.exists():
                            shutil.rmtree(staging_dir, ignore_errors=True)
                        staging_dir.mkdir(parents=True, exist_ok=True)
                        _, cand_kernel = _render_slides_to_dir(cand_slides, staging_dir)

                        base_rank = (
                            kernel["passed_slides"],
                            -kernel["violations"],
                            kernel["score"],
                        )
                        cand_rank = (
                            cand_kernel["passed_slides"],
                            -cand_kernel["violations"],
                            cand_kernel["score"],
                        )
                        if cand_rank >= base_rank:
                            _promote_staging_artifacts(staging_dir, run_dir)
                            slides_state = cand_slides
                            kernel = cand_kernel
                            state["slides"] = slides_state
                            _write_json_atomic(run_dir / "deck_v6_state.json", state)
                    except Exception:
                        pass
                    finally:
                        shutil.rmtree(staging_dir, ignore_errors=True)
        except Exception:
            pass
        finally:
            shutil.rmtree(vision_sheets_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Step 5/5 — Interactive 16:9 `deck.html` + Metadata
        # ------------------------------------------------------------------
        _set_status(
            True, 5, 5, 94,
            "5/5 Building interactive 16:9 deck.html & finalizing metadata…",
            f"{len(slides_state)} slides · DOM {kernel['passed_slides']}/{kernel['slide_count']} PASS",
            job_id=job_id,
        )
        _build_interactive_deck_html(
            title=deck_title,
            slug=resolved_slug,
            slides=slides_state,
            style_tokens_css=style_tokens_css,
            font_families=font_families,
            out_html=run_dir / "deck.html",
        )
        _persist_deck_state_and_compat_files(
            run_dir=run_dir,
            state=state,
            kernel=kernel,
            style_match_score=style_match_score,
        )

        ts_bust = int(time.time())
        slides_meta = _build_slides_meta(slides_state, resolved_slug, ts_bust)
        elapsed_s = round(time.time() - t_start, 1)

        _set_status(
            False, 5, 5, 100,
            "Presentation Deck Ready!",
            deck_title,
            job_id=job_id,
        )
        return {
            "ok": True,
            "slug": resolved_slug,
            "title": deck_title,
            "summary": deck_summary,
            "deck_url": f"/runs/{resolved_slug}/deck.html?v={ts_bust}",
            "pdf_url": f"/runs/{resolved_slug}/deck.pdf?v={ts_bust}",
            "slides_meta": slides_meta,
            "chapters": sel_chapters,
            "skips": skips,
            "kernel": {
                "passed": kernel["passed"],
                "passed_slides": kernel["passed_slides"],
                "slide_count": kernel["slide_count"],
                "violations": kernel["violations"],
                "score": kernel["score"],
            },
            "style_match_score": style_match_score,
            "style_gate": vision_gate if vision_gate.get("ok") else None,
            "kit_hash": state["kit_hash"],
            "style_name": state["style_name"],
            "tier": state["tier"],
            "include_framed_photos": use_framed_photos,
            "seconds": elapsed_s,
            "engine": "html_v6",
        }
    finally:
        _set_status(False, 0, 5, 0, "Idle", "", job_id=job_id)


# ==============================================================================
# Public Entry Point 2: `edit_deck_slide_html_v6`
# ==============================================================================


def edit_deck_slide_html_v6(
    run_dir: Path,
    slide_num: int,
    instruction: str,
) -> dict[str, Any]:
    """Surgically edit a single slide in a v6 HTML deck, re-rendering PNGs, `deck.pdf`, and `deck.html`."""
    run_path = Path(run_dir)
    state_path = run_path / "deck_v6_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"v6 deck state not found: {state_path}")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    slides = state.get("slides") or []
    if not isinstance(slides, list) or not slides:
        raise ValueError("deck_v6_state.json contains no slides")

    idx = max(0, min(len(slides) - 1, _safe_int(slide_num, 1) - 1))
    cur = dict(slides[idx])
    sn = int(cur.get("slide_num") or (idx + 1))

    clean_instr = str(instruction or "").strip()
    if not clean_instr:
        raise ValueError("Edit instruction cannot be empty")

    font_families = _normalize_font_families(state.get("font_families"))
    style_tokens_css = str(state.get("style_tokens_css") or "").strip()
    use_framed_photos = bool(state.get("include_framed_photos", False))
    sess_dir_str = str(state.get("session_dir") or "").strip()
    session_dir = Path(sess_dir_str) if sess_dir_str and Path(sess_dir_str).is_dir() else None

    image_files: list[Path] = []
    legend: list[str] = []
    ref_str = str(state.get("style_ref_sheet_path") or "").strip()
    if ref_str and Path(ref_str).is_file():
        image_files.append(Path(ref_str))
        legend.append(f"Image {len(image_files)}: ORIGINAL VIDEO STYLE REFERENCE SHEET.")
    cur_png = run_path / "slides_png" / f"slide_{sn:02d}.png"
    if cur_png.is_file():
        image_files.append(cur_png)
        legend.append(f"Image {len(image_files)}: CURRENT SLIDE {sn:02d} RENDER.")

    prompt = f"""Edit Slide #{sn} of presentation "{state.get('title', 'Deck')}" according to the user's instruction while maintaining 100% visual unity with the approved video style kit.

ATTACHED IMAGES:
{chr(10).join(legend) if legend else '(none)'}

USER INSTRUCTION:
{clean_instr}

CURRENT SLIDE METADATA:
- Title: {cur.get('title', '')}
- Role: {cur.get('layout_role', 'slide')}
- Chapter: {cur.get('chapter_title', '')}
- Primary Timestamp: {cur.get('primary_t_s', 0.0)}s
- Speaker Note: {cur.get('speaker_note', '')}

APPROVED STYLE TOKENS CSS:
```css
{style_tokens_css}
```

AVAILABLE LOCAL FONTS: {", ".join(font_families)}

CURRENT SLIDE HTML:
```html
{cur.get('slide_html', '')}
```

CURRENT SLIDE CSS:
```css
{cur.get('slide_css', '')}
```

RULES:
1. Keep exact 1920x1080 fixed viewport `<section class="slide" data-slide-num="{sn}" data-t="{_safe_float(cur.get('primary_t_s'), 0.0):.1f}" style="width:1920px;height:1080px;position:relative;overflow:hidden;">`.
2. Zero `<script>`, zero external URLs{', zero <img> tags' if not use_framed_photos else ''}.
3. Keep typography crisp (>= 48px titles, >= 22px body), strong WCAG contrast, zero HTML/SVG overlap or clipping, zero monospace timestamps in visible eyebrows/copy, zero template labels (`HERO ·`, `KEY STAT`, `short bar`, `click to seek`), and preserve clickable `data-t` attributes.
4. Return JSON `{{"title": string, "layout_role": string, "speaker_note": string, "slide_html": string, "slide_css": string}}`."""

    resp = query_claude_sdk_json(
        prompt=prompt,
        schema=SLIDE_EDIT_SCHEMA,
        system_prompt=(
            "You are a Principal Presentation Designer making a clean surgical edit to one 1920x1080 HTML+CSS+SVG slide "
            "while preserving the video's visual identity and DOM layout physics."
        ),
        image_files=image_files or None,
        effort="low",
        model="claude-sonnet-5-5",
        timeout_s=60.0,
    )
    res = resp.get("result") or {}
    new_html_raw = str(res.get("slide_html") or "").strip()
    if not new_html_raw:
        raise RuntimeError("Slide edit returned empty slide_html")

    primary_t_s = _safe_float(cur.get("primary_t_s"), 0.0) or 0.0
    clean_html, inline_css = _sanitize_slide_html_and_extract_css(
        new_html_raw,
        sn,
        primary_t_s,
        use_framed_photos=use_framed_photos,
        session_dir=session_dir,
    )
    raw_css = "\n".join(filter(None, [str(res.get("slide_css") or "").strip(), inline_css]))
    scoped_css = _sanitize_and_scope_css(raw_css, sn, root_classes=_extract_root_classes(clean_html))

    cur["title"] = str(res.get("title") or cur.get("title") or f"Slide {sn}").strip()
    cur["layout_role"] = str(res.get("layout_role") or cur.get("layout_role") or "slide").strip()
    cur["speaker_note"] = str(res.get("speaker_note") or cur.get("speaker_note") or "").strip()
    cur["slide_html"] = clean_html
    cur["slide_css"] = raw_css
    cur["scoped_css"] = scoped_css
    if isinstance(cur.get("provenance"), dict):
        cur["provenance"]["kind"] = cur["layout_role"]

    slides[idx] = cur
    state["slides"] = slides

    # Re-render PNGs + multi-page 16:9 vector deck.pdf + deck.html
    from studio.dom_physics_kernel import render_html_slides_artifacts

    html_list = [s["slide_html"] for s in slides]
    comb_css = style_tokens_css + "\n\n" + "\n\n".join(s.get("scoped_css") or "" for s in slides if s.get("scoped_css"))
    render_res = render_html_slides_artifacts(html_list, comb_css, run_path, font_families)
    kernel = _kernel_summary(render_res, len(slides))

    slug = str(state.get("slug") or run_path.name)
    _build_interactive_deck_html(
        title=str(state.get("title") or "Presentation"),
        slug=slug,
        slides=slides,
        style_tokens_css=style_tokens_css,
        font_families=font_families,
        out_html=run_path / "deck.html",
    )
    existing_eval = _read_json_safe(run_path / "eval.json")
    prev_style_score = (
        _safe_float(existing_eval.get("style_match_score"), None)
        if isinstance(existing_eval, dict)
        else None
    )
    _persist_deck_state_and_compat_files(
        run_dir=run_path,
        state=state,
        kernel=kernel,
        style_match_score=prev_style_score,
    )

    ts_v = int(time.time())
    return {
        "ok": True,
        "slug": slug,
        "slide_num": sn,
        "deck_url": f"/runs/{slug}/deck.html?v={ts_v}",
        "pdf_url": f"/runs/{slug}/deck.pdf?v={ts_v}",
        "png_url": f"/runs/{slug}/slides_png/slide_{sn:02d}.png?v={ts_v}",
        "title": cur["title"],
        "layout_kind": cur["layout_role"],
        "primary_t_s": primary_t_s,
        "provenance": cur.get("provenance") or {"primary_t_s": primary_t_s},
        "kernel": {
            "passed": kernel["passed"],
            "passed_slides": kernel["passed_slides"],
            "slide_count": kernel["slide_count"],
            "violations": kernel["violations"],
            "score": kernel["score"],
        },
        "engine": "html_v6",
    }
