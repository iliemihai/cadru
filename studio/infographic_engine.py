"""Visual-First Editorial Infographic Poster Compiler (Typst 0.15 + Visual Diagrams + Vega-Lite + Claude Critic).

Distills an entire video (strictly from the user-selected chapters) into ONE compact, diagram-dense
editorial poster (`width: 840pt, height: auto`). The poster is VISUAL-FIRST, never a wall of text cards:

  Zone 1 — Compact hero banner: title, 1-line subtitle, 1-sentence thesis, 3–4 big-number KPI badges.
  Zone 2 — Visual storyboard: 4–6 large plates rendered deterministically by `studio/visual_diagrams.py`
           (causal_flow, scale_ladder, concept_map, visual_comparison, visual_timeline) and Vega-Lite 6.5
           charts (`studio/figure_compiler.py`), plus at most 2 curated real-frame evidence callouts.
  Zone 3 — Takeaway strip: 3 icon-led micro-takeaways (≤10 words each).

The LLM (`claude-opus-5-5`) only authors a STRUCTURED plan (JSON specs, short labels). All Typst layout is
assembled deterministically with hard word budgets, then gated by `studio/infographic_critic.py`
(`measure_text_density` + `critique_infographic_with_claude`). A FAIL triggers one visual-compression
repair pass (`claude-sonnet-5-5`) on the plan, followed by a recompile.

Outputs (in `runs/<slug>/infographic/`):
  - `infographic.svg`  (native vector poster)
  - `infographic.pdf`  (native single-page vector PDF)
  - `infographic.png`  (2x Retina `1680px` wide full-height PNG rendered in headless Chrome)
  - `infographic.html` (zoomable / pannable poster viewer with PNG & PDF downloads)
"""

from __future__ import annotations

import base64
import copy
import hashlib
import html
import json
import math
import re
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import typst
from PIL import Image

from studio.browser_pool import extract_active_families, get_browser_pool
from studio.claude_sdk_engine import (
    _build_labeled_contact_sheet,
    _fmt_mmss,
    _ocr_quarantine_chapter_cards,
    _slugify,
    claude_sdk_status,
    query_claude_sdk_json,
)
from studio.physics_kernel import CHROME_ARGS, CHROME_EXECUTABLE
from studio.typst_engine import (
    FONTS_DIR,
    _auto_repair_delimiters_and_commas,
    _typst_font_chain_expr,
    extract_palette_tokens,
    rasterize_svg_2x_for_typst,
    sanitize_typst_slide_source,
)
from studio.typst_harness import set_compile_status

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
POSTER_WIDTH_PT = 840.0

PRIMARY_MODEL = "claude-opus-5-5"
REPAIR_MODEL = "claude-sonnet-5-5"
MAX_POLISH_PASSES = 2

# Hard word budgets (enforced deterministically after the LLM, so the poster can never become a text wall)
WB_TITLE = 10
WB_SUBTITLE = 14
WB_THESIS = 24
WB_KPI_VALUE = 3
WB_KPI_LABEL = 4
WB_ACT_TAG = 6
WB_ACT_LABEL = 3
WB_STORY_BEAT = 7
WB_BRIDGE = 18
WB_VERDICT = 18
WB_CHART_HEADLINE = 8
WB_CHART_CAPTION = 14
WB_EVIDENCE_CAPTION = 10
WB_TAKEAWAY = 10

DIAGRAM_KINDS = [
    "causal_flow",
    "scale_ladder",
    "concept_map",
    "visual_comparison",
    "visual_timeline",
    "point_counterpoint",
]
KIND_LABELS = {
    "causal_flow": "Causal flow",
    "scale_ladder": "Scale ladder",
    "concept_map": "Concept map",
    "visual_comparison": "Comparison",
    "visual_timeline": "Timeline",
    "point_counterpoint": "Point & Counterpoint",
    "chart": "Data",
}
TAKEAWAY_ICONS = ["target", "bolt", "eye", "clock", "layers", "check", "trend"]

CONTENT_SHAPES = [
    "ARGUMENT",
    "PROCESS",
    "CONVERSATION",
    "DECISIONS",
    "CHRONOLOGY",
    "COMPARISON",
    "SHOWCASE",
]

# Declarative specification for all 7 P0 Content Shape Spines built over 10 shared modules:
# hero, causal_flow, step_grid, checklist, quote_wall, decision_log, timeline, feature_trio,
# kpi_strip, point_counterpoint (+ table_card)
SPINE_CONFIGS: dict[str, dict[str, Any]] = {
    "ARGUMENT": {
        "hero_kicker": "ARGUMENT BRIEF",
        "section_prefix": "CLAIM",
        "section_signifier": "01 · CLAIM",
        "roadmap_label": "Argument arc",
        "verdict_kicker": "VERDICT",
        "modules": ["hero", "kpi_strip", "causal_flow", "table_card"],
        "allow_zero_kpis": True,
    },
    "PROCESS": {
        "hero_kicker": "HOW-TO PLAYBOOK",
        "section_prefix": "STEP",
        "section_signifier": "STEP 01",
        "roadmap_label": "Workflow stages",
        "verdict_kicker": "EXECUTION RULE",
        "modules": ["hero", "kpi_strip", "step_grid", "checklist"],
        "allow_zero_kpis": True,
    },
    "CONVERSATION": {
        "hero_kicker": "CONVERSATION DIGEST",
        "section_prefix": "THEME",
        "section_signifier": "THEME 01",
        "roadmap_label": "Key themes",
        "verdict_kicker": "CORE TAKEAWAY",
        "modules": ["hero", "quote_wall", "point_counterpoint"],
        "allow_zero_kpis": True,
    },
    "DECISIONS": {
        "hero_kicker": "DECISIONS & ACTIONS",
        "section_prefix": "DECISION",
        "section_signifier": "DECISION 01",
        "roadmap_label": "Meeting topics",
        "verdict_kicker": "NEXT CHECKPOINT",
        "modules": ["hero", "decision_log", "checklist"],
        "allow_zero_kpis": True,
    },
    "CHRONOLOGY": {
        "hero_kicker": "CHRONOLOGY & TURNING POINTS",
        "section_prefix": "MILESTONE",
        "section_signifier": "LAP / TIME",
        "roadmap_label": "Key phases",
        "verdict_kicker": "OUTCOME",
        "modules": ["hero", "kpi_strip", "timeline", "causal_flow"],
        "allow_zero_kpis": True,
    },
    "COMPARISON": {
        "hero_kicker": "HEAD-TO-HEAD COMPARISON",
        "section_prefix": "OPTION",
        "section_signifier": "OPTION A/B",
        "roadmap_label": "Comparison axes",
        "verdict_kicker": "RECOMMENDATION",
        "modules": ["hero", "kpi_strip", "point_counterpoint", "table_card"],
        "allow_zero_kpis": True,
    },
    "SHOWCASE": {
        "hero_kicker": "PRODUCT SHOWCASE",
        "section_prefix": "FEATURE",
        "section_signifier": "FEATURE 01",
        "roadmap_label": "Highlights",
        "verdict_kicker": "CALL TO ACTION",
        "modules": ["hero", "kpi_strip", "feature_trio"],
        "allow_zero_kpis": True,
    },
}


# ==============================================================================
# 1. Strict JSON Schemas (built lazily so they always embed the live diagram schema)
# ==============================================================================

def _diagram_item_schema() -> dict[str, Any]:
    """Return `visual_diagrams.DIAGRAM_ITEM_SCHEMA` (one diagram spec), with a permissive fallback."""
    try:
        from studio import visual_diagrams as vd

        item = None
        for name in ("DIAGRAM_SPEC_SCHEMA", "DIAGRAM_ITEM_SCHEMA", "DIAGRAM_SPECS_ARRAY_SCHEMA"):
            cand = getattr(vd, name, None)
            if isinstance(cand, dict) and cand.get("type") == "array":
                cand = cand.get("items")
            if isinstance(cand, dict) and cand.get("type") == "object":
                item = cand
                break
        if isinstance(item, dict):
            return copy.deepcopy(item)
    except Exception:
        pass
    return {
        "type": "object",
        "properties": {"kind": {"type": "string", "enum": DIAGRAM_KINDS}, "title": {"type": "string"}},
        "required": ["kind", "title"],
    }


_NARRATIVE_PLATE_PROPS: dict[str, Any] = {
    "section_tag": {
        "type": "string",
        "description": "shape-native section tag, e.g. '01 · CLAIM', 'STEP 01', 'THEME 01', 'DECISION 01', 'LAP 18', 'OPTION A', 'FEATURE 01'",
    },
    "story_beat": {"type": "string", "description": "<= 6 words: what this plate adds to the poster"},
    "bridge_to_next": {
        "type": "string",
        "description": "8-14 word transition to the NEXT plate (or empty string if standalone)",
    },
}
NARRATIVE_PLATE_KEYS = list(_NARRATIVE_PLATE_PROPS)


_CONTENT_SHAPE_ALIASES: dict[str, str] = {
    "TIMELINE": "CHRONOLOGY",
    "COMPARE": "COMPARISON",
    "DECISION": "DECISIONS",
    "TUTORIAL": "PROCESS",
    "HOW_TO": "PROCESS",
    "HOWTO": "PROCESS",
    "METRIC_GRID": "SHOWCASE",
    "METRICS": "SHOWCASE",
    "PODCAST": "CONVERSATION",
    "INTERVIEW": "CONVERSATION",
    "MEETING": "DECISIONS",
}


def _normalize_content_shape(content_shape: Any) -> str:
    raw = str(content_shape or "ARGUMENT").strip().upper().replace("-", "_").replace(" ", "_")
    mapped = _CONTENT_SHAPE_ALIASES.get(raw, raw)
    return mapped if mapped in SPINE_CONFIGS else "ARGUMENT"


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return int(round(x)) if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


_SHAPE_SCHEMA_KEYS: dict[str, list[str]] = {
    "ARGUMENT": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "kpis", "diagrams", "charts", "table_card", "verdict", "takeaways"],
    "PROCESS": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "kpis", "steps", "dos", "donts", "diagrams", "verdict", "takeaways"],
    "CONVERSATION": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "quotes", "comparison_pairs", "diagrams", "verdict", "takeaways"],
    "DECISIONS": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "decisions", "action_items", "open_questions", "verdict", "takeaways"],
    "CHRONOLOGY": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "kpis", "timeline_events", "diagrams", "charts", "verdict", "takeaways"],
    "COMPARISON": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "kpis", "comparison_pairs", "table_card", "diagrams", "charts", "verdict", "takeaways"],
    "SHOWCASE": ["title", "subtitle", "core_thesis", "sections", "opening_bridge", "kpis", "features", "cta", "diagrams", "verdict", "takeaways"],
}

_FORBIDDEN_SCHEMA_BOUNDS = frozenset({
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "multipleOf",
    "uniqueItems",
})


def _strip_unsupported_schema_bounds(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_unsupported_schema_bounds(v)
            for k, v in obj.items()
            if k not in _FORBIDDEN_SCHEMA_BOUNDS
        }
    if isinstance(obj, list):
        return [_strip_unsupported_schema_bounds(x) for x in obj]
    return obj


def build_infographic_plan_schema(content_shape: str = "ARGUMENT") -> dict[str, Any]:
    """Theme-free, Anthropic-strict infographic plan schema scoped to active content_shape."""
    shape = _normalize_content_shape(content_shape)
    cfg = SPINE_CONFIGS[shape]
    full_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "title", "subtitle", "core_thesis",
            "kpis", "sections", "opening_bridge", "diagrams", "charts",
            "steps", "dos", "donts", "quotes", "decisions", "action_items",
            "open_questions", "timeline_events", "comparison_pairs",
            "features", "cta", "table_card", "verdict", "takeaways",
        ],
        "properties": {
            "title": {"type": "string"},
            "subtitle": {"type": "string"},
            "core_thesis": {"type": "string"},
            "sections": {
                "type": "array",
                "description": "2-5 shape-native roadmap sections",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["num", "section_tag", "label", "time_range"],
                    "properties": {
                        "num": {"type": "integer", "description": "1-based section index (1..8)"},
                        "section_tag": {"type": "string", "description": f"shape-native tag like '{cfg['section_signifier']}'"},
                        "label": {"type": "string", "description": "roadmap label, 2-4 words"},
                        "time_range": {"type": "string", "description": "'MM:SS–MM:SS' or 'H:MM:SS–H:MM:SS'"},
                    },
                },
            },
            "opening_bridge": {"type": "string"},
            "verdict": {"type": "string"},
            "kpis": {
                "type": "array",
                "description": "0-4 ledger-verified KPI badges. Leave [] on T0 podcasts/meetings!",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["value", "label", "t_s", "fact_id"],
                    "properties": {
                        "value": {"type": "string"},
                        "label": {"type": "string"},
                        "t_s": {"type": "number", "description": "video timestamp in seconds (0.1s precision), or -1 if unknown"},
                        "fact_id": {"type": "string", "description": "ledger fact_id (e.g. 'F001') or ''"},
                    },
                },
            },
            "diagrams": {
                "type": "array",
                "description": "0-5 structured visual diagram specs",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "order", "timestamp", *NARRATIVE_PLATE_KEYS,
                        "evidence_frame_id", "evidence_caption", "spec_json",
                    ],
                    "properties": {
                        "order": {"type": "integer"},
                        "timestamp": {"type": "string"},
                        **copy.deepcopy(_NARRATIVE_PLATE_PROPS),
                        "evidence_frame_id": {"type": "string"},
                        "evidence_caption": {"type": "string"},
                        "spec_json": {"type": "string", "description": "JSON string of the diagram spec object (see prompt)"},
                    },
                },
            },
            "charts": {
                "type": "array",
                "description": "0-2 Vega-Lite charts backed by verified ledger numbers",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "order", "timestamp", *NARRATIVE_PLATE_KEYS, "headline", "caption",
                        "evidence_frame_id", "evidence_caption", "vega_lite_json",
                    ],
                    "properties": {
                        "order": {"type": "integer"},
                        "timestamp": {"type": "string"},
                        **copy.deepcopy(_NARRATIVE_PLATE_PROPS),
                        "headline": {"type": "string"},
                        "caption": {"type": "string"},
                        "evidence_frame_id": {"type": "string"},
                        "evidence_caption": {"type": "string"},
                        "vega_lite_json": {"type": "string"},
                    },
                },
            },
            # --- Shared P0 spine modules (populate relevant ones for active content_shape, else []) ---
            "steps": {
                "type": "array",
                "description": "PROCESS spine: 4-8 ordered 2-col step grid items",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["step_num", "title", "detail", "t_s"],
                    "properties": {
                        "step_num": {"type": "integer"},
                        "title": {"type": "string"},
                        "detail": {"type": "string"},
                        "t_s": {"type": "number"},
                    },
                },
            },
            "dos": {"type": "array", "description": "up to 5 recommended actions", "items": {"type": "string"}},
            "donts": {"type": "array", "description": "up to 5 pitfalls to avoid", "items": {"type": "string"}},
            "quotes": {
                "type": "array",
                "description": "CONVERSATION spine: 4-6 asymmetric quote wall items",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["quote", "speaker", "theme", "t_s", "featured"],
                    "properties": {
                        "quote": {"type": "string"},
                        "speaker": {"type": "string"},
                        "theme": {"type": "string"},
                        "t_s": {"type": "number"},
                        "featured": {"type": "boolean"},
                    },
                },
            },
            "decisions": {
                "type": "array",
                "description": "DECISIONS spine: up to 6 agreed decisions",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["decision", "rationale", "owner", "t_s"],
                    "properties": {
                        "decision": {"type": "string"},
                        "rationale": {"type": "string"},
                        "owner": {"type": "string"},
                        "t_s": {"type": "number"},
                    },
                },
            },
            "action_items": {
                "type": "array",
                "description": "DECISIONS spine: up to 8 action items with owner/deadline/t_s",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["task", "owner", "deadline", "t_s"],
                    "properties": {
                        "task": {"type": "string"},
                        "owner": {"type": "string"},
                        "deadline": {"type": "string"},
                        "t_s": {"type": "number"},
                    },
                },
            },
            "open_questions": {"type": "array", "description": "up to 5 open questions", "items": {"type": "string"}},
            "timeline_events": {
                "type": "array",
                "description": "CHRONOLOGY spine: 4-8 event-flag timeline milestones + turning points",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["marker", "title", "detail", "t_s", "turning_point"],
                    "properties": {
                        "marker": {"type": "string"},
                        "title": {"type": "string"},
                        "detail": {"type": "string"},
                        "t_s": {"type": "number"},
                        "turning_point": {"type": "boolean"},
                    },
                },
            },
            "comparison_pairs": {
                "type": "array",
                "description": "COMPARISON / CONVERSATION spine: 2-5 point vs counterpoint pairs",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["topic", "point", "counterpoint", "label_a", "label_b", "t_s"],
                    "properties": {
                        "topic": {"type": "string"},
                        "point": {"type": "string"},
                        "counterpoint": {"type": "string"},
                        "label_a": {"type": "string"},
                        "label_b": {"type": "string"},
                        "t_s": {"type": "number"},
                    },
                },
            },
            "features": {
                "type": "array",
                "description": "SHOWCASE spine: 3-6 feature trio cards",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["icon", "title", "benefit", "metric", "t_s"],
                    "properties": {
                        "icon": {"type": "string"},
                        "title": {"type": "string"},
                        "benefit": {"type": "string"},
                        "metric": {"type": "string"},
                        "t_s": {"type": "number"},
                    },
                },
            },
            "cta": {"type": "string", "description": "SHOWCASE spine: call to action"},
            "table_card": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "headers", "rows", "caption"],
                "properties": {
                    "title": {"type": "string"},
                    "headers": {"type": "array", "items": {"type": "string"}},
                    "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                    "caption": {"type": "string"},
                },
            },
            "takeaways": {
                "type": "array",
                "description": "0-3 micro-takeaways",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["icon", "text"],
                    "properties": {
                        "icon": {"type": "string"},
                        "text": {"type": "string"},
                    },
                },
            },
        },
    }
    keep_keys = _SHAPE_SCHEMA_KEYS.get(shape, _SHAPE_SCHEMA_KEYS["ARGUMENT"])
    pruned_props = {k: full_schema["properties"][k] for k in keep_keys if k in full_schema["properties"]}
    return _strip_unsupported_schema_bounds({
        "type": "object",
        "additionalProperties": False,
        "required": list(pruned_props.keys()),
        "properties": pruned_props,
    })


# Live module-level snapshot (callers that need the freshest diagram schema should call the builder).
INFOGRAPHIC_PLAN_SCHEMA: dict[str, Any] = build_infographic_plan_schema()


VEGA_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["vega_lite_json"],
    "properties": {"vega_lite_json": {"type": "string"}},
}


# ==============================================================================
# 2. Header Banner SVG (840x220 decorative art, zero <text>/<line>)
# ==============================================================================

def _fallback_header_svg(tokens: dict[str, str]) -> str:
    """Clean geometric 840x220 decorative banner using Style DNA tokens."""
    bg1, bg2, bg3 = tokens["bg1"], tokens["bg2"], tokens["bg3"]
    acc, warm, cool = tokens["accent"], tokens["warm"], tokens["cool"]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 220" width="840" height="220">
  <defs>
    <linearGradient id="hg0" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{bg1}"/>
      <stop offset="55%" stop-color="{bg2}"/>
      <stop offset="100%" stop-color="{bg3}"/>
    </linearGradient>
    <radialGradient id="hg1" cx="84%" cy="22%" r="48%">
      <stop offset="0%" stop-color="{warm}" stop-opacity="0.46"/>
      <stop offset="100%" stop-color="{warm}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="840" height="220" fill="url(#hg0)"/>
  <rect width="840" height="220" fill="url(#hg1)"/>
  <circle cx="725" cy="54" r="96" fill="{warm}" opacity="0.22"/>
  <circle cx="725" cy="54" r="52" fill="{acc}" opacity="0.28"/>
  <path d="M0 176 C 210 142, 460 198, 840 124 L 840 220 L 0 220 Z" fill="{bg3}" opacity="0.72"/>
  <path d="M0 194 C 260 168, 540 208, 840 162 L 840 220 L 0 220 Z" fill="{cool}" opacity="0.24"/>
  <path d="M0 176 C 210 142, 460 198, 840 124" fill="none" stroke="{acc}" stroke-width="3.5" opacity="0.85"/>
</svg>"""


def save_verified_header_svg(svg_code: str, out_path: Path, tokens: dict[str, str]) -> Path:
    """Validate an LLM-authored 840x220 header banner SVG (strip <text> and <line> stick figures)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (svg_code or "").strip()
    if "<svg" not in raw:
        out_path.write_text(_fallback_header_svg(tokens), encoding="utf-8")
        return out_path
    m = re.search(r"<svg\b[\s\S]*?</svg>", raw, flags=re.IGNORECASE)
    raw = m.group(0) if m else raw
    raw = re.sub(r"<text\b[\s\S]*?</text>", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<line\b[^>]*/>", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<line\b[\s\S]*?</line>", "", raw, flags=re.IGNORECASE)
    try:
        root = ET.fromstring(raw)
        if not root.get("viewBox"):
            root.set("viewBox", "0 0 840 220")
        root.set("width", "840")
        root.set("height", "220")
        out_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    except Exception:
        out_path.write_text(_fallback_header_svg(tokens), encoding="utf-8")
    return out_path



# ==============================================================================
# 3. Typst 0.15 Visual-First Poster Preamble (helpers take plain Typst strings)
# ==============================================================================

def build_infographic_preamble(
    style_dna: dict[str, Any],
    header_svg_rel: str = "/assets/header_banner.svg",
) -> str:
    """Build the parametric Typst 0.15 poster preamble (`width: 840pt, height: auto`) with all 10 shared P0 modules."""
    t = extract_palette_tokens(style_dna)
    f_disp_chain = _typst_font_chain_expr(t["font_display"], t["font_math"], t["font_symbols"])
    f_body_chain = _typst_font_chain_expr(t["font_body"], t["font_math"], t["font_symbols"])
    f_mono_chain = _typst_font_chain_expr(t["font_mono"], t["font_math"], t["font_symbols"])
    disp_wt = int(t.get("font_display_weight") or 700)
    body_wt = int(t.get("font_body_weight") or 400)
    r_card = f"{float(t.get('radius_card', 10.0)):.1f}pt"
    r_badge = f"{float(t.get('radius_badge', 4.0)):.1f}pt"
    sw = f"{float(t.get('stroke_width', 1.0)):.2f}pt"
    is_brand_band = "true" if t.get("brand_mode") == "BRAND_BAND" else "false"
    is_dark = "true" if t.get("is_dark") else "false"

    return f"""// Parametric StyleSpec v2 Infographic Preamble (840pt x auto Vector Canvas)
#let c-bg = rgb("{t["bg1"]}")
#let c-bg2 = rgb("{t["bg2"]}")
#let c-bg3 = rgb("{t["bg3"]}")
#let c-surface = rgb("{t["surface"]}")
#let c-surface-alt = rgb("{t["surface_alt"]}")
#let c-dark = rgb("{t["dark_panel"]}")
#let c-line = rgb("{t["line"]}")
#let c-ink = rgb("{t["ink_surface"]}")
#let c-ink-alt = rgb("{t["ink_alt"]}")
#let c-ink-muted = rgb("{t["ink_muted"]}")
#let c-ink-dark = rgb("{t["ink_dark"]}")
#let c-ink-bg = rgb("{t["ink_bg"]}")
#let c-accent = rgb("{t["accent"]}")
#let c-accent-fill = rgb("{t["accent_fill"]}")
#let c-warm = rgb("{t["warm"]}")
#let c-cool = rgb("{t["cool"]}")
#let c-pos = rgb("{t["pos_green"]}")
#let c-neg = rgb("{t["neg_red"]}")
#let c-badge = rgb("{t["badge_bg"]}")
#let c-badge-ink = rgb("{t["badge_ink"]}")
#let c-brand-band = rgb("{t["brand_band_bg"]}")
#let c-brand-band-ink = rgb("{t["brand_band_ink"]}")
#let c-metric = rgb("{t["metric_surface"]}")
#let c-metric-dark = rgb("{t["metric_dark"]}")

#let r-card = {r_card}
#let r-badge = {r_badge}
#let s-width = {sw}
#let is-dark-theme = {is_dark}
#let is-brand-band = {is_brand_band}

#let f-display = {f_disp_chain}
#let f-body = {f_body_chain}
#let f-mono = {f_mono_chain}
#let w-display = {disp_wt}
#let w-body = {body_wt}

#set page(width: 840pt, height: auto, margin: (x: 34pt, y: 30pt), fill: c-bg)
#set text(font: f-body, weight: w-body, size: 11.5pt, fill: c-ink-bg)
#set par(leading: 0.5em, justify: false)
#set block(spacing: 0pt)
#show math.equation: set text(font: "{t["font_math"]}")

// --- Micro icons (pure Typst geometry, no fonts / emoji) ---
#let ticon(name, col: c-warm) = box(width: 24pt, height: 24pt)[
  #if name == "target" {{
    place(center + horizon, circle(radius: 10pt, stroke: 1.8pt + col))
    place(center + horizon, circle(radius: 5.5pt, stroke: 1.8pt + col))
    place(center + horizon, circle(radius: 2.2pt, fill: col))
  }} else if name == "bolt" {{
    place(center + horizon, polygon(fill: col, (8pt, 0pt), (2pt, 13pt), (8pt, 13pt), (5pt, 24pt), (17pt, 9pt), (10pt, 9pt), (14pt, 0pt)))
  }} else if name == "eye" {{
    place(center + horizon, ellipse(width: 22pt, height: 13pt, stroke: 1.8pt + col))
    place(center + horizon, circle(radius: 3.6pt, fill: col))
  }} else if name == "clock" {{
    place(center + horizon, circle(radius: 10pt, stroke: 1.8pt + col))
    place(top + left, line(start: (12pt, 12pt), end: (12pt, 6pt), stroke: 1.8pt + col))
    place(top + left, line(start: (12pt, 12pt), end: (17pt, 12pt), stroke: 1.8pt + col))
  }} else if name == "layers" {{
    place(top + left, dx: 2pt, dy: 3pt, rect(width: 19pt, height: 5pt, radius: 2pt, fill: col))
    place(top + left, dx: 2pt, dy: 10pt, rect(width: 19pt, height: 5pt, radius: 2pt, fill: col.transparentize(30%)))
    place(top + left, dx: 2pt, dy: 17pt, rect(width: 19pt, height: 5pt, radius: 2pt, fill: col.transparentize(55%)))
  }} else if name == "trend" {{
    place(top + left, line(start: (2pt, 19pt), end: (8pt, 12pt), stroke: 2.2pt + col))
    place(top + left, line(start: (8pt, 12pt), end: (13pt, 15pt), stroke: 2.2pt + col))
    place(top + left, line(start: (13pt, 15pt), end: (21pt, 4pt), stroke: 2.2pt + col))
    place(top + left, polygon(fill: col, (16pt, 4pt), (23pt, 2pt), (22pt, 9pt)))
  }} else {{
    place(center + horizon, circle(radius: 10.5pt, fill: col))
    place(top + left, line(start: (6.5pt, 12.5pt), end: (10.5pt, 16.5pt), stroke: 2.2pt + c-dark))
    place(top + left, line(start: (10.5pt, 16.5pt), end: (18pt, 8pt), stroke: 2.2pt + c-dark))
  }}
]

#let ts-pill(ts, dark: false) = if ts != "" {{
  box(
    inset: (x: 7pt, y: 2.5pt),
    radius: 999pt,
    fill: if dark {{ c-ink-dark.transparentize(90%) }} else {{ c-surface-alt }},
    stroke: 0.8pt + (if dark {{ c-metric-dark }} else {{ c-accent }}).transparentize(35%),
  )[#text(font: f-mono, size: 8.5pt, weight: 700, fill: if dark {{ c-metric-dark }} else {{ c-accent }})[#ts]]
}} else {{ [] }}

#let zone-label(num, label) = block(above: 0pt, below: 0pt)[
  #grid(
    columns: (auto, 1fr),
    column-gutter: 10pt,
    align: horizon,
    text(font: f-mono, size: 9pt, weight: 700, tracking: 1.3pt, fill: if is-dark-theme {{ c-metric-dark }} else {{ c-accent }})[#if num != "" [#num #h(4pt)]#upper(label)],
    line(length: 100%, stroke: 0.8pt + c-line),
  )
]

// --- MODULE 1 & 2: HERO + LEDGER-GATED KPI STRIP (0-4 KPIs; omitted cleanly when empty) ---
#let kpi-tile(k) = block(
  width: 100%,
  height: 86pt,
  clip: true,
  fill: c-ink-dark.transparentize(93%),
  inset: (x: 12pt, top: 9pt, bottom: 9pt),
  radius: r-card,
  stroke: (top: 3pt + (if is-brand-band {{ c-brand-band }} else {{ c-metric-dark }}), rest: 0.6pt + c-ink-dark.transparentize(80%)),
)[
  #grid(
    columns: (1fr, auto),
    align: bottom,
    block(width: 100%, height: 30pt)[
      #align(left + bottom)[#text(font: f-display, size: k.at(2), weight: w-display, fill: c-metric-dark, bottom-edge: "baseline")[#k.at(0)]]
    ],
    if k.len() > 4 and k.at(4) != "" {{
      text(font: f-mono, size: 7.5pt, weight: 700, fill: c-ink-dark.transparentize(32%))[#k.at(4)]
    }} else {{ [] }},
  )
  #v(6pt)
  #block(width: 100%)[#par(leading: 0.36em)[#text(font: f-mono, size: k.at(3), weight: 700, tracking: 0.5pt, fill: c-ink-dark.transparentize(10%))[#upper(k.at(1))]]]
]

#let kpi-strip(kpis) = if kpis.len() > 0 {{
  grid(
    columns: (1fr,) * kpis.len(),
    rows: 86pt,
    column-gutter: 10pt,
    ..kpis.map(k => kpi-tile(k)),
  )
}} else {{ [] }}

#let story-roadmap(kick, sections) = block(width: 100%, above: 0pt, below: 0pt)[
  #text(font: f-mono, size: 8.5pt, weight: 700, tracking: 1.2pt, fill: c-metric-dark)[#upper(kick)]
  #v(8pt)
  #let cells = ()
  #for (i, a) in sections.enumerate() {{
    if i > 0 {{
      cells.push(align(center + horizon, polygon(fill: c-metric-dark, (0pt, 0pt), (7pt, 5pt), (0pt, 10pt))))
    }}
    cells.push(block(
      width: 100%,
      height: 48pt,
      fill: c-ink-dark.transparentize(94%),
      radius: r-badge,
      inset: (x: 9pt, y: 6pt),
      stroke: (left: 3pt + (if is-brand-band {{ c-brand-band }} else {{ c-metric-dark }}), rest: 0.6pt + c-ink-dark.transparentize(82%)),
    )[
      #grid(
        columns: (auto, 1fr),
        column-gutter: 8pt,
        align: horizon,
        text(font: f-display, size: 18pt, weight: w-display, fill: c-metric-dark)[#a.at(0)],
        stack(
          dir: ttb,
          spacing: 4pt,
          text(size: 10.5pt, weight: 700, fill: c-ink-dark)[#a.at(1)],
          text(font: f-mono, size: 8pt, fill: c-ink-dark.transparentize(25%))[#a.at(2)],
        ),
      )
    ])
  }}
  #grid(
    columns: (1fr,) + (10pt, 1fr) * calc.max(0, sections.len() - 1),
    column-gutter: 4pt,
    align: horizon,
    ..cells,
  )
]

#let hero(kick, title, subtitle, thesis, kpis, roadmap-kick: "", roadmap: ()) = block(
  width: 100%,
  radius: r-card,
  clip: true,
  fill: c-dark,
  stroke: s-width + c-metric-dark.transparentize(60%),
)[
  #if is-brand-band {{
    block(width: 100%, fill: c-brand-band, inset: (x: 24pt, y: 8pt))[
      #text(font: f-mono, size: 9pt, weight: 700, tracking: 1.0pt, fill: c-brand-band-ink)[#upper(kick)]
    ]
  }}
  #block(width: 100%, inset: (x: 24pt, top: if is-brand-band {{ 16pt }} else {{ 20pt }}, bottom: 20pt), stroke: if is-brand-band {{ none }} else {{ (top: 4pt + c-accent-fill) }})[
    #set text(fill: c-ink-dark)
    #if not is-brand-band {{
      box(fill: c-badge, inset: (x: 8pt, y: 3.5pt), radius: r-badge)[#text(font: f-mono, size: 8.5pt, weight: 700, tracking: 0.9pt, fill: c-badge-ink)[#upper(kick)]]
      v(14pt)
    }}
    #block(above: 0pt, below: 0pt)[#par(leading: 0.28em)[#text(font: f-display, size: 30pt, weight: w-display, tracking: -0.4pt, bottom-edge: "descender")[#title]]]
    #if subtitle != "" {{
      v(10pt)
      block(above: 0pt, below: 0pt)[#text(size: 13pt, fill: c-ink-dark.transparentize(18%))[#subtitle]]
    }}
    #if thesis != "" {{
      v(15pt)
      block(width: 100%, inset: (left: 13pt, y: 3pt), stroke: (left: 3.5pt + (if is-brand-band {{ c-brand-band }} else {{ c-metric-dark }})))[
        #text(font: f-display, size: 14pt, style: "italic", fill: c-ink-dark)[#thesis]
      ]
    }}
    #if kpis.len() > 0 {{
      v(16pt)
      kpi-strip(kpis)
    }}
    #if roadmap.len() > 0 {{
      v(16pt)
      line(length: 100%, stroke: 0.6pt + c-ink-dark.transparentize(78%))
      v(12pt)
      story-roadmap(roadmap-kick, roadmap)
    }}
  ]
]

// --- SHAPE-NATIVE SECTION DIVIDER (zero hardcoded ACT 1) ---
#let section-divider(sig, label, range) = block(width: 100%, breakable: false, above: 0pt, below: 0pt)[
  #grid(
    columns: (auto, auto, 1fr, auto),
    column-gutter: 10pt,
    align: horizon,
    box(fill: if is-brand-band {{ c-brand-band }} else {{ c-badge }}, inset: (x: 9pt, y: 4pt), radius: r-badge)[
      #text(font: f-mono, size: 9.5pt, weight: 700, tracking: 1.2pt, fill: if is-brand-band {{ c-brand-band-ink }} else {{ c-badge-ink }})[#upper(sig)]
    ],
    text(font: f-display, size: 17pt, weight: w-display, fill: c-ink-bg)[#label],
    line(length: 100%, stroke: 1.1pt + c-line),
    ts-pill(range, dark: is-dark-theme),
  )
]

// Backwards-compatible alias
#let act-divider(num, label, range) = section-divider("0" + str(num), label, range)

#let spine-bridge(body, w: auto) = block(width: 100%, breakable: false, above: 0pt, below: 0pt)[
  #stack(
    dir: ttb,
    spacing: 0pt,
    align(center, line(angle: 90deg, length: 12pt, stroke: 2pt + c-accent-fill)),
    align(center, box(
      width: w,
      fill: c-dark,
      inset: (x: 16pt, y: 8pt),
      radius: 14pt,
      stroke: 1.1pt + c-accent-fill.transparentize(35%),
    )[
      #set par(leading: 0.42em)
      #grid(
        columns: if w == auto {{ (auto, auto) }} else {{ (auto, 1fr) }},
        column-gutter: 9pt,
        align: horizon,
        circle(radius: 3.4pt, fill: c-metric-dark),
        text(font: f-display, size: 12pt, style: "italic", fill: c-ink-dark)[#body],
      )
    ]),
    align(center, line(angle: 90deg, length: 9pt, stroke: 2pt + c-accent-fill)),
    align(center, polygon(fill: c-accent-fill, (0pt, 0pt), (12pt, 0pt), (6pt, 8pt))),
  )
]

#let spine-arrow() = block(width: 100%, breakable: false, above: 0pt, below: 0pt)[
  #stack(
    dir: ttb,
    spacing: 0pt,
    align(center, line(angle: 90deg, length: 12pt, stroke: 1.8pt + c-accent-fill.transparentize(25%))),
    align(center, polygon(fill: c-accent-fill, (0pt, 0pt), (10pt, 0pt), (5pt, 6.5pt))),
  )
]

// --- MODULE 3: STEP GRID (PROCESS spine: 2-column numbered steps) ---
#let step-grid(steps) = if steps.len() > 0 {{
  grid(
    columns: (1fr, 1fr),
    column-gutter: 12pt,
    row-gutter: 12pt,
    ..steps.map(st => block(
      width: 100%,
      breakable: false,
      fill: c-surface,
      inset: (x: 15pt, y: 13pt),
      radius: r-card,
      stroke: (left: 3.5pt + c-accent-fill, rest: s-width + c-line),
    )[
      #set text(fill: c-ink)
      #grid(
        columns: (auto, 1fr, auto),
        column-gutter: 8pt,
        align: horizon,
        box(fill: c-badge, inset: (x: 7pt, y: 3pt), radius: r-badge)[#text(font: f-mono, size: 9pt, weight: 700, fill: c-badge-ink)[STEP #st.at(0)]],
        text(font: f-display, size: 14pt, weight: w-display, fill: c-ink)[#st.at(1)],
        ts-pill(st.at(3), dark: false),
      )
      #if st.at(2) != "" {{
        v(7pt)
        text(size: 11.5pt, fill: c-ink-muted)[#st.at(2)]
      }}
    ]),
  )
}} else {{ [] }}

// --- MODULE 4: CHECKLIST (PROCESS / DECISIONS: Do / Don't) ---
#let checklist-card(dos, donts) = if dos.len() > 0 or donts.len() > 0 {{
  grid(
    columns: (1fr, 1fr),
    column-gutter: 12pt,
    block(
      width: 100%,
      breakable: false,
      fill: c-surface,
      inset: 15pt,
      radius: r-card,
      stroke: (top: 3pt + c-pos, rest: s-width + c-line),
    )[
      #set text(fill: c-ink)
      #text(font: f-mono, size: 9.5pt, weight: 700, tracking: 1.1pt, fill: c-pos)[DO · RECOMMENDED]
      #v(9pt)
      #stack(
        dir: ttb,
        spacing: 7pt,
        ..dos.map(item => grid(
          columns: (16pt, 1fr),
          column-gutter: 7pt,
          align: top,
          text(font: f-mono, size: 11pt, weight: 700, fill: c-pos)[✓],
          text(size: 11.5pt, fill: c-ink)[#item],
        )),
      )
    ],
    block(
      width: 100%,
      breakable: false,
      fill: c-surface,
      inset: 15pt,
      radius: r-card,
      stroke: (top: 3pt + c-neg, rest: s-width + c-line),
    )[
      #set text(fill: c-ink)
      #text(font: f-mono, size: 9.5pt, weight: 700, tracking: 1.1pt, fill: c-neg)[DON'T · AVOID]
      #v(9pt)
      #stack(
        dir: ttb,
        spacing: 7pt,
        ..donts.map(item => grid(
          columns: (16pt, 1fr),
          column-gutter: 7pt,
          align: top,
          text(font: f-mono, size: 11pt, weight: 700, fill: c-neg)[✗],
          text(size: 11.5pt, fill: c-ink)[#item],
        )),
      )
    ],
  )
}} else {{ [] }}

// --- MODULE 5: QUOTE WALL (CONVERSATION spine: asymmetric pull-quotes + theme clusters) ---
#let quote-card(q, featured: false) = block(
  width: 100%,
  breakable: false,
  fill: if featured {{ c-dark }} else {{ c-surface }},
  inset: (x: 16pt, y: 14pt),
  radius: r-card,
  stroke: (left: 4pt + (if featured {{ c-metric-dark }} else {{ c-accent-fill }}), rest: s-width + (if featured {{ c-ink-dark.transparentize(82%) }} else {{ c-line }})),
)[
  #let fg = if featured {{ c-ink-dark }} else {{ c-ink }}
  #let sub = if featured {{ c-ink-dark.transparentize(24%) }} else {{ c-ink-muted }}
  #grid(
    columns: (1fr, auto),
    align: horizon,
    text(font: f-mono, size: 8.5pt, weight: 700, tracking: 1.1pt, fill: if featured {{ c-metric-dark }} else {{ c-accent }})[#upper(q.at(2))],
    ts-pill(q.at(3), dark: featured),
  )
  #v(8pt)
  #text(font: f-display, size: if featured {{ 17pt }} else {{ 13.5pt }}, style: "italic", fill: fg)[“#q.at(0)”]
  #v(8pt)
  #text(font: f-mono, size: 9pt, weight: 700, fill: sub)[— #q.at(1)]
]

#let quote-wall(quotes) = if quotes.len() > 0 {{
  let first = quotes.at(0)
  let rest = quotes.slice(1)
  stack(
    dir: ttb,
    spacing: 10pt,
    quote-card(first, featured: true),
    ..(if rest.len() > 0 {{
      (grid(
        columns: (1.15fr, 0.85fr),
        column-gutter: 12pt,
        row-gutter: 10pt,
        ..rest.map(q => quote-card(q, featured: false)),
      ),)
    }} else {{ () }}),
  )
}} else {{ [] }}

// --- MODULE 6: DECISION LOG + ACTION ITEMS + OPEN QUESTIONS (DECISIONS spine) ---
#let decision-log(decisions, actions, open-qs) = stack(
  dir: ttb,
  spacing: 14pt,
  ..(if decisions.len() > 0 {{
    (
      zone-label("01", "Decisions Made"),
      stack(
        dir: ttb,
        spacing: 8pt,
        ..decisions.enumerate().map(((idx, d)) => block(
          width: 100%,
          breakable: false,
          fill: c-surface,
          inset: (x: 15pt, y: 12pt),
          radius: r-card,
          stroke: (left: 4pt + c-accent-fill, rest: s-width + c-line),
        )[
          #set text(fill: c-ink)
          #grid(
            columns: (auto, 1fr, auto, auto),
            column-gutter: 10pt,
            align: horizon,
            box(fill: c-badge, inset: (x: 7pt, y: 2.5pt), radius: r-badge)[#text(font: f-mono, size: 8.5pt, weight: 700, fill: c-badge-ink)[D#(idx + 1)]],
            text(font: f-display, size: 13.5pt, weight: w-display, fill: c-ink)[#d.at(0)],
            if d.at(2) != "" {{ text(font: f-mono, size: 8.5pt, weight: 700, fill: c-ink-muted)[#d.at(2)] }} else {{ [] }},
            ts-pill(d.at(3), dark: false),
          )
          #if d.at(1) != "" {{
            v(5pt)
            text(size: 11pt, fill: c-ink-muted)[#d.at(1)]
          }}
        ]),
      ),
    )
  }} else {{ () }}),
  ..(if actions.len() > 0 {{
    (
      zone-label("02", "Action Items · Owner & Deadline"),
      block(
        width: 100%,
        breakable: false,
        fill: c-surface,
        inset: 14pt,
        radius: r-card,
        stroke: s-width + c-line,
      )[
        #set text(fill: c-ink)
        #table(
          columns: (1fr, auto, auto, auto),
          inset: (x: 8pt, y: 7pt),
          stroke: (x: none, y: 0.6pt + c-line),
          align: (left, left, left, right),
          table.header(
            text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[ACTION],
            text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[OWNER],
            text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[DEADLINE],
            text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[SOURCE],
          ),
          ..actions.map(a => (
            text(size: 11pt, weight: 600, fill: c-ink)[#a.at(0)],
            text(font: f-mono, size: 9.5pt, fill: c-ink-muted)[#a.at(1)],
            text(font: f-mono, size: 9.5pt, weight: 700, fill: c-accent)[#a.at(2)],
            ts-pill(a.at(3), dark: false),
          )).flatten(),
        )
      ],
    )
  }} else {{ () }}),
  ..(if open-qs.len() > 0 {{
    (
      block(
        width: 100%,
        breakable: false,
        fill: c-surface-alt,
        inset: 15pt,
        radius: r-card,
        stroke: (left: 3.5pt + c-cool, rest: s-width + c-line),
      )[
        #set text(fill: c-ink-alt)
        #text(font: f-mono, size: 9pt, weight: 700, tracking: 1.1pt, fill: c-accent)[OPEN QUESTIONS]
        #v(8pt)
        #stack(
          dir: ttb,
          spacing: 6pt,
          ..open-qs.map(q => grid(
            columns: (14pt, 1fr),
            column-gutter: 6pt,
            text(font: f-mono, size: 10.5pt, weight: 700, fill: c-accent)[?],
            text(size: 11.5pt, fill: c-ink-alt)[#q],
          )),
        )
      ],
    )
  }} else {{ () }}),
)

// --- MODULE 7: EVENT-FLAG TIMELINE (CHRONOLOGY spine: events + turning points) ---
#let event-timeline(events) = if events.len() > 0 {{
  stack(
    dir: ttb,
    spacing: 9pt,
    ..events.map(ev => {{
      let tp = ev.at(4)
      block(
        width: 100%,
        breakable: false,
        fill: if tp {{ c-dark }} else {{ c-surface }},
        inset: (x: 15pt, y: 11pt),
        radius: r-card,
        stroke: (left: 4.5pt + (if tp {{ c-metric-dark }} else {{ c-accent-fill }}), rest: s-width + (if tp {{ c-metric-dark.transparentize(55%) }} else {{ c-line }})),
      )[
        #let fg = if tp {{ c-ink-dark }} else {{ c-ink }}
        #let sub = if tp {{ c-ink-dark.transparentize(22%) }} else {{ c-ink-muted }}
        #grid(
          columns: (92pt, 1fr, auto),
          column-gutter: 12pt,
          align: horizon,
          box(
            fill: if tp {{ c-brand-band }} else {{ c-surface-alt }},
            inset: (x: 8pt, y: 4pt),
            radius: r-badge,
          )[#text(font: f-mono, size: 9pt, weight: 700, fill: if tp {{ c-brand-band-ink }} else {{ c-accent }})[#upper(ev.at(0))]],
          stack(
            dir: ttb,
            spacing: 4pt,
            text(font: f-display, size: 13.5pt, weight: w-display, fill: fg)[#if tp [★ ]#ev.at(1)],
            ..(if ev.at(2) != "" {{ (text(size: 11pt, fill: sub)[#ev.at(2)],) }} else {{ () }}),
          ),
          ts-pill(ev.at(3), dark: tp),
        )
      ]
    }}),
  )
}} else {{ [] }}

// --- MODULE 8: FEATURE TRIO + CTA (SHOWCASE spine) ---
#let feature-trio(features, cta: "") = stack(
  dir: ttb,
  spacing: 12pt,
  ..(if features.len() > 0 {{
    (grid(
      columns: (1fr,) * calc.min(3, calc.max(1, features.len())),
      column-gutter: 12pt,
      row-gutter: 12pt,
      ..features.map(ft => block(
        width: 100%,
        breakable: false,
        fill: c-surface,
        inset: 15pt,
        radius: r-card,
        stroke: (top: 3pt + c-accent-fill, rest: s-width + c-line),
      )[
        #set text(fill: c-ink)
        #grid(
          columns: (1fr, auto),
          align: horizon,
          if ft.at(3) != "" {{ text(font: f-mono, size: 9pt, weight: 700, fill: c-accent)[#upper(ft.at(3))] }} else {{ text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[FEATURE] }},
          ts-pill(ft.at(4), dark: false),
        )
        #v(8pt)
        #text(font: f-display, size: 15pt, weight: w-display, fill: c-ink)[#ft.at(1)]
        #if ft.at(2) != "" {{
          v(6pt)
          text(size: 11.5pt, fill: c-ink-muted)[#ft.at(2)]
        }}
      ]),
    ),)
  }} else {{ () }}),
  ..(if cta != "" {{
    (block(
      width: 100%,
      breakable: false,
      fill: if is-brand-band {{ c-brand-band }} else {{ c-badge }},
      inset: (x: 20pt, y: 14pt),
      radius: r-card,
    )[
      #let ink = if is-brand-band {{ c-brand-band-ink }} else {{ c-badge-ink }}
      #grid(
        columns: (auto, 1fr),
        column-gutter: 12pt,
        align: horizon,
        text(font: f-mono, size: 9pt, weight: 700, tracking: 1.2pt, fill: ink)[NEXT STEP],
        text(font: f-display, size: 16pt, weight: w-display, fill: ink)[#cta],
      )
    ],)
  }} else {{ () }}),
)

// --- MODULE 9: POINT / COUNTERPOINT CARD (COMPARISON / CONVERSATION) ---
#let point-counterpoint-card(pairs) = if pairs.len() > 0 {{
  stack(
    dir: ttb,
    spacing: 10pt,
    ..pairs.map(pr => block(
      width: 100%,
      breakable: false,
      fill: c-surface,
      inset: 14pt,
      radius: r-card,
      stroke: s-width + c-line,
    )[
      #set text(fill: c-ink)
      #grid(
        columns: (1fr, auto),
        align: horizon,
        text(font: f-mono, size: 9pt, weight: 700, tracking: 1.0pt, fill: c-accent)[#upper(pr.at(0))],
        ts-pill(pr.at(5), dark: false),
      )
      #v(9pt)
      #grid(
        columns: (1fr, 1fr),
        column-gutter: 12pt,
        block(width: 100%, fill: c-surface-alt, inset: 11pt, radius: r-badge, stroke: (left: 3pt + c-accent-fill))[
          #text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[#upper(pr.at(3))]
          #v(4pt)
          #text(size: 11.5pt, fill: c-ink-alt)[#pr.at(1)]
        ],
        block(width: 100%, fill: c-surface-alt, inset: 11pt, radius: r-badge, stroke: (left: 3pt + c-cool))[
          #text(font: f-mono, size: 8.5pt, weight: 700, fill: c-ink-muted)[#upper(pr.at(4))]
          #v(4pt)
          #text(size: 11.5pt, fill: c-ink-alt)[#pr.at(2)]
        ],
      )
    ]),
  )
}} else {{ [] }}

// --- MODULE 10: TABLE CARD (verified tabular data / comparison matrix) ---
#let table-card(title, headers, rows, caption: "") = if headers.len() > 0 and rows.len() > 0 {{
  block(
    width: 100%,
    breakable: false,
    fill: c-surface,
    inset: 16pt,
    radius: r-card,
    stroke: s-width + c-line,
  )[
    #set text(fill: c-ink)
    #if title != "" {{
      text(font: f-display, size: 16pt, weight: w-display, fill: c-ink)[#title]
      v(8pt)
    }}
    #table(
      columns: (1fr,) * headers.len(),
      inset: (x: 8pt, y: 7pt),
      stroke: (x: none, y: 0.6pt + c-line),
      table.header(..headers.map(h => text(font: f-mono, size: 8.5pt, weight: 700, fill: c-accent)[#upper(h)])),
      ..rows.flatten().map(cell => text(size: 11pt, fill: c-ink)[#cell]),
    )
    #if caption != "" {{
      v(7pt)
      text(size: 10pt, fill: c-ink-muted)[#caption]
    }}
  ]
}} else {{ [] }}

#let verdict-card(kick, verdict, range) = block(
  width: 100%,
  breakable: false,
  fill: c-dark,
  radius: r-card,
  inset: (x: 22pt, y: 16pt),
  stroke: (top: 4pt + (if is-brand-band {{ c-brand-band }} else {{ c-accent-fill }}), rest: s-width + c-metric-dark.transparentize(60%)),
)[
  #set text(fill: c-ink-dark)
  #grid(
    columns: (24pt, 1fr, auto),
    column-gutter: 14pt,
    align: horizon,
    ticon("check", col: c-metric-dark),
    stack(
      dir: ttb,
      spacing: 6pt,
      text(font: f-mono, size: 9pt, weight: 700, tracking: 1.3pt, fill: c-metric-dark)[#upper(kick)],
      text(font: f-display, size: 19pt, weight: w-display, fill: c-ink-dark)[#verdict],
    ),
    ts-pill(range, dark: true),
  )
]

// --- VISUAL PLATES (diagram PNGs + Vega-Lite charts + real evidence) ---
#let plate-tag(num, kind, ts, act: "") = grid(
  columns: (auto, auto, 1fr, auto),
  column-gutter: 8pt,
  align: horizon,
  box(fill: c-badge, inset: (x: 7pt, y: 3pt), radius: r-badge)[#text(font: f-mono, size: 9pt, weight: 700, fill: c-badge-ink)[#num]],
  if act != "" {{
    [#text(font: f-mono, size: 9pt, weight: 700, tracking: 1.0pt, fill: c-ink-bg)[#upper(act)] #text(font: f-mono, size: 8.5pt, tracking: 0.9pt, fill: c-ink-bg.transparentize(25%))[· #upper(kind)]]
  }} else {{
    text(font: f-mono, size: 9pt, weight: 700, tracking: 1.0pt, fill: c-ink-bg.transparentize(10%))[#upper(kind)]
  }},
  [],
  ts-pill(ts, dark: is-dark-theme),
)

#let ev-tag(ts) = box(fill: c-dark, inset: (x: 6pt, y: 2.5pt), radius: r-badge)[#text(font: f-mono, size: 8pt, weight: 700, tracking: 0.8pt, fill: c-metric-dark)[EVIDENCE #if ts != "" [· #ts]]]

#let diagram-plate(num, kind, ts, path, act: "", ev-path: none, ev-ts: "", ev-cap: "") = block(width: 100%, breakable: false)[
  #plate-tag(num, kind, ts, act: act)
  #v(7pt)
  #image(path, width: 100%)
  #if ev-path != none {{
    v(7pt)
    block(
      width: 100%,
      fill: c-surface,
      inset: 9pt,
      radius: r-card,
      stroke: s-width + c-line,
    )[
      #set text(fill: c-ink)
      #grid(
        columns: (340pt, 1fr),
        column-gutter: 20pt,
        align: horizon,
        block(width: 100%, height: 190pt, radius: r-badge, clip: true, stroke: s-width + c-line)[#image(ev-path, width: 100%, height: 100%, fit: "cover")],
        stack(dir: ttb, spacing: 11pt, ev-tag(ev-ts), text(font: f-display, size: 18pt, weight: w-display, fill: c-ink)[#ev-cap]),
      )
    ]
  }}
]

#let chart-plate(num, ts, headline, caption, path, act: "", beat: "") = block(width: 100%, breakable: false)[
  #plate-tag(num, "Data", ts, act: act)
  #v(7pt)
  #block(
    width: 100%,
    fill: c-surface,
    inset: (x: 18pt, top: 16pt, bottom: 14pt),
    radius: r-card,
    stroke: s-width + c-line,
  )[
    #set text(fill: c-ink)
    #grid(
      columns: (auto, 1fr),
      column-gutter: 7pt,
      align: horizon,
      rect(width: 7pt, height: 7pt, radius: 1.5pt, fill: c-accent-fill),
      text(font: f-mono, size: 9pt, weight: 700, tracking: 1.2pt, fill: c-accent)[#upper(if beat != "" {{ beat }} else {{ "Verified data" }})],
    )
    #v(8pt)
    #text(font: f-display, size: 18pt, weight: w-display, fill: c-ink)[#headline]
    #if caption != "" {{
      v(6pt)
      text(size: 12pt, fill: c-ink-muted)[#caption]
    }}
    #v(10pt)
    #line(length: 100%, stroke: 0.8pt + c-line)
    #v(8pt)
    #image(path, width: 100%)
  ]
]

#let evidence-plate(path, ts, caption) = block(width: 100%, breakable: false)[
  #plate-tag("EV", "Evidence", ts)
  #v(7pt)
  #block(
    width: 100%,
    fill: c-dark,
    inset: 10pt,
    radius: r-card,
    stroke: s-width + c-metric-dark.transparentize(60%),
  )[
    #set text(fill: c-ink-dark)
    #block(width: 100%, height: 200pt, radius: r-badge, clip: true)[#image(path, width: 100%, height: 100%, fit: "cover")]
    #v(10pt)
    #text(font: f-display, size: 14pt, weight: w-display, fill: c-ink-dark)[#caption]
  ]
]

#let takeaway-strip(items) = grid(
  columns: (1fr,) * calc.max(1, items.len()),
  column-gutter: 10pt,
  ..items.map(it => block(
    width: 100%,
    height: 64pt,
    fill: c-dark,
    inset: (x: 12pt, y: 10pt),
    radius: r-card,
    stroke: (left: 3.5pt + (if is-brand-band {{ c-brand-band }} else {{ c-metric-dark }}), rest: 0.6pt + c-metric-dark.transparentize(70%)),
  )[
    #grid(
      columns: (24pt, 1fr),
      column-gutter: 10pt,
      align: horizon,
      ticon(it.at(0), col: c-metric-dark),
      text(size: 12pt, weight: 500, fill: c-ink-dark)[#it.at(1)],
    )
  ]),
)
"""


# ==============================================================================
# 4. Structured Visual-Storyboard Prompt Builder
# ==============================================================================

def _format_ledger_for_infographic(ledger: dict[str, Any] | None) -> str:
    if not isinstance(ledger, dict):
        return "(no data ledger available — keep KPIs minimal and strictly grounded)"
    tier = str(ledger.get("tier") or "T0")
    facts = [f for f in (ledger.get("facts") or []) if isinstance(f, dict) and f.get("admissible", True)]
    if tier == "T0" or not facts:
        return "LEDGER TIER: T0 (0 verified quantitative facts). You MUST set `kpis: []` and `charts: []` — NEVER invent KPIs or fake metrics!"
    lines = [f"LEDGER TIER: {tier} ({len(facts)} verified facts). Use ONLY these verified facts for `kpis` (attach exact `fact_id` and `t_s`):"]
    for f in facts[:24]:
        fid = str(f.get("fact_id") or "")
        disp = str(f.get("display_text") or f.get("raw_text") or f.get("value") or "")
        ent = str(f.get("entity") or "")
        anc = f.get("anchors") or {}
        vis = anc.get("visual") or {}
        spk = anc.get("spoken") or {}
        t_s = vis.get("t_s") if isinstance(vis.get("t_s"), (int, float)) else spk.get("t_s")
        t_str = f"{float(t_s):.1f}s" if isinstance(t_s, (int, float)) else "unknown"
        conf = f.get("conflict") or {}
        conf_note = f" [CONFLICT: Audio={conf.get('spoken_text')} primary vs Slide={conf.get('visual_text')}]" if conf.get("flag") else ""
        lines.append(f"  - {fid}: {disp} ({ent or f.get('unit') or 'metric'}) @ t_s={t_str}{conf_note}")
    return "\n".join(lines)


def build_infographic_prompt(
    vid_name: str,
    dur_fmt: str,
    lang_label: str,
    detected_style_class: str,
    tokens: dict[str, Any],
    selected_chapters_block: str,
    frame_catalog_lines: list[str],
    skips_hint: str,
    condensed_tr: str,
    context_hint: str = "",
    content_shape: str = "ARGUMENT",
    ledger: dict[str, Any] | None = None,
) -> str:
    shape = _normalize_content_shape(content_shape)
    cfg = SPINE_CONFIGS[shape]
    shape_instructions = {
        "ARGUMENT": (
            "CONTENT SHAPE: ARGUMENT (thesis -> causal spine -> verdict). "
            "Populate `diagrams` (3-5 plates: causal_flow, scale_ladder, concept_map, visual_comparison) with crisp causal `bridge_to_next` transitions, "
            "shape-native `sections` (`01 · CLAIM`, `02 · EVIDENCE`, ...), and a punchy `verdict`."
        ),
        "PROCESS": (
            "CONTENT SHAPE: PROCESS (header -> 2-col step grid -> do/don't checklist). "
            "Populate `steps` (4-8 ordered steps with `step_num`, `title`, `detail`, `t_s`), `dos` (3-5), `donts` (3-5), "
            "and 1-2 supporting `diagrams` (`causal_flow` / `concept_map`). Leave unused shape arrays empty `[]`."
        ),
        "CONVERSATION": (
            "CONTENT SHAPE: CONVERSATION (masthead -> asymmetric quote wall + theme clusters, 0 forced KPIs!). "
            "Populate `quotes` (4-6 verbatim quotes with `speaker`, `theme`, `t_s`, first `featured: true`) and `comparison_pairs` (or `point_counterpoint` diagram) for key tensions. "
            "Set `kpis: []` unless verified facts exist in the ledger."
        ),
        "DECISIONS": (
            "CONTENT SHAPE: DECISIONS (decision log -> action items w/ owner/deadline/t_s -> open questions, 0 forced KPIs!). "
            "Populate `decisions` (2-6), `action_items` (3-8 with `task`, `owner`, `deadline`, `t_s`), and `open_questions` (2-5). "
            "Set `kpis: []` unless verified facts exist in the ledger."
        ),
        "CHRONOLOGY": (
            "CONTENT SHAPE: CHRONOLOGY (event-flag timeline -> turning points). "
            "Populate `timeline_events` (4-8 chronological milestones with `marker` like 'LAP 18' or '1905', `title`, `detail`, `t_s`, marking turning points with `turning_point: true`) "
            "plus 1-3 supporting `diagrams` (`visual_timeline`, `scale_ladder`, `causal_flow`)."
        ),
        "COMPARISON": (
            "CONTENT SHAPE: COMPARISON (point_counterpoint -> evidence + comparison table). "
            "Populate `comparison_pairs` (2-5 balanced dimensions with `label_a`, `label_b`, `point`, `counterpoint`, `t_s`), "
            "`table_card` (clean side-by-side matrix), and 1-2 `diagrams` (`point_counterpoint` or `visual_comparison`)."
        ),
        "SHOWCASE": (
            "CONTENT SHAPE: SHOWCASE (hero -> feature trio -> CTA). "
            "Populate `features` (3-6 feature cards with `title`, `benefit`, `metric`, `t_s`), `cta` (1 crisp call-to-action), "
            "and 1-2 supporting `diagrams` (`concept_map`, `causal_flow`)."
        ),
    }[shape]
    ledger_block = _format_ledger_for_infographic(ledger)

    return f"""Video: "{vid_name}" (duration: {dur_fmt}). Language: {lang_label} (ALL visible strings strictly in {lang_label}).
Visual style is FROZEN by StyleSpec v2 (archetype={tokens.get('archetype_id', 'swiss-modernist')}, polarity={tokens.get('polarity', 'light')}, section_signifier="{cfg['section_signifier']}"). Do NOT emit theme or hex overrides.

{shape_instructions}

<data_ledger>
{ledger_block}
</data_ledger>

<selected_chapters>
STRICT SCOPE — cover ONLY and ALL of these user-selected chapters, in order:
{selected_chapters_block}
</selected_chapters>

<video_context>
{context_hint or "(none)"}
</video_context>

<available_content_frames>
Valid evidence frame ids (see `content_frames_sheet.jpg`). NEVER invent ids outside this list; use "" for none:
{chr(10).join(frame_catalog_lines) if frame_catalog_lines else '(none — use "" for every evidence_frame_id)'}
</available_content_frames>

<skips>{skips_hint or "(exclude sponsor reads / ads)"}</skips>

<timestamped_transcript>
{condensed_tr or "(No speech transcript)"}
</timestamped_transcript>

HARD BUDGETS (concise, scannable, ZERO paragraphs):
- `title` <= 10 words. `subtitle` <= 12 words. `core_thesis` = 1 sentence <= 22 words.
- `kpis`: 0-4 badges ONLY from verified facts in `<data_ledger>` (on T0 or non-numeric podcasts/meetings, return `[]`!). Every KPI carries `t_s` (seconds) and `fact_id`.
- `sections`: 2-5 shape-native sections using `{cfg['section_signifier']}` style (NEVER generic `ACT 1 · THE QUESTION`!).
- `diagrams` (0-5): each item puts its compact JSON object inside `spec_json` (JSON string, ONLY the keys needed for its `kind`!):
  - `causal_flow`: `{{"diagram_id":"d1","kind":"causal_flow","title":"...","subtitle":"...","layout":"horizontal","stages":[{{"label":"...","caption":"...","icon":"atom"}}],"flow_labels":["..."]}}` (3-5 stages)
  - `scale_ladder`: `{{"diagram_id":"d2","kind":"scale_ladder","title":"...","subtitle":"...","orientation":"horizontal","unit":"...","log_scale":true,"polarity_dir":"higher_better","callout":"...","items":[{{"label":"...","value":100,"display":"100x","caption":"","highlight":true}}]}}` (3-6 items; use `"lower_better"` when smaller is better)
  - `concept_map`: `{{"diagram_id":"d3","kind":"concept_map","title":"...","subtitle":"...","hub":{{"label":"...","caption":"..."}},"nodes":[{{"label":"...","metric":"...","icon":"clock","link_label":"..."}}]}}` (3-6 nodes)
  - `visual_comparison`: `{{"diagram_id":"d4","kind":"visual_comparison","title":"...","subtitle":"...","metric_label":"...","delta_label":"...","log_scale":false,"polarity_dir":"higher_better","items":[{{"label":"...","value":10,"display":"10","caption":"...","highlight":true}}]}}` (2-3 items)
  - `visual_timeline`: `{{"diagram_id":"d5","kind":"visual_timeline","title":"...","subtitle":"...","events":[{{"date":"1915","label":"...","value":0,"highlight":true}}]}}` (4-6 milestones)
  - `point_counterpoint`: `{{"diagram_id":"d6","kind":"point_counterpoint","title":"...","subtitle":"...","pairs":[{{"topic":"...","point":"...","counterpoint":"...","speaker_a":"...","speaker_b":"..."}}]}}` (2-4 qualitative pairs)
  - Valid icon names: `atom, clock, wave, laser, orbit, mountain, satellite, gear, bolt, globe, target, layers, eye, chart, crystal, thermometer, link, ruler, person, team, chat, quote, money, trend_up, box, code, server, cloud, shield, lock, checklist, calendar, lightbulb, flag, rocket, heart, play, mic, book, flask, leaf, flag_checkered, stopwatch, trophy, warning_triangle, gauge, music_note, terminal`.
- `charts` (0-2): ONLY if `<data_ledger>` has >= 3 comparable verified numbers not already shown in a diagram; inline `data.values`, no `title`, no `width`/`height`, colors from `{tokens.get('accent_fill', tokens['accent'])}` / `{tokens['cool']}` / `{tokens['warm']}`.
- Populate every schema field for `{shape}` thoroughly with accurate `t_s` timestamps (float seconds); leave optional or unused arrays as `[]` (and `table_card` as `{{"title":"","headers":[],"rows":[],"caption":""}}` if included in the schema and unused).
- `takeaways`: 0-3 micro-takeaways (<= 10 words each; icon one of `check, bolt, eye, target, star, warn, clock`). NEVER write paragraphs."""


# ==============================================================================
# 5. Typst Poster Compiler + 2x Retina Chrome PNG Renderer + Zoomable HTML
# ==============================================================================

def _pick_model(claude_model: str) -> str | None:
    """Return `claude_model` for Claude/Anthropic/Codex, or `None` when Gemini is the active provider."""
    try:
        st = claude_sdk_status()
        provs = st.get("providers") or []
        if provs and provs[0] == "gemini_api":
            return None
    except Exception:
        pass
    return claude_model


def _compile_poster_typst(
    poster_body: str,
    preamble_typ: str,
    info_dir: Path,
) -> dict[str, Any]:
    """Compile `infographic.typ` to both `infographic.svg` and `infographic.pdf`."""
    sanitized_body, warnings = sanitize_typst_slide_source(poster_body)
    full_typ = f"{preamble_typ}\n// --- MEGA-INFOGRAPHIC POSTER BODY ---\n{sanitized_body}\n"
    typ_path = info_dir / "infographic.typ"
    cand_path = info_dir / "_cand_infographic.typ"
    cand_path.write_text(full_typ, encoding="utf-8")

    def _run_compile(path_to_compile: Path) -> tuple[bytes, bytes]:
        svg_out = typst.compile(
            str(path_to_compile),
            root=str(info_dir),
            format="svg",
            font_paths=[str(FONTS_DIR)],
            ignore_system_fonts=True,
        )
        svg_bytes = svg_out[0] if isinstance(svg_out, list) else svg_out
        pdf_bytes = typst.compile(
            str(path_to_compile),
            root=str(info_dir),
            format="pdf",
            font_paths=[str(FONTS_DIR)],
            ignore_system_fonts=True,
        )
        return svg_bytes, pdf_bytes

    try:
        svg_bytes, pdf_bytes = _run_compile(cand_path)
    except Exception as exc:
        repaired_body = _auto_repair_delimiters_and_commas(sanitized_body)
        if repaired_body != sanitized_body:
            full_typ_2 = f"{preamble_typ}\n// --- MEGA-INFOGRAPHIC POSTER BODY ---\n{repaired_body}\n"
            cand_path.write_text(full_typ_2, encoding="utf-8")
            try:
                svg_bytes, pdf_bytes = _run_compile(cand_path)
                sanitized_body = repaired_body
            except Exception as exc2:
                cand_path.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "error": str(exc2),
                    "sanitized_body": sanitized_body,
                    "warnings": warnings,
                }
        else:
            cand_path.unlink(missing_ok=True)
            return {
                "ok": False,
                "error": str(exc),
                "sanitized_body": sanitized_body,
                "warnings": warnings,
            }

    cand_path.replace(typ_path)
    svg_path = info_dir / "infographic.svg"
    pdf_path = info_dir / "infographic.pdf"
    svg_path.write_bytes(svg_bytes)
    pdf_path.write_bytes(pdf_bytes)
    return {
        "ok": True,
        "typ_path": typ_path,
        "svg_path": svg_path,
        "pdf_path": pdf_path,
        "sanitized_body": sanitized_body,
        "warnings": warnings,
    }


def _extract_svg_dimensions(svg_markup: str) -> tuple[float, float]:
    """Parse viewBox dimensions `(w, h)` from compiled Typst SVG."""
    vb_m = re.search(r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([\d.]+)\s+([\d.]+)\s*"', svg_markup)
    if vb_m:
        return float(vb_m.group(1)), float(vb_m.group(2))
    wm = re.search(r'\bwidth="([\d.]+)', svg_markup)
    hm = re.search(r'\bheight="([\d.]+)', svg_markup)
    return (float(wm.group(1)) if wm else POSTER_WIDTH_PT, float(hm.group(1)) if hm else 1600.0)


def render_infographic_png_2x(svg_path: Path, png_path: Path, bg_hex: str = "#11131c") -> tuple[int, int]:
    """Render `infographic.svg` in headless Chrome at 2x Retina (`1680px` wide, full height!) to `infographic.png`."""
    raw_svg = svg_path.read_text(encoding="utf-8")
    vb_w, vb_h = _extract_svg_dimensions(raw_svg)
    css_w = int(round(POSTER_WIDTH_PT))  # 840px CSS -> 1680px at 2x Retina!
    css_h = max(200, int(math.ceil(vb_h * (css_w / max(1.0, vb_w)))))

    sized_svg = re.sub(
        r"<svg\b([^>]*)>",
        lambda m: (
            f'<svg width="{css_w}px" height="{css_h}px" '
            + re.sub(r'\b(?:width|height)="[^"]*"', "", m.group(1))
            + ">"
        ),
        raw_svg,
        count=1,
    )
    doc = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;width:{css_w}px;height:{css_h}px;background:{bg_hex};overflow:hidden;}}"
        f"svg{{display:block;width:{css_w}px;height:{css_h}px;}}"
        f"</style></head><body>{sized_svg}</body></html>"
    )

    def _shot(_ctx: Any, page: Any) -> None:
        page.set_content(doc, wait_until="load")
        page.wait_for_timeout(40)
        page.screenshot(path=str(png_path), full_page=True, type="png")

    get_browser_pool().run_with_context(
        _shot,
        viewport={"width": css_w, "height": min(css_h, 2400)},
        device_scale_factor=2.0,
    )

    with Image.open(png_path) as im:
        return im.size  # (width_px, height_px)


def build_zoomable_infographic_html(
    title: str,
    subtitle: str,
    slug: str,
    svg_path: Path,
    style_dna: dict[str, Any],
    info_dir: Path,
    out_html: Path,
    width_px: int,
    height_px: int,
    clickable_items: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a sleek zoomable & pannable `infographic.html` viewer with clickable video jumps, PNG & PDF downloads."""
    raw_svg = svg_path.read_text(encoding="utf-8")
    vb_w, vb_h = _extract_svg_dimensions(raw_svg)
    base_w = int(round(POSTER_WIDTH_PT))
    base_h = max(200, int(math.ceil(vb_h * (base_w / max(1.0, vb_w)))))

    responsive_svg = re.sub(
        r"<svg\b([^>]*)>",
        lambda m: (
            f'<svg class="poster-svg" width="{base_w}" height="{base_h}" '
            + re.sub(r'\b(?:width|height)="[^"]*"', "", m.group(1))
            + ">"
        ),
        raw_svg,
        count=1,
    )

    textures = style_dna.get("textures") or {}
    grain_rel = textures.get("grain_png", "assets/grain.png")
    light_rel = textures.get("light_png", "assets/light.png")
    overlays = ""
    if (info_dir / light_rel).is_file():
        overlays += f'<div class="tex-overlay tex-light" style="background-image:url(\'{html.escape(light_rel)}\');" aria-hidden="true"></div>'
    if (info_dir / grain_rel).is_file():
        overlays += f'<div class="tex-overlay tex-grain" style="background-image:url(\'{html.escape(grain_rel)}\');" aria-hidden="true"></div>'

    archetype_id = html.escape(str(style_dna.get("archetype_id") or style_dna.get("theme_family") or ""))
    spec_hash = html.escape(str(style_dna.get("spec_hash") or "")[:10])
    shape_badge = html.escape(str(style_dna.get("content_shape") or ""))
    meta_badges = " &middot; ".join(b for b in (shape_badge, archetype_id, f"sha:{spec_hash}" if spec_hash else "") if b)

    jump_pills_html = ""
    if clickable_items:
        pills = []
        for it in clickable_items[:16]:
            if not isinstance(it, dict):
                continue
            t_val = it.get("t_s")
            if isinstance(t_val, bool) or not isinstance(t_val, (int, float)) or not math.isfinite(float(t_val)):
                continue
            lbl = html.escape(str(it.get("value") or it.get("label") or "")[:40])
            ts = html.escape(str(it.get("ts") or _fmt_mmss(float(t_val))))
            pills.append(
                f'<button type="button" class="jump-pill" data-t="{float(t_val):.1f}">'
                f'<span class="jp-ts">&#9654; {ts}</span> {lbl}</button>'
            )
        if pills:
            jump_pills_html = '<div class="jump-rail" id="jumpRail">' + "".join(pills) + "</div>"

    title_esc = html.escape(str(title or "Infographic"))
    sub_esc = html.escape(str(subtitle or ""))
    dl_bust = int(time.time() * 1000)
    doc = f"""<!DOCTYPE html>
<html lang="en" data-slug="{html.escape(slug)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc} — Infographic</title>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  min-height: 100%;
  background: #0c0e15;
  color: #f4f5fa;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif;
}}
.toolbar {{
  position: sticky;
  top: 0;
  z-index: 60;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 18px;
  background: rgba(12, 14, 21, 0.88);
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(12px);
}}
.tb-meta {{
  display: flex;
  flex-direction: column;
  min-width: 0;
}}
.tb-title {{
  font-size: 14px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.tb-sub {{
  font-size: 11px;
  color: rgba(244, 245, 250, 0.62);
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
  border: 1px solid rgba(255, 255, 255, 0.14);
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
  border-color: rgba(255, 255, 255, 0.22);
}}
.tb-controls .primary-btn:hover {{
  background: #6a49f0;
}}
.jump-rail {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 8px 18px;
  background: rgba(18, 21, 32, 0.92);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}}
.jump-pill {{
  background: rgba(255, 255, 255, 0.07);
  color: #f4f5fa;
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 11px;
  cursor: pointer;
}}
.jump-pill:hover {{ background: rgba(124, 92, 255, 0.28); border-color: rgba(124, 92, 255, 0.65); }}
.jp-ts {{ font-family: ui-monospace, SFMono-Regular, monospace; font-weight: 600; opacity: 0.9; margin-right: 4px; }}
.zoom-readout {{
  min-width: 48px;
  text-align: center;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: rgba(244, 245, 250, 0.85);
}}
.viewport {{
  width: 100%;
  min-height: calc(100vh - 56px);
  overflow: auto;
  display: flex;
  justify-content: center;
  align-items: flex-start;
  padding: 28px 20px 64px;
  cursor: grab;
}}
.viewport.dragging {{ cursor: grabbing; user-select: none; }}
.poster-shell {{
  position: relative;
  width: {base_w}px;
  height: {base_h}px;
  flex-shrink: 0;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.62), 0 0 0 1px rgba(255, 255, 255, 0.08);
}}
.poster-inner {{
  position: relative;
  width: {base_w}px;
  height: {base_h}px;
  transform-origin: top left;
}}
svg.poster-svg {{
  display: block;
  width: {base_w}px;
  height: {base_h}px;
}}
.tex-overlay {{
  position: absolute;
  inset: 0;
  background-size: 420px auto;
  background-repeat: repeat;
  pointer-events: none;
  z-index: 4;
}}
.tex-light {{ opacity: 0.08; mix-blend-mode: soft-light; }}
.tex-grain {{ opacity: 0.10; mix-blend-mode: overlay; }}
@media print {{
  .toolbar, .jump-rail {{ display: none !important; }}
  .viewport {{ padding: 0; }}
  .poster-shell {{ box-shadow: none; border-radius: 0; }}
}}
</style>
</head>
<body>
<header class="toolbar">
  <div class="tb-meta">
    <div class="tb-title">{title_esc}</div>
    <div class="tb-sub">{sub_esc} &middot; {width_px}&times;{height_px}px Retina{(' &middot; ' + meta_badges) if meta_badges else ''}</div>
  </div>
  <div class="tb-controls">
    <button type="button" id="zoomOutBtn" title="Zoom Out (-)">&minus;</button>
    <span class="zoom-readout" id="zoomReadout">100%</span>
    <button type="button" id="zoomInBtn" title="Zoom In (+)">+</button>
    <button type="button" id="fitBtn" title="Fit Width (0)">Fit</button>
    <button type="button" id="actualBtn" title="100% (1)">1:1</button>
    <a href="infographic.png?v={dl_bust}" download="{html.escape(slug)}_infographic.png">PNG</a>
    <a href="infographic.pdf?v={dl_bust}" download="{html.escape(slug)}_infographic.pdf" class="primary-btn">PDF</a>
  </div>
</header>
{jump_pills_html}
<main class="viewport" id="viewport">
  <div class="poster-shell" id="posterShell">
    <div class="poster-inner" id="posterInner">
      {responsive_svg}
      {overlays}
    </div>
  </div>
</main>
<script>
(function() {{
  const BASE_W = {base_w}, BASE_H = {base_h};
  const viewport = document.getElementById('viewport');
  const shell = document.getElementById('posterShell');
  const inner = document.getElementById('posterInner');
  const readout = document.getElementById('zoomReadout');
  let zoom = 1.0;

  document.querySelectorAll('.jump-pill').forEach(btn => {{
    btn.addEventListener('click', () => {{
      const t = parseFloat(btn.getAttribute('data-t'));
      if (Number.isFinite(t)) {{
        try {{ window.parent?.postMessage({{ type: 'seekVideo', t_s: t }}, '*'); }} catch (e) {{}}
      }}
    }});
  }});

  function applyZoom(z) {{
    zoom = Math.max(0.35, Math.min(3.5, z));
    inner.style.transform = 'scale(' + zoom + ')';
    shell.style.width = Math.round(BASE_W * zoom) + 'px';
    shell.style.height = Math.round(BASE_H * zoom) + 'px';
    if (readout) readout.textContent = Math.round(zoom * 100) + '%';
  }}
  function fitWidth() {{
    const avail = Math.max(320, (window.innerWidth || 1200) - 56);
    applyZoom(Math.min(1.25, avail / BASE_W));
  }}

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

  let drag = false, sx = 0, sy = 0, sl = 0, st = 0;
  viewport?.addEventListener('mousedown', e => {{
    if (e.button !== 0) return;
    drag = true;
    viewport.classList.add('dragging');
    sx = e.clientX; sy = e.clientY;
    sl = viewport.scrollLeft; st = viewport.scrollTop;
  }});
  window.addEventListener('mousemove', e => {{
    if (!drag || !viewport) return;
    viewport.scrollLeft = sl - (e.clientX - sx);
    viewport.scrollTop = st - (e.clientY - sy);
  }});
  window.addEventListener('mouseup', () => {{
    drag = false;
    viewport?.classList.remove('dragging');
  }});

  fitWidth();
}})();
</script>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


# ==============================================================================
# 6. Visual-First Poster Assembly Helpers (deterministic, budget-enforced)
# ==============================================================================

_DANGLING_WORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "by", "for", "with", "into", "from", "and", "or", "but", "as",
}


def _clip_words(s: Any, n: int) -> str:
    """Hard-clip a string to `n` words without leaving dangling articles/prepositions."""
    words = " ".join(str(s or "").split()).split(" ")
    words = [w for w in words if w]
    if len(words) <= n:
        return " ".join(words)
    clipped = words[:n]
    while len(clipped) > 2 and clipped[-1].rstrip(",;:—–-.").lower() in _DANGLING_WORDS:
        clipped.pop()
    return " ".join(clipped).rstrip(",;:—–-")


def _ts(s: Any) -> str:
    """Typst string literal (rendered verbatim — no markup injection possible)."""
    raw = " ".join(str(s or "").split())
    return '"' + raw.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _norm_mmss(s: Any) -> str:
    raw = str(s or "").strip()
    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", raw)
    return m.group(0) if m else ""


def _normalize_pkg_data(pkg: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Accept both the Cadru ingest package (`video`/`capitole`/`transcript`) and a deck `bundle.json`
    (`chapters`/`raw_transcript`/`source_video`). Returns (pkg, context_hint)."""
    pkg = dict(pkg or {})
    ctx_parts: list[str] = []
    for key, label in (("title", "Working title"), ("narrative_thesis", "Narrative thesis"), ("summary", "Summary")):
        if pkg.get(key):
            ctx_parts.append(f"{label}: {str(pkg[key])[:1600]}")

    if not pkg.get("capitole") and pkg.get("chapters"):
        capitole = []
        for ch in pkg.get("chapters") or []:
            idei = []
            for sec in ch.get("sections") or []:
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
                "titlu": str(ch.get("title") or ""),
                "start_s": _safe_float(ch.get("start_s"), 0.0),
                "end_s": _safe_float(ch.get("end_s"), 0.0),
                "idei": idei,
            })
        pkg["capitole"] = capitole
    if not pkg.get("video"):
        pkg["video"] = {
            "nume": str(pkg.get("source_video") or pkg.get("title") or "video.mp4"),
            "durata_s": _safe_float(pkg.get("duration_s"), 600.0),
        }
    if not pkg.get("transcript") and pkg.get("raw_transcript"):
        pkg["transcript"] = pkg["raw_transcript"]
    if not pkg.get("sarite") and pkg.get("skips"):
        pkg["sarite"] = [
            {"start_s": s.get("start_s", 0), "end_s": s.get("end_s", 0), "eticheta": s.get("label", "skip")}
            for s in pkg.get("skips") or []
        ]
    return pkg, "\n".join(ctx_parts)


def _vega_apply_defaults(vl: dict[str, Any], tokens: dict[str, str], width: int, height: int) -> dict[str, Any]:
    vl = copy.deepcopy(vl)
    vl.setdefault("$schema", "https://vega.github.io/schema/vega-lite/v6.json")
    vl.pop("title", None)
    if not any(k in vl for k in ("hconcat", "vconcat", "concat", "facet", "repeat")):
        vl["width"] = width
        vl["height"] = height
    vl["background"] = tokens["surface"]
    vl.setdefault("padding", {"left": 8, "right": 14, "top": 8, "bottom": 8})

    def _bump_spec_fonts(node: dict[str, Any]) -> None:
        enc = node.get("encoding") if isinstance(node.get("encoding"), dict) else {}
        mark = node.get("mark")
        mtype = mark.get("type") if isinstance(mark, dict) else mark
        has_log = any(
            isinstance(ch, dict) and isinstance(ch.get("scale"), dict) and ch["scale"].get("type") in ("log", "symlog")
            for ch in enc.values()
        )
        for ch in enc.values():
            if not isinstance(ch, dict):
                continue
            axis = ch.get("axis")
            if isinstance(ch.get("scale"), dict) and ch["scale"].get("type") == "log":
                if axis is None or isinstance(axis, dict):
                    axis = dict(axis or {})
                    axis.setdefault("format", "~e")
                    axis.setdefault("tickCount", 6)
                    ch["axis"] = axis
            if isinstance(ch.get("axis"), dict):
                ax_ch = ch["axis"]
                if isinstance(ax_ch.get("labelFontSize"), (int, float)) and ax_ch["labelFontSize"] < 12:
                    ax_ch["labelFontSize"] = 12
                if isinstance(ax_ch.get("titleFontSize"), (int, float)) and ax_ch["titleFontSize"] < 13:
                    ax_ch["titleFontSize"] = 13
        if mtype == "bar" and has_log:
            base = dict(mark) if isinstance(mark, dict) else {}
            base.update({"type": "point", "filled": True, "size": 260})
            base.setdefault("color", tokens["accent"])
            node["mark"] = base
        elif mtype == "text" and isinstance(mark, dict):
            if not isinstance(mark.get("fontSize"), (int, float)) or mark["fontSize"] < 12:
                mark["fontSize"] = 12
            mark.setdefault("fontWeight", "bold")
        for sub in node.get("layer") or []:
            if isinstance(sub, dict):
                _bump_spec_fonts(sub)

    _bump_spec_fonts(vl)
    ink = tokens["ink_surface"]
    body_font = str(tokens.get("font_body") or "Inter")
    cfg = vl.setdefault("config", {})
    cfg["font"] = body_font
    cfg.setdefault("view", {"stroke": None})
    ax = cfg.setdefault("axis", {})
    for k, v in {
        "labelFont": body_font, "titleFont": body_font,
        "labelColor": ink, "titleColor": ink, "labelFontSize": 12, "titleFontSize": 13,
        "labelFontWeight": 500, "titleFontWeight": "bold",
        "gridColor": str(tokens.get("chart_grid") or ink), "gridOpacity": 0.22, "domainColor": ink,
        "domainOpacity": 0.55, "tickColor": ink, "tickOpacity": 0.55,
        "titlePadding": 12, "labelPadding": 7, "labelLimit": 220,
    }.items():
        if k in ("labelFontSize", "titleFontSize"):
            cur = ax.get(k)
            ax[k] = max(v, cur) if isinstance(cur, (int, float)) else v
        elif k in ("labelColor", "titleColor", "domainColor", "tickColor"):
            ax[k] = v
        else:
            ax.setdefault(k, v)
    lg = cfg.setdefault("legend", {})
    lg["labelColor"] = ink
    lg["titleColor"] = ink
    lg["labelFont"] = body_font
    lg["titleFont"] = body_font
    lg["labelFontSize"] = max(12, lg.get("labelFontSize", 0)) if isinstance(lg.get("labelFontSize"), (int, float)) else 12
    lg["titleFontSize"] = max(13, lg.get("titleFontSize", 0)) if isinstance(lg.get("titleFontSize"), (int, float)) else 13
    txt = cfg.setdefault("text", {})
    txt.setdefault("color", ink)
    txt["font"] = str(tokens.get("font_mono") or body_font)
    txt["fontSize"] = max(12, txt.get("fontSize", 0)) if isinstance(txt.get("fontSize"), (int, float)) else 12
    cat_palette = list(tokens.get("chart_categorical") or []) or [tokens["accent"], tokens["cool"], tokens["warm"], "#6b8f71", "#8c6bb1"]
    cfg.setdefault("range", {"category": cat_palette})
    return vl


def _compile_chart_plate(
    raw_json: str,
    out_svg: Path,
    tokens: dict[str, str],
    width: int,
    height: int,
    headline: str,
) -> Path | None:
    """Compile a Vega-Lite chart (1 Sonnet repair on failure). Returns the SVG path or None (plate dropped)."""
    from studio.figure_compiler import compile_vega_lite

    cur = str(raw_json or "").strip()
    for attempt in range(2):
        err = ""
        try:
            vl = json.loads(cur)
            if not isinstance(vl, dict):
                raise ValueError("vega_lite_json is not a JSON object")
            compile_vega_lite(_vega_apply_defaults(vl, tokens, width, height), out_svg, strict=True)
            return out_svg
        except Exception as exc:  # noqa: BLE001
            err = str(exc)[:1200]
        if attempt == 0:
            try:
                rep = query_claude_sdk_json(
                    prompt=(
                        f"This Vega-Lite chart (\"{headline}\") failed compilation/verification:\n{err}\n\n"
                        f"Spec:\n{cur[:6000]}\n\nReturn a corrected complete Vega-Lite JSON string in "
                        "`vega_lite_json`: inline data.values, no title, short non-overlapping labels, "
                        "labelLimit-safe axis labels."
                    ),
                    schema=VEGA_REPAIR_SCHEMA,
                    system_prompt="You are a Vega-Lite 6 compiler engineer fixing chart specs surgically.",
                    effort="low",
                    model=_pick_model(REPAIR_MODEL),
                    timeout_s=60.0,
                )["result"]
                cur = str(rep.get("vega_lite_json") or "")
            except Exception:
                return None
    return None


def _fallback_diagram_specs(chapters: list[dict[str, Any]], dur_s: float) -> list[dict[str, Any]]:
    """Deterministic visual specs from chapter structure when the LLM's diagrams fail to compile."""
    chs = [c for c in chapters if str(c.get("titlu") or c.get("title") or "").strip()][:6]
    if not chs:
        chs = [{"titlu": "Full video", "start_s": 0, "end_s": dur_s}]
    base = {
        "diagram_id": "", "kind": "", "title": "", "subtitle": "", "layout": "horizontal",
        "orientation": "horizontal", "unit": "", "log_scale": False, "callout": "", "metric_label": "",
        "delta_label": "", "hub": {"label": "", "caption": ""}, "stages": [], "flow_labels": [],
        "items": [], "nodes": [], "events": [],
    }
    specs: list[dict[str, Any]] = []
    if len(chs) >= 2:
        tl = dict(base, diagram_id="fb_timeline", kind="visual_timeline", title="The story arc",
                  subtitle="Chapters in the order the video tells them")
        tl["events"] = [
            {"date": _fmt_mmss(_safe_float(c.get("start_s"), 0.0)), "label": _clip_words(c.get("titlu") or c.get("title"), 7),
             "value": 0, "highlight": i == 0}
            for i, c in enumerate(chs[:6])
        ]
        specs.append(tl)
    stages = chs[:5]
    if len(stages) >= 2:
        cf = dict(base, diagram_id="fb_flow", kind="causal_flow", title="How the argument builds",
                  subtitle="Each chapter sets up the next", layout="serpentine" if len(stages) > 4 else "horizontal")
        cf["stages"] = [
            {"label": _clip_words(c.get("titlu") or c.get("title"), 5),
             "caption": _clip_words(((c.get("idei") or [{}])[0] or {}).get("titlu") or "", 10), "icon": "gear"}
            for c in stages
        ]
        specs.append(cf)
    return specs


def _clean_bridge(s: Any) -> str:
    txt = _clip_words(s, WB_BRIDGE)
    return re.sub(r"[\s↓→➜➔]+$", "", txt).rstrip(" .;,:-—–")


def _norm_time_range(s: Any) -> str:
    raw = str(s or "").strip()
    matches = re.findall(r"\d{1,2}:\d{2}(?::\d{2})?", raw)
    if len(matches) >= 2:
        return f"{matches[0]}–{matches[1]}"
    if len(matches) == 1:
        return matches[0]
    return ""


def _section_number(tag: str) -> int:
    m = re.search(r"\b(?:act|part|step|claim|theme|decision|option|feature|milestone|lap)\s*0*([1-8]|i{1,3}|iv)\b", str(tag or ""), re.I)
    if not m:
        m2 = re.match(r"^\s*0*([1-8])\b", str(tag or ""))
        if not m2:
            return 0
        return int(m2.group(1))
    tok = m.group(1).upper()
    return {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "I": 1, "II": 2, "III": 3, "IV": 4}.get(tok, 0)


def _section_label_from_tag(tag: str, fallback: str) -> str:
    s = re.sub(
        r"^(?:(?:act|part|step|claim|theme|decision|option|feature|milestone)\s*0*(?:[1-8]|i{1,3}|iv)|0*[1-8])\s*[·:\-–—|]?\s*",
        "",
        str(tag or ""),
        flags=re.I,
    ).strip()
    return _clip_words(s.title() if s.isupper() else s, WB_ACT_LABEL) or fallback


def _fmt_ts_opt(t_s: Any) -> str:
    if not isinstance(t_s, bool) and isinstance(t_s, (int, float)) and math.isfinite(float(t_s)) and float(t_s) >= 0.0:
        return _fmt_mmss(float(t_s))
    return _norm_mmss(t_s)


def _parse_t_s_opt(val: Any) -> float | None:
    if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) >= 0.0:
        return round(float(val), 1)
    s = str(val or "").strip()
    m = re.search(r"(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d+))?", s)
    if m:
        h = int(m.group(1) or 0)
        mn = int(m.group(2))
        sc = int(m.group(3))
        frac = float("0." + m.group(4)) if m.group(4) else 0.0
        return round(h * 3600 + mn * 60 + sc + frac, 1)
    m_num = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s?", s, flags=re.IGNORECASE)
    if m_num:
        x = float(m_num.group(1))
        if math.isfinite(x) and x >= 0.0:
            return round(x, 1)
    return None


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _sanitize_plan(
    plan: dict[str, Any],
    valid_frame_ids: set[str],
    dur_s: float = 0.0,
    content_shape: str = "ARGUMENT",
    ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Enforce word budgets, 7-spine module integrity, ledger-gated KPIs, and frame-id validity."""
    p = copy.deepcopy(plan if isinstance(plan, dict) else {})
    # Never allow legacy theme_family / accent_hex overrides inside the plan
    p.pop("theme_family", None)
    p.pop("accent_hex", None)

    shape = _normalize_content_shape(content_shape or p.get("content_shape") or "ARGUMENT")
    cfg = SPINE_CONFIGS[shape]
    p["content_shape"] = shape

    p["title"] = _clip_words(p.get("title"), WB_TITLE)
    p["subtitle"] = _clip_words(p.get("subtitle"), WB_SUBTITLE)
    p["core_thesis"] = _clip_words(p.get("core_thesis"), WB_THESIS)
    p["opening_bridge"] = _clean_bridge(p.get("opening_bridge"))
    p["verdict"] = _clip_words(p.get("verdict"), WB_VERDICT)
    p["cta"] = _clip_words(p.get("cta"), 16)

    # Ledger-gated KPIs (0-4; NEVER forced on T0 podcasts/meetings!)
    ledger_tier = str((ledger or {}).get("tier") or "") if isinstance(ledger, dict) else ""
    facts_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(ledger, dict):
        for f in _as_list(ledger.get("facts")):
            if isinstance(f, dict) and f.get("admissible", True) and f.get("fact_id"):
                facts_by_id[str(f["fact_id"])] = f

    kpis_clean: list[dict[str, Any]] = []
    if ledger_tier != "T0":
        for k in _as_list(p.get("kpis"))[:4]:
            if not isinstance(k, dict) or not str(k.get("value") or "").strip():
                continue
            fid = str(k.get("fact_id") or "").strip()
            t_s = _parse_t_s_opt(k.get("t_s"))
            if fid and fid in facts_by_id:
                fact = facts_by_id[fid]
                anc = fact.get("anchors") if isinstance(fact.get("anchors"), dict) else {}
                vis = anc.get("visual") if isinstance(anc.get("visual"), dict) else {}
                spk = anc.get("spoken") if isinstance(anc.get("spoken"), dict) else {}
                if t_s is None:
                    t_s = _parse_t_s_opt(vis.get("t_s") if vis.get("t_s") is not None else spk.get("t_s"))
            elif facts_by_id and not fid:
                # Try soft value token match against ledger to attach provenance
                val_str = str(k.get("value") or "").strip().lower()
                for f_id, fact in facts_by_id.items():
                    disp = str(fact.get("display_text") or fact.get("raw_text") or "").strip().lower()
                    if disp and (disp in val_str or val_str in disp):
                        fid = f_id
                        anc = fact.get("anchors") if isinstance(fact.get("anchors"), dict) else {}
                        vis = anc.get("visual") if isinstance(anc.get("visual"), dict) else {}
                        spk = anc.get("spoken") if isinstance(anc.get("spoken"), dict) else {}
                        if t_s is None:
                            t_s = _parse_t_s_opt(vis.get("t_s") if vis.get("t_s") is not None else spk.get("t_s"))
                        break
            kpis_clean.append({
                "value": _clip_words(k.get("value"), WB_KPI_VALUE),
                "label": _clip_words(k.get("label"), WB_KPI_LABEL),
                "t_s": t_s,
                "fact_id": fid,
            })
    p["kpis"] = kpis_clean

    tks = []
    for t in _as_list(p.get("takeaways"))[:3]:
        if not isinstance(t, dict):
            continue
        icon = str(t.get("icon") or "check")
        tks.append({"icon": icon if icon in TAKEAWAY_ICONS else "check", "text": _clip_words(t.get("text"), WB_TAKEAWAY)})
    p["takeaways"] = [t for t in tks if t["text"]]

    # Shape-native sections sanitization (also accepts legacy `acts`)
    raw_secs = [a for a in (_as_list(p.get("sections")) or _as_list(p.get("acts"))) if isinstance(a, dict)]
    secs_clean: list[dict[str, Any]] = []
    pref = cfg["section_prefix"]
    for idx, a in enumerate(raw_secs[:5], 1):
        snum = _safe_int(a.get("num"), 0) or _safe_int(a.get("act_num"), 0) or _section_number(a.get("section_tag") or a.get("act_tag") or "") or idx
        tag = _clip_words(a.get("section_tag") or a.get("act_tag"), WB_ACT_TAG)
        lbl = _clip_words(a.get("label"), WB_ACT_LABEL) or _section_label_from_tag(tag, f"{pref.title()} {snum}")
        if not tag:
            tag = f"{pref} {snum:02d}"
        secs_clean.append({
            "num": snum,
            "section_tag": tag,
            "label": lbl,
            "time_range": _norm_time_range(a.get("time_range")),
        })
    p["sections"] = secs_clean

    # Shared module arrays sanitization
    p["steps"] = [
        {
            "step_num": _safe_int(s.get("step_num"), i) or i,
            "title": _clip_words(s.get("title"), 8),
            "detail": _clip_words(s.get("detail"), 18),
            "t_s": _parse_t_s_opt(s.get("t_s")),
        }
        for i, s in enumerate(_as_list(p.get("steps"))[:8], 1)
        if isinstance(s, dict) and str(s.get("title") or "").strip()
    ]
    p["dos"] = [_clip_words(x, 14) for x in _as_list(p.get("dos"))[:5] if str(x or "").strip()]
    p["donts"] = [_clip_words(x, 14) for x in _as_list(p.get("donts"))[:5] if str(x or "").strip()]
    p["quotes"] = [
        {
            "quote": _clip_words(q.get("quote"), 28),
            "speaker": _clip_words(q.get("speaker") or "Speaker", 5),
            "theme": _clip_words(q.get("theme") or "Theme", 5),
            "t_s": _parse_t_s_opt(q.get("t_s")),
            "featured": bool(q.get("featured")),
        }
        for q in _as_list(p.get("quotes"))[:6]
        if isinstance(q, dict) and str(q.get("quote") or "").strip()
    ]
    p["decisions"] = [
        {
            "decision": _clip_words(d.get("decision"), 16),
            "rationale": _clip_words(d.get("rationale"), 18),
            "owner": _clip_words(d.get("owner"), 4),
            "t_s": _parse_t_s_opt(d.get("t_s")),
        }
        for d in _as_list(p.get("decisions"))[:6]
        if isinstance(d, dict) and str(d.get("decision") or "").strip()
    ]
    p["action_items"] = [
        {
            "task": _clip_words(a.get("task"), 14),
            "owner": _clip_words(a.get("owner") or "Unassigned", 4),
            "deadline": _clip_words(a.get("deadline") or "TBD", 4),
            "t_s": _parse_t_s_opt(a.get("t_s")),
        }
        for a in _as_list(p.get("action_items"))[:8]
        if isinstance(a, dict) and str(a.get("task") or "").strip()
    ]
    p["open_questions"] = [_clip_words(q, 18) for q in _as_list(p.get("open_questions"))[:5] if str(q or "").strip()]
    p["timeline_events"] = [
        {
            "marker": _clip_words(ev.get("marker") or _fmt_ts_opt(ev.get("t_s")) or f"T{i}", 4),
            "title": _clip_words(ev.get("title"), 10),
            "detail": _clip_words(ev.get("detail"), 18),
            "t_s": _parse_t_s_opt(ev.get("t_s")),
            "turning_point": bool(ev.get("turning_point")),
        }
        for i, ev in enumerate(_as_list(p.get("timeline_events"))[:8], 1)
        if isinstance(ev, dict) and str(ev.get("title") or "").strip()
    ]
    p["comparison_pairs"] = [
        {
            "topic": _clip_words(cp.get("topic") or f"Axis {i}", 6),
            "point": _clip_words(cp.get("point"), 18),
            "counterpoint": _clip_words(cp.get("counterpoint"), 18),
            "label_a": _clip_words(cp.get("label_a") or "Option A", 4),
            "label_b": _clip_words(cp.get("label_b") or "Option B", 4),
            "t_s": _parse_t_s_opt(cp.get("t_s")),
        }
        for i, cp in enumerate(_as_list(p.get("comparison_pairs"))[:5], 1)
        if isinstance(cp, dict) and (str(cp.get("point") or "").strip() or str(cp.get("counterpoint") or "").strip())
    ]
    p["features"] = [
        {
            "icon": str(ft.get("icon") or "rocket"),
            "title": _clip_words(ft.get("title"), 6),
            "benefit": _clip_words(ft.get("benefit"), 16),
            "metric": _clip_words(ft.get("metric"), 5),
            "t_s": _parse_t_s_opt(ft.get("t_s")),
        }
        for ft in _as_list(p.get("features"))[:6]
        if isinstance(ft, dict) and str(ft.get("title") or "").strip()
    ]
    tc_raw = p.get("table_card") if isinstance(p.get("table_card"), dict) else {}
    tc_headers = [_clip_words(h, 5) for h in _as_list(tc_raw.get("headers"))[:5] if str(h or "").strip()]
    tc_rows = [
        [_clip_words(cell, 10) for cell in row[: len(tc_headers)]]
        for row in _as_list(tc_raw.get("rows"))[:8]
        if isinstance(row, list) and len(row) >= len(tc_headers) and tc_headers
    ]
    p["table_card"] = {
        "title": _clip_words(tc_raw.get("title"), 10),
        "headers": tc_headers,
        "rows": tc_rows,
        "caption": _clip_words(tc_raw.get("caption"), 16),
    }

    def _ev(entry: dict[str, Any]) -> None:
        fid = re.sub(r"[^a-zA-Z0-9_-]", "", str(entry.get("evidence_frame_id") or ""))
        entry["evidence_frame_id"] = fid if fid in valid_frame_ids else ""
        entry["evidence_caption"] = _clip_words(entry.get("evidence_caption"), WB_EVIDENCE_CAPTION)
        entry["timestamp"] = _norm_mmss(entry.get("timestamp"))
        sec_t = entry.get("section_tag") or entry.get("act_tag") or ""
        entry["section_tag"] = _clip_words(sec_t, WB_ACT_TAG)
        entry["act_tag"] = entry["section_tag"]
        entry["story_beat"] = _clip_words(entry.get("story_beat"), WB_STORY_BEAT)
        entry["bridge_to_next"] = _clean_bridge(entry.get("bridge_to_next"))

    diags = []
    for d in _as_list(p.get("diagrams"))[:5]:
        if not isinstance(d, dict):
            continue
        spec_obj = d.get("spec")
        if not isinstance(spec_obj, dict) and isinstance(d.get("spec_json"), str) and d["spec_json"].strip():
            raw_sj = d["spec_json"].strip()
            if raw_sj.startswith("```"):
                raw_sj = raw_sj.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            try:
                parsed = json.loads(raw_sj)
                if isinstance(parsed, dict):
                    spec_obj = parsed
            except Exception:
                s_i, e_i = raw_sj.find("{"), raw_sj.rfind("}")
                if s_i >= 0 and e_i > s_i:
                    try:
                        parsed = json.loads(raw_sj[s_i : e_i + 1])
                        if isinstance(parsed, dict):
                            spec_obj = parsed
                    except Exception:
                        spec_obj = None
        if not isinstance(spec_obj, dict):
            continue
        d["spec"] = spec_obj
        if str(d["spec"].get("kind") or "") not in DIAGRAM_KINDS:
            continue
        if d["spec"].get("kind") == "scale_ladder":
            vals = [_safe_float(it.get("value"), 0.0) for it in _as_list(d["spec"].get("items")) if isinstance(it, dict)]
            vals = [v for v in vals if v > 0]
            if vals and max(vals) / min(vals) > 100:
                d["spec"]["log_scale"] = True
        _ev(d)
        diags.append(d)
    p["diagrams"] = diags
    charts = []
    if ledger_tier != "T0":
        for c in _as_list(p.get("charts"))[:2]:
            if not isinstance(c, dict) or not str(c.get("vega_lite_json") or "").strip():
                continue
            _ev(c)
            c["headline"] = _clip_words(c.get("headline"), WB_CHART_HEADLINE)
            c["caption"] = _clip_words(c.get("caption"), WB_CHART_CAPTION)
            charts.append(c)
    p["charts"] = charts
    return p


def _plan_has_rich_native_modules(plan: dict[str, Any], content_shape: str) -> bool:
    shape = _normalize_content_shape(content_shape)
    if shape == "PROCESS":
        return bool(plan.get("steps") or plan.get("dos") or plan.get("donts"))
    if shape == "CONVERSATION":
        return bool(plan.get("quotes") or plan.get("comparison_pairs"))
    if shape == "DECISIONS":
        return bool(plan.get("decisions") or plan.get("action_items"))
    if shape == "CHRONOLOGY":
        return bool(plan.get("timeline_events"))
    if shape == "COMPARISON":
        return bool(plan.get("comparison_pairs") or (plan.get("table_card") or {}).get("rows"))
    if shape == "SHOWCASE":
        return bool(plan.get("features"))
    return False


def _materialize_plates(
    plan: dict[str, Any],
    info_dir: Path,
    tokens: dict[str, Any],
    saved_frames: dict[str, str],
    chapters: list[dict[str, Any]],
    dur_s: float,
    content_shape: str = "ARGUMENT",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Compile every diagram/chart in `plan` to 2.5x PNG and decide the plate layout."""
    from studio.visual_diagrams import compile_visual_diagram_to_png

    fig_dir = info_dir / "figures"
    shutil.rmtree(fig_dir, ignore_errors=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    entries: list[tuple[str, dict[str, Any]]] = [("diagram", d) for d in (plan.get("diagrams") or []) if isinstance(d, dict)]
    entries += [("chart", c) for c in (plan.get("charts") or []) if isinstance(c, dict)]
    entries.sort(key=lambda e: _safe_int(e[1].get("order"), 99))
    entries = entries[:6]

    used_frames: set[str] = set()
    for _, e in entries:
        fid = e.get("evidence_frame_id") or ""
        rel_f = saved_frames.get(fid) if fid else None
        if fid and rel_f and (info_dir / rel_f.lstrip("/")).is_file() and fid not in used_frames and len(used_frames) < 2:
            used_frames.add(fid)
            e["_ev_path"] = "/" + rel_f.lstrip("/")
        else:
            e["_ev_path"] = None

    def _rel(p: Any) -> str:
        return "/" + Path(str(p)).resolve().relative_to(info_dir.resolve()).as_posix()

    plates: list[dict[str, Any]] = []
    diag_jobs: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for idx, (etype, e) in enumerate(entries, 1):
        if etype != "diagram":
            continue
        spec = dict(e["spec"])
        spec["diagram_id"] = f"plate_{idx:02d}"
        beat = str(e.get("story_beat") or "").strip()
        if beat:
            spec["kicker"] = beat
        diag_jobs.append((idx, e, spec))

    results: list[dict[str, Any]] = []
    if diag_jobs:
        try:
            from studio.visual_diagrams import compile_visual_diagrams_batch
            results = list(compile_visual_diagrams_batch([j[2] for j in diag_jobs], tokens, fig_dir))
        except Exception:
            results = []
        if len(results) != len(diag_jobs):
            results = [compile_visual_diagram_to_png(j[2], tokens, fig_dir, stem=j[2]["diagram_id"]) for j in diag_jobs]

    for (idx, e, spec), res in zip(diag_jobs, results):
        if res.get("ok") and res.get("png_path") and Path(str(res["png_path"])).is_file():
            plates.append({"type": "diagram", "order": idx, "kind": spec.get("kind"), "entry": e,
                           "path": _rel(res["png_path"])})
            if res.get("warnings"):
                report.append(f"plate_{idx:02d} ({spec.get('kind')}) warnings: {res.get('warnings')}")
        else:
            report.append(f"plate_{idx:02d} ({spec.get('kind')}) FAILED: {res.get('errors')}")

    # Only add fallback diagrams when the poster has neither diagrams nor rich shape-native modules
    if len([p for p in plates if p["type"] == "diagram"]) < 2 and not _plan_has_rich_native_modules(plan, content_shape):
        for j, spec in enumerate(_fallback_diagram_specs(chapters, dur_s)):
            res = compile_visual_diagram_to_png(spec, tokens, fig_dir, stem=f"fallback_{j + 1:02d}")
            if res.get("ok") and res.get("png_path"):
                plates.append({"type": "diagram", "order": 90 + j, "kind": spec["kind"],
                               "entry": {"timestamp": "", "_ev_path": None, "evidence_caption": ""},
                               "path": _rel(res["png_path"])})
                report.append(f"fallback diagram {spec['kind']} added")

    chart_entries = [(i, e) for i, (t, e) in enumerate(entries, 1) if t == "chart"]
    chart_svgs: list[tuple[int, dict[str, Any], Path, str]] = []
    pair = len(chart_entries) >= 2
    for idx, e in chart_entries:
        if pair:
            w, h, mode = 280, 200, "pair"
        elif e.get("_ev_path"):
            w, h, mode = 350, 220, "evidence"
        else:
            w, h, mode = 560, 220, "full"
        svg = _compile_chart_plate(e.get("vega_lite_json", ""), fig_dir / f"chart_{idx:02d}.svg", tokens, w, h,
                                   e.get("headline", ""))
        if svg:
            chart_svgs.append((idx, e, svg, mode))
        else:
            report.append(f"chart_{idx:02d} dropped (Vega-Lite failed after repair)")
    if chart_svgs:
        act_fams = [str(tokens.get(k)) for k in ("font_display", "font_body", "font_mono") if tokens.get(k)]
        png_map = rasterize_svg_2x_for_typst([c[2] for c in chart_svgs], active_families=act_fams or None)
        ok_charts = []
        for idx, e, svg, mode in chart_svgs:
            png = png_map.get(svg.name)
            ok_charts.append({"type": "chart", "order": idx, "entry": e, "mode": mode,
                              "path": _rel(png) if png and Path(png).is_file() else _rel(svg)})
        if len(ok_charts) == 1 and ok_charts[0]["mode"] == "pair":
            ok_charts[0]["mode"] = "full"
        plates.extend(ok_charts)

    plates.sort(key=lambda p: p["order"])

    rows: list[dict[str, Any]] = []
    charts_left = [p for p in plates if p["type"] == "chart"]
    paired_done = False
    for p in plates:
        if p["type"] == "diagram":
            rows.append(p)
        elif p["mode"] == "pair" and len(charts_left) >= 2:
            if not paired_done:
                rows.append({"type": "chart_pair", "a": charts_left[0], "b": charts_left[1]})
                paired_done = True
        elif p["mode"] == "evidence" and p["entry"].get("_ev_path"):
            rows.append({"type": "chart_evidence", "a": p})
        else:
            rows.append({"type": "chart", "a": p})
    return rows, report


def _fit_kpi_sizes(kpis: list[dict[str, Any]]) -> list[tuple[str, str, float, float, str]]:
    """Compute exact single-line value font sizes so all KPI tiles keep identical height & baseline."""
    from studio.visual_diagrams import fit_single_line_size

    n = max(1, len(kpis))
    tile_w = (POSTER_WIDTH_PT - 68.0 - 48.0 - 10.0 * (n - 1)) / n
    inner_w = max(80.0, tile_w - 24.0)
    val_max_w = inner_w * 0.86
    out: list[tuple[str, str, float, float, str]] = []
    for k in kpis:
        val = str(k.get("value") or "").strip()
        lbl = str(k.get("label") or "").strip()
        ts_str = _fmt_ts_opt(k.get("t_s"))
        start_sz = 21.5 if len(val) > 10 else 26.0
        val_sz = fit_single_line_size(val, "serif_b", val_max_w, start=start_sz, minimum=13.5, step=0.5)
        lbl_sz = 8.0 if len(lbl) > 22 else 8.5
        out.append((val, lbl, val_sz, lbl_sz, ts_str))
    return out


def _bridge_call(text: str) -> str:
    """Format a `#spine-bridge(...)` call with width guard so long bridges wrap cleanly centered."""
    from studio.visual_diagrams import text_width

    est_w = text_width(text, "serif_i", 12.0) + 54.0
    if est_w > 640.0:
        return f"#spine-bridge({_ts(text)}, w: 640pt)"
    return f"#spine-bridge({_ts(text)})"


def _row_meta(r: dict[str, Any]) -> tuple[str, str, str]:
    """Extract (section_tag, story_beat, bridge_to_next) from a materialized row."""
    if r["type"] == "diagram":
        e = r["entry"]
        return str(e.get("section_tag") or e.get("act_tag") or ""), str(e.get("story_beat") or ""), str(e.get("bridge_to_next") or "")
    if r["type"] == "chart_pair":
        ea, eb = r["a"]["entry"], r["b"]["entry"]
        return (
            str(ea.get("section_tag") or ea.get("act_tag") or eb.get("section_tag") or eb.get("act_tag") or ""),
            str(ea.get("story_beat") or ""),
            str(eb.get("bridge_to_next") or ea.get("bridge_to_next") or ""),
        )
    e = r["a"]["entry"]
    return str(e.get("section_tag") or e.get("act_tag") or ""), str(e.get("story_beat") or ""), str(e.get("bridge_to_next") or "")


def _typst_module_snippets(plan: dict[str, Any]) -> dict[str, list[str]]:
    """Build deterministic Typst calls for all shared shape modules present in `plan`."""
    out: dict[str, list[str]] = {}

    steps = plan.get("steps") or []
    if steps:
        st_items = []
        for i, s in enumerate(steps, 1):
            snum_str = f"{(_safe_int(s.get('step_num'), i) or i):02d}"
            st_items.append(
                f"({_ts(snum_str)}, {_ts(s.get('title'))}, {_ts(s.get('detail'))}, {_ts(_fmt_ts_opt(s.get('t_s')))}), "
            )
        tup = "(" + "".join(st_items) + ")"
        out["step_grid"] = [
            f"#zone-label(\"01\", {_ts('Step-by-step workflow')})",
            "#v(10pt)",
            f"#step-grid({tup})",
        ]

    dos, donts = plan.get("dos") or [], plan.get("donts") or []
    if dos or donts:
        d_tup = "(" + "".join(f"{_ts(x)}, " for x in dos) + ")"
        n_tup = "(" + "".join(f"{_ts(x)}, " for x in donts) + ")"
        out["checklist"] = [
            f"#zone-label(\"\", {_ts('Checklist · Do & Don\'t')})",
            "#v(10pt)",
            f"#checklist-card({d_tup}, {n_tup})",
        ]

    quotes = plan.get("quotes") or []
    if quotes:
        # Ensure featured quote is first
        q_sorted = sorted(quotes, key=lambda q: (0 if q.get("featured") else 1))
        q_tup = "(" + "".join(
            f"({_ts(q.get('quote'))}, {_ts(q.get('speaker'))}, {_ts(q.get('theme'))}, {_ts(_fmt_ts_opt(q.get('t_s')))}), "
            for q in q_sorted
        ) + ")"
        out["quote_wall"] = [
            f"#zone-label(\"01\", {_ts('Key Quotes & Themes')})",
            "#v(10pt)",
            f"#quote-wall({q_tup})",
        ]

    decisions = plan.get("decisions") or []
    actions = plan.get("action_items") or []
    open_qs = plan.get("open_questions") or []
    if decisions or actions or open_qs:
        dec_tup = "(" + "".join(
            f"({_ts(d.get('decision'))}, {_ts(d.get('rationale'))}, {_ts(d.get('owner'))}, {_ts(_fmt_ts_opt(d.get('t_s')))}), "
            for d in decisions
        ) + ")"
        act_tup = "(" + "".join(
            f"({_ts(a.get('task'))}, {_ts(a.get('owner'))}, {_ts(a.get('deadline'))}, {_ts(_fmt_ts_opt(a.get('t_s')))}), "
            for a in actions
        ) + ")"
        oq_tup = "(" + "".join(f"{_ts(q)}, " for q in open_qs) + ")"
        out["decision_log"] = [f"#decision-log({dec_tup}, {act_tup}, {oq_tup})"]

    tl_events = plan.get("timeline_events") or []
    if tl_events:
        ev_tup = "(" + "".join(
            f"({_ts(ev.get('marker'))}, {_ts(ev.get('title'))}, {_ts(ev.get('detail'))}, {_ts(_fmt_ts_opt(ev.get('t_s')))}, {'true' if ev.get('turning_point') else 'false'}), "
            for ev in tl_events
        ) + ")"
        out["timeline"] = [
            f"#zone-label(\"01\", {_ts('Chronology & Turning Points')})",
            "#v(10pt)",
            f"#event-timeline({ev_tup})",
        ]

    pairs = plan.get("comparison_pairs") or []
    if pairs:
        pr_tup = "(" + "".join(
            f"({_ts(pr.get('topic'))}, {_ts(pr.get('point'))}, {_ts(pr.get('counterpoint'))}, {_ts(pr.get('label_a'))}, {_ts(pr.get('label_b'))}, {_ts(_fmt_ts_opt(pr.get('t_s')))}), "
            for pr in pairs
        ) + ")"
        out["point_counterpoint"] = [
            f"#zone-label(\"\", {_ts('Point & Counterpoint')})",
            "#v(10pt)",
            f"#point-counterpoint-card({pr_tup})",
        ]

    features = plan.get("features") or []
    cta = str(plan.get("cta") or "").strip()
    if features or cta:
        ft_tup = "(" + "".join(
            f"({_ts(ft.get('icon'))}, {_ts(ft.get('title'))}, {_ts(ft.get('benefit'))}, {_ts(ft.get('metric'))}, {_ts(_fmt_ts_opt(ft.get('t_s')))}), "
            for ft in features
        ) + ")"
        out["feature_trio"] = [
            f"#zone-label(\"01\", {_ts('Key Capabilities')})",
            "#v(10pt)",
            f"#feature-trio({ft_tup}, cta: {_ts(cta)})",
        ]

    tc = plan.get("table_card") or {}
    if tc.get("headers") and tc.get("rows"):
        h_tup = "(" + "".join(f"{_ts(h)}, " for h in tc["headers"]) + ")"
        r_tup = "(" + "".join(
            "(" + "".join(f"{_ts(c)}, " for c in row) + "), " for row in tc["rows"]
        ) + ")"
        out["table_card"] = [
            f"#table-card({_ts(tc.get('title'))}, {h_tup}, {r_tup}, caption: {_ts(tc.get('caption'))})",
        ]

    return out


def _assemble_poster_body(
    plan: dict[str, Any],
    rows: list[dict[str, Any]],
    dur_fmt: str,
    content_shape: str = "ARGUMENT",
    style_spec: dict[str, Any] | None = None,
) -> str:
    """Deterministically lay out ANY of the 7 Content Shape Spines in Typst over the 10 shared modules."""
    shape = _normalize_content_shape(content_shape or plan.get("content_shape") or "ARGUMENT")
    cfg = SPINE_CONFIGS[shape]
    spec_sig = str(((style_spec or {}).get("variation") or {}).get("section_signifier") or cfg["section_signifier"])

    kpis = _fit_kpi_sizes(plan.get("kpis") or [])
    kpi_tuple = "(" + "".join(
        f"({_ts(val)}, {_ts(lbl)}, {vsz:.1f}pt, {lsz:.1f}pt, {_ts(ts_s)}), "
        for val, lbl, vsz, lsz, ts_s in kpis
    ) + ")"

    sections = [a for a in (plan.get("sections") or []) if isinstance(a, dict)]
    secs_by_num = {(_safe_int(a.get("num"), i) or i): a for i, a in enumerate(sections, 1)}
    roadmap_arg = ""
    if sections and shape in ("ARGUMENT", "PROCESS", "CHRONOLOGY", "COMPARISON"):
        rm_items = []
        for i, a in enumerate(sections[:4], 1):
            snum_s = f"{(_safe_int(a.get('num'), i) or i):02d}"
            rm_items.append(f"({_ts(snum_s)}, {_ts(a.get('label') or '')}, {_ts(a.get('time_range') or '')}), ")
        rm_tuple = "(" + "".join(rm_items) + ")"
        roadmap_arg = f", roadmap-kick: {_ts(cfg['roadmap_label'] + ' · ' + dur_fmt)}, roadmap: {rm_tuple}"

    hero_kick = f"{cfg['hero_kicker']} · {dur_fmt}"
    parts = [
        f"#hero({_ts(hero_kick)}, {_ts(plan.get('title'))}, {_ts(plan.get('subtitle'))}, "
        f"{_ts(plan.get('core_thesis'))}, {kpi_tuple}{roadmap_arg})",
    ]

    mod_snips = _typst_module_snippets(plan)

    def _emit_mod(key: str) -> None:
        if key in mod_snips:
            parts.append("#v(16pt)")
            parts.extend(mod_snips[key])

    # Spine-specific native modules BEFORE visual plates
    if shape == "PROCESS":
        _emit_mod("step_grid")
        _emit_mod("checklist")
    elif shape == "CONVERSATION":
        _emit_mod("quote_wall")
        _emit_mod("point_counterpoint")
    elif shape == "DECISIONS":
        _emit_mod("decision_log")
        _emit_mod("checklist")
    elif shape == "CHRONOLOGY":
        _emit_mod("timeline")
    elif shape == "COMPARISON":
        _emit_mod("point_counterpoint")
        _emit_mod("table_card")
    elif shape == "SHOWCASE":
        _emit_mod("feature_trio")

    # Visual storyboard plates (diagrams + verified Vega-Lite charts)
    num = 0

    def _nxt() -> str:
        nonlocal num
        num += 1
        return f"{num:02d}"

    def _chart_call(p: dict[str, Any], show_sec: bool = True) -> str:
        e = p["entry"]
        stag = e.get("section_tag") or e.get("act_tag") or ""
        sec_arg = f", act: {_ts(stag)}" if (show_sec and stag) else ""
        beat_arg = f", beat: {_ts(e.get('story_beat'))}" if e.get("story_beat") else ""
        return (f"chart-plate({_ts(_nxt())}, {_ts(e.get('timestamp'))}, {_ts(e.get('headline'))}, "
                f"{_ts(e.get('caption'))}, {_ts(p['path'])}{sec_arg}{beat_arg})")

    def _evidence_call(e: dict[str, Any]) -> str:
        return f"evidence-plate({_ts(e['_ev_path'])}, {_ts(e.get('timestamp'))}, {_ts(e.get('evidence_caption'))})"

    if rows:
        opening = str(plan.get("opening_bridge") or "").strip()
        if opening and shape == "ARGUMENT":
            parts += ["#v(6pt)", _bridge_call(opening), "#v(10pt)"]
        else:
            parts += ["#v(18pt)", f"#zone-label(\"\", {_ts('Visual Evidence & Diagrams')})", "#v(10pt)"]

        last_sec_num = 0
        pref = cfg["section_prefix"]
        for r_idx, r in enumerate(rows):
            sec_tag, _, bridge = _row_meta(r)
            snum = _section_number(sec_tag)
            opened_new_sec = False
            if snum and snum > last_sec_num and shape in ("ARGUMENT", "CHRONOLOGY", "PROCESS"):
                sec_info = secs_by_num.get(snum) or {}
                sec_lbl = str(sec_info.get("label") or _section_label_from_tag(sec_tag, f"{pref.title()} {snum}"))
                sec_rng = str(sec_info.get("time_range") or "")
                sig_badge = f"{pref} {snum:02d}" if pref else f"{snum:02d}"
                if r_idx > 0:
                    parts.append("#v(8pt)")
                parts.append(f"#section-divider({_ts(sig_badge)}, {_ts(sec_lbl)}, {_ts(sec_rng)})")
                parts.append("#v(10pt)")
                last_sec_num = snum
                opened_new_sec = True

            show_plate_sec = bool(sec_tag) and not opened_new_sec

            if r["type"] == "diagram":
                e = r["entry"]
                ev = ""
                if e.get("_ev_path"):
                    ev = (f", ev-path: {_ts(e['_ev_path'])}, ev-ts: {_ts(e.get('timestamp'))}, "
                          f"ev-cap: {_ts(e.get('evidence_caption'))}")
                sec_arg = f", act: {_ts(sec_tag)}" if show_plate_sec else ""
                parts.append(
                    f"#diagram-plate({_ts(_nxt())}, {_ts(KIND_LABELS.get(r['kind'], 'Diagram'))}, "
                    f"{_ts(e.get('timestamp'))}, {_ts(r['path'])}{sec_arg}{ev})"
                )
            elif r["type"] == "chart_pair":
                parts.append(
                    f"#grid(columns: (1fr, 1fr), column-gutter: 12pt, "
                    f"{_chart_call(r['a'], show_sec=show_plate_sec)}, {_chart_call(r['b'], show_sec=show_plate_sec)})"
                )
            elif r["type"] == "chart_evidence":
                parts.append(
                    f"#grid(columns: (1.4fr, 1fr), column-gutter: 12pt, align: top, "
                    f"{_chart_call(r['a'], show_sec=show_plate_sec)}, {_evidence_call(r['a']['entry'])})"
                )
            else:
                parts.append(f"#{_chart_call(r['a'], show_sec=show_plate_sec)}")

            is_last = r_idx == len(rows) - 1
            has_verdict = bool(str(plan.get("verdict") or "").strip())
            if bridge and (not is_last or has_verdict) and shape == "ARGUMENT":
                parts += ["#v(6pt)", _bridge_call(bridge), "#v(6pt)"]
            elif not is_last:
                parts += ["#v(10pt)"]

    # Optional table_card on non-COMPARISON shapes (e.g., ARGUMENT with tabular evidence)
    if shape != "COMPARISON" and "table_card" in mod_snips:
        _emit_mod("table_card")

    verdict_txt = str(plan.get("verdict") or "").strip()
    if verdict_txt:
        last_sec = sections[-1] if sections else {}
        v_rng = str(last_sec.get("time_range") or "")
        if shape == "ARGUMENT" and rows and not any(p.startswith("#spine-bridge") for p in parts[-2:]):
            parts += ["#v(8pt)", "#spine-arrow()", "#v(8pt)"]
        else:
            parts.append("#v(16pt)")
        v_kick = f"{cfg['verdict_kicker']} · {spec_sig.split('·')[0].strip()}" if "·" in spec_sig else cfg["verdict_kicker"]
        parts.append(f"#verdict-card({_ts(v_kick)}, {_ts(verdict_txt)}, {_ts(v_rng)})")

    tks = plan.get("takeaways") or []
    if tks:
        tk_tuple = "(" + "".join(f"({_ts(t['icon'])}, {_ts(t['text'])}), " for t in tks) + ")"
        parts += [
            "#v(18pt)",
            f"#zone-label(\"\", {_ts('Key takeaways')})",
            "#v(10pt)",
            f"#takeaway-strip({tk_tuple})",
        ]
    return "\n".join(parts) + "\n"


def _collect_clickable_items(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect clickable video jump items (`t_s` at 0.1s precision) across KPIs and spine items."""
    if not isinstance(plan, dict):
        return []
    items: list[dict[str, Any]] = []
    for k in _as_list(plan.get("kpis")):
        if not isinstance(k, dict):
            continue
        t_s = _parse_t_s_opt(k.get("t_s"))
        if t_s is not None:
            items.append({
                "kind": "kpi",
                "label": str(k.get("label") or ""),
                "value": str(k.get("value") or ""),
                "t_s": t_s,
                "ts": _fmt_mmss(t_s),
                "fact_id": str(k.get("fact_id") or ""),
            })
    for st in _as_list(plan.get("steps")):
        if not isinstance(st, dict):
            continue
        t_s = _parse_t_s_opt(st.get("t_s"))
        if t_s is not None:
            items.append({"kind": "step", "label": f"Step {st.get('step_num')}: {st.get('title')}", "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for q in _as_list(plan.get("quotes")):
        if not isinstance(q, dict):
            continue
        t_s = _parse_t_s_opt(q.get("t_s"))
        if t_s is not None:
            items.append({"kind": "quote", "label": f"{q.get('speaker')}: {q.get('theme')}", "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for d in _as_list(plan.get("decisions")):
        if not isinstance(d, dict):
            continue
        t_s = _parse_t_s_opt(d.get("t_s"))
        if t_s is not None:
            items.append({"kind": "decision", "label": str(d.get("decision") or ""), "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for a in _as_list(plan.get("action_items")):
        if not isinstance(a, dict):
            continue
        t_s = _parse_t_s_opt(a.get("t_s"))
        if t_s is not None:
            items.append({"kind": "action", "label": f"{a.get('owner')}: {a.get('task')}", "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for ev in _as_list(plan.get("timeline_events")):
        if not isinstance(ev, dict):
            continue
        t_s = _parse_t_s_opt(ev.get("t_s"))
        if t_s is not None:
            items.append({"kind": "milestone", "label": f"{ev.get('marker')} · {ev.get('title')}", "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for ft in _as_list(plan.get("features")):
        if not isinstance(ft, dict):
            continue
        t_s = _parse_t_s_opt(ft.get("t_s"))
        if t_s is not None:
            items.append({"kind": "feature", "label": str(ft.get("title") or ""), "t_s": t_s, "ts": _fmt_mmss(t_s)})
    for d in _as_list(plan.get("diagrams")):
        if not isinstance(d, dict):
            continue
        t_s = _parse_t_s_opt(d.get("timestamp"))
        if t_s is not None:
            spec = d.get("spec") if isinstance(d.get("spec"), dict) else {}
            items.append({"kind": "diagram", "label": str(spec.get("title") or d.get("story_beat") or "Diagram"), "t_s": t_s, "ts": _fmt_mmss(t_s)})
    return items


def _compile_body(body: str, preamble_typ: str, info_dir: Path) -> dict[str, Any]:
    """Compile assembled poster to SVG + PDF with ignore_system_fonts=True (54x faster)."""
    full_typ = f"{preamble_typ}\n// --- VISUAL-FIRST POSTER BODY ---\n{body}"
    cand = info_dir / "_cand_infographic.typ"
    cand.write_text(full_typ, encoding="utf-8")
    try:
        svg_out = typst.compile(
            str(cand), root=str(info_dir), format="svg",
            font_paths=[str(FONTS_DIR)], ignore_system_fonts=True,
        )
        svg_bytes = svg_out[0] if isinstance(svg_out, list) else svg_out
        pdf_bytes = typst.compile(
            str(cand), root=str(info_dir), format="pdf",
            font_paths=[str(FONTS_DIR)], ignore_system_fonts=True,
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    typ_path = info_dir / "infographic.typ"
    cand.replace(typ_path)
    svg_path, pdf_path = info_dir / "infographic.svg", info_dir / "infographic.pdf"
    svg_path.write_bytes(svg_bytes)
    pdf_path.write_bytes(pdf_bytes)
    return {"ok": True, "typ_path": typ_path, "svg_path": svg_path, "pdf_path": pdf_path}


def _render_png_typst_2x(typ_path: Path, info_dir: Path, png_path: Path) -> tuple[int, int]:
    """Native Typst raster at 144 ppi = 2x Retina (840pt -> 1680px), pixel-exact with the PDF."""
    out = typst.compile(
        str(typ_path), root=str(info_dir), format="png", ppi=144,
        font_paths=[str(FONTS_DIR)], ignore_system_fonts=True,
    )
    png_bytes = out[0] if isinstance(out, list) else out
    png_path.write_bytes(png_bytes)
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
    rgb.save(png_path, format="PNG", optimize=False)
    return rgb.size


def _build_and_render(
    plan: dict[str, Any],
    info_dir: Path,
    tokens: dict[str, Any],
    preamble_typ: str,
    saved_frames: dict[str, str],
    chapters: list[dict[str, Any]],
    dur_s: float,
    content_shape: str = "ARGUMENT",
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows, report = _materialize_plates(plan, info_dir, tokens, saved_frames, chapters, dur_s, content_shape=content_shape)
    fig_count = sum(2 if r["type"] in ("chart_pair",) else 1 for r in rows)
    fig_count += sum(1 for r in rows if r["type"] == "chart_evidence")
    body = _assemble_poster_body(plan, rows, _fmt_mmss(dur_s), content_shape=content_shape, style_spec=style_spec)
    comp = _compile_body(body, preamble_typ, info_dir)
    if not comp["ok"]:
        return {"ok": False, "error": comp["error"], "body": body, "report": report}
    png_path = info_dir / "infographic.png"
    try:
        width_px, height_px = _render_png_typst_2x(comp["typ_path"], info_dir, png_path)
    except Exception:  # noqa: BLE001
        width_px, height_px = render_infographic_png_2x(comp["svg_path"], png_path, bg_hex=tokens["bg1"])
    return {
        "ok": True, "body": body, "report": report, "fig_count": fig_count, "rows": len(rows),
        "svg_path": comp["svg_path"], "pdf_path": comp["pdf_path"], "png_path": png_path,
        "width_px": width_px, "height_px": height_px,
    }


def render_infographic_from_plan(
    plan: dict[str, Any],
    style_spec: dict[str, Any],
    info_dir: Path | str,
    saved_frames: dict[str, str] | None = None,
    chapters: list[dict[str, Any]] | None = None,
    dur_s: float = 600.0,
    ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Offline deterministic renderer for any of the 7 Content Shape Spines using a frozen StyleSpec v2."""
    out_dir = Path(info_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    content_shape = _normalize_content_shape(style_spec.get("content_shape") or plan.get("content_shape") or "ARGUMENT")
    tokens = extract_palette_tokens(style_spec)
    clean_plan = _sanitize_plan(
        plan,
        valid_frame_ids=set((saved_frames or {}).keys()),
        dur_s=dur_s,
        content_shape=content_shape,
        ledger=ledger,
    )
    header_svg_path = out_dir / "assets" / "header_banner.svg"
    header_svg_path.parent.mkdir(parents=True, exist_ok=True)
    header_svg_path.write_text(_fallback_header_svg(tokens), encoding="utf-8")
    preamble_typ = build_infographic_preamble(style_spec, "/assets/header_banner.svg")
    build = _build_and_render(
        clean_plan,
        out_dir,
        tokens,
        preamble_typ,
        saved_frames or {},
        chapters or [],
        dur_s,
        content_shape=content_shape,
        style_spec=style_spec,
    )
    if build.get("ok"):
        build["clickable_items"] = _collect_clickable_items(clean_plan)
        build["content_shape"] = content_shape
        build["archetype_id"] = tokens.get("archetype_id")
        build["spec_hash"] = tokens.get("spec_hash")
        build["kpis"] = clean_plan.get("kpis") or []
    return build


def _run_visual_gate(build: dict[str, Any], title: str) -> dict[str, Any]:
    """Deterministic density gate + Claude visual critic (always fails open so poster never crashes)."""
    try:
        from studio.infographic_critic import critique_infographic_with_claude, measure_text_density
    except Exception as exc:  # noqa: BLE001
        return {"verdict": "PASS", "is_text_wall": False, "critic_error": f"critic unavailable: {exc}"}
    try:
        density = measure_text_density(build.get("body") or "", int(build.get("fig_count") or 0))
    except Exception as exc:  # noqa: BLE001
        density = {"word_count": 0, "is_text_wall": False, "reasons": [], "density_error": str(exc)[:240]}
    try:
        crit = critique_infographic_with_claude(build["png_path"], build.get("body") or "", int(build.get("fig_count") or 0), title=title)
    except Exception as exc:  # noqa: BLE001
        crit = {
            "verdict": "FAIL" if density.get("is_text_wall") else "PASS",
            "is_text_wall": bool(density.get("is_text_wall")),
            "defects": list(density.get("reasons") or []),
            "fix_instructions": "",
            "critic_error": str(exc)[:300],
            "claude_checked": False,
        }
    if not isinstance(crit, dict):
        crit = {"verdict": "PASS", "is_text_wall": False, "defects": [], "claude_checked": False}
    crit.setdefault("density", density)
    crit.setdefault("word_count", density.get("word_count"))
    if density.get("is_text_wall"):
        crit["verdict"] = "FAIL"
        crit["is_text_wall"] = True
    return crit


def _repair_plan_visually(
    plan: dict[str, Any],
    critic: dict[str, Any],
    build_report: list[str],
    plan_schema: dict[str, Any],
    selected_chapters_block: str,
    frame_catalog_lines: list[str],
    png_path: Path | None,
    pass_num: int = 1,
) -> dict[str, Any] | None:
    """Targeted visual + narrative polish pass on the structured plan (`claude-sonnet-5-5`)."""
    dens = critic.get("density") or {}
    prompt = f"""The visual-first narrative infographic poster below needs polish pass #{pass_num}.

CRITIC VERDICT: {critic.get('verdict')} | is_text_wall={critic.get('is_text_wall')} |
visual_ratio={critic.get('visual_ratio_score')} scannability={critic.get('scannability_score')} narrative_flow={critic.get('narrative_flow_score')} craft={critic.get('craft_score')}
DEFECTS:
{chr(10).join('- ' + str(d) for d in (critic.get('defects') or [])) or '- (none listed)'}
FIX INSTRUCTIONS: {critic.get('fix_instructions') or '(none)'}
DENSITY GATE: words={dens.get('word_count')} max_block={dens.get('max_block_words')} reasons={dens.get('reasons')}
BUILD REPORT (diagram/chart compile issues): {build_report or '(clean)'}

<selected_chapters>
{selected_chapters_block}
</selected_chapters>
<valid_evidence_frames>
{chr(10).join(frame_catalog_lines) or '(none)'}
</valid_evidence_frames>

CURRENT PLAN JSON:
{json.dumps(plan, ensure_ascii=False)[:30000]}

Return the COMPLETE revised plan (same schema). Polish rules:
- Preserve the active Content Shape spine and shape-native section labels (never force generic "ACT 1" labels onto non-argument shapes).
- Trim every string harder (title <= 8 words, thesis <= 18 words, takeaways <= 8 words). Zero prose paragraphs.
- Keep KPIs strictly ledger-grounded (0 KPIs on T0 podcasts/meetings; never fabricate metrics).
- Fix every specific defect above (overlaps, uneven/empty plates, clutter, unreadable labels, weak charts, failed compiles).
- Keep only grounded facts already in the plan or the chapters; keep evidence frames <= 2 and only graphic ones."""
    attach_imgs: list[Path] | None = None
    if png_path and png_path.is_file():
        try:
            if 0 < png_path.stat().st_size <= 1_500_000:
                attach_imgs = [png_path]
        except OSError:
            attach_imgs = None
    try:
        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=plan_schema,
            system_prompt=(
                "You are a visual-storytelling & compression editor for NYT-Graphics-grade infographics. "
                "You turn disconnected plates into ONE causal visual story and fix every craft defect."
            ),
            image_files=attach_imgs,
            effort="low",
            model=_pick_model(REPAIR_MODEL),
            timeout_s=60.0,
        )
        res = resp.get("result")
        return res if isinstance(res, dict) else None
    except Exception:
        return None


def _needs_polish(critic: dict[str, Any]) -> bool:
    if critic.get("verdict") != "PASS" or critic.get("is_text_wall"):
        return True
    if critic.get("claude_checked"):
        nf = critic.get("narrative_flow_score")
        cr = critic.get("craft_score")
        if (isinstance(nf, (int, float)) and nf < 7) or (isinstance(cr, (int, float)) and cr < 7):
            return True
    return False


def _critic_rank(critic: dict[str, Any]) -> tuple[int, int, float]:
    passed = 1 if (critic.get("verdict") == "PASS" and not critic.get("is_text_wall")) else 0
    not_wall = 0 if critic.get("is_text_wall") else 1
    vals = [
        float(critic[k])
        for k in ("visual_ratio_score", "scannability_score", "narrative_flow_score", "craft_score")
        if isinstance(critic.get(k), (int, float))
    ]
    return (passed, not_wall, sum(vals) / len(vals) if vals else 0.0)


# ==============================================================================
# 7. End-to-End Visual-First Infographic Compiler Harness
# ==============================================================================

def _load_session_style_and_ledger(
    session_dir: Path | None,
    expected_sha256: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load frozen `style_spec.json` (sha256) and `ledger.json` from `runs/<slug>/session/` when available."""
    if session_dir is None or not Path(session_dir).is_dir():
        return None, None
    sdir = Path(session_dir)
    style_spec: dict[str, Any] | None = None
    ledger: dict[str, Any] | None = None
    sp = sdir / "style_spec.json"
    if sp.is_file():
        try:
            loaded = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and (loaded.get("schema_version") == 2 or isinstance(loaded.get("colors"), dict)):
                style_spec = loaded
        except Exception:
            pass
    lp = sdir / "ledger.json"
    if lp.is_file():
        try:
            loaded_l = json.loads(lp.read_text(encoding="utf-8"))
            if isinstance(loaded_l, dict):
                ledger = loaded_l
        except Exception:
            pass
    return style_spec, ledger


def _build_fallback_style_spec(archetype_id: str = "swiss-modernist", content_shape: str = "ARGUMENT") -> dict[str, Any]:
    """Build a valid StyleSpec v2 from `studio.style_archetypes` when no frozen session style_spec exists."""
    try:
        from studio.style_archetypes import get_archetype
        arch = copy.deepcopy(get_archetype(archetype_id))
        arch.setdefault("schema_version", 2)
        arch.setdefault("archetype_id", archetype_id)
        arch.setdefault("content_shape", content_shape)
        arch.setdefault("data_policy", "standard")
        arch.setdefault("evidence_mode", "HYBRID")
        arch.setdefault("variation", {
            "neutral_temperature": "neutral",
            "motif_grammar": "clean_flat",
            "section_signifier": SPINE_CONFIGS.get(content_shape, SPINE_CONFIGS["ARGUMENT"])["section_signifier"],
            "cover_variant": "typographic",
            "cadence_rule": "no_consecutive_repeat",
        })
        arch.setdefault("top_3", [])
        arch.setdefault("provenance", {"source": "fallback_archetype"})
        arch.setdefault("spec_hash", hashlib.sha256(json.dumps(arch, sort_keys=True, default=str).encode("utf-8")).hexdigest())
        return arch
    except Exception:
        return {
            "schema_version": 2,
            "spec_hash": "fallback",
            "archetype_id": "swiss-modernist",
            "content_shape": content_shape,
            "data_policy": "standard",
            "evidence_mode": "HYBRID",
            "polarity": "light",
            "colors": {
                "bg_canvas": "#f7f7f5", "bg_grad_end": "#efefe9",
                "surface": "#ffffff", "surface_alt": "#f1f2f4", "dark_panel": "#14161c",
                "ink_body": "#14161c", "ink_muted": "#4b5262", "ink_dark": "#f8f9fa",
                "line": "#d4d7de", "accent_text": "#b91c1c", "accent_fill": "#dc2626",
                "brand_accent_raw": None, "brand_mode": "ARCHETYPE_DEFAULT",
                "chart_categorical": ["#dc2626", "#2563eb", "#0d9488", "#d97706", "#7c3aed", "#475569"],
                "chart_grid": "#e2e4ea", "pos_green": "#15803d", "neg_red": "#b91c1c",
            },
            "fonts": {
                "display": "Inter", "display_weight": 800,
                "body": "Inter", "body_weight": 400,
                "mono": "JetBrains Mono", "math": "STIX Two Math", "symbols": "Noto Sans Symbols 2",
            },
            "geometry": {"radius_card": 4.0, "radius_badge": 2.0, "stroke_width": 1.0, "density": "balanced"},
            "variation": {
                "neutral_temperature": "neutral", "motif_grammar": "hairline_grid",
                "section_signifier": "01 · CLAIM", "cover_variant": "typographic", "cadence_rule": "no_repeat",
            },
        }


def _filter_selected_chapters(
    chapters_list: list[dict[str, Any]],
    selected_chapters: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Exclude ad/unchecked chapters and restrict to `selected_chapters` (accepts ints, strings, or dicts with `nr`)."""
    raw = [ch for ch in (chapters_list or []) if isinstance(ch, dict)]
    if not raw:
        return []
    # First exclude explicit ads or unchecked chapters
    filtered = [
        (idx, ch)
        for idx, ch in enumerate(raw, 1)
        if not ch.get("is_ad") and ch.get("selected") is not False
    ]
    if selected_chapters:
        sel_nrs: set[int] = set()
        for item in selected_chapters:
            if isinstance(item, dict) and item.get("nr") is not None:
                try:
                    sel_nrs.add(int(item["nr"]))
                except (TypeError, ValueError):
                    pass
            elif isinstance(item, (int, float)):
                sel_nrs.add(int(item))
            elif isinstance(item, str) and item.strip().isdigit():
                sel_nrs.add(int(item.strip()))
        if sel_nrs:
            by_sel = [
                ch for idx, ch in filtered
                if int(ch.get("nr") if ch.get("nr") is not None else idx) in sel_nrs
            ]
            if by_sel:
                return by_sel
    return [ch for _, ch in filtered]


def compile_infographic_with_harness(
    pkg_data: dict[str, Any],
    frame_images_b64: dict[str, str] | None = None,
    runs_root: Path | None = None,
    lang_label: str = "English",
    style_refs_b64: list[str] | None = None,
    chapter_cards: list[dict[str, Any]] | None = None,
    ocr_texts_extra: list[str] | None = None,
    session_dir: Path | None = None,
    style_spec: dict[str, Any] | None = None,
    ledger: dict[str, Any] | None = None,
    style_spec_sha256: str | None = None,
    selected_chapters: list[Any] | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Compile a 1-page infographic (`infographic.pdf`, 2x `infographic.png`, zoomable HTML) over all 7 P0 spines."""
    t_start = time.time()
    runs_dir = runs_root or (WORKSPACE_ROOT / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    pkg_data, context_hint = _normalize_pkg_data(pkg_data)
    vid_info = pkg_data.get("video") if isinstance(pkg_data.get("video"), dict) else {}
    vid_name = str(vid_info.get("nume") or vid_info.get("name") or "video.mp4")
    dur_s = _safe_float(vid_info.get("durata_s") or vid_info.get("duration_s"), 600.0)
    slug = str(pkg_data.get("slug") or "") or _slugify(vid_name)

    if session_dir is None:
        cand_sess = runs_dir / slug / "session"
        if cand_sess.is_dir():
            session_dir = cand_sess

    info_dir = runs_dir / slug / "infographic"
    fig_dir = info_dir / "figures"
    hero_dir = info_dir / "assets" / "hero_frames"
    raw_style_dir = info_dir / "raw_style_refs"
    for sub in (fig_dir, hero_dir, raw_style_dir):
        shutil.rmtree(sub, ignore_errors=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    hero_dir.mkdir(parents=True, exist_ok=True)
    raw_style_dir.mkdir(parents=True, exist_ok=True)

    set_compile_status(True, 1, 5, 8, "1/5 Loading Frozen StyleSpec & Video Frames", vid_name)

    try:
        # 1. Stage content frames & style refs
        saved_frames: dict[str, str] = {}
        for fid, b64 in (frame_images_b64 or {}).items():
            if not b64:
                continue
            clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(fid)) or "f01"
            try:
                rel = f"assets/hero_frames/{clean_id}.jpg"
                (info_dir / rel).write_bytes(base64.b64decode(str(b64).split(",", 1)[-1]))
                saved_frames[clean_id] = rel
            except Exception:
                continue

        style_ref_paths: list[Path] = []
        for s_idx, b64 in enumerate(style_refs_b64 or []):
            if not b64:
                continue
            try:
                sp = raw_style_dir / f"sref_{s_idx + 1:02d}.jpg"
                sp.write_bytes(base64.b64decode(str(b64).split(",", 1)[-1]))
                style_ref_paths.append(sp)
            except Exception:
                continue

        chapters_list = _filter_selected_chapters(pkg_data.get("capitole") or [], selected_chapters)
        frame_times_map: dict[str, float] = {}
        idea_meta_map: dict[str, dict[str, Any]] = {}
        for ch in chapters_list:
            for idea in ch.get("idei") or []:
                if not isinstance(idea, dict):
                    continue
                iid = re.sub(r"[^a-zA-Z0-9_-]", "", str(idea.get("id") or ""))
                if iid:
                    frame_times_map[iid] = _safe_float(idea.get("cadru_la_s") or idea.get("start_s"), 0.0)
                    idea_meta_map[iid] = idea

        # 2. OCR quarantine: chapter/part title cards are style refs, never evidence
        q_paths, ocr_cards, ocr_by_fid = _ocr_quarantine_chapter_cards(
            saved_frames, info_dir, frame_times_map, idea_meta_map
        )
        style_ref_paths.extend(q_paths)

        merged_chapter_cards: list[dict[str, Any]] = list(chapter_cards or [])
        if not merged_chapter_cards and ocr_cards:
            merged_chapter_cards = sorted(ocr_cards, key=lambda x: _safe_float(x.get("start_s"), 0.0))

        # 3. Load frozen StyleSpec v2 + Data Ledger (authoritative — ZERO LLM theme/accent overrides!)
        sess_spec, sess_ledger = _load_session_style_and_ledger(session_dir, expected_sha256=style_spec_sha256)
        frozen_spec = style_spec or sess_spec
        active_ledger = ledger if ledger is not None else sess_ledger

        if frozen_spec is None:
            # Backwards-compatible fallback when invoked without a Step-1 session
            try:
                from studio.style_engine import build_style_dna
                legacy_dna = build_style_dna(info_dir.parent, raw_bundle=pkg_data)
                frozen_spec = legacy_dna if (legacy_dna.get("schema_version") == 2 or isinstance(legacy_dna.get("colors"), dict)) else _build_fallback_style_spec(
                    archetype_id=str(legacy_dna.get("archetype_id") or legacy_dna.get("theme_family") or "swiss-modernist")
                )
            except Exception:
                frozen_spec = _build_fallback_style_spec("swiss-modernist", "ARGUMENT")

        content_shape = _normalize_content_shape(frozen_spec.get("content_shape") or "ARGUMENT")
        tokens = extract_palette_tokens(frozen_spec)
        detected_style_class = str(frozen_spec.get("archetype_id") or "swiss-modernist")
        (info_dir / "style_spec.json").write_text(json.dumps(frozen_spec, indent=2, ensure_ascii=False), encoding="utf-8")

        # 4. Contact sheets (evidence candidates) for the planner's vision
        frame_catalog_lines: list[str] = []
        content_sheet_items: list[tuple[str, Path]] = []
        for fid in sorted(saved_frames.keys(), key=lambda k: (frame_times_map.get(k, 0.0), k)):
            idea = idea_meta_map.get(fid) or {}
            triage = str(idea.get("triage") or "")
            cap = ocr_by_fid.get(fid) or str(idea.get("pe_cadru") or idea.get("titlu") or "")
            ts = _fmt_mmss(frame_times_map.get(fid, 0.0)) if fid in frame_times_map else "--:--"
            frame_catalog_lines.append(
                f'- frame_id="{fid}" at {ts}{f" [triage={triage}]" if triage else ""}: '
                f'{cap[:140] or "(see contact sheet)"}'
            )
            content_sheet_items.append((f"{fid} @ {ts}", info_dir / saved_frames[fid]))

        content_sheet_path = _build_labeled_contact_sheet(
            content_sheet_items, info_dir / "content_frames_sheet.jpg", banner_rgb=(18, 22, 36)
        )
        vision_files = [p for p in (content_sheet_path,) if p and p.is_file()]

        ch_lines: list[str] = []
        if chapters_list:
            for c_idx, ch in enumerate(chapters_list, 1):
                ct = str(ch.get("titlu") or ch.get("title") or f"Chapter {c_idx}")
                ch_lines.append(f"{c_idx}. [{_fmt_mmss(ch.get('start_s', 0))}–{_fmt_mmss(ch.get('end_s', 0))}] {ct}")
                for idea in (ch.get("idei") or [])[:6]:
                    it = str(idea.get("titlu") or "").strip()
                    txt = str(idea.get("text") or "").strip()
                    if it or txt:
                        ch_lines.append(f"   - {it[:120]}{(': ' + txt[:220]) if txt else ''}")
        elif merged_chapter_cards:
            for c_idx, cc in enumerate(merged_chapter_cards, 1):
                ch_lines.append(f"{c_idx}. [{_fmt_mmss(cc.get('start_s', 0))}] {cc.get('title')}")
        else:
            ch_lines.append(f"1. [00:00–{_fmt_mmss(dur_s)}] Full Video Overview")
        selected_chapters_block = "\n".join(ch_lines)

        tr_list = [seg for seg in (pkg_data.get("transcript") or []) if isinstance(seg, dict)]
        step = max(1, len(tr_list) // 240)
        condensed_tr = "\n".join(
            f"[{_fmt_mmss(_safe_float(seg.get('t') if seg.get('t') is not None else seg.get('t_s'), 0.0))}] {seg.get('text', '')}"
            for seg in tr_list[::step]
        )[:18000]
        skips_hint = ", ".join(
            f"{_fmt_mmss(_safe_float(s.get('start_s'), 0.0))}-{_fmt_mmss(_safe_float(s.get('end_s'), 0.0))} ({s.get('eticheta', s.get('label', 'ad'))})"
            for s in (pkg_data.get("sarite") or [])
            if isinstance(s, dict)
        )

        # 5. Shape-aware visual storyboard plan (`claude-opus-5-5`, strictly theme-free!)
        set_compile_status(
            True, 2, 5, 22,
            f"2/5 Planning {content_shape} Infographic",
            f"Authoring {content_shape} modules and diagrams under frozen {tokens['archetype_id']} spec",
        )
        plan_schema = build_infographic_plan_schema(content_shape=content_shape)
        prompt = build_infographic_prompt(
            vid_name=vid_name,
            dur_fmt=_fmt_mmss(dur_s),
            lang_label=lang_label,
            detected_style_class=detected_style_class,
            tokens=tokens,
            selected_chapters_block=selected_chapters_block,
            frame_catalog_lines=frame_catalog_lines,
            skips_hint=skips_hint,
            condensed_tr=condensed_tr,
            context_hint=context_hint,
            content_shape=content_shape,
            ledger=active_ledger,
        )
        # Text-only single-turn call when we already have transcript + OCR + ledger (avoids slow CLI Read-tool loops!);
        # keep vision contact sheet on silent/low-speech videos (<15 transcript lines).
        planner_images = vision_files if (vision_files and len(tr_list) < 15) else None
        llm_resp = query_claude_sdk_json(
            prompt=prompt,
            schema=plan_schema,
            system_prompt=(
                "You are a Principal Visual Journalist (NYT Graphics / Information is Beautiful / FT Visual Vocabulary). "
                "You distill videos into structured shape-native infographics — zero paragraphs, zero invented metrics."
            ),
            image_files=planner_images,
            effort="medium",
            model=_pick_model(PRIMARY_MODEL),
            timeout_s=90.0,
        )
        raw_plan = llm_resp.get("result") or {}

        valid_ids = set(saved_frames.keys())
        plan = _sanitize_plan(raw_plan, valid_ids, dur_s=dur_s, content_shape=content_shape, ledger=active_ledger)
        (info_dir / "infographic_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

        # 6. Compile diagrams + charts, assemble & render under frozen StyleSpec v2
        set_compile_status(
            True, 3, 5, 45,
            "3/5 Rendering Visual Plates (2.5x Retina)",
            f"Compiling {content_shape} spine and verified vector diagrams",
        )
        header_svg_path = info_dir / "assets" / "header_banner.svg"
        header_svg_path.parent.mkdir(parents=True, exist_ok=True)
        header_svg_path.write_text(_fallback_header_svg(tokens), encoding="utf-8")
        preamble_typ = build_infographic_preamble(frozen_spec, "/assets/header_banner.svg")

        build = _build_and_render(
            plan, info_dir, tokens, preamble_typ, saved_frames, chapters_list, dur_s,
            content_shape=content_shape, style_spec=frozen_spec,
        )
        if not build["ok"]:
            for e in (plan.get("diagrams") or []) + (plan.get("charts") or []):
                e["evidence_frame_id"] = ""
            build = _build_and_render(
                plan, info_dir, tokens, preamble_typ, saved_frames, chapters_list, dur_s,
                content_shape=content_shape, style_spec=frozen_spec,
            )
            if not build["ok"]:
                raise RuntimeError(f"Infographic Typst compilation failed: {build.get('error')}")

        # 7. Narrative + visual gate: density + Claude critic -> up to 2 recursive polish passes
        #    NEVER crashes or corrupts an already-compiled Step 6 poster: snapshot Step 6 bytes first!
        def _snapshot_poster_files() -> dict[str, bytes]:
            snap: dict[str, bytes] = {}
            for fname in ("infographic.typ", "infographic.svg", "infographic.pdf", "infographic.png"):
                fp = info_dir / fname
                if fp.is_file():
                    try:
                        snap[fname] = fp.read_bytes()
                    except OSError:
                        pass
            return snap

        def _restore_poster_files(snap: dict[str, bytes]) -> None:
            for fname, data in snap.items():
                try:
                    (info_dir / fname).write_bytes(data)
                except OSError:
                    pass

        best_snapshot = _snapshot_poster_files()
        best_build = dict(build)

        set_compile_status(
            True, 4, 5, 70,
            "4/5 Claude Narrative & Visual Critic",
            "Checking visual craft, spine clarity and text density",
        )
        title_for_critic = str(plan.get("title") or vid_name)
        critic: dict[str, Any] = {"verdict": "PASS", "is_text_wall": False, "defects": [], "claude_checked": False}
        critic_history: list[dict[str, Any]] = []
        repaired = False
        polish_passes = 0
        try:
            critic = _run_visual_gate(build, title_for_critic)
            critic_history = [_critic_summary(critic, "initial")]
            for p_idx in range(1, MAX_POLISH_PASSES + 1):
                if not _needs_polish(critic):
                    break
                set_compile_status(
                    True, 4, 5, 74 + p_idx * 6,
                    f"4/5 Narrative & Visual Polish ({p_idx}/{MAX_POLISH_PASSES})",
                    f"Tightening {content_shape} spine and visual craft",
                )
                new_raw = _repair_plan_visually(
                    plan, critic, build.get("report") or [], plan_schema,
                    selected_chapters_block, frame_catalog_lines, build.get("png_path"),
                    pass_num=p_idx,
                )
                if not new_raw:
                    break
                new_plan = _sanitize_plan(new_raw, valid_ids, dur_s=dur_s, content_shape=content_shape, ledger=active_ledger)
                if len(new_plan.get("diagrams") or []) < 1 and not _plan_has_rich_native_modules(new_plan, content_shape):
                    break
                build2 = _build_and_render(
                    new_plan, info_dir, tokens, preamble_typ, saved_frames, chapters_list, dur_s,
                    content_shape=content_shape, style_spec=frozen_spec,
                )
                if not build2["ok"]:
                    _restore_poster_files(best_snapshot)
                    build = dict(best_build)
                    break
                critic2 = _run_visual_gate(build2, str(new_plan.get("title") or vid_name))
                polish_passes += 1
                critic_history.append(_critic_summary(critic2, f"polish_{p_idx}"))
                if _critic_rank(critic2) >= _critic_rank(critic):
                    plan, build, critic, repaired = new_plan, build2, critic2, True
                    best_snapshot = _snapshot_poster_files()
                    best_build = dict(build2)
                    (info_dir / "infographic_plan.json").write_text(
                        json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                else:
                    _restore_poster_files(best_snapshot)
                    build = dict(best_build)
                    break
        except Exception as polish_exc:  # noqa: BLE001
            print(f"[infographic polish degraded gracefully] {type(polish_exc).__name__}: {polish_exc}", flush=True)
            critic["critic_error"] = f"{type(polish_exc).__name__}: {polish_exc}"[:300]
            _restore_poster_files(best_snapshot)
            build = dict(best_build)
            if not (info_dir / "infographic.svg").is_file() or not (info_dir / "infographic.png").is_file():
                restored = _build_and_render(
                    plan, info_dir, tokens, preamble_typ, saved_frames, chapters_list, dur_s,
                    content_shape=content_shape, style_spec=frozen_spec,
                )
                if restored.get("ok"):
                    build = restored

        title = str(plan.get("title") or vid_name)
        subtitle = str(plan.get("subtitle") or "Visual Summary")
        core_thesis = str(plan.get("core_thesis") or "")
        clickable_items = _collect_clickable_items(plan)

        # 8. Zoomable HTML viewer with clickable t_s jump rail
        set_compile_status(True, 5, 5, 92, "5/5 Writing Zoomable HTML Viewer", title)
        html_path = info_dir / "infographic.html"
        build_zoomable_infographic_html(
            title=title,
            subtitle=subtitle,
            slug=slug,
            svg_path=build["svg_path"],
            style_dna=frozen_spec,
            info_dir=info_dir,
            out_html=html_path,
            width_px=build["width_px"],
            height_px=build["height_px"],
            clickable_items=clickable_items,
        )

        scores = [
            critic.get(k)
            for k in ("visual_ratio_score", "scannability_score", "narrative_flow_score", "craft_score")
        ]
        scores = [float(s) for s in scores if isinstance(s, (int, float))]
        ts_bust = int(time.time() * 1000)
        result = {
            "ok": True,
            "slug": slug,
            "title": title,
            "subtitle": subtitle,
            "core_thesis": core_thesis,
            "content_shape": content_shape,
            "archetype_id": tokens.get("archetype_id"),
            "spec_hash": tokens.get("spec_hash"),
            "ledger_tier": (active_ledger or {}).get("tier"),
            "kpis": plan.get("kpis") or [],
            "clickable_items": clickable_items,
            "html_url": f"/runs/{slug}/infographic/infographic.html?v={ts_bust}",
            "png_url": f"/runs/{slug}/infographic/infographic.png?v={ts_bust}",
            "pdf_url": f"/runs/{slug}/infographic/infographic.pdf?v={ts_bust}",
            "width_px": build["width_px"],
            "height_px": build["height_px"],
            "figures_count": build["fig_count"],
            "seconds": round(time.time() - t_start, 1),
            "critic_verdict": critic.get("verdict"),
            "critic_score": round(sum(scores) / len(scores), 1) if scores else None,
            "narrative_flow_score": critic.get("narrative_flow_score"),
            "is_text_wall": bool(critic.get("is_text_wall")),
            "word_count": (critic.get("density") or {}).get("word_count", critic.get("word_count")),
            "critic_defects": list(critic.get("defects") or [])[:8],
            "critic_history": critic_history,
            "repaired": repaired,
            "polish_passes": polish_passes,
            "build_report": build.get("report") or [],
        }
        (info_dir / "infographic_meta.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        set_compile_status(False, 5, 5, 100, "Visual Infographic Ready!", title)
        return result
    finally:
        set_compile_status(False, 0, 5, 0, "Idle", "")


def _critic_summary(c: dict[str, Any], stage: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "verdict": c.get("verdict"),
        "is_text_wall": bool(c.get("is_text_wall")),
        "visual_ratio_score": c.get("visual_ratio_score"),
        "scannability_score": c.get("scannability_score"),
        "narrative_flow_score": c.get("narrative_flow_score"),
        "craft_score": c.get("craft_score"),
        "word_count": (c.get("density") or {}).get("word_count", c.get("word_count")),
        "claude_checked": c.get("claude_checked"),
        "defects": list(c.get("defects") or [])[:8],
    }


def compile_infographic_from_bundle(
    bundle_path: Path | str,
    runs_root: Path | None = None,
    lang_label: str = "English",
) -> dict[str, Any]:
    """Convenience E2E entry: run the harness on a deck `bundle.json` (+ its `assets/hero_frames/`)."""
    bp = Path(bundle_path)
    bundle = json.loads(bp.read_text(encoding="utf-8"))
    frames_b64: dict[str, str] = {}
    for fid, rel in (bundle.get("valid_frames") or {}).items():
        fp = bp.parent / str(rel)
        if fp.is_file():
            frames_b64[fid] = base64.b64encode(fp.read_bytes()).decode("ascii")
    return compile_infographic_with_harness(
        pkg_data=bundle,
        frame_images_b64=frames_b64,
        runs_root=runs_root or bp.parent.parent,
        lang_label=lang_label,
    )
