"""Narrative-Linked, Ledger-Grounded Data Charts v2 Compiler (v6.4).

Consumes frozen `runs/<slug>/session/style_spec.json` (`sha256`), optional
`approved_style_kit.json`, `ledger.json`, `visual_facts.json`, and
`video_brief.json` (zero transcript decimation, zero invented numbers or timestamps).

Key v6.4 upgrades:
  - 100% Video-Native HTML+SVG for ALL chart kinds (including `table_card`,
    `payoff_matrix`, `comparison_grid`, and `video_telemetry`) whenever an
    `approved_style_kit` exists, with legacy `_render_table_card_svg()` kept
    strictly as emergency fallback when no style kit exists or HTML+SVG fails.
  - 3 Domain-Generic Semantic Modes driven by `video_brief.json` + `visual_facts.json`:
      * Mode A (`QUANTITATIVE_SERIES`): ledger-verified Vega-Lite / HTML+SVG story
        with `entity_disambiguation`, `real_ending_payoff`, and human-readable numbers.
      * Mode B (`VISUAL_MATRICES_AND_STRUCTURES`): `payoff_matrix`, `comparison_grid`,
        and `table_card` structures extracted from `visual_facts` + `diagram_refs_sheet.jpg`.
      * Mode C (`STORY_AND_PACING_TELEMETRY`): deterministic editing rhythm, audio
        energy/WPM pacing, and act/chapter breakdown from `session.json` (while
        preserving legacy `video_anatomy` T0 fallback when no style kit/brief exists).
  - Editorial human-readable number formatting (`5.18e+14` -> `518 trillion`,
    `2.885e-13` -> `2.89 × 10⁻¹³`) and `>= 24px` header clearance.
"""
from __future__ import annotations

import csv
import hashlib
import html
import inspect
import json
import math
import re
import time
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from studio.claude_sdk_engine import (
    WORKSPACE_ROOT,
    _slugify,
    query_claude_sdk_json,
)
from studio.figure_compiler import (
    FigureCompileError,
    compile_vega_lite,
    measure_text_px,
    pick_high_contrast_mark_color,
    wcag_contrast,
)
from studio.ledger import (
    FRAME_KIND_PRIORITY,
    atomic_write_json,
    build_ledger,
    build_ledger_from_session,
    format_fact_display,
    format_video_clock,
    infer_polarity_dir,
    parse_video_clock,
)
from studio.typst_engine import extract_palette_tokens, rasterize_svg_2x_for_typst
try:
    from studio.typst_harness import set_compile_status
except Exception:  # noqa: BLE001
    def set_compile_status(*_args: Any, **_kwargs: Any) -> None:
        return None


# ==============================================================================
# Strict JSON Schemas (additionalProperties: False, every property in required)
# ==============================================================================

DATA_ROW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "fact_ids", "formula"],
    "properties": {
        "label": {"type": "string"},
        "fact_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "formula": {
            "type": "string",
            "enum": ["", "ratio", "diff", "pct_change", "sum", "delta_from_min"],
        },
    },
}

CHART_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "chart_id",
        "title",
        "subtitle",
        "takeaway",
        "chart_kind",
        "source_quote",
        "vega_lite_json",
        "data_rows",
        "story_step",
        "act_label",
        "key_stat",
        "key_stat_label",
        "narrative_bridge",
        "highlight_label",
    ],
    "properties": {
        "chart_id": {"type": "string"},
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "takeaway": {"type": "string"},
        "chart_kind": {
            "type": "string",
            "enum": [
                "bar",
                "horizontal_bar",
                "diverging_bar",
                "dot_plot",
                "rank_line",
                "line",
                "scatter",
                "grouped_bar",
                "table_card",
                "payoff_matrix",
                "comparison_grid",
                "process_ladder",
                "proportional_ladder",
                "video_telemetry",
            ],
        },
        "source_quote": {"type": "string"},
        "vega_lite_json": {"type": "string"},
        "data_rows": {
            "type": "array",
            "items": DATA_ROW_SCHEMA,
        },
        # --- Narrative story layer ---
        "story_step": {"type": "integer"},
        "act_label": {"type": "string"},
        "key_stat": {"type": "string"},
        "key_stat_label": {"type": "string"},
        "narrative_bridge": {"type": "string"},
        "highlight_label": {"type": "string"},
    },
}

DATA_CHARTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "narrative_arc", "charts"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "narrative_arc": {"type": "string"},
        "charts": {
            "type": "array",
            "items": CHART_ITEM_SCHEMA,
        },
    },
}

CHART_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["vega_lite_json", "repair_note"],
    "properties": {
        "vega_lite_json": {"type": "string"},
        "repair_note": {"type": "string"},
    },
}

CUSTOM_HTML_CHART_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["chart_html", "chart_css"],
    "properties": {
        "chart_html": {"type": "string"},
        "chart_css": {"type": "string"},
    },
}

STRUCTURED_ROW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "value_text", "timestamp", "t_s", "source_shot_id", "fact_ids"],
    "properties": {
        "label": {"type": "string"},
        "value_text": {"type": "string"},
        "timestamp": {"type": "string"},
        "t_s": {"type": "number"},
        "source_shot_id": {"type": "string"},
        "fact_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
}

VISUAL_STRUCTURE_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "chart_id",
        "title",
        "subtitle",
        "takeaway",
        "chart_kind",
        "source_quote",
        "story_step",
        "act_label",
        "key_stat",
        "key_stat_label",
        "narrative_bridge",
        "highlight_label",
        "columns",
        "matrix_rows",
        "data_rows",
    ],
    "properties": {
        "chart_id": {"type": "string"},
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "takeaway": {"type": "string"},
        "chart_kind": {
            "type": "string",
            "enum": [
                "payoff_matrix",
                "comparison_grid",
                "process_ladder",
                "proportional_ladder",
                "table_card",
            ],
        },
        "source_quote": {"type": "string"},
        "story_step": {"type": "integer"},
        "act_label": {"type": "string"},
        "key_stat": {"type": "string"},
        "key_stat_label": {"type": "string"},
        "narrative_bridge": {"type": "string"},
        "highlight_label": {"type": "string"},
        "columns": {
            "type": "array",
            "items": {"type": "string"},
        },
        "matrix_rows": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "data_rows": {
            "type": "array",
            "items": STRUCTURED_ROW_SCHEMA,
        },
    },
}

VISUAL_STRUCTURES_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "narrative_arc", "charts"],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "narrative_arc": {"type": "string"},
        "charts": {
            "type": "array",
            "items": VISUAL_STRUCTURE_ITEM_SCHEMA,
        },
    },
}


# ==============================================================================
# Editorial Number Humanization (ZERO raw `5.18e+14` / `2.885e-13` leaks!)
# ==============================================================================

_SUPERSCRIPT_TRANS = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_SCI_FLOAT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)(?![A-Za-z0-9_])"
)


def _format_decimal_clean(d: Decimal, places: int = 2) -> str:
    q_pat = Decimal("1") if places <= 0 else Decimal("1." + ("0" * places))
    q = d.quantize(q_pat, rounding=ROUND_HALF_UP)
    s = f"{q:f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _humanize_sci_match(match: re.Match[str]) -> str:
    raw_mant = match.group(1)
    try:
        exp = int(match.group(2))
        if abs(exp) > 120:
            return match.group(0)
        d_mant = Decimal(raw_mant)
    except (ValueError, InvalidOperation):
        return match.group(0)

    if d_mant == 0:
        return "0"

    sign = "-" if d_mant < 0 else ""
    abs_mant = abs(d_mant)
    val = abs_mant * (Decimal(10) ** exp)

    # Editorial large-scale words for 1 million .. < 1 quadrillion
    for thresh, word in (
        (Decimal("1e12"), "trillion"),
        (Decimal("1e9"), "billion"),
        (Decimal("1e6"), "million"),
    ):
        if thresh <= val < Decimal("1e15"):
            scaled_str = _format_decimal_clean(val / thresh, places=2)
            return f"{sign}{scaled_str} {word}"

    # Medium values [1, 1e6): plain numbers with commas
    if Decimal("1") <= val < Decimal("1e6"):
        if val >= 1000:
            rounded = _format_decimal_clean(val, places=2)
            if "." in rounded:
                ip, fp = rounded.split(".", 1)
                return f"{sign}{int(ip):,}.{fp}"
            return f"{sign}{int(rounded):,}"
        return f"{sign}{_format_decimal_clean(val, places=2)}"

    # Small decimals [0.001, 1): plain decimal
    if Decimal("0.001") <= val < Decimal("1"):
        s = f"{val.normalize():f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return f"{sign}{s}"

    # Very small (< 0.001) or huge (>= 1e15): M × 10ⁿ with Unicode superscripts
    norm_mant = abs_mant
    norm_exp = exp
    while norm_mant >= 10:
        norm_mant /= 10
        norm_exp += 1
    while 0 < norm_mant < 1:
        norm_mant *= 10
        norm_exp -= 1

    q = norm_mant.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if q >= 10:
        q = Decimal("1.00")
        norm_exp += 1
    q_str = f"{q:f}"
    if "." in q_str:
        q_str = q_str.rstrip("0").rstrip(".")
    sup_exp = str(norm_exp).translate(_SUPERSCRIPT_TRANS)
    if q_str == "1" and "." not in raw_mant:
        return f"{sign}10{sup_exp}"
    return f"{sign}{q_str} × 10{sup_exp}"


_MODE_B_KINDS = (
    "payoff_matrix",
    "comparison_grid",
    "process_ladder",
    "proportional_ladder",
    "table_card",
)

_TEMPLATE_SLOP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\s)HERO\s*[·•|]\s*"),
    re.compile(r"\bKEY\s+STAT\b\s*[·•:\-|]?\s*"),
    re.compile(r"\s*\(\s*click\s+to\s+seek\s*\)", re.IGNORECASE),
    re.compile(r"\bclick\s+to\s+seek\b", re.IGNORECASE),
    re.compile(r"\boutcomes?\s+not\s+legible\b", re.IGNORECASE),
    re.compile(r"\bshort\s+bar\b", re.IGNORECASE),
)


def _strip_template_slop(text: str) -> str:
    """Remove forbidden UI/template slop strings from visible chart text."""
    s = str(text or "")
    if not s:
        return s
    for pat in _TEMPLATE_SLOP_PATTERNS:
        s = pat.sub(" ", s)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def _humanize_display_text(text: str) -> str:
    """Convert raw scientific float notation (`5.18e+14`, `2.885e-13`) into editorial text and strip template slop."""
    s = _strip_template_slop(str(text or ""))
    if not s or ("e" not in s and "E" not in s):
        return s
    return _SCI_FLOAT_RE.sub(_humanize_sci_match, s)


def _humanize_markup_text(markup: str) -> str:
    """Humanize scientific float strings & strip template slop ONLY inside visible HTML/SVG text nodes."""
    if not markup:
        return markup

    style_blocks: list[str] = []

    def _stash_style(m: re.Match[str]) -> str:
        style_blocks.append(m.group(0))
        return f"__VB_STYLE_BLOCK_{len(style_blocks) - 1}__"

    def _clean_node(m: re.Match[str]) -> str:
        raw_txt = m.group(1)
        if not raw_txt.strip():
            return m.group(0)
        lead_ws = raw_txt[: len(raw_txt) - len(raw_txt.lstrip())]
        trail_ws = raw_txt[len(raw_txt.rstrip()) :]
        cleaned = _humanize_display_text(raw_txt)
        return f">{lead_ws}{cleaned}{trail_ws}<"

    safe = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", _stash_style, markup, flags=re.I)
    safe = re.sub(r">([^<]+)<", _clean_node, safe)
    for idx, blk in enumerate(style_blocks):
        safe = safe.replace(f"__VB_STYLE_BLOCK_{idx}__", blk)
    return safe


# ==============================================================================
# Approved Video Style Kit Loader & Custom HTML+SVG Chart Helpers (v6.3)
# ==============================================================================

def _load_optional_approved_style_kit(
    run_dir: Path,
    session_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return frozen `approved_style_kit.json` when available and approved, else None."""
    sdir = Path(session_dir) if session_dir is not None else (run_dir / "session")
    if not sdir.is_dir():
        return None
    try:
        from studio.style_preview_engine import load_approved_style_kit

        kit = load_approved_style_kit(sdir)
        if isinstance(kit, dict) and kit.get("approved"):
            return kit
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        pass

    kit_path = sdir / "approved_style_kit.json"
    if kit_path.is_file():
        try:
            kit = json.loads(kit_path.read_text(encoding="utf-8"))
            if isinstance(kit, dict) and kit.get("approved"):
                return kit
        except (OSError, json.JSONDecodeError):
            return None
    return None


def _resolve_kit_style_ref_sheet(run_dir: Path, session_dir: Path | str | None, kit: dict[str, Any]) -> Path | None:
    """Locate `style_ref_sheet.jpg` (or fallback `diagram_refs_sheet.jpg`) if present."""
    sdir = Path(session_dir) if session_dir is not None else (run_dir / "session")
    candidates: list[Path] = []
    for key in ("style_ref_sheet_rel", "diagram_refs_sheet_rel"):
        rel = str(kit.get(key) or "").strip()
        if rel and not rel.startswith("/") and ".." not in rel:
            candidates.append(run_dir / rel)
            candidates.append(sdir / rel)
    raw_abs = str(kit.get("style_ref_sheet_path") or "").strip()
    if raw_abs:
        candidates.append(Path(raw_abs))
    candidates.append(sdir / "style_ref_sheet.jpg")
    candidates.append(sdir / "diagram_refs_sheet.jpg")
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 256:
                return cand
        except OSError:
            continue
    return None


def _apply_kit_overrides_for_transparent_vl(
    tokens: dict[str, Any],
    fonts: dict[str, str],
    kit: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Adapt chart palette & fonts from approved style kit for transparent Vega-Lite fallback."""
    t_out = dict(tokens)
    f_out = dict(fonts)

    kit_fonts = [str(x).strip() for x in (kit.get("font_families") or []) if isinstance(x, str) and x.strip()]
    if kit_fonts:
        f_out["display"] = kit_fonts[0]
        body_pick = next((x for x in kit_fonts[1:] if "mono" not in x.lower()), kit_fonts[0])
        mono_pick = next((x for x in kit_fonts if "mono" in x.lower()), f_out.get("mono") or "JetBrains Mono")
        f_out["body"] = body_pick
        f_out["mono"] = mono_pick

    kit_hexes = [
        str(c).strip()
        for c in (kit.get("palette_hexes") or [])
        if isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c.strip())
    ]
    if kit_hexes:
        surface = str(t_out.get("surface") or "#ffffff")
        safe_kit = [c for c in kit_hexes if wcag_contrast(c, surface) >= 3.0]
        if safe_kit:
            t_out["metric_surface"] = safe_kit[0]
            t_out["accent_fill"] = safe_kit[0]
            existing_cat = [c for c in (t_out.get("chart_categorical") or []) if c not in safe_kit]
            t_out["chart_categorical"] = (safe_kit + existing_cat)[:6]
            if len(safe_kit) > 1:
                t_out["cool"] = safe_kit[1]
            if len(safe_kit) > 2:
                t_out["warm"] = safe_kit[2]
    return t_out, f_out


def _sanitize_custom_chart_html(raw_html: str, raw_css: str) -> tuple[str, str]:
    """Strip unsafe scripts, event handlers, and external URLs from LLM-authored chart HTML/CSS."""
    clean_html = str(raw_html or "").strip()
    clean_css = str(raw_css or "").strip()
    # Remove script/iframe/object/embed tags
    for tag in ("script", "iframe", "object", "embed", "link"):
        clean_html = re.sub(rf"<{tag}\b[^>]*>[\s\S]*?</{tag}>", "", clean_html, flags=re.I)
        clean_html = re.sub(rf"<{tag}\b[^>]*/?>", "", clean_html, flags=re.I)
    # Remove raw <img> tags and inline JS event handlers
    clean_html = re.sub(r"<img\b[^>]*/?>", "", clean_html, flags=re.I)
    clean_html = re.sub(r"\s+on[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", "", clean_html, flags=re.I)
    clean_html = re.sub(r"javascript\s*:", "", clean_html, flags=re.I)
    # Block external http(s) CSS imports or url(...) fetches
    clean_css = re.sub(r"@import\s+[^;]+;", "", clean_css, flags=re.I)
    clean_css = re.sub(r"url\(\s*['\"]?https?://[^)]+\)", "none", clean_css, flags=re.I)
    return clean_html, clean_css


def _ensure_custom_svg_data_attrs(markup: str, resolved_rows: list[dict[str, Any]]) -> str:
    """Guarantee every bar/point/row mark carries `data-t` and `data-fact-id` for click-to-seek."""
    if not markup or not resolved_rows:
        return markup
    if "data-t=" in markup and "data-fact-id=" in markup:
        return markup

    idx_counter = [0]

    def _inject(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "data-t=" in tag and "data-fact-id=" in tag:
            return tag
        # Skip full-bleed background rects (x="0" y="0" width="760" or width="100%")
        if re.search(r'<rect\b[^>]*width="(?:760|100%)"', tag, re.I):
            return tag
        if idx_counter[0] >= len(resolved_rows):
            return tag
        row = resolved_rows[idx_counter[0]]
        idx_counter[0] += 1
        fid = html.escape(str(row.get("fact_id") or ""), quote=True)
        t_val = f"{float(row.get('t_s', 0.0)):.1f}"
        lbl = html.escape(str(row.get("label") or ""), quote=True)
        add_bits = []
        if "data-fact-id=" not in tag:
            add_bits.append(f'data-fact-id="{fid}"')
        if "data-t=" not in tag:
            add_bits.append(f'data-t="{t_val}"')
        if "data-label=" not in tag:
            add_bits.append(f'data-label="{lbl}"')
        if not add_bits:
            return tag
        extra = " " + " ".join(add_bits)
        if tag.endswith("/>"):
            return tag[:-2] + extra + "/>"
        return tag[:-1] + extra + ">"

    out = re.sub(r"<(?:rect|circle|ellipse)\b[^>]*?/?>", _inject, markup)
    if "data-t=" not in out:
        idx_counter[0] = 0
        out = re.sub(r"<(?:g|tr|path)\b[^>]*>", _inject, out)
    return out


def _extract_standalone_svg_from_html(clean_html: str, combined_css: str) -> str:
    """Extract inline `<svg>...</svg>` from custom chart HTML and embed styles for standalone viewing."""
    m = re.search(r"<svg\b[\s\S]*?</svg>", clean_html, flags=re.I)
    if not m:
        return ""
    svg = m.group(0)
    open_m = re.match(r"<svg\b[^>]*>", svg, flags=re.I)
    if not open_m:
        return svg
    open_tag = open_m.group(0)
    if "xmlns=" not in open_tag:
        open_tag = open_tag[:-1] + ' xmlns="http://www.w3.org/2000/svg">'
    rest = svg[open_m.end() :]
    css_clean = (combined_css or "").replace("]]>", "").strip()
    if css_clean:
        style_block = f"<defs><style><![CDATA[\n{css_clean}\n]]></style></defs>"
        return open_tag + style_block + rest
    return open_tag + rest


def _hex_rel_luminance(hex_color: str) -> float | None:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3 and all(c in "0123456789abcdefABCDEF" for c in s):
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not all(c in "0123456789abcdefABCDEF" for c in s):
        return None
    r, g, b = (int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _infer_kit_polarity(approved_kit: dict[str, Any], style_tokens_css: str) -> str:
    """Detect whether the approved style kit uses a 'dark', 'light', or 'auto' surface polarity."""
    for raw in (
        approved_kit.get("required_polarity"),
        (approved_kit.get("visual_dna") or {}).get("required_polarity")
        if isinstance(approved_kit.get("visual_dna"), dict)
        else None,
        approved_kit.get("polarity"),
    ):
        val = str(raw or "").strip().lower()
        if val in ("dark", "light", "auto"):
            return val

    for var_pat in (
        r"--bg-canvas\s*:\s*(#[0-9a-fA-F]{3,6})",
        r"--vb-bg\s*:\s*(#[0-9a-fA-F]{3,6})",
        r"--surface\s*:\s*(#[0-9a-fA-F]{3,6})",
        r"--bg\s*:\s*(#[0-9a-fA-F]{3,6})",
    ):
        m = re.search(var_pat, style_tokens_css or "", flags=re.I)
        if m:
            raw_hex = m.group(1).lstrip("#")
            if len(raw_hex) == 3:
                raw_hex = "".join(ch * 2 for ch in raw_hex)
            if len(raw_hex) == 6:
                try:
                    r = int(raw_hex[0:2], 16) / 255.0
                    g = int(raw_hex[2:4], 16) / 255.0
                    b = int(raw_hex[4:6], 16) / 255.0
                    gamma_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    if gamma_lum < 0.22:
                        return "dark"
                    if gamma_lum > 0.65:
                        return "light"
                    return "auto"
                except ValueError:
                    pass
    return "auto"


def _run_optional_chart_vision_critic(out_png: Path, chart_id: str) -> list[dict[str, Any]]:
    """Fail-open call to WP1's `dom_physics_kernel.run_vision_pixel_critic` on a rendered chart PNG."""
    try:
        from studio import dom_physics_kernel

        critic_fn = getattr(dom_physics_kernel, "run_vision_pixel_critic", None)
        if not callable(critic_fn) or not out_png.is_file():
            return []

        sig = inspect.signature(critic_fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        passed_images = False
        for img_key in ("image_paths", "images", "png_paths", "paths"):
            if img_key in params:
                kwargs[img_key] = [out_png]
                passed_images = True
                break
        if not passed_images and "targets" in params:
            kwargs["targets"] = [{"id": chart_id, "path": str(out_png)}]
            passed_images = True
        for mode_key in ("mode", "artifact_kind", "kind"):
            if mode_key in params:
                kwargs[mode_key] = "charts"
                break
        for id_key in ("target_ids", "ids", "labels"):
            if id_key in params:
                kwargs[id_key] = [chart_id]
                break
        if "max_targets" in params:
            kwargs["max_targets"] = 1

        if passed_images:
            res = critic_fn(**kwargs)
        else:
            res = critic_fn([out_png])

        if not isinstance(res, dict) or not res.get("ok"):
            return []
        targets = res.get("failing_targets")
        if not isinstance(targets, list):
            return []
        return [t for t in targets if isinstance(t, dict) and (t.get("defect") or t.get("fix"))]
    except Exception:  # noqa: BLE001
        return []


def _render_custom_html_svg_chart(
    chart_item: dict[str, Any],
    resolved_rows: list[dict[str, Any]],
    out_svg: Path,
    out_png: Path,
    out_html: Path,
    approved_kit: dict[str, Any],
    *,
    run_dir: Path,
    session_dir: Path | str | None,
    fonts: dict[str, str],
    polarity_dir: str = "neutral",
) -> dict[str, Any] | None:
    """Author a custom HTML+SVG chart in the approved video style (`claude-sonnet-5-5`, `effort="low"`)
    and render to 2.5× Retina PNG via `render_html_chart_png`. Honors WP1 SVG/DOM violation codes
    and fail-open `run_vision_pixel_critic` with at most 1 targeted repair retry. Returns None on
    unrecoverable DOM/render failure so caller falls back cleanly to transparent Vega-Lite / SVG.
    """
    try:
        from studio.dom_physics_kernel import render_html_chart_png
    except Exception:  # noqa: BLE001
        return None

    style_tokens_css = str(approved_kit.get("style_tokens_css") or "").strip()
    preview_chart_html = str(approved_kit.get("preview_chart_html") or "").strip()
    kit_fonts = [str(f).strip() for f in (approved_kit.get("font_families") or []) if isinstance(f, str) and f.strip()]
    active_families = kit_fonts or list(fonts.values())
    palette_hexes = [str(c).strip() for c in (approved_kit.get("palette_hexes") or []) if isinstance(c, str) and c.strip()]
    style_ref_sheet = _resolve_kit_style_ref_sheet(run_dir, session_dir, approved_kit)
    kit_polarity = _infer_kit_polarity(approved_kit, style_tokens_css)

    rows_payload = [
        {
            "fact_id": r.get("fact_id"),
            "label": _humanize_display_text(str(r.get("label") or "")),
            "value": r.get("value"),
            "display_text": _humanize_display_text(str(r.get("display_text") or "")),
            "unit": r.get("unit"),
            "t_s": round(float(r.get("t_s", 0.0)), 1),
            "timestamp": r.get("timestamp"),
            "polarity_dir": r.get("polarity_dir", polarity_dir),
            "conflict_badge": r.get("conflict_badge"),
        }
        for r in resolved_rows
    ]

    chart_id = str(chart_item.get("chart_id") or out_svg.stem)
    chart_kind = str(chart_item.get("chart_kind") or "bar")
    title_txt = _humanize_display_text(str(chart_item.get("title") or ""))
    subtitle_txt = _humanize_display_text(str(chart_item.get("subtitle") or ""))
    key_stat_txt = _humanize_display_text(str(chart_item.get("key_stat") or ""))
    key_stat_lbl = _humanize_display_text(str(chart_item.get("key_stat_label") or ""))

    extra_structure_block = ""
    cols = chart_item.get("columns")
    mrows = chart_item.get("matrix_rows")
    if isinstance(cols, list) and cols:
        clean_cols = [_humanize_display_text(str(c)) for c in cols]
        clean_mrows = [
            [_humanize_display_text(str(cell)) for cell in row]
            for row in (mrows or [])
            if isinstance(row, list)
        ]
        extra_structure_block = (
            "STRUCTURED TABLE / MATRIX CONTENT (render ALL headers & cells clearly inside the SVG):\n"
            f"- Columns: {json.dumps(clean_cols, ensure_ascii=False)}\n"
            f"- Matrix/Grid Rows: {json.dumps(clean_mrows, ensure_ascii=False)}\n\n"
        )

    kind_guidance = ""
    if chart_kind == "table_card":
        kind_guidance = (
            "- `table_card` LAYOUT: Render an editorial typographic data table/ledger in the video's native material "
            "(cut-paper hairline rules, chalkboard rows, or dark-slate blueprint dividers). Use meaningful domain column headers "
            "<= 22 chars with explicit column gutters >= 28px — NEVER generic `ITEM | VALUE | SOURCE`! Put `data-t` and `data-fact-id` on EVERY `<g>` row.\n"
        )
    elif chart_kind == "payoff_matrix":
        kind_guidance = (
            "- `payoff_matrix` LAYOUT: Render a crisp 2×2 (or N×M) game-theory / decision payoff matrix with distinct row-player "
            "and column-player headers, bold outcome cells, chalk/editorial cell borders, and highlighted equilibrium/key outcome. "
            "Attach `data-t` and `data-fact-id` on row/cell `<g>` or `<rect>` elements.\n"
        )
    elif chart_kind == "comparison_grid":
        kind_guidance = (
            "- `comparison_grid` LAYOUT: Render a crisp multi-column structured comparison grid (cards or aligned columns/rows "
            "comparing strategies, algorithms, concepts, or specs across dimensions) in the video's exact visual craft. "
            "Keep column headers <= 22 chars with >= 28px horizontal gutters. Attach `data-t` and `data-fact-id` on each strategy/row `<g>` or `<rect>`.\n"
        )
    elif chart_kind == "process_ladder":
        kind_guidance = (
            "- `process_ladder` LAYOUT: Render a visual stepped progression, mastery staircase, or connected stage loop "
            "(numbered phase nodes, directional connector arrows/chevrons, clear progression from stage 1 to final mastery/output — "
            "NOT a flat rectangular table!). Attach `data-t` and `data-fact-id` on each stage `<g>`.\n"
        )
    elif chart_kind == "proportional_ladder":
        kind_guidance = (
            "- `proportional_ladder` LAYOUT: Render an order-of-magnitude / proportional visual bar ladder (e.g., 100 ppm vs 10 ppm, "
            "frequency/time scales, or tiered magnitudes) with proportional horizontal SVG bars, crisp ratio callouts, and right-aligned value labels "
            "(NOT a bare text table!). UNIT & SCALE INTEGRITY (CRITICAL): Every plotted bar MUST share the SAME physical unit/scale "
            "(e.g. all in `ppm`, or all in `Hz`). NEVER plot a different-unit constant (like `2.885` from `2.885 × 10⁻¹³ s/s`) as a linear bar "
            "alongside `100 ppm` and `10 ppm` — either express the bar in the same unit (e.g. `1 ppm` for one millionth of the slope) or put the "
            "different-unit constant in the subtitle/callout only! Attach `data-t` and `data-fact-id` on every bar `<g>`.\n"
        )
    elif chart_kind == "video_telemetry":
        kind_guidance = (
            "- `video_telemetry` LAYOUT: Render an editorial pacing/energy/structural telemetry chart (rhythm bars, energy curve, "
            "or act-timeline breakdown) in the video's native material with quiet timestamp labels and `data-t` + `data-fact-id` on every bar/point/segment.\n"
        )

    if kit_polarity == "dark":
        polarity_rule = (
            "8. DARK POLARITY LOCK (CRITICAL): The approved style kit is DARK (`--bg-canvas` is a deep dark surface). "
            "Your chart canvas, cards, pills, and panels MUST use the approved dark surfaces with high-contrast light ink (`L >= 0.85`). "
            "NEVER emit cream, white, parchment, or light-beige cards on a dark-polarity kit!\n"
        )
    elif kit_polarity == "light":
        polarity_rule = (
            "8. LIGHT POLARITY LOCK: Respect the approved light/vellum surface tokens and crisp dark ink faithfully.\n"
        )
    else:
        polarity_rule = (
            "8. POLARITY FIDELITY: Match the exact surface darkness/lightness of `APPROVED STYLE TOKENS CSS` and `APPROVED PREVIEW CHART ANCHOR`.\n"
        )

    base_prompt = (
        f"Author ONE bespoke publication-grade HTML+SVG chart matching the video's approved visual style.\n\n"
        f"CHART BRIEF:\n"
        f"- Title: {title_txt}\n"
        f"- Subtitle: {subtitle_txt}\n"
        f"- Chart kind: {chart_kind}\n"
        f"- Polarity: {polarity_dir} ({'highlight MINIMUM value as winner' if polarity_dir == 'lower_better' else 'highlight key datum'})\n"
        f"- Highlight label: {chart_item.get('highlight_label') or ''}\n"
        f"- Key figure: {key_stat_txt} ({key_stat_lbl})\n\n"
        f"{extra_structure_block}"
        f"EXACT VERIFIED DATA ROWS (plot ONLY these exact values & display_text labels; NEVER invent numbers):\n"
        f"{json.dumps(rows_payload, ensure_ascii=False, indent=2)}\n\n"
        f"APPROVED STYLE TOKENS CSS:\n```css\n{style_tokens_css[:3500]}\n```\n\n"
        f"APPROVED PREVIEW CHART ANCHOR (match this exact visual language, colors, typography, and craft):\n"
        f"```html\n{preview_chart_html[:3500]}\n```\n\n"
        f"LOCAL BUNDLED FONT FAMILIES (use ONLY these): {', '.join(active_families)}\n"
        f"APPROVED PALETTE HEXES: {', '.join(palette_hexes)}\n\n"
        "STRICT RULES:\n"
        "1. Output a self-contained root `<div class=\"vb-chart\">` sized for `760px × 420px` containing a crisp inline "
        "`<svg viewBox=\"0 0 760 420\" width=\"760\" height=\"420\" ...>`.\n"
        "2. HEADER CLEARANCE RULE: Reserve `y=0..84` strictly for title/subtitle/kicker and enforce `>= 24px` vertical clearance "
        "before the plot area, axes, matrix headers, or top bar labels (start plot content at `y >= 108` so title/subtitle NEVER touch or overlap labels!).\n"
        "3. SVG GEOMETRY HYGIENE (ZERO OVERLAPS OR CLIPPING):\n"
        "   - Keep ALL column headers short (`<= 22 chars`) and separate adjacent columns with explicit `x` gutters `>= 28px` "
        "(so headers can NEVER touch or collide like `SLOPSTATUS`!).\n"
        "   - Every rounded pill `<rect rx=\"...\">` enclosing text MUST have `>= 18px` horizontal padding on BOTH left and right "
        "(`rect width >= estimated_text_width + 36`, e.g., `len(text) * font_size * 0.62 + 36`) and keep text centered inside the pill.\n"
        "   - Keep ALL `<text>` elements cleanly inside `[16, 744]` horizontally and `[18, 404]` vertically so zero text clips the SVG edge.\n"
        "4. HUMAN-READABLE NUMBER RULE: NEVER display raw float strings like `5.18e+14`, `1e+10`, `9.19e+09`, or `5e+10` — "
        "always format editorially (`518 trillion`, `10 billion`, `9.19 billion`, `2.89 × 10⁻¹³`).\n"
        "5. ANTI-SAAS & BANNED TEMPLATE STRINGS: Match the video's native material & typography (`style_ref_sheet.jpg` / `diagram_refs_sheet.jpg` + tokens + anchor). "
        "STRICTLY BAN these template/UI strings anywhere in visible text: `HERO`, `HERO ·`, `KEY STAT`, `click to seek`, `(click to seek)`, `outcomes not legible`, `short bar`, "
        "`ITEM | VALUE | SOURCE`, microphone emoji `🎙️`, and monospace timestamp pill badges (`[13:47]`).\n"
        "6. MANDATORY CLICK-TO-SEEK ATTRIBUTES: Put exact `data-t=\"<t_s>\"` and `data-fact-id=\"<fact_id>\"` on EVERY bar, dot, point, stage, cell, or row `<g>` element representing a datum.\n"
        "7. Honor chart semantics: `diverging_bar` draws a zero baseline with signed bars; `rank_line` puts P1 at top; "
        "`dot_plot` uses non-zero range for tight spreads; preserve `M:SS.mmm` lap times and negative deltas verbatim.\n"
        f"{polarity_rule}"
        f"{kind_guidance}"
        "9. ZERO `<script>`, ZERO external `http(s)://` URLs, ZERO `<img>` tags.\n"
    )

    severe_kinds = {
        "TEXT_OVERLAP",
        "BROKEN_SVG",
        "VERTICAL_OVERFLOW",
        "SVG_TEXT_OVERLAP",
        "SVG_HTML_COLLISION",
        "SVG_TEXT_CLIP",
        "TEMPLATE_LEAK",
    }

    system_prompt = (
        "You are a Principal Editorial Data Visualization Designer crafting bespoke inline-SVG charts "
        "in a video's exact visual identity. Never invent numbers, never output raw scientific float strings "
        "(e.g. 5.18e+14), maintain >= 24px header clearance, enforce >= 28px column gutters and >= 18px pill padding, "
        "never emit forbidden template strings (HERO, KEY STAT, click to seek, outcomes not legible, short bar), "
        "respect the kit's dark/light polarity strictly, and always attach exact data-t and data-fact-id attributes."
    )

    last_html = ""
    last_css = ""
    pending_defects: list[str] = []

    best_candidate: dict[str, Any] | None = None
    try:
        # Attempt 0: initial generation; Attempt 1: at most 1 targeted repair if DOM or Vision critic flags a defect
        for attempt in range(2):
            if attempt == 0:
                call_prompt = base_prompt
                call_images = [style_ref_sheet] if style_ref_sheet is not None else None
            else:
                defects_txt = "\n".join(f"- {d}" for d in pending_defects[:8])
                call_prompt = (
                    f"SURGICAL VISUAL REPAIR FOR CHART `{chart_id}` (`{title_txt}`):\n"
                    f"The rendered chart failed automated DOM/SVG geometry or visual inspection with these exact defects:\n"
                    f"{defects_txt}\n\n"
                    f"PREVIOUS HTML:\n```html\n{last_html[:6500]}\n```\n\n"
                    f"PREVIOUS CSS:\n```css\n{last_css[:2500]}\n```\n\n"
                    f"APPROVED STYLE TOKENS CSS:\n```css\n{style_tokens_css[:2000]}\n```\n\n"
                    "FIX REQUIREMENTS:\n"
                    "- Eliminate EVERY listed overlap, collision, pill clip, edge clip, or template-leak string.\n"
                    "- Shorten colliding headers (`<= 22 chars`), widen column `x` gutters (`>= 28px`), and expand rounded pill `<rect>` widths (`>= text_width + 36px`).\n"
                    "- Keep `viewBox=\"0 0 760 420\"`, all verified data values verbatim, exact `data-t` & `data-fact-id` attributes, "
                    "and faithful dark/light polarity.\n"
                    "- Return ONLY the repaired `chart_html` and `chart_css`."
                )
                call_images = [out_png] if out_png.is_file() else ([style_ref_sheet] if style_ref_sheet is not None else None)

            llm_resp = query_claude_sdk_json(
                prompt=call_prompt,
                schema=CUSTOM_HTML_CHART_SCHEMA,
                system_prompt=system_prompt,
                image_files=call_images,
                effort="low",
                model="claude-sonnet-5-5",
                timeout_s=60.0,
            )
            res_obj = llm_resp.get("result") if isinstance(llm_resp, dict) else None
            if not isinstance(res_obj, dict):
                continue
            clean_html, clean_css = _sanitize_custom_chart_html(
                str(res_obj.get("chart_html") or ""),
                str(res_obj.get("chart_css") or ""),
            )
            if "<svg" not in clean_html.lower():
                continue
            clean_html = _humanize_markup_text(clean_html)
            clean_html = _ensure_custom_svg_data_attrs(clean_html, resolved_rows)
            combined_css = "\n".join(part for part in (style_tokens_css, clean_css) if part).strip()
            last_html, last_css = clean_html, clean_css

            render_res = render_html_chart_png(
                chart_html=clean_html,
                style_tokens_css=combined_css,
                out_png=out_png,
                active_families=active_families,
                width_px=760,
                height_px=420,
            )
            if not isinstance(render_res, dict) or render_res.get("ok") is False:
                continue
            if not out_png.is_file() or out_png.stat().st_size < 512:
                continue

            standalone_svg = _extract_standalone_svg_from_html(clean_html, combined_css)
            if not standalone_svg:
                continue

            dom_audit = render_res.get("dom_audit") if isinstance(render_res.get("dom_audit"), dict) else {}
            dom_violations = dom_audit.get("violations") if isinstance(dom_audit.get("violations"), list) else []
            severe_hits = [
                v for v in dom_violations
                if isinstance(v, dict)
                and str(v.get("code") or v.get("kind") or v.get("type") or "").upper() in severe_kinds
            ]
            has_broken_svg = any(
                str(v.get("code") or v.get("kind") or v.get("type") or "").upper() == "BROKEN_SVG"
                for v in severe_hits
            )
            dom_score = float(dom_audit.get("score", 10.0)) if dom_audit else 10.0
            low_score = bool(dom_audit) and dom_score < 7.0

            cand_rank = (0 if has_broken_svg else 1, -len(severe_hits), dom_score)
            if not has_broken_svg and dom_score >= 4.0:
                if best_candidate is None or cand_rank > best_candidate["rank"]:
                    best_candidate = {
                        "rank": cand_rank,
                        "attempt": attempt,
                        "clean_html": clean_html,
                        "combined_css": combined_css,
                        "standalone_svg": standalone_svg,
                        "png_bytes": out_png.read_bytes(),
                        "dom_audit": dom_audit,
                        "passed": not (severe_hits or low_score),
                    }

            defects: list[str] = []
            for v in severe_hits:
                v_code = str(v.get("code") or v.get("kind") or v.get("type") or "").upper()
                defects.append(f"DOM {v_code}: {str(v.get('detail') or v.get('message') or 'geometry defect')}")
            if low_score and not defects:
                defects.append(f"DOM audit score {dom_audit.get('score')} < 7.0")

            # Run fail-open WP1 Vision Pixel Critic only on attempt 0 when DOM passed (at most 1 retry total)
            if attempt == 0 and not defects:
                vision_hits = _run_optional_chart_vision_critic(out_png, chart_id)
                for vh in vision_hits:
                    defect_str = str(vh.get("defect") or "").strip()
                    fix_str = str(vh.get("fix") or "").strip()
                    if defect_str or fix_str:
                        defects.append(f"VISION ({vh.get('severity') or 'defect'}): {defect_str} | Fix: {fix_str}".strip())

            if defects and attempt == 0:
                pending_defects = defects
                continue

            if not (severe_hits or low_score):
                break

        if best_candidate is None:
            return None

        # Restore best video-native HTML+SVG candidate (avoids dropping to legacy cream table_card on minor clip)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(best_candidate["png_bytes"])
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        out_svg.write_text(best_candidate["standalone_svg"], encoding="utf-8")

        html_doc = (
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(str(chart_item.get('title') or 'Chart'))}</title>"
            f"<style>*{{box-sizing:border-box;margin:0;padding:0}}body{{display:grid;place-items:center;min-height:100vh;background:transparent}}\n{best_candidate['combined_css']}\n</style>"
            f"</head><body>{best_candidate['clean_html']}</body></html>"
        )
        out_html.write_text(html_doc, encoding="utf-8")

        return {
            "ok": True,
            "passed": bool(best_candidate["passed"]),
            "compiler": "html_svg",
            "render_kind": "html_svg",
            "fallback_used": False,
            "repaired": bool(best_candidate["attempt"] > 0),
            "svg_path": str(out_svg),
            "png_path": str(out_png),
            "html_path": str(out_html),
            "svg_inline": best_candidate["standalone_svg"],
            "dom_audit": best_candidate["dom_audit"],
            "editorial_tier": None,
            "skip_svg_rasterize": True,
        }
        return None
    except Exception:  # noqa: BLE001
        return None


# ==============================================================================
# Frozen StyleSpec v2 & Ledger v2 Loaders (B10 — No Silent `{}` Fallback!)
# ==============================================================================

def _compute_spec_hash(spec: dict[str, Any]) -> str:
    existing = str(spec.get("spec_hash") or "").strip()
    if existing:
        return existing
    payload = json.dumps(spec, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tokens_from_style_spec_v2(style_spec: dict[str, Any]) -> dict[str, Any]:
    """Convert frozen `StyleSpecV2` (`docs/schemas/style_spec_v2.json`) into chart palette tokens.

    Guarantees that `metric_surface` (chart mark fill/stroke) ALWAYS meets WCAG >= 3.0:1
    against `surface` (never low-contrast yellow in `VIDEO_ENHANCED` or `BRAND_BAND` mode!),
    and `accent` (text links/badges) meets WCAG >= 4.5:1 against `surface`.
    """
    colors = style_spec.get("colors") or {}
    surface = str(colors.get("surface") or "#ffffff")
    ink_surface = str(colors.get("ink_body") or "#1c1917")
    brand_mode = str(colors.get("brand_mode") or "ARCHETYPE_DEFAULT")
    raw_cat = [str(c).strip() for c in (colors.get("chart_categorical") or []) if isinstance(c, str) and c.strip()]
    accent_fill = str(colors.get("accent_fill") or colors.get("accent_text") or "#c95b24")
    accent_text = str(colors.get("accent_text") or accent_fill)

    safe_mark = pick_high_contrast_mark_color(
        surface,
        accent_fill,
        accent_text=accent_text,
        chart_categorical=raw_cat,
        brand_mode=brand_mode,
        min_contrast=3.0,
    )
    safe_accent_text = (
        accent_text
        if accent_text.startswith("#") and wcag_contrast(accent_text, surface) >= 4.5
        else pick_high_contrast_mark_color(
            surface,
            accent_text,
            accent_text=ink_surface,
            chart_categorical=raw_cat,
            brand_mode=brand_mode,
            min_contrast=4.5,
        )
    )
    safe_cat = [c for c in raw_cat if c.startswith("#") and wcag_contrast(c, surface) >= 3.0]
    if not safe_cat:
        safe_cat = [safe_mark, "#3b82a6", "#7a2050", "#0f766e", "#6366f1"]
    cool = str(safe_cat[1] if len(safe_cat) > 1 else colors.get("ink_muted") or "#3b82a6")
    warm = str(safe_cat[2] if len(safe_cat) > 2 else "#9a3412")
    return {
        "bg_canvas": str(colors.get("bg_canvas") or "#f4ece4"),
        "surface": surface,
        "surface_alt": str(colors.get("surface_alt") or "#f1ede8"),
        "dark_panel": str(colors.get("dark_panel") or "#18181b"),
        "ink_surface": ink_surface,
        "ink_muted": str(colors.get("ink_muted") or "#57534e"),
        "ink_dark": str(colors.get("ink_dark") or "#f8f4ed"),
        "line": str(colors.get("line") or "#d6d3d1"),
        "accent": safe_accent_text,
        "accent_fill": safe_mark,
        "metric_surface": safe_mark,
        "brand_mode": brand_mode,
        "warm": warm,
        "cool": cool,
        "chart_grid": str(colors.get("chart_grid") or colors.get("line") or "#cbd5e1"),
        "pos_green": str(colors.get("pos_green") or "#15803d"),
        "neg_red": str(colors.get("neg_red") or "#b91c1c"),
        "chart_categorical": safe_cat,
    }


def _resolve_fonts_from_spec(style_spec: dict[str, Any] | None) -> dict[str, str]:
    raw = (style_spec or {}).get("fonts") or {}
    return {
        "display": str(raw.get("display") or "Noto Serif"),
        "body": str(raw.get("body") or "Switzer"),
        "mono": str(raw.get("mono") or "Geist Mono"),
    }


def _load_frozen_style_and_policy(
    run_dir: Path,
    *,
    style_spec: dict[str, Any] | None = None,
    style_dna: dict[str, Any] | None = None,
    pkg_data: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, str], dict[str, Any]]:
    """Load frozen `runs/<slug>/session/style_spec.json` (`sha256`).

    NEVER silently falls back to `{}` when `runs/<slug>/session/session.json` exists.
    Still supports legacy/backwards-compat calls when no session directory exists.
    Returns `(tokens, fonts, style_meta)`.
    """
    session_dir = run_dir / "session"
    spec_path = session_dir / "style_spec.json"
    session_path = session_dir / "session.json"

    loaded_spec: dict[str, Any] | None = style_spec if isinstance(style_spec, dict) else None
    if loaded_spec is None and spec_path.is_file():
        loaded_spec = json.loads(spec_path.read_text(encoding="utf-8"))

    if loaded_spec is not None and loaded_spec.get("schema_version") == 2:
        tokens = _tokens_from_style_spec_v2(loaded_spec)
        fonts = _resolve_fonts_from_spec(loaded_spec)
        meta = {
            "source": "style_spec_v2",
            "spec_hash": _compute_spec_hash(loaded_spec),
            "archetype_id": str(loaded_spec.get("archetype_id") or ""),
            "data_policy": str(loaded_spec.get("data_policy") or "standard"),
            "polarity": str(loaded_spec.get("polarity") or "light"),
            "chart_grammar": dict(loaded_spec.get("chart_grammar") or {}),
            "theme_family": str(loaded_spec.get("archetype_id") or ""),
        }
        return tokens, fonts, meta

    # Guard B10: If a frozen session exists on disk without `style_spec.json` and no caller override was given,
    # NEVER silently fall back to `{}`!
    if session_path.is_file() and style_dna is None:
        raise FileNotFoundError(
            f"Frozen style_spec.json is required when session exists at {session_dir} "
            "(B10: refusing silent empty-dict style fallback)."
        )

    # Backwards-compat path (no session/ dir, or explicit legacy style_dna)
    dna: dict[str, Any] = {}
    if isinstance(style_dna, dict):
        dna = style_dna
    elif (run_dir / "style_dna.json").is_file():
        try:
            loaded = json.loads((run_dir / "style_dna.json").read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                dna = loaded
        except Exception:
            dna = {}
    elif isinstance(pkg_data, dict) and isinstance(pkg_data.get("style_dna"), dict):
        dna = pkg_data["style_dna"]

    base_tokens = extract_palette_tokens(dna)
    base_tokens.setdefault("pos_green", "#15803d")
    base_tokens.setdefault("neg_red", "#b91c1c")
    base_tokens.setdefault("ink_muted", _mix_hex(base_tokens["ink_surface"], base_tokens["surface"], 0.42))
    base_tokens.setdefault("chart_grid", base_tokens["ink_surface"])
    base_tokens.setdefault("line", _mix_hex(base_tokens["ink_surface"], base_tokens["surface"], 0.78))
    base_tokens.setdefault("accent_fill", base_tokens.get("metric_surface") or base_tokens["accent"])
    base_tokens.setdefault(
        "chart_categorical",
        [base_tokens["accent_fill"], base_tokens["cool"], base_tokens["warm"], "#6366f1", "#0f766e"],
    )
    fonts = _resolve_fonts_from_spec(dna)
    meta = {
        "source": "legacy_style_dna",
        "spec_hash": _compute_spec_hash(dna) if dna else "",
        "archetype_id": str(dna.get("theme_family") or ""),
        "data_policy": str((pkg_data or {}).get("data_policy") or "standard"),
        "polarity": "light",
        "chart_grammar": {},
        "theme_family": str(dna.get("theme_family") or ""),
    }
    return base_tokens, fonts, meta


def _load_or_build_ledger(
    run_dir: Path,
    pkg_data: dict[str, Any] | None = None,
    ledger_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load `runs/<slug>/session/ledger.json`, or build it from `session.json` / `pkg_data`."""
    if isinstance(ledger_override, dict) and ledger_override.get("schema_version") == 2:
        return ledger_override

    session_dir = run_dir / "session"
    ledger_path = session_dir / "ledger.json"
    if ledger_path.is_file():
        return json.loads(ledger_path.read_text(encoding="utf-8"))

    if (session_dir / "session.json").is_file():
        return build_ledger_from_session(session_dir)

    # Backwards-compat in-memory deterministic build from `pkg_data` (no transcript decimation!)
    pkg = pkg_data or {}
    shots = list(pkg.get("shots") or pkg.get("cadre") or [])
    transcript = list(pkg.get("transcript") or [])
    chapters = list(pkg.get("chapters") or pkg.get("capitole") or [])
    skips = list(pkg.get("skips") or [])
    region_map = pkg.get("region_map")
    video = pkg.get("video")
    return build_ledger(
        shots=shots,
        transcript=transcript,
        chapters=chapters,
        skips=skips,
        region_map=region_map,
        video=video,
    )


# ==============================================================================
# Provenance & Jump Resolution (Ledger -> Chart & Per-Datum Rail)
# ==============================================================================

def _frame_kind_badge_prefix(frame_kind: str) -> str:
    return {
        "frame_chart": "▣ Source chart",
        "frame_table": "⊞ Source table",
        "frame_overlay": "◫ Source overlay",
        "frame_stat_card": "▤ Source card",
        "frame_ocr": "▤ Source slide",
        "spoken": "🎙 Spoken",
    }.get(frame_kind, "▤ Source")


def _build_conflict_badge(conflict: dict[str, Any] | None) -> str | None:
    if not isinstance(conflict, dict) or not conflict.get("flag"):
        return None
    spk = str(conflict.get("spoken_text") or conflict.get("spoken_value") or "").strip()
    vis = str(conflict.get("visual_text") or conflict.get("visual_value") or "").strip()
    if spk and vis:
        return f"⚠ Audio {spk} · Slide OCR {vis}"
    return "⚠ Audio / Slide OCR conflict"


def _fact_jump_bundle(fact: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compute `(primary_jump, secondary_jump)` for a single ledger fact."""
    anchors = fact.get("anchors") or {}
    vis = anchors.get("visual")
    spk = anchors.get("spoken")
    pref = str(fact.get("primary_jump_source") or ("visual" if vis else "spoken"))

    if pref == "visual" and isinstance(vis, dict):
        t_s = round(float(vis.get("t_s", 0.0)), 1)
        fkind = str(vis.get("frame_kind") or "frame_ocr")
        tc = format_video_clock(t_s)
        primary = {
            "source": "visual",
            "t_s": t_s,
            "timecode": tc,
            "shot_id": str(vis.get("shot_id") or ""),
            "frame_kind": fkind,
            "bbox": vis.get("bbox"),
            "thumb": vis.get("thumb"),
            "quote": str(spk.get("quote") or "") if isinstance(spk, dict) else "",
            "label": f"{_frame_kind_badge_prefix(fkind)} {tc}",
        }
        secondary = None
        if isinstance(spk, dict):
            st = round(float(spk.get("t_s", 0.0)), 1)
            if abs(t_s - st) > 4.0:
                stc = format_video_clock(st)
                secondary = {
                    "source": "spoken",
                    "t_s": st,
                    "timecode": stc,
                    "quote": str(spk.get("quote") or ""),
                    "speaker": spk.get("speaker"),
                    "label": f"🎙 {stc}",
                }
        return primary, secondary

    if isinstance(spk, dict):
        st = round(float(spk.get("t_s", 0.0)), 1)
        stc = format_video_clock(st)
        primary = {
            "source": "spoken",
            "t_s": st,
            "timecode": stc,
            "shot_id": None,
            "frame_kind": "spoken",
            "bbox": None,
            "thumb": None,
            "quote": str(spk.get("quote") or ""),
            "speaker": spk.get("speaker"),
            "label": f"🎙 Spoken {stc}",
        }
        return primary, None

    return {
        "source": "spoken",
        "t_s": 0.0,
        "timecode": "00:00",
        "shot_id": None,
        "frame_kind": "none",
        "bbox": None,
        "thumb": None,
        "quote": "",
        "label": "00:00",
    }, None


def _compute_formula_value(formula: str, vals: list[float]) -> tuple[float, str | None]:
    clean_vals = [v for v in vals if math.isfinite(v)]
    if not clean_vals:
        return 0.0, None
    f = (formula or "").strip().lower()
    if f == "ratio" and len(clean_vals) >= 2 and clean_vals[0] != 0:
        res = clean_vals[1] / clean_vals[0]
        return (res, "×") if math.isfinite(res) else (clean_vals[0], None)
    if f == "diff" and len(clean_vals) >= 2:
        res = clean_vals[1] - clean_vals[0]
        return (res, None) if math.isfinite(res) else (clean_vals[0], None)
    if f == "pct_change" and len(clean_vals) >= 2 and clean_vals[0] != 0:
        res = ((clean_vals[1] - clean_vals[0]) / abs(clean_vals[0])) * 100.0
        return (res, "%") if math.isfinite(res) else (clean_vals[0], None)
    if f == "sum":
        res = sum(clean_vals)
        return (res, None) if math.isfinite(res) else (clean_vals[0], None)
    if f == "delta_from_min" and len(clean_vals) >= 2:
        res = clean_vals[0] - min(clean_vals)
        return (res, None) if math.isfinite(res) else (clean_vals[0], None)
    return clean_vals[0], None


def resolve_chart_rows_from_ledger(
    raw_rows: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve LLM `data_rows` (`fact_ids` + `formula`) against `ledger.json`.

    Drops any row with unknown/inadmissible `fact_id` when a ledger is active.
    Returns `(resolved_rows, dropped_fact_ids)`.
    """
    facts = (ledger or {}).get("facts") or []
    fact_map: dict[str, dict[str, Any]] = {
        str(f["fact_id"]): f for f in facts if isinstance(f, dict) and f.get("admissible", True)
    }

    resolved: list[dict[str, Any]] = []
    dropped: list[str] = []

    for row in raw_rows or []:
        if not isinstance(row, dict):
            continue
        fids = [str(x).strip() for x in (row.get("fact_ids") or []) if str(x).strip()]
        if fids and ledger is not None:
            missing = [fid for fid in fids if fid not in fact_map]
            if missing:
                dropped.extend(missing)
                continue
            linked = [fact_map[fid] for fid in fids]
            primary_fact = linked[0]
            formula = str(row.get("formula") or "").strip()

            if len(linked) >= 2 and formula:
                val, unit_override = _compute_formula_value(formula, [float(f["value"]) for f in linked])
                unit = unit_override or str(primary_fact.get("unit") or "")
                vfmt = "percent" if unit == "%" else str(primary_fact.get("value_format") or "number")
                disp = _humanize_display_text(
                    format_fact_display(val, unit, vfmt, currency=primary_fact.get("currency"))
                )
            else:
                val = float(primary_fact["value"])
                unit = str(primary_fact.get("unit") or "")
                vfmt = str(primary_fact.get("value_format") or "number")
                disp = _humanize_display_text(
                    str(primary_fact.get("display_text") or format_fact_display(val, unit, vfmt))
                )

            pjump, sjump = _fact_jump_bundle(primary_fact)
            conflict = dict(primary_fact.get("conflict") or {"flag": False, "visual_value": None, "spoken_value": None})
            cbadge = _build_conflict_badge(conflict)
            label = _humanize_display_text(
                str(row.get("label") or primary_fact.get("entity") or primary_fact.get("period") or primary_fact["fact_id"]).strip()
            )
            resolved.append({
                "label": label,
                "fact_id": primary_fact["fact_id"],
                "fact_ids": fids,
                "formula": formula,
                "value": val,
                "unit": unit,
                "display_text": disp,
                "value_format": vfmt,
                "polarity_dir": str(primary_fact.get("polarity_dir") or "neutral"),
                "basis": primary_fact.get("basis"),
                "accounting_basis": primary_fact.get("accounting_basis"),
                "currency": primary_fact.get("currency"),
                "primary_value_source": primary_fact.get("primary_value_source", "spoken"),
                "primary_jump_source": primary_fact.get("primary_jump_source", pjump["source"]),
                "primary_jump": pjump,
                "secondary_jump": sjump,
                "anchors": primary_fact.get("anchors") or {"visual": None, "spoken": None},
                "conflict": conflict,
                "conflict_badge": cbadge,
                "timestamp": pjump["timecode"],
                "t_s": pjump["t_s"],
            })
        elif ledger is None and ("value" in row or "value_text" in row):
            # Direct standalone compile_charts_from_plan call (or Mode B/C visual-structure/telemetry row)
            if "value" in row and row["value"] is not None:
                try:
                    val = float(row["value"])
                except (TypeError, ValueError):
                    continue
            else:
                val = float(len(resolved) + 1)
            unit = str(row.get("unit") or "").strip()
            vfmt = str(row.get("value_format") or ("percent" if unit == "%" else "currency" if unit in ("USD", "EUR", "GBP", "$") else "number"))
            lbl = _humanize_display_text(str(row.get("label") or "").strip())
            t_s = parse_video_clock(row.get("t_s", row.get("timestamp", 0.0)))
            tc = format_video_clock(t_s)
            raw_disp = str(row.get("display_text") or row.get("value_text") or "").strip()
            disp = _humanize_display_text(raw_disp or format_fact_display(val, unit, vfmt))
            pdir = str(row.get("polarity_dir") or infer_polarity_dir(f"{lbl} {unit}", unit, vfmt))
            pjump = row.get("primary_jump") or {
                "source": "spoken",
                "t_s": t_s,
                "timecode": tc,
                "shot_id": None,
                "frame_kind": "spoken",
                "bbox": None,
                "thumb": None,
                "quote": "",
                "label": f"🎙 Spoken {tc}",
            }
            resolved.append({
                "label": lbl,
                "fact_id": str(row.get("fact_id") or f"R{len(resolved) + 1:02d}"),
                "fact_ids": fids or [str(row.get("fact_id") or f"R{len(resolved) + 1:02d}")],
                "formula": str(row.get("formula") or ""),
                "value": val,
                "unit": unit,
                "display_text": disp,
                "value_format": vfmt,
                "polarity_dir": pdir,
                "basis": row.get("basis"),
                "accounting_basis": row.get("accounting_basis"),
                "currency": row.get("currency"),
                "primary_value_source": str(row.get("primary_value_source") or "spoken"),
                "primary_jump_source": str(row.get("primary_jump_source") or pjump.get("source", "spoken")),
                "primary_jump": pjump,
                "secondary_jump": row.get("secondary_jump"),
                "anchors": row.get("anchors") or {"visual": None, "spoken": {"t_s": t_s, "quote": "", "speaker": None}},
                "conflict": row.get("conflict") or {"flag": False, "visual_value": None, "spoken_value": None},
                "conflict_badge": _build_conflict_badge(row.get("conflict")),
                "timestamp": tc,
                "t_s": t_s,
            })
        elif fids:
            dropped.extend(fids)

    return resolved, dropped


def resolve_chart_primary_jump(
    resolved_rows: list[dict[str, Any]],
    hero_label: str | None = None,
) -> dict[str, Any]:
    """Resolve chart-level `primary_jump` per Master Plan v5 §3.3.

    1. Single visual `shot_id` anchoring >= 50% of rows (`frame_chart > frame_table > ...`).
    2. Else hero datum's visual anchor (or highest-priority visual anchor among rows).
    3. Else hero datum's spoken anchor (`🎙 Spoken MM:SS`).
    """
    if not resolved_rows:
        return {
            "source": "spoken",
            "t_s": 0.0,
            "timecode": "00:00",
            "shot_id": None,
            "frame_kind": "none",
            "thumb": None,
            "quote": "",
            "label": "00:00",
        }

    # 1. Visual shot covering >= 50% of rows
    shot_counts: Counter[str] = Counter()
    shot_jumps: dict[str, dict[str, Any]] = {}
    for r in resolved_rows:
        pj = r.get("primary_jump") or {}
        if pj.get("source") == "visual" and pj.get("shot_id"):
            sid = str(pj["shot_id"])
            shot_counts[sid] += 1
            if sid not in shot_jumps or FRAME_KIND_PRIORITY.get(pj.get("frame_kind", "none"), 99) < FRAME_KIND_PRIORITY.get(shot_jumps[sid].get("frame_kind", "none"), 99):
                shot_jumps[sid] = pj

    n_rows = len(resolved_rows)
    majority_shots = [
        (FRAME_KIND_PRIORITY.get(shot_jumps[sid].get("frame_kind", "none"), 99), -cnt, sid)
        for sid, cnt in shot_counts.items()
        if cnt >= max(1, math.ceil(n_rows * 0.5))
    ]
    if majority_shots:
        majority_shots.sort()
        return dict(shot_jumps[majority_shots[0][2]])

    # 2. Hero datum's visual anchor
    hl = (hero_label or "").strip().lower()
    hero_row = None
    if hl:
        for r in resolved_rows:
            if r["label"].strip().lower() == hl or hl in r["label"].strip().lower():
                hero_row = r
                break
    if hero_row and (hero_row.get("primary_jump") or {}).get("source") == "visual":
        return dict(hero_row["primary_jump"])

    # Best-priority visual anchor among all rows
    visual_rows = [
        r for r in resolved_rows if (r.get("primary_jump") or {}).get("source") == "visual"
    ]
    if visual_rows:
        visual_rows.sort(
            key=lambda r: (
                FRAME_KIND_PRIORITY.get(r["primary_jump"].get("frame_kind", "none"), 99),
                r["primary_jump"].get("t_s", 0.0),
            )
        )
        return dict(visual_rows[0]["primary_jump"])

    # 3. Hero datum's spoken anchor (or first row's spoken anchor)
    if hero_row and hero_row.get("primary_jump"):
        return dict(hero_row["primary_jump"])
    return dict(resolved_rows[0]["primary_jump"])


def _infer_chart_polarity(resolved_rows: list[dict[str, Any]], chart_item: dict[str, Any]) -> str:
    """Infer dominant `polarity_dir` for a chart from its resolved rows + title/subtitle."""
    counts = Counter(
        r.get("polarity_dir")
        for r in resolved_rows
        if r.get("polarity_dir") in ("lower_better", "higher_better")
    )
    if counts:
        return counts.most_common(1)[0][0]
    ctx = f"{chart_item.get('title') or ''} {chart_item.get('subtitle') or ''} {chart_item.get('takeaway') or ''}"
    unit = resolved_rows[0].get("unit", "") if resolved_rows else ""
    vfmt = resolved_rows[0].get("value_format", "number") if resolved_rows else "number"
    return infer_polarity_dir(ctx, unit, vfmt)


# ==============================================================================
# Finance Data Policy Guard (Blocks Mixed Units / Bases on One Axis)
# ==============================================================================

def enforce_finance_policy(
    resolved_rows: list[dict[str, Any]],
    data_policy: str,
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Enforce `finance` data policy: never plot mixed `unit`, `basis`, or `accounting_basis` on one axis.

    Returns `(filtered_rows, downgrade_to_table_card, policy_note)`.
    """
    if data_policy != "finance" or len(resolved_rows) < 2:
        return resolved_rows, False, None

    units = {str(r.get("unit") or "").upper() for r in resolved_rows if r.get("unit")}
    bases = {str(r.get("basis") or "").upper() for r in resolved_rows if r.get("basis")}
    accts = {str(r.get("accounting_basis") or "").upper() for r in resolved_rows if r.get("accounting_basis")}

    violations: list[str] = []
    if len(units) > 1:
        violations.append(f"mixed units ({', '.join(sorted(units))})")
    if len(bases) > 1:
        violations.append(f"mixed bases ({', '.join(sorted(bases))})")
    if len(accts) > 1:
        violations.append(f"mixed accounting_basis ({', '.join(sorted(accts))})")

    if not violations:
        return resolved_rows, False, None

    # Group by (unit, basis, accounting_basis) and check if a dominant consistent cohort >=2 exists
    cohorts: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in resolved_rows:
        key = (
            str(r.get("unit") or "").upper(),
            str(r.get("basis") or "").upper(),
            str(r.get("accounting_basis") or "").upper(),
        )
        cohorts.setdefault(key, []).append(r)

    best_cohort = max(cohorts.values(), key=len)
    note = f"Finance policy blocked {'; '.join(violations)} on one axis."
    if len(best_cohort) >= 2 and len(best_cohort) >= len(resolved_rows) - 1:
        return best_cohort, False, note + f" Retained consistent cohort ({len(best_cohort)} rows)."
    # Mixed basis across most rows -> downgrade to explicit `table_card` with labeled basis columns!
    return resolved_rows, True, note + " Downgraded to labeled table_card."


# ==============================================================================
# Vega-Lite Normalization, New Chart Kinds & Editorial Enhancements
# ==============================================================================

_POSITIONAL = ("x", "y")
_HIGHLIGHTABLE_MARKS = {"bar", "point", "circle", "square", "tick"}
_COMPOSITE_KEYS = ("facet", "hconcat", "vconcat", "concat", "repeat")


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = (h or "#000000").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except ValueError:
        return 0, 0, 0


def _mix_hex(a: str, b: str, t: float) -> str:
    ra, ga, ba = _hex_rgb(a)
    rb, gb, bb = _hex_rgb(b)
    return "#{:02x}{:02x}{:02x}".format(
        round(ra + (rb - ra) * t), round(ga + (gb - ga) * t), round(ba + (bb - ba) * t)
    )


def _mark_type(mark: Any) -> str:
    return str(mark.get("type", "")) if isinstance(mark, dict) else str(mark or "")


def _is_composite(spec: dict[str, Any]) -> bool:
    return any(k in spec for k in _COMPOSITE_KEYS)


def _inline_values(spec: dict[str, Any], node: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    for src in (node, spec):
        if not isinstance(src, dict):
            continue
        vals = (src.get("data") or {}).get("values") if isinstance(src.get("data"), dict) else None
        if isinstance(vals, list) and vals and all(isinstance(v, dict) for v in vals):
            return vals
    return []


def _num_values(values: list[dict[str, Any]], field: str | None) -> list[float]:
    out: list[float] = []
    if not field:
        return out
    for row in values:
        try:
            v = float(row.get(field))
        except (TypeError, ValueError):
            continue
        if v == v:
            out.append(v)
    return out


def _view_nodes(spec: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    top_enc = spec.get("encoding") if isinstance(spec.get("encoding"), dict) else {}
    if isinstance(spec.get("layer"), list):
        nodes = []
        for layer in spec["layer"]:
            if isinstance(layer, dict) and "mark" in layer:
                enc = dict(top_enc)
                enc.update(layer.get("encoding") or {})
                nodes.append((layer, enc))
        return nodes
    if "mark" in spec:
        return [(spec, dict(top_enc))]
    return []


def _axis_is_log10_exponent(enc_ch: dict[str, Any], chart_item: dict[str, Any] | None) -> bool:
    blob = " ".join(
        str(x or "")
        for x in (
            enc_ch.get("title"),
            (enc_ch.get("axis") or {}).get("title") if isinstance(enc_ch.get("axis"), dict) else "",
            enc_ch.get("field"),
        )
    ).lower()
    if chart_item:
        units = {
            str(r.get("unit") or "").lower()
            for r in (chart_item.get("data_rows") or [])
            if isinstance(r, dict)
        }
        blob += " " + " ".join(units)
    return bool(re.search(r"log\s*10|log₁₀|\blog10\b|exponent|10\^n|orders? of magnitude", blob))


def _sci_tick_format(vals: list[float], scale_type: str) -> str | None:
    pos = [abs(v) for v in vals if v != 0]
    if not pos:
        return None
    lo, hi = min(pos), max(pos)
    if scale_type in ("log", "symlog"):
        return "~e" if hi / max(lo, 1e-300) >= 1e3 or lo < 1e-3 or hi >= 1e6 else "~g"
    if hi >= 1e6 or lo < 1e-3:
        return "~e"
    return None


def _category_and_value_channels(merged: dict[str, Any]) -> tuple[str | None, str | None]:
    cat_ch = val_ch = None
    for ch in _POSITIONAL:
        enc_ch = merged.get(ch)
        if not isinstance(enc_ch, dict):
            continue
        if enc_ch.get("type") in ("nominal", "ordinal") and enc_ch.get("field"):
            cat_ch = ch
        elif enc_ch.get("type") == "quantitative" and enc_ch.get("field"):
            val_ch = ch
    return cat_ch, val_ch


def _resolve_hero_label(
    values: list[dict[str, Any]],
    cat_field: str,
    val_field: str | None,
    highlight: str,
    polarity_dir: str = "neutral",
) -> str | None:
    """Pick the hero category label — uses `min()` when `polarity_dir == 'lower_better'` (B4!)."""
    labels = [str(r.get(cat_field)) for r in values if r.get(cat_field) is not None]
    if not labels:
        return None
    hl = (highlight or "").strip().lower()
    if hl:
        for lbl in labels:
            if lbl.strip().lower() == hl:
                return lbl
        for lbl in labels:
            if hl in lbl.lower() or lbl.lower() in hl:
                return lbl
    nums = _num_values(values, val_field)
    if nums and len(nums) == len(values):
        if polarity_dir == "lower_better":
            best_i = min(range(len(nums)), key=lambda i: nums[i])
        else:
            best_i = max(range(len(nums)), key=lambda i: nums[i])
        return str(values[best_i].get(cat_field))
    return None


def _apply_editorial_typography(
    spec: dict[str, Any],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
    chart_grammar: dict[str, Any] | None = None,
    *,
    transparent_vl: bool = False,
) -> None:
    f = fonts or {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"}
    cg = chart_grammar or {}
    hero_color = tokens.get("metric_surface") or tokens["accent"]
    raw_br = cg.get("bar_radius", 5)
    bar_radius = int(raw_br) if isinstance(raw_br, (int, float)) else 5
    grid_orient = str(cg.get("grid_orientation") or "").lower()
    try:
        spec["padding"] = (
            max(20, int(spec.get("padding")))
            if isinstance(spec.get("padding"), (int, float))
            else spec.get("padding", 20)
        )
    except (TypeError, ValueError):
        spec["padding"] = 20
    if spec.get("padding") is None:
        spec["padding"] = 20

    cfg = spec.setdefault("config", {})
    cfg.setdefault("font", f["body"])

    axis_cfg = cfg.setdefault("axis", {})
    axis_cfg.setdefault("labelFontSize", 12)
    axis_cfg.setdefault("titleFontSize", 13)
    axis_cfg.setdefault("titleFontWeight", 600)
    axis_cfg.setdefault("labelLimit", 170)
    axis_cfg.setdefault("labelOverlap", True)
    axis_cfg.setdefault("tickSize", 4)

    if transparent_vl:
        axis_cfg["grid"] = False
        cfg.setdefault("axisX", {})["grid"] = False
        cfg.setdefault("axisY", {})["grid"] = False
    elif grid_orient == "horizontal":
        cfg.setdefault("axisX", {}).setdefault("grid", False)
        cfg.setdefault("axisY", {}).setdefault("grid", True)
    elif grid_orient == "vertical":
        cfg.setdefault("axisX", {}).setdefault("grid", True)
        cfg.setdefault("axisY", {}).setdefault("grid", False)

    legend_cfg = cfg.setdefault("legend", {})
    legend_cfg.setdefault("labelFontSize", 12)
    legend_cfg.setdefault("titleFontSize", 13)
    legend_cfg.setdefault("orient", "bottom")

    title_cfg = cfg.setdefault("title", {})
    title_cfg.setdefault("font", f["display"])
    title_cfg.setdefault("fontSize", 15)
    title_cfg.setdefault("anchor", "start")

    text_cfg = cfg.setdefault("text", {})
    text_cfg.setdefault("font", f["mono"])
    text_cfg.setdefault("fontSize", 12)
    text_cfg.setdefault("color", tokens["ink_surface"])

    bar_cfg = cfg.setdefault("bar", {})
    bar_cfg.setdefault("cornerRadiusEnd", bar_radius)
    bar_cfg.setdefault("color", hero_color)

    for mk in ("point", "circle", "line"):
        cfg.setdefault(mk, {}).setdefault("color", hero_color)


def _apply_scientific_ticks(spec: dict[str, Any], chart_item: dict[str, Any] | None) -> None:
    for node, merged in _view_nodes(spec):
        vals_src = _inline_values(spec, node)
        for ch in _POSITIONAL:
            enc_ch = merged.get(ch)
            if not isinstance(enc_ch, dict) or enc_ch.get("type") != "quantitative":
                continue
            if enc_ch.get("axis", {}) is None:
                continue
            axis = dict(enc_ch.get("axis") or {})
            if "format" in axis or "labelExpr" in axis or "format" in enc_ch:
                continue
            scale_type = (
                str((enc_ch.get("scale") or {}).get("type") or "linear")
                if isinstance(enc_ch.get("scale"), dict)
                else "linear"
            )
            vals = _num_values(vals_src, enc_ch.get("field"))
            if (
                scale_type == "linear"
                and vals
                and _axis_is_log10_exponent(enc_ch, chart_item)
                and max(abs(v) for v in vals) <= 40
            ):
                axis["labelExpr"] = "'10^' + datum.label"
                axis.setdefault("tickMinStep", 1)
            else:
                fmt = _sci_tick_format(vals, scale_type)
                if not fmt:
                    continue
                axis["format"] = fmt
                if scale_type in ("log", "symlog"):
                    axis.setdefault("tickCount", 5)
            owner = node if ch in (node.get("encoding") or {}) else spec
            owner.setdefault("encoding", {}).setdefault(ch, dict(enc_ch))["axis"] = axis


def _apply_rank_line_transforms(spec: dict[str, Any], chart_item: dict[str, Any]) -> None:
    """Enforce `scale.reverse: true` (P1 at top!) and `'P' + datum.value` axis formatting on `rank_line`."""
    if str(chart_item.get("chart_kind") or "") != "rank_line":
        return
    for node, merged in _view_nodes(spec):
        y_enc = merged.get("y")
        if not isinstance(y_enc, dict):
            continue
        owner = node if "y" in (node.get("encoding") or {}) else spec
        y_mut = dict(owner.get("encoding", {}).get("y") or y_enc)
        scale = dict(y_mut.get("scale") or {})
        scale["reverse"] = True
        scale.setdefault("domainMin", 1)
        scale.setdefault("zero", False)
        y_mut["scale"] = scale
        axis = dict(y_mut.get("axis") or {})
        axis.setdefault("tickMinStep", 1)
        axis.setdefault("labelExpr", "'P' + datum.value")
        y_mut["axis"] = axis
        owner.setdefault("encoding", {})["y"] = y_mut


def _maybe_upgrade_to_dot_plot(
    spec: dict[str, Any],
    chart_item: dict[str, Any],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
    polarity_dir: str = "neutral",
) -> bool:
    """Upgrade tight-spread (`(max - min) / max < 5%`) single-series bar charts OR explicit `dot_plot`
    specs to a Cleveland dot plot with non-zero scale and auto-delta labels!
    """
    if "layer" in spec or _is_composite(spec):
        return False
    kind = str(chart_item.get("chart_kind") or "")
    mtype = _mark_type(spec.get("mark"))
    enc = spec.get("encoding") or {}
    cat_ch, val_ch = _category_and_value_channels(enc)
    if not cat_ch or not val_ch:
        return False
    values = _inline_values(spec)
    if len(values) < 2:
        return False
    val_field = enc[val_ch]["field"]
    cat_field = enc[cat_ch]["field"]
    nums = _num_values(values, val_field)
    if len(nums) != len(values):
        return False

    lo, hi = min(nums), max(nums)
    tight_spread = lo > 0 and hi > 0 and ((hi - lo) / hi) < 0.05
    if kind != "dot_plot" and not (mtype == "bar" and tight_spread):
        return False

    span = max(hi - lo, abs(hi) * 0.005, 1e-6)
    unit = _short_unit(chart_item)
    hero = _resolve_hero_label(values, cat_field, val_field, str(chart_item.get("highlight_label") or ""), polarity_dir)
    hero_color = tokens.get("metric_surface") or tokens["accent"]
    muted = _mix_hex(tokens.get("cool") or tokens["ink_surface"], tokens["surface"], 0.18)
    mono_font = (fonts or {}).get("mono") or "Geist Mono"

    # Build auto-delta labels when tight spread (<5%)
    best_val = lo if polarity_dir == "lower_better" else hi
    enriched_vals: list[dict[str, Any]] = []
    for row, num in zip(values, nums):
        r = dict(row)
        base_disp = str(r.get("display") or r.get("display_text") or "").strip()
        if not base_disp:
            base_disp = format_fact_display(num, unit, "number")
        if tight_spread and abs(num - best_val) > 1e-9:
            delta = num - best_val
            sign = "+" if delta > 0 else "-"
            d_str = f"{abs(delta):.3f}".rstrip("0").rstrip(".")
            u_suf = unit if unit in ("s", "ms", "%") else (f" {unit}" if unit else "")
            r["__dot_label"] = f"{base_disp} ({sign}{d_str}{u_suf})"
        else:
            r["__dot_label"] = base_disp
        enriched_vals.append(r)

    longest_lbl = max((len(str(r.get("__dot_label") or "")) for r in enriched_vals), default=8)
    plot_extent = float(spec.get("width") or 560) if val_ch == "x" else float(spec.get("height") or 270)
    label_px = longest_lbl * 7.4 + 22.0 if val_ch == "x" else 28.0
    pad_lo = span * 0.25
    dyn_hi_frac = label_px / max(plot_extent - label_px - 80.0, 120.0)
    pad_hi = span * max(0.55 if val_ch == "x" else 0.45, min(1.4, dyn_hi_frac))
    dom_lo = max(0.0, lo - pad_lo) if lo > 0 else (lo - pad_lo)
    dom_hi = hi + pad_hi

    new_val_enc = dict(enc[val_ch])
    new_val_enc["scale"] = {"zero": False, "domain": [dom_lo, dom_hi], "nice": False}

    # Horizontal dot plot (preferred for readability)
    shared_enc = {k: v for k, v in enc.items() if k != "color"}
    shared_enc[val_ch] = new_val_enc

    rule_enc: dict[str, Any] = {val_ch: {"datum": dom_lo}, f"{val_ch}2": {"field": val_field}}
    rule_layer = {
        "mark": {"type": "rule", "strokeWidth": 2, "color": _mix_hex(tokens["ink_surface"], tokens["surface"], 0.65)},
        "encoding": rule_enc,
    }
    point_layer: dict[str, Any] = {
        "mark": {"type": "circle", "size": 130, "opacity": 1.0},
    }
    if hero is not None:
        point_layer["encoding"] = {
            "color": {
                "condition": {"test": f"datum[{json.dumps(cat_field)}] === {json.dumps(hero)}", "value": hero_color},
                "value": muted,
            }
        }
    else:
        point_layer["mark"]["color"] = hero_color

    text_mark: dict[str, Any] = {
        "type": "text",
        "font": mono_font,
        "fontSize": 11,
        "fontWeight": 600,
        "color": tokens["ink_surface"],
    }
    if val_ch == "x":
        text_mark.update({"align": "left", "baseline": "middle", "dx": 9})
    else:
        text_mark.update({"align": "center", "baseline": "bottom", "dy": -9})
    text_layer = {
        "mark": text_mark,
        "encoding": {"text": {"field": "__dot_label", "type": "nominal"}},
    }

    spec["data"] = {"values": enriched_vals}
    spec.pop("mark", None)
    spec["encoding"] = shared_enc
    spec["layer"] = [rule_layer, point_layer, text_layer]
    return True


def _apply_hero_highlight(
    spec: dict[str, Any],
    chart_item: dict[str, Any],
    tokens: dict[str, Any],
    polarity_dir: str = "neutral",
) -> bool:
    """Accent hero mark (using `pos_green`/`neg_red` on `diverging_bar`, `min()` on `lower_better`)."""
    applied = False
    hero_color = tokens.get("metric_surface") or tokens["accent"]
    muted = _mix_hex(tokens.get("cool") or tokens["ink_surface"], tokens["surface"], 0.16)
    pos_green = str(tokens.get("pos_green") or "#15803d")
    neg_red = str(tokens.get("neg_red") or "#b91c1c")
    is_diverging_kind = str(chart_item.get("chart_kind") or "") == "diverging_bar"

    for node, merged in _view_nodes(spec):
        if _mark_type(node.get("mark")) not in _HIGHLIGHTABLE_MARKS or "color" in merged:
            continue
        cat_ch, val_ch = _category_and_value_channels(merged)
        if not cat_ch:
            continue
        values = _inline_values(spec, node)
        cat_field = merged[cat_ch]["field"]
        val_field = merged[val_ch]["field"] if val_ch else None
        if len(values) < 2:
            continue

        nums = _num_values(values, val_field)
        has_neg = bool(nums and min(nums) < 0)
        if (is_diverging_kind or has_neg) and val_field and _mark_type(node.get("mark")) == "bar":
            node.setdefault("encoding", {})["color"] = {
                "condition": {
                    "test": f"datum[{json.dumps(val_field)}] < 0",
                    "value": neg_red,
                },
                "value": pos_green,
            }
            applied = True
            continue

        hero = _resolve_hero_label(
            values, cat_field, val_field, str(chart_item.get("highlight_label") or ""), polarity_dir
        )
        if hero is None:
            continue
        node.setdefault("encoding", {})["color"] = {
            "condition": {
                "test": f"datum[{json.dumps(cat_field)}] === {json.dumps(hero)}",
                "value": hero_color,
            },
            "value": muted,
        }
        applied = True
    return applied


def _short_unit(chart_item: dict[str, Any]) -> str:
    units = {
        str(r.get("unit") or "").strip()
        for r in (chart_item.get("data_rows") or [])
        if isinstance(r, dict)
    }
    units.discard("")
    units.discard("number")
    if len(units) != 1:
        return ""
    u = units.pop()
    if len(u) > 8 or re.search(r"log|exponent|\^", u, re.I):
        return ""
    return u


def _add_direct_annotations(
    spec: dict[str, Any],
    chart_item: dict[str, Any],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
) -> bool:
    """Turn a single-view bar or diverging_bar chart into layered `[bar, zero_rule?, text]` with
    crisp direct value labels — NOW FULLY SUPPORTING NEGATIVE VALUES (`min(nums) < 0`, B4!).
    """
    if "layer" in spec or _is_composite(spec) or _mark_type(spec.get("mark")) != "bar":
        return False
    enc = spec.get("encoding") or {}
    cat_ch, val_ch = _category_and_value_channels(enc)
    if not cat_ch or not val_ch:
        return False
    if isinstance(enc.get("color"), dict) and enc["color"].get("field"):
        return False
    values = _inline_values(spec)
    if not values or len(values) > 10:
        return False
    val_enc = enc[val_ch]
    scale = val_enc.get("scale") if isinstance(val_enc.get("scale"), dict) else {}
    if scale.get("type") not in (None, "linear") or "domain" in scale:
        return False
    val_field = val_enc["field"]
    nums = _num_values(values, val_field)
    if not nums or len(nums) != len(values) or (min(nums) == 0 and max(nums) == 0):
        return False

    cat_field = enc[cat_ch]["field"]
    str_fields = [
        k
        for k, v in values[0].items()
        if k not in (cat_field, val_field)
        and isinstance(v, str)
        and k.lower() in ("display", "display_text", "annotation", "label_text", "value_label", "text")
    ]
    if str_fields:
        text_field = str_fields[0]
        calc = None
        longest = max(len(str(r.get(text_field) or "")) for r in values)
    else:
        if _axis_is_log10_exponent(val_enc, chart_item):
            return False
        unit = _short_unit(chart_item)
        hi_abs = max(abs(v) for v in nums)
        nz = [abs(v) for v in nums if v]
        fmt = "~e" if hi_abs >= 1e6 or (nz and min(nz) < 1e-3) else ",.4~r"
        suffix = f" + ' ' + {json.dumps(unit)}" if unit else ""
        text_field = "__value_label"
        calc = f"format(datum[{json.dumps(val_field)}], '{fmt}'){suffix}"
        longest = max(len(f"{v:,.4g}") for v in nums) + (len(unit) + 1 if unit else 0)

    lo_val = min(nums)
    hi_val = max(nums)
    has_neg = lo_val < 0
    has_pos = hi_val > 0

    plot_extent = float(spec.get("width") or 560) if val_ch == "x" else float(spec.get("height") or 270)
    label_px = longest * 7.8 + 18 if val_ch == "x" else 28.0
    headroom_frac = min(0.75, max(0.18, label_px / max(plot_extent - 140, 120)))

    span = max(hi_val - min(0.0, lo_val), abs(lo_val), abs(hi_val), 1e-9)
    dom_min = (lo_val - span * headroom_frac) if has_neg else 0.0
    dom_max = (hi_val + span * headroom_frac) if has_pos else (0.0 + span * 0.08)

    new_val_enc = dict(val_enc)
    new_val_enc["scale"] = {**scale, "domain": [dom_min, dom_max], "nice": False}

    mono_font = (fonts or {}).get("mono") or "Geist Mono"
    bar_layer: dict[str, Any] = {"mark": spec["mark"]}
    if "color" in enc:
        bar_layer["encoding"] = {"color": enc["color"]}

    layers: list[dict[str, Any]] = [bar_layer]

    # Add full-span zero baseline rule for diverging / signed bar charts (explicitly clear cat_ch so rule spans the whole plot!)
    if has_neg:
        layers.append({
            "data": {"values": [{}]},
            "mark": {"type": "rule", "color": tokens["ink_surface"], "strokeWidth": 1.2, "opacity": 0.65},
            "encoding": {val_ch: {"datum": 0}, cat_ch: None},
        })

    def _make_text_layer(is_negative: bool) -> dict[str, Any]:
        tm: dict[str, Any] = {
            "type": "text",
            "font": mono_font,
            "fontSize": 12,
            "fontWeight": 600,
            "color": tokens["ink_surface"],
        }
        if val_ch == "x":
            if is_negative:
                tm.update({"align": "right", "baseline": "middle", "dx": -7})
            else:
                tm.update({"align": "left", "baseline": "middle", "dx": 7})
        else:
            if is_negative:
                tm.update({"align": "center", "baseline": "top", "dy": 7})
            else:
                tm.update({"align": "center", "baseline": "bottom", "dy": -7})

        tl: dict[str, Any] = {
            "mark": tm,
            "encoding": {"text": {"field": text_field, "type": "nominal"}},
        }
        transforms: list[dict[str, Any]] = []
        if has_neg:
            op = "<" if is_negative else ">="
            transforms.append({"filter": f"datum[{json.dumps(val_field)}] {op} 0"})
        if calc:
            transforms.append({"calculate": calc, "as": text_field})
        if transforms:
            tl["transform"] = transforms
        return tl

    if has_neg:
        if has_pos or any(v >= 0 for v in nums):
            layers.append(_make_text_layer(is_negative=False))
        layers.append(_make_text_layer(is_negative=True))
    else:
        layers.append(_make_text_layer(is_negative=False))

    shared_enc = {k: v for k, v in enc.items() if k != "color"}
    shared_enc[val_ch] = new_val_enc
    spec.pop("mark", None)
    spec["encoding"] = shared_enc
    spec["layer"] = layers
    return True


def _inject_vega_lite_defaults(
    vl_obj: dict[str, Any],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
    chart_grammar: dict[str, Any] | None = None,
    *,
    transparent_vl: bool = False,
) -> dict[str, Any]:
    f = fonts or {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"}
    spec = dict(vl_obj)
    spec.setdefault("$schema", "https://vega.github.io/schema/vega-lite/v5.json")
    if not _is_composite(spec):
        if not spec.get("width"):
            spec["width"] = 560
        if not spec.get("height"):
            spec["height"] = 270
    if transparent_vl:
        spec["background"] = None
    elif spec.get("background") is None:
        spec["background"] = tokens["surface"]
    spec.setdefault("padding", 20)

    cfg = dict(spec.get("config") or {})
    cfg.setdefault("font", f["body"])

    view_cfg = dict(cfg.get("view") or {})
    if transparent_vl:
        view_cfg["stroke"] = None
    else:
        view_cfg.setdefault("stroke", None)
    cfg["view"] = view_cfg

    axis_cfg = dict(cfg.get("axis") or {})
    axis_cfg.setdefault("titlePadding", 16)
    axis_cfg.setdefault("labelPadding", 6)
    axis_cfg.setdefault("labelFont", f["body"])
    axis_cfg.setdefault("titleFont", f["body"])
    axis_cfg.setdefault("labelColor", tokens["ink_surface"])
    axis_cfg.setdefault("titleColor", tokens["ink_surface"])
    if transparent_vl:
        axis_cfg["grid"] = False
    else:
        axis_cfg.setdefault("gridColor", tokens.get("chart_grid") or tokens["ink_surface"])
        axis_cfg.setdefault("gridOpacity", 0.16)
    axis_cfg.setdefault("domainColor", tokens["ink_surface"])
    axis_cfg.setdefault("domainOpacity", 0.35)
    axis_cfg.setdefault("tickColor", tokens["ink_surface"])
    axis_cfg.setdefault("tickOpacity", 0.35)
    cfg["axis"] = axis_cfg

    legend_cfg = dict(cfg.get("legend") or {})
    legend_cfg.setdefault("labelFont", f["body"])
    legend_cfg.setdefault("titleFont", f["body"])
    legend_cfg.setdefault("labelColor", tokens["ink_surface"])
    legend_cfg.setdefault("titleColor", tokens["ink_surface"])
    cfg["legend"] = legend_cfg

    title_cfg = dict(cfg.get("title") or {})
    title_cfg.setdefault("font", f["display"])
    title_cfg.setdefault("color", tokens["ink_surface"])
    cfg["title"] = title_cfg

    if tokens.get("chart_categorical"):
        rng_cfg = dict(cfg.get("range") or {})
        rng_cfg.setdefault("category", list(tokens["chart_categorical"]))
        cfg["range"] = rng_cfg

    spec["config"] = cfg
    _apply_editorial_typography(spec, tokens, f, chart_grammar=chart_grammar, transparent_vl=transparent_vl)
    return spec


def _sanitize_vega_glyphs(obj: Any) -> Any:
    sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    if isinstance(obj, str):
        return re.sub(r"10([⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "10^" + m.group(1).translate(sup_map), obj)
    if isinstance(obj, list):
        return [_sanitize_vega_glyphs(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_vega_glyphs(v) for k, v in obj.items()}
    return obj


def _sync_resolved_rows_into_spec(
    vl_obj: dict[str, Any],
    resolved_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure Vega-Lite `data.values` match the verified `resolved_rows` (never ungrounded LLM numbers)."""
    if not resolved_rows:
        return vl_obj
    spec = json.loads(json.dumps(vl_obj))
    top_data = spec.get("data")
    if not isinstance(top_data, dict) or not isinstance(top_data.get("values"), list):
        return spec

    enc = spec.get("encoding") if isinstance(spec.get("encoding"), dict) else {}
    cat_ch, val_ch = _category_and_value_channels(enc)
    cat_field = enc[cat_ch]["field"] if cat_ch and isinstance(enc.get(cat_ch), dict) else "label"
    val_field = enc[val_ch]["field"] if val_ch and isinstance(enc.get(val_ch), dict) else "value"

    by_label = {r["label"].strip().lower(): r for r in resolved_rows}
    by_fid = {r["fact_id"]: r for r in resolved_rows}
    new_vals: list[dict[str, Any]] = []
    for row in top_data["values"]:
        if not isinstance(row, dict):
            continue
        fid = str(row.get("fact_id") or "").strip()
        lbl = str(row.get("label") if "label" in row else row.get(cat_field, "") or "").strip().lower()
        match = by_fid.get(fid) or by_label.get(lbl)
        if match is not None:
            patched = dict(row)
            if "value" in patched:
                patched["value"] = match["value"]
            if val_field and val_field in patched:
                patched[val_field] = match["value"]
            patched["display"] = match["display_text"]
            patched["fact_id"] = match["fact_id"]
            patched["t_s"] = match["t_s"]
            patched["_fact_id"] = match["fact_id"]
            patched["_t_s"] = match["t_s"]
            new_vals.append(patched)
        else:
            # Drop rows whose explicit fact_id was rejected/unverified; keep multi-series/time-series rows untouched
            if fid:
                continue
            if "label" not in row and cat_field not in row:
                new_vals.append(row)
            elif not by_label:
                new_vals.append(row)

    if new_vals:
        spec["data"]["values"] = new_vals
    return spec


def _enhance_spec(
    vl_obj: dict[str, Any],
    chart_item: dict[str, Any],
    tokens: dict[str, Any],
    tier: int,
    fonts: dict[str, str] | None = None,
    chart_grammar: dict[str, Any] | None = None,
    polarity_dir: str = "neutral",
    *,
    transparent_vl: bool = False,
) -> dict[str, Any]:
    clean_obj = _sanitize_vega_glyphs(json.loads(json.dumps(vl_obj)))
    spec = _inject_vega_lite_defaults(
        clean_obj,
        tokens,
        fonts=fonts,
        chart_grammar=chart_grammar,
        transparent_vl=transparent_vl,
    )
    _apply_rank_line_transforms(spec, chart_item)
    if tier >= 1 and not _is_composite(spec):
        _apply_scientific_ticks(spec, chart_item)
        upgraded = _maybe_upgrade_to_dot_plot(spec, chart_item, tokens, fonts=fonts, polarity_dir=polarity_dir)
        if not upgraded:
            _apply_hero_highlight(spec, chart_item, tokens, polarity_dir=polarity_dir)
    if tier >= 2:
        _add_direct_annotations(spec, chart_item, tokens, fonts=fonts)
    return spec


def _parse_vega_lite_json(raw_json: str) -> dict[str, Any]:
    raw = (raw_json or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw).strip()
    if not raw:
        raise FigureCompileError("VEGA_LITE_ERROR: `vega_lite_json` is empty.")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FigureCompileError(f"VEGA_LITE_ERROR: Invalid JSON ({exc})") from exc
    if not isinstance(obj, dict):
        raise FigureCompileError("VEGA_LITE_ERROR: `vega_lite_json` must decode to a JSON object.")
    return obj


# ==============================================================================
# SVG Mark Tagger (`data-fact-id`, `data-t`) & Graceful `table_card` Fallback
# ==============================================================================

def _tag_svg_marks(svg_text: str, resolved_rows: list[dict[str, Any]]) -> str:
    """Attach `data-fact-id`, `data-t`, and `data-label` to Vega-Lite SVG data marks for click-to-seek."""
    if not svg_text or not resolved_rows:
        return svg_text

    row_iter = list(resolved_rows)
    idx_counter = [0]

    def _inject_attr(match: re.Match[str]) -> str:
        tag = match.group(0)
        if "data-t=" in tag:
            return tag
        # Match by aria-label if present, else sequential order across data marks
        chosen = None
        aria_m = re.search(r'aria-label="([^"]+)"', tag)
        if aria_m:
            aria = aria_m.group(1).lower()
            for r in row_iter:
                if r["label"].lower() in aria:
                    chosen = r
                    break
        if chosen is None and idx_counter[0] < len(row_iter):
            chosen = row_iter[idx_counter[0]]
            idx_counter[0] += 1
        if chosen is None:
            return tag
        fid = html.escape(str(chosen.get("fact_id") or ""), quote=True)
        t_val = f"{float(chosen.get('t_s', 0.0)):.1f}"
        lbl = html.escape(str(chosen.get("label") or ""), quote=True)
        extra = f' data-fact-id="{fid}" data-t="{t_val}" data-label="{lbl}" style="cursor:pointer"'
        if tag.endswith("/>"):
            return tag[:-2] + extra + "/>"
        return tag[:-1] + extra + ">"

    # Vega renders bar/point marks with `aria-roledescription="bar"` or `"circle"` / `"point"`
    tagged = re.sub(
        r'<path\b[^>]*aria-roledescription="(?:bar|circle|point|symbol)"[^>]*?/?>',
        _inject_attr,
        svg_text,
    )
    return tagged


def _build_table_card_payload(
    chart_item: dict[str, Any],
    resolved_rows: list[dict[str, Any]],
    footnote: str = "",
) -> dict[str, Any]:
    """Structured editorial `table_card` payload (replaces legacy `_build_fallback_bar_spec`)."""
    has_basis = any(r.get("basis") or r.get("accounting_basis") for r in resolved_rows)
    columns = ["Item", "Value", "Source"]
    if has_basis:
        columns = ["Item", "Value", "Basis", "Source"]

    rows_out: list[dict[str, Any]] = []
    for r in resolved_rows:
        pj = r.get("primary_jump") or {}
        basis_txt = " · ".join(x for x in (r.get("basis"), r.get("accounting_basis")) if x)
        rows_out.append({
            "fact_id": r.get("fact_id"),
            "label": r.get("label"),
            "display_text": r.get("display_text"),
            "value": r.get("value"),
            "unit": r.get("unit"),
            "basis": basis_txt,
            "source_label": pj.get("label") or r.get("timestamp") or "00:00",
            "t_s": r.get("t_s", 0.0),
            "conflict_badge": r.get("conflict_badge"),
        })
    return {
        "title": str(chart_item.get("title") or "Verified Data Table"),
        "columns": columns,
        "rows": rows_out,
        "footnote": footnote,
    }


def _truncate_svg_text(
    text: str,
    max_px: float,
    font_size: float,
    font_family: str,
    font_weight: str | int = "",
) -> str:
    """Truncate text with ellipsis to fit strictly within `max_px` using PIL glyph widths."""
    s = str(text or "").strip()
    if not s:
        return ""
    try:
        if measure_text_px(s, font_size, font_family, font_weight) <= max_px:
            return s
        lo, hi = 1, len(s)
        best = s[:1] + "…"
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = s[:mid].rstrip() + "…"
            if measure_text_px(cand, font_size, font_family, font_weight) <= max_px:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        return best
    except Exception:
        approx_chars = max(4, int(max_px / max(font_size * 0.62, 4.0)))
        return s if len(s) <= approx_chars else s[: max(1, approx_chars - 1)].rstrip() + "…"


def _render_table_card_svg(
    table_card: dict[str, Any],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
) -> str:
    """Render a crisp, publication-grade standalone SVG table card (zero Vega-Lite dependency, zero overlap)."""
    f = fonts or {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"}
    rows = table_card.get("rows") or []
    cols = table_card.get("columns") or ["Item", "Value", "Source"]
    has_basis = "Basis" in cols

    width = 680 if has_basis else 620
    row_h = 34
    hdr_h = 36
    pad = 18
    foot_h = 26 if table_card.get("footnote") else 10
    height = pad * 2 + hdr_h + max(1, len(rows)) * row_h + foot_h

    bg = html.escape(str(tokens.get("surface") or "#ffffff"))
    alt = html.escape(str(tokens.get("surface_alt") or "#f5f5f4"))
    ink = html.escape(str(tokens.get("ink_surface") or "#1c1917"))
    muted = html.escape(str(tokens.get("ink_muted") or "#57534e"))
    accent = html.escape(str(tokens.get("accent") or tokens.get("metric_surface") or "#c95b24"))
    line = html.escape(str(tokens.get("line") or "#d6d3d1"))
    body_f = html.escape(f["body"])
    mono_f = html.escape(f["mono"])

    # Non-overlapping pixel-budgeted column layout
    x_item = pad + 10
    if has_basis:
        x_val = 368
        x_basis = 450
        x_src = width - pad - 10  # 652
        item_max_px = 192.0   # [28 .. 220]
        val_max_px = 136.0    # [232 .. 368]
        basis_max_px = 120.0  # [390 .. 510]
        src_max_px = 130.0    # [522 .. 652]
    else:
        x_val = 424
        x_basis = 450
        x_src = width - pad - 10  # 592
        item_max_px = 236.0   # [28 .. 264]
        val_max_px = 148.0    # [276 .. 424]
        basis_max_px = 0.0
        src_max_px = 152.0    # [440 .. 592]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(table_card.get("title") or "Data Table")}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="{bg}" stroke="{line}" stroke-width="1"/>',
        f'<rect x="{pad}" y="{pad}" width="{width - 2 * pad}" height="{hdr_h}" rx="4" fill="{alt}"/>',
        f'<text x="{x_item}" y="{pad + 23}" font-family="{body_f}" font-size="11" font-weight="700" fill="{muted}">ITEM</text>',
        f'<text x="{x_val}" y="{pad + 23}" text-anchor="end" font-family="{body_f}" font-size="11" font-weight="700" fill="{muted}">VALUE</text>',
    ]
    if has_basis:
        parts.append(
            f'<text x="{x_basis}" y="{pad + 23}" text-anchor="middle" font-family="{body_f}" font-size="11" font-weight="700" fill="{muted}">BASIS</text>'
        )
    parts.append(
        f'<text x="{x_src}" y="{pad + 23}" text-anchor="end" font-family="{body_f}" font-size="11" font-weight="700" fill="{muted}">SOURCE</text>'
    )

    for idx, r in enumerate(rows):
        y0 = pad + hdr_h + idx * row_h
        ym = y0 + 22
        fid = html.escape(str(r.get("fact_id") or ""), quote=True)
        t_val = f"{float(r.get('t_s', 0.0)):.1f}"
        lbl = html.escape(_truncate_svg_text(str(r.get("label") or ""), item_max_px, 12.0, f["body"]))
        val_txt = html.escape(_truncate_svg_text(str(r.get("display_text") or ""), val_max_px, 12.0, f["mono"], 600))
        src_txt = html.escape(_truncate_svg_text(str(r.get("source_label") or ""), src_max_px, 10.5, f["mono"]))
        parts.append(f'<g data-fact-id="{fid}" data-t="{t_val}" style="cursor:pointer">')
        if idx > 0:
            parts.append(f'<line x1="{pad}" y1="{y0}" x2="{width - pad}" y2="{y0}" stroke="{line}" stroke-opacity="0.55" stroke-width="1"/>')
        parts.append(f'<text x="{x_item}" y="{ym}" font-family="{body_f}" font-size="12" fill="{ink}">{lbl}</text>')
        parts.append(f'<text x="{x_val}" y="{ym}" text-anchor="end" font-family="{mono_f}" font-size="12" font-weight="600" fill="{ink}">{val_txt}</text>')
        if has_basis:
            bt = html.escape(_truncate_svg_text(str(r.get("basis") or "—"), basis_max_px, 11.0, f["body"]))
            parts.append(f'<text x="{x_basis}" y="{ym}" text-anchor="middle" font-family="{body_f}" font-size="11" fill="{muted}">{bt}</text>')
        parts.append(f'<text x="{x_src}" y="{ym}" text-anchor="end" font-family="{mono_f}" font-size="10.5" fill="{accent}">{src_txt}</text>')
        parts.append("</g>")

    if table_card.get("footnote"):
        fn_max_px = float(width - 2 * pad - 12)
        fn = html.escape(_truncate_svg_text(str(table_card["footnote"]), fn_max_px, 10.5, f["body"]))
        parts.append(
            f'<text x="{pad + 4}" y="{height - 10}" font-family="{body_f}" font-size="10.5" fill="{muted}">{fn}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_structured_grid_svg(
    chart_item: dict[str, Any],
    resolved_rows: list[dict[str, Any]],
    tokens: dict[str, Any],
    fonts: dict[str, str] | None = None,
) -> str:
    """Emergency deterministic SVG fallback for `payoff_matrix` / `comparison_grid` when no style kit is active."""
    f = fonts or {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"}
    cols = [str(c).strip() for c in (chart_item.get("columns") or []) if str(c).strip()]
    mrows = [
        [str(cell).strip() for cell in r]
        for r in (chart_item.get("matrix_rows") or [])
        if isinstance(r, list) and r
    ]
    if not cols or not mrows:
        tcard = _build_table_card_payload(chart_item, resolved_rows, footnote="")
        return _render_table_card_svg(tcard, tokens, fonts=fonts)

    n_cols = max(len(cols), max((len(r) for r in mrows), default=1))
    cols = (cols + [""] * n_cols)[:n_cols]
    width = 760
    pad = 24
    title_h = 64
    hdr_h = 38
    row_h = max(44, min(72, int((420 - pad * 2 - title_h - hdr_h) / max(1, len(mrows)))))
    height = max(260, pad * 2 + title_h + hdr_h + len(mrows) * row_h)

    bg = html.escape(str(tokens.get("surface") or "#ffffff"))
    alt = html.escape(str(tokens.get("surface_alt") or "#f5f5f4"))
    ink = html.escape(str(tokens.get("ink_surface") or "#1c1917"))
    muted = html.escape(str(tokens.get("ink_muted") or "#57534e"))
    accent = html.escape(str(tokens.get("accent") or tokens.get("metric_surface") or "#c95b24"))
    line = html.escape(str(tokens.get("line") or "#d6d3d1"))
    disp_f = html.escape(f["display"])
    body_f = html.escape(f["body"])

    inner_w = width - 2 * pad
    col_w = inner_w / max(1, n_cols)
    title_txt = html.escape(_truncate_svg_text(_humanize_display_text(str(chart_item.get("title") or "")), inner_w, 17.0, f["display"], 700))
    sub_txt = html.escape(_truncate_svg_text(_humanize_display_text(str(chart_item.get("subtitle") or "")), inner_w, 11.5, f["body"]))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{title_txt}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="{bg}" stroke="{line}" stroke-width="1"/>',
        f'<text x="{pad}" y="{pad + 18}" font-family="{disp_f}" font-size="17" font-weight="700" fill="{ink}">{title_txt}</text>',
    ]
    if sub_txt:
        parts.append(f'<text x="{pad}" y="{pad + 38}" font-family="{body_f}" font-size="11.5" fill="{muted}">{sub_txt}</text>')

    grid_y0 = pad + title_h
    parts.append(f'<rect x="{pad}" y="{grid_y0}" width="{inner_w}" height="{hdr_h}" rx="4" fill="{alt}"/>')
    for ci, cname in enumerate(cols):
        cx = pad + ci * col_w + 10
        ct = html.escape(_truncate_svg_text(_humanize_display_text(cname), col_w - 20, 11.5, f["body"], 700))
        parts.append(f'<text x="{cx:.1f}" y="{grid_y0 + 24}" font-family="{body_f}" font-size="11.5" font-weight="700" fill="{accent if ci == 0 else ink}">{ct}</text>')

    for ri, mrow in enumerate(mrows):
        ry = grid_y0 + hdr_h + ri * row_h
        anchor_row = resolved_rows[ri % len(resolved_rows)] if resolved_rows else {}
        fid = html.escape(str(anchor_row.get("fact_id") or f"VF_{ri + 1:02d}"), quote=True)
        t_val = f"{float(anchor_row.get('t_s', 0.0)):.1f}"
        parts.append(f'<g data-fact-id="{fid}" data-t="{t_val}" style="cursor:pointer">')
        parts.append(f'<line x1="{pad}" y1="{ry}" x2="{width - pad}" y2="{ry}" stroke="{line}" stroke-opacity="0.7" stroke-width="1"/>')
        padded_cells = (mrow + [""] * n_cols)[:n_cols]
        for ci, cell in enumerate(padded_cells):
            cx = pad + ci * col_w + 10
            if ci > 0:
                parts.append(f'<line x1="{pad + ci * col_w:.1f}" y1="{grid_y0}" x2="{pad + ci * col_w:.1f}" y2="{grid_y0 + hdr_h + len(mrows) * row_h}" stroke="{line}" stroke-opacity="0.45" stroke-width="1"/>')
            txt = html.escape(_truncate_svg_text(_humanize_display_text(cell), col_w - 20, 12.0, f["body"], 600 if ci == 0 else 400))
            parts.append(
                f'<text x="{cx:.1f}" y="{ry + row_h * 0.56:.1f}" font-family="{body_f}" font-size="12" '
                f'font-weight="{"600" if ci == 0 else "400"}" fill="{ink}">{txt}</text>'
            )
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


# ==============================================================================
# Chart Compilation & Surgical Repair (table_card fallback — NO bar fallback!)
# ==============================================================================

def _compile_or_repair_chart(
    chart_item: dict[str, Any],
    resolved_rows: list[dict[str, Any]],
    out_svg: Path,
    tokens: dict[str, Any],
    *,
    max_repair_attempts: int = 1,
    fonts: dict[str, str] | None = None,
    chart_grammar: dict[str, Any] | None = None,
    polarity_dir: str = "neutral",
    force_table_card: bool = False,
    table_card_note: str = "",
    transparent_vl: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Compile a Vega-Lite chart with editorial tiers; 1 surgical repair; graceful `table_card` / structured fallback."""
    cid = str(chart_item.get("chart_id") or out_svg.stem)
    raw_vl = str(chart_item.get("vega_lite_json") or "")
    raw_kind = str(chart_item.get("chart_kind") or "")
    repaired = False
    last_err = ""

    if not force_table_card and raw_kind in ("payoff_matrix", "comparison_grid", "process_ladder", "proportional_ladder"):
        svg_grid = _render_structured_grid_svg(chart_item, resolved_rows, tokens, fonts=fonts)
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        out_svg.write_text(svg_grid, encoding="utf-8")
        return False, {
            "ok": True,
            "passed": True,
            "compiler": raw_kind,
            "render_kind": raw_kind,
            "fallback_used": False,
            "prior_error": None,
            "svg_path": str(out_svg),
            "svg_inline": svg_grid,
            "table_card": None,
            "editorial_tier": None,
        }

    if not force_table_card and raw_kind != "table_card":
        for attempt in range(max_repair_attempts + 1):
            try:
                vl_obj = _parse_vega_lite_json(raw_vl)
                vl_obj = _sync_resolved_rows_into_spec(vl_obj, resolved_rows)
            except FigureCompileError as exc:
                last_err = str(exc)
            else:
                for tier in (2, 1, 0):
                    try:
                        spec = _enhance_spec(
                            vl_obj,
                            {**chart_item, "data_rows": resolved_rows},
                            tokens,
                            tier,
                            fonts=fonts,
                            chart_grammar=chart_grammar,
                            polarity_dir=polarity_dir,
                            transparent_vl=transparent_vl,
                        )
                        report = compile_vega_lite(spec, out_svg, strict=True)
                        # Post-tag SVG marks with data-fact-id and data-t
                        svg_raw = out_svg.read_text(encoding="utf-8")
                        svg_tagged = _tag_svg_marks(svg_raw, resolved_rows)
                        out_svg.write_text(svg_tagged, encoding="utf-8")
                        report["editorial_tier"] = tier
                        report["render_kind"] = "vega_lite"
                        report["transparent_vl"] = bool(transparent_vl)
                        report["svg_inline"] = svg_tagged
                        report["fallback_used"] = False
                        return repaired, report
                    except FigureCompileError as exc:
                        last_err = str(exc)
                        continue
                    except Exception as exc:  # noqa: BLE001
                        last_err = f"{cid}: VEGA_LITE_ERROR enhancement failure ({exc})"

            if attempt >= max_repair_attempts:
                break

            repair_prompt = (
                f"Chart `{cid}` (title: {chart_item.get('title')}, kind: {chart_item.get('chart_kind')}, "
                f"story act: {chart_item.get('act_label')}) failed Vega-Lite compilation / PIL glyph-geometry "
                f"verification with this exact error:\n{last_err}\n\n"
                f"Original Vega-Lite JSON:\n{raw_vl}\n\n"
                f"Palette tokens: surface={tokens['surface']}, ink={tokens['ink_surface']}, "
                f"accent={tokens.get('metric_surface') or tokens['accent']}, "
                f"pos_green={tokens.get('pos_green')}, neg_red={tokens.get('neg_red')}.\n"
                "Fix the exact error (`LABEL_CLIPPED`, `LABEL_OVERLAP`, `VEGA_LITE_ERROR`, or `MARK_MISSING`).\n"
                "- Keep `width: 560, height: 270`, `padding: 20` (or larger if clipped), "
                "`config.axis.titlePadding: 16`, `config.axis.labelPadding: 6`, `background` set to surface.\n"
                "- Shorten axis/text labels, set `labelAngle: 0` or `labelLimit: 140`, or increase domain headroom.\n"
                "- Return ONLY the repaired valid Vega-Lite v5 JSON string in `vega_lite_json`."
            )
            try:
                rep_resp = query_claude_sdk_json(
                    prompt=repair_prompt,
                    schema=CHART_REPAIR_SCHEMA,
                    system_prompt=(
                        "You are a Principal Data Visualization & Vega-Lite Compiler Engineer. "
                        "Fix exact clipping, overlap, or schema errors with minimal surgical changes."
                    ),
                    effort="low",
                    model="claude-sonnet-5-5",
                    timeout_s=60.0,
                )
                raw_vl = str((rep_resp.get("result") or {}).get("vega_lite_json") or raw_vl)
                repaired = True
            except Exception as exc:  # noqa: BLE001
                last_err = f"{last_err}; repair skipped ({exc})"
                break

    # Graceful `table_card` fallback (NO `_build_fallback_bar_spec`!)
    footnote = table_card_note or (
        "Rendered as verified data table after chart layout verification." if last_err else ""
    )
    tcard = _build_table_card_payload(chart_item, resolved_rows, footnote=footnote)
    svg_card = _render_table_card_svg(tcard, tokens, fonts=fonts)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg_card, encoding="utf-8")
    fallback_used = not force_table_card and str(chart_item.get("chart_kind") or "") != "table_card"
    return bool(repaired or fallback_used), {
        "ok": True,
        "passed": True,
        "compiler": "table_card",
        "render_kind": "table_card",
        "fallback_used": fallback_used,
        "prior_error": last_err or None,
        "svg_path": str(out_svg),
        "svg_inline": svg_card,
        "table_card": tcard,
        "editorial_tier": None,
    }


# ==============================================================================
# Deterministic Video Anatomy Chart (Honest T0 Mode)
# ==============================================================================

def build_video_anatomy_chart(
    video_anatomy: list[dict[str, Any]],
    charts_dir: Path,
    slug: str,
    tokens: dict[str, Any],
    fonts: dict[str, str],
    chart_grammar: dict[str, Any] | None = None,
    *,
    rasterize: bool = True,
) -> dict[str, Any] | None:
    """Compile a deterministic, clickable `video_anatomy` Vega-Lite chart for honest T0 mode."""
    if not video_anatomy:
        return None

    rows_vl: list[dict[str, Any]] = []
    data_rows: list[dict[str, Any]] = []
    for idx, ch in enumerate(video_anatomy[:12], start=1):
        name = str(ch.get("chapter") or f"Chapter {idx}").strip()[:28]
        share = float(ch.get("share_pct", 0.0))
        dur_s = float(ch.get("duration_s", 0.0))
        start_s = round(float(ch.get("start_s", 0.0)), 1)
        tc = format_video_clock(start_s)
        dur_lbl = f"{dur_s / 60.0:.1f}m" if dur_s >= 60 else f"{int(round(dur_s))}s"
        disp = f"{share:.1f}% ({dur_lbl})"
        fid = f"ANAT_{idx:02d}"
        rows_vl.append({
            "label": name,
            "value": share,
            "display": disp,
            "fact_id": fid,
            "t_s": start_s,
            "_fact_id": fid,
            "_t_s": start_s,
        })
        pjump = {
            "source": "spoken",
            "t_s": start_s,
            "timecode": tc,
            "shot_id": None,
            "frame_kind": "chapter",
            "thumb": None,
            "quote": name,
            "label": f"▶ {tc}",
        }
        data_rows.append({
            "label": name,
            "fact_id": fid,
            "fact_ids": [fid],
            "formula": "",
            "value": share,
            "unit": "%",
            "display_text": disp,
            "value_format": "percent",
            "polarity_dir": "neutral",
            "primary_jump": pjump,
            "secondary_jump": None,
            "anchors": {"visual": None, "spoken": {"t_s": start_s, "quote": name, "speaker": None}},
            "conflict": {"flag": False, "visual_value": None, "spoken_value": None},
            "conflict_badge": None,
            "timestamp": tc,
            "t_s": start_s,
        })

    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "width": 560,
        "height": max(160, min(360, 38 * len(rows_vl))),
        "padding": 20,
        "background": tokens["surface"],
        "data": {"values": rows_vl},
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {"field": "label", "type": "nominal", "sort": None, "title": None, "axis": {"labelLimit": 180}},
            "x": {"field": "value", "type": "quantitative", "title": "Share of Video Runtime (%)"},
        },
    }

    cid = "video_anatomy"
    out_svg = charts_dir / f"{cid}.svg"
    out_csv = charts_dir / f"{cid}.csv"
    charts_dir.mkdir(parents=True, exist_ok=True)

    longest_ch = max(data_rows, key=lambda r: r["value"])
    chart_item = {
        "chart_id": cid,
        "title": "Video Anatomy — Time Share by Chapter",
        "subtitle": "Deterministic runtime breakdown across video chapters",
        "takeaway": f"'{longest_ch['label']}' accounts for the largest share ({longest_ch['value']:.1f}%) of this video.",
        "chart_kind": "horizontal_bar",
        "vega_lite_json": json.dumps(spec),
        "highlight_label": longest_ch["label"],
        "act_label": "01 · VIDEO ANATOMY",
    }

    _, report = _compile_or_repair_chart(
        chart_item=chart_item,
        resolved_rows=data_rows,
        out_svg=out_svg,
        tokens=tokens,
        max_repair_attempts=0,
        fonts=fonts,
        chart_grammar=chart_grammar,
        polarity_dir="neutral",
    )
    _write_chart_csv(data_rows, out_csv)

    png_name = f"{cid}_2x.png"
    if rasterize:
        try:
            png_map = rasterize_svg_2x_for_typst([out_svg], active_families=list(fonts.values()))
            if out_svg.name in png_map:
                png_name = png_map[out_svg.name].name
        except Exception:
            pass

    ts_bust = int(time.time() * 1000)
    return {
        "chart_id": cid,
        "title": chart_item["title"],
        "subtitle": chart_item["subtitle"],
        "takeaway": chart_item["takeaway"],
        "chart_kind": report.get("render_kind") if report.get("render_kind") == "table_card" else "horizontal_bar",
        "render_kind": report.get("render_kind", "vega_lite"),
        "timestamp": data_rows[0]["timestamp"],
        "timestamp_s": data_rows[0]["t_s"],
        "primary_jump": data_rows[0]["primary_jump"],
        "source_quote": "",
        "svg_url": f"/runs/{slug}/charts/{out_svg.name}?v={ts_bust}",
        "png_url": f"/runs/{slug}/charts/{png_name}?v={ts_bust}",
        "csv_url": f"/runs/{slug}/charts/{out_csv.name}?v={ts_bust}",
        "svg_inline": report.get("svg_inline") or out_svg.read_text(encoding="utf-8"),
        "data_rows": data_rows,
        "table_card": report.get("table_card"),
        "story_step": 1,
        "act_label": "01 · VIDEO ANATOMY",
        "key_stat": f"{longest_ch['value']:.1f}%",
        "key_stat_label": longest_ch["label"][:32],
        "narrative_bridge": "",
        "polarity_dir": "neutral",
        "conflicts": [],
        "compile_ok": bool(report.get("passed", True)),
        "repaired": False,
        "fallback_used": bool(report.get("fallback_used", False)),
        "editorial_tier": report.get("editorial_tier"),
    }


# ==============================================================================
# CSV Export & Story Normalization
# ==============================================================================

def _write_chart_csv(data_rows: list[dict[str, Any]], out_csv: Path) -> list[dict[str, Any]]:
    clean_rows: list[dict[str, Any]] = []
    for row in data_rows or []:
        if not isinstance(row, dict):
            continue
        lbl = str(row.get("label") or "").strip()
        try:
            val: float | int = float(row.get("value", 0.0))
            if val.is_integer():
                val = int(val)
        except (TypeError, ValueError):
            val = 0
        unit = str(row.get("unit") or "").strip()
        ts = str(row.get("timestamp") or format_video_clock(float(row.get("t_s") or 0.0))).strip()
        clean_rows.append({
            "fact_id": str(row.get("fact_id") or ""),
            "label": lbl,
            "value": val,
            "unit": unit,
            "timestamp": ts,
            "source": str((row.get("primary_jump") or {}).get("source") or row.get("primary_jump_source") or "spoken"),
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["fact_id", "label", "value", "unit", "timestamp", "source"])
        writer.writeheader()
        for r in clean_rows:
            writer.writerow(r)
    return clean_rows


def _normalize_act_label(raw: str, step: int, title: str) -> str:
    txt = re.sub(r"\s+", " ", str(raw or "")).strip()
    txt = re.sub(r"^(?:act|step|pas|actul)?\s*\d{1,2}\s*[·.:|\-–—]*\s*", "", txt, flags=re.I)
    if not txt:
        words = re.findall(r"[\w’'-]+", title or "", flags=re.UNICODE)[:3]
        txt = " ".join(words) or "Data Point"
    txt = txt.upper()[:34].strip()
    return f"{step:02d} · {txt}"


def _derive_key_stat(ch: dict[str, Any], polarity_dir: str = "neutral") -> tuple[str, str]:
    rows = [r for r in (ch.get("data_rows") or []) if isinstance(r, dict)]
    parsed: list[tuple[float, str, str, str]] = []
    for r in rows:
        try:
            parsed.append((
                float(r.get("value")),
                str(r.get("unit") or ""),
                str(r.get("label") or ""),
                str(r.get("display_text") or ""),
            ))
        except (TypeError, ValueError):
            continue
    if not parsed:
        return "", ""
    if polarity_dir == "lower_better":
        v, u, lbl, disp = min(parsed, key=lambda n: n[0])
        return _humanize_display_text(disp or format_fact_display(v, u, "number")), lbl[:28]
    if len(parsed) >= 2:
        lo = min(n[0] for n in parsed)
        hi = max(n[0] for n in parsed)
        same_unit = len({n[1] for n in parsed}) == 1 and not re.search(r"log|exponent", parsed[0][1], re.I)
        if same_unit and lo > 0 and hi / lo >= 1.5:
            ratio = hi / lo
            fmt_r = f"{ratio:,.0f}" if ratio >= 10 or abs(ratio - round(ratio)) < 0.05 else f"{ratio:.1f}"
            return f"{fmt_r}×", "spread across the data"
    v, u, lbl, disp = max(parsed, key=lambda n: n[0])
    return _humanize_display_text(disp or format_fact_display(v, u, "number")), lbl[:28]


def _normalize_story(raw_charts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _step(ch: dict[str, Any], i: int) -> tuple[int, int]:
        try:
            return int(ch.get("story_step") or 0) or (i + 1), i
        except (TypeError, ValueError):
            return i + 1, i

    ordered = [
        ch
        for _, ch in sorted(
            ((_step(ch, i), ch) for i, ch in enumerate(raw_charts) if isinstance(ch, dict)),
            key=lambda t: t[0],
        )
    ]
    out: list[dict[str, Any]] = []
    for idx, ch in enumerate(ordered, start=1):
        ch = dict(ch)
        ch["story_step"] = idx
        ch["act_label"] = _normalize_act_label(str(ch.get("act_label") or ""), idx, str(ch.get("title") or ""))
        ch["narrative_bridge"] = re.sub(r"^[↓→\s]+", "", str(ch.get("narrative_bridge") or "")).strip()
        ch["highlight_label"] = str(ch.get("highlight_label") or "").strip()
        out.append(ch)
    return out


# ==============================================================================
# Ledger-Grounded Prompt Builder (ZERO Transcript Decimation!)
# ==============================================================================

def _format_ledger_context(
    ledger: dict[str, Any],
    chapters: list[dict[str, Any]],
    *,
    video_brief: dict[str, Any] | None = None,
    visual_facts: dict[str, Any] | None = None,
) -> str:
    """Format verified LedgerV2 facts + chapter outline + v6.4 brief/visual context for the LLM."""
    parts: list[str] = []

    if chapters:
        ch_lines = []
        for idx, ch in enumerate(chapters, start=1):
            if not isinstance(ch, dict) or ch.get("is_ad") is True or ch.get("selected") is False:
                continue
            title = str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}").strip()
            s = format_video_clock(parse_video_clock(ch.get("start_s", 0.0)))
            e = format_video_clock(parse_video_clock(ch.get("end_s", 0.0)))
            ch_lines.append(f"- Ch {idx} [{s}-{e}]: {title}")
        if ch_lines:
            parts.append("<video_chapters>\n" + "\n".join(ch_lines) + "\n</video_chapters>")

    if isinstance(video_brief, dict) and video_brief:
        vb_lines: list[str] = []
        if video_brief.get("domain_kind"):
            vb_lines.append(f"- domain_kind: {video_brief['domain_kind']}")
        if video_brief.get("core_thesis"):
            vb_lines.append(f"- core_thesis: {video_brief['core_thesis']}")
        spine = video_brief.get("narrative_spine") or {}
        if isinstance(spine, dict):
            if spine.get("hook"):
                vb_lines.append(f"- hook: {spine['hook']}")
            if spine.get("real_ending_payoff"):
                vb_lines.append(f"- real_ending_payoff: {spine['real_ending_payoff']}")
        disambig = [str(x).strip() for x in (video_brief.get("entity_disambiguation") or []) if str(x).strip()]
        if disambig:
            vb_lines.append("- entity_disambiguation:")
            for note in disambig[:8]:
                vb_lines.append(f"  * {note}")
        recs = video_brief.get("recommended_visuals") or []
        if isinstance(recs, list) and recs:
            vb_lines.append("- recommended_visuals:")
            for rv in recs[:4]:
                if isinstance(rv, dict):
                    vb_lines.append(
                        f"  * {rv.get('title', '')} [{rv.get('visual_mode', '')}] "
                        f"facts={rv.get('fact_ids', [])} shots={rv.get('source_shot_ids', [])}: {rv.get('why_substantive', '')}"
                    )
        if vb_lines:
            parts.append("<video_brief>\n" + "\n".join(vb_lines) + "\n</video_brief>")

    vf_summary = str((visual_facts or {}).get("summary_text") or "").strip()
    if vf_summary:
        parts.append("<visual_facts_summary>\n" + vf_summary[:4500] + "\n</visual_facts_summary>")

    fact_lines: list[str] = []
    for f in ledger.get("facts") or []:
        if not isinstance(f, dict) or not f.get("admissible", True):
            continue
        fid = f["fact_id"]
        disp = _humanize_display_text(str(f.get("display_text") or str(f.get("value"))))
        ent = f.get("entity") or ""
        per = f.get("period") or ""
        basis = " ".join(x for x in (f.get("basis"), f.get("accounting_basis")) if x)
        pdir = f.get("polarity_dir", "neutral")
        pjump, _ = _fact_jump_bundle(f)
        cbadge = _build_conflict_badge(f.get("conflict"))
        meta_bits = [
            f"val={_humanize_display_text(str(f['value']))}",
            f"unit={f.get('unit')}",
            f"fmt={f.get('value_format')}",
            f"polarity={pdir}",
        ]
        if basis:
            meta_bits.append(f"basis={basis}")
        if cbadge:
            meta_bits.append(cbadge)
        quote = (f.get("anchors") or {}).get("spoken", {})
        qtxt = f' | "{_humanize_display_text(str(quote["quote"])[:110])}"' if isinstance(quote, dict) and quote.get("quote") else ""
        fact_lines.append(
            f"- {fid}: {disp} | entity={ent!r} | period={per!r} | {pjump['label']} | ({', '.join(meta_bits)}){qtxt}"
        )

    parts.append("<verified_data_ledger>\n" + "\n".join(fact_lines) + "\n</verified_data_ledger>")
    return "\n\n".join(parts)


def _build_charts_synthesis_prompt(
    vid_name: str,
    lang_label: str,
    tokens: dict[str, Any],
    context_block: str,
    fonts: dict[str, str],
    data_policy: str = "standard",
    target_chart_count: str = "3-5",
    *,
    video_brief: dict[str, Any] | None = None,
) -> str:
    hero_color = tokens.get("metric_surface") or tokens["accent"]
    finance_rules = ""
    if data_policy == "finance":
        finance_rules = (
            "FINANCE DATA POLICY (STRICT):\n"
            "- NEVER mix different units (USD vs %), different bases (YoY vs QoQ), or different accounting bases "
            "(GAAP vs Non-GAAP) on the same quantitative axis.\n"
            "- For signed positive/negative metrics (losses, negative margins, deltas), use `chart_kind: \"diverging_bar\"`.\n\n"
        )
    ending_payoff = ""
    if isinstance(video_brief, dict):
        ending_payoff = str((video_brief.get("narrative_spine") or {}).get("real_ending_payoff") or "").strip()
    payoff_rule = (
        f"- ENDING PAYOFF REQUIREMENT: Connect the final chart's takeaway and narrative_bridge directly to the video's "
        f"real conclusion/payoff: \"{ending_payoff}\" (never leave the reader hanging in an intermediate chapter).\n"
        if ending_payoff
        else "- ENDING PAYOFF REQUIREMENT: Connect the final chart's takeaway to the video's real experimental/story conclusion.\n"
    )
    return (
        f"You are building a ledger-verified narrative DATA STORY for the video: \"{vid_name}\".\n"
        f"Write all human-readable titles, subtitles, takeaways, act labels, bridges, and labels in: {lang_label}.\n\n"
        f"TASK — BUILD {target_chart_count} SEQUENTIAL CHARTS STRICTLY FROM `<verified_data_ledger>`:\n"
        "- NEVER invent numbers, extrapolate, or guess timestamps!\n"
        "- In every chart's `data_rows`, reference exact `fact_ids` from `<verified_data_ledger>` (e.g. `[\"F003\"]`) "
        "and optional `formula` (`\"\"` for direct fact, or `\"ratio\"`/`\"diff\"`/`\"pct_change\"`/`\"sum\"`). "
        "Python resolves exact numeric values and video jump anchors directly from `ledger.json` and drops any unverified `fact_id`.\n"
        "- ENTITY DISAMBIGUATION (CRITICAL): NEVER plot rounded vs exact mentions of the SAME entity as separate bars "
        "(for example, never compare `4,000 m` rounded hook mention vs `4,326 m` exact elevation on the same mountain!). "
        "Follow any notes in `<video_brief>` `entity_disambiguation` strictly.\n"
        f"{payoff_rule}"
        "- HUMAN-READABLE NUMBERS: NEVER write raw scientific `e+NN` or `e-NN` float strings in titles, "
        "subtitles, takeaways, key_stats, or labels — always format editorially (`518 trillion`, `10 billion`, `2.89 × 10⁻¹³`).\n"
        "- Respect `polarity_dir`: when `polarity_dir == \"lower_better\"` (pit stops, lap times, latency, churn, rank `P1`), "
        "highlight the MINIMUM/BEST value as `highlight_label` and `key_stat`!\n\n"
        f"{finance_rules}"
        "SUPPORTED CHART KINDS:\n"
        "- `bar`, `horizontal_bar`: standard categorical comparisons.\n"
        "- `diverging_bar`: MUST use whenever values include negative numbers (e.g. `-$4.3M`, `−14.2%`).\n"
        "- `dot_plot`: MUST use for tight margins where `(max - min) / max < 5%` (e.g. F1 lap times or pit stops).\n"
        "- `rank_line`: MUST use for race/leaderboard positions (`P1`, `P2`, ...); Python reverses the y-axis so `P1` is at top.\n"
        "- `line`, `scatter`, `grouped_bar`, `table_card`.\n\n"
        "VEGA-LITE v5 RULES:\n"
        f"- Palette tokens: surface=\"{tokens['surface']}\", ink=\"{tokens['ink_surface']}\", "
        f"accent=\"{hero_color}\", pos_green=\"{tokens.get('pos_green')}\", neg_red=\"{tokens.get('neg_red')}\".\n"
        f"- Fonts: body=\"{fonts['body']}\", mono=\"{fonts['mono']}\", display=\"{fonts['display']}\".\n"
        "- Include inline `data.values` with `{label, value, display, fact_id}` matching the referenced `fact_ids`.\n"
        "- Keep category labels <= 22 chars; ZERO overlapping or clipped labels.\n\n"
        f"{context_block}\n"
    )


# ==============================================================================
# Key Figures Builder (T1) & v6.4 Visual Intel / Semantic Modes (A, B, C)
# ==============================================================================

def _build_key_figures_panel(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    panel: list[dict[str, Any]] = []
    for f in ledger.get("facts") or []:
        if not isinstance(f, dict) or not f.get("admissible", True):
            continue
        pjump, sjump = _fact_jump_bundle(f)
        panel.append({
            "fact_id": f["fact_id"],
            "entity": f.get("entity") or "",
            "period": f.get("period") or "",
            "display_text": _humanize_display_text(str(f.get("display_text") or str(f.get("value")))),
            "value": f["value"],
            "unit": f.get("unit") or "",
            "value_format": f.get("value_format") or "number",
            "polarity_dir": f.get("polarity_dir") or "neutral",
            "basis": f.get("basis"),
            "accounting_basis": f.get("accounting_basis"),
            "primary_value_source": f.get("primary_value_source", "spoken"),
            "primary_jump_source": f.get("primary_jump_source", pjump["source"]),
            "primary_jump": pjump,
            "secondary_jump": sjump,
            "anchors": f.get("anchors") or {"visual": None, "spoken": None},
            "conflict": f.get("conflict") or {"flag": False, "visual_value": None, "spoken_value": None},
            "conflict_badge": _build_conflict_badge(f.get("conflict")),
        })
    return panel


def _load_or_build_v64_context(
    sdir_path: Path | None,
    *,
    sess: dict[str, Any] | None = None,
    ledger: dict[str, Any] | None = None,
    selected_chapters: list[Any] | None = None,
    has_style_kit: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fail-open loader/builder for WP1 `visual_facts.json` and `video_brief.json`.

    Never makes unprompted LLM calls on minimal unit-test stub sessions without
    frames/transcript/style-kit so legacy regression tests remain 0-overhead.
    """
    if sdir_path is None or not sdir_path.is_dir():
        return None, None

    visual_facts: dict[str, Any] | None = None
    try:
        from studio.visual_intel import extract_visual_facts, load_visual_facts

        visual_facts = load_visual_facts(sdir_path)
        if visual_facts is None:
            has_diag_inputs = (sdir_path / "diagram_refs.json").is_file() or (
                (sdir_path / "frames").is_dir() and any((sdir_path / "frames").iterdir())
            )
            if has_diag_inputs:
                visual_facts = extract_visual_facts(sdir_path)
    except Exception:  # noqa: BLE001
        visual_facts = None

    video_brief: dict[str, Any] | None = None
    try:
        from studio.video_brief import build_video_brief, load_video_brief

        video_brief = load_video_brief(sdir_path)
        if video_brief is None:
            tier = str((ledger or {}).get("tier") or "T0")
            has_real_transcript = bool((sess or {}).get("transcript"))
            has_real_shots = bool((sess or {}).get("shots"))
            if has_style_kit or (tier != "T0" and (has_real_transcript or has_real_shots)):
                video_brief = build_video_brief(
                    sdir_path,
                    ledger=ledger,
                    visual_facts=visual_facts,
                    selected_chapters=selected_chapters,
                )
    except Exception:  # noqa: BLE001
        video_brief = None

    return visual_facts, video_brief


def _resolve_diagram_refs_sheet(
    run_dir: Path,
    session_dir: Path | str | None,
    kit: dict[str, Any] | None = None,
) -> Path | None:
    sdir = Path(session_dir) if session_dir is not None else (run_dir / "session")
    candidates: list[Path] = []
    if isinstance(kit, dict):
        rel = str(kit.get("diagram_refs_sheet_rel") or "").strip()
        if rel and not rel.startswith("/") and ".." not in rel:
            candidates.append(run_dir / rel)
            candidates.append(sdir / rel)
    candidates.append(sdir / "diagram_refs_sheet.jpg")
    for cand in candidates:
        try:
            if cand.is_file() and cand.stat().st_size > 256:
                return cand
        except OSError:
            continue
    return None


def _extract_numeric_hint(text: str, default: float) -> float:
    m = re.search(r"[-+]?\d+(?:[.,]\d+)?", str(text or ""))
    if not m:
        return default
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return default


def _normalize_mode_b_plan(
    raw_plan: dict[str, Any],
    visual_facts: dict[str, Any] | None,
    chapters: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
    vid_name: str,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """Anchor Mode B visual matrices/grids to verified `visual_facts` shot timestamps & ledger facts."""
    vf_items = [it for it in ((visual_facts or {}).get("frames") or (visual_facts or {}).get("items") or []) if isinstance(it, dict)]
    vf_by_shot = {str(it.get("shot_id") or "").strip(): it for it in vf_items if it.get("shot_id")}
    ledger_facts = {
        str(f["fact_id"]): f
        for f in ((ledger or {}).get("facts") or [])
        if isinstance(f, dict) and f.get("admissible", True)
    }

    default_t_s = 0.0
    default_shot_id = ""
    if vf_items:
        default_t_s = float(vf_items[0].get("t_s") or 0.0)
        default_shot_id = str(vf_items[0].get("shot_id") or "")
    elif chapters:
        default_t_s = float(parse_video_clock(chapters[0].get("start_s", 0.0)))

    charts_out: list[dict[str, Any]] = []
    for idx, ch in enumerate(list(raw_plan.get("charts") or [])[:3], start=1):
        if not isinstance(ch, dict):
            continue
        kind = str(ch.get("chart_kind") or "comparison_grid").strip()
        if kind not in _MODE_B_KINDS:
            kind = "comparison_grid"

        cols = [_humanize_display_text(str(c).strip()) for c in (ch.get("columns") or []) if str(c).strip()]
        mrows = [
            [_humanize_display_text(str(cell).strip()) for cell in r]
            for r in (ch.get("matrix_rows") or [])
            if isinstance(r, list) and any(str(x).strip() for x in r)
        ]

        norm_rows: list[dict[str, Any]] = []
        raw_rows = list(ch.get("data_rows") or [])
        if not raw_rows and mrows:
            # Synthesize clickable rows from matrix_rows so click-to-seek & CSV never lack rows
            for ri, mr in enumerate(mrows[:6], start=1):
                raw_rows.append({
                    "label": str(mr[0]) if mr else f"Row {ri}",
                    "value_text": " | ".join(str(x) for x in mr[1:]) if len(mr) > 1 else str(mr[0]),
                    "timestamp": format_video_clock(default_t_s),
                    "t_s": default_t_s,
                    "source_shot_id": default_shot_id,
                    "fact_ids": [],
                })

        for r_idx, row in enumerate(raw_rows[:12], start=1):
            if not isinstance(row, dict):
                continue
            sid = str(row.get("source_shot_id") or "").strip()
            vf_hit = vf_by_shot.get(sid)
            fids = [str(fid).strip() for fid in (row.get("fact_ids") or []) if str(fid).strip() in ledger_facts]

            if vf_hit is not None:
                t_s = round(float(vf_hit.get("t_s") or 0.0), 1)
                tc = str(vf_hit.get("timecode") or format_video_clock(t_s))
                fkind = "frame_table" if vf_hit.get("visual_kind") in ("payoff_matrix", "data_table") else "frame_overlay"
                pjump = {
                    "source": "visual",
                    "t_s": t_s,
                    "timecode": tc,
                    "shot_id": sid,
                    "frame_kind": fkind,
                    "bbox": None,
                    "thumb": None,
                    "quote": str(vf_hit.get("title") or ""),
                    "label": f"{_frame_kind_badge_prefix(fkind)} {tc}",
                }
            elif fids:
                lf = ledger_facts[fids[0]]
                pjump, _ = _fact_jump_bundle(lf)
                t_s = float(pjump.get("t_s", 0.0))
                tc = str(pjump.get("timecode") or format_video_clock(t_s))
            else:
                raw_t = row.get("t_s")
                t_s = float(raw_t) if isinstance(raw_t, (int, float)) and math.isfinite(float(raw_t)) else parse_video_clock(row.get("timestamp", default_t_s))
                if duration_s > 0:
                    t_s = max(0.0, min(t_s, duration_s))
                t_s = round(t_s, 1)
                tc = format_video_clock(t_s)
                pjump = {
                    "source": "visual" if sid else "spoken",
                    "t_s": t_s,
                    "timecode": tc,
                    "shot_id": sid or None,
                    "frame_kind": "frame_overlay" if sid else "spoken",
                    "bbox": None,
                    "thumb": None,
                    "quote": str(row.get("label") or ""),
                    "label": f"◫ Frame {tc}" if sid else f"▶ {tc}",
                }

            val_txt = _humanize_display_text(str(row.get("value_text") or row.get("display_text") or "").strip())
            lbl = _humanize_display_text(str(row.get("label") or f"Item {r_idx}").strip())
            fid_out = fids[0] if fids else (f"VF_{sid}_{r_idx:02d}" if sid else f"VF_{idx:02d}_{r_idx:02d}")
            norm_rows.append({
                "fact_id": fid_out,
                "fact_ids": fids or [fid_out],
                "label": lbl,
                "value": _extract_numeric_hint(val_txt, float(r_idx)),
                "unit": "",
                "value_text": val_txt or lbl,
                "display_text": val_txt or lbl,
                "t_s": t_s,
                "timestamp": tc,
                "primary_jump": pjump,
                "primary_jump_source": pjump["source"],
                "polarity_dir": "neutral",
            })

        if not norm_rows:
            continue

        charts_out.append({
            "chart_id": str(ch.get("chart_id") or f"struct_{idx:02d}"),
            "title": _humanize_display_text(str(ch.get("title") or f"Visual Structure {idx}").strip()),
            "subtitle": _humanize_display_text(str(ch.get("subtitle") or "").strip()),
            "takeaway": _humanize_display_text(str(ch.get("takeaway") or "").strip()),
            "chart_kind": kind,
            "source_quote": _humanize_display_text(str(ch.get("source_quote") or "").strip()),
            "story_step": idx,
            "act_label": str(ch.get("act_label") or f"0{idx} · STRUCTURE"),
            "key_stat": _humanize_display_text(str(ch.get("key_stat") or "").strip()),
            "key_stat_label": _humanize_display_text(str(ch.get("key_stat_label") or "").strip()),
            "narrative_bridge": _humanize_display_text(str(ch.get("narrative_bridge") or "").strip()),
            "highlight_label": _humanize_display_text(str(ch.get("highlight_label") or "").strip()),
            "columns": cols,
            "matrix_rows": mrows,
            "data_rows": norm_rows,
            "vega_lite_json": "",
        })

    # Enforce Visual Layout Diversity: across >= 2 Mode B+ charts, never emit all identical encodings
    if len(charts_out) >= 2 and len({c["chart_kind"] for c in charts_out}) < 2:
        for cand in charts_out[1:]:
            blob = f"{cand.get('title', '')} {cand.get('subtitle', '')} {cand.get('takeaway', '')}".lower()
            cur_kind = cand["chart_kind"]
            if re.search(r"\b(ppm|scale|magnitude|ratio|order|factor|percent|budget|tier|level)\b", blob) and cur_kind != "proportional_ladder":
                cand["chart_kind"] = "proportional_ladder"
                break
            if re.search(r"\b(step|stage|loop|staircase|progression|workflow|pipeline|phase|mastery|sequence|habit)\b", blob) and cur_kind != "process_ladder":
                cand["chart_kind"] = "process_ladder"
                break
            if re.search(r"\b(payoff|equilibrium|matrix|tradeoff|cooperate|defect)\b", blob) and cur_kind != "payoff_matrix":
                cand["chart_kind"] = "payoff_matrix"
                break
        if len({c["chart_kind"] for c in charts_out}) < 2:
            cur_kind = charts_out[0]["chart_kind"]
            charts_out[1]["chart_kind"] = "process_ladder" if cur_kind != "process_ladder" else "comparison_grid"

    return {
        "title": _humanize_display_text(str(raw_plan.get("title") or f"{vid_name} — Visual Structures & Matrices").strip()),
        "summary": _humanize_display_text(str(raw_plan.get("summary") or "").strip()),
        "narrative_arc": _humanize_display_text(str(raw_plan.get("narrative_arc") or "").strip()),
        "charts": charts_out,
    }


def _fallback_mode_b_from_visual_facts(
    visual_facts: dict[str, Any] | None,
    vid_name: str,
    *,
    video_brief: dict[str, Any] | None = None,
    chapters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic fail-open fallback for Mode B / B+ if the structured planner LLM call fails."""
    items = [it for it in ((visual_facts or {}).get("frames") or (visual_facts or {}).get("items") or []) if isinstance(it, dict)]
    worthy = [
        it for it in items
        if it.get("visual_kind") in ("payoff_matrix", "data_table", "equation_proof", "architecture_diagram", "product_spec")
        or it.get("table_rows")
        or it.get("relationships")
    ]
    charts: list[dict[str, Any]] = []
    for idx, it in enumerate((worthy or items)[:3], start=1):
        vkind = str(it.get("visual_kind") or "other")
        ckind = "payoff_matrix" if vkind == "payoff_matrix" else ("comparison_grid" if it.get("relationships") else "table_card")
        cols = [str(h) for h in (it.get("table_headers") or []) if str(h).strip()]
        mrows = [[str(c) for c in row] for row in (it.get("table_rows") or []) if isinstance(row, list)]
        sid = str(it.get("shot_id") or "")
        t_s = round(float(it.get("t_s") or 0.0), 1)
        tc = str(it.get("timecode") or format_video_clock(t_s))
        data_rows: list[dict[str, Any]] = []
        if mrows:
            for ri, mr in enumerate(mrows[:8], start=1):
                data_rows.append({
                    "label": str(mr[0]) if mr else f"Row {ri}",
                    "value_text": " | ".join(str(x) for x in mr[1:]) if len(mr) > 1 else str(mr[0]),
                    "t_s": t_s,
                    "timestamp": tc,
                    "source_shot_id": sid,
                    "fact_ids": [],
                })
        else:
            rels = [str(r) for r in (it.get("relationships") or []) if str(r).strip()]
            for ri, rel in enumerate(rels[:6], start=1):
                data_rows.append({
                    "label": f"Relation {ri}",
                    "value_text": rel,
                    "t_s": t_s,
                    "timestamp": tc,
                    "source_shot_id": sid,
                    "fact_ids": [],
                })
            if not data_rows and it.get("exact_transcription"):
                data_rows.append({
                    "label": str(it.get("title") or f"Frame {sid}"),
                    "value_text": str(it.get("exact_transcription"))[:120],
                    "t_s": t_s,
                    "timestamp": tc,
                    "source_shot_id": sid,
                    "fact_ids": [],
                })
        if not data_rows:
            continue
        charts.append({
            "chart_id": f"struct_{idx:02d}",
            "title": str(it.get("title") or f"On-Screen Structure ({tc})"),
            "subtitle": f"Extracted from video board/slide at {tc}",
            "takeaway": str(it.get("exact_transcription") or it.get("title") or "")[:140],
            "chart_kind": ckind,
            "source_quote": str(it.get("exact_transcription") or "")[:140],
            "story_step": idx,
            "act_label": f"0{idx} · {vkind.upper().replace('_', ' ')}",
            "key_stat": tc,
            "key_stat_label": sid or "video frame",
            "narrative_bridge": "",
            "highlight_label": data_rows[0]["label"],
            "columns": cols,
            "matrix_rows": mrows,
            "data_rows": data_rows,
        })

    # Mode B+ fallback when no chalkboard/table visual frames exist: build conceptual structures from video_brief beats
    if not charts and isinstance(video_brief, dict):
        spine = video_brief.get("narrative_spine") if isinstance(video_brief.get("narrative_spine"), dict) else {}
        beats = [b for b in (spine.get("beats") or []) if isinstance(b, dict)]
        if beats:
            step_rows: list[dict[str, Any]] = []
            mrows_steps: list[list[str]] = []
            for bi, b in enumerate(beats[:5], start=1):
                tr = str(b.get("time_range") or "00:00")
                start_tc = tr.split("-")[0].strip() if "-" in tr else tr.strip()
                t_s = float(parse_video_clock(start_tc))
                b_title = str(b.get("chapter_title") or f"Stage {bi}").strip()[:28]
                claim = str(b.get("core_claim") or b_title).strip()[:110]
                bridge = str(b.get("causal_bridge") or "").strip()[:90]
                step_rows.append({
                    "label": b_title,
                    "value_text": claim,
                    "t_s": round(t_s, 1),
                    "timestamp": format_video_clock(t_s),
                    "source_shot_id": "",
                    "fact_ids": [],
                })
                mrows_steps.append([f"Stage {bi}: {b_title}", claim, bridge or "Builds next skill"])
            charts.append({
                "chart_id": "struct_01",
                "title": f"{vid_name} — Conceptual Progression",
                "subtitle": "Core ideas and progression synthesized from the speaker's arc",
                "takeaway": str(spine.get("real_ending_payoff") or video_brief.get("core_thesis") or "")[:150],
                "chart_kind": "process_ladder",
                "source_quote": str(video_brief.get("core_thesis") or "")[:140],
                "story_step": 1,
                "act_label": "01 · PROGRESSION",
                "key_stat": f"{len(step_rows)} stages",
                "key_stat_label": "structured progression",
                "narrative_bridge": "Connecting key themes across the session.",
                "highlight_label": step_rows[0]["label"],
                "columns": ["Stage", "Core Principle", "Transition"],
                "matrix_rows": mrows_steps,
                "data_rows": step_rows,
            })

            rec_vis = [rv for rv in (video_brief.get("recommended_visuals") or []) if isinstance(rv, dict)]
            if rec_vis:
                comp_rows: list[dict[str, Any]] = []
                comp_mrows: list[list[str]] = []
                for ri, rv in enumerate(rec_vis[:4], start=1):
                    rtitle = str(rv.get("title") or f"Concept {ri}").strip()[:28]
                    rwhy = str(rv.get("why_substantive") or "").strip()[:110]
                    rmode = str(rv.get("visual_mode") or "concept").replace("_", " ").strip()[:20]
                    t_s = step_rows[min(ri - 1, len(step_rows) - 1)]["t_s"]
                    comp_rows.append({
                        "label": rtitle,
                        "value_text": rwhy or rtitle,
                        "t_s": t_s,
                        "timestamp": format_video_clock(t_s),
                        "source_shot_id": "",
                        "fact_ids": [],
                    })
                    comp_mrows.append([rtitle, rmode, rwhy or rtitle])
                charts.append({
                    "chart_id": "struct_02",
                    "title": f"{vid_name} — Key Frameworks & Contrasts",
                    "subtitle": "Distinct principles and practical applications emphasized in the session",
                    "takeaway": str(video_brief.get("core_thesis") or "")[:150],
                    "chart_kind": "comparison_grid",
                    "source_quote": str(spine.get("real_ending_payoff") or "")[:140],
                    "story_step": 2,
                    "act_label": "02 · FRAMEWORKS",
                    "key_stat": f"{len(comp_rows)} pillars",
                    "key_stat_label": "core principles",
                    "narrative_bridge": "",
                    "highlight_label": comp_rows[0]["label"],
                    "columns": ["Framework", "Focus", "Key Principle"],
                    "matrix_rows": comp_mrows,
                    "data_rows": comp_rows,
                })

    return {
        "title": f"{vid_name} — Visual Matrices & Conceptual Frameworks",
        "summary": "Substantive visual matrices, progressions, and conceptual structures grounded in the video.",
        "narrative_arc": "Visual Structures & Frameworks",
        "charts": charts,
    }


def _synthesize_visual_matrices_plan(
    vid_name: str,
    lang_label: str,
    run_dir: Path,
    session_dir: Path | str | None,
    video_brief: dict[str, Any] | None,
    visual_facts: dict[str, Any] | None,
    chapters: list[dict[str, Any]],
    ledger: dict[str, Any] | None,
    approved_kit: dict[str, Any] | None,
    duration_s: float = 0.0,
    *,
    session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Mode B / B+: Synthesize 2–3 diverse domain visual structures (`process_ladder`,
    `proportional_ladder`, `comparison_grid`, `payoff_matrix`, `table_card`). Supports both
    board/table talks AND T0 live-action lessons/masterclasses/interviews without board frames.
    """
    vf_items = [it for it in ((visual_facts or {}).get("frames") or (visual_facts or {}).get("items") or []) if isinstance(it, dict)]
    diagram_sheet = _resolve_diagram_refs_sheet(run_dir, session_dir, approved_kit)

    ch_lines: list[str] = []
    for idx, ch in enumerate(chapters, start=1):
        if not isinstance(ch, dict) or ch.get("is_ad") is True or ch.get("selected") is False:
            continue
        s = format_video_clock(parse_video_clock(ch.get("start_s", 0.0)))
        e = format_video_clock(parse_video_clock(ch.get("end_s", 0.0)))
        ch_lines.append(f"- Ch {idx} [{s}-{e}]: {ch.get('title') or ch.get('titlu') or f'Chapter {idx}'}")

    vf_compact = [
        {
            "shot_id": it.get("shot_id"),
            "t_s": it.get("t_s"),
            "timecode": it.get("timecode"),
            "visual_kind": it.get("visual_kind"),
            "title": it.get("title"),
            "exact_transcription": str(it.get("exact_transcription") or "")[:500],
            "table_headers": it.get("table_headers") or [],
            "table_rows": it.get("table_rows") or [],
            "relationships": it.get("relationships") or [],
            "key_numbers": it.get("key_numbers") or [],
        }
        for it in vf_items[:12]
    ]

    brief_ctx = {
        "domain_kind": (video_brief or {}).get("domain_kind"),
        "core_thesis": (video_brief or {}).get("core_thesis"),
        "chart_strategy_reason": (video_brief or {}).get("chart_strategy_reason"),
        "narrative_beats": ((video_brief or {}).get("narrative_spine") or {}).get("beats") or [],
        "real_ending_payoff": ((video_brief or {}).get("narrative_spine") or {}).get("real_ending_payoff"),
        "recommended_visuals": (video_brief or {}).get("recommended_visuals") or [],
    }

    has_board_artifacts = any(
        it.get("visual_kind") in ("payoff_matrix", "data_table", "equation_proof", "architecture_diagram")
        or it.get("table_rows")
        for it in vf_items
    )
    transcript_block = ""
    if not has_board_artifacts and isinstance(session, dict) and session.get("transcript"):
        try:
            from studio.video_brief import build_stratified_transcript_v64

            strat_tx = build_stratified_transcript_v64(session, max_chars=8000)
            if strat_tx:
                transcript_block = f"\n<stratified_transcript_excerpt>\n{strat_tx}\n</stratified_transcript_excerpt>\n"
        except Exception:  # noqa: BLE001
            transcript_block = ""

    prompt = (
        f"You are designing 2–3 substantive DOMAIN VISUAL STRUCTURES & CONCEPTUAL FRAMEWORKS for the video: \"{vid_name}\".\n"
        f"Write all human-readable titles, subtitles, takeaways, act labels, and cell text in: {lang_label}.\n\n"
        "WHY THIS MODE IS ACTIVE:\n"
        "This video's core substance lives in structured concepts, workflows, technique progressions, payoff matrices, "
        "order-of-magnitude ladders, formal tables, proofs, or explicit contrasts (NOT in casual spoken time mentions "
        "like '5 minutes', '31 years', or degenerate equal-chunk video telemetry).\n\n"
        "AVAILABLE VISUAL ENCODINGS (choose the BEST match for each structure):\n"
        "- `process_ladder`: staged progression, mastery staircase, practice loop, or workflow (e.g., Slow -> Accurate -> Fast).\n"
        "- `proportional_ladder`: order-of-magnitude / ratio / ppm visual bar ladder comparing scales or tolerances with visual bars.\n"
        "- `comparison_grid`: 2-axis structured contrast comparing approaches, strategies, mindsets, or techniques across dimensions.\n"
        "- `payoff_matrix`: 2×2 or 3×3 strategic / decision payoff matrix with explicit row & column headers.\n"
        "- `table_card`: concise editorial specification or theorem ledger (short column headers <= 22 chars).\n\n"
        "STRICT RULES:\n"
        "1. VISUAL LAYOUT DIVERSITY (MANDATORY): Across a 2–3 chart set, you MUST use at least 2 DISTINCT `chart_kind` encodings! "
        "NEVER emit 3 identical flat rectangular `table_card`s or 3 identical grids.\n"
        "2. SHORT HEADERS: Every entry in `columns` MUST be concise (`<= 22 chars`) so SVG headers never collide.\n"
        "3. FORBIDDEN FILLER & ANTI-HALLUCINATION: NEVER fabricate statistics or fake examples (never invent 'Town A/B/C', "
        "never turn casual speech like 'a minute' into '2 min', never plot career-year anecdotes as metrics). "
        "STRICTLY BAN strings like `HERO`, `KEY STAT`, `click to seek`, `outcomes not legible`, `short bar`.\n"
        "4. GROUNDING & CLICKABLE TIMESTAMPS: Every `data_rows` entry MUST reference a real `source_shot_id` from `<visual_facts>` "
        "OR a real timestamp from `<stratified_transcript_excerpt>` / `<video_chapters>` with accurate `t_s` and `timestamp` (`MM:SS`).\n"
        "5. Connect the final visual structure's `takeaway` to `real_ending_payoff` from `<video_brief>`.\n"
        "6. NEVER output raw scientific float strings like `5.18e+14`.\n\n"
        f"<video_chapters>\n{chr(10).join(ch_lines)}\n</video_chapters>\n\n"
        f"<video_brief>\n{json.dumps(brief_ctx, ensure_ascii=False, indent=2)}\n</video_brief>\n\n"
        f"<visual_facts>\n{json.dumps(vf_compact, ensure_ascii=False, indent=2)}\n</visual_facts>\n"
        f"{transcript_block}"
    )

    raw_plan: dict[str, Any] = {}
    try:
        llm_resp = query_claude_sdk_json(
            prompt=prompt,
            schema=VISUAL_STRUCTURES_PLAN_SCHEMA,
            system_prompt=(
                "You are a Principal Scientific & Editorial Visual Information Architect. "
                "Synthesize authentic, visually diverse conceptual frameworks, progression ladders, proportional ladders, "
                "payoff matrices, and comparison grids strictly grounded in the video's visual facts and transcript."
            ),
            image_files=[diagram_sheet] if (diagram_sheet is not None and has_board_artifacts) else None,
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=60.0,
        )
        if isinstance(llm_resp, dict) and isinstance(llm_resp.get("result"), dict):
            raw_plan = llm_resp["result"]
    except Exception:  # noqa: BLE001
        raw_plan = {}

    if not raw_plan or not raw_plan.get("charts"):
        raw_plan = _fallback_mode_b_from_visual_facts(
            visual_facts,
            vid_name,
            video_brief=video_brief,
            chapters=chapters,
        )

    return _normalize_mode_b_plan(raw_plan, visual_facts, chapters, ledger, vid_name, duration_s=duration_s)


# ==============================================================================
# Mode C: Deterministic Story & Pacing Telemetry (Films, Podcasts, T0)
# ==============================================================================

_TELEMETRY_HONEST_NOTICE = (
    "Narrative-driven video — showing verified structural pacing, audio dynamics & act breakdown instead of forced dialog stats"
)


_AUTO_CHUNK_LABEL_RE = re.compile(
    r"^\s*(?:section|segment|part|chunk)\s+\d+(?:\b|\s*\()",
    re.IGNORECASE,
)


def _are_auto_equal_chunks(
    chapters: list[dict[str, Any]] | None,
    anat: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True if chapters or video_anatomy are auto-generated equal-duration chunks (`Section 1..N`)."""
    items: list[tuple[str, float, float | None]] = []
    if anat:
        for ch in anat:
            if not isinstance(ch, dict):
                continue
            lbl = str(ch.get("chapter") or ch.get("title") or "").strip()
            dur = float(ch.get("duration_s") or 0.0)
            if dur <= 0.0:
                st = float(parse_video_clock(ch.get("start_s", 0.0)))
                en = float(parse_video_clock(ch.get("end_s", st)))
                dur = max(0.0, en - st)
            raw_sh = ch.get("share_pct")
            sh_f = float(raw_sh) if isinstance(raw_sh, (int, float)) and math.isfinite(float(raw_sh)) else None
            items.append((lbl, dur, sh_f))
    elif chapters:
        for ch in chapters:
            if not isinstance(ch, dict):
                continue
            lbl = str(ch.get("title") or ch.get("titlu") or ch.get("chapter") or "").strip()
            st = float(parse_video_clock(ch.get("start_s", 0.0)))
            en = float(parse_video_clock(ch.get("end_s", st)))
            dur = max(0.0, en - st)
            items.append((lbl, dur, None))

    if len(items) < 2:
        return False

    auto_hits = sum(1 for lbl, _, _ in items if _AUTO_CHUNK_LABEL_RE.match(lbl))
    if auto_hits / len(items) < 0.8:
        return False

    durs = [d for _, d, _ in items if d > 0.0]
    if len(durs) >= 2:
        avg_dur = sum(durs) / len(durs)
        if avg_dur > 0.0 and ((max(durs) - min(durs)) / avg_dur) < 0.08:
            return True

    shares = [sh for _, _, sh in items if sh is not None]
    if not shares and durs:
        tot = sum(durs)
        if tot > 0.0:
            shares = [100.0 * d / tot for d in durs]
    if len(shares) >= 2 and (max(shares) - min(shares)) <= 0.5:
        return True

    return False


def _group_chapters_preserving_full_runtime(
    raw_items: list[dict[str, Any]],
    *,
    max_acts: int = 10,
) -> list[dict[str, Any]]:
    """Group > `max_acts` adjacent chapters by merging shortest neighboring pairs while
    strictly preserving 100.0% of total runtime (never silently slicing away the finale!).
    """
    norm: list[dict[str, Any]] = []
    for idx, it in enumerate(raw_items, start=1):
        if not isinstance(it, dict):
            continue
        s_s = max(0.0, float(parse_video_clock(it.get("start_s", 0.0))))
        raw_dur = it.get("duration_s")
        if isinstance(raw_dur, (int, float)) and float(raw_dur) > 0:
            dur_s = float(raw_dur)
            e_s = max(s_s + dur_s, float(parse_video_clock(it.get("end_s", s_s + dur_s))))
        else:
            e_s = max(s_s + 1.0, float(parse_video_clock(it.get("end_s", s_s + 30.0))))
            dur_s = max(1.0, e_s - s_s)
        lbl = str(it.get("chapter") or it.get("title") or it.get("titlu") or f"Act {idx}").strip()
        norm.append({
            "first_label": lbl,
            "last_label": lbl,
            "count": 1,
            "start_s": s_s,
            "end_s": e_s,
            "duration_s": dur_s,
        })

    if not norm:
        return []

    while len(norm) > max(2, int(max_acts)):
        best_i = min(
            range(len(norm) - 1),
            key=lambda i: norm[i]["duration_s"] + norm[i + 1]["duration_s"],
        )
        left = norm[best_i]
        right = norm[best_i + 1]
        merged = {
            "first_label": left["first_label"],
            "last_label": right["last_label"],
            "count": left["count"] + right["count"],
            "start_s": left["start_s"],
            "end_s": max(left["end_s"], right["end_s"]),
            "duration_s": left["duration_s"] + right["duration_s"],
        }
        norm[best_i : best_i + 2] = [merged]

    total_dur = sum(x["duration_s"] for x in norm) or 1.0
    out: list[dict[str, Any]] = []
    raw_shares: list[float] = []
    for idx, item in enumerate(norm, start=1):
        if item["count"] == 1:
            lbl = item["first_label"][:26]
        else:
            short_first = re.sub(r"\s*\([^)]*\)\s*$", "", item["first_label"]).strip()
            short_last = re.sub(r"\s*\([^)]*\)\s*$", "", item["last_label"]).strip()
            if short_first and short_last and short_first != short_last:
                lbl = f"{short_first[:11]}–{short_last[:11]}"
            else:
                lbl = f"{short_first[:16]} (+{item['count'] - 1})"
        share = round(100.0 * item["duration_s"] / total_dur, 1)
        raw_shares.append(share)
        out.append({
            "idx": idx,
            "label": lbl[:26],
            "start_s": round(item["start_s"], 1),
            "end_s": round(item["end_s"], 1),
            "duration_s": round(item["duration_s"], 1),
            "timestamp": format_video_clock(item["start_s"]),
            "share_pct": share,
        })

    # Reconcile 0.1% rounding drift on largest act so reported shares add up cleanly to 100.0%
    if out:
        drift = round(100.0 - sum(x["share_pct"] for x in out), 1)
        if abs(drift) >= 0.1 and abs(drift) <= 1.0:
            largest = max(out, key=lambda x: x["duration_s"])
            largest["share_pct"] = round(largest["share_pct"] + drift, 1)

    return out


def build_story_pacing_telemetry(
    session: dict[str, Any],
    *,
    ledger: dict[str, Any] | None = None,
    selected_chapters: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute deterministic video pacing, audio energy/WPM, and act breakdown telemetry from `session.json`."""
    sess = session if isinstance(session, dict) else {}
    vid_info = sess.get("video") if isinstance(sess.get("video"), dict) else {}
    vid_name = str(vid_info.get("name") or vid_info.get("nume") or sess.get("slug") or "Video").strip()

    shots = [s for s in (sess.get("shots") or []) if isinstance(s, dict)]
    audio_peaks = [a for a in (sess.get("audio_peaks") or []) if isinstance(a, dict)]
    transcript = [t for t in (sess.get("transcript") or []) if isinstance(t, dict)]
    raw_chapters = [c for c in (sess.get("chapters") or []) if isinstance(c, dict)]

    # Respect selected_chapters if provided
    if selected_chapters is not None and raw_chapters:
        sel_nrs: set[int] = set()
        sel_titles: set[str] = set()
        for item in selected_chapters:
            if isinstance(item, dict):
                if item.get("selected") is False:
                    continue
                nr = item.get("nr", item.get("chapter_nr", item.get("index")))
                if nr is not None:
                    try:
                        sel_nrs.add(int(nr))
                        continue
                    except (TypeError, ValueError):
                        pass
                t_str = str(item.get("title") or item.get("titlu") or "").strip().lower()
                if t_str:
                    sel_titles.add(t_str)
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                sel_nrs.add(int(item))
            elif isinstance(item, str) and item.strip():
                try:
                    sel_nrs.add(int(item.strip()))
                except ValueError:
                    sel_titles.add(item.strip().lower())
        if sel_nrs or sel_titles:
            filtered = []
            for idx_c, c in enumerate(raw_chapters, start=1):
                try:
                    cnr = int(c.get("nr", c.get("chapter_nr", c.get("index", idx_c))))
                except (TypeError, ValueError):
                    cnr = idx_c
                ct = str(c.get("title") or c.get("titlu") or "").strip().lower()
                if cnr in sel_nrs or (ct and ct in sel_titles):
                    filtered.append(c)
            if filtered:
                raw_chapters = filtered

    valid_chapters = [
        c for c in raw_chapters
        if c.get("is_ad") is not True and c.get("selected") is not False
    ]

    # Estimate total duration
    dur_candidates = [float(vid_info.get("duration_s") or 0.0)]
    for lst in (valid_chapters, shots, transcript, audio_peaks):
        for it in lst:
            for k in ("end_s", "t_s", "start_s"):
                v = it.get(k)
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    dur_candidates.append(float(v))
    total_dur_s = max(10.0, max(dur_candidates))

    # Build time buckets spanning 100% of video runtime (NEVER silently slice `valid_chapters[:10]`!)
    buckets: list[dict[str, Any]] = []
    if len(valid_chapters) >= 2:
        if len(valid_chapters) > 10:
            buckets = _group_chapters_preserving_full_runtime(valid_chapters, max_acts=10)
        else:
            for idx, ch in enumerate(valid_chapters, start=1):
                s_s = max(0.0, float(parse_video_clock(ch.get("start_s", 0.0))))
                e_s = max(s_s + 1.0, float(parse_video_clock(ch.get("end_s", s_s + 30.0))))
                lbl = str(ch.get("title") or ch.get("titlu") or f"Act {idx}").strip()[:26]
                buckets.append({
                    "idx": idx,
                    "label": lbl,
                    "start_s": round(s_s, 1),
                    "end_s": round(e_s, 1),
                    "duration_s": max(1.0, e_s - s_s),
                    "timestamp": format_video_clock(s_s),
                })
    else:
        n_segs = 6 if total_dur_s >= 180 else 4
        seg_len = total_dur_s / n_segs
        for idx in range(1, n_segs + 1):
            s_s = round((idx - 1) * seg_len, 1)
            e_s = round(idx * seg_len, 1)
            lbl = f"{format_video_clock(s_s)}–{format_video_clock(e_s)}"
            buckets.append({
                "idx": idx,
                "label": lbl,
                "start_s": s_s,
                "end_s": max(s_s + 1.0, e_s),
                "duration_s": max(1.0, e_s - s_s),
                "timestamp": format_video_clock(s_s),
            })

    bucket_total_s = sum(b["duration_s"] for b in buckets) or total_dur_s
    charts: list[dict[str, Any]] = []

    # 1. Editing Rhythm / Cuts per Minute (ONLY emit when shots carry real multi-cut rhythm signal!)
    if len(shots) >= 12:
        cut_rows: list[dict[str, Any]] = []
        cut_vl_vals: list[dict[str, Any]] = []
        bucket_shot_counts: list[int] = []
        for b in buckets:
            cnt = 0
            for sh in shots:
                st = sh.get("start_s", sh.get("t_s"))
                if isinstance(st, (int, float)) and b["start_s"] <= float(st) < b["end_s"]:
                    cnt += 1
            bucket_shot_counts.append(cnt)
            cpm = round(cnt / (b["duration_s"] / 60.0), 1)
            disp = f"{cpm:.1f} cuts/min ({cnt} shots)"
            fid = f"TEL_CUT_{b['idx']:02d}"
            pjump = {
                "source": "visual",
                "t_s": b["start_s"],
                "timecode": b["timestamp"],
                "shot_id": None,
                "frame_kind": "chapter",
                "thumb": None,
                "quote": b["label"],
                "label": f"▶ {b['timestamp']}",
            }
            cut_rows.append({
                "label": b["label"],
                "fact_id": fid,
                "fact_ids": [fid],
                "value": cpm,
                "unit": "cuts/min",
                "display_text": disp,
                "value_format": "number",
                "polarity_dir": "neutral",
                "primary_jump": pjump,
                "timestamp": b["timestamp"],
                "t_s": b["start_s"],
            })
            cut_vl_vals.append({
                "label": b["label"],
                "value": cpm,
                "display": disp,
                "fact_id": fid,
                "t_s": b["start_s"],
            })

        avg_cpm = round(len(shots) / (bucket_total_s / 60.0), 1)
        cpm_vals = [r["value"] for r in cut_rows]
        cpm_spread = (max(cpm_vals) - min(cpm_vals)) if cpm_vals else 0.0
        distinct_shot_buckets = len(set(bucket_shot_counts))

        # Bug C guard: omit single-camera / quantized low-cut noise (e.g. 0.5 vs 0.7 cuts/min)
        if avg_cpm >= 1.2 and distinct_shot_buckets >= 3 and cpm_spread >= 0.6:
            max_cpm = max(cpm_vals)
            tied_cuts = [r for r in cut_rows if abs(r["value"] - max_cpm) < 1e-6]
            peak_cut = tied_cuts[0]
            if len(tied_cuts) > 1:
                tied_lbls = ", ".join(f"'{r['label']}'" for r in tied_cuts[:3])
                cut_takeaway = (
                    f"Briskest visual pacing ties at {max_cpm:.1f} cuts/min across {len(tied_cuts)} segments "
                    f"({tied_lbls}) vs {avg_cpm:.1f} cuts/min average."
                )
            else:
                cut_takeaway = (
                    f"'{peak_cut['label']}' has the briskest visual pacing at {peak_cut['value']:.1f} cuts/min "
                    f"(vs {avg_cpm:.1f} cuts/min average)."
                )
            vl_cut = {
                "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
                "width": 560,
                "height": max(180, min(320, 36 * len(cut_vl_vals))),
                "data": {"values": cut_vl_vals},
                "mark": {"type": "bar", "cornerRadiusEnd": 4},
                "encoding": {
                    "y": {"field": "label", "type": "nominal", "sort": None, "title": None},
                    "x": {"field": "value", "type": "quantitative", "title": "Editing Pace (cuts/min)"},
                },
            }
            charts.append({
                "chart_id": "telemetry_editing_rhythm",
                "title": "Editing Rhythm — Cuts per Minute by Segment",
                "subtitle": f"Deterministic shot-cut cadence across {len(shots)} detected shots (avg {avg_cpm:.1f} cuts/min)",
                "takeaway": cut_takeaway,
                "chart_kind": "video_telemetry",
                "source_quote": f"{len(shots)} shots across {len(buckets)} segments",
                "story_step": len(charts) + 1,
                "act_label": f"0{len(charts) + 1} · EDITING RHYTHM",
                "key_stat": f"{peak_cut['value']:.1f}/m",
                "key_stat_label": f"peak in {peak_cut['label'][:20]}",
                "narrative_bridge": "Comparing visual cut cadence against spoken & audio intensity.",
                "highlight_label": peak_cut["label"],
                "data_rows": cut_rows,
                "vega_lite_json": json.dumps(vl_cut),
            })

    # 2. Spoken Pacing Curve (clean WPM ONLY) or Audio Energy Curve (σ ONLY when WPM unavailable)
    if transcript or audio_peaks:
        aud_rows: list[dict[str, Any]] = []
        aud_vl_vals: list[dict[str, Any]] = []
        wpm_list: list[float] = []
        total_words_in_buckets = 0
        for b in buckets:
            words = 0
            for seg in transcript:
                ts = float(seg.get("t_s") or 0.0)
                if b["start_s"] <= ts < b["end_s"]:
                    words += len(str(seg.get("text") or "").split())
            total_words_in_buckets += words
            wpm = round(words / (b["duration_s"] / 60.0), 0)
            wpm_list.append(wpm)
            peaks_in = [
                float(ap.get("z_rms") or 0.0)
                for ap in audio_peaks
                if b["start_s"] <= float(ap.get("t_s") or 0.0) < b["end_s"]
                and isinstance(ap.get("z_rms"), (int, float))
            ]
            mean_z = round(sum(peaks_in) / len(peaks_in), 2) if peaks_in else 0.0
            b["_wpm"] = wpm
            b["_mean_z"] = mean_z
            b["_peak_cnt"] = len(peaks_in)

        use_wpm = max(wpm_list or [0.0]) > 0.0
        avg_wpm_curve = round(total_words_in_buckets / (bucket_total_s / 60.0), 0) if total_words_in_buckets > 0 else 0.0
        for b in buckets:
            if use_wpm:
                # Bug A fix: clean WPM ONLY — NEVER mix audio z-score (σ) onto WPM!
                val = float(b["_wpm"])
                unit = "wpm"
                disp = f"{int(round(val))} wpm"
            else:
                val = float(b["_mean_z"])
                unit = "σ"
                disp = f"{val:.2f}σ ({b['_peak_cnt']} peaks)"
            fid = f"TEL_AUD_{b['idx']:02d}"
            pjump = {
                "source": "spoken",
                "t_s": b["start_s"],
                "timecode": b["timestamp"],
                "shot_id": None,
                "frame_kind": "chapter",
                "thumb": None,
                "quote": b["label"],
                "label": f"▶ {b['timestamp']}",
            }
            aud_rows.append({
                "label": b["label"],
                "fact_id": fid,
                "fact_ids": [fid],
                "value": val,
                "unit": unit,
                "display_text": disp,
                "value_format": "number",
                "polarity_dir": "neutral",
                "primary_jump": pjump,
                "timestamp": b["timestamp"],
                "t_s": b["start_s"],
            })
            aud_vl_vals.append({
                "label": b["label"],
                "value": val,
                "display": disp,
                "fact_id": fid,
                "t_s": b["start_s"],
            })
        max_aud_val = max(r["value"] for r in aud_rows)
        tied_aud = [r for r in aud_rows if abs(r["value"] - max_aud_val) < 1e-6]
        peak_aud = tied_aud[0]
        if use_wpm:
            if len(tied_aud) > 1:
                tied_lbls = ", ".join(f"'{r['label']}'" for r in tied_aud[:3])
                aud_takeaway = (
                    f"Peak spoken pace ties at {int(round(max_aud_val))} wpm across {len(tied_aud)} segments "
                    f"({tied_lbls}) vs {int(round(avg_wpm_curve))} wpm video average."
                )
            elif avg_wpm_curve > 0:
                delta_pct = round(100.0 * (max_aud_val - avg_wpm_curve) / avg_wpm_curve)
                aud_takeaway = (
                    f"Fastest spoken pace occurs in '{peak_aud['label']}' at {int(round(max_aud_val))} wpm "
                    f"({delta_pct:+d}% vs {int(round(avg_wpm_curve))} wpm video average)."
                )
            else:
                aud_takeaway = f"Fastest spoken pace occurs in '{peak_aud['label']}' ({peak_aud['display_text']})."
            aud_title = "Spoken Pacing Curve — Words per Minute"
            aud_subtitle = f"Transcript speech cadence across the video timeline (avg {int(round(avg_wpm_curve))} wpm)"
            aud_source = f"{len(transcript)} transcript segments"
            aud_key_stat = f"{int(round(max_aud_val))} wpm"
        else:
            if len(tied_aud) > 1:
                tied_lbls = ", ".join(f"'{r['label']}'" for r in tied_aud[:3])
                aud_takeaway = f"Peak audio energy ties at {max_aud_val:.2f}σ across {len(tied_aud)} segments ({tied_lbls})."
            else:
                aud_takeaway = f"Peak audio energy occurs in '{peak_aud['label']}' ({peak_aud['display_text']})."
            aud_title = "Audio Energy Dynamics"
            aud_subtitle = "Acoustic peak intensity (mean z-RMS) across the video timeline"
            aud_source = f"{len(audio_peaks)} audio peaks"
            aud_key_stat = f"{max_aud_val:.2f}σ"

        vl_aud = {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "width": 560,
            "height": 260,
            "data": {"values": aud_vl_vals},
            "mark": {"type": "line", "point": {"size": 80}},
            "encoding": {
                "x": {"field": "label", "type": "ordinal", "sort": None, "title": None},
                "y": {
                    "field": "value",
                    "type": "quantitative",
                    "title": "Speech Pace (words/min)" if use_wpm else "Audio Energy (mean z-RMS)",
                },
            },
        }
        charts.append({
            "chart_id": "telemetry_audio_pacing",
            "title": aud_title,
            "subtitle": aud_subtitle,
            "takeaway": aud_takeaway,
            "chart_kind": "video_telemetry",
            "source_quote": aud_source,
            "story_step": len(charts) + 1,
            "act_label": f"0{len(charts) + 1} · {'SPOKEN PACING' if use_wpm else 'AUDIO ENERGY'}",
            "key_stat": aud_key_stat,
            "key_stat_label": f"peak in {peak_aud['label'][:20]}",
            "narrative_bridge": "Examining overall act & runtime allocation.",
            "highlight_label": peak_aud["label"],
            "data_rows": aud_rows,
            "vega_lite_json": json.dumps(vl_aud),
        })

    # 3. Act / Chapter Structure Breakdown (Bug B fix: NEVER emit for equal auto-chunks; NEVER truncate finale!)
    anat = [c for c in ((ledger or {}).get("video_anatomy") or []) if isinstance(c, dict)]
    is_auto_equal = _are_auto_equal_chunks(valid_chapters, anat)
    has_real_semantic_chapters = (not is_auto_equal) and (bool(anat) or len(valid_chapters) >= 2)

    act_rows: list[dict[str, Any]] = []
    act_vl_vals: list[dict[str, Any]] = []
    if has_real_semantic_chapters:
        source_acts = anat if anat else valid_chapters
        if len(source_acts) > 12:
            grouped_acts = _group_chapters_preserving_full_runtime(source_acts, max_acts=10)
        else:
            grouped_acts = _group_chapters_preserving_full_runtime(source_acts, max_acts=max(12, len(source_acts)))
        for item in grouped_acts:
            lbl = item["label"]
            share = item["share_pct"]
            dur_s = item["duration_s"]
            start_s = item["start_s"]
            tc = item["timestamp"]
            dur_lbl = f"{dur_s / 60.0:.1f}m" if dur_s >= 60 else f"{int(round(dur_s))}s"
            disp = f"{share:.1f}% ({dur_lbl})"
            fid = f"TEL_ACT_{item['idx']:02d}"
            act_rows.append({
                "label": lbl, "fact_id": fid, "fact_ids": [fid], "value": share, "unit": "%",
                "display_text": disp, "value_format": "percent", "polarity_dir": "neutral",
                "primary_jump": {"source": "spoken", "t_s": start_s, "timecode": tc, "shot_id": None, "frame_kind": "chapter", "thumb": None, "quote": lbl, "label": f"▶ {tc}"},
                "timestamp": tc, "t_s": start_s,
            })
            act_vl_vals.append({"label": lbl, "value": share, "display": disp, "fact_id": fid, "t_s": start_s})

    if act_rows:
        longest_act = max(act_rows, key=lambda r: r["value"])
        vl_act = {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "width": 560,
            "height": max(160, min(340, 36 * len(act_vl_vals))),
            "data": {"values": act_vl_vals},
            "mark": {"type": "bar", "cornerRadiusEnd": 4},
            "encoding": {
                "y": {"field": "label", "type": "nominal", "sort": None, "title": None},
                "x": {"field": "value", "type": "quantitative", "title": "Share of Video Runtime (%)"},
            },
        }
        charts.append({
            "chart_id": "telemetry_act_breakdown",
            "title": "Act & Chapter Structure Breakdown",
            "subtitle": f"Proportional runtime share across all narrative segments ({format_video_clock(total_dur_s)} total)",
            "takeaway": f"'{longest_act['label']}' spans {longest_act['value']:.1f}% of the runtime.",
            "chart_kind": "video_telemetry",
            "source_quote": f"{len(act_rows)} structural segments",
            "story_step": len(charts) + 1,
            "act_label": f"0{len(charts) + 1} · ACT BREAKDOWN",
            "key_stat": f"{longest_act['value']:.1f}%",
            "key_stat_label": longest_act["label"][:28],
            "narrative_bridge": "",
            "highlight_label": longest_act["label"],
            "data_rows": act_rows,
            "vega_lite_json": json.dumps(vl_act),
        })

    avg_cpm_all = round(len(shots) / (bucket_total_s / 60.0), 1) if shots else 0.0
    total_words = sum(len(str(t.get("text") or "").split()) for t in transcript)
    avg_wpm_all = round(total_words / (bucket_total_s / 60.0), 0) if total_words else 0.0
    emitted_arc = " -> ".join(c["title"].split(" — ")[0] for c in charts) if charts else "Story Telemetry"

    return {
        "ok": True,
        "mode": "STORY_AND_PACING_TELEMETRY",
        "title": f"{vid_name} — Story & Pacing Telemetry",
        "summary": _TELEMETRY_HONEST_NOTICE,
        "narrative_arc": emitted_arc,
        "honest_notice": _TELEMETRY_HONEST_NOTICE,
        "summary_stats": {
            "duration_s": round(total_dur_s, 1),
            "total_shots": len(shots),
            "avg_cuts_per_min": avg_cpm_all,
            "avg_wpm": avg_wpm_all,
            "audio_peaks_count": len(audio_peaks),
            "chapter_count": len(buckets),
        },
        "charts": charts,
    }


def _build_t0_honest_notice(ledger: dict[str, Any]) -> str:
    rej = ledger.get("rejected_facts") or []
    if not rej:
        return "No verifiable empirical quantities were found in this video. Showing deterministic chapter runtime anatomy instead."
    counts = Counter(str(r.get("reject_reason") or "filtered") for r in rej if isinstance(r, dict))
    parts = [f"{cnt} {reason.replace('_', ' ')}" for reason, cnt in counts.most_common(4)]
    return (
        f"No empirical data charts generated: 0 admissible quantitative facts remained after filtering "
        f"{len(rej)} non-empirical mentions ({', '.join(parts)}). Showing deterministic Video Anatomy instead."
    )


def compile_charts_from_plan(
    plan: dict[str, Any],
    slug: str,
    runs_root: Path | str | None = None,
    style_dna: dict[str, Any] | None = None,
    vid_name: str = "video",
    max_repair_attempts: int = 1,
    t_start: float | None = None,
    *,
    style_spec: dict[str, Any] | None = None,
    ledger: dict[str, Any] | None = None,
    data_policy: str | None = None,
    rasterize: bool = True,
    session_dir: Path | str | None = None,
    approved_style_kit: dict[str, Any] | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve `fact_ids` against `ledger.json`, enforce `finance` policy, compile & tag SVGs
    (using bespoke HTML+SVG in approved video style for ALL chart kinds including `table_card`,
    `payoff_matrix`, `comparison_grid`, `video_telemetry` with transparent Vega-Lite / SVG fallback),
    and write `charts_manifest.json` atomically.
    """
    t0 = t_start if t_start is not None else time.time()
    root_dir = Path(runs_root) if runs_root is not None else (WORKSPACE_ROOT / "runs")
    run_dir = Path(session_dir).parent if session_dir is not None else (root_dir / slug)
    charts_dir = (Path(output_dir).resolve() / "charts") if output_dir is not None else (run_dir / "charts")
    charts_dir.mkdir(parents=True, exist_ok=True)

    tokens, fonts, style_meta = _load_frozen_style_and_policy(
        run_dir, style_spec=style_spec, style_dna=style_dna
    )
    active_policy = data_policy or style_meta["data_policy"]
    chart_grammar = style_meta.get("chart_grammar") or {}

    active_kit = (
        approved_style_kit
        if isinstance(approved_style_kit, dict) and approved_style_kit.get("approved")
        else _load_optional_approved_style_kit(run_dir, session_dir=session_dir)
    )
    if active_kit:
        vl_tokens, vl_fonts = _apply_kit_overrides_for_transparent_vl(tokens, fonts, active_kit)
    else:
        vl_tokens, vl_fonts = tokens, fonts

    # Load ledger automatically if session/ledger.json exists and caller didn't pass one
    active_ledger = ledger
    if active_ledger is None and (run_dir / "session" / "ledger.json").is_file():
        active_ledger = json.loads((run_dir / "session" / "ledger.json").read_text(encoding="utf-8"))

    deck_title = _humanize_display_text(str(plan.get("title") or plan.get("deck_title") or vid_name).strip())
    summary = _humanize_display_text(str(plan.get("summary") or "").strip())
    narrative_arc = _humanize_display_text(str(plan.get("narrative_arc") or "").strip() or summary)
    raw_charts = _normalize_story(list(plan.get("charts") or [])[:5])

    compiled_svgs: list[Path] = []
    staged_charts: list[dict[str, Any]] = []
    all_dropped_fids: list[str] = []

    # Always clear stale chart_XX.* artifacts from earlier runs before writing new charts
    for pat in ("chart_*.png", "chart_*.svg", "chart_*.html", "chart_*.csv", "video_anatomy.*"):
        for old_f in charts_dir.glob(pat):
            try:
                old_f.unlink(missing_ok=True)
            except OSError:
                pass

    for idx, ch in enumerate(raw_charts, start=1):
        cid = f"chart_{idx:02d}"
        out_svg = charts_dir / f"{cid}.svg"
        out_png = charts_dir / f"{cid}_2x.png"
        out_html = charts_dir / f"{cid}.html"
        out_csv = charts_dir / f"{cid}.csv"

        raw_kind = str(ch.get("chart_kind") or "bar").strip()
        is_non_ledger_kind = raw_kind in (
            "payoff_matrix",
            "comparison_grid",
            "process_ladder",
            "proportional_ladder",
            "video_telemetry",
        ) or (
            str(plan.get("mode") or "") == "VISUAL_MATRICES_AND_STRUCTURES" and raw_kind == "table_card"
        )
        row_ledger = None if is_non_ledger_kind else active_ledger

        resolved_rows, dropped_fids = resolve_chart_rows_from_ledger(ch.get("data_rows") or [], row_ledger)
        all_dropped_fids.extend(dropped_fids)
        if row_ledger is not None and not resolved_rows:
            # Every fact_id on this chart was unverified/inadmissible -> drop chart cleanly!
            continue

        resolved_rows, downgrade_tc, policy_note = enforce_finance_policy(resolved_rows, active_policy)
        polarity_dir = _infer_chart_polarity(resolved_rows, ch)

        was_repaired = False
        compile_report: dict[str, Any] | None = None

        # v6.4+: Whenever an approved style kit exists, author ALL chart kinds natively in HTML+SVG
        # (INCLUDING `table_card`, `payoff_matrix`, `comparison_grid`, `process_ladder`, `proportional_ladder`, `video_telemetry`)!
        # Keep legacy `_render_table_card_svg()` strictly as emergency fallback when no style kit
        # exists or when HTML+SVG rendering fails.
        effective_kind = "table_card" if downgrade_tc else raw_kind
        should_use_html_svg = bool(
            active_kit
            and (
                effective_kind in (
                    "table_card",
                    "payoff_matrix",
                    "comparison_grid",
                    "process_ladder",
                    "proportional_ladder",
                    "video_telemetry",
                )
                or (1 <= len(resolved_rows) <= 15)
            )
        )
        if should_use_html_svg:
            item_for_html = {**ch, "chart_id": cid, "chart_kind": effective_kind}
            if policy_note and not item_for_html.get("subtitle"):
                item_for_html["subtitle"] = policy_note
            compile_report = _render_custom_html_svg_chart(
                chart_item=item_for_html,
                resolved_rows=resolved_rows,
                out_svg=out_svg,
                out_png=out_png,
                out_html=out_html,
                approved_kit=active_kit,
                run_dir=run_dir,
                session_dir=session_dir,
                fonts=vl_fonts,
                polarity_dir=polarity_dir,
            )
            if isinstance(compile_report, dict):
                was_repaired = bool(compile_report.get("repaired", False))

        if compile_report is None:
            was_repaired, compile_report = _compile_or_repair_chart(
                chart_item={**ch, "chart_id": cid},
                resolved_rows=resolved_rows,
                out_svg=out_svg,
                tokens=vl_tokens,
                max_repair_attempts=max_repair_attempts,
                fonts=vl_fonts,
                chart_grammar=chart_grammar,
                polarity_dir=polarity_dir,
                force_table_card=downgrade_tc,
                table_card_note=policy_note or "",
                transparent_vl=bool(active_kit),
            )

        if not compile_report.get("skip_svg_rasterize"):
            compiled_svgs.append(out_svg)
        _write_chart_csv(resolved_rows, out_csv)

        hero_lbl = _humanize_display_text(str(ch.get("highlight_label") or "").strip())
        if not hero_lbl and resolved_rows:
            hero_lbl = _resolve_hero_label(
                [{"label": r["label"], "value": r["value"]} for r in resolved_rows],
                "label",
                "value",
                "",
                polarity_dir,
            ) or ""

        primary_jump = resolve_chart_primary_jump(resolved_rows, hero_label=hero_lbl)
        ks = _humanize_display_text(str(ch.get("key_stat") or "").strip())
        ksl = _humanize_display_text(str(ch.get("key_stat_label") or "").strip())
        if not ks:
            ks, derived_lbl = _derive_key_stat({"data_rows": resolved_rows}, polarity_dir=polarity_dir)
            ksl = ksl or derived_lbl

        conflicts = [
            {
                "fact_id": r["fact_id"],
                "label": r["label"],
                "badge": r["conflict_badge"],
                "visual_value": r["conflict"].get("visual_value"),
                "spoken_value": r["conflict"].get("spoken_value"),
                "visual_text": r["conflict"].get("visual_text"),
                "spoken_text": r["conflict"].get("spoken_text"),
            }
            for r in resolved_rows
            if r.get("conflict_badge")
        ]

        render_kind = str(compile_report.get("render_kind") or "vega_lite")
        if render_kind == "table_card" or downgrade_tc:
            final_kind = "table_card"
        else:
            final_kind = raw_kind

        tcard_payload = compile_report.get("table_card")
        if tcard_payload is None and final_kind == "table_card":
            tcard_payload = _build_table_card_payload(ch, resolved_rows, footnote=policy_note or "")

        staged_item: dict[str, Any] = {
            "chart_id": cid,
            "title": _humanize_display_text(str(ch.get("title") or f"Chart {idx}").strip()),
            "subtitle": _humanize_display_text(str(ch.get("subtitle") or "").strip()),
            "takeaway": _humanize_display_text(str(ch.get("takeaway") or "").strip()),
            "chart_kind": final_kind,
            "render_kind": render_kind,
            "transparent_vl": bool(compile_report.get("transparent_vl", False)),
            "timestamp": primary_jump["timecode"],
            "timestamp_s": primary_jump["t_s"],
            "primary_jump": primary_jump,
            "source_quote": _humanize_display_text(str(ch.get("source_quote") or primary_jump.get("quote") or "").strip()),
            "story_step": len(staged_charts) + 1,
            "act_label": _normalize_act_label(str(ch.get("act_label") or ""), len(staged_charts) + 1, str(ch.get("title") or "")),
            "key_stat": ks[:24],
            "key_stat_label": " ".join(ksl.split()[:5])[:40],
            "narrative_bridge": _humanize_display_text(ch["narrative_bridge"]),
            "highlight_label": hero_lbl,
            "polarity_dir": polarity_dir,
            "policy_note": policy_note,
            "conflicts": conflicts,
            "svg_path": out_svg,
            "png_path_override": Path(compile_report["png_path"]) if compile_report.get("png_path") else None,
            "html_path": Path(compile_report["html_path"]) if compile_report.get("html_path") else None,
            "svg_inline": compile_report.get("svg_inline") or out_svg.read_text(encoding="utf-8"),
            "csv_path": out_csv,
            "data_rows": resolved_rows,
            "table_card": tcard_payload,
            "repaired": was_repaired,
            "fallback_used": bool(compile_report.get("fallback_used", False)),
            "compile_ok": bool(compile_report.get("passed", False)),
            "editorial_tier": compile_report.get("editorial_tier"),
            "prior_error": compile_report.get("prior_error"),
        }
        if ch.get("columns"):
            staged_item["columns"] = ch["columns"]
        if ch.get("matrix_rows"):
            staged_item["matrix_rows"] = ch["matrix_rows"]
        staged_charts.append(staged_item)

    png_map: dict[str, Path] = {}
    if rasterize and compiled_svgs:
        try:
            png_map = rasterize_svg_2x_for_typst(compiled_svgs, active_families=list(vl_fonts.values()))
        except Exception:
            png_map = {}

    ts_bust = int(time.time() * 1000)
    charts_out: list[dict[str, Any]] = []
    for item in staged_charts:
        cid = item["chart_id"]
        svg_name = item["svg_path"].name
        png_path = item["png_path_override"] or png_map.get(svg_name) or item["svg_path"].with_name(f"{cid}_2x.png")
        html_path = item.get("html_path")
        chart_entry: dict[str, Any] = {
            "chart_id": cid,
            "title": item["title"],
            "subtitle": item["subtitle"],
            "takeaway": item["takeaway"],
            "chart_kind": item["chart_kind"],
            "render_kind": item["render_kind"],
            "transparent_vl": item["transparent_vl"],
            "timestamp": item["timestamp"],
            "timestamp_s": item["timestamp_s"],
            "primary_jump": item["primary_jump"],
            "source_quote": item["source_quote"],
            "svg_url": f"/runs/{slug}/charts/{svg_name}?v={ts_bust}",
            "png_url": f"/runs/{slug}/charts/{png_path.name}?v={ts_bust}",
            "csv_url": f"/runs/{slug}/charts/{item['csv_path'].name}?v={ts_bust}",
            "svg_inline": item["svg_inline"],
            "data_rows": item["data_rows"],
            "table_card": item["table_card"],
            "story_step": item["story_step"],
            "act_label": item["act_label"],
            "key_stat": item["key_stat"],
            "key_stat_label": item["key_stat_label"],
            "narrative_bridge": item["narrative_bridge"],
            "highlight_label": item["highlight_label"],
            "polarity_dir": item["polarity_dir"],
            "policy_note": item["policy_note"],
            "conflicts": item["conflicts"],
            "compile_ok": item["compile_ok"],
            "repaired": item["repaired"],
            "fallback_used": item["fallback_used"],
            "editorial_tier": item["editorial_tier"],
            "prior_error": item["prior_error"],
        }
        if item.get("columns"):
            chart_entry["columns"] = item["columns"]
        if item.get("matrix_rows"):
            chart_entry["matrix_rows"] = item["matrix_rows"]
        if html_path is not None and html_path.is_file():
            chart_entry["html_url"] = f"/runs/{slug}/charts/{html_path.name}?v={ts_bust}"
        charts_out.append(chart_entry)

    tier = str((active_ledger or {}).get("tier") or ("T2" if charts_out else "T0"))
    status = str(plan.get("status_override") or ("ok" if charts_out else "insufficient_data"))
    manifest: dict[str, Any] = {
        "ok": True,
        "status": status,
        "tier": tier,
        "mode": str(plan.get("mode") or "QUANTITATIVE_SERIES"),
        "slug": slug,
        "title": deck_title,
        "summary": summary,
        "narrative_arc": narrative_arc,
        "story_acts": [c["act_label"] for c in charts_out],
        "spec_hash": style_meta["spec_hash"],
        "kit_hash": str(active_kit.get("kit_hash") or "") if active_kit else "",
        "style_kit_used": bool(active_kit),
        "archetype_id": style_meta["archetype_id"],
        "data_policy": active_policy,
        "theme_family": style_meta["theme_family"],
        "style_tokens": vl_tokens,
        "fonts": vl_fonts,
        "dropped_fact_ids": all_dropped_fids,
        "key_figures": _build_key_figures_panel(active_ledger) if active_ledger else [],
        "seconds": round(time.time() - t0, 1),
        "charts": charts_out,
    }
    if plan.get("honest_notice"):
        manifest["honest_notice"] = str(plan["honest_notice"])
    if plan.get("chart_strategy"):
        manifest["chart_strategy"] = str(plan["chart_strategy"])
    atomic_write_json(charts_dir / "charts_manifest.json", manifest)
    return manifest


def compile_data_charts_with_harness(
    pkg_data: dict[str, Any] | None = None,
    extracted_figures: list[Any] | None = None,  # kept for backwards-compat signature only; ignored in favor of LedgerV2
    runs_root: Path | str | None = None,
    lang_label: str = "English",
    style_refs_b64: list[str] | None = None,
    *,
    slug: str | None = None,
    session_dir: Path | str | None = None,
    style_spec_sha256: str | None = None,
    selected_chapters: list[Any] | None = None,
    job_id: str | None = None,
    rasterize: bool = True,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Synthesize, ledger-verify, compile, repair (or `table_card` fallback), and export Data Charts v2.

    Supports 3 domain-generic semantic modes driven by `video_brief.json` + `visual_facts.json`:
      - Mode A (`QUANTITATIVE_SERIES`): ledger-verified Vega-Lite / HTML+SVG charts.
      - Mode B (`VISUAL_MATRICES_AND_STRUCTURES`): payoff matrices, comparison grids & tables.
      - Mode C (`STORY_AND_PACING_TELEMETRY`): deterministic editing rhythm, audio & act telemetry.
    Preserves legacy T0 honest refusal + `video_anatomy` when no style kit or `video_brief` is present.
    """
    _ = extracted_figures  # B2: never rely on client spoken-number mining; LedgerV2 is authoritative
    t_start = time.time()
    pkg = pkg_data or {}
    vid_info = pkg.get("video") or {}
    sdir_path = Path(session_dir) if session_dir is not None else None
    vid_name = str(vid_info.get("nume") or vid_info.get("name") or pkg.get("title") or slug or (sdir_path.parent.name if sdir_path else "video"))
    resolved_slug = slug or (sdir_path.parent.name if sdir_path else "") or str(pkg.get("slug") or "") or _slugify(vid_name)

    root_dir = Path(runs_root) if runs_root is not None else (sdir_path.parent.parent if sdir_path else (WORKSPACE_ROOT / "runs"))
    run_dir = sdir_path.parent if sdir_path else (root_dir / resolved_slug)
    charts_dir = (Path(output_dir).resolve() / "charts") if output_dir is not None else (run_dir / "charts")
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen session style_spec + ledger
    set_compile_status(True, 1, 3, 18, "1/3 Reading Verified Data Ledger & Frozen StyleSpec", vid_name)
    tokens, fonts, style_meta = _load_frozen_style_and_policy(run_dir, pkg_data=pkg)
    if style_spec_sha256 and style_meta.get("spec_hash") and style_spec_sha256 != style_meta["spec_hash"]:
        # Reload style_spec.json directly in case style was re-frozen via /api/session/select_style
        tokens, fonts, style_meta = _load_frozen_style_and_policy(run_dir, pkg_data=pkg)
    ledger = _load_or_build_ledger(run_dir, pkg_data=pkg)
    data_policy = style_meta["data_policy"]
    chart_grammar = style_meta.get("chart_grammar") or {}

    # Load session.json & chapters
    sess: dict[str, Any] = dict(pkg) if isinstance(pkg, dict) else {}
    chapters: list[dict[str, Any]] = list(pkg.get("chapters") or pkg.get("capitole") or [])
    session_path = (sdir_path / "session.json") if sdir_path else (run_dir / "session" / "session.json")
    if session_path.is_file():
        try:
            loaded_sess = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(loaded_sess, dict):
                sess = loaded_sess
                if not chapters:
                    chapters = list(sess.get("chapters") or [])
                if vid_name == resolved_slug and isinstance(sess.get("video"), dict):
                    vid_name = str(sess["video"].get("name") or vid_name)
        except (OSError, json.JSONDecodeError):
            pass

    # Respect selected_chapters filter when passed from /api/compile_charts (handles dicts, ints, floats, or strings safely)
    if selected_chapters is not None and chapters:
        sel_nrs: set[int] = set()
        sel_titles: set[str] = set()
        for item in selected_chapters:
            if isinstance(item, dict):
                if item.get("selected") is False:
                    continue
                raw_nr = item.get("nr", item.get("chapter_nr", item.get("index")))
                if raw_nr is not None:
                    try:
                        sel_nrs.add(int(raw_nr))
                        continue
                    except (TypeError, ValueError):
                        pass
                t_str = str(item.get("title") or item.get("titlu") or "").strip().lower()
                if t_str:
                    sel_titles.add(t_str)
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                sel_nrs.add(int(item))
            elif isinstance(item, str):
                s_clean = item.strip()
                if not s_clean:
                    continue
                try:
                    sel_nrs.add(int(s_clean))
                except ValueError:
                    sel_titles.add(s_clean.lower())
        if sel_nrs or sel_titles:
            filtered_ch: list[dict[str, Any]] = []
            for idx_c, c in enumerate(chapters, start=1):
                if not isinstance(c, dict):
                    continue
                raw_cnr = c.get("nr", c.get("chapter_nr", c.get("index", idx_c)))
                cnr: int | None = None
                try:
                    cnr = int(raw_cnr) if raw_cnr is not None else idx_c
                except (TypeError, ValueError):
                    cnr = None
                ctitle = str(c.get("title") or c.get("titlu") or "").strip().lower()
                if (cnr is not None and cnr in sel_nrs) or (ctitle and ctitle in sel_titles):
                    filtered_ch.append(c)
            if filtered_ch:
                chapters = filtered_ch

    tier = str(ledger.get("tier") or "T0")
    active_kit = _load_optional_approved_style_kit(run_dir, session_dir=sdir_path)
    effective_sdir = sdir_path if sdir_path is not None else (run_dir / "session")
    visual_facts, video_brief = _load_or_build_v64_context(
        effective_sdir if effective_sdir.is_dir() else None,
        sess=sess,
        ledger=ledger,
        selected_chapters=selected_chapters,
        has_style_kit=bool(active_kit),
    )

    strategy = str((video_brief or {}).get("chart_strategy") or "").strip().upper()
    vf_items = [it for it in ((visual_facts or {}).get("frames") or (visual_facts or {}).get("items") or []) if isinstance(it, dict)]
    matrix_kinds = {"payoff_matrix", "data_table", "equation_proof", "architecture_diagram"}
    has_visual_matrices = any(
        str(it.get("visual_kind") or "") in matrix_kinds
        and (it.get("chart_worthy", True) or it.get("table_rows") or it.get("relationships") or it.get("exact_transcription"))
        for it in vf_items
    )

    # ------------------------------------------------------------------
    # Mode B: VISUAL_MATRICES_AND_STRUCTURES
    # ------------------------------------------------------------------
    if strategy == "VISUAL_MATRICES_AND_STRUCTURES" or (tier in ("T0", "T1") and has_visual_matrices):
        set_compile_status(
            True, 2, 3, 45,
            "2/3 Synthesizing Visual Matrices & Structures",
            f"Extracting domain matrices & comparison grids ({len(vf_items)} visual frames)",
        )
        dur_s = float((sess.get("video") or {}).get("duration_s") or 0.0) if isinstance(sess.get("video"), dict) else 0.0
        mode_b_plan = _synthesize_visual_matrices_plan(
            vid_name=vid_name,
            lang_label=lang_label,
            run_dir=run_dir,
            session_dir=sdir_path,
            video_brief=video_brief,
            visual_facts=visual_facts,
            chapters=chapters,
            ledger=ledger,
            approved_kit=active_kit,
            duration_s=dur_s,
            session=sess,
        )
        if mode_b_plan.get("charts"):
            mode_b_plan["mode"] = "VISUAL_MATRICES_AND_STRUCTURES"
            mode_b_plan["chart_strategy"] = strategy or "VISUAL_MATRICES_AND_STRUCTURES"
            set_compile_status(True, 3, 3, 78, "3/3 Rendering Video-Native Visual Structures", vid_name)
            res_b = compile_charts_from_plan(
                plan=mode_b_plan,
                slug=resolved_slug,
                runs_root=root_dir,
                style_dna=pkg.get("style_dna") if isinstance(pkg.get("style_dna"), dict) else None,
                vid_name=vid_name,
                max_repair_attempts=1,
                t_start=t_start,
                ledger=ledger,
                data_policy=data_policy,
                rasterize=rasterize,
                session_dir=sdir_path,
                approved_style_kit=active_kit,
                output_dir=output_dir,
            )
            res_b["video_brief_used"] = bool(video_brief)
            res_b["visual_facts_used"] = bool(visual_facts)
            atomic_write_json(charts_dir / "charts_manifest.json", res_b)
            set_compile_status(False, 3, 3, 100, "Visual Matrices & Structures Ready!", vid_name)
            return res_b

    # ------------------------------------------------------------------
    # Mode C: STORY_AND_PACING_TELEMETRY (or legacy T0 Video Anatomy when no style kit / brief)
    # ------------------------------------------------------------------
    if strategy == "STORY_AND_PACING_TELEMETRY" or tier == "T0":
        if active_kit is None and video_brief is None and tier == "T0":
            # Purge any prior run's charts before writing legacy T0 video_anatomy
            for pat in ("chart_*.png", "chart_*.svg", "chart_*.html", "chart_*.csv", "video_anatomy.*"):
                for old_f in charts_dir.glob(pat):
                    try:
                        old_f.unlink(missing_ok=True)
                    except OSError:
                        pass
            # Legacy v5 T0 Honest Refusal + deterministic clickable `video_anatomy`
            anatomy_chart = build_video_anatomy_chart(
                video_anatomy=ledger.get("video_anatomy") or [],
                charts_dir=charts_dir,
                slug=resolved_slug,
                tokens=tokens,
                fonts=fonts,
                chart_grammar=chart_grammar,
                rasterize=rasterize,
            )
            notice = _build_t0_honest_notice(ledger)
            manifest: dict[str, Any] = {
                "ok": True,
                "status": "insufficient_data",
                "tier": "T0",
                "mode": "HONEST_T0",
                "slug": resolved_slug,
                "title": f"{vid_name} — Video Anatomy",
                "summary": notice,
                "honest_notice": notice,
                "narrative_arc": notice,
                "story_acts": [anatomy_chart["act_label"]] if anatomy_chart else [],
                "spec_hash": style_meta["spec_hash"],
                "archetype_id": style_meta["archetype_id"],
                "data_policy": data_policy,
                "theme_family": style_meta["theme_family"],
                "style_tokens": tokens,
                "fonts": fonts,
                "key_figures": [],
                "rejected_count": len(ledger.get("rejected_facts") or []),
                "video_anatomy": ledger.get("video_anatomy") or [],
                "seconds": round(time.time() - t_start, 1),
                "charts": [anatomy_chart] if anatomy_chart else [],
            }
            atomic_write_json(charts_dir / "charts_manifest.json", manifest)
            set_compile_status(False, 3, 3, 100, "Data Charts: Honest T0 Video Anatomy Ready", vid_name)
            return manifest

        set_compile_status(
            True, 2, 3, 50,
            "2/3 Computing Verified Story & Pacing Telemetry",
            "Analyzing shot-cut rhythm, audio dynamics & act breakdown",
        )
        telemetry_plan = build_story_pacing_telemetry(
            sess,
            ledger=ledger,
            selected_chapters=selected_chapters,
        )
        # Mode B+ safety net: if Mode C telemetry produces < 2 substantive charts
        # (e.g., after filtering equal auto-chunks & single-camera low-cut noise),
        # automatically fall back to Mode B+ Conceptual Frameworks so T0 lessons/talks
        # NEVER output empty or degenerate telemetry!
        if len(telemetry_plan.get("charts") or []) < 2:
            set_compile_status(
                True, 2, 3, 55,
                "2/3 Synthesizing Mode B+ Conceptual Frameworks",
                "Telemetry had <2 substantive signals; switching to conceptual frameworks",
            )
            dur_s = float((sess.get("video") or {}).get("duration_s") or 0.0) if isinstance(sess.get("video"), dict) else 0.0
            mode_b_fallback = _synthesize_visual_matrices_plan(
                vid_name=vid_name,
                lang_label=lang_label,
                run_dir=run_dir,
                session_dir=sdir_path,
                video_brief=video_brief,
                visual_facts=visual_facts,
                chapters=chapters,
                ledger=ledger,
                approved_kit=active_kit,
                duration_s=dur_s,
                session=sess,
            )
            if mode_b_fallback.get("charts"):
                mode_b_fallback["mode"] = "VISUAL_MATRICES_AND_STRUCTURES"
                mode_b_fallback["chart_strategy"] = "VISUAL_MATRICES_AND_STRUCTURES"
                set_compile_status(True, 3, 3, 80, "3/3 Rendering Conceptual Visual Frameworks", vid_name)
                res_b_fb = compile_charts_from_plan(
                    plan=mode_b_fallback,
                    slug=resolved_slug,
                    runs_root=root_dir,
                    style_dna=pkg.get("style_dna") if isinstance(pkg.get("style_dna"), dict) else None,
                    vid_name=vid_name,
                    max_repair_attempts=1,
                    t_start=t_start,
                    ledger=ledger,
                    data_policy=data_policy,
                    rasterize=rasterize,
                    session_dir=sdir_path,
                    approved_style_kit=active_kit,
                    output_dir=output_dir,
                )
                res_b_fb["video_brief_used"] = bool(video_brief)
                res_b_fb["visual_facts_used"] = bool(visual_facts)
                res_b_fb["fallback_from_telemetry"] = True
                atomic_write_json(charts_dir / "charts_manifest.json", res_b_fb)
                set_compile_status(False, 3, 3, 100, "Conceptual Visual Frameworks Ready!", vid_name)
                return res_b_fb

        telemetry_plan["chart_strategy"] = strategy or "STORY_AND_PACING_TELEMETRY"
        telemetry_plan["status_override"] = "insufficient_data" if tier == "T0" else "ok"
        set_compile_status(True, 3, 3, 80, "3/3 Rendering Video-Native Telemetry Charts", vid_name)
        res_c = compile_charts_from_plan(
            plan=telemetry_plan,
            slug=resolved_slug,
            runs_root=root_dir,
            style_dna=pkg.get("style_dna") if isinstance(pkg.get("style_dna"), dict) else None,
            vid_name=vid_name,
            max_repair_attempts=1,
            t_start=t_start,
            ledger=ledger,
            data_policy=data_policy,
            rasterize=rasterize,
            session_dir=sdir_path,
            approved_style_kit=active_kit,
            output_dir=output_dir,
        )
        res_c["video_anatomy"] = ledger.get("video_anatomy") or []
        res_c["rejected_count"] = len(ledger.get("rejected_facts") or [])
        res_c["video_brief_used"] = bool(video_brief)
        res_c["visual_facts_used"] = bool(visual_facts)
        atomic_write_json(charts_dir / "charts_manifest.json", res_c)
        set_compile_status(False, 3, 3, 100, "Story & Pacing Telemetry Ready!", vid_name)
        return res_c

    # ------------------------------------------------------------------
    # Mode A (T1): Key Figures Panel + Optional Single Chart (if >=2 comparable)
    # ------------------------------------------------------------------
    if tier == "T1":
        key_figures = _build_key_figures_panel(ledger)
        unit_counts = Counter(
            (str(f.get("unit") or "").lower(), str(f.get("value_format") or "number"))
            for f in (ledger.get("facts") or [])
        )
        has_pair = any(cnt >= 2 for cnt in unit_counts.values())
        charts_out: list[dict[str, Any]] = []
        plan_title = f"{vid_name} — Key Figures"
        plan_summary = f"Extracted {len(key_figures)} verified quantitative figure(s) from this video."
        plan_arc = plan_summary

        if not has_pair:
            for pat in ("chart_*.png", "chart_*.svg", "chart_*.html", "chart_*.csv", "video_anatomy.*"):
                for old_f in charts_dir.glob(pat):
                    try:
                        old_f.unlink(missing_ok=True)
                    except OSError:
                        pass

        if has_pair:
            set_compile_status(
                True, 2, 3, 45,
                "2/3 Synthesizing T1 Key-Figure Chart",
                f"Authoring ledger-verified spec ({len(key_figures)} verified facts)",
            )
            context_block = _format_ledger_context(
                ledger, chapters, video_brief=video_brief, visual_facts=visual_facts
            )
            prompt = _build_charts_synthesis_prompt(
                vid_name,
                lang_label,
                tokens,
                context_block,
                fonts,
                data_policy=data_policy,
                target_chart_count="1",
                video_brief=video_brief,
            )
            try:
                llm_resp = query_claude_sdk_json(
                    prompt=prompt,
                    schema=DATA_CHARTS_SCHEMA,
                    system_prompt=(
                        "You are a Principal Data Journalist and Vega-Lite Architect. "
                        "Create at most ONE strictly ledger-grounded chart comparing the verified facts."
                    ),
                    images_b64=None,
                    effort="low",
                    model="claude-opus-5-5",
                    timeout_s=90.0,
                )
                set_compile_status(True, 3, 3, 78, "3/3 Compiling & Verifying Charts", vid_name)
                plan = llm_resp.get("result") or {}
                plan["charts"] = list(plan.get("charts") or [])[:1]
                plan["mode"] = "QUANTITATIVE_SERIES"
                plan["chart_strategy"] = strategy or "QUANTITATIVE_SERIES"
                sub = compile_charts_from_plan(
                    plan=plan,
                    slug=resolved_slug,
                    runs_root=root_dir,
                    style_dna=pkg.get("style_dna") if isinstance(pkg.get("style_dna"), dict) else None,
                    vid_name=vid_name,
                    max_repair_attempts=1,
                    t_start=t_start,
                    ledger=ledger,
                    data_policy=data_policy,
                    rasterize=rasterize,
                    session_dir=sdir_path,
                    approved_style_kit=active_kit,
                    output_dir=output_dir,
                )
                charts_out = sub.get("charts") or []
                plan_title = sub.get("title") or plan_title
                plan_summary = sub.get("summary") or plan_summary
                plan_arc = sub.get("narrative_arc") or plan_arc
            except Exception:
                charts_out = []

        manifest = {
            "ok": True,
            "status": "key_figures",
            "tier": "T1",
            "mode": "QUANTITATIVE_SERIES",
            "chart_strategy": strategy or "QUANTITATIVE_SERIES",
            "video_brief_used": bool(video_brief),
            "visual_facts_used": bool(visual_facts),
            "slug": resolved_slug,
            "title": plan_title,
            "summary": plan_summary,
            "narrative_arc": plan_arc,
            "story_acts": [c["act_label"] for c in charts_out],
            "spec_hash": style_meta["spec_hash"],
            "archetype_id": style_meta["archetype_id"],
            "data_policy": data_policy,
            "theme_family": style_meta["theme_family"],
            "style_tokens": tokens,
            "fonts": fonts,
            "key_figures": key_figures,
            "video_anatomy": ledger.get("video_anatomy") or [],
            "seconds": round(time.time() - t_start, 1),
            "charts": charts_out,
        }
        atomic_write_json(charts_dir / "charts_manifest.json", manifest)
        set_compile_status(False, 3, 3, 100, "Data Charts Ready (T1 Key Figures)", vid_name)
        return manifest

    # ------------------------------------------------------------------
    # Mode A (T2): Full 3-5 Chart Narrative Data Story (Strictly Ledger-Grounded)
    # ------------------------------------------------------------------
    set_compile_status(
        True, 2, 3, 42,
        "2/3 Synthesizing Narrative Data Story",
        f"Authoring 3–5 ledger-verified charts ({len(ledger.get('facts') or [])} facts)",
    )
    context_block = _format_ledger_context(
        ledger, chapters, video_brief=video_brief, visual_facts=visual_facts
    )
    prompt = _build_charts_synthesis_prompt(
        vid_name,
        lang_label,
        tokens,
        context_block,
        fonts,
        data_policy=data_policy,
        target_chart_count="3-5",
        video_brief=video_brief,
    )
    llm_resp = query_claude_sdk_json(
        prompt=prompt,
        schema=DATA_CHARTS_SCHEMA,
        system_prompt=(
            "You are a Principal Data Journalist and Vega-Lite Visualization Architect. "
            "Every plotted datum MUST reference exact `fact_ids` from `<verified_data_ledger>`. "
            "Never invent numbers or timestamps, never duplicate rounded vs exact values for the same entity, "
            "and always format scientific numbers editorially (never raw float e-notation)."
        ),
        images_b64=None,
        effort="low",
        model="claude-opus-5-5",
        timeout_s=90.0,
    )
    set_compile_status(True, 3, 3, 76, "3/3 Compiling, Verifying & Rasterizing Charts", vid_name)
    plan = llm_resp.get("result") or {}
    plan["mode"] = "QUANTITATIVE_SERIES"
    plan["chart_strategy"] = strategy or "QUANTITATIVE_SERIES"
    res_manifest = compile_charts_from_plan(
        plan=plan,
        slug=resolved_slug,
        runs_root=root_dir,
        style_dna=pkg.get("style_dna") if isinstance(pkg.get("style_dna"), dict) else None,
        vid_name=vid_name,
        max_repair_attempts=1,
        t_start=t_start,
        ledger=ledger,
        data_policy=data_policy,
        rasterize=rasterize,
        session_dir=sdir_path,
        approved_style_kit=active_kit,
        output_dir=output_dir,
    )
    res_manifest["video_brief_used"] = bool(video_brief)
    res_manifest["visual_facts_used"] = bool(visual_facts)
    atomic_write_json(charts_dir / "charts_manifest.json", res_manifest)
    set_compile_status(False, 3, 3, 100, "Data Charts Ready!", vid_name)
    return res_manifest
