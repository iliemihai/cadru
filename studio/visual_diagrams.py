"""Deterministic editorial SVG diagram engine (visual-first infographic plates).

Turns small structured JSON specs into crisp, zero-overlap editorial diagrams
(Information-is-Beautiful / NYT-graphics style) on a 780-wide viewBox:

    causal_flow        numbered mechanism stages + flow arrows (horizontal / serpentine)
    scale_ladder       log / linear order-of-magnitude ladder with target glow + ratio bracket
    concept_map        hero hub + Bezier links to glyph satellite nodes with metric pills
    visual_comparison  side-by-side hero numbers, proportional meters, delta arc callout
    visual_timeline    curved milestone ribbon with sized markers and date badges

Every text block is wrapped against its explicit box width using real font metrics
(PIL + the bundled TTFs, `textwrap` fallback), and every rendered text line is recorded
so `verify_layout` can prove: no line wider than its box, nothing outside the viewBox,
no text/text collisions and no text crossing a foreign node/card.

Public API
----------
DIAGRAM_SPEC_SCHEMA            strict JSON schema for ONE spec (flat union)
DIAGRAM_SPECS_ARRAY_SCHEMA     array (4-6) of DIAGRAM_SPEC_SCHEMA
render_visual_diagram_svg(spec, tokens) -> str
render_visual_diagram_with_report(spec, tokens) -> (svg, report)
compile_visual_diagram_to_png(spec, tokens, out_dir, stem=None) -> dict   (never raises)
compile_visual_diagrams_batch(specs, tokens, out_dir) -> list[dict]       (one browser launch)
"""

from __future__ import annotations

from contextvars import ContextVar
import hashlib
import html
import json
import math
import re
import textwrap
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from PIL import ImageFont
except Exception:  # pragma: no cover
    ImageFont = None  # type: ignore

W = 780
M = 32
MAX_H = 900
FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"

KINDS = [
    "causal_flow",
    "scale_ladder",
    "concept_map",
    "visual_comparison",
    "visual_timeline",
    "point_counterpoint",
]
ICONS = [
    "atom", "clock", "wave", "laser", "orbit", "mountain", "satellite", "gear", "bolt",
    "globe", "target", "layers", "eye", "chart", "crystal", "thermometer", "link", "ruler",
    # +31 domain-neutral / F1 / music / code icons
    "person", "team", "chat", "quote", "money", "trend_up", "cart", "box",
    "code", "server", "cloud", "shield", "lock", "checklist", "calendar", "lightbulb",
    "flag", "rocket", "heart", "play", "mic", "book", "flask", "leaf",
    "flag_checkered", "stopwatch", "trophy", "warning_triangle", "gauge", "music_note", "terminal",
]

# ==============================================================================
# Schema
# ==============================================================================

_STR = {"type": "string"}
# Keep icon unconstrained in JSON Schema to avoid huge 49-branch CFG enums in Structured Outputs;
# valid icon names are listed in the prompt and unknown icons cleanly fall back in _glyph().
_ICON = {"type": "string"}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


DIAGRAM_SPEC_SCHEMA: dict[str, Any] = _obj({
    "diagram_id": {"type": "string", "description": "short slug, unique within the poster"},
    "kind": {"type": "string", "enum": KINDS},
    "title": {"type": "string", "description": "plate headline, <= 8 words"},
    "subtitle": {"type": "string", "description": "one-line dek, <= 14 words (may be empty)"},
    "layout": {"type": "string", "enum": ["horizontal", "serpentine"], "description": "causal_flow only"},
    "orientation": {"type": "string", "enum": ["vertical", "horizontal"], "description": "scale_ladder only"},
    "unit": {"type": "string", "description": "scale_ladder unit label, e.g. 'ticks per second'"},
    "log_scale": {"type": "boolean", "description": "scale_ladder / visual_comparison: log10 bar lengths"},
    "polarity_dir": {
        "type": "string",
        "enum": ["higher_better", "lower_better", "neutral"],
        "description": "higher_better (default), lower_better (auto-highlights min, e.g. pit stop / lap time / error), or neutral",
    },
    "callout": {"type": "string", "description": "scale_ladder ratio badge, e.g. '56,000x faster'"},
    "metric_label": {"type": "string", "description": "visual_comparison: what the hero numbers measure"},
    "delta_label": {"type": "string", "description": "visual_comparison delta arc label, e.g. '100x more precise'"},
    "hub": _obj({"label": _STR, "caption": _STR}),
    "stages": {"type": "array", "description": "causal_flow: 3-5 stages", "items": _obj({
        "label": {"type": "string", "description": "3-5 words"},
        "caption": {"type": "string", "description": "<= 10 words"},
        "icon": _ICON,
    })},
    "flow_labels": {"type": "array", "description": "causal_flow: len(stages)-1 arrow labels, <= 3 words", "items": _STR},
    "items": {"type": "array", "description": "scale_ladder (3-7) or visual_comparison (2-3)", "items": _obj({
        "label": {"type": "string", "description": "<= 5 words"},
        "value": {"type": "number", "description": "positive numeric magnitude used for bar length"},
        "display": {"type": "string", "description": "human label of the value, e.g. '518 THz' or '10^-18'"},
        "caption": {"type": "string", "description": "visual_comparison: <= 10 words (else empty)"},
        "highlight": {"type": "boolean"},
    })},
    "nodes": {"type": "array", "description": "concept_map: 3-6 satellites", "items": _obj({
        "label": {"type": "string", "description": "<= 4 words"},
        "metric": {"type": "string", "description": "one key number/fact, <= 5 words"},
        "icon": _ICON,
        "link_label": {"type": "string", "description": "<= 2 words or empty"},
    })},
    "events": {"type": "array", "description": "visual_timeline: 4-6 milestones", "items": _obj({
        "date": {"type": "string", "description": "year / timestamp badge"},
        "label": {"type": "string", "description": "4-8 words"},
        "value": {"type": "number", "description": "relative importance for marker size; 0 = default"},
        "highlight": {"type": "boolean"},
    })},
    "pairs": {"type": "array", "description": "point_counterpoint: 2-4 qualitative debate/comparison pairs (no fake scores)", "items": _obj({
        "topic": {"type": "string", "description": "dimension or question, <= 5 words"},
        "point": {"type": "string", "description": "side A claim, <= 14 words"},
        "counterpoint": {"type": "string", "description": "side B claim, <= 14 words"},
        "speaker_a": {"type": "string", "description": "side A label/speaker, <= 3 words"},
        "speaker_b": {"type": "string", "description": "side B label/speaker, <= 3 words"},
    })},
})

DIAGRAM_SPECS_ARRAY_SCHEMA: dict[str, Any] = {
    "type": "array", "description": "4-6 visual diagram specs", "items": DIAGRAM_SPEC_SCHEMA,
}

# ==============================================================================
# Colour helpers & token normalisation
# ==============================================================================


def _hex(c: Any, default: str) -> str:
    s = str(c or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        return s.lower()
    if re.fullmatch(r"#[0-9a-fA-F]{3}", s):
        return "#" + "".join(ch * 2 for ch in s[1:]).lower()
    return default


def _rgb(h: str) -> tuple[int, int, int]:
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def _mix(a: str, b: str, t: float) -> str:
    ra, ga, ba = _rgb(a)
    rb, gb, bb = _rgb(b)
    return "#%02x%02x%02x" % (round(ra + (rb - ra) * t), round(ga + (gb - ga) * t), round(ba + (bb - ba) * t))


def _lum(h: str) -> float:
    def ch(v: int) -> float:
        c = v / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _rgb(h)
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _ratio(a: str, b: str) -> float:
    la, lb = _lum(a), _lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _ensure(fg: str, bg: str, min_ratio: float) -> str:
    if _ratio(fg, bg) >= min_ratio:
        return fg
    target = "#fcfaf5" if _lum(bg) < 0.36 else "#141218"
    for step in range(1, 25):
        cand = _mix(fg, target, step / 24.0)
        if _ratio(cand, bg) >= min_ratio:
            return cand
    return target


def _best_on(bg: str, *cands: str) -> str:
    return max(cands, key=lambda c: _ratio(c, bg))


def _safe_weight(v: Any, default: int = 400) -> int:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return int(round(float(v))) if math.isfinite(float(v)) else default
    s = str(v).strip().lower()
    if s in ("bold", "heavy"):
        return 700
    if s in ("semibold", "demibold", "medium"):
        return 600
    if s in ("regular", "normal"):
        return 400
    try:
        return int(round(float(s)))
    except Exception:
        return default


def _safe_radius(v: Any, default: float = 12.0) -> float:
    if isinstance(v, bool) or v is None:
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def normalize_tokens(tokens: dict[str, Any] | None) -> dict[str, Any]:
    """Accept StyleSpec v2, `typst_engine.extract_palette_tokens`, or plain diagram tokens."""
    t = dict(tokens or {})
    # Native StyleSpec v2 dict (schema_version == 2 or nested `colors` dict)
    if t.get("schema_version") == 2 or isinstance(t.get("colors"), dict):
        colors = t.get("colors") or {}
        fonts = t.get("fonts") or {}
        geom = t.get("geometry") or {}
        cat = list(colors.get("chart_categorical") or [])
        bg = _hex(colors.get("surface"), "#f8f9fa")
        bg2 = _hex(colors.get("surface_alt"), _mix(bg, "#000000", 0.06))
        ink = _hex(colors.get("ink_body"), "#14161f")
        dark_bg = _lum(bg) < 0.3
        card = _hex(colors.get("surface"), "#ffffff") if not dark_bg else _mix(bg, "#ffffff", 0.06)
        ink = _ensure(ink, card, 7.0)
        muted = _ensure(_hex(colors.get("ink_muted"), _mix(ink, card, 0.38)), card, 4.6)
        line = _hex(colors.get("line"), _mix(ink, bg, 0.80))
        accent_raw = _hex(colors.get("accent_fill") or colors.get("accent_text"), "#2563eb")
        accent = _ensure(accent_raw, card, 3.2)
        accent_text = _ensure(_hex(colors.get("accent_text"), accent_raw), card, 4.6)
        warm = _hex(cat[1] if len(cat) > 1 else colors.get("accent_fill"), "#d97706")
        cool = _ensure(_hex(cat[2] if len(cat) > 2 else (cat[0] if cat else "#0284c7"), "#0284c7"), card, 3.0)
        deep = _hex(colors.get("dark_panel"), "")
        if not deep or _ratio(deep, card) < 4.5:
            deep = _ensure(_mix(accent, "#000000", 0.35), card, 6.0)
        brand_mode = str(colors.get("brand_mode") or "ARCHETYPE_DEFAULT").upper()
        brand_raw = colors.get("brand_accent_raw")
        if brand_mode == "BRAND_BAND" and isinstance(brand_raw, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", brand_raw.strip()):
            deep = _hex(brand_raw, deep)
        return {
            "bg": bg, "bg2": bg2, "card": card, "ink": ink, "muted": muted, "line": line,
            "accent": accent, "warm": warm, "cool": cool,
            "accent_text": accent_text,
            "accent_text_bg": _ensure(accent_text, bg, 4.6),
            "muted_bg": _ensure(muted, bg, 4.6),
            "ink_bg": _ensure(ink, bg, 7.0),
            "on_accent": _best_on(accent, "#ffffff", "#141218", ink, card),
            "on_ink": _best_on(ink, card, "#ffffff"),
            "warm_soft": _mix(warm, card, 0.72),
            "deep": deep,
            "on_deep": _best_on(deep, "#ffffff", "#141218", card, ink),
            "accent_soft": _mix(accent, card, 0.84),
            "cool_soft": _mix(cool, card, 0.80),
            "radius_card": _safe_radius(geom.get("radius_card"), 12.0),
            "font_display": str(fonts.get("display") or "Source Serif 4"),
            "font_display_weight": _safe_weight(fonts.get("display_weight"), 700),
            "font_body": str(fonts.get("body") or "Inter"),
            "font_body_weight": _safe_weight(fonts.get("body_weight"), 400),
            "font_mono": str(fonts.get("mono") or "JetBrains Mono"),
        }

    if "surface" in t or "ink_surface" in t:
        bg = _hex(t.get("surface"), "#f4ece1")
        bg2 = _hex(t.get("surface_alt"), _mix(bg, "#000000", 0.07))
        ink = _hex(t.get("ink_surface"), "#1c1917")
    else:
        bg = _hex(t.get("bg1"), "#f4efe6")
        bg2 = _hex(t.get("bg2"), _mix(bg, "#000000", 0.07))
        ink = _hex(t.get("ink"), "#1f1b16")
    dark_bg = _lum(bg) < 0.3
    card = _hex(t.get("card") if "card" in t else None, _mix(bg, "#ffffff" if not dark_bg else "#000000", 0.55 if not dark_bg else 0.25))
    ink = _ensure(ink, card, 7.0)
    muted = _ensure(_hex(t.get("ink_muted") or t.get("muted"), _mix(ink, card, 0.38)), card, 4.8)
    line = _hex(t.get("line"), _mix(ink, bg, 0.80))
    accent = _ensure(_hex(t.get("accent_fill") or t.get("accent"), "#b8532c"), card, 3.6)
    warm = _hex(t.get("warm"), "#d9a441")
    cool = _ensure(_hex(t.get("cool"), "#3b82a6"), card, 3.0)
    deep = _hex(t.get("callout") or t.get("brand_band_bg") or (t.get("bg2") if "surface" in t else None), "")
    if not deep or _ratio(deep, card) < 4.5:
        deep = _ensure(_mix(accent, "#000000", 0.35), card, 6.0)
    return {
        "bg": bg, "bg2": bg2, "card": card, "ink": ink, "muted": muted, "line": line,
        "accent": accent, "warm": warm, "cool": cool,
        "accent_text": _ensure(_hex(t.get("accent"), accent), card, 4.6),
        "accent_text_bg": _ensure(_hex(t.get("accent"), accent), bg, 4.6),
        "muted_bg": _ensure(muted, bg, 4.6),
        "ink_bg": _ensure(ink, bg, 7.0),
        "on_accent": _best_on(accent, "#ffffff", "#141218", ink, card),
        "on_ink": _best_on(ink, card, "#ffffff"),
        "warm_soft": _mix(warm, card, 0.72),
        "deep": deep,
        "on_deep": _best_on(deep, "#ffffff", "#141218", card, ink),
        "accent_soft": _mix(accent, card, 0.84),
        "cool_soft": _mix(cool, card, 0.80),
        "radius_card": _safe_radius(t.get("radius_card"), 14.0),
        "font_display": str(t.get("font_display") or "Source Serif 4"),
        "font_display_weight": _safe_weight(t.get("font_display_weight"), 700),
        "font_body": str(t.get("font_body") or "Inter"),
        "font_body_weight": _safe_weight(t.get("font_body_weight"), 400),
        "font_mono": str(t.get("font_mono") or "JetBrains Mono"),
    }


# ==============================================================================
# Font metrics & wrapping (1000px PIL cached strictly by TTF path, StyleSpec-driven)
# ==============================================================================

_UTILITY_FALLBACK = "'STIX Two Math', 'Noto Sans Symbols 2', 'Noto Music'"
_MANIFEST_CACHE: list[dict[str, Any]] | None = None


def _manifest_entries() -> list[dict[str, Any]]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is not None:
        return _MANIFEST_CACHE
    try:
        from studio.font_truth import load_font_manifest
        _MANIFEST_CACHE = list(load_font_manifest().get("entries") or [])
        return _MANIFEST_CACHE
    except Exception:
        pass
    mp = FONTS_DIR / "manifest.json"
    if mp.is_file():
        _MANIFEST_CACHE = list(json.loads(mp.read_text(encoding="utf-8")).get("entries") or [])
    else:
        _MANIFEST_CACHE = []
    return _MANIFEST_CACHE


def _resolve_font_path(family: str, weight: int = 400, style: str = "normal") -> Path:
    fam = str(family or "Inter").strip().strip("'\"")
    try:
        from studio.font_truth import resolve_font_file
        p = resolve_font_file(fam, weight=weight, style=style)
        if p and Path(p).is_file():
            return Path(p)
    except Exception:
        pass
    entries = _manifest_entries()
    low = fam.lower()
    cands = [e for e in entries if str(e.get("family") or "").lower() == low]
    if not cands:
        cands = [e for e in entries if low in str(e.get("family") or "").lower()]
    if cands:
        sc = [e for e in cands if str(e.get("style") or "normal").lower() == style] or cands
        best = min(sc, key=lambda e: abs(int(e.get("weight", 400)) - weight))
        p = FONTS_DIR / str(best.get("file") or "")
        if p.is_file():
            return p
    # Fallback to Inter / JetBrains Mono
    for fn in ("JetBrainsMono-Regular.ttf" if "mono" in low else "Inter-Regular.ttf", "Inter-Regular.ttf"):
        p = FONTS_DIR / fn
        if p.is_file():
            return p
    return FONTS_DIR / "Inter-Regular.ttf"


def _css_stack(family: str, generic: str) -> str:
    fam = str(family or "Inter").strip().strip("'\"")
    return f"'{fam}', {_UTILITY_FALLBACK}, {generic}"


def build_font_roles(tokens: dict[str, Any] | None = None) -> dict[str, tuple[Path, str, int, str]]:
    """Build role -> (ttf_path, css_family_stack, weight, style) dynamically from StyleSpec v2 tokens."""
    t = tokens or {}
    f_disp = str(t.get("font_display") or "Source Serif 4")
    w_disp = int(t.get("font_display_weight") or 700)
    f_body = str(t.get("font_body") or "Inter")
    w_body = int(t.get("font_body_weight") or 400)
    f_mono = str(t.get("font_mono") or "JetBrains Mono")

    disp_stack = _css_stack(f_disp, "serif")
    body_stack = _css_stack(f_body, "sans-serif")
    mono_stack = _css_stack(f_mono, "monospace")

    return {
        "serif_b": (_resolve_font_path(f_disp, w_disp, "normal"), disp_stack, w_disp, "normal"),
        "serif": (_resolve_font_path(f_disp, 400, "normal"), disp_stack, 400, "normal"),
        "serif_i": (_resolve_font_path(f_disp, 400, "italic"), disp_stack, 400, "italic"),
        "sans_m": (_resolve_font_path(f_body, 600, "normal"), body_stack, 600, "normal"),
        "sans": (_resolve_font_path(f_body, w_body, "normal"), body_stack, w_body, "normal"),
        "mono": (_resolve_font_path(f_mono, 400, "normal"), mono_stack, 400, "normal"),
    }


ROLES: dict[str, tuple[Path, str, int, str]] = build_font_roles()
_ACTIVE_ROLES: ContextVar[dict[str, tuple[Path, str, int, str]] | None] = ContextVar("_vd_active_roles", default=None)


def _cur_roles() -> dict[str, tuple[Path, str, int, str]]:
    return _ACTIVE_ROLES.get() or ROLES


@lru_cache(maxsize=None)
def _pil_font_1000(font_path_str: str):
    """Cache PIL FreeTypeFont strictly by resolved file path at 1000px (NEVER by role name)."""
    if ImageFont is None:
        return None
    try:
        return ImageFont.truetype(font_path_str, 1000)
    except Exception:
        return None


def text_width(s: str, role: str, size: float, ls: float = 0.0,
               roles: dict[str, tuple[Path, str, int, str]] | None = None) -> float:
    s = str(s)
    rmap = roles or _cur_roles()
    ttf_path = rmap.get(role, rmap["sans"])[0]
    try:
        from studio.font_truth import measure_text_pil_1000
        w, _ = measure_text_pil_1000(s, ttf_path, float(size))
        w = float(w)
    except Exception:
        f = _pil_font_1000(str(ttf_path.resolve()))
        if f is not None:
            w = float(f.getlength(s)) * (float(size) / 1000.0)
        else:
            w = len(s) * size * (0.6 if role == "mono" else 0.55)
    # Slight safety pad for uncommon fallback symbols (> U+2000)
    w += sum(size * 0.08 for ch in s if ord(ch) > 0x2200)
    return w + ls * max(0, len(s) - 1)


def _ellipsize(s: str, role: str, size: float, max_w: float, ls: float = 0.0) -> str:
    s = s.rstrip(" ,;:.-…")
    if text_width(s, role, size, ls) <= max_w:
        return s
    while s and text_width(s + "…", role, size, ls) > max_w:
        if " " in s:
            s = s.rsplit(" ", 1)[0].rstrip(" ,;:.-")
        else:
            s = s[:-1]
    return (s + "…") if s else "…"


def wrap_text(s: Any, role: str, size: float, max_w: float, max_lines: int = 3, ls: float = 0.0) -> list[str]:
    """Wrap `s` so every line fits `max_w` px at `size` (real font metrics). Ellipsis on overflow."""
    s = " ".join(str(s or "").split())
    if not s:
        return []
    # keep "33 cm", "518 THz", "80 km" together on one line
    s = re.sub(r"(\d) (?=[A-Za-zµμ°%×][A-Za-z/]{0,3}\b)", "\\1\u00a0", s)
    if ImageFont is None:
        avg = size * (0.6 if role == "mono" else 0.52) + ls
        lines = textwrap.wrap(s, width=max(4, int(max_w / avg)), break_long_words=True)
    else:
        lines, cur = [], ""
        for word in s.split(" "):
            cand = f"{cur} {word}".strip()
            if not cur or text_width(cand, role, size, ls) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
    lines = [ln if text_width(ln, role, size, ls) <= max_w else _ellipsize(ln, role, size, max_w, ls) for ln in lines]
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = _ellipsize(lines[-1] + " …", role, size, max_w, ls)
    return lines


def _has_ellipsis(lines: list[str], src: str) -> bool:
    return "…" not in src and any("…" in ln for ln in lines)


def wrap_balanced(s: Any, role: str, size: float, max_w: float, max_lines: int = 3, ls: float = 0.0) -> list[str]:
    """Like `wrap_text` but with even line lengths (no orphan last word) - for centred labels."""
    src = " ".join(str(s or "").split())
    lines = wrap_text(src, role, size, max_w, max_lines, ls)
    if len(lines) <= 1 or _has_ellipsis(lines, src):
        return lines
    lo, hi, best = max_w * 0.35, max_w, lines
    for _ in range(14):
        mid = (lo + hi) / 2
        cand = wrap_text(src, role, size, mid, 99, ls)
        if len(cand) == len(lines) and not _has_ellipsis(cand, src):
            best, hi = cand, mid
        else:
            lo = mid
    return best


def fit_wrap(s: Any, role: str, size: int, max_w: float, max_lines: int, min_size: int,
             balance: bool = True) -> tuple[list[str], int]:
    """Shrink font (down to `min_size`) until no word is truncated and lines <= max_lines."""
    src = " ".join(str(s or "").split())
    sz = size
    while sz > min_size:
        if all(text_width(w, role, sz) <= max_w for w in src.split()) and len(wrap_text(src, role, sz, max_w, 99)) <= max_lines:
            break
        sz -= 1
    fn = wrap_balanced if balance else wrap_text
    return fn(src, role, sz, max_w, max_lines), sz


def fit_size_many(texts: list[Any], role: str, size: int, max_w: float, max_lines: int, min_size: int) -> int:
    return min([fit_wrap(x, role, size, max_w, max_lines, min_size)[1] for x in texts if _s(x)] or [size])


def block_h(n: int, size: float, lh: float = 1.28) -> float:
    return 0.0 if n <= 0 else size * (1.02 + (n - 1) * lh)


def _fit_size(s: str, role: str, max_w: float, start: int, minimum: int) -> int:
    size = start
    while size > minimum and text_width(s, role, size) > max_w:
        size -= 1
    return size


def fit_single_line_size(s: Any, role: str, max_w: float, start: float, minimum: float, step: float = 0.5) -> float:
    """Largest font size (start -> minimum, `step` pt) at which `s` fits on ONE line of `max_w`.

    Used by the poster engine to auto-scale hero KPI values so a long value such as
    `2.885×10⁻¹³ s/s` never wraps and never stretches its tile.
    """
    src = " ".join(str(s or "").split())
    size = float(start)
    while size > minimum and text_width(src, role, size) > max_w:
        size -= step
    return max(float(minimum), round(size, 2))


# ==============================================================================
# SVG canvas with layout recording
# ==============================================================================


def _f(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".") if abs(v - round(v)) > 1e-6 else str(int(round(v)))


class _Canvas:
    def __init__(self, tokens: dict[str, Any], uid: str):
        self.t = tokens
        self.uid = uid
        self.roles = build_font_roles(tokens)
        self.parts: list[str] = []
        self.texts: list[dict[str, Any]] = []
        self.obstacles: list[dict[str, Any]] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    # ---- text --------------------------------------------------------------
    def text(self, x: float, y_top: float, lines: list[str], role: str, size: float, fill: str,
             anchor: str = "start", lh: float = 1.28, ls: float = 0.0, box_w: float | None = None,
             tag: str = "", owner: str = "", opacity: float | None = None) -> float:
        if not lines:
            return 0.0
        _, fam, wt, st = self.roles[role]
        attrs = (f'font-family="{fam}" font-size="{_f(size)}" font-weight="{wt}" fill="{fill}" '
                 f'text-anchor="{anchor}"')
        if st != "normal":
            attrs += f' font-style="{st}"'
        if ls:
            attrs += f' letter-spacing="{_f(ls)}"'
        if opacity is not None:
            attrs += f' fill-opacity="{opacity}"'
        out = [f"<text {attrs}>"]
        for i, ln in enumerate(lines):
            base = y_top + size * 0.80 + i * size * lh
            out.append(f'<tspan x="{_f(x)}" y="{_f(base)}">{html.escape(ln)}</tspan>')
            w = text_width(ln, role, size, ls)
            x0 = x if anchor == "start" else (x - w / 2 if anchor == "middle" else x - w)
            self.texts.append({
                "tag": tag or ln[:24], "owner": owner, "text": ln, "w": w, "box_w": box_w,
                "x0": x0, "x1": x0 + w, "y0": base - size * 0.78, "y1": base + size * 0.22,
            })
        out.append("</text>")
        self.add("".join(out))
        return block_h(len(lines), size, lh)

    def obstacle_rect(self, x: float, y: float, w: float, h: float, owner: str) -> None:
        self.obstacles.append({"shape": "rect", "x0": x, "y0": y, "x1": x + w, "y1": y + h, "owner": owner})

    def obstacle_circle(self, cx: float, cy: float, r: float, owner: str) -> None:
        self.obstacles.append({"shape": "circle", "cx": cx, "cy": cy, "r": r, "owner": owner})

    # ---- verification -------------------------------------------------------
    def verify(self, H: float) -> dict[str, Any]:
        issues: list[str] = []
        for r in self.texts:
            if r["box_w"] is not None and r["w"] > r["box_w"] + 0.6:
                issues.append(f"overflow: '{r['text']}' {r['w']:.0f}px > box {r['box_w']:.0f}px")
            if r["x0"] < 4 or r["x1"] > W - 4 or r["y0"] < 2 or r["y1"] > H - 2:
                issues.append(f"clipped: '{r['text']}' outside viewBox")
        tx = self.texts
        for i in range(len(tx)):
            a = tx[i]
            for j in range(i + 1, len(tx)):
                b = tx[j]
                if a["x0"] < b["x1"] - 0.5 and b["x0"] < a["x1"] - 0.5 and a["y0"] < b["y1"] - 0.5 and b["y0"] < a["y1"] - 0.5:
                    issues.append(f"collision: '{a['text']}' x '{b['text']}'")
            for ob in self.obstacles:
                if ob["owner"] and ob["owner"] == a["owner"]:
                    continue
                if ob["shape"] == "rect":
                    hit = a["x0"] < ob["x1"] and ob["x0"] < a["x1"] and a["y0"] < ob["y1"] and ob["y0"] < a["y1"]
                else:
                    nx = min(max(ob["cx"], a["x0"]), a["x1"])
                    ny = min(max(ob["cy"], a["y0"]), a["y1"])
                    hit = (nx - ob["cx"]) ** 2 + (ny - ob["cy"]) ** 2 < ob["r"] ** 2
                if hit:
                    issues.append(f"occluded: '{a['text']}' crosses {ob['owner']}")
        return {"overflow": issues, "text_lines": len(self.texts)}

    # ---- primitives ----------------------------------------------------------
    def card(self, x: float, y: float, w: float, h: float, rx: float = 14, fill: str | None = None,
             stroke: str | None = None, sw: float = 1.2, shadow: bool = True) -> None:
        fl = f' filter="url(#{self.uid}-sh)"' if shadow else ""
        self.add(f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" rx="{_f(rx)}" '
                 f'fill="{fill or self.t["card"]}" stroke="{stroke or self.t["line"]}" stroke-width="{sw}"{fl}/>')

    def pill(self, cx: float, cy: float, label: str, role: str, size: float, fill: str, ink: str,
             max_w: float, stroke: str | None = None, pad_x: float = 10, tag: str = "", owner: str = "",
             max_lines: int = 1, ls: float = 0.0) -> tuple[float, float]:
        lines = wrap_text(label, role, size, max_w - 2 * pad_x, max_lines, ls)
        if not lines:
            return 0.0, 0.0
        tw = max(text_width(ln, role, size, ls) for ln in lines)
        pw = tw + 2 * pad_x
        th = block_h(len(lines), size, 1.2)
        ph = th + size * 0.9
        st = f' stroke="{stroke}" stroke-width="1"' if stroke else ""
        self.add(f'<rect x="{_f(cx - pw / 2)}" y="{_f(cy - ph / 2)}" width="{_f(pw)}" height="{_f(ph)}" '
                 f'rx="{_f(min(ph / 2, 13))}" fill="{fill}"{st}/>')
        self.text(cx, cy - th / 2, lines, role, size, ink, anchor="middle", lh=1.2, ls=ls,
                  box_w=max_w - 2 * pad_x, tag=tag, owner=owner)
        return pw, ph

    def arrowhead(self, x: float, y: float, ang: float, size: float, color: str) -> None:
        a1, a2 = ang + math.radians(152), ang - math.radians(152)
        pts = [(x, y), (x + size * math.cos(a1), y + size * math.sin(a1)),
               (x - size * 0.35 * math.cos(ang), y - size * 0.35 * math.sin(ang)),
               (x + size * math.cos(a2), y + size * math.sin(a2))]
        self.add(f'<polygon points="{" ".join(f"{_f(px)},{_f(py)}" for px, py in pts)}" fill="{color}"/>')

    def arrow(self, x1: float, y1: float, x2: float, y2: float, color: str, sw: float = 3.0, head: float = 11) -> None:
        ang = math.atan2(y2 - y1, x2 - x1)
        ex, ey = x2 - head * 0.55 * math.cos(ang), y2 - head * 0.55 * math.sin(ang)
        self.add(f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(ex)}" y2="{_f(ey)}" stroke="{color}" '
                 f'stroke-width="{sw}" stroke-linecap="round"/>')
        self.arrowhead(x2, y2, ang, head, color)

    def icon(self, name: str, cx: float, cy: float, size: float, color: str) -> None:
        s = size / 24.0
        body = _ICON_PATHS.get(name) or _ICON_PATHS["target"]
        body = body.replace("CUR", color)
        self.add(f'<g transform="translate({_f(cx - 12 * s)},{_f(cy - 12 * s)}) scale({s:.3f})" fill="none" '
                 f'stroke="{color}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{body}</g>')


_ICON_PATHS: dict[str, str] = {
    "atom": '<circle cx="12" cy="12" r="2" fill="CUR" stroke="none"/><ellipse cx="12" cy="12" rx="10" ry="4"/>'
            '<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(60 12 12)"/>'
            '<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(120 12 12)"/>',
    "clock": '<circle cx="12" cy="12" r="9.5"/><path d="M12 6.5V12l3.8 2.4"/><path d="M12 2.5v1.6M21.5 12h-1.6M12 21.5v-1.6M2.5 12h1.6"/>',
    "wave": '<path d="M1.5 12c2.2-6 4.3-6 6.5 0s4.3 6 6.5 0 4.3-6 6.5 0"/><path d="M1.5 18h21" opacity="0.45"/>',
    "laser": '<rect x="1.5" y="8.5" width="7" height="7" rx="1.5"/><path d="M8.5 12h10"/>'
             '<circle cx="20" cy="12" r="2" fill="CUR" stroke="none"/><path d="M19 6.5l1.5-2M19 17.5l1.5 2M22.5 12h0"/>',
    "orbit": '<circle cx="12" cy="12" r="3" fill="CUR" stroke="none"/>'
             '<ellipse cx="12" cy="12" rx="10.5" ry="5" transform="rotate(-22 12 12)"/>'
             '<circle cx="20.5" cy="7.6" r="1.8" fill="CUR" stroke="none"/>',
    "mountain": '<path d="M1.5 20.5L9 7l4 7 3-4.5 6.5 11z"/><path d="M9 7V2.5l3.5 1.4L9 5.3"/>',
    "satellite": '<rect x="9" y="9" width="6" height="6" rx="1" transform="rotate(45 12 12)"/>'
                 '<path d="M3 3l5 5M16 16l5 5"/><rect x="1.5" y="5.5" width="5" height="3" transform="rotate(45 4 7)"/>'
                 '<rect x="17.5" y="15.5" width="5" height="3" transform="rotate(45 20 17)"/>'
                 '<path d="M17 4.5a4 4 0 0 1 2.5 2.5M17.5 1.8a7 7 0 0 1 4.7 4.7"/>',
    "gear": '<circle cx="12" cy="12" r="3.2"/><circle cx="12" cy="12" r="7"/>'
            '<path d="M12 1.8v3.2M12 19v3.2M1.8 12h3.2M19 12h3.2M4.8 4.8l2.3 2.3M16.9 16.9l2.3 2.3M4.8 19.2l2.3-2.3M16.9 7.1l2.3-2.3"/>',
    "bolt": '<path d="M13.5 1.8L4.5 13.6h6.6l-1.2 8.6 9.6-12.4h-6.8z" fill="CUR" fill-opacity="0.18"/>',
    "globe": '<circle cx="12" cy="12" r="9.8"/><ellipse cx="12" cy="12" rx="4.2" ry="9.8"/><path d="M2.4 9h19.2M2.4 15h19.2"/>',
    "target": '<circle cx="12" cy="12" r="9.8"/><circle cx="12" cy="12" r="5.8"/><circle cx="12" cy="12" r="2" fill="CUR" stroke="none"/>',
    "layers": '<path d="M12 3l9.5 4.8L12 12.6 2.5 7.8z"/><path d="M2.5 12.2L12 17l9.5-4.8"/><path d="M2.5 16.4L12 21.2l9.5-4.8"/>',
    "eye": '<path d="M1.8 12C5.5 5.6 18.5 5.6 22.2 12 18.5 18.4 5.5 18.4 1.8 12z"/><circle cx="12" cy="12" r="3.4"/>'
           '<circle cx="12" cy="12" r="1.2" fill="CUR" stroke="none"/>',
    "chart": '<path d="M2.5 21.5h19"/><rect x="4" y="13" width="3.6" height="8.5"/><rect x="10.2" y="8" width="3.6" height="13.5"/>'
             '<rect x="16.4" y="3" width="3.6" height="18.5"/>',
    "crystal": '<path d="M4 4h16v16H4zM4 12h16M12 4v16" opacity="0.55"/>'
               '<g fill="CUR" stroke="none"><circle cx="4" cy="4" r="1.8"/><circle cx="12" cy="4" r="1.8"/><circle cx="20" cy="4" r="1.8"/>'
               '<circle cx="4" cy="12" r="1.8"/><circle cx="12" cy="12" r="2.4"/><circle cx="20" cy="12" r="1.8"/>'
               '<circle cx="4" cy="20" r="1.8"/><circle cx="12" cy="20" r="1.8"/><circle cx="20" cy="20" r="1.8"/></g>',
    "thermometer": '<path d="M9.5 14.5V4.5a2.5 2.5 0 0 1 5 0v10a4.6 4.6 0 1 1-5 0z"/>'
                   '<circle cx="12" cy="18.2" r="2.2" fill="CUR" stroke="none"/><path d="M12 16V8.5M16.8 6h2.4M16.8 9.5h2.4"/>',
    "link": '<rect x="1.8" y="8.2" width="11" height="7.6" rx="3.8" transform="rotate(-30 7.3 12)"/>'
            '<rect x="11.2" y="8.2" width="11" height="7.6" rx="3.8" transform="rotate(-30 16.7 12)"/>',
    "ruler": '<rect x="1.5" y="7.5" width="21" height="9" rx="1.5"/><path d="M5.5 7.5v3.5M9.5 7.5v5M13.5 7.5v3.5M17.5 7.5v5"/>',
    # --- +31 domain-neutral / F1 / music / code icons ---
    "person": '<circle cx="12" cy="7.5" r="4"/><path d="M4.5 21a7.5 7.5 0 0 1 15 0"/>',
    "team": '<circle cx="9" cy="8" r="3.2"/><path d="M3 20a6 6 0 0 1 12 0"/><circle cx="17" cy="9" r="2.5"/><path d="M16.5 14.5a4.8 4.8 0 0 1 4.5 5.5"/>',
    "chat": '<path d="M4 5.5h16a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H9l-5 3.5V7.5a2 2 0 0 1 2-2z"/><path d="M8 10h8M8 13.5h5"/>',
    "quote": '<path d="M4.5 11.5h5v5h-5zM14.5 11.5h5v5h-5z" fill="CUR" fill-opacity="0.18"/><path d="M4.5 11.5c0-3.2 1.8-5.2 4.5-6M14.5 11.5c0-3.2 1.8-5.2 4.5-6"/>',
    "money": '<circle cx="12" cy="12" r="9.5"/><path d="M12 6v12M15 8.8c0-1.3-1.3-2.2-3-2.2s-3 .9-3 2.2 1.1 2 3 2.5 3 1.2 3 2.6-1.3 2.3-3 2.3-3-1-3-2.3"/>',
    "trend_up": '<path d="M3 17.5l6-6 4 4 8-8.5"/><path d="M15.5 7h5.5v5.5"/>',
    "cart": '<path d="M2.5 4h2.8l2.2 10.5h11l2-7.5H6.2"/><circle cx="9.5" cy="19.5" r="1.6" fill="CUR" stroke="none"/><circle cx="17.5" cy="19.5" r="1.6" fill="CUR" stroke="none"/>',
    "box": '<path d="M3 7.5L12 3l9 4.5v9L12 21l-9-4.5z"/><path d="M3 7.5L12 12l9-4.5M12 12v9"/>',
    "code": '<path d="M8.5 7.5L3.5 12l5 4.5M15.5 7.5l5 4.5-5 4.5M13.5 5.5l-3 13"/>',
    "server": '<rect x="3.5" y="4" width="17" height="6" rx="1.5"/><rect x="3.5" y="14" width="17" height="6" rx="1.5"/><circle cx="7" cy="7" r="1" fill="CUR" stroke="none"/><circle cx="7" cy="17" r="1" fill="CUR" stroke="none"/><path d="M11 7h6M11 17h6"/>',
    "cloud": '<path d="M6.5 18.5h11a4 4 0 0 0 .8-7.9A5.5 5.5 0 0 0 7.6 8.8 3.8 3.8 0 0 0 6.5 18.5z"/>',
    "shield": '<path d="M12 2.5l8 3.2v6.2c0 4.6-3.4 8.2-8 9.6-4.6-1.4-8-5-8-9.6V5.7z"/><path d="M8.8 12.2l2.2 2.2 4.4-4.6"/>',
    "lock": '<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/><circle cx="12" cy="15.5" r="1.4" fill="CUR" stroke="none"/>',
    "checklist": '<path d="M4 6.5l1.6 1.6L8.5 5M4 12.5l1.6 1.6L8.5 11M4 18.5l1.6 1.6L8.5 17"/><path d="M11.5 6.5h8.5M11.5 12.5h8.5M11.5 18.5h8.5"/>',
    "calendar": '<rect x="3.5" y="5" width="17" height="15.5" rx="2"/><path d="M3.5 9.5h17M8 3v3.5M16 3v3.5M8 13.5h2M14 13.5h2M8 17h2"/>',
    "lightbulb": '<path d="M9 17.5h6M9.8 20.5h4.4M12 3a6 6 0 0 0-3.5 10.8c.8.6 1.2 1.4 1.3 2.2h4.4c.1-.8.5-1.6 1.3-2.2A6 6 0 0 0 12 3z"/>',
    "flag": '<path d="M5 3v18"/><path d="M5 4.5h12.5l-2.8 4.2 2.8 4.3H5" fill="CUR" fill-opacity="0.16"/>',
    "rocket": '<path d="M14.5 4.5c3.5-.8 5.2-.5 5.2-.5s.3 1.7-.5 5.2c-.9 3.6-4.4 6.8-7.5 8.3l-4.2-4.2c1.5-3.1 4.7-6.6 7-8.8z"/><circle cx="14.5" cy="9.5" r="1.5" fill="CUR" stroke="none"/><path d="M7.5 13.3L4 14l-1 4 4-1 .7-3.5M11.7 17.5L11 21l-3.5-.7"/>',
    "heart": '<path d="M12 20.2S3.5 14.8 3.5 8.8A4.6 4.6 0 0 1 12 6.3a4.6 4.6 0 0 1 8.5 2.5c0 6-8.5 11.4-8.5 11.4z" fill="CUR" fill-opacity="0.16"/>',
    "play": '<polygon points="7,4.5 20,12 7,19.5" fill="CUR" fill-opacity="0.22"/>',
    "mic": '<rect x="8.5" y="3" width="7" height="11" rx="3.5"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5v3.5M8.5 21h7"/>',
    "book": '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16.5H6.5A2.5 2.5 0 0 0 4 22z"/><path d="M4 5.5V20M8.5 7.5h7M8.5 11h5"/>',
    "flask": '<path d="M9.5 3h5M10.5 3v5.5L5.2 18.2A2 2 0 0 0 7 21h10a2 2 0 0 0 1.8-2.8L13.5 8.5V3"/><path d="M7.5 15h9"/>',
    "leaf": '<path d="M20 4C11 4 5 9.2 5 18.5c0 .5 0 1 .1 1.5C14.4 20 20 14 20 4z" fill="CUR" fill-opacity="0.16"/><path d="M5 20L15.5 9.5"/>',
    "flag_checkered": '<path d="M5 3v18"/><path d="M5 4h14v9H5z"/><path d="M5 4h3.5v4.5H5zM12 4h3.5v4.5H12zM8.5 8.5H12V13H8.5zM15.5 8.5H19V13h-3.5z" fill="CUR" stroke="none"/>',
    "stopwatch": '<circle cx="12" cy="13.5" r="7.5"/><path d="M9.5 3h5M12 3v3M12 13.5l3.2-2.6M17.8 7.8l1.4-1.4"/>',
    "trophy": '<path d="M7 4h10v5.5a5 5 0 0 1-10 0z"/><path d="M7 5.5H4v2.5a3 3 0 0 0 3 3M17 5.5h3v2.5a3 3 0 0 1-3 3M12 14.5V19M8.5 20.5h7"/>',
    "warning_triangle": '<path d="M12 3.2L21.5 19.8H2.5z" fill="CUR" fill-opacity="0.15"/><path d="M12 9.5v5"/><circle cx="12" cy="17.2" r="1" fill="CUR" stroke="none"/>',
    "gauge": '<path d="M3.5 17a8.5 8.5 0 1 1 17 0"/><path d="M12 17l4.2-5.2"/><circle cx="12" cy="17" r="1.8" fill="CUR" stroke="none"/>',
    "music_note": '<path d="M9.5 18V6.2l10-2.2v11.5"/><circle cx="7" cy="18" r="2.5" fill="CUR" fill-opacity="0.22"/><circle cx="17" cy="15.5" r="2.5" fill="CUR" fill-opacity="0.22"/>',
    "terminal": '<rect x="3" y="4.5" width="18" height="15" rx="2"/><path d="M7 9.5l3 2.5-3 2.5M12.5 14.5h4.5"/>',
}


# ==============================================================================
# Spec helpers
# ==============================================================================


def _s(v: Any, limit: int = 160) -> str:
    return " ".join(str(v if v is not None else "").split())[:limit]


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    try:
        s = str(v).replace(",", "").replace("−", "-").strip()
        # Handle scientific notation like '2.885×10^-13' or '10^-18'
        m_sci = re.fullmatch(r"(?:([+-]?\d+(?:\.\d+)?)\s*[×x*]\s*)?10\s*\^?\s*\(?([+-]?\d+)\)?", s, flags=re.IGNORECASE)
        if m_sci:
            mant = float(m_sci.group(1)) if m_sci.group(1) else 1.0
            exp = int(m_sci.group(2))
            x = mant * (10.0 ** exp)
            return x if math.isfinite(x) else None
        s = s.replace("×", "e").replace("^", "").strip()
        x = float(s)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _icon(v: Any, i: int = 0) -> str:
    s = _s(v).lower()
    return s if s in _ICON_PATHS else ICONS[(i * 5 + 1) % len(ICONS)]


def _uid(spec: dict[str, Any]) -> str:
    raw = json.dumps(spec, sort_keys=True, default=str)
    return "vd" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


_KICKERS = {
    "causal_flow": "HOW IT WORKS",
    "scale_ladder": "SENSE OF SCALE",
    "concept_map": "SYSTEM MAP",
    "visual_comparison": "HEAD TO HEAD",
    "visual_timeline": "TIMELINE",
    "point_counterpoint": "POINT & COUNTERPOINT",
}


def _header(c: _Canvas, spec: dict[str, Any], kind: str) -> float:
    t = c.t
    y = 24.0
    # `kicker` is injected by the poster engine with the plate's narrative story beat
    # (e.g. "STEP 2 · CLOCKS MUST TICK FASTER"); it falls back to the generic kind kicker.
    kicker = _s(spec.get("kicker") or _KICKERS.get(kind, "DIAGRAM"), 64).upper()
    kick_w = W - 2 * M - 16
    c.add(f'<rect x="{M}" y="{_f(y + 1)}" width="9" height="9" rx="2" fill="{t["accent"]}"/>')
    c.text(M + 16, y, wrap_text(kicker, "mono", 11, kick_w, 1, 1.6), "mono", 11, t["accent_text_bg"], ls=1.6,
           box_w=kick_w, tag="kicker")
    y += 22
    tl = wrap_text(spec.get("title") or "Untitled", "serif_b", 25, W - 2 * M, 2)
    y += c.text(M, y, tl, "serif_b", 25, t["ink_bg"], lh=1.18, box_w=W - 2 * M, tag="title")
    sub = wrap_text(spec.get("subtitle"), "sans", 15, W - 2 * M, 2)
    if sub:
        y += 8
        y += c.text(M, y, sub, "sans", 15, t["muted_bg"], lh=1.3, box_w=W - 2 * M, tag="subtitle")
    y += 14
    c.add(f'<line x1="{M}" y1="{_f(y)}" x2="{W - M}" y2="{_f(y)}" stroke="{t["line"]}" stroke-width="1"/>')
    return y


# ==============================================================================
# 1. causal_flow
# ==============================================================================


def _causal_flow(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    stages = [s for s in (spec.get("stages") or []) if isinstance(s, dict) and _s(s.get("label"))][:5]
    if len(stages) < 2:
        raise ValueError("causal_flow needs >= 2 stages")
    n = len(stages)
    flows = [_s(f, 40) for f in (spec.get("flow_labels") or [])]
    layout = _s(spec.get("layout")).lower() or ("serpentine" if n >= 5 else "horizontal")
    if layout == "serpentine" and n >= 4:
        k = math.ceil(n / 2)
        rows = [list(range(k)), list(range(k, n))]
    else:
        k = n
        rows = [list(range(n))]
    g = 56 if k <= 3 else 40
    cw = (W - 2 * M - (k - 1) * g) / k
    inner = cw - 22
    lsize = fit_size_many([s.get("label") for s in stages], "sans_m", 16 if cw > 150 else 15, inner, 3, 12)
    csize = 13
    labels = [wrap_balanced(s.get("label"), "sans_m", lsize, inner, 3) for s in stages]
    caps = [wrap_balanced(s.get("caption"), "sans", csize, inner, 5) for s in stages]
    lab_h = max(block_h(len(l), lsize, 1.22) for l in labels)
    cap_h = max(block_h(len(cp), csize, 1.34) for cp in caps)
    card_h = 18 + lab_h + (10 + cap_h if cap_h else 0) + 18
    R = 27
    flow_zone = 36
    turn_zone = 34
    pos: dict[int, tuple[float, float, float]] = {}
    for ri, row in enumerate(rows):
        cols = list(range(len(row))) if ri == 0 else [k - 1 - j for j in range(len(row))]
        track_y = y + flow_zone + R
        card_top = track_y + R + 16
        for j, idx in enumerate(row):
            pos[idx] = (M + cols[j] * (cw + g) + cw / 2, track_y, card_top)
        y = card_top + card_h
        if ri == 0 and len(rows) > 1:
            y += turn_zone

    # connectors first (under the nodes)
    for i in range(n - 1):
        (ax, ay, atop), (bx, by, btop) = pos[i], pos[i + 1]
        label = flows[i] if i < len(flows) else ""
        if abs(ay - by) < 1:
            d = 1 if bx > ax else -1
            x1, x2 = ax + d * (R + 8), bx - d * (R + 8)
            c.arrow(x1, ay, x2, by, t["accent"], 3.2, 12)
            if label:
                gap_w = abs(x2 - x1) - 6
                ll = wrap_text(label, "mono", 11, gap_w, 2)
                bh = block_h(len(ll), 11, 1.25)
                c.text((x1 + x2) / 2, ay - 9 - bh, ll, "mono", 11, t["muted_bg"], anchor="middle", lh=1.25,
                       box_w=gap_w, tag=f"flow{i}")
        else:
            y1 = atop + card_h + 6
            y2 = by - R - 8
            c.arrow(ax, y1, bx, y2, t["accent"], 3.2, 12)
            if label:
                lw = cw / 2 - 16
                ll = wrap_text(label, "mono", 11, lw, 2)
                bh = block_h(len(ll), 11, 1.25)
                c.text(ax + 12, (y1 + y2) / 2 - bh / 2, ll, "mono", 11, t["muted_bg"], lh=1.25, box_w=lw,
                       tag=f"flow{i}")

    for i, st in enumerate(stages):
        cx, ty, top = pos[i]
        hi = bool(st.get("highlight"))
        x0 = cx - cw / 2
        c.add(f'<line x1="{_f(cx)}" y1="{_f(ty + R)}" x2="{_f(cx)}" y2="{_f(top)}" stroke="{t["line"]}" '
              f'stroke-width="1.5" stroke-dasharray="3 3"/>')
        c.card(x0, top, cw, card_h, 14, stroke=t["accent"] if hi else t["line"], sw=2 if hi else 1.2)
        c.add(f'<rect x="{_f(x0 + 14)}" y="{_f(top)}" width="{_f(cw - 28)}" height="3" rx="1.5" fill="{t["accent"]}" '
              f'opacity="{0.9 if hi else 0.35}"/>')
        c.obstacle_rect(x0, top, cw, card_h, f"card{i}")
        # icon node
        c.add(f'<circle cx="{_f(cx)}" cy="{_f(ty)}" r="{R + 7}" fill="{t["accent"]}" opacity="0.10"/>')
        c.add(f'<circle cx="{_f(cx)}" cy="{_f(ty)}" r="{R}" fill="{t["accent"] if hi else t["card"]}" '
              f'stroke="{t["accent"]}" stroke-width="2.4" filter="url(#{c.uid}-sh)"/>')
        c.icon(_icon(st.get("icon"), i), cx, ty, 28, t["on_accent"] if hi else t["accent"])
        bx, by = cx + R * 0.74, ty - R * 0.74
        c.add(f'<circle cx="{_f(bx)}" cy="{_f(by)}" r="10.5" fill="{t["ink"]}" stroke="{t["card"]}" stroke-width="2"/>')
        c.text(bx, by - 11 * 0.5 - 0.5, [str(i + 1)], "mono", 11, t["on_ink"], anchor="middle", box_w=18,
               tag=f"num{i}", owner=f"card{i}")
        yy = top + 18
        yy += c.text(cx, yy, labels[i], "sans_m", lsize, t["ink"], anchor="middle", lh=1.22, box_w=inner,
                     tag=f"label{i}", owner=f"card{i}")
        if caps[i]:
            c.text(cx, top + 18 + lab_h + 10, caps[i], "sans", csize, t["muted"], anchor="middle", lh=1.34,
                   box_w=inner, tag=f"cap{i}", owner=f"card{i}")
    return y


# ==============================================================================
# 2. scale_ladder
# ==============================================================================


def _sup_label(exp: int) -> tuple[str, float]:
    s = str(exp).replace("-", "−")
    return (f'10<tspan dy="-6" font-size="9">{s}</tspan>',
            text_width("10", "mono", 11) + text_width(s, "mono", 9))


def _scale_map(vals: list[float], log: bool, x0: float, x1: float):
    if log:
        lo = math.floor(math.log10(min(vals)))
        hi = math.ceil(math.log10(max(vals)))
        if math.log10(min(vals)) - lo < 0.15:
            lo -= 1
        if hi <= lo:
            hi = lo + 1

        def f(v: float) -> float:
            return x0 + (math.log10(max(v, 1e-300)) - lo) / (hi - lo) * (x1 - x0)
        step = max(1, math.ceil((hi - lo) / 8))
        ticks = [(f(10.0 ** e), e) for e in range(lo, hi + 1, step)]
        return f, ticks
    top = max(vals) * 1.05
    raw = top / 5
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=mag * 10)
    top = step * math.ceil(top / step)

    def f(v: float) -> float:
        return x0 + v / top * (x1 - x0)
    ticks = [(f(i * step), i * step) for i in range(int(round(top / step)) + 1)]
    return f, ticks


def _fmt_tick(v: float) -> str:
    if v == 0:
        return "0"
    if abs(v) >= 1e5 or abs(v) < 1e-2:
        return f"{v:.2g}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")
    return f"{v:,.0f}" if v >= 10 else f"{v:g}"


def _scale_ladder(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    items = []
    for it in (spec.get("items") or [])[:7]:
        if not isinstance(it, dict):
            continue
        v = _num(it.get("value"))
        if v is None or v <= 0:
            continue
        items.append({"label": _s(it.get("label")), "value": v,
                      "display": _s(it.get("display"), 40) or f"{v:g}", "hi": bool(it.get("highlight"))})
    if len(items) < 2:
        raise ValueError("scale_ladder needs >= 2 positive items")
    vals = [i["value"] for i in items]
    log = spec.get("log_scale")
    log = (max(vals) / min(vals) >= 30) if log is None else bool(log)
    if not any(i["hi"] for i in items):
        pdir = _s(spec.get("polarity_dir")).lower()
        if pdir == "lower_better":
            items[min(range(len(items)), key=lambda j: items[j]["value"])]["hi"] = True
        else:
            items[max(range(len(items)), key=lambda j: items[j]["value"])]["hi"] = True
    callout = _s(spec.get("callout"), 60)
    unit = _s(spec.get("unit"), 60)
    orient = _s(spec.get("orientation")).lower() or "vertical"
    if orient == "horizontal":
        return _scale_columns(c, items, log, callout, unit, y)

    label_w = 196
    x0 = M + label_w + 14
    callout_w = 128 if callout else 0
    val_w = 104
    x1 = W - M - callout_w - val_w
    fmap, ticks = _scale_map(vals, log, x0, x1)
    # axis
    y += 16
    axis_y = y + 14
    mono_fam = c.roles["mono"][1]
    for tx, tv in ticks:
        if log:
            markup, tw = _sup_label(int(tv))
            c.add(f'<text x="{_f(tx)}" y="{_f(axis_y)}" font-family="{mono_fam}" font-size="11" fill="{t["muted_bg"]}" '
                  f'text-anchor="middle">{markup}</text>')
            c.texts.append({"tag": "tick", "owner": "", "text": f"10^{tv}", "w": tw, "box_w": None,
                            "x0": tx - tw / 2, "x1": tx + tw / 2, "y0": axis_y - 15, "y1": axis_y + 2})
        else:
            c.text(tx, axis_y - 9, [_fmt_tick(tv)], "mono", 11, t["muted_bg"], anchor="middle", tag="tick")
    if unit:
        ul = wrap_text(unit.upper() + (" · LOG SCALE" if log else ""), "mono", 10, label_w - 24, 2, 0.8)
        c.text(M, axis_y + 2 - block_h(len(ul), 10, 1.25), ul, "mono", 10, t["muted_bg"], lh=1.25,
               ls=0.8, box_w=label_w, tag="unit")
    y = axis_y + 12
    rows_top = y
    lsize = fit_size_many([it["label"] for it in items], "sans_m", 15, label_w, 2, 12)
    row_layouts = []
    for it in items:
        ll = wrap_text(it["label"], "sans_m", lsize, label_w, 2)
        rh = max(50.0, block_h(len(ll), lsize, 1.2) + 22)
        row_layouts.append((ll, rh))
    total = sum(rh for _, rh in row_layouts)
    for tx, _ in ticks:
        c.add(f'<line x1="{_f(tx)}" y1="{_f(rows_top - 4)}" x2="{_f(tx)}" y2="{_f(rows_top + total)}" '
              f'stroke="{t["line"]}" stroke-width="1" stroke-dasharray="2 4"/>')
    centers = []
    for idx, (it, (ll, rh)) in enumerate(zip(items, row_layouts)):
        cy = y + rh / 2
        centers.append(cy)
        if idx % 2 == 0:
            c.add(f'<rect x="{M - 10}" y="{_f(y + 2)}" width="{_f(x1 + val_w - M + 10)}" height="{_f(rh - 4)}" rx="10" '
                  f'fill="{t["bg2"]}" opacity="0.35"/>')
        lh_ = block_h(len(ll), lsize, 1.2)
        c.text(M, cy - lh_ / 2, ll, "sans_m", lsize, t["ink_bg"] if not it["hi"] else t["accent_text_bg"],
               lh=1.2, box_w=label_w, tag=f"lab{idx}")
        xv = max(x0 + 8, fmap(it["value"]))
        bh = 16 if not it["hi"] else 20
        col = t["accent"] if it["hi"] else t["cool"]
        if it["hi"]:
            c.add(f'<rect x="{_f(x0)}" y="{_f(cy - bh / 2)}" width="{_f(xv - x0)}" height="{bh}" rx="{bh / 2}" '
                  f'fill="{col}" filter="url(#{c.uid}-glow)" opacity="0.55"/>')
        c.add(f'<rect x="{_f(x0)}" y="{_f(cy - bh / 2)}" width="{_f(xv - x0)}" height="{bh}" rx="{bh / 2}" '
              f'fill="url(#{c.uid}-{"ga" if it["hi"] else "gc"})"/>')
        if it["hi"]:
            c.add(f'<circle cx="{_f(xv)}" cy="{_f(cy)}" r="17" fill="{t["accent"]}" opacity="0.16"/>'
                  f'<circle cx="{_f(xv)}" cy="{_f(cy)}" r="10" fill="{t["card"]}" stroke="{t["accent"]}" stroke-width="3"/>'
                  f'<circle cx="{_f(xv)}" cy="{_f(cy)}" r="3.5" fill="{t["accent"]}"/>')
        else:
            c.add(f'<circle cx="{_f(xv)}" cy="{_f(cy)}" r="5" fill="{t["card"]}" stroke="{col}" stroke-width="2.5"/>')
        vx = xv + (20 if it["hi"] else 12)
        vrole = "mono"
        avail_vw = max(28.0, x1 + val_w - vx - 4)
        vsize = _fit_size(it["display"], vrole, avail_vw, 14, 10)
        dl = wrap_text(it["display"], vrole, vsize, avail_vw, 1)
        c.text(vx, cy - vsize * 0.52, dl, vrole, vsize, t["accent_text_bg"] if it["hi"] else t["ink_bg"],
               box_w=avail_vw, tag=f"val{idx}")
        y += rh
    # ratio bracket + callout badge
    if callout:
        hi_idx = next(j for j, it in enumerate(items) if it["hi"])
        hv = math.log10(items[hi_idx]["value"])
        others = [j for j in range(len(items)) if j != hi_idx]
        claimed = _num(re.sub(r"[^\d.eE+-]", "", (re.search(r"[\d][\d,.]*(?:\s*[eE][+-]?\d+)?", callout) or [""])[0].replace(",", "")))
        if claimed and claimed > 1:
            # bracket the item whose ratio to the highlight best matches the claimed factor
            ref_idx = min(others, key=lambda j: abs(abs(math.log10(items[j]["value"]) - hv) - math.log10(claimed)))
        else:
            ref_idx = max(others, key=lambda j: abs(math.log10(items[j]["value"]) - hv))
        ya, yb = sorted((centers[hi_idx], centers[ref_idx]))
        xb = W - M - callout_w + 10
        c.add(f'<path d="M{_f(xb - 8)} {_f(ya)} H{_f(xb)} V{_f(yb)} H{_f(xb - 8)}" fill="none" stroke="{t["deep"]}" '
              f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>')
        bw = callout_w - 16
        lines = wrap_balanced(callout, "serif_b", 16, bw - 18, 4)
        th = block_h(len(lines), 16, 1.15)
        bh_ = th + 22
        my = min(max((ya + yb) / 2, rows_top + bh_ / 2), y - bh_ / 2)
        bx = xb + 6
        c.add(f'<rect x="{_f(bx)}" y="{_f(my - bh_ / 2)}" width="{_f(bw)}" height="{_f(bh_)}" rx="12" '
              f'fill="{t["deep"]}" filter="url(#{c.uid}-sh)"/>')
        c.add(f'<line x1="{_f(xb)}" y1="{_f(my)}" x2="{_f(bx)}" y2="{_f(my)}" stroke="{t["deep"]}" stroke-width="2.5"/>')
        c.text(bx + bw / 2, my - th / 2, lines, "serif_b", 16, t["on_deep"], anchor="middle",
               lh=1.15, box_w=bw - 18, tag="callout")
    return y + 4


def _scale_columns(c: _Canvas, items: list[dict[str, Any]], log: bool, callout: str, unit: str, y: float) -> float:
    t = c.t
    n = len(items)
    axis_w = 44
    gap = 18
    cw = (W - 2 * M - axis_w - (n - 1) * gap) / n
    plot_h = 250
    if callout:
        lines = wrap_text(callout, "serif_b", 17, 300, 1)
        if lines:
            pw = text_width(lines[0], "serif_b", 17) + 32
            c.add(f'<rect x="{_f(W - M - pw)}" y="{_f(y + 12)}" width="{_f(pw)}" height="34" rx="17" fill="{t["deep"]}"/>')
            c.text(W - M - pw / 2, y + 12 + 17 - 17 * 0.5, lines, "serif_b", 17, t["on_deep"],
                   anchor="middle", box_w=300, tag="callout")
    if unit:
        c.text(M, y + 20, wrap_text(unit.upper(), "mono", 10, 380, 1), "mono", 10, t["muted_bg"], ls=0.8,
               box_w=400, tag="unit")
    top = y + 62 + 22
    base = top + plot_h
    vals = [i["value"] for i in items]
    fmap, ticks = _scale_map(vals, log, base, top)
    mono_fam = c.roles["mono"][1]
    for ty, tv in ticks:
        c.add(f'<line x1="{M + axis_w - 4}" y1="{_f(ty)}" x2="{W - M}" y2="{_f(ty)}" stroke="{t["line"]}" '
              f'stroke-dasharray="2 4"/>')
        if log:
            markup, tw = _sup_label(int(tv))
            c.add(f'<text x="{M + axis_w - 8}" y="{_f(ty + 4)}" font-family="{mono_fam}" font-size="11" fill="{t["muted_bg"]}" '
                  f'text-anchor="end">{markup}</text>')
            c.texts.append({"tag": "tick", "owner": "", "text": f"10^{tv}", "w": tw, "box_w": None,
                            "x0": M + axis_w - 8 - tw, "x1": M + axis_w - 8, "y0": ty - 10, "y1": ty + 6})
        else:
            c.text(M + axis_w - 8, ty - 5, [_fmt_tick(tv)], "mono", 11, t["muted_bg"], anchor="end", tag="tick")
    max_lab = 0.0
    for j, it in enumerate(items):
        x = M + axis_w + j * (cw + gap)
        yv = min(base - 6, fmap(it["value"]))
        col = "ga" if it["hi"] else "gc"
        if it["hi"]:
            c.add(f'<rect x="{_f(x)}" y="{_f(yv)}" width="{_f(cw)}" height="{_f(base - yv)}" rx="8" fill="{t["accent"]}" '
                  f'opacity="0.5" filter="url(#{c.uid}-glow)"/>')
        c.add(f'<rect x="{_f(x)}" y="{_f(yv)}" width="{_f(cw)}" height="{_f(base - yv)}" rx="8" fill="url(#{c.uid}-{col}v)"/>')
        vs = _fit_size(it["display"], "mono", cw, 13, 9)
        c.text(x + cw / 2, yv - 8 - vs, wrap_text(it["display"], "mono", vs, cw, 1), "mono", vs,
               t["accent_text_bg"] if it["hi"] else t["ink_bg"], anchor="middle", box_w=cw, tag=f"val{j}")
        ll = wrap_balanced(it["label"], "sans_m", 13, cw, 3)
        max_lab = max(max_lab, c.text(x + cw / 2, base + 10, ll, "sans_m", 13, t["ink_bg"], anchor="middle",
                                      lh=1.22, box_w=cw, tag=f"lab{j}"))
    c.add(f'<line x1="{M + axis_w - 4}" y1="{_f(base)}" x2="{W - M}" y2="{_f(base)}" stroke="{t["ink_bg"]}" stroke-width="1.5"/>')
    return base + 10 + max_lab + 4


# ==============================================================================
# 3. concept_map
# ==============================================================================


def _concept_map(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    hub = spec.get("hub") if isinstance(spec.get("hub"), dict) else {}
    nodes = [nd for nd in (spec.get("nodes") or []) if isinstance(nd, dict) and _s(nd.get("label"))][:6]
    if len(nodes) < 2:
        raise ValueError("concept_map needs >= 2 nodes")
    n = len(nodes)
    nw = 200
    tx_w = nw - 62
    lay = []
    nsz = fit_size_many([nd.get("label") for nd in nodes], "sans_m", 15, tx_w, 2, 12)
    for i, nd in enumerate(nodes):
        tl = wrap_balanced(nd.get("label"), "sans_m", nsz, tx_w, 2)
        ml = wrap_text(nd.get("metric"), "mono", 12, tx_w - 16, 2)
        lay.append((tl, ml))
    nh = max(78.0, max(16 + block_h(len(tl), nsz, 1.2) + (10 + block_h(len(ml), 12, 1.2) + 10 if ml else 0) + 14
                       for tl, ml in lay))
    side = n // 2
    bottom = n % 2 == 1
    gap = 20
    side_h = side * nh + (side - 1) * gap
    R = 82
    hub_d = 2 * (R + 30)
    reg = max(side_h, hub_d)
    y += 16
    hcx, hcy = W / 2, y + reg / 2
    slots: list[tuple[float, float, str]] = []  # (x, y, side)
    for s_i in range(side):
        sy = hcy - side_h / 2 + s_i * (nh + gap)
        slots.append((M, sy, "L"))
        slots.append((W - M - nw, sy, "R"))
    if bottom:
        slots.append((W / 2 - nw / 2, y + reg + 18, "B"))
    end_y = y + reg + (18 + nh if bottom else 0)

    # orbit rings
    c.add(f'<circle cx="{_f(hcx)}" cy="{_f(hcy)}" r="{R + 30}" fill="none" stroke="{t["accent"]}" stroke-opacity="0.18" '
          f'stroke-width="1.2" stroke-dasharray="2 5"/>')
    c.add(f'<circle cx="{_f(hcx)}" cy="{_f(hcy)}" r="{R + 15}" fill="{t["accent"]}" fill-opacity="0.07"/>')
    # links
    labels_to_draw = []
    for i, (nd, (sx, sy, sd)) in enumerate(zip(nodes, slots)):
        if sd == "L":
            ax, ay = sx + nw, sy + nh / 2
        elif sd == "R":
            ax, ay = sx, sy + nh / 2
        else:
            ax, ay = sx + nw / 2, sy
        dx, dy = ax - hcx, ay - hcy
        dl = math.hypot(dx, dy) or 1
        px, py = hcx + R * dx / dl, hcy + R * dy / dl
        if sd == "B":
            c1, c2 = (px, py + (ay - py) * 0.5), (ax, ay - (ay - py) * 0.5)
        else:
            c1, c2 = (px + (ax - px) * 0.55, py), (ax - (ax - px) * 0.45, ay)
        c.add(f'<path d="M{_f(px)} {_f(py)} C{_f(c1[0])} {_f(c1[1])} {_f(c2[0])} {_f(c2[1])} {_f(ax)} {_f(ay)}" '
              f'fill="none" stroke="{t["accent"]}" stroke-width="2.4" stroke-opacity="0.75"/>')
        c.add(f'<circle cx="{_f(ax)}" cy="{_f(ay)}" r="4.5" fill="{t["accent"]}"/>'
              f'<circle cx="{_f(px)}" cy="{_f(py)}" r="3.5" fill="{t["card"]}" stroke="{t["accent"]}" stroke-width="2"/>')
        ll = _s(nd.get("link_label"), 30)
        if ll:
            mx = (px + 3 * c1[0] + 3 * c2[0] + ax) / 8
            my = (py + 3 * c1[1] + 3 * c2[1] + ay) / 8
            lim = abs(ax - px) - 10 if sd != "B" else 150
            labels_to_draw.append((mx, my, ll, max(40.0, min(lim, 120.0)), i))
    # hub
    c.add(f'<circle cx="{_f(hcx)}" cy="{_f(hcy)}" r="{R}" fill="url(#{c.uid}-hub)" filter="url(#{c.uid}-sh)"/>')
    c.add(f'<circle cx="{_f(hcx)}" cy="{_f(hcy)}" r="{R - 7}" fill="none" stroke="{t["on_accent"]}" stroke-opacity="0.35" stroke-width="1"/>')
    c.obstacle_circle(hcx, hcy, R, "hub")
    hl, hsz = fit_wrap(hub.get("label") or spec.get("title"), "serif_b", 19, 2 * R * 0.80, 3, 13)
    hc = wrap_balanced(hub.get("caption"), "sans", 12, 2 * R * 0.72, 2)
    h1 = block_h(len(hl), hsz, 1.15)
    h2 = block_h(len(hc), 12, 1.25)
    tot = h1 + (8 + h2 if hc else 0)
    ty0 = hcy - tot / 2
    c.text(hcx, ty0, hl, "serif_b", hsz, t["on_accent"], anchor="middle", lh=1.15, box_w=2 * R * 0.80, tag="hub",
           owner="hub")
    if hc:
        c.text(hcx, ty0 + h1 + 8, hc, "sans", 12, t["on_accent"], anchor="middle", lh=1.25, box_w=2 * R * 0.72,
               tag="hubcap", owner="hub", opacity=0.92)
    # nodes
    for i, (nd, (sx, sy, sd), (tl, ml)) in enumerate(zip(nodes, slots, lay)):
        own = f"node{i}"
        c.card(sx, sy, nw, nh, 14)
        c.obstacle_rect(sx, sy, nw, nh, own)
        icx, icy = sx + 30, sy + nh / 2
        c.add(f'<circle cx="{_f(icx)}" cy="{_f(icy)}" r="19" fill="{t["accent_soft"]}" stroke="{t["accent"]}" stroke-width="1.5"/>')
        c.icon(_icon(nd.get("icon"), i), icx, icy, 22, t["accent"])
        th = block_h(len(tl), nsz, 1.2)
        mh = block_h(len(ml), 12, 1.2) + 10 if ml else 0
        blk = th + (10 + mh if ml else 0)
        ty = sy + nh / 2 - blk / 2
        c.text(sx + 58, ty, tl, "sans_m", nsz, t["ink"], lh=1.2, box_w=tx_w, tag=f"node{i}", owner=own)
        if ml:
            py0 = ty + th + 10
            mw = max(text_width(m, "mono", 12) for m in ml) + 16
            c.add(f'<rect x="{_f(sx + 58)}" y="{_f(py0)}" width="{_f(mw)}" height="{_f(mh)}" rx="{_f(min(mh / 2, 11))}" '
                  f'fill="{t["cool_soft"]}"/>')
            c.text(sx + 66, py0 + 5, ml, "mono", 12, _ensure(t["ink"], t["cool_soft"], 6), lh=1.2, box_w=tx_w - 16,
                   tag=f"metric{i}", owner=own)
    for mx, my, ll, lim, i in labels_to_draw:
        c.pill(mx, my, ll, "mono", 10, t["bg"], t["muted_bg"], lim, stroke=t["line"], pad_x=7, tag=f"link{i}")
    return end_y


# ==============================================================================
# 4. visual_comparison
# ==============================================================================


def _visual_comparison(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    items = []
    for it in (spec.get("items") or [])[:3]:
        if not isinstance(it, dict) or not _s(it.get("label")):
            continue
        v = _num(it.get("value"))
        items.append({"label": _s(it.get("label")), "value": v if v is not None and v > 0 else 0.0,
                      "display": _s(it.get("display"), 30) or (f"{v:g}" if v else "—"),
                      "caption": _s(it.get("caption")), "hi": bool(it.get("highlight"))})
    if len(items) < 2:
        raise ValueError("visual_comparison needs >= 2 items")
    n = len(items)
    pdir = _s(spec.get("polarity_dir")).lower()
    if not any(i["hi"] for i in items):
        if pdir == "lower_better":
            pos_idxs = [j for j in range(n) if items[j]["value"] > 0] or list(range(n))
            items[min(pos_idxs, key=lambda j: items[j]["value"])]["hi"] = True
        else:
            items[max(range(n), key=lambda j: items[j]["value"])]["hi"] = True
    gap = 40 if n == 2 else 30
    pw = (W - 2 * M - (n - 1) * gap) / n
    inner = pw - 40
    metric = _s(spec.get("metric_label"), 60).upper()
    hdsz = fit_size_many([i["label"] for i in items], "sans_m", 16, inner, 2, 13)
    heads = [wrap_text(i["label"], "sans_m", hdsz, inner, 2) for i in items]
    caps = [wrap_text(i["caption"], "sans", 13, inner, 3) for i in items]
    hsize = min(_fit_size(i["display"], "serif_b", inner, 46, 20) for i in items)
    ml = wrap_text(metric, "mono", 10, inner, 1, 1.0)
    head_h = max(block_h(len(h), hdsz, 1.2) for h in heads)
    cap_h = max(block_h(len(cp), 13, 1.32) for cp in caps)
    ph = 22 + head_h + 16 + hsize * 1.05 + (8 + 12 if ml else 0) + 16 + 14 + 16 + cap_h + 22
    y += 18
    vals = [i["value"] for i in items]
    vmax = max(vals) or 1.0
    log = bool(spec.get("log_scale")) or (min(v for v in vals if v > 0) if any(vals) else 1) < vmax / 200
    pos = [v for v in vals if v > 0]
    lo = math.log10(min(pos)) - 1 if pos else 0
    hi_ = math.log10(vmax) if pos else 1

    def frac(v: float) -> float:
        if v <= 0:
            return 0.03
        if log and hi_ > lo:
            return max(0.04, (math.log10(v) - lo) / (hi_ - lo))
        return max(0.03, v / vmax)

    centers = []
    for j, it in enumerate(items):
        x = M + j * (pw + gap)
        own = f"panel{j}"
        hi = it["hi"]
        c.card(x, y, pw, ph, 16, stroke=t["accent"] if hi else t["line"], sw=2.2 if hi else 1.2)
        c.obstacle_rect(x, y, pw, ph, own)
        if hi:
            c.add(f'<rect x="{_f(x + 20)}" y="{_f(y)}" width="{_f(pw - 40)}" height="5" rx="2.5" fill="{t["accent"]}"/>')
        yy = y + 22
        c.text(x + 20, yy, heads[j], "sans_m", hdsz, t["ink"], lh=1.2, box_w=inner, tag=f"head{j}", owner=own)
        yy += head_h + 16
        c.text(x + 20, yy, wrap_text(it["display"], "serif_b", hsize, inner, 1), "serif_b", hsize, t["accent_text"] if hi else t["ink"], box_w=inner,
               tag=f"hero{j}", owner=own)
        yy += hsize * 1.05
        if ml:
            yy += 8
            c.text(x + 20, yy, ml, "mono", 10, t["muted"], ls=1.0, box_w=inner, tag=f"metric{j}", owner=own)
            yy += 12
        yy += 16
        fw = inner * frac(it["value"])
        c.add(f'<rect x="{_f(x + 20)}" y="{_f(yy)}" width="{_f(inner)}" height="14" rx="7" fill="{t["bg2"]}"/>')
        c.add(f'<rect x="{_f(x + 20)}" y="{_f(yy)}" width="{_f(fw)}" height="14" rx="7" '
              f'fill="url(#{c.uid}-{"ga" if hi else "gc"})"/>')
        for q in range(1, 10):
            qx = x + 20 + inner * q / 10
            c.add(f'<line x1="{_f(qx)}" y1="{_f(yy + 3)}" x2="{_f(qx)}" y2="{_f(yy + 11)}" stroke="{t["card"]}" '
                  f'stroke-opacity="0.75" stroke-width="1.2"/>')
        yy += 14 + 16
        if caps[j]:
            c.text(x + 20, yy, caps[j], "sans", 13, t["muted"], lh=1.32, box_w=inner, tag=f"cap{j}", owner=own)
        centers.append(x + pw / 2)
    # VS badges
    for j in range(n - 1):
        vx = M + (j + 1) * (pw + gap) - gap / 2
        vy = y + 22 + head_h / 2 + 6
        c.add(f'<circle cx="{_f(vx)}" cy="{_f(vy)}" r="17" fill="{t["ink"]}" stroke="{t["bg"]}" stroke-width="3"/>')
        c.text(vx, vy - 11 * 0.5, ["VS"], "mono", 11, t["on_ink"], anchor="middle", box_w=26, tag=f"vs{j}",
               owner=f"vs{j}")
    end = y + ph
    delta = _s(spec.get("delta_label"), 60)
    if delta:
        hi_j = next(j for j, it in enumerate(items) if it["hi"])
        if pdir == "lower_better":
            lo_j = max((j for j in range(n) if j != hi_j), key=lambda j: items[j]["value"])
        else:
            lo_j = min((j for j in range(n) if j != hi_j), key=lambda j: items[j]["value"])
        ax, bx = centers[lo_j], centers[hi_j]
        top = end
        depth = 62
        mx = (ax + bx) / 2
        ex, ey = bx, top + 18
        c.add(f'<circle cx="{_f(ax)}" cy="{_f(top + 1)}" r="5" fill="{t["deep"]}" stroke="{t["card"]}" stroke-width="2"/>')
        c.add(f'<path d="M{_f(ax)} {_f(top + 4)} Q{_f(mx)} {_f(top + depth * 2)} {_f(ex)} {_f(ey)}" fill="none" '
              f'stroke="{t["deep"]}" stroke-width="3" stroke-linecap="round"/>')
        ang = math.atan2(ey - (top + depth * 2), ex - mx)
        c.arrowhead(ex + 15 * math.cos(ang), ey + 15 * math.sin(ang), ang, 17, t["deep"])
        vy = top + depth + 1  # quadratic vertex height
        c.pill(mx, vy + 2, delta, "serif_b", 17, t["deep"], t["on_deep"], 360, pad_x=16, tag="delta")
        end = vy + 2 + 20
    return end


# ==============================================================================
# 5. visual_timeline
# ==============================================================================


def _timeline_positions(evs: list[dict[str, Any]], x_l: float, x_r: float) -> list[float]:
    """Proportional-in-time x positions when every date is a year (or 'today/now'), with a
    minimum gap so labels stay readable; even spacing otherwise."""
    n = len(evs)
    even = [x_l + i * (x_r - x_l) / (n - 1) for i in range(n)]
    years: list[float] = []
    for e in evs:
        d = _s(e.get("date")).lower()
        m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", d)
        if m:
            years.append(float(m.group(1)))
        elif d in ("today", "now", "present", "next", "future"):
            years.append(2026.0)
        else:
            return even
    if any(b <= a for a, b in zip(years, years[1:])):
        return even
    span = years[-1] - years[0]
    prop = [x_l + (y - years[0]) / span * (x_r - x_l) for y in years]
    gmin = (x_r - x_l) / (n - 1) * 0.62
    # enforce minimum gap, then rescale into [x_l, x_r]
    gaps = [max(gmin, b - a) for a, b in zip(prop, prop[1:])]
    excess = sum(gaps) - (x_r - x_l)
    if excess > 0:
        flex = [g - gmin for g in gaps]
        tot = sum(flex) or 1.0
        gaps = [g - excess * f / tot for g, f in zip(gaps, flex)]
    out = [x_l]
    for g in gaps:
        out.append(out[-1] + g)
    return out


def _visual_timeline(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    evs = [e for e in (spec.get("events") or []) if isinstance(e, dict) and (_s(e.get("label")) or _s(e.get("date")))][:6]
    if len(evs) < 2:
        raise ValueError("visual_timeline needs >= 2 events")
    n = len(evs)
    x_l, x_r = M + 64, W - M - 64
    xs = _timeline_positions(evs, x_l, x_r)
    spacing = min(b - a for a, b in zip(xs, xs[1:]))
    lw = max(48.0, min(176.0, 2 * spacing - 24))
    vals = [_num(e.get("value")) or 0.0 for e in evs]
    vmax = max(vals) if any(v > 0 for v in vals) else 0
    radii = [(9 + 11 * math.sqrt(v / vmax)) if vmax and v > 0 else 11 for v in vals]
    rmax = max(radii)
    lsz = fit_size_many([e.get("label") for e in evs], "sans_m", 14, lw, 3, 12)
    labels = [wrap_balanced(e.get("label"), "sans_m", lsz, lw, 3) for e in evs]
    stem = 22
    badge_h = 24
    above = [i for i in range(n) if i % 2 == 0]
    below = [i for i in range(n) if i % 2 == 1]

    def zone(ids: list[int]) -> float:
        return stem + badge_h + 8 + max((block_h(len(labels[i]), lsz, 1.24) for i in ids), default=0)

    y += 14
    amp = 5.0
    ry = y + zone(above) + rmax + amp

    def wave(x: float) -> float:
        return ry + amp * math.sin((x - M) / (W - 2 * M) * 2 * math.pi)

    pts = [(M + k * (W - 2 * M - 14) / 60, wave(M + k * (W - 2 * M - 14) / 60)) for k in range(61)]
    d = "M" + " L".join(f"{_f(px)} {_f(py)}" for px, py in pts)
    c.add(f'<path d="{d}" fill="none" stroke="{t["bg2"]}" stroke-width="14" stroke-linecap="round"/>')
    c.add(f'<path d="{d}" fill="none" stroke="url(#{c.uid}-ribbon)" stroke-width="5" stroke-linecap="round"/>')
    ex, ey = pts[-1]
    ang = math.atan2(ey - pts[-2][1], ex - pts[-2][0])
    c.arrowhead(ex + 12 * math.cos(ang), ey + 12 * math.sin(ang), ang, 15, t["accent"])

    for i, e in enumerate(evs):
        x, r = xs[i], radii[i]
        my = wave(x)
        hi = bool(e.get("highlight"))
        up = i % 2 == 0
        own = f"ev{i}"
        bx = min(max(x, M + lw / 2), W - M - lw / 2)
        if up:
            s_end = ry - rmax - amp - stem
            c.add(f'<line x1="{_f(x)}" y1="{_f(my - r)}" x2="{_f(x)}" y2="{_f(s_end)}" stroke="{t["line"]}" stroke-width="1.6"/>')
            by = s_end - badge_h / 2
            ly_bottom = by - badge_h / 2 - 8
            lh_ = block_h(len(labels[i]), lsz, 1.24)
            ly = ly_bottom - lh_
        else:
            s_end = ry + rmax + amp + stem
            c.add(f'<line x1="{_f(x)}" y1="{_f(my + r)}" x2="{_f(x)}" y2="{_f(s_end)}" stroke="{t["line"]}" stroke-width="1.6"/>')
            by = s_end + badge_h / 2
            ly = by + badge_h / 2 + 8
        date = _s(e.get("date"), 24)
        if date:
            fill = t["accent"] if hi else t["ink"]
            ink = t["on_accent"] if hi else t["on_ink"]
            c.pill(x, by, date, "mono", 12, fill, ink, min(lw, 150), pad_x=10, tag=f"date{i}", owner=own)
        anchor = "middle"
        lx = bx
        c.text(lx, ly, labels[i], "sans_m", lsz, t["accent_text_bg"] if hi else t["ink_bg"], anchor=anchor, lh=1.24,
               box_w=lw, tag=f"ev{i}", owner=own)
        if hi:
            c.add(f'<circle cx="{_f(x)}" cy="{_f(my)}" r="{_f(r + 9)}" fill="{t["accent"]}" opacity="0.15" '
                  f'filter="url(#{c.uid}-glow)"/>')
        c.add(f'<circle cx="{_f(x)}" cy="{_f(my)}" r="{_f(r)}" fill="{t["accent"] if hi else t["card"]}" '
              f'stroke="{t["accent"] if hi else t["cool"]}" stroke-width="3" filter="url(#{c.uid}-sh)"/>')
        c.add(f'<circle cx="{_f(x)}" cy="{_f(my)}" r="{_f(max(2.5, r * 0.3))}" fill="{t["on_accent"] if hi else t["cool"]}"/>')
    return ry + rmax + amp + zone(below) + 6


# ==============================================================================
# 6. point_counterpoint (qualitative debate / comparison without fake scores)
# ==============================================================================


def _point_counterpoint(c: _Canvas, spec: dict[str, Any], y: float) -> float:
    t = c.t
    raw_pairs = [p for p in (spec.get("pairs") or []) if isinstance(p, dict) and (_s(p.get("point")) or _s(p.get("counterpoint")))][:4]
    # Also support graceful fallback from 2 qualitative `items` if `pairs` omitted
    if not raw_pairs:
        items = [it for it in (spec.get("items") or []) if isinstance(it, dict) and _s(it.get("label"))]
        if len(items) >= 2:
            raw_pairs = [{
                "topic": _s(spec.get("metric_label") or "Core Tension", 48),
                "speaker_a": _s(items[0].get("label"), 28),
                "point": _s(items[0].get("caption") or items[0].get("display") or items[0].get("label"), 120),
                "speaker_b": _s(items[1].get("label"), 28),
                "counterpoint": _s(items[1].get("caption") or items[1].get("display") or items[1].get("label"), 120),
            }]
    if not raw_pairs:
        raise ValueError("point_counterpoint needs >= 1 pair")

    y += 14
    col_gap = 28
    col_w = (W - 2 * M - col_gap) / 2.0
    inner = col_w - 32
    rx = min(14.0, float(t.get("radius_card", 12.0)))

    # Column header labels (from first pair's speaker_a / speaker_b or defaults)
    hdr_a = _s(raw_pairs[0].get("speaker_a") or "POINT", 32).upper()
    hdr_b = _s(raw_pairs[0].get("speaker_b") or "COUNTERPOINT", 32).upper()
    c.add(f'<rect x="{M}" y="{_f(y)}" width="{_f(col_w)}" height="28" rx="{_f(min(rx, 8))}" fill="{t["accent"]}"/>')
    c.text(M + 14, y + 7, wrap_text(hdr_a, "mono", 11, col_w - 28, 1, 1.0), "mono", 11, t["on_accent"], ls=1.0,
           box_w=col_w - 28, tag="pc_hdr_a")
    rx_b = M + col_w + col_gap
    c.add(f'<rect x="{_f(rx_b)}" y="{_f(y)}" width="{_f(col_w)}" height="28" rx="{_f(min(rx, 8))}" fill="{t["deep"]}"/>')
    c.text(rx_b + 14, y + 7, wrap_text(hdr_b, "mono", 11, col_w - 28, 1, 1.0), "mono", 11, t["on_deep"], ls=1.0,
           box_w=col_w - 28, tag="pc_hdr_b")
    y += 38

    for idx, pr in enumerate(raw_pairs):
        topic = _s(pr.get("topic"), 54)
        pt_txt = _s(pr.get("point"), 140)
        cp_txt = _s(pr.get("counterpoint"), 140)
        sp_a = _s(pr.get("speaker_a"), 28)
        sp_b = _s(pr.get("speaker_b"), 28)

        if topic:
            tl = wrap_text(topic.upper(), "mono", 10, W - 2 * M, 1, 1.1)
            th = c.text(M, y, tl, "mono", 10, t["muted_bg"], ls=1.1, box_w=W - 2 * M, tag=f"pc_topic{idx}")
            y += th + 8

        la = wrap_text(pt_txt, "sans_m", 13.5, inner, 4)
        lb = wrap_text(cp_txt, "sans_m", 13.5, inner, 4)
        show_sp_a = bool(sp_a and sp_a.upper() != hdr_a)
        show_sp_b = bool(sp_b and sp_b.upper() != hdr_b)
        ha = block_h(len(la), 13.5, 1.32) + (18 if show_sp_a else 0)
        hb = block_h(len(lb), 13.5, 1.32) + (18 if show_sp_b else 0)
        rh = max(62.0, max(ha, hb) + 28)

        # Left card (Point)
        c.card(M, y, col_w, rh, rx, stroke=t["accent"], sw=1.4)
        c.add(f'<rect x="{M}" y="{_f(y + 10)}" width="4" height="{_f(rh - 20)}" rx="2" fill="{t["accent"]}"/>')
        c.obstacle_rect(M, y, col_w, rh, f"pca{idx}")
        ya = y + 14
        if show_sp_a:
            ya += c.text(M + 18, ya, wrap_text(sp_a.upper(), "mono", 9.5, inner, 1, 0.8), "mono", 9.5, t["accent_text"],
                         ls=0.8, box_w=inner, tag=f"pc_spa{idx}", owner=f"pca{idx}") + 5
        c.text(M + 18, ya, la, "sans_m", 13.5, t["ink"], lh=1.32, box_w=inner, tag=f"pc_a{idx}", owner=f"pca{idx}")

        # Right card (Counterpoint)
        c.card(rx_b, y, col_w, rh, rx, stroke=t["cool"], sw=1.4)
        c.add(f'<rect x="{_f(rx_b)}" y="{_f(y + 10)}" width="4" height="{_f(rh - 20)}" rx="2" fill="{t["cool"]}"/>')
        c.obstacle_rect(rx_b, y, col_w, rh, f"pcb{idx}")
        yb = y + 14
        if show_sp_b:
            yb += c.text(rx_b + 18, yb, wrap_text(sp_b.upper(), "mono", 9.5, inner, 1, 0.8), "mono", 9.5, t["muted"],
                         ls=0.8, box_w=inner, tag=f"pc_spb{idx}", owner=f"pcb{idx}") + 5
        c.text(rx_b + 18, yb, lb, "sans_m", 13.5, t["ink"], lh=1.32, box_w=inner, tag=f"pc_b{idx}", owner=f"pcb{idx}")

        # Center tension connector dot
        mx = M + col_w + col_gap / 2.0
        my = y + rh / 2.0
        c.add(f'<line x1="{_f(M + col_w + 3)}" y1="{_f(my)}" x2="{_f(rx_b - 3)}" y2="{_f(my)}" stroke="{t["line"]}" stroke-width="1.5" stroke-dasharray="2 3"/>')
        c.add(f'<circle cx="{_f(mx)}" cy="{_f(my)}" r="4.5" fill="{t["card"]}" stroke="{t["accent"]}" stroke-width="2"/>')

        y += rh + 14
    return y


# ==============================================================================
# Assembly
# ==============================================================================

_RENDERERS = {
    "causal_flow": _causal_flow,
    "scale_ladder": _scale_ladder,
    "concept_map": _concept_map,
    "visual_comparison": _visual_comparison,
    "visual_timeline": _visual_timeline,
    "point_counterpoint": _point_counterpoint,
}


def _defs(c: _Canvas) -> str:
    t, u = c.t, c.uid
    return (
        "<defs>"
        f'<filter id="{u}-sh" x="-20%" y="-20%" width="140%" height="150%">'
        f'<feDropShadow dx="0" dy="2" stdDeviation="2.6" flood-color="{t["ink"]}" flood-opacity="0.13"/></filter>'
        f'<filter id="{u}-glow" x="-30%" y="-80%" width="160%" height="260%"><feGaussianBlur stdDeviation="5"/></filter>'
        f'<linearGradient id="{u}-ga" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{_mix(t["accent"], t["warm"], 0.45)}"/>'
        f'<stop offset="1" stop-color="{t["accent"]}"/></linearGradient>'
        f'<linearGradient id="{u}-gc" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{_mix(t["cool"], t["card"], 0.45)}"/>'
        f'<stop offset="1" stop-color="{t["cool"]}"/></linearGradient>'
        f'<linearGradient id="{u}-gav" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="{_mix(t["accent"], t["warm"], 0.45)}"/>'
        f'<stop offset="1" stop-color="{t["accent"]}"/></linearGradient>'
        f'<linearGradient id="{u}-gcv" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="{_mix(t["cool"], t["card"], 0.45)}"/>'
        f'<stop offset="1" stop-color="{t["cool"]}"/></linearGradient>'
        f'<linearGradient id="{u}-ribbon" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{t["cool"]}"/>'
        f'<stop offset="1" stop-color="{t["accent"]}"/></linearGradient>'
        f'<radialGradient id="{u}-hub" cx="0.38" cy="0.32" r="0.8"><stop offset="0" stop-color="{_mix(t["accent"], "#ffffff", 0.12)}"/>'
        f'<stop offset="1" stop-color="{_mix(t["accent"], "#000000", 0.12)}"/></radialGradient>'
        f'<linearGradient id="{u}-bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{t["bg"]}"/>'
        f'<stop offset="1" stop-color="{_mix(t["bg"], t["bg2"], 0.35)}"/></linearGradient>'
        f'<pattern id="{u}-dots" width="18" height="18" patternUnits="userSpaceOnUse">'
        f'<circle cx="2" cy="2" r="0.9" fill="{t["ink"]}" fill-opacity="0.06"/></pattern>'
        "</defs>"
    )


def render_visual_diagram_with_report(spec: dict[str, Any], tokens: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    if not isinstance(spec, dict):
        raise ValueError("spec must be a dict")
    kind = _s(spec.get("kind")).lower()
    if kind not in _RENDERERS:
        raise ValueError(f"unknown diagram kind: {kind!r}")
    t = normalize_tokens(tokens)
    c = _Canvas(t, _uid(spec))
    role_tok = _ACTIVE_ROLES.set(c.roles)
    try:
        y = _header(c, spec, kind)
        y = _RENDERERS[kind](c, spec, y + 4)
        H = int(math.ceil(y + 26))
        warnings = []
        if H > MAX_H:
            warnings.append(f"height {H} exceeds {MAX_H}")
        rx_outer = min(18.0, max(2.0, float(t.get("radius_card", 14.0)) + 4.0))
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
                f'role="img" aria-label="{html.escape(_s(spec.get("title")), quote=True)}">')
        bg = (f'<rect x="0" y="0" width="{W}" height="{H}" rx="{_f(rx_outer)}" fill="url(#{c.uid}-bg)"/>'
              f'<rect x="0" y="0" width="{W}" height="{H}" rx="{_f(rx_outer)}" fill="url(#{c.uid}-dots)"/>'
              f'<rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="{_f(max(1.5, rx_outer - 0.5))}" fill="none" stroke="{t["line"]}" stroke-width="1.5"/>')
        svg = head + _defs(c) + bg + "".join(c.parts) + "</svg>"
        rep = c.verify(H)
        rep.update({"kind": kind, "width": W, "height": H, "warnings": warnings})
        return svg, rep
    finally:
        _ACTIVE_ROLES.reset(role_tok)


def render_visual_diagram_svg(spec: dict[str, Any], tokens: dict[str, Any] | None) -> str:
    return render_visual_diagram_with_report(spec, tokens)[0]


def _active_families_from_tokens(tokens: dict[str, Any] | None) -> list[str]:
    t = normalize_tokens(tokens)
    return [t["font_display"], t["font_body"], t["font_mono"]]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "diagram"


def _prepare(spec: dict[str, Any], tokens: dict[str, Any] | None, out_dir: Path, stem: str | None) -> dict[str, Any]:
    res: dict[str, Any] = {"ok": False, "kind": None, "svg_path": None, "png_path": None, "width": W, "height": 0,
                           "errors": [], "warnings": [], "overflow": []}
    try:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        svg, rep = render_visual_diagram_with_report(spec, tokens)
        ET.fromstring(svg)  # XML validity
        name = stem or _slug(_s(spec.get("diagram_id")) or f"{spec.get('kind')}_{_uid(spec)}")
        svg_path = out_dir / f"{name}.svg"
        svg_path.write_text(svg, encoding="utf-8")
        res.update({"kind": rep["kind"], "svg_path": svg_path, "height": rep["height"],
                    "overflow": rep["overflow"], "warnings": rep["warnings"]})
        res["errors"] = list(rep["overflow"]) + [w for w in rep["warnings"] if "exceeds" in w]
    except Exception as exc:  # never raise
        res["errors"] = [f"{type(exc).__name__}: {exc}"]
    return res


def compile_visual_diagrams_batch(specs: list[dict[str, Any]], tokens: dict[str, Any] | None, out_dir: Path) -> list[dict[str, Any]]:
    """Render + verify + rasterize many specs using the persistent Chromium browser pool. Never raises."""
    results = [_prepare(s, tokens, out_dir, None) for s in (specs or [])]
    svgs = [r["svg_path"] for r in results if r["svg_path"] is not None]
    pngs: dict[str, Path] = {}
    if svgs:
        try:
            from studio.typst_engine import rasterize_svg_2x_for_typst
            pngs = rasterize_svg_2x_for_typst(svgs, active_families=_active_families_from_tokens(tokens))
        except Exception as exc:
            for r in results:
                if r["svg_path"] is not None:
                    r["errors"].append(f"rasterize failed: {type(exc).__name__}: {exc}")
    for r in results:
        if r["svg_path"] is not None:
            p = pngs.get(r["svg_path"].name)
            r["png_path"] = p
            r["ok"] = bool(p and p.is_file()) and not r["errors"]
    return results


def compile_visual_diagram_to_png(spec: dict[str, Any], tokens: dict[str, Any] | None, out_dir: Path,
                                  stem: str | None = None) -> dict[str, Any]:
    """Write `<stem>.svg` + 2.5x `<stem>_2x.png`; verify zero overflow/collision. Never raises.

    Returns {ok, kind, svg_path, png_path, width, height, errors, warnings, overflow}.
    `ok` is False when the spec is invalid, rasterization failed, or any text overflows/collides.
    """
    r = _prepare(spec, tokens, out_dir, stem)
    if r["svg_path"] is None:
        return r
    try:
        from studio.typst_engine import rasterize_svg_2x_for_typst
        p = rasterize_svg_2x_for_typst([r["svg_path"]], active_families=_active_families_from_tokens(tokens)).get(r["svg_path"].name)
        r["png_path"] = p
        r["ok"] = bool(p and p.is_file()) and not r["errors"]
    except Exception as exc:
        r["errors"].append(f"rasterize failed: {type(exc).__name__}: {exc}")
    return r


__all__ = [
    "DIAGRAM_SPEC_SCHEMA", "DIAGRAM_SPECS_ARRAY_SCHEMA", "KINDS", "ICONS", "normalize_tokens",
    "render_visual_diagram_svg", "render_visual_diagram_with_report", "compile_visual_diagram_to_png",
    "compile_visual_diagrams_batch", "wrap_text", "text_width", "fit_single_line_size",
]
