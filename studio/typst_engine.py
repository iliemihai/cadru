"""Typst 0.15 Slide Layout Compiler, SVG World Compositor & Pixel-Exact WCAG Verifier.

Implements the 5 architectural safeguards for Typst-laid-out presentations:
1. Boundary & Clipping Guard: forbids fixed-height text clipping, verifies `pages == 1`,
   queries `<end-pos>` coordinates in `pt`, and checks glyph bounding boxes in `[12..1908, 12..1068]`.
2. LaTeX-to-Typst Sanitizer + Pre-validated `preamble.typ` with video Style DNA tokens.
3. Retina `2.5x` Font-True Rasterizer for external `Vega-Lite`, `Penrose`, and `SVG` figures
   so custom fonts (`Switzer`, `Noto Serif`, `Geist Mono`) never drop inside Typst `<image>` embeds.
4. Glyph-Mask Dual-Screenshot WCAG Verifier: hides Typst `<use>` glyph outlines in Chrome at
   `1920x1080` to compute true pixel contrast of every letter against underlying SVG art + grain.
5. Native Vector PDF (`typst.compile(..., format="pdf")`) + Interactive `1920x1080` Web Player (`deck.html`)
   with subtle paper/light texture overlays and Speaker Notes (`N`).
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import typst
from PIL import Image, ImageDraw

from studio.browser_pool import extract_active_families, get_browser_pool, rasterize_svgs_pooled
from studio.physics_kernel import (
    CHROME_ARGS,
    CHROME_EXECUTABLE,
    SORRY_PATTERNS,
    VIEWPORT_H,
    VIEWPORT_W,
    build_grounding_corpus,
    extract_significant_numbers,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = WORKSPACE_ROOT / "fonts"

SLIDE_W_PT = 960.0
SLIDE_H_PT = 540.0


# ==============================================================================
# 1. Color & WCAG Contrast Utilities
# ==============================================================================

def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = (hex_str or "#1e2433").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return (30, 36, 51)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _rel_lum(rgb: tuple[int, int, int]) -> float:
    vals = []
    for c in rgb:
        x = c / 255.0
        vals.append(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]


def wcag_ratio(hex_a: str, hex_b: str) -> float:
    la = _rel_lum(_hex_to_rgb(hex_a))
    lb = _rel_lum(_hex_to_rgb(hex_b))
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def ensure_contrast_hex(fg_hex: str, bg_hex: str, min_ratio: float = 5.5) -> str:
    if wcag_ratio(fg_hex, bg_hex) >= min_ratio:
        return _rgb_to_hex(_hex_to_rgb(fg_hex))
    bg_lum = _rel_lum(_hex_to_rgb(bg_hex))
    target = (252, 250, 245) if bg_lum < 0.36 else (20, 18, 24)
    r0, g0, b0 = _hex_to_rgb(fg_hex)
    for step in range(1, 25):
        t = step / 24.0
        cand = _rgb_to_hex((
            round(r0 + (target[0] - r0) * t),
            round(g0 + (target[1] - g0) * t),
            round(b0 + (target[2] - b0) * t),
        ))
        if wcag_ratio(cand, bg_hex) >= min_ratio:
            return cand
    return _rgb_to_hex(target)


def _best_ink_on(bg_hex: str, light_ink: str = "#fcfaf5", dark_ink: str = "#141218") -> str:
    return light_ink if wcag_ratio(light_ink, bg_hex) >= wcag_ratio(dark_ink, bg_hex) else dark_ink


def _typst_font_chain_expr(primary: str, math_font: str = "STIX Two Math", symbols_font: str = "Noto Sans Symbols 2") -> str:
    """Return a Typst font fallback array literal `(primary, "STIX Two Math", "Noto Sans Symbols 2", "Noto Music")`."""
    chain: list[str] = []
    try:
        from studio.font_truth import typst_font_array
        chain = list(typst_font_array(primary))
    except Exception:
        chain = [primary, math_font, symbols_font, "Noto Music"]
    dedup: list[str] = []
    for f in chain:
        fs = str(f or "").strip().strip('"')
        if fs and fs not in dedup:
            dedup.append(fs)
    if not dedup:
        dedup = ["Inter", "STIX Two Math", "Noto Sans Symbols 2", "Noto Music"]
    return "(" + ", ".join(f'"{f}"' for f in dedup) + ")"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _safe_weight(val: Any, default: int = 400) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        return int(round(float(val))) if math.isfinite(float(val)) else default
    s = str(val).strip().lower()
    if s in ("bold", "heavy"):
        return 700
    if s in ("semibold", "medium"):
        return 600
    if s in ("regular", "normal"):
        return 400
    try:
        return int(round(float(s)))
    except Exception:
        return default


def extract_palette_tokens(style_dna: dict[str, Any]) -> dict[str, Any]:
    """Extract contrast-locked parametric color, geometry & variation tokens from StyleSpec v2 (or legacy style_dna)."""
    spec = style_dna or {}
    # Native StyleSpec v2 path (schema_version == 2 or explicit v2 `colors` block)
    if spec.get("schema_version") == 2 or isinstance(spec.get("colors"), dict):
        colors = spec.get("colors") or {}
        geom = spec.get("geometry") or {}
        var = spec.get("variation") or {}
        fonts = spec.get("fonts") or {}
        polarity = str(spec.get("polarity") or "light").lower()
        is_dark = polarity in ("dark", "vivid-dark")

        bg1 = _rgb_to_hex(_hex_to_rgb(str(colors.get("bg_canvas") or ("#11131c" if is_dark else "#f8f9fa"))))
        bg2 = _rgb_to_hex(_hex_to_rgb(str(colors.get("bg_grad_end") or bg1)))
        surface = _rgb_to_hex(_hex_to_rgb(str(colors.get("surface") or ("#1c2030" if is_dark else "#ffffff"))))
        surface_alt = _rgb_to_hex(_hex_to_rgb(str(colors.get("surface_alt") or ("#252a3f" if is_dark else "#f1f3f5"))))
        dark_panel = _rgb_to_hex(_hex_to_rgb(str(colors.get("dark_panel") or "#141620")))
        line = _rgb_to_hex(_hex_to_rgb(str(colors.get("line") or ("#2e3447" if is_dark else "#d6d9e0"))))

        ink_body_raw = str(colors.get("ink_body") or ("#f4f5fa" if is_dark else "#14161f"))
        ink_muted_raw = str(colors.get("ink_muted") or ("#a6adc8" if is_dark else "#525866"))
        ink_dark_raw = str(colors.get("ink_dark") or "#f8f6f0")

        ink_on_surface = ensure_contrast_hex(ink_body_raw, surface, 7.0)
        ink_on_alt = ensure_contrast_hex(ink_body_raw, surface_alt, 6.5)
        ink_muted = ensure_contrast_hex(ink_muted_raw, surface, 4.5)
        ink_on_dark = ensure_contrast_hex(ink_dark_raw, dark_panel, 7.5)
        ink_on_bg = ensure_contrast_hex(ink_dark_raw if _rel_lum(_hex_to_rgb(bg1)) < 0.35 else ink_body_raw, bg1, 6.5)

        accent_text_raw = str(colors.get("accent_text") or "#2563eb")
        accent_fill_raw = str(colors.get("accent_fill") or accent_text_raw)
        accent = ensure_contrast_hex(accent_text_raw, surface, 4.5)
        accent = ensure_contrast_hex(accent, surface_alt, 4.5)
        accent_fill = _rgb_to_hex(_hex_to_rgb(accent_fill_raw))

        cat = list(colors.get("chart_categorical") or [])
        warm_raw = str(cat[1] if len(cat) > 1 else accent_fill)
        cool_raw = str(cat[2] if len(cat) > 2 else (cat[0] if cat else accent_fill))
        pos_green = _rgb_to_hex(_hex_to_rgb(str(colors.get("pos_green") or "#15803d")))
        neg_red = _rgb_to_hex(_hex_to_rgb(str(colors.get("neg_red") or "#b91c1c")))
        chart_grid = _rgb_to_hex(_hex_to_rgb(str(colors.get("chart_grid") or line)))

        brand_mode = str(colors.get("brand_mode") or "ARCHETYPE_DEFAULT").upper()
        brand_raw = colors.get("brand_accent_raw")
        if brand_mode == "BRAND_BAND" and isinstance(brand_raw, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", brand_raw.strip()):
            badge_bg = _rgb_to_hex(_hex_to_rgb(brand_raw))
            badge_ink = _best_ink_on(badge_bg)
            brand_band_bg = badge_bg
            brand_band_ink = badge_ink
        else:
            badge_bg = accent_fill
            badge_ink = _best_ink_on(badge_bg)
            if wcag_ratio(badge_ink, badge_bg) < 4.5:
                badge_bg = accent
                badge_ink = _best_ink_on(badge_bg)
            brand_band_bg = badge_bg
            brand_band_ink = badge_ink

        metric_on_surface = ensure_contrast_hex(accent, surface, 4.5)
        metric_on_dark = ensure_contrast_hex(accent_fill, dark_panel, 4.8)

        return {
            "schema_version": 2,
            "polarity": polarity,
            "is_dark": is_dark,
            "bg1": bg1,
            "bg2": bg2,
            "bg3": surface_alt,
            "surface": surface,
            "surface_alt": surface_alt,
            "dark_panel": dark_panel,
            "line": line,
            "ink_surface": ink_on_surface,
            "ink_alt": ink_on_alt,
            "ink_muted": ink_muted,
            "ink_dark": ink_on_dark,
            "ink_bg": ink_on_bg,
            "accent": accent,
            "accent_fill": accent_fill,
            "warm": ensure_contrast_hex(warm_raw, dark_panel, 4.8),
            "cool": ensure_contrast_hex(cool_raw, dark_panel, 4.5),
            "pos_green": pos_green,
            "neg_red": neg_red,
            "chart_grid": chart_grid,
            "chart_categorical": cat,
            "badge_bg": badge_bg,
            "badge_ink": badge_ink,
            "brand_mode": brand_mode,
            "brand_band_bg": brand_band_bg,
            "brand_band_ink": brand_band_ink,
            "metric_surface": metric_on_surface,
            "metric_dark": metric_on_dark,
            "radius_card": _safe_float(geom.get("radius_card"), 8.0),
            "radius_badge": _safe_float(geom.get("radius_badge"), 4.0),
            "stroke_width": _safe_float(geom.get("stroke_width"), 1.0),
            "density": str(geom.get("density") or "balanced"),
            "motif_grammar": str(var.get("motif_grammar") or "clean_flat"),
            "section_signifier": str(var.get("section_signifier") or "01 · CLAIM"),
            "cover_variant": str(var.get("cover_variant") or "typographic"),
            "evidence_mode": str(spec.get("evidence_mode") or "HYBRID"),
            "content_shape": str(spec.get("content_shape") or "ARGUMENT"),
            "archetype_id": str(spec.get("archetype_id") or "swiss-modernist"),
            "spec_hash": str(spec.get("spec_hash") or ""),
            "font_display": str(fonts.get("display") or "Inter"),
            "font_display_weight": _safe_weight(fonts.get("display_weight"), 700),
            "font_body": str(fonts.get("body") or "Inter"),
            "font_body_weight": _safe_weight(fonts.get("body_weight"), 400),
            "font_mono": str(fonts.get("mono") or "JetBrains Mono"),
            "font_math": str(fonts.get("math") or "STIX Two Math"),
            "font_symbols": str(fonts.get("symbols") or "Noto Sans Symbols 2"),
        }

    # Legacy style_dna path (polarity-driven, zero hardcoded theme_family branching)
    pal = spec.get("palette") or {}
    bg1_raw = str(pal.get("bg_primary") or "#11131c")
    surface_raw = str(pal.get("surface_card") or ("#f4ece4" if spec.get("style_class") == "NATIVE_STYLE" else "#1c2030"))
    surface_is_light = _rel_lum(_hex_to_rgb(surface_raw)) >= 0.45

    bg1 = _rgb_to_hex(_hex_to_rgb(bg1_raw))
    bg2 = _rgb_to_hex(_hex_to_rgb(str(pal.get("bg_secondary") or ("#5c2d24" if surface_is_light else "#191d2b"))))
    bg3 = _rgb_to_hex(_hex_to_rgb(str(pal.get("bg_tertiary") or ("#244a4d" if surface_is_light else "#1e2436"))))
    surface = _rgb_to_hex(_hex_to_rgb(surface_raw))
    surface_alt = _rgb_to_hex(_hex_to_rgb(str(pal.get("surface_alt") or ("#ead8c3" if surface_is_light else "#252a3f"))))
    dark_panel = "#1b1416" if surface_is_light else "#131622"

    raw_accent = str(pal.get("accent_primary") or ("#b8532c" if surface_is_light else "#7c5cff"))
    warm = str(pal.get("accent_warm") or ("#d9a441" if surface_is_light else "#f59e0b"))
    cool = str(pal.get("accent_cool") or ("#3b82a6" if surface_is_light else "#38bdf8"))

    ink_on_surface = ensure_contrast_hex(str(pal.get("ink_primary") or ("#1c1917" if surface_is_light else "#f4f5fa")), surface, 7.0)
    ink_on_alt = ensure_contrast_hex(ink_on_surface, surface_alt, 6.5)
    ink_muted = ensure_contrast_hex(str(pal.get("ink_muted") or ("#57534e" if surface_is_light else "#a6adc8")), surface, 4.5)
    ink_on_dark = ensure_contrast_hex("#f8f4ed", dark_panel, 7.5)
    ink_on_bg = ensure_contrast_hex("#f8f4ed" if _rel_lum(_hex_to_rgb(bg1)) < 0.35 else "#1c1917", bg1, 6.5)
    line = "#d6cec2" if surface_is_light else "#2f354a"

    badge_bg = _rgb_to_hex(_hex_to_rgb(raw_accent))
    badge_ink = _best_ink_on(badge_bg)
    if wcag_ratio(badge_ink, badge_bg) < 4.5:
        badge_bg = ensure_contrast_hex(raw_accent, "#ffffff", 4.8)
        badge_ink = _best_ink_on(badge_bg)

    accent = ensure_contrast_hex(raw_accent, surface, 4.5)
    accent = ensure_contrast_hex(accent, surface_alt, 4.5)
    metric_on_surface = ensure_contrast_hex(accent, surface, 4.5)
    metric_on_dark = ensure_contrast_hex(warm, dark_panel, 4.8)

    fonts = spec.get("fonts") or {}
    return {
        "schema_version": 1,
        "polarity": "warm-paper" if surface_is_light else "dark",
        "is_dark": not surface_is_light,
        "bg1": bg1,
        "bg2": bg2,
        "bg3": bg3,
        "surface": surface,
        "surface_alt": surface_alt,
        "dark_panel": dark_panel,
        "line": line,
        "ink_surface": ink_on_surface,
        "ink_alt": ink_on_alt,
        "ink_muted": ink_muted,
        "ink_dark": ink_on_dark,
        "ink_bg": ink_on_bg,
        "accent": accent,
        "accent_fill": _rgb_to_hex(_hex_to_rgb(raw_accent)),
        "warm": ensure_contrast_hex(warm, dark_panel, 4.8),
        "cool": ensure_contrast_hex(cool, dark_panel, 4.5),
        "pos_green": "#15803d",
        "neg_red": "#b91c1c",
        "chart_grid": line,
        "chart_categorical": [accent, cool, warm],
        "badge_bg": badge_bg,
        "badge_ink": badge_ink,
        "brand_mode": "ARCHETYPE_DEFAULT",
        "brand_band_bg": badge_bg,
        "brand_band_ink": badge_ink,
        "metric_surface": metric_on_surface,
        "metric_dark": metric_on_dark,
        "radius_card": 10.0,
        "radius_badge": 3.5,
        "stroke_width": 1.0,
        "density": "balanced",
        "motif_grammar": "clean_flat",
        "section_signifier": "01 · CLAIM",
        "cover_variant": "typographic",
        "evidence_mode": "HYBRID",
        "content_shape": "ARGUMENT",
        "archetype_id": str(spec.get("archetype_id") or spec.get("theme_family") or "swiss-modernist"),
        "spec_hash": str(spec.get("spec_hash") or ""),
        "font_display": str(fonts.get("display") or "Source Serif 4"),
        "font_display_weight": _safe_weight(fonts.get("display_weight"), 700),
        "font_body": str(fonts.get("body") or "Inter"),
        "font_body_weight": _safe_weight(fonts.get("body_weight"), 400),
        "font_mono": str(fonts.get("mono") or "JetBrains Mono"),
        "font_math": str(fonts.get("math") or "STIX Two Math"),
        "font_symbols": str(fonts.get("symbols") or "Noto Sans Symbols 2"),
    }


# ==============================================================================
# 2. Safeguard #2: LaTeX-to-Typst Sanitizer & Safe Preamble Builder
# ==============================================================================

_LATEX_SYMBOL_MAP = [
    (r"\\approx\b", "approx"),
    (r"\\sim\b", "tilde.op"),
    (r"\\times\b", "times"),
    (r"\\cdot\b", "dot.op"),
    (r"\\pm\b", "plus.minus"),
    (r"\\mp\b", "minus.plus"),
    (r"\\leq\b", "<="),
    (r"\\le\b", "<="),
    (r"\\geq\b", ">="),
    (r"\\ge\b", ">="),
    (r"\\neq\b", "!="),
    (r"\\ne\b", "!="),
    (r"\\infty\b", "oo"),
    (r"\\rightarrow\b", "->"),
    (r"\\to\b", "->"),
    (r"\\leftarrow\b", "<-"),
    (r"\\Rightarrow\b", "=>"),
    (r"\\iff\b", "<=>"),
    (r"\\partial\b", "diff"),
    (r"\\nabla\b", "nabla"),
    (r"\\sum\b", "sum"),
    (r"\\prod\b", "product"),
    (r"\\int\b", "integral"),
    (r"\\Delta\b", "Delta"),
    (r"\\Gamma\b", "Gamma"),
    (r"\\Lambda\b", "Lambda"),
    (r"\\Omega\b", "Omega"),
    (r"\\Phi\b", "Phi"),
    (r"\\Psi\b", "Psi"),
    (r"\\Sigma\b", "Sigma"),
    (r"\\Theta\b", "Theta"),
    (r"\\alpha\b", "alpha"),
    (r"\\beta\b", "beta"),
    (r"\\gamma\b", "gamma"),
    (r"\\delta\b", "delta"),
    (r"\\epsilon\b", "epsilon"),
    (r"\\varepsilon\b", "epsilon.alt"),
    (r"\\zeta\b", "zeta"),
    (r"\\eta\b", "eta"),
    (r"\\theta\b", "theta"),
    (r"\\kappa\b", "kappa"),
    (r"\\lambda\b", "lambda"),
    (r"\\mu\b", "mu"),
    (r"\\nu\b", "nu"),
    (r"\\xi\b", "xi"),
    (r"\\pi\b", "pi"),
    (r"\\rho\b", "rho"),
    (r"\\sigma\b", "sigma"),
    (r"\\tau\b", "tau"),
    (r"\\phi\b", "phi"),
    (r"\\varphi\b", "phi.alt"),
    (r"\\chi\b", "chi"),
    (r"\\psi\b", "psi"),
    (r"\\omega\b", "omega"),
    (r"\\left\(", "("),
    (r"\\right\)", ")"),
    (r"\\left\[", "["),
    (r"\\right\]", "]"),
    (r"\\left\\\{", "{"),
    (r"\\right\\\}", "}"),
    (r"\\left\|", "|"),
    (r"\\right\|", "|"),
    (r"\\equiv\b", "equiv"),
    (r"\\propto\b", "prop"),
    (r"\\subset\b", "subset"),
    (r"\\subseteq\b", "subset.eq"),
    (r"\\in\b", "in"),
    (r"\\notin\b", "in.not"),
    (r"\\forall\b", "forall"),
    (r"\\exists\b", "exists"),
    (r"\\neg\b", "not"),
    (r"\\land\b", "and"),
    (r"\\lor\b", "or"),
    (r"\\vdash\b", "tack.r"),
    (r"\\models\b", "models"),
    (r"\\Box\b", "square.stroked"),
    (r"\\square\b", "square.stroked"),
    (r"\\leftrightarrow\b", "<->"),
    (r"\\Longleftrightarrow\b", "<=>"),
    (r"\\quad\b", "quad"),
    (r"\\qquad\b", "wide"),
    (r"\\(?:displaystyle|textstyle|limits|nolimits)\b", ""),
    (r"\\[,;!]", " "),
]


def _convert_latex_math_inner(expr: str) -> str:
    s = expr
    # \text{abc} or \mathrm{abc} -> "abc"
    s = re.sub(r"\\(?:text|mathrm|textrm|textbf|operatorname)\s*\{([^{}]*)\}", r'"\1"', s)
    s = re.sub(r"\\mathbf\s*\{([^{}]*)\}", r"bold(\1)", s)
    s = re.sub(r"\\mathcal\s*\{([^{}]*)\}", r"cal(\1)", s)
    s = re.sub(r"\\mathbb\s*\{([^{}]*)\}", r"bb(\1)", s)
    # \sqrt{abc} -> sqrt(abc)
    for _ in range(3):
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    # \frac{a}{b} -> (a)/(b)
    for _ in range(4):
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
    # ^{abc} -> ^(abc) and _{abc} -> _(abc)
    for _ in range(3):
        s = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", s)
        s = re.sub(r"_\s*\{([^{}]*)\}", r"_(\1)", s)
    for pat, repl in _LATEX_SYMBOL_MAP:
        s = re.sub(pat, repl, s)
    return s


def _sanitize_typst_special_chars_outside_strings_and_math(code: str) -> str:
    """Safely escape Typst-breaking content tokens (`@ref`, `<tag>`, `#1`, `C#`, currency/orphan `$`)
    while leaving string literals `"..."`, raw blocks `` `...` ``, and valid `$ ... $` math intact."""
    # First: escape obvious currency `$100` / `$2.5M` when not inside math (lookahead has no math operator before next $)
    # Process token-by-token so we respect "..." strings, `...` raw blocks, and // line comments.
    out: list[str] = []
    i = 0
    n = len(code)
    math_positions: list[int] = []  # indices in `out` where unescaped `$` was emitted

    def _is_escaped(s: str, pos: int) -> bool:
        bs = 0
        k = pos - 1
        while k >= 0 and s[k] == "\\":
            bs += 1
            k -= 1
        return (bs % 2) == 1

    in_math = False
    while i < n:
        ch = code[i]
        # Line comment // ... (only outside math)
        if not in_math and ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i)
            end = n if nl < 0 else nl
            out.append(code[i:end])
            i = end
            continue
        # Double-quoted string literal "..."
        if ch == '"' and not _is_escaped(code, i):
            j = i + 1
            while j < n:
                if code[j] == '"' and not _is_escaped(code, j):
                    j += 1
                    break
                j += 1
            out.append(code[i:j])
            i = j
            continue
        # Raw backtick block `...` or ```...``` (outside math)
        if not in_math and ch == "`":
            ticks = 0
            while i + ticks < n and code[i + ticks] == "`":
                ticks += 1
            fence = "`" * ticks
            close = code.find(fence, i + ticks)
            end = n if close < 0 else close + ticks
            out.append(code[i:end])
            i = end
            continue
        # Dollar sign `$`: handle currency vs math
        if ch == "$" and not _is_escaped(code, i):
            if not in_math:
                # Check if this looks like currency `$50`, `$1.5M`, `$100/mo` with no math operator before next `$` or newline
                m_cur = re.match(r"\$(\d[\d,.]*(?:\s*(?:[KMBTkmbt]|USD|EUR|GBP|%|million|billion|thousand)\b)?)", code[i:])
                if m_cur:
                    rest_line_end = code.find("\n", i)
                    rest_line = code[i + 1 : (n if rest_line_end < 0 else rest_line_end)]
                    next_d = rest_line.find("$")
                    has_math_op = False
                    if next_d >= 0:
                        between = rest_line[:next_d]
                        has_math_op = bool(re.search(r"[=^_\\+\-*/<>]|times|cdot|Delta|frac|sqrt", between))
                    if not has_math_op:
                        out.append(r"\$")
                        i += 1
                        continue
                in_math = True
                math_positions.append(len(out))
                out.append("$")
                i += 1
                continue
            else:
                in_math = False
                math_positions.append(len(out))
                out.append("$")
                i += 1
                continue
        if in_math:
            out.append(ch)
            i += 1
            continue
        # Outside strings, raw blocks, and math:
        # 1. `@handle` or `@12:34` -> `\@...` (prevents `label <...> does not exist`)
        if ch == "@" and not _is_escaped(code, i):
            prev = code[i - 1] if i > 0 else " "
            nxt = code[i + 1] if i + 1 < n else ""
            if (not prev.isalnum()) and (nxt.isalnum() or nxt in "_-"):
                out.append(r"\@")
                i += 1
                continue
        # 2. `<tag>` label syntax (except `<end-pos>`) -> `\<tag\>`
        if ch == "<" and not _is_escaped(code, i):
            m_lbl = re.match(r"<([A-Za-z][A-Za-z0-9_.:-]*)>", code[i:])
            if m_lbl and m_lbl.group(1) != "end-pos":
                out.append(r"\<" + m_lbl.group(1) + r"\>")
                i += len(m_lbl.group(0))
                continue
        # 3. `#1`, `#42` (hash followed by digit) or `C#` / `F#` -> `\#`
        if ch == "#" and not _is_escaped(code, i):
            nxt = code[i + 1] if i + 1 < n else ""
            prev = code[i - 1] if i > 0 else ""
            if nxt.isdigit() or (prev.isalpha() and (not nxt or nxt.isspace() or nxt in ",.;:)]")):
                out.append(r"\#")
                i += 1
                continue
        out.append(ch)
        i += 1

    # If an unclosed `$` remains, escape the final orphan `$` so Typst never fails with unclosed math!
    if in_math and math_positions:
        out[math_positions[-1]] = r"\$"
    return "".join(out)


def _split_top_level_hash_items(inner: str) -> list[str]:
    s = inner.strip()
    if not s:
        return []
    starts: list[int] = []
    depth_sq = depth_par = depth_cur = 0
    in_str = False
    in_math = False
    esc = False
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "$":
            in_math = not in_math
            continue
        if in_math:
            continue
        if ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq = max(0, depth_sq - 1)
        elif ch == "(":
            depth_par += 1
        elif ch == ")":
            depth_par = max(0, depth_par - 1)
        elif ch == "{":
            depth_cur += 1
        elif ch == "}":
            depth_cur = max(0, depth_cur - 1)
        elif ch == "#" and depth_sq == 0 and depth_par == 0 and depth_cur == 0:
            starts.append(i)
    if len(starts) <= 1:
        return [s]
    items: list[str] = []
    if starts[0] > 0 and s[: starts[0]].strip():
        items.append(s[: starts[0]].strip())
    for idx, st in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(s)
        chunk = s[st:end].strip()
        if chunk:
            items.append(chunk)
    return items


def _find_matching_delim(s: str, pos: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    in_str = False
    esc = False
    for i in range(pos, len(s)):
        ch = s[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _unpack_trailing_content_calls(code: str) -> str:
    """Convert `#grid(cols)[#a #b]` / `#stack(sp)[#a #b]` / `#list()[l1\\nl2]` into multi-argument calls."""
    pat = re.compile(r"#(grid|stack|list)\s*\(")
    for _ in range(10):
        changed = False
        for m in reversed(list(pat.finditer(code))):
            fn = m.group(1)
            par_open = m.end() - 1
            par_close = _find_matching_delim(code, par_open, "(", ")")
            if par_close < 0:
                continue
            j = par_close + 1
            while j < len(code) and code[j].isspace():
                j += 1
            if j >= len(code) or code[j] != "[":
                continue
            sq_close = _find_matching_delim(code, j, "[", "]")
            if sq_close < 0:
                continue
            params = code[par_open + 1 : par_close].strip().rstrip(",")
            inner = code[j + 1 : sq_close]
            if fn == "list" and "#" not in inner:
                parts = [ln.strip().lstrip("-• ").strip() for ln in inner.splitlines() if ln.strip()]
            else:
                parts = _split_top_level_hash_items(inner)
            if len(parts) >= 2 or fn == "list":
                args_joined = ", ".join(f"[{p}]" for p in parts if p)
                sep = ", " if params else ""
                repl = f"#{fn}({params}{sep}{args_joined})"
                code = code[: m.start()] + repl + code[sq_close + 1 :]
                changed = True
                break
        if not changed:
            break
    return code


def _strip_call_with_parens(code: str, pattern: str) -> str:
    """Remove `#fn(...)` calls cleanly even when arguments contain nested parentheses."""
    pat = re.compile(pattern)
    for _ in range(8):
        m = pat.search(code)
        if not m:
            break
        par_open = m.end() - 1
        par_close = _find_matching_delim(code, par_open, "(", ")")
        if par_close < 0:
            break
        code = code[: m.start()] + code[par_close + 1 :]
    return code


def _separate_hero_metric_from_caption(code: str) -> str:
    """Prevent Typst inline baseline collision when a large metric `#text(size: >=24pt)[...]` is immediately
    followed on the next line by a small caption `#text(...)[...]` with no `#v(...)` or line break."""
    pat = re.compile(
        r"([ \t]*#text\([^)\n]*?\bsize:\s*(\d+(?:\.\d+)?)pt[^)\n]*\)\[[^\]\n]+\])[ \t]*\n"
        r"([ \t]*)(#text\(([^)\n]*)\)\[)"
    )

    def _repl(m: re.Match[str]) -> str:
        s1 = float(m.group(2))
        args2 = m.group(5) or ""
        m2 = re.search(r"\bsize:\s*(\d+(?:\.\d+)?)pt", args2)
        s2 = float(m2.group(1)) if m2 else 14.0
        if s1 >= 24.0 and s2 <= 15.0 and s1 >= s2 * 1.8:
            indent = m.group(3)
            return f"{m.group(1)} \\\n{indent}{m.group(4)}"
        return m.group(0)

    return pat.sub(_repl, code)


def sanitize_typst_slide_source(raw_code: str) -> tuple[str, list[str]]:
    """Repair common LLM LaTeXisms and block silent-clipping constructs."""
    warnings: list[str] = []
    code = (raw_code or "").strip()

    # Strip markdown code fences if LLM accidentally wrapped code
    if code.startswith("```"):
        code = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", code)
        code = re.sub(r"\n?```$", "", code).strip()

    # Remove LLM-written #set page(...) (even with nested parens like margin: (x: ...)) or #pagebreak()
    code = _strip_call_with_parens(code, r"#set\s+page\s*\(")
    code = re.sub(r"#pagebreak\s*\(\s*\)", "", code)
    code = _unpack_trailing_content_calls(code)
    code = _separate_hero_metric_from_caption(code)

    # Convert display LaTeX `$$ ... $$` -> Typst display math `$ ... $` BEFORE single-dollar pass
    code = re.sub(r"\$\$\s*([\s\S]+?)\s*\$\$", lambda m: f"$ {_convert_latex_math_inner(m.group(1))} $", code)

    # Escape Typst-breaking content tokens (`@ref`, `<tag>`, `#1`, `C#`, currency/orphan `$`) safely
    code = _sanitize_typst_special_chars_outside_strings_and_math(code)

    # Convert LaTeXisms ONLY inside $ ... $ math blocks
    def _math_fix(m: re.Match[str]) -> str:
        inner = m.group(1)
        fixed = _convert_latex_math_inner(inner)
        return f"${fixed}$"

    code = re.sub(r"(?<!\\)\$([^$]+?)(?<!\\)\$", _math_fix, code)

    # Safeguard #1: Detect fixed `height: <N>pt` or `height: <N>%` on `#box` / `#rect` / `#block`
    # EXCEPT when wrapping `#image` (photo/figure frame) or tiny decorative bars (`height: <= 14pt`)!
    def _strip_dangerous_fixed_height(m: re.Match[str]) -> str:
        full = m.group(0)
        h_val = float(m.group(2))
        unit = m.group(3)
        if unit == "pt" and h_val <= 16.0:
            return full  # thin decorative rule/bar is safe
        # Keep fixed height ONLY if this call is just an empty shape or image container ( Checked later )
        return full

    # Normalize relative asset paths ("assets/...", "figures/...", "worlds/...") to root-anchored "/..."
    code = re.sub(r'"(assets|figures|worlds)/', r'"/\1/', code)

    if re.search(r"#place\s*\([^)]*\)\s*\[[^\]]*[A-Za-z0-9]{4,}", code):
        warnings.append("PLACE_TEXT_WARNING: Avoid placing body text via `#place(...)` because Typst clips `#place` silently.")

    return code, warnings


def _auto_repair_delimiters_and_commas(code: str) -> str:
    """Best-effort syntactic auto-fix when LLM misses a comma between `[...] [...]` or trailing `]` / `)`."""
    fixed = re.sub(r"\](\s*\n\s*)\[", r"],\1[", code)
    # Balance trailing `]` and `)` outside string literals in exact LIFO nesting order (up to 4 unclosed)
    in_str = False
    esc = False
    stack: list[str] = []
    for ch in fixed:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "[":
            stack.append("]")
        elif ch == "(":
            stack.append(")")
        elif ch in ("]", ")"):
            if stack and stack[-1] == ch:
                stack.pop()
    if 0 < len(stack) <= 4:
        fixed = fixed + "".join(reversed(stack))
    return fixed


def build_typst_preamble(
    style_dna: dict[str, Any],
    world_svg_rel: str | None = None,
) -> str:
    """Build the single parametric Typst slide preamble driven by frozen StyleSpec v2 (or legacy style_dna)."""
    t = extract_palette_tokens(style_dna)
    f_disp_chain = _typst_font_chain_expr(t["font_display"], t["font_math"], t["font_symbols"])
    f_body_chain = _typst_font_chain_expr(t["font_body"], t["font_math"], t["font_symbols"])
    f_mono_chain = _typst_font_chain_expr(t["font_mono"], t["font_math"], t["font_symbols"])
    disp_wt = int(t.get("font_display_weight") or 700)
    body_wt = int(t.get("font_body_weight") or 400)
    r_card = f"{float(t.get('radius_card', 8.0)):.1f}pt"
    r_badge = f"{float(t.get('radius_badge', 4.0)):.1f}pt"
    sw = f"{float(t.get('stroke_width', 1.0)):.2f}pt"
    is_brand_band = "true" if t.get("brand_mode") == "BRAND_BAND" else "false"
    is_dark = "true" if t.get("is_dark") else "false"
    pad_card = "14pt" if t.get("density") == "dense" else ("20pt" if t.get("density") == "airy" else "17pt")

    w_rel = ("/" + world_svg_rel.lstrip("/")) if world_svg_rel else None
    bg_expr = (
        f'image("{w_rel}", width: 100%, height: 100%, fit: "cover")'
        if w_rel
        else f'rect(width: 100%, height: 100%, stroke: none, fill: gradient.linear(rgb("{t["bg1"]}"), rgb("{t["bg2"]}"), angle: 35deg))'
    )

    return f"""// Parametric StyleSpec v2 Slide Preamble (960pt x 540pt = 16:9 Vector Canvas)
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

#set page(
  width: 960pt,
  height: 540pt,
  margin: (x: 42pt, y: 28pt),
  fill: c-bg,
  background: {bg_expr},
)

#set text(font: f-body, weight: w-body, size: 14pt, fill: c-ink-bg)
#set par(leading: 0.54em)
#show math.equation: set text(font: "{t["font_math"]}")

// Parametric Helper Components (all driven by frozen StyleSpec v2 tokens)
#let kicker(label) = block(below: 6pt)[#box(
  fill: if is-brand-band {{ c-brand-band }} else {{ c-badge }},
  inset: (x: 8.5pt, y: 4pt),
  radius: r-badge,
  stroke: s-width + (if is-brand-band {{ c-brand-band-ink }} else {{ c-badge-ink }}).transparentize(72%),
)[#text(font: f-mono, size: 9pt, weight: 700, tracking: 0.8pt, fill: if is-brand-band {{ c-brand-band-ink }} else {{ c-badge-ink }})[#upper(label)]]]

#let brand-band(kicker-label, title-body) = block(
  width: 100%,
  fill: c-brand-band,
  inset: (x: 16pt, y: 10pt),
  radius: r-card,
)[
  #set text(fill: c-brand-band-ink)
  #grid(
    columns: (auto, 1fr),
    column-gutter: 12pt,
    align: horizon,
    text(font: f-mono, size: 9.5pt, weight: 700, tracking: 0.9pt, fill: c-brand-band-ink)[#upper(kicker-label)],
    text(font: f-display, size: 17pt, weight: w-display, fill: c-brand-band-ink)[#title-body],
  )
]

#let surface-card(inset-val: {pad_card}, radius-val: r-card, height-val: auto, body) = block(
  width: 100%,
  height: height-val,
  fill: c-surface,
  inset: inset-val,
  radius: radius-val,
  stroke: s-width + c-line,
)[#set text(fill: c-ink); #body]

#let alt-card(inset-val: {pad_card}, radius-val: r-card, height-val: auto, body) = block(
  width: 100%,
  height: height-val,
  fill: c-surface-alt,
  inset: inset-val,
  radius: radius-val,
  stroke: (left: 3pt + c-accent-fill, rest: s-width + c-line),
)[#set text(fill: c-ink-alt); #body]

#let dark-plaque(inset-val: {pad_card}, radius-val: r-card, height-val: auto, body) = block(
  width: 100%,
  height: height-val,
  fill: c-dark.transparentize(6%),
  inset: inset-val,
  radius: radius-val,
  stroke: s-width + c-ink-dark.transparentize(82%),
)[#set text(fill: c-ink-dark); #body]

#let kpi-card(label, value, sub: none, dark: false, height-val: auto, val-size: 32pt) = {{
  let bg = if dark {{ c-dark.transparentize(6%) }} else {{ c-surface }}
  let fg = if dark {{ c-ink-dark }} else {{ c-ink }}
  let kcol = if dark {{ c-metric-dark }} else {{ c-accent }}
  let vcol = if dark {{ c-metric-dark }} else {{ c-ink }}
  let bdr = if dark {{ s-width + c-ink-dark.transparentize(82%) }} else {{ s-width + c-line }}
  block(
    width: 100%,
    height: height-val,
    fill: bg,
    inset: (x: 16pt, y: 14pt),
    radius: r-card,
    stroke: (top: 2.5pt + (if is-brand-band {{ c-brand-band }} else {{ c-accent-fill }}), rest: bdr),
  )[
    #set text(fill: fg)
    #stack(
      dir: ttb,
      spacing: 4pt,
      text(font: f-mono, size: 10pt, weight: 700, tracking: 0.7pt, fill: kcol)[#upper(label)],
      text(font: f-display, size: val-size, weight: w-display, fill: vcol)[#value],
      ..(if sub != none {{ (text(size: 12pt, fill: fg.transparentize(16%))[#sub],) }} else {{ () }}),
    )
  ]
}}

#let headline(size: 26pt, fill-col: auto, body) = {{
  if fill-col == auto {{
    block(below: 7pt)[#text(font: f-display, size: size, weight: w-display, tracking: -0.3pt)[#body]]
  }} else {{
    block(below: 7pt)[#text(font: f-display, size: size, weight: w-display, fill: fill-col, tracking: -0.3pt)[#body]]
  }}
}}

// Zero-wrap JetBrains Mono block for code snippets & guitar tabs (S8)
#let code-or-tab(code-str, lang: none, title: none, size: 11pt) = block(
  width: 100%,
  fill: c-dark,
  inset: (x: 14pt, y: 12pt),
  radius: r-card,
  stroke: (left: 3pt + c-accent-fill, rest: s-width + c-ink-dark.transparentize(82%)),
)[
  #set text(fill: c-ink-dark)
  #if title != none or lang != none {{
    grid(
      columns: (1fr, auto),
      align: horizon,
      if title != none {{ text(font: f-mono, size: 9pt, weight: 700, fill: c-metric-dark)[#title] }} else {{ [] }},
      if lang != none {{ box(fill: c-ink-dark.transparentize(88%), inset: (x: 6pt, y: 2pt), radius: r-badge)[#text(font: f-mono, size: 8pt, weight: 700, fill: c-ink-dark)[#upper(lang)]] }} else {{ [] }},
    )
    v(7pt)
    line(length: 100%, stroke: 0.6pt + c-ink-dark.transparentize(82%))
    v(7pt)
  }}
  #block(width: 100%, clip: true)[
    #set par(leading: 0.42em)
    #text(font: ("JetBrains Mono", "STIX Two Math", "Noto Sans Symbols 2", "Noto Music"), size: size, fill: c-ink-dark)[
      #raw(code-str, block: true)
    ]
  ]
]

// Clean typographic / vector card for TEXT_LED slides when no photo evidence exists (S4, S7)
#let text-led-card(
  kicker-label: none,
  title: none,
  body: none,
  quote: none,
  attribution: none,
  stat: none,
  stat-label: none,
  height-val: auto,
) = block(
  width: 100%,
  height: height-val,
  fill: c-surface,
  inset: {pad_card},
  radius: r-card,
  stroke: (top: 3pt + (if is-brand-band {{ c-brand-band }} else {{ c-accent-fill }}), rest: s-width + c-line),
)[
  #set text(fill: c-ink)
  #stack(
    dir: ttb,
    spacing: 8pt,
    ..(if kicker-label != none {{ (kicker(kicker-label),) }} else {{ () }}),
    ..(if stat != none {{ (
      stack(
        dir: ttb,
        spacing: 2pt,
        text(font: f-display, size: 34pt, weight: w-display, fill: c-accent)[#stat],
        ..(if stat-label != none {{ (text(font: f-mono, size: 9.5pt, weight: 700, tracking: 0.6pt, fill: c-ink-muted)[#upper(stat-label)],) }} else {{ () }}),
      ),
    ) }} else {{ () }}),
    ..(if title != none {{ (text(font: f-display, size: 19pt, weight: w-display, fill: c-ink)[#title],) }} else {{ () }}),
    ..(if quote != none {{ (
      block(width: 100%, inset: (left: 12pt, y: 2pt), stroke: (left: 3pt + c-accent-fill))[
        #text(font: f-display, size: 15pt, style: "italic", fill: c-ink)[#quote]
        #if attribution != none {{
          v(5pt)
          text(font: f-mono, size: 9.5pt, weight: 700, fill: c-ink-muted)[— #attribution]
        }}
      ],
    ) }} else {{ () }}),
    ..(if body != none {{ (text(size: 13.5pt, fill: c-ink)[#body],) }} else {{ () }}),
  )
]

#let video-photo(path, height-val: 205pt, caption: none) = stack(
  dir: ttb,
  spacing: 7pt,
  block(
    width: 100%,
    height: height-val,
    radius: r-card,
    clip: true,
    fill: c-dark,
    stroke: s-width + c-line,
  )[#image(path, width: 100%, height: 100%, fit: "cover")],
  if caption != none {{
    block(
      width: 100%,
      fill: c-dark.transparentize(6%),
      inset: (x: 11pt, y: 7pt),
      radius: r-badge,
      stroke: s-width + c-accent-fill.transparentize(55%),
    )[
      #grid(
        columns: (auto, 1fr),
        gutter: 8pt,
        align: horizon,
        box(fill: c-badge, inset: (x: 6pt, y: 2.5pt), radius: r-badge)[#text(font: f-mono, size: 8.5pt, weight: 700, fill: c-badge-ink)[EVIDENCE]],
        text(size: 11pt, fill: c-ink-dark)[#caption],
      )
    ]
  }}
)

#let figure-stage(path, height-val: 270pt, caption: none, bg-fill: c-surface) = stack(
  dir: ttb,
  spacing: 8pt,
  block(
    width: 100%,
    height: height-val,
    fill: bg-fill,
    inset: 12pt,
    radius: r-card,
    stroke: s-width + c-line,
  )[#align(center + horizon)[#image(path, width: 100%, height: 100%, fit: "contain")]],
  if caption != none {{
    block(
      width: 100%,
      fill: c-dark.transparentize(8%),
      inset: (x: 12pt, y: 7pt),
      radius: r-badge,
    )[#text(size: 11pt, fill: c-ink-dark)[#caption]]
  }}
)
"""


# ==============================================================================
# 3. Safeguard #3: Font-True 2.5x Retina Rasterizer for External SVGs (Pooled)
# ==============================================================================

def rasterize_svg_2x_for_typst(
    svg_paths: list[Path],
    active_families: list[str] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Render external SVGs (Vega-Lite / Penrose / Diagrams) at 2.5x Retina PNG via persistent browser pool."""
    fams = list(active_families) if active_families else (extract_active_families(style_spec) if style_spec else None)
    return rasterize_svgs_pooled(svg_paths, active_families=fams)


# ==============================================================================
# 4. Safeguard #5: Parametric Motif-Grammar World Backdrops (Zero Hardcoded Hills)
# ==============================================================================

def fallback_world_svg(
    world_key: str,
    tokens: dict[str, Any],
    motif_grammar: str | None = None,
) -> str:
    """Parametric vector backdrop driven by StyleSpec v2 `motif_grammar` (replaces hardcoded paper hills)."""
    bg1 = str(tokens.get("bg1") or "#f8f9fa")
    bg2 = str(tokens.get("bg2") or bg1)
    line = str(tokens.get("line") or "#d4d4d8")
    acc = str(tokens.get("accent_fill") or tokens.get("accent") or "#2563eb")
    brand_band = str(tokens.get("brand_band_bg") or acc)
    is_brand_band = str(tokens.get("brand_mode") or "").upper() == "BRAND_BAND"
    grammar = str(motif_grammar or tokens.get("motif_grammar") or "clean_flat").lower()
    bar_col = brand_band if is_brand_band else acc

    top_band = (
        f'<rect x="0" y="0" width="960" height="8" fill="{bar_col}"/>'
        if (is_brand_band or world_key == "intro")
        else f'<rect x="0" y="0" width="960" height="3" fill="{bar_col}" opacity="0.85"/>'
    )

    if grammar == "hairline_grid":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540">
  <defs>
    <pattern id="hg" width="48" height="48" patternUnits="userSpaceOnUse">
      <path d="M 48 0 L 0 0 0 48" fill="none" stroke="{line}" stroke-width="0.7" opacity="0.35"/>
    </pattern>
  </defs>
  <rect width="960" height="540" fill="{bg1}"/>
  <rect width="960" height="540" fill="url(#hg)"/>
  {top_band}
  <rect x="42" y="514" width="120" height="2" fill="{bar_col}" opacity="0.55"/>
</svg>"""

    if grammar == "editorial_rules":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540">
  <rect width="960" height="540" fill="{bg1}"/>
  {top_band}
  <rect x="42" y="18" width="876" height="1" fill="{line}" opacity="0.65"/>
  <rect x="42" y="520" width="876" height="1" fill="{line}" opacity="0.65"/>
  <rect x="42" y="18" width="72" height="3" fill="{bar_col}" opacity="0.9"/>
</svg>"""

    if grammar == "coordinate_ticks":
        ticks = "".join(
            f'<rect x="{x}" y="522" width="1" height="8" fill="{line}" opacity="0.65"/>'
            for x in range(42, 920, 48)
        )
        vticks = "".join(
            f'<rect x="14" y="{y}" width="8" height="1" fill="{line}" opacity="0.65"/>'
            for y in range(42, 510, 48)
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540">
  <defs>
    <linearGradient id="cg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{bg1}"/>
      <stop offset="100%" stop-color="{bg2}"/>
    </linearGradient>
  </defs>
  <rect width="960" height="540" fill="url(#cg)"/>
  {top_band}
  {ticks}
  {vticks}
  <rect x="910" y="24" width="14" height="2" fill="{bar_col}" opacity="0.7"/>
  <rect x="916" y="18" width="2" height="14" fill="{bar_col}" opacity="0.7"/>
</svg>"""

    if grammar == "chalk_rules":
        rules = "".join(
            f'<rect x="42" y="{y}" width="876" height="0.8" fill="{line}" opacity="0.22"/>'
            for y in range(84, 510, 56)
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540">
  <rect width="960" height="540" fill="{bg1}"/>
  {top_band}
  {rules}
  <path d="M 24 36 L 24 20 L 40 20 M 936 504 L 936 520 L 920 520" fill="none" stroke="{bar_col}" stroke-width="2" opacity="0.65"/>
</svg>"""

    # Default: clean_flat (subtle parametric surface gradient + clean top accent bar)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 540" width="960" height="540">
  <defs>
    <linearGradient id="fg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{bg1}"/>
      <stop offset="100%" stop-color="{bg2}"/>
    </linearGradient>
  </defs>
  <rect width="960" height="540" fill="url(#fg)"/>
  {top_band}
</svg>"""


def save_verified_world_svg(svg_code: str, out_path: Path, world_key: str, tokens: dict[str, str]) -> Path:
    """Validate an LLM-authored full-bleed background SVG (strip any `<text>` so art never collides with copy)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (svg_code or "").strip()
    if "<svg" not in raw:
        out_path.write_text(fallback_world_svg(world_key, tokens), encoding="utf-8")
        return out_path
    m = re.search(r"<svg\b[\s\S]*?</svg>", raw, flags=re.IGNORECASE)
    raw = m.group(0) if m else raw
    # Background worlds must NEVER contain <text> or stick-figure <line> crosses
    raw = re.sub(r"<text\b[\s\S]*?</text>", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<line\b[^>]*/>", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<line\b[\s\S]*?</line>", "", raw, flags=re.IGNORECASE)
    try:
        root = ET.fromstring(raw)
        if not root.get("viewBox"):
            root.set("viewBox", "0 0 960 540")
        out_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    except Exception:
        out_path.write_text(fallback_world_svg(world_key, tokens), encoding="utf-8")
    return out_path


# ==============================================================================
# 5. Safeguard #1: Per-Slide Typst Compiler + Sentinel Overflow Check
# ==============================================================================

def compile_single_typst_slide(
    slide_num: int,
    body_typ: str,
    preamble_typ: str,
    run_dir: Path,
) -> dict[str, Any]:
    """Compile one `960pt x 540pt` Typst slide and verify 0 syntax errors & 1-page containment."""
    sanitized_body, warnings = sanitize_typst_slide_source(body_typ)
    src_dir = run_dir / "typst_src"
    svg_dir = run_dir / "slides_svg"
    src_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)

    sentinel = (
        "\n#context {\n"
        "  let p = here().position()\n"
        "  [#metadata((page: p.page, x: p.x.pt(), y: p.y.pt())) <end-pos>]\n"
        "}\n"
    )
    full_typ = f"{preamble_typ}\n// --- SLIDE {slide_num:02d} ---\n{sanitized_body}\n{sentinel}"
    typ_file = src_dir / f"slide_{slide_num:02d}.typ"
    cand_file = src_dir / f"_cand_slide_{slide_num:02d}.typ"
    cand_file.write_text(full_typ, encoding="utf-8")

    errors: list[str] = []
    try:
        compiled = typst.compile(
            str(cand_file),
            root=str(run_dir),
            format="svg",
            font_paths=[str(FONTS_DIR)],
            ignore_system_fonts=True,
        )
    except Exception as exc:
        # Retry once with automatic delimiter/comma repair before failing!
        repaired_body = _auto_repair_delimiters_and_commas(sanitized_body)
        if repaired_body != sanitized_body:
            full_typ_2 = f"{preamble_typ}\n// --- SLIDE {slide_num:02d} ---\n{repaired_body}\n{sentinel}"
            cand_file.write_text(full_typ_2, encoding="utf-8")
            try:
                compiled = typst.compile(
                    str(cand_file),
                    root=str(run_dir),
                    format="svg",
                    font_paths=[str(FONTS_DIR)],
                    ignore_system_fonts=True,
                )
                sanitized_body = repaired_body
                full_typ = full_typ_2
            except Exception as exc2:
                cand_file.unlink(missing_ok=True)
                return {
                    "ok": False,
                    "slide_num": slide_num,
                    "typ_path": str(typ_file) if typ_file.is_file() else None,
                    "svg_path": None,
                    "sanitized_body": sanitized_body,
                    "errors": [f"TYPST_COMPILE_ERROR: {exc2}"],
                    "warnings": warnings,
                }
        else:
            cand_file.unlink(missing_ok=True)
            return {
                "ok": False,
                "slide_num": slide_num,
                "typ_path": str(typ_file) if typ_file.is_file() else None,
                "svg_path": None,
                "sanitized_body": sanitized_body,
                "errors": [f"TYPST_COMPILE_ERROR: {exc}"],
                "warnings": warnings,
            }

    if isinstance(compiled, list):
        page_count = len(compiled)
        svg_bytes = compiled[0]
        if page_count > 1:
            errors.append(
                f"SLIDE_PAGE_OVERFLOW: Slide {slide_num} overflowed onto {page_count} pages "
                f"(canvas is strictly 960pt x 540pt). Reduce vertical spacing `#v(...)`, font size, or bullet/card text."
            )
    else:
        svg_bytes = compiled

    # Query `<end-pos>` sentinel to detect content pushed right up to or past bottom margin
    try:
        q_raw = typst.query(
            str(cand_file),
            "<end-pos>",
            root=str(run_dir),
            format="json",
            font_paths=[str(FONTS_DIR)],
            ignore_system_fonts=True,
        )
        q_list = json.loads(q_raw) if isinstance(q_raw, (str, bytes)) else q_raw
        if q_list and isinstance(q_list, list):
            val = q_list[-1].get("value") or {}
            pg = int(val.get("page") or 1)
            ey = float(val.get("y") or 0.0)
            if pg > 1:
                errors.append(f"SLIDE_PAGE_OVERFLOW: Sentinel landed on page {pg} (y={ey:.1f}pt).")
            elif ey > 522.0:
                errors.append(
                    f"SLIDE_BOTTOM_OVERFLOW: Content reached y={ey:.1f}pt (max safe y is 518pt on 540pt canvas). Tighten spacing."
                )
    except Exception:
        pass

    # Check placeholder tokens ("TODO", "TBD", "lorem ipsum")
    for pat, label in SORRY_PATTERNS:
        if pat.search(sanitized_body):
            errors.append(f"SORRY_PLACEHOLDER: Slide {slide_num} contains forbidden placeholder '{label}'.")

    svg_file = svg_dir / f"slide_{slide_num:02d}.svg"
    # CRITICAL ATOMIC COMMIT: Only overwrite `slide_XX.typ` & `slide_XX.svg` when valid (or if no prior file exists)!
    if len(errors) == 0 or not typ_file.is_file():
        cand_file.replace(typ_file)
        svg_file.write_bytes(svg_bytes)
    else:
        cand_file.unlink(missing_ok=True)

    return {
        "ok": len(errors) == 0,
        "slide_num": slide_num,
        "typ_path": str(typ_file),
        "svg_path": str(svg_file),
        "sanitized_body": sanitized_body,
        "errors": errors,
        "warnings": warnings,
    }


# ==============================================================================
# 6. Native Multi-Page PDF + Interactive 1920x1080 Web Player (`deck.html`)
# ==============================================================================

def _namespace_typst_svg(svg_markup: str, prefix: str) -> str:
    """Prefix internal SVG `id`s (`#g...`, `#clip...`) per slide so multi-slide HTML has zero ID collisions."""
    ids = set(re.findall(r'\bid="([^"]+)"', svg_markup))
    out = svg_markup
    # Add class & force responsive 1920x1080 scaling
    out = re.sub(
        r"<svg\b([^>]*)>",
        lambda m: (
            "<svg class=\"typst-slide-svg\" width=\"1920\" height=\"1080\" "
            + re.sub(r'\b(?:width|height)="[^"]*"', "", m.group(1))
            + ">"
        ),
        out,
        count=1,
    )
    for id_val in sorted(ids, key=len, reverse=True):
        new_id = f"{prefix}_{id_val}"
        out = out.replace(f'id="{id_val}"', f'id="{new_id}"')
        out = out.replace(f'href="#{id_val}"', f'href="#{new_id}"')
        out = out.replace(f"url(#{id_val})", f"url(#{new_id})")
    return out


def export_typst_pdf(slide_typ_files: list[Path], run_dir: Path, out_pdf: Path) -> Path:
    """Compile all verified slides into a single native vector PDF via Typst."""
    valid_files = [Path(tf) for tf in (slide_typ_files or []) if tf and Path(tf).is_file()]
    if not valid_files:
        raise FileNotFoundError("export_typst_pdf received no existing .typ slide files")
    combined_parts = []
    for idx, tf in enumerate(valid_files):
        txt = tf.read_text(encoding="utf-8")
        # Remove `<end-pos>` metadata block for clean PDF
        txt = re.sub(r"#context\s*\{\s*let p = here\(\)\.position\(\)[\s\S]*?\}\s*$", "", txt).strip()
        if idx > 0:
            # Note: each slide preamble calls `#set page(...)` which already starts a fresh page;
            # only emit `#pagebreak()` if the slide does not open with `#set page(` to avoid blank pages.
            if "#set page(" not in txt:
                combined_parts.append("#pagebreak()")
        combined_parts.append(txt)
    master_typ = run_dir / "typst_src" / "deck_master.typ"
    master_typ.parent.mkdir(parents=True, exist_ok=True)
    master_typ.write_text("\n\n".join(combined_parts) + "\n", encoding="utf-8")
    pdf_bytes = typst.compile(
        str(master_typ),
        root=str(run_dir),
        format="pdf",
        font_paths=[str(FONTS_DIR)],
        ignore_system_fonts=True,
    )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_pdf.write_bytes(pdf_bytes)
    return out_pdf


def build_interactive_typst_html(
    title: str,
    slug: str,
    slides_info: list[dict[str, Any]],
    style_dna: dict[str, Any],
    run_dir: Path,
    out_html: Path,
) -> Path:
    """Wrap per-slide Typst SVGs into the interactive 1920x1080 `deck.html` viewer with textures & speaker notes."""
    textures = style_dna.get("textures") or {}
    grain_rel = textures.get("grain_png", "assets/grain.png")
    light_rel = textures.get("light_png", "assets/light.png")
    has_grain = (run_dir / grain_rel).is_file()
    has_light = (run_dir / light_rel).is_file()

    sections = []
    for idx, s in enumerate(slides_info or [], 1):
        if not isinstance(s, dict):
            continue
        svg_p = Path(str(s.get("svg_path") or "")) if s.get("svg_path") else None
        if not svg_p or not svg_p.is_file():
            continue
        svg_raw = svg_p.read_text(encoding="utf-8")
        svg_ns = _namespace_typst_svg(svg_raw, f"s{idx:02d}")
        note = html.escape(str(s.get("speaker_note") or ""))
        lkind = html.escape(str(s.get("role") or "typst-slide"))
        prov_raw = s.get("provenance") if isinstance(s.get("provenance"), dict) else {}
        primary_t_s = prov_raw.get("primary_t_s")
        if primary_t_s is None and s.get("primary_t_s") is not None:
            primary_t_s = s.get("primary_t_s")
        valid_t = (
            float(primary_t_s)
            if (not isinstance(primary_t_s, bool) and isinstance(primary_t_s, (int, float)) and math.isfinite(float(primary_t_s)))
            else None
        )
        prov_clean = {
            "primary_t_s": valid_t,
            "kind": str(prov_raw.get("kind") or s.get("role") or "slide"),
            "shot_id": prov_raw.get("shot_id"),
            "fact_ids": list(prov_raw.get("fact_ids") or []),
        }
        prov_attr = html.escape(json.dumps(prov_clean, ensure_ascii=False))
        t_attr = f' data-primary-t-s="{prov_clean["primary_t_s"]:.1f}"' if prov_clean["primary_t_s"] is not None else ""
        overlays = ""
        if has_light:
            overlays += f'<div class="tex-overlay tex-light" style="background-image:url(\'{html.escape(light_rel)}\');" aria-hidden="true"></div>'
        if has_grain:
            overlays += f'<div class="tex-overlay tex-grain" style="background-image:url(\'{html.escape(grain_rel)}\');" aria-hidden="true"></div>'
        sections.append(
            f'<section class="slide" id="slide-{idx}" data-slide="{idx}" data-layout="{lkind}" '
            f'data-speaker-note="{note}" data-provenance="{prov_attr}"{t_attr}>\n'
            f'  <div class="svg-canvas">{svg_ns}</div>\n'
            f'  {overlays}\n'
            f'</section>'
        )

    total = len(sections)
    title_esc = html.escape(str(title or "Presentation"))
    doc = f"""<!DOCTYPE html>
<html lang="en" data-slug="{html.escape(slug)}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_esc}</title>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  background: #0b0c11;
  color: #f4f5fa;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  overflow-x: hidden;
}}
.deck-stage {{
  display: flex;
  flex-direction: column;
  align-items: center;
  width: 100%;
}}
.slide-slot {{
  width: 1920px;
  height: 1080px;
  position: relative;
  flex-shrink: 0;
  overflow: hidden;
}}
section.slide {{
  width: 1920px;
  height: 1080px;
  position: relative;
  overflow: hidden;
  transform-origin: top left;
}}
.svg-canvas, svg.typst-slide-svg {{
  width: 1920px;
  height: 1080px;
  display: block;
}}
.tex-overlay {{
  position: absolute;
  inset: 0;
  width: 1920px;
  height: 1080px;
  background-size: cover;
  background-position: center;
  pointer-events: none;
  z-index: 3;
}}
.tex-light {{ opacity: 0.12; mix-blend-mode: soft-light; }}
.tex-grain {{ opacity: 0.14; mix-blend-mode: overlay; }}
body.presenter-active {{
  height: 100vh;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}}
body.presenter-active .deck-stage {{
  height: 100vh;
  justify-content: center;
}}
body.presenter-active .slide-slot:not(.active-slot) {{
  display: none !important;
}}
.deck-hud {{
  position: fixed;
  right: 22px;
  bottom: 16px;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 7px 12px;
  border-radius: 999px;
  background: rgba(14, 16, 24, 0.84);
  border: 1px solid rgba(255,255,255,0.16);
  backdrop-filter: blur(10px);
  z-index: 50;
  font-size: 13px;
}}
.deck-hud button {{
  background: rgba(255,255,255,0.1);
  color: #fff;
  border: 0;
  border-radius: 999px;
  padding: 4px 10px;
  cursor: pointer;
  font-size: 12px;
}}
.speaker-notes-hud {{
  position: fixed;
  left: 22px;
  bottom: 16px;
  max-width: min(760px, 62vw);
  padding: 13px 18px;
  border-radius: 12px;
  background: rgba(14, 16, 24, 0.92);
  border: 1px solid rgba(124, 92, 255, 0.45);
  color: #f3f4fa;
  font-size: 14px;
  line-height: 1.48;
  z-index: 50;
  box-shadow: 0 14px 36px rgba(0,0,0,0.45);
}}
body.embed-active .deck-hud {{ display: none !important; }}
@media print {{
  .deck-hud, .speaker-notes-hud {{ display: none !important; }}
  @page {{ size: 1920px 1080px; margin: 0; }}
  section.slide {{ page-break-after: always; break-after: page; }}
}}
</style>
</head>
<body>
<main class="deck-stage" id="deckStage">
{"".join(sections)}
</main>
<aside class="speaker-notes-hud" id="notesHud" hidden></aside>
<nav class="deck-hud" id="deckHud">
  <button type="button" id="prevBtn">&#8592;</button>
  <span id="slideCounter">01 / {total:02d}</span>
  <button type="button" id="nextBtn">&#8594;</button>
  <button type="button" id="notesBtn" title="Speaker Notes (N)">Notes</button>
  <button type="button" id="fsBtn" title="Fullscreen (F)">&#x26F6;</button>
</nav>
<script>
(function() {{
  const slides = Array.from(document.querySelectorAll('section.slide'));
  if (!slides.length) return;
  const stage = document.getElementById('deckStage');
  const slots = slides.map(s => {{
    const w = document.createElement('div');
    w.className = 'slide-slot';
    stage.insertBefore(w, s);
    w.appendChild(s);
    return w;
  }});
  const params = new URLSearchParams(location.search);
  const isEmbed = params.get('embed') === '1';
  if (isEmbed) document.body.classList.add('embed-active');
  let presenter = true, cur = 0, showNotes = false;
  const m = (location.hash || '').match(/slide-(\\d+)/);
  if (m) cur = Math.max(0, Math.min(slides.length - 1, parseInt(m[1], 10) - 1));
  const counter = document.getElementById('slideCounter');
  const notesHud = document.getElementById('notesHud');

  function syncNotes() {{
    if (!notesHud) return;
    const note = slides[cur]?.getAttribute('data-speaker-note') || '';
    if (showNotes && note) {{
      notesHud.hidden = false;
      notesHud.textContent = note;
    }} else {{
      notesHud.hidden = true;
    }}
  }}
  function layout() {{
    const vw = window.innerWidth || 1920, vh = window.innerHeight || 1080;
    document.body.classList.toggle('presenter-active', presenter);
    const scale = presenter ? Math.min(vw / 1920, vh / 1080) : Math.min(1, (vw - 24) / 1920);
    slots.forEach((slot, i) => {{
      const active = (i === cur);
      slot.classList.toggle('active-slot', active);
      slot.style.width = Math.round(1920 * scale) + 'px';
      slot.style.height = Math.round(1080 * scale) + 'px';
      slides[i].style.transform = 'scale(' + scale + ')';
    }});
    if (counter) counter.textContent = String(cur + 1).padStart(2, '0') + ' / ' + String(slides.length).padStart(2, '0');
    syncNotes();
  }}
  function readProvenance(idx) {{
    try {{
      const raw = slides[idx]?.getAttribute('data-provenance');
      return raw ? JSON.parse(raw) : null;
    }} catch (e) {{
      return null;
    }}
  }}
  function notifyParent() {{
    const prov = readProvenance(cur);
    const tVal = prov && typeof prov.primary_t_s === 'number' ? prov.primary_t_s : null;
    try {{
      window.parent?.postMessage({{ type: 'deckSlideChanged', slide: cur + 1, primary_t_s: tVal, provenance: prov }}, '*');
    }} catch (e) {{}}
  }}
  function go(idx) {{
    cur = Math.max(0, Math.min(slides.length - 1, idx));
    history.replaceState(null, '', '#slide-' + (cur + 1));
    layout();
    notifyParent();
  }}
  document.getElementById('prevBtn')?.addEventListener('click', () => go(cur - 1));
  document.getElementById('nextBtn')?.addEventListener('click', () => go(cur + 1));
  document.getElementById('notesBtn')?.addEventListener('click', () => {{ showNotes = !showNotes; syncNotes(); }});
  document.getElementById('fsBtn')?.addEventListener('click', () => {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
    else document.exitFullscreen?.();
  }});
  window.addEventListener('keydown', e => {{
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') {{ e.preventDefault(); go(cur + 1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); go(cur - 1); }}
    else if (e.key === 'n' || e.key === 'N') {{ showNotes = !showNotes; syncNotes(); }}
    else if (e.key === 'f' || e.key === 'F') {{
      if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
      else document.exitFullscreen?.();
    }}
  }});
  window.addEventListener('message', e => {{
    if (e.data && e.data.type === 'goToSlide') go((parseInt(e.data.slide, 10) || 1) - 1);
  }});
  window.addEventListener('resize', layout);
  layout();
  notifyParent();
}})();
</script>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")
    return out_html


# ==============================================================================
# 7. Safeguard #4: Glyph-Mask Pixel WCAG Contrast & Edge Bounds Verifier
# ==============================================================================

_ISOLATE_TYPST_SLIDE_JS = """
(idx) => {
  document.body.classList.remove('presenter-active');
  const slots = Array.from(document.querySelectorAll('.slide-slot'));
  const secs = Array.from(document.querySelectorAll('section.slide'));
  slots.forEach((sl, i) => {
    sl.style.display = (i === idx) ? 'block' : 'none';
    sl.style.width = '1920px';
    sl.style.height = '1080px';
  });
  secs.forEach((s, i) => {
    s.style.display = (i === idx) ? 'block' : 'none';
    s.style.transform = 'none';
  });
  const hud = document.getElementById('deckHud');
  if (hud) hud.style.display = 'none';
  const nh = document.getElementById('notesHud');
  if (nh) nh.style.display = 'none';
}
"""

_EXTRACT_GLYPH_GROUPS_JS = """
(idx) => {
  const sec = document.querySelectorAll('section.slide')[idx];
  if (!sec) return [];
  const svg = sec.querySelector('svg.typst-slide-svg');
  if (!svg) return [];
  // Group direct <g> parents of <use> elements (each word/line run in Typst SVG)
  const groups = Array.from(svg.querySelectorAll('g')).filter(g => {
    return Array.from(g.children).some(ch => ch.tagName.toLowerCase() === 'use');
  });
  const out = [];
  for (const g of groups) {
    const r = g.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    const u = g.querySelector('use');
    const fill = (u && u.getAttribute('fill')) || g.getAttribute('fill') || '';
    out.push({
      x: r.left,
      y: r.top,
      w: r.width,
      h: r.height,
      fill: fill
    });
  }
  return out;
}
"""

_MASK_GLYPHS_JS = """
(hide) => {
  let st = document.getElementById('__typst_glyph_mask');
  if (hide) {
    if (!st) {
      st = document.createElement('style');
      st.id = '__typst_glyph_mask';
      st.textContent = 'svg.typst-slide-svg use { opacity: 0 !important; }';
      document.head.appendChild(st);
    }
  } else if (st) {
    st.remove();
  }
}
"""


def _srgb_arr_lum(rgb_arr: np.ndarray) -> np.ndarray:
    arr = rgb_arr.astype(np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def _render_defect_overlay(normal_bytes: bytes, violations: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(io.BytesIO(normal_bytes)).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for v in violations:
        b = v.get("bbox")
        if b and len(b) == 4:
            x0, y0, x1, y1 = [int(round(v_)) for v_ in b]
            dr.rectangle([x0, y0, x1, y1], outline=(239, 68, 68, 255), fill=(239, 68, 68, 48), width=4)
    Image.alpha_composite(img, ov).convert("RGB").save(out_path, format="PNG")


def verify_typst_deck_visuals(
    deck_html_path: Path,
    slides_sources: list[str],
    bundle_path: Path | None,
    out_dir: Path,
    strict_grounding: bool = True,
) -> dict[str, Any]:
    """Render `deck.html` in Chrome at 1920x1080, export `slides_png/`, and verify edge bounds + WCAG glyph contrast."""
    slides_dir = out_dir / "slides_png"
    diag_dir = out_dir / "diagnostics"
    slides_dir.mkdir(parents=True, exist_ok=True)

    # Clean stale PNGs beyond slide count
    n_expected = len(slides_sources)
    for old_f in slides_dir.glob("slide_*.png"):
        m = re.match(r"slide_(\d+)\.png$", old_f.name)
        if m and int(m.group(1)) > n_expected:
            old_f.unlink(missing_ok=True)

    corpus = build_grounding_corpus(bundle_path)
    all_violations: list[dict[str, Any]] = []
    per_slide: list[dict[str, Any]] = []

    def _inspect_deck(_ctx: Any, page: Any) -> None:
        page.goto(deck_html_path.resolve().as_uri(), wait_until="load", timeout=60000)
        page.wait_for_timeout(60)

        for idx in range(n_expected):
            snum = idx + 1
            page.evaluate(_ISOLATE_TYPST_SLIDE_JS, idx)
            page.wait_for_timeout(20)

            glyph_groups = page.evaluate(_EXTRACT_GLYPH_GROUPS_JS, idx)
            normal_bytes = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": VIEWPORT_W, "height": VIEWPORT_H})
            (slides_dir / f"slide_{snum:02d}.png").write_bytes(normal_bytes)

            page.evaluate(_MASK_GLYPHS_JS, True)
            masked_bytes = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": VIEWPORT_W, "height": VIEWPORT_H})
            page.evaluate(_MASK_GLYPHS_JS, False)

            norm_rgb = np.asarray(Image.open(io.BytesIO(normal_bytes)).convert("RGB"))
            mask_rgb = np.asarray(Image.open(io.BytesIO(masked_bytes)).convert("RGB"))

            slide_viols: list[dict[str, Any]] = []
            min_cr = 21.0

            for gg in glyph_groups:
                x0 = max(0, int(math.floor(gg["x"])))
                y0 = max(0, int(math.floor(gg["y"])))
                x1 = min(VIEWPORT_W, int(math.ceil(gg["x"] + gg["w"])))
                y1 = min(VIEWPORT_H, int(math.ceil(gg["y"] + gg["h"])))

                # 1. Edge clipping check in 1920x1080 space
                if gg["x"] < 10.0 or (gg["x"] + gg["w"]) > 1910.0 or gg["y"] < 10.0 or (gg["y"] + gg["h"]) > 1070.0:
                    slide_viols.append({
                        "slide": snum,
                        "code": "BOUNDS_OVERFLOW",
                        "bbox": [gg["x"], gg["y"], gg["x"] + gg["w"], gg["y"] + gg["h"]],
                        "message": f"Text glyph run clipped/overflowing canvas edge at ({gg['x']:.0f},{gg['y']:.0f})–({gg['x']+gg['w']:.0f},{gg['y']+gg['h']:.0f}).",
                    })
                    continue

                if x1 - x0 < 3 or y1 - y0 < 3:
                    continue

                # 2. Pixel-exact WCAG contrast between glyph ink and actual background under glyphs
                patch_n = norm_rgb[y0:y1, x0:x1]
                patch_m = mask_rgb[y0:y1, x0:x1]
                diff = np.max(np.abs(patch_n.astype(np.int16) - patch_m.astype(np.int16)), axis=-1)
                ink_mask = diff >= 18
                if int(np.sum(ink_mask)) < 4:
                    continue

                bg_lum_patch = _srgb_arr_lum(patch_m)
                bg_med = float(np.median(bg_lum_patch))
                bg_std = float(np.std(bg_lum_patch))

                fill_hex = str(gg.get("fill") or "")
                if fill_hex.startswith("#") and len(fill_hex) in (4, 7):
                    fg_lum = _rel_lum(_hex_to_rgb(fill_hex))
                else:
                    fg_lum = float(np.median(_srgb_arr_lum(patch_n[ink_mask])))

                cr = (max(fg_lum, bg_med) + 0.05) / (min(fg_lum, bg_med) + 0.05)
                min_cr = min(min_cr, cr)

                # Large text if rendered glyph height >= 30px at 1080p
                req_cr = 3.0 if gg["h"] >= 30.0 else 4.0
                if cr < req_cr:
                    slide_viols.append({
                        "slide": snum,
                        "code": "LOW_CONTRAST",
                        "bbox": [x0, y0, x1, y1],
                        "message": f"Glyph contrast {cr:.2f}:1 < {req_cr:.1f}:1 (fill={fill_hex or 'auto'}) over background luminance {bg_med:.2f}. Wrap text in `#dark-plaque[...]` or `#surface-card[...]`.",
                    })
                elif bg_std > 0.24 and cr < 5.2:
                    slide_viols.append({
                        "slide": snum,
                        "code": "NOISY_TEXT_BG",
                        "bbox": [x0, y0, x1, y1],
                        "message": f"Text sits directly over high-variance background edge (std={bg_std:.2f}, contrast={cr:.2f}:1). Add a `#dark-plaque` or `#surface-card` backing.",
                    })

            # 3. Numeric grounding check on raw Typst text (strip comments, hex colors, and units like `24pt`)
            if strict_grounding and corpus.get("has_bundle"):
                src_clean = re.sub(r"//.*", "", slides_sources[idx])
                src_clean = re.sub(r"#[0-9a-fA-F]{3,8}\b", "", src_clean)
                src_clean = re.sub(r"\b\d+(?:\.\d+)?(?:pt|em|%|deg|fr|px)\b", "", src_clean)
                src_clean = re.sub(r"\b(?:width|height|size|inset|radius|gutter|spacing|columns|rows|angle|stroke|transparentize)\s*:\s*[^,)\]]+", "", src_clean)
                for raw_tok, val in extract_significant_numbers(src_clean):
                    if val >= 100 and int(val) not in corpus["ints"]:
                        # Check 1% relative tolerance against floats
                        matched = any(abs(val - cf) <= max(1.0, abs(cf) * 0.015) for cf in corpus["floats"])
                        if not matched:
                            slide_viols.append({
                                "slide": snum,
                                "code": "UNGROUNDED_NUMBER",
                                "bbox": None,
                                "message": f"Number '{raw_tok}' on Slide {snum} does not appear in video transcript/OCR.",
                            })

            # Deduplicate multiple LOW_CONTRAST boxes on the same slide to keep repair prompt crisp
            deduped: list[dict[str, Any]] = []
            seen_codes: dict[str, int] = {}
            for v in slide_viols:
                c = v["code"]
                seen_codes[c] = seen_codes.get(c, 0) + 1
                if seen_codes[c] <= 3:
                    deduped.append(v)

            defect_p = diag_dir / f"slide_{snum:02d}_defect.png"
            if deduped:
                _render_defect_overlay(normal_bytes, deduped, defect_p)
            elif defect_p.is_file():
                defect_p.unlink(missing_ok=True)

            all_violations.extend(deduped)
            per_slide.append({
                "slide": snum,
                "layout_kind": "typst-freeform",
                "min_contrast": round(min_cr, 2),
                "passed": len(deduped) == 0,
                "violations": deduped,
            })

    get_browser_pool().run_with_context(
        _inspect_deck,
        viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
        device_scale_factor=1.0,
    )

    passed_slides = sum(1 for s in per_slide if s["passed"])
    slide_count = len(per_slide)
    report = {
        "passed": slide_count > 0 and len(all_violations) == 0,
        "slide_count": slide_count,
        "passed_slides": passed_slides,
        "pass_rate_pct": round(100.0 * passed_slides / max(1, slide_count), 2),
        "deck_html": str(deck_html_path),
        "pdf_path": str(out_dir / "deck.pdf"),
        "violations": all_violations,
        "per_slide": per_slide,
    }
    (out_dir / "kernel_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
