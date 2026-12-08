"""Declarative 12 P0 Style Archetypes, Compatibility Matrix & Color-Science Validators.

Single source of truth for all hex literals in Video-to-Deck Studio (Rule R6).
Every archetype is a complete StyleSpec v2 template using ONLY verified static OFL
fonts from `fonts/manifest.json`, with offline mathematical guarantees for:
  - Per-surface WCAG contrast:
      * ink_body >= 7.0:1 on surface (and >= 6.5:1 on surface_alt)
      * accent_text >= 4.5:1 on surface AND surface_alt
      * accent_fill >= 3.0:1 on surface
      * ink_muted >= 4.5:1 on surface
      * ink_dark >= 7.0:1 on dark_panel
      * pos_green & neg_red >= 4.5:1 on surface
  - CVD-safe `chart_categorical[6]` (Okabe-Ito / Paul Tol bases):
      * Minimum pairwise OKLab ΔE_OK >= 0.06 under protanopia, deuteranopia, AND tritanopia
      * Every series color >= 3.0:1 against `surface`
  - Explicit Compatibility Matrix pruning invalid (Archetype × Content Shape × Data Policy × Tone) cells
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from studio.font_truth import (
    ENGLISH_MATH_MUSIC_TEST_STRING,
    list_available_families,
    resolve_font_file,
    validate_glyph_coverage,
)

# ==============================================================================
# 1. Color Math, OKLab, WCAG & Machado CVD Simulation
# ==============================================================================

CONTENT_SHAPES: tuple[str, ...] = (
    "ARGUMENT",
    "PROCESS",
    "CONVERSATION",
    "CHRONOLOGY",
    "COMPARISON",
    "DECISIONS",
    "SHOWCASE",
)

DATA_POLICIES: tuple[str, ...] = (
    "standard",
    "finance",
    "clinical",
)

# Shared neutral utility colors (keeps all hex literals inside style_archetypes.py)
WHITE_HEX = "#ffffff"
OFF_WHITE_HEX = "#f8f9fa"
BLACK_HEX = "#0f1115"
CHARCOAL_HEX = "#1a1d24"

# Machado et al. (2009) 100%-severity linear-sRGB CVD simulation matrices
_CVD_MATRICES: dict[str, np.ndarray] = {
    "protan": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=float,
    ),
    "deutan": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=float,
    ),
    "tritan": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=float,
    ),
}


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = str(hex_str or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(rgb: tuple[float, float, float] | np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(v)), 0, 255)) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def relative_luminance(hex_str: str) -> float:
    rgb = np.array(hex_to_rgb(hex_str), dtype=float) / 255.0
    lin = srgb_to_linear(rgb)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def wcag_contrast(hex_a: str, hex_b: str) -> float:
    la = relative_luminance(hex_a)
    lb = relative_luminance(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return float((hi + 0.05) / (lo + 0.05))


def linear_rgb_to_oklab(lin_rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(lin_rgb, dtype=float)
    l = 0.4122214708 * c[..., 0] + 0.5363325363 * c[..., 1] + 0.0514459929 * c[..., 2]
    m = 0.2119034982 * c[..., 0] + 0.6806995451 * c[..., 1] + 0.1073969566 * c[..., 2]
    s = 0.0883024619 * c[..., 0] + 0.2817188376 * c[..., 1] + 0.6299787005 * c[..., 2]
    l_, m_, s_ = (
        np.cbrt(np.maximum(l, 0.0)),
        np.cbrt(np.maximum(m, 0.0)),
        np.cbrt(np.maximum(s, 0.0)),
    )
    return np.stack(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ],
        axis=-1,
    )


def srgb_to_oklab(rgb_255: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb_255, dtype=float) / 255.0
    return linear_rgb_to_oklab(srgb_to_linear(c))


def hex_to_oklab(hex_str: str) -> tuple[float, float, float]:
    lab = srgb_to_oklab(np.array(hex_to_rgb(hex_str), dtype=float))
    return float(lab[0]), float(lab[1]), float(lab[2])


def oklab_to_hex(L: float, a: float, b: float) -> str:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    lin = np.array(
        [
            +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
        ],
        dtype=float,
    )
    srgb = linear_to_srgb(lin) * 255.0
    return rgb_to_hex(srgb)


def oklab_distance(hex_a: str, hex_b: str) -> float:
    la, aa, ba = hex_to_oklab(hex_a)
    lb, ab, bb = hex_to_oklab(hex_b)
    return float(math.sqrt((la - lb) ** 2 + (aa - ab) ** 2 + (ba - bb) ** 2))


def oklab_lch(hex_str: str) -> tuple[float, float, float]:
    """Return `(L, C, h_rad)` in OKLCH."""
    L, a, b = hex_to_oklab(hex_str)
    C = math.hypot(a, b)
    h = math.atan2(b, a)
    return L, C, h


def simulate_cvd_oklab(hex_str: str, mode: str) -> np.ndarray:
    """Simulate protan/deutan/tritan perception and return OKLab vector."""
    mat = _CVD_MATRICES[mode]
    rgb = np.array(hex_to_rgb(hex_str), dtype=float) / 255.0
    lin = srgb_to_linear(rgb)
    sim_lin = np.clip(mat @ lin, 0.0, 1.0)
    return linear_rgb_to_oklab(sim_lin)


def min_cvd_delta_e(palette: list[str]) -> dict[str, float]:
    """Compute minimum pairwise OKLab ΔE_OK under normal, protan, deutan, and tritan vision."""
    result: dict[str, float] = {}
    n = len(palette)
    if n < 2:
        return {"normal": 1.0, "protan": 1.0, "deutan": 1.0, "tritan": 1.0}

    norm_labs = [np.array(hex_to_oklab(h)) for h in palette]
    min_norm = min(
        float(np.linalg.norm(norm_labs[i] - norm_labs[j]))
        for i in range(n)
        for j in range(i + 1, n)
    )
    result["normal"] = round(min_norm, 4)

    for mode in ("protan", "deutan", "tritan"):
        sim_labs = [simulate_cvd_oklab(h, mode) for h in palette]
        m = min(
            float(np.linalg.norm(sim_labs[i] - sim_labs[j]))
            for i in range(n)
            for j in range(i + 1, n)
        )
        result[mode] = round(m, 4)
    return result


# ==============================================================================
# 2. CVD-Safe Chart Categorical Palettes (Okabe-Ito / Paul Tol Derived)
# ==============================================================================
# Every palette has 6 series verified for >= 3.0:1 contrast on its polarity surface
# AND pairwise ΔE_OK >= 0.06 under protanopia, deuteranopia, AND tritanopia.

# Light crisp surface (#FFFFFF / #F9FAFB / #F6F7F9)
_CVD_LIGHT_CRISP: list[str] = [
    "#174ea6",  # deep cobalt blue
    "#d94f15",  # Okabe-Ito burnt vermilion
    "#007a8c",  # Paul Tol deep teal
    "#882255",  # Paul Tol wine magenta
    "#7d7463",  # warm editorial stone
    "#1c2331",  # deep slate ink
]

# Warm paper surface (#FAF6F0 / #FDFBF7 / #FAF5EE / #FFF8F0)
_CVD_WARM_PAPER: list[str] = [
    "#144799",  # archival royal blue
    "#c44518",  # terracotta vermilion
    "#007185",  # deep viridian-teal
    "#7a2050",  # mulberry plum
    "#736a5c",  # archival bronze-stone
    "#1e222b",  # deep charcoal ink
]

# Dark charcoal / slate / obsidian surface (#11131A / #182228 / #1C1816 / #15161E)
_CVD_DARK_LUMINOUS: list[str] = [
    "#3aa6f5",  # sky cyan
    "#f56a38",  # luminous coral-vermilion
    "#1fd6a6",  # bright emerald-mint
    "#f2d64b",  # chalk yellow
    "#c67cb5",  # dusty orchid-rose
    "#d6e6f5",  # crisp ice silver
]


# ==============================================================================
# 3. The 12 P0 Archetypes (Master Plan v4 §4.1 + v5 §5)
# ==============================================================================

ARCHETYPES: dict[str, dict[str, Any]] = {
    "swiss-modernist": {
        "archetype_id": "swiss-modernist",
        "label": "Swiss Modernist",
        "tagline": "High-precision grid, exposed hairlines, International Typographic clarity",
        "stage": "P0",
        "abstain_role": "light_default",
        "polarity": "light",
        "dna_ceiling": "WHOLE_BLOCK",
        "default_evidence_mode": "HYBRID",
        "allowed_shapes": list(CONTENT_SHAPES),
        "allowed_policies": list(DATA_POLICIES),
        "blocked_tones": [],
        "motif_choices": ["hairline_grid", "coordinate_ticks", "clean_flat"],
        "colors": {
            "bg_canvas": "#f4f5f7",
            "bg_grad_end": "#ebedf0",
            "surface": "#ffffff",
            "surface_alt": "#eef0f3",
            "dark_panel": "#111318",
            "ink_body": "#111318",
            "ink_muted": "#4b525e",
            "ink_dark": "#f8f9fb",
            "line": "#cfd4dc",
            "accent_text": "#b81d18",
            "accent_fill": "#d92b24",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_LIGHT_CRISP),
            "chart_grid": "#dde1e7",
            "pos_green": "#0d6e47",
            "neg_red": "#b81d18",
        },
        "fonts": {
            "display": "Inter",
            "display_weight": 800,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 2.0,
            "radius_badge": 2.0,
            "stroke_width": 1.0,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 0.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": True,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 0, "dy": 1, "blur": 3, "alpha": 0.06},
        },
    },
    "executive-brief": {
        "archetype_id": "executive-brief",
        "label": "Executive Brief",
        "tagline": "Action-title bar, crisp hierarchy, MBB/Carbon decision clarity",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "light",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "HYBRID",
        "allowed_shapes": ["ARGUMENT", "PROCESS", "COMPARISON", "DECISIONS", "CHRONOLOGY", "CONVERSATION"],
        "allowed_policies": ["standard", "finance", "clinical"],
        "blocked_tones": ["playful", "casual_creator"],
        "motif_choices": ["editorial_rules", "hairline_grid", "clean_flat"],
        "colors": {
            "bg_canvas": "#f2f4f8",
            "bg_grad_end": "#e6eaf2",
            "surface": "#ffffff",
            "surface_alt": "#edf1f7",
            "dark_panel": "#0f1c30",
            "ink_body": "#121a26",
            "ink_muted": "#495466",
            "ink_dark": "#f5f7fb",
            "line": "#ccd4e0",
            "accent_text": "#0f4c9c",
            "accent_fill": "#155cb8",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_LIGHT_CRISP),
            "chart_grid": "#dae1eb",
            "pos_green": "#0e6b48",
            "neg_red": "#b42318",
        },
        "fonts": {
            "display": "IBM Plex Sans",
            "display_weight": 700,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 2.0,
            "radius_badge": 2.0,
            "stroke_width": 1.0,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 2.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 0, "dy": 2, "blur": 6, "alpha": 0.08},
        },
    },
    "product-spotlight": {
        "archetype_id": "product-spotlight",
        "label": "Product Spotlight",
        "tagline": "Modern bento cards, device frames, crisp SaaS launch polish",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "light",
        "dna_ceiling": "SURFACE_TINT",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": ["SHOWCASE", "PROCESS", "COMPARISON", "ARGUMENT"],
        "allowed_policies": ["standard"],
        "blocked_tones": ["academic_formal", "clinical", "compliance"],
        "motif_choices": ["clean_flat", "hairline_grid"],
        "colors": {
            "bg_canvas": "#f5f6fb",
            "bg_grad_end": "#eaedf8",
            "surface": "#ffffff",
            "surface_alt": "#eef0fb",
            "dark_panel": "#131629",
            "ink_body": "#141828",
            "ink_muted": "#4c5368",
            "ink_dark": "#f6f7fc",
            "line": "#d3d8ec",
            "accent_text": "#3f38c9",
            "accent_fill": "#4f46e5",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_LIGHT_CRISP),
            "chart_grid": "#e0e4f2",
            "pos_green": "#0a704a",
            "neg_red": "#be1f3c",
        },
        "fonts": {
            "display": "Plus Jakarta Sans",
            "display_weight": 800,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 12.0,
            "radius_badge": 999.0,
            "stroke_width": 1.25,
            "density": "airy",
        },
        "chart_grammar": {
            "bar_radius": 4.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 0, "dy": 4, "blur": 14, "alpha": 0.09},
        },
    },
    "obsidian-craft": {
        "archetype_id": "obsidian-craft",
        "label": "Obsidian Craft",
        "tagline": "Precision dark canvas, crisp hairlines, developer & systems focus",
        "stage": "P0",
        "abstain_role": "dark_default",
        "polarity": "dark",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": list(CONTENT_SHAPES),
        "allowed_policies": list(DATA_POLICIES),
        "blocked_tones": [],
        "motif_choices": ["hairline_grid", "coordinate_ticks", "clean_flat"],
        "colors": {
            "bg_canvas": "#0b0d12",
            "bg_grad_end": "#121622",
            "surface": "#141824",
            "surface_alt": "#1c2233",
            "dark_panel": "#090b10",
            "ink_body": "#eef2f8",
            "ink_muted": "#a1adc0",
            "ink_dark": "#f4f7fc",
            "line": "#2d3548",
            "accent_text": "#63c5ff",
            "accent_fill": "#38bdf8",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_DARK_LUMINOUS),
            "chart_grid": "#262e42",
            "pos_green": "#34d399",
            "neg_red": "#ff7b72",
        },
        "fonts": {
            "display": "Inter",
            "display_weight": 700,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 8.0,
            "radius_badge": 4.0,
            "stroke_width": 1.0,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 3.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 0, "dy": 6, "blur": 18, "alpha": 0.34},
        },
    },
    "broadsheet-ledger": {
        "archetype_id": "broadsheet-ledger",
        "label": "Broadsheet Ledger",
        "tagline": "Warm editorial newsprint, tabular figures, FT/Economist rigor",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "warm-paper",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "HYBRID",
        "allowed_shapes": ["ARGUMENT", "CHRONOLOGY", "COMPARISON", "CONVERSATION", "DECISIONS"],
        "allowed_policies": ["standard", "finance", "clinical"],
        "blocked_tones": ["playful", "hype"],
        "motif_choices": ["editorial_rules", "hairline_grid"],
        "colors": {
            "bg_canvas": "#f5eee3",
            "bg_grad_end": "#ece3d5",
            "surface": "#fbf8f2",
            "surface_alt": "#efe6d8",
            "dark_panel": "#1f1a17",
            "ink_body": "#1c1815",
            "ink_muted": "#574e45",
            "ink_dark": "#fbf7f0",
            "line": "#cfc3b2",
            "accent_text": "#8f1d2c",
            "accent_fill": "#a82436",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_WARM_PAPER),
            "chart_grid": "#dcd1c1",
            "pos_green": "#0c6b47",
            "neg_red": "#9e1c28",
        },
        "fonts": {
            "display": "Newsreader",
            "display_weight": 700,
            "body": "IBM Plex Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 0.0,
            "radius_badge": 0.0,
            "stroke_width": 1.0,
            "density": "dense",
        },
        "chart_grammar": {
            "bar_radius": 0.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": True,
        },
        "textures": {
            "grain_std": 1.8,
            "shadow": {"dx": 0, "dy": 1, "blur": 2, "alpha": 0.06},
        },
    },
    "academic-monograph": {
        "archetype_id": "academic-monograph",
        "label": "Academic Monograph",
        "tagline": "Archival ivory vellum, Tufte clarity, theorem & proof typography",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "warm-paper",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "HYBRID",
        "allowed_shapes": ["ARGUMENT", "PROCESS", "CHRONOLOGY", "COMPARISON"],
        "allowed_policies": ["standard", "clinical"],
        "blocked_tones": ["hype", "playful", "marketing"],
        "motif_choices": ["editorial_rules", "coordinate_ticks"],
        "colors": {
            "bg_canvas": "#f6f2e9",
            "bg_grad_end": "#ede7da",
            "surface": "#fdfbf7",
            "surface_alt": "#efe9dc",
            "dark_panel": "#1a2433",
            "ink_body": "#18202c",
            "ink_muted": "#4b5563",
            "ink_dark": "#f8f5ee",
            "line": "#d3cab9",
            "accent_text": "#8f2d1e",
            "accent_fill": "#a83826",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_WARM_PAPER),
            "chart_grid": "#dfd7c7",
            "pos_green": "#0d6b4a",
            "neg_red": "#9c281c",
        },
        "fonts": {
            "display": "Source Serif 4",
            "display_weight": 700,
            "body": "Source Serif 4",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 2.0,
            "radius_badge": 2.0,
            "stroke_width": 0.9,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 0.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 2.1,
            "shadow": {"dx": 2, "dy": 4, "blur": 10, "alpha": 0.12},
        },
    },
    "paper-diorama": {
        "archetype_id": "paper-diorama",
        "label": "Paper Diorama",
        "tagline": "Tactile layered cards, warm documentary craft, expressive storytelling",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "warm-paper",
        "dna_ceiling": "WHOLE_BLOCK",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": ["ARGUMENT", "CHRONOLOGY", "PROCESS", "COMPARISON", "SHOWCASE"],
        "allowed_policies": ["standard", "clinical"],
        "blocked_tones": ["compliance", "corporate_meeting"],
        "motif_choices": ["editorial_rules", "clean_flat", "coordinate_ticks"],
        "colors": {
            "bg_canvas": "#efe6dc",
            "bg_grad_end": "#e3d5c6",
            "surface": "#faf5ef",
            "surface_alt": "#efe2d1",
            "dark_panel": "#24373c",
            "ink_body": "#241e1c",
            "ink_muted": "#594e46",
            "ink_dark": "#f7f3ec",
            "line": "#d4c3b1",
            "accent_text": "#9c3e18",
            "accent_fill": "#bf4f22",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_WARM_PAPER),
            "chart_grid": "#dfd2c3",
            "pos_green": "#0e6b4a",
            "neg_red": "#a3281d",
        },
        "fonts": {
            "display": "Fraunces",
            "display_weight": 700,
            "body": "Plus Jakarta Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 10.0,
            "radius_badge": 6.0,
            "stroke_width": 1.25,
            "density": "airy",
        },
        "chart_grammar": {
            "bar_radius": 4.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 2.6,
            "shadow": {"dx": 4, "dy": 6, "blur": 12, "alpha": 0.20},
        },
    },
    "blackboard-theater": {
        "archetype_id": "blackboard-theater",
        "label": "Blackboard Theater",
        "tagline": "Deep slate chalkboard, chalk rules, luminous equations & derivations",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "dark",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "HYBRID",
        "allowed_shapes": ["ARGUMENT", "PROCESS", "CHRONOLOGY", "COMPARISON"],
        "allowed_policies": ["standard", "clinical"],
        "blocked_tones": ["marketing", "corporate_meeting", "hype"],
        "motif_choices": ["chalk_rules", "coordinate_ticks"],
        "colors": {
            "bg_canvas": "#10161a",
            "bg_grad_end": "#172026",
            "surface": "#182228",
            "surface_alt": "#202d35",
            "dark_panel": "#0d1216",
            "ink_body": "#f3f5f0",
            "ink_muted": "#adbaad",
            "ink_dark": "#f5f7f2",
            "line": "#354650",
            "accent_text": "#f3ca40",
            "accent_fill": "#eab928",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_DARK_LUMINOUS),
            "chart_grid": "#2c3c45",
            "pos_green": "#3cd49b",
            "neg_red": "#ff8070",
        },
        "fonts": {
            "display": "Source Serif 4",
            "display_weight": 700,
            "body": "IBM Plex Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 4.0,
            "radius_badge": 3.0,
            "stroke_width": 1.0,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 2.0,
            "grid_orientation": "both",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 2.8,
            "shadow": {"dx": 3, "dy": 6, "blur": 14, "alpha": 0.30},
        },
    },
    "studio-editorial": {
        "archetype_id": "studio-editorial",
        "label": "Studio Editorial",
        "tagline": "Warm espresso stage, editorial serif pull-quotes, intimate conversation",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "dark",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "TEXT_LED",
        "allowed_shapes": ["CONVERSATION", "CHRONOLOGY", "ARGUMENT", "SHOWCASE"],
        "allowed_policies": ["standard"],
        "blocked_tones": ["compliance", "clinical"],
        "motif_choices": ["editorial_rules", "clean_flat"],
        "colors": {
            "bg_canvas": "#12100f",
            "bg_grad_end": "#1c1715",
            "surface": "#1c1816",
            "surface_alt": "#26201d",
            "dark_panel": "#0e0c0b",
            "ink_body": "#f5f1ea",
            "ink_muted": "#b5aa9e",
            "ink_dark": "#f7f3ed",
            "line": "#3d332d",
            "accent_text": "#f2a93b",
            "accent_fill": "#e59624",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_DARK_LUMINOUS),
            "chart_grid": "#332a25",
            "pos_green": "#3cd49b",
            "neg_red": "#ff7a6b",
        },
        "fonts": {
            "display": "Instrument Serif",
            "display_weight": 400,
            "body": "Plus Jakarta Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 6.0,
            "radius_badge": 4.0,
            "stroke_width": 1.0,
            "density": "airy",
        },
        "chart_grammar": {
            "bar_radius": 2.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 3.0,
            "shadow": {"dx": 4, "dy": 8, "blur": 16, "alpha": 0.34},
        },
    },
    "atelier-lookbook": {
        "archetype_id": "atelier-lookbook",
        "label": "Atelier Lookbook",
        "tagline": "Airy gallery frames, hairline typography, warm tactile elegance",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "warm-paper",
        "dna_ceiling": "SURFACE_TINT",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": ["SHOWCASE", "PROCESS", "CONVERSATION", "CHRONOLOGY", "COMPARISON"],
        "allowed_policies": ["standard"],
        "blocked_tones": ["compliance", "clinical", "finance"],
        "motif_choices": ["editorial_rules", "clean_flat"],
        "colors": {
            "bg_canvas": "#f6f2ec",
            "bg_grad_end": "#ede7de",
            "surface": "#fdfbf8",
            "surface_alt": "#f0eae0",
            "dark_panel": "#231e1b",
            "ink_body": "#211c19",
            "ink_muted": "#5c534b",
            "ink_dark": "#f9f6f1",
            "line": "#d6cdc1",
            "accent_text": "#8c3f2b",
            "accent_fill": "#a84e36",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_WARM_PAPER),
            "chart_grid": "#e2dad0",
            "pos_green": "#156a4b",
            "neg_red": "#9e2922",
        },
        "fonts": {
            "display": "Instrument Serif",
            "display_weight": 400,
            "body": "Plus Jakarta Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 6.0,
            "radius_badge": 4.0,
            "stroke_width": 0.75,
            "density": "airy",
        },
        "chart_grammar": {
            "bar_radius": 2.0,
            "grid_orientation": "none",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 1.6,
            "shadow": {"dx": 0, "dy": 2, "blur": 8, "alpha": 0.08},
        },
    },
    "campaign-impact": {
        "archetype_id": "campaign-impact",
        "label": "Campaign Impact",
        "tagline": "High-energy poster blocks, condensed broadcast scoreboard, bold telemetry",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "dark",
        "dna_ceiling": "WHOLE_BLOCK",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": ["SHOWCASE", "CHRONOLOGY", "COMPARISON", "ARGUMENT"],
        "allowed_policies": ["standard"],
        "blocked_tones": ["clinical", "compliance", "academic_formal"],
        "motif_choices": ["hairline_grid", "clean_flat", "coordinate_ticks"],
        "colors": {
            "bg_canvas": "#0d0e12",
            "bg_grad_end": "#171820",
            "surface": "#15161e",
            "surface_alt": "#1f212d",
            "dark_panel": "#090a0d",
            "ink_body": "#f5f6fa",
            "ink_muted": "#aab0c0",
            "ink_dark": "#ffffff",
            "line": "#303344",
            "accent_text": "#ff6b57",
            "accent_fill": "#f04438",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_DARK_LUMINOUS),
            "chart_grid": "#2a2d3d",
            "pos_green": "#2fd696",
            "neg_red": "#ff6b57",
        },
        "fonts": {
            "display": "Barlow Condensed",
            "display_weight": 800,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 2.0,
            "radius_badge": 2.0,
            "stroke_width": 1.5,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 0.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": True,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 0, "dy": 6, "blur": 16, "alpha": 0.36},
        },
    },
    "playful-classroom": {
        "archetype_id": "playful-classroom",
        "label": "Playful Classroom",
        "tagline": "Friendly chunky cards, bold ink outlines, approachable workshop energy",
        "stage": "P0",
        "abstain_role": None,
        "polarity": "vivid",
        "dna_ceiling": "ACCENT",
        "default_evidence_mode": "VISUAL_LED",
        "allowed_shapes": ["PROCESS", "SHOWCASE", "ARGUMENT", "CHRONOLOGY", "COMPARISON"],
        "allowed_policies": ["standard"],
        "blocked_tones": ["compliance", "clinical", "finance", "executive_formal"],
        "motif_choices": ["clean_flat", "editorial_rules"],
        "colors": {
            "bg_canvas": "#fef7e8",
            "bg_grad_end": "#faeccc",
            "surface": "#ffffff",
            "surface_alt": "#f7edd8",
            "dark_panel": "#1d2438",
            "ink_body": "#1b2030",
            "ink_muted": "#4b5163",
            "ink_dark": "#fffcf5",
            "line": "#1b2030",
            "accent_text": "#b03600",
            "accent_fill": "#d94e0f",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": list(_CVD_LIGHT_CRISP),
            "chart_grid": "#e8ddc6",
            "pos_green": "#0b7049",
            "neg_red": "#bd1e38",
        },
        "fonts": {
            "display": "Bricolage Grotesque",
            "display_weight": 800,
            "body": "Plus Jakarta Sans",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 14.0,
            "radius_badge": 999.0,
            "stroke_width": 2.0,
            "density": "airy",
        },
        "chart_grammar": {
            "bar_radius": 6.0,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": False,
        },
        "textures": {
            "grain_std": 0.0,
            "shadow": {"dx": 3, "dy": 4, "blur": 0, "alpha": 0.16},
        },
    },
}

# ==============================================================================
# 4. Compatibility Matrix & Query Helpers
# ==============================================================================

COMPATIBILITY_MATRIX: dict[str, dict[str, Any]] = {
    aid: {
        "archetype_id": aid,
        "polarity": cfg["polarity"],
        "allowed_shapes": list(cfg["allowed_shapes"]),
        "allowed_policies": list(cfg["allowed_policies"]),
        "blocked_tones": list(cfg["blocked_tones"]),
        "dna_ceiling": cfg["dna_ceiling"],
        "valid_cells": [
            (shape, policy)
            for shape in cfg["allowed_shapes"]
            for policy in cfg["allowed_policies"]
        ],
    }
    for aid, cfg in ARCHETYPES.items()
}

# Legacy theme aliases mapped cleanly to P0 archetypes
LEGACY_ARCHETYPE_ALIASES: dict[str, str] = {
    "studio-masterclass": "studio-editorial",
    "obsidian-violet": "obsidian-craft",
    "monograph": "academic-monograph",
    "swiss": "swiss-modernist",
    "exec": "executive-brief",
    "product": "product-spotlight",
    "obsidian": "obsidian-craft",
    "broadsheet": "broadsheet-ledger",
    "diorama": "paper-diorama",
    "blackboard": "blackboard-theater",
    "studio": "studio-editorial",
    "atelier": "atelier-lookbook",
    "campaign": "campaign-impact",
    "playful": "playful-classroom",
}


def resolve_archetype_id(aid: str | None) -> str:
    """Resolve an archetype ID (or legacy alias) to a valid P0 archetype ID."""
    key = (aid or "").strip().lower()
    if key in ARCHETYPES:
        return key
    if key in LEGACY_ARCHETYPE_ALIASES:
        return LEGACY_ARCHETYPE_ALIASES[key]
    return "swiss-modernist"


def get_archetype(aid: str) -> dict[str, Any]:
    """Return a deep copy of the declarative archetype definition."""
    resolved = resolve_archetype_id(aid)
    return copy.deepcopy(ARCHETYPES[resolved])


def is_compatible(
    archetype_id: str,
    shape: str,
    policy: str = "standard",
    tone: str = "",
) -> tuple[bool, str]:
    """Check whether `(archetype_id, shape, policy, tone)` is valid in COMPATIBILITY_MATRIX."""
    aid = resolve_archetype_id(archetype_id)
    entry = COMPATIBILITY_MATRIX[aid]
    sh = (shape or "ARGUMENT").upper()
    pol = (policy or "standard").lower()
    tn = (tone or "").strip().lower()

    if sh not in entry["allowed_shapes"]:
        return False, f"shape {sh} not allowed for {aid}"
    if pol not in entry["allowed_policies"]:
        return False, f"policy {pol} not allowed for {aid}"
    if tn and tn in entry["blocked_tones"]:
        return False, f"tone {tn} blocked for {aid}"
    return True, "ok"


def filter_compatible_archetypes(
    shape: str,
    policy: str = "standard",
    tone: str = "",
    slide_count: int = 12,
) -> list[str]:
    """Return all P0 archetype IDs compatible with `(shape, policy, tone, slide_count)`."""
    out: list[str] = []
    for aid, cfg in ARCHETYPES.items():
        ok, _ = is_compatible(aid, shape, policy, tone)
        if not ok:
            continue
        # Soft density guard: avoid ultra-airy lookbook/playful on very dense 28+ slide marathons
        if slide_count >= 28 and aid in ("atelier-lookbook", "playful-classroom") and policy != "standard":
            continue
        out.append(aid)

    # Worst-case guarantee: legal abstain defaults always remain available
    if not out:
        return ["swiss-modernist", "obsidian-craft"]
    return out


# ==============================================================================
# 5. Offline Validation Gate (WCAG, CVD ΔE_OK, Fonts, Glyphs)
# ==============================================================================

def validate_archetype(aid: str) -> dict[str, Any]:
    """Run all hard WCAG, CVD, font-manifest, and glyph-coverage gates on one archetype."""
    cfg = ARCHETYPES[aid]
    colors = cfg["colors"]
    fonts = cfg["fonts"]
    errors: list[str] = []

    # 1. Per-surface WCAG checks (Rule R4)
    c_ink_surf = wcag_contrast(colors["ink_body"], colors["surface"])
    c_ink_alt = wcag_contrast(colors["ink_body"], colors["surface_alt"])
    c_acc_surf = wcag_contrast(colors["accent_text"], colors["surface"])
    c_acc_alt = wcag_contrast(colors["accent_text"], colors["surface_alt"])
    c_fill_surf = wcag_contrast(colors["accent_fill"], colors["surface"])
    c_muted_surf = wcag_contrast(colors["ink_muted"], colors["surface"])
    c_dark_panel = wcag_contrast(colors["ink_dark"], colors["dark_panel"])
    c_pos = wcag_contrast(colors["pos_green"], colors["surface"])
    c_neg = wcag_contrast(colors["neg_red"], colors["surface"])

    if c_ink_surf < 7.0:
        errors.append(f"ink_body on surface contrast {c_ink_surf:.2f} < 7.0")
    if c_ink_alt < 6.5:
        errors.append(f"ink_body on surface_alt contrast {c_ink_alt:.2f} < 6.5")
    if c_acc_surf < 4.5:
        errors.append(f"accent_text on surface contrast {c_acc_surf:.2f} < 4.5")
    if c_acc_alt < 4.5:
        errors.append(f"accent_text on surface_alt contrast {c_acc_alt:.2f} < 4.5")
    if c_fill_surf < 3.0:
        errors.append(f"accent_fill on surface contrast {c_fill_surf:.2f} < 3.0")
    if c_muted_surf < 4.5:
        errors.append(f"ink_muted on surface contrast {c_muted_surf:.2f} < 4.5")
    if c_dark_panel < 7.0:
        errors.append(f"ink_dark on dark_panel contrast {c_dark_panel:.2f} < 7.0")
    if c_pos < 4.5:
        errors.append(f"pos_green on surface contrast {c_pos:.2f} < 4.5")
    if c_neg < 4.5:
        errors.append(f"neg_red on surface contrast {c_neg:.2f} < 4.5")

    # 2. CVD-safe chart_categorical[6] checks (Rule R5)
    cat = colors.get("chart_categorical", [])
    if len(cat) != 6:
        errors.append(f"chart_categorical length {len(cat)} != 6")
    cvd = min_cvd_delta_e(cat)
    for mode in ("protan", "deutan", "tritan"):
        if cvd[mode] < 0.06:
            errors.append(f"chart_categorical {mode} min ΔE_OK {cvd[mode]:.4f} < 0.06")
    for idx, chx in enumerate(cat):
        ratio = wcag_contrast(chx, colors["surface"])
        if ratio < 3.0:
            errors.append(f"chart_categorical[{idx}] {chx} on surface contrast {ratio:.2f} < 3.0")

    # 3. Font manifest + static TTF existence + glyph coverage checks (Rule R7)
    avail = set(list_available_families())
    for role in ("display", "body", "mono", "math", "symbols"):
        fam = str(fonts.get(role) or "")
        if fam not in avail:
            errors.append(f"font role {role}={fam!r} not in fonts/manifest.json")
            continue
        w = int(fonts.get(f"{role}_weight", 400))
        try:
            fp = resolve_font_file(fam, weight=w, style="normal")
            if not fp.is_file():
                errors.append(f"font file missing on disk: {fp}")
        except FileNotFoundError as exc:
            errors.append(str(exc))
        missing = validate_glyph_coverage(
            ENGLISH_MATH_MUSIC_TEST_STRING,
            fam,
            weight=w,
            include_fallbacks=True,
        )
        if missing:
            errors.append(f"font {fam} missing glyphs: {''.join(missing)}")

    return {
        "archetype_id": aid,
        "ok": len(errors) == 0,
        "errors": errors,
        "metrics": {
            "ink_body_surface": round(c_ink_surf, 2),
            "ink_body_alt": round(c_ink_alt, 2),
            "accent_text_surface": round(c_acc_surf, 2),
            "accent_text_alt": round(c_acc_alt, 2),
            "accent_fill_surface": round(c_fill_surf, 2),
            "ink_muted_surface": round(c_muted_surf, 2),
            "ink_dark_panel": round(c_dark_panel, 2),
            "pos_green_surface": round(c_pos, 2),
            "neg_red_surface": round(c_neg, 2),
            "cvd_min_delta_e": cvd,
        },
    }


def validate_style_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Run hard WCAG, Machado CVD, OFL font manifest, and glyph checks on any StyleSpec v2."""
    colors = spec.get("colors") or {}
    fonts = spec.get("fonts") or {}
    brand_mode = str(colors.get("brand_mode") or "ARCHETYPE_DEFAULT").upper()
    errors: list[str] = []

    c_ink_surf = wcag_contrast(colors["ink_body"], colors["surface"])
    c_ink_alt = wcag_contrast(colors["ink_body"], colors["surface_alt"])
    c_acc_surf = wcag_contrast(colors["accent_text"], colors["surface"])
    c_acc_alt = wcag_contrast(colors["accent_text"], colors["surface_alt"])
    c_fill_surf = wcag_contrast(colors["accent_fill"], colors["surface"])
    c_muted_surf = wcag_contrast(colors["ink_muted"], colors["surface"])
    c_dark_panel = wcag_contrast(colors["ink_dark"], colors["dark_panel"])
    c_pos = wcag_contrast(colors["pos_green"], colors["surface"])
    c_neg = wcag_contrast(colors["neg_red"], colors["surface"])

    if c_ink_surf < 7.0:
        errors.append(f"ink_body on surface contrast {c_ink_surf:.2f} < 7.0")
    if c_ink_alt < 6.5:
        errors.append(f"ink_body on surface_alt contrast {c_ink_alt:.2f} < 6.5")
    if c_acc_surf < 4.5:
        errors.append(f"accent_text on surface contrast {c_acc_surf:.2f} < 4.5")
    if c_acc_alt < 4.5:
        errors.append(f"accent_text on surface_alt contrast {c_acc_alt:.2f} < 4.5")
    if brand_mode != "BRAND_BAND" and c_fill_surf < 3.0:
        errors.append(f"accent_fill on surface contrast {c_fill_surf:.2f} < 3.0")
    if c_muted_surf < 4.5:
        errors.append(f"ink_muted on surface contrast {c_muted_surf:.2f} < 4.5")
    if c_dark_panel < 7.0:
        errors.append(f"ink_dark on dark_panel contrast {c_dark_panel:.2f} < 7.0")
    if c_pos < 4.5:
        errors.append(f"pos_green on surface contrast {c_pos:.2f} < 4.5")
    if c_neg < 4.5:
        errors.append(f"neg_red on surface contrast {c_neg:.2f} < 4.5")

    cat = colors.get("chart_categorical") or []
    if len(cat) != 6:
        errors.append(f"chart_categorical length {len(cat)} != 6")
    cvd = min_cvd_delta_e(cat)
    for mode in ("protan", "deutan", "tritan"):
        if cvd[mode] < 0.06:
            errors.append(f"chart_categorical {mode} min ΔE_OK {cvd[mode]:.4f} < 0.06")
    cat_contrasts: list[float] = []
    for idx, chx in enumerate(cat):
        ratio = wcag_contrast(chx, colors["surface"])
        cat_contrasts.append(round(ratio, 2))
        if ratio < 3.0:
            errors.append(f"chart_categorical[{idx}] {chx} on surface contrast {ratio:.2f} < 3.0")

    avail = set(list_available_families())
    for role in ("display", "body", "mono", "math", "symbols"):
        fam = str(fonts.get(role) or "")
        if fam not in avail:
            errors.append(f"font role {role}={fam!r} not in fonts/manifest.json")
            continue
        w = int(fonts.get(f"{role}_weight", 400))
        try:
            fp = resolve_font_file(fam, weight=w, style="normal")
            if not fp.is_file():
                errors.append(f"font file missing on disk: {fp}")
        except FileNotFoundError as exc:
            errors.append(str(exc))
        missing = validate_glyph_coverage(
            ENGLISH_MATH_MUSIC_TEST_STRING,
            fam,
            weight=w,
            include_fallbacks=True,
        )
        if missing:
            errors.append(f"font {fam} missing glyphs: {''.join(missing)}")

    return {
        "archetype_id": str(spec.get("archetype_id") or ""),
        "brand_mode": brand_mode,
        "ok": len(errors) == 0,
        "errors": errors,
        "metrics": {
            "ink_body_surface": round(c_ink_surf, 2),
            "ink_body_alt": round(c_ink_alt, 2),
            "accent_text_surface": round(c_acc_surf, 2),
            "accent_text_alt": round(c_acc_alt, 2),
            "accent_fill_surface": round(c_fill_surf, 2),
            "ink_muted_surface": round(c_muted_surf, 2),
            "ink_dark_panel": round(c_dark_panel, 2),
            "pos_green_surface": round(c_pos, 2),
            "neg_red_surface": round(c_neg, 2),
            "chart_categorical_surface": cat_contrasts,
            "cvd_min_delta_e": cvd,
        },
    }


def validate_all_archetypes() -> dict[str, Any]:
    """Validate all 12 P0 archetypes and return an aggregated report."""
    results = {aid: validate_archetype(aid) for aid in ARCHETYPES}
    failed = [aid for aid, r in results.items() if not r["ok"]]
    return {
        "ok": len(failed) == 0,
        "count": len(results),
        "failed": failed,
        "results": results,
    }


# ==============================================================================
# 6. Legacy Compatibility Bridge (for style_engine.py & deck_generator.py)
# ==============================================================================

def archetype_to_legacy_theme(aid: str) -> dict[str, Any]:
    """Convert an archetype config to the legacy `CURATED_THEMES[aid]` shape."""
    cfg = get_archetype(aid)
    c = cfg["colors"]
    is_dark = cfg["polarity"] == "dark"
    palette = {
        "bg_primary": c["bg_canvas"] if is_dark else c["dark_panel"],
        "bg_secondary": c["surface_alt"] if is_dark else c["dark_panel"],
        "bg_tertiary": c["dark_panel"],
        "surface_card": c["surface"],
        "surface_alt": c["surface_alt"],
        "accent_primary": c["accent_text"],
        "accent_warm": c["chart_categorical"][1],
        "accent_cool": c["chart_categorical"][0],
        "accent_earth": c["chart_categorical"][4],
        "ink_light": c["ink_dark"],
        "ink_dark": c["ink_body"] if not is_dark else c["dark_panel"],
        "ink_primary": c["ink_body"],
        "ink_muted": c["ink_muted"],
    }
    return {
        "archetype_id": cfg["archetype_id"],
        "domain": cfg["archetype_id"],
        "polarity": cfg["polarity"],
        "fonts": {
            "display": cfg["fonts"]["display"],
            "body": cfg["fonts"]["body"],
            "mono": cfg["fonts"]["mono"],
        },
        "palette": palette,
        "colors": dict(c),
        "grain_std": float(cfg["textures"]["grain_std"]),
        "shadow": dict(cfg["textures"]["shadow"]),
    }


def build_legacy_curated_themes() -> dict[str, dict[str, Any]]:
    """Build legacy `CURATED_THEMES` dict delegating 100% to the 12 P0 archetypes."""
    themes = {aid: archetype_to_legacy_theme(aid) for aid in ARCHETYPES}
    # Preserve legacy alias so older callers asking for "studio-masterclass" stay intact
    themes["studio-masterclass"] = archetype_to_legacy_theme("studio-editorial")
    themes["obsidian-violet"] = archetype_to_legacy_theme("obsidian-craft")
    return themes
