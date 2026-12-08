"""Unified Style Preview & Approved Style Kit Engine (Master Plan v6.3 — WP1).

100% Free Creative HTML + CSS + Inline SVG — ZERO Python shape templates!

Pipeline:
  1. `generate_unified_style_preview(session_dir, tweak="", force=False, include_framed_photos=False)`:
     - Calls `separate_session_frames()` (Bucket A style sheet + Bucket B diagram refs)
       and `classify_style_tier()` (3-Tier Style Router).
     - Loads verified `session/ledger.json` for real sample numbers & timestamps (`data-t`).
     - Calls `claude-opus-5-5` with `effort="low"` (`timeout_s=90.0`, built-in automatic
       fallback to `claude-sonnet-5-5` `effort="low"` in `query_claude_sdk_json`).
     - Passes `image_files=[style_ref_sheet.jpg]` (+ top Bucket-B diagram frame if present)
       directly to Claude Vision so Claude creates 4 coherent live visual anchors:
         1. `preview_cover_slide_html` (1920x1080 `<section class="slide">`)
         2. `preview_content_slide_html` (1920x1080 `<section class="slide">` with 1 redrawn inline-SVG diagram)
         3. `preview_infographic_block_html` (840px-wide header + first narrative beat)
         4. `preview_chart_html` (custom HTML+SVG chart backed by real ledger numbers + `data-t`)
     - Renders all 4 preview pieces to real Chromium PNGs in
       `runs/<slug>/style_preview/{cover,content,infographic,chart}.png` using
       `studio.browser_pool.get_browser_pool()` + local SIL-OFL `@font-face` CSS.
     - Persists `session/style_preview.json`.
  2. `approve_style_kit(session_dir, include_framed_photos=None)`:
     - Freezes `session/approved_style_kit.json` with deterministic `kit_hash` (sha256),
       `style_tokens_css`, all 4 anchor HTML snippets, validated `font_families`,
       `palette_hexes`, `tier`, `style_ref_sheet_rel`, `diagram_refs`, and `include_framed_photos`.
  3. `load_approved_style_kit(session_dir)`:
     - Loads and returns frozen `session/approved_style_kit.json` if approved, else `None`.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from studio.browser_pool import build_active_fonts_css, get_browser_pool
from studio.claude_sdk_engine import query_claude_sdk_json
from studio.font_truth import list_available_families, load_font_manifest
from studio.frame_roles import classify_style_tier, separate_session_frames
from studio.style_archetypes import ARCHETYPES, get_archetype

# Bundled local math & symbol fallback fonts (present in fonts/manifest.json)
MATH_SYMBOL_FALLBACK_FAMILIES: tuple[str, ...] = (
    "STIX Two Math",
    "Noto Sans Symbols 2",
)

_GENERIC_CSS_FONT_FAMILIES = frozenset(
    {
        "serif",
        "sans-serif",
        "monospace",
        "system-ui",
        "ui-serif",
        "ui-sans-serif",
        "ui-monospace",
        "ui-rounded",
        "cursive",
        "fantasy",
        "math",
        "emoji",
        "fangsong",
        "-apple-system",
        "blinkmacsystemfont",
    }
)

# ==============================================================================
# Strict Lean JSON Schema (0 forbidden bounds, 0 huge enums)
# ==============================================================================

STYLE_PREVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "style_name",
        "aesthetic_notes",
        "tier",
        "font_families",
        "palette_hexes",
        "style_tokens_css",
        "preview_cover_slide_html",
        "preview_content_slide_html",
        "preview_infographic_block_html",
        "preview_chart_html",
    ],
    "properties": {
        "style_name": {"type": "string"},
        "aesthetic_notes": {"type": "string"},
        "tier": {
            "type": "string",
            "enum": ["TIER_1_RICH_VIDEO", "TIER_2_PARTIAL_CUE", "TIER_3_MINIMAL_CAMERA"],
        },
        "font_families": {
            "type": "array",
            "items": {"type": "string"},
        },
        "palette_hexes": {
            "type": "array",
            "items": {"type": "string"},
        },
        "style_tokens_css": {"type": "string"},
        "preview_cover_slide_html": {"type": "string"},
        "preview_content_slide_html": {"type": "string"},
        "preview_infographic_block_html": {"type": "string"},
        "preview_chart_html": {"type": "string"},
    },
}

# Map common non-bundled font suggestions onto our exact bundled local SIL-OFL TTF families
_FONT_ALIAS_MAP: dict[str, str] = {
    "oswald": "Barlow Condensed",
    "bebas neue": "Barlow Condensed",
    "anton": "Barlow Condensed",
    "fredoka": "Bricolage Grotesque",
    "nunito": "Bricolage Grotesque",
    "baloo": "Bricolage Grotesque",
    "playfair display": "Fraunces",
    "merriweather": "Source Serif 4",
    "lora": "Source Serif 4",
    "georgia": "Source Serif 4",
    "times new roman": "Newsreader",
    "eb garamond": "Newsreader",
    "libre baskerville": "Newsreader",
    "dm serif display": "Instrument Serif",
    "bodoni": "Instrument Serif",
    "roboto": "Inter",
    "helvetica": "Inter",
    "helvetica neue": "Inter",
    "arial": "Inter",
    "dm sans": "Plus Jakarta Sans",
    "outfit": "Plus Jakarta Sans",
    "manrope": "Plus Jakarta Sans",
    "work sans": "IBM Plex Sans",
    "source sans": "IBM Plex Sans",
    "source sans 3": "IBM Plex Sans",
    "syne": "Space Grotesk",
    "fira code": "JetBrains Mono",
    "ibm plex mono": "JetBrains Mono",
    "source code pro": "JetBrains Mono",
    "courier new": "JetBrains Mono",
    "monospace": "JetBrains Mono",
}

_HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})$")
_SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
_IFRAME_TAG_RE = re.compile(r"<iframe\b[^>]*>.*?</iframe>", re.IGNORECASE | re.DOTALL)
_EXT_LINK_RE = re.compile(r"<link\b[^>]*href\s*=\s*['\"]https?://[^>]*>", re.IGNORECASE)
_EXT_IMPORT_RE = re.compile(r"@import\s+(?:url\s*\()?\s*['\"]?https?://[^;]+;?", re.IGNORECASE)
_EXT_URL_RE = re.compile(r"url\(\s*['\"]?https?://[^)]+\)", re.IGNORECASE)
_INLINE_HANDLER_RE = re.compile(r"\s+on[a-z]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE)
_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


# ==============================================================================
# Internal Helpers
# ==============================================================================

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _bundled_font_catalog_text() -> str:
    """Summarize exact bundled local SIL-OFL font families & weights from `fonts/manifest.json`."""
    manifest = load_font_manifest()
    by_fam: dict[str, list[str]] = {}
    for entry in manifest.get("entries") or []:
        fam = str(entry.get("family") or "").strip()
        if not fam:
            continue
        wt = str(entry.get("weight", 400))
        st = str(entry.get("style", "normal"))
        tok = f"{wt}i" if st == "italic" else wt
        by_fam.setdefault(fam, [])
        if tok not in by_fam[fam]:
            by_fam[fam].append(tok)

    mood_notes = {
        "Fraunces": "expressive soft editorial serif (great for documentary/craft display)",
        "Source Serif 4": "authoritative book & scientific editorial serif",
        "Newsreader": "broadsheet / financial newsprint serif",
        "Instrument Serif": "high-contrast magazine & studio display serif",
        "Plus Jakarta Sans": "warm geometric modern sans",
        "Space Grotesk": "technical geometric display sans",
        "IBM Plex Sans": "crisp technical & analytical sans",
        "Inter": "clean neutral UI & Swiss modernist sans",
        "Barlow Condensed": "bold condensed broadcast / scoreboard display sans",
        "Bricolage Grotesque": "playful characterful display grotesk",
        "JetBrains Mono": "tabular numbers, timestamps, telemetry & code",
        "STIX Two Math": "mathematical equations & Greek symbols",
        "Noto Sans Symbols 2": "technical glyphs & arrows",
        "Noto Music": "musical notation symbols",
    }
    lines: list[str] = []
    for fam, wts in by_fam.items():
        note = mood_notes.get(fam, "bundled SIL-OFL font")
        lines.append(f"  - `{fam}` (weights: {', '.join(wts)}) — {note}")
    return "\n".join(lines)


def _validate_font_families(raw_families: Any, fallback_archetype_id: str | None = None) -> list[str]:
    """Validate & map font families strictly against `fonts/manifest.json`."""
    available = list_available_families()
    avail_low = {f.lower(): f for f in available}

    validated: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        clean = str(name or "").strip().strip("'\"")
        if not clean:
            return
        low = clean.lower()
        canonical = avail_low.get(low)
        if canonical is None and low in _FONT_ALIAS_MAP:
            mapped = _FONT_ALIAS_MAP[low]
            canonical = avail_low.get(mapped.lower())
        if canonical is None:
            # Substring fallback match against manifest families
            for al, af in avail_low.items():
                if al in low or low in al:
                    canonical = af
                    break
        if canonical and canonical.lower() not in seen:
            validated.append(canonical)
            seen.add(canonical.lower())

    if isinstance(raw_families, list):
        for item in raw_families:
            _add(str(item))
    elif isinstance(raw_families, str):
        for tok in raw_families.split(","):
            _add(tok)

    # Ensure sensible fallback from matched archetype if fewer than 2 non-utility families survived
    utility_set = {"stix two math", "noto sans symbols 2", "noto music"}
    text_fams = [f for f in validated if f.lower() not in utility_set]
    if len(text_fams) < 2:
        aid = fallback_archetype_id if fallback_archetype_id in ARCHETYPES else "paper-diorama"
        cfg = get_archetype(aid)
        for role in ("display", "body", "mono"):
            _add(str(cfg["fonts"].get(role) or ""))

    if "JetBrains Mono" in available and "jetbrains mono" not in seen and len(validated) < 4:
        _add("JetBrains Mono")

    # Preserve up to 6 primary families, then always ensure math & symbol fallbacks are active
    primary = validated[:6]
    seen_primary = {f.lower() for f in primary}
    for req_fam in MATH_SYMBOL_FALLBACK_FAMILIES:
        canonical = avail_low.get(req_fam.lower()) or req_fam
        if canonical.lower() not in seen_primary:
            primary.append(canonical)
            seen_primary.add(canonical.lower())
    return primary


def _normalize_hex(val: str) -> str | None:
    s = str(val or "").strip()
    if not s:
        return None
    if not s.startswith("#"):
        s = "#" + s
    if not _HEX_RE.match(s):
        return None
    if len(s) == 4:
        s = "#" + "".join(c * 2 for c in s[1:])
    return s.lower()


def _validate_palette_hexes(raw_hexes: Any, fallback_archetype_id: str | None = None) -> list[str]:
    """Validate 4-6 hex strings, padding cleanly if Claude returned fewer than 4."""
    out: list[str] = []
    seen: set[str] = set()
    if isinstance(raw_hexes, list):
        for item in raw_hexes:
            h = _normalize_hex(str(item))
            if h and h not in seen:
                out.append(h)
                seen.add(h)
    if len(out) < 4:
        aid = fallback_archetype_id if fallback_archetype_id in ARCHETYPES else "paper-diorama"
        c = get_archetype(aid)["colors"]
        for k in ("bg_canvas", "dark_panel", "surface", "accent_fill", "ink_body", "accent_text"):
            h = _normalize_hex(str(c.get(k) or ""))
            if h and h not in seen:
                out.append(h)
                seen.add(h)
            if len(out) >= 5:
                break
    return out[:6]


def _sanitize_css(raw_css: str) -> str:
    css = str(raw_css or "").strip()
    css = _EXT_IMPORT_RE.sub("", css)
    css = _EXT_URL_RE.sub("none", css)
    # Strip wrapping <style> tags if Claude accidentally included them
    css = re.sub(r"^\s*<style\b[^>]*>", "", css, flags=re.IGNORECASE)
    css = re.sub(r"</style>\s*$", "", css, flags=re.IGNORECASE)
    return css.strip()


def _sanitize_html_fragment(raw_html: str, *, strip_imgs: bool = True) -> str:
    frag = str(raw_html or "").strip()
    frag = _SCRIPT_TAG_RE.sub("", frag)
    frag = _IFRAME_TAG_RE.sub("", frag)
    frag = _EXT_LINK_RE.sub("", frag)
    frag = _EXT_IMPORT_RE.sub("", frag)
    frag = _EXT_URL_RE.sub("none", frag)
    frag = _INLINE_HANDLER_RE.sub("", frag)
    if strip_imgs:
        frag = _IMG_TAG_RE.sub("", frag)
    return frag.strip()


def _ensure_slide_wrapper(frag: str, slide_num: int) -> str:
    """Guarantee a 1920x1080 `<section class="slide">` wrapper around slide preview HTML."""
    clean = frag.strip()
    if re.search(r"<section\b[^>]*class\s*=\s*['\"][^'\"]*\bslide\b", clean, re.IGNORECASE):
        return clean
    return (
        f'<section class="slide" data-slide-num="{slide_num}" '
        f'style="width:1920px;height:1080px;position:relative;overflow:hidden;">\n'
        f"{clean}\n</section>"
    )


# ==============================================================================
# WP2 (Master Plan v6.5): Deterministic Visual DNA, Polarity Lock & Math Fonts
# ==============================================================================

def _hex_to_rgb(hex_str: str | None) -> tuple[int, int, int] | None:
    norm = _normalize_hex(str(hex_str or ""))
    if not norm or len(norm) != 7:
        return None
    try:
        return int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16)
    except ValueError:
        return None


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _rgb_relative_luminance(r: float, g: float, b: float) -> float:
    """Perceptual relative luminance in `0.0..1.0`: `(0.2126*R + 0.7152*G + 0.0722*B) / 255`."""
    return (0.2126 * float(r) + 0.7152 * float(g) + 0.0722 * float(b)) / 255.0


def _hex_luminance(hex_str: str | None) -> float | None:
    rgb = _hex_to_rgb(hex_str)
    if rgb is None:
        return None
    return _rgb_relative_luminance(*rgb)


def _srgb_wcag_luminance(rgb: tuple[int, int, int]) -> float:
    """Linearized WCAG 2.1 relative luminance for contrast ratio verification."""
    def _lin(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _wcag_contrast_ratio(hex1: str, hex2: str) -> float:
    rgb1 = _hex_to_rgb(hex1)
    rgb2 = _hex_to_rgb(hex2)
    if rgb1 is None or rgb2 is None:
        return 1.0
    l1 = _srgb_wcag_luminance(rgb1)
    l2 = _srgb_wcag_luminance(rgb2)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _rgb_dist(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2 + (c1[2] - c2[2]) ** 2) ** 0.5


def analyze_style_ref_visual_dna(sheet_path: Path | str | None) -> dict[str, Any]:
    """Deterministic Pillow image analyzer for `style_ref_sheet.jpg` (Master Plan v6.5 WP2).

    Crops out any thin top banner and samples the inner 80% of each 2x2 quadrant so
    black tile headers / label strips never bias luminance.

    Returns:
      - `ok`: bool
      - `median_luminance`: float (`0.0..1.0`)
      - `mean_luminance`: float (`0.0..1.0`)
      - `dark_frac`: fraction of sampled pixels with `L < 0.22`
      - `light_frac`: fraction of sampled pixels with `L > 0.72`
      - `dominant_swatches`: 5 quantized `#rrggbb` colors ordered by coverage + 1-2
        distinct saturated accent swatches (`sat > 0.28`) when present
      - `accent_swatches`: 1-2 saturated accent `#rrggbb` swatches (`sat > 0.28`)
      - `required_polarity`: `"dark"` | `"light"` | `"auto"`
    """
    default_out: dict[str, Any] = {
        "ok": False,
        "source_path": str(sheet_path) if sheet_path else None,
        "median_luminance": 0.5,
        "mean_luminance": 0.5,
        "dark_frac": 0.0,
        "light_frac": 0.0,
        "dominant_swatches": [],
        "accent_swatches": [],
        "required_polarity": "auto",
    }
    if not sheet_path:
        return default_out
    fp = Path(sheet_path)
    if not fp.is_file() or fp.stat().st_size == 0:
        return default_out

    try:
        with Image.open(fp) as im:
            rgb_im = im.convert("RGB")
            w, h = rgb_im.size
            if w < 16 or h < 16:
                return default_out

            arr = np.asarray(rgb_im, dtype=np.float32)

            # Skip thin uniform dark top title banner (e.g., 34px "BUCKET A · ..." strip)
            top_strip_h = max(1, int(round(h * 0.055)))
            top_strip = arr[:top_strip_h]
            top_lum = (
                0.2126 * top_strip[..., 0]
                + 0.7152 * top_strip[..., 1]
                + 0.0722 * top_strip[..., 2]
            ) / 255.0
            y_off = top_strip_h if (float(top_lum.mean()) < 0.14 and float(top_lum.std()) < 0.12) else 0

            body = arr[y_off:, :]
            bh, bw = body.shape[:2]

            # Sample inner 80% of each 2x2 quadrant (skipping top 14% for tile label bar,
            # bottom 6% for player bar/borders, left/right 10% for margins/gutters)
            px_chunks: list[np.ndarray] = []
            pil_crops: list[Image.Image] = []
            for r_idx in (0, 1):
                for c_idx in (0, 1):
                    qy0 = int(r_idx * bh / 2)
                    qy1 = int((r_idx + 1) * bh / 2)
                    qx0 = int(c_idx * bw / 2)
                    qx1 = int((c_idx + 1) * bw / 2)
                    qh = qy1 - qy0
                    qw = qx1 - qx0
                    cy0 = qy0 + int(round(0.14 * qh))
                    cy1 = qy1 - int(round(0.06 * qh))
                    cx0 = qx0 + int(round(0.10 * qw))
                    cx1 = qx1 - int(round(0.10 * qw))
                    if cy1 > cy0 + 4 and cx1 > cx0 + 4:
                        px_chunks.append(body[cy0:cy1, cx0:cx1].reshape(-1, 3))
                        pil_crops.append(rgb_im.crop((cx0, y_off + cy0, cx1, y_off + cy1)))

            if not px_chunks:
                px = body.reshape(-1, 3)
                pil_crops = [rgb_im.crop((0, y_off, w, h))]
            else:
                px = np.concatenate(px_chunks, axis=0)

            lum = (0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]) / 255.0
            median_lum = float(np.median(lum))
            mean_lum = float(np.mean(lum))
            dark_frac = float((lum < 0.22).mean())
            light_frac = float((lum > 0.72).mean())

            # Polarity Lock rules
            if median_lum < 0.28 and dark_frac >= 0.52:
                required_polarity = "dark"
            elif median_lum > 0.62 and light_frac >= 0.45:
                required_polarity = "light"
            else:
                required_polarity = "auto"

            # Quantize stitched quadrant interiors for coverage-ordered dominant swatches
            cw, ch = 128, 72
            stitched = Image.new("RGB", (cw * len(pil_crops), ch))
            for idx, crop_im in enumerate(pil_crops):
                stitched.paste(crop_im.resize((cw, ch), Image.Resampling.BILINEAR), (idx * cw, 0))

            quant = stitched.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
            palette_flat = quant.getpalette() or []
            color_counts = sorted(quant.getcolors(maxcolors=32) or [], reverse=True)

            dom_hexes: list[str] = []
            dom_rgbs: list[tuple[int, int, int]] = []
            sat_candidates: list[tuple[float, tuple[int, int, int], str]] = []

            for cnt, idx in color_counts:
                base = idx * 3
                if base + 2 >= len(palette_flat):
                    continue
                rgb_t = (int(palette_flat[base]), int(palette_flat[base + 1]), int(palette_flat[base + 2]))
                hx = f"#{rgb_t[0]:02x}{rgb_t[1]:02x}{rgb_t[2]:02x}"
                if len(dom_hexes) < 5 and all(_rgb_dist(rgb_t, prev) >= 26.0 for prev in dom_rgbs):
                    dom_hexes.append(hx)
                    dom_rgbs.append(rgb_t)
                _, sat, val = colorsys.rgb_to_hsv(rgb_t[0] / 255.0, rgb_t[1] / 255.0, rgb_t[2] / 255.0)
                if sat > 0.28 and val >= 0.25:
                    sat_candidates.append((float(cnt) * (sat ** 1.5) * (0.4 + 0.6 * val), rgb_t, hx))

            # Backfill from raw saturated pixels so small vibrant accents (e.g. gold guitar bridge,
            # bright sun/teal accents) are captured even when dominant background occupies >75% area
            mx_p = px.max(axis=1) / 255.0
            mn_p = px.min(axis=1) / 255.0
            sat_p = np.where(mx_p > 1e-6, (mx_p - mn_p) / np.maximum(mx_p, 1e-6), 0.0)
            sat_mask = (sat_p > 0.32) & (mx_p >= 0.30)
            if int(sat_mask.sum()) >= 40:
                sat_px = px[sat_mask]
                # Deterministic uniform stride downsample to <= 6000 pixels
                step = max(1, len(sat_px) // 6000)
                sat_sample = sat_px[::step][:6000].astype(np.uint8)
                sat_im = Image.fromarray(sat_sample.reshape(-1, 1, 3), mode="RGB")
                sq = sat_im.quantize(colors=6, method=Image.Quantize.MEDIANCUT)
                spal = sq.getpalette() or []
                for cnt, idx in sorted(sq.getcolors(maxcolors=16) or [], reverse=True):
                    base = idx * 3
                    if base + 2 >= len(spal):
                        continue
                    rgb_t = (int(spal[base]), int(spal[base + 1]), int(spal[base + 2]))
                    _, sat, val = colorsys.rgb_to_hsv(rgb_t[0] / 255.0, rgb_t[1] / 255.0, rgb_t[2] / 255.0)
                    if sat > 0.28 and val >= 0.28:
                        hx = f"#{rgb_t[0]:02x}{rgb_t[1]:02x}{rgb_t[2]:02x}"
                        # Slight boost for clean high-saturation accents
                        sat_candidates.append((float(cnt) * (sat ** 1.8) * (0.4 + 0.6 * val) * 1.15, rgb_t, hx))

            sat_candidates.sort(key=lambda item: item[0], reverse=True)
            accent_hexes: list[str] = []
            accent_rgbs: list[tuple[int, int, int]] = []
            for _score, rgb_t, hx in sat_candidates:
                if len(accent_hexes) >= 2:
                    break
                if all(_rgb_dist(rgb_t, prev) >= 34.0 for prev in accent_rgbs):
                    accent_hexes.append(hx)
                    accent_rgbs.append(rgb_t)

            # Compose final `dominant_swatches`: 5 coverage-ordered swatches + up to 2 distinct saturated accents
            dominant_swatches = list(dom_hexes)
            for acc_hx, acc_rgb in zip(accent_hexes, accent_rgbs):
                if all(_rgb_dist(acc_rgb, prev) >= 26.0 for prev in dom_rgbs):
                    dominant_swatches.append(acc_hx)
                    dom_rgbs.append(acc_rgb)

            return {
                "ok": True,
                "source_path": str(fp),
                "median_luminance": round(median_lum, 4),
                "mean_luminance": round(mean_lum, 4),
                "dark_frac": round(dark_frac, 4),
                "light_frac": round(light_frac, 4),
                "dominant_swatches": dominant_swatches,
                "accent_swatches": accent_hexes,
                "required_polarity": required_polarity,
            }
    except Exception:
        return default_out


def _extract_bg_canvas_hex(style_tokens_css: str, palette_hexes: list[str] | None = None) -> str | None:
    """Parse primary canvas background hex (`--bg-canvas` / `--vb-bg`) from `style_tokens_css`."""
    css = str(style_tokens_css or "")
    for var_name in ("--bg-canvas", "--vb-bg-canvas", "--vb-bg", "--bg"):
        m = re.search(
            rf"{re.escape(var_name)}\s*:\s*([^;}}]+)",
            css,
            flags=re.IGNORECASE,
        )
        if m:
            hx_m = re.search(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", m.group(1))
            if hx_m:
                norm = _normalize_hex(hx_m.group(0))
                if norm:
                    return norm
    # Fallback: check `.slide { ... background(-color)?: ... #hex ... }`
    slide_m = re.search(r"\.slide\s*\{([^}]*)\}", css, flags=re.IGNORECASE | re.DOTALL)
    if slide_m:
        bg_m = re.search(r"background(?:-color)?\s*:\s*([^;}}]+)", slide_m.group(1), flags=re.IGNORECASE)
        if bg_m:
            hx_m = re.search(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", bg_m.group(1))
            if hx_m:
                norm = _normalize_hex(hx_m.group(0))
                if norm:
                    return norm
    if palette_hexes:
        for h in palette_hexes:
            norm = _normalize_hex(h)
            if norm:
                return norm
    return None


def _lift_accent_for_dark_bg(hex_color: str, bg_hex: str, min_contrast: float = 4.6) -> str:
    """Keep hue/character of a video accent swatch while guaranteeing readable contrast on dark canvas."""
    rgb = _hex_to_rgb(hex_color)
    if rgb is None:
        return "#e0b354"
    if _wcag_contrast_ratio(hex_color, bg_hex) >= min_contrast:
        return _normalize_hex(hex_color) or "#e0b354"
    h, s, v = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    best = hex_color
    for step in range(1, 16):
        v_try = min(0.96, max(v, 0.45) + step * 0.04)
        s_try = max(0.32, min(0.88, s * (1.0 - 0.02 * step)))
        r, g, b = colorsys.hsv_to_rgb(h, s_try, v_try)
        cand = _rgb_to_hex(r * 255.0, g * 255.0, b * 255.0)
        best = cand
        if _wcag_contrast_ratio(cand, bg_hex) >= min_contrast:
            return cand
    return best


def _derive_dark_reanchor_palette(
    visual_dna: dict[str, Any],
    existing_palette: list[str] | None = None,
) -> dict[str, str]:
    """Derive a WCAG-verified dark surface + light ink palette from video swatches."""
    swatches = list(visual_dna.get("dominant_swatches") or [])
    accents = list(visual_dna.get("accent_swatches") or [])

    # 1. Pick deep dark canvas from video swatches (`0.03 <= L <= 0.11`), else stage obsidian `#0e1015`
    bg_canvas = "#0e1015"
    dark_cands: list[tuple[float, str]] = []
    for hx in swatches:
        lum = _hex_luminance(hx)
        if lum is not None and lum <= 0.12:
            dark_cands.append((lum, _normalize_hex(hx) or "#0e1015"))
    if dark_cands:
        # Prefer subtle deep stage charcoal over dead-flat #000000 while staying <= 0.10
        mid_dark = [c for c in dark_cands if 0.03 <= c[0] <= 0.10]
        if mid_dark:
            bg_canvas = mid_dark[0][1]
        else:
            rgb0 = _hex_to_rgb(dark_cands[0][1]) or (14, 16, 21)
            bg_canvas = _rgb_to_hex(max(12, rgb0[0] + 10), max(13, rgb0[1] + 11), max(16, rgb0[2] + 13))

    # 2. Lift subtle elevated dark surfaces from canvas
    c_rgb = _hex_to_rgb(bg_canvas) or (14, 16, 21)
    surface = _rgb_to_hex(c_rgb[0] + 12, c_rgb[1] + 14, c_rgb[2] + 18)
    surface_alt = _rgb_to_hex(c_rgb[0] + 24, c_rgb[1] + 27, c_rgb[2] + 34)

    # 3. High-contrast light ink (`L >= 0.88`, WCAG contrast >= 12:1 on canvas)
    ink = "#f4f1ea"
    for hx in swatches:
        rgb = _hex_to_rgb(hx)
        lum = _hex_luminance(hx)
        if rgb and lum is not None and lum >= 0.88:
            _, sat, _ = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
            if sat <= 0.14 and _wcag_contrast_ratio(hx, bg_canvas) >= 12.0:
                ink = _normalize_hex(hx) or "#f4f1ea"
                break
    ink_muted = "#b8beca"
    if _wcag_contrast_ratio(ink_muted, surface) < 5.5:
        ink_muted = "#c8ceda"

    # 4. Preserve saturated video accents (lifted slightly if needed for dark-mode legibility)
    accent_primary = "#e0b354"
    accent_secondary = "#7aa7c7"
    raw_accent_pool = accents + [
        hx for hx in (existing_palette or [])
        if _hex_to_rgb(hx) is not None
        and colorsys.rgb_to_hsv(*[v / 255.0 for v in (_hex_to_rgb(hx) or (0, 0, 0))])[1] > 0.30
    ]
    cleaned_accents: list[str] = []
    for hx in raw_accent_pool:
        lifted = _lift_accent_for_dark_bg(hx, bg_canvas, min_contrast=4.6)
        rgb_l = _hex_to_rgb(lifted)
        if rgb_l and all(_rgb_dist(rgb_l, _hex_to_rgb(p) or (0, 0, 0)) >= 30.0 for p in cleaned_accents):
            cleaned_accents.append(lifted)
        if len(cleaned_accents) >= 2:
            break
    if cleaned_accents:
        accent_primary = cleaned_accents[0]
    if len(cleaned_accents) >= 2:
        accent_secondary = cleaned_accents[1]

    return {
        "bg_canvas": bg_canvas,
        "surface": surface,
        "surface_alt": surface_alt,
        "ink": ink,
        "ink_muted": ink_muted,
        "accent": accent_primary,
        "accent_secondary": accent_secondary,
        "contrast_ink_on_canvas": str(round(_wcag_contrast_ratio(ink, bg_canvas), 2)),
        "contrast_muted_on_surface": str(round(_wcag_contrast_ratio(ink_muted, surface), 2)),
    }


def enforce_polarity_guard(
    style_tokens_css: str,
    palette_hexes: list[str],
    visual_dna: dict[str, Any] | None,
) -> tuple[str, list[str], dict[str, Any]]:
    """Post-LLM polarity guard: re-anchors dark surface tokens if a dark video got a light canvas.

    If `required_polarity == "dark"` and parsed `--bg-canvas` / `--vb-bg` luminance > 0.35,
    automatically re-anchors dark surface tokens (`--bg-canvas`, `--surface`, `--surface-alt`,
    `--ink`, `--ink-muted` and `--vb-*` equivalents) to a WCAG-verified dark palette derived
    from the video's swatches while preserving the video's accent colors.
    """
    dna = visual_dna if isinstance(visual_dna, dict) else {}
    req_pol = str(dna.get("required_polarity") or "auto").strip().lower()
    bg_hex = _extract_bg_canvas_hex(style_tokens_css, palette_hexes)
    bg_lum = _hex_luminance(bg_hex)

    info: dict[str, Any] = {
        "applied": False,
        "required_polarity": req_pol,
        "detected_bg_canvas_hex": bg_hex,
        "detected_bg_canvas_luminance": round(bg_lum, 4) if bg_lum is not None else None,
    }

    if req_pol != "dark" or bg_lum is None or bg_lum <= 0.35:
        return style_tokens_css, list(palette_hexes), info

    dark_pal = _derive_dark_reanchor_palette(dna, palette_hexes)
    replacements = {
        "--bg-canvas": dark_pal["bg_canvas"],
        "--vb-bg": dark_pal["bg_canvas"],
        "--vb-bg-canvas": dark_pal["bg_canvas"],
        "--vb-bg2": dark_pal["surface"],
        "--vb-bg-end": dark_pal["surface"],
        "--surface": dark_pal["surface"],
        "--vb-surface": dark_pal["surface"],
        "--vb-paper": dark_pal["surface"],
        "--surface-alt": dark_pal["surface_alt"],
        "--vb-surface-alt": dark_pal["surface_alt"],
        "--ink": dark_pal["ink"],
        "--vb-ink": dark_pal["ink"],
        "--ink-body": dark_pal["ink"],
        "--ink-muted": dark_pal["ink_muted"],
        "--vb-muted": dark_pal["ink_muted"],
        "--vb-ink-muted": dark_pal["ink_muted"],
    }

    updated_css = str(style_tokens_css or "")
    for prop, val in replacements.items():
        updated_css = re.sub(
            rf"({re.escape(prop)}\s*:\s*)([^;}}]+)",
            rf"\g<1>{val}",
            updated_css,
            flags=re.IGNORECASE,
        )

    # Append canonical `:root` override block so both `--bg-canvas` and `--vb-bg` consumers lock cleanly
    override_block = (
        "\n/* Polarity Lock Re-Anchor (dark video visual DNA) */\n"
        ":root {\n"
        f"  --bg-canvas: {dark_pal['bg_canvas']};\n"
        f"  --vb-bg: {dark_pal['bg_canvas']};\n"
        f"  --surface: {dark_pal['surface']};\n"
        f"  --vb-surface: {dark_pal['surface']};\n"
        f"  --surface-alt: {dark_pal['surface_alt']};\n"
        f"  --vb-surface-alt: {dark_pal['surface_alt']};\n"
        f"  --ink: {dark_pal['ink']};\n"
        f"  --vb-ink: {dark_pal['ink']};\n"
        f"  --ink-muted: {dark_pal['ink_muted']};\n"
        f"  --vb-muted: {dark_pal['ink_muted']};\n"
        f"  --vb-accent: {dark_pal['accent']};\n"
        "}\n"
        f".slide, .vb-plate, .vb-chart {{ background: var(--bg-canvas); color: var(--ink); }}\n"
    )
    updated_css = (updated_css.rstrip() + "\n" + override_block).strip()

    # Rebuild palette_hexes with dark canvas/surfaces + preserved video accents
    new_palette: list[str] = []
    for hx in (
        dark_pal["bg_canvas"],
        dark_pal["surface"],
        dark_pal["surface_alt"],
        dark_pal["ink"],
        dark_pal["accent"],
        dark_pal["accent_secondary"],
    ):
        norm = _normalize_hex(hx)
        if norm and norm not in new_palette:
            new_palette.append(norm)

    info["applied"] = True
    info["reanchored_palette"] = dark_pal
    info["new_bg_canvas_hex"] = dark_pal["bg_canvas"]
    info["new_bg_canvas_luminance"] = round(_hex_luminance(dark_pal["bg_canvas"]) or 0.0, 4)
    return updated_css, new_palette[:6], info


def _append_math_fallbacks_to_font_stack(stack_value: str) -> str:
    """Insert `'STIX Two Math'` and `'Noto Sans Symbols 2'` cleanly into a CSS font stack."""
    raw = str(stack_value or "").strip()
    if not raw:
        return "'STIX Two Math', 'Noto Sans Symbols 2', sans-serif"

    # Split respecting quotes
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    existing_low = {p.strip("'\"").strip().lower() for p in parts}
    missing = [
        f"'{fam}'"
        for fam in MATH_SYMBOL_FALLBACK_FAMILIES
        if fam.lower() not in existing_low
    ]
    if not missing:
        return ", ".join(parts)

    # Insert before the first trailing generic CSS family keyword (serif/sans-serif/monospace/etc.)
    insert_at = len(parts)
    for idx, tok in enumerate(parts):
        if tok.strip("'\"").strip().lower() in _GENERIC_CSS_FONT_FAMILIES:
            insert_at = idx
            break

    out_parts = parts[:insert_at] + missing + parts[insert_at:]
    return ", ".join(out_parts)


def ensure_math_symbol_font_fallbacks(
    style_tokens_css: str,
    font_families: list[str] | tuple[str, ...] | None = None,
) -> tuple[str, list[str]]:
    """Ensure `'STIX Two Math'` & `'Noto Sans Symbols 2'` are in CSS font stacks & `active_families`.

    Updates `--font-display`, `--font-body`, `--font-mono` (and `--vb-font-display`,
    `--vb-font-body`, `--vb-font-mono`) declarations in `style_tokens_css` and guarantees
    both families appear in the returned `active_families` list.
    """
    # 1. Update active_families list (preserving order, deduplicated case-insensitively)
    families: list[str] = []
    seen: set[str] = set()
    for fam in (font_families or []):
        clean = str(fam or "").strip().strip("'\"")
        if clean and clean.lower() not in seen:
            families.append(clean)
            seen.add(clean.lower())
    for req_fam in MATH_SYMBOL_FALLBACK_FAMILIES:
        if req_fam.lower() not in seen:
            families.append(req_fam)
            seen.add(req_fam.lower())

    # 2. Update CSS custom properties for display/body/mono font stacks
    css = str(style_tokens_css or "")
    font_var_re = re.compile(
        r"(--(?:vb-)?font-(?:display|body|mono)\s*:\s*)([^;}\n]+)",
        flags=re.IGNORECASE,
    )
    matched_vars: set[str] = set()

    def _repl(match: re.Match[str]) -> str:
        prefix = match.group(1)
        val = match.group(2)
        var_key = prefix.split(":", 1)[0].strip().lower()
        matched_vars.add(var_key)
        return f"{prefix}{_append_math_fallbacks_to_font_stack(val)}"

    updated_css = font_var_re.sub(_repl, css)

    # If `--font-display`/`--font-body`/`--font-mono` are not declared at all, emit clean aliases
    # or defaults so both `--vb-font-*` and `--font-*` consumers inherit the math/symbol stack.
    missing_canonical: list[str] = []
    primary_display = families[0] if families else "Inter"
    primary_body = families[1] if len(families) > 1 else primary_display
    primary_mono = next((f for f in families if "mono" in f.lower()), "JetBrains Mono")
    defaults = (
        ("--font-display", "--vb-font-display", f"'{primary_display}', 'STIX Two Math', 'Noto Sans Symbols 2', sans-serif"),
        ("--font-body", "--vb-font-body", f"'{primary_body}', 'STIX Two Math', 'Noto Sans Symbols 2', sans-serif"),
        ("--font-mono", "--vb-font-mono", f"'{primary_mono}', 'STIX Two Math', 'Noto Sans Symbols 2', monospace"),
    )
    for canon, vb_alias, fallback_stack in defaults:
        if canon not in matched_vars:
            if vb_alias in matched_vars:
                missing_canonical.append(f"  {canon}: var({vb_alias});")
            else:
                missing_canonical.append(f"  {canon}: {fallback_stack};")
    if missing_canonical:
        updated_css = (
            updated_css.rstrip()
            + "\n:root {\n"
            + "\n".join(missing_canonical)
            + "\n}\n"
        ).strip()

    return updated_css, families


def _extract_sample_ledger_facts(ledger: dict[str, Any], limit: int = 10) -> list[dict[str, Any]]:
    """Extract clean admissible ledger facts (preferring comparable groups & real numbers) for preview chart."""
    facts = [
        f for f in (ledger.get("facts") or [])
        if isinstance(f, dict) and f.get("admissible", True) is not False
    ]
    out: list[dict[str, Any]] = []
    for f in facts:
        anchors = f.get("anchors") or {}
        vis = anchors.get("visual") or {}
        spk = anchors.get("spoken") or {}
        primary_jump = str(f.get("primary_jump_source") or "spoken")
        t_s = vis.get("t_s") if (primary_jump == "visual" and vis.get("t_s") is not None) else spk.get("t_s")
        if t_s is None:
            t_s = vis.get("t_s") if vis.get("t_s") is not None else 0.0
        out.append(
            {
                "fact_id": str(f.get("fact_id") or ""),
                "display_text": str(f.get("display_text") or f.get("raw_text") or ""),
                "value": f.get("value"),
                "unit": str(f.get("unit") or ""),
                "entity": str(f.get("entity") or ""),
                "t_s": round(float(t_s or 0.0), 1),
                "has_both_anchors": bool(vis and spk),
            }
        )
    # Prioritize dual-anchor facts and finite numeric values
    out.sort(key=lambda x: (0 if x["has_both_anchors"] else 1, 0 if x["value"] is not None else 1, x["t_s"]))
    return out[:limit]


def _extract_video_context(session: dict[str, Any]) -> dict[str, Any]:
    video = session.get("video") or {}
    chapters = [
        {"title": str(ch.get("title") or ""), "start_s": float(ch.get("start_s", 0.0) or 0.0)}
        for ch in (session.get("chapters") or [])
        if isinstance(ch, dict) and not ch.get("is_ad", False) and ch.get("selected", True) is not False
    ]
    transcript_excerpt = " ".join(
        str(seg.get("text") or "").strip()
        for seg in (session.get("transcript") or [])[:45]
        if isinstance(seg, dict) and seg.get("text")
    )[:2600]
    return {
        "video_name": str(video.get("name") or video.get("title") or session.get("slug") or "Untitled Video"),
        "duration_s": round(float(video.get("duration_s", 0.0) or 0.0), 1),
        "chapters": chapters[:10],
        "transcript_excerpt": transcript_excerpt,
    }


# ==============================================================================
# Prompt Builder (100% Free Creative HTML + CSS + Inline SVG, Strictly English)
# ==============================================================================

def _build_style_preview_prompts(
    *,
    video_ctx: dict[str, Any],
    tier_info: dict[str, Any],
    style_refs: list[dict[str, Any]],
    top_diagram_ref: dict[str, Any] | None,
    ledger_facts: list[dict[str, Any]],
    tweak: str,
    include_framed_photos: bool,
    visual_dna: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Build `(system_prompt, user_prompt)` for the Unified Style Preview call."""
    tier = str(tier_info.get("tier") or "TIER_3_MINIMAL_CAMERA")
    craft_dir = dict(tier_info.get("craft_direction") or {})
    font_catalog = _bundled_font_catalog_text()
    dna = visual_dna if isinstance(visual_dna, dict) else {}
    required_polarity = str(dna.get("required_polarity") or "auto").strip().lower()

    system_prompt = (
        "You are an elite visual director, editorial illustrator, and bespoke HTML+CSS+Inline-SVG craftsperson. "
        "Your mission is to study the source video's visual identity and create ONE unified, breathtaking, "
        "non-generic visual design kit (style tokens + 4 live HTML/CSS/SVG preview anchors) that feels "
        "100% authored by the same creative studio that made the video. "
        "Respond strictly in English and output ONLY valid JSON conforming to the schema."
    )

    # Prevent a light Tier-2/Tier-3 craft direction from fighting a detected dark video polarity
    craft_dir_for_prompt = craft_dir
    if required_polarity == "dark" and isinstance(craft_dir.get("colors"), dict):
        bg_c = craft_dir["colors"].get("bg_canvas")
        bg_lum = _hex_luminance(str(bg_c or ""))
        if bg_lum is not None and bg_lum > 0.35:
            craft_dir_for_prompt = {
                **craft_dir,
                "polarity": "dark (OVERRIDDEN BY VIDEO VISUAL DNA — ignore light archetype colors)",
                "colors": {
                    "note": "LIGHT ARCHETYPE COLORS SUPPRESSED BY DARK POLARITY LOCK — sample deep dark canvas (L <= 0.14), light ink (L >= 0.85), and accents directly from the video frames & DETECTED VIDEO VISUAL DNA swatches."
                },
            }

    if tier == "TIER_1_RICH_VIDEO":
        tier_guidance = (
            "### STYLE TIER: TIER_1_RICH_VIDEO (RICH_DESIGNED)\n"
            "The attached Image 1 (`style_ref_sheet.jpg`) shows the video's iconic title cards / flat-art frames.\n"
            "THE VIDEO STYLE FRAMES DICTATE 100% OF THE VISUAL IDENTITY:\n"
            "- Sample and faithfully reproduce the video's EXACT background colors, rich colored fields, "
            "accent hues, ink colors, organic/curved or cut-paper shapes, cast drop shadows, paper/film textures "
            "(subtle inline SVG `<feTurbulence>` noise or layered translucent gradients), arrow/connector styles, "
            "and typography mood (serif vs condensed vs geometric weight).\n"
            "- Do NOT override the video's identity with a generic preset."
        )
    elif tier == "TIER_2_PARTIAL_CUE":
        tier_guidance = (
            "### STYLE TIER: TIER_2_PARTIAL_CUE (PARTIAL_CUE)\n"
            f"Detected cues: {', '.join(tier_info.get('detected_cues') or [])} | Topic mood: {tier_info.get('topic_mood')}\n"
            "Blend the visual cues visible in the video reference image with this matched Design DB Craft Direction:\n"
            f"{json.dumps(craft_dir_for_prompt, indent=2, ensure_ascii=False)}"
        )
    else:
        tier_guidance = (
            "### STYLE TIER: TIER_3_MINIMAL_CAMERA (MINIMAL_CAMERA)\n"
            f"Topic mood: {tier_info.get('topic_mood')}\n"
            "This is a minimal camera / talking-head video without graphic overlays. "
            "Build a rich, bespoke, publication-grade visual identity anchored in the video's visual DNA "
            "and this matched Design DB Craft Direction:\n"
            f"{json.dumps(craft_dir_for_prompt, indent=2, ensure_ascii=False)}"
        )

    # Visual DNA & Polarity Lock block
    dna_summary = {
        "required_polarity": required_polarity,
        "median_luminance": dna.get("median_luminance", 0.5),
        "dark_frac": dna.get("dark_frac", 0.0),
        "light_frac": dna.get("light_frac", 0.0),
        "dominant_swatches": dna.get("dominant_swatches") or [],
        "accent_swatches": dna.get("accent_swatches") or [],
    }
    if required_polarity == "dark":
        polarity_lock_rule = (
            "- **HARD POLARITY LOCK (`required_polarity == \"dark\"`)**: "
            "`--bg-canvas` (and `--vb-bg`) MUST be a deep dark surface (`L <= 0.14`, e.g., obsidian / "
            "stage-black / deep charcoal sampled from the video) with high-contrast light ink (`L >= 0.85`, "
            "e.g., `#f4f1ea`) and saturated accents sampled from the video's swatches. "
            "NEVER invert a dark stage / live-action / dark-mode video into a cream, beige, warm-paper, "
            "or bright orange classroom palette! This rule OVERRIDES any light preset or craft direction."
        )
    elif required_polarity == "light":
        polarity_lock_rule = (
            "- **POLARITY LOCK (`required_polarity == \"light\"`)**: "
            "`--bg-canvas` (and `--vb-bg`) MUST be a clean bright light surface (`L >= 0.72`) with "
            "high-contrast deep dark ink (`L <= 0.20`) and crisp accents sampled from the video."
        )
    else:
        polarity_lock_rule = (
            "- **POLARITY (`required_polarity == \"auto\"`)**: "
            "Honor the video's natural mid-tone or dual-surface identity (e.g., warm cut-paper or chalk-and-vellum) "
            "faithfully without forcing an unnatural polarity inversion."
        )

    visual_dna_block = (
        "\n### DETECTED VIDEO VISUAL DNA (DETERMINISTIC PIXEL ANALYSIS):\n"
        f"{json.dumps(dna_summary, indent=2, ensure_ascii=False)}\n"
        f"{polarity_lock_rule}\n"
    )

    diagram_block = ""
    if top_diagram_ref:
        diagram_block = (
            "\n### BUCKET-B DIAGRAM TO REDRAW NATIVELY IN INLINE SVG (Image 2):\n"
            f"- Shot ID: {top_diagram_ref.get('shot_id')} @ {top_diagram_ref.get('t_s')}s\n"
            f"- Summary Hint: {top_diagram_ref.get('summary_hint')}\n"
            f"- OCR Labels: {str(top_diagram_ref.get('ocr_text') or '')[:360]}\n"
            "- REQUIREMENT: In `preview_content_slide_html`, REDRAW this exact concept/diagram cleanly as "
            "crisp, labeled **inline `<svg>`** wearing the video's exact palette, stroke style, arrows, and typography! "
            "NEVER emit an `<img>` tag or paste the raw screenshot!\n"
        )
    else:
        diagram_block = (
            "\n### DIAGRAM REQUIREMENT FOR `preview_content_slide_html`:\n"
            "- Author one bespoke, richly labeled **inline `<svg>`** conceptual diagram illustrating a core mechanism "
            "from the video transcript, styled 100% in the video's visual identity.\n"
        )

    facts_block = (
        json.dumps(ledger_facts, indent=2, ensure_ascii=False)
        if ledger_facts
        else "[] (No numeric ledger facts found — build a clean qualitative visual comparison or conceptual scale SVG without inventing fake statistics.)"
    )

    tweak_block = (
        f"\n### USER STYLE TWEAK (HIGHEST PRIORITY — APPLY CLEARLY):\n{tweak.strip()}\n"
        if (tweak and tweak.strip())
        else ""
    )

    photo_note = (
        "Downstream decks/infographics may optionally include framed video photos, "
        "but keep ALL 4 preview pieces here 100% pure HTML+CSS+Inline SVG (zero `<img>` tags)."
        if include_framed_photos
        else "Mode: Pure Redrawn Art (zero `<img>` tags anywhere)."
    )

    user_prompt = f"""Create the Unified Style Preview Kit for this video.

### VIDEO CONTEXT
- Video: {video_ctx['video_name']} ({video_ctx['duration_s']}s)
- Chapters: {json.dumps(video_ctx['chapters'], ensure_ascii=False)}
- Bucket-A Style Ref Shots: {json.dumps([{'shot_id': r['shot_id'], 't_s': r['t_s'], 'ocr': r['ocr_text'][:80], 'role': r['role']} for r in style_refs], ensure_ascii=False)}
- Transcript Opening: {video_ctx['transcript_excerpt'][:1400]}

{tier_guidance}
{visual_dna_block}
{diagram_block}
### REAL VERIFIED LEDGER NUMBERS (use ONLY these real values & `t_s` timestamps in `preview_chart_html`):
{facts_block}

### BUNDLED LOCAL SIL-OFL FONTS (YOU MUST CHOOSE ONLY FROM THESE EXACT FAMILY NAMES):
{font_catalog}

### DESIGN CRAFT & ANTI-SLOP RULES (STRICT):
1. **100% Creative Freedom in HTML + CSS + Inline SVG** — NO generic templates!
2. **ANTI-SLOP & ZERO SAAS DASHBOARD TROPES**:
   - NEVER emit generic white `#ffffff` SaaS cards, 1px hairline gray boxes, or corporate blue circles/pills UNLESS the video itself actually uses them! Sit text directly on rich colored fields, curved/organic layered paper shapes, or atmospheric textured backdrops if the video does.
   - NEVER emit monospace timestamp eyebrows (`ARGUMENT · 34:27`, `LIVE LESSON · 58:58`, `▶ 04:31 · board C01F3`) in slide/plate headers or pills — use clean editorial chapter labels (`I · THE QUESTION`, `THE TECHNIQUE`) while keeping interactive timestamps strictly in `data-t` attributes.
   - NEVER emit 2×2 or 4×1 SaaS KPI stat-tile rows on narrative/lesson/science hero slides unless every value is a verified domain measurement from the ledger.
3. Match the video's exact color palette, luminance polarity, organic/curved or geometric silhouettes, cast shadows, subtle textures, and editorial arrow/callout styles.
4. Keep typography bold, legible (strong ink contrast), with generous breathing room and ZERO overlapping text.
5. **ZERO `<script>`, ZERO external `http(s)://` URLs or Google Fonts links, ZERO `<img>` tags.** ({photo_note})
6. Put reusable CSS custom properties (`:root {{ --bg-canvas: ...; --surface: ...; --surface-alt: ...; --ink: ...; --ink-muted: ...; --vb-bg: ...; --vb-ink: ...; --vb-accent: ...; --font-display: ...; --font-body: ...; --font-mono: ...; --vb-font-display: ...; --vb-font-body: ...; --vb-font-mono: ...; }}`) and shared art classes (layered shapes, cast shadows, paper grain overlays, arrows, pills) inside `style_tokens_css`. Always include `'STIX Two Math'` and `'Noto Sans Symbols 2'` in font fallback stacks for crisp math/logic/technical symbols.
{tweak_block}
### REQUIRED 4 PREVIEW ANCHOR DELIVERABLES (return all in JSON):
1. `style_tokens_css`: `:root {{ --vb-... }}` tokens + reusable art/texture/shadow/typography classes shared by ALL 4 pieces below.
2. `preview_cover_slide_html`: Self-contained `<section class="slide">` designed for exact `1920x1080` (`width:1920px;height:1080px;position:relative;overflow:hidden;`) — dramatic cover/title slide showcasing the video's true visual DNA (layered SVG backdrop/shapes, display title >= 84px, subtitle, chapter pill, subtle texture).
3. `preview_content_slide_html`: Self-contained `<section class="slide">` designed for exact `1920x1080` (`width:1920px;height:1080px;position:relative;overflow:hidden;`) — rich narrative content slide featuring ONE natively redrawn inline-`<svg>` diagram from Bucket B, clear editorial typography, and clickable `data-t` attributes.
4. `preview_infographic_block_html`: Vertical `840px`-wide editorial infographic hero header + first narrative beat (`<section class="vb-plate" data-plate-id="p_preview" style="width:840px;position:relative;overflow:hidden;">...`), sharing the EXACT same palette, shapes, shadows, and typography as the slides!
5. `preview_chart_html`: Custom `760px`-wide HTML+Inline-SVG data visualization (`<div class="vb-chart" style="width:760px;">...`) backed ONLY by real numbers from the Verified Ledger above, with `data-t="<seconds>"` and `data-fact-id="<F###>"` attributes on every bar/point mark, styled 100% in the video's art language (no generic Excel/SaaS box!).
"""
    return system_prompt, user_prompt


# ==============================================================================
# Standalone Chromium Renderer for All 4 Preview Pieces (Zero Import Cycles!)
# ==============================================================================

def _build_preview_html_doc(
    body_html: str,
    style_tokens_css: str,
    active_families: list[str],
    *,
    width_px: int,
    height_px: int | None = None,
    extra_css: str = "",
) -> str:
    """Build standalone HTML doc with embedded local SIL-OFL `@font-face` CSS.

    Uses `studio.dom_physics_kernel.build_standalone_html_doc` when present, falling
    back cleanly to an equivalent standalone builder so this module has zero cycles.
    """
    try:
        from studio.dom_physics_kernel import build_standalone_html_doc  # type: ignore

        return build_standalone_html_doc(
            body_html=body_html,
            style_tokens_css=style_tokens_css,
            active_families=active_families,
            width_px=width_px,
            height_px=height_px,
            extra_css=extra_css,
        )
    except Exception:
        pass

    fonts_css = build_active_fonts_css(active_families)
    h_rule = f"height:{int(height_px)}px;overflow:hidden;" if height_px else "min-height:100px;"
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<style id=\"vb-local-fonts\">\n{fonts_css}\n</style>\n"
        "<style id=\"vb-reset\">\n"
        "*, *::before, *::after { box-sizing: border-box; }\n"
        f"html, body {{ margin: 0; padding: 0; width: {int(width_px)}px; {h_rule} "
        "-webkit-print-color-adjust: exact; print-color-adjust: exact; }\n"
        "svg { display: block; }\n"
        ".slide { width: 1920px; height: 1080px; position: relative; overflow: hidden; }\n"
        "</style>\n"
        f"<style id=\"vb-style-tokens\">\n{style_tokens_css}\n</style>\n"
        + (f"<style id=\"vb-extra\">\n{extra_css}\n</style>\n" if extra_css else "")
        + "</head>\n<body>\n"
        f"<div id=\"vb-preview-root\" style=\"width:{int(width_px)}px;\">\n{body_html}\n</div>\n"
        "</body>\n</html>\n"
    )


def _render_four_preview_pngs(
    *,
    out_dir: Path,
    style_tokens_css: str,
    font_families: list[str],
    cover_html: str,
    content_html: str,
    infographic_html: str,
    chart_html: str,
) -> dict[str, dict[str, Any]]:
    """Render `{cover,content,infographic,chart}.png` using the shared warm Chromium pool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cover_png = out_dir / "cover.png"
    content_png = out_dir / "content.png"
    info_png = out_dir / "infographic.png"
    chart_png = out_dir / "chart.png"

    cover_doc = _build_preview_html_doc(
        _ensure_slide_wrapper(cover_html, 1),
        style_tokens_css,
        font_families,
        width_px=1920,
        height_px=1080,
    )
    content_doc = _build_preview_html_doc(
        _ensure_slide_wrapper(content_html, 2),
        style_tokens_css,
        font_families,
        width_px=1920,
        height_px=1080,
    )
    info_doc = _build_preview_html_doc(
        infographic_html,
        style_tokens_css,
        font_families,
        width_px=840,
        height_px=None,
    )
    chart_doc = _build_preview_html_doc(
        chart_html,
        style_tokens_css,
        font_families,
        width_px=760,
        height_px=None,
    )

    pool = get_browser_pool()
    render_meta: dict[str, dict[str, Any]] = {}

    async_fonts_js = (
        "async () => { if (document.fonts) { "
        "await Promise.all([...document.fonts].map(f => f.load().catch(() => null))); "
        "await document.fonts.ready; } }"
    )

    # 1. Render 1920x1080 slides (cover + content) in one 1x context
    def _render_slides(_ctx: Any, page: Any) -> None:
        for key, doc, dst in (("cover", cover_doc, cover_png), ("content", content_doc, content_png)):
            page.set_content(doc, wait_until="load")
            page.evaluate(async_fonts_js)
            page.screenshot(
                path=str(dst),
                clip={"x": 0, "y": 0, "width": 1920, "height": 1080},
            )
            render_meta[key] = {
                "path": str(dst),
                "width_px": 1920,
                "height_px": 1080,
                "bytes": dst.stat().st_size if dst.is_file() else 0,
            }

    pool.run_with_context(_render_slides, viewport={"width": 1920, "height": 1080}, device_scale_factor=1.0)

    # 2. Render 840px infographic block & 760px chart at 2.0x Retina in one context
    def _render_blocks(_ctx: Any, page: Any) -> None:
        # Infographic block (840px logical -> 1680px Retina PNG)
        page.set_viewport_size({"width": 840, "height": 1200})
        page.set_content(info_doc, wait_until="load")
        page.evaluate(async_fonts_js)
        info_h = int(
            page.evaluate(
                "() => { const root = document.getElementById('vb-preview-root') || document.body; "
                "const r = root.getBoundingClientRect(); "
                "return Math.ceil(Math.max(r.height || 0, root.scrollHeight || 0, document.body.scrollHeight || 0)); }"
            )
            or 720
        )
        info_h = max(360, min(2200, info_h))
        page.set_viewport_size({"width": 840, "height": info_h})
        page.screenshot(
            path=str(info_png),
            clip={"x": 0, "y": 0, "width": 840, "height": info_h},
        )
        render_meta["infographic"] = {
            "path": str(info_png),
            "width_px": 840 * 2,
            "height_px": info_h * 2,
            "bytes": info_png.stat().st_size if info_png.is_file() else 0,
        }

        # Chart block (760px logical -> 1520px Retina PNG)
        page.set_viewport_size({"width": 760, "height": 560})
        page.set_content(chart_doc, wait_until="load")
        page.evaluate(async_fonts_js)
        chart_h = int(
            page.evaluate(
                "() => { const root = document.getElementById('vb-preview-root') || document.body; "
                "const r = root.getBoundingClientRect(); "
                "return Math.ceil(Math.max(r.height || 0, root.scrollHeight || 0, document.body.scrollHeight || 0)); }"
            )
            or 420
        )
        chart_h = max(280, min(900, chart_h))
        page.set_viewport_size({"width": 760, "height": chart_h})
        page.screenshot(
            path=str(chart_png),
            clip={"x": 0, "y": 0, "width": 760, "height": chart_h},
        )
        render_meta["chart"] = {
            "path": str(chart_png),
            "width_px": 760 * 2,
            "height_px": chart_h * 2,
            "bytes": chart_png.stat().st_size if chart_png.is_file() else 0,
        }

    pool.run_with_context(_render_blocks, viewport={"width": 840, "height": 1200}, device_scale_factor=2.0)
    return render_meta


def _compute_kit_hash(kit_payload: dict[str, Any]) -> str:
    """Compute deterministic sha256 hash over the frozen style kit design artifacts."""
    canonical = {
        "style_name": kit_payload.get("style_name", ""),
        "tier": kit_payload.get("tier", ""),
        "font_families": kit_payload.get("font_families", []),
        "palette_hexes": kit_payload.get("palette_hexes", []),
        "style_tokens_css": kit_payload.get("style_tokens_css", ""),
        "preview_cover_slide_html": kit_payload.get("preview_cover_slide_html", ""),
        "preview_content_slide_html": kit_payload.get("preview_content_slide_html", ""),
        "preview_infographic_block_html": kit_payload.get("preview_infographic_block_html", ""),
        "preview_chart_html": kit_payload.get("preview_chart_html", ""),
        "include_framed_photos": bool(kit_payload.get("include_framed_photos", False)),
    }
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ==============================================================================
# Public API
# ==============================================================================

def generate_unified_style_preview(
    session_dir: Path | str,
    tweak: str = "",
    force: bool = False,
    include_framed_photos: bool = False,
) -> dict[str, Any]:
    """Generate (or return cached) Unified Style Preview Kit with 4 real rendered PNGs.

    Outputs:
      - `runs/<slug>/session/style_ref_sheet.jpg` (Bucket A, <= 200 KB)
      - `runs/<slug>/session/diagram_refs.json` + `diagram_refs_sheet.jpg` (Bucket B)
      - `runs/<slug>/style_preview/{cover,content,infographic,chart}.png`
      - `runs/<slug>/session/style_preview.json`
    """
    t0 = time.time()
    sdir = Path(session_dir).resolve()
    run_dir = sdir.parent
    slug = run_dir.name
    preview_json_path = sdir / "style_preview.json"
    preview_dir = run_dir / "style_preview"

    # Fast cache hit when not forced and no new tweak
    if not force and not (tweak or "").strip() and preview_json_path.is_file():
        cached = _load_json_safe(preview_json_path)
        expected_pngs = [preview_dir / f"{k}.png" for k in ("cover", "content", "infographic", "chart")]
        if cached.get("ok") and all(p.is_file() and p.stat().st_size > 0 for p in expected_pngs):
            cached["cached"] = True
            cached["include_framed_photos"] = bool(include_framed_photos)
            approved_kit = load_approved_style_kit(sdir)
            cached["approved"] = bool(approved_kit is not None)
            if approved_kit is not None:
                cached["kit_hash"] = approved_kit.get("kit_hash")
            return cached

    session = _load_json_safe(sdir / "session.json")
    ledger = _load_json_safe(sdir / "ledger.json")

    # 1. Separate Bucket A (style) & Bucket B (diagrams) + classify 3-tier style router
    frame_roles = separate_session_frames(sdir, session)
    style_refs = frame_roles["style_refs"]
    diagram_refs = frame_roles["diagram_refs"]
    tier_info = classify_style_tier(sdir, session, style_refs)

    # 2. Pick Vision image inputs: style_ref_sheet.jpg + 1 top Bucket-B diagram frame (if present)
    image_files: list[Path] = []
    sheet_path_str = frame_roles.get("style_ref_sheet_path")
    disk_style_sheet = sdir / "style_ref_sheet.jpg"
    resolved_style_sheet_path: str | None = None
    resolved_style_sheet_rel: str | None = frame_roles.get("style_ref_sheet_rel")
    if sheet_path_str and Path(sheet_path_str).is_file() and Path(sheet_path_str).stat().st_size > 0:
        resolved_style_sheet_path = str(Path(sheet_path_str))
        image_files.append(Path(sheet_path_str))
    elif disk_style_sheet.is_file() and disk_style_sheet.stat().st_size > 0:
        resolved_style_sheet_path = str(disk_style_sheet)
        resolved_style_sheet_rel = "session/style_ref_sheet.jpg"
        image_files.append(disk_style_sheet)

    # Analyze deterministic visual DNA (luminance polarity + dominant/accent swatches)
    dna_source_path: Path | None = None
    for cand in (
        resolved_style_sheet_path,
        frame_roles.get("diagram_refs_sheet_path"),
        sdir / "diagram_refs_sheet.jpg",
    ):
        if cand and Path(cand).is_file() and Path(cand).stat().st_size > 0:
            dna_source_path = Path(cand)
            break
    visual_dna = analyze_style_ref_visual_dna(dna_source_path)

    top_diagram_ref: dict[str, Any] | None = None
    for dref in diagram_refs:
        dp = dref.get("path")
        if dp and Path(dp).is_file():
            top_diagram_ref = dref
            image_files.append(Path(dp))
            break
    if top_diagram_ref is None and diagram_refs:
        top_diagram_ref = diagram_refs[0]

    # 3. Build prompt with real ledger facts + visual DNA polarity lock + bundled fonts + anti-slop rules
    video_ctx = _extract_video_context(session)
    sample_facts = _extract_sample_ledger_facts(ledger, limit=10)
    system_prompt, user_prompt = _build_style_preview_prompts(
        video_ctx=video_ctx,
        tier_info=tier_info,
        style_refs=style_refs,
        top_diagram_ref=top_diagram_ref,
        ledger_facts=sample_facts,
        tweak=tweak,
        include_framed_photos=bool(include_framed_photos),
        visual_dna=visual_dna,
    )

    # 4. Call Claude Opus 5.5 (effort="low", timeout_s=90.0; auto-fallback to Sonnet 5.5 low!)
    llm_out = query_claude_sdk_json(
        prompt=user_prompt,
        schema=STYLE_PREVIEW_SCHEMA,
        system_prompt=system_prompt,
        image_files=image_files or None,
        effort="low",
        model="claude-opus-5-5",
        timeout_s=90.0,
    )
    res = llm_out.get("result") or {}
    fallback_aid = str(tier_info.get("recommended_archetype_id") or "paper-diorama")

    style_name = str(res.get("style_name") or f"{tier_info.get('tier_label', 'Custom')} Visual Kit").strip()
    aesthetic_notes = str(res.get("aesthetic_notes") or tier_info.get("rationale") or "").strip()
    resolved_tier = str(tier_info.get("tier") or res.get("tier") or "TIER_3_MINIMAL_CAMERA")
    font_families = _validate_font_families(res.get("font_families"), fallback_archetype_id=fallback_aid)
    palette_hexes = _validate_palette_hexes(res.get("palette_hexes"), fallback_archetype_id=fallback_aid)
    style_tokens_css = _sanitize_css(str(res.get("style_tokens_css") or ""))

    # 4b. Post-LLM Polarity Guard (re-anchor dark surface tokens if a dark video got a light canvas)
    style_tokens_css, palette_hexes, polarity_guard = enforce_polarity_guard(
        style_tokens_css, palette_hexes, visual_dna
    )
    # 4c. Automatic Math & Symbol Font Fallback ('STIX Two Math', 'Noto Sans Symbols 2')
    style_tokens_css, font_families = ensure_math_symbol_font_fallbacks(style_tokens_css, font_families)

    cover_html = _sanitize_html_fragment(str(res.get("preview_cover_slide_html") or ""), strip_imgs=True)
    content_html = _sanitize_html_fragment(str(res.get("preview_content_slide_html") or ""), strip_imgs=True)
    infographic_html = _sanitize_html_fragment(str(res.get("preview_infographic_block_html") or ""), strip_imgs=True)
    chart_html = _sanitize_html_fragment(str(res.get("preview_chart_html") or ""), strip_imgs=True)

    # Ensure non-empty valid HTML anchors even under minimal responses
    if not cover_html:
        cover_html = _ensure_slide_wrapper(
            f"<div style='padding:120px;'><h1>{video_ctx['video_name']}</h1></div>", 1
        )
    else:
        cover_html = _ensure_slide_wrapper(cover_html, 1)

    if not content_html:
        content_html = _ensure_slide_wrapper(
            "<div style='padding:100px;'><h2>Core Mechanism</h2></div>", 2
        )
    else:
        content_html = _ensure_slide_wrapper(content_html, 2)

    if not infographic_html:
        infographic_html = f"<section class='vb-plate' data-plate-id='p_preview' style='width:840px;padding:48px;'><h1>{video_ctx['video_name']}</h1></section>"
    if not chart_html:
        chart_html = "<div class='vb-chart' style='width:760px;padding:32px;'><svg viewBox='0 0 700 320' width='700' height='320'></svg></div>"

    # 5. Render all 4 preview PNGs in Chromium using bundled SIL-OFL fonts
    rendered = _render_four_preview_pngs(
        out_dir=preview_dir,
        style_tokens_css=style_tokens_css,
        font_families=font_families,
        cover_html=cover_html,
        content_html=content_html,
        infographic_html=infographic_html,
        chart_html=chart_html,
    )

    style_ref_sheet_rel = resolved_style_sheet_rel
    style_ref_sheet_url = f"/runs/{slug}/{style_ref_sheet_rel}" if style_ref_sheet_rel else None
    diagram_refs_sheet_rel = frame_roles.get("diagram_refs_sheet_rel")
    diagram_refs_sheet_url = f"/runs/{slug}/{diagram_refs_sheet_rel}" if diagram_refs_sheet_rel else None

    cover_url = f"/runs/{slug}/style_preview/cover.png"
    content_url = f"/runs/{slug}/style_preview/content.png"
    infographic_url = f"/runs/{slug}/style_preview/infographic.png"
    chart_url = f"/runs/{slug}/style_preview/chart.png"

    payload: dict[str, Any] = {
        "ok": True,
        "schema_version": 1,
        "slug": slug,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "style_name": style_name,
        "style_summary": f"{style_name} — {aesthetic_notes[:180]}" if aesthetic_notes else style_name,
        "aesthetic_notes": aesthetic_notes,
        "tier": resolved_tier,
        "tier_label": str(tier_info.get("tier_label") or ""),
        "tier_info": tier_info,
        "recommended_archetype_id": fallback_aid,
        "top_3_archetypes": list(tier_info.get("top_3_archetypes") or []),
        "font_families": font_families,
        "active_families": list(font_families),
        "palette_hexes": palette_hexes,
        "style_tokens_css": style_tokens_css,
        "visual_dna": visual_dna,
        "required_polarity": str(visual_dna.get("required_polarity") or "auto"),
        "polarity_guard": polarity_guard,
        "preview_cover_slide_html": cover_html,
        "preview_content_slide_html": content_html,
        "preview_infographic_block_html": infographic_html,
        "preview_chart_html": chart_html,
        "style_ref_sheet_rel": style_ref_sheet_rel,
        "style_ref_sheet_path": resolved_style_sheet_path,
        "style_ref_sheet_url": style_ref_sheet_url,
        "diagram_refs_sheet_rel": diagram_refs_sheet_rel,
        "diagram_refs_sheet_url": diagram_refs_sheet_url,
        "cover_url": cover_url,
        "content_url": content_url,
        "infographic_url": infographic_url,
        "chart_url": chart_url,
        "previews": {
            "style_ref_sheet_url": style_ref_sheet_url,
            "cover_url": cover_url,
            "content_url": content_url,
            "infographic_url": infographic_url,
            "chart_url": chart_url,
            "rendered": rendered,
        },
        "style_refs": style_refs,
        "diagram_refs": diagram_refs,
        "top_diagram_ref_id": top_diagram_ref.get("shot_id") if top_diagram_ref else None,
        "include_framed_photos": bool(include_framed_photos),
        "tweak": (tweak or "").strip(),
        "model": llm_out.get("model"),
        "provider": llm_out.get("provider"),
        "usage": llm_out.get("usage") or {},
        "seconds": round(time.time() - t0, 2),
        "cached": False,
        "approved": False,
    }

    _atomic_write_json(preview_json_path, payload)
    return payload


def approve_style_kit(
    session_dir: Path | str,
    include_framed_photos: bool | None = None,
) -> dict[str, Any]:
    """Freeze `session/approved_style_kit.json` from the current `session/style_preview.json`."""
    sdir = Path(session_dir).resolve()
    run_dir = sdir.parent
    slug = run_dir.name
    preview_path = sdir / "style_preview.json"

    if not preview_path.is_file():
        raise FileNotFoundError(
            f"No style preview found at {preview_path}. Run generate_unified_style_preview() first."
        )

    preview = _load_json_safe(preview_path)
    if not preview:
        raise ValueError(f"Invalid or empty style_preview.json at {preview_path}")

    resolved_photos = (
        bool(include_framed_photos)
        if include_framed_photos is not None
        else bool(preview.get("include_framed_photos", False))
    )

    # Ensure diagram_refs is populated (prefer latest session/diagram_refs.json if present)
    diagram_refs = preview.get("diagram_refs") or []
    diag_file = sdir / "diagram_refs.json"
    if not diagram_refs and diag_file.is_file():
        diagram_refs = _load_json_safe(diag_file).get("diagram_refs") or []

    # Ensure math/symbol fallbacks are active in frozen kit even for pre-v6.5 style_preview.json
    kit_css, kit_fonts = ensure_math_symbol_font_fallbacks(
        str(preview.get("style_tokens_css") or ""),
        list(preview.get("font_families") or []),
    )

    # Carry or compute visual_dna & required_polarity cleanly
    kit_visual_dna = preview.get("visual_dna")
    if not isinstance(kit_visual_dna, dict):
        dna_cand: Path | None = None
        for cand in (
            preview.get("style_ref_sheet_path"),
            sdir / "style_ref_sheet.jpg",
            sdir / "diagram_refs_sheet.jpg",
        ):
            if cand and Path(cand).is_file() and Path(cand).stat().st_size > 0:
                dna_cand = Path(cand)
                break
        kit_visual_dna = analyze_style_ref_visual_dna(dna_cand)
    kit_required_polarity = str(
        preview.get("required_polarity") or kit_visual_dna.get("required_polarity") or "auto"
    )

    kit: dict[str, Any] = {
        "ok": True,
        "schema_version": 1,
        "approved": True,
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "slug": slug,
        "style_name": str(preview.get("style_name") or "Approved Video Style"),
        "style_summary": str(preview.get("style_summary") or preview.get("style_name") or ""),
        "aesthetic_notes": str(preview.get("aesthetic_notes") or ""),
        "tier": str(preview.get("tier") or "TIER_3_MINIMAL_CAMERA"),
        "tier_label": str(preview.get("tier_label") or ""),
        "tier_info": preview.get("tier_info") or {},
        "recommended_archetype_id": str(preview.get("recommended_archetype_id") or "paper-diorama"),
        "font_families": kit_fonts,
        "active_families": list(kit_fonts),
        "palette_hexes": list(preview.get("palette_hexes") or []),
        "style_tokens_css": kit_css,
        "visual_dna": kit_visual_dna,
        "required_polarity": kit_required_polarity,
        "polarity_guard": preview.get("polarity_guard") or {},
        "preview_cover_slide_html": str(preview.get("preview_cover_slide_html") or ""),
        "preview_content_slide_html": str(preview.get("preview_content_slide_html") or ""),
        "preview_infographic_block_html": str(preview.get("preview_infographic_block_html") or ""),
        "preview_chart_html": str(preview.get("preview_chart_html") or ""),
        "style_ref_sheet_rel": preview.get("style_ref_sheet_rel"),
        "style_ref_sheet_path": preview.get("style_ref_sheet_path"),
        "style_ref_sheet_url": preview.get("style_ref_sheet_url"),
        "diagram_refs_sheet_rel": preview.get("diagram_refs_sheet_rel"),
        "diagram_refs": diagram_refs,
        "style_refs": preview.get("style_refs") or [],
        "include_framed_photos": resolved_photos,
        "tweak": str(preview.get("tweak") or ""),
        "previews": preview.get("previews")
        or {
            "style_ref_sheet_url": preview.get("style_ref_sheet_url"),
            "cover_url": preview.get("cover_url"),
            "content_url": preview.get("content_url"),
            "infographic_url": preview.get("infographic_url"),
            "chart_url": preview.get("chart_url"),
        },
    }
    kit["kit_hash"] = _compute_kit_hash(kit)

    approved_path = sdir / "approved_style_kit.json"
    _atomic_write_json(approved_path, kit)

    # Reflect approval state in style_preview.json cleanly for UI reload parity
    preview["approved"] = True
    preview["kit_hash"] = kit["kit_hash"]
    preview["include_framed_photos"] = resolved_photos
    _atomic_write_json(preview_path, preview)
    return kit


def load_approved_style_kit(session_dir: Path | str) -> dict[str, Any] | None:
    """Load frozen `session/approved_style_kit.json` if present and approved, else `None`."""
    sdir = Path(session_dir)
    approved_path = sdir / "approved_style_kit.json"
    if not approved_path.is_file():
        return None
    kit = _load_json_safe(approved_path)
    if not kit or kit.get("approved") is not True:
        return None
    return kit


__all__ = [
    "MATH_SYMBOL_FALLBACK_FAMILIES",
    "STYLE_PREVIEW_SCHEMA",
    "analyze_style_ref_visual_dna",
    "enforce_polarity_guard",
    "ensure_math_symbol_font_fallbacks",
    "generate_unified_style_preview",
    "approve_style_kit",
    "load_approved_style_kit",
]
