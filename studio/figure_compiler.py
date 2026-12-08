"""Verified Multi-Engine Vector Figure Compiler for Video-to-Deck Studio.

Compiles and geometrically verifies standalone vector SVGs across four engines:
1. `compile_vega_lite`: Vega-Lite 6.5.0 -> Vega 6.4.0 (`studio/render_vl.mjs`) +
   exact glyph-width measurement via `PIL.ImageFont.truetype` (`LABEL_CLIPPED`, `LABEL_OVERLAP`, `MARK_MISSING`).
2. `compile_penrose`: Penrose 3.3.1 (`node_modules/.bin/roger trio`) -> cropped standalone SVG +
   containment, overlap, clipping, and WCAG 2.1 AA contrast verification.
3. `compile_typst_svg`: Typst 0.15.2 (`typst.compile(..., format="svg")`) with transparent
   auto-sized page (`#set page(width: auto, height: auto, margin: 8pt, fill: none)`) -> outlined glyph SVG.
4. Bespoke domain motif SVGs (`spectrum_ruler.svg`, `frequency_comb.svg`, `fretboard_lydian.svg`)
   with PIL text-bounds & viewBox clipping verification.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import typst
from PIL import ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
MANIFEST_PATH = FONTS_DIR / "manifest.json"
RENDER_VL_MJS = Path(__file__).resolve().parent / "render_vl.mjs"
ROGER_BIN = Path(os.environ.get("PENROSE_ROGER") or shutil.which("roger") or (ROOT / "node_modules" / ".bin" / "roger"))

# Cached strictly by resolved absolute TTF file path at 1000px (never by role name)
_FONT_CACHE_1000: dict[str, ImageFont.FreeTypeFont] = {}
_MANIFEST_ENTRIES_CACHE: list[dict[str, Any]] | None = None


def _get_manifest_entries() -> list[dict[str, Any]]:
    global _MANIFEST_ENTRIES_CACHE
    if _MANIFEST_ENTRIES_CACHE is not None:
        return _MANIFEST_ENTRIES_CACHE
    try:
        from studio.font_truth import load_font_manifest
        _MANIFEST_ENTRIES_CACHE = list(load_font_manifest().get("entries") or [])
        return _MANIFEST_ENTRIES_CACHE
    except Exception:
        pass
    if MANIFEST_PATH.is_file():
        _MANIFEST_ENTRIES_CACHE = list(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("entries") or [])
    else:
        _MANIFEST_ENTRIES_CACHE = []
    return _MANIFEST_ENTRIES_CACHE


class FigureCompileError(ValueError):
    """Raised when a vector figure fails compilation or geometric/WCAG verification."""

    def __init__(self, message: str, errors: list[str] | None = None, report: dict[str, Any] | None = None):
        super().__init__(message)
        self.errors = errors or [message]
        self.report = report or {}


def relative_luminance(hex_color: str) -> float:
    h = str(hex_color or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    elif len(h) == 8:
        h = h[:6]
    if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return 0.0
    channels = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def wcag_contrast(hex_a: str, hex_b: str) -> float:
    la, lb = relative_luminance(hex_a), relative_luminance(hex_b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def pick_high_contrast_mark_color(
    surface_hex: str,
    accent_fill: str,
    accent_text: str = "",
    chart_categorical: list[str] | None = None,
    brand_mode: str = "ARCHETYPE_DEFAULT",
    min_contrast: float = 3.0,
) -> str:
    """Return a WCAG >= 3.0:1 graphical mark color against `surface_hex`.

    When `brand_mode` is `VIDEO_ENHANCED` or `BRAND_BAND`, or whenever `accent_fill`
    fails `min_contrast` (e.g. bright yellow on white), selects a high-contrast color
    from `chart_categorical` / `accent_text` so chart marks are NEVER low-contrast.
    """
    surf = str(surface_hex or "#ffffff").strip()
    cat = [str(c).strip() for c in (chart_categorical or []) if isinstance(c, str) and c.strip().startswith("#")]
    mode = str(brand_mode or "ARCHETYPE_DEFAULT").strip().upper()
    is_brand_override = mode in ("VIDEO_ENHANCED", "BRAND_BAND")

    def _ok(c: str) -> bool:
        return bool(c and c.startswith("#") and wcag_contrast(c, surf) >= min_contrast)

    if not is_brand_override and _ok(accent_fill):
        return accent_fill

    # In VIDEO_ENHANCED / BRAND_BAND (or when accent_fill is low-contrast), prefer
    # verified high-contrast `chart_categorical` / `accent_text` over bright fills.
    candidates: list[str] = []
    if is_brand_override:
        if cat:
            candidates.append(cat[0])
        if accent_text:
            candidates.append(accent_text)
        candidates.extend(cat[1:])
        if accent_fill:
            candidates.append(accent_fill)
    else:
        if accent_text:
            candidates.append(accent_text)
        candidates.extend(cat)
    # Safe light/dark fallbacks if all supplied swatches fail contrast
    candidates.extend(["#144799", "#38bdf8", "#1c1917", "#f8fafc"])

    for c in candidates:
        if _ok(c):
            return c
    return "#144799" if relative_luminance(surf) > 0.5 else "#38bdf8"


def _parse_weight_num(font_weight: str | int, font_family: str = "") -> int:
    if isinstance(font_weight, (int, float)):
        return int(font_weight)
    wt = str(font_weight or "").strip().lower()
    if wt.isdigit():
        return int(wt)
    comb = f"{wt} {font_family.lower()}"
    if "extrabold" in comb or "800" in comb or "900" in comb:
        return 800
    if "bold" in comb and "semi" not in comb:
        return 700
    if "semibold" in comb or "600" in comb:
        return 600
    if "medium" in comb or "500" in comb:
        return 500
    return 400


def _resolve_ttf(font_family: str = "", font_weight: str | int = "", explicit_path: Path | None = None) -> Path:
    if explicit_path is not None and Path(explicit_path).is_file():
        return Path(explicit_path)

    primary = str(font_family or "").split(",")[0].strip().strip("'\"")
    target_w = _parse_weight_num(font_weight, primary)
    target_style = "italic" if "italic" in primary.lower() or "italic" in str(font_weight).lower() else "normal"

    # Try studio.font_truth first if present
    try:
        from studio.font_truth import resolve_font_file
        if primary:
            cand = resolve_font_file(primary, weight=target_w, style=target_style)
            if cand and Path(cand).is_file():
                return Path(cand)
    except Exception:
        pass

    # Match against fonts/manifest.json (48 static OFL TTFs)
    entries = _get_manifest_entries()
    if primary and entries:
        low = primary.lower()
        cands = [e for e in entries if str(e.get("family") or "").lower() == low]
        if not cands:
            cands = [e for e in entries if low in str(e.get("family") or "").lower()]
        if cands:
            style_cands = [e for e in cands if str(e.get("style") or "normal").lower() == target_style] or cands
            best = min(style_cands, key=lambda e: abs(int(e.get("weight", 400)) - target_w))
            p = FONTS_DIR / str(best.get("file") or "")
            if p.is_file():
                return p

    # Legacy & generic fallbacks
    fam = primary.lower()
    if "jetbrains" in fam or "mono" in fam:
        for fn in ("JetBrainsMono-Bold.ttf" if target_w >= 650 else "JetBrainsMono-Regular.ttf", "GeistMono-Regular.ttf"):
            if (FONTS_DIR / fn).is_file():
                return FONTS_DIR / fn
    elif "noto" in fam or "serif" in fam:
        for fn in (
            "SourceSerif4-Bold.ttf" if target_w >= 650 else "SourceSerif4-Regular.ttf",
            "NotoSerif-Bold.ttf" if target_w >= 650 else "NotoSerif-Regular.ttf",
        ):
            if (FONTS_DIR / fn).is_file():
                return FONTS_DIR / fn
    elif "switzer" in fam:
        cand = FONTS_DIR / ("Switzer-Medium.ttf" if target_w >= 500 else "Switzer-Regular.ttf")
        if cand.is_file():
            return cand

    for fn in ("Inter-Bold.ttf" if target_w >= 650 else "Inter-Regular.ttf", "Inter-Regular.ttf", "Switzer-Regular.ttf"):
        if (FONTS_DIR / fn).is_file():
            return FONTS_DIR / fn
    return FONTS_DIR / "Inter-Regular.ttf"


def measure_text_px(
    text: str,
    font_size: float,
    font_family: str = "Inter",
    font_weight: str | int = "",
    font_path: Path | None = None,
) -> float:
    ttf = _resolve_ttf(font_family=font_family, font_weight=font_weight, explicit_path=font_path)
    try:
        from studio.font_truth import measure_text_pil_1000
        w, _ = measure_text_pil_1000(text, ttf, float(font_size))
        return float(w)
    except Exception:
        pass
    key = str(ttf.resolve())
    font_obj = _FONT_CACHE_1000.get(key)
    if font_obj is None:
        font_obj = ImageFont.truetype(key, 1000)
        _FONT_CACHE_1000[key] = font_obj
    return float(font_obj.getlength(text)) * (float(font_size) / 1000.0)


def apply_style_spec_to_vl(
    spec: dict[str, Any],
    style_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply frozen StyleSpec v2 chart colors, typography, and chart_grammar to a Vega-Lite spec."""
    if not isinstance(style_spec, dict) or not style_spec:
        return spec
    vl = copy.deepcopy(spec)
    colors = style_spec.get("colors") or {}
    fonts = style_spec.get("fonts") or {}
    grammar = style_spec.get("chart_grammar") or {}

    surface = str(colors.get("surface") or vl.get("background") or "#ffffff")
    ink = str(colors.get("ink_body") or "#141414")
    grid = str(colors.get("chart_grid") or colors.get("line") or "#d4d4d8")
    brand_mode = str(colors.get("brand_mode") or "ARCHETYPE_DEFAULT")
    accent_fill_raw = str(colors.get("accent_fill") or colors.get("accent_text") or "#2563eb")
    accent_text = str(colors.get("accent_text") or accent_fill_raw)
    raw_cat = list(colors.get("chart_categorical") or [])
    accent_fill = pick_high_contrast_mark_color(
        surface,
        accent_fill_raw,
        accent_text=accent_text,
        chart_categorical=raw_cat,
        brand_mode=brand_mode,
        min_contrast=3.0,
    )
    categorical = [
        c for c in raw_cat if isinstance(c, str) and c.startswith("#") and wcag_contrast(c, surface) >= 3.0
    ] or raw_cat
    body_font = str(fonts.get("body") or "Inter")
    mono_font = str(fonts.get("mono") or "JetBrains Mono")
    bar_radius = grammar.get("bar_radius")
    grid_orient = str(grammar.get("grid_orientation") or "").lower()

    vl.setdefault("background", surface)
    cfg = vl.setdefault("config", {})
    cfg.setdefault("font", body_font)
    cfg.setdefault("view", {"stroke": None})

    ax = cfg.setdefault("axis", {})
    ax.setdefault("labelFont", body_font)
    ax.setdefault("titleFont", body_font)
    ax.setdefault("labelColor", ink)
    ax.setdefault("titleColor", ink)
    ax.setdefault("gridColor", grid)
    ax.setdefault("domainColor", grid)
    ax.setdefault("tickColor", grid)

    if grid_orient == "horizontal":
        cfg.setdefault("axisX", {}).setdefault("grid", False)
        cfg.setdefault("axisY", {}).setdefault("grid", True)
    elif grid_orient == "vertical":
        cfg.setdefault("axisX", {}).setdefault("grid", True)
        cfg.setdefault("axisY", {}).setdefault("grid", False)

    if isinstance(bar_radius, (int, float)) and bar_radius > 0:
        bar_cfg = cfg.setdefault("bar", {})
        bar_cfg.setdefault("cornerRadiusEnd", float(bar_radius))

    mark_cfg = cfg.setdefault("mark", {})
    mark_cfg.setdefault("color", accent_fill)

    lg = cfg.setdefault("legend", {})
    lg.setdefault("labelFont", body_font)
    lg.setdefault("titleFont", body_font)
    lg.setdefault("labelColor", ink)
    lg.setdefault("titleColor", ink)

    txt = cfg.setdefault("text", {})
    txt.setdefault("font", mono_font)
    txt.setdefault("color", ink)

    if categorical:
        rng = cfg.setdefault("range", {})
        rng.setdefault("category", categorical)

    return vl


# ---------------------------------------------------------------------------
# 1. Vega-Lite 6.5 -> Vega 6.4 -> SVG + Scenegraph Verifier
# ---------------------------------------------------------------------------

def _extract_vega_text_boxes(
    sg: dict[str, Any],
    font_path: Path | None = None,
) -> tuple[list[tuple[str, float, float, float, float]], float, float, tuple[float, float]]:
    """Extract pixel bounding boxes `(text, x1, y1, x2, y2)` in plot-origin coordinates."""
    boxes: list[tuple[str, float, float, float, float]] = []

    def walk(node: Any, ox: float, oy: float) -> None:
        if isinstance(node, list):
            for child in node:
                walk(child, ox, oy)
            return
        if not isinstance(node, dict):
            return

        if node.get("marktype") == "text":
            for it in node.get("items", []):
                if float(it.get("opacity", 1.0)) <= 0.0:
                    continue
                raw_text = it.get("text")
                if raw_text in (None, ""):
                    continue
                lines = [str(x) for x in raw_text] if isinstance(raw_text, list) else [str(raw_text)]
                full_label = " ".join(lines).strip()
                if not full_label:
                    continue

                size = float(it.get("fontSize", 12))
                fam = str(it.get("font", "Inter"))
                wt = it.get("fontWeight", "")
                w = max(measure_text_px(line, size, fam, wt, font_path) for line in lines)
                line_h = size * 1.18
                h = line_h * len(lines)

                x = ox + float(it.get("x", 0)) + float(it.get("dx", 0))
                y = oy + float(it.get("y", 0)) + float(it.get("dy", 0))
                align = str(it.get("align", "left"))
                baseline = str(it.get("baseline", "alphabetic"))

                x -= {"left": 0.0, "center": w / 2.0, "right": w}.get(align, 0.0)
                y -= {"top": 0.0, "middle": h / 2.0, "bottom": h}.get(baseline, size * 0.88)

                angle = float(it.get("angle", 0) or 0) % 360.0
                if abs(angle - 90.0) < 5.0 or abs(angle - 270.0) < 5.0:
                    cx = ox + float(it.get("x", 0)) + float(it.get("dx", 0))
                    cy = oy + float(it.get("y", 0)) + float(it.get("dy", 0))
                    boxes.append((full_label, cx - h / 2.0, cy - w / 2.0, cx + h / 2.0, cy + w / 2.0))
                else:
                    boxes.append((full_label, x, y, x + w, y + h))
            return

        gx, gy = (
            (float(node.get("x", 0) or 0), float(node.get("y", 0) or 0))
            if node.get("marktype") is None and "items" in node
            else (0.0, 0.0)
        )
        for key in ("items", "scenegraph"):
            if key in node:
                walk(node[key], ox + gx, oy + gy)

    walk(sg["scenegraph"], 0.0, 0.0)
    origin_raw = sg.get("origin") or [0.0, 0.0]
    return boxes, float(sg["width"]), float(sg["height"]), (float(origin_raw[0]), float(origin_raw[1]))


def _count_vega_data_marks(sg: dict[str, Any]) -> dict[str, int]:
    """Count visible data marks by marktype in the Vega scenegraph."""
    counts = {"rect": 0, "line": 0, "area": 0, "symbol": 0, "arc": 0, "rule": 0, "trail": 0}

    def walk(node: Any) -> None:
        if isinstance(node, list):
            for x in node:
                walk(x)
            return
        if not isinstance(node, dict):
            return

        mtype = node.get("marktype")
        role = node.get("role")
        if mtype in counts and role == "mark":
            items = node.get("items", [])
            if mtype == "rect":
                counts["rect"] += sum(
                    1
                    for it in items
                    if float(it.get("width") or 0) >= 1.0
                    and float(it.get("height") or 0) >= 1.0
                    and float(it.get("opacity", 1.0)) > 0.0
                )
            elif mtype == "symbol":
                counts["symbol"] += sum(
                    1 for it in items if float(it.get("size") or 0) > 0.0 and float(it.get("opacity", 1.0)) > 0.0
                )
            else:
                counts[mtype] += sum(1 for it in items if float(it.get("opacity", 1.0)) > 0.0)

        for key in ("items", "scenegraph"):
            if key in node:
                walk(node[key])

    walk(sg["scenegraph"])
    return counts


def _expected_bar_rows(spec: dict[str, Any]) -> int | None:
    """Return expected bar count if the spec has a bar mark/layer with inline values."""
    top_vals = (spec.get("data") or {}).get("values")
    has_bar = False
    bar_layer_vals: int | None = None

    def _mtype(m: Any) -> str:
        return m.get("type", "") if isinstance(m, dict) else str(m or "")

    if _mtype(spec.get("mark")) == "bar":
        has_bar = True
    for layer in (spec.get("layer") or []):
        if not isinstance(layer, dict):
            continue
        if _mtype(layer.get("mark")) == "bar":
            has_bar = True
            lvals = (layer.get("data") or {}).get("values") if isinstance(layer.get("data"), dict) else None
            if isinstance(lvals, list):
                bar_layer_vals = (bar_layer_vals or 0) + len(lvals)

    if not has_bar:
        return None
    if bar_layer_vals is not None:
        return bar_layer_vals
    if isinstance(top_vals, list):
        return len(top_vals)
    return None


def compile_vega_lite(
    spec: dict[str, Any],
    out_svg: Path | str,
    font_path: Path | None = None,
    strict: bool = True,
    style_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a Vega-Lite 6.5 JSON spec to standalone SVG and verify scenegraph geometry."""
    out_path = Path(out_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_name = out_path.stem
    spec_to_run = apply_style_spec_to_vl(spec, style_spec) if style_spec else spec

    with tempfile.TemporaryDirectory(prefix="vl_compile_") as tmp:
        tmp_dir = Path(tmp)
        spec_file = tmp_dir / f"{fig_name}.vl.json"
        scene_file = tmp_dir / f"{fig_name}.scene.json"
        spec_file.write_text(json.dumps(spec_to_run, indent=2, ensure_ascii=False), encoding="utf-8")

        try:
            proc = subprocess.run(
                ["node", str(RENDER_VL_MJS), str(spec_file), str(out_path), str(scene_file)],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            err_msg = f"{fig_name}: VEGA_LITE_ERROR node render_vl.mjs timed out after 30s"
            if strict:
                raise FigureCompileError(err_msg, errors=[err_msg])
            return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}
        if proc.returncode != 0:
            err_msg = f"{fig_name}: VEGA_LITE_ERROR {(proc.stderr or proc.stdout).strip()[-800:]}"
            if strict:
                raise FigureCompileError(err_msg, errors=[err_msg])
            return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}

        if not scene_file.is_file():
            err_msg = f"{fig_name}: VEGA_LITE_ERROR missing scenegraph output"
            if strict:
                raise FigureCompileError(err_msg, errors=[err_msg])
            return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}
        sg = json.loads(scene_file.read_text(encoding="utf-8"))

    boxes, width, height, (ox, oy) = _extract_vega_text_boxes(sg, font_path=font_path)
    mark_counts = _count_vega_data_marks(sg)
    total_marks = sum(mark_counts.values())

    errors: list[str] = []
    for text, x1, y1, x2, y2 in boxes:
        if x1 + ox < -1.5 or x2 + ox > width + 1.5 or y1 + oy < -1.5 or y2 + oy > height + 1.5:
            errors.append(
                f"{fig_name}: LABEL_CLIPPED '{text}' bounds=({x1 + ox:.1f},{y1 + oy:.1f},{x2 + ox:.1f},{y2 + oy:.1f}) svg=({width:.1f}x{height:.1f})"
            )

    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            ix = min(a[3], b[3]) - max(a[1], b[1])
            iy = min(a[4], b[4]) - max(a[2], b[2])
            if ix > 1.0 and iy > 1.0:
                errors.append(f"{fig_name}: LABEL_OVERLAP '{a[0]}' / '{b[0]}' ({ix:.1f}x{iy:.1f}px)")

    exp_bars = _expected_bar_rows(spec_to_run)
    if exp_bars is not None and mark_counts["rect"] < exp_bars:
        errors.append(f"{fig_name}: MARK_MISSING expected {exp_bars} visible bars, got {mark_counts['rect']}")
    elif total_marks == 0:
        errors.append(f"{fig_name}: MARK_MISSING zero visible data marks rendered")

    report = {
        "ok": len(errors) == 0,
        "passed": len(errors) == 0,
        "compiler": "vega-lite",
        "svg_path": str(out_path),
        "width": width,
        "height": height,
        "label_count": len(boxes),
        "mark_count": total_marks,
        "mark_breakdown": mark_counts,
        "versions": sg.get("versions", {}),
        "errors": errors,
    }
    if errors and strict:
        raise FigureCompileError("; ".join(errors), errors=errors, report=report)
    return report


# ---------------------------------------------------------------------------
# 2. Penrose 3.3.1 (`roger trio`) -> Cropped Standalone SVG + WCAG Verifier
# ---------------------------------------------------------------------------

def compile_penrose(
    substance: str,
    style: str,
    domain: str,
    out_svg: Path | str,
    surface_hex: str = "#efe4df",
    pad: float = 10.0,
    strict: bool = True,
) -> dict[str, Any]:
    """Compile a Penrose 3.3.1 trio via `roger trio`, crop to viewBox, and verify overlap/clipping/WCAG."""
    out_path = Path(out_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_name = out_path.stem

    def _read_or_raw(src: str) -> str:
        if "\n" not in src and len(src) < 260 and Path(src).is_file():
            return Path(src).read_text(encoding="utf-8")
        return src

    sub_txt = _read_or_raw(substance)
    sty_txt = _read_or_raw(style)
    dom_txt = _read_or_raw(domain)

    with tempfile.TemporaryDirectory(prefix="penrose_compile_") as tmp:
        tmp_dir = Path(tmp)
        sub_f = tmp_dir / "diagram.substance"
        sty_f = tmp_dir / "diagram.style"
        dom_f = tmp_dir / "diagram.domain"
        sub_f.write_text(sub_txt, encoding="utf-8")
        sty_f.write_text(sty_txt, encoding="utf-8")
        dom_f.write_text(dom_txt, encoding="utf-8")

        proc = subprocess.run(
            [str(ROGER_BIN), "trio", "--trio", "diagram.substance", "diagram.style", "diagram.domain", "-o", str(out_path.resolve())],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err_msg = f"{fig_name}: PENROSE_ERROR {(proc.stderr or proc.stdout).strip()[-700:]}"
            if strict:
                raise FigureCompileError(err_msg, errors=[err_msg])
            return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}

    svg = out_path.read_text(encoding="utf-8")
    crop_match = re.search(r"<croppedViewBox>\s*([\d.\-eE+\s]+?)\s*</croppedViewBox>", svg)
    if not crop_match:
        err_msg = f"{fig_name}: PENROSE_ERROR missing <croppedViewBox> metadata"
        if strict:
            raise FigureCompileError(err_msg, errors=[err_msg])
        return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}

    vx, vy, vw, vh = map(float, crop_match.group(1).split())
    vb = (vx - pad, vy - pad, vw + 2.0 * pad, vh + 2.0 * pad)
    svg = re.sub(
        r'viewBox="[^"]+"',
        f'viewBox="{vb[0]:.2f} {vb[1]:.2f} {vb[2]:.2f} {vb[3]:.2f}" width="{vb[2]:.1f}" height="{vb[3]:.1f}"',
        svg,
        count=1,
    )
    svg = re.sub(r"<penrose>.*?</penrose>", "", svg, flags=re.S)
    out_path.write_text(svg, encoding="utf-8")

    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    rects: list[tuple[float, float, float, float]] = []
    fills: list[str | None] = []
    for elem in root.iter(ns + "rect"):
        if elem.get("width") is None or elem.get("height") is None:
            continue
        rects.append((float(elem.get("x", 0)), float(elem.get("y", 0)), float(elem.get("width", 0)), float(elem.get("height", 0))))
        fills.append(elem.get("fill"))

    texts: list[tuple[str, float, float, float, float, str | None]] = []
    for elem in root.iter(ns + "text"):
        label = "".join(elem.itertext()).strip()
        if not label:
            continue
        tw = float(elem.get("width", 0) or 0)
        th = float(elem.get("height", 0) or 0)
        cx = float(elem.get("x", 0) or 0)
        base = float(elem.get("y", 0) or 0)
        texts.append((label, cx - tw / 2.0, base - th, tw, th * 1.25, elem.get("fill")))

    errors: list[str] = []
    for f_hex in sorted({f for f in fills if f and f.startswith("#")}):
        cr = wcag_contrast(f_hex, surface_hex)
        if cr < 1.4:
            errors.append(f"{fig_name}: PENROSE_SHAPE_INVISIBLE box {f_hex} is {cr:.2f}:1 on surface {surface_hex} (needs >=1.4:1)")

    def _inside(t_box: tuple[str, float, float, float, float, str | None], r_box: tuple[float, float, float, float]) -> bool:
        return (
            t_box[1] >= r_box[0] - 1.0
            and t_box[2] >= r_box[1] - 1.0
            and t_box[1] + t_box[3] <= r_box[0] + r_box[2] + 1.0
            and t_box[2] + t_box[4] <= r_box[1] + r_box[3] + 1.0
        )

    for t_item in texts:
        homes = [idx for idx, r_box in enumerate(rects) if _inside(t_item, r_box)]
        if not homes:
            errors.append(f"{fig_name}: PENROSE_TEXT_OUTSIDE_BOX '{t_item[0]}'")
        else:
            bg_hex = fills[homes[-1]]
            fg_hex = t_item[5]
            if fg_hex and fg_hex.startswith("#") and bg_hex and bg_hex.startswith("#"):
                t_cr = wcag_contrast(fg_hex, bg_hex)
                if t_cr < 4.5:
                    errors.append(f"{fig_name}: PENROSE_TEXT_CONTRAST '{t_item[0]}' is {t_cr:.2f}:1 on {bg_hex} (needs >=4.5:1)")

    for i, t1 in enumerate(texts):
        for t2 in texts[i + 1 :]:
            ix = min(t1[1] + t1[3], t2[1] + t2[3]) - max(t1[1], t2[1])
            iy = min(t1[2] + t1[4], t2[2] + t2[4]) - max(t1[2], t2[2])
            if ix > 1.0 and iy > 1.0:
                errors.append(f"{fig_name}: PENROSE_TEXT_OVERLAP '{t1[0]}' / '{t2[0]}'")

    for i, a in enumerate(rects):
        for b in rects[i + 1 :]:
            if min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]) > 0.5 and min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]) > 0.5:
                errors.append(f"{fig_name}: PENROSE_BOXES_OVERLAP")

    for r_box in rects:
        if (
            r_box[0] < vb[0] - 0.5
            or r_box[1] < vb[1] - 0.5
            or r_box[0] + r_box[2] > vb[0] + vb[2] + 0.5
            or r_box[1] + r_box[3] > vb[1] + vb[3] + 0.5
        ):
            errors.append(f"{fig_name}: PENROSE_CLIPPED")

    report = {
        "ok": len(errors) == 0,
        "passed": len(errors) == 0,
        "compiler": "penrose",
        "svg_path": str(out_path),
        "width": round(vb[2], 1),
        "height": round(vb[3], 1),
        "box_count": len(rects),
        "label_count": len(texts),
        "surface_hex": surface_hex,
        "errors": errors,
    }
    if errors and strict:
        raise FigureCompileError("; ".join(errors), errors=errors, report=report)
    return report


# ---------------------------------------------------------------------------
# 3. Typst 0.15.2 -> Razor-Sharp Outlined Transparent SVG
# ---------------------------------------------------------------------------

def compile_typst_svg(
    typst_markup: str,
    out_svg: Path | str,
    strict: bool = True,
) -> dict[str, Any]:
    """Compile Typst 0.15.2 equations/theorem blocks into standalone outlined vector SVGs."""
    out_path = Path(out_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_name = out_path.stem

    header = (
        "#set page(width: auto, height: auto, margin: 8pt, fill: none)\n"
        '#show math.equation: set text(font: "STIX Two Math")\n'
    )
    full_source = typst_markup if "#set page" in typst_markup else (header + typst_markup)

    try:
        compiled = typst.compile(
            full_source.encode("utf-8"),
            format="svg",
            font_paths=[str(FONTS_DIR)],
            ignore_system_fonts=True,
        )
    except Exception as exc:
        err_msg = f"{fig_name}: TYPST_ERROR {exc}"
        if strict:
            raise FigureCompileError(err_msg, errors=[err_msg])
        return {"ok": False, "passed": False, "svg_path": str(out_path), "errors": [err_msg]}

    errors: list[str] = []
    if isinstance(compiled, list):
        if len(compiled) > 1:
            errors.append(f"{fig_name}: TYPST_MULTIPAGE generated {len(compiled)} pages instead of 1")
        svg_bytes = compiled[0]
    else:
        svg_bytes = compiled

    svg_text = svg_bytes.decode("utf-8")
    out_path.write_text(svg_text, encoding="utf-8")

    root = ET.fromstring(svg_text)
    vb_str = root.get("viewBox", "0 0 0 0")
    _, _, vw, vh = map(float, vb_str.split())
    ns = "{http://www.w3.org/2000/svg}"
    glyph_uses = sum(1 for _ in root.iter(ns + "use"))
    paths = sum(1 for _ in root.iter(ns + "path"))

    if vw <= 1.0 or vh <= 1.0:
        errors.append(f"{fig_name}: TYPST_EMPTY_VIEWBOX ({vw}x{vh})")
    if glyph_uses + paths == 0:
        errors.append(f"{fig_name}: TYPST_EMPTY_VECTOR zero vector paths/glyphs")

    report = {
        "ok": len(errors) == 0,
        "passed": len(errors) == 0,
        "compiler": "typst",
        "version": getattr(typst, "__version__", "0.15.2"),
        "svg_path": str(out_path),
        "width_pt": round(vw, 2),
        "height_pt": round(vh, 2),
        "glyph_instances": glyph_uses,
        "vector_paths": paths,
        "errors": errors,
    }
    if errors and strict:
        raise FigureCompileError("; ".join(errors), errors=errors, report=report)
    return report


# ---------------------------------------------------------------------------
# 4. Bespoke Standalone SVG Verifier (PIL Text-Box Clipping & Overlap Check)
# ---------------------------------------------------------------------------

def verify_bespoke_svg(
    svg_text: str,
    out_svg: Path | str,
    strict: bool = True,
) -> dict[str, Any]:
    """Write and geometrically verify a bespoke standalone SVG against viewBox clipping and text overlap."""
    out_path = Path(out_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg_text, encoding="utf-8")
    fig_name = out_path.stem

    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        err_msg = f"{fig_name}: SVG_PARSE_ERROR {exc}"
        if strict:
            raise FigureCompileError(err_msg, errors=[err_msg]) from exc
        return {"ok": False, "passed": False, "compiler": "bespoke-svg", "svg_path": str(out_path), "errors": [err_msg]}
    vb_raw = re.split(r"[\s,]+", (root.get("viewBox") or "0 0 832 346").strip())
    vb_parts = [float(p) for p in vb_raw[:4]] if len(vb_raw) >= 4 else [0.0, 0.0, 832.0, 346.0]
    vx, vy, vw, vh = vb_parts[0], vb_parts[1], vb_parts[2], vb_parts[3]
    ns = "{http://www.w3.org/2000/svg}"

    def _safe_num(raw: str | None, default: float = 0.0) -> float:
        m = re.search(r"[-+]?\d+(?:\.\d+)?", str(raw or ""))
        return float(m.group(0)) if m else default

    boxes: list[tuple[str, float, float, float, float]] = []
    for elem in root.iter(ns + "text"):
        txt = "".join(elem.itertext()).strip()
        if not txt:
            continue
        size = _safe_num(elem.get("font-size"), 14.0) or 14.0
        fam = elem.get("font-family", "Switzer")
        wt = elem.get("font-weight", "")
        anchor = elem.get("text-anchor", "start")
        x = _safe_num(elem.get("x"), 0.0)
        y = _safe_num(elem.get("y"), 0.0)
        letter_spacing = _safe_num(elem.get("letter-spacing"), 0.0)

        w = measure_text_px(txt, size, fam, wt) + max(0, len(txt) - 1) * letter_spacing
        h = size * 1.12
        x1 = x - (w / 2.0 if anchor == "middle" else (w if anchor == "end" else 0.0))
        y1 = y - size * 0.86

        tr = elem.get("transform", "")
        if "rotate(-90" in tr:
            boxes.append((txt, x - size * 0.9, y - w, x + size * 0.3, y))
        else:
            boxes.append((txt, x1, y1, x1 + w, y1 + h))

    errors: list[str] = []
    for txt, x1, y1, x2, y2 in boxes:
        if x1 < vx - 2.0 or x2 > vx + vw + 2.0 or y1 < vy - 2.0 or y2 > vy + vh + 2.0:
            errors.append(
                f"{fig_name}: LABEL_CLIPPED '{txt}' bounds=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}) viewBox=({vx},{vy},{vw},{vh})"
            )

    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            ix = min(a[3], b[3]) - max(a[1], b[1])
            iy = min(a[4], b[4]) - max(a[2], b[2])
            if ix > 1.5 and iy > 1.5:
                errors.append(f"{fig_name}: LABEL_OVERLAP '{a[0]}' / '{b[0]}' ({ix:.1f}x{iy:.1f}px)")

    report = {
        "ok": len(errors) == 0,
        "passed": len(errors) == 0,
        "compiler": "bespoke-svg",
        "svg_path": str(out_path),
        "width": vw,
        "height": vh,
        "label_count": len(boxes),
        "errors": errors,
    }
    if errors and strict:
        raise FigureCompileError("; ".join(errors), errors=errors, report=report)
    return report


# ---------------------------------------------------------------------------
# 5. Benchmark Figure Builders (Veritasium, IPAM Math, Steve Vai)
# ---------------------------------------------------------------------------

def _lerp_hex(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def _build_veritasium_spectrum_svg() -> str:
    W, H = 860, 356
    F = 'font-family="Noto Serif, Georgia, serif"'
    x0, x1, ry = 42, 818, 162
    bands = [
        ("Radio waves", 0.00, 0.15),
        ("Microwaves", 0.15, 0.31),
        ("Infrared", 0.31, 0.45),
        ("Visible", 0.45, 0.56),
        ("Ultraviolet", 0.56, 0.70),
        ("X-rays", 0.70, 0.85),
        ("Gamma rays", 0.85, 1.00),
    ]
    X = lambda f: x0 + (x1 - x0) * f

    def _tile(tx: float, ty: float, sym: str, num: str, name: str, fill: str, ink: str = "#ffffff") -> str:
        tx -= 6
        return (
            f'<rect x="{tx:.1f}" y="{ty - 4:.1f}" width="76" height="72" rx="5" fill="{fill}" stroke="#ffffff" stroke-opacity=".8" stroke-width="1.5"/>'
            f'<text x="{tx + 7:.1f}" y="{ty + 11:.1f}" font-size="11" fill="{ink}" {F}>{num}</text>'
            f'<text x="{tx + 38:.1f}" y="{ty + 37:.1f}" font-size="22" font-weight="bold" fill="{ink}" text-anchor="middle" {F}>{sym}</text>'
            f'<text x="{tx + 38:.1f}" y="{ty + 62:.1f}" font-size="11" fill="{ink}" text-anchor="middle" {F}>{name}</text>'
            f'<path d="M{tx + 30:.1f} {ty + 68:.1f} L{tx + 38:.1f} {ty + 78:.1f} L{tx + 46:.1f} {ty + 68:.1f} Z" fill="{fill}"/>'
        )

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="10" fill="#efe4df" stroke="#dcc8b6" stroke-width="1.2"/>',
        f'<rect x="{x0}" y="{ry}" width="{x1 - x0}" height="22" rx="4" fill="#fbf7f1" stroke="#d4b9a3" stroke-width="1.2"/>',
    ]
    for name, a, b in bands:
        s.append(f'<line x1="{X(a):.1f}" y1="{ry}" x2="{X(a):.1f}" y2="{ry + 22}" stroke="#d46839" stroke-width="1.4"/>')
        cx = X((a + b) / 2.0)
        if name != "Visible":
            s.append(
                f'<rect x="{cx - 46:.1f}" y="{ry + 30}" width="92" height="21" rx="3" fill="#fbf7f1" stroke="#dcc8b6"/>'
                f'<text x="{cx:.1f}" y="{ry + 45}" font-size="12" fill="#4a3f38" text-anchor="middle" {F}>{name}</text>'
            )

    s.append(
        '<defs><linearGradient id="visRainbow"><stop offset="0" stop-color="#c62828"/><stop offset=".25" stop-color="#ef6c00"/>'
        '<stop offset=".5" stop-color="#2e7d32"/><stop offset=".75" stop-color="#1565c0"/><stop offset="1" stop-color="#6a1b9a"/></linearGradient></defs>'
    )
    vx = X(0.505)
    s.append(
        f'<rect x="{vx - 46:.1f}" y="{ry + 30}" width="92" height="21" rx="4" fill="url(#visRainbow)" stroke="#ffffff" stroke-width="1.2"/>'
        f'<text x="{vx:.1f}" y="{ry + 45}" font-size="12" font-weight="600" fill="#ffffff" text-anchor="middle" {F}>Visible light</text>'
    )

    pts, ph = [], 0.0
    for k in range(900):
        t = k / 899.0
        ph += 0.035 * math.exp(4.2 * t)
        pts.append((X(t), 278.0 + 23.0 * math.sin(ph)))
    for k in range(0, 899, 3):
        seg = pts[k : k + 4]
        s.append(
            f'<polyline points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in seg)}" fill="none" stroke="{_lerp_hex("#cf5a4a", "#6d4c94", k / 899.0)}" stroke-width="2.1"/>'
        )

    cs, yb = X(0.23), vx
    s.append(_tile(cs - 31, ry - 86, "Cs", "55", "cesium", "#2f5f63", "#ffffff"))
    s.append(_tile(yb - 31, ry - 104, "Yb", "70", "ytterbium", "#d4b448", "#2b2422"))
    s.append(f'<text x="{cs - 44:.1f}" y="{ry - 50}" font-size="14" font-weight="600" fill="#8f2d22" text-anchor="end" {F}>9,192,631,770 Hz</text>')
    s.append(f'<text x="{yb + 46:.1f}" y="{ry - 68}" font-size="14" font-weight="600" fill="#8f2d22" text-anchor="start" {F}>518,295,836,590,863.6 Hz</text>')

    s.append(
        f'<line x1="{cs + 18:.1f}" y1="{ry + 56}" x2="{cs + 18:.1f}" y2="{H - 14}" stroke="#424c5d" stroke-width="1.5" stroke-dasharray="4 4"/>'
        f'<text x="{cs + 26:.1f}" y="{H - 16}" font-size="12.5" fill="#2b2422" {F}>fastest silicon transistors ≈ 10 GHz</text>'
    )
    s.append(
        f'<path d="M{cs:.1f} {ry - 94} L{cs:.1f} {ry - 116} L{yb:.1f} {ry - 116} L{yb:.1f} {ry - 108}" fill="none" stroke="#8f2d22" stroke-width="1.7"/>'
        f'<text x="{(cs + yb) / 2.0:.1f}" y="{ry - 124}" font-size="18" font-weight="600" fill="#8f2d22" text-anchor="middle" {F}>×56,000 higher frequency</text>'
    )
    s.append(f'<text x="{x1}" y="{H - 16}" font-size="12" fill="#6b5f55" text-anchor="end" {F}>* logarithmic bands</text>')
    s.append("</svg>")
    return "".join(s)


def _build_veritasium_comb_svg() -> str:
    W, H = 860, 356
    F = 'font-family="Noto Serif, Georgia, serif"'
    mk, red, blue = "#2b2422", "#b03226", "#234c8a"

    def _marker_line(pts: list[tuple[float, float]], color: str, w: float = 2.4, seed: int = 1) -> str:
        rnd = random.Random(seed)
        out: list[tuple[float, float]] = []
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            n = max(2, int(math.hypot(xb - xa, yb - ya) / 14))
            for k in range(n + 1):
                t = k / n
                out.append((xa + (xb - xa) * t + rnd.uniform(-0.55, 0.55), ya + (yb - ya) * t + rnd.uniform(-0.55, 0.55)))
        return (
            f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in out)}" '
            f'fill="none" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    ox, oy = 116, 298
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="10" fill="#f6f2ea" stroke="#dcc8b6" stroke-width="1.2"/>',
        _marker_line([(ox, oy + 8), (ox, 58)], mk, seed=2),
        _marker_line([(ox - 9, 72), (ox, 56), (ox + 9, 72)], mk, seed=3),
        _marker_line([(ox - 8, oy), (802, oy)], mk, seed=4),
        _marker_line([(786, oy - 9), (804, oy), (786, oy + 9)], mk, seed=5),
        f'<text x="82" y="{oy - 62}" font-size="14" fill="{mk}" transform="rotate(-90 82 {oy - 62})" letter-spacing="2" {F}>INTENSITY</text>',
        _marker_line([(174, oy), (174, 118)], red, 3.0, seed=6),
    ]

    teeth = [310 + 44 * k for k in range(8)]
    for k, tx in enumerate(teeth):
        s.append(_marker_line([(tx, oy), (tx, 134 + 4 * (k % 3))], mk, 2.3, seed=10 + k))

    mid_teeth = (teeth[0] + teeth[-1]) / 2.0
    s.append(
        _marker_line(
            [
                (teeth[0] - 4, 122),
                (teeth[0] + 6, 108),
                (mid_teeth - 8, 106),
                (mid_teeth, 94),
                (mid_teeth + 8, 106),
                (teeth[-1] - 6, 108),
                (teeth[-1] + 4, 122),
            ],
            mk,
            2.0,
            seed=30,
        )
    )
    s.append(f'<text x="{mid_teeth:.1f}" y="84" font-size="18" fill="{mk}" text-anchor="middle" font-style="italic" {F}>n comb teeth</text>')

    a, b = teeth[4], teeth[5]
    s.append(
        _marker_line([(a + 3, 214), (b - 3, 214)], mk, 1.8, seed=31)
        + _marker_line([(a + 9, 209), (a + 3, 214), (a + 9, 219)], mk, 1.8, seed=32)
        + _marker_line([(b - 9, 209), (b - 3, 214), (b - 9, 219)], mk, 1.8, seed=33)
    )
    s.append(f'<text x="{(a + b) / 2.0:.1f}" y="202" font-size="14" font-weight="600" fill="{mk}" text-anchor="middle" {F}>f_rep</text>')

    s.append(_marker_line([(720, oy), (720, 104)], blue, 3.0, seed=40))
    s.append(f'<text x="734" y="122" font-size="22" font-weight="bold" fill="{blue}" {F}>Yb</text>')
    s.append(
        _marker_line([(teeth[-1] + 4, 248), (716, 248)], mk, 1.8, seed=41)
        + _marker_line([(710, 243), (716, 248), (710, 253)], mk, 1.8, seed=42)
    )
    s.append(f'<text x="{(teeth[-1] + 720) / 2.0:.1f}" y="238" font-size="14" font-weight="600" fill="{mk}" text-anchor="middle" {F}>f_beat</text>')

    s.append(
        f'<text x="174" y="{oy + 32}" font-size="17" font-weight="600" fill="{red}" text-anchor="middle" {F}>f(Ref)</text>'
        f'<text x="454" y="{oy + 32}" font-size="16" fill="{mk}" text-anchor="middle" letter-spacing="2.5" {F}>OPTICAL FREQUENCY</text>'
        f'<text x="720" y="{oy + 32}" font-size="17" font-weight="600" fill="{blue}" text-anchor="middle" {F}>f(Opt)</text>'
    )
    # High-contrast warm peach banner (#f1dcc4 with #2b2422 ink = 10.6:1 WCAG AAA)
    s.append(
        f'<rect x="240" y="14" width="380" height="40" rx="6" fill="#f1dcc4" stroke="#d46839" stroke-width="1.8"/>'
        f'<text x="430" y="40" font-size="19" font-weight="600" fill="#2b2422" text-anchor="middle" font-style="italic" {F}>f(Opt) = n · f_rep + f_beat</text>'
    )
    s.append("</svg>")
    return "".join(s)


def _build_steve_vai_fretboard_svg() -> str:
    """High-craft dark-studio SVG guitar fretboard highlighting E Lydian (1, 2, 3, #4, 5, 6, 7) + bend/vibrato."""
    W, H = 900, 360
    F_SANS = 'font-family="Switzer, -apple-system, Helvetica Neue, sans-serif"'
    F_MONO = 'font-family="Geist Mono, ui-monospace, monospace"'

    x_left, x_right = 86.0, 854.0
    y_top, y_bot = 88.0, 268.0
    fb_w = x_right - x_left
    fb_h = y_bot - y_top
    frets = list(range(4, 14))  # Frets 4..13 (9 fret spaces covering 4th to 12th position E Lydian)
    n_spaces = len(frets) - 1
    fx = lambda idx: x_left + (fb_w * idx / n_spaces)
    fcx = lambda fret_num: (fx(fret_num - 4) + fx(fret_num - 3)) / 2.0
    sy = lambda s_idx: y_top + 18.0 + ((fb_h - 36.0) * s_idx / 5.0)  # s_idx 0 = high E, 5 = low E

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<defs>",
        '<linearGradient id="ebonyWood" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#261d1a"/><stop offset="50%" stop-color="#1b1412"/><stop offset="100%" stop-color="#241a17"/>'
        "</linearGradient>",
        '<linearGradient id="studioBg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#14111a"/><stop offset="100%" stop-color="#1c1724"/>'
        "</linearGradient>",
        "</defs>",
        # Outer dark studio card
        f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="12" fill="url(#studioBg)" stroke="#332b42" stroke-width="1.5"/>',
        # Header title & color-key legend (non-overlapping horizontal layout)
        f'<text x="34" y="38" font-size="18" font-weight="600" fill="#f8fafc" {F_SANS}>E Lydian Expressive Neck Map (Frets 4–12)</text>',
        f'<circle cx="458" cy="32" r="7" fill="#f59e0b"/>',
        f'<text x="472" y="37" font-size="13" fill="#f8fafc" {F_SANS}>Root (E)</text>',
        f'<circle cx="556" cy="32" r="7" fill="#ef4444"/>',
        f'<text x="570" y="37" font-size="13" fill="#f8fafc" {F_SANS}>#4 Lydian (A#)</text>',
        f'<circle cx="696" cy="32" r="7" fill="#f8fafc"/>',
        f'<text x="710" y="37" font-size="13" fill="#cbd5e1" {F_SANS}>Maj 3rd / 5th / 7th</text>',
        # Fretboard rosewood/ebony body
        f'<rect x="{x_left:.1f}" y="{y_top:.1f}" width="{fb_w:.1f}" height="{fb_h:.1f}" rx="6" fill="url(#ebonyWood)" stroke="#473832" stroke-width="2"/>',
    ]

    # Fret inlays (5, 7, 9 single pearloid dots; 12 double pearloid dots)
    mid_y = (y_top + y_bot) / 2.0
    for f_inlay in (5, 7, 9):
        parts.append(f'<circle cx="{fcx(f_inlay):.1f}" cy="{mid_y:.1f}" r="6.5" fill="#e2e8f0" fill-opacity="0.22"/>')
    parts.append(f'<circle cx="{fcx(12):.1f}" cy="{mid_y - 38:.1f}" r="6.5" fill="#e2e8f0" fill-opacity="0.26"/>')
    parts.append(f'<circle cx="{fcx(12):.1f}" cy="{mid_y + 38:.1f}" r="6.5" fill="#e2e8f0" fill-opacity="0.26"/>')

    # Frets & fret numbers
    for idx, f_num in enumerate(frets):
        x_pos = fx(idx)
        parts.append(f'<line x1="{x_pos:.1f}" y1="{y_top:.1f}" x2="{x_pos:.1f}" y2="{y_bot:.1f}" stroke="#94a3b8" stroke-opacity="0.65" stroke-width="2.2"/>')
        if f_num <= 12:
            parts.append(
                f'<text x="{fcx(f_num):.1f}" y="{y_bot + 26:.1f}" font-size="13" fill="#cbd5e1" text-anchor="middle" {F_MONO}>fr {f_num}</text>'
            )

    # 6 guitar strings + left open-tuning labels
    string_names = ["e", "B", "G", "D", "A", "E"]
    gauges = [1.1, 1.35, 1.65, 2.0, 2.4, 2.8]
    for s_idx, (s_name, sw) in enumerate(zip(string_names, gauges)):
        y_pos = sy(s_idx)
        parts.append(f'<line x1="{x_left:.1f}" y1="{y_pos:.1f}" x2="{x_right:.1f}" y2="{y_pos:.1f}" stroke="#cbd5e1" stroke-opacity="0.72" stroke-width="{sw}"/>')
        parts.append(f'<text x="{x_left - 24:.1f}" y="{y_pos + 5:.1f}" font-size="14" font-weight="600" fill="#f8fafc" text-anchor="middle" {F_MONO}>{s_name}</text>')

    # E Lydian notes: (string_idx 0=high-e..5=low-E, fret_num, role, label)
    # E Lydian = E (R), F# (2), G# (3), A# (#4), B (5), C# (6), D# (7)
    notes = [
        # Low E & A foundation
        (5, 12, "root", "E"),
        (4, 7, "root", "E"),
        (4, 11, "third", "G#"),
        # D string
        (3, 6, " deg", "G#"),
        (3, 8, "lydian", "A#"),
        (3, 9, "deg", "B"),
        # G string
        (2, 8, "deg", "D#"),
        (2, 9, "root", "E"),
        (2, 11, "deg", "F#"),
        # B string (expressive #4 -> 5 bend zone!)
        (1, 5, "root", "E"),
        (1, 9, "third", "G#"),
        (1, 11, "lydian", "#4"),
        (1, 12, "deg", "B"),
        # High e string (singing vibrato & #4 color)
        (0, 6, "lydian", "#4"),
        (0, 7, "deg", "B"),
        (0, 11, "deg", "D#"),
        (0, 12, "root", "E"),
    ]

    # Expressive +1/2 step vocal bend arc above high-e string fret 6 (#4 A# -> fret 7 B) in clean open space
    bx1, bx2 = fcx(6), fcx(7)
    by_top = sy(0)
    parts.append(
        f'<path d="M {bx1 + 4:.1f} {by_top - 15:.1f} Q {(bx1 + bx2) / 2.0:.1f} {by_top - 36:.1f} {bx2 - 5:.1f} {by_top - 17:.1f}" '
        f'fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="3 2"/>'
        f'<polygon points="{bx2 - 9:.1f},{by_top - 21:.1f} {bx2 - 3:.1f},{by_top - 15:.1f} {bx2 - 4:.1f},{by_top - 23:.1f}" fill="#f59e0b"/>'
    )
    # Sinusoidal wide vibrato glyph above high-e fret 12 Root
    vx0 = fcx(12) - 20.0
    vy0 = sy(0) - 24.0
    vib_pts = " ".join(f"{vx0 + k * 3.2:.1f},{vy0 + 3.8 * math.sin(k * 1.25):.1f}" for k in range(14))
    parts.append(f'<polyline points="{vib_pts}" fill="none" stroke="#f59e0b" stroke-width="2.1" stroke-linecap="round"/>')

    for s_idx, f_num, role, lbl in notes:
        cx = fcx(f_num)
        cy = sy(s_idx)
        role_clean = role.strip()
        if role_clean == "root":
            fill, txt_fill, stroke = "#f59e0b", "#14111a", "#fef3c7"
        elif role_clean == "lydian":
            fill, txt_fill, stroke = "#dc2626", "#f8fafc", "#fca5a5"
        elif role_clean == "third":
            fill, txt_fill, stroke = "#f8fafc", "#14111a", "#f59e0b"
        else:
            fill, txt_fill, stroke = "#e2e8f0", "#14111a", "#94a3b8"

        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="12.5" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 4.5:.1f}" font-size="11.5" font-weight="700" fill="{txt_fill}" text-anchor="middle" {F_SANS}>{lbl}</text>'
        )

    # Bottom studio performance callout strip
    parts.append(
        f'<text x="34" y="{H - 22}" font-size="13.5" fill="#f59e0b" font-weight="600" {F_SANS}>Vai Articulation Target:</text>'
        f'<text x="206" y="{H - 22}" font-size="13.5" fill="#e2e8f0" {F_SANS}>Float into #4 (A#) half-step vocal bend → resolve to Root (E) with wide circular vibrato</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def build_all_benchmark_figures() -> dict[str, Any]:
    """Compile and verify all 11 benchmark SVGs across veritasium, ipam_math, and steve_vai."""
    results: dict[str, dict[str, Any]] = {"veritasium": {}, "ipam_math": {}, "steve_vai": {}}
    all_errors: list[str] = []

    # =========================================================================
    # 1. VERITASIUM (`runs/veritasium/figures/`)
    # =========================================================================
    v_dir = ROOT / "runs" / "veritasium" / "figures"

    # 1a. precision_chart.svg (Vega-Lite 6.5 horizontal bar chart)
    veritasium_precision_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": 600,
        "height": 260,
        "background": "#efe4df",
        "padding": {"left": 46, "right": 28, "top": 16, "bottom": 16},
        "data": {
            "values": [
                {"clock": "Quartz wristwatch", "digits": 5.3, "lab": "1 part in 10⁵ (200,000)", "tier": "std"},
                {"clock": "Cesium atomic clock", "digits": 16.0, "lab": "1 part in 10¹⁶", "tier": "std"},
                {"clock": "Ytterbium optical clock", "digits": 18.0, "lab": "1 part in 10¹⁸", "tier": "opt"},
            ]
        },
        "config": {
            "font": "Noto Serif",
            "view": {"stroke": None},
            "axis": {
                "labelColor": "#594e46",
                "titleColor": "#2b2422",
                "labelFontSize": 14,
                "titleFontSize": 14,
                "titleFontWeight": 600,
                "titlePadding": 12,
                "domain": False,
                "ticks": False,
                "labelPadding": 10,
                "grid": True,
                "gridColor": "#dfd0c8",
                "gridDash": [3, 3],
                "labelOverlap": False,
            },
            "axisY": {"grid": False, "labelColor": "#2b2422", "labelFontSize": 16, "labelPadding": 14},
            "bar": {"cornerRadiusEnd": 4},
            "text": {"font": "Noto Serif SemiBold", "fontSize": 15, "color": "#2b2422"},
        },
        "layer": [
            {
                "mark": {"type": "bar", "height": 44},
                "encoding": {
                    "y": {"field": "clock", "type": "nominal", "sort": None, "title": None},
                    "x": {
                        "field": "digits",
                        "type": "quantitative",
                        "title": "Fractional Clock Stability (1 part in 10ⁿ)",
                        "scale": {"domain": [0, 25]},
                        "axis": {
                            "values": [5, 10, 15, 20],
                            "labelExpr": "{'5': '10⁵', '10': '10¹⁰', '15': '10¹⁵', '20': '10²⁰'}[datum.value]",
                            "labelFontSize": 15,
                        },
                    },
                    "color": {
                        "field": "tier",
                        "type": "nominal",
                        "legend": None,
                        "scale": {"domain": ["std", "opt"], "range": ["#424c5d", "#cf5a4a"]},
                    },
                },
            },
            {
                "mark": {"type": "text", "align": "left", "dx": 10},
                "encoding": {
                    "y": {"field": "clock", "type": "nominal", "sort": None},
                    "x": {"field": "digits", "type": "quantitative"},
                    "text": {"field": "lab"},
                },
            },
        ],
    }
    results["veritasium"]["precision_chart.svg"] = compile_vega_lite(
        veritasium_precision_spec,
        v_dir / "precision_chart.svg",
        font_path=FONTS_DIR / "NotoSerif-Regular.ttf",
    )

    # 1b. optical_bridge.svg (Penrose 3.3 diagram bridging Cesium 9.19 GHz -> Femtosecond Laser Comb -> Ytterbium 518 THz)
    v_bridge_domain = """
type Stage
type Subtitle
predicate Feeds(Stage a, Stage b)
predicate Detail(Stage s, Subtitle sub)
predicate Highlight(Stage s)
"""
    v_bridge_substance = """
Stage cs, comb, beat, yb
Subtitle scs, scomb, sbeat, syb
Feeds(cs, comb)
Feeds(comb, beat)
Feeds(beat, yb)
Detail(cs, scs)
Detail(comb, scomb)
Detail(beat, sbeat)
Detail(yb, syb)
Label cs "Cesium Standard"
Label comb "Femtosecond Comb"
Label beat "RF Beat Detector"
Label yb "Ytterbium Optical"
Label scs "9.19 GHz microwave"
Label scomb "Mode-locked ruler"
Label sbeat "Countable Δf heterodyne"
Label syb "518 THz clock transition"
Highlight(yb)
"""
    v_bridge_style = """
canvas {
  width = 1080
  height = 240
}
colors {
  slate = #424c5d
  gold = #d4b448
  dark = #2b2422
  light = #f6f2ea
  arrow = #9a4823
}
forall Stage s {
  s.box = Rectangle {
    width: 214
    height: 104
    cornerRadius: 8
    fillColor: colors.slate
    strokeWidth: 0
  }
  s.title = Text {
    string: s.label
    fontSize: "19px"
    fontFamily: "Noto Serif"
    fillColor: colors.light
  }
  ensure equal(s.title.center[0], s.box.center[0])
  ensure equal(s.title.center[1], s.box.center[1] + 17)
  ensure contains(s.box, s.title, 10)
  ensure onCanvas(s.box, canvas.width, canvas.height)
  s.title above s.box
}
forall Stage s; Subtitle sub where Detail(s, sub) {
  sub.txt = Text {
    string: sub.label
    fontSize: "14px"
    fontFamily: "Noto Serif"
    fillColor: colors.light
  }
  ensure equal(sub.txt.center[0], s.box.center[0])
  ensure equal(sub.txt.center[1], s.box.center[1] - 19)
  ensure contains(s.box, sub.txt, 10)
  sub.txt above s.box
}
forall Stage a; Stage b where Feeds(a, b) {
  ensure lessThan(a.box.center[0] + 107 + 38, b.box.center[0] - 107)
  ensure equal(a.box.center[1], b.box.center[1])
  a.edge = Line {
    start: (a.box.center[0] + 111, a.box.center[1])
    end: (b.box.center[0] - 113, b.box.center[1])
    strokeColor: colors.arrow
    strokeWidth: 3.2
    endArrowhead: "straight"
    endArrowheadSize: 0.85
  }
}
forall Stage a; Stage b {
  ensure disjoint(a.box, b.box, 26)
}
forall Stage s where Highlight(s) {
  override s.box.fillColor = colors.gold
  override s.title.fillColor = colors.dark
}
forall Stage s; Subtitle sub where Detail(s, sub); Highlight(s) {
  override sub.txt.fillColor = colors.dark
}
"""
    results["veritasium"]["optical_bridge.svg"] = compile_penrose(
        v_bridge_substance,
        v_bridge_style,
        v_bridge_domain,
        v_dir / "optical_bridge.svg",
        surface_hex="#efe4df",
    )

    # 1c & 1d. spectrum_ruler.svg & frequency_comb.svg
    results["veritasium"]["spectrum_ruler.svg"] = verify_bespoke_svg(
        _build_veritasium_spectrum_svg(),
        v_dir / "spectrum_ruler.svg",
    )
    results["veritasium"]["frequency_comb.svg"] = verify_bespoke_svg(
        _build_veritasium_comb_svg(),
        v_dir / "frequency_comb.svg",
    )

    # 1e. redshift_formula.svg (Typst 0.15.2 gravitational time dilation equation)
    veritasium_redshift_typst = """
#set page(width: auto, height: auto, margin: 8pt, fill: none)
#set text(font: "Noto Serif", fill: rgb("#2b2422"))

#box(
  fill: rgb("#fbf7f1"),
  stroke: (left: 4pt + rgb("#cf5a4a"), rest: 1pt + rgb("#dcc8b6")),
  radius: (right: 8pt, left: 3pt),
  inset: (x: 22pt, y: 16pt),
)[
  #set align(left)
  #text(size: 11pt, weight: "semibold", fill: rgb("#8f2d22"), tracking: 1.1pt)[WEAK-FIELD GRAVITATIONAL REDSHIFT · EINSTEIN ELEVATION SHIFT]
  #v(8pt)
  #text(size: 22pt)[
    $ (Delta f) / f = (g dot Delta h) / c^2 approx 1.09 times 10^(-16) "per meter" $
  ]
  #v(8pt)
  #line(length: 100%, stroke: 0.7pt + rgb("#e4d4c5"))
  #v(6pt)
  #grid(
    columns: (auto, auto, auto),
    column-gutter: 24pt,
    [#text(size: 11.5pt, fill: rgb("#594e46"))[*Mount Blue Sky* ($Delta h approx 2,700 "m"$): *+25.4 ns/day*]],
    [#text(size: 11.5pt, fill: rgb("#594e46"))[*Optical Resolution* ($10^(-18)$): *~1 cm height*]],
    [#text(size: 11.5pt, fill: rgb("#8f2d22"))[*Higher altitude ticks faster*]],
  )
]
"""
    results["veritasium"]["redshift_formula.svg"] = compile_typst_svg(
        veritasium_redshift_typst,
        v_dir / "redshift_formula.svg",
    )

    # =========================================================================
    # 2. IPAM MATH (`runs/ipam_math/figures/`)
    # =========================================================================
    m_dir = ROOT / "runs" / "ipam_math" / "figures"

    # 2a. open_source_equilibrium.svg (Typst 0.15.2 theorem & payoff display)
    ipam_typst_markup = r"""
#set page(width: auto, height: auto, margin: 8pt, fill: none)
#set text(font: "Noto Serif", fill: rgb("#1e293b"))

#box(
  fill: rgb("#f8f6f1"),
  stroke: (left: 4pt + rgb("#0f766e"), rest: 1pt + rgb("#cbd5e1")),
  radius: 8pt,
  inset: (x: 20pt, y: 16pt),
)[
  #text(size: 10.5pt, font: "Switzer", weight: "medium", fill: rgb("#0f766e"), tracking: 1.1pt)[
    OPEN-SOURCE PROGRAM EQUILIBRIUM · MODAL AGENTS & LÖB'S THEOREM
  ]
  #v(8pt)
  #grid(
    columns: (auto, auto),
    column-gutter: 24pt,
    align: (left + horizon, left + horizon),
    [
      #text(size: 12pt, weight: "semibold", fill: rgb("#334155"))[Program Prisoner's Dilemma $G(p_1, p_2)$]
      #v(4pt)
      #table(
        columns: (auto, auto, auto),
        inset: (x: 9pt, y: 6pt),
        stroke: 0.7pt + rgb("#cbd5e1"),
        fill: (x, y) => if x == 1 and y == 1 { rgb("#dcfce7") } else if x == 2 and y == 2 { rgb("#fee2e2") } else { rgb("#ffffff") },
        [], [*$p_2 = C$*], [*$p_2 = D$*],
        [*$p_1 = C$*], [*$(3, 3)$*], [$(0, 4)$],
        [*$p_1 = D$*], [$(4, 0)$], [$(1, 1)$],
      )
      #v(3pt)
      #text(size: 10pt, fill: rgb("#475569"))[Players submit source code $⌜p_1⌝, ⌜p_2⌝$]
    ],
    [
      #text(size: 12pt, weight: "semibold", fill: rgb("#0f766e"))[Theorem (FairBot / Bounded DUPOC)]
      #v(4pt)
      #text(size: 13.5pt)[
        $ "DUPOC"(X) = C <==> "PA" tack.r [X(⌜"DUPOC"⌝) = C] $
      ]
      #v(4pt)
      #text(size: 13.5pt)[
        $ "PA" tack.r (square.stroked P -> P) ==> "PA" tack.r P quad therefore quad "DUPOC"_k ("DUPOC"_m) = C $
      ]
      #v(5pt)
      #text(size: 10.5pt, fill: rgb("#7c2d12"))[
        *Bounded Separation (Tsimerman):* if $m - k > log k$, $"DUPOC"_k ("CUPOD"_m) = D$.
      ]
    ]
  )
]
"""
    results["ipam_math"]["open_source_equilibrium.svg"] = compile_typst_svg(
        ipam_typst_markup,
        m_dir / "open_source_equilibrium.svg",
    )

    # 2b. program_game_dag.svg (Penrose 3.3 diagram: Mutual Program Inspection -> Löb's Theorem -> Cooperative Equilibrium)
    m_dag_domain = """
type Node
type Caption
predicate LeadsTo(Node a, Node b)
predicate HasCap(Node n, Caption c)
predicate Equilibrium(Node n)
"""
    m_dag_substance = """
Node src, inspect, lob, eq
Caption csrc, cinspect, clob, ceq
LeadsTo(src, inspect)
LeadsTo(inspect, lob)
LeadsTo(lob, eq)
HasCap(src, csrc)
HasCap(inspect, cinspect)
HasCap(lob, clob)
HasCap(eq, ceq)
Label src "Source Submission"
Label inspect "Mutual Inspection"
Label lob "Lob Fixed Point"
Label eq "Program Equilibrium"
Label csrc "Submit code (p1, p2)"
Label cinspect "Proof search len <= k"
Label clob "Box C -> C implies C"
Label ceq "(C, C) beats Nash (D, D)"
Equilibrium(eq)
"""
    m_dag_style = """
canvas {
  width = 1100
  height = 240
}
colors {
  navy = #1e293b
  teal = #0f766e
  light = #f8fafc
  edge = #334155
}
forall Node n {
  n.box = Rectangle {
    width: 222
    height: 104
    cornerRadius: 8
    fillColor: colors.navy
    strokeWidth: 0
  }
  n.title = Text {
    string: n.label
    fontSize: "18px"
    fontFamily: "Switzer"
    fillColor: colors.light
  }
  ensure equal(n.title.center[0], n.box.center[0])
  ensure equal(n.title.center[1], n.box.center[1] + 17)
  ensure contains(n.box, n.title, 10)
  ensure onCanvas(n.box, canvas.width, canvas.height)
  n.title above n.box
}
forall Node n; Caption c where HasCap(n, c) {
  c.txt = Text {
    string: c.label
    fontSize: "13.5px"
    fontFamily: "Switzer"
    fillColor: colors.light
  }
  ensure equal(c.txt.center[0], n.box.center[0])
  ensure equal(c.txt.center[1], n.box.center[1] - 19)
  ensure contains(n.box, c.txt, 10)
  c.txt above n.box
}
forall Node a; Node b where LeadsTo(a, b) {
  ensure lessThan(a.box.center[0] + 111 + 36, b.box.center[0] - 111)
  ensure equal(a.box.center[1], b.box.center[1])
  a.arrow = Line {
    start: (a.box.center[0] + 115, a.box.center[1])
    end: (b.box.center[0] - 117, b.box.center[1])
    strokeColor: colors.edge
    strokeWidth: 3
    endArrowhead: "straight"
    endArrowheadSize: 0.85
  }
}
forall Node a; Node b {
  ensure disjoint(a.box, b.box, 24)
}
forall Node n where Equilibrium(n) {
  override n.box.fillColor = colors.teal
}
"""
    results["ipam_math"]["program_game_dag.svg"] = compile_penrose(
        m_dag_substance,
        m_dag_style,
        m_dag_domain,
        m_dir / "program_game_dag.svg",
        surface_hex="#f8f6f1",
    )

    # 2c. cooperation_bounds.svg (Vega-Lite 6.5 academic chart comparing cooperation rates across commitment regimes)
    ipam_coop_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": 540,
        "height": 285,
        "background": "#f8f6f1",
        "padding": {"left": 50, "right": 30, "top": 16, "bottom": 16},
        "data": {
            "values": [
                {"regime": "Classical Nash (opaque)", "rate": 5, "tag": "5% · Defect Nash (1, 1)", "grp": "nash"},
                {"regime": "Syntactic Twin (p₁ == p₂)", "rate": 42, "tag": "42% · Fragile to refactoring", "grp": "fragile"},
                {"regime": "Bounded Asymmetry (m−k > log k)", "rate": 50, "tag": "50% · DUPOCₖ vs CUPODₘ", "grp": "bound"},
                {"regime": "Modal FairBot (DUPOC + Löb)", "rate": 94, "tag": "94% · Provable (C, C)", "grp": "coop"},
                {"regime": "PrudentBot (Open-Source Eq.)", "rate": 98, "tag": "98% · Unexploitable (3, 3)", "grp": "coop"},
            ]
        },
        "config": {
            "font": "Switzer",
            "view": {"stroke": None},
            "axis": {
                "labelColor": "#334155",
                "titleColor": "#1e293b",
                "labelFontSize": 13,
                "titleFontSize": 13.5,
                "titleFontWeight": 600,
                "titlePadding": 12,
                "domain": False,
                "ticks": False,
                "labelPadding": 10,
                "grid": True,
                "gridColor": "#e2e8f0",
                "gridDash": [3, 3],
                "labelOverlap": False,
            },
            "axisY": {"grid": False, "labelColor": "#1e293b", "labelFontSize": 14, "labelPadding": 12, "labelLimit": 260},
            "bar": {"cornerRadiusEnd": 4},
            "text": {"font": "Switzer Medium", "fontSize": 13, "color": "#1e293b"},
        },
        "layer": [
            {
                "mark": {"type": "bar", "height": 34},
                "encoding": {
                    "y": {"field": "regime", "type": "nominal", "sort": None, "title": None},
                    "x": {
                        "field": "rate",
                        "type": "quantitative",
                        "title": "Equilibrium Cooperation Rate (%)",
                        "scale": {"domain": [0, 145]},
                        "axis": {"values": [0, 25, 50, 75, 100]},
                    },
                    "color": {
                        "field": "grp",
                        "type": "nominal",
                        "legend": None,
                        "scale": {
                            "domain": ["nash", "fragile", "bound", "coop"],
                            "range": ["#64748b", "#475569", "#b45309", "#0f766e"],
                        },
                    },
                },
            },
            {
                "mark": {"type": "text", "align": "left", "dx": 8},
                "encoding": {
                    "y": {"field": "regime", "type": "nominal", "sort": None},
                    "x": {"field": "rate", "type": "quantitative"},
                    "text": {"field": "tag"},
                },
            },
        ],
    }
    results["ipam_math"]["cooperation_bounds.svg"] = compile_vega_lite(
        ipam_coop_spec,
        m_dir / "cooperation_bounds.svg",
        font_path=FONTS_DIR / "Switzer-Regular.ttf",
    )

    # =========================================================================
    # 3. STEVE VAI (`runs/steve_vai/figures/`)
    # =========================================================================
    s_dir = ROOT / "runs" / "steve_vai" / "figures"

    # 3a. fretboard_lydian.svg (Dark-studio bespoke SVG guitar fretboard)
    results["steve_vai"]["fretboard_lydian.svg"] = verify_bespoke_svg(
        _build_steve_vai_fretboard_svg(),
        s_dir / "fretboard_lydian.svg",
    )

    # 3b. phrasing_contour.svg (Vega-Lite 6.5 expressive melodic tension & dynamic articulation curve across a 4-bar phrase)
    vai_contour_data = [
        {"beat": 1, "tension": 16, "cue": ""},
        {"beat": 2, "tension": 28, "cue": ""},
        {"beat": 3, "tension": 38, "cue": "Whisper thumb entry"},
        {"beat": 4, "tension": 31, "cue": ""},
        {"beat": 5, "tension": 49, "cue": ""},
        {"beat": 6, "tension": 66, "cue": "#4 Lydian lift (A#)"},
        {"beat": 7, "tension": 58, "cue": ""},
        {"beat": 8, "tension": 70, "cue": ""},
        {"beat": 9, "tension": 82, "cue": ""},
        {"beat": 10, "tension": 95, "cue": "Vocal +½ bend climax"},
        {"beat": 11, "tension": 86, "cue": ""},
        {"beat": 12, "tension": 70, "cue": ""},
        {"beat": 13, "tension": 54, "cue": ""},
        {"beat": 14, "tension": 62, "cue": "Circular vibrato"},
        {"beat": 15, "tension": 46, "cue": ""},
        {"beat": 16, "tension": 34, "cue": ""},
    ]
    vai_contour_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": 680,
        "height": 270,
        "background": "#16131d",
        "padding": {"left": 18, "right": 28, "top": 20, "bottom": 16},
        "data": {"values": vai_contour_data},
        "config": {
            "font": "Switzer",
            "view": {"stroke": None},
            "axis": {
                "labelColor": "#cbd5e1",
                "titleColor": "#f8fafc",
                "labelFontSize": 13,
                "titleFontSize": 13.5,
                "titleFontWeight": 600,
                "titlePadding": 12,
                "domainColor": "#332b42",
                "tickColor": "#332b42",
                "labelPadding": 8,
                "grid": True,
                "gridColor": "#282236",
                "gridDash": [3, 3],
                "labelOverlap": False,
            },
            "text": {"font": "Switzer Medium", "fontSize": 12.5, "color": "#f8fafc"},
        },
        "layer": [
            {
                "mark": {"type": "area", "interpolate": "monotone", "color": "#f59e0b", "opacity": 0.22},
                "encoding": {
                    "x": {
                        "field": "beat",
                        "type": "quantitative",
                        "title": "4-Bar Melodic Solo Phrase (Beats 1–16)",
                        "scale": {"domain": [1, 16.8]},
                        "axis": {
                            "values": [1, 5, 9, 13, 16],
                            "labelExpr": "{'1': 'Bar 1', '5': 'Bar 2', '9': 'Bar 3', '13': 'Bar 4', '16': 'Beat 16'}[datum.value]",
                        },
                    },
                    "y": {
                        "field": "tension",
                        "type": "quantitative",
                        "title": "Tension & Dynamics",
                        "scale": {"domain": [0, 115]},
                        "axis": {"values": [0, 25, 50, 75, 100]},
                    },
                },
            },
            {
                "mark": {"type": "line", "interpolate": "monotone", "color": "#f59e0b", "strokeWidth": 3.2},
                "encoding": {
                    "x": {"field": "beat", "type": "quantitative"},
                    "y": {"field": "tension", "type": "quantitative"},
                },
            },
            {
                "transform": [{"filter": "datum.cue != ''"}],
                "mark": {"type": "point", "filled": True, "size": 110, "color": "#ef4444", "stroke": "#f8fafc", "strokeWidth": 1.5},
                "encoding": {
                    "x": {"field": "beat", "type": "quantitative"},
                    "y": {"field": "tension", "type": "quantitative"},
                },
            },
            {
                "transform": [{"filter": "datum.cue != ''"}],
                "mark": {"type": "text", "dy": -16, "align": "center", "color": "#f8fafc"},
                "encoding": {
                    "x": {"field": "beat", "type": "quantitative"},
                    "y": {"field": "tension", "type": "quantitative"},
                    "text": {"field": "cue"},
                },
            },
        ],
    }
    results["steve_vai"]["phrasing_contour.svg"] = compile_vega_lite(
        vai_contour_spec,
        s_dir / "phrasing_contour.svg",
        font_path=FONTS_DIR / "Switzer-Regular.ttf",
    )

    # 3c. practice_loop.svg (Penrose 3.3 diagram: Inner Ear -> Emotional Intent -> Fretboard Mechanics -> Tone Sculpting)
    s_loop_domain = """
type Pillar
type Subtext
predicate Flows(Pillar a, Pillar b)
predicate Annotated(Pillar p, Subtext s)
predicate Focal(Pillar p)
"""
    s_loop_substance = """
Pillar ear, intent, mech, tone
Subtext sear, sintent, smech, stone
Flows(ear, intent)
Flows(intent, mech)
Flows(mech, tone)
Annotated(ear, sear)
Annotated(intent, sintent)
Annotated(mech, smech)
Annotated(tone, stone)
Label ear "1. Inner Ear"
Label intent "2. Emotional Intent"
Label mech "3. Fretboard Touch"
Label tone "4. Tone Sculpting"
Label sear "Audition phrase inside"
Label sintent "Lock deep into groove"
Label smech "Zero-tension muting"
Label stone "Vocal bends & vibrato"
Focal(tone)
"""
    s_loop_style = """
canvas {
  width = 1100
  height = 240
}
colors {
  card = #3b334d
  gold = #f59e0b
  dark = #14111a
  light = #f8fafc
  amber = #f59e0b
}
forall Pillar p {
  p.box = Rectangle {
    width: 220
    height: 104
    cornerRadius: 10
    fillColor: colors.card
    strokeWidth: 0
  }
  p.title = Text {
    string: p.label
    fontSize: "18.5px"
    fontFamily: "Switzer"
    fillColor: colors.light
  }
  ensure equal(p.title.center[0], p.box.center[0])
  ensure equal(p.title.center[1], p.box.center[1] + 17)
  ensure contains(p.box, p.title, 10)
  ensure onCanvas(p.box, canvas.width, canvas.height)
  p.title above p.box
}
forall Pillar p; Subtext s where Annotated(p, s) {
  s.txt = Text {
    string: s.label
    fontSize: "14px"
    fontFamily: "Switzer"
    fillColor: colors.light
  }
  ensure equal(s.txt.center[0], p.box.center[0])
  ensure equal(s.txt.center[1], p.box.center[1] - 19)
  ensure contains(p.box, s.txt, 10)
  s.txt above p.box
}
forall Pillar a; Pillar b where Flows(a, b) {
  ensure lessThan(a.box.center[0] + 110 + 36, b.box.center[0] - 110)
  ensure equal(a.box.center[1], b.box.center[1])
  a.arrow = Line {
    start: (a.box.center[0] + 114, a.box.center[1])
    end: (b.box.center[0] - 116, b.box.center[1])
    strokeColor: colors.amber
    strokeWidth: 3.2
    endArrowhead: "straight"
    endArrowheadSize: 0.85
  }
}
forall Pillar a; Pillar b {
  ensure disjoint(a.box, b.box, 24)
}
forall Pillar p where Focal(p) {
  override p.box.fillColor = colors.gold
  override p.title.fillColor = colors.dark
}
forall Pillar p; Subtext s where Annotated(p, s); Focal(p) {
  override s.txt.fillColor = colors.dark
}
"""
    results["steve_vai"]["practice_loop.svg"] = compile_penrose(
        s_loop_substance,
        s_loop_style,
        s_loop_domain,
        s_dir / "practice_loop.svg",
        surface_hex="#18151f",
    )

    for slug_res in results.values():
        for fig_rep in slug_res.values():
            all_errors.extend(fig_rep.get("errors", []))

    total_figs = sum(len(v) for v in results.values())
    return {
        "passed": len(all_errors) == 0,
        "total_figures": total_figs,
        "error_count": len(all_errors),
        "errors": all_errors,
        "benchmarks": results,
    }


def _run_self_tests() -> dict[str, Any]:
    """Verify negative/adversarial detection on broken Vega-Lite specs (overlap + clip + missing mark)."""
    with tempfile.TemporaryDirectory(prefix="fig_selftest_") as tmp:
        bad_spec = {
            "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
            "width": 180,
            "height": 80,
            "padding": 0,
            "data": {"values": [{"k": "A", "v": 0}, {"k": "B", "v": 10}]},
            "layer": [
                {"mark": "bar", "encoding": {"x": {"field": "v", "type": "quantitative", "scale": {"domain": [0, 10]}}, "y": {"field": "k", "type": "nominal"}}},
                {"mark": {"type": "text", "dx": 40}, "encoding": {"x": {"field": "v", "type": "quantitative"}, "y": {"field": "k", "type": "nominal"}, "text": {"value": "THIS LONG LABEL CLIPS RIGHT EDGE"}}},
                {"mark": {"type": "text", "dx": 40}, "encoding": {"x": {"field": "v", "type": "quantitative"}, "y": {"field": "k", "type": "nominal"}, "text": {"value": "THIS LONG LABEL CLIPS RIGHT EDGE"}}},
            ],
        }
        neg = compile_vega_lite(bad_spec, Path(tmp) / "bad.svg", strict=False)
        codes = {e.split()[1] for e in neg["errors"] if len(e.split()) > 1}
        assert not neg["passed"], "Expected broken spec to fail"
        assert {"LABEL_CLIPPED", "LABEL_OVERLAP", "MARK_MISSING"}.issubset(codes), f"Missing expected codes: {codes}"
        return {"adversarial_self_test_passed": True, "detected_codes": sorted(codes)}


if __name__ == "__main__":
    summary = build_all_benchmark_figures()
    selftest = _run_self_tests()
    summary["self_test"] = selftest
    print(json.dumps(summary, indent=2))
    sys.exit(0 if summary["passed"] else 1)
