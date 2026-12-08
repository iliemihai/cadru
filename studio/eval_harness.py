"""Objective Non-Subjective Evaluation Harness (0-100 Mathematical Score + Pairwise Elo).

Evaluates HTML slide decks deterministically without LLM-as-judge subjectivity:
  - `physics_pass_rate` (0-100%) from `studio.physics_kernel.verify_deck`
  - `objective_score` (0-100), exact sum of 5 mathematical sub-scores:
      1. `spatial_balance`       (0-25): Foreground visual occupancy [0.28..0.62] + center-of-mass (0.50, 0.48)
      2. `typography_clarity`    (0-25): WCAG AAA contrast headroom, font hierarchy >=1.8x, concise 12..55 words/slide
      3. `compositional_variety` (0-20): Adjacent 4x4 ink-density L1 distance + layout/DOM structural diversity
      4. `visual_vector_craft`   (0-15): Inline/embedded SVG figures + Laplacian raster sharpness & anti-repetition
      5. `style_and_grounding`   (0-15): OKLab palette distribution match to style_dna.json + narrative span & grounded numbers
  - `run_arena_benchmark(entries, out_dir)`: Computes multi-axis Pairwise Elo Ratings (base=1000, K=32),
    writes `eval_summary.json`, and renders a self-contained dark-mode HTML dashboard `eval_report.html`.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import math
import re
import shutil
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from studio.physics_kernel import TIMESTAMP_RE, verify_deck


# ---------------------------------------------------------------------------
# Color Science (sRGB -> OKLab) & Image Signal Processing
# ---------------------------------------------------------------------------

def hex_to_rgb255(hex_str: str) -> np.ndarray:
    h = hex_str.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float64)


def srgb_to_oklab(rgb_255: np.ndarray) -> np.ndarray:
    """Convert (..., 3) sRGB [0..255] into Björn Ottosson's perceptual OKLab (L, a, b)."""
    s = np.clip(np.asarray(rgb_255, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l, 0.0))
    m_c = np.cbrt(np.maximum(m, 0.0))
    s_c = np.cbrt(np.maximum(s_, 0.0))

    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_out = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_out], axis=-1)


def laplacian_variance(gray_255: np.ndarray) -> float:
    """Discrete 2D Laplacian variance sharpness metric on grayscale [0..255] array."""
    g = np.asarray(gray_255, dtype=np.float64)
    if g.shape[0] < 6 or g.shape[1] < 6:
        return 0.0
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_dhash(gray_255: np.ndarray, hash_size: int = 8) -> int:
    """64-bit perceptual difference hash to detect duplicate/near-duplicate raster frames."""
    pil_im = Image.fromarray(np.clip(gray_255, 0, 255).astype(np.uint8), mode="L")
    resized = np.asarray(pil_im.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bool(bit))
    return bits


def hamming_dist64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# ---------------------------------------------------------------------------
# Lightweight HTML Structural & Timestamp Inspector
# ---------------------------------------------------------------------------

class _DeckDOMParser(HTMLParser):
    """Extract per-<section> structural signatures, SVG richness, img tags, and timestamps."""

    def __init__(self) -> None:
        super().__init__()
        self.sections: list[dict[str, Any]] = []
        self._sec_depth = 0
        self._cur: dict[str, Any] | None = None
        self._in_svg = 0
        self._cur_svg_prims = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "section":
            if self._sec_depth == 0:
                self._cur = {
                    "attrs": attr_map,
                    "tags": [],
                    "card_count": 0,
                    "img_srcs": [],
                    "svg_prims_list": [],
                    "list_items": 0,
                    "tables": 0,
                    "text_parts": [],
                }
            self._sec_depth += 1
            return

        if self._cur is None:
            return

        self._cur["tags"].append(t)
        cls = attr_map.get("class", "")
        if "card" in cls.split() or "data-card" in attr_map:
            self._cur["card_count"] += 1
        if t == "li":
            self._cur["list_items"] += 1
        elif t == "table":
            self._cur["tables"] += 1
        elif t == "img":
            src = attr_map.get("src", "")
            if src:
                self._cur["img_srcs"].append(src)
        elif t == "svg":
            if self._in_svg == 0:
                self._cur_svg_prims = 0
            self._in_svg += 1
        elif self._in_svg > 0 and t in {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "use"}:
            self._cur_svg_prims += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "svg" and self._in_svg > 0:
            self._in_svg -= 1
            if self._in_svg == 0 and self._cur is not None:
                self._cur["svg_prims_list"].append(self._cur_svg_prims)
        elif t == "section" and self._sec_depth > 0:
            self._sec_depth -= 1
            if self._sec_depth == 0 and self._cur is not None:
                self.sections.append(self._cur)
                self._cur = None

    def handle_data(self, data: str) -> None:
        if self._cur is not None and data.strip():
            self._cur["text_parts"].append(data.strip())


def _parse_html_sections(deck_html_path: Path) -> list[dict[str, Any]]:
    parser = _DeckDOMParser()
    parser.feed(deck_html_path.read_text(encoding="utf-8", errors="replace"))
    return parser.sections


def _parse_mmss_to_sec(ts: str) -> float:
    parts = [int(p) for p in ts.split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return float(parts[0] * 60 + parts[1])


# ---------------------------------------------------------------------------
# Sub-Score 1: Spatial Balance (0 - 25)
# ---------------------------------------------------------------------------

def _score_spatial_balance(
    slide_arrays: list[np.ndarray],
    per_slide_kernel: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    if not slide_arrays:
        return 0.0, {}

    occupancies: list[float] = []
    cxs: list[float] = []
    cys: list[float] = []
    slide_scores: list[float] = []

    for idx, rgb_full in enumerate(slide_arrays):
        # Downsample 4x (480x270) for fast, noise-free spatial energy integration
        rgb = rgb_full[::4, ::4, :].astype(np.float64)
        h, w, _ = rgb.shape
        oklab = srgb_to_oklab(rgb)

        # Estimate dominant canvas background OKLab from outer perimeter border ring
        border = np.concatenate([oklab[0, :], oklab[-1, :], oklab[:, 0], oklab[:, -1]], axis=0)
        bg_ref = np.median(border, axis=0)

        color_dev = np.linalg.norm(oklab - bg_ref[None, None, :], axis=2)
        gx = np.linalg.norm(np.diff(oklab, axis=1, prepend=oklab[:, :1]), axis=2)
        gy = np.linalg.norm(np.diff(oklab, axis=0, prepend=oklab[:1, :]), axis=2)
        edge_mag = gx + gy

        # Local 6x6 block variance captures text/diagram regions even when background matches canvas
        bh, bw = h // 6, w // 6
        l_chan = oklab[: bh * 6, : bw * 6, 0]
        b_std = l_chan.reshape(bh, 6, bw, 6).std(axis=(1, 3))
        local_std = np.zeros((h, w), dtype=np.float64)
        local_std[: bh * 6, : bw * 6] = np.repeat(np.repeat(b_std, 6, axis=0), 6, axis=1)

        fg_mask = (color_dev > 0.024) | (edge_mag > 0.030) | (local_std > 0.020)
        occ = float(fg_mask.mean())
        occupancies.append(occ)

        # Visual salience weight for center-of-mass (combines foreground presence + crisp edge salience)
        salience = 0.45 * fg_mask.astype(np.float64) + 0.55 * np.clip(edge_mag / 0.14, 0.0, 1.0)
        total_sal = float(salience.sum())
        if total_sal > 1e-6:
            ys, xs = np.mgrid[0:h, 0:w]
            cx = float((salience * ((xs + 0.5) / w)).sum() / total_sal)
            cy = float((salience * ((ys + 0.5) / h)).sum() / total_sal)
        else:
            cx, cy = 0.50, 0.50
        cxs.append(cx)
        cys.append(cy)

        # Occupancy score (0..14): optimal window [0.28 .. 0.62]
        if 0.28 <= occ <= 0.62:
            occ_pts = 14.0
        elif occ < 0.28:
            occ_pts = 14.0 * max(0.0, (occ - 0.04) / 0.24)
        else:
            occ_pts = 14.0 * max(0.15, 1.0 - (occ - 0.62) / 0.34)

        # Center-of-mass balance (0..11): ideal cx=0.50, cy=0.48
        cx_pts = 5.5 * max(0.0, 1.0 - abs(cx - 0.50) / 0.22)
        cy_pts = 5.5 * max(0.0, 1.0 - abs(cy - 0.48) / 0.22)

        raw_s = occ_pts + cx_pts + cy_pts

        # Deduct for spatial physics violations (BOUNDS_OVERFLOW / TEXT_COLLISION) on this slide
        k_slide = per_slide_kernel[idx] if idx < len(per_slide_kernel) else {"violations": []}
        spatial_errs = sum(
            1 for v in k_slide.get("violations", []) if v["code"] in ("BOUNDS_OVERFLOW", "TEXT_COLLISION")
        )
        if spatial_errs > 0:
            raw_s *= max(0.25, 0.62 ** spatial_errs)

        slide_scores.append(raw_s)

    final = round(float(np.mean(slide_scores)), 2)
    return final, {
        "mean_occupancy": round(float(np.mean(occupancies)), 3),
        "mean_cx": round(float(np.mean(cxs)), 3),
        "mean_cy": round(float(np.mean(cys)), 3),
    }


# ---------------------------------------------------------------------------
# Sub-Score 2: Typography Clarity (0 - 25)
# ---------------------------------------------------------------------------

def _score_typography_clarity(per_slide_kernel: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    if not per_slide_kernel:
        return 0.0, {}

    slide_scores: list[float] = []
    contrasts: list[float] = []
    hierarchies: list[float] = []
    word_counts: list[int] = []

    for s in per_slide_kernel:
        mc = float(s.get("min_contrast", 4.5))
        min_f = float(s.get("min_font_px", 16.0))
        max_f = float(s.get("max_font_px", max(min_f * 1.8, 32.0)))
        wc = int(s.get("word_count", 25))
        ratio = max_f / max(min_f, 1.0)

        contrasts.append(mc)
        hierarchies.append(ratio)
        word_counts.append(wc)

        # 1. Contrast headroom (0..11): rewards >= 7.0 AAA
        if mc >= 7.0:
            c_pts = 10.0 + min(1.0, (mc - 7.0) / 4.0)
        elif mc >= 4.5:
            c_pts = 6.5 + 3.5 * ((mc - 4.5) / 2.5)
        elif mc >= 3.0:
            c_pts = 2.5 + 4.0 * ((mc - 3.0) / 1.5)
        else:
            c_pts = max(0.0, 2.5 * ((mc - 1.0) / 2.0))

        # Penalty for LOW_CONTRAST or NOISY_TEXT_BG violations
        contrast_viols = sum(
            1 for v in s.get("violations", []) if v["code"] in ("LOW_CONTRAST", "NOISY_TEXT_BG")
        )
        if contrast_viols > 0:
            c_pts *= max(0.15, 0.45 ** contrast_viols)

        # 2. Font scale hierarchy & legibility floor (0..7)
        if ratio >= 1.8:
            h_pts = min(5.0, 4.0 + (ratio - 1.8) / 1.2)
        else:
            h_pts = 4.0 * max(0.0, (ratio - 1.05) / 0.75)

        if min_f >= 16.5:
            floor_pts = 2.0
        elif min_f >= 13.5:
            floor_pts = 2.0 * ((min_f - 13.5) / 3.0)
        else:
            floor_pts = 0.0

        # 3. Concise slide word count (0..7): sweet spot 12..55 words/slide
        if 12 <= wc <= 55:
            w_pts = 7.0
        elif 5 <= wc < 12:
            w_pts = 5.2 + 1.8 * ((wc - 5) / 7.0)
        elif 1 <= wc < 5:
            w_pts = 3.0
        elif wc > 55:
            w_pts = max(1.0, 7.0 * (1.0 - (wc - 55) / 85.0))
        else:
            w_pts = 0.0

        slide_scores.append(c_pts + h_pts + floor_pts + w_pts)

    final = round(float(np.mean(slide_scores)), 2)
    return final, {
        "mean_min_contrast": round(float(np.mean(contrasts)), 2),
        "mean_font_hierarchy": round(float(np.mean(hierarchies)), 2),
        "mean_word_count": round(float(np.mean(word_counts)), 1),
    }


# ---------------------------------------------------------------------------
# Sub-Score 3: Compositional Variety (0 - 20)
# ---------------------------------------------------------------------------

def _compute_4x4_fingerprint(rgb_full: np.ndarray) -> np.ndarray:
    """Compute normalized 16-cell (4x4) spatial foreground layout occupancy fingerprint."""
    rgb = rgb_full[::4, ::4, :].astype(np.float64)
    h, w, _ = rgb.shape
    oklab = srgb_to_oklab(rgb)
    border = np.concatenate([oklab[0, :], oklab[-1, :], oklab[:, 0], oklab[:, -1]], axis=0)
    bg_ref = np.median(border, axis=0)
    dev = np.linalg.norm(oklab - bg_ref[None, None, :], axis=2)
    gx = np.linalg.norm(np.diff(oklab, axis=1, prepend=oklab[:, :1]), axis=2)
    gy = np.linalg.norm(np.diff(oklab, axis=0, prepend=oklab[:1, :]), axis=2)

    bh, bw = h // 6, w // 6
    l_chan = oklab[: bh * 6, : bw * 6, 0]
    b_std = l_chan.reshape(bh, 6, bw, 6).std(axis=(1, 3))
    local_std = np.zeros((h, w), dtype=np.float64)
    local_std[: bh * 6, : bw * 6] = np.repeat(np.repeat(b_std, 6, axis=0), 6, axis=1)

    # Foreground spatial mask is invariant to internal photo lighting changes at fixed coordinates
    fg = ((dev > 0.028) | ((gx + gy) > 0.032) | (local_std > 0.022)).astype(np.float64)

    grid = np.zeros((4, 4), dtype=np.float64)
    for r in range(4):
        y0, y1 = (r * h) // 4, ((r + 1) * h) // 4
        for c in range(4):
            x0, x1 = (c * w) // 4, ((c + 1) * w) // 4
            grid[r, c] = float(fg[y0:y1, x0:x1].mean())
    vec = grid.flatten()
    s = float(vec.sum())
    if s > 1e-8:
        vec /= s
    else:
        vec[:] = 1.0 / 16.0
    return vec


def _score_compositional_variety(
    slide_arrays: list[np.ndarray],
    per_slide_kernel: list[dict[str, Any]],
    dom_sections: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    n = len(slide_arrays)
    if n == 0:
        return 0.0, {}
    if n == 1:
        return 10.0, {"mean_adjacent_l1": 0.0, "unique_archetypes": 1}

    fps = [_compute_4x4_fingerprint(im) for im in slide_arrays]
    adj_l1s = [float(np.abs(fps[i] - fps[i + 1]).sum()) for i in range(n - 1)]
    mean_l1 = float(np.mean(adj_l1s))

    # 1. Spatial 4x4 layout occupancy transition score (0..10), modulated by structural variety
    # so internal screenshot lighting changes inside identical DOM templates cannot fake layout diversity
    raw_l1_pts = 10.0 * float(np.clip(mean_l1 / 0.38, 0.0, 1.0))

    # 2. Structural & layout archetype Hill diversity N_eff = 1 / sum(p_k^2) (0..10)
    signatures: list[str] = []
    layout_kinds: list[str] = []
    for i in range(n):
        lk = per_slide_kernel[i].get("layout_kind", "slide") if i < len(per_slide_kernel) else "slide"
        layout_kinds.append(lk)
        if i < len(dom_sections):
            ds = dom_sections[i]
            has_svg = int(any(p >= 4 for p in ds["svg_prims_list"]) or any(".svg" in s for s in ds["img_srcs"]))
            has_raster = int(any(".svg" not in s for s in ds["img_srcs"]))
            card_b = min(4, ds["card_count"])
            li_b = 0 if ds["list_items"] == 0 else (1 if ds["list_items"] <= 4 else 2)
            signatures.append(f"{lk}|svg:{has_svg}|ras:{has_raster}|c:{card_b}|li:{li_b}")
        else:
            signatures.append(lk)

    counts: dict[str, int] = {}
    for sig in signatures:
        counts[sig] = counts.get(sig, 0) + 1
    probs = [c / float(n) for c in counts.values()]
    n_eff = 1.0 / sum(p * p for p in probs)  # Effective number of archetypes (1.0 = pure monotony)
    target_eff = float(min(n, 4))
    eff_ratio = float(np.clip((n_eff - 1.0) / max(1.0, target_eff - 1.0), 0.0, 1.0))

    adj_struct_changes = sum(1 for i in range(n - 1) if signatures[i] != signatures[i + 1])
    adj_change_rate = adj_struct_changes / float(n - 1)

    l1_pts = raw_l1_pts * (0.35 + 0.65 * max(eff_ratio, adj_change_rate))
    struct_pts = 2.5 + 4.0 * eff_ratio + 3.5 * adj_change_rate
    total = round(min(20.0, l1_pts + struct_pts), 2)
    return total, {
        "mean_adjacent_l1": round(mean_l1, 3),
        "unique_archetypes": len(counts),
        "effective_archetypes": round(n_eff, 2),
        "unique_layout_kinds": len(set(layout_kinds)),
        "adjacent_change_rate": round(adj_change_rate, 3),
    }


# ---------------------------------------------------------------------------
# Sub-Score 4: Visual & Vector Craft (0 - 15)
# ---------------------------------------------------------------------------

def _score_visual_vector_craft(
    slide_arrays: list[np.ndarray],
    per_slide_kernel: list[dict[str, Any]],
    dom_sections: list[dict[str, Any]],
    deck_dir: Path,
) -> tuple[float, dict[str, Any]]:
    n = len(slide_arrays)
    if n == 0:
        return 0.0, {}

    # 1. Vector craft (0..9): rewards bespoke/compiled SVGs, charts, equations
    vector_slides = 0
    total_vec_elems = 0
    for i, s in enumerate(per_slide_kernel):
        ve = int(s.get("vector_elements", 0))
        total_vec_elems += ve
        if ve >= 5:
            vector_slides += 1

    vec_slide_ratio = vector_slides / float(n)
    avg_vec_per_vec_slide = (total_vec_elems / max(1, vector_slides)) if vector_slides > 0 else 0.0

    if vector_slides == 0:
        vec_pts = 0.0
    else:
        coverage_factor = min(1.0, vec_slide_ratio / 0.35)
        richness_factor = min(1.0, avg_vec_per_vec_slide / 14.0)
        vec_pts = 9.0 * (0.65 * coverage_factor + 0.35 * richness_factor)

    # 2. Raster hero sharpness & anti-repetition (0..6)
    sharpness_vals: list[float] = []
    dhashes: list[int] = []
    slides_with_raster = 0

    for i in range(min(n, len(dom_sections))):
        srcs = [s for s in dom_sections[i]["img_srcs"] if not s.lower().endswith(".svg") and not s.startswith("data:image/svg")]
        if srcs:
            slides_with_raster += 1
        for src in srcs:
            im_gray: np.ndarray | None = None
            if src.startswith("data:image/"):
                try:
                    b64_part = src.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64_part)
                    im_gray = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.float64)
                except Exception:
                    im_gray = None
            else:
                clean_rel = src.split("?", 1)[0]
                img_path = (deck_dir / clean_rel).resolve()
                if img_path.is_file():
                    try:
                        im_gray = np.asarray(Image.open(img_path).convert("L"), dtype=np.float64)
                    except Exception:
                        im_gray = None

            if im_gray is not None and im_gray.size >= 1600:
                sharpness_vals.append(laplacian_variance(im_gray))
                dhashes.append(compute_dhash(im_gray))

    broken_assets = sum(
        1 for s in per_slide_kernel for v in s.get("violations", []) if v["code"] == "BROKEN_ASSET_OR_SORRY"
    )

    if len(sharpness_vals) == 0:
        # Pure vector/typographic deck: reward if rich in vectors, modest baseline otherwise
        raster_pts = 5.0 if vector_slides > 0 else 2.5
        dup_ratio = 0.0
        mean_sharp = 0.0
    else:
        mean_sharp = float(np.mean(sharpness_vals))
        sharp_factor = float(np.clip((mean_sharp - 25.0) / 220.0, 0.15, 1.0))

        # Check near-duplicate pasted frames (Hamming distance <= 6 on 64-bit dHash)
        unique_hashes: list[int] = []
        dups = 0
        for h_val in dhashes:
            if any(hamming_dist64(h_val, u) <= 6 for u in unique_hashes):
                dups += 1
            else:
                unique_hashes.append(h_val)
        dup_ratio = dups / float(len(dhashes))

        # Penalize pasting screenshots on >80% of slides with zero vector synthesis
        paste_ratio = slides_with_raster / float(n)
        overpaste_penalty = 0.0
        if paste_ratio > 0.80 and vector_slides == 0:
            overpaste_penalty = 2.2 * ((paste_ratio - 0.80) / 0.20)
        elif paste_ratio > 0.85:
            overpaste_penalty = 1.0

        raster_pts = max(0.5, 6.0 * sharp_factor * (1.0 - 0.75 * dup_ratio) - overpaste_penalty)

    if broken_assets > 0:
        raster_pts *= max(0.1, 0.4 ** broken_assets)

    total = round(min(15.0, vec_pts + raster_pts), 2)
    return total, {
        "vector_slides": vector_slides,
        "total_vector_elements": total_vec_elems,
        "slides_with_raster": slides_with_raster,
        "mean_laplacian_sharpness": round(mean_sharp, 1),
        "duplicate_raster_ratio": round(dup_ratio, 3),
    }


# ---------------------------------------------------------------------------
# Sub-Score 5: Style DNA OKLab Fidelity & Grounding (0 - 15)
# ---------------------------------------------------------------------------

def _score_style_and_grounding(
    slide_arrays: list[np.ndarray],
    per_slide_kernel: list[dict[str, Any]],
    dom_sections: list[dict[str, Any]],
    bundle_path: Path | None,
    style_dna_path: Path | None,
) -> tuple[float, dict[str, Any]]:
    n = len(slide_arrays)
    if n == 0:
        return 0.0, {}

    # Sample pixels across all slides (downsampled 8x -> 240x135 per slide)
    sampled_rgbs = [im[::8, ::8, :].reshape(-1, 3) for im in slide_arrays]
    all_px = np.concatenate(sampled_rgbs, axis=0).astype(np.float64)
    px_oklab = srgb_to_oklab(all_px)

    # 1. OKLab Style Fidelity (0..7.5)
    mean_oklab_de = 0.0
    active_palette_roles = 0
    if style_dna_path is not None and Path(style_dna_path).is_file():
        dna = json.loads(Path(style_dna_path).read_text(encoding="utf-8"))
        pal_dict: dict[str, str] = dna.get("palette") or {}
        hex_list = [v for v in pal_dict.values() if isinstance(v, str) and v.startswith("#")]
        if hex_list:
            pal_rgb = np.stack([hex_to_rgb255(h) for h in hex_list], axis=0)
            pal_oklab = srgb_to_oklab(pal_rgb)  # (P, 3)
            dists = np.linalg.norm(px_oklab[:, None, :] - pal_oklab[None, :, :], axis=2)  # (N, P)
            min_dists = dists.min(axis=1)
            nearest_idx = dists.argmin(axis=1)

            # Use 75th-percentile / trimmed mean so embedded raster photos don't dominate design surfaces
            trimmed = np.sort(min_dists)[: int(0.80 * len(min_dists))]
            mean_oklab_de = float(np.mean(trimmed)) if len(trimmed) > 0 else float(np.mean(min_dists))

            # Count how many distinct palette roles are meaningfully present (within dE < 0.075)
            close_mask = min_dists < 0.075
            close_nearest = nearest_idx[close_mask]
            total_px = max(1, len(min_dists))
            active_palette_roles = sum(
                1 for p_i in range(len(hex_list)) if (np.sum(close_nearest == p_i) / total_px) >= 0.004
            )

            # Check chromatic palette roles (chroma > 0.035) so plain white/gray decks don't spoof palette fidelity
            pal_chroma = np.hypot(pal_oklab[:, 1], pal_oklab[:, 2])
            chromatic_indices = [p_i for p_i in range(len(hex_list)) if pal_chroma[p_i] > 0.035]
            if chromatic_indices:
                chrom_hits = sum(
                    1 for p_i in chromatic_indices if float((dists[:, p_i] < 0.065).mean()) >= 0.002
                )
                chrom_factor = min(1.0, chrom_hits / max(1.0, min(3.0, float(len(chromatic_indices)))))
            else:
                chrom_factor = 1.0

            prox_factor = float(np.clip(1.0 - (mean_oklab_de - 0.015) / 0.11, 0.0, 1.0))
            role_factor = min(1.0, active_palette_roles / 4.0)
            style_pts = 7.5 * (0.40 * prox_factor + 0.25 * role_factor + 0.35 * chrom_factor)
        else:
            style_pts = 4.5
    else:
        # Intrinsic chromatic intentionality when no external style_dna.json is provided:
        # Measure whether deck uses non-default chromatic surfaces/accents vs plain #ffffff/#000000
        chroma = np.hypot(px_oklab[:, 1], px_oklab[:, 2])
        chromatic_share = float((chroma > 0.025).mean())
        l_std = float(np.std(px_oklab[:, 0]))
        style_pts = 7.5 * (0.55 * min(1.0, chromatic_share / 0.22) + 0.45 * min(1.0, l_std / 0.18))

    # 2. Grounding & Narrative Span Coverage (0..7.5)
    total_checked_nums = sum(int(s.get("checked_numbers", 0)) for s in per_slide_kernel)
    total_ungrounded = sum(int(s.get("ungrounded_numbers", 0)) for s in per_slide_kernel)
    sorry_viols = sum(
        1 for s in per_slide_kernel for v in s.get("violations", []) if v["code"] == "BROKEN_ASSET_OR_SORRY"
    )

    if total_ungrounded == 0 and sorry_viols == 0:
        ground_pts = 4.5
    else:
        denom = max(3, total_checked_nums)
        ground_pts = 4.5 * max(0.0, 1.0 - (total_ungrounded + sorry_viols) / float(denom))

    # Narrative timestamp span & chronological ordering (0..3.0)
    extracted_ts: list[float] = []
    for ds in dom_sections:
        attr_ts = ds["attrs"].get("data-start-s") or ds["attrs"].get("data-time-s")
        if attr_ts:
            try:
                extracted_ts.append(float(attr_ts))
                continue
            except ValueError:
                pass
        joined_txt = " ".join(ds["text_parts"])
        matches = TIMESTAMP_RE.findall(joined_txt)
        if matches:
            extracted_ts.append(_parse_mmss_to_sec(matches[0]))

    dur_s = 0.0
    if bundle_path is not None and Path(bundle_path).is_file():
        b_data = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
        dur_s = float(b_data.get("duration_s") or b_data.get("video", {}).get("durata_s") or 0.0)

    if len(extracted_ts) >= 2:
        in_order = sum(1 for i in range(len(extracted_ts) - 1) if extracted_ts[i] <= extracted_ts[i + 1] + 5.0)
        order_ratio = in_order / float(len(extracted_ts) - 1)
        if dur_s > 0:
            span = (max(extracted_ts) - min(extracted_ts)) / dur_s
            span_factor = min(1.0, max(0.35, span / 0.65))
        else:
            span_factor = 0.85
        narrative_pts = 3.0 * (0.55 * order_ratio + 0.45 * span_factor)
    elif len(extracted_ts) == 1:
        narrative_pts = 2.1
    else:
        narrative_pts = 1.8

    total = round(min(15.0, style_pts + ground_pts + narrative_pts), 2)
    return total, {
        "mean_oklab_de": round(mean_oklab_de, 4),
        "active_palette_roles": active_palette_roles,
        "checked_numbers": total_checked_nums,
        "ungrounded_numbers": total_ungrounded,
        "timestamps_found": len(extracted_ts),
    }


# ---------------------------------------------------------------------------
# Public Deck Evaluator
# ---------------------------------------------------------------------------

def evaluate_deck(
    deck_html_path: Path | str,
    bundle_path: Path | str | None = None,
    style_dna_path: Path | str | None = None,
    label: str = "",
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically evaluate a slide deck on physics pass rate + 5 mathematical sub-scores."""
    deck_path = Path(deck_html_path).resolve()
    b_path = Path(bundle_path).resolve() if bundle_path is not None else None
    s_path = Path(style_dna_path).resolve() if style_dna_path is not None else None
    deck_label = label.strip() or deck_path.stem

    owns_tmp = out_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="eval_deck_")) if owns_tmp else Path(out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        kernel_report = verify_deck(
            deck_path,
            bundle_path=b_path,
            out_dir=work_dir,
            export_pdf=False,
            strict_grounding=(b_path is not None),
        )

        slides_dir = work_dir / "slides_png"
        slide_files = sorted(slides_dir.glob("slide_*.png"))
        slide_arrays = [np.asarray(Image.open(p).convert("RGB")) for p in slide_files]
        dom_sections = _parse_html_sections(deck_path)
        per_slide = kernel_report.get("per_slide", [])

        s_spatial, d_spatial = _score_spatial_balance(slide_arrays, per_slide)
        s_typo, d_typo = _score_typography_clarity(per_slide)
        s_variety, d_variety = _score_compositional_variety(slide_arrays, per_slide, dom_sections)
        s_vector, d_vector = _score_visual_vector_craft(slide_arrays, per_slide, dom_sections, deck_path.parent)
        s_style, d_style = _score_style_and_grounding(slide_arrays, per_slide, dom_sections, b_path, s_path)

        objective_score = round(s_spatial + s_typo + s_variety + s_vector + s_style, 2)

        # Build compact base64 JPEG thumbnails of up to 4 representative slides for standalone HTML dashboard
        preview_Indices = sorted({0, len(slide_files) // 3, (2 * len(slide_files)) // 3, max(0, len(slide_files) - 1)})
        thumbnails_b64: list[dict[str, Any]] = []
        for idx in preview_Indices:
            if 0 <= idx < len(slide_files):
                im = Image.open(slide_files[idx]).convert("RGB")
                im.thumbnail((400, 225), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=80)
                thumbnails_b64.append(
                    {
                        "slide": idx + 1,
                        "layout_kind": per_slide[idx]["layout_kind"] if idx < len(per_slide) else "slide",
                        "passed": per_slide[idx]["passed"] if idx < len(per_slide) else True,
                        "data_uri": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
                    }
                )

        return {
            "label": deck_label,
            "deck_html": str(deck_path),
            "slide_count": kernel_report["slide_count"],
            "physics_passed": kernel_report["passed"],
            "physics_pass_rate": kernel_report["pass_rate_pct"],
            "violation_count": len(kernel_report["violations"]),
            "objective_score": objective_score,
            "sub_scores": {
                "spatial_balance": s_spatial,
                "typography_clarity": s_typo,
                "compositional_variety": s_variety,
                "visual_vector_craft": s_vector,
                "style_and_grounding": s_style,
            },
            "sub_score_max": {
                "spatial_balance": 25.0,
                "typography_clarity": 25.0,
                "compositional_variety": 20.0,
                "visual_vector_craft": 15.0,
                "style_and_grounding": 15.0,
            },
            "diagnostics": {
                "spatial_balance": d_spatial,
                "typography_clarity": d_typo,
                "compositional_variety": d_variety,
                "visual_vector_craft": d_vector,
                "style_and_grounding": d_style,
            },
            "kernel_report": kernel_report,
            "thumbnails": thumbnails_b64,
        }
    finally:
        if owns_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Multi-Axis Pairwise Elo Arena & Visual HTML Dashboard
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _pairwise_dominance_score(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Deterministic head-to-head outcome S_ab in [0, 1] across 5 orthogonal quality axes."""
    sa, sb = a["sub_scores"], b["sub_scores"]

    # 1. Physics pass & defect density (weight 0.30)
    phys_diff = (a["physics_pass_rate"] - b["physics_pass_rate"]) / 14.0 - 0.35 * (
        a["violation_count"] - b["violation_count"]
    )
    w_phys = _sigmoid(phys_diff)

    # 2. Compositional variety (weight 0.22)
    w_var = _sigmoid((sa["compositional_variety"] - sb["compositional_variety"]) / 2.6)

    # 3. Contrast & typography clarity (weight 0.20)
    w_typ = _sigmoid((sa["typography_clarity"] - sb["typography_clarity"]) / 2.8)

    # 4. Visual vector craft (weight 0.14)
    w_vec = _sigmoid((sa["visual_vector_craft"] - sb["visual_vector_craft"]) / 2.2)

    # 5. Style DNA & spatial/grounding fidelity (weight 0.14)
    fid_a = sa["style_and_grounding"] + 0.5 * sa["spatial_balance"]
    fid_b = sb["style_and_grounding"] + 0.5 * sb["spatial_balance"]
    w_fid = _sigmoid((fid_a - fid_b) / 3.0)

    return 0.30 * w_phys + 0.22 * w_var + 0.20 * w_typ + 0.14 * w_vec + 0.14 * w_fid


def compute_pairwise_elo(
    eval_results: list[dict[str, Any]],
    base_elo: float = 1000.0,
    k_factor: float = 32.0,
    rounds: int = 4,
) -> tuple[list[float], list[list[float]]]:
    """Order-independent simultaneous round-robin Elo computation (mean preserved at 1000.0)."""
    n = len(eval_results)
    if n == 0:
        return [], []

    matrix = [[0.5 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s_ij = _pairwise_dominance_score(eval_results[i], eval_results[j])
            matrix[i][j] = round(s_ij, 4)
            matrix[j][i] = round(1.0 - s_ij, 4)

    ratings = [base_elo for _ in range(n)]
    for _ in range(rounds):
        deltas = [0.0 for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                expected_ij = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
                deltas[i] += k_factor * (matrix[i][j] - expected_ij)
        ratings = [ratings[i] + deltas[i] for i in range(n)]

    return [round(r, 1) for r in ratings], matrix


def _render_eval_report_html(summary: dict[str, Any]) -> str:
    ranked = summary["leaderboard"]
    labels = [r["label"] for r in ranked]
    matrix = summary["pairwise_matrix_ranked"]

    rows_html = []
    for rank_idx, item in enumerate(ranked, start=1):
        ss = item["sub_scores"]
        pass_badge_cls = "badge-pass" if item["physics_passed"] else "badge-fail"
        pass_txt = f"{item['physics_pass_rate']:.1f}% ({item['violation_count']} err)"
        rows_html.append(
            f"""
            <tr>
              <td class="rank-cell">#{rank_idx}</td>
              <td>
                <div class="deck-name">{html_lib.escape(item['label'])}</div>
                <div class="deck-meta">{item['slide_count']} slides · {html_lib.escape(Path(item['deck_html']).name)}</div>
              </td>
              <td class="elo-cell">{item['elo']:.1f}</td>
              <td class="score-cell">
                <div class="score-num">{item['objective_score']:.1f}<span>/100</span></div>
                <div class="prog-track"><div class="prog-fill" style="width:{min(100.0, item['objective_score']):.1f}%"></div></div>
              </td>
              <td><span class="badge {pass_badge_cls}">{pass_txt}</span></td>
              <td>{ss['spatial_balance']:.1f}<span class="dim">/25</span></td>
              <td>{ss['typography_clarity']:.1f}<span class="dim">/25</span></td>
              <td>{ss['compositional_variety']:.1f}<span class="dim">/20</span></td>
              <td>{ss['visual_vector_craft']:.1f}<span class="dim">/15</span></td>
              <td>{ss['style_and_grounding']:.1f}<span class="dim">/15</span></td>
            </tr>
            """
        )

    # Stacked breakdown bars
    bars_html = []
    for item in ranked:
        ss = item["sub_scores"]
        bars_html.append(
            f"""
            <div class="stack-row">
              <div class="stack-label">
                <strong>{html_lib.escape(item['label'])}</strong>
                <span>{item['objective_score']:.1f} pts · Elo {item['elo']:.1f}</span>
              </div>
              <div class="stack-bar">
                <div class="seg seg-spatial" style="width:{ss['spatial_balance']}% " title="Spatial Balance: {ss['spatial_balance']}/25"></div>
                <div class="seg seg-typo" style="width:{ss['typography_clarity']}%" title="Typography Clarity: {ss['typography_clarity']}/25"></div>
                <div class="seg seg-variety" style="width:{ss['compositional_variety']}%" title="Compositional Variety: {ss['compositional_variety']}/20"></div>
                <div class="seg seg-vector" style="width:{ss['visual_vector_craft']}%" title="Visual Vector Craft: {ss['visual_vector_craft']}/15"></div>
                <div class="seg seg-style" style="width:{ss['style_and_grounding']}%" title="Style & Grounding: {ss['style_and_grounding']}/15"></div>
              </div>
            </div>
            """
        )

    # Pairwise matrix table
    m_head = "".join(f"<th>{html_lib.escape(lb[:18])}</th>" for lb in labels)
    m_rows = []
    for i, lb in enumerate(labels):
        cells = []
        for j in range(len(labels)):
            if i == j:
                cells.append('<td class="mat-self">—</td>')
            else:
                val = matrix[i][j]
                cls = "mat-win" if val >= 0.55 else ("mat-loss" if val <= 0.45 else "mat-even")
                cells.append(f'<td class="{cls}">{val * 100:.1f}%</td>')
        m_rows.append(f"<tr><th>{html_lib.escape(lb[:22])}</th>{''.join(cells)}</tr>")

    # Deck cards with visual slide strip + kernel audit
    cards_html = []
    for item in ranked:
        thumbs = "".join(
            f"""
            <div class="thumb-card {'thumb-ok' if t['passed'] else 'thumb-bad'}">
              <img src="{t['data_uri']}" alt="Slide {t['slide']}">
              <div class="thumb-cap">
                <span>S{t['slide']:02d} · {html_lib.escape(t['layout_kind'])}</span>
                <b>{'PASS' if t['passed'] else 'FAIL'}</b>
              </div>
            </div>
            """
            for t in item.get("thumbnails", [])
        )
        viols = item["kernel_report"].get("violations", [])
        if viols:
            v_items = "".join(
                f"<li><code>Slide {v['slide']:02d} · {html_lib.escape(v['code'])}</code> {html_lib.escape(v['message'][:115])}</li>"
                for v in viols[:6]
            )
            extra = f"<li>…and {len(viols) - 6} additional violation(s)</li>" if len(viols) > 6 else ""
            viol_html = f'<ul class="viol-list">{v_items}{extra}</ul>'
        else:
            viol_html = '<div class="clean-banner">0 Physics Kernel Violations — All Lean-4 Visual Axioms Verified</div>'

        diag = item["diagnostics"]
        cards_html.append(
            f"""
            <div class="deck-audit-card">
              <div class="audit-header">
                <div>
                  <h3>{html_lib.escape(item['label'])}</h3>
                  <p>Occupancy {diag['spatial_balance'].get('mean_occupancy', 0):.2f} ·
                     Adj-L1 Variety {diag['compositional_variety'].get('mean_adjacent_l1', 0):.2f} ·
                     Min Contrast {diag['typography_clarity'].get('mean_min_contrast', 0):.1f}:1 ·
                     Vector Slides {diag['visual_vector_craft'].get('vector_slides', 0)}/{item['slide_count']}</p>
                </div>
                <div class="audit-kpis">
                  <span class="kpi-pill">Elo {item['elo']:.1f}</span>
                  <span class="kpi-pill">Score {item['objective_score']:.1f}/100</span>
                </div>
              </div>
              <div class="thumb-strip">{thumbs}</div>
              {viol_html}
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Video-to-Deck Studio — Objective Evaluation &amp; Elo Arena</title>
<style>
  :root {{
    --bg: #0d1017;
    --panel: #151a24;
    --panel-alt: #1b2230;
    --border: #283246;
    --text: #eef2f8;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pass: #22c55e;
    --fail: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
    line-height: 1.5;
    padding: 40px 48px;
  }}
  .container {{ max-width: 1440px; margin: 0 auto; }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 1px solid var(--border);
    padding-bottom: 24px;
    margin-bottom: 32px;
  }}
  header h1 {{ font-size: 28px; letter-spacing: -0.02em; }}
  header p {{ color: var(--muted); font-size: 15px; margin-top: 4px; }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 28px;
  }}
  .panel h2 {{ font-size: 18px; margin-bottom: 16px; color: #f8fafc; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 12px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .rank-cell {{ font-weight: 800; color: var(--accent); font-size: 16px; }}
  .deck-name {{ font-weight: 700; font-size: 15px; }}
  .deck-meta {{ font-size: 12px; color: var(--muted); }}
  .elo-cell {{ font-weight: 800; font-size: 17px; color: #fbbf24; font-variant-numeric: tabular-nums; }}
  .score-num {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .score-num span, .dim {{ color: var(--muted); font-size: 11px; margin-left: 2px; }}
  .prog-track {{ width: 120px; height: 7px; background: #242e42; border-radius: 99px; overflow: hidden; margin-top: 5px; }}
  .prog-fill {{ height: 100%; background: linear-gradient(90deg, #38bdf8, #818cf8); }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge-pass {{ background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }}
  .badge-fail {{ background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }}
  .grid-2 {{ display: grid; grid-template-columns: 1.3fr 0.7fr; gap: 24px; }}
  .stack-row {{ margin-bottom: 16px; }}
  .stack-label {{ display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }}
  .stack-label span {{ color: var(--muted); }}
  .stack-bar {{ display: flex; height: 18px; background: #0f131c; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); }}
  .seg-spatial {{ background: #38bdf8; }}
  .seg-typo {{ background: #818cf8; }}
  .seg-variety {{ background: #34d399; }}
  .seg-vector {{ background: #f59e0b; }}
  .seg-style {{ background: #f472b6; }}
  .legend {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 12px; }}
  .legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
  .mat-win {{ color: #4ade80; font-weight: 700; }}
  .mat-loss {{ color: #f87171; }}
  .mat-even, .mat-self {{ color: var(--muted); }}
  .deck-audit-card {{ background: var(--panel-alt); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 20px; }}
  .audit-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }}
  .audit-header p {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}
  .kpi-pill {{ background: #0f131c; border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; font-size: 13px; font-weight: 700; margin-left: 8px; }}
  .thumb-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 14px; }}
  .thumb-card {{ background: #0d1017; border-radius: 10px; overflow: hidden; border: 2px solid var(--border); }}
  .thumb-ok {{ border-color: rgba(34, 197, 94, 0.45); }}
  .thumb-bad {{ border-color: rgba(239, 68, 68, 0.75); }}
  .thumb-card img {{ width: 100%; display: block; aspect-ratio: 16/9; object-fit: cover; }}
  .thumb-cap {{ display: flex; justify-content: space-between; padding: 6px 10px; font-size: 11px; color: var(--muted); }}
  .viol-list {{ list-style: none; font-size: 12.5px; color: #fca5a5; background: rgba(127, 29, 29, 0.22); border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 10px 14px; }}
  .viol-list li {{ margin: 4px 0; }}
  .viol-list code {{ color: #fecaca; background: rgba(0,0,0,0.35); padding: 2px 6px; border-radius: 4px; margin-right: 6px; }}
  .clean-banner {{ font-size: 13px; font-weight: 600; color: #86efac; background: rgba(20, 83, 45, 0.28); border: 1px solid rgba(34, 197, 94, 0.35); padding: 10px 14px; border-radius: 8px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Video-to-Deck Studio — Objective Evaluation &amp; Pairwise Elo Arena</h1>
      <p>Deterministic Lean-4 Visual Physics Kernel + 5-Axis Mathematical Craft Scoring (Zero LLM-as-Judge Subjectivity)</p>
    </div>
    <div style="font-size:13px;color:var(--muted);">Entries Evaluated: <strong>{len(ranked)}</strong> · Base Elo 1000 (K=32)</div>
  </header>

  <div class="panel">
    <h2>Arena Leaderboard</h2>
    <table>
      <thead>
        <tr>
          <th>Rank</th>
          <th>Deck Entry</th>
          <th>Pairwise Elo</th>
          <th>Objective Score</th>
          <th>Physics Pass</th>
          <th>Spatial</th>
          <th>Typography</th>
          <th>Variety</th>
          <th>Vector</th>
          <th>Style+Ground</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2>Sub-Score Progression Breakdown (0–100)</h2>
      {''.join(bars_html)}
      <div class="legend">
        <span><i class="seg-spatial"></i>Spatial Balance (25)</span>
        <span><i class="seg-typo"></i>Typography Clarity (25)</span>
        <span><i class="seg-variety"></i>Compositional Variety (20)</span>
        <span><i class="seg-vector"></i>Visual Vector Craft (15)</span>
        <span><i class="seg-style"></i>Style &amp; Grounding (15)</span>
      </div>
    </div>
    <div class="panel">
      <h2>Pairwise Dominance Win-Share</h2>
      <table>
        <thead><tr><th>Entry \\ Opponent</th>{m_head}</tr></thead>
        <tbody>{''.join(m_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="panel">
    <h2>Visual Slide Strips &amp; Physics Kernel Audit</h2>
    {''.join(cards_html)}
  </div>
</div>
</body>
</html>
"""


def run_arena_benchmark(entries: list[dict[str, Any]], out_dir: Path | str) -> dict[str, Any]:
    """Evaluate multiple decks, compute Pairwise Elo Ratings, and emit JSON + HTML arena report."""
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    decks_work = target_dir / "arena_runs"
    decks_work.mkdir(parents=True, exist_ok=True)

    raw_results: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        deck_p = entry.get("deck_html_path") or entry.get("deck_path") or entry.get("html")
        if deck_p is None:
            raise ValueError(f"Arena entry {idx} missing 'deck_html_path': {entry}")
        label = entry.get("label") or Path(deck_p).stem
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.lower()).strip("_") or f"deck_{idx}"
        sub_out = decks_work / f"{idx:02d}_{slug}"

        ev = evaluate_deck(
            deck_html_path=Path(deck_p),
            bundle_path=entry.get("bundle_path"),
            style_dna_path=entry.get("style_dna_path"),
            label=label,
            out_dir=sub_out,
        )
        raw_results.append(ev)

    elos, matrix = compute_pairwise_elo(raw_results, base_elo=1000.0, k_factor=32.0)
    for i, ev in enumerate(raw_results):
        ev["elo"] = elos[i]

    order = sorted(
        range(len(raw_results)),
        key=lambda i: (raw_results[i]["elo"], raw_results[i]["objective_score"]),
        reverse=True,
    )
    leaderboard = [raw_results[i] for i in order]
    ranked_matrix = [[matrix[i][j] for j in order] for i in order]

    # Strip base64 thumbnails from JSON summary to keep eval_summary.json lightweight & readable
    json_leaderboard = []
    for r in leaderboard:
        copy_r = {k: v for k, v in r.items() if k != "thumbnails"}
        json_leaderboard.append(copy_r)

    html_payload = {
        "leaderboard": leaderboard,
        "pairwise_matrix_ranked": ranked_matrix,
    }
    report_html_path = target_dir / "eval_report.html"
    report_html_path.write_text(_render_eval_report_html(html_payload), encoding="utf-8")

    summary: dict[str, Any] = {
        "entry_count": len(leaderboard),
        "winner": leaderboard[0]["label"] if leaderboard else None,
        "winner_elo": leaderboard[0]["elo"] if leaderboard else None,
        "winner_objective_score": leaderboard[0]["objective_score"] if leaderboard else None,
        "eval_report_html": str(report_html_path),
        "pairwise_labels": [r["label"] for r in leaderboard],
        "pairwise_matrix": ranked_matrix,
        "leaderboard": json_leaderboard,
    }
    summary_json_path = target_dir / "eval_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Self-Test Arena (Raw Cadru Export vs Rigid Cookie-Cutter vs Studio Swarm v2)
# ---------------------------------------------------------------------------

def _build_selftest_arena(base_dir: Path) -> tuple[list[dict[str, Any]], Path]:
    from studio.adversarial_inject import BASELINE_BUNDLE, BASELINE_HTML, build_baseline_deck

    style_dna = {
        "style_class": "NATIVE_STYLE",
        "theme_family": "paper-diorama",
        "fonts": {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"},
        "palette": {
            "bg_primary": "#3b6b6e",
            "bg_secondary": "#232936",
            "bg_tertiary": "#7f2e29",
            "surface_card": "#efe4df",
            "surface_alt": "#fffaf5",
            "accent_primary": "#d46839",
            "accent_warm": "#d4b448",
            "ink_light": "#f6f2ea",
            "ink_dark": "#2b2422",
        },
    }
    dna_path = base_dir / "style_dna.json"
    dna_path.write_text(json.dumps(style_dna, indent=2), encoding="utf-8")

    # 1. Studio Swarm v2 (Art-Directed 4-slide deck: Cover + 3-Card + Vector Chart + Synthesis Statement)
    studio_dir = base_dir / "studio_v2"
    studio_deck, bundle_path = build_baseline_deck(studio_dir)
    extra_slide = """
<!-- Slide 4: Synthesis Equation & Architectural Takeaway -->
<section class="slide" data-layout="synthesis-diagram" style="background:#3b6b6e;color:#f6f2ea;display:grid;grid-template-rows:auto 1fr auto;gap:28px;">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <span class="kicker">Synthesis · 28:40</span>
    <span style="font-size:20px;color:#efe4df;"> Boulder 1,655 m → Mount Blue Sky 4,326 m </span>
  </div>
  <div style="display:grid;grid-template-columns:1.1fr 0.9fr;gap:44px;align-items:center;">
    <svg viewBox="0 0 720 340" width="100%" height="320" role="img" aria-label="Gravitational potential diagram">
      <rect x="16" y="16" width="688" height="308" rx="18" fill="#24484b" stroke="#d4b448" stroke-width="2"/>
      <path d="M 70 265 Q 240 260 360 175 T 645 85" fill="none" stroke="#d46839" stroke-width="6"/>
      <circle cx="130" cy="258" r="14" fill="#efe4df"/>
      <circle cx="595" cy="96" r="14" fill="#d4b448"/>
      <line x1="130" y1="258" x2="595" y2="96" stroke="#f6f2ea" stroke-width="2" stroke-dasharray="8 6"/>
      <text x="95" y="298" fill="#f6f2ea" font-size="20" font-weight="700">Boulder (1,655 m)</text>
      <text x="435" y="72" fill="#f6f2ea" font-size="20" font-weight="700">Summit (4,326 m)</text>
      <text x="275" y="218" fill="#d4b448" font-size="22" font-weight="700">Δf / f = 2.885 × 10⁻¹³</text>
    </svg>
    <div class="card" data-card="true" style="background:#efe4df;color:#2b2422;">
      <div class="metric">25 ns</div>
      <h3>Daily Relativistic Offset</h3>
      <p>Optical lattice clocks resolve gravitational potential differences across human-scale elevation changes.</p>
    </div>
  </div>
  <div style="font-size:19px;color:#efe4df;">Verified across 1,420 comb intervals · 31:30</div>
</section>
</body>
"""
    studio_deck.write_text(BASELINE_HTML.replace("</body>", extra_slide, 1), encoding="utf-8")

    # 2. Rigid Cookie-Cutter Template (Monotonous: repeats identical 3-box white layout 4 times)
    rigid_dir = base_dir / "rigid_template"
    rigid_dir.mkdir(parents=True, exist_ok=True)
    rigid_slides = []
    for idx, (ts, h_txt) in enumerate(
        [
            ("02:10", "Slide One: Standard Corporate Template Layout"),
            ("08:20", "Slide Two: Identical Three-Column Box Structure"),
            ("16:40", "Slide Three: Same Monotonous Grid Every Page"),
            ("26:10", "Slide Four: Zero Visual Variety Or Vector Figures"),
        ],
        start=1,
    ):
        rigid_slides.append(
            f"""
            <section class="slide" data-layout="cookie-3col">
              <h2>{h_txt}</h2>
              <div class="row">
                <div class="card"><h3>Point A</h3><p>Summit altitude is 4,326 m with optical comb lock.</p></div>
                <div class="card"><h3>Point B</h3><p>Reference lab sits at 1,655 m in Boulder facility.</p></div>
                <div class="card"><h3>Point C</h3><p>Laser carrier runs at 518 THz over {ts}.</p></div>
              </div>
            </section>
            """
        )
    rigid_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      * {{ box-sizing:border-box; margin:0; padding:0; }}
      section.slide {{ width:1920px; height:1080px; background:#f5f5f5; color:#222; font-family:sans-serif; padding:90px; }}
      h2 {{ font-size:34px; margin-bottom:50px; color:#222; }}
      .row {{ display:grid; grid-template-columns:repeat(3,1fr); gap:30px; }}
      .card {{ background:#ffffff; border:1px solid #ddd; padding:36px; height:560px; }}
      .card h3 {{ font-size:26px; margin-bottom:16px; }}
      .card p {{ font-size:22px; color:#444; line-height:1.4; }}
    </style></head><body>{''.join(rigid_slides)}</body></html>"""
    rigid_deck = rigid_dir / "deck.html"
    rigid_deck.write_text(rigid_html, encoding="utf-8")

    # 3. Raw Unverified Export (Cadru-like plain white repetitive screenshot paste + blurry frame + low-contrast footer)
    raw_dir = base_dir / "raw_export"
    (raw_dir / "assets").mkdir(parents=True, exist_ok=True)
    # Create a blurry low-res frame pasted repeatedly across slides
    blurry = np.full((90, 160, 3), 150, dtype=np.uint8)
    blurry[30:60, 40:120] = 175
    Image.fromarray(blurry, mode="RGB").resize((640, 360), Image.Resampling.BILINEAR).save(
        raw_dir / "assets" / "blurry_grab.jpg", quality=45
    )
    raw_slides = []
    for idx in range(1, 5):
        raw_slides.append(
            f"""
            <section class="on">
              <div class="pic"><img src="assets/blurry_grab.jpg" alt="frame"></div>
              <div class="txt">
                <h2>Raw Frame Dump Slide {idx}</h2>
                <ul>
                  <li>Unedited transcript bullet one repeating raw frame capture at 4,326 m and excessive wordiness across lines of plain unstyled white slide background with weak visual hierarchy and repetitive layout structure.</li>
                  <li>Unedited transcript bullet two mentioning 518 THz and hallucinated ungrounded 93847 cycle count with zero vector diagrams.</li>
                </ul>
              </div>
              <footer style="position:absolute;left:60px;bottom:24px;font-size:15px;color:#d6d9e0;">Chapter · 0{idx}:00</footer>
            </section>
            """
        )
    raw_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
      * {{ box-sizing:border-box; margin:0; padding:0; }}
      section {{ display:none; width:1920px; height:1080px; background:#ffffff; color:#1c1f26; font-family:sans-serif; padding:70px 90px; grid-template-columns:1fr 1fr; gap:50px; align-items:center; position:relative; }}
      section.on {{ display:grid; }}
      .pic img {{ width:100%; border-radius:8px; }}
      h2 {{ font-size:28px; margin-bottom:18px; }}
      li {{ font-size:22px; line-height:1.4; margin:12px 0; color:#2b303b; }}
    </style></head><body><div id="deck">{''.join(raw_slides)}</div></body></html>"""
    raw_deck = raw_dir / "deck.html"
    raw_deck.write_text(raw_html, encoding="utf-8")

    entries = [
        {"label": "Raw Unverified Export", "deck_html_path": raw_deck, "bundle_path": bundle_path, "style_dna_path": dna_path},
        {"label": "Rigid Cookie-Cutter Template", "deck_html_path": rigid_deck, "bundle_path": bundle_path, "style_dna_path": dna_path},
        {"label": "Studio Swarm v2 (Art-Directed)", "deck_html_path": studio_deck, "bundle_path": bundle_path, "style_dna_path": dna_path},
    ]
    return entries, base_dir / "arena_out"


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] != "--selftest":
        deck_p = Path(sys.argv[1])
        bundle_p = Path(sys.argv[sys.argv.index("--bundle") + 1]) if "--bundle" in sys.argv else None
        dna_p = Path(sys.argv[sys.argv.index("--style") + 1]) if "--style" in sys.argv else None
        res = evaluate_deck(deck_p, bundle_path=bundle_p, style_dna_path=dna_p)
        print(json.dumps({k: v for k, v in res.items() if k != "thumbnails"}, indent=2, ensure_ascii=False))
        return

    print("=== Objective Evaluation Harness & Pairwise Elo Arena Self-Test ===")
    tmp_root = Path(tempfile.mkdtemp(prefix="studio_eval_arena_"))
    try:
        entries, arena_out = _build_selftest_arena(tmp_root)
        summary = run_arena_benchmark(entries, arena_out)

        print("-" * 100)
        print(f"{'Rank':<6}{'Deck Entry':<34}{'Elo':>8}{'Score':>9}{'Pass%':>9}{'Spat':>7}{'Typo':>7}{'Var':>7}{'Vec':>7}{'Styl':>7}")
        print("-" * 100)
        for idx, item in enumerate(summary["leaderboard"], start=1):
            ss = item["sub_scores"]
            print(
                f"#{idx:<5}{item['label']:<34}{item['elo']:>8.1f}{item['objective_score']:>9.1f}"
                f"{item['physics_pass_rate']:>8.1f}%{ss['spatial_balance']:>7.1f}{ss['typography_clarity']:>7.1f}"
                f"{ss['compositional_variety']:>7.1f}{ss['visual_vector_craft']:>7.1f}{ss['style_and_grounding']:>7.1f}"
            )
        print("-" * 100)

        by_label = {r["label"]: r for r in summary["leaderboard"]}
        studio = by_label["Studio Swarm v2 (Art-Directed)"]
        rigid = by_label["Rigid Cookie-Cutter Template"]
        raw = by_label["Raw Unverified Export"]

        assert Path(summary["eval_report_html"]).is_file(), "eval_report.html missing"
        assert (arena_out / "eval_summary.json").is_file(), "eval_summary.json missing"
        assert studio["physics_passed"] is True, "Studio Swarm v2 must pass all physics axioms"
        assert studio["objective_score"] > rigid["objective_score"] > raw["objective_score"], "Expected Studio > Rigid > Raw objective_score"
        assert studio["elo"] > rigid["elo"] > raw["elo"], "Expected Studio > Rigid > Raw Elo"
        assert studio["sub_scores"]["compositional_variety"] >= 15.0, "Art-directed deck should score high on compositional variety"
        assert rigid["sub_scores"]["compositional_variety"] <= 7.5, "Cookie-cutter deck should score low on compositional variety"

        print(
            f"Self-Test Verified: Winner='{summary['winner']}' "
            f"(Elo={studio['elo']:.1f}, Score={studio['objective_score']:.1f}/100, "
            f"Variety={studio['sub_scores']['compositional_variety']:.1f}/20 vs Rigid={rigid['sub_scores']['compositional_variety']:.1f}/20)"
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
