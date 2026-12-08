"""3-Axis Style Router, Brand Trust v5, Polarity Coupling & Frozen StyleSpec v2 Builder.

Implements the Master Plan v5 WP-D decision pipeline:
  1. Per-shot duration-weighted media classification (`DESIGNED | SLIDES | SCREEN | BOARD | CAMERA`)
     with Bokeh Guard (<=24 quantized bins covering >=85% pixels + no foreground face for DESIGNED),
     IDE Rectilinear Detector (`SCREEN`), and Surface Dominance (non-CAMERA >= 20% owns polarity).
  2. Content Shape (7) + Data Policy (3) + Tone/Domain classifier: fast deterministic heuristic
     + optional 1 cached Sonnet call (strict 6s timeout, clean deterministic fallback).
  3. Brand Trust v5 precedence:
       upload > intro/outro window [0,30s]U[D-30s,D] + corner-logo tile > designed flat-region > abstain
     Excludes HUD, PIP, captions, sponsors, third-party platform logos, and multi-entity liveries.
  4. Brand-Band Mode + Polarity Coupling (Rule R4+):
       - Max hue drift ΔE_OK <= 0.04; if accent_text >= 4.5:1 fails within 0.04, demote to BRAND_BAND
         (true brand hue preserved on filled bands/badges, NEVER olive yellow or salmon crimson).
       - Polarity coupling re-ranks Top-3: bright yellow (L_ok > 0.78) prefers dark;
         deep crimson/navy (L_ok < 0.45) prefers light/warm-paper.
  5. Derived constraints (`evidence_mode`) + 4 Variation Dials + deterministic `sha256` freeze
     written atomically to `runs/<slug>/session/style_spec.json` and `provenance.json`.

Rule R6 compliance: ZERO `#rrggbb` hex literals in this module (all palette tokens originate
from `studio/style_archetypes.py` or OKLab/RGB computation).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from studio.font_truth import (
    list_available_families,
    load_font_manifest,
    resolve_font_file,
)
from studio.style_archetypes import (
    ARCHETYPES,
    BLACK_HEX,
    CONTENT_SHAPES,
    DATA_POLICIES,
    WHITE_HEX,
    filter_compatible_archetypes,
    get_archetype,
    hex_to_oklab,
    hex_to_rgb,
    min_cvd_delta_e,
    oklab_distance,
    oklab_lch,
    oklab_to_hex,
    resolve_archetype_id,
    rgb_to_hex,
    srgb_to_oklab,
    validate_style_spec,
    wcag_contrast,
)

MEDIA_CLASSES: tuple[str, ...] = ("DESIGNED", "SLIDES", "SCREEN", "BOARD", "CAMERA")

# Third-party platform / default template RGB signatures to block from brand adoption (Rule R1/R10)
_THIRD_PARTY_PLATFORM_RGBS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("zoom_blue", (45, 140, 255)),
    ("vscode_blue", (0, 122, 204)),
    ("office_default_blue", (68, 114, 196)),
    ("teams_purple", (98, 100, 167)),
    ("youtube_red", (255, 0, 0)),
    ("nordvpn_blue", (70, 135, 255)),
)

_SPONSOR_RE = re.compile(
    r"\b(nordvpn|expressvpn|surfshark|squarespace|brilliant\.org|betterhelp|"
    r"audible|athletic\s*greens|ag1|raid\s*shadow|sponsor|sponsored\s+by|"
    r"promo\s*code|discount\s*code|use\s+code|link\s+in\s+(?:the\s+)?description)\b",
    re.IGNORECASE,
)

_CODE_IDE_RE = re.compile(
    r"(\bdef\s+\w+\s*\(|\basync\s+def\s+\w+\s*\(|\bclass\s+\w+\s*[:({]|"
    r"\bfrom\s+[\w.]+\s+import\s+\w+|\bimport\s+(?:os|sys|re|json|math|numpy|pandas|torch|typing|react|\{[^}]+\}|[\w.]+\s+as\s+\w+)|"
    r"\b(?:const|let|var)\s+\w+\s*=|\bfunction\s+\w+\s*\(|\bfn\s+\w+\s*\(|=>\s*[{(]|"
    r"\breturn\s+(?:None|True|False|null|true|false|await\b|new\b|[\w.]+\s*\()|"
    r"\bvs\s*code\b|visual\s+studio\s+code|\b(?:pycharm|intellij|neovim|jupyter\s+notebook)\b|"
    r"[\w/-]+\.(?:py|ts|tsx|js|jsx|rs|go|cpp|hpp|java|json|yaml|yml|toml|sh)\b|"
    r"\b(?:npm|pip|pip3|cargo|pytest|git|docker|kubectl|uvicorn|webpack|vite)\s+"
    r"(?:install|run|build|test|commit|push|pull|clone|exec|apply|compose|init|add|start|dev|status)\b|"
    r"\$\s+(?:cd|ls|git|npm|pip|python|python3|curl|docker|kubectl|cargo|pytest|make|ssh|cat|grep)\b)",
    re.IGNORECASE,
)

_MATH_BOARD_RE = re.compile(
    r"(\btheorem\b|\bproof\b|\blemma\b|\bcorollary\b|\bdefinition\b|\baxiom\b|"
    r"\bpeano\b|\bg[oö]del\b|\bl[oö]b\b|\bintegral\b|\bderivative\b|\bmatrix\b|"
    r"\beigenvalue\b|\bhilbert\b|\bmanifold\b|\bcalculus\b|\bchalkboard\b|\bblackboard\b|"
    r"\bwhiteboard\b|\bequation\b|[∀∃∑∫∂∇≤≥≠≈∈⊂⇒⇔])",
    re.IGNORECASE,
)

_FINANCE_RE = re.compile(
    r"\b(earnings|revenue|ebitda|yoy|qoq|gaap|non-gaap|eps|guidance|operating\s+margin|"
    r"gross\s+margin|net\s+income|free\s+cash\s+flow|fiscal\s+quarter|investor\s+call|"
    r"quarterly\s+results|basis\s+points|arr|mrr|balance\s+sheet|shareholder|dividend)\b",
    re.IGNORECASE,
)

_CLINICAL_RE = re.compile(
    r"\b(clinical\s+trial|randomized|placebo|p-value|confidence\s+interval|cohort|"
    r"dosage|mg/dl|patients|biomarker|fda|adverse\s+events|mortality|hazard\s+ratio|"
    r"epidemiology|double-blind|medical|diagnosis|pathology|treatment\s+arm|efficacy)\b",
    re.IGNORECASE,
)

_SPORTS_F1_RE = re.compile(
    r"\b(formula\s*1|f1|grand\s+prix|pit\s+stop|safety\s+car|lap\s+\d+|fastest\s+lap|"
    r"verstappen|hamilton|leclerc|norris|perez|ferrari|mercedes|red\s+bull|mclaren|"
    r"drs|championship|qualifying|podium|overtake|telemetry|tyre|tire\s+strategy|"
    r"match\s+recap|scoreboard|quarterfinal|semifinal|championship\s+race)\b",
    re.IGNORECASE,
)

_PODCAST_RE = re.compile(
    r"\b(podcast|interview|welcome\s+back\s+to\s+the\s+show|my\s+guest\s+today|"
    r"thanks\s+for\s+having\s+me|episode\s+\d+|host|conversation|let's\s+talk\s+about|"
    r"studio\s+mic|panel\s+discussion|fireside\s+chat)\b",
    re.IGNORECASE,
)

_DECISIONS_RE = re.compile(
    r"\b(all-hands|action\s+item|action\s+items|decision\s+log|open\s+questions|"
    r"follow-up|owner|deadline|next\s+steps|sprint\s+\d+|retrospective|standup|"
    r"blockers|sign-off|roadmap\s+review|meeting\s+notes|quarterly\s+planning)\b",
    re.IGNORECASE,
)

_PROCESS_RE = re.compile(
    r"\b(step\s+1|step\s+2|how\s+to|tutorial|walkthrough|onboarding|sop|checklist|"
    r"recipe|ingredients|preheat|chord\s+progression|fretboard|practice\s+routine|"
    r"setup|install|configure|workflow|procedure|compliance\s+training|guide)\b",
    re.IGNORECASE,
)

_COMPARISON_RE = re.compile(
    r"\b(versus|\bvs\.?\b|compared\s+to|comparison|benchmark|pros\s+and\s+cons|"
    r"trade-?off|option\s+a|option\s+b|before\s+and\s+after|case\s+study|"
    r"head-to-head|alternative|winner)\b",
    re.IGNORECASE,
)

_SHOWCASE_RE = re.compile(
    r"\b(introducing|launching|product\s+demo|product\s+tour|new\s+feature|"
    r"announcement|campaign|brand\s+film|release\s+notes|pricing|try\s+it\s+now|"
    r"get\s+started|demo\s+day|keynote\s+launch|saas\s+demo)\b",
    re.IGNORECASE,
)

_CHRONOLOGY_RE = re.compile(
    r"\b(timeline|chronology|history\s+of|evolution\s+of|century|decade|"
    r"year\s+by\s+year|lap\s+by\s+lap|race\s+recap|event\s+recap|first\s+half|"
    r"second\s+half|turning\s+point|era|milestone)\b",
    re.IGNORECASE,
)

_SCIENCE_EXPLAINER_RE = re.compile(
    r"\b(veritasium|3blue1brown|smartereveryday|relativity|quantum|physics|spacetime|"
    r"gravity|photon|laser|interferometer|atomic\s+clock|experiment|entropy|"
    r"thermodynamics|astronomy|cosmology|black\s+hole|electromagnetic|optics|"
    r"particle|electron|wavelength|paper\s+diorama|why\s+does|how\s+does|paradox|scientific)\b",
    re.IGNORECASE,
)

_CHAPTER_CARD_RE = re.compile(
    r"\b(chapter|part|act|section)\s+(\d+|[ivx]+|one|two|three|four|five)\b",
    re.IGNORECASE,
)

_COOKING_CRAFT_RE = re.compile(
    r"\b(recipe|cooking|bake|baking|kitchen|ingredients|simmer|saute|guitar|"
    r"chord|fret|woodworking|diy|craft|design\s+studio|fashion|lookbook|styling|"
    r"interior|ceramic|atelier)\b",
    re.IGNORECASE,
)

_PLAYFUL_RE = re.compile(
    r"\b(fun|kids|classroom|beginner|easy\s+way|tricks|hacks|quiz|challenge|"
    r"colorful|cartoon|animated\s+explainer|kurzgesagt|playful)\b",
    re.IGNORECASE,
)

_COMPLIANCE_RE = re.compile(
    r"\b(compliance|regulatory|audit|legal|gdpr|hipaa|sox|policy\s+mandate|"
    r"security\s+training|mandatory\s+training)\b",
    re.IGNORECASE,
)

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


# ==============================================================================
# 1. Atomic I/O & Helpers
# ==============================================================================

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file in same directory + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _normalize_hex(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not _HEX_RE.match(s):
        return None
    return ("#" + s.lstrip("#")).lower()


def _in_skips(t_s: float, skips: list[dict[str, Any]]) -> bool:
    for sk in skips:
        s0 = float(sk.get("start_s", -1.0))
        s1 = float(sk.get("end_s", -1.0))
        if s0 <= t_s <= s1:
            return True
    return False


def _shot_ocr_text(shot: dict[str, Any]) -> str:
    lines = shot.get("ocr_lines") or []
    parts = [str(ln.get("t", "")) for ln in lines if isinstance(ln, dict)]
    if not parts and shot.get("ocr_text"):
        parts.append(str(shot["ocr_text"]))
    return " ".join(parts).strip()


def _max_face_area(shot: dict[str, Any], ignore_pip: bool = True) -> float:
    faces = shot.get("faces") or []
    flags = set(shot.get("flags") or [])
    best = 0.0
    for f in faces:
        if not isinstance(f, dict):
            continue
        w = float(f.get("w", 0.0))
        h = float(f.get("h", 0.0))
        area = max(0.0, w * h)
        # Small corner PIP face (<= 5% area) does not turn a slide/screen into a talking head
        if ignore_pip and "pip" in flags and area <= 0.055:
            continue
        if area > best:
            best = area
    return best


def _resolve_shot_image_path(shot: dict[str, Any], session_dir: Path) -> Path | None:
    for key in ("frame_rel", "thumb_rel", "frame_path", "thumb_path"):
        rel = shot.get(key)
        if not rel:
            continue
        p = Path(str(rel))
        if not p.is_absolute():
            cand1 = session_dir / p
            if cand1.is_file():
                return cand1
            cand2 = session_dir.parent / p
            if cand2.is_file():
                return cand2
        elif p.is_file():
            return p
    return None


def _is_third_party_platform_color(hex_col: str) -> str | None:
    for name, rgb in _THIRD_PARTY_PLATFORM_RGBS:
        ref = rgb_to_hex(rgb)
        if oklab_distance(hex_col, ref) < 0.055:
            return name
    return None


def _is_skin_tone(hex_col: str) -> bool:
    r, g, b = hex_to_rgb(hex_col)
    if r > 95 and g > 40 and b > 20 and r > g > b and (r - min(g, b)) > 15 and abs(r - g) > 12:
        L, C, h = oklab_lch(hex_col)
        h_deg = math.degrees(h)
        if 0.45 <= L <= 0.85 and 0.03 <= C <= 0.12 and 25.0 <= h_deg <= 75.0:
            return True
    return False


# ==============================================================================
# 2. Pixel Analysis: Bokeh Guard, IDE Rectilinear Detector & Flat-Region Hue Stats
# ==============================================================================

def analyze_frame_pixels(
    img_path: Path,
    region_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract deterministic visual descriptors from a shot frame/thumb.

    Computes:
      - `mean_luma`: [0..1]
      - `flat_frac`: fraction of interior pixels with gradient < 5
      - `chromatic_flat_ratio`: fraction of interior flat pixels with L > 0.25 & C > 0.05
      - `bins_85`: number of 4-bit quantized RGB bins needed to cover 85% of interior pixels
        (Bokeh guard: smooth LED bokeh fails `bins_85 <= 24` -> classified as CAMERA)
      - `rectilinear_score`: axis-aligned strong H/V edge structure (IDE / UI detector)
      - `circular_hue_std_deg`: circular hue dispersion among saturated flat pixels
      - `dominant_flat_hex`: highest-share non-neutral flat color (if any)
    """
    with Image.open(img_path) as im:
        rgb_im = im.convert("RGB").resize((160, 90), Image.BILINEAR)
    arr = np.asarray(rgb_im, dtype=float)

    # Mask HUD, PIP, and caption bands from region_map before computing color metrics
    h_px, w_px = arr.shape[:2]
    mask = np.ones((h_px, w_px), dtype=bool)
    mask[:5, :] = False
    mask[-5:, :] = False
    mask[:, :6] = False
    mask[:, -6:] = False

    rm = region_map or {}
    for tile_key in ("hud_tiles", "pip_tiles"):
        for tile in rm.get(tile_key) or []:
            if isinstance(tile, (list, tuple)) and len(tile) >= 2:
                # 4x4 tile grid coordinates [tx, ty] (0..3)
                tx, ty = int(tile[0]), int(tile[1])
                if 0 <= tx < 4 and 0 <= ty < 4:
                    y0, y1 = int(ty * h_px / 4), int((ty + 1) * h_px / 4)
                    x0, x1 = int(tx * w_px / 4), int((tx + 1) * w_px / 4)
                    mask[y0:y1, x0:x1] = False

    cap = rm.get("captions_band")
    if isinstance(cap, dict):
        cy0 = int(max(0.0, min(1.0, float(cap.get("y", 0.80)))) * h_px)
        cy1 = int(max(0.0, min(1.0, float(cap.get("y", 0.80)) + float(cap.get("h", 0.20)))) * h_px)
        mask[cy0:cy1, :] = False

    if int(mask.sum()) < 200:
        mask[5:-5, 6:-6] = True

    gray = arr.mean(axis=2)
    dx = np.abs(gray[:-1, :-1] - gray[:-1, 1:])
    dy = np.abs(gray[:-1, :-1] - gray[1:, :-1])
    gm = np.maximum(dx, dy)
    m_inner = mask[:-1, :-1]

    flat_mask = (gm < 5.0) & m_inner
    flat_frac = float(flat_mask.sum() / max(1, int(m_inner.sum())))

    # Rectilinear edge detector (IDE panes / window dividers / tables)
    strong_h = (dy > 18.0) & (dx < 6.0) & m_inner
    strong_v = (dx > 18.0) & (dy < 6.0) & m_inner
    strong_any = (gm > 18.0) & m_inner
    rectilinear_ratio = float((strong_h.sum() + strong_v.sum()) / max(1, int(strong_any.sum())))
    # Also check long horizontal/vertical divider runs
    row_h_runs = (strong_h.mean(axis=1) > 0.35).sum()
    col_v_runs = (strong_v.mean(axis=0) > 0.30).sum()
    rectilinear_score = round(
        min(1.0, rectilinear_ratio * 0.65 + min(1.0, (row_h_runs + col_v_runs) / 6.0) * 0.35),
        4,
    )

    # Bokeh Guard: 4-bit quantized RGB histogram -> bins needed to cover >= 85% of active pixels
    active_rgb = arr[mask].astype(np.uint8)
    q = (active_rgb[:, 0] >> 4).astype(np.int32) * 256 + (active_rgb[:, 1] >> 4).astype(np.int32) * 16 + (active_rgb[:, 2] >> 4).astype(np.int32)
    counts = np.bincount(q)
    counts_sorted = np.sort(counts)[::-1]
    cum = np.cumsum(counts_sorted) / max(1, len(active_rgb))
    bins_85 = int(np.searchsorted(cum, 0.85) + 1)

    # OKLab analysis on flat interior pixels
    lab_all = srgb_to_oklab(arr[:-1, :-1])
    L_arr = lab_all[..., 0]
    C_arr = np.hypot(lab_all[..., 1], lab_all[..., 2])
    mean_luma = float(L_arr[m_inner].mean()) if m_inner.any() else 0.5

    chrom_flat_mask = flat_mask & (L_arr > 0.25) & (C_arr > 0.05)
    chromatic_flat_ratio = float(chrom_flat_mask.sum() / max(1, int(m_inner.sum())))

    # Circular hue dispersion among saturated flat pixels + multi-color flat swatches
    sat_flat = flat_mask & (C_arr > 0.065) & (L_arr > 0.16) & (L_arr < 0.94)
    circular_hue_std_deg = 0.0
    dominant_flat_hex: str | None = None
    dominant_flat_share = 0.0
    top_flat_colors: list[dict[str, Any]] = []
    dark_chromatic_hex: str | None = None
    inner_count = max(1, int(m_inner.sum()))

    if int(sat_flat.sum()) >= 25:
        a_s = lab_all[..., 1][sat_flat]
        b_s = lab_all[..., 2][sat_flat]
        angles = np.arctan2(b_s, a_s)
        R = float(np.hypot(np.cos(angles).mean(), np.sin(angles).mean()))
        circular_hue_std_deg = round(math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-6))))), 2)

        # Quantize saturated flat pixels to extract top distinct flat hue clusters
        sat_rgb = arr[:-1, :-1][sat_flat].astype(np.uint8)
        sq = (sat_rgb[:, 0] >> 4).astype(np.int32) * 256 + (sat_rgb[:, 1] >> 4).astype(np.int32) * 16 + (sat_rgb[:, 2] >> 4).astype(np.int32)
        sc = np.bincount(sq)
        order = np.argsort(sc)[::-1]
        for bin_id in order[:24]:
            cnt = int(sc[bin_id])
            if cnt < 18:
                break
            bin_mask = sq == int(bin_id)
            med_rgb = np.median(sat_rgb[bin_mask], axis=0)
            cand_hex = rgb_to_hex(med_rgb)
            share_val = round(float(cnt / inner_count), 4)
            if dominant_flat_hex is None:
                dominant_flat_hex = cand_hex
                dominant_flat_share = share_val
            if _is_third_party_platform_color(cand_hex) or _is_skin_tone(cand_hex):
                continue
            if all(oklab_distance(cand_hex, ex["hex"]) >= 0.085 for ex in top_flat_colors):
                top_flat_colors.append({"hex": cand_hex, "share": share_val})
                if len(top_flat_colors) >= 6:
                    break

    # Detect deepest saturated chromatic flat color (for dark_panel harmonization)
    dark_chrom = flat_mask & (C_arr >= 0.035) & (L_arr >= 0.14) & (L_arr <= 0.44)
    if int(dark_chrom.sum()) >= max(24, int(0.015 * inner_count)):
        d_rgb = arr[:-1, :-1][dark_chrom].astype(np.uint8)
        dq = (d_rgb[:, 0] >> 4).astype(np.int32) * 256 + (d_rgb[:, 1] >> 4).astype(np.int32) * 16 + (d_rgb[:, 2] >> 4).astype(np.int32)
        dc = np.bincount(dq)
        for dbin in np.argsort(dc)[::-1][:8]:
            if int(dc[dbin]) < 20:
                break
            d_med = np.median(d_rgb[dq == int(dbin)], axis=0)
            d_hex = rgb_to_hex(d_med)
            if _is_third_party_platform_color(d_hex) or _is_skin_tone(d_hex):
                continue
            dark_chromatic_hex = d_hex
            break

    return {
        "mean_luma": round(mean_luma, 4),
        "flat_frac": round(flat_frac, 4),
        "chromatic_flat_ratio": round(chromatic_flat_ratio, 4),
        "bins_85": bins_85,
        "rectilinear_score": rectilinear_score,
        "circular_hue_std_deg": circular_hue_std_deg,
        "dominant_flat_hex": dominant_flat_hex,
        "dominant_flat_share": dominant_flat_share,
        "top_flat_colors": top_flat_colors,
        "dark_chromatic_hex": dark_chromatic_hex,
    }


def _sample_corner_logo_hex(
    img_path: Path,
    corner_tile: list[int] | tuple[int, int] | None = None,
) -> str | None:
    """Extract dominant saturated non-neutral color from a corner-logo tile or intro/outro card."""
    with Image.open(img_path) as im:
        rgb_im = im.convert("RGB").resize((240, 135), Image.BILINEAR)
    arr = np.asarray(rgb_im, dtype=float)
    h_px, w_px = arr.shape[:2]

    if corner_tile and len(corner_tile) >= 2:
        tx, ty = int(corner_tile[0]), int(corner_tile[1])
        if 0 <= tx < 4 and 0 <= ty < 4:
            y0, y1 = int(ty * h_px / 4), int((ty + 1) * h_px / 4)
            x0, x1 = int(tx * w_px / 4), int((tx + 1) * w_px / 4)
            arr = arr[y0:y1, x0:x1]
    else:
        arr = arr[10:-10, 12:-12]

    flat_rgb = arr.reshape(-1, 3)
    if len(flat_rgb) < 16:
        return None
    lab = srgb_to_oklab(flat_rgb)
    L = lab[:, 0]
    C = np.hypot(lab[:, 1], lab[:, 2])
    sat = (C >= 0.085) & (L >= 0.18) & (L <= 0.94)
    if int(sat.sum()) < max(10, int(0.015 * len(flat_rgb))):
        return None

    sat_rgb = flat_rgb[sat].astype(np.uint8)
    q = (sat_rgb[:, 0] >> 4).astype(np.int32) * 256 + (sat_rgb[:, 1] >> 4).astype(np.int32) * 16 + (sat_rgb[:, 2] >> 4).astype(np.int32)
    counts = np.bincount(q)
    top_bin = int(np.argmax(counts))
    med = np.median(sat_rgb[q == top_bin], axis=0)
    cand = rgb_to_hex(med)
    if _is_skin_tone(cand):
        return None
    return cand


# ==============================================================================
# 3. Per-Shot Media Classifier & Surface Dominance
# ==============================================================================

def classify_session_media(
    session: dict[str, Any],
    session_dir: Path,
) -> dict[str, Any]:
    """Duration-weighted per-shot media classification with Bokeh Guard, IDE detector & Surface Dominance."""
    shots = session.get("shots") or []
    skips = list(session.get("skips") or [])
    for ch in session.get("chapters") or []:
        if ch.get("is_ad"):
            skips.append({"start_s": ch.get("start_s", 0.0), "end_s": ch.get("end_s", 0.0), "label": "ad"})
    region_map = session.get("region_map") or {}

    dur_by_class: dict[str, float] = {c: 0.0 for c in MEDIA_CLASSES}
    non_cam_dark_dur = 0.0
    non_cam_light_dur = 0.0
    visual_evidence_dur = 0.0
    total_valid_dur = 0.0

    designed_shots: list[dict[str, Any]] = []
    style_frame_candidates: list[dict[str, Any]] = []
    shot_reports: list[dict[str, Any]] = []
    bokeh_blocked_count = 0
    ide_detected_count = 0
    default_template_count = 0
    hue_stds: list[float] = []

    for shot in shots:
        t_s = float(shot.get("t_s", shot.get("start_s", 0.0)))
        start_s = float(shot.get("start_s", t_s))
        end_s = float(shot.get("end_s", start_s + 5.0))
        dur = max(0.5, end_s - start_s)
        mid_s = 0.5 * (start_s + end_s)

        if _in_skips(mid_s, skips):
            continue

        ocr_text = _shot_ocr_text(shot)
        flags = set(str(f).lower() for f in (shot.get("flags") or []))
        if _SPONSOR_RE.search(ocr_text) or "sponsor" in flags:
            continue

        hint_class = str(shot.get("media_class") or "").upper()
        frame_kind = str(shot.get("frame_kind") or "none").lower()
        face_area = _max_face_area(shot, ignore_pip=True)
        ocr_lines = shot.get("ocr_lines") or []
        flat_frac = float(shot.get("flat_frac", 0.0))

        img_path = _resolve_shot_image_path(shot, session_dir)
        px_stats: dict[str, Any] = {}
        if img_path is not None:
            try:
                px_stats = analyze_frame_pixels(img_path, region_map=region_map)
                flat_frac = px_stats["flat_frac"]
            except Exception:
                px_stats = {}

        # Optional synthetic overrides in shot metadata (for unit tests without JPEG generation)
        bins_85 = int(shot.get("quantized_bins_85", px_stats.get("bins_85", 16 if flat_frac >= 0.55 else 48)))
        mean_luma = float(shot.get("mean_luma", px_stats.get("mean_luma", 0.50)))
        rectilinear = float(shot.get("rectilinear_score", px_stats.get("rectilinear_score", 0.0)))
        chrom_flat = float(shot.get("chromatic_flat_ratio", px_stats.get("chromatic_flat_ratio", 0.0)))
        hue_std = float(shot.get("circular_hue_std_deg", px_stats.get("circular_hue_std_deg", 0.0)))

        # 1. IDE / Code Screen Detector (`SCREEN`)
        code_hits = len(_CODE_IDE_RE.findall(ocr_text))
        is_ide = (
            "ide" in flags
            or "code_screen" in flags
            or (code_hits >= 2 and (rectilinear >= 0.35 or flat_frac >= 0.45 or hint_class == "SCREEN"))
            or (code_hits >= 1 and rectilinear >= 0.55 and len(ocr_lines) >= 4 and mean_luma < 0.40)
            or (hint_class == "SCREEN" and rectilinear >= 0.62 and len(ocr_lines) >= 4 and mean_luma < 0.38)
        )

        # 2. Bokeh Guard: smooth LED wall / bokeh fails `bins_85 <= 24` or has foreground face
        bokeh_fail = (
            "bokeh" in flags
            or "led_wall" in flags
            or bins_85 > 24
            or face_area >= 0.08
        )

        # 3. Classify shot media
        if is_ide or hint_class == "SCREEN":
            mclass = "SCREEN"
            if is_ide:
                ide_detected_count += 1
        elif hint_class == "BOARD" or "chalkboard" in flags or "whiteboard" in flags or (
            _MATH_BOARD_RE.search(ocr_text) and face_area < 0.25 and flat_frac < 0.72 and mean_luma < 0.42
        ):
            mclass = "BOARD"
        elif (
            (hint_class == "DESIGNED" or (chrom_flat >= 0.24 and flat_frac >= 0.48))
            and not bokeh_fail
            and "default_template" not in flags
        ):
            mclass = "DESIGNED"
        elif hint_class == "DESIGNED" and bokeh_fail:
            # Bokeh Guard caught LED/bokeh/talking-head masquerading as DESIGNED!
            mclass = "CAMERA"
            bokeh_blocked_count += 1
        elif (
            hint_class == "SLIDES"
            or frame_kind in ("frame_chart", "frame_table", "frame_stat_card")
            or (flat_frac >= 0.45 and len(ocr_lines) >= 3 and face_area < 0.14)
        ):
            mclass = "SLIDES"
        else:
            mclass = "CAMERA"
            if "bokeh" in flags or "led_wall" in flags:
                bokeh_blocked_count += 1

        if "default_template" in flags:
            default_template_count += 1

        dur_by_class[mclass] += dur
        total_valid_dur += dur

        # Polarity voting for non-CAMERA surfaces
        if mclass != "CAMERA":
            if mean_luma < 0.46 or "dark_ui" in flags or (mclass == "BOARD" and "whiteboard" not in flags and mean_luma <= 0.50):
                non_cam_dark_dur += dur
            else:
                non_cam_light_dur += dur

        # Visual evidence eligibility (evidence_mode calculation)
        is_visual_ev = (
            mclass in ("DESIGNED", "SLIDES", "SCREEN", "BOARD")
            or frame_kind in ("frame_chart", "frame_table", "frame_overlay", "frame_stat_card")
            or ("hands_demo" in flags)
        )
        if is_visual_ev:
            visual_evidence_dur += dur

        is_title_card = ("title_card" in flags) or (frame_kind == "title_card")
        is_cover = ("cover" in flags) or (frame_kind == "cover")
        is_chapter_card = bool(ocr_text and len(ocr_text) <= 95 and _CHAPTER_CARD_RE.search(ocr_text))
        dom_hex = _normalize_hex(shot.get("dominant_flat_hex")) or px_stats.get("dominant_flat_hex")
        top_colors = list(px_stats.get("top_flat_colors") or [])
        if not top_colors and dom_hex:
            top_colors = [{"hex": dom_hex, "share": float(px_stats.get("dominant_flat_share", 0.20) or 0.20)}]
        dark_chrom_hex = px_stats.get("dark_chromatic_hex")

        if mclass == "DESIGNED":
            designed_shots.append({
                "shot_id": shot.get("shot_id"),
                "t_s": t_s,
                "dur": dur,
                "dominant_flat_hex": dom_hex,
                "hue_std": hue_std,
                "img_path": str(img_path) if img_path else None,
            })
            if hue_std > 0:
                hue_stds.append(hue_std)

        # Qualifying video style frames: DESIGNED (Bokeh-guarded) OR multi-color flat-art
        # chapter/title/cover cards (strict zero-face & high flatness guard against LED bokeh)
        excluded_style_flag = bool(
            flags & {"entity_livery", "third_party_logo", "hud_only", "default_template", "bokeh", "led_wall"}
        )
        is_flat_art_title_card = (
            (is_title_card or is_cover or is_chapter_card)
            and face_area == 0.0
            and flat_frac >= 0.62
            and chrom_flat >= 0.30
            and bins_85 <= 38
        )
        if (
            not excluded_style_flag
            and not is_ide
            and mclass != "SCREEN"
            and face_area < 0.08
            and (mclass == "DESIGNED" or is_flat_art_title_card)
            and (top_colors or dom_hex)
        ):
            style_frame_candidates.append({
                "shot_id": shot.get("shot_id"),
                "t_s": round(t_s, 2),
                "dur": round(dur, 2),
                "media_class": mclass,
                "is_title_card": is_title_card,
                "is_cover": is_cover,
                "is_chapter_card": is_chapter_card,
                "dominant_flat_hex": dom_hex,
                "top_flat_colors": top_colors,
                "dark_chromatic_hex": dark_chrom_hex,
                "flat_frac": round(flat_frac, 4),
                "chromatic_flat_ratio": round(chrom_flat, 4),
                "bins_85": bins_85,
                "hue_std": hue_std,
                "ocr_text": ocr_text,
                "ocr_lines": ocr_lines,
                "img_path": str(img_path) if img_path else None,
            })

        shot_reports.append({
            "shot_id": shot.get("shot_id"),
            "t_s": round(t_s, 1),
            "dur": round(dur, 1),
            "media_class": mclass,
            "mean_luma": round(mean_luma, 3),
            "bins_85": bins_85,
            "bokeh_fail": bokeh_fail,
            "is_ide": is_ide,
        })

    denom = max(1e-6, total_valid_dur)
    shares = {c: round(dur_by_class[c] / denom, 4) for c in MEDIA_CLASSES}
    non_camera_share = round(1.0 - shares["CAMERA"], 4)
    visual_evidence_ratio = round(visual_evidence_dur / denom, 4)

    # Surface Dominance Rule (§5.2): non-CAMERA >= 20% owns polarity!
    surface_polarity: str | None = None
    if non_camera_share >= 0.20:
        surface_polarity = "dark" if non_cam_dark_dur > non_cam_light_dur else "light"

    # Dominant non-CAMERA class (if any)
    dominant_media = max(MEDIA_CLASSES, key=lambda c: shares[c]) if total_valid_dur > 0 else "CAMERA"
    non_cam_classes = [c for c in MEDIA_CLASSES if c != "CAMERA"]
    dominant_non_camera = (
        max(non_cam_classes, key=lambda c: shares[c])
        if non_camera_share >= 0.20
        else None
    )

    return {
        "shares": shares,
        "non_camera_share": non_camera_share,
        "visual_evidence_ratio": visual_evidence_ratio,
        "surface_polarity": surface_polarity,
        "dominant_media": dominant_media,
        "dominant_non_camera": dominant_non_camera,
        "designed_shots": designed_shots,
        "designed_shot_count": len(designed_shots),
        "style_frame_candidates": style_frame_candidates,
        "style_frame_count": len(style_frame_candidates),
        "total_valid_shots": len(shot_reports),
        "mean_designed_hue_std_deg": round(float(np.mean(hue_stds)), 2) if hue_stds else 0.0,
        "bokeh_blocked_count": bokeh_blocked_count,
        "ide_detected_count": ide_detected_count,
        "default_template_count": default_template_count,
        "shot_reports": shot_reports,
    }


# ==============================================================================
# 4. Content Shape (7) + Data Policy (3) + Tone/Domain Classifier
# ==============================================================================

def _build_session_corpus(session: dict[str, Any]) -> tuple[str, int]:
    video = session.get("video") or {}
    vname = str(video.get("name") or "")
    chapters = session.get("chapters") or []
    ch_text = " ".join(str(c.get("title") or "") for c in chapters if not c.get("is_ad"))

    skips = list(session.get("skips") or [])
    for c in chapters:
        if c.get("is_ad"):
            skips.append({"start_s": c.get("start_s", 0.0), "end_s": c.get("end_s", 0.0)})

    tr_parts: list[str] = []
    speakers: set[str] = set()
    for seg in session.get("transcript") or []:
        t_s = float(seg.get("t_s", 0.0))
        if _in_skips(t_s, skips):
            continue
        txt = str(seg.get("text") or "")
        if _SPONSOR_RE.search(txt):
            continue
        tr_parts.append(txt)
        sp = seg.get("speaker")
        if sp:
            speakers.add(str(sp).strip().lower())

    ocr_parts = [_shot_ocr_text(s) for s in (session.get("shots") or [])]
    corpus = " ".join([vname, vname, ch_text, ch_text, " ".join(tr_parts), " ".join(ocr_parts)])
    return corpus, len(speakers)


def classify_content_deterministic(
    session: dict[str, Any],
    media_summary: dict[str, Any],
) -> dict[str, Any]:
    """Fast deterministic Content Shape + Data Policy + Tone + Domain classifier."""
    corpus, speaker_count = _build_session_corpus(session)
    video = session.get("video") or {}
    vertical_9x16 = bool(video.get("vertical_9x16", False))
    shares = media_summary["shares"]

    fin_hits = len(_FINANCE_RE.findall(corpus))
    clin_hits = len(_CLINICAL_RE.findall(corpus))
    f1_hits = len(_SPORTS_F1_RE.findall(corpus))
    pod_hits = len(_PODCAST_RE.findall(corpus))
    dec_hits = len(_DECISIONS_RE.findall(corpus))
    proc_hits = len(_PROCESS_RE.findall(corpus))
    comp_hits = len(_COMPARISON_RE.findall(corpus))
    show_hits = len(_SHOWCASE_RE.findall(corpus))
    chron_hits = len(_CHRONOLOGY_RE.findall(corpus))
    math_hits = len(_MATH_BOARD_RE.findall(corpus))
    code_hits = len(_CODE_IDE_RE.findall(corpus))
    sci_hits = len(_SCIENCE_EXPLAINER_RE.findall(corpus))
    craft_hits = len(_COOKING_CRAFT_RE.findall(corpus))
    play_hits = len(_PLAYFUL_RE.findall(corpus))
    comply_hits = len(_COMPLIANCE_RE.findall(corpus))

    # 1. Data Policy
    if fin_hits >= 3 and fin_hits >= clin_hits:
        data_policy = "finance"
    elif clin_hits >= 3:
        data_policy = "clinical"
    else:
        data_policy = "standard"

    # 2. Content Shape scores
    shape_scores: dict[str, float] = {
        "ARGUMENT": 1.2 + 0.5 * math_hits + 0.5 * sci_hits + 0.4 * fin_hits + 0.4 * clin_hits,
        "PROCESS": 0.9 * proc_hits + 0.5 * craft_hits + (1.5 if shares["SCREEN"] >= 0.40 and show_hits < 2 else 0.0),
        "CONVERSATION": 1.4 * pod_hits + (2.5 if speaker_count >= 2 else 0.0) + (1.2 if shares["CAMERA"] >= 0.75 and media_summary["bokeh_blocked_count"] > 0 else 0.0),
        "CHRONOLOGY": 1.3 * chron_hits + 1.6 * f1_hits,
        "COMPARISON": 1.2 * comp_hits,
        "DECISIONS": 1.6 * dec_hits,
        "SHOWCASE": 1.4 * show_hits + (2.2 if vertical_9x16 else 0.0),
    }

    # Explicit metadata hint if caller supplied one (never overrides hard policy)
    hint_shape = str(session.get("content_shape_hint") or "").upper()
    if hint_shape in CONTENT_SHAPES:
        shape_scores[hint_shape] += 4.0

    content_shape = max(CONTENT_SHAPES, key=lambda s: shape_scores[s])

    # 3. Domain tag & Tone
    total_valid = max(1, int(media_summary.get("total_valid_shots", 0)))
    ide_count = int(media_summary.get("ide_detected_count", 0))
    ide_ratio = ide_count / total_valid
    designed_count = int(media_summary.get("designed_shot_count", 0))
    style_frame_count = int(media_summary.get("style_frame_count", designed_count))

    # Require genuine code/IDE dominance for dev_ide (never trigger on 1-2 stray frames
    # or English words in a science documentary)
    is_genuine_dev_ide = (
        (shares["SCREEN"] >= 0.25 and (ide_count >= 1 or code_hits >= 3))
        or (ide_count >= 2 and ide_ratio >= 0.12 and code_hits >= 2)
        or (ide_count >= 1 and ide_ratio >= 0.25 and total_valid <= 8)
        or (code_hits >= 8 and code_hits > sci_hits and shares["SCREEN"] >= 0.15)
    )

    if f1_hits >= 2:
        domain_tag, tone = "sports_f1", "energetic"
    elif data_policy == "finance":
        domain_tag, tone = "finance_earnings", "executive_formal"
    elif data_policy == "clinical":
        domain_tag, tone = "clinical_talk", "clinical"
    elif comply_hits >= 2:
        domain_tag, tone = "compliance_sop", "compliance"
    elif dec_hits >= 2:
        domain_tag, tone = "corporate_meeting", "corporate_meeting"
    elif is_genuine_dev_ide:
        domain_tag, tone = "dev_ide", "technical"
    elif pod_hits >= 2 or (speaker_count >= 2 and shares["CAMERA"] >= 0.65):
        domain_tag, tone = "podcast", "conversational"
    elif shares["BOARD"] >= 0.25 or (math_hits >= 3 and shares["DESIGNED"] < 0.25 and math_hits >= sci_hits):
        domain_tag, tone = "math_chalkboard", "academic_formal"
    elif sci_hits >= 4 or (sci_hits >= 2 and (shares["DESIGNED"] >= 0.04 or style_frame_count >= 2)):
        domain_tag, tone = "science_explainer", "documentary_craft"
    elif show_hits >= 2 or vertical_9x16:
        domain_tag, tone = "marketing_launch", "marketing"
    elif craft_hits >= 2:
        domain_tag, tone = "cooking_craft", "casual_creator"
    elif play_hits >= 2:
        domain_tag, tone = "classroom_fun", "playful"
    elif shares["SLIDES"] >= 0.35:
        domain_tag, tone = "business_webinar", "executive_formal"
    else:
        domain_tag, tone = "general", "neutral"

    return {
        "content_shape": content_shape,
        "data_policy": data_policy,
        "tone": tone,
        "domain_tag": domain_tag,
        "shape_scores": {k: round(v, 2) for k, v in shape_scores.items()},
        "source": "deterministic",
    }


def _try_cached_sonnet_classify(
    session: dict[str, Any],
    session_dir: Path,
    det_result: dict[str, Any],
    timeout_s: float = 6.0,
) -> dict[str, Any]:
    """Optional 1 cached Sonnet call (6s timeout) refining Content Shape & Data Policy.

    Skips instantaneously if offline or no `ANTHROPIC_API_KEY` is configured.
    """
    if os.environ.get("STUDIO_OFFLINE") == "1" or os.environ.get("STUDIO_ROUTER_LLM") == "0":
        return det_result

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return det_result

    corpus, _ = _build_session_corpus(session)
    digest_sample = corpus[:3500]
    cache_key = hashlib.sha256(digest_sample.encode("utf-8")).hexdigest()[:16]
    cache_path = session_dir / "router_llm_cache.json"

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") == cache_key and cached.get("content_shape") in CONTENT_SHAPES:
                merged = dict(det_result)
                merged["content_shape"] = cached["content_shape"]
                if cached.get("data_policy") in DATA_POLICIES:
                    merged["data_policy"] = cached["data_policy"]
                if cached.get("tone"):
                    merged["tone"] = str(cached["tone"])
                merged["source"] = "sonnet_cached"
                return merged
        except Exception:
            pass

    try:
        import anthropic  # type: ignore

        client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
        prompt = (
            "Classify this English video transcript excerpt into JSON ONLY:\n"
            '{"content_shape": "ARGUMENT|PROCESS|CONVERSATION|CHRONOLOGY|COMPARISON|DECISIONS|SHOWCASE", '
            '"data_policy": "standard|finance|clinical", '
            '"tone": "academic_formal|executive_formal|technical|conversational|energetic|marketing|playful|compliance|clinical|casual_creator|neutral"}\n\n'
            f"Excerpt:\n{digest_sample}"
        )
        msg = client.messages.create(
            model=os.environ.get("STUDIO_ROUTER_MODEL", "claude-sonnet-4-20250514"),
            max_tokens=120,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_txt = "".join(getattr(b, "text", "") for b in msg.content).strip()
        m = re.search(r"\{.*\}", raw_txt, re.DOTALL)
        if not m:
            return det_result
        parsed = json.loads(m.group(0))
        if parsed.get("content_shape") not in CONTENT_SHAPES:
            return det_result

        out = dict(det_result)
        out["content_shape"] = parsed["content_shape"]
        if parsed.get("data_policy") in DATA_POLICIES:
            out["data_policy"] = parsed["data_policy"]
        if isinstance(parsed.get("tone"), str) and parsed["tone"].strip():
            out["tone"] = parsed["tone"].strip().lower()
        out["source"] = "sonnet_live"
        _atomic_write_json(cache_path, {
            "cache_key": cache_key,
            "content_shape": out["content_shape"],
            "data_policy": out["data_policy"],
            "tone": out["tone"],
        })
        return out
    except Exception:
        return det_result


# ==============================================================================
# 5. Multi-Color Video Style Palette & Brand Trust v5 Engine
# ==============================================================================

def _hue_angle_deg(hex_col: str) -> float:
    _, _, h = oklab_lch(hex_col)
    return math.degrees(h) % 360.0


def _hue_diff_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _classify_warmth_from_swatches(weighted_hexes: list[tuple[float, str]]) -> str:
    """Compute dominant chromatic temperature (`warm` | `cool` | `neutral`) from weighted swatches."""
    if not weighted_hexes:
        return "neutral"
    warm_w = 0.0
    cool_w = 0.0
    total_w = 0.0
    for w, hx in weighted_hexes:
        _, C, h_rad = oklab_lch(hx)
        if C < 0.04:
            continue
        h_deg = math.degrees(h_rad) % 360.0
        total_w += w
        if 15.0 <= h_deg <= 115.0 or h_deg >= 335.0:
            warm_w += w
        elif 160.0 <= h_deg <= 290.0:
            cool_w += w
    if total_w <= 1e-6:
        return "neutral"
    if warm_w >= cool_w * 1.15 and warm_w / total_w >= 0.35:
        return "warm"
    if cool_w >= warm_w * 1.15 and cool_w / total_w >= 0.35:
        return "cool"
    return "neutral"


def extract_video_style_palette(
    session: dict[str, Any],
    session_dir: Path,
    media_summary: dict[str, Any],
    content_info: dict[str, Any],
) -> dict[str, Any]:
    """Extract multi-color palette (up to 6 distinct OKLab swatches) from video style frames.

    Prioritizes `title_card` / `cover` / chapter-card shots + `DESIGNED` shots even when
    `DESIGNED` duration share is only 3–10% of a documentary (>= 2 qualifying style frames
    with chromatic flat regions). Preserves Bokeh Guard, HUD/PIP/caption masking, skin-tone
    filtering, sponsor exclusion, and third-party platform blue blocking.
    """
    domain_tag = str(content_info.get("domain_tag") or "")
    default_tpl = int(media_summary.get("default_template_count", 0)) > 0
    candidates = list(media_summary.get("style_frame_candidates") or [])

    # Fallback compatibility when caller passed a synthetic media_summary with only designed_shots
    if not candidates and media_summary.get("designed_shots"):
        for d in media_summary["designed_shots"]:
            dom = _normalize_hex(d.get("dominant_flat_hex"))
            if not dom:
                continue
            candidates.append({
                "shot_id": d.get("shot_id"),
                "t_s": float(d.get("t_s", 0.0)),
                "dur": float(d.get("dur", 3.0)),
                "media_class": "DESIGNED",
                "is_title_card": False,
                "is_cover": False,
                "is_chapter_card": False,
                "dominant_flat_hex": dom,
                "top_flat_colors": [{"hex": dom, "share": 0.25}],
                "dark_chromatic_hex": None,
                "flat_frac": 0.70,
                "chromatic_flat_ratio": 0.40,
                "bins_85": 14,
                "hue_std": float(d.get("hue_std", 15.0)),
                "ocr_text": "",
                "ocr_lines": [],
                "img_path": d.get("img_path"),
            })

    rejected: list[dict[str, str]] = []
    title_card_count = sum(
        1 for c in candidates if c.get("is_chapter_card") or c.get("is_cover") or c.get("is_title_card")
    )

    # Abstain on multi-entity sports liveries, IDE syntax, or pure default templates with <2 style frames
    if domain_tag in ("sports_f1", "dev_ide") or (default_tpl and title_card_count < 2) or len(candidates) < 2:
        return {
            "swatches": [],
            "dark_panel_raw": None,
            "warmth": "neutral",
            "frame_count": len(candidates),
            "source": "abstain",
            "confidence": 0.0,
            "title_card_count": title_card_count,
            "rejected_candidates": rejected,
        }

    # Accumulate weighted chromatic swatches across all qualifying style frames
    weighted_samples: list[tuple[float, str]] = []
    dark_samples: list[tuple[float, str]] = []

    for c in candidates:
        dur_factor = min(max(float(c.get("dur", 2.0)), 1.0), 10.0)
        if c.get("is_chapter_card"):
            role_mult = 8.5
        elif c.get("is_cover"):
            role_mult = 3.5
        elif c.get("is_title_card"):
            role_mult = 1.6
        else:
            role_mult = 1.0

        top_cols = list(c.get("top_flat_colors") or [])
        if not top_cols and c.get("dominant_flat_hex"):
            top_cols = [{"hex": c["dominant_flat_hex"], "share": 0.18}]

        for rank_idx, entry in enumerate(top_cols):
            hx = _normalize_hex(entry.get("hex") if isinstance(entry, dict) else entry)
            if not hx:
                continue
            share = float(entry.get("share", 0.10)) if isinstance(entry, dict) else 0.10
            tp = _is_third_party_platform_color(hx)
            if tp:
                rejected.append({"hex": hx, "reason": f"third_party_platform:{tp}"})
                continue
            if _is_skin_tone(hx):
                rejected.append({"hex": hx, "reason": "skin_tone"})
                continue
            L, C, _ = oklab_lch(hx)
            if C < 0.055 or L < 0.15 or L > 0.94:
                continue
            # Slightly attenuate hyper-neon yellow/lime diagram flashes so rich brand/card colors lead
            neon_penalty = 0.25 if (L > 0.88 and C > 0.18) else 1.0
            rank_mult = 1.0 if rank_idx == 0 else (0.72 if rank_idx == 1 else 0.50)
            w = role_mult * (0.35 + min(share, 0.45) * 4.0) * math.sqrt(dur_factor) * rank_mult * neon_penalty
            weighted_samples.append((w, hx))
            if 0.14 <= L <= 0.44 and C >= 0.035:
                dark_samples.append((w, hx))

        d_hex = _normalize_hex(c.get("dark_chromatic_hex"))
        if d_hex and not _is_third_party_platform_color(d_hex) and not _is_skin_tone(d_hex):
            Ld, Cd, _ = oklab_lch(d_hex)
            if 0.14 <= Ld <= 0.44 and Cd >= 0.035:
                dark_samples.append((role_mult * math.sqrt(dur_factor) * 1.4, d_hex))

    if not weighted_samples:
        return {
            "swatches": [],
            "dark_panel_raw": None,
            "warmth": "neutral",
            "frame_count": len(candidates),
            "source": "abstain",
            "confidence": 0.0,
            "title_card_count": title_card_count,
            "rejected_candidates": rejected,
        }

    # Greedy OKLab mode clustering (merge within ΔE_OK <= 0.095)
    weighted_samples.sort(key=lambda item: -item[0])
    clusters: list[dict[str, Any]] = []
    for w, hx in weighted_samples:
        merged = False
        for cl in clusters:
            if oklab_distance(hx, cl["rep"]) <= 0.095:
                cl["weight"] += w
                if w > cl["best_w"]:
                    cl["best_w"] = w
                    cl["rep"] = hx
                merged = True
                break
        if not merged:
            clusters.append({"rep": hx, "weight": w, "best_w": w})

    clusters.sort(key=lambda cl: -cl["weight"])

    # Select up to 6 distinct chromatic swatches with OKLab ΔE_OK >= 0.11 & hue diversity
    swatches: list[str] = []
    swatch_weights: list[tuple[float, str]] = []
    for cl in clusters:
        hx = cl["rep"]
        L_c, _, _ = oklab_lch(hx)
        h_c = _hue_angle_deg(hx)
        too_close = False
        for ex in swatches:
            de = oklab_distance(hx, ex)
            if de < 0.11:
                too_close = True
                break
            L_e, _, _ = oklab_lch(ex)
            h_e = _hue_angle_deg(ex)
            if _hue_diff_deg(h_c, h_e) < 22.0 and abs(L_c - L_e) < 0.22:
                too_close = True
                break
        if not too_close:
            swatches.append(hx)
            swatch_weights.append((cl["weight"], hx))
            if len(swatches) >= 6:
                break

    # Pick video_dark_panel: deepest rich chromatic swatch (prefer complementary deep navy/slate
    # when primary swatch is warm red/terracotta, else deepest weighted chromatic swatch)
    dark_panel_raw: str | None = None
    primary_h = _hue_angle_deg(swatches[0]) if swatches else None
    primary_is_warm = primary_h is not None and (15.0 <= primary_h <= 110.0 or primary_h >= 335.0)
    if dark_samples:
        dark_clusters: list[dict[str, Any]] = []
        for w, hx in sorted(dark_samples, key=lambda item: -item[0]):
            L_d, C_d, _ = oklab_lch(hx)
            h_d = _hue_angle_deg(hx)
            depth_bonus = 1.8 if L_d <= 0.34 else 1.0
            is_cool_deep = 180.0 <= h_d <= 285.0
            cool_bonus = (3.0 if primary_is_warm else 1.4) if is_cool_deep else 0.75
            eff_w = w * depth_bonus * cool_bonus
            merged = False
            for dc in dark_clusters:
                if oklab_distance(hx, dc["rep"]) <= 0.085:
                    dc["weight"] += eff_w
                    if L_d < oklab_lch(dc["rep"])[0] and C_d >= 0.04:
                        dc["rep"] = hx
                    merged = True
                    break
            if not merged:
                dark_clusters.append({"rep": hx, "weight": eff_w})
        dark_clusters.sort(key=lambda dc: -dc["weight"])
        dark_panel_raw = dark_clusters[0]["rep"]

    warmth = _classify_warmth_from_swatches(swatch_weights)
    conf = round(min(0.92, 0.58 + 0.04 * min(len(candidates), 8) + (0.08 if title_card_count >= 2 else 0.0)), 2)

    return {
        "swatches": swatches,
        "dark_panel_raw": dark_panel_raw,
        "warmth": warmth,
        "frame_count": len(candidates),
        "source": "video_style_frames" if swatches else "abstain",
        "confidence": conf if swatches else 0.0,
        "title_card_count": title_card_count,
        "rejected_candidates": rejected[:20],
    }


def extract_brand_trust(
    session: dict[str, Any],
    session_dir: Path,
    media_summary: dict[str, Any],
    content_info: dict[str, Any],
) -> dict[str, Any]:
    """Apply strict Brand Trust v5 precedence + Multi-Color Video Style Palette extraction:
       1. `upload`
       2. `intro_outro_corner_logo` (window [0, 30s] U [D-30s, D] + corner_logo_tile)
       3. `designed_flat_region` (R3 gates)
       4. `video_style_frames` (>= 2 chromatic title_card / cover / DESIGNED frames)
       5. `abstain`
    """
    rejected: list[dict[str, str]] = []
    video = session.get("video") or {}
    duration_s = float(video.get("duration_s", 600.0))
    region_map = session.get("region_map") or {}
    skips = list(session.get("skips") or [])
    for ch in session.get("chapters") or []:
        if ch.get("is_ad"):
            skips.append({"start_s": ch.get("start_s", 0.0), "end_s": ch.get("end_s", 0.0)})

    # Always extract multi-color video style palette from qualifying title_card/cover/DESIGNED frames
    video_palette = extract_video_style_palette(session, session_dir, media_summary, content_info)
    vp_swatches: list[str] = list(video_palette["swatches"])
    vp_dark: str | None = video_palette["dark_panel_raw"]
    vp_warmth: str = video_palette["warmth"]
    vp_frame_count: int = int(video_palette["frame_count"])
    vp_source: str = video_palette["source"]

    def _merge_primary_swatch(primary_hex: str) -> list[str]:
        merged = [primary_hex]
        for sw in vp_swatches:
            if all(oklab_distance(sw, ex) >= 0.09 for ex in merged):
                merged.append(sw)
                if len(merged) >= 6:
                    break
        return merged

    def _pack(
        brand_accent_raw: str | None,
        source: str,
        confidence: float,
        whole_block_eligible: bool,
        swatches: list[str],
        palette_source: str,
    ) -> dict[str, Any]:
        return {
            "brand_accent_raw": brand_accent_raw,
            "source": source,
            "confidence": confidence,
            "whole_block_eligible": whole_block_eligible,
            "video_palette_swatches": swatches,
            "video_dark_panel": vp_dark,
            "video_warmth": vp_warmth if swatches else "neutral",
            "video_palette_source": palette_source,
            "video_style_frame_count": vp_frame_count,
            "rejected_candidates": rejected,
        }

    # 1. Explicit creator upload (highest trust)
    upload = session.get("brand_upload")
    if isinstance(upload, dict):
        up_hex = _normalize_hex(upload.get("hex") or upload.get("color_hex") or upload.get("accent_hex"))
        logo_ref = upload.get("logo_path") or upload.get("logo_rel")
        if not up_hex and logo_ref:
            lp = Path(str(logo_ref))
            if not lp.is_absolute():
                cand1 = session_dir / lp
                lp = cand1 if cand1.is_file() else (session_dir.parent / lp)
            if lp.is_file():
                up_hex = _sample_corner_logo_hex(lp, None)
        if up_hex:
            return _pack(
                brand_accent_raw=up_hex,
                source="upload",
                confidence=1.0,
                whole_block_eligible=False,
                swatches=_merge_primary_swatch(up_hex),
                palette_source="upload_plus_video" if vp_swatches else "upload",
            )

    # Block entity liveries (e.g. F1 team cars) & raw IDE syntax from automatic extraction
    domain_tag = content_info.get("domain_tag", "")

    # 2. Intro/Outro window [0, 30s] U [D-30s, D] + persistent corner-logo tile
    #    (B12: WATERMARK_RE is NEVER used to filter brand candidates!)
    corner_tile = region_map.get("corner_logo_tile")
    corner_hex_hint = _normalize_hex(region_map.get("corner_logo_hex"))
    rep_by_id: dict[Any, dict[str, Any]] = {
        r["shot_id"]: r
        for r in (media_summary.get("shot_reports") or [])
        if r.get("shot_id") is not None
    }

    # Collect verified candidate hexes from corner_logo_tile or intro/outro shots
    logo_candidates: list[tuple[str, str]] = []
    if corner_hex_hint:
        logo_candidates.append((corner_hex_hint, "corner_logo_tile"))

    for shot in session.get("shots") or []:
        t_s = float(shot.get("t_s", shot.get("start_s", 0.0)))
        flags = set(str(f).lower() for f in (shot.get("flags") or []))
        ocr_text = _shot_ocr_text(shot)

        if _in_skips(t_s, skips) or "sponsor" in flags or _SPONSOR_RE.search(ocr_text):
            if shot.get("brand_candidate_hex"):
                rejected.append({"hex": str(shot["brand_candidate_hex"]), "reason": "sponsor_span"})
            continue

        if "entity_livery" in flags or "third_party_logo" in flags or "hud_only" in flags or ("pip" in flags and not corner_tile):
            if shot.get("brand_candidate_hex"):
                rejected.append({"hex": str(shot["brand_candidate_hex"]), "reason": "excluded_flag"})
            continue

        in_intro_outro = (t_s <= 30.0) or (duration_s > 60.0 and t_s >= duration_s - 30.0)
        has_corner = bool(corner_tile) or ("corner_logo" in flags)
        rep = rep_by_id.get(shot.get("shot_id")) or {}
        guarded_class = str(rep.get("media_class") or shot.get("media_class") or "").upper()
        bokeh_failed = bool(rep.get("bokeh_fail", False)) or ("bokeh" in flags) or ("led_wall" in flags)
        is_ide_shot = bool(rep.get("is_ide", False)) or guarded_class == "SCREEN"

        # Synthetic/pre-sampled candidate hex on intro/outro or corner-logo shots
        cand_hex = _normalize_hex(shot.get("brand_candidate_hex") or shot.get("logo_hex"))
        if not cand_hex and (in_intro_outro or has_corner):
            # Never sample raw CAMERA/LED/BOARD/SCREEN frames unless a verified corner_logo_tile exists;
            # always enforce Bokeh-Guarded media_class & bokeh_fail from media_summary.shot_reports!
            can_sample_corner = bool(corner_tile)
            can_sample_intro_outro = (
                in_intro_outro
                and guarded_class in ("DESIGNED", "SLIDES")
                and not bokeh_failed
                and not is_ide_shot
            )
            if can_sample_corner or can_sample_intro_outro:
                img_path = _resolve_shot_image_path(shot, session_dir)
                if img_path is not None:
                    cand_hex = _sample_corner_logo_hex(
                        img_path,
                        corner_tile if can_sample_corner else None,
                    )

        if cand_hex:
            if not has_corner and (bokeh_failed or is_ide_shot):
                rejected.append({"hex": cand_hex, "reason": "bokeh_or_ide_guard"})
            elif in_intro_outro or has_corner:
                logo_candidates.append((cand_hex, "intro_outro" if in_intro_outro else "corner_logo_tile"))
            else:
                rejected.append({"hex": cand_hex, "reason": "outside_intro_outro_no_corner_logo"})

    # Pre-compute Rule R3 WHOLE_BLOCK eligibility for cohesive DESIGNED flat-art videos
    designed_share = media_summary["shares"]["DESIGNED"]
    designed_count = media_summary["designed_shot_count"]
    total_valid = media_summary["total_valid_shots"]
    hue_std = media_summary["mean_designed_hue_std_deg"]
    default_tpl = media_summary["default_template_count"] > 0
    min_designed_shots = 8 if total_valid >= 20 else max(2, min(4, total_valid))
    r3_pass = (
        designed_share >= 0.25
        and designed_count >= min_designed_shots
        and hue_std <= 60.0
        and not default_tpl
        and domain_tag != "sports_f1"
    )

    for cand_hex, src in logo_candidates:
        # Check third-party platform / Office default blocklist
        tp = _is_third_party_platform_color(cand_hex)
        if tp:
            rejected.append({"hex": cand_hex, "reason": f"third_party_platform:{tp}"})
            continue
        if _is_skin_tone(cand_hex):
            rejected.append({"hex": cand_hex, "reason": "skin_tone"})
            continue
        _, C, _ = oklab_lch(cand_hex)
        if C < 0.055:
            rejected.append({"hex": cand_hex, "reason": "low_chroma_neutral"})
            continue
        return _pack(
            brand_accent_raw=cand_hex,
            source=src,
            confidence=0.90 if src == "corner_logo_tile" else 0.85,
            whole_block_eligible=bool(r3_pass and src == "intro_outro"),
            swatches=_merge_primary_swatch(cand_hex),
            palette_source=f"{src}_plus_video" if vp_swatches else src,
        )

    # 3. Designed flat-region palette (Rule R3 gates)
    if r3_pass:
        flat_hexes = [
            d["dominant_flat_hex"]
            for d in media_summary["designed_shots"]
            if d.get("dominant_flat_hex")
        ]
        # Recurrence check (>= 30% of designed shots share a cohesive hue cluster)
        best_hex: str | None = None
        best_recurrence = 0.0
        for h in flat_hexes:
            if _is_third_party_platform_color(h) or _is_skin_tone(h):
                continue
            _, C, _ = oklab_lch(h)
            if C < 0.06:
                continue
            close = sum(1 for o in flat_hexes if oklab_distance(h, o) <= 0.09)
            rec = close / max(1, len(flat_hexes))
            if rec > best_recurrence:
                best_recurrence = rec
                best_hex = h

        if best_hex and best_recurrence >= 0.30:
            return _pack(
                brand_accent_raw=best_hex,
                source="designed_flat_region",
                confidence=round(min(0.88, 0.60 + 0.30 * best_recurrence), 2),
                whole_block_eligible=True,
                swatches=_merge_primary_swatch(best_hex),
                palette_source="designed_flat_region",
            )

    # 4. Multi-Color Video Style Frames (documentaries with >= 2 chromatic title_card/cover/DESIGNED shots)
    if vp_swatches and vp_source == "video_style_frames":
        return _pack(
            brand_accent_raw=vp_swatches[0],
            source="video_style_frames",
            confidence=float(video_palette["confidence"]),
            whole_block_eligible=False,
            swatches=vp_swatches,
            palette_source="video_style_frames",
        )

    # 5. Abstain (honest path for unbranded webinars, podcasts, demos, meetings, talking-head bokeh)
    return _pack(
        brand_accent_raw=None,
        source="abstain",
        confidence=0.0,
        whole_block_eligible=False,
        swatches=[],
        palette_source="abstain",
    )


# ==============================================================================
# 6. Archetype Scoring, Polarity Coupling & Brand-Band Mode (Rule R4+)
# ==============================================================================

def _score_archetypes(
    compatible: list[str],
    media_summary: dict[str, Any],
    content_info: dict[str, Any],
    brand_trust: dict[str, Any],
) -> list[tuple[float, str, str]]:
    """Score compatible archetypes with media, domain, shape, surface dominance, and brand coupling."""
    shares = media_summary["shares"]
    surf_pol = media_summary["surface_polarity"]
    shape = content_info["content_shape"]
    policy = content_info["data_policy"]
    domain = content_info["domain_tag"]
    tone = content_info["tone"]

    brand_hex = brand_trust.get("brand_accent_raw")
    brand_L: float | None = None
    if brand_hex:
        brand_L, _, _ = oklab_lch(brand_hex)

    scored: list[tuple[float, str, str]] = []

    for aid in compatible:
        cfg = ARCHETYPES[aid]
        pol = cfg["polarity"]
        is_dark = pol == "dark"
        score = 1.0
        reasons: list[str] = []

        # 1. Domain & Policy primary affinity
        if domain == "sports_f1":
            if aid == "campaign-impact":
                score += 6.5
                reasons.append("broadcast telemetry & chronology fit")
            elif aid == "obsidian-craft":
                score += 2.0
        elif policy == "finance":
            if aid == "broadsheet-ledger":
                score += 6.0
                reasons.append("FT/editorial finance rigor")
            elif aid == "executive-brief":
                score += 4.5
                reasons.append("executive earnings clarity")
            elif aid == "swiss-modernist":
                score += 3.0
        elif policy == "clinical":
            if aid == "swiss-modernist":
                score += 5.5
                reasons.append("clinical precision & Okabe-Ito clarity")
            elif aid == "academic-monograph":
                score += 4.5
                reasons.append("scientific monograph authority")
        elif domain == "dev_ide":
            if aid == "obsidian-craft":
                score += 6.5
                reasons.append("dark IDE & code precision")
            elif aid == "swiss-modernist":
                score += 2.5
        elif domain == "podcast":
            if aid == "studio-editorial":
                score += 6.5
                reasons.append("editorial conversation & quote wall")
            elif aid == "atelier-lookbook":
                score += 3.0
            elif aid == "broadsheet-ledger":
                score += 2.0
        elif domain == "math_chalkboard":
            if aid == "blackboard-theater":
                score += 5.5
                reasons.append("chalkboard derivation grammar")
            elif aid == "academic-monograph":
                score += 5.3
                reasons.append("archival theorem & proof typography")
            elif aid == "swiss-modernist":
                score += 2.2
        elif domain == "science_explainer":
            if aid == "paper-diorama":
                score += 6.5
                reasons.append("designed tactile science storytelling")
            elif aid == "academic-monograph":
                score += 3.8
                reasons.append("archival science monograph typography")
            elif aid == "broadsheet-ledger":
                score += 3.2
                reasons.append("warm editorial documentary layout")
            elif aid == "swiss-modernist":
                score += 1.8
        elif domain == "corporate_meeting":
            if aid == "executive-brief":
                score += 6.0
                reasons.append("decision log & action clarity")
            elif aid == "swiss-modernist":
                score += 4.0
        elif domain == "compliance_sop":
            if aid == "executive-brief":
                score += 5.5
                reasons.append("structured SOP clarity")
            elif aid == "swiss-modernist":
                score += 4.0
        elif domain == "marketing_launch":
            if aid == "campaign-impact":
                score += 5.0
                reasons.append("high-impact showcase poster blocks")
            elif aid == "product-spotlight":
                score += 4.8
                reasons.append("SaaS bento & feature showcase")
            elif aid == "atelier-lookbook":
                score += 3.5
        elif domain == "cooking_craft":
            if aid == "atelier-lookbook":
                score += 5.5
                reasons.append("warm tactile editorial plates")
            elif aid == "playful-classroom":
                score += 3.5
        elif domain == "classroom_fun":
            if aid == "playful-classroom":
                score += 5.5
                reasons.append("approachable workshop cards")
        elif domain == "business_webinar":
            if aid == "executive-brief":
                score += 5.0
                reasons.append("clean B2B slide hierarchy")
            elif aid == "swiss-modernist":
                score += 3.8
            elif aid == "product-spotlight":
                score += 3.0

        # 2. Media Mix affinity
        if shares["DESIGNED"] >= 0.30 and aid == "paper-diorama" and domain not in ("sports_f1", "marketing_launch"):
            score += 2.8
            reasons.append("designed flat-art frames")
        if shares["SCREEN"] >= 0.35 and aid == "obsidian-craft" and surf_pol == "dark":
            score += 2.5
            reasons.append("dark screen surface dominance")
        if shares["SCREEN"] >= 0.35 and aid == "product-spotlight" and surf_pol == "light":
            score += 2.5
            reasons.append("light UI product showcase")
        if shares["BOARD"] >= 0.30 and aid in ("blackboard-theater", "academic-monograph"):
            score += 1.5
        if shares["SLIDES"] >= 0.40 and aid in ("executive-brief", "swiss-modernist", "broadsheet-ledger"):
            score += 1.4

        # 3. Shape affinity
        if shape == "CONVERSATION" and aid == "studio-editorial":
            score += 2.0
        elif shape == "DECISIONS" and aid in ("executive-brief", "swiss-modernist"):
            score += 1.8
        elif shape == "CHRONOLOGY" and aid in ("campaign-impact", "broadsheet-ledger", "paper-diorama"):
            score += 1.5
        elif shape == "SHOWCASE" and aid in ("product-spotlight", "campaign-impact", "atelier-lookbook"):
            score += 1.5
        elif shape == "PROCESS" and aid in ("executive-brief", "product-spotlight", "playful-classroom", "atelier-lookbook"):
            score += 1.2

        # 4. Surface Dominance Polarity alignment (§5.2)
        if surf_pol == "dark":
            score += 1.4 if is_dark else -0.8
        elif surf_pol == "light":
            score += 1.2 if not is_dark else -1.0

        # 5. Brand Polarity Coupling (Rule R4+):
        #    Bright yellow (L_ok > 0.78) prefers dark; deep crimson/navy (L_ok < 0.45) prefers light/warm-paper!
        if brand_L is not None:
            if brand_L > 0.78:
                if is_dark:
                    score += 2.6
                    reasons.append("bright brand hue pairs natively with dark polarity")
                else:
                    score -= 1.2
            elif brand_L < 0.45:
                if not is_dark:
                    score += 2.6
                    reasons.append("deep brand hue pairs natively with light/warm polarity")
                else:
                    score -= 1.6

        # 6. Abstain tie-breaker: swiss-modernist (light default) vs obsidian-craft (dark default)
        if domain == "general":
            if aid == "swiss-modernist":
                score += 2.2 if surf_pol != "dark" else 1.2
                reasons.append("clean light abstain default")
            elif aid == "obsidian-craft":
                score += 2.2 if surf_pol == "dark" else 1.2
                reasons.append("clean dark abstain default")

        reason_str = "; ".join(dict.fromkeys(reasons)) if reasons else cfg["tagline"]
        scored.append((round(score, 3), aid, reason_str))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _clamp_brand_chroma(brand_hex: str, max_chroma: float = 0.18) -> str:
    """Clamp neon chroma to `C <= 0.18` while preserving exact OKLab hue and lightness."""
    L, C, h = oklab_lch(brand_hex)
    if C <= max_chroma:
        return brand_hex
    return oklab_to_hex(L, max_chroma * math.cos(h), max_chroma * math.sin(h))


def _best_brand_within_drift(
    brand_clamped: str,
    surface: str,
    surface_alt: str | None,
    min_ratio: float,
    max_delta_e: float = 0.04,
) -> str | None:
    """Search lightness shifts along exact hue within `ΔE_OK <= max_delta_e` to meet WCAG `min_ratio`."""
    L0, C0, h0 = oklab_lch(brand_clamped)
    cos_h, sin_h = math.cos(h0), math.sin(h0)

    def _ok(cand: str) -> bool:
        if oklab_distance(cand, brand_clamped) > max_delta_e + 1e-6:
            return False
        if wcag_contrast(cand, surface) < min_ratio:
            return False
        if surface_alt is not None and wcag_contrast(cand, surface_alt) < min_ratio:
            return False
        return True

    if _ok(brand_clamped):
        return brand_clamped

    best: tuple[float, str] | None = None
    # Search purely in lightness (zero hue shift) and tiny chroma nudges inside the ΔE_OK <= 0.04 sphere
    for dl_step in range(-40, 41):
        dL = dl_step * 0.001
        L = float(np.clip(L0 + dL, 0.08, 0.96))
        for dc_step in (0.0, -0.008, -0.015, 0.008):
            C = float(np.clip(C0 + dc_step, 0.04, 0.18))
            cand = oklab_to_hex(L, C * cos_h, C * sin_h)
            de = oklab_distance(cand, brand_clamped)
            if de <= max_delta_e + 1e-6 and _ok(cand):
                if best is None or de < best[0]:
                    best = (de, cand)

    return best[1] if best is not None else None


def _tint_neutral_surfaces(
    colors: dict[str, Any],
    video_swatches: list[str],
    video_warmth: str,
    is_dark: bool,
) -> None:
    """Subtly tint neutral canvas/surfaces toward the video's chromatic temperature (C <= 0.022).

    Enforces hard WCAG contrast guarantees:
      - ink_body on surface >= 7.0
      - ink_body on surface_alt >= 7.0
      - ink_muted on surface >= 4.5
      - pos_green & neg_red on surface >= 4.5
    """
    if not video_swatches:
        return

    # Determine target tint hue from video's primary warmth or primary chromatic swatch
    primary_h = _hue_angle_deg(video_swatches[0])
    if video_warmth == "warm":
        warm_cands = [sw for sw in video_swatches if (15.0 <= _hue_angle_deg(sw) <= 110.0 or _hue_angle_deg(sw) >= 340.0)]
        h_deg = _hue_angle_deg(warm_cands[0]) if warm_cands else primary_h
        # Keep neutral paper tint in warm ochre/terracotta range (never garish pink/green paper)
        if h_deg > 330.0:
            h_deg = 42.0
        else:
            h_deg = float(np.clip(h_deg, 32.0, 82.0))
    elif video_warmth == "cool":
        cool_cands = [sw for sw in video_swatches if 180.0 <= _hue_angle_deg(sw) <= 285.0]
        h_deg = _hue_angle_deg(cool_cands[0]) if cool_cands else primary_h
        h_deg = float(np.clip(h_deg, 210.0, 265.0))
    else:
        h_deg = primary_h
    h_tint = math.radians(h_deg)
    cos_t, sin_t = math.cos(h_tint), math.sin(h_tint)

    def _blend_neutral(orig_hex: str, max_c: float, min_c: float, l_bias: float = 0.0) -> str:
        L0, C0, h0 = oklab_lch(orig_hex)
        L_new = float(np.clip(L0 + l_bias, 0.06, 0.99))
        C_new = float(np.clip(max(C0, min_c), 0.0, min(0.022, max_c)))
        if C0 < 0.004:
            a_new, b_new = C_new * cos_t, C_new * sin_t
        else:
            # Blend 70% toward video temperature hue, 30% original archetype neutral hue
            ax = 0.30 * math.cos(h0) + 0.70 * cos_t
            by = 0.30 * math.sin(h0) + 0.70 * sin_t
            norm = max(1e-6, math.hypot(ax, by))
            a_new, b_new = C_new * (ax / norm), C_new * (by / norm)
        return oklab_to_hex(L_new, a_new, b_new)

    # 1. Surface (very subtle tint so text contrast stays ultra-crisp)
    surf_cand = _blend_neutral(colors["surface"], max_c=0.018 if is_dark else 0.012, min_c=0.010 if is_dark else 0.007)
    if (
        wcag_contrast(colors["ink_body"], surf_cand) >= 7.0
        and wcag_contrast(colors["ink_muted"], surf_cand) >= 4.5
        and wcag_contrast(colors["pos_green"], surf_cand) >= 4.5
        and wcag_contrast(colors["neg_red"], surf_cand) >= 4.5
    ):
        colors["surface"] = surf_cand

    # 2. Surface_alt (require ink_body on surface_alt >= 7.0!)
    alt_cand = _blend_neutral(colors["surface_alt"], max_c=0.020 if is_dark else 0.020, min_c=0.012)
    if wcag_contrast(colors["ink_body"], alt_cand) < 7.0:
        # Nudge lightness slightly away from ink_body to guarantee >= 7.0
        for step in (0.01, 0.02, 0.03, 0.04, 0.05):
            bias = -step if is_dark else step
            trial = _blend_neutral(colors["surface_alt"], max_c=0.018, min_c=0.010, l_bias=bias)
            if wcag_contrast(colors["ink_body"], trial) >= 7.0:
                alt_cand = trial
                break
    if wcag_contrast(colors["ink_body"], alt_cand) >= 7.0:
        colors["surface_alt"] = alt_cand

    # 3. Canvas & gradient end (delicate neutral tint C <= 0.022)
    colors["bg_canvas"] = _blend_neutral(colors["bg_canvas"], max_c=0.022, min_c=0.012)
    colors["bg_grad_end"] = _blend_neutral(colors["bg_grad_end"], max_c=0.022, min_c=0.014)

    # 4. Subtle rule/grid harmonization (preserve lightness)
    colors["line"] = _blend_neutral(colors["line"], max_c=0.018, min_c=0.008)
    colors["chart_grid"] = _blend_neutral(colors["chart_grid"], max_c=0.016, min_c=0.008)


def _derive_video_dark_panel(
    colors: dict[str, Any],
    video_dark_panel: str | None,
    video_swatches: list[str],
    is_dark: bool,
) -> None:
    """Shift `dark_panel` toward the video's deepest chromatic swatch with contrast >= 7.0."""
    source_hex = video_dark_panel
    if not source_hex and video_swatches:
        # Prefer a cool/deep secondary swatch if present, otherwise primary swatch
        cool_or_deep = [sw for sw in video_swatches[1:] if 170.0 <= _hue_angle_deg(sw) <= 290.0]
        source_hex = cool_or_deep[0] if cool_or_deep else video_swatches[0]
    if not source_hex:
        return

    L_src, C_src, h_src = oklab_lch(source_hex)
    L_arch, _, _ = oklab_lch(colors["dark_panel"])
    ink_dark = colors["ink_dark"]

    # On dark archetypes keep dark_panel deeper than bg_canvas; on light/warm-paper allow rich deep navy/slate
    max_L = min(L_arch + 0.04, 0.24) if is_dark else min(max(L_src, 0.22), 0.34)
    target_C = float(np.clip(C_src * 0.85, 0.032, 0.085))
    cos_h, sin_h = math.cos(h_src), math.sin(h_src)

    # If the raw deep video swatch already passes >= 7.5:1 on light/warm-paper and has clean depth, keep it close!
    if not is_dark and L_src <= 0.35 and C_src <= 0.10 and wcag_contrast(ink_dark, source_hex) >= 7.5:
        colors["dark_panel"] = source_hex
        return

    for step in range(0, 45):
        L_try = float(np.clip(max_L - step * 0.005, 0.12, 0.36))
        C_try = min(target_C, L_try * 0.32)
        cand = oklab_to_hex(L_try, C_try * cos_h, C_try * sin_h)
        if wcag_contrast(ink_dark, cand) >= 7.2:
            colors["dark_panel"] = cand
            return


def _enhance_chart_color_for_surface(
    raw_hex: str,
    surface: str,
    is_dark: bool,
    existing: list[str],
    min_contrast: float = 3.10,
    min_cvd: float = 0.066,
) -> str | None:
    """Adjust a raw video hue in OKLab to meet WCAG >= 3.1:1 on surface and Machado CVD separability."""
    L0, C0, h0 = oklab_lch(raw_hex)
    cos_h, sin_h = math.cos(h0), math.sin(h0)
    h_deg = math.degrees(h0) % 360.0

    # Search grid along exact hue (and tiny hue rescue +/- 8 deg only for bright yellow on light)
    hue_offsets = (0.0, -0.10, 0.10) if (not is_dark and 88.0 <= h_deg <= 118.0) else (0.0,)
    L_grid = (
        np.linspace(0.64, 0.88, 17)
        if is_dark
        else np.linspace(0.28, 0.62, 18)
    )
    C_target = float(np.clip(C0, 0.085, 0.155))
    C_grid = (C_target, max(0.075, C_target * 0.85), min(0.165, C_target * 1.12))

    best_cand: tuple[float, str] | None = None
    for dh in hue_offsets:
        ch, sh = math.cos(h0 + dh), math.sin(h0 + dh)
        for L_try in L_grid:
            for C_try in C_grid:
                cand = oklab_to_hex(float(L_try), float(C_try) * ch, float(C_try) * sh)
                if wcag_contrast(cand, surface) < min_contrast:
                    continue
                if existing:
                    cvd = min_cvd_delta_e(existing + [cand])
                    worst_cvd = min(cvd["protan"], cvd["deutan"], cvd["tritan"])
                    if worst_cvd < min_cvd or cvd["normal"] < 0.085:
                        continue
                else:
                    worst_cvd = 0.25
                # Prefer staying close to original video lightness/chroma while rewarding strong CVD margin
                dist_orig = abs(float(L_try) - L0) * 1.2 + abs(float(C_try) - C0) * 0.8 + abs(dh) * 0.5
                score = worst_cvd * 1.5 - dist_orig
                if best_cand is None or score > best_cand[0]:
                    best_cand = (score, cand)
    return best_cand[1] if best_cand is not None else None


def _build_video_enhanced_chart_palette(
    video_swatches: list[str],
    surface: str,
    is_dark: bool,
    fallback_cat: list[str],
) -> list[str]:
    """Build 6-color `chart_categorical` from extracted video hues with WCAG >= 3.0 & Machado CVD >= 0.06."""
    selected: list[str] = []

    # 1. Seed from video's extracted chromatic swatches
    for sw in video_swatches:
        if len(selected) >= 6:
            break
        enhanced = _enhance_chart_color_for_surface(
            sw,
            surface=surface,
            is_dark=is_dark,
            existing=selected,
            min_contrast=3.10,
            min_cvd=0.066,
        )
        if enhanced is not None:
            selected.append(enhanced)

    # 2. Fill remaining slots with CVD-safe archetype colors (exact first, then lightly adjusted)
    if len(selected) < 6:
        for fb in fallback_cat:
            if len(selected) >= 6:
                break
            if wcag_contrast(fb, surface) >= 3.05:
                cvd = min_cvd_delta_e(selected + [fb]) if selected else {"protan": 1.0, "deutan": 1.0, "tritan": 1.0, "normal": 1.0}
                if min(cvd["protan"], cvd["deutan"], cvd["tritan"]) >= 0.063 and cvd["normal"] >= 0.08:
                    selected.append(fb)
                    continue
            adj = _enhance_chart_color_for_surface(
                fb,
                surface=surface,
                is_dark=is_dark,
                existing=selected,
                min_contrast=3.05,
                min_cvd=0.063,
            )
            if adj is not None:
                selected.append(adj)

    # 3. Last-resort hue wheel completion (if video + fallback collided on a slot)
    if len(selected) < 6:
        for deg in (225.0, 35.0, 165.0, 325.0, 85.0, 275.0, 125.0):
            if len(selected) >= 6:
                break
            rad = math.radians(deg)
            seed_L = 0.74 if is_dark else 0.44
            seed_hex = oklab_to_hex(seed_L, 0.12 * math.cos(rad), 0.12 * math.sin(rad))
            adj = _enhance_chart_color_for_surface(
                seed_hex,
                surface=surface,
                is_dark=is_dark,
                existing=selected,
                min_contrast=3.05,
                min_cvd=0.063,
            )
            if adj is not None:
                selected.append(adj)

    # Final mathematical safety gate: guarantee 6 colors, WCAG >= 3.0, CVD >= 0.06
    if len(selected) == 6:
        cvd_final = min_cvd_delta_e(selected)
        if (
            min(cvd_final["protan"], cvd_final["deutan"], cvd_final["tritan"]) >= 0.06
            and all(wcag_contrast(c, surface) >= 3.0 for c in selected)
        ):
            return selected

    return list(fallback_cat)


def apply_brand_dna(
    archetype_cfg: dict[str, Any],
    brand_trust: dict[str, Any],
    use_brand_color: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply Video-Enhanced OKLab Style DNA, Brand-Band Mode & DNA ceiling rules (Rule R2/R3/R4+)."""
    colors = dict(archetype_cfg["colors"])
    colors["chart_categorical"] = list(archetype_cfg["colors"]["chart_categorical"])
    brand_hex = brand_trust.get("brand_accent_raw")
    colors["brand_accent_raw"] = brand_hex
    ceiling = archetype_cfg["dna_ceiling"]
    is_dark = archetype_cfg["polarity"] == "dark"

    video_swatches = [
        h for h in (brand_trust.get("video_palette_swatches") or [])
        if isinstance(h, str) and _normalize_hex(h)
    ]
    video_dark_panel = _normalize_hex(brand_trust.get("video_dark_panel"))
    video_warmth = str(brand_trust.get("video_warmth") or "neutral")
    video_palette_source = str(brand_trust.get("video_palette_source") or brand_trust.get("source", "abstain"))
    video_style_frame_count = int(brand_trust.get("video_style_frame_count", 0))

    meta: dict[str, Any] = {
        "use_brand_color": bool(use_brand_color),
        "brand_source": brand_trust.get("source", "abstain"),
        "brand_confidence": brand_trust.get("confidence", 0.0),
        "dna_ceiling": ceiling,
        "brand_band_ink": None,
        "drift_oklab": 0.0,
        "video_palette_swatches": list(video_swatches),
        "video_palette_source": video_palette_source,
        "video_style_frame_count": video_style_frame_count,
        "video_warmth": video_warmth,
        "video_dark_panel": video_dark_panel,
    }

    if not use_brand_color or (not brand_hex and not video_swatches):
        colors["brand_mode"] = "ARCHETYPE_DEFAULT"
        return colors, meta

    if not brand_hex and video_swatches:
        brand_hex = video_swatches[0]
        colors["brand_accent_raw"] = brand_hex

    has_multi_video_palette = len(video_swatches) >= 2 or (
        brand_trust.get("source") == "video_style_frames" and len(video_swatches) >= 1
    )

    # 1. Subtle neutral surface/canvas temperature tint + deep video dark_panel (when video style palette exists)
    if has_multi_video_palette:
        _tint_neutral_surfaces(colors, video_swatches, video_warmth, is_dark=is_dark)
        _derive_video_dark_panel(colors, video_dark_panel, video_swatches, is_dark=is_dark)

    surface = colors["surface"]
    surface_alt = colors["surface_alt"]
    brand_clamped = _clamp_brand_chroma(str(brand_hex), max_chroma=0.18)

    # Rule R4+: max hue/perceptual drift ΔE_OK <= 0.04 on primary brand swatch
    text_cand = _best_brand_within_drift(
        brand_clamped,
        surface=surface,
        surface_alt=surface_alt,
        min_ratio=4.5,
        max_delta_e=0.04,
    )
    fill_cand = _best_brand_within_drift(
        brand_clamped,
        surface=surface,
        surface_alt=None,
        min_ratio=3.0,
        max_delta_e=0.04,
    )

    # If multi-color video palette is applied to an opposite-polarity archetype (e.g. deep terracotta
    # on dark obsidian, or bright gold on light paper), check whether another top video swatch
    # naturally achieves >= 4.5:1 within ΔE_OK <= 0.04 (single-swatch brands still demote to BRAND_BAND!)
    active_brand_raw = str(brand_hex)
    if text_cand is None and len(video_swatches) >= 2:
        for alt_sw in video_swatches[1:]:
            alt_clamped = _clamp_brand_chroma(alt_sw, max_chroma=0.18)
            alt_text = _best_brand_within_drift(
                alt_clamped,
                surface=surface,
                surface_alt=surface_alt,
                min_ratio=4.5,
                max_delta_e=0.04,
            )
            if alt_text is not None:
                text_cand = alt_text
                fill_cand = _best_brand_within_drift(
                    alt_clamped,
                    surface=surface,
                    surface_alt=None,
                    min_ratio=3.0,
                    max_delta_e=0.04,
                ) or alt_text
                active_brand_raw = alt_sw
                break

    if text_cand is not None:
        # Brand hits >= 4.5:1 text contrast on BOTH surfaces within ΔE_OK <= 0.04!
        colors["accent_text"] = text_cand
        colors["accent_fill"] = fill_cand or text_cand
        meta["drift_oklab"] = round(oklab_distance(text_cand, active_brand_raw), 4)

        if brand_trust.get("whole_block_eligible") and ceiling == "WHOLE_BLOCK":
            colors["brand_mode"] = "WHOLE_BLOCK"
        elif has_multi_video_palette:
            colors["brand_mode"] = "VIDEO_ENHANCED"
        elif ceiling == "SURFACE_TINT":
            colors["brand_mode"] = "SURFACE_TINT"
            # Subtle neutral tint (C <= 0.020) on surface_alt preserving WCAG >= 7:1 ink
            L_s, _, _ = oklab_lch(surface_alt)
            _, _, h_b = oklab_lch(brand_clamped)
            tinted_alt = oklab_to_hex(L_s, 0.015 * math.cos(h_b), 0.015 * math.sin(h_b))
            if (
                wcag_contrast(colors["ink_body"], tinted_alt) >= 7.0
                and wcag_contrast(colors["accent_text"], tinted_alt) >= 4.5
            ):
                colors["surface_alt"] = tinted_alt
        else:
            colors["brand_mode"] = "ACCENT_INJECT"
    elif (
        (brand_trust.get("whole_block_eligible") and ceiling == "WHOLE_BLOCK" and fill_cand is not None)
        or (has_multi_video_palette and fill_cand is not None)
    ):
        # Adopt true native fill within ΔE_OK <= 0.04 (>= 3:1 on surface) and derive a same-hue
        # AA-legible accent_text (>= 4.5:1 on both surfaces) without shifting bright yellow into olive
        L_b, _, _ = oklab_lch(brand_clamped)
        whole_text = (
            _best_brand_within_drift(
                brand_clamped,
                surface=surface,
                surface_alt=surface_alt,
                min_ratio=4.5,
                max_delta_e=0.12,
            )
            if (is_dark or L_b <= 0.76)
            else None
        )
        colors["brand_mode"] = (
            "WHOLE_BLOCK"
            if (brand_trust.get("whole_block_eligible") and ceiling == "WHOLE_BLOCK")
            else ("VIDEO_ENHANCED" if whole_text is not None else "BRAND_BAND")
        )
        colors["accent_fill"] = fill_cand
        if whole_text is not None:
            colors["accent_text"] = whole_text
        elif colors["brand_mode"] == "BRAND_BAND":
            band_ink = BLACK_HEX if wcag_contrast(BLACK_HEX, fill_cand) >= wcag_contrast(WHITE_HEX, fill_cand) else WHITE_HEX
            meta["brand_band_ink"] = band_ink
        meta["drift_oklab"] = round(oklab_distance(fill_cand, active_brand_raw), 4)
    else:
        # Cannot hit 4.5:1 within ΔE_OK <= 0.04 -> Demote to BRAND_BAND!
        # Preserve TRUE brand hue on bands/badges (never olive yellow or salmon crimson!)
        # while keeping archetype's verified >= 4.5:1 accent_text!
        colors["brand_mode"] = "BRAND_BAND"
        colors["accent_fill"] = brand_clamped
        meta["drift_oklab"] = round(oklab_distance(brand_clamped, active_brand_raw), 4)
        # Ensure archetype's fallback accent_text still passes >= 4.5 on tinted surfaces
        if (
            wcag_contrast(colors["accent_text"], surface) < 4.5
            or wcag_contrast(colors["accent_text"], surface_alt) < 4.5
        ):
            colors["accent_text"] = archetype_cfg["colors"]["accent_text"]
        band_ink = BLACK_HEX if wcag_contrast(BLACK_HEX, brand_clamped) >= wcag_contrast(WHITE_HEX, brand_clamped) else WHITE_HEX
        meta["brand_band_ink"] = band_ink

    # 2. Video-enhanced CVD-safe chart_categorical[6] built from video's extracted chromatic hues
    if has_multi_video_palette:
        colors["chart_categorical"] = _build_video_enhanced_chart_palette(
            video_swatches=video_swatches,
            surface=colors["surface"],
            is_dark=is_dark,
            fallback_cat=list(archetype_cfg["colors"]["chart_categorical"]),
        )

    return colors, meta


# ==============================================================================
# 6b. Video Display Font Matching (Deterministic Typography + Optional Vision)
# ==============================================================================

_DISPLAY_FONT_ALIASES: dict[str, tuple[str, int, str]] = {
    "fraunces": ("Fraunces", 700, "editorial_serif"),
    "source serif 4": ("Source Serif 4", 700, "classic_serif"),
    "source serif": ("Source Serif 4", 700, "classic_serif"),
    "newsreader": ("Newsreader", 700, "editorial_serif"),
    "instrument serif": ("Instrument Serif", 400, "editorial_serif"),
    "plus jakarta sans": ("Plus Jakarta Sans", 800, "geometric_sans"),
    "space grotesk": ("Space Grotesk", 700, "technical_sans"),
    "ibm plex sans": ("IBM Plex Sans", 700, "technical_sans"),
    "inter": ("Inter", 800, "geometric_sans"),
    "barlow condensed": ("Barlow Condensed", 800, "condensed_sans"),
    "oswald": ("Barlow Condensed", 800, "condensed_sans"),
    "bricolage grotesque": ("Bricolage Grotesque", 800, "playful_display"),
    "fredoka": ("Bricolage Grotesque", 800, "playful_display"),
    "jetbrains mono": ("JetBrains Mono", 700, "monospace"),
}


def _resolve_verified_display_font(
    family: str,
    weight: int,
    fallback_family: str = "Inter",
    fallback_weight: int = 700,
) -> tuple[str, int]:
    """Verify `(family, weight)` exists in `fonts/manifest.json` & on disk via `font_truth.py`."""
    avail_list = list_available_families()
    avail_by_lower = {f.lower(): f for f in avail_list}

    norm = (family or "").strip().lower()
    if norm in _DISPLAY_FONT_ALIASES:
        mapped_fam, mapped_w, _ = _DISPLAY_FONT_ALIASES[norm]
        if mapped_fam.lower() in avail_by_lower:
            fam_exact = avail_by_lower[mapped_fam.lower()]
            w_cand = weight if weight else mapped_w
        else:
            fam_exact = avail_by_lower.get(fallback_family.lower(), "Inter")
            w_cand = fallback_weight
    elif norm in avail_by_lower:
        fam_exact = avail_by_lower[norm]
        w_cand = weight or 700
    else:
        fam_exact = avail_by_lower.get(fallback_family.lower(), "Inter")
        w_cand = fallback_weight

    # Pick exact available normal weight closest to w_cand from manifest
    manifest = load_font_manifest()
    entries = [
        e for e in manifest.get("entries", [])
        if str(e.get("family", "")).strip().lower() == fam_exact.lower()
        and str(e.get("style", "normal")).strip().lower() == "normal"
    ]
    if entries:
        best_e = min(entries, key=lambda e: (abs(int(e.get("weight", 400)) - int(w_cand)), -int(e.get("weight", 400))))
        w_exact = int(best_e.get("weight", w_cand))
    else:
        w_exact = int(w_cand)

    # Confirm static TTF resolves on disk
    fp = resolve_font_file(fam_exact, weight=w_exact, style="normal")
    if fp.is_file():
        return fam_exact, w_exact
    return fallback_family, fallback_weight


def _measure_crop_typography(crop_gray: np.ndarray, text: str) -> dict[str, float] | None:
    """Measure stroke contrast (vertical stem / horizontal crossbar), serif flare, weight & aspect."""
    if crop_gray.size < 200 or crop_gray.shape[0] < 14 or crop_gray.shape[1] < 24:
        return None
    border = np.concatenate([crop_gray[0, :], crop_gray[-1, :], crop_gray[:, 0], crop_gray[:, -1]])
    bg = float(np.median(border))
    diff = np.abs(crop_gray - bg)
    p85 = float(np.percentile(diff, 85))
    if p85 < 24.0:
        return None
    thr = max(24.0, p85 * 0.45)
    fg = diff > thr
    if int(fg.sum()) < 45:
        return None

    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = fg[y0:y1, x0:x1]
    h, w = sub.shape
    if h < 14 or w < 24:
        return None

    def _runs(mask_2d: np.ndarray, axis: int) -> np.ndarray:
        m = mask_2d if axis == 1 else mask_2d.T
        out: list[int] = []
        for row in m:
            padded = np.concatenate(([False], row, [False]))
            d = np.diff(padded.astype(np.int8))
            starts = np.where(d == 1)[0]
            ends = np.where(d == -1)[0]
            r = ends - starts
            if len(r):
                out.extend(r[r >= 1].tolist())
        return np.array(out, dtype=float) if out else np.array([1.0])

    h_runs = _runs(sub, axis=1)
    v_runs = _runs(sub, axis=0)
    stem_w = float(np.percentile(h_runs, 60))
    horiz_t = float(np.percentile(v_runs, 30))
    stroke_contrast = stem_w / max(1.0, horiz_t)

    row_fill = sub.mean(axis=1)
    mid_band = row_fill[int(h * 0.35) : max(int(h * 0.35) + 1, int(h * 0.65))]
    lower_band = row_fill[int(h * 0.68) : max(int(h * 0.68) + 1, int(h * 0.92))]
    mid_fill = float(mid_band.mean()) if len(mid_band) else 0.2
    base_peak = float(lower_band.max()) if len(lower_band) else mid_fill
    serif_flare = base_peak / max(0.01, mid_fill)

    ink_density = float(sub.mean())
    n_chars = max(1, len(text.replace(" ", "")))
    char_aspect = (w / n_chars) / max(1.0, float(h))
    letters = [ch for ch in text if ch.isalpha()]
    upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0

    return {
        "stroke_contrast": round(stroke_contrast, 3),
        "serif_flare": round(serif_flare, 3),
        "ink_density": round(ink_density, 3),
        "char_aspect": round(char_aspect, 3),
        "upper_ratio": round(upper_ratio, 3),
        "height_px": float(h),
    }


def _select_typography_frames(
    session: dict[str, Any],
    session_dir: Path,
    media_summary: dict[str, Any],
    max_frames: int = 4,
) -> list[dict[str, Any]]:
    """Pick top 1–4 title_card / cover / DESIGNED frames with readable OCR text & images."""
    candidates = list(media_summary.get("style_frame_candidates") or [])
    scored: list[tuple[float, dict[str, Any]]] = []
    seen_ids: set[Any] = set()

    for c in candidates:
        img_str = c.get("img_path")
        if not img_str:
            continue
        p = Path(img_str)
        if not p.is_file():
            continue
        ocr_lines = [
            ln for ln in (c.get("ocr_lines") or [])
            if isinstance(ln, dict) and len(str(ln.get("t") or "").strip()) >= 3
        ]
        ocr_text = str(c.get("ocr_text") or "").strip()
        if not ocr_lines and len(ocr_text) < 3:
            continue

        score = 0.0
        if c.get("is_chapter_card"):
            score += 6.0
        if c.get("is_cover"):
            score += 3.5
        if c.get("is_title_card"):
            score += 2.5
        if "frames" in p.parts:
            score += 2.5  # prefer high-res 1920x1080 frames over small thumbnails
        if 4 <= len(ocr_text) <= 65:
            score += 1.8
        score += float(c.get("flat_frac", 0.0)) * 1.5
        sid = c.get("shot_id")
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        scored.append((score, c))

    # Also inspect raw cover/title_card shots that had high-res chapter OCR (e.g. C01F3)
    for shot in session.get("shots") or []:
        sid = shot.get("shot_id")
        if sid in seen_ids:
            continue
        flags = set(str(f).lower() for f in (shot.get("flags") or []))
        if not (flags & {"cover", "title_card"}):
            continue
        if flags & {"sponsor", "bokeh", "led_wall"} or _max_face_area(shot, ignore_pip=True) >= 0.08:
            continue
        ocr_text = _shot_ocr_text(shot)
        if not (ocr_text and len(ocr_text) <= 95 and _CHAPTER_CARD_RE.search(ocr_text)):
            continue
        p = _resolve_shot_image_path(shot, session_dir)
        if p is None or not p.is_file():
            continue
        seen_ids.add(sid)
        scored.append((
            8.0 + (2.5 if "frames" in p.parts else 0.0),
            {
                "shot_id": sid,
                "is_title_card": "title_card" in flags,
                "is_cover": "cover" in flags,
                "is_chapter_card": True,
                "ocr_text": ocr_text,
                "ocr_lines": shot.get("ocr_lines") or [],
                "img_path": str(p),
            },
        ))

    scored.sort(key=lambda item: -item[0])
    return [c for _, c in scored[:max_frames]]


def _try_cached_vision_font_match(
    frames: list[dict[str, Any]],
    session_dir: Path,
    det_match: dict[str, Any],
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Optional lightweight cached vision call (strict 8s timeout, clean fallback) for display font matching."""
    if os.environ.get("STUDIO_OFFLINE") == "1" or os.environ.get("STUDIO_ROUTER_LLM") == "0":
        return det_match
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key or not frames:
        return det_match

    img_paths = [Path(f["img_path"]) for f in frames[:2] if f.get("img_path") and Path(f["img_path"]).is_file()]
    if not img_paths:
        return det_match

    key_seed = "|".join(f"{p.name}:{p.stat().st_size}" for p in img_paths)
    cache_key = hashlib.sha256(key_seed.encode("utf-8")).hexdigest()[:16]
    cache_path = session_dir / "video_font_match.json"

    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") == cache_key and cached.get("family"):
                fam, wt = _resolve_verified_display_font(
                    str(cached["family"]),
                    int(cached.get("weight", 700)),
                    fallback_family=det_match["family"],
                    fallback_weight=det_match["weight"],
                )
                return {
                    "family": fam,
                    "weight": wt,
                    "category": str(cached.get("category") or det_match["category"]),
                    "source": "vision_cached",
                    "confidence": float(cached.get("confidence", 0.88)),
                    "reason": str(cached.get("reason") or "cached vision font match"),
                    "frames_analyzed": len(frames),
                }
        except Exception:
            pass

    try:
        import anthropic  # type: ignore

        avail_display = [
            f for f in (
                "Fraunces", "Source Serif 4", "Newsreader", "Instrument Serif",
                "Plus Jakarta Sans", "Space Grotesk", "IBM Plex Sans", "Inter",
                "Barlow Condensed", "Bricolage Grotesque", "JetBrains Mono",
            )
            if f in set(list_available_families())
        ]
        content_blocks: list[dict[str, Any]] = []
        for p in img_paths:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                if rgb.width > 640:
                    nh = max(1, int(rgb.height * (640.0 / rgb.width)))
                    rgb = rgb.resize((640, nh), Image.BILINEAR)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=78)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content_blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            })

        content_blocks.append({
            "type": "text",
            "text": (
                "Match the primary display/title font shown in these video title cards to the closest "
                f"family in this exact list: {', '.join(avail_display)}.\n"
                'Return JSON ONLY: {"family": "<exact family>", "weight": 400|600|700|800, '
                '"category": "editorial_serif|classic_serif|condensed_sans|geometric_sans|technical_sans|playful_display|monospace", '
                '"reason": "<short 6-12 word reason>"}'
            ),
        })

        client = anthropic.Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
        msg = client.messages.create(
            model=os.environ.get("STUDIO_ROUTER_MODEL", "claude-sonnet-4-20250514"),
            max_tokens=140,
            temperature=0.0,
            messages=[{"role": "user", "content": content_blocks}],
        )
        raw_txt = "".join(getattr(b, "text", "") for b in msg.content).strip()
        m = re.search(r"\{.*\}", raw_txt, re.DOTALL)
        if not m:
            return det_match
        parsed = json.loads(m.group(0))
        fam, wt = _resolve_verified_display_font(
            str(parsed.get("family") or ""),
            int(parsed.get("weight") or 700),
            fallback_family=det_match["family"],
            fallback_weight=det_match["weight"],
        )
        cat = str(parsed.get("category") or det_match["category"])
        reason = str(parsed.get("reason") or "matched from video title cards via vision")
        result = {
            "family": fam,
            "weight": wt,
            "category": cat,
            "source": "vision_live",
            "confidence": 0.90,
            "reason": reason,
            "frames_analyzed": len(frames),
        }
        _atomic_write_json(cache_path, {
            "cache_key": cache_key,
            "family": fam,
            "weight": wt,
            "category": cat,
            "confidence": 0.90,
            "reason": reason,
        })
        return result
    except Exception:
        return det_match


def match_video_display_font(
    session: dict[str, Any],
    session_dir: Path,
    media_summary: dict[str, Any],
    content_info: dict[str, Any],
    archetype_cfg: dict[str, Any] | None = None,
    enable_llm: bool = False,
) -> dict[str, Any]:
    """Match the video's display/heading typography to a verified local SIL-OFL font family."""
    default_fam = str((archetype_cfg or {}).get("fonts", {}).get("display") or "Inter")
    default_wt = int((archetype_cfg or {}).get("fonts", {}).get("display_weight") or 700)
    domain_tag = str(content_info.get("domain_tag") or "")
    tone = str(content_info.get("tone") or "")

    frames = _select_typography_frames(session, session_dir, media_summary, max_frames=4)
    if not frames:
        fam, wt = _resolve_verified_display_font(default_fam, default_wt)
        return {
            "family": fam,
            "weight": wt,
            "category": "archetype_default",
            "source": "archetype_default",
            "confidence": 0.0,
            "reason": "no title-card or designed typography frames detected",
            "frames_analyzed": 0,
        }

    # Analyze real glyph stroke contrast, serif flare, aspect ratio, ink density & casing
    measurements: list[dict[str, float]] = []
    has_chapter_cards = any(bool(f.get("is_chapter_card")) for f in frames)
    all_ocr_texts: list[str] = []

    for f in frames:
        p = Path(str(f["img_path"]))
        ocr_lines = f.get("ocr_lines") or []
        if f.get("ocr_text"):
            all_ocr_texts.append(str(f["ocr_text"]))
        try:
            with Image.open(p) as im:
                gray_im = im.convert("L")
                W, H = gray_im.size
                arr = np.asarray(gray_im, dtype=float)
        except Exception:
            continue

        # Measure up to 3 largest-height OCR title lines per frame
        valid_lines = [
            ln for ln in ocr_lines
            if isinstance(ln, dict)
            and len(str(ln.get("t") or "").strip()) >= 3
            and float(ln.get("h", 0.0)) >= 0.04
            and float(ln.get("w", 0.0)) >= 0.06
        ]
        valid_lines.sort(key=lambda ln: -float(ln.get("h", 0.0)))
        for ln in valid_lines[:3]:
            x0 = max(0, int((float(ln["x"]) - 0.01) * W))
            y0 = max(0, int((float(ln["y"]) - 0.01) * H))
            x1 = min(W, int((float(ln["x"]) + float(ln["w"]) + 0.01) * W))
            y1 = min(H, int((float(ln["y"]) + float(ln["h"]) + 0.01) * H))
            feat = _measure_crop_typography(arr[y0:y1, x0:x1], str(ln["t"]))
            if feat is not None:
                measurements.append(feat)

    joined_ocr = " ".join(all_ocr_texts)
    letters = [ch for ch in joined_ocr if ch.isalpha()]
    global_upper_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if letters else 0.0

    if measurements:
        med_contrast = float(np.median([m["stroke_contrast"] for m in measurements]))
        med_flare = float(np.median([m["serif_flare"] for m in measurements]))
        med_density = float(np.median([m["ink_density"] for m in measurements]))
        med_aspect = float(np.median([m["char_aspect"] for m in measurements]))
        med_upper = float(np.median([m["upper_ratio"] for m in measurements]))
    else:
        med_contrast = 0.0
        med_flare = 0.0
        med_density = 0.25
        med_aspect = 0.55
        med_upper = global_upper_ratio

    # Deterministic font classification from measured glyph geometry + OCR & domain cues
    if domain_tag == "dev_ide" or len(_CODE_IDE_RE.findall(joined_ocr)) >= 2:
        cand_fam, cand_wt, cat = "JetBrains Mono", 700, "monospace"
        conf = 0.84
        reason = "code/terminal display typography detected on title frames"
    elif (med_aspect > 0.0 and med_aspect < 0.41 and med_upper >= 0.72) or (domain_tag == "sports_f1" and global_upper_ratio >= 0.65):
        cand_fam, cand_wt, cat = "Barlow Condensed", 800, "condensed_sans"
        conf = 0.82
        reason = f"condensed uppercase display lettering (aspect={med_aspect:.2f}, caps={med_upper:.0%})"
    elif med_contrast >= 1.65 or (med_contrast >= 1.48 and med_flare >= 1.45):
        # Clear modulated-stroke serif typography measured directly on title cards!
        if domain_tag in ("science_explainer", "cooking_craft") or (has_chapter_cards and tone == "documentary_craft"):
            cand_fam, cand_wt, cat = "Fraunces", 700 if med_density >= 0.22 else 600, "editorial_serif"
            reason = f"warm editorial serif title cards (stroke contrast {med_contrast:.2f}x across {len(frames)} frames)"
        elif domain_tag in ("finance_earnings", "podcast"):
            cand_fam, cand_wt, cat = "Newsreader", 700 if med_density >= 0.24 else 600, "editorial_serif"
            reason = f"high-contrast editorial serif headings (stroke contrast {med_contrast:.2f}x)"
        else:
            cand_fam, cand_wt, cat = "Source Serif 4", 700 if med_density >= 0.24 else 600, "classic_serif"
            reason = f"classic serif display typography (stroke contrast {med_contrast:.2f}x)"
        conf = 0.88 if med_contrast >= 1.85 else 0.78
    elif domain_tag == "classroom_fun":
        cand_fam, cand_wt, cat = "Bricolage Grotesque", 800, "playful_display"
        conf = 0.76
        reason = "expressive rounded display styling for playful classroom cards"
    elif measurements and med_contrast < 1.65:
        # Uniform-stroke sans-serif measured on title cards
        if domain_tag in ("business_webinar", "corporate_meeting", "compliance_sop", "finance_earnings"):
            cand_fam, cand_wt, cat = "IBM Plex Sans", 700, "technical_sans"
            reason = f"clean neo-grotesque technical sans (stroke contrast {med_contrast:.2f}x)"
        elif domain_tag in ("science_explainer", "math_chalkboard") and not has_chapter_cards:
            cand_fam, cand_wt, cat = "Space Grotesk", 700, "technical_sans"
            reason = f"modern geometric-technical sans (stroke contrast {med_contrast:.2f}x)"
        else:
            cand_fam, cand_wt, cat = "Plus Jakarta Sans", 800 if med_density >= 0.28 else 700, "geometric_sans"
            reason = f"clean geometric sans display cards (stroke contrast {med_contrast:.2f}x)"
        conf = 0.76
    elif has_chapter_cards and domain_tag in ("science_explainer", "math_chalkboard", "finance_earnings", "podcast"):
        cand_fam = "Fraunces" if domain_tag == "science_explainer" else "Source Serif 4"
        cand_wt, cat = 700, "editorial_serif"
        conf = 0.72
        reason = "chapter title cards in editorial documentary format"
    else:
        cand_fam, cand_wt, cat = default_fam, default_wt, "archetype_default"
        conf = 0.0
        reason = "insufficient title-card typography contrast; keeping archetype font"

    fam, wt = _resolve_verified_display_font(cand_fam, cand_wt, fallback_family=default_fam, fallback_weight=default_wt)
    det_match = {
        "family": fam,
        "weight": wt,
        "category": cat,
        "source": "deterministic_typography" if conf >= 0.60 else "archetype_default",
        "confidence": round(conf, 2),
        "reason": reason,
        "frames_analyzed": len(frames),
    }

    if enable_llm:
        return _try_cached_vision_font_match(frames, session_dir, det_match, timeout_s=8.0)
    return det_match


# ==============================================================================
# 7. Derived Constraints (evidence_mode) & 4 Variation Dials
# ==============================================================================

_SHAPE_SIGNIFIERS: dict[str, str] = {
    "ARGUMENT": "01 · CLAIM",
    "PROCESS": "STEP 01",
    "CONVERSATION": "THEME 01",
    "CHRONOLOGY": "PHASE 01",
    "COMPARISON": "OPTION A / B",
    "DECISIONS": "DECISION 01",
    "SHOWCASE": "FEATURE 01",
}

_SHAPE_CADENCES: dict[str, str] = {
    "ARGUMENT": "no_consecutive_repeat:claim_evidence_synthesis",
    "PROCESS": "no_consecutive_repeat:step_grid_checklist_breathe",
    "CONVERSATION": "no_consecutive_repeat:quote_wall_theme_insight",
    "CHRONOLOGY": "no_consecutive_repeat:timeline_turning_point_stat",
    "COMPARISON": "no_consecutive_repeat:split_compare_verdict",
    "DECISIONS": "no_consecutive_repeat:decision_owner_action",
    "SHOWCASE": "no_consecutive_repeat:hero_feature_proof",
}


def compute_evidence_mode(
    media_summary: dict[str, Any],
    archetype_cfg: dict[str, Any],
    content_info: dict[str, Any],
) -> str:
    """Derive `VISUAL_LED | HYBRID | TEXT_LED` from visual evidence ratio."""
    ratio = float(media_summary.get("visual_evidence_ratio", 0.0))
    if media_summary.get("total_valid_shots", 0) == 0:
        return str(archetype_cfg.get("default_evidence_mode", "HYBRID"))
    if ratio >= 0.60:
        return "VISUAL_LED"
    if ratio >= 0.25:
        return "HYBRID"
    return "TEXT_LED"


def compute_variation_dials(
    archetype_cfg: dict[str, Any],
    media_summary: dict[str, Any],
    content_info: dict[str, Any],
    evidence_mode: str,
    brand_hex: str | None,
    ledger_summary: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Compute the 4+ content-driven Variation Dials frozen in StyleSpec v2 (Twin Test)."""
    shape = content_info["content_shape"]
    domain = content_info["domain_tag"]
    pol = archetype_cfg["polarity"]

    # 1. Neutral temperature (warm | cool | neutral)
    if brand_hex:
        _, _, h_rad = oklab_lch(brand_hex)
        h_deg = math.degrees(h_rad) % 360.0
        if 20.0 <= h_deg <= 115.0 or h_deg >= 335.0:
            neutral_temp = "warm"
        elif 160.0 <= h_deg <= 290.0:
            neutral_temp = "cool"
        else:
            neutral_temp = "neutral"
    elif pol == "warm-paper" or domain in ("podcast", "cooking_craft", "science_explainer"):
        neutral_temp = "warm"
    elif domain in ("dev_ide", "finance_earnings", "clinical_talk", "business_webinar"):
        neutral_temp = "cool"
    else:
        neutral_temp = "neutral"

    # 2. Motif grammar (selected from archetype's allowed motif_choices)
    choices = list(archetype_cfg.get("motif_choices") or ["clean_flat"])
    shares = media_summary["shares"]
    preferred_motif = choices[0]
    if shares["BOARD"] >= 0.25 and "chalk_rules" in choices:
        preferred_motif = "chalk_rules"
    elif (domain in ("dev_ide", "sports_f1", "clinical_talk") or shares["SCREEN"] >= 0.35) and "coordinate_ticks" in choices:
        preferred_motif = "coordinate_ticks"
    elif shape in ("CONVERSATION", "ARGUMENT") and "editorial_rules" in choices:
        preferred_motif = "editorial_rules"
    elif shape == "SHOWCASE" and "clean_flat" in choices:
        preferred_motif = "clean_flat"
    elif "hairline_grid" in choices and shape in ("DECISIONS", "COMPARISON", "CHRONOLOGY"):
        preferred_motif = "hairline_grid"

    # 3. Section signifier (shape-native)
    signifier = _SHAPE_SIGNIFIERS.get(shape, "01 · CLAIM")
    if shape == "CHRONOLOGY" and domain == "sports_f1":
        signifier = "LAP / TIME"

    # 4. Cover variant (hero_bleed | stat_hero | quote_cover | typographic)
    tier = str((ledger_summary or {}).get("tier") or "")
    if shape == "CONVERSATION":
        cover_variant = "quote_cover"
    elif tier == "T2" or domain in ("finance_earnings", "sports_f1"):
        cover_variant = "stat_hero"
    elif evidence_mode == "VISUAL_LED":
        cover_variant = "hero_bleed"
    else:
        cover_variant = "typographic"

    # 5. Cadence rule
    cadence_rule = _SHAPE_CADENCES.get(shape, "no_consecutive_repeat:split_evidence_breathe")

    return {
        "neutral_temperature": neutral_temp,
        "motif_grammar": preferred_motif,
        "section_signifier": signifier,
        "cover_variant": cover_variant,
        "cadence_rule": cadence_rule,
    }


def compute_spec_hash(spec: dict[str, Any]) -> str:
    """Deterministic `sha256` over the frozen visual/structural tokens of StyleSpec v2."""
    canonical_fields = {
        "schema_version": spec["schema_version"],
        "archetype_id": spec["archetype_id"],
        "content_shape": spec["content_shape"],
        "data_policy": spec["data_policy"],
        "evidence_mode": spec["evidence_mode"],
        "polarity": spec["polarity"],
        "colors": spec["colors"],
        "fonts": spec["fonts"],
        "geometry": spec["geometry"],
        "chart_grammar": spec["chart_grammar"],
        "variation": spec["variation"],
    }
    blob = json.dumps(canonical_fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ==============================================================================
# 8. Public Entry Points: route_style_for_session & select_archetype_for_session
# ==============================================================================

def _build_top_3_entries(
    scored: list[tuple[float, str, str]],
    brand_trust: dict[str, Any],
    use_brand_color: bool,
) -> list[dict[str, Any]]:
    top_3: list[dict[str, Any]] = []
    for _, aid, reason in scored[:3]:
        cfg = get_archetype(aid)
        cols, _ = apply_brand_dna(cfg, brand_trust, use_brand_color=use_brand_color)
        if cols["accent_text"].lower() == cols["accent_fill"].lower():
            swatches = [
                cols["bg_canvas"],
                cols["surface"],
                cols["accent_text"],
                cols["dark_panel"],
            ]
        else:
            swatches = [
                cols["bg_canvas"],
                cols["surface"],
                cols["accent_text"],
                cols["accent_fill"],
            ]
        top_3.append({
            "archetype_id": aid,
            "label": cfg["label"],
            "polarity": cfg["polarity"],
            "reason": reason,
            "swatches": swatches,
        })
    return top_3


def _load_session_and_ledger(session_dir: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    session_path = session_dir / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"Session file not found: {session_path}")
    session = json.loads(session_path.read_text(encoding="utf-8"))

    ledger_summary: dict[str, Any] | None = None
    ledger_path = session_dir / "ledger.json"
    if ledger_path.is_file():
        try:
            led = json.loads(ledger_path.read_text(encoding="utf-8"))
            ledger_summary = {
                "tier": led.get("tier"),
                "admissible_count": led.get("admissible_count", 0),
                "comparable_groups": led.get("comparable_groups", 0),
            }
        except Exception:
            ledger_summary = None
    return session, ledger_summary


def route_style_for_session(
    session_dir: Path | str,
    selected_archetype: str | None = None,
    use_brand_color: bool = True,
    enable_llm: bool = True,
) -> dict[str, Any]:
    """Run full 3-Axis Style Router on `session_dir/session.json`, freeze `style_spec.json` & `provenance.json`."""
    sdir = Path(session_dir).resolve()
    session, ledger_summary = _load_session_and_ledger(sdir)

    # 1. Per-shot media classification (duration-weighted, bokeh guard, IDE detector, surface dominance)
    media_summary = classify_session_media(session, sdir)

    # 2. Content Shape + Data Policy + Tone/Domain classifier (+ optional cached Sonnet call)
    content_info = classify_content_deterministic(session, media_summary)
    if enable_llm:
        content_info = _try_cached_sonnet_classify(session, sdir, content_info, timeout_s=6.0)

    # 3. Brand Trust v5
    brand_trust = extract_brand_trust(session, sdir, media_summary, content_info)

    # 4. Compatibility Matrix + Polarity-Coupled Scoring -> Top-3
    dur_min = float((session.get("video") or {}).get("duration_s", 600.0)) / 60.0
    est_slides = 8 if dur_min <= 10 else (14 if dur_min <= 45 else (24 if dur_min <= 120 else 32))
    compatible = filter_compatible_archetypes(
        shape=content_info["content_shape"],
        policy=content_info["data_policy"],
        tone=content_info["tone"],
        slide_count=est_slides,
    )
    scored = _score_archetypes(compatible, media_summary, content_info, brand_trust)
    top_3 = _build_top_3_entries(scored, brand_trust, use_brand_color=use_brand_color)

    # 5. Select winning or user-chosen archetype
    if selected_archetype:
        chosen_id = resolve_archetype_id(selected_archetype)
        selection_mode = "user_override"
    else:
        chosen_id = scored[0][1] if scored else "swiss-modernist"
        selection_mode = "auto_top1"

    archetype_cfg = get_archetype(chosen_id)
    colors, brand_meta = apply_brand_dna(archetype_cfg, brand_trust, use_brand_color=use_brand_color)
    fonts = dict(archetype_cfg["fonts"])

    # 6. Video Display Font Matching (verified SIL-OFL local TTFs only)
    font_match = match_video_display_font(
        session=session,
        session_dir=sdir,
        media_summary=media_summary,
        content_info=content_info,
        archetype_cfg=archetype_cfg,
        enable_llm=enable_llm,
    )
    if use_brand_color and float(font_match.get("confidence", 0.0)) >= 0.60:
        matched_fam, matched_wt = _resolve_verified_display_font(
            str(font_match["family"]),
            int(font_match["weight"]),
            fallback_family=fonts["display"],
            fallback_weight=int(fonts["display_weight"]),
        )
        fonts["display"] = matched_fam
        fonts["display_weight"] = matched_wt

    video_style = {
        "enabled": bool(use_brand_color),
        "swatches": list(brand_meta.get("video_palette_swatches") or []),
        "frame_count": int(brand_meta.get("video_style_frame_count", 0)),
        "source": str(brand_meta.get("video_palette_source") or "abstain"),
        "warmth": str(brand_meta.get("video_warmth") or "neutral"),
        "dark_panel_raw": brand_meta.get("video_dark_panel"),
        "font_match": {
            "family": str(font_match["family"]),
            "weight": int(font_match["weight"]),
            "category": str(font_match["category"]),
            "source": str(font_match["source"]),
            "reason": str(font_match["reason"]),
        },
    }

    evidence_mode = compute_evidence_mode(media_summary, archetype_cfg, content_info)
    variation = compute_variation_dials(
        archetype_cfg=archetype_cfg,
        media_summary=media_summary,
        content_info=content_info,
        evidence_mode=evidence_mode,
        brand_hex=brand_trust.get("brand_accent_raw") if use_brand_color else None,
        ledger_summary=ledger_summary,
    )

    provenance_summary = {
        "selection_mode": selection_mode,
        "classifier_source": content_info["source"],
        "domain_tag": content_info["domain_tag"],
        "tone": content_info["tone"],
        "media_shares": media_summary["shares"],
        "surface_polarity": media_summary["surface_polarity"],
        "visual_evidence_ratio": media_summary["visual_evidence_ratio"],
        "brand": brand_meta,
        "video_font_match": video_style["font_match"],
        "bokeh_blocked_count": media_summary["bokeh_blocked_count"],
        "ide_detected_count": media_summary["ide_detected_count"],
        "keep_faces": bool((session.get("privacy_policy") or {}).get("keep_faces", True)),
    }

    spec: dict[str, Any] = {
        "schema_version": 2,
        "spec_hash": "",
        "archetype_id": chosen_id,
        "content_shape": content_info["content_shape"],
        "data_policy": content_info["data_policy"],
        "evidence_mode": evidence_mode,
        "polarity": archetype_cfg["polarity"],
        "colors": colors,
        "fonts": fonts,
        "geometry": dict(archetype_cfg["geometry"]),
        "chart_grammar": dict(archetype_cfg["chart_grammar"]),
        "variation": variation,
        "video_style": video_style,
        "top_3": top_3,
        "provenance": provenance_summary,
    }
    spec["spec_hash"] = compute_spec_hash(spec)

    # Detailed decision audit log at provenance.json
    full_provenance: dict[str, Any] = {
        "schema_version": 2,
        "slug": session.get("slug") or sdir.parent.name,
        "spec_hash": spec["spec_hash"],
        "archetype_id": chosen_id,
        "selection_mode": selection_mode,
        "content_classification": content_info,
        "media_summary": {
            k: v for k, v in media_summary.items() if k not in ("shot_reports", "style_frame_candidates")
        },
        "shot_count_analyzed": len(media_summary["shot_reports"]),
        "brand_trust": brand_trust,
        "brand_dna_application": brand_meta,
        "video_style": video_style,
        "compatible_archetypes": compatible,
        "ranking": [{"archetype_id": a, "score": s, "reason": r} for s, a, r in scored],
        "evidence_mode": evidence_mode,
        "variation": variation,
        "privacy_policy": session.get("privacy_policy") or {
            "keep_faces": True,
            "redact_secrets_pre_llm": True,
            "asr_primary_on_conflict": True,
        },
    }

    _atomic_write_json(sdir / "style_spec.json", spec)
    _atomic_write_json(sdir / "provenance.json", full_provenance)
    return spec


def select_archetype_for_session(
    session_dir: Path | str,
    archetype_id: str,
    use_brand_color: bool = True,
) -> dict[str, Any]:
    """Re-freeze `style_spec.json` & `provenance.json` for a user-selected archetype + brand toggle."""
    return route_style_for_session(
        session_dir=session_dir,
        selected_archetype=resolve_archetype_id(archetype_id),
        use_brand_color=use_brand_color,
        enable_llm=False,
    )


# ==============================================================================
# 9. Legacy Compatibility Bridges
# ==============================================================================

def style_spec_to_legacy_tokens(spec: dict[str, Any]) -> dict[str, Any]:
    """Convert a frozen `StyleSpec v2` dict to the flat token dict used by legacy renderers.

    Matches every key returned by `typst_engine.extract_palette_tokens(...)` while
    also exposing `accent_text`, `accent_fill`, `brand_mode`, `brand_band_ink`,
    `chart_categorical`, `pos_green`, `neg_red`, `line`, `chart_grid`, and `spec_hash`.
    """
    c = spec.get("colors") or {}
    pol = str(spec.get("polarity") or "light")
    is_dark = pol == "dark"
    cat = list(c.get("chart_categorical") or [])

    bg_canvas = str(c.get("bg_canvas") or WHITE_HEX)
    bg_grad_end = str(c.get("bg_grad_end") or bg_canvas)
    surface = str(c.get("surface") or WHITE_HEX)
    surface_alt = str(c.get("surface_alt") or surface)
    dark_panel = str(c.get("dark_panel") or BLACK_HEX)
    ink_body = str(c.get("ink_body") or BLACK_HEX)
    ink_muted = str(c.get("ink_muted") or ink_body)
    ink_dark = str(c.get("ink_dark") or WHITE_HEX)
    accent_text = str(c.get("accent_text") or ink_body)
    accent_fill = str(c.get("accent_fill") or accent_text)

    warm = cat[1] if len(cat) > 1 else accent_fill
    cool = cat[0] if len(cat) > 0 else accent_text

    # Badge contrast on accent_fill (works cleanly in BRAND_BAND mode too!)
    badge_bg = accent_fill
    badge_ink = (
        BLACK_HEX
        if wcag_contrast(BLACK_HEX, badge_bg) >= wcag_contrast(WHITE_HEX, badge_bg)
        else WHITE_HEX
    )
    ink_bg = (
        ink_dark
        if wcag_contrast(ink_dark, bg_canvas) >= wcag_contrast(ink_body, bg_canvas)
        else ink_body
    )

    return {
        "bg1": bg_canvas,
        "bg2": bg_grad_end,
        "bg3": dark_panel,
        "surface": surface,
        "surface_alt": surface_alt,
        "dark_panel": dark_panel,
        "ink_surface": ink_body,
        "ink_alt": ink_body,
        "ink_muted": ink_muted,
        "ink_dark": ink_dark,
        "ink_bg": ink_bg,
        "accent": accent_text,
        "accent_text": accent_text,
        "accent_fill": accent_fill,
        "brand_accent_raw": c.get("brand_accent_raw"),
        "brand_mode": str(c.get("brand_mode") or "ARCHETYPE_DEFAULT"),
        "brand_band_ink": badge_ink,
        "warm": warm,
        "cool": cool,
        "badge_bg": badge_bg,
        "badge_ink": badge_ink,
        "metric_surface": accent_text,
        "metric_dark": warm if wcag_contrast(warm, dark_panel) >= 4.5 else ink_dark,
        "line": str(c.get("line") or ink_muted),
        "chart_grid": str(c.get("chart_grid") or c.get("line") or ink_muted),
        "pos_green": str(c.get("pos_green") or cool),
        "neg_red": str(c.get("neg_red") or warm),
        "chart_categorical": cat,
        "polarity": pol,
        "is_dark": is_dark,
        "spec_hash": str(spec.get("spec_hash") or ""),
    }


def style_spec_to_legacy_style_dna(spec: dict[str, Any]) -> dict[str, Any]:
    """Convert frozen `StyleSpec v2` into a backwards-compatible `style_dna` dictionary."""
    aid = str(spec.get("archetype_id") or "swiss-modernist")
    cfg = get_archetype(aid)
    c = spec.get("colors") or cfg["colors"]
    f = spec.get("fonts") or cfg["fonts"]
    cat = list(c.get("chart_categorical") or cfg["colors"]["chart_categorical"])
    is_dark = str(spec.get("polarity") or cfg["polarity"]) == "dark"

    return {
        "schema_version": 2,
        "spec_hash": spec.get("spec_hash", ""),
        "style_class": "NATIVE_STYLE" if c.get("brand_mode") == "WHOLE_BLOCK" else "CURATED_ARCHETYPE",
        "theme_family": aid,
        "archetype_id": aid,
        "domain": (spec.get("provenance") or {}).get("domain_tag", aid),
        "polarity": spec.get("polarity", cfg["polarity"]),
        "content_shape": spec.get("content_shape", "ARGUMENT"),
        "data_policy": spec.get("data_policy", "standard"),
        "evidence_mode": spec.get("evidence_mode", "HYBRID"),
        "fonts": dict(f),
        "colors": dict(c),
        "geometry": dict(spec.get("geometry") or cfg["geometry"]),
        "chart_grammar": dict(spec.get("chart_grammar") or cfg["chart_grammar"]),
        "variation": dict(spec.get("variation") or {}),
        "video_style": dict(spec.get("video_style") or {}),
        "palette": {
            "bg_primary": c["bg_canvas"] if is_dark else c["dark_panel"],
            "bg_secondary": c["surface_alt"] if is_dark else c["dark_panel"],
            "bg_tertiary": c["dark_panel"],
            "surface_card": c["surface"],
            "surface_alt": c["surface_alt"],
            "accent_primary": c["accent_text"],
            "accent_warm": cat[1],
            "accent_cool": cat[0],
            "accent_earth": cat[4],
            "ink_light": c["ink_dark"],
            "ink_dark": c["ink_body"] if not is_dark else c["dark_panel"],
            "ink_primary": c["ink_body"],
            "ink_muted": c["ink_muted"],
        },
        "textures": dict(cfg.get("textures") or {"grain_std": 0.0, "shadow": {"dx": 0, "dy": 2, "blur": 6, "alpha": 0.1}}),
    }
