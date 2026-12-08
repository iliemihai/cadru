"""Physical Texture Engine & Legacy Style Compatibility Bridge for Video-to-Deck Studio.

Refactored for Master Plan v5 (WP-D):
  - `detect_domain()` DELETED — all routing delegates to `studio/router.py` & `studio/style_archetypes.py`.
  - `PAPER_DIORAMA_ROLES` hardcoded anchor dict REMOVED.
  - `CURATED_THEMES` delegates 100% to the 12 P0 declarative OFL archetypes in `studio/style_archetypes.py`.
  - B12 fixed: `WATERMARK_RE` cleans OCR text ONLY (`clean_ocr_watermarks`), NEVER filters brand
    candidates or blocks institutional corner logos.
  - Rule R6 compliant: ZERO hardcoded hex color literals in this module.
  - Retains OKLab k-means flat-region palette extraction, 2nd-order polynomial illumination fitting
    (`light.png`), and organic paper/film grain synthesis (`grain.png`).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from studio.router import (
    _score_archetypes,
    classify_content_deterministic,
    style_spec_to_legacy_style_dna,
)
from studio.style_archetypes import (
    WHITE_HEX,
    archetype_to_legacy_theme,
    build_legacy_curated_themes,
    filter_compatible_archetypes,
    get_archetype,
    hex_to_rgb,
    relative_luminance,
    resolve_archetype_id,
    rgb_to_hex,
    srgb_to_oklab,
    wcag_contrast,
)

W_ASSET, H_ASSET = 1920, 1080
W_FIT, H_FIT = 960, 540

# Single source of truth: delegates all curated themes to the 12 P0 OFL archetypes
CURATED_THEMES: dict[str, dict[str, Any]] = build_legacy_curated_themes()

# B12: WATERMARK_RE is strictly for cleaning OCR boilerplate text ONLY — NEVER filters brand candidates!
WATERMARK_RE = re.compile(
    r"(livestream|share|ipam\.ucla|pure and applied|maximum occupancy|exceed 99|^i[oa]m$)",
    re.IGNORECASE,
)
CHAPTER_CARD_RE = re.compile(
    r"\b(chapter|part|act|section)\s+(\d+|[ivx]+|one|two|three|four|five)\b",
    re.IGNORECASE,
)


def clean_ocr_watermarks(text: str) -> str:
    """Remove boilerplate livestream/room-occupancy lines from OCR text ONLY (B12)."""
    if not text:
        return ""
    kept = [
        ln.strip()
        for ln in str(text).splitlines()
        if ln.strip() and not WATERMARK_RE.search(ln.strip())
    ]
    return "\n".join(kept)


def kmeans(x: np.ndarray, k: int, it: int = 30, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    c = x[rng.choice(len(x), k, replace=False)]
    lab = np.zeros(len(x), dtype=int)
    for _ in range(it):
        lab = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
        c = np.array([x[lab == i].mean(0) if (lab == i).any() else c[i] for i in range(k)])
    return c, np.bincount(lab, minlength=k) / len(x), lab


def frame_visual_metrics(im: Image.Image) -> dict[str, float]:
    """Compute graphic_score (flat^2 * strong_edges) plus chromatic flatness in OKLab."""
    rgb_im = im.convert("RGB")
    g72 = np.asarray(rgb_im.convert("L").resize((128, 72), Image.BILINEAR), dtype=float)
    dx = np.abs(g72[:-1, :-1] - g72[:-1, 1:])
    dy = np.abs(g72[:-1, :-1] - g72[1:, :-1])
    m = np.maximum(dx, dy)
    flat = float((m < 5.0).mean())
    strong = float((m > 36.0).mean())
    graphic_score = float(strong * flat * flat)

    arr = np.asarray(rgb_im.resize((160, 90), Image.BILINEAR), dtype=float)
    arr_mid = arr[6:-6, 8:-8]
    g_mid = arr_mid.mean(2)
    gm = np.maximum(np.abs(g_mid[:-1, :-1] - g_mid[:-1, 1:]), np.abs(g_mid[:-1, :-1] - g_mid[1:, :-1]))
    lab = srgb_to_oklab(arr_mid[:-1, :-1])
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    lum = lab[..., 0]
    chromatic_flat = float(((gm < 5.0) & (lum > 0.25) & (chroma > 0.05)).mean())
    chroma_p85 = float(np.quantile(chroma, 0.85))
    return {
        "graphic_score": round(graphic_score, 5),
        "flat_ratio": round(flat, 4),
        "strong_edge_ratio": round(strong, 4),
        "chromatic_flat_ratio": round(chromatic_flat, 4),
        "chroma_p85": round(chroma_p85, 4),
    }


def classify_video_style(
    candidate_paths: list[Path],
    ocr_texts: list[str],
    transcript_text: str = "",
    video_name: str = "",
) -> dict[str, Any]:
    """Legacy wrapper delegating cleanly to the v5 3-axis archetype router.

    Fixes B12: `WATERMARK_RE` never filters brand candidates or blocks classification.
    """
    metrics_list: list[dict[str, float]] = []
    for p in candidate_paths:
        if p.is_file():
            with Image.open(p) as im:
                metrics_list.append(frame_visual_metrics(im))

    cleaned_ocr = [clean_ocr_watermarks(t) for t in ocr_texts if t]
    title_cards = sum(
        1 for txt in cleaned_ocr if CHAPTER_CARD_RE.search(txt) and len(txt) < 80
    )

    art_frames = [
        m for m in metrics_list
        if m["chromatic_flat_ratio"] >= 0.35 and m["chroma_p85"] >= 0.075
    ]
    rich_graphic = [
        m for m in metrics_list
        if m["chromatic_flat_ratio"] >= 0.24 and m["chroma_p85"] >= 0.060 and m["graphic_score"] >= 0.018
    ]
    cflat_p75 = float(np.quantile([m["chromatic_flat_ratio"] for m in metrics_list], 0.75)) if metrics_list else 0.0
    chroma_p75 = float(np.quantile([m["chroma_p85"] for m in metrics_list], 0.75)) if metrics_list else 0.0
    mean_graphic = float(np.mean([m["graphic_score"] for m in metrics_list])) if metrics_list else 0.0

    is_designed = bool(
        metrics_list
        and (
            len(art_frames) >= 2
            or (len(art_frames) >= 1 and (title_cards >= 1 or len(rich_graphic) >= 2))
            or (cflat_p75 >= 0.22 and chroma_p75 >= 0.068)
        )
    )

    # Delegate domain/shape/archetype selection to router.py (no detect_domain!)
    designed_share = 0.65 if is_designed else 0.0
    synthetic_session = {
        "video": {"name": video_name, "duration_s": 600.0, "vertical_9x16": False},
        "chapters": [],
        "skips": [],
        "shots": [{"ocr_text": t} for t in cleaned_ocr],
        "transcript": [{"t_s": 0.0, "end_s": 60.0, "text": transcript_text}] if transcript_text else [],
    }
    media_summary = {
        "shares": {
            "DESIGNED": designed_share,
            "SLIDES": 0.0,
            "SCREEN": 0.0,
            "BOARD": 0.0,
            "CAMERA": 1.0 - designed_share,
        },
        "non_camera_share": designed_share,
        "visual_evidence_ratio": designed_share,
        "surface_polarity": "light" if is_designed else None,
        "bokeh_blocked_count": 0,
        "ide_detected_count": 0,
        "default_template_count": 0,
        "designed_shot_count": len(art_frames) + len(rich_graphic),
        "style_frame_count": len(art_frames) + len(rich_graphic) + title_cards,
        "total_valid_shots": len(metrics_list),
    }
    content_info = classify_content_deterministic(synthetic_session, media_summary)
    compatible = filter_compatible_archetypes(
        shape=content_info["content_shape"],
        policy=content_info["data_policy"],
        tone=content_info["tone"],
    )
    scored = _score_archetypes(compatible, media_summary, content_info, {"brand_accent_raw": None})
    chosen_id = "paper-diorama" if is_designed else (scored[0][1] if scored else "swiss-modernist")

    router_metrics = {
        "mean_graphic_score": round(mean_graphic, 5),
        "chromatic_flat_p75": round(cflat_p75, 4),
        "chroma_p85_p75": round(chroma_p75, 4),
        "art_frame_count": len(art_frames),
        "rich_graphic_count": len(rich_graphic),
        "title_card_count": title_cards,
        "content_shape": content_info["content_shape"],
        "data_policy": content_info["data_policy"],
    }

    return {
        "style_class": "NATIVE_STYLE" if is_designed else "CURATED_ARCHETYPE",
        "theme_family": chosen_id,
        "domain": content_info["domain_tag"],
        "router_metrics": router_metrics,
    }


def _role_contrast_ok(role: str, candidate_hex: str, anchors: dict[str, str]) -> bool:
    """Ensure extracted frame colors never violate semantic contrast guarantees."""
    if role.startswith("bg_"):
        return wcag_contrast(candidate_hex, anchors["ink_light"]) >= 5.5
    if role.startswith("surface_"):
        return wcag_contrast(candidate_hex, anchors["ink_dark"]) >= 8.5
    if role == "ink_light":
        return all(wcag_contrast(candidate_hex, anchors[b]) >= 6.5 for b in ("bg_primary", "bg_secondary", "bg_tertiary"))
    if role == "ink_dark":
        return all(wcag_contrast(candidate_hex, anchors[s]) >= 9.0 for s in ("surface_card", "surface_alt"))
    if role == "ink_muted":
        return wcag_contrast(candidate_hex, anchors["surface_card"]) >= 4.8
    return True


def extract_oklab_palette(
    frame_paths: list[Path],
    role_anchors: dict[str, str] | None = None,
    base_archetype: str = "paper-diorama",
) -> tuple[dict[str, str], dict[str, Any]]:
    """Extract OKLab k-means palette from graphic flat-art frames with chroma & contrast guards."""
    anchors = dict(role_anchors or archetype_to_legacy_theme(base_archetype)["palette"])
    valid_paths = [p for p in frame_paths if p.is_file()]
    if not valid_paths:
        return anchors, {"clusters": [], "matched_from_frames": 0}

    px = np.concatenate(
        [
            np.asarray(Image.open(f).convert("RGB").resize((200, 112), Image.BILINEAR), dtype=float).reshape(-1, 3)
            for f in valid_paths
        ],
        axis=0,
    )
    lab = srgb_to_oklab(px)
    cent, share, idx = kmeans(lab, 22, it=32, seed=0)

    clusters = []
    for i in np.argsort(-share):
        if share[i] <= 0.002:
            continue
        med_rgb = np.median(px[idx == i], axis=0)
        hex_col = rgb_to_hex(med_rgb)
        clusters.append(
            {
                "hex": hex_col,
                "share": round(float(share[i]), 3),
                "lab": cent[i],
            }
        )

    pairs: list[tuple[float, str, int]] = []
    for role, ref_hex in anchors.items():
        r_lab = srgb_to_oklab(np.array(hex_to_rgb(ref_hex), dtype=float))
        r_chroma = float(np.hypot(r_lab[1], r_lab[2]))
        for j, c in enumerate(clusters):
            c_chroma = float(np.hypot(c["lab"][1], c["lab"][2]))
            chroma_ok = c_chroma >= 0.80 * r_chroma
            contrast_ok = _role_contrast_ok(role, c["hex"], anchors)
            d_e = float(np.sqrt(((c["lab"] - r_lab) ** 2).sum())) if (chroma_ok and contrast_ok) else 9.0
            pairs.append((d_e, role, j))

    used_roles: set[str] = set()
    used_clusters: set[int] = set()
    palette: dict[str, str] = {}
    provenance: dict[str, Any] = {}

    for d_e, role, j in sorted(pairs):
        if role in used_roles or j in used_clusters or d_e >= 0.115:
            continue
        used_roles.add(role)
        used_clusters.add(j)
        palette[role] = clusters[j]["hex"]
        provenance[role] = {"hex": clusters[j]["hex"], "source": "frames", "dE_oklab": round(d_e, 3)}

    for role in ("bg_primary", "bg_secondary", "bg_tertiary", "accent_primary", "accent_warm", "accent_cool"):
        if role in palette or role not in anchors:
            continue
        for j, c in enumerate(clusters):
            if j in used_clusters:
                continue
            c_chroma = float(np.hypot(c["lab"][1], c["lab"][2]))
            if role.startswith("bg_"):
                if c_chroma >= 0.025 and wcag_contrast(c["hex"], anchors["ink_light"]) >= 5.8:
                    used_roles.add(role)
                    used_clusters.add(j)
                    palette[role] = c["hex"]
                    provenance[role] = {"hex": c["hex"], "source": "frames_dominant", "dE_oklab": None}
                    break
            else:
                if c_chroma >= 0.075 and wcag_contrast(c["hex"], WHITE_HEX) >= 2.2:
                    used_roles.add(role)
                    used_clusters.add(j)
                    palette[role] = c["hex"]
                    provenance[role] = {"hex": c["hex"], "source": "frames_accent", "dE_oklab": None}
                    break

    for role, ref_hex in anchors.items():
        if role not in palette:
            palette[role] = ref_hex
            provenance[role] = {"hex": ref_hex, "source": "archetype_default", "dE_oklab": None}

    for bg_key in ("bg_primary", "bg_secondary", "bg_tertiary"):
        if bg_key in palette and wcag_contrast(palette["ink_light"], palette[bg_key]) < 5.5:
            palette[bg_key] = anchors[bg_key]
    for surf_key in ("surface_card", "surface_alt"):
        if surf_key in palette and wcag_contrast(palette["ink_dark"], palette[surf_key]) < 8.5:
            palette[surf_key] = anchors[surf_key]

    ordered = {r: palette[r] for r in anchors}
    meta = {
        "matched_from_frames": len(used_roles),
        "roles": provenance,
        "clusters": [{"hex": c["hex"], "share": c["share"]} for c in clusters[:16]],
    }
    return ordered, meta


def _fit_polynomial_light_from_frame(ref_path: Path) -> tuple[np.ndarray, list[float]]:
    """Fit 2nd-order polynomial log-illumination field from flat regions."""
    im = Image.open(ref_path).convert("RGB")
    ref = np.asarray(im.resize((W_FIT, H_FIT), Image.LANCZOS), dtype=float)
    smooth = np.asarray(im.resize((W_FIT, H_FIT), Image.LANCZOS).filter(ImageFilter.GaussianBlur(6)), dtype=float)

    lab_flat = srgb_to_oklab(smooth.reshape(-1, 3))
    _, _, rid_flat = kmeans(lab_flat, k=6, it=20, seed=2)
    rid = rid_flat.reshape(H_FIT, W_FIT)

    g = np.abs(np.diff(rid, axis=0, prepend=rid[:1])) + np.abs(np.diff(rid, axis=1, prepend=rid[:, :1]))
    edge = np.asarray(
        Image.fromarray((g > 0).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(23)),
        dtype=bool,
    )
    txt = ref.min(axis=2) > 175.0
    counts = np.bincount(rid.ravel(), minlength=6)
    valid_regions = [k for k in range(6) if counts[k] >= int(0.04 * W_FIT * H_FIT)]
    ok = (~edge) & (~txt) & np.isin(rid, valid_regions)

    yy, xx = np.mgrid[0:H_FIT, 0:W_FIT]
    X, Y = xx / W_FIT - 0.5, yy / H_FIT - 0.5
    cols = [X, Y, X * X, Y * Y, X * Y]

    if int(ok.sum()) < 2000 or len(valid_regions) < 2:
        light = 1.0 - 0.14 * (X * X + Y * Y) * 2.0
        return np.clip(light, 0.82, 1.0), [0.0, 0.0, -0.28, -0.28, 0.0]

    lum = np.log(ref.mean(axis=2) + 1.0)
    A = np.stack([c[ok] for c in cols] + [(rid[ok] == k).astype(float) for k in valid_regions], axis=1)
    sol = np.linalg.lstsq(A, lum[ok], rcond=None)[0]
    poly_coeffs = [float(v) for v in sol[:5]]
    light = np.exp(sum(s * c for s, c in zip(poly_coeffs, cols)))
    light /= float(light.max())
    light = np.clip(light, 0.78, 1.0)
    return light, [round(v, 4) for v in poly_coeffs]


def _measure_flat_patch_grain_std(ref_path: Path) -> float:
    """Measure high-frequency paper grain std from the flattest interior patch."""
    gray_im = Image.open(ref_path).convert("L").resize((W_ASSET, H_ASSET), Image.BICUBIC)
    ref = np.asarray(gray_im, dtype=float)
    low = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(12)), dtype=float)
    blur4 = np.asarray(gray_im.filter(ImageFilter.GaussianBlur(4)), dtype=float)

    best_std = 4.0
    best_flatness = float("inf")
    ph, pw = 240, 320
    for y in range(180, H_ASSET - ph - 180, 140):
        for x in range(200, W_ASSET - pw - 200, 180):
            lp = low[y : y + ph, x : x + pw]
            if lp.mean() < 35.0 or lp.mean() > 230.0:
                continue
            grad = float(np.abs(np.diff(lp, axis=0)).mean() + np.abs(np.diff(lp, axis=1)).mean())
            if grad < best_flatness:
                best_flatness = grad
                hf = ref[y : y + ph, x : x + pw] - blur4[y : y + ph, x : x + pw]
                best_std = float(hf.std())

    return float(np.clip(best_std, 1.8, 5.5))


def _write_light_png(light_small: np.ndarray, out_path: Path) -> None:
    l_img = Image.fromarray((np.clip(light_small, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
        (W_ASSET, H_ASSET), Image.BICUBIC
    )
    l_full = np.asarray(l_img, dtype=float) / 255.0
    alpha = ((1.0 - l_full) * 255.0).clip(0, 255).astype(np.uint8)
    rgba = np.dstack([np.zeros((H_ASSET, W_ASSET, 3), dtype=np.uint8), alpha])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_path, compress_level=4)


def _write_grain_png(grain_std: float, out_path: Path, blur_sigma: float = 1.0, seed: int = 3) -> None:
    if grain_std <= 0.01:
        rgba = np.zeros((H_ASSET, W_ASSET, 4), dtype=np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, "RGBA").save(out_path, compress_level=4)
        return
    n = np.random.default_rng(seed).normal(0.0, 1.0, (H_ASSET, W_ASSET))
    n_img = Image.fromarray(((n * 40.0) + 128.0).clip(0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(blur_sigma)
    )
    n_corr = np.asarray(n_img, dtype=float) - 128.0
    n_corr = n_corr / max(float(n_corr.std()), 1e-6) * grain_std
    alpha = np.where(n_corr > 0.0, n_corr / 160.0, -n_corr / 95.0).clip(0.0, 1.0)
    rgb = np.where(n_corr[..., None] > 0.0, 255, 0).repeat(3, axis=2).astype(np.uint8)
    rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_path, compress_level=4)


def fit_illumination_and_grain(
    frame_paths: list[Path],
    out_assets_dir: Path,
    style_class: str,
    theme_family: str,
) -> dict[str, Any]:
    """Generate physical textures (assets/light.png & assets/grain.png) for an archetype."""
    out_assets_dir.mkdir(parents=True, exist_ok=True)
    grain_path = out_assets_dir / "grain.png"
    light_path = out_assets_dir / "light.png"

    yy, xx = np.mgrid[0:H_FIT, 0:W_FIT]
    X, Y = xx / W_FIT - 0.5, yy / H_FIT - 0.5

    if style_class == "NATIVE_STYLE" and frame_paths:
        scored = []
        for p in frame_paths:
            if p.is_file():
                with Image.open(p) as im:
                    m = frame_visual_metrics(im)
                scored.append((m["chromatic_flat_ratio"], p))
        if scored:
            scored.sort(key=lambda t: t[0], reverse=True)
            best_ref = scored[0][1]
            light_field, poly_coeffs = _fit_polynomial_light_from_frame(best_ref)
            grain_std = _measure_flat_patch_grain_std(best_ref)
            _write_light_png(light_field, light_path)
            _write_grain_png(grain_std, grain_path, blur_sigma=1.0, seed=3)
            return {
                "grain_png": "assets/grain.png",
                "light_png": "assets/light.png",
                "grain_std": round(grain_std, 2),
                "shadow": {"dx": 4, "dy": 6, "blur": 12, "alpha": 0.24},
                "light_poly2": poly_coeffs,
                "fitted_from": best_ref.name,
            }

    aid = resolve_archetype_id(theme_family)
    cfg = get_archetype(aid)
    grain_std = float(cfg["textures"]["grain_std"])
    shadow = dict(cfg["textures"]["shadow"])

    if cfg["polarity"] == "dark":
        sx, sy = X + 0.03, Y + 0.08
        dist2 = (sx * sx * 1.2) + (sy * sy * 1.5)
        light_field = np.clip(1.0 - 0.26 * dist2, 0.84, 1.0)
        _write_light_png(light_field, light_path)
        _write_grain_png(grain_std, grain_path, blur_sigma=0.95, seed=19)
    elif cfg["polarity"] == "warm-paper":
        r2 = (X * X * 1.15) + (Y * Y * 1.35)
        light_field = np.clip(1.0 - 0.14 * r2, 0.92, 1.0)
        _write_light_png(light_field, light_path)
        _write_grain_png(grain_std, grain_path, blur_sigma=0.8, seed=11)
    else:
        light_field = np.ones((H_FIT, W_FIT), dtype=float)
        _write_light_png(light_field, light_path)
        _write_grain_png(grain_std, grain_path, blur_sigma=0.8, seed=7)

    return {
        "grain_png": "assets/grain.png",
        "light_png": "assets/light.png",
        "grain_std": grain_std,
        "shadow": shadow,
    }


def select_worthy_style_refs(raw_style_paths: list[Path], max_refs: int = 8) -> list[Path]:
    """Select clean chromatic flat-art reference frames for NATIVE_STYLE."""
    scored = []
    for p in raw_style_paths:
        if p.is_file():
            with Image.open(p) as im:
                m = frame_visual_metrics(im)
            if m["chromatic_flat_ratio"] >= 0.20 and m["chroma_p85"] >= 0.060:
                scored.append((m["chromatic_flat_ratio"] + 2.0 * m["graphic_score"], p))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:max_refs]]


def build_style_dna(run_dir: Path, raw_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build or load frozen style metadata for `run_dir`, honoring `session/style_spec.json` if present."""
    run_dir = Path(run_dir)

    # Rule R6 / B10: When a frozen session StyleSpec v2 exists, honor it unconditionally!
    frozen_spec_path = run_dir / "session" / "style_spec.json"
    if frozen_spec_path.is_file():
        spec = json.loads(frozen_spec_path.read_text(encoding="utf-8"))
        dna = style_spec_to_legacy_style_dna(spec)
        assets_dir = run_dir / "assets"
        textures_full = fit_illumination_and_grain([], assets_dir, dna["style_class"], dna["theme_family"])
        dna["textures"] = {
            "grain_png": textures_full["grain_png"],
            "light_png": textures_full["light_png"],
            "grain_std": textures_full["grain_std"],
            "shadow": textures_full["shadow"],
        }
        (run_dir / "style_dna.json").write_text(json.dumps(dna, indent=2, ensure_ascii=False) + "\n")
        return dna

    if raw_bundle is None:
        raw_bundle = json.loads((run_dir / "raw_bundle.json").read_text())

    raw_style_dir = run_dir / "raw_style_refs"
    raw_frames_dir = run_dir / "raw_frames"
    style_candidates = (
        sorted(raw_style_dir.glob("*.jpg"))
        if raw_style_dir.is_dir() and any(raw_style_dir.glob("*.jpg"))
        else sorted(raw_frames_dir.glob("*.jpg"))
    )

    ocr_texts: list[str] = []
    for item in raw_bundle.get("sections") or raw_bundle.get("frames") or []:
        if item.get("ocr_text"):
            ocr_texts.append(str(item["ocr_text"]))
        elif item.get("title"):
            ocr_texts.append(str(item["title"]))

    transcript_segs = raw_bundle.get("transcript") or []
    transcript_text = " ".join(str(s.get("text", "")) for s in transcript_segs)
    if not transcript_text and raw_bundle.get("sections"):
        transcript_text = " ".join(
            " ".join([str(s.get("title", "")), str(s.get("note", "")), " ".join(s.get("bullets") or [])])
            for s in raw_bundle["sections"]
        )

    routing = classify_video_style(
        candidate_paths=style_candidates,
        ocr_texts=ocr_texts,
        transcript_text=transcript_text,
        video_name=str(raw_bundle.get("video_name", "")),
    )

    style_class = routing["style_class"]
    theme_family = resolve_archetype_id(routing["theme_family"])
    assets_dir = run_dir / "assets"
    style_refs_out = assets_dir / "style_refs"
    if style_refs_out.exists():
        shutil.rmtree(style_refs_out)
    style_refs_out.mkdir(parents=True, exist_ok=True)

    cfg = archetype_to_legacy_theme(theme_family)
    copied_style_refs: list[str] = []
    if style_class == "NATIVE_STYLE":
        chosen_refs = select_worthy_style_refs(style_candidates, max_refs=10)
        for src in chosen_refs:
            dst = style_refs_out / src.name
            shutil.copy2(src, dst)
            copied_style_refs.append(f"assets/style_refs/{src.name}")
        palette, palette_meta = extract_oklab_palette(chosen_refs or style_candidates, base_archetype=theme_family)
        fonts = dict(cfg["fonts"])
        textures_full = fit_illumination_and_grain(chosen_refs or style_candidates, assets_dir, style_class, theme_family)
    else:
        palette = dict(cfg["palette"])
        palette_meta = {"matched_from_frames": 0, "archetype_id": theme_family}
        fonts = dict(cfg["fonts"])
        textures_full = fit_illumination_and_grain([], assets_dir, style_class, theme_family)

    style_dna = {
        "style_class": style_class,
        "theme_family": theme_family,
        "archetype_id": theme_family,
        "domain": routing["domain"],
        "polarity": cfg["polarity"],
        "fonts": fonts,
        "palette": palette,
        "colors": dict(cfg["colors"]),
        "textures": {
            "grain_png": textures_full["grain_png"],
            "light_png": textures_full["light_png"],
            "grain_std": textures_full["grain_std"],
            "shadow": textures_full["shadow"],
        },
        "style_refs": copied_style_refs,
        "router_metrics": routing["router_metrics"],
        "palette_provenance": palette_meta,
    }

    (run_dir / "style_dna.json").write_text(json.dumps(style_dna, indent=2, ensure_ascii=False) + "\n")
    return style_dna
