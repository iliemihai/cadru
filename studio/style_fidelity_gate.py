"""Fast Multimodal Vision Style Fidelity Gate (Master Plan v6.3).

Compares the video's ground-truth visual style sheet (`style_ref_sheet.jpg`)
side-by-side against rendered infographic tiles or sampled deck slides in ONE
compact composite JPEG (`<= 240 KB`), evaluated by `claude-sonnet-5-5`
(`effort="low"`, `timeout_s=45.0`).

ALWAYS fail-open: missing reference sheets, image errors, or LLM failures never
crash a compiled artifact — they cleanly return `ok=False, needs_repair=False`.
"""
from __future__ import annotations

import io
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = WORKSPACE_ROOT / "fonts"

MAX_COMPOSITE_BYTES = 240 * 1024  # Strict <= 240 KB budget

# Lean structured output schema — strictly 0 forbidden JSON Schema bound keys
STYLE_FIDELITY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "palette_fidelity",
        "shape_and_shadow",
        "anti_saas_purity",
        "legibility",
        "same_team_feel",
        "saas_tells",
        "defects",
    ],
    "properties": {
        "palette_fidelity": {"type": "number"},
        "shape_and_shadow": {"type": "number"},
        "anti_saas_purity": {"type": "number"},
        "legibility": {"type": "number"},
        "same_team_feel": {"type": "boolean"},
        "saas_tells": {
            "type": "array",
            "items": {"type": "string"},
        },
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["target_id", "issue", "fix"],
                "properties": {
                    "target_id": {"type": "string"},
                    "issue": {"type": "string"},
                    "fix": {"type": "string"},
                },
            },
        },
    },
}


_SYSTEM_PROMPT = (
    "You are an uncompromising creative director auditing visual style fidelity. "
    "Compare the reference video frames in Slot 1 against the generated outputs in Slots 2-4. "
    "Score harshly and honestly: reject generic white SaaS cards, corporate blue badges/circles, "
    "flat template boxes, palette drift, overlapping text, clipped text, or weak contrast. "
    "Output strict JSON matching the provided schema."
)


def _load_label_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        FONTS_DIR / "Inter-Bold.ttf",
        FONTS_DIR / "JetBrainsMono-Bold.ttf",
        FONTS_DIR / "PlusJakartaSans-Bold.ttf",
        FONTS_DIR / "IBMPlexSans-Bold.ttf",
    ]
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _clamp_score(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        if not math.isfinite(x):
            return default
        return round(max(0.0, min(10.0, x)), 2)
    except (TypeError, ValueError):
        return default


def _sample_indices(n: int, k: int = 3) -> list[int]:
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    if k == 3:
        return [0, n // 2, n - 1]
    step = (n - 1) / max(1, k - 1)
    return sorted({int(round(i * step)) for i in range(k)})


def _slice_infographic_tiles(
    img: Image.Image,
    target_ids: list[str] | None,
) -> list[tuple[str, Image.Image]]:
    """Slice a single tall infographic PNG into up to 3 labeled visual tiles."""
    w, h = img.size
    ids = [str(t).strip() for t in (target_ids or []) if str(t).strip()]

    if h <= int(w * 1.35):
        label = ids[0] if ids else "infographic"
        return [(label, img.copy())]

    # Choose 3 tiles (top, middle, bottom) for tall posters, or 2 for medium posters
    n_tiles = 3 if (h >= int(w * 1.85) or len(ids) >= 3) else 2
    tile_h = min(h, max(int(w * 0.78), int(round(h / n_tiles))))

    if n_tiles == 2:
        y_starts = [0, max(0, h - tile_h)]
        default_labels = ["top", "bottom"]
    else:
        y_starts = [
            0,
            max(0, (h - tile_h) // 2),
            max(0, h - tile_h),
        ]
        default_labels = ["top", "middle", "bottom"]

    if ids:
        idxs = _sample_indices(len(ids), n_tiles)
        labels = [ids[i] for i in idxs]
        while len(labels) < n_tiles:
            labels.append(default_labels[len(labels)])
    else:
        labels = default_labels

    tiles: list[tuple[str, Image.Image]] = []
    for label, y0 in zip(labels, y_starts):
        y1 = min(h, y0 + tile_h)
        tiles.append((label, img.crop((0, y0, w, y1))))
    return tiles


def _fit_into_cell(img: Image.Image, cell_w: int, cell_h: int) -> Image.Image:
    """Letterbox `img` cleanly into `(cell_w, cell_h)` preserving aspect ratio."""
    rgb = img.convert("RGB")
    src_w, src_h = rgb.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("RGB", (cell_w, cell_h), (24, 26, 34))
    scale = min(cell_w / src_w, cell_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (cell_w, cell_h), (24, 26, 34))
    ox = (cell_w - new_w) // 2
    oy = (cell_h - new_h) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def build_style_comparison_sheet(
    style_ref_sheet: Path,
    rendered_pngs: list[Path],
    *,
    mode: str = "infographic",
    target_ids: list[str] | None = None,
    out_path: Path | None = None,
    max_bytes: int = MAX_COMPOSITE_BYTES,
) -> tuple[Path, list[dict[str, str]], int]:
    """Build ONE compact side-by-side comparison JPEG (`<= 240 KB`).

    Slot 1 holds `style_ref_sheet` (ORIGINAL VIDEO STYLE).
    Slots 2-4 hold up to 3 cropped infographic tiles OR 3 sampled deck slides,
    each clearly labeled with its `target_id`.

    Returns `(jpeg_path, slot_manifest, byte_size)`.
    """
    ref_path = Path(style_ref_sheet)
    if not ref_path.is_file() or ref_path.stat().st_size == 0:
        raise FileNotFoundError(f"Style reference sheet not found: {ref_path}")

    valid_pngs = [Path(p) for p in (rendered_pngs or []) if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    if not valid_pngs:
        raise FileNotFoundError("No valid rendered PNGs provided for style comparison")

    norm_mode = (mode or "infographic").strip().lower()
    raw_ids = [str(t).strip() for t in (target_ids or [])]

    with Image.open(ref_path) as ref_im:
        ref_img = ref_im.convert("RGB")

    output_slots: list[tuple[str, Image.Image]] = []
    if norm_mode == "infographic" and len(valid_pngs) == 1:
        with Image.open(valid_pngs[0]) as poster_im:
            output_slots = _slice_infographic_tiles(poster_im.convert("RGB"), target_ids)
    else:
        chosen_idxs = _sample_indices(len(valid_pngs), 3)
        for idx in chosen_idxs:
            p = valid_pngs[idx]
            tid = raw_ids[idx] if (idx < len(raw_ids) and raw_ids[idx]) else p.stem
            with Image.open(p) as im:
                output_slots.append((tid, im.convert("RGB")))

    output_slots = output_slots[:3]
    all_slots: list[tuple[str, str, Image.Image]] = [
        ("SLOT 1: ORIGINAL VIDEO STYLE", "style_ref", ref_img)
    ]
    for slot_i, (tid, im) in enumerate(output_slots, start=2):
        all_slots.append((f"SLOT {slot_i}: {tid}", tid, im))

    # Compose 2x2 grid (or 2x1 if only 2 total slots)
    cols = 2
    rows = 2 if len(all_slots) > 2 else 1
    cell_w = 620
    cell_h = 370
    header_h = 30
    gap = 12
    pad = 12

    sheet_w = pad * 2 + cols * cell_w + (cols - 1) * gap
    sheet_h = pad * 2 + rows * (cell_h + header_h) + (rows - 1) * gap

    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    font = _load_label_font(15)

    slot_manifest: list[dict[str, str]] = []
    for idx, (label, tid, im) in enumerate(all_slots):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + gap)
        y0 = pad + r * (cell_h + header_h + gap)

        # Header bar: distinct amber-gold accent for Slot 1 reference, cool slate for outputs
        bar_bg = (54, 42, 18) if idx == 0 else (30, 34, 46)
        bar_fg = (255, 224, 130) if idx == 0 else (238, 242, 248)
        border_col = (212, 165, 58) if idx == 0 else (72, 80, 98)

        draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=bar_bg)
        draw.text((x0 + 10, y0 + 6), label[:64], fill=bar_fg, font=font)

        fitted = _fit_into_cell(im, cell_w, cell_h)
        sheet.paste(fitted, (x0, y0 + header_h))
        draw.rectangle(
            [x0, y0, x0 + cell_w - 1, y0 + header_h + cell_h - 1],
            outline=border_col,
            width=2,
        )
        slot_manifest.append({"slot": f"SLOT {idx + 1}", "target_id": tid, "label": label})

    # Encode strictly <= max_bytes (240 KB)
    work_img = sheet
    jpeg_bytes = b""
    for _scale_round in range(5):
        for quality in (80, 70, 60, 50, 40, 32):
            buf = io.BytesIO()
            work_img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
            data = buf.getvalue()
            jpeg_bytes = data
            if len(data) <= max_bytes:
                break
        if len(jpeg_bytes) <= max_bytes:
            break
        nw = max(360, int(work_img.width * 0.82))
        nh = max(240, int(work_img.height * 0.82))
        work_img = work_img.resize((nw, nh), Image.Resampling.LANCZOS)

    if out_path is None:
        tf = tempfile.NamedTemporaryFile(prefix="cadru_style_gate_", suffix=".jpg", delete=False)
        target_path = Path(tf.name)
        tf.close()
    else:
        target_path = Path(out_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

    target_path.write_bytes(jpeg_bytes)
    return target_path, slot_manifest, len(jpeg_bytes)


def _is_critical_defect(defect: dict[str, str]) -> bool:
    issue = defect.get("issue", "").strip()
    if not issue or issue.lower() in ("none", "n/a", "no issues"):
        return False
    low = issue.lower()
    if low.startswith("[minor]") or low.startswith("minor:") or low.startswith("nit:"):
        return False
    return True


def _fail_open_result(error: str, *, polarity_check: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "style_match_score": None,
        "needs_repair": False,
        "defects": [],
        "error": str(error),
    }
    if polarity_check is not None:
        p_viol = bool(polarity_check.get("polarity_violation", False))
        out["polarity_check"] = polarity_check
        out["polarity_violation"] = p_viol
        if p_viol:
            out["needs_repair"] = True
            out["defects"] = list(polarity_check.get("defects") or [])
    return out


def _measure_render_canvas_luminance(img_path: Path) -> tuple[float, float] | None:
    """Measure `(median_luminance, mean_luminance)` of a rendered artifact PNG in `0.0..1.0`."""
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h <= 0:
                return None
            # Downsample preserving aspect for fast deterministic measurement
            max_dim = 320
            scale = min(1.0, max_dim / max(w, h))
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            arr = np.asarray(rgb.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
            lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) / 255.0
            return float(np.median(lum)), float(np.mean(lum))
    except Exception:
        return None


def check_polarity_mismatch(
    style_ref_sheet: Path | str | None,
    rendered_pngs: list[Path | str],
    *,
    target_ids: list[str] | None = None,
    required_polarity: str | None = None,
) -> dict[str, Any]:
    """Lightweight deterministic polarity-mismatch check (Master Plan v6.5 WP2).

    Uses `analyze_style_ref_visual_dna()` on `style_ref_sheet` and compares its
    `required_polarity` against the average canvas luminance (`avg_bg_lum`) of the
    rendered PNGs. Flags a clear polarity inversion violation if a dark-polarity
    video (`required_polarity == "dark"`) receives a bright light-canvas render
    (`avg_bg_lum > 0.55`).
    """
    from studio.style_preview_engine import analyze_style_ref_visual_dna

    dna = analyze_style_ref_visual_dna(style_ref_sheet) if style_ref_sheet else {
        "ok": False,
        "required_polarity": "auto",
        "median_luminance": 0.5,
        "dark_frac": 0.0,
        "light_frac": 0.0,
    }
    req_pol = (
        str(required_polarity).strip().lower()
        if required_polarity and str(required_polarity).strip()
        else str(dna.get("required_polarity") or "auto").strip().lower()
    )

    valid_pngs = [
        Path(p) for p in (rendered_pngs or [])
        if p and Path(p).is_file() and Path(p).stat().st_size > 0
    ]
    if not valid_pngs:
        return {
            "ok": False,
            "required_polarity": req_pol,
            "ref_median_luminance": dna.get("median_luminance"),
            "ref_dark_frac": dna.get("dark_frac"),
            "avg_bg_lum": None,
            "avg_mean_lum": None,
            "per_render": [],
            "polarity_violation": False,
            "violation_reason": None,
            "defects": [],
        }

    chosen_idxs = _sample_indices(len(valid_pngs), 4)
    raw_ids = [str(t).strip() for t in (target_ids or [])]
    per_render: list[dict[str, Any]] = []
    med_vals: list[float] = []
    mean_vals: list[float] = []

    for idx in chosen_idxs:
        p = valid_pngs[idx]
        tid = raw_ids[idx] if (idx < len(raw_ids) and raw_ids[idx]) else p.stem
        meas = _measure_render_canvas_luminance(p)
        if meas is None:
            continue
        med_l, mean_l = meas
        med_vals.append(med_l)
        mean_vals.append(mean_l)
        per_render.append(
            {
                "target_id": tid,
                "path": str(p),
                "bg_lum": round(med_l, 4),
                "mean_lum": round(mean_l, 4),
            }
        )

    if not med_vals:
        return {
            "ok": False,
            "required_polarity": req_pol,
            "ref_median_luminance": dna.get("median_luminance"),
            "ref_dark_frac": dna.get("dark_frac"),
            "avg_bg_lum": None,
            "avg_mean_lum": None,
            "per_render": [],
            "polarity_violation": False,
            "violation_reason": None,
            "defects": [],
        }

    avg_bg_lum = float(sum(med_vals) / len(med_vals))
    avg_mean_lum = float(sum(mean_vals) / len(mean_vals))

    polarity_violation = False
    violation_reason: str | None = None
    defects: list[dict[str, str]] = []

    if req_pol == "dark" and avg_bg_lum > 0.55:
        polarity_violation = True
        ref_l_med = float(dna.get("median_luminance", 0.0) or 0.0)
        ref_dark = float(dna.get("dark_frac", 0.0) or 0.0)
        violation_reason = (
            f"POLARITY INVERSION: Source video requires dark polarity "
            f"(ref L_med={ref_l_med:.2f}, dark_frac={ref_dark:.0%}), "
            f"but rendered output has bright light canvas (avg_bg_lum={avg_bg_lum:.2f} > 0.55)."
        )
        fix_str = (
            "Re-anchor --bg-canvas / --vb-bg and slide/plate backgrounds to a deep dark surface "
            "(L <= 0.14, e.g. #0e1015) sampled from the video with high-contrast light ink (L >= 0.85) "
            "and accents sampled from the video."
        )
        bright_targets = [r["target_id"] for r in per_render if r["bg_lum"] > 0.55]
        if not bright_targets:
            bright_targets = [per_render[0]["target_id"]]
        for tid in bright_targets[:3]:
            defects.append(
                {
                    "target_id": tid,
                    "issue": violation_reason,
                    "fix": fix_str,
                }
            )

    return {
        "ok": True,
        "required_polarity": req_pol,
        "ref_median_luminance": dna.get("median_luminance"),
        "ref_dark_frac": dna.get("dark_frac"),
        "avg_bg_lum": round(avg_bg_lum, 4),
        "avg_mean_lum": round(avg_mean_lum, 4),
        "per_render": per_render,
        "polarity_violation": polarity_violation,
        "violation_reason": violation_reason,
        "defects": defects,
    }


def run_fast_vision_style_check(
    style_ref_sheet: Path | None,
    rendered_pngs: list[Path],
    *,
    mode: str = "infographic",
    target_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run 1x fast Sonnet-5.5 low-effort Vision comparison against the video's true style sheet.

    ALWAYS fail-open: returns `{ok: False, style_match_score: None, needs_repair: False,
    defects: [], error: ...}` on missing inputs or any runtime/LLM error.
    """
    if style_ref_sheet is None:
        return _fail_open_result("style_ref_sheet is None")
    ref_path = Path(style_ref_sheet)
    if not ref_path.is_file() or ref_path.stat().st_size == 0:
        return _fail_open_result(f"style_ref_sheet missing or empty: {ref_path}")

    valid_pngs = [Path(p) for p in (rendered_pngs or []) if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    if not valid_pngs:
        return _fail_open_result("no valid rendered PNGs to inspect")

    # Deterministic polarity-mismatch check (zero LLM, catches dark->light inversion directly)
    polarity_check = check_polarity_mismatch(
        ref_path,
        valid_pngs,
        target_ids=target_ids,
    )

    composite_path: Path | None = None
    try:
        composite_path, slot_manifest, byte_size = build_style_comparison_sheet(
            ref_path,
            valid_pngs,
            mode=mode,
            target_ids=target_ids,
        )

        slot_lines = "\n".join(
            f"- {s['slot']}: target_id=\"{s['target_id']}\" ({s['label']})"
            for s in slot_manifest[1:]
        )
        valid_target_ids = [s["target_id"] for s in slot_manifest[1:]]
        polarity_note = ""
        if polarity_check.get("required_polarity") == "dark":
            polarity_note = (
                f"\nDETECTED REFERENCE POLARITY: DARK (ref L_med={polarity_check.get('ref_median_luminance')}, "
                f"dark_frac={polarity_check.get('ref_dark_frac')}, rendered avg_bg_lum={polarity_check.get('avg_bg_lum')}). "
                "If Slots 2-4 invert this dark video into a bright light/cream/white canvas, flag a critical POLARITY INVERSION defect "
                "and set same_team_feel=false.\n"
            )

        prompt = (
            "Compare Slot 1 (ORIGINAL VIDEO STYLE) against the generated outputs in Slots 2-4.\n"
            f"Output mode: {mode}\n"
            f"Generated slots:\n{slot_lines}\n"
            f"{polarity_note}\n"
            "Judge style transplant & visual craft harshly: does this look made by the same creative team? "
            "Flag any polarity inversion, generic white SaaS cards, corporate blue circles, color drift, overlapping text, "
            "clipped text, low contrast, broken diagrams, or pasted-looking boxes.\n\n"
            "Score each criterion from 0.0 (terrible) to 10.0 (indistinguishable from original video art):\n"
            "- palette_fidelity: exact match of background fields, ink colors, and accent palette to Slot 1.\n"
            "- shape_and_shadow: organic/curved/editorial shapes, cast shadows, borders, and diagram craft matching Slot 1.\n"
            "- anti_saas_purity: 10 = zero generic SaaS cards/blue pills/hairline gray boxes unless Slot 1 actually uses them.\n"
            "- legibility: crisp typography, zero overlapping or clipped text, clear contrast and hierarchy.\n"
            "- same_team_feel: boolean true ONLY if a viewer would genuinely believe the same creative studio made Slot 1 and Slots 2-4.\n"
            "- saas_tells: list any generic template/SaaS tells spotted (empty list if none).\n"
            f"- defects: list ONLY concrete critical defects requiring surgical repair (empty list if clean). "
            f"For each defect, set target_id to one of {valid_target_ids}, describe the exact visual issue, and give a concise actionable HTML/CSS/SVG fix."
        )

        from studio.claude_sdk_engine import query_claude_sdk_json

        resp = query_claude_sdk_json(
            prompt=prompt,
            schema=STYLE_FIDELITY_SCHEMA,
            system_prompt=_SYSTEM_PROMPT,
            image_files=[composite_path],
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=45.0,
        )
        res = resp.get("result") if isinstance(resp, dict) else None
        if not isinstance(res, dict) or not res:
            return _fail_open_result(
                "vision style check returned empty structured output",
                polarity_check=polarity_check,
            )

        palette_fidelity = _clamp_score(res.get("palette_fidelity"), 0.0)
        shape_and_shadow = _clamp_score(res.get("shape_and_shadow"), 0.0)
        anti_saas_purity = _clamp_score(res.get("anti_saas_purity"), 0.0)
        legibility = _clamp_score(res.get("legibility"), 0.0)
        same_team_feel = bool(res.get("same_team_feel", False))

        saas_tells = [
            str(x).strip()
            for x in (res.get("saas_tells") or [])
            if str(x).strip()
        ]

        raw_defects = res.get("defects") or []
        defects: list[dict[str, str]] = []
        if isinstance(raw_defects, list):
            for d in raw_defects:
                if not isinstance(d, dict):
                    continue
                tid = str(d.get("target_id") or "").strip() or (valid_target_ids[0] if valid_target_ids else "unknown")
                issue = str(d.get("issue") or "").strip()
                fix = str(d.get("fix") or "").strip()
                if issue:
                    defects.append({"target_id": tid, "issue": issue, "fix": fix})

        # Enforce deterministic polarity-inversion violation even if Vision scored leniently
        polarity_violation = bool(polarity_check.get("polarity_violation", False))
        if polarity_violation:
            palette_fidelity = min(palette_fidelity, 3.0)
            same_team_feel = False
            if "polarity_inversion" not in [t.lower() for t in saas_tells]:
                saas_tells.append("polarity_inversion")
            pol_defects: list[dict[str, str]] = []
            for pd in (polarity_check.get("defects") or []):
                tid = str(pd.get("target_id") or "").strip()
                if valid_target_ids and tid not in valid_target_ids:
                    tid = valid_target_ids[0]
                pol_defects.append(
                    {
                        "target_id": tid or "unknown",
                        "issue": str(pd.get("issue") or polarity_check.get("violation_reason") or "POLARITY INVERSION"),
                        "fix": str(pd.get("fix") or ""),
                    }
                )
            if not pol_defects:
                pol_defects.append(
                    {
                        "target_id": valid_target_ids[0] if valid_target_ids else "unknown",
                        "issue": str(polarity_check.get("violation_reason") or "POLARITY INVERSION"),
                        "fix": "Use a deep dark canvas (L <= 0.14) matching the source video's dark polarity.",
                    }
                )
            defects = pol_defects + defects

        critical_defects = [d for d in defects if _is_critical_defect(d)]
        style_match_score = round(
            0.35 * anti_saas_purity
            + 0.30 * shape_and_shadow
            + 0.20 * palette_fidelity
            + 0.15 * legibility,
            2,
        )

        needs_repair = bool(
            polarity_violation
            or anti_saas_purity < 7.5
            or shape_and_shadow < 7.0
            or legibility < 7.5
            or (not same_team_feel)
            or bool(critical_defects)
        )

        failing_ids: list[str] = []
        seen_ids: set[str] = set()
        for d in critical_defects:
            tid = d["target_id"]
            if tid and tid not in seen_ids:
                failing_ids.append(tid)
                seen_ids.add(tid)

        return {
            "ok": True,
            "mode": mode,
            "style_match_score": style_match_score,
            "needs_repair": needs_repair,
            "palette_fidelity": palette_fidelity,
            "shape_and_shadow": shape_and_shadow,
            "anti_saas_purity": anti_saas_purity,
            "legibility": legibility,
            "same_team_feel": same_team_feel,
            "polarity_violation": polarity_violation,
            "polarity_check": polarity_check,
            "saas_tells": saas_tells,
            "defects": defects,
            "failing_ids": failing_ids,
            "composite_bytes": byte_size,
            "slots": slot_manifest,
            "model": resp.get("model") if isinstance(resp, dict) else "claude-sonnet-5-5",
            "seconds": resp.get("seconds") if isinstance(resp, dict) else None,
            "error": None,
        }
    except Exception as exc:
        return _fail_open_result(f"{type(exc).__name__}: {exc}", polarity_check=polarity_check)
    finally:
        if composite_path is not None:
            try:
                composite_path.unlink(missing_ok=True)
            except Exception:
                pass


__all__ = [
    "MAX_COMPOSITE_BYTES",
    "STYLE_FIDELITY_SCHEMA",
    "build_style_comparison_sheet",
    "check_polarity_mismatch",
    "run_fast_vision_style_check",
]
