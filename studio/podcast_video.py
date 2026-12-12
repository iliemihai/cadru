"""Module 3B: Unified 1920x1080 Podcast Visuals, Per-Turn Plates & FFmpeg Concat MP4 (Master Plan v7.0).

Zero-Frankenstein, Zero-Drift Podcast Video Engine:
- Loads ``approved_style_kit.json`` (with WCAG contrast & dark/light polarity guards + local
  bundled fonts via ``browser_pool.build_active_fonts_css``).
- Builds cohesive ``1920×1080`` HTML+CSS+SVG slides for every slot in ``blueprint["slides"]``:
  - Cover (``V00``)
  - ``concept_slide`` (and ``V_recap``)
  - ``data_chart`` (native inline-SVG ``bar`` | ``comparison_grid`` | ``process_ladder``)
  - ``keyframe_spotlight`` (on-demand sharp video frame via ``long_video_segmenter.extract_sharp_frame_on_demand``
    in a crisp 65/35 editorial spotlight layout)
- Renders all base slides + 1 baked ``1920×1080`` PNG plate per dialogue turn in ONE warm
  Playwright Chromium session (~3–5s for 35–45 turns), baking:
  1. Base Pillar slide (with safe bottom clearance so HUD never overlaps slide content)
  2. Frosted-glass bottom speaker HUD (112px): Active Speaker Badge (Maya warm / Liam cool +
     equalizer bars), clean 2-line caption, and Pillar Progress Dots
  3. Callback Picture-in-Picture (PiP) Card (top-right 400×248px framed thumbnail +
     ``↩ CALLBACK · <recalled pillar title>`` badge) whenever ``callback_ref_slot_id`` is set
- Assembles ``final.mp4`` via FFmpeg ``concat`` demuxer + ``h264_videotoolbox`` (auto-fallback
  to ``libx264``) + ``mov_text`` WebVTT subtitles (ZERO ``drawtext``/``libass`` dependency!),
  probes with ``ffprobe`` to verify ``1920×1080`` and ``|v_dur - a_dur| < 0.35s``, and writes
  ``podcast_manifest.json``.
"""
from __future__ import annotations

import base64
import concurrent.futures
import contextvars
import hashlib
import html
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

CANVAS_W = 1920
CANVAS_H = 1080
HUD_HEIGHT_PX = 112
SAFE_BOTTOM_PX = 136  # Base slide content stops above this so HUD never overlaps

_BANNED_KICKER_SLOP = frozenset({"hero", "key stat", "key stats", "takeaway", "takeaways", "slide"})


# ---------------------------------------------------------------------------
# Low-level Utilities (Color Contrast, Escaping, Binaries, Atomic I/O)
# ---------------------------------------------------------------------------


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _find_binary(name: str, fallbacks: tuple[str, ...] = ()) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for cand in fallbacks:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _ffmpeg_bin() -> str:
    return _find_binary("ffmpeg", ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg")) or "ffmpeg"


def _ffprobe_bin() -> str:
    return _find_binary("ffprobe", ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe")) or "ffprobe"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _parse_hex_rgb(hex_str: str | None) -> tuple[int, int, int] | None:
    if not hex_str:
        return None
    s = str(hex_str).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return None
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _mix_hex(hex_a: str, hex_b: str, weight_b: float) -> str:
    ra = _parse_hex_rgb(hex_a) or (16, 19, 26)
    rb = _parse_hex_rgb(hex_b) or (255, 255, 255)
    w = max(0.0, min(1.0, float(weight_b)))
    return _rgb_to_hex(
        (
            round(ra[0] * (1.0 - w) + rb[0] * w),
            round(ra[1] * (1.0 - w) + rb[1] * w),
            round(ra[2] * (1.0 - w) + rb[2] * w),
        )
    )


def _hex_rgba(hex_str: str, alpha: float) -> str:
    r, g, b = _parse_hex_rgb(hex_str) or (16, 19, 26)
    return f"rgba({r}, {g}, {b}, {max(0.0, min(1.0, alpha)):.3f})"


def _relative_luminance(hex_str: str) -> float:
    rgb = _parse_hex_rgb(hex_str)
    if rgb is None:
        return 0.1
    lin = []
    for c in rgb:
        s = c / 255.0
        lin.append(s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(hex_a: str, hex_b: str) -> float:
    la = _relative_luminance(hex_a)
    lb = _relative_luminance(hex_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _ensure_readable_ink(ink_hex: str, bg_hex: str, min_ratio: float = 5.5) -> str:
    if _contrast_ratio(ink_hex, bg_hex) >= min_ratio:
        return ink_hex
    is_dark = _relative_luminance(bg_hex) < 0.42
    return "#f5f3ee" if is_dark else "#151821"


def _file_to_data_uri(path: Path, mime: str | None = None) -> str:
    if mime is None:
        ext = path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(ext, "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


# ---------------------------------------------------------------------------
# Style Kit & Bundled Font Resolution
# ---------------------------------------------------------------------------


def _extract_css_vars(css_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not css_text:
        return out
    for m in re.finditer(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;{}]+)", css_text):
        out[m.group(1).strip()] = m.group(2).strip()
    return out


def _first_valid_hex(*candidates: Any, default: str) -> str:
    for cand in candidates:
        if isinstance(cand, str):
            m = re.search(r"#[0-9a-fA-F]{3,6}\b", cand)
            if m and _parse_hex_rgb(m.group(0)) is not None:
                return _rgb_to_hex(_parse_hex_rgb(m.group(0)) or (0, 0, 0))
    return default


def _build_fonts_css(active_families: list[str]) -> str:
    for mod_name in ("studio.browser_pool", "studio.dom_physics_kernel", "studio.style_preview_engine"):
        try:
            mod = __import__(mod_name, fromlist=["build_active_fonts_css"])
            fn = getattr(mod, "build_active_fonts_css", None)
            if callable(fn):
                css = fn(active_families)
                if css and "@font-face" in css:
                    return css
        except Exception:
            continue
    return ""


def resolve_style_tokens(session_dir: Path | str | None) -> dict[str, Any]:
    """Load ``approved_style_kit.json`` and normalize into safe, high-contrast design tokens."""
    kit: dict[str, Any] | None = None
    if session_dir is not None:
        sdir = Path(session_dir)
        try:
            from studio.style_preview_engine import load_approved_style_kit

            kit = load_approved_style_kit(sdir)
        except Exception:
            kit = None
        if kit is None:
            cand = sdir / "approved_style_kit.json"
            if cand.is_file():
                try:
                    kit = json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    kit = None

    kit = kit or {}
    css_vars = _extract_css_vars(str(kit.get("style_tokens_css") or ""))
    palette = [c for c in (kit.get("palette_hexes") or []) if _parse_hex_rgb(c)]
    craft = ((kit.get("tier_info") or {}).get("craft_direction") or {})
    craft_colors = craft.get("colors") or {}

    bg = _first_valid_hex(
        css_vars.get("--bg-canvas"),
        css_vars.get("--vb-bg"),
        palette[0] if len(palette) > 0 else None,
        craft_colors.get("bg_canvas"),
        default="#111520",
    )
    bg_lum = _relative_luminance(bg)
    is_dark = bg_lum < 0.42

    surface = _first_valid_hex(
        css_vars.get("--surface"),
        palette[1] if len(palette) > 1 else None,
        craft_colors.get("surface"),
        default=_mix_hex(bg, "#ffffff", 0.08) if is_dark else _mix_hex(bg, "#000000", 0.04),
    )
    surface_alt = _first_valid_hex(
        css_vars.get("--surface-alt"),
        palette[2] if len(palette) > 2 else None,
        craft_colors.get("surface_alt"),
        default=_mix_hex(bg, "#ffffff", 0.14) if is_dark else _mix_hex(bg, "#000000", 0.08),
    )

    # Keep card surfaces visibly distinct from canvas while preserving polarity
    if _contrast_ratio(surface, bg) < 1.12:
        surface = _mix_hex(bg, "#ffffff", 0.09) if is_dark else _mix_hex(bg, "#000000", 0.05)
    if _contrast_ratio(surface_alt, bg) < 1.18:
        surface_alt = _mix_hex(bg, "#ffffff", 0.16) if is_dark else _mix_hex(bg, "#000000", 0.09)

    ink_raw = _first_valid_hex(
        css_vars.get("--ink"),
        css_vars.get("--vb-ink"),
        craft_colors.get("ink_body"),
        default="#f4f1ea" if is_dark else "#161a24",
    )
    ink = _ensure_readable_ink(ink_raw, bg, min_ratio=6.0)
    ink_on_surface = _ensure_readable_ink(ink, surface, min_ratio=5.5)

    ink_muted_raw = _first_valid_hex(
        css_vars.get("--ink-muted"),
        craft_colors.get("ink_muted"),
        default=_mix_hex(ink, bg, 0.28),
    )
    ink_muted = _ensure_readable_ink(ink_muted_raw, bg, min_ratio=4.2)

    accent = _first_valid_hex(
        css_vars.get("--vb-accent"),
        css_vars.get("--accent"),
        css_vars.get("--sun"),
        palette[-1] if palette else None,
        craft_colors.get("accent_fill"),
        default="#f0a84b" if is_dark else "#c84b18",
    )
    if _contrast_ratio(accent, bg) < 2.6:
        accent = "#f2b24c" if is_dark else "#b84316"

    # Secondary accent for contrast charts & Liam's cool badge
    accent_2 = _first_valid_hex(
        css_vars.get("--teal"),
        css_vars.get("--navy"),
        palette[4] if len(palette) > 4 else None,
        default="#5ec2dc" if is_dark else "#1d6b87",
    )
    if _contrast_ratio(accent_2, bg) < 2.5 or accent_2.lower() == accent.lower():
        accent_2 = "#64c7e0" if is_dark else "#1f6a8a"

    accent_ink = "#14161c" if _relative_luminance(accent) > 0.38 else "#faf8f4"

    # Resolve font families cleanly
    raw_fams = list(kit.get("active_families") or kit.get("font_families") or [])
    if not raw_fams:
        raw_fams = ["Source Serif 4", "Plus Jakarta Sans", "JetBrains Mono"]
    for utility in ("STIX Two Math", "Noto Sans Symbols 2"):
        if utility not in raw_fams:
            raw_fams.append(utility)

    font_display = css_vars.get("--font-display") or f"'{raw_fams[0]}', Georgia, serif"
    body_fam = raw_fams[1] if len(raw_fams) > 1 else "Plus Jakarta Sans"
    font_body = css_vars.get("--font-body") or f"'{body_fam}', 'Inter', sans-serif"
    mono_fam = next((f for f in raw_fams if "mono" in f.lower()), "JetBrains Mono")
    font_mono = css_vars.get("--font-mono") or f"'{mono_fam}', monospace"

    # Categorical chart palette harmonious with style kit
    chart_palette = [accent, accent_2]
    for p in palette:
        if p.lower() not in {c.lower() for c in chart_palette} and _contrast_ratio(p, bg) >= 2.2:
            chart_palette.append(p)
    for fallback_c in ("#e88b5a", "#8ecae6", "#a8dadc", "#c792ea", "#98c379"):
        if len(chart_palette) >= 6:
            break
        if fallback_c not in chart_palette:
            chart_palette.append(fallback_c)

    # Frosted HUD colors matching polarity
    if is_dark:
        hud_bg = _hex_rgba(_mix_hex(bg, "#07090e", 0.55), 0.88)
        hud_border = _hex_rgba("#ffffff", 0.14)
        hud_ink = "#f7f5f0"
        hud_muted = "#b8c0ce"
        maya_accent = "#f5a642"
        liam_accent = "#5ac8fa"
        card_border = _hex_rgba(ink, 0.16)
        shadow_css = "0 18px 44px rgba(0, 0, 0, 0.42)"
    else:
        hud_bg = _hex_rgba(_mix_hex(bg, "#ffffff", 0.72), 0.90)
        hud_border = _hex_rgba("#121620", 0.14)
        hud_ink = "#141822"
        hud_muted = "#4e5666"
        maya_accent = "#d4621a"
        liam_accent = "#1b6fa8"
        card_border = _hex_rgba(ink, 0.14)
        shadow_css = "0 14px 36px rgba(15, 23, 42, 0.14)"

    return {
        "style_name": str(kit.get("style_name") or "Editorial Studio"),
        "archetype_id": str(kit.get("recommended_archetype_id") or "editorial-studio"),
        "is_dark": is_dark,
        "bg": bg,
        "bg_deep": _mix_hex(bg, "#000000", 0.24) if is_dark else _mix_hex(bg, "#000000", 0.06),
        "surface": surface,
        "surface_alt": surface_alt,
        "ink": ink,
        "ink_on_surface": ink_on_surface,
        "ink_muted": ink_muted,
        "accent": accent,
        "accent_2": accent_2,
        "accent_ink": accent_ink,
        "chart_palette": chart_palette,
        "card_border": card_border,
        "shadow_css": shadow_css,
        "hud_bg": hud_bg,
        "hud_border": hud_border,
        "hud_ink": hud_ink,
        "hud_muted": hud_muted,
        "maya_accent": maya_accent,
        "liam_accent": liam_accent,
        "font_display": font_display,
        "font_body": font_body,
        "font_mono": font_mono,
        "active_families": raw_fams,
        "fonts_css": _build_fonts_css(raw_fams),
    }


# ---------------------------------------------------------------------------
# On-Demand Keyframe Spotlight Extraction (Defensive Import + Local Fallback)
# ---------------------------------------------------------------------------


def _extract_spotlight_frame(
    video_path: Path | str | None,
    frame_ts: float,
    out_path: Path,
    *,
    session_dir: Path | str | None = None,
) -> Path | None:
    """Extract sharpest frame around ``frame_ts`` via Module 1 or built-in ffmpeg/session fallback."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Preferred: studio.long_video_segmenter.extract_sharp_frame_on_demand
    try:
        from studio.long_video_segmenter import extract_sharp_frame_on_demand

        res = extract_sharp_frame_on_demand(
            video_path,
            float(frame_ts),
            out_path,
            session_dir=session_dir,
        )
        if res is not None and Path(res).is_file():
            return Path(res)
    except Exception as exc:
        logger.debug("long_video_segmenter.extract_sharp_frame_on_demand unavailable/failed: %s", exc)

    # 2. Direct ffmpeg single-frame fallback if video_path is readable
    if video_path is not None and Path(video_path).is_file():
        ffmpeg = _ffmpeg_bin()
        ts = max(0.0, float(frame_ts))
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            return out_path

    # 3. Closest cached shot frame in session_dir/session.json or session_dir/frames/
    if session_dir is not None:
        sdir = Path(session_dir)
        sess_file = sdir / "session.json"
        best_path: Path | None = None
        best_dist = float("inf")
        if sess_file.is_file():
            try:
                sess = json.loads(sess_file.read_text(encoding="utf-8"))
                for shot in sess.get("shots") or []:
                    st = shot.get("t_s", shot.get("t"))
                    if st is None:
                        continue
                    dist = abs(float(st) - float(frame_ts))
                    if dist >= best_dist:
                        continue
                    raw_p = shot.get("path") or shot.get("frame_path") or shot.get("fname")
                    if not raw_p:
                        continue
                    cand = Path(raw_p)
                    if not cand.is_file():
                        cand = sdir / "frames" / Path(raw_p).name
                    if cand.is_file():
                        best_dist = dist
                        best_path = cand
            except Exception:
                best_path = None
        if best_path is None:
            frames_dir = sdir / "frames"
            if frames_dir.is_dir():
                jpgs = sorted(frames_dir.glob("*.jpg"))
                if jpgs:
                    best_path = jpgs[len(jpgs) // 2]
        if best_path is not None and best_path.is_file():
            shutil.copy2(best_path, out_path)
            return out_path

    return None


_FRAME_PICKER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["choice", "reason"],
    "properties": {
        "choice": {
            "type": "string",
            "enum": ["A", "B", "C", "D"],
            "description": "Letter of the sharpest, cleanest, most visually relevant candidate frame.",
        },
        "reason": {
            "type": "string",
            "description": "Brief 1-sentence justification for the chosen frame.",
        },
    },
}


def _dhash64_file(path: Path) -> int:
    try:
        from PIL import Image

        with Image.open(path) as im:
            g = im.convert("L").resize((9, 8))
            px = list(g.getdata())
        bits = 0
        for row in range(8):
            off = row * 9
            for col in range(8):
                if px[off + col] > px[off + col + 1]:
                    bits |= 1 << (row * 8 + col)
        return bits
    except Exception:
        return 0


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _format_mmss_badge(t_s: float) -> str:
    sec = max(0, int(round(float(t_s))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _build_candidate_contact_sheet(
    candidates: list[tuple[str, float, Path]],
    sheet_path: Path,
) -> Path | None:
    """Build a crisp 1280x720 2x2 labeled contact sheet ([A]..[D]) for Vision frame selection."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        tile_w, tile_h = 640, 360
        canvas = Image.new("RGB", (tile_w * 2, tile_h * 2), (14, 16, 22))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=20)
        except Exception:
            font = ImageFont.load_default()

        for idx, (label, ts, img_p) in enumerate(candidates[:4]):
            cx = (idx % 2) * tile_w
            cy = (idx // 2) * tile_h
            try:
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB").resize((tile_w, tile_h - 30))
                canvas.paste(rgb, (cx, cy + 30))
            except Exception:
                pass
            draw.rectangle([cx, cy, cx + tile_w, cy + 30], fill=(18, 22, 32))
            draw.text((cx + 12, cy + 4), f"[{label}]  {_format_mmss_badge(ts)}", fill=(255, 220, 120), font=font)

        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(sheet_path, format="JPEG", quality=86)
        return sheet_path
    except Exception:
        return None


def _gather_candidate_frames(
    video_path: Path | str | None,
    target_t_s: float,
    tmp_dir: Path,
    *,
    session_dir: Path | str | None = None,
    window_s: float = 150.0,
) -> list[tuple[str, float, Path]]:
    """Collect up to 4 visually distinct candidate frames near ``target_t_s``."""
    pool: list[tuple[float, float, Path]] = []  # (dist, t_s, path)
    if session_dir is not None:
        sdir = Path(session_dir)
        sess_file = sdir / "session.json"
        if sess_file.is_file():
            try:
                sess = json.loads(sess_file.read_text(encoding="utf-8"))
                for shot in sess.get("shots") or []:
                    st = shot.get("t_s", shot.get("t"))
                    if st is None:
                        continue
                    t_val = float(st)
                    dist = abs(t_val - float(target_t_s))
                    if dist > window_s:
                        continue
                    raw_p = shot.get("path") or shot.get("frame_path") or shot.get("fname")
                    if not raw_p:
                        continue
                    cand = Path(raw_p)
                    if not cand.is_file():
                        cand = sdir / "frames" / Path(raw_p).name
                    if cand.is_file():
                        pool.append((dist, t_val, cand))
            except Exception:
                pass

    pool.sort(key=lambda x: x[0])

    chosen: list[tuple[float, Path, int]] = []  # (t_s, path, dhash)
    # First add 1-2 direct on-demand sharp frames right at target_t_s (and +8s) if video is available
    for off in (0.0, 8.0, -8.0):
        if len(chosen) >= 2:
            break
        ts_try = max(0.0, float(target_t_s) + off)
        ext_p = tmp_dir / f"ondemand_{int(round(ts_try))}.jpg"
        got = _extract_spotlight_frame(video_path, ts_try, ext_p, session_dir=None)
        if got is not None and got.is_file():
            dh = _dhash64_file(got)
            if all(_hamming64(dh, prev_dh) >= 7 for _, _, prev_dh in chosen):
                chosen.append((ts_try, got, dh))

    # Fill remaining slots up to 4 with visually diverse scene-cut frames from session
    for _dist, t_val, cand in pool:
        if len(chosen) >= 4:
            break
        dh = _dhash64_file(cand)
        if all(_hamming64(dh, prev_dh) >= 8 for _, _, prev_dh in chosen):
            chosen.append((t_val, cand, dh))

    # If still < 2, relax deduplication
    if len(chosen) < 2:
        for _dist, t_val, cand in pool:
            if len(chosen) >= 4:
                break
            if all(cand != prev_p for _, prev_p, _ in chosen):
                chosen.append((t_val, cand, _dhash64_file(cand)))

    labels = ["A", "B", "C", "D"]
    return [(labels[i], t_val, p) for i, (t_val, p, _) in enumerate(chosen[:4])]


def _select_best_verified_frame(
    video_path: Path | str | None,
    target_t_s: float,
    out_path: Path,
    *,
    session_dir: Path | str | None = None,
    topic_hint: str = "",
    use_vision: bool = True,
) -> tuple[Path | None, float]:
    """Select and Vision-verify the single sharpest, cleanest frame near ``target_t_s``.

    Prefers direct full-screen UI/slides and clean close-up portraits; strictly rejects
    dark wide auditorium shots full of audience heads or steeply skewed stage projections.
    Fails open gracefully to ``_extract_spotlight_frame`` if Vision is unavailable.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cadru_vpick_") as td:
        tmp_dir = Path(td)
        cands = _gather_candidate_frames(
            video_path,
            float(target_t_s),
            tmp_dir,
            session_dir=session_dir,
        )
        if not cands:
            ext = _extract_spotlight_frame(video_path, float(target_t_s), out_path, session_dir=session_dir)
            return ext, float(target_t_s)

        winner_label, winner_ts, winner_path = cands[0]
        if use_vision and len(cands) >= 2:
            sheet_p = _build_candidate_contact_sheet(cands, tmp_dir / "candidates.jpg")
            if sheet_p is not None and sheet_p.is_file():
                try:
                    from studio.claude_sdk_engine import query_claude_sdk_json

                    valid_letters = [c[0] for c in cands]
                    prompt = (
                        f"Topic being discussed right now: {topic_hint[:280]}\n"
                        f"Available candidate frames in this 2x2 sheet: {', '.join(valid_letters)}.\n\n"
                        "Pick the SINGLE best broadcast-grade frame to display on a 1920x1080 presentation slide:\n"
                        "1. STRONGLY PREFER direct full-screen product/UI demos, crisp keynote slides, charts, or clean close-up/medium portraits of the named speaker.\n"
                        "2. STRICTLY REJECT dark wide auditorium shots dominated by black audience head silhouettes, 30-degree skewed projection screens photographed from the back of the hall, mid-transition blurry frames, or cut-off background text behind a speaker.\n"
                        "3. Ensure the visual directly supports the topic above.\n"
                        f"Return JSON with `choice` in {valid_letters}."
                    )
                    resp = query_claude_sdk_json(
                        prompt=prompt,
                        schema=_FRAME_PICKER_SCHEMA,
                        system_prompt="You are a ruthless broadcast visual director selecting the crispiest frame for a 1080p video podcast slide.",
                        model="claude-sonnet-5-5",
                        effort="low",
                        timeout_s=45.0,
                        image_files=[sheet_p],
                    )
                    payload = resp.get("result") if isinstance(resp, dict) and isinstance(resp.get("result"), dict) else resp
                    picked = str((payload or {}).get("choice") or "").strip().upper()
                    for lbl, ts_c, p_c in cands:
                        if lbl == picked:
                            winner_label, winner_ts, winner_path = lbl, ts_c, p_c
                            break
                except Exception as exc:
                    logger.debug("Vision frame picker failed open for %s: %s", out_path.name, exc)

        shutil.copy2(winner_path, out_path)
        return out_path, float(winner_ts)


# ---------------------------------------------------------------------------
# Unified 1920x1080 HTML+CSS+SVG Slide Builder (Zero Frankenstein!)
# ---------------------------------------------------------------------------


def _clean_kicker(raw_kicker: str | None, fallback: str) -> str:
    k = re.sub(r"\s+", " ", str(raw_kicker or "")).strip()
    # Strip raw timestamp artifacts like [12:34] or (04:15)
    k = re.sub(r"[\[(]?\b\d{1,2}:\d{2}(?::\d{2})?\b[\])]?", "", k).strip(" ·-|—:")
    if not k or k.lower() in _BANNED_KICKER_SLOP:
        return fallback
    return k[:46]


def _clean_editorial_text(text: str | None) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    # Never leak raw [MM:SS] tags onto visual slides
    s = re.sub(r"\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _backdrop_svg(st: dict[str, Any], variant_seed: int = 0) -> str:
    """Subtle atmospheric geometric SVG backdrop driven strictly by style kit tokens."""
    bg = st["bg"]
    bg_deep = st["bg_deep"]
    surf = st["surface"]
    surf_alt = st["surface_alt"]
    acc = st["accent"]
    acc2 = st["accent_2"]
    ink = st["ink"]
    grid_op = "0.055" if st["is_dark"] else "0.045"
    orb_op = "0.14" if st["is_dark"] else "0.12"
    shift = (variant_seed % 5) * 34

    return f"""
    <svg class="slide-backdrop" width="1920" height="1080" viewBox="0 0 1920 1080" aria-hidden="true">
      <defs>
        <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="{bg}"/>
          <stop offset="100%" stop-color="{bg_deep}"/>
        </linearGradient>
        <radialGradient id="glowA" cx="82%" cy="18%" r="55%">
          <stop offset="0%" stop-color="{acc}" stop-opacity="{orb_op}"/>
          <stop offset="100%" stop-color="{acc}" stop-opacity="0"/>
        </radialGradient>
        <radialGradient id="glowB" cx="14%" cy="84%" r="50%">
          <stop offset="0%" stop-color="{acc2}" stop-opacity="{orb_op}"/>
          <stop offset="100%" stop-color="{acc2}" stop-opacity="0"/>
        </radialGradient>
        <pattern id="dotGrid" width="44" height="44" patternUnits="userSpaceOnUse">
          <circle cx="2" cy="2" r="1.4" fill="{ink}" opacity="{grid_op}"/>
        </pattern>
      </defs>
      <rect width="1920" height="1080" fill="url(#bgGrad)"/>
      <rect width="1920" height="1080" fill="url(#glowA)"/>
      <rect width="1920" height="1080" fill="url(#glowB)"/>
      <rect width="1920" height="1080" fill="url(#dotGrid)"/>
      <path d="M 0 {920 - shift // 2} Q 640 {855 + shift // 3} 1280 {915 - shift // 3} T 1920 {875 + shift // 4} L 1920 1080 L 0 1080 Z"
            fill="{surf}" opacity="0.45"/>
      <path d="M {1520 - shift} 0 L 1920 0 L 1920 {340 + shift} Q {1700 - shift} {240 + shift // 2} {1520 - shift} 0 Z"
            fill="{surf_alt}" opacity="0.32"/>
      <rect x="0" y="0" width="1920" height="6" fill="{acc}" opacity="0.92"/>
    </svg>
    """


def _concept_motif_svg(st: dict[str, Any], variant_seed: int, bullets: list[str], is_recap: bool = False) -> str:
    """Editorial inline-SVG geometric visual composition for the right column of concept/recap slides."""
    acc = st["accent"]
    acc2 = st["accent_2"]
    surf = st["surface"]
    surf_alt = st["surface_alt"]
    ink = st["ink"]
    ink_m = st["ink_muted"]
    n_pts = max(2, min(4, len(bullets) or 3))

    if is_recap:
        # Synthesis convergence triad
        return f"""
        <svg viewBox="0 0 460 540" width="460" height="540" class="motif-svg" aria-hidden="true">
          <defs>
            <linearGradient id="recapRing" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="{acc}"/>
              <stop offset="100%" stop-color="{acc2}"/>
            </linearGradient>
          </defs>
          <rect x="16" y="16" width="428" height="508" rx="26" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          <circle cx="230" cy="245" r="142" fill="none" stroke="{ink}" stroke-opacity="0.10" stroke-width="2" stroke-dasharray="6 8"/>
          <circle cx="230" cy="245" r="100" fill="none" stroke="url(#recapRing)" stroke-width="3.5" opacity="0.88"/>
          <circle cx="230" cy="245" r="46" fill="{acc}" fill-opacity="0.16" stroke="{acc}" stroke-width="2.5"/>
          <line x1="230" y1="103" x2="230" y2="199" stroke="{acc}" stroke-width="2.5"/>
          <line x1="108" y1="316" x2="190" y2="268" stroke="{acc2}" stroke-width="2.5"/>
          <line x1="352" y1="316" x2="270" y2="268" stroke="{acc}" stroke-width="2.5"/>
          <circle cx="230" cy="103" r="14" fill="{acc}"/>
          <circle cx="108" cy="316" r="14" fill="{acc2}"/>
          <circle cx="352" cy="316" r="14" fill="{acc}"/>
          <circle cx="230" cy="245" r="10" fill="{ink}"/>
          <text x="230" y="454" text-anchor="middle" fill="{ink}" font-size="18" font-weight="700" letter-spacing="2.4" font-family="{_esc(st['font_mono'])}">SYNTHESIS</text>
          <text x="230" y="482" text-anchor="middle" fill="{ink_m}" font-size="15" font-family="{_esc(st['font_body'])}">{n_pts} core threads connected</text>
        </svg>
        """

    mode = variant_seed % 3
    if mode == 0:
        # Concentric orbital focus diagram
        rings = [150, 108, 66]
        ring_svg = "\n".join(
            f'<circle cx="230" cy="245" r="{r}" fill="none" stroke="{acc if i == 1 else ink}" '
            f'stroke-opacity="{0.75 if i == 1 else 0.14}" stroke-width="{3 if i == 1 else 1.5}" '
            f'stroke-dasharray="{"none" if i != 0 else "7 7"}"/>'
            for i, r in enumerate(rings)
        )
        nodes = []
        for i in range(n_pts):
            ang = -math.pi / 2 + (2 * math.pi * i / n_pts)
            nx = 230 + 108 * math.cos(ang)
            ny = 245 + 108 * math.sin(ang)
            col = acc if i % 2 == 0 else acc2
            nodes.append(
                f'<line x1="230" y1="245" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{col}" stroke-opacity="0.45" stroke-width="2"/>'
                f'<circle cx="{nx:.1f}" cy="{ny:.1f}" r="18" fill="{surf_alt}" stroke="{col}" stroke-width="3"/>'
                f'<text x="{nx:.1f}" y="{ny + 6:.1f}" text-anchor="middle" fill="{ink}" font-size="14" font-weight="700" font-family="{_esc(st["font_mono"])}">0{i + 1}</text>'
            )
        return f"""
        <svg viewBox="0 0 460 540" width="460" height="540" class="motif-svg" aria-hidden="true">
          <rect x="16" y="16" width="428" height="508" rx="26" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          {ring_svg}
          {''.join(nodes)}
          <circle cx="230" cy="245" r="24" fill="{acc}" fill-opacity="0.22" stroke="{acc}" stroke-width="2.5"/>
          <circle cx="230" cy="245" r="7" fill="{acc}"/>
          <text x="230" y="468" text-anchor="middle" fill="{ink_m}" font-size="14" letter-spacing="2.5" font-family="{_esc(st['font_mono'])}">CONCEPT ARCHITECTURE</text>
        </svg>
        """
    elif mode == 1:
        # Layered editorial signal strata
        bars = []
        for i in range(n_pts):
            y = 108 + i * 86
            w = 290 - i * 28
            col = acc if i == 0 else (acc2 if i == 1 else _mix_hex(acc, acc2, 0.5))
            bars.append(
                f'<rect x="64" y="{y}" width="332" height="62" rx="14" fill="{surf_alt}" stroke="{st["card_border"]}" stroke-width="1.2"/>'
                f'<rect x="64" y="{y}" width="{w}" height="62" rx="14" fill="{col}" fill-opacity="0.22"/>'
                f'<rect x="64" y="{y}" width="8" height="62" rx="4" fill="{col}"/>'
                f'<text x="92" y="{y + 37}" fill="{ink}" font-size="16" font-weight="700" font-family="{_esc(st["font_mono"])}">LAYER 0{i + 1}</text>'
                f'<circle cx="362" cy="{y + 31}" r="7" fill="{col}"/>'
            )
        return f"""
        <svg viewBox="0 0 460 540" width="460" height="540" class="motif-svg" aria-hidden="true">
          <rect x="16" y="16" width="428" height="508" rx="26" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          {''.join(bars)}
          <text x="230" y="476" text-anchor="middle" fill="{ink_m}" font-size="14" letter-spacing="2.5" font-family="{_esc(st['font_mono'])}">STRUCTURED BREAKDOWN</text>
        </svg>
        """
    else:
        # Harmonic wave + milestone nodes
        return f"""
        <svg viewBox="0 0 460 540" width="460" height="540" class="motif-svg" aria-hidden="true">
          <rect x="16" y="16" width="428" height="508" rx="26" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          <path d="M 62 320 C 130 140, 210 380, 280 210 C 330 110, 365 180, 398 150"
                fill="none" stroke="{acc}" stroke-width="5" stroke-linecap="round"/>
          <path d="M 62 355 C 140 210, 220 410, 295 255 C 345 160, 372 220, 398 200"
                fill="none" stroke="{acc2}" stroke-width="3" stroke-linecap="round" stroke-dasharray="8 8" opacity="0.75"/>
          <circle cx="116" cy="242" r="11" fill="{acc}"/>
          <circle cx="258" cy="248" r="11" fill="{acc2}"/>
          <circle cx="366" cy="162" r="13" fill="{acc}" stroke="{ink}" stroke-width="2.5"/>
          <line x1="62" y1="396" x2="398" y2="396" stroke="{ink}" stroke-opacity="0.18" stroke-width="1.5"/>
          <text x="230" y="468" text-anchor="middle" fill="{ink_m}" font-size="14" letter-spacing="2.5" font-family="{_esc(st['font_mono'])}">CORE MECHANISM</text>
        </svg>
        """


def _render_data_chart_svg(chart_spec: dict[str, Any], st: dict[str, Any]) -> str:
    """Render native inline-SVG chart ('bar' | 'comparison_grid' | 'process_ladder') inside 1920x1080."""
    kind = str(chart_spec.get("kind") or "bar").strip().lower()
    rows = list(chart_spec.get("rows") or [])[:6]
    if not rows:
        return ""

    acc = st["accent"]
    acc2 = st["accent_2"]
    palette = st["chart_palette"]
    surf = st["surface"]
    surf_alt = st["surface_alt"]
    ink = st["ink_on_surface"]
    ink_m = st["ink_muted"]
    chart_title = _clean_editorial_text(chart_spec.get("title") or "")
    chart_sub = _clean_editorial_text(chart_spec.get("subtitle") or "")

    # Extract numeric values safely
    vals: list[float] = []
    for r in rows:
        try:
            vals.append(max(0.0, float(r.get("value", 0.0))))
        except Exception:
            vals.append(0.0)
    max_val = max(vals) if any(v > 0 for v in vals) else 1.0

    svg_w, svg_h = 1660, 510

    if kind == "comparison_grid":
        n = len(rows)
        cols = min(n, 3 if n <= 3 else (4 if n == 4 else 3))
        rows_cnt = math.ceil(n / cols)
        svg_h_grid = 370 if rows_cnt == 1 else 470
        gap_x, gap_y = 26, 22
        pad_x, pad_top = 34, 80 if chart_title else 34
        card_w = (svg_w - 2 * pad_x - (cols - 1) * gap_x) / cols
        card_h = (svg_h_grid - pad_top - 32 - (rows_cnt - 1) * gap_y) / max(1, rows_cnt)

        cards: list[str] = []
        for idx, (r, v) in enumerate(zip(rows, vals)):
            c = idx % cols
            rr = idx // cols
            x = pad_x + c * (card_w + gap_x)
            y = pad_top + rr * (card_h + gap_y)
            col = palette[idx % len(palette)]
            label = _clean_editorial_text(r.get("label") or f"Item {idx + 1}")[:44]
            disp = _clean_editorial_text(r.get("display") or f"{v:g}")[:24]
            frac = max(0.08, min(1.0, v / max_val)) if max_val > 0 else 0.5
            bar_w = (card_w - 64) * frac
            disp_size = 64 if len(disp) <= 7 else (50 if len(disp) <= 12 else 38)
            cards.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="18" '
                f'fill="{surf_alt}" stroke="{st["card_border"]}" stroke-width="1.5"/>'
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w:.1f}" height="6" rx="3" fill="{col}"/>'
                f'<text x="{x + 32:.1f}" y="{y + 50:.1f}" fill="{ink_m}" font-size="18" font-weight="700" '
                f'letter-spacing="0.06em" font-family="{_esc(st["font_mono"])}">{_esc(label.upper())}</text>'
                f'<text x="{x + 32:.1f}" y="{y + card_h * 0.62:.1f}" fill="{ink}" font-size="{disp_size}" font-weight="800" '
                f'font-family="{_esc(st["font_display"])}">{_esc(disp)}</text>'
                f'<rect x="{x + 32:.1f}" y="{y + card_h - 34:.1f}" width="{card_w - 64:.1f}" height="10" rx="5" fill="{ink}" fill-opacity="0.12"/>'
                f'<rect x="{x + 32:.1f}" y="{y + card_h - 34:.1f}" width="{bar_w:.1f}" height="10" rx="5" fill="{col}"/>'
            )

        header = ""
        if chart_title:
            header = (
                f'<text x="34" y="46" fill="{ink}" font-size="24" font-weight="700" font-family="{_esc(st["font_body"])}">{_esc(chart_title)}</text>'
                f'<text x="1626" y="46" text-anchor="end" fill="{ink_m}" font-size="18" font-family="{_esc(st["font_mono"])}">{_esc(chart_sub)}</text>'
            )
        return f"""
        <svg viewBox="0 0 {svg_w} {svg_h_grid}" width="100%" height="{svg_h_grid}" class="chart-svg">
          <rect x="0" y="0" width="{svg_w}" height="{svg_h_grid}" rx="24" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          {header}
          {''.join(cards)}
        </svg>
        """

    if kind == "process_ladder":
        n = len(rows)
        pad_x = 42
        top_y = 92 if chart_title else 48
        gap = 34
        step_w = (svg_w - 2 * pad_x - (n - 1) * gap) / max(1, n)
        step_h = 340
        nodes: list[str] = []
        for idx, (r, v) in enumerate(zip(rows, vals)):
            x = pad_x + idx * (step_w + gap)
            y = top_y + (idx % 2) * 18
            col = palette[idx % len(palette)]
            label = _clean_editorial_text(r.get("label") or f"Step {idx + 1}")[:36]
            disp = _clean_editorial_text(r.get("display") or (f"{v:g}" if v else ""))[:36]
            # Wrap label into 2 lines cleanly if > 18 chars
            words = label.split()
            l1, l2 = "", ""
            for w in words:
                if len(l1) + len(w) + 1 <= 18 or not l1:
                    l1 = f"{l1} {w}".strip()
                else:
                    l2 = f"{l2} {w}".strip()
            nodes.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{step_w:.1f}" height="{step_h}" rx="20" '
                f'fill="{surf_alt}" stroke="{st["card_border"]}" stroke-width="1.5"/>'
                f'<circle cx="{x + 42:.1f}" cy="{y + 46:.1f}" r="22" fill="{col}"/>'
                f'<text x="{x + 42:.1f}" y="{y + 53:.1f}" text-anchor="middle" fill="{st["accent_ink"]}" font-size="18" font-weight="800" font-family="{_esc(st["font_mono"])}">0{idx + 1}</text>'
                f'<text x="{x + 26:.1f}" y="{y + 124:.1f}" fill="{ink}" font-size="25" font-weight="700" font-family="{_esc(st["font_display"])}">{_esc(l1)}</text>'
                + (
                    f'<text x="{x + 26:.1f}" y="{y + 158:.1f}" fill="{ink}" font-size="25" font-weight="700" font-family="{_esc(st["font_display"])}">{_esc(l2)}</text>'
                    if l2
                    else ""
                )
                + f'<line x1="{x + 26:.1f}" y1="{y + 204:.1f}" x2="{x + step_w - 26:.1f}" y2="{y + 204:.1f}" stroke="{col}" stroke-opacity="0.45" stroke-width="2"/>'
                + f'<text x="{x + 26:.1f}" y="{y + 258:.1f}" fill="{col}" font-size="30" font-weight="800" font-family="{_esc(st["font_mono"])}">{_esc(disp)}</text>'
            )
            if idx + 1 < n:
                ax1 = x + step_w + 4
                ax2 = x + step_w + gap - 6
                ay = y + step_h / 2
                nodes.append(
                    f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2:.1f}" y2="{ay:.1f}" stroke="{acc}" stroke-width="3"/>'
                    f'<polygon points="{ax2:.1f},{ay - 7:.1f} {ax2 + 9:.1f},{ay:.1f} {ax2:.1f},{ay + 7:.1f}" fill="{acc}"/>'
                )
        header = ""
        if chart_title:
            header = (
                f'<text x="42" y="50" fill="{ink}" font-size="24" font-weight="700" font-family="{_esc(st["font_body"])}">{_esc(chart_title)}</text>'
                f'<text x="1618" y="50" text-anchor="end" fill="{ink_m}" font-size="18" font-family="{_esc(st["font_mono"])}">{_esc(chart_sub)}</text>'
            )
        return f"""
        <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="510" class="chart-svg">
          <rect x="0" y="0" width="{svg_w}" height="{svg_h}" rx="24" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
          {header}
          {''.join(nodes)}
        </svg>
        """

    # Default: crisp horizontal bar chart
    label_x = 38
    bar_x = 460
    bar_max_w = 960
    top_y = 92 if chart_title else 46
    avail_h = svg_h - top_y - 36
    row_pitch = avail_h / max(1, len(rows))
    bar_h = min(48.0, row_pitch * 0.56)

    max_idx = vals.index(max(vals)) if vals else 0
    grid_lines: list[str] = []
    for g in range(5):
        gx = bar_x + (bar_max_w * g / 4.0)
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="{top_y - 10}" x2="{gx:.1f}" y2="{svg_h - 32}" '
            f'stroke="{ink}" stroke-opacity="0.10" stroke-width="1" stroke-dasharray="4 6"/>'
        )

    bars_svg: list[str] = []
    for idx, (r, v) in enumerate(zip(rows, vals)):
        cy = top_y + idx * row_pitch + row_pitch * 0.5
        by = cy - bar_h / 2.0
        frac = max(0.03, min(1.0, v / max_val)) if max_val > 0 else 0.25
        bw = bar_max_w * frac
        col = acc if idx == max_idx else (acc2 if idx % 2 == 1 else palette[idx % len(palette)])
        label = _clean_editorial_text(r.get("label") or f"Metric {idx + 1}")[:34]
        disp = _clean_editorial_text(r.get("display") or f"{v:g}")[:22]
        bars_svg.append(
            f'<text x="{label_x}" y="{cy + 7:.1f}" fill="{ink}" font-size="22" font-weight="600" '
            f'font-family="{_esc(st["font_body"])}">{_esc(label)}</text>'
            f'<rect x="{bar_x}" y="{by:.1f}" width="{bar_max_w}" height="{bar_h:.1f}" rx="10" fill="{ink}" fill-opacity="0.07"/>'
            f'<rect x="{bar_x}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="10" fill="{col}"/>'
            f'<text x="{bar_x + bw + 20:.1f}" y="{cy + 8:.1f}" fill="{col if idx == max_idx else ink}" '
            f'font-size="24" font-weight="800" font-family="{_esc(st["font_mono"])}">{_esc(disp)}</text>'
        )

    header = ""
    if chart_title:
        header = (
            f'<text x="38" y="48" fill="{ink}" font-size="24" font-weight="700" font-family="{_esc(st["font_body"])}">{_esc(chart_title)}</text>'
            f'<text x="1622" y="48" text-anchor="end" fill="{ink_m}" font-size="18" font-family="{_esc(st["font_mono"])}">{_esc(chart_sub)}</text>'
        )
    return f"""
    <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" height="510" class="chart-svg">
      <rect x="0" y="0" width="{svg_w}" height="{svg_h}" rx="24" fill="{surf}" stroke="{st['card_border']}" stroke-width="1.5"/>
      {header}
      {''.join(grid_lines)}
      {''.join(bars_svg)}
    </svg>
    """


def build_slide_html(
    slide: dict[str, Any],
    style_tokens: dict[str, Any],
    *,
    slide_index: int = 0,
    total_slides: int = 1,
    video_title: str = "",
    pillars_preview: list[str] | None = None,
    keyframe_data_uri: str | None = None,
    keyframe_ts_label: str | None = None,
    recap_highlights: list[tuple[str, str]] | None = None,
) -> str:
    """Build a complete self-contained ``1920×1080`` HTML document for a single slide."""
    st = style_tokens
    slot_id = str(slide.get("slot_id") or f"V{slide_index:02d}")
    pillar_id = str(slide.get("pillar_id") or "")
    archetype = str(slide.get("archetype") or "concept_slide").strip().lower()
    is_cover = slot_id == "V00" or pillar_id.upper() == "COVER"
    is_recap = slot_id == "V_recap" or pillar_id.upper() == "RECAP"

    headline = _clean_editorial_text(slide.get("headline") or video_title or "Podcast Briefing")
    subtitle = _clean_editorial_text(slide.get("subtitle") or "")
    bullets = [_clean_editorial_text(b) for b in (slide.get("bullets") or []) if _clean_editorial_text(b)][:4]
    chart_spec = slide.get("chart_spec") or {}
    has_chart_rows = bool(chart_spec.get("rows"))

    if is_cover:
        kicker = _clean_kicker(slide.get("kicker"), "AUDIO-VISUAL DEEP DIVE")
    elif is_recap:
        kicker = _clean_kicker(slide.get("kicker"), "SYNTHESIS · KEY TAKEAWAYS")
    else:
        kicker = _clean_kicker(slide.get("kicker"), f"PILLAR {slide_index:02d}")

    # Graceful archetype fallbacks if required payload is missing
    effective_archetype = archetype
    if is_cover:
        effective_archetype = "cover"
    elif archetype == "data_chart" and not has_chart_rows:
        effective_archetype = "concept_slide"
    elif archetype == "keyframe_spotlight" and not keyframe_data_uri:
        effective_archetype = "concept_slide"

    # Dynamic headline font size to avoid awkward wraps
    hlen = len(headline)
    if effective_archetype == "cover":
        h_size = 90 if hlen <= 34 else (76 if hlen <= 56 else 62)
    elif effective_archetype == "keyframe_spotlight":
        h_size = 52 if hlen <= 36 else 44
    else:
        h_size = 64 if hlen <= 38 else (54 if hlen <= 62 else 46)

    body_html = ""

    if effective_archetype == "cover":
        chips_src = list(pillars_preview or bullets)[:6]
        def _fit_chip(txt: str, limit: int = 56) -> str:
            t = str(txt or "").strip()
            if len(t) <= limit:
                return t
            cut = t[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
            return (cut or t[: limit - 1]) + "…"
        chips_html = "".join(
            f'<div class="cover-chip"><span class="chip-num">{i + 1:02d}</span><span>{_esc(_fit_chip(c))}</span></div>'
            for i, c in enumerate(chips_src)
        )
        if keyframe_data_uri:
            cover_h_size = 74 if hlen <= 32 else (62 if hlen <= 52 else 52)
            ts_badge = f'<span class="hero-ts-pill">{_esc(keyframe_ts_label)}</span>' if keyframe_ts_label else ""
            hero_mid = f"""
            <div class="cover-split">
              <div class="cover-hero-left">
                <h1 class="display-title" style="font-size:{cover_h_size}px">{_esc(headline)}</h1>
                {f'<p class="cover-sub">{_esc(subtitle)}</p>' if subtitle else ''}
              </div>
              <div class="cover-hero-media">
                <div class="cover-media-frame">
                  <img src="{keyframe_data_uri}" alt="Opening scene frame"/>
                  {ts_badge}
                </div>
              </div>
            </div>
            """
        else:
            hero_mid = f"""
            <div class="cover-hero">
              <h1 class="display-title" style="font-size:{h_size}px">{_esc(headline)}</h1>
              {f'<p class="cover-sub">{_esc(subtitle)}</p>' if subtitle else ''}
            </div>
            """
        body_html = f"""
        <div class="cover-stage">
          <div class="cover-top-row">
            <span class="kicker-pill">{_esc(kicker)}</span>
            <div class="host-cast-pill">
              <span class="cast-dot" style="background:{st['maya_accent']}"></span>
              <span>Maya</span>
              <span class="cast-amp">&amp;</span>
              <span class="cast-dot" style="background:{st['liam_accent']}"></span>
              <span>Liam</span>
            </div>
          </div>
          {hero_mid}
          {f'<div class="cover-roadmap"><div class="roadmap-label">IN THIS EPISODE</div><div class="cover-chips">{chips_html}</div></div>' if chips_html else ''}
        </div>
        """

    elif effective_archetype == "keyframe_spotlight" and keyframe_data_uri:
        bullets_html = "".join(
            f'<div class="spot-bullet"><span class="spot-idx">{i + 1:02d}</span><p>{_esc(b)}</p></div>'
            for i, b in enumerate(bullets[:3])
        )
        meta_lbl = f"SOURCE FRAME · {keyframe_ts_label}" if keyframe_ts_label else "SOURCE FRAME SPOTLIGHT"
        body_html = f"""
        <div class="spotlight-stage">
          <div class="spotlight-media">
            <div class="cinema-meta-bar">
              <span class="cinema-dot"></span>
              <span>{_esc(meta_lbl)}</span>
            </div>
            <div class="cinema-frame">
              <img src="{keyframe_data_uri}" alt="Spotlight frame"/>
            </div>
          </div>
          <div class="spotlight-copy">
            <span class="kicker-pill">{_esc(kicker)}</span>
            <h1 class="display-title" style="font-size:{h_size}px;margin-top:20px">{_esc(headline)}</h1>
            {f'<p class="slide-sub" style="margin-top:14px">{_esc(subtitle)}</p>' if subtitle else ''}
            <div class="spot-bullets">{bullets_html}</div>
          </div>
        </div>
        """

    elif effective_archetype == "data_chart":
        chart_svg = _render_data_chart_svg(chart_spec, st)
        strip_bullets = "".join(
            f'<div class="chart-note"><span class="note-dot"></span><span>{_esc(b)}</span></div>'
            for b in bullets[:2]
        )
        body_html = f"""
        <div class="chart-stage">
          <div class="slide-header">
            <div class="header-meta">
              <span class="kicker-pill">{_esc(kicker)}</span>
              <span class="slide-counter">{slide_index + 1:02d} / {max(1, total_slides):02d}</span>
            </div>
            <h1 class="display-title" style="font-size:{h_size}px">{_esc(headline)}</h1>
            {f'<p class="slide-sub">{_esc(subtitle)}</p>' if subtitle else ''}
          </div>
          <div class="chart-wrap">{chart_svg}</div>
          {f'<div class="chart-notes">{strip_bullets}</div>' if strip_bullets else ''}
        </div>
        """

    else:
        # Cohesive concept_slide / recap layout
        cards_html = "".join(
            f"""
            <div class="point-card">
              <div class="point-num">{i + 1:02d}</div>
              <div class="point-text">{_esc(b)}</div>
            </div>
            """
            for i, b in enumerate(bullets[:4])
        )
        if is_recap and recap_highlights:
            def _fit_recap_lbl(txt: str, limit: int = 38) -> str:
                t = _clean_editorial_text(txt)
                if len(t) <= limit:
                    return t
                cut = t[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
                return (cut or t[: limit - 1]) + "…"
            hl_cards = "".join(
                f"""
                <div class="recap-thumb-card">
                  <img src="{uri}" alt="Episode highlight"/>
                  <div class="recap-thumb-label">{_esc(_fit_recap_lbl(lbl))}</div>
                </div>
                """
                for lbl, uri in recap_highlights[:3]
            )
            right_panel = f'<div class="recap-gallery">{hl_cards}</div>'
        else:
            right_panel = _concept_motif_svg(st, slide_index, bullets, is_recap=is_recap)
        body_html = f"""
        <div class="concept-stage">
          <div class="concept-left">
            <div class="header-meta">
              <span class="kicker-pill">{_esc(kicker)}</span>
              <span class="slide-counter">{slide_index + 1:02d} / {max(1, total_slides):02d}</span>
            </div>
            <h1 class="display-title" style="font-size:{h_size}px">{_esc(headline)}</h1>
            {f'<p class="slide-sub">{_esc(subtitle)}</p>' if subtitle else ''}
            <div class="point-list">{cards_html}</div>
          </div>
          <div class="concept-right">{right_panel}</div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
{st['fonts_css']}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  overflow: hidden;
  background: {st['bg']};
  color: {st['ink']};
  font-family: {st['font_body']};
  -webkit-font-smoothing: antialiased;
}}
.slide-root {{
  position: relative;
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  overflow: hidden;
  padding: 58px 84px {SAFE_BOTTOM_PX}px 84px;
  display: flex;
  flex-direction: column;
}}
.slide-backdrop {{
  position: absolute;
  inset: 0;
  z-index: 0;
  pointer-events: none;
}}
.cover-stage, .concept-stage, .chart-stage, .spotlight-stage {{
  position: relative;
  z-index: 2;
  flex: 1;
  min-height: 0;
}}
.header-meta {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  margin-bottom: 18px;
}}
.kicker-pill {{
  display: inline-flex;
  align-items: center;
  padding: 8px 20px;
  border-radius: 999px;
  background: {st['accent']};
  color: {st['accent_ink']};
  font-family: {st['font_mono']};
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}}
.slide-counter {{
  font-family: {st['font_mono']};
  font-size: 16px;
  font-weight: 600;
  color: {st['ink_muted']};
  letter-spacing: 0.12em;
}}
.display-title {{
  font-family: {st['font_display']};
  font-weight: 700;
  line-height: 1.07;
  letter-spacing: -0.02em;
  color: {st['ink']};
}}
.slide-sub {{
  margin-top: 14px;
  font-size: 25px;
  line-height: 1.42;
  color: {st['ink_muted']};
  max-width: 1120px;
}}

/* Cover */
.cover-stage {{
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}}
.cover-top-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
}}
.host-cast-pill {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 10px 22px;
  border-radius: 999px;
  background: {st['surface']};
  border: 1.5px solid {st['card_border']};
  font-family: {st['font_mono']};
  font-size: 17px;
  font-weight: 600;
  color: {st['ink_on_surface']};
}}
.cast-dot {{
  width: 11px;
  height: 11px;
  border-radius: 50%;
  display: inline-block;
}}
.cast-amp {{ color: {st['ink_muted']}; }}
.cover-hero {{
  max-width: 1380px;
  margin: auto 0;
}}
.cover-split {{
  display: grid;
  grid-template-columns: 1.15fr 0.85fr;
  gap: 54px;
  align-items: center;
  margin: auto 0;
}}
.cover-hero-left {{
  display: flex;
  flex-direction: column;
  justify-content: center;
}}
.cover-hero-media {{
  display: flex;
  align-items: center;
  justify-content: center;
}}
.cover-media-frame {{
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 22px;
  overflow: hidden;
  border: 2px solid {st['card_border']};
  box-shadow: 0 28px 64px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255,255,255,0.08);
  background: #0b0d13;
}}
.cover-media-frame img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}}
.hero-ts-pill {{
  position: absolute;
  bottom: 14px;
  right: 16px;
  padding: 6px 14px;
  border-radius: 999px;
  background: rgba(10, 12, 18, 0.82);
  border: 1px solid rgba(255, 255, 255, 0.18);
  color: #f8fafc;
  font-family: {st['font_mono']};
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.06em;
}}
.recap-gallery {{
  width: 100%;
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding-top: 176px;
}}
.recap-thumb-card {{
  position: relative;
  width: 100%;
  height: 158px;
  border-radius: 16px;
  overflow: hidden;
  border: 1.5px solid {st['card_border']};
  box-shadow: {st['shadow_css']};
  background: #0b0d13;
}}
.recap-thumb-card img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}}
.recap-thumb-label {{
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  padding: 22px 14px 10px 14px;
  background: linear-gradient(180deg, rgba(10,12,18,0) 0%, rgba(10,12,18,0.88) 72%);
  color: #f8fafc;
  font-family: {st['font_body']};
  font-size: 15px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.cover-sub {{
  margin-top: 26px;
  font-size: 31px;
  line-height: 1.42;
  color: {st['ink_muted']};
  max-width: 1180px;
}}
.cover-roadmap {{
  padding-top: 22px;
  border-top: 1.5px solid {st['card_border']};
}}
.roadmap-label {{
  font-family: {st['font_mono']};
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.16em;
  color: {st['ink_muted']};
  margin-bottom: 14px;
}}
.cover-chips {{
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
}}
.cover-chip {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 12px 18px;
  border-radius: 14px;
  background: {st['surface']};
  border: 1.5px solid {st['card_border']};
  font-size: 19px;
  font-weight: 600;
  color: {st['ink_on_surface']};
}}
.chip-num {{
  font-family: {st['font_mono']};
  font-size: 14px;
  font-weight: 800;
  color: {st['accent']};
}}

/* Concept / Recap */
.concept-stage {{
  display: grid;
  grid-template-columns: 1fr 460px;
  gap: 56px;
  align-items: center;
}}
.concept-left {{
  display: flex;
  flex-direction: column;
  height: 100%;
  justify-content: center;
}}
.point-list {{
  margin-top: 30px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}}
.point-card {{
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: flex-start;
  gap: 20px;
  padding: 22px 26px 22px 30px;
  border-radius: 18px;
  background: {st['surface']};
  border: 1.5px solid {st['card_border']};
  box-shadow: {st['shadow_css']};
}}
.point-card::before {{
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 6px;
  background: {st['accent']};
}}
.point-num {{
  font-family: {st['font_mono']};
  font-size: 18px;
  font-weight: 800;
  color: {st['accent']};
  padding-top: 4px;
  flex-shrink: 0;
}}
.point-text {{
  font-size: 25px;
  line-height: 1.42;
  color: {st['ink_on_surface']};
  font-weight: 500;
}}
.concept-right {{
  display: flex;
  align-items: flex-end;
  justify-content: center;
  height: 100%;
  padding-top: 150px;
}}
.motif-svg {{
  filter: drop-shadow(0 18px 36px rgba(0,0,0,0.28));
}}

/* Data Chart */
.chart-stage {{
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 18px;
}}
.chart-wrap {{
  width: 100%;
}}
.chart-notes {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 18px;
}}
.chart-note {{
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 14px 20px;
  border-radius: 14px;
  background: {st['surface']};
  border: 1px solid {st['card_border']};
  font-size: 20px;
  line-height: 1.35;
  color: {st['ink_on_surface']};
}}
.note-dot {{
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: {st['accent']};
  flex-shrink: 0;
}}

/* Keyframe Spotlight 65/35 */
.spotlight-stage {{
  display: grid;
  grid-template-columns: 1.85fr 1fr;
  gap: 48px;
  align-items: center;
}}
.spotlight-media {{
  display: flex;
  flex-direction: column;
  gap: 12px;
}}
.cinema-meta-bar {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  align-self: flex-start;
  padding: 7px 16px;
  border-radius: 999px;
  background: {st['surface']};
  border: 1px solid {st['card_border']};
  color: {st['ink_muted']};
  font-family: {st['font_mono']};
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.14em;
}}
.cinema-dot {{
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: {st['accent']};
}}
.cinema-frame {{
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: 22px;
  overflow: hidden;
  background: #05070a;
  border: 2px solid {st['card_border']};
  box-shadow: {st['shadow_css']};
}}
.cinema-frame img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}}
.spotlight-copy {{
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  align-self: stretch;
  padding-top: 230px;
  padding-bottom: 12px;
}}
.spotlight-copy .kicker-pill {{
  align-self: flex-start;
}}
.spot-bullets {{
  margin-top: 26px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}}
.spot-bullet {{
  display: flex;
  gap: 14px;
  align-items: flex-start;
  padding: 16px 18px;
  border-radius: 14px;
  background: {st['surface']};
  border: 1px solid {st['card_border']};
}}
.spot-idx {{
  font-family: {st['font_mono']};
  font-size: 15px;
  font-weight: 800;
  color: {st['accent']};
  padding-top: 3px;
}}
.spot-bullet p {{
  font-size: 21px;
  line-height: 1.4;
  color: {st['ink_on_surface']};
}}
</style>
</head>
<body>
  <main class="slide-root">
    {_backdrop_svg(st, slide_index)}
    {body_html}
  </main>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Per-Turn Baked Plate Composer (Base Slide + Bottom Speaker HUD + Callback PiP)
# ---------------------------------------------------------------------------


def _eq_bars_svg(color: str, turn_index: int) -> str:
    """Subtle 4-bar audio equalizer icon varied deterministically per turn."""
    patterns = [
        (10, 22, 15, 26),
        (18, 12, 26, 14),
        (12, 25, 19, 11),
        (24, 15, 22, 18),
    ]
    h1, h2, h3, h4 = patterns[turn_index % len(patterns)]
    bars = [(2, h1), (9, h2), (16, h3), (23, h4)]
    rects = "".join(
        f'<rect x="{x}" y="{28 - h}" width="4.5" height="{h}" rx="2.2" fill="{color}"/>'
        for x, h in bars
    )
    return f'<svg width="30" height="28" viewBox="0 0 30 28" aria-hidden="true">{rects}</svg>'


def build_turn_plate_html(
    base_slide_data_uri: str,
    turn: dict[str, Any],
    *,
    hosts: dict[str, Any],
    pillars: list[dict[str, Any]],
    style_tokens: dict[str, Any],
    callback_slide_data_uri: str | None = None,
    callback_pillar_title: str | None = None,
    turn_index: int = 0,
    total_turns: int = 1,
) -> str:
    """Compose a ``1920×1080`` per-turn plate: base slide + 112px speaker HUD + optional 400×248 Callback PiP."""
    st = style_tokens
    speaker = str(turn.get("speaker") or "A").strip().upper()
    host_info = (hosts or {}).get(speaker) or {}
    if speaker == "A":
        speaker_name = str(turn.get("speaker_name") or host_info.get("name") or "Maya")
        role_label = str(host_info.get("role") or "Enthusiastic").title()
        sp_accent = st["maya_accent"]
    else:
        speaker_name = str(turn.get("speaker_name") or host_info.get("name") or "Liam")
        role_label = str(host_info.get("role") or "Analytical").title()
        sp_accent = st["liam_accent"]

    caption_text = _clean_editorial_text(turn.get("text") or "")
    cur_pillar_id = str(turn.get("pillar_id") or "")
    cb_pillar_id = str(turn.get("callback_ref_pillar_id") or "")

    # Pillar progress dots + active label
    active_p_idx = 0
    active_p_label = cur_pillar_id or "EPISODE"
    for idx, p in enumerate(pillars):
        pid = str(p.get("pillar_id") or "")
        if pid == cur_pillar_id:
            active_p_idx = idx
            active_p_label = str(p.get("short_label") or pid)
            break

    dots_html: list[str] = []
    for idx, p in enumerate(pillars):
        pid = str(p.get("pillar_id") or "")
        cls = "p-dot"
        if idx == active_p_idx:
            cls += " active"
        elif idx < active_p_idx:
            cls += " done"
        if cb_pillar_id and pid == cb_pillar_id:
            cls += " callback-target"
        dots_html.append(f'<span class="{cls}" title="{_esc(pid)}"></span>')

    # Callback PiP Card (top-right 360x212px — crisp hero frame + bold readable overlay)
    pip_html = ""
    if callback_slide_data_uri:
        cb_title = _clean_editorial_text(callback_pillar_title or cb_pillar_id or "Earlier Pillar")[:42]
        cb_tag = (cb_pillar_id or "EARLIER").upper()
        pip_html = f"""
        <aside class="callback-pip">
          <div class="pip-header">
            <span class="pip-arrow">↩</span>
            <span class="pip-label">RECALL · {_esc(cb_tag)}</span>
          </div>
          <div class="pip-thumb">
            <img src="{callback_slide_data_uri}" alt="Recalled pillar preview"/>
            <div class="pip-caption">{_esc(cb_title)}</div>
          </div>
        </aside>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
{st['fonts_css']}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  overflow: hidden;
  background: {st['bg']};
  font-family: {st['font_body']};
  -webkit-font-smoothing: antialiased;
}}
.plate {{
  position: relative;
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  overflow: hidden;
}}
.base-slide {{
  position: absolute;
  inset: 0;
  width: {CANVAS_W}px;
  height: {CANVAS_H}px;
  object-fit: cover;
  display: block;
}}

/* Callback Picture-in-Picture Card (top-right 360x210px — safe above lower-right zone) */
.callback-pip {{
  position: absolute;
  top: 22px;
  right: 32px;
  width: 360px;
  height: 210px;
  border-radius: 16px;
  overflow: hidden;
  background: {st['hud_bg']};
  border: 2.5px solid {st['accent']};
  box-shadow: 0 22px 52px rgba(0, 0, 0, 0.56), 0 0 0 1px rgba(255,255,255,0.12);
  display: flex;
  flex-direction: column;
  z-index: 20;
}}
.pip-header {{
  height: 32px;
  padding: 0 14px;
  display: flex;
  align-items: center;
  gap: 8px;
  background: {st['accent']};
  color: {st['accent_ink']};
  font-family: {st['font_mono']};
  font-size: 13px;
  font-weight: 800;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.pip-arrow {{ font-size: 15px; line-height: 1; }}
.pip-thumb {{
  position: relative;
  flex: 1;
  width: 100%;
  min-height: 0;
  background: #0a0c12;
  overflow: hidden;
}}
.pip-thumb img {{
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}}
.pip-caption {{
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  padding: 26px 14px 10px 14px;
  background: linear-gradient(180deg, rgba(10,12,18,0) 0%, rgba(10,12,18,0.92) 70%);
  color: #ffffff;
  font-family: {st['font_body']};
  font-size: 16px;
  font-weight: 700;
  line-height: 1.2;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}

/* Sleek Bottom Speaker HUD (112px frosted glass) */
.hud-bar {{
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: {HUD_HEIGHT_PX}px;
  padding: 0 40px;
  display: grid;
  grid-template-columns: 310px 1fr 290px;
  align-items: center;
  gap: 28px;
  background: {st['hud_bg']};
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  border-top: 1.5px solid {st['hud_border']};
  z-index: 30;
}}
.speaker-badge {{
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 12px 18px;
  border-radius: 16px;
  background: {_hex_rgba(sp_accent, 0.14)};
  border: 1.5px solid {_hex_rgba(sp_accent, 0.55)};
}}
.speaker-meta {{
  display: flex;
  flex-direction: column;
  min-width: 0;
}}
.speaker-name {{
  font-family: {st['font_body']};
  font-size: 21px;
  font-weight: 800;
  color: {st['hud_ink']};
  line-height: 1.15;
}}
.speaker-role {{
  font-family: {st['font_mono']};
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: {sp_accent};
  margin-top: 2px;
}}
.caption-box {{
  min-width: 0;
  padding: 0 8px;
}}
.caption-text {{
  font-family: {st['font_body']};
  font-size: 23px;
  font-weight: 500;
  line-height: 1.36;
  color: {st['hud_ink']};
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.progress-cluster {{
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 10px;
}}
.progress-label {{
  font-family: {st['font_mono']};
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: {st['hud_muted']};
  white-space: nowrap;
}}
.progress-dots {{
  display: flex;
  align-items: center;
  gap: 9px;
}}
.p-dot {{
  width: 11px;
  height: 11px;
  border-radius: 999px;
  background: {_hex_rgba(st['hud_ink'], 0.22)};
  transition: all 0.2s;
}}
.p-dot.done {{
  background: {_hex_rgba(st['hud_ink'], 0.52)};
}}
.p-dot.active {{
  width: 30px;
  background: {st['accent']};
  box-shadow: 0 0 12px {_hex_rgba(st['accent'], 0.6)};
}}
.p-dot.callback-target {{
  background: {st['accent_2']};
  box-shadow: 0 0 0 3px {_hex_rgba(st['accent_2'], 0.38)};
}}
</style>
</head>
<body>
  <div class="plate">
    <img class="base-slide" src="{base_slide_data_uri}" alt="Slide"/>
    {pip_html}
    <footer class="hud-bar">
      <div class="speaker-badge">
        {_eq_bars_svg(sp_accent, turn_index)}
        <div class="speaker-meta">
          <div class="speaker-name">{_esc(speaker_name)}</div>
          <div class="speaker-role">{_esc(role_label)}</div>
        </div>
      </div>
      <div class="caption-box">
        <p class="caption-text">{_esc(caption_text)}</p>
      </div>
      <div class="progress-cluster">
        <div class="progress-label">{_esc(active_p_label)} · {turn_index + 1}/{max(1, total_turns)}</div>
        <div class="progress-dots">{''.join(dots_html)}</div>
      </div>
    </footer>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Warm Playwright Batch Renderer
# ---------------------------------------------------------------------------


def _launch_chromium(pw: Any) -> Any:
    chrome_exec = None
    chrome_args = ["--headless=new", "--no-sandbox", "--disable-dev-shm-usage", "--font-render-hinting=none"]
    try:
        from studio.physics_kernel import CHROME_ARGS, CHROME_EXECUTABLE

        if CHROME_EXECUTABLE and os.path.isfile(CHROME_EXECUTABLE):
            chrome_exec = CHROME_EXECUTABLE
        if CHROME_ARGS:
            chrome_args = list(CHROME_ARGS)
    except Exception:
        pass

    launch_kwargs: dict[str, Any] = {"headless": True, "args": chrome_args}
    if chrome_exec:
        launch_kwargs["executable_path"] = chrome_exec
    try:
        return pw.chromium.launch(**launch_kwargs)
    except Exception:
        # Retry with Playwright's bundled Chromium if system Chrome failed
        launch_kwargs.pop("executable_path", None)
        return pw.chromium.launch(**launch_kwargs)


def _render_html_batch_playwright(jobs: list[tuple[str, Path]]) -> None:
    """Render ``[(html_str, out_png_path), ...]`` at 1920×1080 in ONE warm Chromium session."""
    if not jobs:
        return
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            context = browser.new_context(
                viewport={"width": CANVAS_W, "height": CANVAS_H},
                device_scale_factor=1,
            )
            page = context.new_page()
            for html_str, out_png in jobs:
                out_png.parent.mkdir(parents=True, exist_ok=True)
                page.set_content(html_str, wait_until="load", timeout=30_000)
                try:
                    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                except Exception:
                    pass
                tmp_png = out_png.with_suffix(".tmp.png")
                page.screenshot(path=str(tmp_png), type="png", full_page=False)
                os.replace(tmp_png, out_png)
            context.close()
        finally:
            browser.close()


# ---------------------------------------------------------------------------
# FFprobe & Zero-Drift FFmpeg Concat Assembly
# ---------------------------------------------------------------------------


def probe_media(path: Path | str) -> dict[str, Any]:
    """Inspect an MP4/MP3 file via ``ffprobe`` returning dimensions, stream durations, and sync drift."""
    p = Path(path)
    ffprobe = _ffprobe_bin()
    info: dict[str, Any] = {
        "exists": p.is_file(),
        "file_size_bytes": p.stat().st_size if p.is_file() else 0,
        "width": 0,
        "height": 0,
        "video_duration_s": 0.0,
        "audio_duration_s": 0.0,
        "format_duration_s": 0.0,
        "av_sync_drift_ms": 0.0,
        "av_sync_ok": False,
    }
    if not p.is_file():
        return info

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(p),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return info

    try:
        data = json.loads(proc.stdout)
    except Exception:
        return info

    fmt_dur = float((data.get("format") or {}).get("duration") or 0.0)
    info["format_duration_s"] = round(fmt_dur, 4)

    v_dur = 0.0
    a_dur = 0.0
    for strm in data.get("streams") or []:
        ctype = strm.get("codec_type")
        sdur = float(strm.get("duration") or fmt_dur or 0.0)
        if ctype == "video" and info["width"] == 0:
            info["width"] = int(strm.get("width") or 0)
            info["height"] = int(strm.get("height") or 0)
            v_dur = sdur
        elif ctype == "audio" and a_dur == 0.0:
            a_dur = sdur

    info["video_duration_s"] = round(v_dur, 4)
    info["audio_duration_s"] = round(a_dur, 4)
    drift_s = abs(v_dur - a_dur) if (v_dur > 0 and a_dur > 0) else 0.0
    info["av_sync_drift_ms"] = round(drift_s * 1000.0, 2)
    info["av_sync_ok"] = bool(
        info["width"] == CANVAS_W
        and info["height"] == CANVAS_H
        and v_dur > 0.0
        and a_dur > 0.0
        and drift_s < 0.35
    )
    return info


def _build_concat_file(
    turns: list[dict[str, Any]],
    plate_paths: list[Path],
    audio_duration_s: float,
    concat_path: Path,
) -> list[float]:
    """Write FFmpeg concat demuxer script with exact non-overlapping durations matching ``audio_duration_s``."""
    lines: list[str] = ["ffconcat version 1.0"]
    durations: list[float] = []
    cur_t = 0.0
    n = len(turns)

    for idx, (turn, ppath) in enumerate(zip(turns, plate_paths)):
        if idx + 1 < n:
            next_start_s = float(turns[idx + 1].get("start_ms", 0)) / 1000.0
            dur_s = max(0.05, next_start_s - cur_t)
            cur_t += dur_s
        else:
            # Pad final entry by +2.5s so libx264 -r 30 never ends early; -t clamps exact audio_duration_s
            dur_s = max(0.10, audio_duration_s - cur_t) + 2.5
            cur_t += dur_s

        durations.append(dur_s)
        rel = ppath.relative_to(concat_path.parent).as_posix()
        safe_rel = rel.replace("'", "'\\''")
        lines.append(f"file '{safe_rel}'")
        lines.append(f"duration {dur_s:.6f}")

    # Repeat final file per FFmpeg concat demuxer spec so last frame doesn't drop!
    if plate_paths:
        last_rel = plate_paths[-1].relative_to(concat_path.parent).as_posix().replace("'", "'\\''")
        lines.append(f"file '{last_rel}'")

    _atomic_write_text(concat_path, "\n".join(lines) + "\n")
    return durations


def _assemble_mp4_concat(
    out_dir: Path,
    concat_path: Path,
    mp3_path: Path,
    vtt_path: Path | None,
    final_mp4: Path,
    *,
    audio_duration_s: float,
) -> str:
    """Assemble ``final.mp4`` using FFmpeg concat demuxer + ``h264_videotoolbox`` (fallback ``libx264``).

    Note: FFmpeg 9.1 deadlocks when ``-shortest`` is combined with a sparse ``mov_text``
    subtitle track. Because ``concat.txt`` durations are computed directly from
    ``audio_duration_s``, clamping explicitly with ``-t <audio_duration_s>`` guarantees
    zero deadlock and ~15ms A/V sync.
    """
    ffmpeg = _ffmpeg_bin()
    has_vtt = bool(
        vtt_path is not None
        and vtt_path.is_file()
        and "-->" in vtt_path.read_text(encoding="utf-8", errors="ignore")
    )
    tmp_mp4 = final_mp4.with_suffix(".tmp.mp4")

    def _run_encoder(vcodec_args: list[str]) -> tuple[bool, str]:
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-i",
            str(mp3_path),
        ]
        if has_vtt and vtt_path is not None:
            cmd.extend(["-i", str(vtt_path)])

        cmd.extend(["-map", "0:v", "-map", "1:a"])
        if has_vtt:
            cmd.extend(["-map", "2:s"])

        cmd.extend(vcodec_args)
        cmd.extend(
            [
                "-pix_fmt",
                "yuv420p",
                "-r",
                "30",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
        if has_vtt:
            cmd.extend(["-c:s", "mov_text"])
        cmd.extend(["-movflags", "+faststart"])
        if audio_duration_s > 0:
            cmd.extend(["-t", f"{audio_duration_s:.4f}"])
        elif not has_vtt:
            cmd.append("-shortest")
        cmd.append(str(tmp_mp4))

        proc = subprocess.run(
            cmd,
            cwd=str(out_dir),
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        ok = proc.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 1024
        return ok, proc.stderr

    # 1. Still-image-tuned libx264 first (10x smaller crisp 1080p MP4 for presentation slides)
    ok_x264, err_x264 = _run_encoder(
        ["-c:v", "libx264", "-tune", "stillimage", "-preset", "veryfast", "-crf", "22"]
    )
    if ok_x264:
        os.replace(tmp_mp4, final_mp4)
        return "libx264"

    logger.warning("libx264 failed (%s); falling back to h264_videotoolbox.", err_x264.strip())

    # 2. Hardware-accelerated VideoToolbox fallback on macOS
    ok_vt, err_vt = _run_encoder(["-c:v", "h264_videotoolbox", "-b:v", "1500k"])
    if ok_vt:
        os.replace(tmp_mp4, final_mp4)
        return "h264_videotoolbox"

    raise RuntimeError(
        f"FFmpeg MP4 assembly failed on both libx264 and h264_videotoolbox:\n"
        f"  libx264: {err_x264}\n  videotoolbox: {err_vt}"
    )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def render_podcast_video(
    session_dir: Path | str,
    blueprint: dict[str, Any],
    timings_doc: dict[str, Any],
    out_dir: Path | str,
    *,
    video_path: Path | str | None = None,
    force: bool = False,
    progress_cb: Callable | None = None,
) -> dict[str, Any]:
    """Render unified ``1920×1080`` slides, baked per-turn plates (with HUD + Callback PiP), and ``final.mp4``.

    Args:
        session_dir: Path to ``runs/<slug>/session`` (for ``approved_style_kit.json`` & fallback frames).
        blueprint: Architect blueprint containing ``slides`` and ``pillars``.
        timings_doc: Output of ``podcast_audio.synthesize_podcast_audio`` (``turn_timings.json``).
        out_dir: Output directory (e.g. ``runs/<slug>/podcast_v7``).
        video_path: Optional path to source video for on-demand ``keyframe_spotlight`` extraction.
        force: If True, re-render all slides, turn plates, and ``final.mp4``.
        progress_cb: Optional callback ``(pct, stage, message)`` or ``(message,)``.

    Returns:
        ``podcast_manifest.json`` dict with paths, probe metrics, slides, pillars, and turn plates.
    """
    sdir = Path(session_dir) if session_dir else Path(".")
    out_path = Path(out_dir).resolve()
    slides_dir = out_path / "slides"
    plates_dir = out_path / "turn_plates"
    keyframes_dir = out_path / "keyframes"
    slides_dir.mkdir(parents=True, exist_ok=True)
    plates_dir.mkdir(parents=True, exist_ok=True)

    concat_path = out_path / "concat.txt"
    final_mp4 = out_path / "final.mp4"
    manifest_path = out_path / "podcast_manifest.json"

    mp3_path = Path(str(timings_doc.get("mp3_path") or (out_path / "podcast.mp3")))
    vtt_raw = timings_doc.get("vtt_path")
    vtt_path = Path(str(vtt_raw)) if vtt_raw else (out_path / "subtitles.vtt")

    if not mp3_path.is_file():
        raise FileNotFoundError(f"Mastered audio MP3 not found at {mp3_path}")

    turns: list[dict[str, Any]] = list(timings_doc.get("turns") or [])
    if not turns:
        raise ValueError("timings_doc['turns'] is empty; cannot render podcast video.")

    slides: list[dict[str, Any]] = list(blueprint.get("slides") or [])
    if not slides:
        # Synthesize minimal cover slide if blueprint omitted slides
        slides = [
            {
                "slot_id": "V00",
                "pillar_id": "COVER",
                "archetype": "concept_slide",
                "kicker": "PODCAST EDITION",
                "headline": timings_doc.get("video_title") or blueprint.get("video_title") or "Podcast Summary",
                "subtitle": blueprint.get("cold_open_hook") or "",
                "bullets": [],
            }
        ]

    def _emit_progress(pct: int, msg: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(pct, "video", msg)
        except TypeError:
            try:
                progress_cb(msg)
            except Exception:
                pass
        except Exception:
            pass

    style_tokens = resolve_style_tokens(sdir)
    video_title = str(
        blueprint.get("video_title")
        or timings_doc.get("video_title")
        or slides[0].get("headline")
        or "Podcast Edition"
    )
    hosts = timings_doc.get("hosts") or {
        "A": {"name": "Maya", "role": "enthusiastic"},
        "B": {"name": "Liam", "role": "analytical"},
    }

    # Build render signature for cache reuse
    render_sig = hashlib.sha256(
        json.dumps(
            {
                "style_name": style_tokens["style_name"],
                "bg": style_tokens["bg"],
                "accent": style_tokens["accent"],
                "slides": slides,
                "turns": [
                    {
                        "turn_id": t.get("turn_id"),
                        "visual_slot_id": t.get("visual_slot_id"),
                        "callback_ref_slot_id": t.get("callback_ref_slot_id"),
                        "speaker": t.get("speaker"),
                        "text": t.get("text"),
                        "start_ms": t.get("start_ms"),
                    }
                    for t in turns
                ],
                "total_duration_ms": timings_doc.get("total_duration_ms"),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]

    if not force and manifest_path.is_file() and final_mp4.is_file():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if cached.get("schema_version") == 1 and cached.get("render_hash") == render_sig:
                _emit_progress(100, "Reused cached podcast video & plates.")
                return cached
        except Exception:
            pass

    # Resolve pillar metadata for cover roadmap, progress dots, and callback PiP titles
    raw_pillars = list(blueprint.get("pillars") or [])
    pillar_title_by_id: dict[str, str] = {}
    pillar_title_by_slot: dict[str, str] = {}
    for p in raw_pillars:
        pid = str(p.get("pillar_id") or "")
        ptitle = _clean_editorial_text(p.get("title") or p.get("headline") or pid)
        if pid:
            pillar_title_by_id[pid] = ptitle
        pslot = str(p.get("slide_slot_id") or "")
        if pslot:
            pillar_title_by_slot[pslot] = ptitle

    for sl in slides:
        sid = str(sl.get("slot_id") or "")
        pid = str(sl.get("pillar_id") or "")
        hl = _clean_editorial_text(sl.get("headline") or pid or sid)
        if sid and sid not in pillar_title_by_slot:
            pillar_title_by_slot[sid] = hl
        if pid and pid not in pillar_title_by_id:
            pillar_title_by_id[pid] = hl

    # Ordered progress-bar pillar sequence (Cover -> Pillars -> Recap)
    progress_pillars: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for sl in slides:
        pid = str(sl.get("pillar_id") or sl.get("slot_id") or "")
        if pid and pid not in seen_pids:
            seen_pids.add(pid)
            short_lbl = (
                "COVER"
                if pid.upper() == "COVER" or sl.get("slot_id") == "V00"
                else ("RECAP" if pid.upper() == "RECAP" or sl.get("slot_id") == "V_recap" else pid.upper())
            )
            progress_pillars.append(
                {
                    "pillar_id": pid,
                    "short_label": short_lbl,
                    "title": pillar_title_by_id.get(pid, short_lbl),
                    "slide_slot_id": str(sl.get("slot_id") or ""),
                }
            )

    cover_pillar_titles = [
        p["title"]
        for p in progress_pillars
        if p["short_label"] not in ("COVER", "RECAP")
    ]

    # 1. Vision-verified sharp keyframes for Cover (V00), keyframe_spotlight slides, AND per-turn sub-demo beats
    _emit_progress(10, f"Selecting & Vision-verifying crisp keyframes for {len(slides)} slides + turn beats...")
    slide_by_slot: dict[str, tuple[int, dict[str, Any]]] = {
        str(sl.get("slot_id") or f"V{i:02d}"): (i, sl) for i, sl in enumerate(slides)
    }

    # Build frame selection jobs: (job_key, target_t_s, out_jpg, topic_hint)
    vf_jobs: list[tuple[str, float, Path, str]] = []
    first_turn_t = 0.0
    first_turn_txt = ""
    for t in turns:
        ft = float(t.get("source_t_s") or 0.0)
        if ft > 5.0:
            first_turn_t = ft
            first_turn_txt = str(t.get("text") or "")
            break

    slide_base_ts: dict[str, float] = {}
    for idx, sl in enumerate(slides):
        slot_id = str(sl.get("slot_id") or f"V{idx:02d}")
        arch = str(sl.get("archetype") or "").strip().lower()
        is_cov = slot_id == "V00" or str(sl.get("pillar_id") or "").upper() == "COVER"
        hl = _clean_editorial_text(sl.get("headline") or "")
        sub = _clean_editorial_text(sl.get("subtitle") or "")
        buls = "; ".join(_clean_editorial_text(b) for b in (sl.get("bullets") or [])[:3])
        if is_cov:
            cov_t = float(sl.get("frame_ts") or 0.0) or first_turn_t
            if cov_t <= 0.0:
                for other_sl in slides[1:]:
                    if float(other_sl.get("frame_ts") or 0.0) > 5.0:
                        cov_t = float(other_sl["frame_ts"])
                        break
            if cov_t > 0.0:
                slide_base_ts[slot_id] = cov_t
                vf_jobs.append((
                    slot_id,
                    cov_t,
                    keyframes_dir / f"{slot_id}_hero.jpg",
                    f"Episode Cover: {hl}. Opening hook: {first_turn_txt[:180]}",
                ))
        elif arch == "keyframe_spotlight" and sl.get("frame_ts") is not None:
            fts = float(sl["frame_ts"])
            slide_base_ts[slot_id] = fts
            vf_jobs.append((
                slot_id,
                fts,
                keyframes_dir / f"{slot_id}_spotlight.jpg",
                f"{hl}. {sub}. {buls}",
            ))

    # Identify per-turn sub-demo beat cuts so visuals refresh when dialogue shifts to a new demo/topic
    turn_beat_key: dict[str, str] = {}  # turn_id -> vf_job_key
    last_beat_ts_by_slot: dict[str, float] = dict(slide_base_ts)
    last_beat_key_by_slot: dict[str, str] = {}
    beat_count = 0
    MAX_EXTRA_BEATS = 8
    for idx, turn in enumerate(turns):
        turn_id = str(turn.get("turn_id") or f"T{idx + 1:02d}")
        slot_id = str(turn.get("visual_slot_id") or "V00")
        pid_up = str(turn.get("pillar_id") or "").upper()
        if slot_id in ("V00", "V_recap") or pid_up in ("COVER", "RECAP"):
            continue
        t_src = float(turn.get("source_t_s") or 0.0)
        if t_src <= 5.0:
            continue
        prev_ts = last_beat_ts_by_slot.get(slot_id, 0.0)
        base_ts = slide_base_ts.get(slot_id, 0.0)
        # If turn shifted to a genuinely different demo (>= 45s from slide base and >= 30s from last beat)
        if abs(t_src - base_ts) >= 45.0 and abs(t_src - prev_ts) >= 30.0 and beat_count < MAX_EXTRA_BEATS:
            bkey = f"beat_{turn_id}"
            beat_count += 1
            sl_obj = slide_by_slot.get(slot_id, (0, {}))[1]
            hint = f"{_clean_editorial_text(sl_obj.get('headline') or '')} — Spoken now: {str(turn.get('text') or '')[:200]}"
            vf_jobs.append((bkey, t_src, keyframes_dir / f"{turn_id}_beat.jpg", hint))
            turn_beat_key[turn_id] = bkey
            last_beat_ts_by_slot[slot_id] = t_src
            last_beat_key_by_slot[slot_id] = bkey
        elif slot_id in last_beat_key_by_slot and abs(t_src - prev_ts) < 30.0:
            # Stay on the newly cut demo frame for follow-up turns on the same sub-demo
            turn_beat_key[turn_id] = last_beat_key_by_slot[slot_id]

    keyframe_uris: dict[str, str] = {}
    keyframe_ts_actual: dict[str, float] = {}

    def _run_vf_job(job: tuple[str, float, Path, str]) -> tuple[str, Path | None, float]:
        jkey, jts, jpath, jhint = job
        got_p, actual_ts = _select_best_verified_frame(
            video_path,
            jts,
            jpath,
            session_dir=sdir,
            topic_hint=jhint,
            use_vision=True,
        )
        return jkey, got_p, actual_ts

    if vf_jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(contextvars.copy_context().run, _run_vf_job, j) for j in vf_jobs]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    jkey, got_p, actual_ts = fut.result()
                    if got_p is not None and got_p.is_file():
                        keyframe_uris[jkey] = _file_to_data_uri(got_p, mime="image/jpeg")
                        keyframe_ts_actual[jkey] = actual_ts
                except Exception as exc:
                    logger.debug("Frame verification worker error: %s", exc)

    # Pick 3 visual highlights across early/mid/late pillars for V_recap visual gallery
    substantive_kfs: list[tuple[str, str]] = []
    for sl in slides:
        sid = str(sl.get("slot_id") or "")
        pid_up = str(sl.get("pillar_id") or "").upper()
        if sid in ("V00", "V_recap") or pid_up in ("COVER", "RECAP"):
            continue
        if sid in keyframe_uris:
            substantive_kfs.append((_clean_editorial_text(sl.get("headline") or sid), keyframe_uris[sid]))
    recap_highlights: list[tuple[str, str]] = []
    if len(substantive_kfs) <= 3:
        recap_highlights = substantive_kfs
    else:
        picks = [0, len(substantive_kfs) // 2, len(substantive_kfs) - 1]
        recap_highlights = [substantive_kfs[i] for i in picks]

    # 2 & 3. Render base slides, per-beat variant slides, AND per-turn 1920x1080 plates in ONE warm Chromium session
    slide_jobs: list[tuple[str, Path]] = []
    slide_png_by_slot: dict[str, Path] = {}
    slides_manifest: list[dict[str, Any]] = []

    for idx, sl in enumerate(slides):
        slot_id = str(sl.get("slot_id") or f"V{idx:02d}")
        out_png = slides_dir / f"{slot_id}.png"
        slide_png_by_slot[slot_id] = out_png
        kf_ts_lbl = _format_mmss_badge(keyframe_ts_actual[slot_id]) if slot_id in keyframe_ts_actual else None
        slide_html = build_slide_html(
            sl,
            style_tokens,
            slide_index=idx,
            total_slides=len(slides),
            video_title=video_title,
            pillars_preview=cover_pillar_titles,
            keyframe_data_uri=keyframe_uris.get(slot_id),
            keyframe_ts_label=kf_ts_lbl,
            recap_highlights=recap_highlights if (slot_id == "V_recap" or str(sl.get("pillar_id") or "").upper() == "RECAP") else None,
        )
        slide_jobs.append((slide_html, out_png))
        slides_manifest.append(
            {
                "slot_id": slot_id,
                "pillar_id": str(sl.get("pillar_id") or ""),
                "archetype": str(sl.get("archetype") or "concept_slide"),
                "headline": _clean_editorial_text(sl.get("headline") or ""),
                "png_path": str(out_png),
            }
        )

    # Also build beat-cut base slide PNGs for sub-demo turns
    beat_slide_png_by_key: dict[str, Path] = {}
    for bkey in sorted(set(turn_beat_key.values())):
        if bkey not in keyframe_uris:
            continue
        # Find the first turn using this beat key to get its parent slide
        parent_slot = "V01"
        for t in turns:
            tid = str(t.get("turn_id") or "")
            if turn_beat_key.get(tid) == bkey:
                parent_slot = str(t.get("visual_slot_id") or "V01")
                break
        s_idx, parent_sl = slide_by_slot.get(parent_slot, (1, slides[min(1, len(slides) - 1)]))
        beat_sl = dict(parent_sl)
        beat_sl["archetype"] = "keyframe_spotlight"
        beat_png = slides_dir / f"{bkey}.png"
        beat_slide_png_by_key[bkey] = beat_png
        kf_ts_lbl = _format_mmss_badge(keyframe_ts_actual[bkey]) if bkey in keyframe_ts_actual else None
        beat_html = build_slide_html(
            beat_sl,
            style_tokens,
            slide_index=s_idx,
            total_slides=len(slides),
            video_title=video_title,
            pillars_preview=cover_pillar_titles,
            keyframe_data_uri=keyframe_uris[bkey],
            keyframe_ts_label=kf_ts_lbl,
        )
        slide_jobs.append((beat_html, beat_png))

    plate_paths: list[Path] = []
    turns_manifest: list[dict[str, Any]] = []

    from playwright.sync_api import sync_playwright

    _emit_progress(25, f"Rendering {len(slide_jobs)} base/beat slides + {len(turns)} turn plates in one Chromium batch...")
    with sync_playwright() as pw:
        browser = _launch_chromium(pw)
        try:
            context = browser.new_context(
                viewport={"width": CANVAS_W, "height": CANVAS_H},
                device_scale_factor=1,
            )
            page = context.new_page()

            def _screenshot_html(html_str: str, out_png: Path) -> None:
                out_png.parent.mkdir(parents=True, exist_ok=True)
                page.set_content(html_str, wait_until="load", timeout=30_000)
                try:
                    page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
                except Exception:
                    pass
                tmp_png = out_png.with_suffix(".tmp.png")
                page.screenshot(path=str(tmp_png), type="png", full_page=False)
                os.replace(tmp_png, out_png)

            for html_str, out_png in slide_jobs:
                _screenshot_html(html_str, out_png)

            slide_uri_by_slot: dict[str, str] = {
                slot_id: _file_to_data_uri(png_p, mime="image/png")
                for slot_id, png_p in slide_png_by_slot.items()
                if png_p.is_file()
            }
            beat_uri_by_key: dict[str, str] = {
                bkey: _file_to_data_uri(png_p, mime="image/png")
                for bkey, png_p in beat_slide_png_by_key.items()
                if png_p.is_file()
            }
            fallback_slot_id = str(slides[0].get("slot_id") or "V00")
            fallback_slide_uri = slide_uri_by_slot.get(fallback_slot_id) or next(iter(slide_uri_by_slot.values()))

            _emit_progress(45, f"Baking {len(turns)} per-turn 1920x1080 plates (HUD + Callback PiP)...")
            for idx, turn in enumerate(turns):
                turn_id = str(turn.get("turn_id") or f"T{idx + 1:02d}")
                slot_id = str(turn.get("visual_slot_id") or fallback_slot_id)
                bkey = turn_beat_key.get(turn_id)
                base_uri = (
                    beat_uri_by_key.get(bkey)
                    if (bkey and bkey in beat_uri_by_key)
                    else slide_uri_by_slot.get(slot_id, fallback_slide_uri)
                )

                cb_slot_id = turn.get("callback_ref_slot_id")
                cb_uri: str | None = None
                cb_title: str | None = None
                if cb_slot_id and str(cb_slot_id) in slide_uri_by_slot and str(cb_slot_id) != slot_id:
                    # Prefer clean hero keyframe photo over miniaturized text slide for crisp readable PiP
                    cb_uri = keyframe_uris.get(str(cb_slot_id)) or slide_uri_by_slot[str(cb_slot_id)]
                    cb_pid = str(turn.get("callback_ref_pillar_id") or "")
                    cb_title = (
                        pillar_title_by_id.get(cb_pid)
                        or pillar_title_by_slot.get(str(cb_slot_id))
                        or cb_pid
                        or str(cb_slot_id)
                    )

                plate_html = build_turn_plate_html(
                    base_uri,
                    turn,
                    hosts=hosts,
                    pillars=progress_pillars,
                    style_tokens=style_tokens,
                    callback_slide_data_uri=cb_uri,
                    callback_pillar_title=cb_title,
                    turn_index=idx,
                    total_turns=len(turns),
                )
                plate_png = plates_dir / f"{turn_id}.png"
                _screenshot_html(plate_html, plate_png)
                plate_paths.append(plate_png)

                t_entry = dict(turn)
                t_entry["plate_path"] = str(plate_png)
                t_entry["has_callback_pip"] = bool(cb_uri is not None)
                turns_manifest.append(t_entry)

            context.close()
        finally:
            browser.close()

    # 4. Write exact concat.txt and assemble final.mp4 via FFmpeg
    _emit_progress(76, "Assembling zero-drift 1080p MP4 via FFmpeg concat demuxer...")
    mp3_probe = probe_media(mp3_path)
    audio_dur_s = (
        mp3_probe["audio_duration_s"]
        or mp3_probe["format_duration_s"]
        or (float(timings_doc.get("total_duration_ms", 0)) / 1000.0)
    )
    _build_concat_file(turns, plate_paths, audio_dur_s, concat_path)
    encoder_used = _assemble_mp4_concat(
        out_path,
        concat_path,
        mp3_path,
        vtt_path,
        final_mp4,
        audio_duration_s=audio_dur_s,
    )

    # 5. Probe final.mp4 to verify resolution & A/V sync
    _emit_progress(92, "Verifying 1920x1080 resolution & A/V sync via ffprobe...")
    video_probe = probe_media(final_mp4)

    # Compute pillar start_ms / end_ms spans for interactive player scrubbing
    pillar_spans: list[dict[str, Any]] = []
    for p in progress_pillars:
        pid = p["pillar_id"]
        pslot = p["slide_slot_id"]
        matching = [
            t
            for t in turns
            if str(t.get("pillar_id") or "") == pid or str(t.get("visual_slot_id") or "") == pslot
        ]
        p_start = int(matching[0].get("start_ms", 0)) if matching else 0
        p_end = int(matching[-1].get("end_ms", p_start)) if matching else p_start
        pillar_spans.append(
            {
                "pillar_id": pid,
                "short_label": p["short_label"],
                "title": p["title"],
                "slide_slot_id": pslot,
                "start_ms": p_start,
                "end_ms": p_end,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "render_hash": render_sig,
        "video_title": video_title,
        "style_name": style_tokens["style_name"],
        "is_dark": style_tokens["is_dark"],
        "hosts": hosts,
        "provider_used": timings_doc.get("provider_used", ""),
        "voices": timings_doc.get("voices", {}),
        "total_duration_ms": int(timings_doc.get("total_duration_ms") or round(audio_dur_s * 1000.0)),
        "waveform_peaks": timings_doc.get("waveform_peaks") or [],
        "mp4_path": str(final_mp4),
        "mp3_path": str(mp3_path),
        "vtt_path": str(vtt_path) if vtt_path.is_file() else "",
        "concat_path": str(concat_path),
        "video_encoder": encoder_used,
        "video_probe": video_probe,
        "pillars": pillar_spans,
        "slides": slides_manifest,
        "turns": turns_manifest,
    }

    _atomic_write_json(manifest_path, manifest)
    _emit_progress(
        100,
        f"Rendered final.mp4 ({video_probe['width']}x{video_probe['height']}, "
        f"sync drift {video_probe['av_sync_drift_ms']:.1f}ms via {encoder_used}).",
    )
    return manifest
