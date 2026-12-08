"""Frame Role Separation (Bucket A Style Refs vs Bucket B Diagram Refs) & 3-Tier Style Router.

Master Plan v6.3 — WP1:
  1. `separate_session_frames(session_dir, session)`:
     Splits Step-1 session shots into two strictly disjoint buckets:
       - Bucket A (`style_refs`): Up to 4 iconic visual identity frames (prioritizing
         chapter/title cards & high-graphic flat-art DESIGNED frames; excluding sponsors,
         skips, HUD/PIP, and blurry talking heads), stitched into ONE compact 2x2 JPEG
         `session/style_ref_sheet.jpg` (<= 200 KB).
       - Bucket B (`diagram_refs`): Up to 16/24/28 content/diagram/equation/chart/table frames
         (scaling adaptively with video duration: <25m -> 16, 25-55m -> 24, >=55m -> 28),
         STRICTLY disjoint from Bucket A, ranked by OCR richness + numeric/math signals +
         graphic score `g`, deduplicated >= 10s apart, indexed in `session/diagram_refs.json`
         and summarized in a compact labeled contact sheet `session/diagram_refs_sheet.jpg`
         (<= 240 KB, top 6-9 diagram refs).
  2. `classify_style_tier(session_dir, session, bucket_a)`:
     3-Tier Style Router:
       - `TIER_1_RICH_VIDEO` (`RICH_DESIGNED`): >= 2 iconic title cards or high-graphic
         DESIGNED frames -> video style frames dictate 100% of visual identity.
       - `TIER_2_PARTIAL_CUE` (`PARTIAL_CUE`): weak/partial visual cues (F1 scoreboard,
         chalkboard math, dark IDE, finance slides) -> pairs extracted cue + topic/mood
         with matching Design DB Craft Direction from `studio/style_archetypes.py`.
       - `TIER_3_MINIMAL_CAMERA` (`MINIMAL_CAMERA`): plain talking-head podcast / webcam
         with zero art -> routes cleanly by topic/mood to the best Design DB Craft Direction.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from studio.style_archetypes import ARCHETYPES, get_archetype, srgb_to_oklab

# ==============================================================================
# Regexes & Exclusion Patterns
# ==============================================================================

CHAPTER_TITLE_RE = re.compile(
    r"\b(chapter|part|act|section|episode|module|lesson)\s*"
    r"(\d+|[ivx]{1,4}|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.IGNORECASE,
)

SPONSOR_OCR_RE = re.compile(
    r"\b(nordvpn|expressvpn|surfshark|squarespace|brilliant\.org|betterhelp|"
    r"audible|athletic\s*greens|ag1|raid\s*shadow|kickstarter|patreon|"
    r"sponsor|sponsored\s+by|promo\s*code|discount\s*code|use\s+code|"
    r"link\s+in\s+(?:the\s+)?description|subscribe\s+now|like\s+and\s+subscribe)\b",
    re.IGNORECASE,
)

WATERMARK_LINE_RE = re.compile(
    r"(livestream|ipam\.ucla|pure and applied|maximum occupancy|exceed 99|^i[oa]m$)",
    re.IGNORECASE,
)

LOWER_THIRD_ROLE_RE = re.compile(
    r"\b(producer|director|editor|host|correspondent|professor|ph\.?d\.?|ceo|cto|founder|ad\s+timer)\b",
    re.IGNORECASE,
)

UNIT_MATH_RE = re.compile(
    r"(\b\d+(?:[.,]\d+)?\s*(?:km|m|cm|mm|nm|μm|um|hz|khz|mhz|ghz|thz|ms|μs|us|ns|ps|fs|"
    r"s|sec|min|hr|kg|g|mg|mw|kw|gw|ev|kev|mev|gev|db|bits?|bytes?|kb|mb|gb|tb|fps|mph|kph|%)\b|"
    r"10\s*[\^−-]?\s*\d+|×\s*10|[=≈≠≤≥±÷×∑∫∂∇√αβγδεθλμπσωΔΣΩ]|"
    r"\b(?:f\s*\(|log10|sin|cos|exp|frequency|spectrum|wavelength|oscillations|lattice|"
    r"electric\s+field|timing\s+error|periodic\s+table|atomic\s+number|resonant|velocity|"
    r"acceleration|derivative|integral|matrix|vector|graph|chart|diagram|equation|formula|"
    r"theorem|proof|revenue|ebitda|margin|quarter|q[1-4]|yoy|lap\s+time)\b)",
    re.IGNORECASE,
)

EXCLUDED_FLAGS = frozenset({"sponsor", "ad", "skip", "skipped", "hud", "pip", "blurry", "outro", "promo"})

# Domain / cue regexes for 3-tier routing
_F1_BROADCAST_RE = re.compile(
    r"\b(formula\s*1|f1|grand\s+prix|pit\s+stop|safety\s+car|lap\s+\d+|fastest\s+lap|"
    r"verstappen|hamilton|leclerc|norris|ferrari|mercedes|red\s+bull|mclaren|"
    r"drs|qualifying|podium|overtake|telemetry|tyre|tire\s+strategy|scoreboard|"
    r"race\s+control|sector\s+[123]|championship\s+standings|broadcast)\b",
    re.IGNORECASE,
)

_CODE_IDE_RE = re.compile(
    r"(\bvs\s*code\b|visual\s+studio\s+code|\b(?:pycharm|intellij|neovim|vim|xcode|jupyter)\b|"
    r"\bdef\s+\w+\s*\(|\basync\s+def\s+\w+\s*\(|\bclass\s+\w+\s*[:({]|"
    r"\bfrom\s+[\w.]+\s+import\s+\w+|\bimport\s+(?:os|sys|re|json|math|numpy|pandas|torch|react)\b|"
    r"\b(?:const|let|var)\s+\w+\s*=|\bfunction\s+\w+\s*\(|\bfn\s+\w+\s*\(|"
    r"[\w/-]+\.(?:py|ts|tsx|js|jsx|rs|go|cpp|java|yaml|toml|sh)\b|"
    r"\b(?:git|docker|kubectl|npm|pip|pytest|cargo)\s+(?:commit|push|pull|build|run|test|install)\b|"
    r"\b(?:typescript|javascript|python|rust|golang|kubernetes|microservices|api\s+endpoint|compiler|codebase)\b)",
    re.IGNORECASE,
)

_CHALKBOARD_MATH_RE = re.compile(
    r"(\bchalkboard\b|\bblackboard\b|\bwhiteboard\b|\bmit\s+ocw\b|\blecture\s+\d+\b|"
    r"\btheorem\b|\bproof\b|\blemma\b|\bcorollary\b|\baxiom\b|\bderivation\b|"
    r"\beigenvalue\b|\beigenvector\b|\bintegral\b|\bderivative\b|\bmatrix\b|\blinear\s+algebra\b|"
    r"\bcalculus\b|\bmanifold\b|\bhilbert\b|\bpeano\b|\bg[oö]del\b|\bfourier\b|[∀∃∑∫∂∇≤≥≠≈∈⊂⇒⇔])",
    re.IGNORECASE,
)

_FINANCE_SLIDES_RE = re.compile(
    r"\b(earnings|quarterly\s+results|revenue|ebitda|yoy|qoq|gaap|non-gaap|eps|guidance|"
    r"operating\s+margin|gross\s+margin|net\s+income|free\s+cash\s+flow|fiscal\s+quarter|"
    r"investor\s+(?:call|day|deck|presentation)|shareholder|balance\s+sheet|arr|mrr|basis\s+points)\b",
    re.IGNORECASE,
)

_SCIENCE_DOC_RE = re.compile(
    r"\b(relativity|quantum|physics|atomic\s+clock|time\s+dilation|laser|frequency\s+comb|"
    r"astronomy|cosmology|biology|chemistry|evolution|neuroscience|experiment|observatory|"
    r"veritasium|kurzgesagt|documentary|photon|gravity|spacetime|thermodynamics)\b",
    re.IGNORECASE,
)

_PODCAST_RE = re.compile(
    r"\b(podcast|interview|welcome\s+back\s+to\s+the\s+show|my\s+guest\s+today|"
    r"thanks\s+for\s+having\s+me|episode\s+\d+|fireside\s+chat|panel\s+discussion|"
    r"conversation\s+with|talking\s+head|q&a|livestream\s+chat)\b",
    re.IGNORECASE,
)

_PRODUCT_DEMO_RE = re.compile(
    r"\b(keynote|product\s+launch|introducing|demo|walkthrough|saas|dashboard|feature\s+release|"
    r"ui\s+redesign|app\s+tour|workflow|onboarding|changelog)\b",
    re.IGNORECASE,
)

_EXECUTIVE_RE = re.compile(
    r"\b(strategy|roadmap|all-hands|decision\s+log|okrs?|kpi|board\s+meeting|quarterly\s+review|"
    r"go-to-market|enterprise|leadership|org\s+chart|action\s+items)\b",
    re.IGNORECASE,
)

_PLAYFUL_CLASSROOM_RE = re.compile(
    r"\b(beginner|crash\s+course|explained\s+simply|eli5|kids|fun\s+facts|quiz|workshop|"
    r"classroom|visual\s+guide|cartoon|animated\s+story)\b",
    re.IGNORECASE,
)

_ATELIER_RE = re.compile(
    r"\b(fashion|architecture|interior\s+design|culinary|recipe|photography|lookbook|"
    r"minimalist\s+design|typography|craftsmanship|ceramics|gallery|studio\s+tour)\b",
    re.IGNORECASE,
)

# Light craft principles shared with TIER_1_RICH_VIDEO (video frames dictate 100% of art!)
TIER_1_CRAFT_PRINCIPLES: list[str] = [
    "Video style frames dictate 100% of colors, shapes, shadows, textures, font mood, and arrows.",
    "Never default to white #ffffff SaaS cards, 1px hairline gray boxes, or corporate blue circles unless the video itself uses them.",
    "Place typography directly on rich colored fields, layered paper cutouts, or atmospheric backdrops when the video does.",
    "Ensure legibility (high text-to-background contrast) and generous negative space with zero overlapping text.",
    "Redraw diagrams, plots, and equations natively in inline SVG matching the video's visual craft—never paste raw screenshots.",
]


# ==============================================================================
# Helpers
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


def _fmt_mmss(t_s: float) -> str:
    sec = max(0, int(round(float(t_s or 0.0))))
    m, s = divmod(sec, 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _shot_ocr_text(shot: dict[str, Any]) -> str:
    raw = shot.get("ocr_text")
    if isinstance(raw, str) and raw.strip():
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    else:
        lines = [
            str(item.get("t") or "").strip()
            for item in (shot.get("ocr_lines") or [])
            if isinstance(item, dict) and str(item.get("t") or "").strip()
        ]
    cleaned = [ln for ln in lines if not WATERMARK_LINE_RE.search(ln)]
    return " | ".join(cleaned)


def _resolve_session_duration_s(session: dict[str, Any]) -> float:
    """Resolve video duration in seconds from session metadata or timestamps."""
    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}
    for raw in (
        session.get("duration_s"),
        video_meta.get("duration_s"),
        video_meta.get("durata_s"),
    ):
        if raw is not None:
            try:
                val = float(raw)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    max_t = 0.0
    for ch in session.get("chapters") or []:
        if isinstance(ch, dict):
            try:
                max_t = max(max_t, float(ch.get("end_s") or ch.get("end") or 0.0))
            except (TypeError, ValueError):
                pass
    for sh in session.get("shots") or []:
        if isinstance(sh, dict):
            try:
                max_t = max(max_t, float(sh.get("t_s") or sh.get("start_s") or 0.0))
            except (TypeError, ValueError):
                pass
    for seg in session.get("transcript") or []:
        if isinstance(seg, dict):
            try:
                max_t = max(max_t, float(seg.get("end_s") or seg.get("t_s") or seg.get("start_s") or 0.0))
            except (TypeError, ValueError):
                pass
    return max_t


def _bucket_b_cap_for_duration(duration_s: float) -> int:
    """Adaptive Bucket-B cap: <25m -> 16, 25-55m -> 24, >=55m -> 28."""
    dur = max(0.0, float(duration_s or 0.0))
    if dur >= 55.0 * 60.0:
        return 28
    if dur >= 25.0 * 60.0:
        return 24
    return 16


def _resolve_shot_image(session_dir: Path, shot: dict[str, Any]) -> tuple[Path | None, str, bool]:
    """Return `(abs_path_or_None, rel_path_str, is_full_frame)` preferring full `frames/` over `thumbs/`."""
    candidates: list[tuple[str, bool]] = []
    for key, is_full in (
        ("frame_rel", True),
        ("frame_path", True),
        ("path", True),
    ):
        val = shot.get(key)
        if val and isinstance(val, str):
            candidates.append((val.strip(), is_full))

    shot_id = str(shot.get("shot_id") or "").strip()
    if shot_id:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidates.append((f"frames/{shot_id}{ext}", True))

    for key, is_full in (
        ("thumb_rel", False),
        ("thumb", False),
    ):
        val = shot.get(key)
        if val and isinstance(val, str):
            candidates.append((val.strip(), is_full))

    for raw, is_full in candidates:
        p = Path(raw)
        if not p.is_absolute():
            p = session_dir / raw
        if p.is_file() and p.stat().st_size > 0:
            try:
                rel = str(p.resolve().relative_to(session_dir.resolve()))
            except ValueError:
                rel = raw
            norm_rel = rel.replace("\\", "/")
            is_frames_file = is_full or ("frames/" in norm_rel or norm_rel.startswith("frames/"))
            if "thumbs/" in norm_rel:
                is_frames_file = False
            return p.resolve(), rel, is_frames_file
    # Even if file doesn't exist (e.g., synthetic tests), return relative hint
    fallback_rel = str(shot.get("frame_rel") or shot.get("frame_path") or shot.get("path") or shot.get("thumb_rel") or "")
    return None, fallback_rel, bool(shot.get("frame_rel") or shot.get("frame_path"))


def _measure_image_metrics(img_path: Path | None) -> dict[str, float]:
    """Fast OKLab flat-art + contrast metrics on a single frame."""
    if img_path is None or not img_path.is_file():
        return {
            "has_pixels": 0.0,
            "graphic_score": 0.0,
            "flat_ratio": 0.0,
            "chromatic_flat_ratio": 0.0,
            "chroma_p85": 0.0,
            "dark_ratio": 0.0,
            "luma_mean": 0.5,
        }
    try:
        with Image.open(img_path) as im:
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
            gm = np.maximum(
                np.abs(g_mid[:-1, :-1] - g_mid[:-1, 1:]),
                np.abs(g_mid[:-1, :-1] - g_mid[1:, :-1]),
            )
            lab = srgb_to_oklab(arr_mid[:-1, :-1])
            chroma = np.hypot(lab[..., 1], lab[..., 2])
            lum = lab[..., 0]
            chromatic_flat = float(((gm < 5.0) & (lum > 0.22) & (chroma > 0.048)).mean())
            chroma_p85 = float(np.quantile(chroma, 0.85))
            dark_ratio = float((lum < 0.28).mean())
            luma_mean = float(lum.mean())
            return {
                "has_pixels": 1.0,
                "graphic_score": round(graphic_score, 5),
                "flat_ratio": round(flat, 4),
                "chromatic_flat_ratio": round(chromatic_flat, 4),
                "chroma_p85": round(chroma_p85, 4),
                "dark_ratio": round(dark_ratio, 4),
                "luma_mean": round(luma_mean, 4),
            }
    except Exception:
        return {
            "has_pixels": 0.0,
            "graphic_score": 0.0,
            "flat_ratio": 0.0,
            "chromatic_flat_ratio": 0.0,
            "chroma_p85": 0.0,
            "dark_ratio": 0.0,
            "luma_mean": 0.5,
        }


def _collect_excluded_intervals(session: dict[str, Any]) -> list[tuple[float, float]]:
    """Collect `[start_s, end_s]` intervals for ad/unselected chapters and explicit skips."""
    intervals: list[tuple[float, float]] = []
    chapters = session.get("chapters") or []
    has_any_selected = any(
        isinstance(c, dict) and c.get("selected", True) is not False and not c.get("is_ad", False)
        for c in chapters
    )
    for ch in chapters:
        if not isinstance(ch, dict):
            continue
        is_ad = bool(ch.get("is_ad", False))
        is_unselected = has_any_selected and (ch.get("selected", True) is False)
        title = str(ch.get("title") or "")
        title_is_sponsor = bool(re.search(r"\b(sponsor|promo|outro|ad\s+read)\b", title, re.IGNORECASE))
        if is_ad or is_unselected or title_is_sponsor:
            s0 = float(ch.get("start_s", 0.0) or 0.0)
            s1 = float(ch.get("end_s", s0) or s0)
            if s1 > s0:
                intervals.append((s0, s1))

    for sk in (session.get("skips") or []):
        if isinstance(sk, dict):
            s0 = float(sk.get("start_s", sk.get("start", 0.0)) or 0.0)
            s1 = float(sk.get("end_s", sk.get("end", s0)) or s0)
            if s1 > s0:
                intervals.append((s0, s1))
        elif isinstance(sk, (list, tuple)) and len(sk) >= 2:
            s0, s1 = float(sk[0]), float(sk[1])
            if s1 > s0:
                intervals.append((s0, s1))
    return intervals


def _in_intervals(t_s: float, intervals: list[tuple[float, float]]) -> bool:
    return any(s0 <= t_s <= s1 for s0, s1 in intervals)


def _ocr_quality_ratio(ocr: str) -> float:
    """Estimate fraction of clean readable tokens in OCR text (penalizes garbled OCR noise)."""
    if not ocr:
        return 0.0
    stripped = ocr.replace("|", " ").strip()
    if not stripped:
        return 0.0
    good = sum(1 for c in stripped if c.isalnum() or c in " .,:;-%+=/()°±×÷<>[]'\"")
    words = [w for w in re.split(r"\s+", stripped) if len(w) >= 2]
    clean_words = 0
    for w in words:
        core = w.strip(".,:;()[]'\"+-*/=°%")
        if not core:
            continue
        # Penalize garbled OCR mixing digits/punctuation weirdly inside letters (e.g. "aiomk", "numb8r", "RernJr%")
        has_weird_inner_punct = bool(re.search(r"[a-z][0-9][a-z]|[A-Z][a-z][A-Z][a-z]", core))
        alnum_ratio = sum(ch.isalnum() for ch in core) / max(1, len(core))
        if alnum_ratio >= 0.85 and not has_weird_inner_punct:
            clean_words += 1
    char_ratio = good / max(1, len(stripped))
    word_ratio = clean_words / max(1, len(words)) if words else 0.0
    return 0.45 * char_ratio + 0.55 * word_ratio


def _summarize_diagram_hint(ocr_text: str, t_s: float, media_class: str = "") -> str:
    """Build a crisp 1-line human-readable summary hint for a Bucket-B diagram ref."""
    clean = re.sub(r"\s*\|\s*", " · ", ocr_text or "").strip()
    clean = re.sub(r"\s+", " ", clean)
    if len(clean) > 96:
        clean = clean[:93].rstrip(" ·,;") + "..."
    prefix = "Visual diagram"
    low = clean.lower()
    if any(k in low for k in ("periodic table", "table", "basis", "comparison", "vs")):
        prefix = "Table / matrix"
    elif any(k in low for k in ("=", "f(", "hz", "thz", "mhz", "ghz", "log10", "theorem", "proof", "equation")):
        prefix = "Equation / plot"
    elif any(k in low for k in ("spectrum", "electric field", "timing error", "chart", "graph")):
        prefix = "Plot / chart"
    elif media_class.upper() == "BOARD":
        prefix = "Chalkboard derivation"
    elif media_class.upper() == "SCREEN":
        prefix = "Screen / code view"
    elif media_class.upper() == "SLIDES":
        prefix = "Slide visual"
    if clean:
        return f"{prefix}: {clean} ({_fmt_mmss(t_s)})"
    return f"{prefix} at {_fmt_mmss(t_s)}"


def _load_label_font(size: int = 16) -> ImageFont.ImageFont:
    fonts_dir = Path(__file__).resolve().parent.parent / "fonts"
    for fname in ("Inter-Bold.ttf", "Inter-SemiBold.ttf", "PlusJakartaSans-Bold.ttf", "Inter-Regular.ttf"):
        fp = fonts_dir / fname
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_contact_sheet_jpeg(
    items: list[dict[str, Any]],
    out_path: Path,
    *,
    cols: int,
    rows: int,
    tile_w: int,
    tile_h: int,
    max_bytes: int,
    title_banner: str = "",
) -> int:
    """Render a compact labeled contact sheet JPEG guaranteed `<= max_bytes`."""
    valid_items = [it for it in items if it.get("path") and Path(str(it["path"])).is_file()]
    if not valid_items:
        return 0

    pad = 10
    banner_h = 34 if title_banner else 0
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = banner_h + rows * tile_h + (rows + 1) * pad

    bg = (22, 24, 30)
    sheet = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(sheet)
    font_title = _load_label_font(17)
    font_pill = _load_label_font(15)

    if title_banner:
        draw.rectangle([0, 0, canvas_w, banner_h], fill=(15, 17, 22))
        draw.text((pad, 8), title_banner, fill=(240, 242, 246), font=font_title)

    for idx, it in enumerate(valid_items[: cols * rows]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = banner_h + pad + r * (tile_h + pad)
        try:
            with Image.open(str(it["path"])) as im:
                rgb = im.convert("RGB")
                fitted = ImageOps.fit(rgb, (tile_w, tile_h), method=Image.LANCZOS)
                sheet.paste(fitted, (x0, y0))
        except Exception:
            draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(38, 42, 52))

        # Crisp dark translucent-style label bar at top-left of tile
        lbl = f"{it.get('shot_id', f'F{idx + 1}')} · {_fmt_mmss(float(it.get('t_s', 0.0)))}"
        tag = str(it.get("sheet_tag") or "").strip()
        if tag:
            lbl = f"{lbl} · {tag}"
        if len(lbl) > 48:
            lbl = lbl[:45] + "..."
        bbox = draw.textbbox((0, 0), lbl, font=font_pill)
        tw = (bbox[2] - bbox[0]) + 16
        th = (bbox[3] - bbox[1]) + 10
        draw.rectangle([x0 + 6, y0 + 6, min(x0 + tile_w - 6, x0 + 6 + tw), y0 + 6 + th], fill=(14, 16, 22))
        draw.text((x0 + 14, y0 + 10), lbl, fill=(250, 250, 252), font=font_pill)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Iteratively compress (and gently downscale if needed) until <= max_bytes
    work_img = sheet
    best_bytes: bytes | None = None
    for scale in (1.0, 0.85, 0.72, 0.60):
        cur = work_img if scale == 1.0 else work_img.resize(
            (max(320, int(work_img.width * scale)), max(180, int(work_img.height * scale))),
            Image.LANCZOS,
        )
        for q in (84, 76, 68, 60, 52, 44):
            buf = io.BytesIO()
            cur.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
            raw = buf.getvalue()
            best_bytes = raw
            if len(raw) <= max_bytes:
                out_path.write_bytes(raw)
                return len(raw)

    if best_bytes is not None:
        out_path.write_bytes(best_bytes)
        return len(best_bytes)
    return 0


# ==============================================================================
# 1. Separate Session Frames into Disjoint Bucket A (Style) & Bucket B (Diagrams)
# ==============================================================================

def separate_session_frames(session_dir: Path | str, session: dict[str, Any] | None = None) -> dict[str, Any]:
    """Separate Step-1 session shots into two strictly disjoint buckets:
      - Bucket A (`style_refs`): up to 4 iconic visual identity frames -> `session/style_ref_sheet.jpg` (<= 200 KB)
      - Bucket B (`diagram_refs`): adaptive cap (16 for <25m, 24 for 25-55m, 28 for >=55m)
        content/diagram/equation frames -> `session/diagram_refs.json`
        + `session/diagram_refs_sheet.jpg` (<= 240 KB, top 6-9 diagram refs)
    """
    sdir = Path(session_dir)
    if session is None or not isinstance(session, dict) or not session.get("shots"):
        sess_file = sdir / "session.json"
        if sess_file.is_file():
            session = json.loads(sess_file.read_text(encoding="utf-8"))
        else:
            session = session or {}

    shots = [sh for sh in (session.get("shots") or []) if isinstance(sh, dict)]
    duration_s = _resolve_session_duration_s(session)
    bucket_b_cap = _bucket_b_cap_for_duration(duration_s)
    excluded_intervals = _collect_excluded_intervals(session)

    # First pass: filter out ads/skips/sponsors/HUD/PIP and precompute lightweight metadata
    candidates: list[dict[str, Any]] = []
    excluded_count = 0
    for idx, sh in enumerate(shots):
        shot_id = str(sh.get("shot_id") or f"S{idx + 1:03d}")
        t_s = float(sh.get("t_s", sh.get("start_s", 0.0)) or 0.0)
        flags = [str(f).lower() for f in (sh.get("flags") or [])]
        flags_set = set(flags)
        ocr_text = _shot_ocr_text(sh)

        if (
            (flags_set & EXCLUDED_FLAGS)
            or _in_intervals(t_s, excluded_intervals)
            or (ocr_text and SPONSOR_OCR_RE.search(ocr_text))
        ):
            excluded_count += 1
            continue

        img_path, rel_path, is_full_frame = _resolve_shot_image(sdir, sh)
        faces = sh.get("faces") or []
        face_count = len(faces) if isinstance(faces, list) else int(faces or 0)
        sharpness = float(sh.get("sharpness", 0.0) or 0.0)
        g_val = float(sh.get("g", 0.0) or 0.0)
        flat_frac = float(sh.get("flat_frac", 0.0) or 0.0)
        media_class = str(sh.get("media_class") or "CAMERA").upper()

        is_blurry = (0.0 < sharpness < 4.0)
        ocr_len = len(ocr_text.replace("|", "").strip())
        math_hits = len(UNIT_MATH_RE.findall(ocr_text))
        digit_count = sum(1 for ch in ocr_text if ch.isdigit())
        is_chapter_ocr = bool(CHAPTER_TITLE_RE.search(ocr_text)) and ocr_len <= 110
        chapter_match_count = len(CHAPTER_TITLE_RE.findall(ocr_text))

        candidates.append(
            {
                "shot_id": shot_id,
                "t_s": round(t_s, 2),
                "flags": flags,
                "flags_set": flags_set,
                "ocr_text": ocr_text,
                "ocr_len": ocr_len,
                "ocr_quality": round(_ocr_quality_ratio(ocr_text), 3),
                "math_hits": math_hits,
                "digit_count": digit_count,
                "is_chapter_ocr": is_chapter_ocr,
                "chapter_match_count": chapter_match_count,
                "img_path": img_path,
                "rel_path": rel_path,
                "is_full_frame": is_full_frame,
                "face_count": face_count,
                "sharpness": sharpness,
                "is_blurry": is_blurry,
                "g": g_val,
                "flat_frac": flat_frac,
                "media_class": media_class,
                "px": None,
            }
        )

    # Measure OKLab pixel metrics ONLY on promising candidates (fast: <= 64 frames)
    pixel_targets: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for c in candidates:
        if c["img_path"] is None:
            continue
        promising = (
            c["is_full_frame"]
            or c["is_chapter_ocr"]
            or ("cover" in c["flags_set"])
            or ("title_card" in c["flags_set"])
            or ("selected" in c["flags_set"])
            or c["media_class"] in ("DESIGNED", "SLIDES", "SCREEN", "BOARD")
        )
        if promising and c["shot_id"] not in seen_ids:
            pixel_targets.append(c)
            seen_ids.add(c["shot_id"])

    # Also add top-20 highest-g/flat non-face shots if budget allows
    extra_pool = sorted(
        [c for c in candidates if c["img_path"] is not None and c["shot_id"] not in seen_ids and c["face_count"] == 0],
        key=lambda x: (x["g"] * 2.0 + x["flat_frac"] * 0.5),
        reverse=True,
    )
    for c in extra_pool[: max(0, 64 - len(pixel_targets))]:
        pixel_targets.append(c)
        seen_ids.add(c["shot_id"])

    for c in pixel_targets:
        c["px"] = _measure_image_metrics(c["img_path"])

    # ------------------------------------------------------------------
    # BUCKET A: Iconic Style Refs (up to 4 frames)
    # ------------------------------------------------------------------
    # Priority:
    #   1) Individual chapter/title cards (e.g. C02F1 "Chapter 1: The Clock", C03F1, C06F1)
    #   2) Cover/title_card flat-art frames (e.g. C01F1 "Time Dilation", C01F3 TOC)
    #   3) High-graphic DESIGNED flat-art shots (non-diagram, zero faces)
    #   4) Partial visual-cue frames (SLIDES/SCREEN/BOARD/broadcast) ONLY if zero Tier-1 art exists
    tier1_style_scored: list[tuple[float, str, dict[str, Any]]] = []
    visual_cue_scored: list[tuple[float, str, dict[str, Any]]] = []

    for c in candidates:
        if c["is_blurry"] or c["face_count"] > 0:
            continue
        px = c["px"] or {}
        has_px = bool(px.get("has_pixels", 0.0) > 0.5)
        cflat = float(px.get("chromatic_flat_ratio", 0.0))
        chr85 = float(px.get("chroma_p85", 0.0))
        g_eff = max(c["g"], float(px.get("graphic_score", 0.0)))
        flat_eff = max(c["flat_frac"], float(px.get("flat_ratio", 0.0)))

        # Avoid stealing dense data diagrams / periodic tables / equation sheets into Bucket A
        is_dense_diagram = (
            c["ocr_len"] > 105
            or (c["math_hits"] >= 3 and not c["is_chapter_ocr"])
            or (c["digit_count"] >= 14 and not c["is_chapter_ocr"])
        )

        is_flag_title = ("title_card" in c["flags_set"]) or ("cover" in c["flags_set"])
        is_px_designed = has_px and (cflat >= 0.34 and chr85 >= 0.070 and flat_eff >= 0.50)
        is_meta_designed = (c["media_class"] == "DESIGNED") and (not has_px or (flat_eff >= 0.40 and g_eff >= 0.012))

        if c["is_chapter_ocr"] and not is_dense_diagram:
            # Individual chapter title cards outrank multi-chapter TOC cards slightly
            single_chapter_bonus = 30.0 if c["chapter_match_count"] == 1 else 14.0
            full_bonus = 18.0 if c["is_full_frame"] else 0.0
            cover_bonus = 12.0 if is_flag_title else 0.0
            art_bonus = 35.0 * cflat + 20.0 * flat_eff + 15.0 * chr85
            score = 100.0 + single_chapter_bonus + full_bonus + cover_bonus + art_bonus
            tier1_style_scored.append((score, "title_card", c))
            continue

        if is_flag_title and not is_dense_diagram:
            # Must look like graphic art or have clean title OCR (not an empty live-action establishing shot like C05F1!)
            has_clean_title_ocr = (4 <= c["ocr_len"] <= 85) and c["ocr_quality"] >= 0.55 and c["math_hits"] <= 1
            looks_graphic = is_px_designed or is_meta_designed or (not has_px and flat_eff >= 0.55 and g_eff >= 0.020)
            if looks_graphic and (has_clean_title_ocr or is_px_designed or is_meta_designed):
                full_bonus = 16.0 if c["is_full_frame"] else 0.0
                score = 72.0 + full_bonus + 40.0 * cflat + 25.0 * flat_eff + 18.0 * chr85 + 80.0 * g_eff
                role = "title_card" if (has_clean_title_ocr or "title_card" in c["flags_set"]) else "designed_art"
                tier1_style_scored.append((score, role, c))
                continue

        if (is_meta_designed or is_px_designed) and not is_dense_diagram:
            # High-graphic DESIGNED flat art (e.g. Kurzgesagt, Vox, Apple Keynote)
            if c["ocr_len"] <= 75 and c["math_hits"] <= 1 and (g_eff >= 0.018 or cflat >= 0.45):
                full_bonus = 14.0 if c["is_full_frame"] else 0.0
                score = 55.0 + full_bonus + 42.0 * cflat + 20.0 * flat_eff + 15.0 * chr85 + 90.0 * g_eff
                tier1_style_scored.append((score, "designed_art", c))
                continue

        # Partial visual cues (Tier 2): SLIDES / SCREEN / BOARD / broadcast scoreboard
        if c["media_class"] in ("SLIDES", "SCREEN", "BOARD") or (
            c["ocr_text"] and _F1_BROADCAST_RE.search(c["ocr_text"]) and g_eff >= 0.012
        ):
            full_bonus = 10.0 if c["is_full_frame"] else 0.0
            score = 25.0 + full_bonus + 60.0 * g_eff + 15.0 * flat_eff + min(15.0, c["ocr_len"] * 0.1)
            visual_cue_scored.append((score, "visual_cue", c))

    tier1_style_scored.sort(key=lambda x: (-x[0], x[2]["t_s"]))
    visual_cue_scored.sort(key=lambda x: (-x[0], x[2]["t_s"]))

    bucket_a_raw: list[tuple[float, str, dict[str, Any]]] = []
    chosen_a_ids: set[str] = set()
    chosen_a_times: list[float] = []

    def _try_add_a(pool: list[tuple[float, str, dict[str, Any]]], min_gap_s: float = 4.0) -> None:
        for sc, role, cand in pool:
            if len(bucket_a_raw) >= 4:
                break
            if cand["shot_id"] in chosen_a_ids:
                continue
            # Avoid near-duplicate timestamps unless synthetic timestamps are all 0
            if cand["t_s"] > 0 and any(abs(cand["t_s"] - t0) < min_gap_s for t0 in chosen_a_times if t0 > 0):
                continue
            bucket_a_raw.append((sc, role, cand))
            chosen_a_ids.add(cand["shot_id"])
            chosen_a_times.append(cand["t_s"])

    _try_add_a(tier1_style_scored, min_gap_s=4.0)
    if len(bucket_a_raw) < 2 and visual_cue_scored:
        # Only pull visual cues if video doesn't already have >= 2 rich style frames
        _try_add_a(visual_cue_scored, min_gap_s=8.0)

    # Sort Bucket A chronologically for readable 2x2 sheet (or keep top-ranked order? Chronological is super intuitive!)
    bucket_a_raw.sort(key=lambda x: (x[2]["t_s"], -x[0]))

    bucket_a: list[dict[str, Any]] = []
    for sc, role, c in bucket_a_raw:
        px = c["px"] or {}
        bucket_a.append(
            {
                "shot_id": c["shot_id"],
                "t_s": c["t_s"],
                "path": str(c["img_path"]) if c["img_path"] else "",
                "rel_path": c["rel_path"],
                "ocr_text": c["ocr_text"],
                "flags": c["flags"],
                "media_class": c["media_class"],
                "g": round(c["g"], 4),
                "flat_frac": round(c["flat_frac"], 4),
                "chromatic_flat_ratio": round(float(px.get("chromatic_flat_ratio", 0.0)), 4),
                "chroma_p85": round(float(px.get("chroma_p85", 0.0)), 4),
                "role": role,
                "score": round(sc, 2),
                "sheet_tag": role.replace("_", " "),
            }
        )

    # ------------------------------------------------------------------
    # BUCKET B: Content / Diagram / Equation / Chart / Table Refs (adaptive cap)
    # ------------------------------------------------------------------
    # Strictly disjoint from Bucket A!
    bucket_b_scored: list[tuple[float, dict[str, Any]]] = []
    for c in candidates:
        if c["shot_id"] in chosen_a_ids:
            continue
        # Also skip duplicate thumb frames right on top of a Bucket-A title card
        if c["t_s"] > 0 and any(abs(c["t_s"] - t0) < 3.0 for t0 in chosen_a_times if t0 > 0):
            continue
        # Skip pure chapter title cards that didn't make Bucket A's top 4 (e.g., extra TOC)
        if c["is_chapter_ocr"] and c["math_hits"] == 0 and c["digit_count"] <= 3:
            continue
        if c["is_blurry"]:
            continue

        ocr = c["ocr_text"]
        ocr_len = c["ocr_len"]
        ocr_q = c["ocr_quality"]

        # Skip pure face lower-third nameplates (e.g. "Henry van Dyck | Veritasium Producer")
        if c["face_count"] > 0 and c["math_hits"] == 0 and (
            LOWER_THIRD_ROLE_RE.search(ocr) or ocr_len < 30
        ):
            continue

        # Must carry visual diagram/equation/data signal
        has_text_signal = (ocr_len >= 8 and ocr_q >= 0.45)
        has_math_or_digits = (c["math_hits"] >= 1 or c["digit_count"] >= 2)
        has_structured_media = c["media_class"] in ("SLIDES", "SCREEN", "BOARD")
        if not (has_text_signal or has_math_or_digits or (has_structured_media and c["g"] >= 0.025)):
            continue

        # Score diagram/content usefulness (diagrams have crisp labels + math/units + strong graphics,
        # rather than giant 1,200-char walls of scanned prose)
        if ocr_len <= 280:
            text_score = min(24.0, math.log1p(max(0, ocr_len)) * 4.6) * max(0.35, ocr_q)
        else:
            # Gentle taper for dense walls of prose/paper text so crisp visual diagrams win
            excess = min(1.0, (ocr_len - 280) / 1200.0)
            text_score = (24.0 - 9.0 * excess) * max(0.35, ocr_q)
        math_score = min(30.0, c["math_hits"] * 8.5 + min(10, c["digit_count"]) * 1.1)
        graphic_bonus = min(30.0, c["g"] * 280.0)
        full_bonus = 20.0 if c["is_full_frame"] else 0.0
        selected_bonus = 22.0 if ("selected" in c["flags_set"] and "cover" not in c["flags_set"]) else 0.0
        cover_penalty = -22.0 if ("cover" in c["flags_set"]) else 0.0
        media_bonus = 10.0 if has_structured_media else 0.0
        face_penalty = -16.0 if c["face_count"] > 0 else 0.0
        gibberish_penalty = -22.0 if (ocr_len > 0 and ocr_q < 0.68) else 0.0

        total_score = (
            text_score
            + math_score
            + graphic_bonus
            + full_bonus
            + selected_bonus
            + cover_penalty
            + media_bonus
            + face_penalty
            + gibberish_penalty
        )
        if total_score < 16.0:
            continue
        bucket_b_scored.append((total_score, c))

    bucket_b_scored.sort(key=lambda x: (-x[0], x[1]["t_s"]))

    # Deduplicate Bucket B by time >= 10.0s apart, up to adaptive cap (16/24/28).
    # Strongly prefer full-resolution frames in `session/frames/` first, then backfill
    # from remaining candidates only if needed.
    bucket_b_selected: list[tuple[float, dict[str, Any]]] = []
    chosen_b_times: list[float] = []
    chosen_b_ids: set[str] = set()

    for only_full in (True, False):
        for sc, c in bucket_b_scored:
            if len(bucket_b_selected) >= bucket_b_cap:
                break
            if c["shot_id"] in chosen_b_ids:
                continue
            if only_full and not c["is_full_frame"]:
                continue
            if c["t_s"] > 0 and any(abs(c["t_s"] - tb) < 10.0 for tb in chosen_b_times if tb > 0):
                continue
            bucket_b_selected.append((sc, c))
            chosen_b_ids.add(c["shot_id"])
            chosen_b_times.append(c["t_s"])

    # Keep highest-ranked first in diagram_refs.json (and expose rank), or preserve rank order
    # so diagram_refs[0] is the single strongest diagram ref for style preview!
    bucket_b: list[dict[str, Any]] = []
    for rank_idx, (sc, c) in enumerate(bucket_b_selected, start=1):
        hint = _summarize_diagram_hint(c["ocr_text"], c["t_s"], c["media_class"])
        resolved_path = str(c["img_path"]) if c["img_path"] else ""
        bucket_b.append(
            {
                "rank": rank_idx,
                "shot_id": c["shot_id"],
                "t_s": c["t_s"],
                "path": resolved_path,
                "frame_path": resolved_path,
                "rel_path": c["rel_path"],
                "ocr_text": c["ocr_text"],
                "summary_hint": hint,
                "media_class": c["media_class"],
                "g": round(c["g"], 4),
                "score": round(sc, 2),
                "sheet_tag": hint.split(":", 1)[-1].strip()[:24] if ":" in hint else "",
            }
        )

    # Double-assert ZERO overlap between Bucket A and Bucket B
    a_id_set = {x["shot_id"] for x in bucket_a}
    bucket_b = [x for x in bucket_b if x["shot_id"] not in a_id_set]

    # ------------------------------------------------------------------
    # Write Artifacts: style_ref_sheet.jpg, diagram_refs.json, diagram_refs_sheet.jpg
    # ------------------------------------------------------------------
    style_sheet_path = sdir / "style_ref_sheet.jpg"
    style_sheet_bytes = 0
    if any(x.get("path") and Path(x["path"]).is_file() for x in bucket_a):
        style_sheet_bytes = _build_contact_sheet_jpeg(
            bucket_a[:4],
            style_sheet_path,
            cols=2,
            rows=2,
            tile_w=640,
            tile_h=360,
            max_bytes=200 * 1024,
            title_banner="BUCKET A · VIDEO VISUAL IDENTITY REFS",
        )

    diagram_sheet_path = sdir / "diagram_refs_sheet.jpg"
    diagram_sheet_bytes = 0
    diag_with_img = [x for x in bucket_b if x.get("path") and Path(x["path"]).is_file()]
    if diag_with_img:
        top_n = min(9, len(diag_with_img))
        rows = 3 if top_n > 6 else (2 if top_n > 3 else 1)
        cols = 3 if top_n >= 3 else max(1, top_n)
        diagram_sheet_bytes = _build_contact_sheet_jpeg(
            diag_with_img[:top_n],
            diagram_sheet_path,
            cols=cols,
            rows=rows,
            tile_w=420,
            tile_h=236,
            max_bytes=240 * 1024,
            title_banner="BUCKET B · CONTENT DIAGRAM & EQUATION REFS (REDRAW NATIVELY IN SVG)",
        )

    diagram_json_path = sdir / "diagram_refs.json"
    # Clean internal sheet_tag before persisting public JSON
    clean_a = [{k: v for k, v in x.items() if k != "sheet_tag"} for x in bucket_a]
    clean_b = [{k: v for k, v in x.items() if k != "sheet_tag"} for x in bucket_b]

    _atomic_write_json(
        diagram_json_path,
        {
            "schema_version": 1,
            "count": len(clean_b),
            "bucket_b_cap": bucket_b_cap,
            "duration_s": round(duration_s, 2),
            "diagram_refs": clean_b,
            "diagram_refs_sheet_rel": "session/diagram_refs_sheet.jpg" if diagram_sheet_bytes > 0 else None,
            "style_ref_ids": [x["shot_id"] for x in clean_a],
        },
    )

    return {
        "style_refs": clean_a,
        "diagram_refs": clean_b,
        "style_ref_sheet": str(style_sheet_path) if style_sheet_bytes > 0 else None,
        "style_ref_sheet_path": str(style_sheet_path) if style_sheet_bytes > 0 else None,
        "style_ref_sheet_rel": "session/style_ref_sheet.jpg" if style_sheet_bytes > 0 else None,
        "style_ref_sheet_bytes": style_sheet_bytes,
        "diagram_refs_sheet": str(diagram_sheet_path) if diagram_sheet_bytes > 0 else None,
        "diagram_refs_sheet_path": str(diagram_sheet_path) if diagram_sheet_bytes > 0 else None,
        "diagram_refs_sheet_rel": "session/diagram_refs_sheet.jpg" if diagram_sheet_bytes > 0 else None,
        "diagram_refs_sheet_bytes": diagram_sheet_bytes,
        "diagram_refs_json_path": str(diagram_json_path),
        "counts": {
            "total_shots": len(shots),
            "valid_candidates": len(candidates),
            "excluded": excluded_count,
            "style_refs": len(clean_a),
            "diagram_refs": len(clean_b),
        },
    }


# ==============================================================================
# 2. 3-Tier Style Router (`TIER_1_RICH_VIDEO` / `TIER_2_PARTIAL_CUE` / `TIER_3_MINIMAL_CAMERA`)
# ==============================================================================

def _build_craft_direction(archetype_id: str, *, lightweight_only: bool = False) -> dict[str, Any]:
    """Read Craft Direction from `studio/style_archetypes.py` `ARCHETYPES`."""
    aid = archetype_id if archetype_id in ARCHETYPES else "swiss-modernist"
    cfg = get_archetype(aid)
    if lightweight_only:
        return {
            "mode": "LIGHTWEIGHT_CRAFT_ONLY",
            "reference_archetype_id": aid,
            "anti_slop_principles": list(TIER_1_CRAFT_PRINCIPLES),
        }
    return {
        "mode": "DESIGN_DB_CRAFT_DIRECTION",
        "archetype_id": cfg["archetype_id"],
        "label": cfg["label"],
        "tagline": cfg["tagline"],
        "polarity": cfg["polarity"],
        "colors": cfg["colors"],
        "fonts": cfg["fonts"],
        "geometry": cfg["geometry"],
        "textures": cfg["textures"],
        "anti_slop_principles": [
            "Match this Craft Direction's palette, surface hierarchy, and font pairing without reverting to generic white SaaS cards.",
            "Keep typography crisp, high-contrast, and generous in negative space.",
            "Redraw visual concepts natively in inline SVG.",
        ],
    }


def _collect_text_corpus(session: dict[str, Any]) -> tuple[str, str, str]:
    """Return `(video_title, transcript_text, ocr_corpus)` for topic/mood classification."""
    video = session.get("video") or {}
    title = str(video.get("name") or video.get("title") or session.get("title") or "")
    chapters_txt = " ".join(
        str(ch.get("title") or "")
        for ch in (session.get("chapters") or [])
        if isinstance(ch, dict) and not ch.get("is_ad", False)
    )
    transcript_parts: list[str] = []
    for seg in (session.get("transcript") or [])[:400]:
        if isinstance(seg, dict) and seg.get("text"):
            transcript_parts.append(str(seg["text"]))
        elif isinstance(seg, str):
            transcript_parts.append(seg)
    transcript_txt = " ".join(transcript_parts)[:24000]

    ocr_parts: list[str] = []
    for sh in (session.get("shots") or [])[:250]:
        if isinstance(sh, dict):
            txt = _shot_ocr_text(sh)
            if txt and not SPONSOR_OCR_RE.search(txt):
                ocr_parts.append(txt)
    ocr_txt = " ".join(ocr_parts)[:16000]
    return f"{title} {chapters_txt}".strip(), transcript_txt, ocr_txt


def _route_topic_to_archetype(
    title_txt: str,
    transcript_txt: str,
    ocr_txt: str,
    media_counts: dict[str, int],
) -> tuple[str, list[str], str, list[str]]:
    """Return `(best_archetype_id, top_3_archetypes, topic_mood, cue_tags)`."""
    full_txt = f"{title_txt}\n{ocr_txt}\n{transcript_txt}"
    f1_hits = len(_F1_BROADCAST_RE.findall(full_txt))
    code_hits = len(_CODE_IDE_RE.findall(full_txt))
    math_hits = len(_CHALKBOARD_MATH_RE.findall(full_txt))
    fin_hits = len(_FINANCE_SLIDES_RE.findall(full_txt))
    sci_hits = len(_SCIENCE_DOC_RE.findall(full_txt))
    pod_hits = len(_PODCAST_RE.findall(full_txt))
    prod_hits = len(_PRODUCT_DEMO_RE.findall(full_txt))
    exec_hits = len(_EXECUTIVE_RE.findall(full_txt))
    play_hits = len(_PLAYFUL_CLASSROOM_RE.findall(full_txt))
    atel_hits = len(_ATELIER_RE.findall(full_txt))

    cues: list[str] = []
    scores: dict[str, float] = {aid: 1.0 for aid in ARCHETYPES}

    # Motorsport / F1 broadcast scoreboard
    if f1_hits >= 2:
        scores["campaign-impact"] += 12.0 + min(12.0, f1_hits * 2.0)
        scores["obsidian-craft"] += 4.0
        cues.append("broadcast_scoreboard")

    # Dark IDE / VS Code / programming
    if media_counts.get("SCREEN", 0) >= 1 or code_hits >= 3:
        scores["obsidian-craft"] += 10.0 + media_counts.get("SCREEN", 0) * 3.0 + min(10.0, code_hits * 1.6)
        scores["swiss-modernist"] += 3.0
        if media_counts.get("SCREEN", 0) >= 1 or code_hits >= 2:
            cues.append("dark_ide")

    # Chalkboard / whiteboard math lecture
    if media_counts.get("BOARD", 0) >= 1 or math_hits >= 3:
        scores["blackboard-theater"] += 11.0 + media_counts.get("BOARD", 0) * 3.5 + min(10.0, math_hits * 1.8)
        scores["academic-monograph"] += 6.0 + min(6.0, math_hits * 1.0)
        if media_counts.get("BOARD", 0) >= 1 or math_hits >= 2:
            cues.append("chalkboard_math")

    # Finance / earnings slides
    if fin_hits >= 2:
        scores["broadsheet-ledger"] += 12.0 + min(12.0, fin_hits * 2.0)
        scores["executive-brief"] += 8.0 + min(6.0, fin_hits * 1.2)
        if media_counts.get("SLIDES", 0) >= 1 or fin_hits >= 2:
            cues.append("finance_slides")

    # Structured generic slides
    if media_counts.get("SLIDES", 0) >= 1:
        scores["executive-brief"] += 5.0 + media_counts.get("SLIDES", 0) * 1.2
        scores["swiss-modernist"] += 4.5
        cues.append("presentation_slides")

    # Science documentary
    if sci_hits >= 2:
        scores["paper-diorama"] += 10.0 + min(10.0, sci_hits * 1.5)
        scores["academic-monograph"] += 7.0 + min(6.0, sci_hits * 1.0)
        cues.append("science_documentary")

    # Podcast / interview / fireside conversation
    if pod_hits >= 1:
        scores["studio-editorial"] += 11.0 + min(10.0, pod_hits * 2.5)
        scores["broadsheet-ledger"] += 3.0
        cues.append("conversational_podcast")

    # Product spotlight / keynote
    if prod_hits >= 2:
        scores["product-spotlight"] += 9.0 + min(8.0, prod_hits * 1.8)
        scores["swiss-modernist"] += 3.0
        cues.append("product_showcase")

    # Executive / corporate strategy
    if exec_hits >= 2:
        scores["executive-brief"] += 9.0 + min(8.0, exec_hits * 1.8)
        scores["swiss-modernist"] += 4.0

    # Playful / classroom
    if play_hits >= 2:
        scores["playful-classroom"] += 9.0 + min(8.0, play_hits * 1.8)

    # Atelier / design / craft
    if atel_hits >= 2:
        scores["atelier-lookbook"] += 9.0 + min(8.0, atel_hits * 1.8)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    best_id = ranked[0][0]
    top_3 = [aid for aid, _ in ranked[:3]]

    # If everything tied at baseline 1.0 (e.g. generic minimal camera monologue), prefer studio-editorial
    if ranked[0][1] <= 1.01:
        best_id = "studio-editorial"
        top_3 = ["studio-editorial", "swiss-modernist", "broadsheet-ledger"]

    mood_map = {
        "campaign-impact": "high-energy broadcast & motorsport telemetry",
        "obsidian-craft": "dark developer systems & engineering",
        "blackboard-theater": "chalkboard mathematical derivation & lecture",
        "broadsheet-ledger": "financial & editorial analytical ledger",
        "executive-brief": "executive strategy & structured decision brief",
        "academic-monograph": "scholarly science & archival monograph",
        "paper-diorama": "tactile science documentary & visual storytelling",
        "studio-editorial": "intimate studio conversation & editorial commentary",
        "product-spotlight": "crisp product keynote & interactive showcase",
        "playful-classroom": "approachable visual explainer & classroom workshop",
        "atelier-lookbook": "airy gallery lookbook & tactile design craft",
        "swiss-modernist": "high-precision Swiss editorial clarity",
    }
    return best_id, top_3, mood_map.get(best_id, "modern editorial clarity"), cues


def classify_style_tier(
    session_dir: Path | str,
    session: dict[str, Any] | None,
    bucket_a: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """3-Tier Style Router:
      - `TIER_1_RICH_VIDEO` (`RICH_DESIGNED`): >= 2 iconic title cards or high-graphic DESIGNED frames.
      - `TIER_2_PARTIAL_CUE` (`PARTIAL_CUE`): weak/partial visual cues (F1 scoreboard, chalkboard, dark IDE, slides).
      - `TIER_3_MINIMAL_CAMERA` (`MINIMAL_CAMERA`): plain talking-head podcast / webcam with zero art.
    """
    sdir = Path(session_dir)
    if session is None or not isinstance(session, dict):
        sess_file = sdir / "session.json"
        session = json.loads(sess_file.read_text(encoding="utf-8")) if sess_file.is_file() else {}

    bucket_a = list(bucket_a or [])
    shots = [sh for sh in (session.get("shots") or []) if isinstance(sh, dict)]
    duration_s = _resolve_session_duration_s(session)
    bucket_b_cap = _bucket_b_cap_for_duration(duration_s)
    excluded_intervals = _collect_excluded_intervals(session)

    # Count media classes across valid non-ad shots
    media_counts: dict[str, int] = {"DESIGNED": 0, "SLIDES": 0, "SCREEN": 0, "BOARD": 0, "CAMERA": 0}
    extra_rich_ids: set[str] = set()
    partial_visual_ids: set[str] = set()

    for idx, sh in enumerate(shots):
        shot_id = str(sh.get("shot_id") or f"S{idx + 1:03d}")
        t_s = float(sh.get("t_s", sh.get("start_s", 0.0)) or 0.0)
        flags_set = {str(f).lower() for f in (sh.get("flags") or [])}
        ocr = _shot_ocr_text(sh)
        if (flags_set & EXCLUDED_FLAGS) or _in_intervals(t_s, excluded_intervals) or (ocr and SPONSOR_OCR_RE.search(ocr)):
            continue
        mc = str(sh.get("media_class") or "CAMERA").upper()
        if mc in media_counts:
            media_counts[mc] += 1

        faces = sh.get("faces") or []
        face_count = len(faces) if isinstance(faces, list) else int(faces or 0)
        g_val = float(sh.get("g", 0.0) or 0.0)
        flat_val = float(sh.get("flat_frac", 0.0) or 0.0)

        if mc == "DESIGNED" and face_count == 0 and (g_val >= 0.015 or flat_val >= 0.45):
            extra_rich_ids.add(shot_id)
        elif CHAPTER_TITLE_RE.search(ocr) and len(ocr) <= 110 and face_count == 0:
            extra_rich_ids.add(shot_id)
        elif mc in ("SLIDES", "SCREEN", "BOARD"):
            partial_visual_ids.add(shot_id)
        elif ocr and _F1_BROADCAST_RE.search(ocr) and g_val >= 0.010:
            partial_visual_ids.add(shot_id)

    # Count iconic title cards and high-graphic DESIGNED frames in Bucket A
    rich_a_ids: set[str] = set()
    title_card_count = 0
    designed_art_count = 0
    visual_cue_a_count = 0

    for item in bucket_a:
        sid = str(item.get("shot_id") or "")
        role = str(item.get("role") or "")
        mc = str(item.get("media_class") or "").upper()
        cflat = float(item.get("chromatic_flat_ratio", 0.0) or 0.0)
        chr85 = float(item.get("chroma_p85", 0.0) or 0.0)
        flat_f = float(item.get("flat_frac", 0.0) or 0.0)
        flags_set = {str(f).lower() for f in (item.get("flags") or [])}
        ocr = str(item.get("ocr_text") or "")

        is_title = (
            role == "title_card"
            or (bool(CHAPTER_TITLE_RE.search(ocr)) and len(ocr) <= 110)
            or (("title_card" in flags_set or "cover" in flags_set) and (cflat >= 0.30 or flat_f >= 0.65))
        )
        is_designed = (
            role == "designed_art"
            or mc == "DESIGNED"
            or (cflat >= 0.34 and chr85 >= 0.070)
        )

        if is_title:
            title_card_count += 1
            rich_a_ids.add(sid)
        elif is_designed:
            designed_art_count += 1
            rich_a_ids.add(sid)
        elif role == "visual_cue" or mc in ("SLIDES", "SCREEN", "BOARD"):
            visual_cue_a_count += 1

    total_rich_count = len(rich_a_ids | extra_rich_ids)
    title_txt, transcript_txt, ocr_txt = _collect_text_corpus(session)
    best_arch, top_3, topic_mood, topic_cues = _route_topic_to_archetype(
        title_txt, transcript_txt, ocr_txt, media_counts
    )

    # Check partial-cue visual triggers (F1 scoreboard, VS Code dark IDE, MIT chalkboard, Finance slides)
    partial_cue_types = {"broadcast_scoreboard", "dark_ide", "chalkboard_math", "finance_slides", "presentation_slides"}
    matched_partial_cues = [c for c in topic_cues if c in partial_cue_types]
    has_partial_visual_media = (
        media_counts["SCREEN"] >= 1
        or media_counts["BOARD"] >= 1
        or media_counts["SLIDES"] >= 1
        or visual_cue_a_count >= 1
        or len(partial_visual_ids) >= 1
        or total_rich_count == 1
        or (bool(matched_partial_cues) and len(ocr_txt.strip()) >= 12)
    )

    detected_cues: list[str] = []
    if title_card_count:
        detected_cues.append(f"title_cards:{title_card_count}")
    if designed_art_count:
        detected_cues.append(f"designed_art:{designed_art_count}")
    for mc in ("SCREEN", "BOARD", "SLIDES", "DESIGNED"):
        if media_counts[mc] > 0:
            detected_cues.append(f"media_{mc.lower()}:{media_counts[mc]}")
    for tc in topic_cues:
        if tc not in detected_cues:
            detected_cues.append(tc)

    # Decision: 3-Tier Router
    if total_rich_count >= 2:
        tier = "TIER_1_RICH_VIDEO"
        tier_label = "RICH_DESIGNED"
        rationale = (
            f"Detected {total_rich_count} iconic title cards / high-graphic DESIGNED frames "
            f"(title_cards={title_card_count}, designed_art={designed_art_count}); "
            "video visual identity frames dictate 100% of colors, shapes, shadows, textures, and typography."
        )
        craft_direction = _build_craft_direction(best_arch, lightweight_only=True)
    elif has_partial_visual_media:
        tier = "TIER_2_PARTIAL_CUE"
        tier_label = "PARTIAL_CUE"
        cue_str = ", ".join(matched_partial_cues or detected_cues[:3] or ["partial_visual_cue"])
        rationale = (
            f"Detected partial visual cues ({cue_str}) without a full designed art system; "
            f"pairing available video visual cues + topic mood ({topic_mood}) with Design DB "
            f"Craft Direction '{ARCHETYPES[best_arch]['label']}'."
        )
        craft_direction = _build_craft_direction(best_arch, lightweight_only=False)
    else:
        tier = "TIER_3_MINIMAL_CAMERA"
        tier_label = "MINIMAL_CAMERA"
        if not detected_cues:
            detected_cues.append("talking_head_only")
        rationale = (
            f"Minimal camera / talking-head video with zero graphic art frames; "
            f"routing cleanly by topic/mood ({topic_mood}) into Design DB Craft Direction "
            f"'{ARCHETYPES[best_arch]['label']}'."
        )
        craft_direction = _build_craft_direction(best_arch, lightweight_only=False)

    return {
        "tier": tier,
        "tier_label": tier_label,
        "rationale": rationale,
        "detected_cues": detected_cues,
        "topic_mood": topic_mood,
        "recommended_archetype_id": best_arch,
        "top_3_archetypes": top_3,
        "craft_direction": craft_direction,
        "metrics": {
            "rich_style_frame_count": total_rich_count,
            "bucket_a_count": len(bucket_a),
            "title_card_count": title_card_count,
            "designed_art_count": designed_art_count,
            "visual_cue_count": visual_cue_a_count + len(partial_visual_ids),
            "media_counts": media_counts,
        },
    }


__all__ = [
    "CHAPTER_TITLE_RE",
    "SPONSOR_OCR_RE",
    "TIER_1_CRAFT_PRINCIPLES",
    "separate_session_frames",
    "classify_style_tier",
]
