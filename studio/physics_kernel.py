"""Lean 4 for Visual Design — Creative-Friendly Visual Physics Kernel.

Renders any `<section>`-based HTML slide deck in headless Google Chrome at exact
`1920x1080` resolution, exports `slides_png/slide_XX.png` + `deck.pdf`, and
verifies 5 objective visual physics axioms without restricting creative CSS
grids, bespoke SVGs, gradients, shadows, or art-directed typography:

1. BOUNDS_OVERFLOW       — Safe canvas [14, 14, 1906, 1066] & unclipped text boxes
2. TEXT_COLLISION        — Pairwise leaf text box overlap <= 8% of min(area_a, area_b)
3. LOW_CONTRAST /        — Pixel-accurate WCAG contrast (normal vs text-masked PNG)
   NOISY_TEXT_BG           >= 4.2:1 (<26px), >= 3.0:1 (>=26px), plus background noise gate
4. BROKEN_ASSET_OR_SORRY — Loaded visible <img> assets & zero placeholder ("sorry") tokens
5. UNGROUNDED_NUMBER     — Significant 3+ digit numbers grounded in bundle.json corpus
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

CHROME_EXECUTABLE = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME_ARGS = [
    "--headless=new",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--font-render-hinting=none",
]

VIEWPORT_W = 1920
VIEWPORT_H = 1080
SAFE_X0 = 14.0
SAFE_Y0 = 14.0
SAFE_X1 = 1906.0
SAFE_Y1 = 1066.0

SORRY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bTODO\b", re.IGNORECASE), "TODO"),
    (re.compile(r"\bTBD\b", re.IGNORECASE), "TBD"),
    (re.compile(r"lorem\s+ipsum", re.IGNORECASE), "lorem ipsum"),
    (re.compile(r"date\s+insuficiente", re.IGNORECASE), "date insuficiente"),
    (re.compile("\ufffd"), "replacement-char (\\ufffd)"),
]

# Protect M:SS.mmm / H:MM:SS.mmm lap & race times (e.g. 1:18.432) from being stripped as video clocks (B5).
TIMESTAMP_RE = re.compile(r"\b\d{1,4}:\d{2}(?::\d{2})?(?!:\d|\.\d)\b")
LAP_DURATION_RE = re.compile(r"(?<!\d)(\d{1,2}:[0-5]\d(?::[0-5]\d)?\.\d{1,3})(?!\d)")
NUMERIC_TOKEN_RE = re.compile(r"(?<![A-Za-z_])\d+(?:[.,\u00a0\u202f ]\d+)*(?![A-Za-z_])")

ENGLISH_SMALL_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


# ---------------------------------------------------------------------------
# Color & Contrast Physics
# ---------------------------------------------------------------------------

def srgb_to_rel_luminance(rgb_255: np.ndarray) -> np.ndarray:
    """WCAG 2.1 relative luminance for sRGB values in [0, 255]."""
    s = np.clip(np.asarray(rgb_255, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def wcag_contrast_from_lum(lum_a: float | np.ndarray, lum_b: float | np.ndarray) -> float | np.ndarray:
    lighter = np.maximum(lum_a, lum_b)
    darker = np.minimum(lum_a, lum_b)
    return (lighter + 0.05) / (darker + 0.05)


def compute_whitespace_ratio(slide_rgb: np.ndarray) -> float:
    """Fraction of canvas pixels with flat low-gradient surface energy."""
    arr = slide_rgb.astype(np.float32)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1])).sum(axis=2)
    gy = np.abs(np.diff(arr, axis=0, prepend=arr[:1, :])).sum(axis=2)
    grad = gx + gy
    # Downsampled local 8x8 std-dev catches dense textures/text blocks
    h, w, _ = arr.shape
    bh, bw = h // 8, w // 8
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[: bh * 8, : bw * 8]
    blocks = luma.reshape(bh, 8, bw, 8).std(axis=(1, 3))
    block_flat = np.repeat(np.repeat(blocks < 8.5, 8, axis=0), 8, axis=1)
    pad_flat = np.ones((h, w), dtype=bool)
    pad_flat[: bh * 8, : bw * 8] = block_flat
    flat = (grad < 9.0) & pad_flat
    return round(float(flat.mean()), 4)


# ---------------------------------------------------------------------------
# Bundle Grounding Corpus Extraction
# ---------------------------------------------------------------------------

def _collect_strings_and_numbers(obj: Any, texts: list[str], floats: list[float]) -> None:
    if obj is None:
        return
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        if not math.isfinite(val):
            return
        floats.append(val)
        if float(val).is_integer():
            texts.append(str(int(val)))
        else:
            texts.append(str(val))
        return
    if isinstance(obj, str):
        texts.append(obj)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_strings_and_numbers(item, texts, floats)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Skip base64 image payloads if any exist
            if isinstance(v, str) and v.startswith("data:image/"):
                continue
            _collect_strings_and_numbers(v, texts, floats)


def _extract_word_numbers(corpus_lower: str) -> set[str]:
    """Convert common spoken English cardinal magnitudes ('four thousand') to digit strings."""
    out: set[str] = set()
    tokens = re.findall(r"[a-z]+", corpus_lower)
    for i, tok in enumerate(tokens):
        if tok in ENGLISH_SMALL_NUMS and i + 1 < len(tokens):
            val = ENGLISH_SMALL_NUMS[tok]
            nxt = tokens[i + 1]
            if nxt == "hundred":
                num = val * 100
                if i + 2 < len(tokens) and tokens[i + 2] == "thousand":
                    num *= 1000
                out.add(str(num))
            elif nxt == "thousand":
                out.add(str(val * 1000))
            elif nxt == "million":
                out.add(str(val * 1_000_000))
    return out


def _parse_lap_duration_seconds(tok: str) -> float | None:
    """Parse `M:SS.mmm` or `H:MM:SS.mmm` into total seconds (returns None if not a fractional duration)."""
    m = LAP_DURATION_RE.fullmatch((tok or "").strip())
    if not m:
        return None
    parts = m.group(1).split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
    except ValueError:
        return None
    return None


def build_grounding_corpus(bundle_path: Path | None) -> dict[str, Any] | None:
    if bundle_path is None:
        return None
    p = Path(bundle_path)
    if not p.is_file():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    texts: list[str] = []
    floats: list[float] = []
    _collect_strings_and_numbers(data, texts, floats)
    joined = "\n".join(texts)

    digit_tokens: set[str] = set()
    duration_seconds: list[float] = []
    for dm in LAP_DURATION_RE.finditer(joined):
        raw_d = dm.group(1)
        sec_val = _parse_lap_duration_seconds(raw_d)
        if sec_val is not None and math.isfinite(sec_val):
            duration_seconds.append(sec_val)
            floats.append(sec_val)
            digit_tokens.add(raw_d)

    for m in re.findall(r"\d+(?:[.,\u00a0\u202f ]\d+)*", joined):
        clean = m.strip()
        d = re.sub(r"\D", "", clean)
        if d:
            digit_tokens.add(d)
        # Also record integer part of decimals (e.g. '420.5' -> '420')
        if "." in clean and "," not in clean:
            int_part = clean.split(".")[0]
            if int_part.isdigit():
                digit_tokens.add(int_part)
            try:
                fv_c = float(clean)
                if math.isfinite(fv_c):
                    floats.append(fv_c)
            except ValueError:
                pass
        # Record comma-separated parts if space-separated sequence got merged
        for sub in re.split(r"[\s]+", clean):
            sd = re.sub(r"\D", "", sub)
            if sd:
                digit_tokens.add(sd)

    for fv in floats:
        if math.isfinite(fv):
            digit_tokens.add(str(int(round(fv))))
            digit_tokens.add(str(int(fv)))

    digit_tokens |= _extract_word_numbers(joined.lower())
    return {
        "digit_tokens": digit_tokens,
        "floats": floats,
        "duration_seconds": duration_seconds,
        "raw_compact": re.sub(r"[\s,\u00a0\u202f]", "", joined.lower()),
    }


def is_number_grounded(raw_tok: str, digits: str, corpus: dict[str, Any]) -> bool:
    # Full M:SS.mmm / H:MM:SS.mmm lap-time grounding against both literal duration strings and numeric seconds
    lap_sec = _parse_lap_duration_seconds(raw_tok)
    if lap_sec is not None:
        if raw_tok in corpus["digit_tokens"] or raw_tok.lower() in corpus["raw_compact"]:
            return True
        for fv in corpus.get("duration_seconds") or []:
            if abs(fv - lap_sec) <= 0.002:
                return True
        for fv in corpus.get("floats") or []:
            if abs(fv - lap_sec) <= 0.002:
                return True
        return False

    digit_tokens: set[str] = corpus["digit_tokens"]
    if digits in digit_tokens:
        return True
    if any(digits in src for src in digit_tokens if len(src) >= len(digits)):
        return True
    if digits in corpus["raw_compact"]:
        return True
    # Check if raw_tok is a decimal rounding of a float in the bundle
    norm = re.sub(r"[\s\u00a0\u202f]", "", raw_tok)
    if re.fullmatch(r"\d+\.\d+", norm):
        try:
            val = float(norm)
            decimals = len(norm.split(".")[1])
            tol = 0.55 * (10.0 ** (-decimals))
            for fv in corpus["floats"]:
                if abs(fv - val) <= tol:
                    return True
        except ValueError:
            pass
    return False


def extract_significant_numbers(text: str) -> list[tuple[str, str]]:
    """Return (raw_token, normalized_digits) for 3+ digit numbers & M:SS.mmm lap times excluding years & video clocks."""
    if not text:
        return []
    scrubbed = TIMESTAMP_RE.sub(" ", text)
    scrubbed = re.sub(r"https?://\S+", " ", scrubbed)
    scrubbed = re.sub(r"#[0-9a-fA-F]{6}\b", " ", scrubbed)

    results: list[tuple[str, str]] = []
    # Extract M:SS.mmm / H:MM:SS.mmm lap times intact before scrubbing them from generic numeric scan
    def _collect_lap(m: re.Match[str]) -> str:
        tok = m.group(1)
        # Only treat 2+ fractional digits (e.g. 1:27.43, 1:27.432) as lap times; single-tenth video clocks (01:27.4) are skipped
        frac = tok.split(".")[-1]
        if len(frac) >= 2:
            results.append((tok, tok))
        return " "

    scrubbed = LAP_DURATION_RE.sub(_collect_lap, scrubbed)

    for m in NUMERIC_TOKEN_RE.finditer(scrubbed):
        raw_tok = m.group(0).strip()
        # Split on plain spaces if two separate numbers were adjacent ("12 450" vs "12 34")
        # Keep space as thousand separator only if followed by exact 3 digits ("4 326")
        parts = [raw_tok]
        if " " in raw_tok and not re.fullmatch(r"\d{1,3}(?: \d{3})+(?:\.\d+)?", raw_tok):
            parts = raw_tok.split()

        for part in parts:
            digits = re.sub(r"\D", "", part)
            if len(digits) < 3:
                continue
            # Exclude calendar years 1900..2099 when written as plain 4-digit integers
            if len(digits) == 4 and part.isdigit() and 1900 <= int(digits) <= 2099:
                continue
            # Exclude standard video resolution tags like 1080p / 720p
            end_pos = m.end()
            if digits in ("720", "1080", "1440", "2160") and end_pos < len(scrubbed) and scrubbed[end_pos:end_pos + 1].lower() == "p":
                continue
            results.append((part, digits))
    return results


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------

def rect_intersection_area(a: dict[str, float], b: dict[str, float]) -> float:
    ix0 = max(a["x"], b["x"])
    iy0 = max(a["y"], b["y"])
    ix1 = min(a["x"] + a["w"], b["x"] + b["w"])
    iy1 = min(a["y"] + a["h"], b["y"] + b["h"])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


# ---------------------------------------------------------------------------
# Diagnostic Defect Renderer
# ---------------------------------------------------------------------------

def _load_diag_font(size: int = 15) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "fonts" / "GeistMono-Regular.ttf",
        root / "fonts" / "Switzer-Medium.ttf",
        Path("/System/Library/Fonts/Menlo.ttc"),
    ]
    for c in candidates:
        if c.is_file():
            try:
                return ImageFont.truetype(str(c), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_diagnostic_png(
    slide_png_bytes: bytes,
    slide_num: int,
    violations: list[dict[str, Any]],
    out_path: Path,
) -> None:
    base = Image.open(io.BytesIO(slide_png_bytes)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_diag_font(14)
    header_font = _load_diag_font(16)

    # Draw safe canvas boundary [14, 14, 1906, 1066] if any bounds defect exists
    if any(v["code"] == "BOUNDS_OVERFLOW" for v in violations):
        draw.rectangle(
            [SAFE_X0, SAFE_Y0, SAFE_X1, SAFE_Y1],
            outline=(245, 158, 11, 190),
            width=2,
        )

    palette_by_code = {
        "BOUNDS_OVERFLOW": (239, 68, 68),
        "SVG_BOX_ESCAPE": (239, 68, 68),
        "SVG_STROKE_THROUGH_TEXT": (249, 115, 22),
        "TEXT_COLLISION": (249, 115, 22),
        "LOW_CONTRAST": (236, 72, 153),
        "NOISY_TEXT_BG": (168, 85, 247),
        "BROKEN_ASSET_OR_SORRY": (220, 38, 38),
        "UNGROUNDED_NUMBER": (234, 179, 8),
    }

    used_label_ys: list[tuple[float, float]] = []

    for idx, v in enumerate(violations, start=1):
        r = v.get("rect") or {"x": 20.0, "y": 20.0, "w": 240.0, "h": 48.0}
        rx0, ry0 = float(r["x"]), float(r["y"])
        rx1, ry1 = rx0 + max(8.0, float(r["w"])), ry0 + max(8.0, float(r["h"]))

        # Clamp visual box into visible canvas so off-canvas negative-x defects remain clearly marked
        cx0 = max(3.0, min(VIEWPORT_W - 24.0, rx0))
        cy0 = max(3.0, min(VIEWPORT_H - 24.0, ry0))
        cx1 = max(cx0 + 18.0, min(VIEWPORT_W - 3.0, rx1))
        cy1 = max(cy0 + 18.0, min(VIEWPORT_H - 3.0, ry1))

        rgb = palette_by_code.get(v["code"], (239, 68, 68))
        draw.rectangle([cx0, cy0, cx1, cy1], fill=(*rgb, 48), outline=(*rgb, 245), width=3)

        label = f"#{idx} {v['code']} ({rx0:.0f},{ry0:.0f} {r['w']:.0f}x{r['h']:.0f})"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0] + 12, tb[3] - tb[1] + 8

        lx = max(6.0, min(VIEWPORT_W - tw - 6.0, cx0))
        ly = cy0 - th - 4.0 if cy0 >= th + 10.0 else min(VIEWPORT_H - th - 6.0, cy1 + 4.0)
        for prev_x, prev_y in used_label_ys:
            if abs(ly - prev_y) < th + 2 and abs(lx - prev_x) < tw:
                ly = min(VIEWPORT_H - th - 6.0, prev_y + th + 3.0)
        used_label_ys.append((lx, ly))

        draw.rectangle([lx, ly, lx + tw, ly + th], fill=(18, 18, 23, 232), outline=(*rgb, 255), width=2)
        draw.text((lx + 6, ly + 3), label, fill=(255, 245, 245, 255), font=font)

    banner = f"SLIDE {slide_num:02d} DEFECT AUDIT — {len(violations)} VIOLATION(S)"
    bb = draw.textbbox((0, 0), banner, font=header_font)
    bw, bh = bb[2] - bb[0] + 24, bb[3] - bb[1] + 14
    bx0 = VIEWPORT_W - bw - 18
    by0 = 18
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=(127, 29, 29, 235), outline=(254, 202, 202, 255), width=2)
    draw.text((bx0 + 12, by0 + 6), banner, fill=(255, 255, 255, 255), font=header_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(base, overlay).convert("RGB").save(out_path, format="PNG")


# ---------------------------------------------------------------------------
# Browser DOM Extraction Script
# ---------------------------------------------------------------------------

DOM_EXTRACT_JS = r"""
(slideIndex) => {
  const topSections = Array.from(document.querySelectorAll('section'))
    .filter(s => !s.parentElement?.closest('section'));
  const sec = topSections[slideIndex];
  if (!sec) return null;

  function parseRgba(str) {
    if (!str || str === 'none' || str === 'transparent') return [0, 0, 0, 0];
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,/\s]+([\d.]+))?\s*\)/i);
    if (!m) return [0, 0, 0, 1];
    return [
      Math.round(parseFloat(m[1])),
      Math.round(parseFloat(m[2])),
      Math.round(parseFloat(m[3])),
      m[4] !== undefined ? parseFloat(m[4]) : 1.0
    ];
  }

  function isDecorative(el) {
    return !!el.closest('[data-decorative="true"], [aria-hidden="true"]');
  }

  function getVisibilityAndOpacity(el) {
    let cur = el;
    let effOpacity = 1.0;
    while (cur && cur !== document.documentElement) {
      const cs = window.getComputedStyle(cur);
      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') {
        return { visible: false, opacity: 0 };
      }
      const op = parseFloat(cs.opacity);
      if (!Number.isNaN(op)) effOpacity *= op;
      if (effOpacity < 0.02) return { visible: false, opacity: effOpacity };
      if (cur === sec) break;
      cur = cur.parentElement;
    }
    return { visible: true, opacity: effOpacity };
  }

  function cssPath(el) {
    if (!el || el === sec) return 'section';
    const parts = [];
    let cur = el;
    while (cur && cur !== sec && parts.length < 4) {
      let tag = cur.tagName ? cur.tagName.toLowerCase() : 'node';
      if (cur.id) {
        parts.unshift(`${tag}#${cur.id}`);
        break;
      }
      const cls = (typeof cur.className === 'string' ? cur.className.trim().split(/\s+/).filter(Boolean).slice(0, 2) : []);
      if (cls.length) tag += '.' + cls.join('.');
      parts.unshift(tag);
      cur = cur.parentElement;
    }
    return parts.join(' > ') || 'section';
  }

  // Assign stable owner IDs to distinct typographic boxes.
  // Pure inline static spans/strong/em/sup/sub share their enclosing flow block owner.
  const ownerMap = new WeakMap();
  let nextOwnerId = 1;
  function getBoxOwnerId(el) {
    if (el.closest('svg')) {
      const svgText = el.closest('text') || el;
      if (!ownerMap.has(svgText)) ownerMap.set(svgText, nextOwnerId++);
      return ownerMap.get(svgText);
    }
    let cur = el;
    while (cur && cur !== sec) {
      const cs = window.getComputedStyle(cur);
      const tag = cur.tagName.toLowerCase();
      const isInlineFlow = (
        cs.display === 'inline' &&
        cs.position === 'static'
      );
      if (!isInlineFlow) break;
      cur = cur.parentElement;
    }
    const target = cur || sec;
    if (!ownerMap.has(target)) ownerMap.set(target, nextOwnerId++);
    return ownerMap.get(target);
  }

  function hasSolidPlate(el) {
    let cur = el;
    while (cur && cur !== sec) {
      const cs = window.getComputedStyle(cur);
      const bg = parseRgba(cs.backgroundColor);
      if (bg[3] >= 0.78 && (!cs.backgroundImage || cs.backgroundImage === 'none')) {
        return true;
      }
      cur = cur.parentElement;
    }
    return false;
  }

  // 1. Walk visible Text nodes for leaf text rects, contrast metadata, word count & grounding
  const textRects = [];
  const visibleTextChunks = [];
  const groundableTextChunks = [];

  const walker = document.createTreeWalker(sec, NodeFilter.SHOW_TEXT);
  let tNode;
  while ((tNode = walker.nextNode())) {
    const raw = tNode.nodeValue || '';
    if (!/\S/.test(raw)) continue;
    const parent = tNode.parentElement;
    if (!parent) continue;
    if (parent.closest('script, style, noscript, template, defs, title, desc, metadata')) continue;

    const vis = getVisibilityAndOpacity(parent);
    if (!vis.visible) continue;

    const decorative = isDecorative(parent);
    const trimmed = raw.trim();
    if (!decorative) {
      visibleTextChunks.push({
        text: trimmed,
        selector: cssPath(parent),
        parentRect: (() => {
          const b = parent.getBoundingClientRect();
          return { x: b.left, y: b.top, w: b.width, h: b.height };
        })(),
      });
      if (!parent.closest('[data-derived="true"], [data-slide-num="true"]')) {
        groundableTextChunks.push({
          text: trimmed,
          selector: cssPath(parent),
          rect: (() => {
            const b = parent.getBoundingClientRect();
            return { x: b.left, y: b.top, w: b.width, h: b.height };
          })(),
        });
      }
    }

    if (decorative) continue;

    const startOffset = raw.search(/\S/);
    let endOffset = raw.length;
    while (endOffset > startOffset && /\s/.test(raw[endOffset - 1])) endOffset--;

    const range = document.createRange();
    range.setStart(tNode, startOffset);
    range.setEnd(tNode, endOffset);

    let clientRects = Array.from(range.getClientRects()).filter(r => r.width > 1.0 && r.height > 1.0);
    if (clientRects.length === 0) {
      const fb = parent.getBoundingClientRect();
      if (fb.width > 1.0 && fb.height > 1.0) clientRects = [fb];
    }

    const cs = window.getComputedStyle(parent);
    const inSvg = !!parent.closest('svg');
    let rgba = [0, 0, 0, 1];
    let hasSvgHalo = false;
    if (inSvg) {
      rgba = parseRgba(cs.fill);
      const st = parseRgba(cs.stroke);
      const sw = parseFloat(cs.strokeWidth) || 0;
      if (st[3] > 0.5 && sw >= 2.0) hasSvgHalo = true;
    } else {
      const fillCol = cs.webkitTextFillColor;
      const parsedFill = fillCol ? parseRgba(fillCol) : null;
      rgba = (parsedFill && parsedFill[3] > 0.01) ? parsedFill : parseRgba(cs.color);
    }

    let fontPx = parseFloat(cs.fontSize) || 16.0;
    if (inSvg && typeof parent.getScreenCTM === 'function') {
      const ctm = parent.getScreenCTM();
      if (ctm) {
        const scale = Math.hypot(ctm.a, ctm.b) || 1.0;
        fontPx = fontPx * scale;
      }
    }

    const ownerId = getBoxOwnerId(parent);
    const plated = hasSolidPlate(parent);
    const clipTextBg = (cs.webkitBackgroundClip === 'text' || cs.backgroundClip === 'text');

    for (const r of clientRects) {
      textRects.push({
        x: r.left,
        y: r.top,
        w: r.width,
        h: r.height,
        text: trimmed.slice(0, 80),
        selector: cssPath(parent),
        ownerId,
        inSvg,
        hasSvgHalo,
        plated,
        clipTextBg,
        fontPx,
        color: [rgba[0], rgba[1], rgba[2]],
        alpha: Math.max(0, Math.min(1, rgba[3] * vis.opacity)),
      });
    }
  }

  // 2. Card boxes ([data-card], .card) + off-canvas element scan
  const cardRects = [];
  const offCanvasRects = [];
  const clipOverflowRects = [];

  const allElements = Array.from(sec.querySelectorAll('*'));
  for (const el of allElements) {
    if (el.closest('defs, script, style, noscript, template')) continue;
    const vis = getVisibilityAndOpacity(el);
    if (!vis.visible) continue;
    if (isDecorative(el)) continue;

    const r = el.getBoundingClientRect();
    if (r.width <= 0.5 && r.height <= 0.5) continue;

    if (el.matches('[data-card], .card')) {
      cardRects.push({
        x: r.left,
        y: r.top,
        w: r.width,
        h: r.height,
        selector: cssPath(el),
      });
    }

    // Check off-canvas elements (e.g., negative-x / completely outside 1920x1080)
    // Ignore intentional full-bleed background wrappers marked data-bleed or covering >=95% canvas
    const isBleedBg = (
      el.matches('[data-bleed="true"], .bg, .backdrop, .grain, .texture') ||
      (r.width >= 1880 && r.height >= 1040 && r.left >= -40 && r.right <= 1960 && r.top >= -40 && r.bottom <= 1120)
    );
    if (!isBleedBg && !el.closest('svg')) {
      if (r.left < -1.5 || r.top < -1.5 || r.right > 1921.5 || r.bottom > 1081.5) {
        offCanvasRects.push({
          x: r.left,
          y: r.top,
          w: r.width,
          h: r.height,
          selector: cssPath(el),
        });
      }
    }

    // Check text containers that clip overflowing text
    if (!el.closest('svg') && el.tagName.toLowerCase() !== 'svg') {
      const cs = window.getComputedStyle(el);
      const clipModes = new Set(['hidden', 'clip', 'scroll', 'auto']);
      const clipsY = clipModes.has(cs.overflowY);
      const clipsX = clipModes.has(cs.overflowX);
      if ((clipsY || clipsX) && (el.innerText || '').trim().length > 0) {
        // Temporarily check if overflow exceeds client dimensions without decorative children
        const decChildren = Array.from(el.querySelectorAll('[data-decorative="true"], [aria-hidden="true"]'));
        const saved = decChildren.map(d => d.style.display);
        decChildren.forEach(d => { d.style.display = 'none'; });
        const sh = el.scrollHeight;
        const ch = el.clientHeight;
        const sw = el.scrollWidth;
        const cw = el.clientWidth;
        decChildren.forEach((d, idx) => { d.style.display = saved[idx]; });

        // Ensure this element is the immediate clipping ancestor (avoid duplicate parent/child reports)
        const yClipped = clipsY && ch > 0 && sh > ch + 4;
        const xClipped = clipsX && cw > 0 && sw > cw + 4;
        if (yClipped || xClipped) {
          clipOverflowRects.push({
            x: r.left,
            y: r.top,
            w: r.width,
            h: r.height,
            scrollW: sw,
            clientW: cw,
            scrollH: sh,
            clientH: ch,
            yClipped,
            xClipped,
            selector: cssPath(el),
          });
        }
      }
    }
  }

  // 3. Visible <img> asset check + raster geometry
  const images = [];
  for (const img of Array.from(sec.querySelectorAll('img'))) {
    const vis = getVisibilityAndOpacity(img);
    if (!vis.visible) continue;
    const r = img.getBoundingClientRect();
    if (r.width <= 1 && r.height <= 1) continue;
    const src = img.getAttribute('src') || '';
    const broken = (!src.trim()) || (!img.complete) || (img.naturalWidth === 0);
    const isSvgImg = /\.svg(?:$|\?)/i.test(src) || src.startsWith('data:image/svg+xml');
    images.push({
      x: r.left,
      y: r.top,
      w: r.width,
      h: r.height,
      src: src.slice(0, 140),
      broken,
      isSvgImg,
      naturalW: img.naturalWidth,
      naturalH: img.naturalHeight,
      decorative: isDecorative(img),
      selector: cssPath(img),
    });
  }

  // 4. Vector craft metrics (<svg> primitives + *.svg images) + INTERNAL SVG GEOMETRY AUDIT
  const svgFigures = [];
  const svgBoxEscapes = [];
  const svgStrokeTextHits = [];
  let vectorPrimitives = 0;

  for (const svg of Array.from(sec.querySelectorAll('svg'))) {
    if (svg.parentElement?.closest('svg')) continue;
    const vis = getVisibilityAndOpacity(svg);
    if (!vis.visible) continue;
    const r = svg.getBoundingClientRect();
    if (r.width <= 2 || r.height <= 2) continue;
    const decorativeSvg = isDecorative(svg);
    const prims = svg.querySelectorAll('path, rect, circle, ellipse, line, polyline, polygon, use').length;
    vectorPrimitives += prims;
    svgFigures.push({
      x: r.left,
      y: r.top,
      w: r.width,
      h: r.height,
      primitives: prims,
      decorative: decorativeSvg,
    });

    if (decorativeSvg) continue;

    // 4a. Check elements escaping the SVG viewport OR escaping a primary container <rect> inside the SVG!
    const svgArea = r.width * r.height;
    const childEls = Array.from(svg.querySelectorAll('path, rect, circle, ellipse, line, polyline, polygon, text'))
      .filter(el => !el.closest('defs, clipPath, mask, marker, symbol') && getVisibilityAndOpacity(el).visible);

    // Identify filled/stroked container <rect> frames covering >= 30% of the SVG area
    const containerRects = [];
    for (const el of childEls) {
      if (el.tagName.toLowerCase() !== 'rect') continue;
      if (el.classList.contains('background') || el.getAttribute('aria-hidden') === 'true') continue;
      const cs = window.getComputedStyle(el);
      const fillRgba = parseRgba(cs.fill);
      const strokeRgba = parseRgba(cs.stroke);
      if (fillRgba[3] < 0.15 && strokeRgba[3] < 0.15) continue;
      const br = el.getBoundingClientRect();
      if (br.width * br.height >= 0.30 * svgArea) {
        containerRects.push({ el, rect: br });
      }
    }
    containerRects.sort((a, b) => (b.rect.width * b.rect.height) - (a.rect.width * a.rect.height));
    const mainFrame = containerRects[0] || null;

    for (const el of childEls) {
      const br = el.getBoundingClientRect();
      if (br.width <= 0.5 && br.height <= 0.5) continue;
      // Skip invisible Vega-Lite layout group rects
      const cs = window.getComputedStyle(el);
      if (cs.fill === 'none' && cs.stroke === 'none' && el.tagName.toLowerCase() !== 'text') continue;

      // (i) Escapes outer <svg> viewport box (gets clipped by SVG overflow:hidden!)
      if (
        br.left < r.left - 3.0 ||
        br.top < r.top - 3.0 ||
        br.right > r.right + 3.0 ||
        br.bottom > r.bottom + 3.0
      ) {
        svgBoxEscapes.push({
          kind: 'svg_viewport_escape',
          tag: el.tagName.toLowerCase(),
          selector: cssPath(el),
          x: br.left,
          y: br.top,
          w: br.width,
          h: br.height,
          boxRect: { x: r.left, y: r.top, w: r.width, h: r.height },
        });
        continue;
      }

      // (ii) Escapes the primary card/frame <rect> inside the SVG ("iese din chenar"!)
      if (mainFrame && el !== mainFrame.el) {
        const fr = mainFrame.rect;
        // Check if element overlaps or originates inside mainFrame
        const ix0 = Math.max(br.left, fr.left);
        const iy0 = Math.max(br.top, fr.top);
        const ix1 = Math.min(br.right, fr.right);
        const iy1 = Math.min(br.bottom, fr.bottom);
        const overlapsFrame = (ix1 > ix0 + 2.0) && (iy1 > iy0 + 2.0);
        if (overlapsFrame) {
          const outL = fr.left - br.left;
          const outT = fr.top - br.top;
          const outR = br.right - fr.right;
          const outB = br.bottom - fr.bottom;
          if (outL > 3.0 || outT > 3.0 || outR > 3.0 || outB > 3.0) {
            svgBoxEscapes.push({
              kind: 'svg_container_rect_escape',
              tag: el.tagName.toLowerCase(),
              selector: cssPath(el),
              x: br.left,
              y: br.top,
              w: br.width,
              h: br.height,
              overflowPx: Math.round(Math.max(outL, outT, outR, outB) * 10) / 10,
              boxRect: { x: fr.left, y: fr.top, w: fr.width, h: fr.height },
            });
          }
        }
      }
    }

    // 4b. Check stroked curves/lines/shapes cutting directly through SVG <text> ("curba peste text"!)
    const svgTexts = childEls.filter(el => el.tagName.toLowerCase() === 'text' && (el.textContent || '').trim().length > 0);
    const strokedShapes = childEls.filter(el => {
      const tg = el.tagName.toLowerCase();
      if (!['path', 'line', 'polyline', 'polygon', 'circle', 'ellipse'].includes(tg)) return false;
      if (typeof el.isPointInStroke !== 'function') return false;
      const cs = window.getComputedStyle(el);
      const st = parseRgba(cs.stroke);
      const sw = parseFloat(cs.strokeWidth) || 0;
      return st[3] > 0.15 && sw >= 1.2;
    });

    for (const tEl of svgTexts) {
      const tr = tEl.getBoundingClientRect();
      if (tr.width < 4 || tr.height < 4) continue;
      // Skip text that intentionally has a thick background halo stroke
      const tcs = window.getComputedStyle(tEl);
      const tst = parseRgba(tcs.stroke);
      if (tst[3] > 0.5 && (parseFloat(tcs.strokeWidth) || 0) >= 2.5) continue;

      for (const sEl of strokedShapes) {
        const sr = sEl.getBoundingClientRect();
        // Ignore large enclosing boxes whose border surrounds the text without touching it
        if (
          Math.min(tr.right, sr.right) <= Math.max(tr.left, sr.left) + 1.0 ||
          Math.min(tr.bottom, sr.bottom) <= Math.max(tr.top, sr.top) + 1.0
        ) continue;

        const ctm = sEl.getScreenCTM();
        if (!ctm) continue;
        let inv;
        try { inv = ctm.inverse(); } catch { continue; }

        let hitCount = 0;
        const cols = 9, rows = 3;
        for (let rIdx = 0; rIdx < rows; rIdx++) {
          const sy = tr.top + tr.height * (0.22 + 0.28 * rIdx);
          for (let cIdx = 0; cIdx < cols; cIdx++) {
            const sx = tr.left + tr.width * ((cIdx + 0.5) / cols);
            const pt = new DOMPoint(sx, sy).matrixTransform(inv);
            try {
              if (sEl.isPointInStroke(pt)) hitCount++;
            } catch {}
          }
        }
        if (hitCount >= 1) {
          svgStrokeTextHits.push({
            text: (tEl.textContent || '').trim().slice(0, 50),
            shapeTag: sEl.tagName.toLowerCase(),
            selector: `${cssPath(sEl)} <-> ${cssPath(tEl)}`,
            hitPoints: hitCount,
            x: tr.left,
            y: tr.top,
            w: tr.width,
            h: tr.height,
          });
          break;
        }
      }
    }
  }
  const svgImgCount = images.filter(im => im.isSvgImg && !im.broken).length;
  vectorPrimitives += svgImgCount * 8;

  // 5. Infer layout_kind & structural metadata
  let layoutKind = (
    sec.getAttribute('data-layout') ||
    sec.getAttribute('data-archetype') ||
    sec.getAttribute('data-kind') ||
    ''
  ).trim();

  if (!layoutKind) {
    const genericClasses = new Set(['slide', 'on', 'active', 'present', 'section']);
    const customCls = Array.from(sec.classList).filter(c => !genericClasses.has(c));
    if (customCls.length > 0) {
      layoutKind = customCls[0];
    } else {
      const nonSvgImgs = images.filter(i => !i.isSvgImg && !i.decorative && i.w >= 180).length;
      const bigSvgs = svgFigures.filter(s => !s.decorative && s.w >= 180 && s.primitives >= 4).length;
      if (cardRects.length >= 3) layoutKind = `grid-${cardRects.length}card`;
      else if (cardRects.length === 2) layoutKind = 'split-2card';
      else if (bigSvgs >= 1 && nonSvgImgs === 0) layoutKind = 'vector-figure';
      else if (nonSvgImgs >= 1 && visibleTextChunks.length <= 4) layoutKind = 'hero-visual';
      else if (nonSvgImgs >= 1) layoutKind = 'split-media';
      else layoutKind = 'editorial-text';
    }
  }

  const fullText = visibleTextChunks.map(c => c.text).join(' ');
  const words = fullText.trim() ? fullText.trim().split(/\s+/).filter(Boolean).length : 0;

  return {
    layoutKind,
    wordCount: words,
    fullText,
    visibleTextChunks,
    groundableTextChunks,
    textRects,
    cardRects,
    offCanvasRects,
    clipOverflowRects,
    images,
    svgFigures,
    svgBoxEscapes,
    svgStrokeTextHits,
    vectorElements: vectorPrimitives,
  };
}
"""


ISOLATE_SLIDE_JS = r"""
(slideIndex) => {
  const topSections = Array.from(document.querySelectorAll('section'))
    .filter(s => !s.parentElement?.closest('section'));
  const target = topSections[slideIndex];
  if (!target) return null;

  // Clear previous kernel attributes
  document.querySelectorAll('[data-kernel-active], [data-kernel-ancestor], [data-kernel-defs]').forEach(el => {
    el.removeAttribute('data-kernel-active');
    el.removeAttribute('data-kernel-ancestor');
    el.removeAttribute('data-kernel-defs');
  });

  // Toggle .on / .active on sections so Cadru and Studio active rules fire naturally
  topSections.forEach((s, idx) => {
    if (idx === slideIndex) {
      if (!s.classList.contains('on')) { s.classList.add('on'); s.dataset.kernelAddedOn = '1'; }
      if (!s.classList.contains('active')) { s.classList.add('active'); s.dataset.kernelAddedActive = '1'; }
    } else {
      s.classList.remove('on', 'active');
    }
  });

  target.setAttribute('data-kernel-active', '1');
  let anc = target.parentElement;
  while (anc && anc !== document.documentElement) {
    anc.setAttribute('data-kernel-ancestor', '1');
    anc = anc.parentElement;
  }

  // Keep global SVG <defs> alive at 0x0 so url(#gradient/#filter) references still resolve
  document.querySelectorAll('body svg defs').forEach(defs => {
    const svg = defs.closest('svg');
    if (svg && !target.contains(svg)) {
      svg.setAttribute('data-kernel-defs', '1');
    }
  });

  let styleEl = document.getElementById('__kernel_isolate__');
  if (!styleEl) {
    styleEl = document.createElement('style');
    styleEl.id = '__kernel_isolate__';
    document.head.appendChild(styleEl);
  }
  styleEl.textContent = `
    *, *::before, *::after {
      animation-duration: 0s !important;
      animation-delay: 0s !important;
      transition-duration: 0s !important;
      transition-delay: 0s !important;
    }
    html, body {
      margin: 0 !important;
      padding: 0 !important;
      width: 1920px !important;
      height: 1080px !important;
      overflow: hidden !important;
    }
    [data-kernel-ancestor="1"] {
      margin: 0 !important;
      padding: 0 !important;
      width: 1920px !important;
      height: 1080px !important;
      max-width: 1920px !important;
      max-height: 1080px !important;
      display: block !important;
      position: relative !important;
      inset: 0 !important;
      transform: none !important;
      overflow: hidden !important;
    }
    body *:not([data-kernel-active="1"]):not([data-kernel-active="1"] *):not([data-kernel-ancestor="1"]):not([data-kernel-defs="1"]):not([data-kernel-defs="1"] *) {
      display: none !important;
    }
    [data-kernel-defs="1"] {
      position: absolute !important;
      width: 0 !important;
      height: 0 !important;
      overflow: hidden !important;
      pointer-events: none !important;
    }
    [data-kernel-active="1"] {
      width: 1920px !important;
      height: 1080px !important;
      min-width: 1920px !important;
      min-height: 1080px !important;
      max-width: 1920px !important;
      max-height: 1080px !important;
      margin: 0 !important;
      top: 0 !important;
      left: 0 !important;
      transform: none !important;
      box-sizing: border-box !important;
      box-shadow: none !important;
    }
  `;

  const computedDisp = window.getComputedStyle(target).display;
  if (computedDisp === 'none') {
    target.style.setProperty('display', 'block', 'important');
  }
  window.scrollTo(0, 0);
  return window.getComputedStyle(target).display;
}
"""


APPLY_TEXT_MASK_JS = r"""
() => {
  let mask = document.getElementById('__kernel_text_mask__');
  if (!mask) {
    mask = document.createElement('style');
    mask.id = '__kernel_text_mask__';
    document.head.appendChild(mask);
  }
  mask.textContent = `
    *, *::before, *::after, *::marker {
      color: transparent !important;
      -webkit-text-fill-color: transparent !important;
      text-shadow: none !important;
      text-decoration-color: transparent !important;
      caret-color: transparent !important;
    }
    svg text, svg tspan {
      fill: transparent !important;
      stroke: transparent !important;
    }
  `;
  // Hide gradient-clipped text backgrounds during mask capture
  document.querySelectorAll('[data-kernel-active="1"] *').forEach(el => {
    const cs = window.getComputedStyle(el);
    if (cs.webkitBackgroundClip === 'text' || cs.backgroundClip === 'text') {
      el.dataset.kernelSavedBgImg = el.style.backgroundImage || '';
      el.style.setProperty('background-image', 'none', 'important');
    }
  });
}
"""


REMOVE_TEXT_MASK_JS = r"""
() => {
  const mask = document.getElementById('__kernel_text_mask__');
  if (mask) mask.remove();
  document.querySelectorAll('[data-kernel-saved-bg-img]').forEach(el => {
    const prev = el.dataset.kernelSavedBgImg;
    if (prev) el.style.backgroundImage = prev;
    else el.style.removeProperty('background-image');
    delete el.dataset.kernelSavedBgImg;
  });
}
"""


PREPARE_PDF_JS = r"""
(slideDisplays) => {
  const iso = document.getElementById('__kernel_isolate__');
  if (iso) iso.remove();

  const topSections = Array.from(document.querySelectorAll('section'))
    .filter(s => !s.parentElement?.closest('section'));

  document.querySelectorAll('[data-kernel-active], [data-kernel-ancestor], [data-kernel-pdf-sec]').forEach(el => {
    el.removeAttribute('data-kernel-active');
    el.removeAttribute('data-kernel-ancestor');
    el.removeAttribute('data-kernel-pdf-sec');
  });

  topSections.forEach((s, idx) => {
    s.classList.add('on', 'active');
    s.setAttribute('data-kernel-pdf-sec', String(idx));
    let anc = s.parentElement;
    while (anc && anc !== document.documentElement) {
      anc.setAttribute('data-kernel-ancestor', '1');
      anc = anc.parentElement;
    }
    const disp = slideDisplays[idx] || 'block';
    s.style.setProperty('display', disp === 'none' ? 'block' : disp, 'important');
  });

  let pdfStyle = document.getElementById('__kernel_pdf__');
  if (!pdfStyle) {
    pdfStyle = document.createElement('style');
    pdfStyle.id = '__kernel_pdf__';
    document.head.appendChild(pdfStyle);
  }
  pdfStyle.textContent = `
    @page { size: 1920px 1080px; margin: 0; }
    *, *::before, *::after {
      animation-duration: 0s !important;
      transition-duration: 0s !important;
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }
    html, body {
      margin: 0 !important;
      padding: 0 !important;
      width: 1920px !important;
      height: auto !important;
      overflow: visible !important;
    }
    [data-kernel-ancestor="1"] {
      position: static !important;
      display: block !important;
      margin: 0 !important;
      padding: 0 !important;
      width: 1920px !important;
      height: auto !important;
      overflow: visible !important;
      transform: none !important;
    }
    body *:not([data-kernel-pdf-sec]):not([data-kernel-pdf-sec] *):not([data-kernel-ancestor="1"]):not([data-kernel-defs="1"]):not([data-kernel-defs="1"] *) {
      display: none !important;
    }
    [data-kernel-pdf-sec] {
      position: relative !important;
      width: 1920px !important;
      height: 1080px !important;
      min-width: 1920px !important;
      min-height: 1080px !important;
      max-width: 1920px !important;
      max-height: 1080px !important;
      margin: 0 !important;
      overflow: hidden !important;
      box-sizing: border-box !important;
      box-shadow: none !important;
      page-break-after: always !important;
      break-after: page !important;
      page-break-inside: avoid !important;
      break-inside: avoid !important;
    }
    [data-kernel-pdf-sec]:last-of-type {
      page-break-after: auto !important;
      break-after: auto !important;
    }
  `;
}
"""


# ---------------------------------------------------------------------------
# Per-Slide Axiom Audit
# ---------------------------------------------------------------------------

def _make_violation(
    slide_num: int,
    code: str,
    message: str,
    rect: dict[str, float],
    selector: str = "section",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "slide": slide_num,
        "code": code,
        "message": message,
        "rect": {
            "x": round(float(rect.get("x", 0.0)), 1),
            "y": round(float(rect.get("y", 0.0)), 1),
            "w": round(float(rect.get("w", 0.0)), 1),
            "h": round(float(rect.get("h", 0.0)), 1),
        },
        "selector": selector,
        "details": details or {},
    }


def _audit_slide(
    slide_num: int,
    dom: dict[str, Any],
    normal_rgb: np.ndarray,
    masked_rgb: np.ndarray,
    corpus: dict[str, Any] | None,
    strict_grounding: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    tol = 0.75

    # -----------------------------------------------------------------------
    # Axiom 1: BOUNDS_OVERFLOW
    # -----------------------------------------------------------------------
    reported_bounds_selectors: set[tuple[str, str]] = set()

    for tr in dom["textRects"]:
        rx0, ry0 = tr["x"], tr["y"]
        rx1, ry1 = rx0 + tr["w"], ry0 + tr["h"]
        if rx0 < SAFE_X0 - tol or ry0 < SAFE_Y0 - tol or rx1 > SAFE_X1 + tol or ry1 > SAFE_Y1 + tol:
            key = ("text", tr["selector"])
            if key not in reported_bounds_selectors:
                reported_bounds_selectors.add(key)
                violations.append(
                    _make_violation(
                        slide_num,
                        "BOUNDS_OVERFLOW",
                        (
                            f"Leaf text '{tr['text'][:42]}' at [{rx0:.1f}, {ry0:.1f}, {rx1:.1f}, {ry1:.1f}] "
                            f"extends outside safe canvas [{SAFE_X0:.0f}, {SAFE_Y0:.0f}, {SAFE_X1:.0f}, {SAFE_Y1:.0f}]"
                        ),
                        tr,
                        tr["selector"],
                        {"kind": "leaf_text", "text": tr["text"][:60]},
                    )
                )

    for cr in dom["cardRects"]:
        rx0, ry0 = cr["x"], cr["y"]
        rx1, ry1 = rx0 + cr["w"], ry0 + cr["h"]
        if rx0 < SAFE_X0 - tol or ry0 < SAFE_Y0 - tol or rx1 > SAFE_X1 + tol or ry1 > SAFE_Y1 + tol:
            key = ("card", cr["selector"])
            if key not in reported_bounds_selectors:
                reported_bounds_selectors.add(key)
                violations.append(
                    _make_violation(
                        slide_num,
                        "BOUNDS_OVERFLOW",
                        (
                            f"Card '{cr['selector']}' at [{rx0:.1f}, {ry0:.1f}, {rx1:.1f}, {ry1:.1f}] "
                            f"extends outside safe canvas [{SAFE_X0:.0f}, {SAFE_Y0:.0f}, {SAFE_X1:.0f}, {SAFE_Y1:.0f}]"
                        ),
                        cr,
                        cr["selector"],
                        {"kind": "card"},
                    )
                )

    for oc in dom["offCanvasRects"]:
        key = ("offcanvas", oc["selector"])
        if key not in reported_bounds_selectors and ("card", oc["selector"]) not in reported_bounds_selectors:
            reported_bounds_selectors.add(key)
            rx0, ry0 = oc["x"], oc["y"]
            rx1, ry1 = rx0 + oc["w"], ry0 + oc["h"]
            violations.append(
                _make_violation(
                    slide_num,
                    "BOUNDS_OVERFLOW",
                    (
                        f"Element '{oc['selector']}' at [{rx0:.1f}, {ry0:.1f}, {rx1:.1f}, {ry1:.1f}] "
                        f"is positioned off-canvas outside [0, 0, 1920, 1080]"
                    ),
                    oc,
                    oc["selector"],
                    {"kind": "off_canvas"},
                )
            )

    for cl in dom["clipOverflowRects"]:
        violations.append(
            _make_violation(
                slide_num,
                "BOUNDS_OVERFLOW",
                (
                    f"Container '{cl['selector']}' clips overflowing content "
                    f"(scroll={cl['scrollW']}x{cl['scrollH']} vs client={cl['clientW']}x{cl['clientH']})"
                ),
                cl,
                cl["selector"],
                {
                    "kind": "clipped_container",
                    "scrollW": cl["scrollW"],
                    "clientW": cl["clientW"],
                    "scrollH": cl["scrollH"],
                    "clientH": cl["clientH"],
                },
            )
        )

    for esc_item in dom.get("svgBoxEscapes") or []:
        violations.append(
            _make_violation(
                slide_num,
                "SVG_BOX_ESCAPE",
                (
                    f"SVG <{esc_item['tag']}> ('{esc_item['selector']}') escapes its enclosing frame/viewBox "
                    f"by {esc_item.get('overflowPx', '?')}px!"
                ),
                esc_item,
                esc_item["selector"],
                {"kind": esc_item["kind"], "boxRect": esc_item.get("boxRect")},
            )
        )

    for hit_item in dom.get("svgStrokeTextHits") or []:
        violations.append(
            _make_violation(
                slide_num,
                "SVG_STROKE_THROUGH_TEXT",
                (
                    f"SVG <{hit_item['shapeTag']}> stroke cuts directly across text "
                    f"'{hit_item['text']}' ({hit_item['hitPoints']} sample hits)"
                ),
                hit_item,
                hit_item["selector"],
                {"text": hit_item["text"], "hit_points": hit_item["hitPoints"]},
            )
        )

    # -----------------------------------------------------------------------
    # Axiom 2: TEXT_COLLISION
    # -----------------------------------------------------------------------
    seen_owner_pairs: set[tuple[int, int]] = set()
    t_rects = dom["textRects"]
    for i in range(len(t_rects)):
        a = t_rects[i]
        area_a = a["w"] * a["h"]
        if area_a <= 4.0:
            continue
        for j in range(i + 1, len(t_rects)):
            b = t_rects[j]
            area_b = b["w"] * b["h"]
            if area_b <= 4.0:
                continue

            if a["ownerId"] == b["ownerId"]:
                # Same inline block: only flag if broken line-height causes vertical line smash (>35%)
                y_ov = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                x_ov = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                min_h = min(a["h"], b["h"])
                if x_ov > 24.0 and y_ov > 0.38 * min_h and abs(a["y"] - b["y"]) > 2.0:
                    pair = (a["ownerId"], b["ownerId"])
                    if pair not in seen_owner_pairs:
                        seen_owner_pairs.add(pair)
                        violations.append(
                            _make_violation(
                                slide_num,
                                "TEXT_COLLISION",
                                f"Intra-block line collision inside '{a['selector']}' ('{a['text'][:24]}' / '{b['text'][:24]}')",
                                a,
                                a["selector"],
                            )
                        )
                continue

            # Skip sub-11px internal SVG math sub/superscripts
            if a["inSvg"] and b["inSvg"] and min(a["fontPx"], b["fontPx"]) < 11.0:
                continue

            inter = rect_intersection_area(a, b)
            if inter <= 0.0:
                continue
            ratio = inter / min(area_a, area_b)
            if ratio > 0.08:
                pair = (min(a["ownerId"], b["ownerId"]), max(a["ownerId"], b["ownerId"]))
                if pair not in seen_owner_pairs:
                    seen_owner_pairs.add(pair)
                    u_x0 = min(a["x"], b["x"])
                    u_y0 = min(a["y"], b["y"])
                    u_x1 = max(a["x"] + a["w"], b["x"] + b["w"])
                    u_y1 = max(a["y"] + a["h"], b["y"] + b["h"])
                    violations.append(
                        _make_violation(
                            slide_num,
                            "TEXT_COLLISION",
                            (
                                f"Text box '{a['text'][:28]}' overlaps '{b['text'][:28]}' "
                                f"by {ratio * 100:.1f}% (> 8%)"
                            ),
                            {"x": u_x0, "y": u_y0, "w": u_x1 - u_x0, "h": u_y1 - u_y0},
                            f"{a['selector']} <-> {b['selector']}",
                            {"overlap_ratio": round(ratio, 3)},
                        )
                    )

    # -----------------------------------------------------------------------
    # Axiom 3: LOW_CONTRAST & NOISY_TEXT_BG (Pixel-Level Normal vs Text-Masked)
    # -----------------------------------------------------------------------
    contrasts: list[float] = []
    font_sizes: list[float] = []
    seen_contrast_owners: set[tuple[str, int]] = set()

    for tr in t_rects:
        font_px = float(tr["fontPx"])
        font_sizes.append(font_px)

        # Skip tiny (<11.5px) internal SVG tick marks or stroked-halo SVG labels
        if tr["inSvg"] and (font_px < 11.5 or tr["hasSvgHalo"]):
            continue

        ix0 = max(0, int(round(tr["x"])))
        iy0 = max(0, int(round(tr["y"])))
        ix1 = min(VIEWPORT_W, int(round(tr["x"] + tr["w"])))
        iy1 = min(VIEWPORT_H, int(round(tr["y"] + tr["h"])))
        if ix1 - ix0 < 2 or iy1 - iy0 < 2:
            continue

        # Inset 1px when wide/tall enough to avoid border-edge anti-aliasing
        sx0 = ix0 + 1 if (ix1 - ix0) >= 6 else ix0
        sy0 = iy0 + 1 if (iy1 - iy0) >= 6 else iy0
        sx1 = ix1 - 1 if (ix1 - ix0) >= 6 else ix1
        sy1 = iy1 - 1 if (iy1 - iy0) >= 6 else iy1

        bg_patch = masked_rgb[sy0:sy1, sx0:sx1].reshape(-1, 3).astype(np.float64)
        if bg_patch.shape[0] == 0:
            continue

        bg_med = np.median(bg_patch, axis=0)
        alpha = float(tr["alpha"])
        fg_raw = np.asarray(tr["color"], dtype=np.float64)

        # If gradient-clipped text, estimate foreground color from pixels that changed between normal & masked
        if tr.get("clipTextBg"):
            norm_patch = normal_rgb[sy0:sy1, sx0:sx1].reshape(-1, 3).astype(np.float64)
            diff = np.linalg.norm(norm_patch - bg_patch, axis=1)
            glyph_px = norm_patch[diff > 18.0]
            if len(glyph_px) > 0:
                fg_eff = np.median(glyph_px, axis=0)
            else:
                fg_eff = alpha * fg_raw + (1.0 - alpha) * bg_med
        else:
            fg_eff = alpha * fg_raw + (1.0 - alpha) * bg_med

        lum_fg = float(srgb_to_rel_luminance(fg_eff))
        lum_bg_med = float(srgb_to_rel_luminance(bg_med))
        c_ratio = float(wcag_contrast_from_lum(lum_fg, lum_bg_med))
        contrasts.append(c_ratio)

        min_req = 3.0 if font_px >= 26.0 else 4.2
        if c_ratio < min_req:
            ckey = ("LOW_CONTRAST", tr["ownerId"])
            if ckey not in seen_contrast_owners:
                seen_contrast_owners.add(ckey)
                violations.append(
                    _make_violation(
                        slide_num,
                        "LOW_CONTRAST",
                        (
                            f"Text '{tr['text'][:36]}' ({font_px:.1f}px) has WCAG contrast "
                            f"{c_ratio:.2f}:1 < {min_req:.1f}:1 against background rgb({bg_med[0]:.0f},{bg_med[1]:.0f},{bg_med[2]:.0f})"
                        ),
                        tr,
                        tr["selector"],
                        {
                            "contrast": round(c_ratio, 2),
                            "required": min_req,
                            "font_px": round(font_px, 1),
                            "fg_rgb": [int(round(x)) for x in fg_eff],
                            "bg_median_rgb": [int(round(x)) for x in bg_med],
                        },
                    )
                )

        # NOISY_TEXT_BG check: if rendered background under text has high luminance variance
        # (lum_std > 0.22, meaning no protective solid/scrim plate is present) AND worst-10% contrast < 2.5:1
        if not tr["inSvg"] and bg_patch.shape[0] >= 16:
            bg_lums = srgb_to_rel_luminance(bg_patch)
            lum_std = float(np.std(bg_lums))
            if lum_std > 0.22:
                fg_per_px = alpha * fg_raw[None, :] + (1.0 - alpha) * bg_patch
                fg_lums = srgb_to_rel_luminance(fg_per_px)
                px_contrasts = wcag_contrast_from_lum(fg_lums, bg_lums)
                p10_contrast = float(np.percentile(px_contrasts, 10))
                if p10_contrast < 2.5:
                    nkey = ("NOISY_TEXT_BG", tr["ownerId"])
                    if nkey not in seen_contrast_owners:
                        seen_contrast_owners.add(nkey)
                        violations.append(
                            _make_violation(
                                slide_num,
                                "NOISY_TEXT_BG",
                                (
                                    f"Un-plated text '{tr['text'][:36]}' sits over noisy background "
                                    f"(lum_std={lum_std:.2f} > 0.22, p10_contrast={p10_contrast:.2f}:1 < 2.5:1)"
                                ),
                                tr,
                                tr["selector"],
                                {
                                    "lum_std": round(lum_std, 3),
                                    "p10_contrast": round(p10_contrast, 2),
                                },
                            )
                        )

    # -----------------------------------------------------------------------
    # Axiom 4: BROKEN_ASSET_OR_SORRY
    # -----------------------------------------------------------------------
    for im in dom["images"]:
        if im["broken"]:
            violations.append(
                _make_violation(
                    slide_num,
                    "BROKEN_ASSET_OR_SORRY",
                    f"Broken visible <img> asset (src='{im['src']}', naturalWidth={im['naturalW']})",
                    im,
                    im["selector"],
                    {"kind": "broken_img", "src": im["src"]},
                )
            )

    seen_sorry: set[tuple[str, str]] = set()
    for chunk in dom["visibleTextChunks"]:
        txt = chunk["text"]
        for pat, label in SORRY_PATTERNS:
            if pat.search(txt):
                skey = (label, chunk["selector"])
                if skey not in seen_sorry:
                    seen_sorry.add(skey)
                    violations.append(
                        _make_violation(
                            slide_num,
                            "BROKEN_ASSET_OR_SORRY",
                            f"Placeholder/sorry token '{label}' found in '{txt[:50]}'",
                            chunk["parentRect"],
                            chunk["selector"],
                            {"kind": "placeholder", "token": label},
                        )
                    )

    # -----------------------------------------------------------------------
    # Axiom 5: UNGROUNDED_NUMBER
    # -----------------------------------------------------------------------
    checked_numbers = 0
    ungrounded_numbers = 0
    if corpus is not None and strict_grounding:
        seen_nums: set[str] = set()
        for chunk in dom["groundableTextChunks"]:
            for raw_tok, digits in extract_significant_numbers(chunk["text"]):
                checked_numbers += 1
                if not is_number_grounded(raw_tok, digits, corpus):
                    ungrounded_numbers += 1
                    if digits not in seen_nums:
                        seen_nums.add(digits)
                        violations.append(
                            _make_violation(
                                slide_num,
                                "UNGROUNDED_NUMBER",
                                f"Significant number '{raw_tok}' ({digits}) not grounded in bundle.json corpus",
                                chunk["rect"],
                                chunk["selector"],
                                {"raw_number": raw_tok, "digits": digits},
                            )
                        )

    min_contrast = round(min(contrasts), 2) if contrasts else 21.0
    min_font_px = round(min(font_sizes), 1) if font_sizes else 18.0
    max_font_px = round(max(font_sizes), 1) if font_sizes else 18.0
    ws_ratio = compute_whitespace_ratio(normal_rgb)
    raster_count = sum(1 for im in dom["images"] if not im["isSvgImg"] and not im["broken"] and not im["decorative"])

    metrics = {
        "slide": slide_num,
        "layout_kind": dom["layoutKind"],
        "word_count": int(dom["wordCount"]),
        "min_contrast": min_contrast,
        "min_font_px": min_font_px,
        "max_font_px": max_font_px,
        "whitespace_ratio": ws_ratio,
        "vector_elements": int(dom["vectorElements"]),
        "raster_images": raster_count,
        "checked_numbers": checked_numbers,
        "ungrounded_numbers": ungrounded_numbers,
        "passed": len(violations) == 0,
        "violations": violations,
    }
    return violations, metrics


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def verify_deck(
    deck_html_path: Path | str,
    bundle_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    export_pdf: bool = True,
    strict_grounding: bool = True,
) -> dict[str, Any]:
    """Render an HTML slide deck in headless Chrome and verify all 5 visual physics axioms."""
    deck_path = Path(deck_html_path).resolve()
    if not deck_path.is_file():
        raise FileNotFoundError(f"Deck HTML not found: {deck_path}")

    target_dir = Path(out_dir).resolve() if out_dir is not None else deck_path.parent
    slides_dir = target_dir / "slides_png"
    diag_dir = target_dir / "diagnostics"
    slides_dir.mkdir(parents=True, exist_ok=True)

    corpus = build_grounding_corpus(Path(bundle_path) if bundle_path is not None else None)

    all_violations: list[dict[str, Any]] = []
    per_slide: list[dict[str, Any]] = []
    slide_displays: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME_EXECUTABLE,
            args=CHROME_ARGS,
        )
        context = browser.new_context(
            viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
            device_scale_factor=1,
        )
        page = context.new_page()
        page.emulate_media(media="screen")
        page.goto(deck_path.as_uri(), wait_until="load", timeout=60000)
        page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
        page.wait_for_timeout(80)

        slide_count = int(
            page.evaluate(
                "() => Array.from(document.querySelectorAll('section')).filter(s => !s.parentElement?.closest('section')).length"
            )
        )

        # Clean stale PNGs if re-running on fewer slides
        for old_png in slides_dir.glob("slide_*.png"):
            m = re.match(r"slide_(\d+)\.png$", old_png.name)
            if m and int(m.group(1)) > slide_count:
                old_png.unlink(missing_ok=True)

        for idx in range(slide_count):
            slide_num = idx + 1
            active_disp = page.evaluate(ISOLATE_SLIDE_JS, idx)
            slide_displays.append(active_disp or "block")
            page.wait_for_timeout(20)

            dom_info = page.evaluate(DOM_EXTRACT_JS, idx)
            if not isinstance(dom_info, dict):
                continue
            normal_bytes = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": VIEWPORT_W, "height": VIEWPORT_H})
            slide_png_path = slides_dir / f"slide_{slide_num:02d}.png"
            slide_png_path.write_bytes(normal_bytes)

            page.evaluate(APPLY_TEXT_MASK_JS)
            masked_bytes = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": VIEWPORT_W, "height": VIEWPORT_H})
            page.evaluate(REMOVE_TEXT_MASK_JS)

            normal_rgb = np.asarray(Image.open(io.BytesIO(normal_bytes)).convert("RGB"))
            masked_rgb = np.asarray(Image.open(io.BytesIO(masked_bytes)).convert("RGB"))

            slide_violations, slide_metrics = _audit_slide(
                slide_num=slide_num,
                dom=dom_info,
                normal_rgb=normal_rgb,
                masked_rgb=masked_rgb,
                corpus=corpus,
                strict_grounding=strict_grounding,
            )

            defect_path = diag_dir / f"slide_{slide_num:02d}_defect.png"
            if slide_violations:
                render_diagnostic_png(normal_bytes, slide_num, slide_violations, defect_path)
                slide_metrics["diagnostic_png"] = str(defect_path)
            else:
                if defect_path.is_file():
                    defect_path.unlink(missing_ok=True)

            all_violations.extend(slide_violations)
            per_slide.append(slide_metrics)

        pdf_path: Path | None = None
        if export_pdf and slide_count > 0:
            pdf_path = target_dir / "deck.pdf"
            page.evaluate(PREPARE_PDF_JS, slide_displays)
            page.wait_for_timeout(40)
            page.pdf(
                path=str(pdf_path),
                width=f"{VIEWPORT_W}px",
                height=f"{VIEWPORT_H}px",
                print_background=True,
                prefer_css_page_size=False,
                margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
            )

        browser.close()

    passed_slides = sum(1 for s in per_slide if s["passed"])
    pass_rate_pct = round(100.0 * passed_slides / slide_count, 2) if slide_count > 0 else 0.0

    report: dict[str, Any] = {
        "passed": (slide_count > 0 and len(all_violations) == 0),
        "slide_count": slide_count,
        "passed_slides": passed_slides,
        "pass_rate_pct": pass_rate_pct,
        "deck_html": str(deck_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
        "violations": all_violations,
        "per_slide": per_slide,
    }

    report_path = target_dir / "kernel_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 -m studio.physics_kernel <deck.html> [--bundle bundle.json] [--out out_dir] [--no-pdf]")
        sys.exit(2)

    deck_arg = Path(sys.argv[1])
    bundle_arg = Path(sys.argv[sys.argv.index("--bundle") + 1]) if "--bundle" in sys.argv else None
    out_arg = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    export_pdf = "--no-pdf" not in sys.argv

    res = verify_deck(deck_arg, bundle_path=bundle_arg, out_dir=out_arg, export_pdf=export_pdf)
    print(
        f"Physics Kernel: {'PASS' if res['passed'] else 'FAIL'} | "
        f"{res['passed_slides']}/{res['slide_count']} slides ({res['pass_rate_pct']}%) | "
        f"{len(res['violations'])} violation(s)"
    )
    for v in res["violations"][:20]:
        print(f"  [Slide {v['slide']:02d}] {v['code']}: {v['message']}")
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
