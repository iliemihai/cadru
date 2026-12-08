"""Chromium DOM Physics Kernel & Crisp PNG/Vector PDF Renderer (Master Plan v6.5).

Renders free-form HTML+CSS+Inline SVG posters, 1920x1080 presentation decks, and
custom HTML+SVG charts inside the shared persistent Chromium browser pool using
100% local SIL-OFL fonts from `fonts/` (ZERO network font fetches).

Provides deterministic in-page DOM physics auditing:
  1. Text-on-text overlap (>15% bbox intersection between distinct text owners)
  2. Clipping / horizontal & fixed-canvas vertical overflow
  3. Broken / empty inline SVGs
  4. Local `@font-face` loaded verification (`document.fonts`)
  5. WCAG 2.1 contrast check (<4.0:1 body, <3.0:1 large headings >= 24px)
  6. SVG text-on-text overlap (`SVG_TEXT_OVERLAP`), SVG-vs-HTML collision (`SVG_HTML_COLLISION`),
     SVG viewport / pill clearance clip (`SVG_TEXT_CLIP`), and template-leak scan (`TEMPLATE_LEAK`)
  7. Exact per-plate / per-slide attribution (`[data-plate-id]`, `[data-slide-num]`)
  8. Fail-open multimodal vision pixel critic (`run_vision_pixel_critic`)
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from studio.browser_pool import (
    _detect_svg_font_families,
    _load_manifest,
    build_active_fonts_css,
    get_browser_pool,
)


_DOC_START_RE = re.compile(r"^\s*(?:<!doctype\s+html|<html\b)", re.IGNORECASE)
_HEAD_OPEN_RE = re.compile(r"<head\b[^>]*>", re.IGNORECASE)
_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)
_MATH_SYMBOL_FALLBACK_FAMILIES: tuple[str, ...] = (
    "STIX Two Math",
    "Noto Sans Symbols 2",
)


def _available_math_symbol_families() -> list[str]:
    """Return local math/symbol fallback families present in `fonts/manifest.json`."""
    try:
        manifest = _load_manifest()
        entries = manifest.get("entries") or []
        present = {
            str(e.get("family") or "").strip().lower(): str(e.get("family") or "").strip()
            for e in entries
            if e.get("family")
        }
        return [
            present[fam.lower()]
            for fam in _MATH_SYMBOL_FALLBACK_FAMILIES
            if fam.lower() in present
        ]
    except Exception:
        return list(_MATH_SYMBOL_FALLBACK_FAMILIES)


def _merge_active_families(
    active_families: list[str] | tuple[str, ...] | None,
    *markup_chunks: str,
) -> list[str]:
    """Combine explicitly requested families with detected & math/symbol fallback manifest families."""
    out: list[str] = []
    seen: set[str] = set()
    for fam in (active_families or []):
        clean = str(fam or "").strip().strip("'\"")
        if clean and clean.lower() not in seen:
            out.append(clean)
            seen.add(clean.lower())
    chunks = [c for c in markup_chunks if c]
    if chunks:
        try:
            detected = _detect_svg_font_families(chunks)
            for fam in detected:
                if fam.lower() not in seen:
                    out.append(fam)
                    seen.add(fam.lower())
        except Exception:
            pass
    for math_fam in _available_math_symbol_families():
        if math_fam.lower() not in seen:
            out.append(math_fam)
            seen.add(math_fam.lower())
    return out


def _ensure_math_symbol_font_faces(fonts_css: str) -> str:
    """Guarantee @font-face declarations for available math/symbol fallback families are present."""
    css = fonts_css or ""
    low = css.lower()
    missing = [
        fam
        for fam in _available_math_symbol_families()
        if f"'{fam.lower()}'" not in low and f'"{fam.lower()}"' not in low
    ]
    if not missing:
        return css
    try:
        extra = build_active_fonts_css(missing)
    except Exception:
        extra = ""
    if not extra:
        return css
    return f"{css}\n{extra}".strip() if css else extra


def build_standalone_html_doc(
    body_html: str,
    style_tokens_css: str,
    active_families: list[str],
    *,
    width_px: int,
    height_px: int | None = None,
    extra_css: str = "",
) -> str:
    """Wrap HTML+CSS+Inline SVG in a self-contained document with local @font-face rules."""
    w = max(64, int(width_px))
    h_rule = f"height: {int(height_px)}px;" if height_px is not None else "height: auto;"
    eff_families = _merge_active_families(active_families, style_tokens_css, extra_css, body_html)
    fonts_css = _ensure_math_symbol_font_faces(build_active_fonts_css(eff_families or None))

    base_css = (
        "*, *::before, *::after { box-sizing: border-box; }\n"
        "html, body {\n"
        "  margin: 0;\n"
        "  padding: 0;\n"
        f"  width: {w}px;\n"
        f"  {h_rule}\n"
        "  -webkit-print-color-adjust: exact;\n"
        "  print-color-adjust: exact;\n"
        "  text-rendering: geometricPrecision;\n"
        "  -webkit-font-smoothing: antialiased;\n"
        "}\n"
        "img, svg { display: block; }\n"
        "svg { max-width: 100%; }\n"
    )

    tokens_block = f"<style id=\"__vb_style_tokens\">\n{style_tokens_css}\n</style>\n" if style_tokens_css else ""
    extra_block = f"<style id=\"__vb_extra_css\">\n{extra_css}\n</style>\n" if extra_css else ""

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
        f"<style id=\"__vb_local_fonts\">\n{fonts_css}\n</style>\n"
        f"<style id=\"__vb_base_reset\">\n{base_css}</style>\n"
        f"{tokens_block}"
        f"{extra_block}"
        "</head>\n"
        "<body>\n"
        f"{body_html or ''}\n"
        "</body>\n"
        "</html>\n"
    )


def _ensure_full_html_with_fonts(
    html_text: str,
    active_families: list[str] | None,
    *,
    width_px: int,
    height_px: int | None = None,
) -> str:
    """Ensure input is a full HTML document with embedded local @font-face rules."""
    raw = html_text or ""
    if not _DOC_START_RE.search(raw[:512]):
        return build_standalone_html_doc(
            raw,
            "",
            list(active_families or []),
            width_px=width_px,
            height_px=height_px,
        )
    if "@font-face" in raw:
        raw_low = raw.lower()
        missing_math = [
            fam
            for fam in _available_math_symbol_families()
            if f"'{fam.lower()}'" not in raw_low and f'"{fam.lower()}"' not in raw_low
        ]
        if not missing_math:
            return raw
        extra_math_css = build_active_fonts_css(missing_math)
        if not extra_math_css:
            return raw
        math_tag = f"<style id=\"__vb_math_fallback_fonts\">\n{extra_math_css}\n</style>\n"
        if _HEAD_OPEN_RE.search(raw):
            return _HEAD_OPEN_RE.sub(lambda m: m.group(0) + "\n" + math_tag, raw, count=1)
        if _HEAD_CLOSE_RE.search(raw):
            return _HEAD_CLOSE_RE.sub(math_tag + "</head>", raw, count=1)
        return math_tag + raw
    eff_families = _merge_active_families(active_families, raw)
    fonts_css = _ensure_math_symbol_font_faces(build_active_fonts_css(eff_families or None))
    style_tag = (
        f"<style id=\"__vb_local_fonts\">\n{fonts_css}\n</style>\n"
        "<style id=\"__vb_print_exact\">html,body{-webkit-print-color-adjust:exact;print-color-adjust:exact;}</style>\n"
    )
    if _HEAD_OPEN_RE.search(raw):
        return _HEAD_OPEN_RE.sub(lambda m: m.group(0) + "\n" + style_tag, raw, count=1)
    if _HEAD_CLOSE_RE.search(raw):
        return _HEAD_CLOSE_RE.sub(style_tag + "</head>", raw, count=1)
    return style_tag + raw


_DOM_AUDIT_JS = r"""
async ({ canvasW, canvasH, containerSelector }) => {
  if (document.fonts) {
    try {
      await Promise.all([...document.fonts].map(f => {
        if (f.status === 'loaded') return Promise.resolve();
        return Promise.resolve();
      }));
      await document.fonts.ready;
    } catch (_) {}
  }

  const root = containerSelector
    ? (document.querySelector(containerSelector) || document.body)
    : document.body;
  if (!root) {
    return {
      violations: [{
        code: 'MISSING_CONTAINER',
        severity: 'error',
        message: `Container not found: ${containerSelector}`,
        target_id: null,
        plate_id: null,
        slide_num: null,
        selector: containerSelector || 'body',
        text: '',
        rect: null,
        details: {},
      }],
      fonts_loaded: [],
      measured_width: 0,
      measured_height: 0,
    };
  }

  const rootRect = root.getBoundingClientRect();
  const baseLeft = rootRect.left;
  const baseTop = rootRect.top;
  const effW = Number(canvasW) || Math.round(rootRect.width) || window.innerWidth;
  const hasFixedH = (canvasH !== null && canvasH !== undefined && Number(canvasH) > 0);
  const effH = hasFixedH ? Number(canvasH) : null;

  function parseRgba(str) {
    if (!str || str === 'none' || str === 'transparent') return [0, 0, 0, 0];
    const m = str.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)(?:[,/\s]+([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [
      parseFloat(m[1]),
      parseFloat(m[2]),
      parseFloat(m[3]),
      m[4] !== undefined ? parseFloat(m[4]) : 1.0,
    ];
  }

  function compositeOver(fg, bg) {
    const a = Math.max(0, Math.min(1, fg[3]));
    const ba = Math.max(0, Math.min(1, bg[3]));
    const outA = a + ba * (1 - a);
    if (outA <= 1e-6) return [255, 255, 255, 0];
    const r = (fg[0] * a + bg[0] * ba * (1 - a)) / outA;
    const g = (fg[1] * a + bg[1] * ba * (1 - a)) / outA;
    const b = (fg[2] * a + bg[2] * ba * (1 - a)) / outA;
    return [r, g, b, outA];
  }

  function relLuminance(rgb) {
    const chan = rgb.slice(0, 3).map(v => {
      const s = Math.max(0, Math.min(1, v / 255));
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * chan[0] + 0.7152 * chan[1] + 0.0722 * chan[2];
  }

  function wcagContrast(fgRgb, bgRgb) {
    const l1 = relLuminance(fgRgb);
    const l2 = relLuminance(bgRgb);
    const hi = Math.max(l1, l2);
    const lo = Math.min(l1, l2);
    return (hi + 0.05) / (lo + 0.05);
  }

  function isDecorative(el) {
    return !!el.closest('[data-decorative="true"], [aria-hidden="true"]');
  }

  function getVisibility(el) {
    let cur = el;
    let effOpacity = 1.0;
    while (cur && cur.nodeType === 1) {
      const cs = window.getComputedStyle(cur);
      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') {
        return { visible: false, opacity: 0 };
      }
      const op = parseFloat(cs.opacity);
      if (!Number.isNaN(op)) effOpacity *= op;
      if (effOpacity < 0.05) return { visible: false, opacity: effOpacity };
      if (cur === document.documentElement) break;
      cur = cur.parentElement;
    }
    return { visible: true, opacity: effOpacity };
  }

  function getAttribution(el) {
    const target = el && el.nodeType === 1 ? el : root;
    const host = target.closest('[data-plate-id], [data-slide-num]') || root.closest('[data-plate-id], [data-slide-num]');
    const plateId = host ? (host.getAttribute('data-plate-id') || null) : null;
    const slideNum = host ? (host.getAttribute('data-slide-num') || null) : null;
    const targetId = plateId || (slideNum ? String(slideNum) : null);
    return { plate_id: plateId, slide_num: slideNum, target_id: targetId };
  }

  function cssPath(el) {
    if (!el || el === root) return containerSelector || 'body';
    const parts = [];
    let cur = el;
    while (cur && cur !== root && parts.length < 4) {
      let tag = cur.tagName ? cur.tagName.toLowerCase() : 'node';
      if (cur.id) {
        parts.unshift(`${tag}#${cur.id}`);
        break;
      }
      const clsStr = typeof cur.className === 'string'
        ? cur.className
        : (cur.className && typeof cur.className.baseVal === 'string' ? cur.className.baseVal : '');
      const cls = clsStr.trim().split(/\s+/).filter(Boolean).slice(0, 2);
      if (cls.length) tag += '.' + cls.join('.');
      parts.unshift(tag);
      cur = cur.parentElement;
    }
    return parts.join(' > ') || (containerSelector || 'body');
  }

  function relRect(r) {
    return {
      x: Math.round((r.left - baseLeft) * 10) / 10,
      y: Math.round((r.top - baseTop) * 10) / 10,
      w: Math.round(r.width * 10) / 10,
      h: Math.round(r.height * 10) / 10,
    };
  }

  function getEffectiveBackground(el, rectForSvg) {
    const inSvg = !!el.closest('svg');
    // For SVG <text>, check if an earlier sibling/ancestor-group SVG shape sits behind the text center
    if (inSvg && rectForSvg) {
      const svgEl = el.closest('svg');
      const cx = rectForSvg.left + rectForSvg.width / 2;
      const cy = rectForSvg.top + rectForSvg.height / 2;
      if (svgEl) {
        const shapes = Array.from(svgEl.querySelectorAll('rect, circle, ellipse, polygon, path'));
        const textNodeEl = el.closest('text') || el;
        let topShapeBg = null;
        let complexBg = false;
        for (const sh of shapes) {
          // Only consider shapes painted before this text in DOM order
          const pos = sh.compareDocumentPosition(textNodeEl);
          if (!(pos & Node.DOCUMENT_POSITION_FOLLOWING)) continue;
          const svis = getVisibility(sh);
          if (!svis.visible) continue;
          const sr = sh.getBoundingClientRect();
          if (cx >= sr.left && cx <= sr.right && cy >= sr.top && cy <= sr.bottom) {
            const scs = window.getComputedStyle(sh);
            const rawFill = scs.fill || sh.getAttribute('fill') || '';
            if (rawFill.includes('url(')) {
              complexBg = true;
              continue;
            }
            const parsed = parseRgba(rawFill);
            const fillOp = parseFloat(scs.fillOpacity);
            const effA = (parsed ? parsed[3] : 0) * (Number.isNaN(fillOp) ? 1 : fillOp) * svis.opacity;
            if (parsed && effA > 0.05) {
              topShapeBg = topShapeBg
                ? compositeOver([parsed[0], parsed[1], parsed[2], effA], topShapeBg)
                : [parsed[0], parsed[1], parsed[2], effA];
              complexBg = false;
            }
          }
        }
        if (complexBg) return { color: null, uncertain: true };
        if (topShapeBg && topShapeBg[3] >= 0.85) {
          return { color: topShapeBg, uncertain: false };
        }
      }
    }

    const layers = [];
    let cur = el;
    let uncertain = false;
    while (cur && cur.nodeType === 1) {
      const cs = window.getComputedStyle(cur);
      if (cs.backgroundImage && cs.backgroundImage !== 'none') {
        uncertain = true;
      }
      const bg = parseRgba(cs.backgroundColor);
      const op = parseFloat(cs.opacity);
      const layerAlpha = (bg ? bg[3] : 0) * (Number.isNaN(op) ? 1 : op);
      if (bg && layerAlpha > 0.01) {
        layers.push([bg[0], bg[1], bg[2], layerAlpha]);
        if (layerAlpha >= 0.99) {
          if (cur === el && cs.backgroundImage && cs.backgroundImage !== 'none') {
            return { color: null, uncertain: true };
          }
          break;
        }
      }
      if (cur === document.documentElement) break;
      cur = cur.parentElement;
    }

    if (uncertain && layers.length === 0) {
      return { color: null, uncertain: true };
    }

    // Composite from bottom (white default canvas) to top
    let acc = [255, 255, 255, 1];
    for (let i = layers.length - 1; i >= 0; i--) {
      acc = compositeOver(layers[i], acc);
    }
    return { color: acc, uncertain };
  }

  // Assign stable box owner IDs so inline spans inside one flow block never collide with each other
  const ownerMap = new WeakMap();
  let nextOwnerId = 1;
  function getBoxOwner(el) {
    if (el.closest('svg')) {
      const svgText = el.closest('text') || el;
      if (!ownerMap.has(svgText)) ownerMap.set(svgText, nextOwnerId++);
      return { id: ownerMap.get(svgText), el: svgText };
    }
    let cur = el;
    while (cur && cur !== root) {
      const cs = window.getComputedStyle(cur);
      if (!(cs.display === 'inline' && cs.position === 'static')) break;
      cur = cur.parentElement;
    }
    const target = cur || root;
    if (!ownerMap.has(target)) ownerMap.set(target, nextOwnerId++);
    return { id: ownerMap.get(target), el: target };
  }

  const violations = [];
  const textBoxes = [];
  const checkedClipEls = new Set();

  // 1. Collect visible text leaf nodes
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let tNode;
  while ((tNode = walker.nextNode())) {
    const raw = tNode.nodeValue || '';
    if (!/\S/.test(raw)) continue;
    const parent = tNode.parentElement;
    if (!parent) continue;
    if (parent.closest('script, style, noscript, template, defs, title, desc, metadata')) continue;
    if (isDecorative(parent)) continue;

    const vis = getVisibility(parent);
    if (!vis.visible) continue;

    const trimmed = raw.trim();
    const startOffset = raw.search(/\S/);
    let endOffset = raw.length;
    while (endOffset > startOffset && /\s/.test(raw[endOffset - 1])) endOffset--;

    const range = document.createRange();
    range.setStart(tNode, startOffset);
    range.setEnd(tNode, endOffset);

    let rects = Array.from(range.getClientRects()).filter(r => r.width >= 2.0 && r.height >= 2.0);
    if (rects.length === 0) {
      const fb = parent.getBoundingClientRect();
      if (fb.width >= 2.0 && fb.height >= 2.0) rects = [fb];
    }
    if (rects.length === 0) continue;

    const cs = window.getComputedStyle(parent);
    const inSvg = !!parent.closest('svg');
    const owner = getBoxOwner(parent);
    const attr = getAttribution(parent);
    const sel = cssPath(parent);

    let fontPx = parseFloat(cs.fontSize) || 16.0;
    if (inSvg && typeof parent.getScreenCTM === 'function') {
      const ctm = parent.getScreenCTM();
      if (ctm) {
        const sc = Math.hypot(ctm.a, ctm.b) || 1.0;
        fontPx = fontPx * sc;
      }
    }

    // Foreground color
    let fgRgba = null;
    if (inSvg) {
      fgRgba = parseRgba(cs.fill);
      const fillOp = parseFloat(cs.fillOpacity);
      if (fgRgba && !Number.isNaN(fillOp)) fgRgba[3] *= fillOp;
    } else {
      const tf = cs.webkitTextFillColor ? parseRgba(cs.webkitTextFillColor) : null;
      fgRgba = (tf && tf[3] > 0.01) ? tf : parseRgba(cs.color);
    }
    if (fgRgba) fgRgba[3] *= vis.opacity;

    const hasClipTextBg = (cs.webkitBackgroundClip === 'text' || cs.backgroundClip === 'text');
    const hasSvgStrokeHalo = inSvg && (() => {
      const st = parseRgba(cs.stroke);
      const sw = parseFloat(cs.strokeWidth) || 0;
      return st && st[3] > 0.5 && sw >= 2.0;
    })();

    for (const r of rects) {
      textBoxes.push({
        ownerId: owner.id,
        ownerEl: owner.el,
        parent,
        text: trimmed.slice(0, 80),
        selector: sel,
        attr,
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
        width: r.width,
        height: r.height,
        fontPx,
        inSvg,
        zIndex: parseInt(cs.zIndex, 10) || 0,
      });

      // 2a. Canvas bounds overflow check for text
      const relL = r.left - baseLeft;
      const relR = r.right - baseLeft;
      const relT = r.top - baseTop;
      const relB = r.bottom - baseTop;
      if (relL < -4 || relR > effW + 4) {
        violations.push({
          code: 'HORIZONTAL_OVERFLOW',
          severity: 'error',
          message: `Text extends outside horizontal canvas [0, ${effW}px]: x=${Math.round(relL)}..${Math.round(relR)} ("${trimmed.slice(0, 48)}")`,
          ...attr,
          selector: sel,
          text: trimmed.slice(0, 80),
          rect: relRect(r),
          details: { rel_left: Math.round(relL), rel_right: Math.round(relR), canvas_w: effW },
        });
      }
      if (hasFixedH && (relT < -4 || relB > effH + 4)) {
        violations.push({
          code: 'VERTICAL_OVERFLOW',
          severity: 'error',
          message: `Text extends outside fixed vertical canvas [0, ${effH}px]: y=${Math.round(relT)}..${Math.round(relB)} ("${trimmed.slice(0, 48)}")`,
          ...attr,
          selector: sel,
          text: trimmed.slice(0, 80),
          rect: relRect(r),
          details: { rel_top: Math.round(relT), rel_bottom: Math.round(relB), canvas_h: effH },
        });
      }
    }

    // 5. WCAG contrast check (once per text node using its primary rect)
    if (fgRgba && fgRgba[3] >= 0.25 && !hasClipTextBg && !hasSvgStrokeHalo) {
      const bgInfo = getEffectiveBackground(parent, rects[0]);
      if (bgInfo.color && !bgInfo.uncertain) {
        const effFg = fgRgba[3] < 0.99 ? compositeOver(fgRgba, bgInfo.color) : fgRgba;
        const ratio = wcagContrast(effFg, bgInfo.color);
        const minReq = fontPx >= 24.0 ? 3.0 : 4.0;
        if (ratio < minReq) {
          violations.push({
            code: 'LOW_CONTRAST',
            severity: 'error',
            message: `WCAG contrast ${ratio.toFixed(2)}:1 < ${minReq.toFixed(1)}:1 (${Math.round(fontPx)}px text "${trimmed.slice(0, 48)}")`,
            ...attr,
            selector: sel,
            text: trimmed.slice(0, 80),
            rect: relRect(rects[0]),
            details: {
              ratio: Math.round(ratio * 100) / 100,
              required: minReq,
              font_px: Math.round(fontPx * 10) / 10,
              fg_rgb: effFg.slice(0, 3).map(Math.round),
              bg_rgb: bgInfo.color.slice(0, 3).map(Math.round),
            },
          });
        }
      }
    }

    // Check internal clipped containers holding visible text
    let clipCur = parent;
    while (clipCur && clipCur !== root && clipCur !== document.documentElement) {
      if (!checkedClipEls.has(clipCur)) {
        checkedClipEls.add(clipCur);
        const ccs = window.getComputedStyle(clipCur);
        const clipX = (ccs.overflowX === 'hidden' || ccs.overflowX === 'clip');
        const clipY = (ccs.overflowY === 'hidden' || ccs.overflowY === 'clip');
        if (clipX && clipCur.clientWidth > 0 && clipCur.scrollWidth > clipCur.clientWidth + 8) {
          const cr = clipCur.getBoundingClientRect();
          violations.push({
            code: 'BOUNDS_CLIP',
            severity: 'error',
            message: `Text clipped horizontally inside container (scrollWidth ${clipCur.scrollWidth} > clientWidth ${clipCur.clientWidth})`,
            ...getAttribution(clipCur),
            selector: cssPath(clipCur),
            text: (clipCur.innerText || '').trim().slice(0, 80),
            rect: relRect(cr),
            details: { scroll_w: clipCur.scrollWidth, client_w: clipCur.clientWidth },
          });
        }
        if (clipY && clipCur.clientHeight > 0 && clipCur.scrollHeight > clipCur.clientHeight + 8) {
          const cr = clipCur.getBoundingClientRect();
          violations.push({
            code: 'BOUNDS_CLIP',
            severity: 'error',
            message: `Text clipped vertically inside container (scrollHeight ${clipCur.scrollHeight} > clientHeight ${clipCur.clientHeight})`,
            ...getAttribution(clipCur),
            selector: cssPath(clipCur),
            text: (clipCur.innerText || '').trim().slice(0, 80),
            rect: relRect(cr),
            details: { scroll_h: clipCur.scrollHeight, client_h: clipCur.clientHeight },
          });
        }
      }
      clipCur = clipCur.parentElement;
    }
  }

  // 1b. Pairwise text-on-text overlap (>15% of min area between distinct text owners)
  const reportedOverlapPairs = new Set();
  for (let i = 0; i < textBoxes.length; i++) {
    const a = textBoxes[i];
    const areaA = a.width * a.height;
    if (areaA <= 4) continue;
    for (let j = i + 1; j < textBoxes.length; j++) {
      const b = textBoxes[j];
      if (a.ownerId === b.ownerId) continue;
      // Ignore ancestor-descendant relationships where one owner wraps the other in normal flow
      if (a.ownerEl && b.ownerEl && (a.ownerEl.contains(b.ownerEl) || b.ownerEl.contains(a.ownerEl))) {
        const posA = window.getComputedStyle(a.ownerEl).position;
        const posB = window.getComputedStyle(b.ownerEl).position;
        if (posA === 'static' && posB === 'static') continue;
      }
      const pairKey = a.ownerId < b.ownerId ? `${a.ownerId}:${b.ownerId}` : `${b.ownerId}:${a.ownerId}`;
      if (reportedOverlapPairs.has(pairKey)) continue;

      const ix0 = Math.max(a.left, b.left);
      const iy0 = Math.max(a.top, b.top);
      const ix1 = Math.min(a.right, b.right);
      const iy1 = Math.min(a.bottom, b.bottom);
      const iw = ix1 - ix0;
      const ih = iy1 - iy0;
      if (iw <= 4.0 || ih <= 3.0) continue;

      const areaB = b.width * b.height;
      if (areaB <= 4) continue;
      const interArea = iw * ih;
      const ratio = interArea / Math.min(areaA, areaB);
      if (ratio > 0.15) {
        reportedOverlapPairs.add(pairKey);
        const attr = a.attr.target_id ? a.attr : b.attr;
        violations.push({
          code: 'TEXT_OVERLAP',
          severity: 'error',
          message: `Text overlap (${Math.round(ratio * 100)}%) between "${a.text.slice(0, 32)}" and "${b.text.slice(0, 32)}"`,
          ...attr,
          selector: `${a.selector} <> ${b.selector}`,
          text: `${a.text.slice(0, 36)} | ${b.text.slice(0, 36)}`,
          rect: {
            x: Math.round((ix0 - baseLeft) * 10) / 10,
            y: Math.round((iy0 - baseTop) * 10) / 10,
            w: Math.round(iw * 10) / 10,
            h: Math.round(ih * 10) / 10,
          },
          details: {
            overlap_ratio: Math.round(ratio * 1000) / 1000,
            text_a: a.text,
            text_b: b.text,
          },
        });
      }
    }
  }

  // 2b. Root container horizontal / fixed-height scroll overflow
  const rootScrollW = Math.max(
    root.scrollWidth || 0,
    root === document.body ? (document.documentElement.scrollWidth || 0) : 0
  );
  if (rootScrollW > effW + 4) {
    violations.push({
      code: 'HORIZONTAL_OVERFLOW',
      severity: 'error',
      message: `Container scrollWidth (${rootScrollW}px) exceeds canvas width (${effW}px)`,
      ...getAttribution(root),
      selector: containerSelector || 'body',
      text: '',
      rect: { x: 0, y: 0, w: rootScrollW, h: Math.round(rootRect.height) },
      details: { scroll_w: rootScrollW, canvas_w: effW },
    });
  }
  const rootScrollH = root.scrollHeight || 0;
  if (hasFixedH && rootScrollH > effH + 6) {
    violations.push({
      code: 'VERTICAL_OVERFLOW',
      severity: 'error',
      message: `Container scrollHeight (${rootScrollH}px) exceeds fixed canvas height (${effH}px)`,
      ...getAttribution(root),
      selector: containerSelector || 'body',
      text: '',
      rect: { x: 0, y: 0, w: effW, h: rootScrollH },
      details: { scroll_h: rootScrollH, canvas_h: effH },
    });
  }

  // 3. Broken / empty inline SVGs
  const svgs = Array.from(root.querySelectorAll('svg'));
  for (const svg of svgs) {
    if (svg.parentElement && svg.parentElement.closest('svg')) continue;
    if (svg.getAttribute('aria-hidden') === 'true' && svg.querySelector('defs, symbol')) continue;
    const cs = window.getComputedStyle(svg);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const sr = svg.getBoundingClientRect();
    const drawableCount = svg.querySelectorAll(
      'path, circle, ellipse, rect, line, polyline, polygon, text, image, use, foreignObject'
    ).length;
    if (sr.width <= 0 || sr.height <= 0 || drawableCount === 0) {
      violations.push({
        code: 'BROKEN_SVG',
        severity: 'error',
        message: `Broken or empty inline SVG (${Math.round(sr.width)}x${Math.round(sr.height)}, ${drawableCount} drawable elements)`,
        ...getAttribution(svg),
        selector: cssPath(svg),
        text: '',
        rect: relRect(sr),
        details: { width: Math.round(sr.width), height: Math.round(sr.height), drawable_count: drawableCount },
      });
    }
  }

  // 3b. SVG text overlap (SVG_TEXT_OVERLAP) & SVG text viewport/pill clip (SVG_TEXT_CLIP)
  function svgTextInkRect(el, r, txt) {
    let top = r.top;
    let bottom = r.bottom;
    let isHorizontal = true;
    if (typeof el.getScreenCTM === 'function') {
      const ctm = el.getScreenCTM();
      if (ctm && (Math.abs(ctm.b) > 0.08 || Math.abs(ctm.c) > 0.08)) {
        isHorizontal = false;
      }
    }
    if (isHorizontal && r.height > 4) {
      const hasDescender = /[gjpqy,();|]/.test(txt);
      const topTrim = r.height * 0.12;
      const botTrim = r.height * (hasDescender ? 0.08 : 0.20);
      if (r.height - topTrim - botTrim >= 3) {
        top = r.top + topTrim;
        bottom = r.bottom - botTrim;
      }
    }
    return {
      left: r.left,
      right: r.right,
      top,
      bottom,
      width: Math.max(0, r.right - r.left),
      height: Math.max(0, bottom - top),
    };
  }

  function getElemClassString(el) {
    if (!el) return '';
    if (typeof el.className === 'string') return el.className;
    if (el.className && typeof el.className.baseVal === 'string') return el.className.baseVal;
    return '';
  }

  function hasBgMarker(el) {
    const meta = `${getElemClassString(el)} ${el.id || ''}`.toLowerCase();
    return (
      /(?:^|[\s_-])bg(?:$|[\s_-])/.test(meta) ||
      meta.includes('background') ||
      meta.includes('wave') ||
      meta.includes('backdrop') ||
      meta.includes('grain') ||
      meta.includes('texture')
    );
  }

  const svgTextItems = [];
  const allSvgTexts = Array.from(root.querySelectorAll('svg text'));
  for (const textEl of allSvgTexts) {
    if (textEl.closest('defs, title, desc, metadata, symbol, clipPath, mask, pattern')) continue;
    if (isDecorative(textEl)) continue;
    const vis = getVisibility(textEl);
    if (!vis.visible) continue;
    const ownerSvg = textEl.closest('svg');
    if (!ownerSvg) continue;
    const fullTxt = (textEl.textContent || '').replace(/\s+/g, ' ').trim();
    if (!fullTxt) continue;

    const childTspans = Array.from(textEl.querySelectorAll('tspan')).filter(
      ts => !isDecorative(ts) && getVisibility(ts).visible && (ts.textContent || '').trim().length > 0
    );
    const positionedTspans = childTspans.filter(ts => ts.hasAttribute('x') || ts.hasAttribute('y'));
    const hasDirectText = Array.from(textEl.childNodes).some(
      n => n.nodeType === 3 && /\S/.test(n.nodeValue || '')
    );

    if (positionedTspans.length > 0 && !hasDirectText) {
      for (const ts of childTspans) {
        const tsTxt = (ts.textContent || '').replace(/\s+/g, ' ').trim();
        if (!tsTxt) continue;
        const r = ts.getBoundingClientRect();
        if (r.width < 2 || r.height < 2) continue;
        svgTextItems.push({
          el: ts,
          parentText: textEl,
          svg: ownerSvg,
          text: tsTxt.slice(0, 100),
          rawRect: r,
          ink: svgTextInkRect(ts, r, tsTxt),
          selector: cssPath(ts),
          attr: getAttribution(ts),
        });
      }
    } else {
      const r = textEl.getBoundingClientRect();
      if (r.width >= 2 && r.height >= 2) {
        svgTextItems.push({
          el: textEl,
          parentText: textEl,
          svg: ownerSvg,
          text: fullTxt.slice(0, 100),
          rawRect: r,
          ink: svgTextInkRect(textEl, r, fullTxt),
          selector: cssPath(textEl),
          attr: getAttribution(textEl),
        });
      }
    }
  }

  // Pairwise SVG_TEXT_OVERLAP (>12% of min area with iw > 2 && ih > 2)
  const reportedSvgOverlapPairs = new Set();
  for (let i = 0; i < svgTextItems.length; i++) {
    const a = svgTextItems[i];
    const areaA = a.ink.width * a.ink.height;
    if (areaA <= 4) continue;
    for (let j = i + 1; j < svgTextItems.length; j++) {
      const b = svgTextItems[j];
      if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const areaB = b.ink.width * b.ink.height;
      if (areaB <= 4) continue;

      const ix0 = Math.max(a.ink.left, b.ink.left);
      const iy0 = Math.max(a.ink.top, b.ink.top);
      const ix1 = Math.min(a.ink.right, b.ink.right);
      const iy1 = Math.min(a.ink.bottom, b.ink.bottom);
      const iw = ix1 - ix0;
      const ih = iy1 - iy0;
      if (iw <= 2.0 || ih <= 2.0) continue;

      const ratio = (iw * ih) / Math.min(areaA, areaB);
      if (ratio > 0.12) {
        const pairKey = `${i}:${j}`;
        if (reportedSvgOverlapPairs.has(pairKey)) continue;
        reportedSvgOverlapPairs.add(pairKey);
        const attr = a.attr.target_id ? a.attr : b.attr;
        violations.push({
          code: 'SVG_TEXT_OVERLAP',
          severity: 'error',
          message: `SVG text overlap (${Math.round(ratio * 100)}%) between "${a.text.slice(0, 36)}" and "${b.text.slice(0, 36)}"`,
          ...attr,
          selector: `${a.selector} <> ${b.selector}`,
          text: `${a.text.slice(0, 36)} | ${b.text.slice(0, 36)}`,
          rect: {
            x: Math.round((ix0 - baseLeft) * 10) / 10,
            y: Math.round((iy0 - baseTop) * 10) / 10,
            w: Math.round(iw * 10) / 10,
            h: Math.round(ih * 10) / 10,
          },
          details: {
            overlap_ratio: Math.round(ratio * 1000) / 1000,
            text_a: a.text,
            text_b: b.text,
            iw: Math.round(iw * 10) / 10,
            ih: Math.round(ih * 10) / 10,
          },
        });
      }
    }
  }

  // SVG_TEXT_CLIP: (a) text overflows owning <svg> bbox by > 2px, (b) pill <rect> horizontal clearance < 4px
  const pillRectsBySvg = new WeakMap();
  function getSvgPillRects(svgEl) {
    if (pillRectsBySvg.has(svgEl)) return pillRectsBySvg.get(svgEl);
    const pills = [];
    for (const rect of Array.from(svgEl.querySelectorAll('rect'))) {
      if (rect.closest('defs, clipPath, mask, pattern, symbol')) continue;
      if (!getVisibility(rect).visible) continue;
      const rx = parseFloat(rect.getAttribute('rx') || '0') || 0;
      const ry = parseFloat(rect.getAttribute('ry') || '0') || 0;
      if (Math.max(rx, ry) <= 2) continue;
      const pr = rect.getBoundingClientRect();
      if (pr.width <= 20 || pr.width >= 460 || pr.height <= 10 || pr.height >= 72) continue;
      const rcs = window.getComputedStyle(rect);
      const rawFill = (rcs.fill || rect.getAttribute('fill') || '').trim().toLowerCase();
      const rawStroke = (rcs.stroke || rect.getAttribute('stroke') || '').trim().toLowerCase();
      const fillParsed = parseRgba(rawFill);
      const strokeParsed = parseRgba(rawStroke);
      const hasVisibleFill = rawFill.includes('url(') || (fillParsed && fillParsed[3] > 0.05);
      const hasVisibleStroke = rawStroke.includes('url(') || (strokeParsed && strokeParsed[3] > 0.05 && (parseFloat(rcs.strokeWidth) || 0) > 0);
      if (!hasVisibleFill && !hasVisibleStroke) continue;

      let isRotated = false;
      let scaledAttrW = 0;
      if (typeof rect.getScreenCTM === 'function') {
        const ctm = rect.getScreenCTM();
        if (ctm) {
          isRotated = Math.abs(ctm.b) > 0.005 || Math.abs(ctm.c) > 0.005;
          const attrW = parseFloat(rect.getAttribute('width') || '0') || 0;
          if (attrW > 0) {
            scaledAttrW = attrW * (Math.hypot(ctm.a, ctm.b) || 1.0);
          }
        }
      }
      pills.push({ el: rect, pr, area: pr.width * pr.height, isRotated, scaledAttrW });
    }
    pillRectsBySvg.set(svgEl, pills);
    return pills;
  }

  for (const item of svgTextItems) {
    const r = item.rawRect;
    const sr = item.svg.getBoundingClientRect();
    const overL = sr.left - r.left;
    const overR = r.right - sr.right;
    const overT = sr.top - r.top;
    const overB = r.bottom - sr.bottom;
    if (overL > 2 || overR > 2 || overT > 2 || overB > 2) {
      violations.push({
        code: 'SVG_TEXT_CLIP',
        severity: 'error',
        message: `SVG text "${item.text.slice(0, 44)}" overflows owning <svg> bounds by ${Math.round(Math.max(overL, overR, overT, overB))}px`,
        ...item.attr,
        selector: item.selector,
        text: item.text.slice(0, 80),
        rect: relRect(r),
        details: {
          kind: 'svg_viewport_clip',
          over_left: Math.round(overL * 10) / 10,
          over_right: Math.round(overR * 10) / 10,
          over_top: Math.round(overT * 10) / 10,
          over_bottom: Math.round(overB * 10) / 10,
        },
      });
    }

    const cx = (r.left + r.right) / 2;
    const cy = (r.top + r.bottom) / 2;
    const pills = getSvgPillRects(item.svg);
    let bestPill = null;
    for (const p of pills) {
      const pos = p.el.compareDocumentPosition(item.el);
      if (!(pos & Node.DOCUMENT_POSITION_FOLLOWING)) continue;
      if (cx >= p.pr.left && cx <= p.pr.right && cy >= p.pr.top && cy <= p.pr.bottom) {
        if (!bestPill || p.area < bestPill.area) bestPill = p;
      }
    }
    if (bestPill) {
      const leftClear = r.left - bestPill.pr.left;
      const rightClear = bestPill.pr.right - r.right;
      let minClear = Math.min(leftClear, rightClear);
      const pillCx = (bestPill.pr.left + bestPill.pr.right) / 2;
      if (bestPill.isRotated && bestPill.scaledAttrW > 0 && Math.abs(cx - pillCx) <= 12) {
        const centeredClear = (bestPill.scaledAttrW - r.width) / 2;
        minClear = Math.min(minClear, centeredClear);
      }
      if (minClear < 4.0) {
        violations.push({
          code: 'SVG_TEXT_CLIP',
          severity: 'error',
          message: `SVG text "${item.text.slice(0, 44)}" has < 4px horizontal clearance (${Math.round(minClear * 10) / 10}px) inside pill rect`,
          ...item.attr,
          selector: item.selector,
          text: item.text.slice(0, 80),
          rect: relRect(r),
          details: {
            kind: 'pill_clearance',
            left_clearance: Math.round(leftClear * 10) / 10,
            right_clearance: Math.round(rightClear * 10) / 10,
            min_clearance: Math.round(minClear * 10) / 10,
            pill_w: Math.round(bestPill.pr.width * 10) / 10,
            pill_h: Math.round(bestPill.pr.height * 10) / 10,
          },
        });
      }
    }
  }

  // 3c. SVG_HTML_COLLISION: foreground SVG graphic shapes colliding with visible HTML text
  const effCanvasH = hasFixedH ? effH : Math.max(rootRect.height || 0, 1);
  const canvasArea = Math.max(1, effW * effCanvasH);

  function getStackZIndex(el) {
    let cur = el;
    let z = 0;
    while (cur && cur !== root && cur !== document.documentElement) {
      const cs = window.getComputedStyle(cur);
      if (cs.position !== 'static') {
        const parsed = parseInt(cs.zIndex, 10);
        if (!Number.isNaN(parsed)) {
          z = parsed;
          break;
        }
      }
      cur = cur.parentElement;
    }
    return z;
  }

  function hasOpaqueHtmlBg(el) {
    let cur = el;
    while (cur && cur !== root && cur !== document.documentElement) {
      const cs = window.getComputedStyle(cur);
      const bg = parseRgba(cs.backgroundColor);
      const op = parseFloat(cs.opacity);
      const effA = (bg ? bg[3] : 0) * (Number.isNaN(op) ? 1 : op);
      if (effA >= 0.75) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  const htmlTextBoxes = [];
  for (const tb of textBoxes) {
    if (tb.inSvg) continue;
    if (tb.width < 4 || tb.height < 4) continue;
    htmlTextBoxes.push({
      ...tb,
      opaqueBg: hasOpaqueHtmlBg(tb.parent),
      stackZ: getStackZIndex(tb.parent),
    });
  }

  if (htmlTextBoxes.length > 0) {
    const reportedSvgHtmlOwners = new Set();
    for (const svg of svgs) {
      if (svg.parentElement && svg.parentElement.closest('svg')) continue;
      if (isDecorative(svg) || hasBgMarker(svg)) continue;
      const svgVis = getVisibility(svg);
      if (!svgVis.visible || svgVis.opacity < 0.65) continue;
      const svgRect = svg.getBoundingClientRect();
      if (svgRect.width <= 0 || svgRect.height <= 0) continue;
      const svgZ = getStackZIndex(svg);

      const shapes = Array.from(svg.querySelectorAll('use, circle, ellipse, rect, path, polygon, image'));
      for (const sh of shapes) {
        if (sh.closest('defs, clipPath, mask, marker, pattern, symbol')) continue;
        if (isDecorative(sh) || hasBgMarker(sh)) continue;
        let bgAncestor = false;
        let anc = sh.parentElement;
        while (anc && anc !== svg) {
          if (hasBgMarker(anc)) {
            bgAncestor = true;
            break;
          }
          anc = anc.parentElement;
        }
        if (bgAncestor) continue;

        const shVis = getVisibility(sh);
        if (!shVis.visible || shVis.opacity < 0.65) continue;

        const bb = sh.getBoundingClientRect();
        const shArea = bb.width * bb.height;
        if (bb.width < 8 || bb.height < 8 || shArea < 100) continue;
        if (shArea >= 0.30 * canvasArea) continue;
        // Skip full-width / full-height decorative waves, bands, or border frames
        if (bb.width >= 0.85 * effW || bb.height >= 0.85 * effCanvasH) continue;

        const shTag = sh.tagName.toLowerCase();
        if (shTag !== 'use' && shTag !== 'image') {
          const scs = window.getComputedStyle(sh);
          const rawFill = (scs.fill || sh.getAttribute('fill') || '').trim().toLowerCase();
          const rawStroke = (scs.stroke || sh.getAttribute('stroke') || '').trim().toLowerCase();
          const fillOp = parseFloat(scs.fillOpacity);
          const strokeOp = parseFloat(scs.strokeOpacity);
          const strokeW = parseFloat(scs.strokeWidth) || 0;
          const fillParsed = parseRgba(rawFill);
          const strokeParsed = parseRgba(rawStroke);

          const fillAlpha = rawFill.includes('url(')
            ? (Number.isNaN(fillOp) ? 1.0 : fillOp)
            : ((fillParsed ? fillParsed[3] : 0) * (Number.isNaN(fillOp) ? 1.0 : fillOp));
          const strokeAlpha = strokeW >= 1.5
            ? (rawStroke.includes('url(')
                ? (Number.isNaN(strokeOp) ? 1.0 : strokeOp)
                : ((strokeParsed ? strokeParsed[3] : 0) * (Number.isNaN(strokeOp) ? 1.0 : strokeOp)))
            : 0;
          const effAlpha = Math.max(fillAlpha, strokeAlpha) * shVis.opacity;
          if (effAlpha < 0.65) continue;
        }

        for (const tb of htmlTextBoxes) {
          if (reportedSvgHtmlOwners.has(tb.ownerId)) continue;
          const ix0 = Math.max(bb.left, tb.left);
          const iy0 = Math.max(bb.top, tb.top);
          const ix1 = Math.min(bb.right, tb.right);
          const iy1 = Math.min(bb.bottom, tb.bottom);
          const iw = ix1 - ix0;
          const ih = iy1 - iy0;
          if (iw <= 6.0 || ih <= 4.0) continue;

          const tbArea = tb.width * tb.height;
          const ratio = (iw * ih) / tbArea;
          if (ratio <= 0.18) continue;

          // Ignore <rect> that fully encloses the HTML text box with >= 4px margin (card/pill background)
          if (
            shTag === 'rect' &&
            bb.left <= tb.left - 4 &&
            bb.right >= tb.right + 4 &&
            bb.top <= tb.top - 4 &&
            bb.bottom >= tb.bottom + 4
          ) {
            continue;
          }

          // If HTML text sits on an opaque card/pill painted AFTER/ABOVE the SVG, the card masks the SVG behind it
          const svgBehindHtml =
            svgZ < tb.stackZ ||
            (svgZ === tb.stackZ && !!(svg.compareDocumentPosition(tb.parent) & Node.DOCUMENT_POSITION_FOLLOWING));
          if (tb.opaqueBg && svgBehindHtml) continue;

          reportedSvgHtmlOwners.add(tb.ownerId);
          const attr = tb.attr.target_id ? tb.attr : getAttribution(sh);
          violations.push({
            code: 'SVG_HTML_COLLISION',
            severity: 'error',
            message: `Foreground SVG <${shTag}> (${Math.round(bb.width)}x${Math.round(bb.height)}) collides with HTML text (${Math.round(ratio * 100)}%): "${tb.text.slice(0, 48)}"`,
            ...attr,
            selector: `${cssPath(sh)} <> ${tb.selector}`,
            text: tb.text.slice(0, 80),
            rect: {
              x: Math.round((ix0 - baseLeft) * 10) / 10,
              y: Math.round((iy0 - baseTop) * 10) / 10,
              w: Math.round(iw * 10) / 10,
              h: Math.round(ih * 10) / 10,
            },
            details: {
              overlap_ratio: Math.round(ratio * 1000) / 1000,
              svg_tag: shTag,
              svg_w: Math.round(bb.width),
              svg_h: Math.round(bb.height),
              text: tb.text,
            },
          });
        }
      }
    }
  }

  // 3d. TEMPLATE_LEAK: scan visible HTML + SVG text for forbidden internal/placeholder strings
  const TEMPLATE_LEAK_PATTERNS = [
    { label: 'short bar', re: /\bshort\s+bar\b/i },
    { label: 'outcomes not legible', re: /outcomes\s+not\s+legible/i },
    { label: '(click to seek)', re: /\(\s*click\s+to\s+seek\s*\)/i },
    { label: 'click to seek', re: /\bclick\s+to\s+seek\b/i },
    { label: 'lorem ipsum', re: /\blorem\s+ipsum\b/i },
    { label: 'hero ·', re: /\bhero\s*[·•]/i },
    { label: 'key stat', re: /\bkey\s+stat\b/i },
    { label: '[todo]', re: /\[\s*todo\s*\]/i },
    { label: 'TBD', re: /\bTBD\b/ },
  ];
  const checkedLeakEls = new Set();
  const leakCandidates = [];
  for (const tb of textBoxes) {
    if (tb.ownerEl && !checkedLeakEls.has(tb.ownerEl)) {
      checkedLeakEls.add(tb.ownerEl);
      leakCandidates.push({
        el: tb.ownerEl,
        attr: tb.attr,
        selector: tb.selector,
        rect: { left: tb.left, top: tb.top, width: tb.width, height: tb.height },
      });
    }
  }
  for (const item of svgTextItems) {
    const el = item.parentText || item.el;
    if (el && !checkedLeakEls.has(el)) {
      checkedLeakEls.add(el);
      leakCandidates.push({
        el,
        attr: item.attr,
        selector: item.selector,
        rect: item.rawRect,
      });
    }
  }
  for (const cand of leakCandidates) {
    const norm = (cand.el.textContent || '').replace(/\s+/g, ' ').trim();
    if (!norm) continue;
    for (const pat of TEMPLATE_LEAK_PATTERNS) {
      if (pat.re.test(norm)) {
        violations.push({
          code: 'TEMPLATE_LEAK',
          severity: 'error',
          message: `Template/placeholder leak "${pat.label}" in visible text: "${norm.slice(0, 64)}"`,
          ...cand.attr,
          selector: cand.selector,
          text: norm.slice(0, 80),
          rect: cand.rect ? relRect(cand.rect) : null,
          details: { matched_token: pat.label, text: norm.slice(0, 120) },
        });
        break;
      }
    }
  }

  // 4. Local @font-face loaded check
  const loadedSet = new Set();
  const errorFonts = [];
  if (document.fonts) {
    for (const f of document.fonts) {
      const fam = String(f.family || '').replace(/^["']+|["']+$/g, '').trim();
      if (!fam) continue;
      if (f.status === 'loaded') {
        loadedSet.add(fam);
      } else if (f.status === 'error') {
        errorFonts.push(fam);
      }
    }
  }
  for (const ef of [...new Set(errorFonts)]) {
    violations.push({
      code: 'FONT_LOAD_ERROR',
      severity: 'error',
      message: `Font face failed to load: ${ef}`,
      ...getAttribution(root),
      selector: containerSelector || 'body',
      text: ef,
      rect: null,
      details: { family: ef },
    });
  }

  // Deduplicate exact duplicate violations on same code/selector/target_id/message
  const seenV = new Set();
  const deduped = [];
  for (const v of violations) {
    const k = `${v.code}|${v.target_id || ''}|${v.selector || ''}|${v.message}`;
    if (seenV.has(k)) continue;
    seenV.add(k);
    deduped.push(v);
  }

  return {
    violations: deduped,
    fonts_loaded: [...loadedSet].sort(),
    measured_width: Math.ceil(Math.max(rootRect.width, rootScrollW)),
    measured_height: Math.ceil(Math.max(rootRect.height, rootScrollH)),
  };
}
"""


_PENALTY_BY_CODE: dict[str, float] = {
    "TEXT_OVERLAP": 2.0,
    "SVG_TEXT_OVERLAP": 2.0,
    "SVG_HTML_COLLISION": 2.0,
    "SVG_TEXT_CLIP": 1.5,
    "TEMPLATE_LEAK": 2.0,
    "HORIZONTAL_OVERFLOW": 2.0,
    "VERTICAL_OVERFLOW": 2.0,
    "BOUNDS_CLIP": 1.8,
    "BROKEN_SVG": 1.5,
    "LOW_CONTRAST": 1.2,
    "FONT_LOAD_ERROR": 1.0,
    "MISSING_CONTAINER": 5.0,
}


def audit_dom_in_page(
    page: Any,
    *,
    canvas_w: int,
    canvas_h: int | None = None,
    container_selector: str = "body",
) -> dict[str, Any]:
    """Run deterministic DOM physics audit inside an active Playwright page."""
    raw = page.evaluate(
        _DOM_AUDIT_JS,
        {
            "canvasW": int(canvas_w),
            "canvasH": int(canvas_h) if canvas_h is not None else None,
            "containerSelector": container_selector,
        },
    )
    violations: list[dict[str, Any]] = list(raw.get("violations") or [])
    fonts_loaded: list[str] = list(raw.get("fonts_loaded") or [])

    failing_ids: list[str] = []
    seen_ids: set[str] = set()
    penalty = 0.0
    for v in violations:
        code = str(v.get("code") or "")
        penalty += _PENALTY_BY_CODE.get(code, 1.5)
        tid = v.get("target_id") or v.get("plate_id") or v.get("slide_num")
        if tid is not None:
            s_tid = str(tid).strip()
            if s_tid and s_tid not in seen_ids:
                failing_ids.append(s_tid)
                seen_ids.add(s_tid)

    score = round(max(0.0, min(10.0, 10.0 - penalty)), 2)
    return {
        "passed": len(violations) == 0,
        "score": score,
        "violations": violations,
        "failing_ids": failing_ids,
        "fonts_loaded": fonts_loaded,
    }


def _wait_for_page_ready(page: Any) -> None:
    """Ensure local fonts and embedded images have finished loading before measuring or screenshotting."""
    page.evaluate(
        """async () => {
            if (document.fonts) {
                try {
                    await document.fonts.ready;
                } catch (_) {}
            }
            const imgs = Array.from(document.images || []);
            await Promise.all(imgs.map(img => {
                if (img.complete) return Promise.resolve();
                return new Promise(res => {
                    img.addEventListener('load', res, { once: true });
                    img.addEventListener('error', res, { once: true });
                    setTimeout(res, 2000);
                });
            }));
        }"""
    )


def _write_pdf_from_pngs(
    png_paths: list[Path],
    pdf_path: Path,
    *,
    resolution: float = 120.0,
) -> Path:
    """Build a crisp multi-page (or single-page) PDF directly from rendered PNGs via Pillow."""
    from PIL import Image

    imgs = []
    try:
        for p in png_paths:
            if not Path(p).is_file():
                continue
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        if not imgs:
            raise RuntimeError("No rendered PNGs available for PDF export")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        first, rest = imgs[0], imgs[1:]
        first.save(
            str(pdf_path),
            "PDF",
            resolution=float(resolution),
            save_all=True,
            append_images=rest,
        )
    finally:
        for im in imgs:
            try:
                im.close()
            except Exception:
                pass
    return pdf_path


def render_html_poster_artifacts(
    full_html: str,
    out_dir: Path,
    active_families: list[str],
    *,
    width_px: int = 840,
) -> dict[str, Any]:
    """Render an HTML+SVG poster to 2x Retina PNG + crisp vector PDF + DOM physics audit."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png_path = out_path / "infographic.png"
    pdf_path = out_path / "infographic.pdf"
    for old_p in (png_path, pdf_path):
        try:
            old_p.unlink(missing_ok=True)
        except OSError:
            pass
    w = max(120, int(width_px))

    doc_html = _ensure_full_html_with_fonts(
        full_html,
        active_families,
        width_px=w,
        height_px=None,
    )

    def _work(_ctx: Any, page: Any) -> dict[str, Any]:
        page.set_content(doc_html, wait_until="load")
        _wait_for_page_ready(page)

        measured_h = int(
            page.evaluate(
                """() => {
                    const b = document.body;
                    const br = b ? b.getBoundingClientRect() : { height: 0 };
                    return Math.ceil(Math.max(
                        b ? b.scrollHeight : 0,
                        br.height || 0
                    ));
                }"""
            )
        )
        measured_h = max(200, measured_h)

        dom_audit = audit_dom_in_page(
            page,
            canvas_w=w,
            canvas_h=None,
            container_selector="body",
        )

        # Capture full-page 2x Retina PNG (width = 2 * width_px, e.g. 1680px)
        page.screenshot(
            path=str(png_path),
            clip={"x": 0, "y": 0, "width": w, "height": measured_h},
            full_page=True,
        )

        # Export crisp single-page vector PDF (with Pillow PNG->PDF fallback on huge SVG filter rasterization)
        page.emulate_media(media="screen")
        try:
            page.pdf(
                path=str(pdf_path),
                width=f"{w}px",
                height=f"{measured_h + 2}px",
                print_background=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
                page_ranges="1",
            )
            if not pdf_path.is_file() or pdf_path.stat().st_size < 100:
                raise RuntimeError("empty poster pdf")
        except Exception:
            _write_pdf_from_pngs([png_path], pdf_path, resolution=144.0)

        return {
            "ok": True,
            "png_path": png_path,
            "pdf_path": pdf_path,
            "width_px": w,
            "height_px": measured_h,
            "dom_audit": dom_audit,
        }

    return get_browser_pool().run_with_context(
        _work,
        viewport={"width": w, "height": 200},
        device_scale_factor=2.0,
    )


def render_html_slides_artifacts(
    slide_html_list: list[str],
    style_tokens_css: str,
    out_dir: Path,
    active_families: list[str],
) -> dict[str, Any]:
    """Render all 1920x1080 slides in ONE warm Chromium context to PNGs + multi-page PDF + DOM audit."""
    out_path = Path(out_dir)
    slides_png_dir = out_path / "slides_png"
    slides_png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_path / "deck.pdf"

    slides = list(slide_html_list or [])
    if not slides:
        return {
            "ok": False,
            "slide_pngs": [],
            "pdf_path": pdf_path,
            "kernel": {
                "passed": False,
                "passed_slides": 0,
                "slide_count": 0,
                "violations": 0,
                "score": 0.0,
                "per_slide": [],
                "failing_slides": [],
            },
        }

    # Clear stale slide_*.png files from previous runs (e.g. old 15-slide Typst decks when rendering 12 slides)
    for old_png in slides_png_dir.glob("slide_*.png"):
        try:
            old_png.unlink(missing_ok=True)
        except OSError:
            pass

    wrapped_slides: list[str] = []
    slide_nums: list[int] = []
    for idx, raw_slide in enumerate(slides, start=1):
        m = re.search(r'data-slide-num\s*=\s*["\'](\d+)["\']', raw_slide or "")
        snum = int(m.group(1)) if m else idx
        slide_nums.append(snum)
        break_cls = "vb-slide-frame vb-slide-break" if idx < len(slides) else "vb-slide-frame vb-slide-last"
        wrapped_slides.append(
            f'<div class="{break_cls}" data-slide-idx="{idx}" data-slide-num="{snum}">\n'
            f"{raw_slide or ''}\n"
            "</div>"
        )

    deck_extra_css = (
        "@page { size: 1920px 1080px; margin: 0; }\n"
        "html, body { width: 1920px; margin: 0; padding: 0; background: #000; }\n"
        ".vb-slide-frame {\n"
        "  width: 1920px;\n"
        "  height: 1080px;\n"
        "  position: relative;\n"
        "  overflow: hidden;\n"
        "  margin: 0;\n"
        "  padding: 0;\n"
        "  page-break-inside: avoid;\n"
        "  break-inside: avoid;\n"
        "}\n"
        ".vb-slide-break {\n"
        "  page-break-after: always;\n"
        "  break-after: page;\n"
        "}\n"
        ".vb-slide-last {\n"
        "  page-break-after: auto;\n"
        "  break-after: auto;\n"
        "}\n"
    )

    body_html = "\n".join(wrapped_slides)
    doc_html = build_standalone_html_doc(
        body_html,
        style_tokens_css or "",
        list(active_families or []),
        width_px=1920,
        height_px=None,
        extra_css=deck_extra_css,
    )

    def _work(_ctx: Any, page: Any) -> dict[str, Any]:
        page.set_content(doc_html, wait_until="load")
        _wait_for_page_ready(page)

        slide_pngs: list[Path] = []
        per_slide: list[dict[str, Any]] = []
        failing_slides: list[int] = []
        total_violations = 0
        passed_slides = 0
        score_sum = 0.0

        for idx, snum in enumerate(slide_nums, start=1):
            selector = f'.vb-slide-frame[data-slide-idx="{idx}"]'
            audit = audit_dom_in_page(
                page,
                canvas_w=1920,
                canvas_h=1080,
                container_selector=selector,
            )
            audit_entry = {
                "slide_num": snum,
                "slide_idx": idx,
                **audit,
            }
            per_slide.append(audit_entry)
            total_violations += len(audit["violations"])
            score_sum += float(audit["score"])
            if audit["passed"]:
                passed_slides += 1
            else:
                failing_slides.append(snum)

            png_path = slides_png_dir / f"slide_{snum:02d}.png"
            page.locator(selector).screenshot(path=str(png_path))
            slide_pngs.append(png_path)

        # Multi-page 16:9 PDF export.
        # Chromium rasterizes full-bleed SVG feTurbulence filters at 300 DPI across all pages,
        # which can exceed V8's 512 MB IPC string limit on 6+ textured slides. Use crisp
        # 1920x1080 PNG->PDF directly in that case, and as a fail-safe fallback otherwise.
        heavy_filter_deck = (len(slides) >= 4) and ("feTurbulence" in doc_html or "feDropShadow" in doc_html)
        if heavy_filter_deck and slide_pngs:
            _write_pdf_from_pngs(slide_pngs, pdf_path, resolution=120.0)
        else:
            page.emulate_media(media="screen")
            try:
                page.pdf(
                    path=str(pdf_path),
                    width="1920px",
                    height="1080px",
                    print_background=True,
                    margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
                    prefer_css_page_size=True,
                )
                if not pdf_path.is_file() or pdf_path.stat().st_size < 100:
                    raise RuntimeError("empty deck pdf")
            except Exception:
                _write_pdf_from_pngs(slide_pngs, pdf_path, resolution=120.0)

        slide_count = len(slides)
        avg_score = round(score_sum / max(1, slide_count), 2)
        return {
            "ok": True,
            "slide_pngs": slide_pngs,
            "pdf_path": pdf_path,
            "kernel": {
                "passed": len(failing_slides) == 0,
                "passed_slides": passed_slides,
                "slide_count": slide_count,
                "violations": total_violations,
                "score": avg_score,
                "per_slide": per_slide,
                "failing_slides": failing_slides,
            },
        }

    return get_browser_pool().run_with_context(
        _work,
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1.0,
    )


def render_html_chart_png(
    chart_html: str,
    style_tokens_css: str,
    out_png: Path,
    active_families: list[str],
    *,
    width_px: int = 760,
    height_px: int = 420,
) -> dict[str, Any]:
    """Render a single custom HTML+SVG chart at 2.5x Retina PNG + DOM audit."""
    png_path = Path(out_png)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    w = max(80, int(width_px))
    h = max(80, int(height_px))

    chart_extra_css = (
        f"html, body {{ width: {w}px; height: {h}px; margin: 0; padding: 0; overflow: hidden; }}\n"
        f"#__vb_chart_root {{ width: {w}px; height: {h}px; position: relative; overflow: hidden; }}\n"
    )
    wrapped_body = f'<div id="__vb_chart_root">{chart_html or ""}</div>'
    doc_html = build_standalone_html_doc(
        wrapped_body,
        style_tokens_css or "",
        list(active_families or []),
        width_px=w,
        height_px=h,
        extra_css=chart_extra_css,
    )

    def _work(_ctx: Any, page: Any) -> dict[str, Any]:
        page.set_content(doc_html, wait_until="load")
        _wait_for_page_ready(page)

        dom_audit = audit_dom_in_page(
            page,
            canvas_w=w,
            canvas_h=h,
            container_selector="#__vb_chart_root",
        )

        # Preserve transparent background if neither body nor chart root sets an opaque fill
        transparent_bg = bool(
            page.evaluate(
                """() => {
                    const bcs = window.getComputedStyle(document.body);
                    const rcs = window.getComputedStyle(document.getElementById('__vb_chart_root'));
                    const isTrans = (c) => !c || c === 'transparent' || /rgba\\([^,]+,[^,]+,[^,]+,\\s*0(\\.0+)?\\s*\\)/i.test(c);
                    return isTrans(bcs.backgroundColor) && isTrans(rcs.backgroundColor)
                        && (!bcs.backgroundImage || bcs.backgroundImage === 'none')
                        && (!rcs.backgroundImage || rcs.backgroundImage === 'none');
                }"""
            )
        )
        page.screenshot(
            path=str(png_path),
            clip={"x": 0, "y": 0, "width": w, "height": h},
            omit_background=transparent_bg,
        )

        return {
            "ok": True,
            "png_path": png_path,
            "width_px": w,
            "height_px": h,
            "pixel_width": int(round(w * 2.5)),
            "pixel_height": int(round(h * 2.5)),
            "dom_audit": dom_audit,
        }

    return get_browser_pool().run_with_context(
        _work,
        viewport={"width": w, "height": h},
        device_scale_factor=2.5,
    )


VISION_PIXEL_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "failing_targets": {
            "type": "array",
            "description": "Worst rendered targets with critical or high pixel defects (empty array if clean).",
            "items": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Exact target ID (e.g. 'slide_01', 'chart_03', 'plate_02').",
                    },
                    "severity": {
                        "type": "string",
                        "enum": ["critical", "high", "medium"],
                        "description": "Pixel defect severity.",
                    },
                    "defect": {
                        "type": "string",
                        "description": "Concrete pixel-level overlap, clipping, contrast, or garbled-label defect.",
                    },
                    "fix": {
                        "type": "string",
                        "description": "Concrete, surgical layout/CSS/SVG fix instruction.",
                    },
                },
                "required": ["id", "severity", "defect", "fix"],
            },
        },
        "summary": {
            "type": "string",
            "description": "Concise one-sentence visual QA summary.",
        },
    },
    "required": ["failing_targets", "summary"],
}


def run_vision_pixel_critic(
    image_paths: list[Path | str],
    *,
    kind: str = "deck",
    context_hint: str = "",
    max_targets: int = 3,
    timeout_s: float = 35.0,
) -> dict[str, Any]:
    """Fail-open Claude Sonnet 5.5 (low effort) pixel critic for rendered decks, charts, and infographics."""
    valid_imgs: list[Path] = []
    for raw_p in (image_paths or []):
        try:
            p = Path(raw_p)
            if p.is_file() and p.stat().st_size > 0:
                valid_imgs.append(p)
        except Exception:
            continue

    if not valid_imgs:
        return {
            "ok": False,
            "failing_targets": [],
            "summary": "",
            "error": "No valid rendered image files provided",
        }

    cap = max(1, int(max_targets or 3))
    kind_norm = str(kind or "deck").strip().lower()
    if kind_norm in ("chart", "charts"):
        id_guide = "Use the exact chart ID from the filename (e.g. 'chart_01', 'chart_02', 'chart_03')."
        artifact_desc = "rendered data/concept chart PNGs"
    elif kind_norm in ("infographic", "poster", "plate", "plates"):
        id_guide = "Use the exact plate/section ID (e.g. 'plate_01', 'plate_02') or band number if unlabeled."
        artifact_desc = "sliced infographic poster bands"
    else:
        id_guide = "Use the exact slide ID matching the top strip label (e.g. 'slide_01', 'slide_02', ...)."
        artifact_desc = "2x2 presentation slide contact sheets"

    file_manifest = "\n".join(f"- Image {idx + 1}: {p.name}" for idx, p in enumerate(valid_imgs))
    ctx_block = f"\nAdditional context: {context_hint.strip()}\n" if (context_hint and context_hint.strip()) else ""

    system_prompt = (
        "You are a precision visual QA pixel critic inspecting rendered publication graphics. "
        "Report ONLY objective, unmistakable pixel-level rendering defects: text-on-text overlaps, "
        "foreground icons/shapes colliding with readable text, text clipped by SVG/card/pill edges, "
        "illegible low-contrast text, missing-glyph boxes, or garbled/placeholder template labels. "
        "Do NOT flag subjective style preferences or clean targets. Return an empty failing_targets list if clean."
    )
    prompt = (
        f"Inspect these {artifact_desc} for objective pixel-level defects:\n"
        f"{file_manifest}\n"
        f"{ctx_block}\n"
        "Rules:\n"
        f"1. {id_guide}\n"
        "2. Report ONLY 'critical' or 'high' pixel defects (overlaps, collisions, clipping, illegible contrast, "
        "missing-glyph boxes, garbled/leaked template labels).\n"
        f"3. Return at most {cap} worst failing targets, ranked worst-first. If every target is clean, return failing_targets: [].\n"
        "4. Every fix must be concrete and surgical (exact element to move, widen, shorten, or recolor)."
    )

    try:
        from studio.claude_sdk_engine import query_claude_sdk_json

        out = query_claude_sdk_json(
            prompt=prompt,
            schema=VISION_PIXEL_CRITIC_SCHEMA,
            system_prompt=system_prompt,
            image_files=valid_imgs,
            effort="low",
            model="claude-sonnet-5-5",
            timeout_s=float(timeout_s),
        )
        res = out.get("result") if isinstance(out, dict) else None
        if not isinstance(res, dict):
            return {
                "ok": False,
                "failing_targets": [],
                "summary": "",
                "error": "Vision critic returned non-dict response",
            }

        sev_rank = {"critical": 0, "high": 1, "medium": 2}
        cleaned: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for item in (res.get("failing_targets") or []):
            if not isinstance(item, dict):
                continue
            tid = str(item.get("id") or "").strip()
            sev = str(item.get("severity") or "").strip().lower()
            defect = str(item.get("defect") or "").strip()
            fix = str(item.get("fix") or "").strip()
            if not tid or not defect or sev not in ("critical", "high"):
                continue
            low_id = tid.lower()
            if low_id in seen_ids:
                continue
            seen_ids.add(low_id)
            cleaned.append({
                "id": tid,
                "severity": sev,
                "defect": defect,
                "fix": fix,
            })

        cleaned.sort(key=lambda x: sev_rank.get(x["severity"], 9))
        return {
            "ok": True,
            "failing_targets": cleaned[:cap],
            "summary": str(res.get("summary") or "").strip(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "failing_targets": [],
            "summary": "",
            "error": str(exc),
        }


__all__ = [
    "VISION_PIXEL_CRITIC_SCHEMA",
    "build_standalone_html_doc",
    "audit_dom_in_page",
    "render_html_poster_artifacts",
    "render_html_slides_artifacts",
    "render_html_chart_png",
    "run_vision_pixel_critic",
]
