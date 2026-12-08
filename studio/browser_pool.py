"""Persistent, thread-safe Chromium browser pool for SVG rasterization and visual verification.

Eliminates repeated 2–4s cold Chromium launches across Vega-Lite/diagram rasterization,
infographic PNG export, and deck visual WCAG verification. Injects ONLY the active
StyleSpec font families from `fonts/manifest.json` (plus utility fallbacks) into the
reusable raster page.
"""
from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import threading
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from studio.physics_kernel import CHROME_ARGS, CHROME_EXECUTABLE

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = WORKSPACE_ROOT / "fonts"
MANIFEST_PATH = FONTS_DIR / "manifest.json"

_UTILITY_FAMILIES = ("STIX Two Math", "Noto Sans Symbols 2", "Noto Music")
_LEGACY_FALLBACK_SPECS = [
    ("Inter", "Inter-Regular.ttf", 400, "normal"),
    ("Inter", "Inter-Bold.ttf", 700, "normal"),
    ("JetBrains Mono", "JetBrainsMono-Regular.ttf", 400, "normal"),
]

_FONT_B64_CACHE: dict[str, str] = {}
_MANIFEST_CACHE: dict[str, Any] | None = None


def _load_manifest() -> dict[str, Any]:
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is not None:
        return _MANIFEST_CACHE
    try:
        from studio.font_truth import load_font_manifest
        _MANIFEST_CACHE = load_font_manifest()
        return _MANIFEST_CACHE
    except Exception:
        pass
    if MANIFEST_PATH.is_file():
        _MANIFEST_CACHE = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        _MANIFEST_CACHE = {"entries": [], "fallback_chain": list(_UTILITY_FAMILIES)}
    return _MANIFEST_CACHE


def _b64_font(font_path: Path) -> str:
    key = str(font_path)
    cached = _FONT_B64_CACHE.get(key)
    if cached is None:
        cached = base64.b64encode(font_path.read_bytes()).decode("ascii")
        _FONT_B64_CACHE[key] = cached
    return cached


def build_active_fonts_css(active_families: list[str] | tuple[str, ...] | None = None) -> str:
    """Build @font-face CSS embedding ONLY the active StyleSpec families + utility fallbacks."""
    requested: list[str] = []
    seen_req: set[str] = set()
    for fam in (active_families or []):
        f = str(fam or "").strip().strip("'\"")
        if f and f.lower() not in seen_req:
            requested.append(f)
            seen_req.add(f.lower())

    legacy_files = {
        "switzer": [("Switzer-Regular.ttf", 400, "normal"), ("Switzer-Medium.ttf", 600, "normal")],
        "noto serif": [
            ("NotoSerif-Regular.ttf", 400, "normal"),
            ("NotoSerif-SemiBold.ttf", 600, "normal"),
            ("NotoSerif-Bold.ttf", 700, "normal"),
            ("NotoSerif-Italic.ttf", 400, "italic"),
        ],
        "geist mono": [("GeistMono-Regular.ttf", 400, "normal")],
    }

    def _legacy_rules(fams: list[str], existing_css: str = "") -> list[str]:
        extra: list[str] = []
        existing_low = existing_css.lower()
        for fam in fams:
            low = fam.lower()
            if low in legacy_files and f"font-family:'{low}'" not in existing_low and f'font-family:"{low}"' not in existing_low:
                for fname, wt, st in legacy_files[low]:
                    fpath = FONTS_DIR / fname
                    if fpath.is_file():
                        b64 = _b64_font(fpath)
                        extra.append(
                            f"@font-face{{font-family:'{fam}';src:url('data:font/ttf;base64,{b64}') format('truetype');"
                            f"font-weight:{wt};font-style:{st};font-display:block;}}"
                        )
        return extra

    try:
        from studio.font_truth import build_active_font_face_css
        if requested:
            base_css = build_active_font_face_css(requested)
            leg = _legacy_rules(requested, base_css)
            return base_css + ("\n" + "\n".join(leg) if leg else "")
    except Exception:
        pass

    manifest = _load_manifest()
    entries = manifest.get("entries") or []
    fallbacks = manifest.get("fallback_chain") or list(_UTILITY_FAMILIES)

    if not requested:
        # Default compact active set if caller didn't specify active families
        requested = ["Inter", "Source Serif 4", "JetBrains Mono"]
        seen_req = {f.lower() for f in requested}

    for uf in fallbacks:
        if uf.lower() not in seen_req:
            requested.append(uf)
            seen_req.add(uf.lower())

    rules: list[str] = []
    matched_any = False
    for entry in entries:
        fam = str(entry.get("family") or "")
        if fam.lower() not in seen_req:
            continue
        fname = str(entry.get("file") or "")
        fpath = FONTS_DIR / fname
        if not fpath.is_file():
            continue
        matched_any = True
        wt = entry.get("weight", 400)
        st = entry.get("style", "normal")
        b64 = _b64_font(fpath)
        rules.append(
            f"@font-face{{font-family:'{fam}';src:url('data:font/ttf;base64,{b64}') format('truetype');"
            f"font-weight:{wt};font-style:{st};font-display:block;}}"
        )

    leg_rules = _legacy_rules(requested)
    if leg_rules:
        matched_any = True
        rules.extend(leg_rules)

    if not matched_any:
        for fam, fname, wt, st in _LEGACY_FALLBACK_SPECS:
            fpath = FONTS_DIR / fname
            if fpath.is_file():
                b64 = _b64_font(fpath)
                rules.append(
                    f"@font-face{{font-family:'{fam}';src:url('data:font/ttf;base64,{b64}') format('truetype');"
                    f"font-weight:{wt};font-style:{st};font-display:block;}}"
                )
    return "\n".join(rules)


def extract_active_families(style_spec: dict[str, Any] | None) -> list[str]:
    """Extract the active font families from a StyleSpec v2 or legacy style_dna dict."""
    if not isinstance(style_spec, dict):
        return ["Inter", "Source Serif 4", "JetBrains Mono"]
    fonts = style_spec.get("fonts") or {}
    fams: list[str] = []
    for k in ("display", "body", "mono", "math", "symbols"):
        val = fonts.get(k)
        if isinstance(val, list):
            for x in val:
                if x:
                    fams.append(str(x))
        elif isinstance(val, str) and val.strip():
            fams.append(val.strip())
    return fams or ["Inter", "Source Serif 4", "JetBrains Mono"]


def _detect_svg_font_families(svg_texts: list[str]) -> list[str]:
    """Auto-detect manifest + legacy font families referenced inside SVG markup so callers never drop non-default fonts."""
    manifest = _load_manifest()
    known = {str(e.get("family") or "").lower(): str(e.get("family") or "") for e in (manifest.get("entries") or []) if e.get("family")}
    for leg_low, leg_canon in (("switzer", "Switzer"), ("noto serif", "Noto Serif"), ("geist mono", "Geist Mono")):
        known.setdefault(leg_low, leg_canon)
    found: list[str] = []
    seen: set[str] = set()
    for raw in svg_texts:
        for m in re.finditer(r'font-family\s*(?:=\s*"([^"]+)"|:\s*([^;}"\']+))', raw):
            val = m.group(1) or m.group(2) or ""
            for tok in val.split(","):
                name = tok.strip().strip("'\"").lower()
                if name in known and name not in seen:
                    seen.add(name)
                    found.append(known[name])
    return found


class _BrowserPool:
    """Lazy, thread-safe persistent Chromium browser with auto-restart on crash.

    Playwright's sync API is bound to the thread that starts it, so all Playwright
    operations are marshaled onto a single dedicated daemon worker thread.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chromium-pool")
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._raster_ctx: BrowserContext | None = None
        self._raster_page: Page | None = None
        self._loaded_font_key: tuple[str, ...] | None = None

    def _run_on_worker(self, fn: Any) -> Any:
        if threading.current_thread().name.startswith("chromium-pool"):
            return fn()
        with self._lock:
            return self._executor.submit(fn).result()

    def _ensure_browser(self) -> Browser:
        if self._browser is not None:
            try:
                if self._browser.is_connected():
                    return self._browser
            except Exception:
                pass
            self._close_unlocked()

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            executable_path=CHROME_EXECUTABLE,
            args=CHROME_ARGS,
        )
        return self._browser

    def _ensure_raster_page(self, active_families: list[str] | None = None) -> Page:
        browser = self._ensure_browser()
        font_key = tuple(sorted({f.strip().lower() for f in (active_families or []) if f and f.strip()}))

        page_ok = False
        if self._raster_page is not None:
            try:
                if not self._raster_page.is_closed():
                    page_ok = True
            except Exception:
                page_ok = False

        if not page_ok:
            if self._raster_ctx is not None:
                try:
                    self._raster_ctx.close()
                except Exception:
                    pass
            self._raster_ctx = browser.new_context(
                viewport={"width": 1600, "height": 1200},
                device_scale_factor=2.5,
            )
            self._raster_page = self._raster_ctx.new_page()
            self._loaded_font_key = None

        if self._loaded_font_key != font_key:
            css = build_active_fonts_css(list(active_families) if active_families else None)
            shell = (
                "<!DOCTYPE html><html><head><meta charset='utf-8'>"
                f"<style id='__pool_fonts'>{css}</style>"
                "<style>html,body{margin:0;padding:0;background:transparent;}svg{display:block;}</style>"
                "</head><body><div id='__stage'></div></body></html>"
            )
            self._raster_page.set_content(shell, wait_until="load")
            self._raster_page.evaluate("() => document.fonts ? document.fonts.ready : Promise.resolve()")
            self._loaded_font_key = font_key

        return self._raster_page

    def rasterize_svgs(
        self,
        svg_paths: list[Path],
        active_families: list[str] | None = None,
    ) -> dict[str, Path]:
        """Rasterize a batch of SVGs at 2.5x Retina PNG using the warm persistent page."""
        valid = [Path(p) for p in svg_paths if Path(p).is_file()]
        if not valid:
            return {}

        def _work() -> dict[str, Path]:
            svg_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in valid]
            eff_families = list(active_families) if active_families else []
            detected = _detect_svg_font_families(svg_texts)
            if detected:
                seen_f = {f.strip().lower() for f in eff_families if f}
                for df in detected:
                    if df.lower() not in seen_f:
                        eff_families.append(df)
                        seen_f.add(df.lower())
            out_map: dict[str, Path] = {}
            for attempt in range(2):
                try:
                    page = self._ensure_raster_page(eff_families or None)
                    for svg_p, raw_svg in zip(valid, svg_texts):
                        vb_m = re.search(
                            r'viewBox\s*=\s*["\']\s*[+\-\d.eE]+[\s,]+[+\-\d.eE]+[\s,]+([\d.eE+]+)[\s,]+([\d.eE+]+)\s*["\']',
                            raw_svg,
                        )
                        if vb_m:
                            vw = max(40.0, min(1560.0, float(vb_m.group(1))))
                            vh = max(40.0, min(1160.0, float(vb_m.group(2))))
                        else:
                            open_m = re.search(r"<svg\b([^>]*)>", raw_svg)
                            attrs_s = open_m.group(1) if open_m else ""
                            wm = re.search(r'(?<![A-Za-z0-9_-])width\s*=\s*["\']\s*([\d.]+)', attrs_s)
                            hm = re.search(r'(?<![A-Za-z0-9_-])height\s*=\s*["\']\s*([\d.]+)', attrs_s)
                            vw = max(40.0, min(1560.0, float(wm.group(1)))) if wm else 680.0
                            vh = max(40.0, min(1160.0, float(hm.group(1)))) if hm else 300.0
                        sized_svg = re.sub(
                            r"<svg\b([^>]*)>",
                            lambda m: (
                                f'<svg width="{vw:.1f}px" height="{vh:.1f}px" '
                                + re.sub(r'(?<![A-Za-z0-9_-])(?:width|height)\s*=\s*(?:"[^"]*"|\'[^\']*\')', "", m.group(1))
                                + ">"
                            ),
                            raw_svg,
                            count=1,
                        )
                        page.evaluate(
                            "(markup) => { document.getElementById('__stage').innerHTML = markup; }",
                            sized_svg,
                        )
                        page.evaluate(
                            "async () => { if (document.fonts) { await Promise.all([...document.fonts].map(f => f.load().catch(() => null))); await document.fonts.ready; } }"
                        )
                        out_png = svg_p.with_name(f"{svg_p.stem}_2x.png")
                        page.screenshot(
                            path=str(out_png),
                            clip={"x": 0, "y": 0, "width": math.ceil(vw), "height": math.ceil(vh)},
                            omit_background=True,
                        )
                        out_map[svg_p.name] = out_png
                    page.evaluate("() => { const el = document.getElementById('__stage'); if (el) el.innerHTML = ''; }")
                    return out_map
                except Exception:
                    self._close_unlocked()
                    if attempt == 1:
                        raise
            return out_map

        return self._run_on_worker(_work)

    def measure_text_chromium(
        self,
        text: str,
        font_family: str,
        size_px: float,
        weight: int | str = 400,
        style: str = "normal",
    ) -> float:
        """Measure text width in Chromium using the exact loaded manifest font (for 4-engine parity)."""
        def _work() -> float:
            page = self._ensure_raster_page([font_family])
            fallback_str = f"'{font_family}', 'STIX Two Math', 'Noto Sans Symbols 2', 'Noto Music', sans-serif"
            return float(
                page.evaluate(
                    """async ({text, primary, family, size, weight, style}) => {
                        if (document.fonts) {
                            await Promise.all([...document.fonts].map(f => f.load().catch(() => null)));
                            await document.fonts.load(`${style} ${weight} ${size}px "${primary}"`).catch(() => null);
                            await document.fonts.ready;
                        }
                        const c = document.createElement('canvas');
                        const ctx = c.getContext('2d');
                        ctx.font = `${style} ${weight} ${size}px ${family}`;
                        return ctx.measureText(text).width;
                    }""",
                    {
                        "text": text,
                        "primary": font_family,
                        "family": fallback_str,
                        "size": float(size_px),
                        "weight": str(weight),
                        "style": str(style),
                    },
                )
            )

        return self._run_on_worker(_work)

    def run_with_context(
        self,
        fn: Any,
        viewport: dict[str, int] | None = None,
        device_scale_factor: float = 1.0,
    ) -> Any:
        """Run a callable `(context, page) -> Any` against the shared persistent Chromium browser."""
        def _work() -> Any:
            for attempt in range(2):
                ctx: BrowserContext | None = None
                try:
                    browser = self._ensure_browser()
                    ctx = browser.new_context(
                        viewport=viewport or {"width": 1920, "height": 1080},
                        device_scale_factor=device_scale_factor,
                    )
                    page = ctx.new_page()
                    return fn(ctx, page)
                except Exception:
                    if attempt == 0:
                        self._close_unlocked()
                    else:
                        raise
                finally:
                    if ctx is not None:
                        try:
                            ctx.close()
                        except Exception:
                            pass

        return self._run_on_worker(_work)

    def _close_unlocked(self) -> None:
        self._loaded_font_key = None
        for obj in (self._raster_page, self._raster_ctx, self._browser, self._pw):
            if obj is None:
                continue
            try:
                if hasattr(obj, "close"):
                    obj.close()
                elif hasattr(obj, "stop"):
                    obj.stop()
            except Exception:
                pass
        self._raster_page = None
        self._raster_ctx = None
        self._browser = None
        self._pw = None

    def close(self) -> None:
        try:
            self._run_on_worker(self._close_unlocked)
        except Exception:
            pass


_POOL = _BrowserPool()
atexit.register(_POOL.close)


def get_browser_pool() -> _BrowserPool:
    return _POOL


def rasterize_svgs_pooled(
    svg_paths: list[Path],
    active_families: list[str] | None = None,
) -> dict[str, Path]:
    return _POOL.rasterize_svgs(svg_paths, active_families=active_families)


def close_browser_pool() -> None:
    _POOL.close()


__all__ = [
    "build_active_fonts_css",
    "extract_active_families",
    "get_browser_pool",
    "rasterize_svgs_pooled",
    "close_browser_pool",
]
