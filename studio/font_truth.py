"""Font Truth & 4-Engine Metric Consistency Layer for Video-to-Deck Studio.

Single source of truth over `fonts/manifest.json` (48 static SIL-OFL TTFs):
  - Deterministic family/weight/style -> static TTF resolution
  - Explicit Typst fallback chain: [primary, "STIX Two Math", "Noto Sans Symbols 2", "Noto Music"]
  - PIL 1000px metric measurement cached strictly by resolved font file path (NEVER by role name)
  - English + math + music glyph coverage validation via fontTools cmap
  - Lean @font-face CSS embedding ONLY active StyleSpec families for Chromium rasterization
"""
from __future__ import annotations

import base64
import functools
import json
from pathlib import Path
from typing import Any

from PIL import ImageFont

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = WORKSPACE_ROOT / "fonts"
MANIFEST_PATH = FONTS_DIR / "manifest.json"

DEFAULT_FALLBACK_CHAIN: tuple[str, ...] = (
    "STIX Two Math",
    "Noto Sans Symbols 2",
    "Noto Music",
)

# English + Latin-1/Ext-A names + punctuation + currency + Greek + math + symbols + music
ENGLISH_MATH_MUSIC_TEST_STRING = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "
    "Gödel Löb Poincaré —–“”‘’…?!%$€£¥₹ "
    "±×÷≤≥≠≈∞∑∫∂∇√ αβγδεθλμπσωΔΣΩ →←↔⇒ "
    "▲▼●■✓✗ ♭♮♯♩♪♫ø°"
)

_PIL_REF_SIZE = 1000
_PIL_FONT_CACHE: dict[str, ImageFont.FreeTypeFont] = {}
_CMAP_CACHE: dict[str, frozenset[int]] = {}
_B64_CACHE: dict[str, str] = {}


@functools.lru_cache(maxsize=4)
def _load_manifest_cached(manifest_path_str: str) -> dict[str, Any]:
    path = Path(manifest_path_str)
    if not path.is_file():
        raise FileNotFoundError(f"Font manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_font_manifest(manifest_path: Path | str | None = None) -> dict[str, Any]:
    """Load `fonts/manifest.json` (cached)."""
    target = Path(manifest_path).resolve() if manifest_path is not None else MANIFEST_PATH.resolve()
    return _load_manifest_cached(str(target))


def get_fallback_chain(manifest_path: Path | str | None = None) -> list[str]:
    """Return the ordered utility/math/music fallback chain from the manifest."""
    manifest = load_font_manifest(manifest_path)
    chain = manifest.get("fallback_chain")
    if isinstance(chain, list) and chain:
        return [str(f) for f in chain]
    return list(DEFAULT_FALLBACK_CHAIN)


def list_available_families(manifest_path: Path | str | None = None) -> list[str]:
    """Return all unique font family names declared in `fonts/manifest.json`."""
    manifest = load_font_manifest(manifest_path)
    seen: list[str] = []
    for entry in manifest.get("entries", []):
        fam = str(entry.get("family") or "").strip()
        if fam and fam not in seen:
            seen.append(fam)
    return seen


def resolve_font_file(
    family: str,
    weight: int = 400,
    style: str = "normal",
    manifest_path: Path | str | None = None,
) -> Path:
    """Resolve `(family, weight, style)` to a static OFL TTF path on disk.

    Matching order:
      1. Exact `(family, weight, style)`
      2. Nearest weight in `(family, style)`
      3. Nearest weight in `family` (any style)
      4. Fallback to `Inter` at nearest weight/style
    """
    manifest = load_font_manifest(manifest_path)
    fonts_dir = (
        Path(manifest_path).resolve().parent
        if manifest_path is not None
        else FONTS_DIR
    )
    entries = manifest.get("entries", [])
    norm_fam = (family or "Inter").strip().lower()
    norm_style = (style or "normal").strip().lower()
    target_weight = int(weight or 400)

    def _pick(pool: list[dict[str, Any]]) -> Path | None:
        if not pool:
            return None
        best = min(
            pool,
            key=lambda e: (
                0 if str(e.get("style", "normal")).lower() == norm_style else 1,
                abs(int(e.get("weight", 400)) - target_weight),
                int(e.get("weight", 400)),
            ),
        )
        p = fonts_dir / str(best["file"])
        return p if p.is_file() else None

    fam_entries = [e for e in entries if str(e.get("family", "")).strip().lower() == norm_fam]
    if fam_entries:
        same_style = [e for e in fam_entries if str(e.get("style", "normal")).lower() == norm_style]
        picked = _pick(same_style) or _pick(fam_entries)
        if picked is not None:
            return picked

    inter_entries = [e for e in entries if str(e.get("family", "")).strip().lower() == "inter"]
    picked = _pick(inter_entries) or _pick(entries)
    if picked is not None:
        return picked

    raise FileNotFoundError(
        f"Could not resolve font file for family={family!r}, weight={weight}, style={style!r} in {fonts_dir}"
    )


def typst_font_array(
    primary_family: str,
    manifest_path: Path | str | None = None,
) -> list[str]:
    """Return the explicit Typst font fallback array `[primary, STIX Two Math, Noto Sans Symbols 2, Noto Music]`."""
    out: list[str] = []
    for fam in [primary_family, *get_fallback_chain(manifest_path)]:
        clean = str(fam or "").strip()
        if clean and clean not in out:
            out.append(clean)
    return out


def typst_font_tuple_literal(
    primary_family: str,
    manifest_path: Path | str | None = None,
) -> str:
    """Return a Typst-ready tuple literal string, e.g. `("Inter", "STIX Two Math", ...)`."""
    fams = typst_font_array(primary_family, manifest_path=manifest_path)
    escaped = ", ".join(f'"{f.replace(chr(34), chr(92) + chr(34))}"' for f in fams)
    return f"({escaped})"


def _get_pil_font_1000(font_path: Path | str) -> ImageFont.FreeTypeFont:
    key = str(Path(font_path).resolve())
    font = _PIL_FONT_CACHE.get(key)
    if font is None:
        font = ImageFont.truetype(key, _PIL_REF_SIZE)
        _PIL_FONT_CACHE[key] = font
    return font


def measure_text_pil_1000(
    text: str,
    font_path: Path | str,
    size_px: float,
) -> tuple[float, float]:
    """Measure `(width_px, height_px)` at 1000px reference size and scale down.

    Cached strictly by resolved `str(font_path)` — NEVER cached by role name —
    eliminating FreeType integer-hinting drift and stale role caches.
    """
    if size_px <= 0:
        return (0.0, 0.0)
    font = _get_pil_font_1000(font_path)
    scale = float(size_px) / float(_PIL_REF_SIZE)
    ascent, descent = font.getmetrics()
    line_height_1000 = max(float(ascent + descent), float(_PIL_REF_SIZE) * 1.15)

    if not text:
        return (0.0, line_height_1000 * scale)

    lines = str(text).splitlines() or [""]
    max_w = 0.0
    for line in lines:
        if not line:
            continue
        try:
            w = float(font.getlength(line))
        except Exception:
            bbox = font.getbbox(line)
            w = float(bbox[2] - bbox[0]) if bbox else 0.0
        if w > max_w:
            max_w = w

    total_h = line_height_1000 * len(lines)
    return (round(max_w * scale, 3), round(total_h * scale, 3))


def _load_font_cmap(font_path: Path) -> frozenset[int]:
    key = str(font_path.resolve())
    cached = _CMAP_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from fontTools.ttLib import TTFont  # type: ignore

        with TTFont(key, lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
            codepoints = frozenset(int(cp) for cp in cmap.keys())
    except Exception:
        # Graceful fallback when fontTools is not installed: assume ASCII/Latin-1 basic coverage
        codepoints = frozenset(range(0x20, 0x7F))
    _CMAP_CACHE[key] = codepoints
    return codepoints


def validate_glyph_coverage(
    text: str,
    family: str,
    weight: int = 400,
    style: str = "normal",
    include_fallbacks: bool = True,
    manifest_path: Path | str | None = None,
) -> list[str]:
    """Return sorted list of characters in `text` missing from `family` (+ fallback chain).

    Returns `[]` when every visible character is covered.
    """
    if not text:
        return []

    families_to_check = (
        typst_font_array(family, manifest_path=manifest_path)
        if include_fallbacks
        else [family]
    )

    covered: set[int] = set()
    for idx, fam in enumerate(families_to_check):
        w = weight if idx == 0 else 400
        st = style if idx == 0 else "normal"
        try:
            fp = resolve_font_file(fam, weight=w, style=st, manifest_path=manifest_path)
            covered.update(_load_font_cmap(fp))
        except FileNotFoundError:
            continue

    missing: set[str] = set()
    for ch in text:
        cp = ord(ch)
        if ch.isspace() or cp < 0x20 or (0x7F <= cp <= 0x9F):
            continue
        if cp not in covered:
            missing.add(ch)
    return sorted(missing)


def validate_manifest_files(manifest_path: Path | str | None = None) -> list[str]:
    """Verify all entries in `fonts/manifest.json` exist on disk and are readable TTFs."""
    manifest = load_font_manifest(manifest_path)
    fonts_dir = (
        Path(manifest_path).resolve().parent
        if manifest_path is not None
        else FONTS_DIR
    )
    errors: list[str] = []
    entries = manifest.get("entries", [])
    if not entries:
        return ["Manifest contains zero font entries"]
    for entry in entries:
        fname = str(entry.get("file") or "")
        fpath = fonts_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing font file: {fname} ({entry.get('family')} {entry.get('weight')})")
        elif fpath.stat().st_size < 1024:
            errors.append(f"Suspiciously small font file: {fname} ({fpath.stat().st_size} bytes)")
    return errors


def _read_font_b64(font_path: Path) -> str:
    key = str(font_path.resolve())
    cached = _B64_CACHE.get(key)
    if cached is None:
        cached = base64.b64encode(font_path.read_bytes()).decode("ascii")
        _B64_CACHE[key] = cached
    return cached


def build_active_font_face_css(
    families: list[str],
    include_fallbacks: bool = True,
    manifest_path: Path | str | None = None,
) -> str:
    """Build `@font-face` CSS embedding ONLY the active StyleSpec's font families (+ fallbacks).

    Avoids loading all 48 static TTFs into Chromium on every rasterization call.
    """
    manifest = load_font_manifest(manifest_path)
    fonts_dir = (
        Path(manifest_path).resolve().parent
        if manifest_path is not None
        else FONTS_DIR
    )
    wanted_order: list[str] = []
    for fam in families:
        c = str(fam or "").strip()
        if c and c not in wanted_order:
            wanted_order.append(c)
    if include_fallbacks:
        for fam in get_fallback_chain(manifest_path):
            if fam not in wanted_order:
                wanted_order.append(fam)

    wanted_lower = {f.lower() for f in wanted_order}
    blocks: list[str] = []
    seen_files: set[str] = set()

    for entry in manifest.get("entries", []):
        fam = str(entry.get("family") or "").strip()
        if fam.lower() not in wanted_lower:
            continue
        fname = str(entry.get("file") or "")
        if fname in seen_files:
            continue
        fpath = fonts_dir / fname
        if not fpath.is_file():
            continue
        seen_files.add(fname)
        b64 = _read_font_b64(fpath)
        weight = int(entry.get("weight", 400))
        style = str(entry.get("style", "normal"))
        blocks.append(
            "@font-face {\n"
            f"  font-family: '{fam}';\n"
            f"  font-weight: {weight};\n"
            f"  font-style: {style};\n"
            f"  src: url('data:font/ttf;base64,{b64}') format('truetype');\n"
            "  font-display: block;\n"
            "}"
        )

    return "\n\n".join(blocks)


def clear_font_caches() -> None:
    """Clear in-memory PIL/cmap/base64/manifest caches (useful for tests)."""
    _load_manifest_cached.cache_clear()
    _PIL_FONT_CACHE.clear()
    _CMAP_CACHE.clear()
    _B64_CACHE.clear()
