"""Visual-first infographic critic.

Two layers:
  1. `measure_text_density`  - deterministic Typst text-density gate (no LLM).
  2. `critique_infographic_with_claude` - Claude (sonnet by default) looks at crisp panels of the
     rendered poster and FAILs anything that reads like stacked text cards / a blog post.

Only Claude is used (via `studio.claude_sdk_engine.query_claude_sdk_json`); never codex.
"""

from __future__ import annotations

import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

# ---- thresholds -------------------------------------------------------------------------------
MAX_TOTAL_WORDS = 320
MAX_BLOCK_WORDS = 28
MIN_FIGURES = 3

CRITIC_MODEL = "claude-sonnet-5-5"
CRITIC_TIMEOUT_S = 45.0

INFOGRAPHIC_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
        "visual_ratio_score": {"type": "integer"},
        "scannability_score": {"type": "integer"},
        "narrative_flow_score": {"type": "integer"},
        "craft_score": {"type": "integer"},
        "is_text_wall": {"type": "boolean"},
        "defects": {"type": "array", "items": {"type": "string"}},
        "fix_instructions": {"type": "string"},
    },
    "required": [
        "verdict",
        "visual_ratio_score",
        "scannability_score",
        "narrative_flow_score",
        "craft_score",
        "is_text_wall",
        "defects",
        "fix_instructions",
    ],
    "additionalProperties": False,
}

# ---- Typst visible-text extraction -------------------------------------------------------------
_IDENT_RE = re.compile(r"[A-Za-z_][\w\-]*(?:\.[A-Za-z_][\w\-]*)*")
# calls whose string args are never prose
_NON_PROSE_CALLS = {
    "image", "rgb", "luma", "cmyk", "oklab", "oklch", "color", "gradient", "stroke", "path",
    "read", "json", "csv", "yaml", "import", "include", "label", "ref", "link", "font", "lang",
    "bibliography", "figure.caption_unused", "regex", "datetime", "version", "numbering",
    "counter", "state", "metadata", "calc", "str", "int", "float", "std",
}
_IMAGE_LIKE_CALLS = {"image"}
_WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
_VISUAL_CALLS_RE = re.compile(r"#\s*(?:image|figure|diagram|chart|plate)\s*\(|\bimage\s*\(\s*\"", re.I)


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    out = []
    for line in src.splitlines():
        # `//` not preceded by ':' (urls) and not inside a string (approximate)
        m = re.search(r'(?<!:)//', line)
        if m and line[: m.start()].count('"') % 2 == 0:
            line = line[: m.start()]
        out.append(line)
    return "\n".join(out)


def _match_close(s: str, i: int, open_c: str, close_c: str) -> int:
    """Index of the matching close char for s[i]==open_c (string/escape aware); len(s) if unbalanced."""
    depth = 0
    n = len(s)
    j = i
    while j < n:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == '"':
            k = j + 1
            while k < n and s[k] != '"':
                k += 2 if s[k] == "\\" else 1
            j = k + 1
            continue
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return n


def _clean_markup_chunk(txt: str) -> str:
    txt = re.sub(r"\$[^$]*\$", " ", txt)  # math
    txt = re.sub(r"<[\w\-:.]+>", " ", txt)  # labels
    txt = re.sub(r"@[\w\-:.]+", " ", txt)  # refs
    txt = re.sub(r"https?://\S+", " ", txt)
    txt = txt.replace("\\", " ")
    txt = re.sub(r"[*_~`]+", " ", txt)
    txt = re.sub(r"^[ \t]*[=\-+/]+[ \t]+", "", txt, flags=re.M)  # headings / list markers
    return txt


def _walk(s: str, blocks: list[str], parts: list[str] | None = None) -> None:
    """Collect visible prose blocks from Typst markup text `s`.

    A 'block' is a maximal run of visible text not interrupted by blank lines or by a nested
    structural construct (bracket content block, call)."""
    buf: list[str] = []

    def flush() -> None:
        if buf:
            chunk = _clean_markup_chunk("".join(buf))
            for para in re.split(r"\n\s*\n", chunk):
                if _WORD_RE.search(para):
                    blocks.append(" ".join(para.split()))
            buf.clear()

    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            buf.append(s[i + 1] if s[i + 1].isalnum() else " ")
            i += 2
            continue
        if c == "#":
            m = _IDENT_RE.match(s, i + 1)
            if not m:
                if i + 1 < n and s[i + 1] in "([{":
                    pass
                buf.append(" ")
                i += 1
                continue
            name = m.group(0)
            j = m.end()
            base = name.split(".")[-1] if name.startswith("std.") else name
            if base in {"set", "show", "import", "include"}:
                # directive: skip to end of line (balanced if it opens a bracket)
                k = j
                while k < n and s[k] != "\n":
                    if s[k] in "([{":
                        close = {"(": ")", "[": "]", "{": "}"}[s[k]]
                        k = _match_close(s, k, s[k], close) + 1
                        continue
                    k += 1
                i = k
                continue
            flush()
            if base == "let":
                i = j
                continue
            if base in {"if", "else", "for", "while", "context", "return", "break", "continue", "in"}:
                i = j
                continue
            # call args
            if j < n and s[j] == "(":
                end = _match_close(s, j, "(", ")")
                args = s[j + 1 : end]
                _walk_args(args, base, blocks)
                j = end + 1
            # trailing content blocks  #f(..)[...][...]  or  #name[...]
            while j < n and s[j] == "[":
                end = _match_close(s, j, "[", "]")
                _walk(s[j + 1 : end], blocks)
                j = end + 1
            i = j
            continue
        if c in "[]{}":
            if c == "[":
                end = _match_close(s, i, "[", "]")
                flush()
                _walk(s[i + 1 : end], blocks)
                i = end + 1
                continue
            flush()
            i += 1
            continue
        if c == '"':
            # stray string in code-ish context; skip it
            k = i + 1
            while k < n and s[k] != '"':
                k += 2 if s[k] == "\\" else 1
            i = k + 1
            continue
        buf.append(c)
        i += 1
    flush()


def _walk_args(args: str, call: str, blocks: list[str]) -> None:
    """Inside call parentheses: recurse into [..] content blocks, nested calls, and positional
    string literals (e.g. #text("Hello")) unless the call is non-prose (image/rgb/...)."""
    if call in _NON_PROSE_CALLS:
        # still look for nested content blocks (rare) but never strings
        for m in re.finditer(r"\[", args):
            end = _match_close(args, m.start(), "[", "]")
            _walk(args[m.start() + 1 : end], blocks)
        return
    i, n = 0, len(args)
    prev_sig = "("
    while i < n:
        c = args[i]
        if c == '"':
            k = i + 1
            while k < n and args[k] != '"':
                k += 2 if args[k] == "\\" else 1
            lit = args[i + 1 : k]
            if prev_sig in "(," and _WORD_RE.search(lit) and not re.fullmatch(r"[#\w.\-/ ]*\.(png|jpg|jpeg|svg|pdf|json|csv|ttf|otf)", lit, re.I) and not re.fullmatch(r"#?[0-9a-fA-F]{3,8}", lit) and not re.fullmatch(r"-?[\d.]+(pt|em|mm|cm|%|fr)?", lit):
                blocks.append(" ".join(lit.split()))
            prev_sig = '"'
            i = k + 1
            continue
        if c == "[":
            end = _match_close(args, i, "[", "]")
            _walk(args[i + 1 : end], blocks)
            prev_sig = "]"
            i = end + 1
            continue
        if c == "#":
            m = _IDENT_RE.match(args, i + 1)
            if m:
                name = m.group(0)
                j = m.end()
                if j < n and args[j] == "(":
                    end = _match_close(args, j, "(", ")")
                    _walk_args(args[j + 1 : end], name, blocks)
                    j = end + 1
                while j < n and args[j] == "[":
                    end = _match_close(args, j, "[", "]")
                    _walk(args[j + 1 : end], blocks)
                    j = end + 1
                i = j
                prev_sig = "]"
                continue
        if c == "(":
            # nested call-like  name(…)  or tuple; find preceding identifier
            m = re.search(r"([A-Za-z_][\w\-.]*)\s*$", args[:i])
            nm = m.group(1) if m else ""
            end = _match_close(args, i, "(", ")")
            if nm in _NON_PROSE_CALLS or nm.split(".")[-1] in _NON_PROSE_CALLS:
                pass
            else:
                _walk_args(args[i + 1 : end], nm or "tuple", blocks)
            i = end + 1
            prev_sig = ")"
            continue
        if not c.isspace():
            prev_sig = c
        i += 1


_TIME_OR_INDEX_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|\b0\d\b")


def _prose_word_count(block: str) -> int:
    """Count visible words in a block, ignoring pure timestamps (`05:10–17:40`) and bare index badges (`01`)."""
    cleaned = _TIME_OR_INDEX_RE.sub(" ", block)
    return sum(1 for tok in _WORD_RE.findall(cleaned) if any(ch.isalpha() for ch in tok))


def measure_text_density(typst_code: str, fig_count: int) -> dict[str, Any]:
    """Deterministic text-density gate for Typst poster source.

    Returns total visible words, longest prose block, number of text blocks, visual count and the
    visual:text ratio; flags `TEXT_WALL` if words > 320, any block > 28 words, or fig_count < 3.
    """
    src = _strip_comments(typst_code or "")
    blocks: list[str] = []
    _walk(src, blocks)
    counts = [_prose_word_count(b) for b in blocks]
    total_words = sum(counts)
    max_words = max(counts) if counts else 0
    image_calls = len(re.findall(r"\bimage\s*\(", src))
    visual_count = max(int(fig_count or 0), image_calls)
    text_blocks = len([c for c in counts if c >= 3]) or 1
    ratio = round(visual_count / text_blocks, 3)
    long_blocks = [
        {"words": counts[i], "preview": blocks[i][:110]}
        for i in sorted(range(len(blocks)), key=lambda k: -counts[k])
        if counts[i] > MAX_BLOCK_WORDS
    ][:6]

    flags: list[str] = []
    reasons: list[str] = []
    if total_words > MAX_TOTAL_WORDS:
        flags.append("TEXT_WALL")
        reasons.append(f"{total_words} visible words > {MAX_TOTAL_WORDS}")
    if max_words > MAX_BLOCK_WORDS:
        flags.append("TEXT_WALL")
        reasons.append(f"longest paragraph {max_words} words > {MAX_BLOCK_WORDS}")
    if int(fig_count or 0) < MIN_FIGURES:
        flags.append("TEXT_WALL")
        reasons.append(f"only {int(fig_count or 0)} figures < {MIN_FIGURES}")
    flags = list(dict.fromkeys(flags))
    return {
        "word_count": total_words,
        "total_words": total_words,
        "max_block_words": max_words,
        "text_blocks": len(blocks),
        "fig_count": int(fig_count or 0),
        "image_calls": image_calls,
        "visual_to_text_ratio": ratio,
        "long_blocks": long_blocks,
        "flags": flags,
        "reasons": reasons,
        "is_text_wall": bool(flags),
    }


# ---- Claude visual critic ----------------------------------------------------------------------
def _make_panels(png_path: Path, out_dir: Path, max_panels: int = 3, long_side: int = 1500) -> list[Path]:
    """Slice/resize the poster into 1-3 crisp panels that Claude can read at native-ish resolution."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    panels: list[Image.Image] = []
    if h <= w * 1.35 or max_panels <= 1:
        panels = [im]
    else:
        n = min(max_panels, max(2, math.ceil(h / (w * 1.15))))
        step = h / n
        overlap = int(step * 0.04)
        for k in range(n):
            top = max(0, int(k * step) - overlap)
            bot = min(h, int((k + 1) * step) + overlap)
            panels.append(im.crop((0, top, w, bot)))
    paths: list[Path] = []
    for k, p in enumerate(panels, 1):
        scale = min(1.0, long_side / max(p.size))
        if scale < 1.0:
            p = p.resize((max(1, int(p.width * scale)), max(1, int(p.height * scale))), Image.LANCZOS)
        out = out_dir / f"panel_{k}of{len(panels)}.jpg"
        p.save(out, "JPEG", quality=78, optimize=True)
        # Claude's Read tool inlines the image; keep each panel well under the SDK's 1 MiB message buffer.
        q = 78
        while out.stat().st_size > 420_000 and q > 40:
            q -= 10
            p.save(out, "JPEG", quality=q, optimize=True)
        paths.append(out)
    return paths


_CRITIC_SYSTEM = (
    "You are a brutal, senior information-design art director (think NYT Graphics / Pentagram / "
    "Edward Tufte). You judge whether an infographic is truly VISUAL-FIRST AND tells ONE unbroken "
    "causal narrative from start to finish (never disconnected plates or a 'blog post with pictures'). "
    "Return only the JSON schema."
)


def _build_prompt(title: str, dens: dict[str, Any], fig_count: int, n_panels: int, size: tuple[int, int]) -> str:
    return f"""Inspect the attached {n_panels} image panel(s) (top-to-bottom slices of ONE rendered infographic poster, {size[0]}x{size[1]}px full size) titled "{title or 'untitled'}".
Use Read on every panel before judging.

Measured facts (deterministic): visible words≈{dens['word_count']}, longest paragraph={dens['max_block_words']} words, declared figures={fig_count}, deterministic gate flags={dens['flags'] or 'none'}.

A GREAT VISUAL-FIRST NARRATIVE POSTER has:
1. ≥75% of its area covered by diagrams, charts with real data, schematics, causal flow graphs, scale ladders, timelines or crisp annotated stills; text is only short labels, big numbers, concise causal bridges and one-line takeaways.
2. ONE continuous chronological/causal story spine: a 4-Act arc roadmap in the hero, clear Act markers, and crisp causal bridge connectors explaining WHY each plate leads to the next, ending in a clear Verdict.
3. Impeccable craft: strictly equal-height Hero KPI tiles on a shared baseline (no awkward multi-line wrapping), legible chart axis labels, zero overlap/clipping, strong contrast and cohesive Style DNA colors.

FAIL (verdict="FAIL") if ANY of these holds:
- it looks like stacked text cards, a blog post, slide-per-chapter summaries, or paragraphs of prose with decorative images (set is_text_wall=true);
- a card contains sentences longer than ~20 words, or most blocks are text-only (set is_text_wall=true);
- fewer than 3 genuine data/diagram visuals (screenshot dumps and decorative icons do NOT count);
- plates feel like disconnected standalone graphics with no clear narrative progression or causal transitions from beginning to end;
- Hero KPI tiles have mismatched heights or awkward wrapped values, or chart axis labels are tiny/illegible;
- diagrams are overlapping, clipped, empty, or have broken layout / unreadable contrast.
PASS only if it is diagram-dense, tells ONE cohesive visual story, AND is typographically clean. Be harsh: scores are 0-10 (7+ means genuinely good; 5 = mediocre).
- visual_ratio_score: share/quality of real visuals vs text.
- scannability_score: can a viewer grasp the whole arc in a 3-second scan; visual hierarchy.
- narrative_flow_score: does the poster tell ONE cohesive chronological/causal story with clear Act structure and causal bridges from start to finish (not disconnected stacked plates)?
- craft_score: typography, KPI tile height/baseline alignment, spacing, chart legibility, Style DNA color cohesion, no clipping/overlap.
List concrete defects (which zone/act/diagram, what is wrong). fix_instructions: precise, actionable edits for the poster author (what bridges/acts to tighten, what text to cut, which weak block to upgrade into causal_flow / scale_ladder / concept_map / visual_comparison / visual_timeline / Vega-Lite chart)."""


def critique_infographic_with_claude(
    png_path: Path,
    typst_code: str,
    fig_count: int,
    title: str = "",
    model: str = CRITIC_MODEL,
    timeout_s: float = CRITIC_TIMEOUT_S,
) -> dict[str, Any]:
    """Claude visual critic. Returns
    {verdict, visual_ratio_score, scannability_score, narrative_flow_score, craft_score,
     is_text_wall, defects, fix_instructions, word_count, ...extras}."""
    from studio.claude_sdk_engine import claude_sdk_status, query_claude_sdk_json

    png_path = Path(png_path)
    dens = measure_text_density(typst_code, fig_count)
    base: dict[str, Any] = {
        "verdict": "FAIL" if dens["is_text_wall"] else "PASS",
        "visual_ratio_score": 0,
        "scannability_score": 0,
        "narrative_flow_score": 0,
        "craft_score": 0,
        "is_text_wall": dens["is_text_wall"],
        "defects": [f"[density] {r}" for r in dens["reasons"]],
        "fix_instructions": "",
        "word_count": dens["word_count"],
        "density": dens,
        "claude_checked": False,
    }
    if dens["long_blocks"]:
        base["defects"] += [f"[density] {b['words']}-word paragraph: \"{b['preview']}…\"" for b in dens["long_blocks"]]
        base["fix_instructions"] = (
            "Cut every paragraph to ≤20 words or replace it by a diagram/chart; total poster copy ≤280 words."
        )

    if not png_path.is_file():
        base.update(verdict="FAIL", is_text_wall=True, defects=base["defects"] + [f"PNG missing: {png_path}"])
        return base

    tmp = Path(tempfile.mkdtemp(prefix="infocritic_"))
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(png_path) as im0:
            size = im0.size
        panels = _make_panels(png_path, tmp)
        prefer = None
        try:
            provs = claude_sdk_status().get("providers", [])
            prefer = "claude_agent_sdk" if "claude_agent_sdk" in provs else ("anthropic_api" if "anthropic_api" in provs else None)
        except Exception:
            pass
        res = query_claude_sdk_json(
            prompt=_build_prompt(title, dens, fig_count, len(panels), size),
            schema=INFOGRAPHIC_CRITIC_SCHEMA,
            system_prompt=_CRITIC_SYSTEM,
            image_files=panels,
            effort="medium",
            model=model,
            prefer_provider=prefer,
            timeout_s=timeout_s,
        )
        r = res.get("result") or {}
        if not isinstance(r, dict) or not r:
            base["critic_error"] = "Empty critic JSON response"
            return base
        verdict = str(r.get("verdict", "FAIL")).upper()
        scores = {
            k: max(0, min(10, int(r.get(k) or 0)))
            for k in ("visual_ratio_score", "scannability_score", "narrative_flow_score", "craft_score")
        }
        is_wall = bool(r.get("is_text_wall", False))
        defects = [str(d) for d in (r.get("defects") or [])]
        fix = str(r.get("fix_instructions") or "")
        # deterministic gate is authoritative for FAIL
        if dens["is_text_wall"]:
            verdict, is_wall = "FAIL", True
            defects = base["defects"] + defects
            fix = (base["fix_instructions"] + " " + fix).strip()
        if is_wall:
            verdict = "FAIL"
        out = {
            "verdict": "PASS" if verdict == "PASS" else "FAIL",
            **scores,
            "is_text_wall": is_wall,
            "defects": defects,
            "fix_instructions": fix,
            "word_count": dens["word_count"],
            "density": dens,
            "claude_checked": True,
            "model": res.get("model", model),
            "provider": res.get("provider", ""),
            "panels": len(panels),
        }
        return out
    except Exception as e:  # fail-open to deterministic verdict, but be explicit
        base["critic_error"] = f"{type(e).__name__}: {e}"[:400]
        return base
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


__all__ = [
    "INFOGRAPHIC_CRITIC_SCHEMA",
    "measure_text_density",
    "critique_infographic_with_claude",
]
