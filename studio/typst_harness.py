"""Typst + 4-Compiler Creative & Adversarial Presentation Harness.

Orchestrates:
1. Bespoke video-specific SVG worlds (`intro`, `ch1`, `ch2`, `ch3`) inspired by `STYLE_REFS`
2. Verified figure compilation (`Vega-Lite 6.5`, `Penrose 3.3`, `Verified Bespoke SVG`, plus native `Typst` math/tables)
   with compiler-error feedback repair + `2.5x` Retina font-true rasterization
3. Freeform `Typst 0.15` slide composition (`960pt x 540pt` -> `1920x1080`) using real video `CONTENT_FRAMES`
4. Per-slide Typst compiler & overflow gate (`pages == 1`, `<end-pos>` sentinel) + Chrome `1920x1080`
   Glyph-Mask WCAG contrast & bounds repair loop
5. Multimodal Adversarial Critic (`adversarial_sheet.jpg` + `style_refs_sheet.jpg`) with surgical Typst slide rewrites
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from studio.figure_compiler import (
    FigureCompileError,
    compile_penrose,
    compile_vega_lite,
    verify_bespoke_svg,
)
from studio.typst_engine import (
    build_interactive_typst_html,
    build_typst_preamble,
    compile_single_typst_slide,
    export_typst_pdf,
    extract_palette_tokens,
    rasterize_svg_2x_for_typst,
    save_verified_world_svg,
    verify_typst_deck_visuals,
)

# Thread-safe live telemetry polled by `GET /api/compile_status?job_id=...`
_STATUS_LOCK = threading.Lock()
_CURRENT_JOB_TLS = threading.local()
_LATEST_JOB_ID: str = "default"
_MAX_TRACKED_JOBS = 100


def _idle_status(job_id: str = "default") -> dict[str, Any]:
    return {
        "job_id": job_id,
        "active": False,
        "step": 0,
        "total_steps": 5,
        "pct": 0,
        "stage": "Idle",
        "detail": "",
        "started_at": 0.0,
        "elapsed_s": 0.0,
    }


_COMPILE_STATUS_BY_JOB: dict[str, dict[str, Any]] = {"default": _idle_status("default")}
_COMPILE_STATUS: dict[str, Any] = dict(_COMPILE_STATUS_BY_JOB["default"])


def get_current_compile_job_id() -> str | None:
    """Return the active thread's bound compile job_id, if any."""
    jid = getattr(_CURRENT_JOB_TLS, "job_id", None)
    return str(jid) if jid else None


@contextmanager
def compile_job_context(job_id: str | None) -> Iterator[str]:
    """Bind a job_id to the current thread so nested engine calls update the right job."""
    prev = getattr(_CURRENT_JOB_TLS, "job_id", None)
    effective = str(job_id).strip() if job_id else "default"
    _CURRENT_JOB_TLS.job_id = effective
    try:
        yield effective
    finally:
        if prev is None:
            try:
                delattr(_CURRENT_JOB_TLS, "job_id")
            except AttributeError:
                pass
        else:
            _CURRENT_JOB_TLS.job_id = prev


def set_compile_status(
    active: bool,
    step: int = 0,
    total_steps: int = 5,
    pct: int = 0,
    stage: str = "",
    detail: str = "",
    job_id: str | None = None,
) -> None:
    global _LATEST_JOB_ID
    jid = (str(job_id).strip() if job_id else None) or get_current_compile_job_id() or "default"
    now_s = time.time()
    with _STATUS_LOCK:
        entry = _COMPILE_STATUS_BY_JOB.get(jid)
        if entry is None:
            entry = _idle_status(jid)
            _COMPILE_STATUS_BY_JOB[jid] = entry
        if active and not entry.get("active"):
            entry["started_at"] = now_s
        started = float(entry.get("started_at") or now_s)
        entry.update({
            "job_id": jid,
            "active": bool(active),
            "step": int(step),
            "total_steps": int(total_steps),
            "pct": int(pct),
            "stage": str(stage),
            "detail": str(detail),
            "elapsed_s": round(now_s - started, 1) if active else 0.0,
            "updated_at": now_s,
        })
        _LATEST_JOB_ID = jid
        _COMPILE_STATUS.clear()
        _COMPILE_STATUS.update(entry)

        # Bound memory by pruning oldest completed jobs if map grows large
        if len(_COMPILE_STATUS_BY_JOB) > _MAX_TRACKED_JOBS:
            inactive = [
                (float(v.get("updated_at") or 0.0), k)
                for k, v in _COMPILE_STATUS_BY_JOB.items()
                if not v.get("active") and k not in ("default", _LATEST_JOB_ID)
            ]
            inactive.sort()
            for _, old_k in inactive[: max(0, len(_COMPILE_STATUS_BY_JOB) - _MAX_TRACKED_JOBS)]:
                _COMPILE_STATUS_BY_JOB.pop(old_k, None)


def get_compile_status(job_id: str | None = None) -> dict[str, Any]:
    with _STATUS_LOCK:
        if job_id:
            jid = str(job_id).strip()
            entry = _COMPILE_STATUS_BY_JOB.get(jid)
            out = dict(entry) if entry is not None else _idle_status(jid)
        else:
            entry = _COMPILE_STATUS_BY_JOB.get(_LATEST_JOB_ID) or _COMPILE_STATUS
            out = dict(entry)
        if out.get("active") and out.get("started_at"):
            out["elapsed_s"] = round(time.time() - float(out["started_at"]), 1)
        out.pop("updated_at", None)
        return out


# ==============================================================================
# Frozen Session Spec & Ledger Loaders (Single Source of Truth)
# ==============================================================================

def load_frozen_style_spec(
    session_dir: Path | str | None,
    expected_sha256: str | None = None,
) -> dict[str, Any] | None:
    """Load frozen `style_spec.json` from a session directory without letting LLMs override theme/accent."""
    if not session_dir:
        return None
    spec_path = Path(session_dir) / "style_spec.json"
    if not spec_path.is_file():
        return None
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(spec, dict):
        return None
    if expected_sha256 and spec.get("spec_hash") and str(spec.get("spec_hash")) != str(expected_sha256):
        spec = dict(spec)
        spec["_sha256_mismatch"] = {
            "expected": str(expected_sha256),
            "actual": str(spec.get("spec_hash")),
        }
    return spec


def load_session_ledger(session_dir: Path | str | None) -> dict[str, Any] | None:
    """Load deterministic `ledger.json` from a session directory if present."""
    if not session_dir:
        return None
    ledger_path = Path(session_dir) / "ledger.json"
    if not ledger_path.is_file():
        return None
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return ledger if isinstance(ledger, dict) else None


def apply_frozen_style_spec(
    style_dna: dict[str, Any] | None,
    style_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    """Overlay frozen `StyleSpecV2` tokens onto a `style_dna` dict so LLM theme/accent never overrides it."""
    merged: dict[str, Any] = dict(style_dna or {})
    if not isinstance(style_spec, dict):
        return merged

    colors = style_spec.get("colors") if isinstance(style_spec.get("colors"), dict) else {}
    fonts = style_spec.get("fonts") if isinstance(style_spec.get("fonts"), dict) else {}
    palette = dict(merged.get("palette") or {})

    if colors:
        bg1 = colors.get("bg_canvas") or palette.get("bg1")
        bg2 = colors.get("bg_grad_end") or bg1
        surface = colors.get("surface") or palette.get("surface")
        surface_alt = colors.get("surface_alt") or surface
        dark_panel = colors.get("dark_panel") or palette.get("dark_panel")
        accent = colors.get("accent_fill") or colors.get("accent_text") or palette.get("accent")
        accent_text = colors.get("accent_text") or accent
        chart_cat = colors.get("chart_categorical") if isinstance(colors.get("chart_categorical"), list) else []
        warm = chart_cat[1] if len(chart_cat) > 1 else (accent or palette.get("warm"))
        cool = chart_cat[2] if len(chart_cat) > 2 else (palette.get("cool") or accent)

        palette.update({
            k: v
            for k, v in {
                "bg1": bg1,
                "bg2": bg2,
                "bg3": colors.get("bg_grad_end") or bg2,
                "surface": surface,
                "surface_alt": surface_alt,
                "dark_panel": dark_panel,
                "accent": accent,
                "accent_text": accent_text,
                "accent_fill": colors.get("accent_fill") or accent,
                "warm": warm,
                "cool": cool,
                "ink_surface": colors.get("ink_body"),
                "ink_body": colors.get("ink_body"),
                "ink_muted": colors.get("ink_muted"),
                "ink_dark": colors.get("ink_dark"),
                "line": colors.get("line"),
                "brand_mode": colors.get("brand_mode"),
                "brand_accent_raw": colors.get("brand_accent_raw"),
                "pos_green": colors.get("pos_green"),
                "neg_red": colors.get("neg_red"),
            }.items()
            if v is not None
        })
        merged["palette"] = palette
        merged["colors"] = dict(colors)
        if accent:
            merged["accent_hex"] = accent

    if fonts:
        merged["fonts"] = dict(fonts)
    if style_spec.get("archetype_id"):
        merged["archetype_id"] = style_spec["archetype_id"]
        merged["theme_family"] = style_spec["archetype_id"]
    for key in ("spec_hash", "content_shape", "data_policy", "evidence_mode", "polarity", "geometry", "chart_grammar", "variation"):
        if key in style_spec:
            merged[key] = style_spec[key]
    merged["style_spec"] = style_spec
    merged["style_spec_frozen"] = True
    return merged


# ==============================================================================
# Strict JSON Schemas (100% compatible with both OpenAI strict mode & Claude SDK)
# ==============================================================================

TYPST_DECK_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title",
        "summary",
        "narrative_thesis",
        "theme_family",
        "accent_hex",
        "skips",
        "chapters",
        "world_svgs",
        "figures",
        "slides",
    ],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "narrative_thesis": {"type": "string"},
        "theme_family": {
            "type": "string",
            "enum": ["paper-diorama", "obsidian-violet", "academic-monograph", "studio-masterclass"],
        },
        "accent_hex": {"type": "string"},
        "skips": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["start_s", "end_s", "label"],
                "properties": {
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                    "label": {"type": "string"},
                },
            },
        },
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "start_s", "end_s"],
                "properties": {
                    "title": {"type": "string"},
                    "start_s": {"type": "number"},
                    "end_s": {"type": "number"},
                },
            },
        },
        "world_svgs": {
            "type": "object",
            "additionalProperties": False,
            "required": ["intro", "ch1", "ch2", "ch3"],
            "properties": {
                "intro": {"type": "string"},
                "ch1": {"type": "string"},
                "ch2": {"type": "string"},
                "ch3": {"type": "string"},
            },
        },
        "figures": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "fig_id",
                    "engine",
                    "title",
                    "vega_lite_json",
                    "penrose_domain",
                    "penrose_substance",
                    "penrose_style",
                    "custom_svg",
                ],
                "properties": {
                    "fig_id": {"type": "string"},
                    "engine": {"type": "string", "enum": ["vega_lite", "penrose", "svg"]},
                    "title": {"type": "string"},
                    "vega_lite_json": {"type": "string"},
                    "penrose_domain": {"type": "string"},
                    "penrose_substance": {"type": "string"},
                    "penrose_style": {"type": "string"},
                    "custom_svg": {"type": "string"},
                },
            },
        },
        "slides": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "kicker", "role", "world", "timestamp", "speaker_note", "typst_code"],
                "properties": {
                    "title": {"type": "string"},
                    "kicker": {"type": "string"},
                    "role": {"type": "string"},
                    "world": {"type": "string", "enum": ["intro", "ch1", "ch2", "ch3"]},
                    "timestamp": {"type": "string"},
                    "speaker_note": {"type": "string"},
                    "typst_code": {"type": "string"},
                },
            },
        },
    },
}

FIGURE_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["engine", "vega_lite_json", "penrose_domain", "penrose_substance", "penrose_style", "custom_svg"],
    "properties": {
        "engine": {"type": "string", "enum": ["vega_lite", "penrose", "svg"]},
        "vega_lite_json": {"type": "string"},
        "penrose_domain": {"type": "string"},
        "penrose_substance": {"type": "string"},
        "penrose_style": {"type": "string"},
        "custom_svg": {"type": "string"},
    },
}

TYPST_SLIDE_REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "kicker", "role", "world", "speaker_note", "typst_code"],
    "properties": {
        "title": {"type": "string"},
        "kicker": {"type": "string"},
        "role": {"type": "string"},
        "world": {"type": "string", "enum": ["intro", "ch1", "ch2", "ch3"]},
        "speaker_note": {"type": "string"},
        "typst_code": {"type": "string"},
    },
}

TYPST_ADVERSARIAL_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "verdict",
        "score_0_100",
        "content_score",
        "design_score",
        "coherence_score",
        "critique_summary",
        "slide_rewrites",
    ],
    "properties": {
        "verdict": {"type": "string", "enum": ["APPROVE", "REVISE"]},
        "score_0_100": {"type": "integer"},
        "content_score": {"type": "integer"},
        "design_score": {"type": "integer"},
        "coherence_score": {"type": "integer"},
        "critique_summary": {"type": "string"},
        "slide_rewrites": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slide_num", "issue", "revised_title", "revised_world", "revised_typst_code"],
                "properties": {
                    "slide_num": {"type": "integer"},
                    "issue": {"type": "string"},
                    "revised_title": {"type": "string"},
                    "revised_world": {"type": "string", "enum": ["intro", "ch1", "ch2", "ch3"]},
                    "revised_typst_code": {"type": "string"},
                },
            },
        },
    },
}


# ==============================================================================
# 1. Multi-Compiler Figure Verification + Auto-Repair Loop
# ==============================================================================

def _fallback_figure_svg(title: str, tokens: dict[str, str]) -> str:
    t_esc = (title or "System Diagram").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")[:64]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 280" width="680" height="280">'
        f'<rect x="4" y="4" width="672" height="272" rx="12" fill="{tokens["surface"]}" stroke="{tokens["accent"]}" stroke-width="2"/>'
        f'<text x="340" y="146" font-family="Noto Serif" font-size="22" font-weight="bold" fill="{tokens["ink_surface"]}" text-anchor="middle">{t_esc}</text>'
        f'</svg>'
    )


def _polish_vega_lite_spec(vl_obj: dict[str, Any], tokens: dict[str, str]) -> dict[str, Any]:
    """Inject crisp editorial typography and consistent log-scale tick formatting into Vega-Lite specs."""
    vl_obj.setdefault("width", 500)
    vl_obj.setdefault("height", 220)
    vl_obj.setdefault("background", tokens["surface"])
    vl_obj.setdefault("padding", 16)

    ink = tokens["ink_surface"]
    cfg = vl_obj.setdefault("config", {})
    cfg.setdefault("view", {"stroke": "transparent"})
    ax_cfg = cfg.setdefault("axis", {})
    ax_cfg.setdefault("titlePadding", 14)
    ax_cfg.setdefault("labelPadding", 7)
    ax_cfg.setdefault("labelFontSize", 12)
    ax_cfg.setdefault("titleFontSize", 13)
    ax_cfg.setdefault("labelLimit", 220)
    ax_cfg.setdefault("labelColor", ink)
    ax_cfg.setdefault("titleColor", ink)
    ax_cfg.setdefault("domainColor", ink)
    ax_cfg.setdefault("tickColor", ink)
    ax_cfg.setdefault("gridOpacity", 0.22)
    title_cfg = cfg.setdefault("title", {})
    title_cfg.setdefault("fontSize", 15)
    title_cfg.setdefault("color", ink)
    leg_cfg = cfg.setdefault("legend", {})
    leg_cfg.setdefault("labelFontSize", 12)
    leg_cfg.setdefault("titleFontSize", 12)
    leg_cfg.setdefault("labelColor", ink)
    leg_cfg.setdefault("titleColor", ink)

    # Collect numeric data values to detect extreme log-scale spans (< 1e-3 or >= 1e12)
    data_rows = (vl_obj.get("data") or {}).get("values") if isinstance(vl_obj.get("data"), dict) else None

    def _polish_encoding(enc: Any) -> None:
        if not isinstance(enc, dict):
            return
        for ch in ("x", "y"):
            ch_obj = enc.get(ch)
            if not isinstance(ch_obj, dict):
                continue
            scale = ch_obj.get("scale")
            if isinstance(scale, dict) and scale.get("type") == "log":
                ax = ch_obj.setdefault("axis", {})
                if isinstance(ax, dict):
                    ax.setdefault("tickCount", 5)
                    if "format" not in ax and "labelExpr" not in ax:
                        fld = ch_obj.get("field")
                        vals: list[float] = []
                        if fld and isinstance(data_rows, list):
                            for row in data_rows:
                                if isinstance(row, dict) and isinstance(row.get(fld), (int, float)) and row[fld] > 0:
                                    vals.append(float(row[fld]))
                        use_sci = any(v < 1e-3 or v >= 1e12 for v in vals)
                        ax["format"] = "~e" if use_sci else "~s"

    _polish_encoding(vl_obj.get("encoding"))
    for layer in vl_obj.get("layer") or []:
        if isinstance(layer, dict):
            _polish_encoding(layer.get("encoding"))
    return vl_obj


def _try_compile_single_figure(spec: dict[str, Any], out_svg: Path, tokens: dict[str, str]) -> None:
    eng = spec.get("engine") or "svg"
    if eng == "vega_lite":
        raw_json = str(spec.get("vega_lite_json") or "").strip()
        if not raw_json:
            raise FigureCompileError("VEGA_LITE_EMPTY: `vega_lite_json` string is empty.")
        vl_obj = _polish_vega_lite_spec(json.loads(raw_json), tokens)
        compile_vega_lite(vl_obj, out_svg, strict=True)
    elif eng == "penrose":
        dom = str(spec.get("penrose_domain") or "").strip()
        sub = str(spec.get("penrose_substance") or "").strip()
        sty = str(spec.get("penrose_style") or "").strip()
        if not (dom and sub and sty):
            raise FigureCompileError("PENROSE_EMPTY: domain, substance, and style are all required.")
        compile_penrose(sub, sty, dom, out_svg, surface_hex=tokens["surface"], strict=True)
    else:
        raw_svg = str(spec.get("custom_svg") or "").strip()
        if "<svg" not in raw_svg:
            raise FigureCompileError("SVG_EMPTY: `custom_svg` does not contain an `<svg>` element.")
        m = re.search(r"<svg\b[\s\S]*?</svg>", raw_svg, flags=re.IGNORECASE)
        verify_bespoke_svg(m.group(0) if m else raw_svg, out_svg, strict=True)


def compile_and_repair_figures(
    figures_specs: list[dict[str, Any]],
    fig_dir: Path,
    tokens: dict[str, str],
    query_llm_fn: Any,
) -> dict[str, str]:
    """Compile Vega-Lite / Penrose / SVG figures, auto-repair on compiler error, and rasterize 2.5x Retina PNGs."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    compiled_svgs: list[Path] = []
    fig_id_to_svg: dict[str, Path] = {}

    for idx, fspec in enumerate(figures_specs[:6]):
        fid = re.sub(r"[^a-zA-Z0-9_-]", "", str(fspec.get("fig_id") or f"fig_{idx + 1:02d}")) or f"fig_{idx + 1:02d}"
        out_svg = fig_dir / f"{fid}.svg"
        cur_spec = dict(fspec)
        ok = False
        last_err = ""
        for attempt in range(2):
            try:
                _try_compile_single_figure(cur_spec, out_svg, tokens)
                ok = True
                break
            except Exception as exc:
                last_err = str(exc)
                if attempt == 0:
                    repair_prompt = (
                        f"Figure `{fid}` (title: {cur_spec.get('title')}, engine: {cur_spec.get('engine')}) "
                        f"failed compiler verification with this exact error:\n{last_err}\n\n"
                        f"Original figure spec:\n{json.dumps(cur_spec, ensure_ascii=False, indent=2)}\n\n"
                        f"Palette tokens: surface={tokens['surface']}, ink={tokens['ink_surface']}, "
                        f"accent={tokens['accent']}, warm={tokens['warm']}, cool={tokens['cool']}.\n"
                        "Fix the compiler/clipping/overlap error (you may also switch `engine` to `vega_lite` or `svg` "
                        "if `penrose` had syntax issues, keeping generous viewBox padding and short non-overlapping labels)."
                    )
                    try:
                        rep = query_llm_fn(
                            prompt=repair_prompt,
                            schema=FIGURE_REPAIR_SCHEMA,
                            system_prompt="You are a Vector Compiler Engineer fixing exact Vega-Lite, Penrose, and SVG errors.",
                            effort="low",
                            model="claude-sonnet-5-5",
                        )["result"]
                        cur_spec.update(rep)
                    except Exception:
                        break
        if not ok:
            out_svg.write_text(_fallback_figure_svg(str(fspec.get("title") or fid), tokens), encoding="utf-8")
        compiled_svgs.append(out_svg)
        fig_id_to_svg[fid] = out_svg

    # Safeguard #3: Render 2.5x Retina PNGs with embedded local fonts so Typst embeds never lose fonts!
    active_fams = [
        str(f)
        for f in (
            tokens.get("font_display") or tokens.get("display_font"),
            tokens.get("font_body") or tokens.get("body_font"),
            tokens.get("font_mono") or tokens.get("mono_font"),
            tokens.get("font_math"),
            tokens.get("font_symbols"),
        )
        if f
    ]
    png_map = rasterize_svg_2x_for_typst(compiled_svgs, active_families=active_fams or None)
    resolved_paths: dict[str, str] = {}
    for fid, svg_p in fig_id_to_svg.items():
        png_p = png_map.get(svg_p.name)
        if png_p and png_p.is_file():
            resolved_paths[fid] = f"/figures/{png_p.name}"
        else:
            resolved_paths[fid] = f"/figures/{svg_p.name}"
    return resolved_paths


def rewrite_figure_refs_in_typst(typst_code: str, fig_paths: dict[str, str], valid_frames: dict[str, str]) -> str:
    """Ensure any reference to `fig_XX` or `frame_id` points to the exact verified root-anchored asset path."""
    code = typst_code
    for fid, target_rel in fig_paths.items():
        code = re.sub(rf'"/?figures/{re.escape(fid)}(?:_2x)?\.(?:svg|png)"', f'"{target_rel}"', code)
        code = re.sub(rf'"{re.escape(fid)}\.(?:svg|png)"', f'"{target_rel}"', code)
    for frame_id, frame_rel in valid_frames.items():
        anchored = "/" + frame_rel.lstrip("/")
        code = re.sub(rf'"/?assets/hero_frames/{re.escape(frame_id)}\.(?:jpg|jpeg|png)"', f'"{anchored}"', code)
        code = re.sub(rf'"{re.escape(frame_id)}\.(?:jpg|jpeg|png)"', f'"{anchored}"', code)
    return code


# ==============================================================================
# 2. Prompt Builder for Freeform Typst + 4-Compiler Presentation Generation
# ==============================================================================

def build_typst_generator_prompt(
    vid_name: str,
    dur_fmt: str,
    lang_label: str,
    detected_style_class: str,
    tokens: dict[str, str],
    chapter_arc_directive: str,
    frame_catalog_lines: list[str],
    fig_frame_ids: list[str],
    skips_hint: str,
    condensed_tr: str,
) -> str:
    style_block = (
        f"DETECTED VIDEO STYLE: `NATIVE_STYLE` (bespoke illustrated visual style — inspect `style_refs_sheet.jpg`!).\n"
        f"- Extracted Video Palette: bg1={tokens['bg1']}, bg2={tokens['bg2']}, bg3={tokens['bg3']}, "
        f"surface={tokens['surface']}, surface_alt={tokens['surface_alt']}, dark={tokens['dark_panel']}, "
        f"accent={tokens['accent']}, warm={tokens['warm']}, cool={tokens['cool']}.\n"
        f"- CRITICAL RULE ON `STYLE_REFS`: NEVER place chapter title card images onto slides! Instead, study `style_refs_sheet.jpg` "
        f"(layered paper-cut curves, warm organic palettes, geometric sun/horizon/wave motifs) and author 4 ORIGINAL `960x540` full-bleed "
        f"`world_svgs` (`intro`, `ch1`, `ch2`, `ch3`) tailored specifically to THIS video's topic! Put ZERO `<text>` tags inside `world_svgs`.\n"
        f"- CRITICAL RULE ON `CONTENT_FRAMES`: Inspect `content_frames_sheet.jpg`! Copy clear documentary/diagram/apparatus frames "
        f"(`/assets/hero_frames/<frame_id>.jpg`) onto 4–7 content slides using `#video-photo(\"/assets/hero_frames/<frame_id>.jpg\", caption: [...])` "
        f"or custom `#block(clip: true, radius: 10pt)[#image(...)]`!"
        if detected_style_class == "NATIVE_STYLE"
        else (
            f"DETECTED VIDEO STYLE: `CURATED_DOMAIN_STYLE`.\n"
            f"- Palette: bg1={tokens['bg1']}, bg2={tokens['bg2']}, surface={tokens['surface']}, accent={tokens['accent']}, warm={tokens['warm']}, cool={tokens['cool']}.\n"
            f"- Author 4 sleek, atmospheric `960x540` `world_svgs` (`intro`, `ch1`, `ch2`, `ch3`) with subtle geometric curves/grids/glows and ZERO `<text>` tags.\n"
            f"- Use frames from `content_frames_sheet.jpg` (`/assets/hero_frames/<frame_id>.jpg`) ONLY where a clear diagram, chalkboard proof, or key visual appears."
        )
    )

    return f"""Video: "{vid_name}" (duration: {dur_fmt}).
Target presentation language: {lang_label}.

<style_and_visual_dna>
{style_block}
</style_and_visual_dna>
{chapter_arc_directive}
<available_content_frames>
Valid `/assets/hero_frames/<frame_id>.jpg` files (NEVER invent any filename outside this exact list!):
{chr(10).join(frame_catalog_lines) if frame_catalog_lines else "(No extracted content frames — rely on Typst typography, equations, Vega-Lite charts, and SVG diagrams.)"}
</available_content_frames>

<pre_detected_skips>
{skips_hint or "(Exclude all sponsor reads / ads from slides into `skips`)"}
</pre_detected_skips>

<timestamped_transcript>
{condensed_tr or "(No speech transcript)"}
</timestamped_transcript>

YOUR MISSION — AUTHOR A WORLD-CLASS, VISUALLY VARIED PRESENTATION IN TYPST 0.15 + COMPILED VECTOR FIGURES:

1. FOUR VECTOR ENGINES WORKING TOGETHER:
   - **Typst 0.15 (`typst_code` on every slide):** You have FULL compositional freedom on a `960pt x 540pt` (16:9) canvas!
     • Pre-loaded color variables in scope: `c-bg`, `c-bg2`, `c-bg3`, `c-surface`, `c-surface-alt`, `c-dark`, `c-ink` (dark ink for `c-surface`), `c-ink-alt`, `c-ink-dark` (light ink for `c-dark`), `c-accent`, `c-warm`, `c-cool`, `c-badge`, `c-badge-ink`, `c-metric`, `c-metric-dark`.
     • Pre-loaded fonts: `f-display` ("Noto Serif"), `f-body` ("Switzer"), `f-mono` ("Geist Mono").
     • Optional pre-built helpers in scope:
       - `#kicker[LABEL]` (styled uppercase badge)
       - `#headline(size: 28pt)[Assertion Title]`
       - `#surface-card(inset-val: 22pt, height-val: auto)[...]` (light editorial card, automatically sets `c-ink`)
       - `#alt-card(inset-val: 20pt, height-val: auto)[...]` (warm highlighted card, sets `c-ink-alt`)
       - `#dark-plaque(inset-val: 22pt, height-val: auto)[...]` (translucent dark glass plaque, sets `c-ink-dark`)
       - `#kpi-card("LABEL", "518 THz", sub: [56,000× faster than cesium], dark: false, height-val: 94pt)` (uniform-height KPI tile with clean vertical stacking — ALWAYS use `#kpi-card` or `#v(4pt)` between big hero numbers and captions so they never collide inline!)
       - `#video-photo("/assets/hero_frames/<frame_id>.jpg", height-val: 225pt, caption: [What to notice in this frame])`
       - `#figure-stage("/figures/<fig_id>.svg", height-val: 255pt, caption: [Key takeaway])`
     • PLUS full native Typst: `#grid(columns: (1fr, 1fr), gutter: 20pt, [col 1], [col 2])` (ALWAYS pass each cell as a comma-separated `[...]` argument INSIDE `grid(...)` or `stack(...)`, NEVER `grid(...)[a b]`!), `#table(...)`, `#line(...)`, Native Math `$ (Delta f) / f = (g Delta h) / c^2 $` (ALWAYS wrap equations in `$ ... $` and use Typst math `(a)/(b)`, `Delta`, `times`, `approx`, `10^(-18)`).
   - **Compiled `figures` array (create 2 to 4 genuine compiled figures across the deck, referenced as `"/figures/fig_01.svg"`, `"/figures/fig_02.svg"`, etc.):**
     • `engine="vega_lite"`: put a complete valid Vega-Lite v5 JSON string in `vega_lite_json` (`width: 520, height: 220`, grounded quantitative values from the video) for real data comparisons!
     • `engine="penrose"` or `engine="svg"`: use `engine="svg"` (`custom_svg` with `viewBox="0 0 680 300"`, explicit non-overlapping coordinates, >=16px labels) for bespoke mechanism/architecture schematics, or `engine="penrose"` when you have a clean `.domain`/`.substance`/`.style` trio.

2. VISUAL VARIETY — DO NOT MAKE EVERY SLIDE THE SAME BOX LAYOUT:
   - Vary your Typst compositions dramatically across the 10–13 slides:
     • Cover slide: bold asymmetric `#dark-plaque` (width ~62%) leaving the custom `world_svgs.intro` artwork breathing in open space!
     • Chapter openers: dramatic act transition celebrating each chapter (`Chapter 1`, `Chapter 2`, `Chapter 3`) over `world="ch1"`, `"ch2"`, `"ch3"` with a big numeral, thesis line, and 2 crisp preview columns — ZERO pasted chapter card images!
     • Split visual evidence slides: `#grid(columns: (1fr, 1.05fr), gutter: 26pt, align: horizon, ...)` pairing an assertion + 2 concise points with `#video-photo("/assets/hero_frames/...", caption: [...])`!
     • Giant Typographic Metric + Proof: oversized `#text(font: f-display, size: 58pt, weight: "bold", fill: c-metric)[...]` paired with a real video frame or equation!
     • Native Typst Comparison Table (`#table(columns: (1fr, 1fr, 1.1fr), ...)` inside `#surface-card`) or Horizontal 3–4 Milestone Relay (`#grid(columns: (1fr, 1fr, 1fr, 1fr), gutter: 14pt, ...)`).
     • Full-stage Diagram / Equation Breakdown (`#figure-stage("/figures/fig_01.svg", ...)` or native Typst `$ ... $` display equations).

3. STRICT TYPST SAFETY & NARRATIVE CONTINUITY RULES (1-PAGE ZERO-OVERFLOW):
   - Canvas is `960pt x 540pt` with `(x: 42pt, y: 28pt)` margins (`876pt x 484pt` inner live area).
   - EVERY slide MUST fit comfortably on **1 single page**! Keep copy concise (5-second glance rule: headline <= 10 words, max 3 short bullets of <= 13 words; put detailed explanation into `speaker_note`!).
   - **UNBROKEN NARRATIVE THREAD**: Reading slide headlines in order must feel like ONE causal story (`Setup → Mechanism → Proof → Verdict`). Each chapter opener frames why the next act matters, and kickers/captions bridge naturally from the prior slide.
   - **UNIFORM CARD & KPI HEIGHTS**: When placing 2–4 KPI tiles or cards side-by-side in a `#grid(...)`, use `#kpi-card(..., height-val: 94pt)` (or matching `height-val:` with concise 1-line captions) so rows share a crisp baseline — and NEVER put a large metric `#text(size: 36pt)[...]` directly above a small `#text(size: 12pt)[...]` without `#v(4pt)` or `#kpi-card`.
   - NEVER use `#set page(...)` or `#pagebreak()` inside `typst_code`.
   - NEVER put body text directly on the raw background without `#dark-plaque[...]` or `#surface-card[...]` (so WCAG contrast is always >= 6:1 even over colorful SVG worlds!).
   - NEVER use cramped fixed `height:` on tall prose blocks (which clips silently); only images (`#video-photo`, `#figure-stage`) and short 2–3 line `#kpi-card` tiles (`height-val: 88pt..110pt`) should have explicit heights (`<= 255pt`).
   - NEVER reference any `/assets/hero_frames/...` file that is not listed in `<available_content_frames>`."""


# ==============================================================================
# 3. Per-Slide Typst Compile + Chrome Visual Audit + Closed-Loop Repair
# ==============================================================================

def compile_verify_and_repair_typst_slides(
    slides_raw: list[dict[str, Any]],
    style_dna: dict[str, Any],
    world_files: dict[str, str],
    fig_paths: dict[str, str],
    valid_frames: dict[str, str],
    deck_title: str,
    slug: str,
    run_dir: Path,
    bundle_path: Path | None,
    query_llm_fn: Any,
    progress_prefix: str = "3/5",
    session_dir: Path | None = None,
    style_spec_sha256: str | None = None,
    job_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile all Typst slides, fix any syntax/overflow errors per slide, then run Chrome WCAG check + surgical repair."""
    resolved_session_dir = session_dir or (run_dir / "session")
    frozen_spec = load_frozen_style_spec(resolved_session_dir, expected_sha256=style_spec_sha256)
    if frozen_spec is not None:
        style_dna = apply_frozen_style_spec(style_dna, frozen_spec)

    n_slides = len(slides_raw)
    compiled_slides: list[dict[str, Any]] = []

    # Step A: Fast Typst compiler pass (`~20ms/slide`) + PARALLEL targeted single-slide syntax/overflow repair
    def _compile_or_repair_one(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, sl = pair
        cur_sl = dict(sl)
        w_key = cur_sl.get("world") if cur_sl.get("world") in world_files else "intro"
        pre = build_typst_preamble(style_dna, world_files.get(w_key))

        t_code = rewrite_figure_refs_in_typst(str(cur_sl.get("typst_code") or ""), fig_paths, valid_frames)
        for m_img in list(re.finditer(r'"(/assets/hero_frames/[^"]+)"', t_code)):
            rel_check = m_img.group(1).lstrip("/")
            if not (run_dir / rel_check).is_file():
                t_code = re.sub(
                    rf'#?video-photo\s*\(\s*"{re.escape(m_img.group(1))}"[^)]*\)',
                    'dark-plaque[#kicker[KEY INSIGHT]#v(6pt) Visual evidence synthesized from transcript measurements.]',
                    t_code,
                )
                t_code = t_code.replace(f'"{m_img.group(1)}"', f'"/{world_files.get(w_key, "worlds/world_intro.svg").lstrip("/")}"')

        res = compile_single_typst_slide(idx, t_code, pre, run_dir)
        for _ in range(2):
            if res["ok"]:
                break
            err_joined = "\n".join(res["errors"])
            fix_prompt = (
                f"Slide #{idx} ('{cur_sl.get('title')}') failed Typst compilation / 1-page bounds check:\n"
                f"{err_joined}\n\n"
                f"Available figure paths: {list(fig_paths.values())}\n"
                f"Available video frame paths: {['/' + v for v in valid_frames.values()]}\n"
                f"Current `typst_code`:\n```typst\n{t_code}\n```\n\n"
                "Rewrite `typst_code` so it compiles with ZERO errors and fits cleanly on 1 single `960pt x 540pt` page "
                "(separate `#grid(...)` cells with commas, close all `[...]` and `(...)`, keep copy concise)."
            )
            try:
                fixed = query_llm_fn(
                    prompt=fix_prompt,
                    schema=TYPST_SLIDE_REPAIR_SCHEMA,
                    system_prompt="You are a Typst 0.15 Layout Compiler Engineer fixing slide syntax and 1-page overflow errors.",
                    effort="low",
                    model="claude-sonnet-5-5",
                )["result"]
                cur_sl.update({
                    "title": fixed.get("title") or cur_sl.get("title", ""),
                    "kicker": fixed.get("kicker") or cur_sl.get("kicker", ""),
                    "role": fixed.get("role") or cur_sl.get("role", "slide"),
                    "world": fixed.get("world") if fixed.get("world") in world_files else w_key,
                    "speaker_note": fixed.get("speaker_note") or cur_sl.get("speaker_note", ""),
                })
                w_key = cur_sl["world"]
                pre = build_typst_preamble(style_dna, world_files.get(w_key))
                t_code = rewrite_figure_refs_in_typst(str(fixed.get("typst_code") or ""), fig_paths, valid_frames)
                res = compile_single_typst_slide(idx, t_code, pre, run_dir)
            except Exception:
                break

        if not res["ok"]:
            safe_title = str(cur_sl.get("title") or f"Slide {idx}").replace("[", "(").replace("]", ")")
            safe_kicker = str(cur_sl.get("kicker") or f"SECTION {idx:02d}").replace("[", "(").replace("]", ")")
            safe_note = str(cur_sl.get("speaker_note") or "").replace("[", "(").replace("]", ")")[:240]
            fallback_code = (
                f"#align(horizon)[\n"
                f"  #surface-card[\n"
                f"    #kicker[{safe_kicker}]\n"
                f"    #v(10pt)\n"
                f"    #headline(size: 30pt)[{safe_title}]\n"
                f"    #v(6pt)\n"
                f"    #text(size: 16pt)[{safe_note}]\n"
                f"  ]\n"
                f"]"
            )
            res = compile_single_typst_slide(idx, fallback_code, pre, run_dir)

        cur_sl["typst_code"] = res["sanitized_body"]
        cur_sl["svg_path"] = res["svg_path"]
        cur_sl["typ_path"] = res["typ_path"]
        return cur_sl

    set_compile_status(
        True, 3, 5, 55,
        f"{progress_prefix} Compiling & Repairing Typst Slides in Parallel ({n_slides} slides)",
        "Checking Typst 0.15 syntax and strict 1-page 16:9 containment",
        job_id=job_id,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        compiled_slides = list(pool.map(_compile_or_repair_one, enumerate(slides_raw, start=1)))

    # Step B: Build HTML + PDF and run Chrome 1920x1080 Glyph-Mask WCAG Contrast & Edge Audit (up to 2 repair passes)
    krep: dict[str, Any] = {}
    for v_iter in range(2):
        set_compile_status(
            True, 4, 5, 72 + v_iter * 6,
            f"4/5 Pixel & WCAG Contrast Audit (pass {v_iter + 1})",
            "Rendering 1920×1080 in Chrome and exporting native vector PDF",
            job_id=job_id,
        )
        build_interactive_typst_html(deck_title, slug, compiled_slides, style_dna, run_dir, run_dir / "deck.html")
        export_typst_pdf([Path(s["typ_path"]) for s in compiled_slides], run_dir, run_dir / "deck.pdf")
        krep = verify_typst_deck_visuals(
            run_dir / "deck.html",
            [s["typst_code"] for s in compiled_slides],
            bundle_path=bundle_path,
            out_dir=run_dir,
            strict_grounding=False,
        )
        if krep["passed"] or v_iter == 1:
            break

        # Surgical visual repair ONLY on slides that had pixel/contrast/bounds violations!
        for ps in krep.get("per_slide") or []:
            if ps.get("passed"):
                continue
            s_idx = int(ps["slide"]) - 1
            cur_sl = compiled_slides[s_idx]
            viols_txt = "\n".join(f"- {v['code']}: {v['message']}" for v in ps.get("violations") or [])
            defect_img = run_dir / "diagnostics" / f"slide_{s_idx + 1:02d}_defect.png"
            imgs = [defect_img] if defect_img.is_file() else None
            v_prompt = (
                f"Slide #{s_idx + 1} failed 1920x1080 pixel WCAG contrast / bounds verification:\n"
                f"{viols_txt}\n\n"
                f"Current `typst_code`:\n```typst\n{cur_sl['typst_code']}\n```\n\n"
                "Fix the visual defect (wrap bare text in `#dark-plaque[...]` or `#surface-card[...]` for high WCAG contrast, "
                "and tighten horizontal/vertical dimensions so nothing touches the canvas edge)."
            )
            try:
                fixed = query_llm_fn(
                    prompt=v_prompt,
                    schema=TYPST_SLIDE_REPAIR_SCHEMA,
                    system_prompt="You are a Visual Physics Repair Engineer fixing WCAG contrast and edge clipping in Typst slides.",
                    image_files=imgs,
                    effort="low",
                    model="claude-sonnet-5-5",
                )["result"]
                w_key = fixed.get("world") if fixed.get("world") in world_files else cur_sl.get("world", "intro")
                pre = build_typst_preamble(style_dna, world_files.get(w_key))
                t_code = rewrite_figure_refs_in_typst(str(fixed.get("typst_code") or ""), fig_paths, valid_frames)
                r2 = compile_single_typst_slide(s_idx + 1, t_code, pre, run_dir)
                if r2["ok"]:
                    cur_sl.update({
                        "title": fixed.get("title") or cur_sl["title"],
                        "world": w_key,
                        "typst_code": r2["sanitized_body"],
                        "svg_path": r2["svg_path"],
                        "typ_path": r2["typ_path"],
                    })
            except Exception:
                continue

    return compiled_slides, krep


# ==============================================================================
# 4. Multimodal Adversarial Critic Pass (Typst + Style Refs)
# ==============================================================================

def run_typst_adversarial_critic(
    run_dir: Path,
    compiled_slides: list[dict[str, Any]],
    narrative_thesis: str,
    condensed_tr: str,
    krep: dict[str, Any],
    style_sheet_path: Path | None,
    adversarial_sheet_builder: Any,
    fig_paths: dict[str, str],
    valid_frames: dict[str, str],
    author_provider: str,
    sdk_status_fn: Any,
    query_llm_fn: Any,
    lang_label: str,
    job_id: str | None = None,
) -> dict[str, Any] | None:
    """Critique rendered Typst slides against `style_refs_sheet.jpg` and rewrite weak/repetitive slides."""
    set_compile_status(
        True, 5, 5, 86,
        "5/5 Adversarial Critic Review (Design, Style & Narrative)",
        "Comparing rendered slides against video style DNA and layout diversity",
        job_id=job_id,
    )
    st = sdk_status_fn()
    critic_pref = None
    if author_provider in ("claude_agent_sdk", "anthropic_api") and "gemini_api" in st["providers"]:
        critic_pref = "gemini_api"
    elif author_provider == "gemini_api":
        if "claude_agent_sdk" in st["providers"]:
            critic_pref = "claude_agent_sdk"
        elif "anthropic_api" in st["providers"]:
            critic_pref = "anthropic_api"

    sheet_path = adversarial_sheet_builder(run_dir, len(compiled_slides))
    imgs = [p for p in (sheet_path, style_sheet_path) if p and p.is_file()]

    slides_summary = "\n\n".join(
        f"--- SLIDE #{i + 1:02d} (world={s.get('world')}, role={s.get('role')}) ---\n"
        f"Title: {s.get('title')}\n"
        f"Typst Code:\n{s.get('typst_code')}"
        for i, s in enumerate(compiled_slides)
    )

    prompt = f"""You are a ruthless ADVERSARIAL KEYNOTE CRITIC inspecting a Typst-compiled presentation.
Image 1 (`adversarial_sheet.jpg`) shows the rendered `1920x1080` slides (`SLIDE #01` .. `SLIDE #{len(compiled_slides):02d}`).
{"Image 2 (`style_refs_sheet.jpg`) shows the video's native visual style references." if style_sheet_path else ""}

Core Thesis: {narrative_thesis}
Language: {lang_label}
Visual Compiler Status: {krep['passed_slides']}/{krep['slide_count']} slides passed WCAG & bounds checks.
Available compiled figures: {list(fig_paths.values())}
Available real video frames: {['/' + v for v in valid_frames.values()]}

Current Slides & Typst Code:
{slides_summary}

Transcript Excerpt:
{condensed_tr[:14000]}

AUDIT STRICTLY AGAINST 3 PILLARS (0–100):
1. VISUAL ATTRACTIVENESS & LAYOUT VARIETY (`design_score`):
   - Do consecutive slides look like the exact same rectangular card template? If 3+ slides in a row look visually monotonous, rewrite 2–3 of them using varied Typst layouts (`#grid` asymmetric splits, `#table` comparisons, giant `#text(size: 56pt)` metric callouts, multi-column timelines, `#dark-plaque` vs `#surface-card` contrast)!
   - Is any slide cluttered, awkwardly empty, or suffering from weak typography hierarchy?
2. STYLE & ASSET FIDELITY (`content_score`):
   - Were real video frames (`/assets/hero_frames/...`) and compiled figures (`/figures/...`) integrated cleanly with clear captions?
   - Are all equations in clean Typst math and all facts grounded in the transcript?
3. NARRATIVE ARC & ACTION-TITLE SPINE (`coherence_score`):
   - Does reading the slide headlines in sequence tell a gripping assertion-driven story following the video's chapters?

If `score_0_100 >= 91` and design is genuinely varied and attractive, return `verdict="APPROVE"` with `slide_rewrites=[]`.
Otherwise return `verdict="REVISE"` and provide `slide_rewrites` (rewrite ONLY the 1 to 4 weakest slides with upgraded `revised_typst_code` that fits on 1 page of `960pt x 540pt`!)."""

    try:
        resp = query_llm_fn(
            prompt=prompt,
            schema=TYPST_ADVERSARIAL_CRITIC_SCHEMA,
            system_prompt="You are an Adversarial Typst Presentation Critic. Upgrade monotonous or weak slides with bold, varied Typst compositions.",
            image_files=imgs or None,
            effort="medium",
            prefer_provider=critic_pref,
        )
        out = resp["result"]
        out["_critic_model"] = resp.get("model", "adversarial-critic")
        return out
    except Exception as exc:
        return {
            "verdict": "SKIPPED",
            "score_0_100": 0,
            "content_score": 0,
            "design_score": 0,
            "coherence_score": 0,
            "critique_summary": f"Critic skipped: {str(exc)[:180]}",
            "slide_rewrites": [],
        }
