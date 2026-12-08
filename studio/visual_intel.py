"""Pilonul 1 — High-Resolution Visual Intelligence Extractor (`studio/visual_intel.py`).

Reads Bucket-B (`diagram_refs.json`) high-resolution frame paths, selects up to 12
highest-ranked frames on disk, composites crisp 2x2 high-res JPEGs (1600px wide,
<= 320 KB) with `[shot_id · MM:SS]` labels, and runs parallel Sonnet 5.5 (`effort="low"`)
batches to extract structured visual facts (payoff matrices, data tables, equations,
charts, architecture diagrams) into `session/visual_facts.json`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from studio import claude_sdk_engine
from studio.frame_roles import _atomic_write_json, _fmt_mmss, separate_session_frames

MAX_BATCH_SHEET_WIDTH = 1600
MAX_BATCH_SHEET_BYTES = 320 * 1024
MAX_SUMMARY_CHARS = 5000

VISUAL_KINDS = (
    "payoff_matrix",
    "data_table",
    "chart_on_screen",
    "equation_proof",
    "architecture_diagram",
    "sports_telemetry",
    "product_spec",
    "cinema_scene",
    "other",
)

VISUAL_FACTS_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["frames"],
    "properties": {
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "shot_id",
                    "visual_kind",
                    "title",
                    "exact_transcription",
                    "table_headers",
                    "table_rows",
                    "relationships",
                    "key_numbers",
                    "chart_worthy",
                ],
                "properties": {
                    "shot_id": {"type": "string"},
                    "visual_kind": {
                        "type": "string",
                        "enum": list(VISUAL_KINDS),
                    },
                    "title": {"type": "string"},
                    "exact_transcription": {"type": "string"},
                    "table_headers": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "table_rows": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "relationships": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "key_numbers": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "chart_worthy": {"type": "boolean"},
                },
            },
        },
    },
}

_VISUAL_INTEL_SYSTEM_PROMPT = (
    "You are a precision visual data transcriber for scientific, mathematical, technical, "
    "financial, and documentary video frames. Each attached 2x2 high-resolution contact sheet "
    "contains up to 4 video frames clearly labeled [shot_id · MM:SS] above each tile. "
    "Transcribe every visible formula, payoff matrix, periodic table, chart axis/series, "
    "architecture block, or telemetry table accurately from the pixels. Never invent values "
    "that are illegible or absent. Use exact shot_id strings from the tile labels."
)


def _load_font(size: int = 18) -> ImageFont.ImageFont:
    fonts_dir = Path(__file__).resolve().parent.parent / "fonts"
    for fname in ("Inter-Bold.ttf", "Inter-SemiBold.ttf", "PlusJakartaSans-Bold.ttf", "Inter-Regular.ttf"):
        fp = fonts_dir / fname
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size)
            except Exception:
                pass
    return ImageFont.load_default()


def _resolve_frame_file(session_dir: Path, item: dict[str, Any]) -> Path | None:
    """Resolve an existing non-empty frame file path, preferring `session/frames/`."""
    shot_id = str(item.get("shot_id") or "").strip()
    candidates: list[Path] = []

    for key in ("frame_path", "path", "rel_path"):
        raw = str(item.get(key) or "").strip()
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = session_dir / raw
        candidates.append(p)

    if shot_id:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidates.append(session_dir / "frames" / f"{shot_id}{ext}")

    # Prefer files inside `frames/` if multiple candidates exist
    frames_candidates = [p for p in candidates if "frames" in p.parts and p.is_file() and p.stat().st_size > 0]
    if frames_candidates:
        return frames_candidates[0].resolve()

    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p.resolve()
    return None


def _split_into_balanced_batches(items: list[dict[str, Any]], max_per_batch: int = 4) -> list[list[dict[str, Any]]]:
    """Split `items` (1..12) into 1-3 balanced batches of at most `max_per_batch` frames."""
    n = len(items)
    if n <= 0:
        return []
    num_batches = math.ceil(n / max_per_batch)
    base, rem = divmod(n, num_batches)
    batches: list[list[dict[str, Any]]] = []
    idx = 0
    for b in range(num_batches):
        sz = base + (1 if b < rem else 0)
        batches.append(items[idx : idx + sz])
        idx += sz
    return batches


def build_highres_batch_sheet(
    batch_items: list[dict[str, Any]],
    out_path: Path | str,
    *,
    width: int = MAX_BATCH_SHEET_WIDTH,
    max_bytes: int = MAX_BATCH_SHEET_BYTES,
) -> dict[str, Any]:
    """Composite up to 4 frames into a crisp 2x2 high-res JPEG (`1600px` wide, `<= 320 KB`)
    with `[shot_id · MM:SS]` labels placed cleanly above each tile so zero content is occluded.
    """
    out = Path(out_path)
    valid = [it for it in batch_items[:4] if it.get("resolved_frame_path") and Path(str(it["resolved_frame_path"])).is_file()]
    if not valid:
        return {"path": str(out), "bytes": 0, "width": 0, "height": 0, "count": 0}

    cols = 2
    rows = 2 if len(valid) > 2 else 1
    pad = 12
    label_h = 30
    tile_w = (width - (cols + 1) * pad) // cols  # 782px at width=1600
    tile_h = round(tile_w * 9 / 16)              # 440px (16:9)
    canvas_w = cols * tile_w + (cols + 1) * pad  # 1600px exact
    canvas_h = pad + rows * (label_h + tile_h + pad)

    sheet = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    font_lbl = _load_font(17)

    for idx, it in enumerate(valid):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y_lbl = pad + r * (label_h + tile_h + pad)
        y_img = y_lbl + label_h

        shot_id = str(it.get("shot_id") or f"F{idx + 1}")
        t_s = float(it.get("t_s", 0.0) or 0.0)
        label = f"[{shot_id} · {_fmt_mmss(t_s)}]"

        draw.rectangle([x0, y_lbl, x0 + tile_w, y_lbl + label_h], fill=(10, 12, 18))
        draw.text((x0 + 10, y_lbl + 5), label, fill=(248, 250, 252), font=font_lbl)

        draw.rectangle([x0, y_img, x0 + tile_w, y_img + tile_h], fill=(24, 27, 34))
        try:
            with Image.open(str(it["resolved_frame_path"])) as im:
                rgb = im.convert("RGB")
                contained = ImageOps.contain(rgb, (tile_w, tile_h), method=Image.LANCZOS)
                ox = x0 + (tile_w - contained.width) // 2
                oy = y_img + (tile_h - contained.height) // 2
                sheet.paste(contained, (ox, oy))
        except Exception:
            pass

    out.parent.mkdir(parents=True, exist_ok=True)
    best_bytes: bytes | None = None
    final_w, final_h = canvas_w, canvas_h

    for scale in (1.0, 0.90, 0.80, 0.70):
        cur = (
            sheet
            if scale == 1.0
            else sheet.resize(
                (max(640, int(round(canvas_w * scale))), max(360, int(round(canvas_h * scale)))),
                Image.LANCZOS,
            )
        )
        for quality in (86, 80, 74, 68, 62, 54, 46):
            buf = io.BytesIO()
            cur.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
            raw = buf.getvalue()
            best_bytes = raw
            final_w, final_h = cur.size
            if len(raw) <= max_bytes:
                out.write_bytes(raw)
                return {
                    "path": str(out),
                    "bytes": len(raw),
                    "width": final_w,
                    "height": final_h,
                    "count": len(valid),
                }

    if best_bytes is not None:
        out.write_bytes(best_bytes)
        return {
            "path": str(out),
            "bytes": len(best_bytes),
            "width": final_w,
            "height": final_h,
            "count": len(valid),
        }
    return {"path": str(out), "bytes": 0, "width": 0, "height": 0, "count": 0}


def _build_batch_prompt(batch_items: list[dict[str, Any]], batch_idx: int, total_batches: int) -> str:
    lines = [
        f"Inspect the attached 2x2 high-resolution frame sheet (Batch {batch_idx + 1}/{total_batches}).",
        "Return one JSON entry in `frames` for EACH of the following shot_ids in order:",
    ]
    for it in batch_items:
        sid = str(it.get("shot_id") or "")
        tc = _fmt_mmss(float(it.get("t_s", 0.0) or 0.0))
        ocr = str(it.get("ocr_text") or "").strip()
        ocr_hint = f" | noisy_ocr_hint={ocr[:160]}" if ocr else ""
        lines.append(f"- [{sid} · {tc}] media_class={it.get('media_class', 'CAMERA')}{ocr_hint}")
    lines.append(
        "\nInstructions:\n"
        "1. Read directly from the high-res image pixels (do NOT trust noisy OCR over what you see).\n"
        "2. For payoff matrices, periodic tables, or data tables, fill `table_headers` and `table_rows` completely.\n"
        "3. For equations/proofs, put the exact mathematical expression(s) in `exact_transcription`.\n"
        "4. Put causal/structural links in `relationships` and exact numbers/units in `key_numbers`.\n"
        "5. Set `chart_worthy=true` ONLY if the frame shows a real matrix, data table, chart, equation, "
        "architecture diagram, or sports/product telemetry worth redrawing or structuring."
    )
    return "\n".join(lines)


def _normalize_extracted_frame(raw: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    vk = str(raw.get("visual_kind") or "other").strip()
    if vk not in VISUAL_KINDS:
        vk = "other"
    t_s = float(meta.get("t_s", 0.0) or 0.0)
    return {
        "shot_id": str(meta.get("shot_id") or raw.get("shot_id") or ""),
        "rank": int(meta.get("rank", 0) or 0),
        "t_s": round(t_s, 2),
        "timecode": _fmt_mmss(t_s),
        "frame_path": str(meta.get("resolved_frame_path") or meta.get("frame_path") or meta.get("path") or ""),
        "visual_kind": vk,
        "title": str(raw.get("title") or meta.get("summary_hint") or "").strip(),
        "exact_transcription": str(raw.get("exact_transcription") or "").strip(),
        "table_headers": [str(x).strip() for x in (raw.get("table_headers") or []) if str(x).strip()],
        "table_rows": [
            [str(cell).strip() for cell in row]
            for row in (raw.get("table_rows") or [])
            if isinstance(row, list)
        ],
        "relationships": [str(x).strip() for x in (raw.get("relationships") or []) if str(x).strip()],
        "key_numbers": [str(x).strip() for x in (raw.get("key_numbers") or []) if str(x).strip()],
        "chart_worthy": bool(raw.get("chart_worthy", False)),
    }


def _fallback_frame_from_ref(meta: dict[str, Any]) -> dict[str, Any]:
    t_s = float(meta.get("t_s", 0.0) or 0.0)
    ocr = str(meta.get("ocr_text") or "").strip()
    hint = str(meta.get("summary_hint") or "").strip()
    low = f"{hint} {ocr}".lower()
    vk = "other"
    if any(k in low for k in ("matrix", "table", "periodic")):
        vk = "data_table"
    elif any(k in low for k in ("=", "theorem", "proof", "equation", "f(")):
        vk = "equation_proof"
    elif any(k in low for k in ("chart", "plot", "spectrum", "graph")):
        vk = "chart_on_screen"
    return {
        "shot_id": str(meta.get("shot_id") or ""),
        "rank": int(meta.get("rank", 0) or 0),
        "t_s": round(t_s, 2),
        "timecode": _fmt_mmss(t_s),
        "frame_path": str(meta.get("resolved_frame_path") or meta.get("frame_path") or meta.get("path") or ""),
        "visual_kind": vk,
        "title": hint or f"Frame {meta.get('shot_id', '')}",
        "exact_transcription": ocr,
        "table_headers": [],
        "table_rows": [],
        "relationships": [],
        "key_numbers": [],
        "chart_worthy": vk != "other",
    }


def _build_summary_text(frames: list[dict[str, Any]], max_chars: int = MAX_SUMMARY_CHARS) -> str:
    """Build a compact <= 5,000-char visual facts digest for downstream planners."""
    if not frames:
        return "No visual frames extracted from Bucket B."

    blocks: list[str] = []
    used = 0
    for f in frames:
        sid = f.get("shot_id", "")
        tc = f.get("timecode", "00:00")
        vk = f.get("visual_kind", "other")
        cw = "chart_worthy" if f.get("chart_worthy") else "context_only"
        title = str(f.get("title") or "").strip()
        lines = [f"[{sid} @ {tc}] ({vk} | {cw}) {title}".strip()]

        trans = str(f.get("exact_transcription") or "").strip()
        if trans:
            lines.append(f"  Text: {trans[:360]}")

        headers = f.get("table_headers") or []
        rows = f.get("table_rows") or []
        if headers or rows:
            hdr_str = " | ".join(str(h) for h in headers[:8])
            row_strs = [" | ".join(str(c) for c in r[:8]) for r in rows[:5]]
            tbl_line = f"  Table: [{hdr_str}]" if hdr_str else "  Table:"
            if row_strs:
                tbl_line += " -> " + " ; ".join(row_strs)
            lines.append(tbl_line[:420])

        rels = f.get("relationships") or []
        if rels:
            lines.append(f"  Relations: {'; '.join(str(r) for r in rels[:4])}"[:300])

        nums = f.get("key_numbers") or []
        if nums:
            lines.append(f"  Numbers: {', '.join(str(n) for n in nums[:8])}"[:220])

        block = "\n".join(lines)
        sep_len = 2 if blocks else 0
        if used + sep_len + len(block) > max_chars:
            remaining = max_chars - used - sep_len
            if remaining >= 80:
                blocks.append(block[: remaining - 3].rstrip() + "...")
            break
        blocks.append(block)
        used += sep_len + len(block)

    out = "\n\n".join(blocks)
    if len(out) > max_chars:
        out = out[: max_chars - 3].rstrip() + "..."
    return out


def load_visual_facts(session_dir: Path | str) -> dict[str, Any] | None:
    """Load `session/visual_facts.json` if present and valid, else return None."""
    p = Path(session_dir) / "visual_facts.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and (isinstance(data.get("frames"), list) or isinstance(data.get("items"), list)):
            if "frames" not in data:
                data["frames"] = list(data["items"])
            if "items" not in data:
                data["items"] = list(data["frames"])
            return data
    except Exception:
        return None
    return None


def extract_visual_facts(
    session_dir: Path | str,
    *,
    force: bool = False,
    max_frames: int = 12,
) -> dict[str, Any]:
    """Extract structured visual facts from top Bucket-B frames in parallel 2x2 high-res batches.

    Strictly fail-open: never raises on empty Bucket B, missing frames, or LLM timeout.
    """
    sdir = Path(session_dir)
    out_path = sdir / "visual_facts.json"

    if not force:
        cached = load_visual_facts(sdir)
        if cached is not None:
            return cached

    # Load or build diagram_refs.json
    diag_refs: list[dict[str, Any]] = []
    diag_path = sdir / "diagram_refs.json"
    if diag_path.is_file():
        try:
            djson = json.loads(diag_path.read_text(encoding="utf-8"))
            if isinstance(djson, dict) and isinstance(djson.get("diagram_refs"), list):
                diag_refs = [x for x in djson["diagram_refs"] if isinstance(x, dict)]
        except Exception:
            diag_refs = []

    if not diag_refs:
        try:
            sep = separate_session_frames(sdir)
            diag_refs = [x for x in (sep.get("diagram_refs") or []) if isinstance(x, dict)]
        except Exception as exc:
            payload = {
                "schema_version": 1,
                "status": "empty",
                "frame_count": 0,
                "batches_attempted": 0,
                "batches_succeeded": 0,
                "frames": [],
                "items": [],
                "summary_text": "No visual frames available (frame separation failed).",
                "errors": [str(exc)[:180]],
            }
            try:
                _atomic_write_json(out_path, payload)
            except Exception:
                pass
            return payload

    eff_max = max(0, min(12, int(max_frames)))
    eligible: list[dict[str, Any]] = []
    for item in diag_refs:
        if len(eligible) >= eff_max:
            break
        resolved = _resolve_frame_file(sdir, item)
        if resolved is None:
            continue
        enriched = dict(item)
        enriched["resolved_frame_path"] = str(resolved)
        eligible.append(enriched)

    if not eligible:
        payload = {
            "schema_version": 1,
            "status": "empty",
            "frame_count": 0,
            "batches_attempted": 0,
            "batches_succeeded": 0,
            "frames": [],
            "items": [],
            "summary_text": "No on-disk Bucket-B diagram frames found.",
            "errors": [],
        }
        try:
            _atomic_write_json(out_path, payload)
        except Exception:
            pass
        return payload

    batches = _split_into_balanced_batches(eligible, max_per_batch=4)
    errors: list[str] = []
    batch_results: dict[int, dict[str, dict[str, Any]]] = {}
    batches_succeeded = 0

    with tempfile.TemporaryDirectory(prefix="vds_visual_intel_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        sheet_jobs: list[tuple[int, list[dict[str, Any]], Path]] = []
        for b_idx, b_items in enumerate(batches):
            sheet_path = tmp_root / f"batch_{b_idx + 1}.jpg"
            info = build_highres_batch_sheet(b_items, sheet_path)
            if info["count"] > 0 and Path(info["path"]).is_file():
                sheet_jobs.append((b_idx, b_items, Path(info["path"])))

        def _run_batch(b_idx: int, b_items: list[dict[str, Any]], s_path: Path) -> tuple[int, dict[str, dict[str, Any]], str | None]:
            prompt = _build_batch_prompt(b_items, b_idx, len(sheet_jobs))
            try:
                resp = claude_sdk_engine.query_claude_sdk_json(
                    prompt=prompt,
                    schema=VISUAL_FACTS_BATCH_SCHEMA,
                    system_prompt=_VISUAL_INTEL_SYSTEM_PROMPT,
                    image_files=[s_path],
                    effort="low",
                    model="claude-sonnet-5-5",
                    timeout_s=65.0,
                )
                result = resp.get("result") if isinstance(resp, dict) else None
                raw_frames = result.get("frames") if isinstance(result, dict) else None
                if not isinstance(raw_frames, list):
                    return b_idx, {}, f"batch {b_idx + 1}: malformed response"
                by_id: dict[str, dict[str, Any]] = {}
                for rf in raw_frames:
                    if isinstance(rf, dict) and rf.get("shot_id"):
                        by_id[str(rf["shot_id"]).strip().upper()] = rf
                return b_idx, by_id, None
            except Exception as exc:
                return b_idx, {}, f"batch {b_idx + 1}: {str(exc).strip()[:160]}"

        if sheet_jobs:
            with ThreadPoolExecutor(max_workers=min(3, len(sheet_jobs))) as pool:
                futures = []
                for b_idx, b_items, s_path in sheet_jobs:
                    ctx = contextvars.copy_context()
                    futures.append(pool.submit(ctx.run, _run_batch, b_idx, b_items, s_path))
                for fut in futures:
                    try:
                        b_idx, by_id, err = fut.result()
                        if err:
                            errors.append(err)
                        if by_id:
                            batch_results[b_idx] = by_id
                            batches_succeeded += 1
                    except Exception as exc:
                        errors.append(f"worker failure: {str(exc).strip()[:160]}")

    # Merge batches in original Bucket-B rank order, falling back gracefully per-frame if needed
    merged_frames: list[dict[str, Any]] = []
    for b_idx, b_items in enumerate(batches):
        by_id = batch_results.get(b_idx, {})
        for meta in b_items:
            sid_key = str(meta.get("shot_id") or "").strip().upper()
            raw = by_id.get(sid_key)
            if raw is not None:
                merged_frames.append(_normalize_extracted_frame(raw, meta))
            else:
                merged_frames.append(_fallback_frame_from_ref(meta))

    if batches_succeeded == len(batches) and not errors:
        status = "ok"
    elif batches_succeeded > 0:
        status = "partial"
    else:
        status = "fallback"

    summary_text = _build_summary_text(merged_frames, max_chars=MAX_SUMMARY_CHARS)
    payload = {
        "schema_version": 1,
        "status": status,
        "frame_count": len(merged_frames),
        "batches_attempted": len(batches),
        "batches_succeeded": batches_succeeded,
        "frames": merged_frames,
        "items": merged_frames,
        "summary_text": summary_text,
        "errors": errors,
    }
    try:
        _atomic_write_json(out_path, payload)
    except Exception:
        pass
    return payload


__all__ = [
    "VISUAL_FACTS_BATCH_SCHEMA",
    "VISUAL_KINDS",
    "build_highres_batch_sheet",
    "extract_visual_facts",
    "load_visual_facts",
]
