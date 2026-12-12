"""End-to-end orchestrator for Master Plan v7.0 — 30m–4h Video to Podcast-Presentation Video.

Composes Modules 1–3 in strict order:
  1. studio.long_video_segmenter.build_long_video_segments
  2. studio.podcast_architect.run_multimodal_map_workers
  3. studio.podcast_architect.build_podcast_blueprint
  4. studio.podcast_dialogue.generate_podcast_dialogue
  5. studio.podcast_audio.synthesize_podcast_audio
  6. studio.podcast_video.render_podcast_video

Persists a web-ready manifest at ``runs/<slug>/podcast_v7/podcast_manifest.json``
with ``/runs/<slug>/podcast_v7/...`` URLs and provides a CLI entrypoint:
  ``python3 -m studio.podcast_pipeline --slug <slug>``
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ProgressCallback = Callable[[int, str, str], None]

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DISALLOWED_VOICES = {"am_adam"}


def _emit_progress(
    progress_cb: ProgressCallback | None,
    pct: int,
    stage: str,
    detail: str = "",
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(max(0, min(100, int(pct))), str(stage), str(detail))
    except Exception:
        pass


def _sanitize_slug(raw: str | None) -> str:
    s = str(raw or "").strip()
    if not s or ".." in s or "/" in s or "\\" in s:
        return ""
    if not _SAFE_SLUG_RE.fullmatch(s):
        return ""
    return s


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _import_callable(module_name: str, attr_name: str) -> Callable[..., Any]:
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"Required module '{module_name}' is not available yet: {exc}"
        ) from exc
    fn = getattr(mod, attr_name, None)
    if not callable(fn):
        raise RuntimeError(f"Module '{module_name}' does not export callable '{attr_name}'")
    return fn


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn`` passing only kwargs it actually accepts (defensive cross-module seam)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _path_to_run_url(
    raw: Any,
    *,
    runs_dir: Path,
    slug: str,
    out_dir: Path,
) -> str | None:
    """Convert an absolute or relative path inside ``runs_dir`` or ``out_dir`` to ``/runs/...``."""
    if not raw or not isinstance(raw, (str, Path)):
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.startswith("/runs/"):
        return s
    if s.startswith(("http://", "https://", "data:")):
        return s

    runs_resolved = runs_dir.resolve()
    out_resolved = out_dir.resolve()
    p = Path(s)
    candidates: list[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(out_resolved / p)
        candidates.append(runs_resolved / slug / p)
        candidates.append(runs_resolved / p)

    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved.is_relative_to(runs_resolved):
            rel = resolved.relative_to(runs_resolved).as_posix()
            return f"/runs/{rel}"

    # Fallback: if caller gave a relative path inside podcast_v7 (e.g. "slides/V01.png")
    if not p.is_absolute():
        clean = p.as_posix().lstrip("./")
        if clean.startswith("podcast_v7/"):
            return f"/runs/{slug}/{clean}"
        return f"/runs/{slug}/podcast_v7/{clean}"
    return None


def _rewrite_local_paths_recursive(
    obj: Any,
    *,
    runs_dir: Path,
    slug: str,
    out_dir: Path,
) -> Any:
    """Convert any local paths under ``runs_dir`` to ``/runs/<slug>/...`` URLs in nested dicts."""
    if isinstance(obj, list):
        return [
            _rewrite_local_paths_recursive(item, runs_dir=runs_dir, slug=slug, out_dir=out_dir)
            for item in obj
        ]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, (str, Path)) and (
                k.endswith("_url") or k in ("url", "png_url", "mp4_url", "mp3_url", "vtt_url", "plate_url", "slide_url")
            ):
                converted = _path_to_run_url(v, runs_dir=runs_dir, slug=slug, out_dir=out_dir)
                out[k] = converted if converted is not None else str(v)
            elif isinstance(v, (str, Path)) and k.endswith("_path"):
                # Keep original path key AND also synthesize sibling *_url if inside runs_dir
                s_val = str(v)
                url_val = _path_to_run_url(s_val, runs_dir=runs_dir, slug=slug, out_dir=out_dir)
                out[k] = url_val if url_val is not None else s_val
                url_key = k[:-5] + "_url"
                if url_val is not None and url_key not in obj and url_key not in out:
                    out[url_key] = url_val
            else:
                out[k] = _rewrite_local_paths_recursive(v, runs_dir=runs_dir, slug=slug, out_dir=out_dir)
        return out
    if isinstance(obj, Path):
        return _path_to_run_url(obj, runs_dir=runs_dir, slug=slug, out_dir=out_dir) or str(obj)
    return obj


def _ensure_approved_style_kit(
    session_dir: Path,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any] | None:
    """Ensure ``approved_style_kit.json`` exists in ``session_dir`` (fail-open)."""
    kit_path = session_dir / "approved_style_kit.json"
    if kit_path.is_file():
        try:
            data = json.loads(kit_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    _emit_progress(progress_cb, 8, "Style Kit", "Generating & approving unified style kit…")
    try:
        spe = importlib.import_module("studio.style_preview_engine")
        gen_fn = getattr(spe, "generate_unified_style_preview", None)
        app_fn = getattr(spe, "approve_style_kit", None)
        load_fn = getattr(spe, "load_approved_style_kit", None)
        if callable(gen_fn):
            _call_with_supported_kwargs(gen_fn, session_dir, force=False)
        if callable(app_fn):
            approved = _call_with_supported_kwargs(app_fn, session_dir)
            if isinstance(approved, dict):
                return approved
        if callable(load_fn):
            loaded = load_fn(session_dir)
            if isinstance(loaded, dict):
                return loaded
    except Exception as exc:
        _emit_progress(
            progress_cb,
            10,
            "Style Kit (fallback)",
            f"Style kit generation skipped (fail-open): {str(exc)[:160]}",
        )
    return None


def _resolve_source_video(
    session_dir: Path,
    video_path: Path | str | None,
) -> Path | None:
    if video_path:
        p = Path(video_path)
        if p.is_file():
            return p
    try:
        seg_mod = importlib.import_module("studio.long_video_segmenter")
        finder = getattr(seg_mod, "find_source_video_path", None)
        if callable(finder):
            found = finder(session_dir)
            if found and Path(found).is_file():
                return Path(found)
    except Exception:
        pass
    # Fallback direct check in session.json
    sess_file = session_dir / "session.json"
    if sess_file.is_file():
        try:
            sess = json.loads(sess_file.read_text(encoding="utf-8"))
            for cand in (
                sess.get("video_path"),
                sess.get("source_ref"),
                (sess.get("video") or {}).get("path") if isinstance(sess.get("video"), dict) else None,
            ):
                if cand and isinstance(cand, str):
                    cp = Path(cand)
                    if cp.is_file():
                        return cp
        except Exception:
            pass
    return None


def _build_web_manifest(
    *,
    runs_dir: Path,
    slug: str,
    out_dir: Path,
    resolved_vid: Path | None,
    segments_doc: dict[str, Any],
    blueprint: dict[str, Any],
    timings_doc: dict[str, Any],
    video_res: dict[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble and normalize the final web-ready ``podcast_manifest.json``."""
    base = (
        _rewrite_local_paths_recursive(
            dict(video_res) if isinstance(video_res, dict) else {},
            runs_dir=runs_dir,
            slug=slug,
            out_dir=out_dir,
        )
        or {}
    )

    def _rel_if_exists(rel: str) -> str | None:
        return f"/runs/{slug}/podcast_v7/{rel}" if (out_dir / rel).is_file() else None

    mp4_url = base.get("mp4_url") or _rel_if_exists("final.mp4")
    mp3_url = base.get("mp3_url") or _path_to_run_url(
        timings_doc.get("mp3_path"), runs_dir=runs_dir, slug=slug, out_dir=out_dir
    ) or _rel_if_exists("podcast.mp3")
    vtt_url = base.get("vtt_url") or _path_to_run_url(
        timings_doc.get("vtt_path"), runs_dir=runs_dir, slug=slug, out_dir=out_dir
    ) or _rel_if_exists("subtitles.vtt")

    # Normalize slides list
    raw_slides = base.get("slides") or blueprint.get("slides") or []
    slides_norm: list[dict[str, Any]] = []
    slide_url_by_slot: dict[str, str] = {}
    for sl in raw_slides:
        if not isinstance(sl, dict):
            continue
        item = _rewrite_local_paths_recursive(dict(sl), runs_dir=runs_dir, slug=slug, out_dir=out_dir)
        slot_id = str(item.get("slot_id") or item.get("visual_slot_id") or "")
        png_url = item.get("png_url") or (
            _rel_if_exists(f"slides/{slot_id}.png") if slot_id else None
        )
        if png_url:
            item["png_url"] = png_url
            if slot_id:
                slide_url_by_slot[slot_id] = png_url
        slides_norm.append(item)

    # Normalize turns list (prefer timings_doc turns enriched with plate URLs)
    raw_turns = base.get("turns") or timings_doc.get("turns") or []
    turns_norm: list[dict[str, Any]] = []
    pillar_times: dict[str, dict[str, Any]] = {}
    for idx, t in enumerate(raw_turns):
        if not isinstance(t, dict):
            continue
        tn = _rewrite_local_paths_recursive(dict(t), runs_dir=runs_dir, slug=slug, out_dir=out_dir)
        tid = str(tn.get("turn_id") or f"T{idx + 1:02d}")
        tn["turn_id"] = tid
        tn.setdefault("turn_idx", idx)
        vslot = str(tn.get("visual_slot_id") or "")
        cb_slot = tn.get("callback_ref_slot_id") or None

        plate_url = tn.get("plate_url") or _rel_if_exists(f"turn_plates/{tid}.png")
        slide_url = tn.get("slide_url") or (
            slide_url_by_slot.get(vslot) or (_rel_if_exists(f"slides/{vslot}.png") if vslot else None)
        )
        if plate_url:
            tn["plate_url"] = plate_url
        elif slide_url:
            tn["plate_url"] = slide_url
        if slide_url:
            tn["slide_url"] = slide_url
        if cb_slot:
            cb_url = slide_url_by_slot.get(str(cb_slot)) or _rel_if_exists(f"slides/{cb_slot}.png")
            if cb_url:
                tn["callback_ref_slide_url"] = cb_url

        pid = str(tn.get("pillar_id") or "")
        start_ms = int(tn.get("start_ms") or 0)
        end_ms = int(tn.get("end_ms") or start_ms)
        if pid:
            pt = pillar_times.setdefault(
                pid, {"start_ms": start_ms, "end_ms": end_ms, "turn_indices": []}
            )
            pt["start_ms"] = min(pt["start_ms"], start_ms)
            pt["end_ms"] = max(pt["end_ms"], end_ms)
            pt["turn_indices"].append(idx)
        turns_norm.append(tn)

    # Normalize pillars list
    raw_pillars = base.get("pillars") or blueprint.get("pillars") or []
    pillars_norm: list[dict[str, Any]] = []
    for p in raw_pillars:
        if not isinstance(p, dict):
            continue
        pi = _rewrite_local_paths_recursive(dict(p), runs_dir=runs_dir, slug=slug, out_dir=out_dir)
        pid = str(pi.get("pillar_id") or "")
        slot = str(pi.get("slide_slot_id") or pi.get("visual_slot_id") or "")
        if not slot:
            for sl in slides_norm:
                if str(sl.get("pillar_id") or "") == pid:
                    slot = str(sl.get("slot_id") or "")
                    break
        if slot:
            pi["slide_slot_id"] = slot
            if slot in slide_url_by_slot:
                pi["slide_url"] = slide_url_by_slot[slot]
        if pid in pillar_times:
            pi.setdefault("start_ms", pillar_times[pid]["start_ms"])
            pi.setdefault("end_ms", pillar_times[pid]["end_ms"])
            pi.setdefault("turn_count", len(pillar_times[pid]["turn_indices"]))
        pillars_norm.append(pi)

    source_video_url = (
        _path_to_run_url(resolved_vid, runs_dir=runs_dir, slug=slug, out_dir=out_dir)
        if resolved_vid is not None
        else None
    )
    if source_video_url and not source_video_url.startswith("/runs/"):
        source_video_url = None

    total_ms = int(
        base.get("total_duration_ms")
        or timings_doc.get("total_duration_ms")
        or (turns_norm[-1]["end_ms"] if turns_norm else 0)
    )

    manifest: dict[str, Any] = {
        **base,
        "schema_version": 1,
        "ok": True,
        "slug": slug,
        "video_title": (
            base.get("video_title")
            or blueprint.get("video_title")
            or segments_doc.get("video_title")
            or slug
        ),
        "duration_s": float(segments_doc.get("duration_s") or blueprint.get("duration_s") or 0.0),
        "chapter_source": segments_doc.get("chapter_source") or "unknown",
        "narrative_mode": blueprint.get("narrative_mode") or "thematic_weave",
        "cold_open_hook": blueprint.get("cold_open_hook") or "",
        "total_duration_ms": total_ms,
        "provider_used": timings_doc.get("provider_used") or base.get("provider_used") or "unknown",
        "voices": timings_doc.get("voices") or base.get("voices") or {},
        "hosts": timings_doc.get("hosts")
        or base.get("hosts")
        or {
            "A": {"name": "Maya", "role": "enthusiastic"},
            "B": {"name": "Liam", "role": "analytical"},
        },
        "mp4_url": mp4_url,
        "mp3_url": mp3_url,
        "vtt_url": vtt_url,
        "source_video_url": source_video_url,
        "waveform_peaks": timings_doc.get("waveform_peaks") or base.get("waveform_peaks") or [],
        "pillars": pillars_norm,
        "callbacks": blueprint.get("callbacks") or base.get("callbacks") or [],
        "slides": slides_norm,
        "turns": turns_norm,
        "turn_count": len(turns_norm),
        "pillar_count": len(pillars_norm),
        "segment_count": len(segments_doc.get("segments") or []),
        "elapsed_s": round(elapsed_s, 2),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return manifest


def load_podcast_manifest(runs_dir: Path | str, slug: str) -> dict[str, Any] | None:
    """Load and URL-normalize ``runs/<slug>/podcast_v7/podcast_manifest.json`` if present."""
    clean_slug = _sanitize_slug(slug)
    if not clean_slug:
        return None
    runs_path = Path(runs_dir)
    out_dir = runs_path / clean_slug / "podcast_v7"
    manifest_path = out_dir / "podcast_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        norm = _rewrite_local_paths_recursive(
            raw, runs_dir=runs_path, slug=clean_slug, out_dir=out_dir
        )
        norm.setdefault("slug", clean_slug)
        norm.setdefault("ok", True)
        if not norm.get("mp4_url") and (out_dir / "final.mp4").is_file():
            norm["mp4_url"] = f"/runs/{clean_slug}/podcast_v7/final.mp4"
        if not norm.get("mp3_url") and (out_dir / "podcast.mp3").is_file():
            norm["mp3_url"] = f"/runs/{clean_slug}/podcast_v7/podcast.mp3"
        if not norm.get("vtt_url") and (out_dir / "subtitles.vtt").is_file():
            norm["vtt_url"] = f"/runs/{clean_slug}/podcast_v7/subtitles.vtt"
        return norm
    except Exception:
        return None


def run_podcast_video_pipeline(
    runs_dir: Path | str,
    slug: str | None = None,
    *,
    video_path: Path | str | None = None,
    youtube_url: Path | str | None = None,
    tts_provider: str = "auto",
    voice_a: str = "af_heart",
    voice_b: str = "am_fenrir",
    force: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run the complete v7.0 Podcast-Presentation Video pipeline for a video or existing session."""
    t0 = time.monotonic()
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)

    if voice_b in _DISALLOWED_VOICES:
        voice_b = "am_fenrir"
    if voice_a in _DISALLOWED_VOICES:
        voice_a = "af_heart"

    clean_slug = _sanitize_slug(slug) if slug else ""
    yt_str = str(youtube_url).strip() if youtube_url else ""
    vid_path_in = Path(video_path) if video_path else None

    needs_ingest = (
        not clean_slug
        or not (runs_path / clean_slug / "session" / "session.json").is_file()
    )
    if needs_ingest:
        if yt_str or (vid_path_in is not None and vid_path_in.is_file()):
            _emit_progress(progress_cb, 3, "Ingesting video", "Running server-side ingest & ASR…")
            ingest_fn = _import_callable("studio.eval_runner", "ingest_video_server_side")

            def _ingest_cb(pct: int, stg: str, dtl: str = "") -> None:
                scaled = 3 + int(max(0, min(100, pct)) * 0.08)
                _emit_progress(progress_cb, scaled, f"Ingest: {stg}", dtl)

            ingest_res = _call_with_supported_kwargs(
                ingest_fn,
                runs_path,
                youtube_url=yt_str or None,
                local_video_path=vid_path_in if (vid_path_in and vid_path_in.is_file()) else None,
                progress_cb=_ingest_cb,
            )
            if isinstance(ingest_res, dict):
                clean_slug = _sanitize_slug(
                    ingest_res.get("slug")
                    or (ingest_res.get("video") or {}).get("slug")
                    or clean_slug
                )
                if vid_path_in is None:
                    cand_vid = ingest_res.get("video_path") or ingest_res.get("local_video_path")
                    if cand_vid and Path(cand_vid).is_file():
                        vid_path_in = Path(cand_vid)
        else:
            raise FileNotFoundError(
                f"Session not found for slug '{slug or '(empty)'}' and no youtube_url or readable video_path was supplied."
            )

    if not clean_slug:
        raise ValueError("Unable to resolve a valid run slug for podcast pipeline.")

    session_dir = runs_path / clean_slug / "session"
    if not (session_dir / "session.json").is_file():
        raise FileNotFoundError(f"Missing session.json at {session_dir / 'session.json'}")

    out_dir = runs_path / clean_slug / "podcast_v7"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Route Claude SDK LLM trace logs cleanly to podcast_v7/llm_trace.log if available
    trace_setter = None
    try:
        sdk_mod = importlib.import_module("studio.claude_sdk_engine")
        trace_setter = getattr(sdk_mod, "set_llm_trace_file", None)
        if callable(trace_setter):
            trace_setter(out_dir / "llm_trace.log")
    except Exception:
        trace_setter = None

    try:
        # Ensure approved_style_kit.json exists (fail-open)
        _ensure_approved_style_kit(session_dir, progress_cb=progress_cb)

        resolved_vid = _resolve_source_video(session_dir, vid_path_in)

        # Stage 1 (15%): 2-level bounded segmentation & adaptive 2-12 visual states
        _emit_progress(
            progress_cb,
            12,
            "Segmenting video",
            "Building 2-level semantic chapters, bounded leaves & 2×2 vision sheets…",
        )
        build_segments = _import_callable("studio.long_video_segmenter", "build_long_video_segments")
        segments_doc = _call_with_supported_kwargs(
            build_segments,
            session_dir,
            video_path=resolved_vid,
            force=force,
        )
        seg_count = len((segments_doc or {}).get("segments") or [])
        _emit_progress(
            progress_cb,
            15,
            "Segmentation complete",
            f"{seg_count} bounded segments ({(segments_doc or {}).get('chapter_source', 'auto')})",
        )

        # Stage 2 (35%): Parallel multimodal map workers
        _emit_progress(
            progress_cb,
            18,
            "Multimodal Map",
            f"Extracting grounded facts & visuals across {seg_count} segments (6 workers)…",
        )
        run_map = _import_callable("studio.podcast_architect", "run_multimodal_map_workers")

        def _map_cb(pct: int, stg: str = "", dtl: str = "") -> None:
            scaled = 18 + int(max(0, min(100, pct)) * 0.17)
            _emit_progress(progress_cb, scaled, stg or "Multimodal Map", dtl)

        understandings = _call_with_supported_kwargs(
            run_map,
            segments_doc,
            out_dir,
            force=force,
            max_workers=6,
            progress_cb=_map_cb,
        )
        _emit_progress(
            progress_cb,
            35,
            "Multimodal Map complete",
            f"Analyzed {len(understandings or [])} segments",
        )

        # Stage 3 (52%): Central Architect (3-7 pillars, verified callbacks, single-owner slides[])
        _emit_progress(
            progress_cb,
            38,
            "Central Architect",
            "Designing 3–7 thematic pillars, cross-pillar callbacks & unified 16:9 slides…",
        )
        build_blueprint = _import_callable("studio.podcast_architect", "build_podcast_blueprint")
        blueprint = _call_with_supported_kwargs(
            build_blueprint,
            session_dir,
            segments_doc,
            understandings,
            out_dir,
            force=force,
        )
        pillar_count = len((blueprint or {}).get("pillars") or [])
        cb_count = len((blueprint or {}).get("callbacks") or [])
        _emit_progress(
            progress_cb,
            52,
            "Blueprint ready",
            f"{pillar_count} pillars · {cb_count} verified callbacks",
        )

        # Stage 4 (65%): 2-Host Dialogue (Maya + Liam)
        _emit_progress(
            progress_cb,
            55,
            "Writing 2-host dialogue",
            "Scripting Maya (enthusiastic) & Liam (analytical) with rolling memory…",
        )
        gen_dialogue = _import_callable("studio.podcast_dialogue", "generate_podcast_dialogue")

        def _dlg_cb(pct: int, stg: str = "", dtl: str = "") -> None:
            scaled = 55 + int(max(0, min(100, pct)) * 0.10)
            _emit_progress(progress_cb, scaled, stg or "Writing 2-host dialogue", dtl)

        turns_doc = _call_with_supported_kwargs(
            gen_dialogue,
            blueprint,
            understandings,
            out_dir,
            force=force,
            progress_cb=_dlg_cb,
        )
        turn_count = len((turns_doc or {}).get("turns") or [])
        _emit_progress(
            progress_cb,
            65,
            "Dialogue scripted",
            f"{turn_count} conversational turns ready",
        )

        # Stage 5 (80%): Kokoro / macOS Say TTS + Sample-Exact NumPy Stitcher + Loudnorm MP3
        _emit_progress(
            progress_cb,
            68,
            "Synthesizing voices",
            f"Rendering Maya ({voice_a}) & Liam ({voice_b}) via {tts_provider}…",
        )
        synth_audio = _import_callable("studio.podcast_audio", "synthesize_podcast_audio")

        def _audio_cb(pct: int, stg: str = "", dtl: str = "") -> None:
            scaled = 68 + int(max(0, min(100, pct)) * 0.12)
            _emit_progress(progress_cb, scaled, stg or "Synthesizing voices", dtl)

        timings_doc = _call_with_supported_kwargs(
            synth_audio,
            turns_doc,
            out_dir,
            tts_provider=tts_provider,
            voice_a=voice_a,
            voice_b=voice_b,
            force=force,
            progress_cb=_audio_cb,
        )
        tot_s = round(float((timings_doc or {}).get("total_duration_ms") or 0) / 1000.0, 1)
        _emit_progress(
            progress_cb,
            80,
            "Audio mastered",
            f"{tot_s}s broadcast MP3 ({(timings_doc or {}).get('provider_used', tts_provider)})",
        )

        # Stage 6 (95%): Per-turn 1920x1080 PNG plates + FFmpeg concat final.mp4
        _emit_progress(
            progress_cb,
            83,
            "Rendering 1080p plates & MP4",
            "Baking per-turn 1920×1080 slides, speaker HUD, callback PiP & MP4…",
        )
        render_video = _import_callable("studio.podcast_video", "render_podcast_video")

        def _vid_cb(pct: int, stg: str = "", dtl: str = "") -> None:
            scaled = 83 + int(max(0, min(100, pct)) * 0.12)
            _emit_progress(progress_cb, scaled, stg or "Rendering 1080p video", dtl)

        video_res = _call_with_supported_kwargs(
            render_video,
            session_dir,
            blueprint,
            timings_doc,
            out_dir,
            video_path=resolved_vid,
            force=force,
            progress_cb=_vid_cb,
        )
        _emit_progress(progress_cb, 95, "Finalizing manifest", "Writing web manifest & URLs…")

        elapsed_s = time.monotonic() - t0
        manifest = _build_web_manifest(
            runs_dir=runs_path,
            slug=clean_slug,
            out_dir=out_dir,
            resolved_vid=resolved_vid,
            segments_doc=segments_doc if isinstance(segments_doc, dict) else {},
            blueprint=blueprint if isinstance(blueprint, dict) else {},
            timings_doc=timings_doc if isinstance(timings_doc, dict) else {},
            video_res=video_res if isinstance(video_res, dict) else {},
            elapsed_s=elapsed_s,
        )
        _atomic_write_json(out_dir / "podcast_manifest.json", manifest)
        _emit_progress(
            progress_cb,
            100,
            "Podcast Video ready",
            f"{manifest['pillar_count']} pillars · {manifest['turn_count']} turns · {tot_s}s ({elapsed_s:.1f}s)",
        )
        return manifest
    finally:
        if callable(trace_setter):
            try:
                trace_setter(None)
            except Exception:
                pass


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m studio.podcast_pipeline",
        description="Run the Master Plan v7.0 Podcast-Presentation Video pipeline.",
    )
    parser.add_argument("--slug", default=None, help="Existing run slug under runs/<slug>/")
    parser.add_argument(
        "--runs-dir",
        default=str(Path(__file__).resolve().parent.parent / "runs"),
        help="Root runs directory (default: <repo>/runs)",
    )
    parser.add_argument("--video-path", default=None, help="Optional local source video file path")
    parser.add_argument("--youtube-url", default=None, help="Optional YouTube URL to ingest first")
    parser.add_argument(
        "--tts-provider",
        default="auto",
        choices=("auto", "kokoro", "say"),
        help="TTS backend (default: auto)",
    )
    parser.add_argument("--voice-a", default="af_heart", help="Host A (Maya) voice (default: af_heart)")
    parser.add_argument("--voice-b", default="am_fenrir", help="Host B (Liam) voice (default: am_fenrir)")
    parser.add_argument("--force", action="store_true", help="Ignore caches and regenerate all stages")
    parser.add_argument("--eval", action="store_true", help="Run deterministic podcast_eval after generation")
    args = parser.parse_args(argv)

    def _print_cb(pct: int, stage: str, detail: str) -> None:
        print(f"[{pct:3d}%] {stage}" + (f" — {detail}" if detail else ""), flush=True)

    manifest = run_podcast_video_pipeline(
        args.runs_dir,
        slug=args.slug,
        video_path=args.video_path,
        youtube_url=args.youtube_url,
        tts_provider=args.tts_provider,
        voice_a=args.voice_a,
        voice_b=args.voice_b,
        force=args.force,
        progress_cb=_print_cb,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "slug": manifest.get("slug"),
                "mp4_url": manifest.get("mp4_url"),
                "mp3_url": manifest.get("mp3_url"),
                "turn_count": manifest.get("turn_count"),
                "pillar_count": manifest.get("pillar_count"),
                "total_duration_ms": manifest.get("total_duration_ms"),
                "elapsed_s": manifest.get("elapsed_s"),
            },
            indent=2,
        )
    )
    if args.eval:
        from studio.podcast_eval import evaluate_podcast_run

        out_dir = Path(args.runs_dir) / str(manifest["slug"]) / "podcast_v7"
        report = evaluate_podcast_run(out_dir, run_faithfulness_judge=False)
        print("\n=== Deterministic Podcast Eval ===")
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())
