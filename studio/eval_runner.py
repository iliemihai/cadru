"""Eval Runner & Server-Side Ingest Orchestrator (Eval Lab v1 — WP3).

Bridges:
  - Server-side video ingest (YouTube via `yt-dlp` <=720p MP4 OR local video file)
  - Keyframe extraction (`<= 42` scene-change + uniform frames via `ffmpeg`)
  - Local speech transcription (reusing `cadru_server` MLX / Apple Neural Engine helpers with graceful fallback)
  - Local Apple Vision OCR (`bin/cadru_ocr` / `cadru_ocr.swift` with graceful fallback)
  - SessionV2 persistence, LedgerV2 (`studio.ledger`), Frame Roles (`studio.frame_roles`), Style Router (`studio.router`)
  - Evaluation of existing runs (`evaluate_existing_session`)
  - Full E2E generation + evaluation (`run_full_e2e_benchmark`) across `infographic`, `deck`, and `charts`
  - Blind pairwise Arena matches (`run_arena_match`)
  - Thread-safe background job execution (`EvalJobManager`)
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

# Optional defensive top-level imports so monkeypatching `eval_runner.EvalStore` also works
try:
    from studio.eval_store import EvalStore as _EvalStoreCls
except ImportError:  # pragma: no cover - WP2 may load concurrently
    _EvalStoreCls = None  # type: ignore[assignment]

EvalStore = _EvalStoreCls

try:
    from studio import eval_judges as _eval_judges_mod
except ImportError:  # pragma: no cover - WP1 may load concurrently
    _eval_judges_mod = None  # type: ignore[assignment]

eval_judges = _eval_judges_mod

SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
VALID_VERTICALS = ("deck", "infographic", "charts")
MAX_KEYFRAMES = 42


def compute_adaptive_frame_budget(duration_s: float) -> int:
    """Compute adaptive keyframe budget from video duration (Pilonul 1)."""
    try:
        dur = float(duration_s or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    if dur != dur or dur < 600.0:
        return 32
    if dur < 1800.0:
        return 54
    if dur < 3600.0:
        return 80
    return min(140, max(90, int(round(dur / 55.0))))

_AD_CHAPTER_RE = re.compile(
    r"\b(?:sponsor(?:ed)?|advertisement|ad\s+break|paid\s+promo(?:tion)?|brilliant|nordvpn|squarespace|audible)\b",
    re.IGNORECASE,
)
_PROG_RE = re.compile(r"^PROG\s+([\d.]+)%?\s*(.*)$")
_PTS_TIME_RE = re.compile(r"pts_time:([\d.]+)")


# ==============================================================================
# Internal Helpers (safe I/O, slugging, defensive imports, progress emission)
# ==============================================================================


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _sanitize_slug(raw: str | None) -> str:
    if not raw:
        return ""
    # Preserve trailing underscores from legacy cadru_server `[:26]` slugs (e.g. `2c037db8_f1_classics_1995_european_`)
    # while blocking path traversal (`.`, `..`, `/`, `\`).
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(raw).strip()).lstrip("._-").rstrip(".")
    return s[:80]


def _make_video_slug(title: str, source_ref: str) -> str:
    digest = hashlib.sha1(f"{source_ref}|{title}".encode("utf-8")).hexdigest()[:8]
    clean = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:28].rstrip("_") or "video"
    return f"{digest}_{clean}"


def _format_mmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _emit_progress(
    progress_cb: Callable[[int, str, str], None] | None,
    pct: int | float,
    stage: str,
    detail: str = "",
) -> None:
    if progress_cb is None:
        return
    try:
        clamped = max(0, min(100, int(round(float(pct)))))
        progress_cb(clamped, str(stage), str(detail))
    except Exception:  # noqa: BLE001
        pass


def _call_with_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(**accepted)


def _get_eval_judges():
    global eval_judges
    if eval_judges is not None:
        return eval_judges
    try:
        eval_judges = importlib.import_module("studio.eval_judges")
    except ImportError:
        eval_judges = importlib.import_module("eval_judges")
    return eval_judges


def _get_eval_store(runs_dir: Path) -> Any:
    global EvalStore
    cls = EvalStore
    if cls is None:
        try:
            mod = importlib.import_module("studio.eval_store")
        except ImportError:
            mod = importlib.import_module("eval_store")
        cls = mod.EvalStore
        EvalStore = cls
    return cls(runs_dir)


def _normalize_verticals(verticals: list[str] | None) -> list[str]:
    if not verticals:
        return list(VALID_VERTICALS)
    out: list[str] = []
    for raw in verticals:
        v = str(raw or "").strip().lower()
        if v in VALID_VERTICALS and v not in out:
            out.append(v)
    return out or list(VALID_VERTICALS)


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


# ==============================================================================
# Media Acquisition, Probing & Keyframe Extraction
# ==============================================================================


def _ytdlp_cmd() -> list[str] | None:
    try:
        if importlib.util.find_spec("yt_dlp") is not None:
            return [sys.executable, "-m", "yt_dlp"]
    except (ImportError, ValueError):
        pass
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    return None


def _download_youtube_video(
    url: str,
    downloads_dir: Path,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    clean_url = url.strip()
    if not re.match(r"^https?://", clean_url, re.IGNORECASE):
        raise ValueError(f"Invalid video URL: {clean_url!r}")

    downloads_dir.mkdir(parents=True, exist_ok=True)
    url_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:12]

    existing_mp4s = sorted(
        [
            p
            for p in downloads_dir.glob(f"{url_hash}_*.mp4")
            if not p.name.endswith(".part") and p.stat().st_size > 50_000
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if existing_mp4s:
        mp4 = existing_mp4s[0]
        info = _load_json_dict(mp4.with_suffix(".info.json"))
        if not info:
            yt = _ytdlp_cmd()
            if yt:
                try:
                    r = subprocess.run(
                        [*yt, "--dump-single-json", "--no-playlist", "--no-warnings", "--", clean_url],
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    if r.returncode == 0 and r.stdout.strip():
                        parsed = json.loads(r.stdout)
                        if isinstance(parsed, dict):
                            info = parsed
                            _atomic_write_json(mp4.with_suffix(".info.json"), info)
                except Exception:  # noqa: BLE001
                    pass
        _emit_progress(progress_cb, 22, "download", f"Using cached MP4: {mp4.name}")
        return mp4, info

    yt = _ytdlp_cmd()
    if not yt:
        raise RuntimeError("yt-dlp is not installed; cannot download YouTube URL")

    for stale in downloads_dir.glob(f"{url_hash}_*"):
        if stale.is_file():
            stale.unlink(missing_ok=True)

    fmt = (
        "bv*[vcodec^=avc1][height<=720]+ba[ext=m4a]/"
        "bv*[height<=720]+ba/"
        "b[ext=mp4][height<=720]/"
        "b[ext=mp4]/b"
    )
    out_tmpl = str(downloads_dir / f"{url_hash}_%(title).80s.%(ext)s")
    cmd = [
        *yt,
        "--no-playlist",
        "--newline",
        "--no-warnings",
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "--write-info-json",
        "--progress-template",
        "download:PROG %(progress._percent_str)s %(progress._speed_str)s",
        "-o",
        out_tmpl,
        "--",
        clean_url,
    ]
    _emit_progress(progress_cb, 4, "download", "Downloading video via yt-dlp (<=720p MP4)...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            m = _PROG_RE.match(line)
            if m:
                try:
                    dl_pct = float(m.group(1))
                except ValueError:
                    dl_pct = 0.0
                spd = m.group(2).strip()
                scaled = 4 + (dl_pct * 0.20)
                _emit_progress(progress_cb, scaled, "download", f"Downloading: {dl_pct:.0f}% {spd}".strip())
            else:
                tail = (tail + [line])[-8:]
        proc.wait(timeout=1800)
    except Exception:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        raise

    mp4s = sorted(
        [
            p
            for p in downloads_dir.glob(f"{url_hash}_*.mp4")
            if not p.name.endswith(".part") and p.stat().st_size > 50_000
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if proc.returncode != 0 or not mp4s:
        err_tail = " | ".join(tail[-3:]) or f"yt-dlp exited with code {proc.returncode}"
        raise RuntimeError(f"YouTube download failed: {err_tail}")

    mp4 = mp4s[0]
    info = _load_json_dict(mp4.with_suffix(".info.json"))
    _emit_progress(progress_cb, 25, "download", f"Downloaded {mp4.name}")
    return mp4, info


def _probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Probe duration, width, height, and audio stream presence via ffprobe."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe is missing from PATH")

    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,width,height",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path.name}: {r.stderr.strip()[:300]}")

    try:
        data = json.loads(r.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc

    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    streams = data.get("streams") if isinstance(data.get("streams"), list) else []

    duration_s = 0.0
    try:
        duration_s = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration_s = 0.0

    width, height = 1280, 720
    has_audio = False
    has_video = False
    for st in streams:
        if not isinstance(st, dict):
            continue
        ctype = str(st.get("codec_type") or "").lower()
        if ctype == "video" and not has_video:
            has_video = True
            try:
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                if w > 0 and h > 0:
                    width, height = w, h
            except (TypeError, ValueError):
                pass
        elif ctype == "audio":
            has_audio = True

    if not has_video:
        raise RuntimeError(f"No video stream found in {video_path.name}")

    return {
        "duration_s": max(0.0, duration_s),
        "width": width,
        "height": height,
        "has_audio": has_audio,
    }


def _detect_scene_change_timestamps(video_path: Path, duration_s: float) -> list[float]:
    """Fast ffmpeg scene-change detection returning candidate timestamps in seconds."""
    if not shutil.which("ffmpeg") or duration_s <= 0.4:
        return []
    vf = "fps=1,select='gt(scene,0.28)',showinfo" if duration_s > 15.0 else "select='gt(scene,0.28)',showinfo"
    try:
        r = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "info", "-i", str(video_path), "-vf", vf, "-an", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []

    max_ts = max(0.0, duration_s - 0.1)
    times: list[float] = []
    for m in _PTS_TIME_RE.finditer(r.stderr or ""):
        try:
            t = float(m.group(1))
        except ValueError:
            continue
        if 0.0 <= t <= max_ts:
            times.append(round(t, 2))
    return sorted(set(times))


def _select_keyframe_timestamps_with_scenes(
    video_path: Path,
    duration_s: float,
    max_frames: int = MAX_KEYFRAMES,
) -> tuple[list[float], set[float]]:
    """Combine scene-change detection with uniform coverage from 00:00 to dur - 1s."""
    if duration_s <= 0.15:
        return [0.0], set()

    budget = max(1, int(max_frames))
    end_t = max(0.0, duration_s - 1.0) if duration_s > 2.5 else max(0.0, duration_s - 0.15)
    if duration_s <= 4.0:
        n_uni = max(3, min(8, int(round(duration_s * 2.5))))
    else:
        n_uni = min(budget, max(8, int(round(duration_s / 15.0)) + 8))

    if n_uni <= 1 or end_t <= 0.0:
        uniform = [0.0]
    else:
        uniform = [round(end_t * i / (n_uni - 1), 2) for i in range(n_uni)]

    scene_ts = _detect_scene_change_timestamps(video_path, duration_s)
    scene_ts_set = {round(t, 2) for t in scene_ts}
    min_gap = max(0.22, duration_s / max(70.0, budget * 1.8))

    selected: list[float] = []

    def _can_add(ts: float) -> bool:
        return all(abs(ts - existing) >= min_gap for existing in selected)

    # Guarantee opening and closing coverage first
    if uniform:
        selected.append(uniform[0])
        if len(uniform) > 1 and abs(uniform[-1] - uniform[0]) >= 0.1:
            selected.append(uniform[-1])

    # Reserve half of budget (or up to n_uni) for uniform coverage, remainder for scene cuts
    uni_reserved = min(len(uniform), max(8, budget // 2))
    scene_budget = max(0, budget - uni_reserved)
    if scene_ts and scene_budget > 0:
        if len(scene_ts) > scene_budget:
            step = len(scene_ts) / scene_budget
            scene_candidates = [scene_ts[int(i * step)] for i in range(scene_budget)]
        else:
            scene_candidates = scene_ts
        for ts in scene_candidates:
            if len(selected) >= budget:
                break
            if _can_add(ts):
                selected.append(ts)

    # Fill remaining capacity with uniform grid timestamps
    for ts in uniform:
        if len(selected) >= budget:
            break
        if _can_add(ts):
            selected.append(ts)

    selected = sorted(set(round(t, 2) for t in selected))[:budget]
    return selected, scene_ts_set


def _select_keyframe_timestamps(
    video_path: Path,
    duration_s: float,
    max_frames: int = MAX_KEYFRAMES,
) -> list[float]:
    """Combine scene-change detection with uniform coverage from 00:00 to dur - 1s."""
    timestamps, _ = _select_keyframe_timestamps_with_scenes(video_path, duration_s, max_frames=max_frames)
    return timestamps


def _frame_gray_32x18(frame_path: Path) -> bytes | None:
    try:
        from PIL import Image

        with Image.open(frame_path) as im:
            return im.convert("L").resize((32, 18), Image.Resampling.BILINEAR).tobytes()
    except Exception:  # noqa: BLE001
        return None


def _prune_near_duplicate_frames(
    frame_records: list[dict[str, Any]],
    *,
    scene_timestamps: set[float] | None = None,
    duration_s: float = 0.0,
    diff_threshold: float = 2.2,
) -> list[dict[str, Any]]:
    """Drop consecutive near-identical talking-head frames while keeping scene cuts and first/last."""
    if len(frame_records) <= 2:
        return frame_records

    scenes = scene_timestamps or set()
    max_silence_gap = max(45.0, float(duration_s or 0.0) / 20.0)

    def _is_scene(t_s: float) -> bool:
        return any(abs(t_s - st) <= 0.12 for st in scenes)

    kept: list[dict[str, Any]] = []
    last_vec: bytes | None = None
    last_kept_t: float = -1e9
    total = len(frame_records)

    for idx, rec in enumerate(frame_records):
        fpath = Path(rec["frame_path"])
        t_s = float(rec.get("t_s", 0.0) or 0.0)
        vec = _frame_gray_32x18(fpath)
        must_keep = (
            idx == 0
            or idx == total - 1
            or _is_scene(t_s)
            or (t_s - last_kept_t) >= max_silence_gap
            or last_vec is None
            or vec is None
        )
        if not must_keep and vec is not None and last_vec is not None:
            mean_l1 = sum(abs(a - b) for a, b in zip(last_vec, vec)) / float(len(vec) or 1)
            if mean_l1 < diff_threshold:
                for p_key in ("frame_path", "thumb_path"):
                    p_val = rec.get(p_key)
                    if p_val:
                        try:
                            Path(p_val).unlink(missing_ok=True)
                        except OSError:
                            pass
                continue
        kept.append(rec)
        if vec is not None:
            last_vec = vec
        last_kept_t = t_s

    return kept


def _make_thumb_bytes(frame_path: Path, max_w: int = 320) -> bytes:
    try:
        from PIL import Image

        with Image.open(frame_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w > max_w:
                new_h = max(1, int(round(h * (max_w / w))))
                rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
            import io

            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80, optimize=True)
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return frame_path.read_bytes()


def _extract_keyframes(
    video_path: Path,
    frames_dir: Path,
    thumbs_dir: Path,
    timestamps: list[float],
    duration_s: float,
) -> list[dict[str, Any]]:
    """Extract keyframes via ffmpeg into frames/f_XXXX.jpg and thumbs/f_XXXX.jpg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is missing from PATH")

    frames_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    def _grab_one(item: tuple[int, float]) -> dict[str, Any] | None:
        idx, ts = item
        fname = f"f_{idx:04d}.jpg"
        fpath = frames_dir / fname
        tpath = thumbs_dir / fname
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale='min(1280,iw)':-2",
            "-q:v",
            "3",
            str(fpath),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if r.returncode != 0 or not fpath.is_file() or fpath.stat().st_size == 0:
            # Retry once with slow accurate seek after -i in case keyframe seek overshot EOF
            fallback_ts = max(0.0, min(ts, max(0.0, duration_s - 0.1)))
            cmd_fb = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-ss",
                f"{fallback_ts:.3f}",
                "-frames:v",
                "1",
                "-vf",
                "scale='min(1280,iw)':-2",
                "-q:v",
                "3",
                str(fpath),
            ]
            r2 = subprocess.run(cmd_fb, capture_output=True, text=True, timeout=45)
            if r2.returncode != 0 or not fpath.is_file() or fpath.stat().st_size == 0:
                return None

        _atomic_write_bytes(tpath, _make_thumb_bytes(fpath, max_w=320))
        return {
            "idx": idx,
            "shot_id": f"F{idx:04d}",
            "t_s": round(ts, 2),
            "fname": fname,
            "frame_rel": f"frames/{fname}",
            "thumb_rel": f"thumbs/{fname}",
            "frame_path": fpath,
            "thumb_path": tpath,
        }

    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_grab_one, enumerate(timestamps, start=1)))
    for rec in results:
        if rec is not None:
            records.append(rec)
    records.sort(key=lambda r: r["idx"])
    return records


# ==============================================================================
# Local OCR & Transcription (reusing cadru_server helpers with safe fallbacks)
# ==============================================================================


def _run_local_vision_ocr(frame_records: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Run macOS Apple Vision OCR via cadru_server / bin/cadru_ocr with graceful fallback."""
    if not frame_records:
        return {}, None

    # 1. Try ingest.cadru_server.run_ocr_full
    try:
        cs = importlib.import_module("ingest.cadru_server")
        if getattr(cs, "tool_possible", lambda *_: False)(cs.OCR_SRC):
            blobs = [rec["frame_path"].read_bytes() for rec in frame_records]
            lines_list, faces_list = cs.run_ocr_full(blobs, level="fast")
            out: dict[str, dict[str, Any]] = {}
            for rec, lines, faces in zip(frame_records, lines_list, faces_list):
                out[rec["fname"]] = {"lines": lines or [], "faces": faces or []}
            return out, None
    except Exception as exc:  # noqa: BLE001
        cadru_err = str(exc)
    else:
        cadru_err = None

    # 2. Direct fallback to prebuilt bin/cadru_ocr on frames_dir
    ocr_bin = WORKSPACE_ROOT / "bin" / "cadru_ocr"
    if ocr_bin.is_file() and os.access(ocr_bin, os.X_OK):
        try:
            frames_dir = frame_records[0]["frame_path"].parent
            r = subprocess.run([str(ocr_bin), str(frames_dir), "fast"], capture_output=True, text=True, timeout=180)
            if r.returncode == 0 and r.stdout.strip():
                raw = json.loads(r.stdout)
                if isinstance(raw, dict):
                    out = {}
                    for rec in frame_records:
                        entry = raw.get(rec["fname"])
                        if isinstance(entry, dict):
                            out[rec["fname"]] = {
                                "lines": entry.get("lines") or [],
                                "faces": entry.get("faces") or [],
                            }
                        elif isinstance(entry, list):
                            out[rec["fname"]] = {"lines": entry, "faces": []}
                        else:
                            out[rec["fname"]] = {"lines": [], "faces": []}
                    return out, None
        except Exception as exc:  # noqa: BLE001
            return {}, f"Apple Vision OCR unavailable ({exc})"

    warn = f"Apple Vision OCR unavailable ({cadru_err})" if cadru_err else "Apple Vision OCR binary not found"
    return {}, warn


def _normalize_transcript_segments(raw_segs: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in raw_segs:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        try:
            t0 = round(float(seg.get("t_s", seg.get("t", seg.get("start", 0.0)))), 2)
        except (TypeError, ValueError):
            t0 = 0.0
        try:
            t1 = round(float(seg.get("end_s", seg.get("end", t0))), 2)
        except (TypeError, ValueError):
            t1 = t0
        out.append({
            "t_s": max(0.0, t0),
            "end_s": max(t0, t1),
            "text": txt,
            "speaker": seg.get("speaker"),
        })
    out.sort(key=lambda s: (s["t_s"], s["end_s"]))
    return out


_MLX_PROBE_CACHE: bool | None = None
_MLX_PROBE_LOCK = threading.Lock()


def _mlx_available_safe() -> bool:
    """Probe MLX Metal availability in a subprocess so failed GPU init never poisons nanobind in-process."""
    global _MLX_PROBE_CACHE
    with _MLX_PROBE_LOCK:
        if _MLX_PROBE_CACHE is not None:
            return _MLX_PROBE_CACHE
        try:
            r = subprocess.run(
                [sys.executable, "-c", "import mlx.core as mx; mx.default_device()"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            _MLX_PROBE_CACHE = r.returncode == 0
        except Exception:  # noqa: BLE001
            _MLX_PROBE_CACHE = False
        return _MLX_PROBE_CACHE


def _run_local_transcription(
    video_path: Path,
    duration_s: float,
    has_audio: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Run local ASR via cadru_server MLX/Apple NE helpers or 16kHz wav fallback. Never raises."""
    if not has_audio:
        return [], [], "Video has no audio stream; transcript is empty."

    audio_peaks: list[dict[str, Any]] = []
    warnings_parts: list[str] = []
    mlx_ok = _mlx_available_safe()

    # 1. Check cadru_server reusable ASR helpers (cache -> MLX Parakeet/Whisper -> Apple Neural Engine)
    try:
        cs = importlib.import_module("ingest.cadru_server")
        if not mlx_ok and isinstance(getattr(cs, "MLX", None), dict):
            cs.MLX["metal_ok"] = False
        cached = cs.load_asr_cache(video_path, "auto") or cs.load_asr_cache(video_path, "en")
        if isinstance(cached, dict) and isinstance(cached.get("segments"), list):
            segs = _normalize_transcript_segments(cached["segments"])
            peaks = list(cached.get("audio_peaks") or [])
            return segs, peaks, None

        job: dict[str, Any] = {
            "state": "running",
            "dur": duration_s,
            "engine": "",
            "status": "",
            "segments": [],
            "audio_peaks": [],
            "error": None,
        }
        handled = False
        if mlx_ok and cs.mlx_metal_available() and (cs.has_mod("parakeet_mlx") or cs.has_mod("mlx_whisper")):
            try:
                handled = bool(cs.run_mlx(job, video_path, "auto"))
            except Exception as exc:  # noqa: BLE001
                warnings_parts.append(f"MLX ASR failed ({exc})")
                handled = False

        if not handled and cs.tool_possible(cs.ASR_SRC):
            try:
                cs.run_apple(job, video_path, "en-US", orig_lang="en")
                if job.get("state") == "done" and job.get("segments"):
                    handled = True
                elif job.get("error"):
                    warnings_parts.append(f"Apple Speech ASR unavailable ({job['error']})")
            except Exception as exc:  # noqa: BLE001
                warnings_parts.append(f"Apple Speech ASR failed ({exc})")

        audio_peaks = list(job.get("audio_peaks") or [])
        if handled and job.get("segments"):
            segs = _normalize_transcript_segments(job["segments"])
            try:
                cs.save_asr_cache(video_path, "auto", float(job.get("dur") or duration_s), str(job.get("engine") or "ASR"), segs, audio_peaks)
            except Exception:  # noqa: BLE001
                pass
            return segs, audio_peaks, None
    except Exception as exc:  # noqa: BLE001
        warnings_parts.append(f"cadru_server ASR helper error ({exc})")

    # 2. Fallback: ffmpeg -> 16kHz mono WAV -> fast_transcribe (if MLX safe) or cadru_asr binary
    with tempfile.TemporaryDirectory(prefix="eval_asr_") as td:
        wav_path = Path(td) / "audio_16k.wav"
        try:
            r = subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(wav_path),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if r.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1024:
                warnings_parts.append("Could not extract 16kHz WAV audio for local ASR")
                return [], audio_peaks, "; ".join(warnings_parts) or "Local ASR unavailable"
        except Exception as exc:  # noqa: BLE001
            warnings_parts.append(f"Audio extraction failed ({exc})")
            return [], audio_peaks, "; ".join(warnings_parts)

        # Try studio.fast_transcribe only when MLX Metal is confirmed safe (avoid nanobind crash)
        if mlx_ok:
            try:
                ft = importlib.import_module("studio.fast_transcribe")
                res = ft.transcribe_fast(wav_path, lang="en", use_cache=False)
                segs = _normalize_transcript_segments(res.get("segments") or [])
                if segs:
                    return segs, audio_peaks, None
            except Exception as exc:  # noqa: BLE001
                warnings_parts.append(f"fast_transcribe unavailable ({exc})")

        # Try bin/cadru_asr directly on 16kHz wav
        asr_bin = WORKSPACE_ROOT / "bin" / "cadru_asr"
        if asr_bin.is_file() and os.access(asr_bin, os.X_OK):
            try:
                r = subprocess.run([str(asr_bin), str(wav_path), "en-US"], capture_output=True, text=True, timeout=300)
                if r.returncode == 0 and r.stdout.strip():
                    raw_segs = []
                    for line in r.stdout.splitlines():
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(obj, dict) and obj.get("text"):
                            raw_segs.append(obj)
                    segs = _normalize_transcript_segments(raw_segs)
                    if segs:
                        return segs, audio_peaks, None
            except Exception as exc:  # noqa: BLE001
                warnings_parts.append(f"cadru_asr binary failed ({exc})")

    return [], audio_peaks, "; ".join(warnings_parts) or "Local ASR unavailable; proceeding with empty transcript"


# ==============================================================================
# Frame Metrics, Redaction, Chapters & Fallback Style Sheet
# ==============================================================================


def _compute_frame_metrics(frame_path: Path) -> tuple[float, float, float]:
    """Compute (graphic_score g, flat_frac, sharpness) cleanly."""
    g_val, flat_val, sharp_val = 0.0, 0.0, 0.0
    try:
        from PIL import Image

        with Image.open(frame_path) as im:
            try:
                from studio.style_engine import frame_visual_metrics

                vm = frame_visual_metrics(im)
                g_val = float(vm.get("graphic_score", 0.0) or 0.0)
                flat_val = float(vm.get("chromatic_flat_ratio", vm.get("flat_frac", 0.0)) or 0.0)
            except Exception:  # noqa: BLE001
                pass
            try:
                from studio.ingest_pipeline import laplacian_sharpness

                sharp_val = float(laplacian_sharpness(im))
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return round(g_val, 4), round(flat_val, 4), round(sharp_val, 2)


def _infer_media_class(g_val: float, flat_val: float, ocr_lines: list[dict[str, Any]], faces: list[dict[str, Any]]) -> str:
    if faces:
        return "CAMERA"
    if len(ocr_lines) >= 4 and flat_val >= 0.42:
        return "SLIDES"
    if g_val >= 0.025 and flat_val >= 0.45:
        return "DESIGNED"
    return "CAMERA"


def _build_chapters(duration_s: float, yt_chapters: list[Any] | None = None) -> list[dict[str, Any]]:
    chapters: list[dict[str, Any]] = []
    if isinstance(yt_chapters, list) and len(yt_chapters) >= 1:
        for idx, ch in enumerate(yt_chapters, start=1):
            if not isinstance(ch, dict):
                continue
            title = str(ch.get("title") or f"Section {idx}").strip()
            try:
                start_s = round(float(ch.get("start_time", ch.get("start_s", 0.0)) or 0.0), 2)
                end_s = round(float(ch.get("end_time", ch.get("end_s", duration_s)) or duration_s), 2)
            except (TypeError, ValueError):
                continue
            is_ad = bool(_AD_CHAPTER_RE.search(title))
            chapters.append({
                "nr": idx,
                "title": title,
                "start_s": max(0.0, start_s),
                "end_s": max(start_s, min(duration_s, end_s) if duration_s > 0 else end_s),
                "selected": not is_ad,
                "is_ad": is_ad,
            })
        if chapters:
            return chapters

    # Balanced 3-5 min windows (target ~4 min = 240s per chapter)
    if duration_s <= 180.0:
        return [{
            "nr": 1,
            "title": "Full Video",
            "start_s": 0.0,
            "end_s": round(max(0.1, duration_s), 2),
            "selected": True,
            "is_ad": False,
        }]

    n_chapters = max(2, min(14, int(round(duration_s / 240.0))))
    win = duration_s / n_chapters
    for idx in range(1, n_chapters + 1):
        s0 = round((idx - 1) * win, 2)
        s1 = round(duration_s if idx == n_chapters else idx * win, 2)
        chapters.append({
            "nr": idx,
            "title": f"Section {idx} ({_format_mmss(s0)}–{_format_mmss(s1)})",
            "start_s": s0,
            "end_s": s1,
            "selected": True,
            "is_ad": False,
        })
    return chapters


def _ensure_style_ref_sheet(session_dir: Path, frame_records: list[dict[str, Any]]) -> None:
    """Guarantee session/style_ref_sheet.jpg exists even for T0/synthetic videos with 0 Bucket-A shots."""
    sheet_path = session_dir / "style_ref_sheet.jpg"
    if sheet_path.is_file() and sheet_path.stat().st_size > 0:
        return

    valid_paths = [rec["frame_path"] for rec in frame_records if rec.get("frame_path") and rec["frame_path"].is_file()]
    if not valid_paths:
        return

    # Pick up to 4 evenly spaced frames
    if len(valid_paths) <= 4:
        picked = valid_paths
    else:
        step = (len(valid_paths) - 1) / 3.0
        picked = [valid_paths[int(round(i * step))] for i in range(4)]

    try:
        from PIL import Image, ImageDraw

        tile_w, tile_h = 640, 360
        cols, rows = 2, 2
        canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (14, 16, 22))
        draw = ImageDraw.Draw(canvas)
        for idx, p in enumerate(picked[:4]):
            r_idx, c_idx = divmod(idx, cols)
            x0, y0 = c_idx * tile_w, r_idx * tile_h
            with Image.open(p) as im:
                rgb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                canvas.paste(rgb, (x0, y0))
            draw.rectangle([x0 + 8, y0 + 8, x0 + 118, y0 + 30], fill=(12, 14, 20))
            draw.text((x0 + 14, y0 + 12), f"FRAME {idx + 1}", fill=(240, 244, 250))

        import io

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=82, optimize=True)
        _atomic_write_bytes(sheet_path, buf.getvalue())
    except Exception:  # noqa: BLE001
        # Minimal fallback: copy first frame
        _atomic_write_bytes(sheet_path, picked[0].read_bytes())


# ==============================================================================
# 1. Self-Contained Server-Side Ingest
# ==============================================================================


def ingest_video_server_side(
    runs_dir: Path | str,
    *,
    youtube_url: str | None = None,
    local_video_path: Path | str | None = None,
    title: str | None = None,
    genre: str = "General",
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Ingest a YouTube URL or local video file end-to-end into `runs/<slug>/session/`."""
    runs_root = Path(runs_dir).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    if not youtube_url and not local_video_path:
        raise ValueError("Either youtube_url or local_video_path must be provided")

    yt_chapters: list[Any] = []
    if youtube_url:
        _emit_progress(progress_cb, 2, "download", "Preparing YouTube download...")
        dl_dir = runs_root / "_eval" / "downloads"
        video_path, yt_info = _download_youtube_video(youtube_url, dl_dir, progress_cb=progress_cb)
        clean_stem = re.sub(r"^[0-9a-f]{12}_", "", video_path.stem)
        video_title = str(title or yt_info.get("title") or yt_info.get("fulltitle") or clean_stem or "YouTube Video").strip()
        yt_chapters = yt_info.get("chapters") if isinstance(yt_info.get("chapters"), list) else []
        source_type = "youtube"
        source_ref = youtube_url.strip()
    else:
        video_path = Path(local_video_path).expanduser().resolve()  # type: ignore[arg-type]
        if not video_path.is_file():
            raise FileNotFoundError(f"Local video file not found: {video_path}")
        if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video format '{video_path.suffix}'. Supported: {sorted(SUPPORTED_VIDEO_EXTS)}")
        clean_stem = re.sub(r"^\d{8}_\d{6}_[0-9a-f]{4,16}_", "", video_path.stem)
        clean_stem = re.sub(r"^[0-9a-f]{8,16}_", "", clean_stem)
        video_title = str(title or clean_stem or video_path.stem or "Uploaded Video").strip()
        source_type = "local_file"
        source_ref = str(video_path)
        _emit_progress(progress_cb, 15, "probe", f"Reading local video: {video_path.name}")

    # Probe video metadata
    _emit_progress(progress_cb, 28, "probe", "Probing video duration and resolution...")
    meta = _probe_video_metadata(video_path)
    duration_s = float(meta["duration_s"])
    width = int(meta["width"])
    height = int(meta["height"])
    has_audio = bool(meta["has_audio"])

    # Reuse existing slug if this video (same YouTube URL or normalized title) is already in the benchmark suite!
    existing_slug: str | None = None
    norm_new_title = re.sub(r"[^a-z0-9]+", "", video_title.lower())
    try:
        store_cls = _load_eval_store_cls()
        if store_cls is not None:
            for existing_v in (store_cls(runs_root).list_benchmark().get("videos") or []):
                if not isinstance(existing_v, dict):
                    continue
                ex_slug = str(existing_v.get("slug") or "")
                ex_ref = str(existing_v.get("source_ref") or "").strip()
                ex_norm_title = re.sub(r"[^a-z0-9]+", "", str(existing_v.get("title") or "").lower())
                if youtube_url and ex_ref and ex_ref == youtube_url.strip():
                    existing_slug = ex_slug
                    break
                if norm_new_title and ex_norm_title and (
                    ex_norm_title == norm_new_title
                    or (len(norm_new_title) >= 16 and (norm_new_title in ex_norm_title or ex_norm_title in norm_new_title))
                ):
                    existing_slug = ex_slug
                    break
    except Exception:
        existing_slug = None

    slug_seed = youtube_url.strip() if youtube_url else (norm_new_title or video_title)
    slug = existing_slug or _make_video_slug(video_title, slug_seed)
    run_dir = runs_root / slug
    session_dir = run_dir / "session"
    frames_dir = session_dir / "frames"
    thumbs_dir = session_dir / "thumbs"
    frames_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Extract adaptive keyframe budget + run local ASR concurrently
    frame_budget = compute_adaptive_frame_budget(duration_s)
    _emit_progress(progress_cb, 35, "frames", f"Detecting scene changes and extracting <={frame_budget} keyframes...")
    timestamps, scene_ts_set = _select_keyframe_timestamps_with_scenes(video_path, duration_s, max_frames=frame_budget)

    def _do_frames() -> list[dict[str, Any]]:
        raw_recs = _extract_keyframes(video_path, frames_dir, thumbs_dir, timestamps, duration_s)
        return _prune_near_duplicate_frames(raw_recs, scene_timestamps=scene_ts_set, duration_s=duration_s)

    def _do_asr() -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
        return _run_local_transcription(video_path, duration_s, has_audio)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_frames = ex.submit(_do_frames)
        fut_asr = ex.submit(_do_asr)
        frame_records = fut_frames.result()
        transcript_out, audio_peaks_out, asr_warn = fut_asr.result()

    if asr_warn:
        warnings.append(asr_warn)
    if not frame_records:
        raise RuntimeError(f"Failed to extract any keyframes from {video_path.name}")

    _emit_progress(progress_cb, 65, "ocr", f"Running macOS Vision OCR on {len(frame_records)} frames...")
    ocr_map, ocr_warn = _run_local_vision_ocr(frame_records)
    if ocr_warn:
        warnings.append(ocr_warn)

    # Try secret redaction helper from cadru_server if present
    redact_txt_fn = None
    redact_img_fn = None
    try:
        cs = importlib.import_module("ingest.cadru_server")
        redact_txt_fn = getattr(cs, "redact_secrets_in_text", None)
        redact_img_fn = getattr(cs, "redact_image_regions", None)
    except Exception:  # noqa: BLE001
        pass

    shots_out: list[dict[str, Any]] = []
    for idx, rec in enumerate(frame_records):
        ocr_entry = ocr_map.get(rec["fname"], {})
        raw_lines = ocr_entry.get("lines") or []
        faces = ocr_entry.get("faces") or []

        ocr_lines: list[dict[str, Any]] = []
        secret_bboxes: list[tuple[float, float, float, float]] = []
        shot_redacted = 0
        for ln in raw_lines:
            if not isinstance(ln, dict):
                continue
            txt = str(ln.get("t") or "").strip()
            if not txt:
                continue
            norm_ln = {
                "t": txt,
                "x": round(float(ln.get("x", 0.0) or 0.0), 4),
                "y": round(float(ln.get("y", 0.0) or 0.0), 4),
                "w": round(float(ln.get("w", 1.0) or 1.0), 4),
                "h": round(float(ln.get("h", 0.04) or 0.04), 4),
                "conf": round(float(ln.get("conf", 0.8) or 0.8), 4),
            }
            if redact_txt_fn is not None:
                cleaned_t, hits = redact_txt_fn(norm_ln["t"])
                if hits > 0:
                    norm_ln["t"] = cleaned_t
                    shot_redacted += hits
                    secret_bboxes.append((norm_ln["x"], norm_ln["y"], norm_ln["w"], norm_ln["h"]))
            ocr_lines.append(norm_ln)

        if secret_bboxes and redact_img_fn is not None:
            try:
                redact_img_fn(rec["frame_path"], secret_bboxes)
                redact_img_fn(rec["thumb_path"], secret_bboxes)
            except Exception:  # noqa: BLE001
                pass

        g_val, flat_val, sharp_val = _compute_frame_metrics(rec["frame_path"])
        media_class = _infer_media_class(g_val, flat_val, ocr_lines, faces)
        t_s = rec["t_s"]
        next_t = frame_records[idx + 1]["t_s"] if idx + 1 < len(frame_records) else max(t_s, round(duration_s, 2))
        flags: list[str] = ["selected"]
        if idx == 0:
            flags.append("cover")
        if shot_redacted > 0:
            flags.append("secret_redacted")

        shots_out.append({
            "shot_id": rec["shot_id"],
            "t_s": t_s,
            "start_s": t_s,
            "end_s": next_t,
            "frame_rel": rec["frame_rel"],
            "thumb_rel": rec["thumb_rel"],
            "ocr_lines": ocr_lines,
            "faces": faces,
            "g": g_val,
            "flat_frac": flat_val,
            "sharpness": sharp_val,
            "media_class": media_class,
            "frame_kind": "none",
            "flags": flags,
            "redacted_count": shot_redacted,
        })

    if redact_txt_fn is not None:
        for seg in transcript_out:
            seg["text"], _ = redact_txt_fn(seg["text"])

    chapters_out = _build_chapters(duration_s, yt_chapters=yt_chapters)

    session_doc: dict[str, Any] = {
        "schema_version": 2,
        "slug": slug,
        "source_url": youtube_url.strip() if youtube_url else "",
        "video": {
            "name": video_title,
            "duration_s": round(duration_s, 2),
            "width": width,
            "height": height,
            "aspect_ratio": round(width / max(1, height), 4),
            "vertical_9x16": height > width,
        },
        "privacy_policy": {
            "keep_faces": True,
            "redact_secrets_pre_llm": True,
            "asr_primary_on_conflict": True,
        },
        "chapters": chapters_out,
        "skips": [],
        "shots": shots_out,
        "transcript": transcript_out,
        "audio_peaks": audio_peaks_out,
        "region_map": {
            "hud_tiles": [],
            "pip_tiles": [],
            "corner_logo_tile": None,
            "captions_band": None,
        },
    }
    _atomic_write_json(session_dir / "session.json", session_doc)

    # Build LedgerV2
    _emit_progress(progress_cb, 78, "ledger", "Building verified Data Ledger...")
    try:
        from studio.ledger import build_ledger

        ledger = _call_with_supported_kwargs(
            build_ledger,
            {
                "shots": shots_out,
                "transcript": transcript_out,
                "chapters": chapters_out,
                "skips": [],
                "region_map": session_doc["region_map"],
                "out_path": session_dir / "ledger.json",
                "video": session_doc["video"],
                "asr_primary_on_conflict": True,
            },
        )
        if isinstance(ledger, dict) and not (session_dir / "ledger.json").is_file():
            _atomic_write_json(session_dir / "ledger.json", ledger)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Ledger fallback used ({exc})")
        _atomic_write_json(
            session_dir / "ledger.json",
            {
                "schema_version": 2,
                "tier": "T0_NO_NUMERIC_SERIES",
                "comparable_groups": 0,
                "admissible_count": 0,
                "facts": [],
            },
        )

    # Separate Bucket-A / Bucket-B frames & ensure style_ref_sheet.jpg
    _emit_progress(progress_cb, 86, "frame_roles", "Separating Bucket-A style refs and Bucket-B diagram refs...")
    try:
        from studio.frame_roles import separate_session_frames

        _call_with_supported_kwargs(
            separate_session_frames,
            {"session_dir": session_dir, "session": session_doc},
        )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"frame_roles separation warning ({exc})")
    _ensure_style_ref_sheet(session_dir, frame_records)

    # Extract visual_facts.json & build video_brief.json (fail-open)
    _emit_progress(progress_cb, 90, "visual_brief", "Extracting visual facts and narrative video brief...")
    _ensure_visual_facts_and_video_brief(
        session_dir,
        ledger=ledger if isinstance(ledger, dict) else None,
        force=False,
        warnings=warnings,
    )

    # Route frozen StyleSpec v2
    _emit_progress(progress_cb, 92, "router", "Routing StyleSpec v2...")
    style_spec: dict[str, Any] = {}
    try:
        router_mod = importlib.import_module("studio.router")
        route_fn = getattr(router_mod, "route_style_spec", None) or getattr(router_mod, "route_style_for_session", None)
        if route_fn is None:
            raise AttributeError("No route_style_spec or route_style_for_session in studio.router")
        try:
            res_spec = _call_with_supported_kwargs(
                route_fn,
                {"session_dir": session_dir, "use_brand_color": True, "enable_llm": True},
            )
        except Exception:  # noqa: BLE001
            res_spec = _call_with_supported_kwargs(
                route_fn,
                {"session_dir": session_dir, "use_brand_color": True, "enable_llm": False},
            )
        if isinstance(res_spec, dict):
            style_spec = res_spec
            if not (session_dir / "style_spec.json").is_file():
                _atomic_write_json(session_dir / "style_spec.json", style_spec)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Style router fallback ({exc})")
        if not (session_dir / "style_spec.json").is_file():
            style_spec = {"schema_version": 2, "archetype_id": "swiss-modernist", "polarity": "light"}
            _atomic_write_json(session_dir / "style_spec.json", style_spec)

    # Register in EvalStore
    _emit_progress(progress_cb, 97, "register", "Registering video in EvalStore...")
    try:
        store = _get_eval_store(runs_root)
        tier_label = str(style_spec.get("evidence_mode") or style_spec.get("tier") or "") or None
        _call_with_supported_kwargs(
            store.upsert_benchmark_video,
            {
                "slug": slug,
                "title": video_title,
                "genre": genre or "General",
                "source_type": source_type,
                "source_ref": source_ref,
                "tier": tier_label,
                "duration_s": round(duration_s, 2),
            },
        )
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"EvalStore registration warning ({exc})")

    _emit_progress(progress_cb, 100, "done", f"Ingested '{video_title}' ({len(shots_out)} frames)")
    return {
        "ok": True,
        "slug": slug,
        "title": video_title,
        "genre": genre or "General",
        "duration_s": round(duration_s, 2),
        "frame_count": len(shots_out),
        "transcript_segments": len(transcript_out),
        "session_dir": str(session_dir),
        "warnings": warnings,
    }


# ==============================================================================
# 2. Evaluate Existing Outputs
# ==============================================================================


def _detect_available_verticals(run_dir: Path) -> list[str]:
    available: list[str] = []
    slides_dir = run_dir / "slides_png"
    if (slides_dir.is_dir() and any(slides_dir.glob("slide_*.png"))) or (run_dir / "deck.html").is_file():
        available.append("deck")
    info_dir = run_dir / "infographic"
    if (info_dir / "infographic.png").is_file() or (info_dir / "infographic.html").is_file():
        available.append("infographic")
    charts_dir = run_dir / "charts"
    if (charts_dir / "charts_manifest.json").is_file() or (
        charts_dir.is_dir() and any(charts_dir.glob("chart_*.png"))
    ):
        available.append("charts")
    return available


def evaluate_existing_session(
    runs_dir: Path | str,
    slug: str,
    *,
    version_tag: str = "v6.3-baseline",
    judge_mode: str = "auto_panel",
    verticals: list[str] | None = None,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Evaluate already-generated artifacts in `runs/<slug>/` and save an immutable EvalStore snapshot."""
    runs_root = Path(runs_dir).resolve()
    clean_slug = _sanitize_slug(slug)
    if not clean_slug:
        raise ValueError("Valid slug is required")
    run_dir = runs_root / clean_slug
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found for slug '{clean_slug}'")

    available = _detect_available_verticals(run_dir)
    requested = _normalize_verticals(verticals)
    to_eval = [v for v in requested if v in available]
    if not to_eval:
        raise FileNotFoundError(
            f"No evaluable verticals ({requested}) found on disk in {run_dir} (available={available})"
        )

    judges = _get_eval_judges()
    store = _get_eval_store(runs_root)
    eval_results: dict[str, Any] = {}
    timings: dict[str, float] = {}

    with tempfile.TemporaryDirectory(prefix="eval_cache_") as td:
        cache_root = Path(td)
        total = len(to_eval)
        for idx, vertical in enumerate(to_eval):
            pct = 10 + int(80 * (idx / max(1, total)))
            _emit_progress(progress_cb, pct, "evaluate", f"Evaluating {vertical} ({judge_mode})...")
            v_cache = cache_root / vertical
            v_cache.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            try:
                res = _call_with_supported_kwargs(
                    judges.evaluate_vertical,
                    {
                        "run_dir": run_dir,
                        "vertical": vertical,
                        "judge_mode": judge_mode,
                        "cache_dir": v_cache,
                    },
                )
                eval_results[vertical] = res if isinstance(res, dict) else {"ok": False, "error": "Invalid judge response"}
            except Exception as exc:  # noqa: BLE001
                eval_results[vertical] = {"ok": False, "vertical": vertical, "error": str(exc)[:400]}
            timings[f"eval_{vertical}"] = round(time.monotonic() - t0, 2)

        _emit_progress(progress_cb, 94, "snapshot", "Saving immutable evaluation snapshot...")
        snapshot = _call_with_supported_kwargs(
            store.create_snapshot,
            {
                "slug": clean_slug,
                "version_tag": version_tag,
                "run_dir": run_dir,
                "eval_results": eval_results,
                "timings": timings,
                "judge_mode": judge_mode,
                "run_mode": "eval_only",
            },
        )

    _emit_progress(progress_cb, 100, "done", f"Evaluation snapshot saved for '{clean_slug}'")
    if isinstance(snapshot, dict):
        snapshot.setdefault("ok", True)
        return snapshot
    return {"ok": True, "snapshot": snapshot}


# ==============================================================================
# 3. Full End-to-End Generate + Evaluate
# ==============================================================================


def _build_pkg_data_from_session(
    clean_slug: str,
    session_dir: Path,
    session: dict[str, Any],
    ledger: dict[str, Any] | None,
    style_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    video = dict(session.get("video") or {})
    title = str(video.get("name") or session.get("title") or clean_slug)
    try:
        duration_s = float(video.get("duration_s") or 0.0)
    except (TypeError, ValueError):
        duration_s = 0.0

    raw_chapters = session.get("chapters") if isinstance(session.get("chapters"), list) else []
    chapters: list[dict[str, Any]] = []
    capitole_compat: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_chapters, start=1):
        if not isinstance(ch, dict):
            continue
        nr = int(ch.get("nr") or idx)
        ch_title = str(ch.get("title") or ch.get("titlu") or f"Section {nr}")
        s0 = float(ch.get("start_s", ch.get("start", 0.0)) or 0.0)
        s1 = float(ch.get("end_s", ch.get("end", s0)) or s0)
        sel = True if ch.get("selected") is None else bool(ch.get("selected"))
        is_ad = bool(ch.get("is_ad", False))
        chapters.append({
            "nr": nr,
            "title": ch_title,
            "start_s": s0,
            "end_s": s1,
            "selected": sel,
            "is_ad": is_ad,
        })
        capitole_compat.append({
            "nr": nr,
            "titlu": ch_title,
            "title": ch_title,
            "start": s0,
            "end": s1,
            "start_s": s0,
            "end_s": s1,
            "selected": sel,
            "is_ad": is_ad,
        })

    raw_transcript = session.get("transcript") if isinstance(session.get("transcript"), list) else []
    transcript_compat: list[dict[str, Any]] = []
    text_lines: list[str] = []
    for seg in raw_transcript:
        if not isinstance(seg, dict):
            continue
        t0 = float(seg.get("t_s", seg.get("t", 0.0)) or 0.0)
        t1 = float(seg.get("end_s", seg.get("end", t0)) or t0)
        txt = str(seg.get("text") or "").strip()
        transcript_compat.append({
            "t": t0,
            "end": t1,
            "t_s": t0,
            "end_s": t1,
            "text": txt,
            "speaker": seg.get("speaker"),
        })
        if txt:
            text_lines.append(f"[{_format_mmss(t0)}] {txt}")

    return {
        "slug": clean_slug,
        "title": title,
        "duration_s": duration_s,
        "chapters": chapters,
        "capitole": capitole_compat,
        "shots": [sh for sh in (session.get("shots") or []) if isinstance(sh, dict)],
        "transcript": transcript_compat,
        "transcript_text": "\n".join(text_lines),
        "video": {
            **video,
            "name": title,
            "nume": title,
            "duration_s": duration_s,
            "durata_s": duration_s,
        },
        "source_url": str(session.get("source_url") or ""),
        "skips": session.get("skips") or [],
        "audio_peaks": session.get("audio_peaks") or [],
        "region_map": session.get("region_map") or {},
        "privacy_policy": session.get("privacy_policy")
        or {"keep_faces": True, "redact_secrets_pre_llm": True, "asr_primary_on_conflict": True},
        "session_dir": str(session_dir),
        "style_spec": style_spec,
        "ledger": ledger,
    }


def _ledger_needs_refresh(ledger: dict[str, Any] | None) -> bool:
    if not isinstance(ledger, dict) or not ledger:
        return True
    if str(ledger.get("ledger_version") or "") != "2.1":
        return True
    for f in (ledger.get("facts") or []):
        if not isinstance(f, dict):
            continue
        disp = str(f.get("display_text") or "")
        if re.search(r"\d(?:e[+\-]\d+|×10\^[+\-]?\d+)", disp):
            return True
    return False


def _ensure_visual_facts_and_video_brief(
    session_dir: Path,
    *,
    ledger: dict[str, Any] | None = None,
    force: bool = False,
    warnings: list[str] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Fail-open invoke visual_intel.extract_visual_facts + video_brief.build_video_brief."""
    vfacts: dict[str, Any] | None = None
    vbrief: dict[str, Any] | None = None
    try:
        vi_mod = importlib.import_module("studio.visual_intel")
        extract_fn = getattr(vi_mod, "extract_visual_facts", None)
        if callable(extract_fn):
            res = _call_with_supported_kwargs(
                extract_fn,
                {"session_dir": session_dir, "force": bool(force)},
            )
            if isinstance(res, dict):
                vfacts = res
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append(f"visual_intel warning ({exc})")

    try:
        vb_mod = importlib.import_module("studio.video_brief")
        build_fn = getattr(vb_mod, "build_video_brief", None)
        if callable(build_fn):
            res = _call_with_supported_kwargs(
                build_fn,
                {
                    "session_dir": session_dir,
                    "ledger": ledger,
                    "visual_facts": vfacts,
                    "force": bool(force),
                },
            )
            if isinstance(res, dict):
                vbrief = res
    except Exception as exc:  # noqa: BLE001
        if warnings is not None:
            warnings.append(f"video_brief warning ({exc})")

    return vfacts, vbrief


def _make_e2e_run_id(version_tag: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    tag_clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(version_tag or "run").strip()).strip("_-")[:20] or "run"
    return f"{ts}_{tag_clean}_{uuid.uuid4().hex[:6]}"


def _sync_vertical_to_latest(src_run_dir: Path, dst_run_dir: Path, vertical: str) -> None:
    """Atomically refresh `runs/<slug>/` latest view for a single succeeded vertical (no stale leftovers)."""
    vert = str(vertical).strip().lower()
    if vert == "deck":
        src_slides = src_run_dir / "slides_png"
        dst_slides = dst_run_dir / "slides_png"
        if src_slides.is_dir():
            if dst_slides.exists():
                shutil.rmtree(dst_slides)
            shutil.copytree(src_slides, dst_slides)
        for fname in ("deck_v6_state.json", "deck.html", "deck.pdf", "kernel_report.json", "deck_meta.json"):
            sp = src_run_dir / fname
            if sp.is_file():
                shutil.copy2(sp, dst_run_dir / fname)
    elif vert == "infographic":
        src_info = src_run_dir / "infographic"
        dst_info = dst_run_dir / "infographic"
        if src_info.is_dir():
            if dst_info.exists():
                shutil.rmtree(dst_info)
            shutil.copytree(src_info, dst_info)
    elif vert == "charts":
        src_charts = src_run_dir / "charts"
        dst_charts = dst_run_dir / "charts"
        if src_charts.is_dir():
            if dst_charts.exists():
                shutil.rmtree(dst_charts)
            shutil.copytree(src_charts, dst_charts)


def run_full_e2e_benchmark(
    runs_dir: Path | str,
    slug: str,
    *,
    version_tag: str = "v6.4",
    judge_mode: str = "auto_panel",
    verticals: list[str] | None = None,
    force_style_preview: bool = False,
    rebuild_ledger: bool = False,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Run style preview + v6.4 visual brief + isolated `e2e_runs/<run_id>/` vertical generators + 5-axis eval + snapshot."""
    runs_root = Path(runs_dir).resolve()
    clean_slug = _sanitize_slug(slug)
    if not clean_slug:
        raise ValueError("Valid slug is required")
    run_dir = runs_root / clean_slug
    session_dir = run_dir / "session"
    session_path = session_dir / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"session.json not found for '{clean_slug}' at {session_path}")

    run_id = _make_e2e_run_id(version_tag)
    e2e_run_dir = run_dir / "e2e_runs" / run_id
    e2e_run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_iso()
    req_verticals = _normalize_verticals(verticals)
    run_meta_path = e2e_run_dir / "run_meta.json"
    _atomic_write_json(
        run_meta_path,
        {
            "run_id": run_id,
            "slug": clean_slug,
            "version_tag": version_tag,
            "judge_mode": judge_mode,
            "verticals": req_verticals,
            "status": "running",
            "started_at": started_at,
            "finished_at": None,
            "snapshot_id": None,
            "timings": {},
            "generation_errors": {},
        },
    )

    session = _load_json_dict(session_path)
    ledger = _load_json_dict(session_dir / "ledger.json")
    if rebuild_ledger or _ledger_needs_refresh(ledger):
        try:
            from studio.ledger import build_ledger_from_session

            ledger = build_ledger_from_session(session_dir)
        except Exception:  # noqa: BLE001
            pass
    style_spec = _load_json_dict(session_dir / "style_spec.json") or None

    timings: dict[str, float] = {}
    t_brief0 = time.monotonic()
    vfacts, vbrief = _ensure_visual_facts_and_video_brief(session_dir, ledger=ledger, force=False)
    if vfacts is not None or vbrief is not None:
        timings["visual_brief"] = round(time.monotonic() - t_brief0, 2)

    pkg_data = _build_pkg_data_from_session(clean_slug, session_dir, session, ledger, style_spec)
    if vfacts is not None:
        pkg_data["visual_facts"] = vfacts
    if vbrief is not None:
        pkg_data["video_brief"] = vbrief

    from studio.claude_sdk_engine import reset_llm_trace_file, set_llm_trace_file

    trace_token = set_llm_trace_file(e2e_run_dir / "llm_trace.log")
    generation_errors: dict[str, str] = {}
    eval_results: dict[str, Any] = {}
    snapshot: Any = None

    try:
        # Step 1: Ensure approved_style_kit.json exists (shared session input)
        kit_path = session_dir / "approved_style_kit.json"
        if force_style_preview or not kit_path.is_file():
            _emit_progress(progress_cb, 8, "style_preview", f"[{run_id}] Generating unified style preview & approving kit...")
            from studio.style_preview_engine import approve_style_kit, generate_unified_style_preview

            t0 = time.monotonic()
            _call_with_supported_kwargs(
                generate_unified_style_preview,
                {"session_dir": session_dir, "force": bool(force_style_preview), "include_framed_photos": False},
            )
            _call_with_supported_kwargs(
                approve_style_kit,
                {"session_dir": session_dir, "include_framed_photos": False},
            )
            timings["style_preview"] = round(time.monotonic() - t0, 2)
        else:
            _emit_progress(progress_cb, 14, "style_preview", f"[{run_id}] Using existing approved_style_kit.json")

        # Step 2: Generate each requested vertical strictly inside `e2e_runs/<run_id>/`
        n_v = max(1, len(req_verticals))
        for idx, vertical in enumerate(req_verticals):
            pct = 18 + int(45 * (idx / n_v))
            _emit_progress(progress_cb, pct, f"generate_{vertical}", f"[{run_id}] Generating {vertical}...")
            t0 = time.monotonic()
            try:
                if vertical == "infographic":
                    from studio.infographic_html_engine import compile_infographic_html_v6

                    _call_with_supported_kwargs(
                        compile_infographic_html_v6,
                        {
                            "pkg_data": pkg_data,
                            "runs_root": runs_root,
                            "lang_label": "English",
                            "session_dir": session_dir,
                            "ledger": ledger,
                            "include_framed_photos": False,
                            "slug": clean_slug,
                            "output_dir": e2e_run_dir,
                        },
                    )
                elif vertical == "deck":
                    from studio.deck_html_engine import compile_deck_html_v6

                    _call_with_supported_kwargs(
                        compile_deck_html_v6,
                        {
                            "pkg_data": pkg_data,
                            "runs_root": runs_root,
                            "lang_label": "English",
                            "slug": clean_slug,
                            "session_dir": session_dir,
                            "include_framed_photos": False,
                            "output_dir": e2e_run_dir,
                        },
                    )
                elif vertical == "charts":
                    from studio.charts_engine import compile_data_charts_with_harness

                    _call_with_supported_kwargs(
                        compile_data_charts_with_harness,
                        {
                            "pkg_data": pkg_data,
                            "runs_root": runs_root,
                            "lang_label": "English",
                            "slug": clean_slug,
                            "session_dir": session_dir,
                            "rasterize": True,
                            "output_dir": e2e_run_dir,
                        },
                    )
            except Exception as exc:  # noqa: BLE001
                generation_errors[vertical] = str(exc)[:500]
            timings[f"gen_{vertical}"] = round(time.monotonic() - t0, 2)

        # Step 3: Evaluate ONLY artifacts produced inside `e2e_runs/<run_id>/` and save immutable snapshot
        judges = _get_eval_judges()
        store = _get_eval_store(runs_root)
        available_after = _detect_available_verticals(e2e_run_dir)

        with tempfile.TemporaryDirectory(prefix="eval_e2e_cache_") as td:
            cache_root = Path(td)
            for idx, vertical in enumerate(req_verticals):
                pct = 66 + int(28 * (idx / n_v))
                if vertical in generation_errors and vertical not in available_after:
                    eval_results[vertical] = {
                        "ok": False,
                        "vertical": vertical,
                        "error": f"Generation failed: {generation_errors[vertical]}",
                    }
                    continue

                _emit_progress(progress_cb, pct, f"evaluate_{vertical}", f"[{run_id}] Evaluating {vertical} ({judge_mode})...")
                v_cache = cache_root / vertical
                v_cache.mkdir(parents=True, exist_ok=True)
                t0 = time.monotonic()
                try:
                    res = _call_with_supported_kwargs(
                        judges.evaluate_vertical,
                        {
                            "run_dir": e2e_run_dir,
                            "session_dir": session_dir,
                            "vertical": vertical,
                            "judge_mode": judge_mode,
                            "cache_dir": v_cache,
                        },
                    )
                    if isinstance(res, dict):
                        if vertical in generation_errors:
                            res = {**res, "generation_warning": generation_errors[vertical]}
                        eval_results[vertical] = res
                    else:
                        eval_results[vertical] = {"ok": False, "vertical": vertical, "error": "Invalid judge response"}
                except Exception as exc:  # noqa: BLE001
                    eval_results[vertical] = {"ok": False, "vertical": vertical, "error": str(exc)[:400]}
                timings[f"eval_{vertical}"] = round(time.monotonic() - t0, 2)

            _emit_progress(progress_cb, 95, "snapshot", f"[{run_id}] Persisting immutable benchmark snapshot...")
            snapshot = _call_with_supported_kwargs(
                store.create_snapshot,
                {
                    "slug": clean_slug,
                    "version_tag": version_tag,
                    "run_dir": e2e_run_dir,
                    "eval_results": eval_results,
                    "timings": timings,
                    "judge_mode": judge_mode,
                    "run_mode": "full_e2e",
                    "run_id": run_id,
                    "e2e_run_dir": str(e2e_run_dir),
                },
            )

        # Sync succeeded verticals cleanly to `runs/<slug>/` so main Studio UI also sees the latest run
        for vertical in req_verticals:
            if vertical not in generation_errors and vertical in available_after:
                try:
                    _sync_vertical_to_latest(e2e_run_dir, run_dir, vertical)
                except Exception:  # noqa: BLE001
                    pass
        snap_id = snapshot.get("snapshot_id") if isinstance(snapshot, dict) else None
        finished_at = _utc_iso()
        _atomic_write_json(
            run_dir / "latest_run.json",
            {
                "run_id": run_id,
                "snapshot_id": snap_id,
                "version_tag": version_tag,
                "e2e_run_dir": str(e2e_run_dir),
                "verticals": req_verticals,
                "updated_at": finished_at,
            },
        )
        _atomic_write_json(
            run_meta_path,
            {
                "run_id": run_id,
                "slug": clean_slug,
                "version_tag": version_tag,
                "judge_mode": judge_mode,
                "verticals": req_verticals,
                "status": "done" if not generation_errors else "partial",
                "started_at": started_at,
                "finished_at": finished_at,
                "snapshot_id": snap_id,
                "timings": timings,
                "scores": snapshot.get("scores") if isinstance(snapshot, dict) else {},
                "generation_errors": generation_errors,
            },
        )
    except Exception as exc:
        _atomic_write_json(
            run_meta_path,
            {
                "run_id": run_id,
                "slug": clean_slug,
                "version_tag": version_tag,
                "judge_mode": judge_mode,
                "verticals": req_verticals,
                "status": "error",
                "started_at": started_at,
                "finished_at": _utc_iso(),
                "snapshot_id": None,
                "timings": timings,
                "generation_errors": generation_errors,
                "error": str(exc)[:500],
            },
        )
        raise
    finally:
        reset_llm_trace_file(trace_token)

    _emit_progress(progress_cb, 100, "done", f"[{run_id}] Completed E2E benchmark for '{clean_slug}'")
    if isinstance(snapshot, dict):
        snapshot.setdefault("ok", True)
        snapshot.setdefault("run_id", run_id)
        snapshot.setdefault("e2e_run_dir", str(e2e_run_dir))
        if generation_errors:
            snapshot.setdefault("generation_errors", generation_errors)
        return snapshot
    return {"ok": True, "run_id": run_id, "e2e_run_dir": str(e2e_run_dir), "snapshot": snapshot, "generation_errors": generation_errors}


# ==============================================================================
# 4. Arena Match Runner & Thread-Safe Background Job Manager
# ==============================================================================


def run_arena_match(
    runs_dir: Path | str,
    snapshot_a_id: str,
    snapshot_b_id: str,
    vertical: str,
    *,
    judge_mode: str = "auto_panel",
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Run blind A-vs-B pairwise match (with A<->B order swap) and update Elo leaderboard."""
    runs_root = Path(runs_dir).resolve()
    v_clean = str(vertical or "").strip().lower()
    if v_clean not in VALID_VERTICALS:
        raise ValueError(f"Unsupported vertical '{vertical}'. Must be one of {VALID_VERTICALS}")
    if snapshot_a_id == snapshot_b_id:
        raise ValueError("Cannot compare a snapshot against itself")

    store = _get_eval_store(runs_root)
    judges = _get_eval_judges()

    _emit_progress(progress_cb, 15, "load", "Loading snapshots for blind pairwise comparison...")
    snap_a = store.get_snapshot(snapshot_a_id)
    snap_b = store.get_snapshot(snapshot_b_id)
    if not snap_a:
        raise FileNotFoundError(f"Snapshot A not found: {snapshot_a_id}")
    if not snap_b:
        raise FileNotFoundError(f"Snapshot B not found: {snapshot_b_id}")

    snap_a_dir = store.get_snapshot_dir(snapshot_a_id)
    snap_b_dir = store.get_snapshot_dir(snapshot_b_id)
    if not snap_a_dir or not snap_a_dir.is_dir():
        raise FileNotFoundError(f"Snapshot A directory missing: {snapshot_a_id}")
    if not snap_b_dir or not snap_b_dir.is_dir():
        raise FileNotFoundError(f"Snapshot B directory missing: {snapshot_b_id}")

    slug_a = str(snap_a.get("slug") or "")
    run_dir = runs_root / slug_a if slug_a and (runs_root / slug_a).is_dir() else snap_a_dir

    _emit_progress(progress_cb, 40, "judge", f"Running blind A<->B {v_clean} match ({judge_mode})...")
    with tempfile.TemporaryDirectory(prefix="eval_arena_") as td:
        match_res = _call_with_supported_kwargs(
            judges.evaluate_pairwise_match,
            {
                "snap_a_dir": snap_a_dir,
                "snap_b_dir": snap_b_dir,
                "run_dir": run_dir,
                "vertical": v_clean,
                "judge_mode": judge_mode,
                "cache_dir": Path(td),
            },
        )
    if not isinstance(match_res, dict):
        raise RuntimeError("evaluate_pairwise_match returned invalid response")
    if match_res.get("ok") is False:
        raise RuntimeError(str(match_res.get("rationale") or "pairwise judge failed"))

    _emit_progress(progress_cb, 85, "record", "Recording match and updating Bradley-Terry Elo leaderboard...")
    match_record_in = {
        "snapshot_a": snapshot_a_id,
        "snapshot_b": snapshot_b_id,
        "snapshot_a_id": snapshot_a_id,
        "snapshot_b_id": snapshot_b_id,
        "player_a": str(snap_a.get("version_tag") or snapshot_a_id),
        "player_b": str(snap_b.get("version_tag") or snapshot_b_id),
        "version_a": str(snap_a.get("version_tag") or snapshot_a_id),
        "version_b": str(snap_b.get("version_tag") or snapshot_b_id),
        "slug": slug_a,
        "vertical": v_clean,
        "winner": str(match_res.get("winner") or "tie"),
        "position_consistent": bool(match_res.get("position_consistent", False)),
        "confidence": match_res.get("confidence", 0.5),
        "rationale": str(match_res.get("rationale") or ""),
        "axis_winners": match_res.get("axis_winners") or {},
        "judges_used": match_res.get("judges_used") or [],
        "judge_mode": judge_mode,
        "elapsed_s": match_res.get("elapsed_s", 0.0),
    }
    saved_match = store.record_match(match_record_in)
    leaderboard = store.get_leaderboard()

    _emit_progress(progress_cb, 100, "done", f"Arena match complete: winner={match_record_in['winner']}")
    return {
        "ok": True,
        "match": saved_match,
        "leaderboard": leaderboard,
    }


class EvalJobManager:
    """Thread-safe background job runner with live progress updates."""

    def __init__(
        self,
        runs_dir: Path | str | None = None,
        *,
        max_workers: int = 2,
        max_jobs: int = 100,
    ) -> None:
        self.runs_dir = Path(runs_dir).resolve() if runs_dir is not None else None
        self._max_jobs = max(10, int(max_jobs))
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="eval_job",
        )

    def _prune_locked(self) -> None:
        while len(self._order) > self._max_jobs:
            oldest_id = self._order[0]
            job = self._jobs.get(oldest_id)
            if job and job.get("state") in ("queued", "running"):
                # Find oldest completed job instead
                removable = next(
                    (jid for jid in self._order if (self._jobs.get(jid) or {}).get("state") in ("done", "error")),
                    None,
                )
                if removable is None:
                    break
                self._order.remove(removable)
                self._jobs.pop(removable, None)
            else:
                self._order.pop(0)
                self._jobs.pop(oldest_id, None)

    def _invoke_target(self, fn: Callable[..., Any], progress_cb: Callable[[int, str, str], None]) -> Any:
        try:
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            if "progress_cb" in sig.parameters:
                return fn(progress_cb=progress_cb)
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
                return fn(progress_cb=progress_cb)
            if any(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) for p in params):
                return fn(progress_cb)
            return fn()
        except (TypeError, ValueError):
            return fn(progress_cb)

    def submit(
        self,
        kind: str,
        slug: str,
        fn: Callable[..., Any],
    ) -> str:
        """Submit a background job and return its `job_id` immediately."""
        job_id = f"ej_{uuid.uuid4().hex[:10]}"
        now_iso = _utc_iso()
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "kind": str(kind or "eval"),
                "slug": str(slug or ""),
                "state": "queued",
                "pct": 0,
                "stage": "queued",
                "detail": "Queued",
                "created_at": now_iso,
                "started_at": None,
                "finished_at": None,
                "elapsed_s": 0.0,
                "result": None,
                "error": None,
            }
            self._order.append(job_id)
            self._prune_locked()

        def _progress_cb(pct: int, stage: str, detail: str = "") -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.get("state") in ("done", "error"):
                    return
                job["pct"] = max(0, min(100, int(pct)))
                job["stage"] = str(stage or job["stage"])
                job["detail"] = str(detail or "")

        def _worker() -> None:
            t0 = time.monotonic()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["state"] = "running"
                    job["stage"] = "starting"
                    job["started_at"] = _utc_iso()
            try:
                result = self._invoke_target(fn, _progress_cb)
                elapsed = round(time.monotonic() - t0, 2)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["state"] = "done"
                        job["pct"] = 100
                        job["stage"] = "done"
                        job["detail"] = job.get("detail") or "Completed"
                        job["finished_at"] = _utc_iso()
                        job["elapsed_s"] = elapsed
                        job["result"] = result
            except Exception as exc:  # noqa: BLE001
                elapsed = round(time.monotonic() - t0, 2)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None:
                        job["state"] = "error"
                        job["stage"] = "error"
                        job["detail"] = str(exc)[:300]
                        job["error"] = str(exc)[:1000]
                        job["finished_at"] = _utc_iso()
                        job["elapsed_s"] = elapsed

        self._executor.submit(_worker)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def list_jobs(self, limit: int = 25) -> list[dict[str, Any]]:
        lim = max(1, int(limit))
        with self._lock:
            recent_ids = list(reversed(self._order))[:lim]
            return [dict(self._jobs[jid]) for jid in recent_ids if jid in self._jobs]

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


__all__ = [
    "EvalJobManager",
    "compute_adaptive_frame_budget",
    "evaluate_existing_session",
    "ingest_video_server_side",
    "run_arena_match",
    "run_full_e2e_benchmark",
]
