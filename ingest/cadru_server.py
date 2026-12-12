#!/usr/bin/env python3
"""Local server for Video Deck Studio (cadru.html).

Serves the web UI on http://127.0.0.1:8765 and provides local services that the browser cannot run directly:
  * Video download via yt-dlp as H.264 MP4 with faststart moov atom;
  * Local Apple Vision OCR + face bbox detection (`cadru_ocr.swift` / `bin/cadru_ocr`);
  * Local speech transcription on Apple Silicon (Parakeet Ultra MLX / Whisper MLX / Apple Neural Engine)
    with on-disk caching and 1 Hz audio RMS peak extraction (`audio_peaks`);
  * Session-first persistence (`POST /api/session/init`, `POST /api/session/select_style`) with atomic writes,
    pre-LLM secret redaction (keeping faces in PoC mode), deterministic Data Ledger & Style Router integration;
  * Thread-safe, job-keyed compilation endpoints (`/api/compile_deck`, `/api/compile_infographic`,
    `/api/compile_charts`, `/api/compile_status?job_id=...`).
"""
from __future__ import annotations

import base64
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

HOST = "127.0.0.1"
PORT = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--port=")), 8765)
DEV_RELOAD = "--dev-reload" in sys.argv

ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
PREBUILT_BIN_DIR = WORKSPACE_ROOT / "bin"
RUNS_DIR = WORKSPACE_ROOT / "runs"
WORK = Path(tempfile.mkdtemp(prefix="video_extract_"))
JOBS: dict[str, dict[str, Any]] = {}
LOCK = threading.Lock()
ASR_LOCK = threading.Lock()
_CLI_CACHE_LOCK = threading.Lock()
_TRACE_LOG_LOCK = threading.Lock()
COMPILE_ERRORS: dict[str, str] = {}
_MAX_TRACKED_JOB_RECORDS = 100

# H.264 (avc1) for browser MP4 parser + WebCodecs compatibility; 1080p max is ideal for slide OCR.
FORMAT = (
    "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/"
    "bv*[vcodec^=avc1][height<=1080]+ba/"
    "b[ext=mp4][vcodec^=avc1][height<=1080]/"
    "bv*[height<=1080]+ba/b"
)
VERSION = 8
STATIC = {"/index.html": "text/html; charset=utf-8"}
PAGE = "cadru.html"
EVAL_PAGE = "eval.html"
PROG = re.compile(r"^PROG\s+([\d.]+)%?\s*(.*)$")

TOOLS_DIR = Path.home() / "Library" / "Caches" / "cadru"
OCR_SRC, ASR_SRC = ROOT / "cadru_ocr.swift", ROOT / "cadru_asr.swift"
TOOL_LOCK = threading.Lock()
ASR_MAX_BYTES = 16 << 30
ASR_JOBS: dict[str, dict[str, Any]] = {}
OCR_MAX_IMAGES, OCR_MAX_BYTES = 128, 64 << 20
OCR_ACCURATE_MAX_IMAGES = 64  # Up to 60 numeric frames per v5 B7 spec

CLAUDE_MODEL = "claude-opus-4-6"
CLAUDE_CLI_DEFAULT = Path("/Users/mihai/.local/bin/claude")
KEY_FILES = [ROOT / "cadru_key.txt", Path.home() / ".config" / "cadru" / "api_key"]
GEMINI_KEY_FILE = WORKSPACE_ROOT / ".gemini_key"
EVAL_UPLOAD_MAX_BYTES = 2 << 30
EVAL_ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_EVAL_LOCK = threading.Lock()
_EVAL_STORE: Any = None
_EVAL_JOBS: Any = None
_EVAL_SETTINGS: dict[str, str] = {"judge_mode": "claude_sonnet"}
_PODCAST_LOCK = threading.Lock()
_PODCAST_JOBS: dict[str, dict[str, Any]] = {}
_PODCAST_MAX_JOBS = 128
SELECT_MAX_BYTES, SELECT_MAX_IMAGES = 40 << 20, 24
SESSION_INIT_MAX_BYTES = 120 << 20
_CLI_CACHE: dict[str, object] = {"ts": 0.0, "info": None}

DEFAULT_PRIVACY_POLICY: dict[str, bool] = {
    "keep_faces": True,
    "redact_secrets_pre_llm": True,
    "asr_primary_on_conflict": True,
}

# Pre-LLM secret detection patterns (API keys, GitHub/AWS/Slack/JWT tokens, emails, query tokens)
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Anthropic / OpenAI / Stripe / generic sk- keys
    (re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"),
    # GitHub personal / fine-grained tokens
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"), "[REDACTED]"),
    # AWS access key IDs
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    # Google API keys
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    # Slack tokens
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"), "[REDACTED]"),
    # JWT tokens
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED]"),
    # Query string secrets (?token=..., &api_key=..., etc.)
    (
        re.compile(r"([?&](?:token|access_token|api_key|apikey|secret|auth|session_token|key)=)([^&\s\"'<>]{4,})", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    # Bearer tokens
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/-]{16,}=*\b", re.IGNORECASE), r"\1[REDACTED]"),
)


# ---------- Atomic I/O & helpers ----------
def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _slugify(name: str) -> str:
    stem = Path(name or "video").stem.lower()
    clean = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:26] or "deck"
    digest = hashlib.sha1((name or "video").encode("utf-8")).hexdigest()[:8]
    return f"{digest}_{clean}"


def _sanitize_slug(raw: str | None) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "", str(raw or "")).strip()[:80]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):
        return default
    return f


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        try:
            f = _safe_float(val, float(default))
            return int(f)
        except (TypeError, ValueError, OverflowError):
            return default


def _safe_rel_path(base_dir: Path, rel: str | None) -> Path | None:
    """Resolve `rel` safely inside `base_dir`, rejecting absolute paths and `..` traversal."""
    if not rel or not isinstance(rel, str):
        return None
    s = rel.strip()
    if not s or "\x00" in s or s.startswith("/") or s.startswith("\\"):
        return None
    try:
        base_resolved = base_dir.resolve()
        candidate = (base_resolved / s).resolve()
        if not candidate.is_relative_to(base_resolved):
            return None
        return candidate
    except (OSError, ValueError):
        return None


def _prune_job_dict(store: dict[str, dict[str, Any]], max_items: int = _MAX_TRACKED_JOB_RECORDS) -> None:
    """Prune oldest completed/errored jobs (caller must hold the corresponding lock)."""
    if len(store) <= max_items:
        return
    removable = [k for k, v in store.items() if v.get("state") != "running"]
    for k in removable[: max(0, len(store) - max_items)]:
        store.pop(k, None)


def _record_compile_error(job_id: str | None, error: str | None) -> None:
    if not job_id:
        return
    jid = str(job_id).strip()
    if not jid:
        return
    with LOCK:
        if error is None:
            COMPILE_ERRORS.pop(jid, None)
        else:
            COMPILE_ERRORS[jid] = str(error)[:400]
            if len(COMPILE_ERRORS) > _MAX_TRACKED_JOB_RECORDS:
                oldest = next(iter(COMPILE_ERRORS))
                if oldest != jid:
                    COMPILE_ERRORS.pop(oldest, None)


def _finalize_compile_status(job_id: str | None, error: str | None = None) -> None:
    """Ensure COMPILE_STATUS is NEVER left stuck at active=True after a compile finishes or throws."""
    if not job_id:
        return
    jid = str(job_id).strip()
    if not jid:
        return
    try:
        from studio.typst_harness import get_compile_status, set_compile_status
    except Exception:  # noqa: BLE001
        _record_compile_error(jid, error)
        return
    try:
        if error is not None:
            msg = str(error)[:400]
            _record_compile_error(jid, msg)
            set_compile_status(
                active=False,
                step=0,
                total_steps=5,
                pct=0,
                stage="Failed",
                detail=msg,
                job_id=jid,
            )
        else:
            _record_compile_error(jid, None)
            st = get_compile_status(job_id=jid)
            if st.get("active"):
                set_compile_status(
                    active=False,
                    step=int(st.get("total_steps") or 5),
                    total_steps=int(st.get("total_steps") or 5),
                    pct=100,
                    stage="Done",
                    detail=str(st.get("detail") or ""),
                    job_id=jid,
                )
    except Exception:  # noqa: BLE001
        pass


def _maybe_dev_reload(*modules: Any) -> None:
    """Only reload modules when explicitly launched with --dev-reload (never in normal live requests)."""
    if not DEV_RELOAD:
        return
    for mod in modules:
        importlib.reload(mod)


def _call_with_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> Any:
    """Call `fn` passing only keyword arguments accepted by its signature (unless it accepts **kwargs)."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return fn(**filtered)


def _resolve_trace_log_path(slug: str | None, runs_root: Path | None = None) -> Path | None:
    """Safely resolve `runs/<slug>/llm_trace.log`, rejecting empty or traversal slugs."""
    raw = str(slug or "").strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw or "\x00" in raw:
        return None
    clean = _sanitize_slug(raw)
    if not clean or clean != raw:
        return None
    base = (runs_root or RUNS_DIR).resolve()
    try:
        target = (base / clean / "llm_trace.log").resolve()
        if not target.is_relative_to(base):
            return None
        return target
    except (OSError, ValueError):
        return None


def _append_trace_log(trace_path: Path | None, message: str) -> None:
    """Write a concise timestamped line to stdout AND the active per-run `llm_trace.log`."""
    ts = time.strftime("%H:%M:%S")
    clean_msg = str(message or "").replace("\r", " ").replace("\n", " ").strip()
    line = f"[{ts}] {clean_msg}"
    try:
        print(line, flush=True)
    except Exception:  # noqa: BLE001
        pass
    if trace_path is None:
        return
    with _TRACE_LOG_LOCK:
        try:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
        except OSError:
            pass


def _read_trace_log_lines(slug: str | None, limit: int = 120, runs_root: Path | None = None) -> tuple[str | None, list[str], bool]:
    """Read the last `limit` lines of `runs/<slug>/llm_trace.log` with strict slug validation."""
    trace_path = _resolve_trace_log_path(slug, runs_root=runs_root)
    if trace_path is None:
        return None, [], False
    clean_slug = trace_path.parent.name
    if not trace_path.is_file():
        return clean_slug, [], False
    cap = max(1, min(500, int(limit or 120)))
    try:
        with _TRACE_LOG_LOCK:
            text = trace_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        return clean_slug, lines[-cap:], True
    except OSError:
        return clean_slug, [], False


@contextlib.contextmanager
def _llm_trace_scope(slug: str | None, operation: str, job_id: str | None = None):
    """Set `studio.claude_sdk_engine.set_llm_trace_file(runs/<slug>/llm_trace.log)` for the compile lifecycle."""
    trace_path = _resolve_trace_log_path(slug)
    set_fn = None
    reset_fn = None
    token = None
    try:
        import studio.claude_sdk_engine as _cse

        set_fn = getattr(_cse, "set_llm_trace_file", None)
        reset_fn = getattr(_cse, "reset_llm_trace_file", None)
    except Exception:  # noqa: BLE001
        set_fn = None
        reset_fn = None

    if callable(set_fn) and trace_path is not None:
        try:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            token = set_fn(trace_path)
        except Exception:  # noqa: BLE001
            token = None

    t0 = time.monotonic()
    state: dict[str, Any] = {"trace_path": trace_path, "error": None, "summary": ""}
    _append_trace_log(
        trace_path,
        f"[compile] START {operation} slug={slug or '-'} job={job_id or '-'}",
    )
    try:
        yield state
    except BaseException as exc:
        state["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        raise
    finally:
        elapsed = time.monotonic() - t0
        err_txt = state.get("error")
        if err_txt:
            _append_trace_log(
                trace_path,
                f"[compile] ERROR {operation} ({elapsed:.1f}s) slug={slug or '-'} job={job_id or '-'}: {str(err_txt)[:300]}",
            )
        else:
            extra = f" | {state['summary']}" if state.get("summary") else ""
            _append_trace_log(
                trace_path,
                f"[compile] DONE {operation} ({elapsed:.1f}s) slug={slug or '-'} job={job_id or '-'}{extra}",
            )
        if callable(set_fn):
            try:
                if callable(reset_fn) and token is not None:
                    reset_fn(token)
                else:
                    set_fn(None)
            except Exception:  # noqa: BLE001
                try:
                    set_fn(None)
                except Exception:  # noqa: BLE001
                    pass


def _bust_url(url: Any, stamp: int) -> Any:
    if not isinstance(url, str) or not url.startswith("/runs/"):
        return url
    base = url.split("?", 1)[0]
    return f"{base}?v={stamp}"


def _bust_compile_urls(res: Any) -> Any:
    """Attach fresh millisecond `?v=` cache-busting params to all compiled asset URLs."""
    if not isinstance(res, dict):
        return res
    stamp = int(time.time() * 1000)
    for k in (
        "deck_url",
        "pdf_url",
        "html_url",
        "png_url",
        "svg_url",
        "csv_url",
        "style_ref_sheet_url",
        "cover_url",
        "content_url",
        "infographic_url",
        "chart_url",
    ):
        if k in res and res[k]:
            res[k] = _bust_url(res[k], stamp)
    if isinstance(res.get("previews"), dict):
        for pk, pv in list(res["previews"].items()):
            if isinstance(pv, str) and pv:
                res["previews"][pk] = _bust_url(pv, stamp)
    if isinstance(res.get("slides_meta"), list):
        for item in res["slides_meta"]:
            if isinstance(item, dict) and item.get("png_url"):
                item["png_url"] = _bust_url(item["png_url"], stamp)
    if isinstance(res.get("charts"), list):
        for ch in res["charts"]:
            if isinstance(ch, dict):
                for ck in ("svg_url", "png_url", "csv_url", "html_url"):
                    if ch.get(ck):
                        ch[ck] = _bust_url(ch[ck], stamp)
    return res


def _normalize_style_preview_urls(
    slug: str,
    res: dict[str, Any],
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Ensure all 5 Style Preview image URLs exist at top-level and in `previews`, with fresh `?v=` busting."""
    out = dict(res)
    base = runs_root or RUNS_DIR
    run_dir = base / slug
    previews_raw = out.get("previews") if isinstance(out.get("previews"), dict) else {}
    previews = dict(previews_raw)
    stamp = int(time.time() * 1000)

    def _pick_url(top_key: str, short_key: str, disk_path: Path, default_rel: str) -> str | None:
        raw = out.get(top_key) or previews.get(top_key) or previews.get(short_key)
        if isinstance(raw, str) and raw.strip():
            url = raw.strip()
            if not url.startswith("/") and not url.startswith("http"):
                url = f"/runs/{slug}/{url.lstrip('/')}"
            return _bust_url(url, stamp)
        if disk_path.is_file():
            return _bust_url(f"/runs/{slug}/{default_rel}", stamp)
        return None

    url_specs = (
        ("style_ref_sheet_url", "style_ref_sheet", run_dir / "session" / "style_ref_sheet.jpg", "session/style_ref_sheet.jpg"),
        ("cover_url", "cover", run_dir / "style_preview" / "cover.png", "style_preview/cover.png"),
        ("content_url", "content", run_dir / "style_preview" / "content.png", "style_preview/content.png"),
        ("infographic_url", "infographic", run_dir / "style_preview" / "infographic.png", "style_preview/infographic.png"),
        ("chart_url", "chart", run_dir / "style_preview" / "chart.png", "style_preview/chart.png"),
    )
    for top_k, short_k, fpath, rel in url_specs:
        busted = _pick_url(top_k, short_k, fpath, rel)
        if busted:
            out[top_k] = busted
            previews[top_k] = busted
            previews[short_k] = busted
        else:
            out.setdefault(top_k, None)

    out["previews"] = previews
    return out


# ---------- Pre-LLM Secret Redaction (KEEP FACES in PoC mode) ----------
def redact_secrets_in_text(text: str) -> tuple[str, int]:
    """Redact API keys, tokens, JWTs, emails, and query secrets from text. Returns (cleaned_text, hit_count)."""
    if not text:
        return text, 0
    cleaned = text
    hits = 0
    for pattern, repl in _SECRET_PATTERNS:
        cleaned, n = pattern.subn(repl, cleaned)
        hits += n
    return cleaned, hits


def redact_image_regions(img_path: Path, bboxes: list[tuple[float, float, float, float]]) -> bool:
    """Pixelate + heavy-blur normalized top-left (x, y, w, h) regions on an image file atomically."""
    if not bboxes or not img_path.is_file():
        return False
    try:
        from PIL import Image, ImageFilter
    except ImportError:
        return False

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        W, H = rgb.size
        if W <= 0 or H <= 0:
            return False

        modified = False
        for x, y, w, h in bboxes:
            fx = max(0.0, min(1.0, float(x)))
            fy = max(0.0, min(1.0, float(y)))
            fw = max(0.01, min(1.0, float(w)))
            fh = max(0.01, min(1.0, float(h)))

            pad_x = max(0.012, fw * 0.08)
            pad_y = max(0.015, fh * 0.25)

            x0 = max(0, int((fx - pad_x) * W))
            y0 = max(0, int((fy - pad_y) * H))
            x1 = min(W, int((fx + fw + pad_x) * W))
            y1 = min(H, int((fy + fh + pad_y) * H))
            if x1 <= x0 or y1 <= y0:
                continue

            crop = rgb.crop((x0, y0, x1, y1))
            cw, ch = crop.size
            # Pixelate down to coarse blocks then upsample + Gaussian blur so text is 100% unrecoverable
            tiny_w = max(2, cw // 14)
            tiny_h = max(2, ch // 14)
            pixelated = crop.resize((tiny_w, tiny_h), Image.Resampling.BILINEAR).resize(
                (cw, ch), Image.Resampling.NEAREST
            )
            blur_radius = max(8, int(min(W, H) * 0.018))
            blurred = pixelated.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            rgb.paste(blurred, (x0, y0))
            modified = True

        if not modified:
            return False

        buf = io.BytesIO()
        ext = img_path.suffix.lower()
        if ext == ".png":
            rgb.save(buf, format="PNG")
        else:
            rgb.save(buf, format="JPEG", quality=88)
        atomic_write_bytes(img_path, buf.getvalue())
        return True


def _decode_b64_image(raw: str | None) -> bytes | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("data:") and "," in s:
        s = s.split(",", 1)[1]
    try:
        return base64.b64decode(s)
    except Exception:  # noqa: BLE001
        return None


def _make_thumbnail_bytes(img_bytes: bytes, max_w: int = 320) -> bytes:
    """Create a compact JPEG thumbnail (<=320px wide) from image bytes."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w > max_w and w > 0:
                new_h = max(1, int(round(h * (max_w / w))))
                rgb = rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return img_bytes


# ---------- Claude / Auth helpers ----------
def load_key() -> str:
    """Load Claude API key from environment or local key files."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "env"
    for f in KEY_FILES:
        try:
            k = f.read_text().strip().splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if k.startswith("sk-ant-"):
            os.environ["ANTHROPIC_API_KEY"] = k
            return str(f)
    return ""


def _autoload_gemini_key() -> bool:
    """Load GEMINI_API_KEY from WORKSPACE_ROOT/.gemini_key if not already set in os.environ."""
    if os.environ.get("GEMINI_API_KEY"):
        return True
    try:
        if GEMINI_KEY_FILE.is_file():
            raw = GEMINI_KEY_FILE.read_text(encoding="utf-8").strip()
            if raw:
                line = raw.splitlines()[0].strip()
                if line and not re.search(r"[\s\x00]", line):
                    os.environ["GEMINI_API_KEY"] = line
                    return True
    except OSError:
        pass
    return False


_autoload_gemini_key()


def _load_eval_modules() -> tuple[Any, Any, Any]:
    """Import Eval Lab modules safely so standalone server startup/reload never crashes."""
    try:
        eval_judges = importlib.import_module("studio.eval_judges")
        eval_store = importlib.import_module("studio.eval_store")
        eval_runner = importlib.import_module("studio.eval_runner")
        _maybe_dev_reload(eval_judges, eval_store, eval_runner)
        return eval_judges, eval_store, eval_runner
    except ImportError as exc:
        raise RuntimeError(f"Eval Lab modules are not available: {exc}") from exc


def _get_eval_store() -> Any:
    """Return process-wide singleton EvalStore(RUNS_DIR)."""
    global _EVAL_STORE
    _, eval_store, _ = _load_eval_modules()
    with _EVAL_LOCK:
        if _EVAL_STORE is None:
            _EVAL_STORE = eval_store.EvalStore(RUNS_DIR)
        return _EVAL_STORE


def _get_eval_jobs() -> Any:
    """Return process-wide singleton EvalJobManager(RUNS_DIR)."""
    global _EVAL_JOBS
    _, _, eval_runner = _load_eval_modules()
    with _EVAL_LOCK:
        if _EVAL_JOBS is None:
            _EVAL_JOBS = eval_runner.EvalJobManager(RUNS_DIR)
        return _EVAL_JOBS


def _submit_eval_job(jobs: Any, kind: str, slug: str, fn: Any) -> str:
    """Submit a job via EvalJobManager.submit across both callback and 0-arg conventions."""
    return str(jobs.submit(kind, slug, fn))


def parse_http_byte_range(
    range_header: str | None,
    total_size: int,
) -> tuple[int, int] | str | None:
    """Parse an HTTP RFC 7233 ``Range`` header for a file of ``total_size`` bytes.

    Returns:
      - ``None`` when no Range header is present (or multi-range fallback to 200 OK).
      - ``(start, end)`` inclusive byte offsets for a valid single byte range.
      - ``"invalid"`` when the range is malformed or unsatisfiable (send 416).
    """
    if not range_header:
        return None
    raw = str(range_header).strip()
    if not raw:
        return None
    if not raw.lower().startswith("bytes="):
        return "invalid"
    spec = raw[6:].strip()
    if not spec:
        return "invalid"
    # Multi-range (comma-separated): per RFC 7233 §4.1 server may ignore and return 200
    if "," in spec:
        return None
    if total_size <= 0:
        return "invalid"
    if "-" not in spec:
        return "invalid"
    start_s, end_s = spec.split("-", 1)
    start_s = start_s.strip()
    end_s = end_s.strip()
    try:
        if not start_s:
            # Suffix byte range: bytes=-N (last N bytes)
            if not end_s:
                return "invalid"
            suffix = int(end_s)
            if suffix <= 0:
                return "invalid"
            start = max(0, total_size - suffix)
            end = total_size - 1
            return (start, end)
        start = int(start_s)
        if start < 0 or start >= total_size:
            return "invalid"
        if not end_s:
            end = total_size - 1
        else:
            end = int(end_s)
            if end < start:
                return "invalid"
            end = min(end, total_size - 1)
        return (start, end)
    except ValueError:
        return "invalid"


def _submit_podcast_job(
    *,
    slug: str | None,
    video_path: str | None,
    youtube_url: str | None,
    tts_provider: str,
    voice_a: str,
    voice_b: str,
    force: bool,
) -> str:
    """Launch an async v7 Podcast Video generation job on a daemon thread."""
    job_id = f"pod_{uuid.uuid4().hex[:12]}"
    now_ts = time.time()
    rec: dict[str, Any] = {
        "job_id": job_id,
        "slug": slug or "",
        "status": "queued",
        "pct": 0,
        "stage": "Queued",
        "detail": "Starting Podcast Video pipeline…",
        "created_at": now_ts,
        "started_at": None,
        "finished_at": None,
        "elapsed_s": 0.0,
        "result": None,
        "error": None,
    }
    with _PODCAST_LOCK:
        # H2 fix: deduplicate concurrent jobs targeting the same slug
        if slug:
            for existing_id, existing in _PODCAST_JOBS.items():
                if existing.get("slug") == slug and existing.get("status") in ("queued", "running"):
                    return existing_id
        _PODCAST_JOBS[job_id] = rec
        # Prune oldest completed jobs if map grows large
        if len(_PODCAST_JOBS) > _PODCAST_MAX_JOBS:
            finished_ids = [
                jid
                for jid, j in sorted(_PODCAST_JOBS.items(), key=lambda kv: kv[1].get("created_at", 0.0))
                if j.get("status") in ("done", "error")
            ]
            for jid in finished_ids[: max(0, len(_PODCAST_JOBS) - _PODCAST_MAX_JOBS)]:
                _PODCAST_JOBS.pop(jid, None)

    def _progress_cb(pct: int, stage: str, detail: str = "") -> None:
        with _PODCAST_LOCK:
            job = _PODCAST_JOBS.get(job_id)
            if not job:
                return
            job["pct"] = max(0, min(100, int(pct)))
            job["stage"] = str(stage)
            job["detail"] = str(detail)
            if job.get("started_at"):
                job["elapsed_s"] = round(time.time() - float(job["started_at"]), 1)

    def _worker() -> None:
        t_start = time.time()
        with _PODCAST_LOCK:
            job = _PODCAST_JOBS.get(job_id)
            if job:
                job["status"] = "running"
                job["started_at"] = t_start
        try:
            podcast_pipeline = importlib.import_module("studio.podcast_pipeline")
            _maybe_dev_reload(podcast_pipeline)
            manifest = podcast_pipeline.run_podcast_video_pipeline(
                RUNS_DIR,
                slug=slug or None,
                video_path=video_path or None,
                youtube_url=youtube_url or None,
                tts_provider=tts_provider,
                voice_a=voice_a,
                voice_b=voice_b,
                force=force,
                progress_cb=_progress_cb,
            )
            t_end = time.time()
            with _PODCAST_LOCK:
                job = _PODCAST_JOBS.get(job_id)
                if job:
                    job["status"] = "done"
                    job["pct"] = 100
                    job["stage"] = "Podcast Video ready"
                    job["finished_at"] = t_end
                    job["elapsed_s"] = round(t_end - t_start, 1)
                    if isinstance(manifest, dict) and manifest.get("slug"):
                        job["slug"] = str(manifest["slug"])
                    job["result"] = manifest
        except Exception as exc:  # noqa: BLE001
            t_end = time.time()
            with _PODCAST_LOCK:
                job = _PODCAST_JOBS.get(job_id)
                if job:
                    job["status"] = "error"
                    job["stage"] = "Failed"
                    job["detail"] = str(exc)[:400]
                    job["error"] = str(exc)[:600]
                    job["finished_at"] = t_end
                    job["elapsed_s"] = round(t_end - t_start, 1)

    threading.Thread(target=_worker, name=f"podcast-{job_id}", daemon=True).start()
    return job_id


def _get_podcast_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with _PODCAST_LOCK:
        job = _PODCAST_JOBS.get(job_id)
        if not job:
            return None
        snap = dict(job)
        if snap.get("status") == "running" and snap.get("started_at"):
            snap["elapsed_s"] = round(time.time() - float(snap["started_at"]), 1)
        return snap


def _safe_eval_upload_filename(raw_name: str | None) -> tuple[str, str]:
    """Validate uploaded video filename/extension and build a collision-free safe name."""
    name = Path(unquote(str(raw_name or "")).strip()).name
    if not name or "\x00" in name or name in (".", ".."):
        raise ValueError("valid video filename is required")
    ext = Path(name).suffix.lower()
    if ext not in EVAL_ALLOWED_VIDEO_EXTS:
        allowed = ", ".join(sorted(EVAL_ALLOWED_VIDEO_EXTS))
        raise ValueError(f"unsupported video extension '{ext or '(none)'}'; allowed: {allowed}")
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem).strip("._-")[:48] or "upload"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safe_name = f"{stamp}_{uuid.uuid4().hex[:6]}_{stem}{ext}"
    return safe_name, Path(name).stem


def _parse_content_disposition(header_val: str) -> tuple[str, str | None]:
    """Extract form field name and optional filename from a Content-Disposition header."""
    name_m = re.search(r'\bname="([^"]*)"', header_val)
    file_m = re.search(r'\bfilename="([^"]*)"', header_val)
    return (name_m.group(1) if name_m else ""), (file_m.group(1) if file_m else None)


def _stream_multipart_upload(
    rfile: Any,
    content_length: int,
    boundary: bytes,
    uploads_dir: Path,
) -> tuple[Path, str, str]:
    """Stream multipart/form-data upload in fixed chunks without buffering video bytes in RAM."""
    remaining = content_length
    buf = b""
    chunk_size = 1 << 20

    def _fill(min_bytes: int = 1) -> bool:
        nonlocal remaining, buf
        while len(buf) < min_bytes and remaining > 0:
            to_read = min(chunk_size, remaining)
            data = rfile.read(to_read)
            if not data:
                remaining = 0
                return False
            remaining -= len(data)
            buf += data
        return len(buf) >= min_bytes

    first_boundary = b"--" + boundary
    _fill(len(first_boundary) + 4)
    start_idx = buf.find(first_boundary)
    if start_idx < 0:
        raise ValueError("malformed multipart upload: missing initial boundary")
    buf = buf[start_idx + len(first_boundary) :]
    if buf.startswith(b"--"):
        raise ValueError("empty multipart upload")
    if buf.startswith(b"\r\n"):
        buf = buf[2:]
    elif buf.startswith(b"\n"):
        buf = buf[1:]

    delim = b"\r\n--" + boundary
    keep_tail = len(delim)
    dest_path: Path | None = None
    fields: dict[str, str] = {}
    orig_stem = "upload"

    try:
        while True:
            while b"\r\n\r\n" not in buf:
                if len(buf) > 65536:
                    raise ValueError("multipart part headers too large")
                if not _fill(len(buf) + 1):
                    raise ValueError("unexpected EOF in multipart headers")
            hdr_raw, buf = buf.split(b"\r\n\r\n", 1)
            hdr_lines = hdr_raw.decode("utf-8", errors="replace").split("\r\n")
            disp = ""
            for line in hdr_lines:
                if line.lower().startswith("content-disposition:"):
                    disp = line.split(":", 1)[1].strip()
                    break
            field_name, raw_filename = _parse_content_disposition(disp)

            if raw_filename is not None and raw_filename != "":
                if dest_path is not None:
                    raise ValueError("only one video file may be uploaded per request")
                safe_name, orig_stem = _safe_eval_upload_filename(raw_filename)
                uploads_dir.mkdir(parents=True, exist_ok=True)
                dest_path = uploads_dir / safe_name
                written = 0
                with dest_path.open("wb") as out:
                    while True:
                        idx = buf.find(delim)
                        if idx >= 0:
                            if idx > 0:
                                out.write(buf[:idx])
                                written += idx
                            buf = buf[idx + len(delim) :]
                            break
                        if len(buf) > keep_tail:
                            flush_len = len(buf) - keep_tail
                            out.write(buf[:flush_len])
                            written += flush_len
                            buf = buf[flush_len:]
                        if not _fill(len(buf) + 1):
                            raise ValueError("unexpected EOF inside uploaded video part")
                if written <= 0:
                    raise ValueError("uploaded video file is empty")
            else:
                val_buf = bytearray()
                while True:
                    idx = buf.find(delim)
                    if idx >= 0:
                        if idx > 0:
                            val_buf.extend(buf[:idx])
                        buf = buf[idx + len(delim) :]
                        break
                    if len(buf) > keep_tail:
                        flush_len = len(buf) - keep_tail
                        val_buf.extend(buf[:flush_len])
                        buf = buf[flush_len:]
                    if len(val_buf) > 65536:
                        raise ValueError("form field exceeds 64 KB limit")
                    if not _fill(len(buf) + 1):
                        raise ValueError("unexpected EOF inside multipart field")
                if field_name:
                    fields[field_name] = val_buf.decode("utf-8", errors="replace").strip()

            _fill(2)
            if buf.startswith(b"--"):
                break
            if buf.startswith(b"\r\n"):
                buf = buf[2:]
            elif buf.startswith(b"\n"):
                buf = buf[1:]
            else:
                break

        if dest_path is None or not dest_path.is_file():
            raise ValueError("no video file found in multipart upload")
        genre = (fields.get("genre") or "General")[:120]
        title = (fields.get("title") or orig_stem)[:160]
        return dest_path, genre, title
    except Exception:
        if dest_path is not None:
            dest_path.unlink(missing_ok=True)
        raise


def _stream_eval_upload(handler: BaseHTTPRequestHandler, runs_dir: Path) -> tuple[Path, str, str]:
    """Stream raw binary (X-Filename) or multipart/form-data video upload to runs/_eval/uploads/."""
    try:
        total = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        raise ValueError("invalid Content-Length header") from None
    if total <= 0:
        raise ValueError("request body is empty")
    if total > EVAL_UPLOAD_MAX_BYTES:
        raise ValueError("uploaded video exceeds 2 GB maximum size")

    uploads_dir = runs_dir / "_eval" / "uploads"
    ctype = str(handler.headers.get("Content-Type") or "")
    if "multipart/form-data" in ctype.lower():
        m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', ctype, re.IGNORECASE)
        boundary_str = (m.group(1) or m.group(2)) if m else ""
        if not boundary_str:
            raise ValueError("missing multipart boundary")
        return _stream_multipart_upload(handler.rfile, total, boundary_str.encode("latin-1"), uploads_dir)

    raw_name = handler.headers.get("X-Filename")
    safe_name, orig_stem = _safe_eval_upload_filename(raw_name)
    genre = unquote(str(handler.headers.get("X-Genre") or "General")).strip()[:120] or "General"
    title = unquote(str(handler.headers.get("X-Title") or "")).strip()[:160] or orig_stem

    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest_path = uploads_dir / safe_name
    remaining = total
    written = 0
    try:
        with dest_path.open("wb") as out:
            while remaining > 0:
                chunk = handler.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError("unexpected EOF while streaming video upload")
                out.write(chunk)
                written += len(chunk)
                remaining -= len(chunk)
        if written <= 0:
            raise ValueError("uploaded video file is empty")
        return dest_path, genre, title
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise


def find_claude_cli() -> Path | None:
    if CLAUDE_CLI_DEFAULT.is_file() and os.access(CLAUDE_CLI_DEFAULT, os.X_OK):
        return CLAUDE_CLI_DEFAULT
    found = shutil.which("claude")
    return Path(found) if found else None


def _extract_json_obj(raw_text: str) -> dict:
    """Extract the first valid JSON object even if terminal control sequences appear around it."""
    txt = (raw_text or "").strip()
    if not txt:
        return {}
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def claude_cli_info(force: bool = False) -> dict:
    """Check Claude Code CLI auth state (short 15s cache for /api/health)."""
    now_s = time.time()
    with _CLI_CACHE_LOCK:
        if not force and _CLI_CACHE["info"] is not None and (now_s - float(_CLI_CACHE["ts"])) < 15.0:
            return dict(_CLI_CACHE["info"])  # type: ignore[arg-type]

    cli = find_claude_cli()
    if not cli:
        info = {"available": False, "path": None, "logged_in": False, "auth_method": "missing"}
        with _CLI_CACHE_LOCK:
            _CLI_CACHE.update(ts=now_s, info=info)
        return dict(info)

    try:
        r = subprocess.run(
            [str(cli), "auth", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        data = _extract_json_obj(r.stdout) or _extract_json_obj(r.stderr)
        logged_in = bool(data.get("loggedIn"))
        info = {
            "available": True,
            "path": str(cli),
            "logged_in": logged_in,
            "auth_method": str(data.get("authMethod") or ("cli" if logged_in else "none")),
        }
    except Exception as e:  # noqa: BLE001
        info = {"available": True, "path": str(cli), "logged_in": False, "auth_method": f"error: {str(e)[:80]}"}

    with _CLI_CACHE_LOCK:
        _CLI_CACHE.update(ts=now_s, info=info)
    return dict(info)


def claude_sdk_ready() -> bool:
    if not has_mod("anthropic"):
        return False
    return bool(load_key() or (Path.home() / ".config" / "anthropic").is_dir())


def claude_mode() -> str:
    """Return active LLM harness mode."""
    from studio.claude_sdk_engine import claude_sdk_status

    st = claude_sdk_status()
    return st["mode"] if st["ready"] else ""


def claude_status() -> bool:
    return bool(claude_mode())


def ytdlp_cmd() -> list[str] | None:
    if has_mod("yt_dlp"):
        return [sys.executable, "-m", "yt_dlp"]
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    return None


def run_job(jid: str, url: str) -> None:
    def _upd(**kw: Any) -> None:
        with LOCK:
            job = JOBS.get(jid)
            if job is not None:
                job.update(**kw)

    out = WORK / jid
    out.mkdir(parents=True, exist_ok=True)
    yt = ytdlp_cmd()
    if not yt:
        _upd(state="error", error="yt-dlp is missing")
        return
    cmd = [
        *yt, "--no-playlist", "--newline", "--no-simulate", "--no-warnings",
        "-f", FORMAT, "--merge-output-format", "mp4",
        "--postprocessor-args", "ffmpeg:-movflags +faststart",
        "--print", "before_dl:TITLE %(title)s",
        "--progress-template", "download:PROG %(progress._percent_str)s %(progress._speed_str)s",
        "-o", str(out / "video.%(ext)s"), "--", url,
    ]
    p: subprocess.Popen[str] | None = None
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail: list[str] = []
        part = 0
        last_pct = 0.0
        assert p.stdout is not None
        for line in p.stdout:
            line = line.strip()
            if line.startswith("TITLE "):
                _upd(title=line[6:])
            elif m := PROG.match(line):
                pct = _safe_float(m.group(1), last_pct)
                if pct < last_pct - 50:
                    part += 1
                last_pct = pct
                _upd(_last=pct, pct=min(99.0, (part * 100 + pct) / 2), speed=m.group(2).strip())
            elif line:
                tail = (tail + [line])[-8:]
                if "Merger" in line or "ffmpeg" in line.lower():
                    _upd(stage="merging video + audio")
        p.wait()
        files = sorted(out.glob("video.*"), key=lambda f: f.stat().st_size, reverse=True)
        mp4 = next((f for f in files if f.suffix == ".mp4"), None)
        if p.returncode != 0 or not mp4:
            raise RuntimeError("\n".join(tail[-3:]) or f"yt-dlp exited with code {p.returncode}")
        _upd(state="done", pct=100.0, path=str(mp4), size=mp4.stat().st_size)
    except Exception as e:  # noqa: BLE001
        if p is not None and p.poll() is None:
            try:
                p.kill()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        _upd(state="error", error=str(e)[:600])


# ---------- On-frame OCR + Face Detection (Apple Vision) ----------
def tool_binary(src: Path) -> Path | None:
    """Use prebuilt binary in bin/ if up-to-date with source, otherwise compile Swift utility once."""
    prebuilt = PREBUILT_BIN_DIR / src.stem
    if prebuilt.is_file() and os.access(prebuilt, os.X_OK):
        if not src.is_file() or prebuilt.stat().st_mtime >= src.stat().st_mtime:
            return prebuilt
    exe = TOOLS_DIR / src.stem
    with TOOL_LOCK:
        if not src.is_file():
            return None
        if exe.is_file() and exe.stat().st_mtime >= src.stat().st_mtime:
            return exe
        if not shutil.which("swiftc"):
            return prebuilt if (prebuilt.is_file() and os.access(prebuilt, os.X_OK)) else None
        TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        lib = ["-parse-as-library"] if "@main" in src.read_text() else []
        r = subprocess.run(["swiftc", "-O", *lib, str(src), "-o", str(exe)], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print(f"{src.name}: compilation failed:\n" + r.stderr[-1500:], file=sys.stderr)
            return None
        return exe


def tool_possible(src: Path) -> bool:
    prebuilt = PREBUILT_BIN_DIR / src.stem
    if prebuilt.is_file() and os.access(prebuilt, os.X_OK):
        return True
    return src.is_file() and ((TOOLS_DIR / src.stem).is_file() or bool(shutil.which("swiftc")))


def _normalize_ocr_line(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    txt = str(raw.get("t") or "").strip()
    if not txt:
        return None
    return {
        "t": txt,
        "x": round(_safe_float(raw.get("x"), 0.0), 4),
        "y": round(_safe_float(raw.get("y"), 0.0), 4),
        "w": round(_safe_float(raw.get("w"), 1.0), 4),
        "h": round(_safe_float(raw.get("h"), 0.04), 4),
        "conf": round(_safe_float(raw.get("conf"), 0.8), 4),
    }


def _normalize_face_box(raw: Any) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    if not all(k in raw and raw[k] is not None for k in ("x", "y", "w", "h")):
        return None
    try:
        x = round(float(raw["x"]), 4)
        y = round(float(raw["y"]), 4)
        w = round(float(raw["w"]), 4)
        h = round(float(raw["h"]), 4)
    except (KeyError, TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return {"x": x, "y": y, "w": w, "h": h}


def run_ocr_full(blobs: list[bytes], level: str = "fast") -> tuple[list[list[dict]], list[list[dict]]]:
    """Run Apple Vision OCR + face detection on JPEG blobs. Returns (lines_per_image, faces_per_image)."""
    effective_level = "accurate" if (level == "accurate" and len(blobs) <= OCR_ACCURATE_MAX_IMAGES) else "fast"
    exe = tool_binary(OCR_SRC)
    if not exe:
        raise RuntimeError("OCR unavailable: missing cadru_ocr.swift or swiftc (xcode-select --install)")
    d = Path(tempfile.mkdtemp(prefix="ocr_", dir=WORK))
    try:
        for i, b in enumerate(blobs):
            (d / f"{i:03d}.jpg").write_bytes(b)
        r = subprocess.run([str(exe), str(d), effective_level], capture_output=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError("OCR failed: " + r.stderr.decode(errors="replace")[-300:])
        res = json.loads(r.stdout or b"{}")
        if not isinstance(res, dict):
            res = {}
        lines_out: list[list[dict]] = []
        faces_out: list[list[dict]] = []
        for i in range(len(blobs)):
            entry = res.get(f"{i:03d}.jpg")
            if isinstance(entry, dict):
                raw_lines = entry.get("lines") or []
                raw_faces = entry.get("faces") or []
            elif isinstance(entry, list):
                # Backwards-compat with older binary output
                raw_lines = entry
                raw_faces = []
            else:
                raw_lines, raw_faces = [], []
            lines_out.append([x for x in (_normalize_ocr_line(ln) for ln in raw_lines) if x is not None])
            faces_out.append([x for x in (_normalize_face_box(fb) for fb in raw_faces) if x is not None])
        return lines_out, faces_out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_ocr(blobs: list[bytes], level: str = "fast") -> list[list[dict]]:
    """Backwards-compatible OCR helper returning lines per image."""
    lines_out, _ = run_ocr_full(blobs, level=level)
    return lines_out


# ---------- Local Transcription (MLX / Neural Engine) + Audio RMS Peaks + Disk Cache ----------
SR = 16000
PARAKEET_IDS = [
    m for m in (os.environ.get("CADRU_EN_MODEL"), "pisar/parakeet-ultra-mlx", "mlx-community/parakeet-tdt-0.6b-v2") if m
]
WHISPER_ID = os.environ.get("CADRU_RO_MODEL") or (
    "mlx-community/whisper-large-v3-mlx" if "--heavy-ro" in sys.argv else "mlx-community/whisper-large-v3-turbo"
)
APPLE_LOCALE = {"en": "en-US", "ro": "ro-RO", "fr": "fr-FR", "de": "de-DE", "es": "es-ES", "it": "it-IT", "auto": "en-US"}
CACHE_DIR = TOOLS_DIR / "asr_cache"
MLX_LOCK = threading.Lock()
MLX: dict[str, Any] = {"parakeet": None, "parakeet_id": PARAKEET_IDS[0], "whisper_warm": False, "status": "", "metal_ok": None}


def model_name(repo: str) -> str:
    r = repo.lower()
    if "ultra" in r:
        return "Parakeet Ultra"
    if "parakeet" in r:
        return "Parakeet " + ("v3" if "v3" in r else "v2" if "v2" in r else "")
    if "turbo" in r:
        return "Whisper large-v3-turbo"
    return "Whisper large-v3" if "large-v3" in r else repo.split("/")[-1]


def has_mod(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def mlx_metal_available() -> bool:
    """Check once whether Metal/MLX can be initialized in this session."""
    if MLX["metal_ok"] is not None:
        return bool(MLX["metal_ok"])
    if not (has_mod("mlx") or has_mod("parakeet_mlx") or has_mod("mlx_whisper")):
        MLX["metal_ok"] = False
        return False
    try:
        import mlx.core as mx  # noqa: F401
        MLX["metal_ok"] = True
    except Exception:  # noqa: BLE001
        MLX["metal_ok"] = False
    return bool(MLX["metal_ok"])


def release_mlx_gpu_cache() -> None:
    """Release MLX GPU cache and unified memory after transcription."""
    gc.collect()
    if MLX.get("metal_ok"):
        try:
            import mlx.core as mx
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:  # noqa: BLE001
            pass
    gc.collect()


def mlx_engine(lang: str) -> str:
    if not mlx_metal_available():
        return ""
    if lang in ("en", "auto") and has_mod("parakeet_mlx"):
        return "parakeet"
    if has_mod("mlx_whisper"):
        return "whisper"
    return ""


def asr_cache_key(video: Path, lang: str) -> str:
    """Fast on-disk cache key: (video_size, first_64kb_sha256, lang) -> < 1 ms."""
    st = video.stat()
    with video.open("rb") as f:
        first_64k = hashlib.sha256(f.read(65536)).hexdigest()
    return hashlib.sha256(f"{st.st_size}|{first_64k}|{lang}".encode()).hexdigest()


def load_asr_cache(video: Path, lang: str) -> dict | None:
    try:
        hit = CACHE_DIR / f"{asr_cache_key(video, lang)}.json"
        if hit.is_file():
            data = json.loads(hit.read_text())
            if isinstance(data, dict) and "segments" in data and "dur" in data:
                return data
    except (OSError, ValueError, KeyError):
        pass
    return None


def save_asr_cache(
    video: Path,
    lang: str,
    dur: float,
    engine: str,
    segments: list[dict],
    audio_peaks: list[dict] | None = None,
) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        hit = CACHE_DIR / f"{asr_cache_key(video, lang)}.json"
        atomic_write_json(
            hit,
            {
                "dur": dur,
                "engine": engine,
                "segments": segments,
                "audio_peaks": audio_peaks or [],
            },
        )
    except OSError:
        pass


def get_parakeet():
    if MLX["parakeet"] is None:
        from parakeet_mlx import from_pretrained
        last = None
        for repo in PARAKEET_IDS:
            try:
                MLX["parakeet"], MLX["parakeet_id"] = from_pretrained(repo), repo
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"Warning: MLX failed to load {repo} ({str(e)[:160]}), trying next", file=sys.stderr)
        if MLX["parakeet"] is None:
            raise RuntimeError(f"no Parakeet model could be loaded: {last}")
    return MLX["parakeet"]


def parakeet_run(model, audio):
    import mlx.core as mx
    from parakeet_mlx.audio import get_logmel
    res = model.generate(get_logmel(mx.array(audio), model.preprocessor_config))[0]
    return [(s.start, s.end, s.text.strip()) for s in res.sentences if s.text.strip()]


def whisper_run(audio, language, prompt=None):
    import mlx_whisper
    r = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=WHISPER_ID,
        language=language,
        initial_prompt=prompt,
        condition_on_previous_text=True,
        verbose=None,
    )
    return r, [(float(x["start"]), float(x["end"]), x["text"].strip()) for x in r.get("segments", []) if x["text"].strip()]


def detect_spoken_lang_fast(audio, wins: list[tuple[int, int]]) -> str:
    """Detect spoken language on a short 10s voiced slice so English auto-routes to Parakeet/ANE."""
    if not wins:
        return "en"
    a0, b0 = wins[0]
    slice_10s = audio[a0 : min(b0, a0 + 10 * SR)]
    if mlx_metal_available() and has_mod("mlx_whisper"):
        try:
            import mlx_whisper
            with MLX_LOCK:
                r = mlx_whisper.transcribe(
                    slice_10s,
                    path_or_hf_repo=WHISPER_ID,
                    language=None,
                    condition_on_previous_text=False,
                    verbose=None,
                )
            det = str(r.get("language") or "en").lower()[:2]
            return det or "en"
        except Exception:  # noqa: BLE001
            return "en"
    return "en"


def preload() -> None:
    """Warm up MLX models on startup and release intermediate Metal cache."""
    if not mlx_metal_available():
        return
    import numpy as np
    silence = np.zeros(SR, dtype=np.float32)
    try:
        for name, ok, fn in (
            ("Parakeet (English)", has_mod("parakeet_mlx"), lambda: parakeet_run(get_parakeet(), silence)),
            (model_name(WHISPER_ID) + " (multilingual)", has_mod("mlx_whisper"), lambda: whisper_run(silence, "en")),
        ):
            if not ok:
                continue
            t0 = time.time()
            MLX["status"] = f"loading {name}"
            try:
                with MLX_LOCK:
                    fn()
                if "Whisper" in name:
                    MLX["whisper_warm"] = True
                shown = model_name(MLX["parakeet_id"]) + " (English)" if name.startswith("Parakeet") else name
                print(f"MLX ready: {shown} warmed in {time.time() - t0:.1f}s")
            except Exception as e:  # noqa: BLE001
                print(f"Warning: MLX could not load {name}: {str(e)[:300]}", file=sys.stderr)
    finally:
        MLX["status"] = ""
        release_mlx_gpu_cache()


def read_audio(video: Path, sample_rate: int = SR):
    import numpy as np
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"],
        capture_output=True,
        timeout=1800,
    )
    if r.returncode != 0:
        raise RuntimeError("failed to extract audio: " + r.stderr.decode(errors="replace")[-200:])
    return np.frombuffer(r.stdout, dtype=np.float32)


def compute_audio_peaks(audio, sample_rate: int = SR, max_items: int = 1200) -> list[dict[str, Any]]:
    """Compute a 1 Hz RMS envelope from already-decoded mono float32 PCM (zero extra ffmpeg decode).

    Returns list of {"t_s": float, "z_rms": float, "kind": "peak" | "pause"} conforming to SessionV2.
    """
    import numpy as np

    if audio is None or len(audio) < sample_rate:
        return []
    n_sec = int(len(audio) // sample_rate)
    if n_sec <= 0:
        return []

    frames = audio[: n_sec * sample_rate].reshape(n_sec, sample_rate)
    rms_1hz = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    mean_r = float(np.mean(rms_1hz))
    std_r = float(np.std(rms_1hz))
    p95 = float(np.quantile(rms_1hz, 0.95)) if n_sec else 0.0
    quiet_floor = max(0.002, 0.12 * p95)

    peaks: list[dict[str, Any]] = []
    pauses: list[dict[str, Any]] = []
    in_pause = False

    for sec in range(n_sec):
        val = float(rms_1hz[sec])
        z = (val - mean_r) / std_r if std_r > 1e-9 else 0.0
        if z >= 1.0:
            peaks.append({"t_s": float(sec), "z_rms": round(z, 3), "kind": "peak"})
            in_pause = False
        elif val <= quiet_floor or z <= -0.9:
            # Emit start of each pause segment (or periodic markers every 10s) to keep 3h payloads compact
            if not in_pause or (sec % 10 == 0):
                pauses.append({"t_s": float(sec), "z_rms": round(z, 3), "kind": "pause"})
            in_pause = True
        else:
            in_pause = False

    # Keep all top excitement peaks first if total exceeds max_items
    if len(peaks) + len(pauses) > max_items:
        peak_budget = min(len(peaks), int(max_items * 0.7))
        peaks_kept = sorted(
            sorted(peaks, key=lambda x: x["z_rms"], reverse=True)[:peak_budget],
            key=lambda x: x["t_s"],
        )
        pause_budget = max(0, max_items - len(peaks_kept))
        if len(pauses) > pause_budget and pause_budget > 0:
            step = max(1, len(pauses) // pause_budget)
            pauses_kept = pauses[::step][:pause_budget]
        else:
            pauses_kept = pauses[:pause_budget]
        combined = peaks_kept + pauses_kept
    else:
        combined = peaks + pauses

    combined.sort(key=lambda x: x["t_s"])
    return combined


def cut_windows(audio, max_s: float = 120.0, min_s: float = 60.0):
    import numpy as np
    hop = SR // 50
    n = len(audio) // hop
    if n == 0:
        return []
    rms = np.sqrt((audio[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    smooth = np.convolve(rms, np.ones(15) / 15, mode="same")
    p95 = float(np.quantile(rms, 0.95)) if n else 0.0
    out, a = [], 0
    while a < n:
        b = min(n, a + int(max_s * 50))
        if b < n:
            lo = a + int(min_s * 50)
            b = lo + int(np.argmin(smooth[lo:b])) if b > lo else b
        seg = rms[a:b]
        loud = float(np.quantile(seg, 0.9)) if len(seg) else 0.0
        if loud >= max(0.0015, 0.08 * p95):
            out.append((a * hop, len(audio) if b >= n else b * hop))
        a = b
    return out


def _asr_set(job: dict[str, Any], **kw: Any) -> None:
    with ASR_LOCK:
        job.update(**kw)


def _asr_append_segments(job: dict[str, Any], segs: list[dict[str, Any]]) -> None:
    if not segs:
        return
    with ASR_LOCK:
        job["segments"].extend(segs)


def run_mlx(job: dict, video: Path, lang: str) -> bool:
    """Transcribe with Parakeet Ultra (EN) or Whisper large-v3-turbo; returns False to delegate to Apple NE."""
    t0 = time.time()
    _asr_set(job, status="extracting audio")
    audio = read_audio(video)
    _asr_set(job, dur=len(audio) / SR)
    # Compute 1 Hz audio RMS peaks directly from already-decoded PCM (zero extra ffmpeg decode)
    try:
        _asr_set(job, audio_peaks=compute_audio_peaks(audio, sample_rate=SR))
    except Exception:  # noqa: BLE001
        _asr_set(job, audio_peaks=[])
    wins = cut_windows(audio)

    resolved_lang = detect_spoken_lang_fast(audio, wins) if lang == "auto" else lang
    if resolved_lang == "en" and has_mod("parakeet_mlx"):
        engine = "parakeet"
    elif resolved_lang == "en" and tool_possible(ASR_SRC):
        del audio
        release_mlx_gpu_cache()
        return False
    elif has_mod("mlx_whisper"):
        engine = "whisper"
    else:
        del audio
        release_mlx_gpu_cache()
        return False

    try:
        if engine == "parakeet":
            with MLX_LOCK:
                get_parakeet()
        label = model_name(MLX["parakeet_id"] if engine == "parakeet" else WHISPER_ID) + f" · MLX ({resolved_lang})"
        _asr_set(job, engine=label)
        if MLX["status"]:
            _asr_set(job, status=MLX["status"] + " (first run after startup)")
        with MLX_LOCK:
            _asr_set(job, status="")
            prev = ""
            model = get_parakeet() if engine == "parakeet" else None
            for a, b in wins:
                piece, off = audio[a:b], a / SR
                if engine == "parakeet":
                    segs = parakeet_run(model, piece)
                else:
                    _, segs = whisper_run(piece, resolved_lang, prev[-220:] or None)
                batch = []
                for s0, s1, txt in segs:
                    batch.append(
                        {"t": round(off + s0, 2), "end": round(off + min(s1, (b - a) / SR), 2), "text": txt}
                    )
                    prev += " " + txt
                _asr_append_segments(job, batch)
        sec = time.time() - t0
        dur_val = _safe_float(job.get("dur"), 0.0)
        print(
            f"ASR {label}: {dur_val:.0f}s audio in {sec:.1f}s ({dur_val / max(sec, .01):.0f}x realtime)"
        )
        return True
    finally:
        del audio
        release_mlx_gpu_cache()


def run_asr(aid: str, video: Path, lang: str, owned: bool) -> None:
    with ASR_LOCK:
        job = ASR_JOBS.get(aid)
    if job is None:
        if owned:
            video.unlink(missing_ok=True)
        return
    try:
        # 1. Instant on-disk cache lookup (< 0.1s)
        cached = load_asr_cache(video, lang)
        if cached is not None:
            peaks = cached.get("audio_peaks") or []
            if not peaks and has_mod("numpy"):
                # Populate audio_peaks once for legacy cache entries
                try:
                    pcm_4k = read_audio(video, sample_rate=4000)
                    peaks = compute_audio_peaks(pcm_4k, sample_rate=4000)
                    save_asr_cache(video, lang, float(cached["dur"]), str(cached.get("engine", "ASR")), cached["segments"], peaks)
                except Exception:  # noqa: BLE001
                    peaks = []
            with ASR_LOCK:
                job["segments"].extend(cached["segments"])
                job.update(
                    dur=cached["dur"],
                    engine=str(cached.get("engine", "ASR")) + " · cached",
                    cached=True,
                    audio_peaks=peaks,
                    state="done",
                )
            return

        # 2. Fast MLX routing (Parakeet / Whisper-turbo) when Metal is available
        if mlx_metal_available() and (has_mod("parakeet_mlx") or has_mod("mlx_whisper")):
            try:
                handled = run_mlx(job, video, lang)
                if handled:
                    with ASR_LOCK:
                        job["state"] = "done"
                        dur_val = float(job["dur"])
                        eng_val = str(job["engine"])
                        segs_copy = list(job["segments"])
                        peaks_copy = list(job.get("audio_peaks") or [])
                    save_asr_cache(video, lang, dur_val, eng_val, segs_copy, peaks_copy)
                    return
            except Exception as e:  # noqa: BLE001
                print(f"Warning: MLX failed ({str(e)[:300]}) — falling back to Apple Neural Engine", file=sys.stderr)
                with ASR_LOCK:
                    has_segs = bool(job["segments"])
                if has_segs:
                    _asr_set(job, state="error", error="MLX stopped mid-transcription: " + str(e)[:200], code="failed")
                    return

        # 3. Apple Neural Engine (~60x realtime on macOS) + shared disk cache
        run_apple(job, video, APPLE_LOCALE.get(lang, lang), orig_lang=lang)
    except Exception as e:  # noqa: BLE001
        _asr_set(job, state="error", error=str(e)[:400], code="failed")
    finally:
        if owned:
            video.unlink(missing_ok=True)
        release_mlx_gpu_cache()


# ---------- macOS Apple Neural Engine ASR (parallelized for long videos) ----------
def _probe_dur(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def run_apple(job: dict, video: Path, locale: str, orig_lang: str = "en") -> None:
    _asr_set(job, engine="Apple · Neural Engine")
    d = Path(tempfile.mkdtemp(prefix="asr_", dir=WORK))
    p: subprocess.Popen[str] | None = None
    try:
        exe = tool_binary(ASR_SRC)
        if not exe:
            raise RuntimeError("Apple speech recognition unavailable (missing cadru_asr.swift or swiftc)")
        dur = _probe_dur(video)
        if dur > 0:
            _asr_set(job, dur=dur)

        audio = d / "audio.m4a"
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-c:a", "copy", str(audio)],
            capture_output=True,
            timeout=300,
        )
        if r.returncode != 0:
            audio = d / "audio.wav"
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(audio)],
                capture_output=True,
                timeout=900,
            )
            if r.returncode != 0:
                raise RuntimeError("failed to extract audio: " + r.stderr.decode(errors="replace")[-200:])

        if dur <= 0:
            dur = _probe_dur(audio)
            _asr_set(job, dur=dur)

        # Populate audio_peaks if not already computed by run_mlx
        with ASR_LOCK:
            has_peaks = bool(job.get("audio_peaks"))
        if not has_peaks and has_mod("numpy"):
            try:
                pcm_4k = read_audio(audio, sample_rate=4000)
                _asr_set(job, audio_peaks=compute_audio_peaks(pcm_4k, sample_rate=4000))
            except Exception:  # noqa: BLE001
                _asr_set(job, audio_peaks=[])

        # Parallelize > 5 min clips across 4 Neural Engine workers (~120x realtime)
        if dur > 300.0:
            _asr_set(job, engine="Apple · Neural Engine ×4")
            chunk_s = 600
            chunks_dir = d / "chunks"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            ext = audio.suffix
            subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-y", "-i", str(audio),
                    "-f", "segment", "-segment_time", str(chunk_s), "-c", "copy",
                    str(chunks_dir / f"c_%03d{ext}"),
                ],
                capture_output=True,
                timeout=300,
            )
            cfiles = sorted(chunks_dir.glob(f"c_*{ext}"))
            if len(cfiles) >= 2:
                offsets: list[float] = []
                acc = 0.0
                for cf in cfiles:
                    offsets.append(acc)
                    cd = _probe_dur(cf)
                    acc += cd if cd > 0 else float(chunk_s)

                def _run_chunk(idx_cf: tuple[int, Path]) -> tuple[int, list[dict]]:
                    ci, cf = idx_cf
                    off = offsets[ci]
                    pr = subprocess.run([str(exe), str(cf), locale], capture_output=True, text=True, timeout=600)
                    segs = []
                    for ln in (pr.stdout or "").splitlines():
                        try:
                            m = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(m, dict) and "text" in m and str(m["text"]).strip():
                            segs.append({
                                "t": round(off + _safe_float(m.get("t")), 2),
                                "end": round(off + _safe_float(m.get("end")), 2),
                                "text": str(m["text"]).strip(),
                            })
                    return ci, segs

                results: dict[int, list[dict]] = {}
                next_emit = 0
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futs = {pool.submit(_run_chunk, (i, cf)): i for i, cf in enumerate(cfiles)}
                    for fut in as_completed(futs):
                        ci, segs = fut.result()
                        results[ci] = segs
                        while next_emit in results:
                            _asr_append_segments(job, results.pop(next_emit))
                            next_emit += 1
                        _asr_set(job, status=f"Neural Engine ×4: {next_emit}/{len(cfiles)} chunks done")
                with ASR_LOCK:
                    job["state"] = "done"
                    dur_val = float(job["dur"])
                    eng_val = str(job["engine"])
                    segs_copy = list(job["segments"])
                    peaks_copy = list(job.get("audio_peaks") or [])
                save_asr_cache(video, orig_lang, dur_val, eng_val, segs_copy, peaks_copy)
                return

        p = subprocess.Popen([str(exe), str(audio), locale], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        assert p.stdout is not None and p.stderr is not None
        for line in p.stdout:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(m, dict):
                continue
            if "text" in m:
                _asr_append_segments(job, [{"t": _safe_float(m.get("t")), "end": _safe_float(m.get("end")), "text": str(m.get("text") or "")}])
            elif "dur" in m:
                _asr_set(job, dur=_safe_float(m.get("dur")))
            elif "status" in m:
                _asr_set(job, status=str(m.get("status") or ""))
            elif "error" in m:
                _asr_set(job, state="error", error=str(m.get("error") or "ASR error"), code=str(m.get("code") or "failed"))
        p.wait()
        with ASR_LOCK:
            cur_state = job.get("state")
        if cur_state != "error":
            if p.returncode != 0:
                _asr_set(job, state="error", error=(p.stderr.read() or f"exit code {p.returncode}")[-300:], code="failed")
            else:
                with ASR_LOCK:
                    job["state"] = "done"
                    dur_val = float(job["dur"])
                    eng_val = str(job["engine"])
                    segs_copy = list(job["segments"])
                    peaks_copy = list(job.get("audio_peaks") or [])
                save_asr_cache(video, orig_lang, dur_val, eng_val, segs_copy, peaks_copy)
    except Exception as e:  # noqa: BLE001
        if p is not None and p.poll() is None:
            try:
                p.kill()
                p.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        _asr_set(job, state="error", error=str(e)[:400], code="failed")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------- Claude (Anthropic SDK + CLI fallback) ----------
def _run_claude_cli(req: dict, images: list, prompt: str, schema: dict) -> dict:
    cli_info = claude_cli_info(force=True)
    if not cli_info.get("available") or not cli_info.get("path"):
        raise RuntimeError("Claude CLI is missing (/Users/mihai/.local/bin/claude) and ANTHROPIC_API_KEY is not set")
    if not cli_info.get("logged_in"):
        raise RuntimeError(
            "Claude is not authenticated: set ANTHROPIC_API_KEY or run `/Users/mihai/.local/bin/claude auth login`."
        )

    cli_path = str(cli_info["path"])
    system = str(req.get("system") or "").strip()
    effort = req.get("effort") if req.get("effort") in ("low", "medium", "high") else "medium"

    d = Path(tempfile.mkdtemp(prefix="claude_cli_", dir=WORK))
    t0 = time.time()
    try:
        cmd = [
            cli_path,
            "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(schema),
            "--effort", effort,
            "--no-session-persistence",
        ]
        if system:
            cmd.extend(["--system-prompt", system])

        full_prompt = prompt
        if images:
            sheet_lines = []
            for i, b64 in enumerate(images):
                img_path = d / f"contact_sheet_{i + 1:02d}.jpg"
                img_path.write_bytes(base64.b64decode(str(b64)))
                sheet_lines.append(f"- Contact sheet {i + 1}/{len(images)}: {img_path}")
            cmd.extend(["--add-dir", str(d), "--tools", "Read", "--permission-mode", "bypassPermissions"])
            full_prompt = (
                "Inspect these contact sheet image files first using Read:\n"
                + "\n".join(sheet_lines)
                + "\n\n"
                + prompt
            )
        else:
            cmd.extend(["--tools", ""])

        r = subprocess.run(cmd, input=full_prompt, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            err_tail = (r.stderr or r.stdout or "").strip()[-350:]
            raise RuntimeError(f"Claude CLI exited with code {r.returncode}: {err_tail}")

        payload = _extract_json_obj(r.stdout)
        if payload.get("is_error"):
            raise RuntimeError("Claude CLI error: " + str(payload.get("result") or payload)[:300])

        structured = payload.get("structured_output")
        if structured is None:
            raw_res = payload.get("result")
            if isinstance(raw_res, dict):
                structured = raw_res
            elif isinstance(raw_res, str):
                structured = _extract_json_obj(raw_res) or json.loads(raw_res)
            else:
                structured = payload

        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        return {
            "result": structured,
            "model": str(payload.get("model") or "claude-code-cli"),
            "seconds": round(time.time() - t0, 1),
            "usage": {
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
            },
        }
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_claude(req: dict) -> dict:
    import studio.claude_sdk_engine
    _maybe_dev_reload(studio.claude_sdk_engine)
    from studio.claude_sdk_engine import LLMNotAuthenticatedError, query_claude_sdk_json

    images, prompt, schema = req.get("images") or [], str(req.get("prompt") or ""), req.get("schema")
    if not prompt or not isinstance(schema, dict) or not isinstance(images, list) or len(images) > SELECT_MAX_IMAGES:
        raise ValueError("invalid request")
    try:
        return query_claude_sdk_json(
            prompt=prompt,
            schema=schema,
            system_prompt=str(req.get("system") or ""),
            images_b64=[str(x) for x in images],
            effort=req.get("effort") if req.get("effort") in ("low", "medium", "high") else "medium",
            model=req.get("model") or "claude-sonnet-5-5",
        )
    except LLMNotAuthenticatedError as e:
        raise RuntimeError(str(e)) from None
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(str(e)[:450]) from None


# ---------- Session-First Persistence (SessionV2 + Ledger + Frozen StyleSpec) ----------
def _compute_spec_hash(spec: dict[str, Any]) -> str:
    payload = {k: v for k, v in spec.items() if k != "spec_hash"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fallback_ledger_for_session(session: dict[str, Any], session_dir: Path) -> dict[str, Any]:
    """Deterministic valid LedgerV2 fallback if studio.ledger is not yet available."""
    chapters = session.get("chapters") or []
    total_dur = float((session.get("video") or {}).get("duration_s") or 0.0)
    anatomy = []
    for ch in chapters:
        s0 = float(ch.get("start_s") or 0.0)
        s1 = float(ch.get("end_s") or s0)
        dur = max(0.0, round(s1 - s0, 2))
        share = round((dur / total_dur) * 100.0, 1) if total_dur > 0 else 0.0
        anatomy.append({
            "chapter": str(ch.get("title") or f"Chapter {ch.get('nr', 1)}"),
            "start_s": round(s0, 2),
            "end_s": round(s1, 2),
            "duration_s": dur,
            "share_pct": share,
        })
    ledger = {
        "schema_version": 2,
        "tier": "T0",
        "admissible_count": 0,
        "comparable_groups": 0,
        "facts": [],
        "rejected_facts": [],
        "video_anatomy": anatomy,
    }
    atomic_write_json(session_dir / "ledger.json", ledger)
    return ledger


def _fallback_style_spec_for_session(session_dir: Path, archetype_id: str = "swiss-modernist") -> dict[str, Any]:
    """Valid StyleSpecV2 fallback if studio.router is not yet available."""
    spec: dict[str, Any] = {
        "schema_version": 2,
        "spec_hash": "",
        "archetype_id": archetype_id,
        "content_shape": "ARGUMENT",
        "data_policy": "standard",
        "evidence_mode": "HYBRID",
        "polarity": "light",
        "colors": {
            "bg_canvas": "#F7F8FA",
            "bg_grad_end": "#EEF1F6",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F4F9",
            "dark_panel": "#141820",
            "ink_body": "#161B24",
            "ink_muted": "#525D70",
            "ink_dark": "#F5F7FA",
            "line": "#D6DCE6",
            "accent_text": "#1D4ED8",
            "accent_fill": "#2563EB",
            "brand_accent_raw": None,
            "brand_mode": "ARCHETYPE_DEFAULT",
            "chart_categorical": ["#2563EB", "#D97706", "#059669", "#7C3AED", "#DC2626", "#0891B2"],
            "chart_grid": "#DCE2EC",
            "pos_green": "#047857",
            "neg_red": "#B91C1C",
        },
        "fonts": {
            "display": "Plus Jakarta Sans",
            "display_weight": 700,
            "body": "Inter",
            "body_weight": 400,
            "mono": "JetBrains Mono",
            "math": "STIX Two Math",
            "symbols": "Noto Sans Symbols 2",
        },
        "geometry": {
            "radius_card": 10,
            "radius_badge": 6,
            "stroke_width": 1.25,
            "density": "balanced",
        },
        "chart_grammar": {
            "bar_radius": 4,
            "grid_orientation": "horizontal",
            "direct_labels": True,
            "axis_uppercase": True,
        },
        "variation": {
            "neutral_temperature": "cool-slate",
            "motif_grammar": "hairline_grid",
            "section_signifier": "01 · CLAIM",
            "cover_variant": "hero_bleed",
            "cadence_rule": "no-consecutive-macro-repeat",
        },
        "top_3": [
            {
                "archetype_id": archetype_id,
                "label": archetype_id.replace("-", " ").title(),
                "polarity": "light",
                "reason": "Clean neutral default archetype",
                "swatches": ["#F7F8FA", "#FFFFFF", "#161B24", "#2563EB"],
            }
        ],
        "video_style": {
            "enabled": False,
            "swatches": [],
            "frame_count": 0,
            "font_match": None,
        },
        "provenance": {"source": "server_fallback"},
    }
    spec["spec_hash"] = _compute_spec_hash(spec)
    atomic_write_json(session_dir / "style_spec.json", spec)
    atomic_write_json(session_dir / "provenance.json", {"spec_hash": spec["spec_hash"], **spec["provenance"]})
    return spec


def _summarize_ledger(ledger: dict[str, Any]) -> dict[str, Any]:
    facts = ledger.get("facts") if isinstance(ledger.get("facts"), list) else []
    rejected = ledger.get("rejected_facts") if isinstance(ledger.get("rejected_facts"), list) else []
    conflicts = sum(1 for f in facts if isinstance(f, dict) and (f.get("conflict") or {}).get("flag"))
    return {
        "tier": str(ledger.get("tier") or "T0"),
        "admissible_count": int(ledger.get("admissible_count") or len([f for f in facts if isinstance(f, dict) and f.get("admissible", True)])),
        "comparable_groups": int(ledger.get("comparable_groups") or 0),
        "fact_count": len(facts),
        "rejected_count": len(rejected),
        "conflict_count": conflicts,
    }


def _compact_style_spec_for_response(spec: dict[str, Any]) -> dict[str, Any]:
    """Ensure style_spec returned over HTTP stays compact (<20 KB total response)."""
    out = dict(spec)
    prov = out.get("provenance")
    if isinstance(prov, dict) and len(json.dumps(prov, ensure_ascii=False)) > 4096:
        out["provenance"] = {
            "summary": "stored in provenance.json",
            "spec_hash": out.get("spec_hash"),
        }
    return out


def init_session_from_request(req: dict[str, Any], runs_root: Path | None = None) -> dict[str, Any]:
    """Persist Step-1 session atomically, redact secrets pre-LLM (keeping faces!), build ledger + frozen style_spec."""
    runs_dir = runs_root or RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)

    raw_video = req.get("video") if isinstance(req.get("video"), dict) else {}
    v_name = str(raw_video.get("name") or raw_video.get("nume") or req.get("title") or "video.mp4")
    v_dur = _safe_float(raw_video.get("duration_s", raw_video.get("durata_s", 0.0)), 0.0)
    v_w = max(1, _safe_int(raw_video.get("width", raw_video.get("w", 1920)), 1920))
    v_h = max(1, _safe_int(raw_video.get("height", raw_video.get("h", 1080)), 1080))
    v_ar = _safe_float(raw_video.get("aspect_ratio"), round(v_w / max(v_h, 1), 4))
    v_vert = bool(raw_video.get("vertical_9x16") if "vertical_9x16" in raw_video and raw_video.get("vertical_9x16") is not None else (v_h > v_w))
    raw_ubc = req.get("use_brand_color")
    use_brand_color = True if raw_ubc is None else bool(raw_ubc)

    slug = _sanitize_slug(req.get("slug")) or _slugify(v_name)
    session_dir = runs_dir / slug / "session"
    frames_dir = session_dir / "frames"
    thumbs_dir = session_dir / "thumbs"
    frames_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Privacy policy: obey PoC defaults (keep_faces=True, redact_secrets_pre_llm=True, asr_primary_on_conflict=True)
    req_pp = req.get("privacy_policy") if isinstance(req.get("privacy_policy"), dict) else {}
    privacy_policy = {
        "keep_faces": True if req_pp.get("keep_faces") is None else bool(req_pp.get("keep_faces", True)),
        "redact_secrets_pre_llm": True if req_pp.get("redact_secrets_pre_llm") is None else bool(req_pp.get("redact_secrets_pre_llm", True)),
        "asr_primary_on_conflict": True if req_pp.get("asr_primary_on_conflict") is None else bool(req_pp.get("asr_primary_on_conflict", True)),
    }

    # Normalize chapters
    chapters_out: list[dict[str, Any]] = []
    raw_chapters = req.get("chapters") if isinstance(req.get("chapters"), list) else []
    for idx, ch in enumerate(raw_chapters, start=1):
        if not isinstance(ch, dict):
            continue
        chapters_out.append({
            "nr": _safe_int(ch.get("nr"), idx) or idx,
            "title": str(ch.get("title") or ch.get("titlu") or f"Section {idx}"),
            "start_s": round(_safe_float(ch.get("start_s", ch.get("start", 0.0)), 0.0), 2),
            "end_s": round(_safe_float(ch.get("end_s", ch.get("end", 0.0)), 0.0), 2),
            "selected": True if ch.get("selected") is None else bool(ch.get("selected", True)),
            "is_ad": bool(ch.get("is_ad", False)),
        })

    # Normalize skips
    skips_out: list[dict[str, Any]] = []
    raw_skips = req.get("skips") if isinstance(req.get("skips"), list) else []
    for sk in raw_skips:
        if not isinstance(sk, dict):
            continue
        skips_out.append({
            "start_s": round(_safe_float(sk.get("start_s", sk.get("start", 0.0)), 0.0), 2),
            "end_s": round(_safe_float(sk.get("end_s", sk.get("end", 0.0)), 0.0), 2),
            "label": str(sk.get("label") or "sponsor"),
        })

    # Save shots + frames/thumbs + run pre-LLM secret redaction (KEEP FACES!)
    valid_media = {"DESIGNED", "SLIDES", "SCREEN", "BOARD", "CAMERA"}
    valid_kind = {"frame_chart", "frame_table", "frame_overlay", "frame_stat_card", "frame_ocr", "none"}
    shots_out: list[dict[str, Any]] = []
    total_redacted = 0

    raw_shots = req.get("shots") if isinstance(req.get("shots"), list) else []
    for idx, sh in enumerate(raw_shots, start=1):
        if not isinstance(sh, dict):
            continue
        raw_sid = str(sh.get("shot_id") or sh.get("id") or f"S{idx:03d}")
        sid = re.sub(r"[^a-zA-Z0-9_-]", "", raw_sid) or f"S{idx:03d}"

        t_s = round(_safe_float(sh.get("t_s", sh.get("t", 0.0)), 0.0), 2)
        start_s = round(_safe_float(sh.get("start_s", sh.get("start", t_s)), t_s), 2)
        end_s = round(_safe_float(sh.get("end_s", sh.get("end", t_s)), t_s), 2)

        # Save frame & thumb atomically (reject any unsafe path traversal in frame_rel/thumb_rel)
        frame_bytes = _decode_b64_image(sh.get("frame_b64") or sh.get("jpg_b64") or sh.get("img_b64") or sh.get("data_url"))
        thumb_bytes = _decode_b64_image(sh.get("thumb_b64"))

        raw_frame_rel = sh.get("frame_rel") if isinstance(sh.get("frame_rel"), str) else None
        raw_thumb_rel = sh.get("thumb_rel") if isinstance(sh.get("thumb_rel"), str) else None
        frame_rel: str | None = None
        thumb_rel: str | None = None
        frame_path: Path | None = None
        thumb_path: Path | None = None

        if frame_bytes:
            frame_rel = f"frames/{sid}.jpg"
            frame_path = session_dir / frame_rel
            atomic_write_bytes(frame_path, frame_bytes)
            if not thumb_bytes:
                thumb_bytes = _make_thumbnail_bytes(frame_bytes, max_w=320)
        elif raw_frame_rel:
            safe_fp = _safe_rel_path(session_dir, raw_frame_rel)
            if safe_fp is not None and safe_fp.is_file():
                frame_path = safe_fp
                frame_rel = str(safe_fp.relative_to(session_dir.resolve()))

        if thumb_bytes:
            thumb_rel = f"thumbs/{sid}.jpg"
            thumb_path = session_dir / thumb_rel
            atomic_write_bytes(thumb_path, thumb_bytes)
        elif raw_thumb_rel:
            safe_tp = _safe_rel_path(session_dir, raw_thumb_rel)
            if safe_tp is not None and safe_tp.is_file():
                thumb_path = safe_tp
                thumb_rel = str(safe_tp.relative_to(session_dir.resolve()))

        # Normalize OCR lines & run secret redaction on text + bboxes
        raw_ocr = sh.get("ocr_lines") or sh.get("ocr") or []
        if not isinstance(raw_ocr, list):
            raw_ocr = []
        ocr_lines: list[dict[str, Any]] = []
        secret_bboxes: list[tuple[float, float, float, float]] = []
        shot_redacted = 0

        for ln in raw_ocr:
            norm_ln = _normalize_ocr_line(ln)
            if norm_ln is None:
                continue
            if privacy_policy["redact_secrets_pre_llm"]:
                cleaned_t, hits = redact_secrets_in_text(norm_ln["t"])
                if hits > 0:
                    norm_ln["t"] = cleaned_t
                    shot_redacted += hits
                    secret_bboxes.append((norm_ln["x"], norm_ln["y"], norm_ln["w"], norm_ln["h"]))
            ocr_lines.append(norm_ln)

        if secret_bboxes and privacy_policy["redact_secrets_pre_llm"]:
            if frame_path and frame_path.is_file():
                redact_image_regions(frame_path, secret_bboxes)
            if thumb_path and thumb_path.is_file():
                redact_image_regions(thumb_path, secret_bboxes)
        total_redacted += shot_redacted

        # Preserve faces intact (PoC override: keep_faces=True, never drop face shots!)
        raw_faces = sh.get("faces") if isinstance(sh.get("faces"), list) else []
        faces = [fb for fb in (_normalize_face_box(x) for x in raw_faces) if fb is not None]

        media_class = str(sh.get("media_class") or "CAMERA").upper()
        if media_class not in valid_media:
            media_class = "CAMERA"
        frame_kind = str(sh.get("frame_kind") or "none")
        if frame_kind not in valid_kind:
            frame_kind = "none"

        raw_flags = sh.get("flags") if isinstance(sh.get("flags"), list) else []
        flags = [str(fl) for fl in raw_flags if fl is not None]
        if shot_redacted > 0 and "secret_redacted" not in flags:
            flags.append("secret_redacted")

        shots_out.append({
            "shot_id": sid,
            "t_s": t_s,
            "start_s": start_s,
            "end_s": end_s,
            "frame_rel": frame_rel,
            "thumb_rel": thumb_rel,
            "ocr_lines": ocr_lines,
            "faces": faces,
            "g": round(_safe_float(sh.get("g"), 0.0), 4),
            "flat_frac": round(_safe_float(sh.get("flat_frac"), 0.0), 4),
            "sharpness": round(_safe_float(sh.get("sharpness"), 0.0), 4),
            "media_class": media_class,
            "frame_kind": frame_kind,
            "flags": flags,
            "redacted_count": shot_redacted,
        })

    # Normalize transcript & redact any secrets in spoken text too
    transcript_out: list[dict[str, Any]] = []
    raw_transcript = req.get("transcript") if isinstance(req.get("transcript"), list) else []
    for seg in raw_transcript:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        if privacy_policy["redact_secrets_pre_llm"]:
            txt, hits = redact_secrets_in_text(txt)
            total_redacted += hits
        t0 = round(_safe_float(seg.get("t_s", seg.get("t", 0.0)), 0.0), 2)
        t1 = round(_safe_float(seg.get("end_s", seg.get("end", t0)), t0), 2)
        transcript_out.append({
            "t_s": t0,
            "end_s": t1,
            "text": txt,
            "speaker": seg.get("speaker") if seg.get("speaker") is not None else None,
        })

    # Normalize audio_peaks
    audio_peaks_out: list[dict[str, Any]] = []
    raw_peaks = req.get("audio_peaks") if isinstance(req.get("audio_peaks"), list) else []
    for pk in raw_peaks:
        if not isinstance(pk, dict):
            continue
        kind = str(pk.get("kind") or "peak")
        if kind not in ("peak", "pause"):
            kind = "peak"
        audio_peaks_out.append({
            "t_s": round(_safe_float(pk.get("t_s", pk.get("t", 0.0)), 0.0), 2),
            "z_rms": round(_safe_float(pk.get("z_rms"), 0.0), 3),
            "kind": kind,
        })

    # Normalize region_map
    raw_rm = req.get("region_map") if isinstance(req.get("region_map"), dict) else {}
    region_map = {
        "hud_tiles": raw_rm.get("hud_tiles") if isinstance(raw_rm.get("hud_tiles"), list) else [],
        "pip_tiles": raw_rm.get("pip_tiles") if isinstance(raw_rm.get("pip_tiles"), list) else [],
        "corner_logo_tile": raw_rm.get("corner_logo_tile"),
        "captions_band": raw_rm.get("captions_band"),
    }

    # Optional brand_upload persistence
    brand_meta: dict[str, Any] | None = None
    raw_brand = req.get("brand_upload")
    if isinstance(raw_brand, dict):
        brand_meta = {}
        if raw_brand.get("color_hex"):
            brand_meta["color_hex"] = str(raw_brand["color_hex"]).strip()
        if raw_brand.get("name"):
            brand_meta["name"] = str(raw_brand["name"]).strip()
        logo_bytes = _decode_b64_image(raw_brand.get("logo_b64"))
        if logo_bytes:
            brand_dir = session_dir / "brand"
            brand_dir.mkdir(parents=True, exist_ok=True)
            ext = ".png" if logo_bytes[:8].startswith(b"\x89PNG") else ".jpg"
            logo_rel = f"brand/logo{ext}"
            atomic_write_bytes(session_dir / logo_rel, logo_bytes)
            brand_meta["logo_rel"] = logo_rel

    session_doc: dict[str, Any] = {
        "schema_version": 2,
        "slug": slug,
        "video": {
            "name": v_name,
            "duration_s": round(v_dur, 2),
            "width": v_w,
            "height": v_h,
            "aspect_ratio": round(v_ar, 4),
            "vertical_9x16": v_vert,
        },
        "privacy_policy": privacy_policy,
        "chapters": chapters_out,
        "skips": skips_out,
        "shots": shots_out,
        "transcript": transcript_out,
        "audio_peaks": audio_peaks_out,
        "region_map": region_map,
    }
    if brand_meta:
        session_doc["brand_upload"] = brand_meta

    atomic_write_json(session_dir / "session.json", session_doc)

    # Build deterministic Data Ledger (graceful import if studio.ledger is still being built)
    ledger: dict[str, Any]
    try:
        from studio.ledger import build_ledger_from_session

        ledger = build_ledger_from_session(session_dir)
        if not isinstance(ledger, dict):
            ledger = _fallback_ledger_for_session(session_doc, session_dir)
        elif not (session_dir / "ledger.json").is_file():
            atomic_write_json(session_dir / "ledger.json", ledger)
    except ImportError:
        ledger = _fallback_ledger_for_session(session_doc, session_dir)

    # Route frozen StyleSpec v2 + provenance.json (graceful import if studio.router is still being built)
    style_spec: dict[str, Any]
    try:
        from studio.router import route_style_for_session

        style_spec = _call_with_supported_kwargs(
            route_style_for_session,
            {
                "session_dir": session_dir,
                "use_brand_color": use_brand_color,
            },
        )
        if isinstance(style_spec, dict):
            if not style_spec.get("spec_hash"):
                style_spec["spec_hash"] = _compute_spec_hash(style_spec)
            if not (session_dir / "style_spec.json").is_file():
                atomic_write_json(session_dir / "style_spec.json", style_spec)
            if not (session_dir / "provenance.json").is_file():
                atomic_write_json(
                    session_dir / "provenance.json",
                    {"spec_hash": style_spec.get("spec_hash"), **(style_spec.get("provenance") or {})},
                )
        else:
            style_spec = _fallback_style_spec_for_session(session_dir)
    except ImportError:
        style_spec = _fallback_style_spec_for_session(session_dir)

    compact_spec = _compact_style_spec_for_response(style_spec)
    top_3_out = compact_spec.get("top_3") if isinstance(compact_spec.get("top_3"), list) else []
    video_style_out = compact_spec.get("video_style") if isinstance(compact_spec.get("video_style"), dict) else None
    return {
        "ok": True,
        "slug": slug,
        "session_url": f"/runs/{slug}/session/session.json",
        "style_spec": compact_spec,
        "top_3": top_3_out,
        "spec_hash": str(compact_spec.get("spec_hash") or ""),
        "video_style": video_style_out,
        "use_brand_color": use_brand_color,
        "ledger_summary": _summarize_ledger(ledger),
        "redacted_secrets_count": total_redacted,
        "privacy_policy": privacy_policy,
    }


def select_session_style(
    slug: str,
    archetype_id: str | None = None,
    use_brand_color: bool | None = True,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    """Re-freeze style_spec.json for a session with a user-selected archetype / brand color toggle."""
    clean_slug = _sanitize_slug(slug)
    if not clean_slug:
        raise ValueError("invalid slug")
    session_dir = (runs_root or RUNS_DIR) / clean_slug / "session"
    if not (session_dir / "session.json").is_file():
        raise FileNotFoundError(f"session not found for slug '{clean_slug}'")

    effective_ubc = True if use_brand_color is None else bool(use_brand_color)
    aid = str(archetype_id or "").strip()
    if not aid:
        # Preserve current frozen archetype when caller only toggles video palette/font
        spec_path = session_dir / "style_spec.json"
        if spec_path.is_file():
            try:
                cur_spec = json.loads(spec_path.read_text(encoding="utf-8"))
                if isinstance(cur_spec, dict):
                    aid = str(cur_spec.get("archetype_id") or "").strip()
            except (OSError, json.JSONDecodeError):
                aid = ""
        if not aid:
            aid = "swiss-modernist"

    try:
        from studio.router import select_archetype_for_session

        style_spec = _call_with_supported_kwargs(
            select_archetype_for_session,
            {
                "session_dir": session_dir,
                "archetype_id": aid,
                "use_brand_color": effective_ubc,
            },
        )
        if not isinstance(style_spec, dict):
            style_spec = _fallback_style_spec_for_session(session_dir, archetype_id=aid)
        if not style_spec.get("spec_hash"):
            style_spec["spec_hash"] = _compute_spec_hash(style_spec)
        if not (session_dir / "style_spec.json").is_file():
            atomic_write_json(session_dir / "style_spec.json", style_spec)
    except ImportError:
        spec_path = session_dir / "style_spec.json"
        if spec_path.is_file():
            try:
                style_spec = json.loads(spec_path.read_text(encoding="utf-8"))
                if not isinstance(style_spec, dict):
                    style_spec = _fallback_style_spec_for_session(session_dir, archetype_id=aid)
            except (OSError, json.JSONDecodeError):
                style_spec = _fallback_style_spec_for_session(session_dir, archetype_id=aid)
        else:
            style_spec = _fallback_style_spec_for_session(session_dir, archetype_id=aid)
        style_spec["archetype_id"] = aid
        if not effective_ubc and isinstance(style_spec.get("colors"), dict):
            style_spec["colors"]["brand_mode"] = "ARCHETYPE_DEFAULT"
        if isinstance(style_spec.get("video_style"), dict):
            style_spec["video_style"]["enabled"] = effective_ubc
        style_spec["spec_hash"] = _compute_spec_hash(style_spec)
        atomic_write_json(spec_path, style_spec)
        atomic_write_json(
            session_dir / "provenance.json",
            {"spec_hash": style_spec["spec_hash"], "selected_archetype": aid, "use_brand_color": effective_ubc},
        )

    compact_spec = _compact_style_spec_for_response(style_spec)
    top_3_out = compact_spec.get("top_3") if isinstance(compact_spec.get("top_3"), list) else []
    video_style_out = compact_spec.get("video_style") if isinstance(compact_spec.get("video_style"), dict) else None
    return {
        "ok": True,
        "slug": clean_slug,
        "style_spec": compact_spec,
        "top_3": top_3_out,
        "spec_hash": str(compact_spec.get("spec_hash") or ""),
        "video_style": video_style_out,
        "use_brand_color": effective_ubc,
    }


def _load_session_compile_inputs(
    slug: str,
    selected_chapters: list[Any] | None = None,
    runs_root: Path | None = None,
    include_frame_b64: bool = True,
) -> dict[str, Any]:
    """Load persisted session.json, ledger.json, style_spec.json, and redacted frames for lightweight compile calls."""
    clean_slug = _sanitize_slug(slug)
    if not clean_slug:
        raise ValueError("invalid slug")
    session_dir = (runs_root or RUNS_DIR) / clean_slug / "session"
    session_path = session_dir / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"session not found for slug '{clean_slug}'")

    session = json.loads(session_path.read_text(encoding="utf-8"))
    if not isinstance(session, dict):
        raise ValueError(f"corrupt session.json for slug '{clean_slug}'")

    ledger_path = session_dir / "ledger.json"
    spec_path = session_dir / "style_spec.json"
    ledger = None
    if ledger_path.is_file():
        try:
            loaded_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(loaded_ledger, dict):
                ledger = loaded_ledger
        except (OSError, json.JSONDecodeError):
            ledger = None
    style_spec = None
    if spec_path.is_file():
        try:
            loaded_spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(loaded_spec, dict):
                style_spec = loaded_spec
        except (OSError, json.JSONDecodeError):
            style_spec = None

    raw_chapters = session.get("chapters") if isinstance(session.get("chapters"), list) else []
    chapters = [dict(ch) for ch in raw_chapters if isinstance(ch, dict)]
    if isinstance(selected_chapters, (list, tuple)):
        sel_set: set[int] = set()
        for x in selected_chapters:
            raw_nr = x.get("nr") if isinstance(x, dict) else x
            if isinstance(raw_nr, bool) or raw_nr is None:
                continue
            try:
                sel_set.add(int(raw_nr))
            except (TypeError, ValueError):
                continue
        if sel_set:
            for idx, ch in enumerate(chapters, start=1):
                nr_val = _safe_int(ch.get("nr"), idx)
                ch["selected"] = nr_val in sel_set

    video = session.get("video") if isinstance(session.get("video"), dict) else {}
    # Provide both v2 English keys and legacy compatibility keys so every engine works seamlessly
    capitole_compat = []
    for idx, ch in enumerate(chapters, start=1):
        ch_nr = _safe_int(ch.get("nr"), idx) or idx
        ch_title = str(ch.get("title") or ch.get("titlu") or f"Section {ch_nr}")
        ch_start = _safe_float(ch.get("start_s", ch.get("start", 0.0)), 0.0)
        ch_end = _safe_float(ch.get("end_s", ch.get("end", ch_start)), ch_start)
        ch["nr"] = ch_nr
        ch["title"] = ch_title
        ch["start_s"] = ch_start
        ch["end_s"] = ch_end
        capitole_compat.append({
            "nr": ch_nr,
            "titlu": ch_title,
            "title": ch_title,
            "start": ch_start,
            "end": ch_end,
            "start_s": ch_start,
            "end_s": ch_end,
            "selected": bool(ch.get("selected", True)),
            "is_ad": bool(ch.get("is_ad", False)),
        })

    raw_transcript = session.get("transcript") if isinstance(session.get("transcript"), list) else []
    transcript_compat = []
    for seg in raw_transcript:
        if not isinstance(seg, dict):
            continue
        t0 = _safe_float(seg.get("t_s", seg.get("t", 0.0)), 0.0)
        t1 = _safe_float(seg.get("end_s", seg.get("end", t0)), t0)
        txt = str(seg.get("text") or "")
        transcript_compat.append({
            "t": t0,
            "end": t1,
            "t_s": t0,
            "end_s": t1,
            "text": txt,
            "speaker": seg.get("speaker"),
        })

    frames_b64: dict[str, str] = {}
    ocr_texts: list[str] = []
    raw_shots = session.get("shots") if isinstance(session.get("shots"), list) else []
    shots = [sh for sh in raw_shots if isinstance(sh, dict)]
    for sh in shots:
        sid = str(sh.get("shot_id") or "")
        for ln in (sh.get("ocr_lines") if isinstance(sh.get("ocr_lines"), list) else []):
            if not isinstance(ln, dict):
                continue
            t = str(ln.get("t") or "").strip()
            if t:
                ocr_texts.append(t)
        if include_frame_b64 and sh.get("frame_rel"):
            fpath = _safe_rel_path(session_dir, str(sh["frame_rel"]))
            if fpath is not None and fpath.is_file():
                try:
                    frames_b64[sid] = base64.b64encode(fpath.read_bytes()).decode("ascii")
                except OSError:
                    pass

    pkg_data: dict[str, Any] = {
        "slug": clean_slug,
        "video": {
            **video,
            "nume": video.get("name", "video.mp4"),
            "durata_s": video.get("duration_s", 0.0),
        },
        "chapters": chapters,
        "capitole": capitole_compat,
        "skips": session.get("skips") or [],
        "transcript": transcript_compat,
        "shots": shots,
        "audio_peaks": session.get("audio_peaks") or [],
        "region_map": session.get("region_map") or {},
        "privacy_policy": session.get("privacy_policy") or DEFAULT_PRIVACY_POLICY,
        "session_dir": str(session_dir),
        "style_spec": style_spec,
        "ledger": ledger,
    }

    return {
        "slug": clean_slug,
        "session_dir": session_dir,
        "session": session,
        "ledger": ledger,
        "style_spec": style_spec,
        "pkg_data": pkg_data,
        "frames_b64": frames_b64,
        "ocr_texts": ocr_texts,
    }


# ---------- HTTP Request Handler ----------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "").split(":")[0] in ("127.0.0.1", "localhost")

    def _needs_cors(self) -> bool:
        # H1 fix: UI is same-origin localhost; do not expose wildcard CORS to arbitrary websites
        return False

    def _send_cors_headers(self) -> None:
        origin = (self.headers.get("Origin") or "").strip()
        if origin and re.match(r"^https?://(?:127\.0\.0\.1|localhost)(?::\d+)?$", origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS")
            self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length, Accept-Ranges")

    def _json(self, code: int, obj: Any, *, cors: bool | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        use_cors = self._needs_cors() if cors is None else bool(cors)
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if use_cors:
                self._send_cors_headers()
            self.end_headers()
            if not getattr(self, "_head_only", False):
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _body(self, limit: int) -> bytes:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("invalid Content-Length header") from None
        if n <= 0 or n > limit:
            raise ValueError("request body missing or too large")
        return self.rfile.read(n)

    def do_OPTIONS(self):
        try:
            if not self._host_ok():
                return self._json(403, {"error": "forbidden host"})
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        self._head_only = True
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)[:500]})
        finally:
            self._head_only = False

    def do_GET(self):
        self._head_only = False
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)[:500]})

    def _handle_get(self):
        if not self._host_ok():
            return self._json(403, {"error": "forbidden host"})
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query or "")

        if path == "/":
            path = "/index.html"
        if path in STATIC:
            return self._file(ROOT / PAGE, STATIC[path])
        if path == "/eval":
            return self._file(ROOT / EVAL_PAGE, "text/html; charset=utf-8", cache_control="no-store")

        if path == "/api/local" and "--dev" in sys.argv:
            f = Path(unquote((query.get("f") or [""])[0]))
            if f.is_file() and f.suffix.lower() in (".mp4", ".mov", ".m4v"):
                return self._file(f, "video/mp4")
            return self._json(404, {"error": "file not found"})

        if path.startswith("/runs/"):
            rel = unquote(path[len("/runs/") :]).lstrip("/")
            if not rel or "\x00" in rel:
                return self._json(404, {"error": "not found"})
            if rel.startswith("_eval/") and not rel.startswith("_eval/snapshots/"):
                return self._json(404, {"error": "not found"})
            if rel.startswith("_eval/snapshots/") and rel.lower().endswith(".json"):
                return self._json(404, {"error": "not found"})
            runs_resolved = RUNS_DIR.resolve()
            try:
                target = (runs_resolved / rel).resolve()
            except (OSError, ValueError):
                return self._json(404, {"error": "not found"})
            if not target.is_relative_to(runs_resolved) or not target.is_file():
                return self._json(404, {"error": "not found"})
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            suf = target.suffix.lower()
            if suf == ".html":
                ctype = "text/html; charset=utf-8"
            elif suf == ".svg":
                ctype = "image/svg+xml"
            elif suf == ".json":
                ctype = "application/json; charset=utf-8"
            elif suf in (".jpg", ".jpeg"):
                ctype = "image/jpeg"
            elif suf == ".png":
                ctype = "image/png"
            elif suf == ".pdf":
                ctype = "application/pdf"
            elif suf == ".mp3":
                ctype = "audio/mpeg"
            elif suf in (".mp4", ".m4v"):
                ctype = "video/mp4"
            elif suf == ".mov":
                ctype = "video/quicktime"
            elif suf == ".webm":
                ctype = "video/webm"
            elif suf == ".mkv":
                ctype = "video/x-matroska"
            elif suf == ".m4a":
                ctype = "audio/mp4"
            elif suf == ".wav":
                ctype = "audio/wav"
            elif suf == ".vtt":
                ctype = "text/vtt; charset=utf-8"
            cache_ctrl = (
                "public, max-age=300"
                if ("/session/thumbs/" in path or "/session/frames/" in path)
                else "no-store"
            )
            return self._file(target, ctype, cache_control=cache_ctrl, cors=True)

        if path == "/api/health":
            import studio.claude_sdk_engine
            _maybe_dev_reload(studio.claude_sdk_engine)
            from studio.claude_sdk_engine import claude_sdk_status

            st = claude_sdk_status()
            return self._json(
                200,
                {
                    "ok": True,
                    "version": VERSION,
                    "ytdlp": bool(ytdlp_cmd()),
                    "ffmpeg": bool(shutil.which("ffmpeg")),
                    "ocr": tool_possible(OCR_SRC),
                    "asr": tool_possible(ASR_SRC) or has_mod("parakeet_mlx") or has_mod("mlx_whisper"),
                    "claude": bool(st.get("ready")),
                    "claude_mode": st.get("mode") or "",
                    "claude_sdk": st,
                    "mlx": {
                        "parakeet": has_mod("parakeet_mlx"),
                        "whisper": has_mod("mlx_whisper"),
                        "whisper_model": WHISPER_ID,
                        "metal": mlx_metal_available(),
                        "loading": MLX["status"],
                    },
                },
            )

        if path == "/api/runs":
            return self._list_runs()

        if path == "/api/eval/state":
            return self._eval_state()

        if path == "/api/eval/arena/next_pair":
            return self._eval_arena_next_pair(query)

        if m := re.fullmatch(r"/api/eval/job/([A-Za-z0-9_-]{4,80})", path):
            return self._eval_get_job(m.group(1))

        if m := re.fullmatch(r"/api/eval/snapshot/([A-Za-z0-9_.-]{4,120})", path):
            return self._eval_get_snapshot(m.group(1))

        if m := re.fullmatch(r"/api/podcast/job/([A-Za-z0-9_-]{4,80})", path):
            return self._podcast_get_job(m.group(1))

        if m := re.fullmatch(r"/api/podcast/([A-Za-z0-9][A-Za-z0-9._-]{0,127})", path):
            return self._podcast_get_manifest(m.group(1))

        if path == "/api/trace_log":
            raw_slug = (query.get("slug") or [""])[0]
            limit = _safe_int((query.get("limit") or ["120"])[0], 120)
            clean_slug, lines, exists = _read_trace_log_lines(raw_slug, limit=limit, runs_root=RUNS_DIR)
            if clean_slug is None:
                return self._json(400, {"error": "valid slug is required", "lines": []})
            return self._json(200, {"ok": True, "slug": clean_slug, "exists": exists, "lines": lines})

        if path == "/api/compile_status":
            from studio.typst_harness import get_compile_status

            job_id = (query.get("job_id") or [None])[0]
            st = get_compile_status(job_id=job_id)
            if not isinstance(st, dict):
                st = {"job_id": job_id or "default", "active": False, "stage": "Idle", "detail": "", "pct": 0}
            jid = str(st.get("job_id") or job_id or "")
            with LOCK:
                err_msg = COMPILE_ERRORS.get(jid) if jid else None
            if err_msg:
                st["active"] = False
                st["error"] = err_msg
                if not st.get("detail"):
                    st["detail"] = err_msg
            else:
                st.setdefault("error", None)
            return self._json(200, st)

        if m := re.fullmatch(r"/api/asr/([0-9a-f]{32})", path):
            since_raw = (query.get("since") or ["0"])[0]
            since = int(since_raw) if since_raw.isdigit() else 0
            with ASR_LOCK:
                job = ASR_JOBS.get(m.group(1))
                if not job:
                    return self._json(404, {"error": "transcription job not found"})
                snap = {k: v for k, v in job.items() if k not in ("segments", "audio_peaks")}
                snap["segments"] = list(job["segments"][since:])
                snap["audio_peaks"] = list(job.get("audio_peaks") or [])
            return self._json(200, snap)

        if m := re.fullmatch(r"/api/job/([0-9a-f]{32})", path):
            with LOCK:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._json(404, {"error": "download job not found"})
                snap = {k: v for k, v in job.items() if not k.startswith("_") and k != "path"}
            return self._json(200, snap)

        if m := re.fullmatch(r"/api/file/([0-9a-f]{32})", path):
            with LOCK:
                job = JOBS.get(m.group(1))
                job_state = job.get("state") if job else None
                job_path = job.get("path") if job else None
            if job_state != "done" or not job_path:
                return self._json(404, {"error": "file is not ready"})
            return self._file(Path(str(job_path)), "video/mp4")

        self._json(404, {"error": "not found"})

    def do_POST(self):
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": str(e)[:500]})

    def _handle_post(self):
        if not self._host_ok():
            return self._json(403, {"error": "forbidden host"})
        path = urlparse(self.path).path
        if path == "/api/fetch":
            return self._fetch()
        if path == "/api/ocr":
            return self._ocr()
        if path == "/api/select":
            return self._select()
        if path == "/api/asr":
            return self._asr()
        if path == "/api/session/init":
            return self._session_init()
        if path == "/api/session/select_style":
            return self._session_select_style()
        if path == "/api/style_preview":
            return self._style_preview()
        if path == "/api/style_approve":
            return self._style_approve()
        if path == "/api/compile_deck":
            return self._compile_deck()
        if path == "/api/compile_infographic":
            return self._compile_infographic()
        if path == "/api/compile_charts":
            return self._compile_charts()
        if path == "/api/edit_designer_slide":
            return self._edit_designer_slide()
        if path == "/api/save_key":
            return self._save_key()
        if path == "/api/eval/settings":
            return self._eval_settings()
        if path == "/api/eval/ingest_url":
            return self._eval_ingest_url()
        if path == "/api/eval/ingest_file":
            return self._eval_ingest_file()
        if path == "/api/eval/run":
            return self._eval_run()
        if path == "/api/eval/benchmark/remove":
            return self._eval_benchmark_remove()
        if path == "/api/eval/arena/match":
            return self._eval_arena_match()
        if path == "/api/eval/arena/vote":
            return self._eval_arena_vote()
        if path == "/api/podcast/generate":
            return self._podcast_generate()
        self._json(404, {"error": "not found"})

    def _session_init(self):
        try:
            req = json.loads(self._body(SESSION_INIT_MAX_BYTES))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            res = init_session_from_request(req, runs_root=RUNS_DIR)
            return self._json(200, res)
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid session init payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _session_select_style(self):
        try:
            req = json.loads(self._body(1 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            raw_ubc = req.get("use_brand_color")
            use_brand_color = True if raw_ubc is None else bool(raw_ubc)
            res = select_session_style(
                slug=str(req.get("slug") or ""),
                archetype_id=str(req.get("archetype_id") or "") or None,
                use_brand_color=use_brand_color,
                runs_root=RUNS_DIR,
            )
            return self._json(200, res)
        except FileNotFoundError as e:
            return self._json(404, {"error": str(e)})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _style_preview(self):
        from studio.claude_sdk_engine import LLMNotAuthenticatedError

        try:
            req = json.loads(self._body(2 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            slug = _sanitize_slug(req.get("slug"))
            if not slug:
                return self._json(400, {"error": "valid slug is required"})
            session_dir = RUNS_DIR / slug / "session"
            if not (session_dir / "session.json").is_file():
                return self._json(404, {"error": f"session not found for slug '{slug}'"})

            tweak = str(req.get("tweak") or "").strip()
            force = bool(req.get("force", False))
            include_framed_photos = bool(req.get("include_framed_photos", False))

            _sp_mod = importlib.import_module("studio.style_preview_engine")
            _maybe_dev_reload(_sp_mod)
            generate_unified_style_preview = _sp_mod.generate_unified_style_preview

            with _llm_trace_scope(slug, "style_preview") as tstate:
                try:
                    raw_res = _call_with_supported_kwargs(
                        generate_unified_style_preview,
                        {
                            "session_dir": session_dir,
                            "tweak": tweak,
                            "force": force,
                            "include_framed_photos": include_framed_photos,
                        },
                    )
                    if not isinstance(raw_res, dict):
                        raise RuntimeError("style preview engine returned unexpected response")
                    res = _normalize_style_preview_urls(slug, raw_res, runs_root=RUNS_DIR)
                    res["ok"] = True
                    res["slug"] = slug
                    res.setdefault("include_framed_photos", include_framed_photos)
                    tstate["summary"] = (
                        f"tier={res.get('tier') or '?'} "
                        f"style={str(res.get('style_name') or '')[:32]} "
                        f"tweak={'yes' if tweak else 'no'}"
                    )
                except Exception as inner_exc:
                    tstate["error"] = str(inner_exc)[:300]
                    raise
            return self._json(200, res)
        except FileNotFoundError as e:
            return self._json(404, {"error": str(e)})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid style_preview payload"})
        except LLMNotAuthenticatedError as e:
            return self._json(401, {"error": str(e), "code": "auth_required"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _style_approve(self):
        try:
            req = json.loads(self._body(1 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            slug = _sanitize_slug(req.get("slug"))
            if not slug:
                return self._json(400, {"error": "valid slug is required"})
            session_dir = RUNS_DIR / slug / "session"
            if not (session_dir / "session.json").is_file():
                return self._json(404, {"error": f"session not found for slug '{slug}'"})

            raw_ifp = req.get("include_framed_photos")
            include_framed_photos = None if raw_ifp is None else bool(raw_ifp)

            _sp_mod = importlib.import_module("studio.style_preview_engine")
            _maybe_dev_reload(_sp_mod)
            approve_style_kit = _sp_mod.approve_style_kit

            raw_res = _call_with_supported_kwargs(
                approve_style_kit,
                {
                    "session_dir": session_dir,
                    "include_framed_photos": include_framed_photos,
                },
            )
            if not isinstance(raw_res, dict):
                raise RuntimeError("approve_style_kit returned unexpected response")

            normalized = _normalize_style_preview_urls(slug, raw_res, runs_root=RUNS_DIR)
            style_summary = str(
                normalized.get("style_summary")
                or normalized.get("aesthetic_notes")
                or normalized.get("style_name")
                or ""
            ).strip()
            out = {
                **normalized,
                "ok": True,
                "slug": slug,
                "approved": True,
                "kit_hash": str(normalized.get("kit_hash") or ""),
                "style_summary": style_summary,
                "tier": str(normalized.get("tier") or ""),
                "palette_hexes": list(normalized.get("palette_hexes") or []),
                "font_families": list(normalized.get("font_families") or []),
                "include_framed_photos": bool(
                    normalized.get("include_framed_photos")
                    if normalized.get("include_framed_photos") is not None
                    else (include_framed_photos or False)
                ),
                "previews": normalized.get("previews") or {},
            }
            return self._json(200, out)
        except FileNotFoundError as e:
            return self._json(404, {"error": str(e)})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid style_approve payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _list_runs(self):
        items = []
        if RUNS_DIR.is_dir():
            def _safe_mtime(p: Path) -> float:
                try:
                    return p.stat().st_mtime
                except OSError:
                    return 0.0

            for d in sorted(RUNS_DIR.iterdir(), key=_safe_mtime, reverse=True):
                deck_f = d / "deck.html"
                if not d.is_dir() or not deck_f.is_file():
                    continue
                slug = d.name
                title = slug
                slides_meta = []
                bpath = d / "bundle.json"
                v6path = d / "deck_v6_state.json"
                kpath = d / "kernel_report.json"
                epath = d / "eval.json"
                style_match_score = None
                is_v6 = v6path.is_file() and (
                    not bpath.is_file() or _safe_mtime(v6path) >= _safe_mtime(bpath)
                )
                try:
                    ts_v = int(deck_f.stat().st_mtime)
                except OSError:
                    continue

                krep = {}
                if is_v6:
                    try:
                        v6 = json.loads(v6path.read_text(encoding="utf-8"))
                        if isinstance(v6, dict):
                            title = v6.get("title") or title
                            if v6.get("style_match_score") is not None:
                                style_match_score = v6.get("style_match_score")
                            if isinstance(v6.get("kernel"), dict):
                                krep = dict(v6["kernel"])
                            raw_v6_slides = v6.get("slides_meta") or v6.get("slides") or []
                            for idx, sl in enumerate(raw_v6_slides, 1):
                                if not isinstance(sl, dict):
                                    continue
                                sn = _safe_int(sl.get("slide_num"), idx) or idx
                                raw_png = sl.get("png_url") or f"/runs/{slug}/slides_png/slide_{sn:02d}.png"
                                slides_meta.append({
                                    "slide_num": sn,
                                    "title": sl.get("title") or f"Slide {sn}",
                                    "layout_kind": sl.get("layout_kind") or sl.get("layout_role") or sl.get("role") or "slide",
                                    "png_url": _bust_url(raw_png, ts_v),
                                    "primary_t_s": sl.get("primary_t_s"),
                                    "provenance": sl.get("provenance"),
                                })
                    except Exception:
                        pass

                if not slides_meta and bpath.is_file():
                    try:
                        b = json.loads(bpath.read_text(encoding="utf-8"))
                        if isinstance(b, dict):
                            title = b.get("title") or title
                            raw_sl_list = b.get("typst_slides") or b.get("slides_plan") or b.get("llm_slides") or []
                            for idx, sl in enumerate(raw_sl_list, 1):
                                if not isinstance(sl, dict):
                                    continue
                                slides_meta.append({
                                    "slide_num": idx,
                                    "title": sl.get("title") or f"Slide {idx}",
                                    "layout_kind": sl.get("layout_kind") or sl.get("role") or "slide",
                                    "png_url": f"/runs/{slug}/slides_png/slide_{idx:02d}.png?v={ts_v}",
                                })
                    except Exception:
                        pass

                if kpath.is_file() and not krep:
                    try:
                        kr = json.loads(kpath.read_text(encoding="utf-8"))
                        if isinstance(kr, dict):
                            krep = {
                                "passed": kr.get("passed", True),
                                "slide_count": kr.get("slide_count") or len(slides_meta) or 12,
                                "passed_slides": kr.get("passed_slides") or kr.get("slide_count") or 12,
                                "score": kr.get("score") or 95,
                            }
                            if not slides_meta:
                                for ps in kr.get("per_slide") or []:
                                    if not isinstance(ps, dict):
                                        continue
                                    sn = _safe_int(ps.get("slide", ps.get("slide_num")), 1) or 1
                                    slides_meta.append({
                                        "slide_num": sn,
                                        "title": f"Slide {sn}",
                                        "layout_kind": ps.get("layout_kind") or "slide",
                                        "png_url": f"/runs/{slug}/slides_png/slide_{sn:02d}.png?v={ts_v}",
                                    })
                    except Exception:
                        pass

                # Fallback for v6 or standalone decks where only slides_png/slide_*.png exist on disk
                if not slides_meta and (d / "slides_png").is_dir():
                    for idx, png_f in enumerate(sorted((d / "slides_png").glob("slide_*.png")), 1):
                        slides_meta.append({
                            "slide_num": idx,
                            "title": f"Slide {idx}",
                            "layout_kind": "html_v6" if is_v6 else "slide",
                            "png_url": f"/runs/{slug}/slides_png/{png_f.name}?v={ts_v}",
                        })

                adv = None
                if epath.is_file():
                    try:
                        ev = json.loads(epath.read_text(encoding="utf-8"))
                        if isinstance(ev, dict):
                            adv = ev.get("adversarial")
                            if krep and ev.get("creative_score"):
                                krep["score"] = ev.get("creative_score")
                            if style_match_score is None and ev.get("style_match_score") is not None:
                                style_match_score = ev.get("style_match_score")
                    except Exception:
                        pass
                pdf_f = d / "deck.pdf"
                item_doc: dict[str, Any] = {
                    "slug": slug,
                    "title": title,
                    "mtime": ts_v,
                    "engine": "html_v6" if is_v6 else "typst",
                    "slide_count": krep.get("slide_count") or len(slides_meta) or 12,
                    "deck_url": f"/runs/{slug}/deck.html?v={ts_v}",
                    "pdf_url": f"/runs/{slug}/deck.pdf?v={ts_v}" if pdf_f.is_file() else None,
                    "slides_meta": slides_meta,
                    "kernel": krep or {"passed": True, "slide_count": len(slides_meta) or 12, "passed_slides": len(slides_meta) or 12, "score": 95},
                    "adversarial": adv,
                }
                if style_match_score is not None:
                    item_doc["style_match_score"] = style_match_score
                items.append(item_doc)
        return self._json(200, {"runs": items})

    def _compile_deck(self):
        import studio.claude_sdk_engine
        import studio.deck_generator
        import studio.physics_kernel
        import studio.style_engine
        import studio.typst_engine
        import studio.typst_harness

        _maybe_dev_reload(
            studio.style_engine,
            studio.deck_generator,
            studio.physics_kernel,
            studio.typst_engine,
            studio.typst_harness,
            studio.claude_sdk_engine,
        )
        from studio.claude_sdk_engine import LLMNotAuthenticatedError, compile_cadru_package_with_harness
        from studio.typst_harness import compile_job_context

        job_id: str | None = None
        compile_err: str | None = None
        try:
            req = json.loads(self._body(80 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            job_id = str(req.get("job_id") or f"deck_{uuid.uuid4().hex[:10]}")
            _record_compile_error(job_id, None)
            lang_label = str(req.get("lang") or "English")
            slug = _sanitize_slug(req.get("slug"))
            selected_chapters = req.get("selected_chapters")
            style_spec_sha256 = str(req.get("style_spec_sha256") or "").strip() or None
            raw_ifp = req.get("include_framed_photos")
            include_framed_photos = None if raw_ifp is None else bool(raw_ifp)

            session_dir: Path | None = None
            if slug and not req.get("pkg"):
                loaded = _load_session_compile_inputs(slug, selected_chapters=selected_chapters, runs_root=RUNS_DIR)
                pkg_data = loaded["pkg_data"]
                frames_b64 = loaded["frames_b64"]
                ocr_texts_extra = loaded["ocr_texts"]
                style_refs_b64 = req.get("style_refs_b64") or []
                chapter_cards = req.get("chapter_cards") or []
                session_dir = loaded["session_dir"]
            else:
                pkg_data = req.get("pkg") or {}
                frames_b64 = req.get("frames_b64") or {}
                style_refs_b64 = req.get("style_refs_b64") or []
                chapter_cards = req.get("chapter_cards") or []
                ocr_texts_extra = req.get("ocr_texts") or []
                if slug and (RUNS_DIR / slug / "session" / "session.json").is_file():
                    session_dir = RUNS_DIR / slug / "session"

            trace_slug = slug or (
                _slugify(str((pkg_data.get("video") or {}).get("nume") or (pkg_data.get("video") or {}).get("name") or "video"))
                if isinstance(pkg_data, dict)
                else ""
            )

            with _llm_trace_scope(trace_slug, "compile_deck", job_id=job_id) as tstate, compile_job_context(job_id):
                try:
                    res = None
                    if session_dir is not None and (session_dir / "session.json").is_file():
                        try:
                            _deck_v6_mod = importlib.import_module("studio.deck_html_engine")
                            _maybe_dev_reload(_deck_v6_mod)
                            compile_deck_html_v6 = _deck_v6_mod.compile_deck_html_v6

                            res = _call_with_supported_kwargs(
                                compile_deck_html_v6,
                                {
                                    "pkg_data": pkg_data,
                                    "frame_images_b64": frames_b64,
                                    "runs_root": RUNS_DIR,
                                    "lang_label": lang_label,
                                    "slug": slug or None,
                                    "session_dir": session_dir,
                                    "style_spec_sha256": style_spec_sha256,
                                    "selected_chapters": selected_chapters,
                                    "job_id": job_id,
                                    "include_framed_photos": include_framed_photos,
                                },
                            )
                        except LLMNotAuthenticatedError:
                            raise
                        except Exception as v6_exc:  # noqa: BLE001
                            _append_trace_log(
                                tstate.get("trace_path"),
                                f"[compile] WARN compile_deck_html_v6 failed ({type(v6_exc).__name__}: {str(v6_exc)[:240]}); falling back to legacy Typst deck",
                            )
                            res = None

                    if res is None:
                        if slug:
                            try:
                                (RUNS_DIR / slug / "deck_v6_state.json").unlink(missing_ok=True)
                            except OSError:
                                pass
                        res = _call_with_supported_kwargs(
                            compile_cadru_package_with_harness,
                            {
                                "pkg_data": pkg_data,
                                "frame_images_b64": frames_b64,
                                "runs_root": RUNS_DIR,
                                "lang_label": lang_label,
                                "style_refs_b64": style_refs_b64,
                                "ocr_texts_extra": ocr_texts_extra,
                                "chapter_cards": chapter_cards,
                                "slug": slug or None,
                                "session_dir": session_dir,
                                "style_spec_sha256": style_spec_sha256,
                                "selected_chapters": selected_chapters,
                                "job_id": job_id,
                            },
                        )
                    if isinstance(res, dict):
                        sm_len = len(res.get("slides_meta") or [])
                        eng = res.get("engine") or "typst"
                        sm_score = res.get("style_match_score")
                        score_txt = f" style_match={sm_score}" if sm_score is not None else ""
                        tstate["summary"] = f"engine={eng} slides={sm_len}{score_txt}"
                except Exception as inner_exc:
                    tstate["error"] = str(inner_exc)[:300]
                    raise
            if isinstance(res, dict):
                res.setdefault("job_id", job_id)
                _bust_compile_urls(res)
            return self._json(200, res)
        except (ValueError, json.JSONDecodeError) as e:
            compile_err = str(e) or "invalid compile_deck payload"
            return self._json(400, {"error": compile_err})
        except FileNotFoundError as e:
            compile_err = str(e)
            return self._json(404, {"error": compile_err})
        except LLMNotAuthenticatedError as e:
            compile_err = str(e)
            return self._json(401, {"error": compile_err, "code": "auth_required"})
        except Exception as e:  # noqa: BLE001
            compile_err = str(e)[:500]
            return self._json(500, {"error": compile_err})
        finally:
            if job_id:
                _finalize_compile_status(job_id, error=compile_err)

    def _compile_infographic(self):
        import studio.claude_sdk_engine
        import studio.figure_compiler
        import studio.infographic_critic
        import studio.infographic_engine
        import studio.style_engine
        import studio.typst_engine
        import studio.visual_diagrams

        _maybe_dev_reload(
            studio.style_engine,
            studio.typst_engine,
            studio.figure_compiler,
            studio.visual_diagrams,
            studio.infographic_critic,
            studio.claude_sdk_engine,
            studio.infographic_engine,
        )
        from studio.claude_sdk_engine import LLMNotAuthenticatedError
        from studio.infographic_engine import compile_infographic_with_harness
        from studio.typst_harness import compile_job_context

        job_id: str | None = None
        compile_err: str | None = None
        try:
            req = json.loads(self._body(80 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            job_id = str(req.get("job_id") or f"info_{uuid.uuid4().hex[:10]}")
            _record_compile_error(job_id, None)
            lang_label = str(req.get("lang") or "English")
            slug = _sanitize_slug(req.get("slug"))
            selected_chapters = req.get("selected_chapters")
            style_spec_sha256 = str(req.get("style_spec_sha256") or "").strip() or None
            raw_ifp = req.get("include_framed_photos")
            include_framed_photos = None if raw_ifp is None else bool(raw_ifp)

            session_dir: Path | None = None
            loaded_spec: dict[str, Any] | None = None
            loaded_ledger: dict[str, Any] | None = None
            if slug and not req.get("pkg"):
                loaded = _load_session_compile_inputs(slug, selected_chapters=selected_chapters, runs_root=RUNS_DIR)
                pkg_data = loaded["pkg_data"]
                frames_b64 = loaded["frames_b64"]
                ocr_texts_extra = loaded["ocr_texts"]
                style_refs_b64 = req.get("style_refs_b64") or []
                chapter_cards = req.get("chapter_cards") or []
                session_dir = loaded["session_dir"]
                loaded_spec = loaded.get("style_spec")
                loaded_ledger = loaded.get("ledger")
            else:
                pkg_data = req.get("pkg") or {}
                frames_b64 = req.get("frames_b64") or {}
                style_refs_b64 = req.get("style_refs_b64") or []
                chapter_cards = req.get("chapter_cards") or []
                ocr_texts_extra = req.get("ocr_texts") or []
                if slug and (RUNS_DIR / slug / "session" / "session.json").is_file():
                    session_dir = RUNS_DIR / slug / "session"

            trace_slug = slug or (
                _slugify(str((pkg_data.get("video") or {}).get("nume") or (pkg_data.get("video") or {}).get("name") or "video"))
                if isinstance(pkg_data, dict)
                else ""
            )

            with _llm_trace_scope(trace_slug, "compile_infographic", job_id=job_id) as tstate, compile_job_context(job_id):
                try:
                    res = None
                    if session_dir is not None and (session_dir / "session.json").is_file():
                        try:
                            _info_v6_mod = importlib.import_module("studio.infographic_html_engine")
                            _maybe_dev_reload(_info_v6_mod)
                            compile_infographic_html_v6 = _info_v6_mod.compile_infographic_html_v6

                            res = _call_with_supported_kwargs(
                                compile_infographic_html_v6,
                                {
                                    "pkg_data": pkg_data,
                                    "frame_images_b64": frames_b64,
                                    "runs_root": RUNS_DIR,
                                    "lang_label": lang_label,
                                    "slug": slug or None,
                                    "session_dir": session_dir,
                                    "style_spec": loaded_spec,
                                    "ledger": loaded_ledger,
                                    "style_spec_sha256": style_spec_sha256,
                                    "selected_chapters": selected_chapters,
                                    "job_id": job_id,
                                    "include_framed_photos": include_framed_photos,
                                },
                            )
                        except LLMNotAuthenticatedError:
                            raise
                        except Exception as v6_exc:  # noqa: BLE001
                            _append_trace_log(
                                tstate.get("trace_path"),
                                f"[compile] WARN compile_infographic_html_v6 failed ({type(v6_exc).__name__}: {str(v6_exc)[:240]}); falling back to legacy Typst infographic",
                            )
                            res = None

                    if res is None:
                        res = _call_with_supported_kwargs(
                            compile_infographic_with_harness,
                            {
                                "pkg_data": pkg_data,
                                "frame_images_b64": frames_b64,
                                "runs_root": RUNS_DIR,
                                "lang_label": lang_label,
                                "style_refs_b64": style_refs_b64,
                                "chapter_cards": chapter_cards,
                                "ocr_texts_extra": ocr_texts_extra,
                                "slug": slug or None,
                                "session_dir": session_dir,
                                "style_spec_sha256": style_spec_sha256,
                                "selected_chapters": selected_chapters,
                                "job_id": job_id,
                            },
                        )
                    if isinstance(res, dict):
                        eng = res.get("engine") or "typst"
                        sm_score = res.get("style_match_score")
                        score_txt = f" style_match={sm_score}" if sm_score is not None else ""
                        tstate["summary"] = (
                            f"engine={eng} shape={res.get('content_shape') or '?'} "
                            f"size={res.get('width_px') or 0}x{res.get('height_px') or 0} "
                            f"critic={res.get('critic_verdict') or '-'}{score_txt}"
                        )
                except Exception as inner_exc:
                    tstate["error"] = str(inner_exc)[:300]
                    raise
            if isinstance(res, dict):
                res.setdefault("job_id", job_id)
                _bust_compile_urls(res)
            return self._json(200, res)
        except (ValueError, json.JSONDecodeError) as e:
            compile_err = str(e) or "invalid compile_infographic payload"
            return self._json(400, {"error": compile_err})
        except FileNotFoundError as e:
            compile_err = str(e)
            return self._json(404, {"error": compile_err})
        except LLMNotAuthenticatedError as e:
            compile_err = str(e)
            return self._json(401, {"error": compile_err, "code": "auth_required"})
        except Exception as e:  # noqa: BLE001
            compile_err = str(e)[:500]
            return self._json(500, {"error": compile_err})
        finally:
            if job_id:
                _finalize_compile_status(job_id, error=compile_err)

    def _compile_charts(self):
        import studio.charts_engine
        import studio.claude_sdk_engine
        import studio.figure_compiler
        import studio.style_engine

        _maybe_dev_reload(
            studio.style_engine,
            studio.figure_compiler,
            studio.claude_sdk_engine,
            studio.charts_engine,
        )
        from studio.charts_engine import compile_data_charts_with_harness
        from studio.claude_sdk_engine import LLMNotAuthenticatedError
        from studio.typst_harness import compile_job_context

        job_id: str | None = None
        compile_err: str | None = None
        try:
            req = json.loads(self._body(40 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            job_id = str(req.get("job_id") or f"charts_{uuid.uuid4().hex[:10]}")
            _record_compile_error(job_id, None)
            lang_label = str(req.get("lang") or "English")
            slug = _sanitize_slug(req.get("slug"))
            selected_chapters = req.get("selected_chapters")
            style_spec_sha256 = str(req.get("style_spec_sha256") or "").strip() or None

            session_dir: Path | None = None
            if slug and not req.get("pkg"):
                loaded = _load_session_compile_inputs(
                    slug,
                    selected_chapters=selected_chapters,
                    runs_root=RUNS_DIR,
                    include_frame_b64=False,
                )
                pkg_data = loaded["pkg_data"]
                extracted_figures = req.get("extracted_figures") or []
                style_refs_b64 = req.get("style_refs_b64") or []
                session_dir = loaded["session_dir"]
            else:
                pkg_data = req.get("pkg") or {}
                extracted_figures = req.get("extracted_figures") or []
                style_refs_b64 = req.get("style_refs_b64") or []
                if slug and (RUNS_DIR / slug / "session" / "session.json").is_file():
                    session_dir = RUNS_DIR / slug / "session"

            trace_slug = slug or (
                _slugify(str((pkg_data.get("video") or {}).get("nume") or (pkg_data.get("video") or {}).get("name") or "video"))
                if isinstance(pkg_data, dict)
                else ""
            )

            with _llm_trace_scope(trace_slug, "compile_charts", job_id=job_id) as tstate, compile_job_context(job_id):
                try:
                    res = _call_with_supported_kwargs(
                        compile_data_charts_with_harness,
                        {
                            "pkg_data": pkg_data,
                            "extracted_figures": extracted_figures,
                            "runs_root": RUNS_DIR,
                            "lang_label": lang_label,
                            "style_refs_b64": style_refs_b64,
                            "slug": slug or None,
                            "session_dir": session_dir,
                            "style_spec_sha256": style_spec_sha256,
                            "selected_chapters": selected_chapters,
                            "job_id": job_id,
                        },
                    )
                    if isinstance(res, dict):
                        tstate["summary"] = (
                            f"tier={res.get('tier') or '?'} status={res.get('status') or '?'} "
                            f"charts={len(res.get('charts') or [])}"
                        )
                except Exception as inner_exc:
                    tstate["error"] = str(inner_exc)[:300]
                    raise
            if isinstance(res, dict):
                res.setdefault("job_id", job_id)
                _bust_compile_urls(res)
            return self._json(200, res)
        except (ValueError, json.JSONDecodeError) as e:
            compile_err = str(e) or "invalid compile_charts payload"
            return self._json(400, {"error": compile_err})
        except FileNotFoundError as e:
            compile_err = str(e)
            return self._json(404, {"error": compile_err})
        except LLMNotAuthenticatedError as e:
            compile_err = str(e)
            return self._json(401, {"error": compile_err, "code": "auth_required"})
        except Exception as e:  # noqa: BLE001
            compile_err = str(e)[:500]
            return self._json(500, {"error": compile_err})
        finally:
            if job_id:
                _finalize_compile_status(job_id, error=compile_err)

    def _edit_designer_slide(self):
        from studio.claude_sdk_engine import LLMNotAuthenticatedError, rewrite_designer_slide_with_harness

        try:
            req = json.loads(self._body(2 << 20))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            slug = _sanitize_slug(req.get("slug"))
            if not slug:
                return self._json(400, {"error": "valid slug is required"})
            instruction = str(req.get("instruction") or "").strip()
            if not instruction:
                return self._json(400, {"error": "edit instruction is required"})
            runs_resolved = RUNS_DIR.resolve()
            rdir = (runs_resolved / slug).resolve()
            v6p = rdir / "deck_v6_state.json"
            bp = rdir / "bundle.json"
            is_v6 = v6p.is_file() and (not bp.is_file() or _safe_mtime(v6p) >= _safe_mtime(bp))
            if not rdir.is_relative_to(runs_resolved) or (not is_v6 and not (rdir / "bundle.json").is_file()):
                return self._json(404, {"error": "presentation not found on disk"})
            slide_num = max(1, _safe_int(req.get("slide_num"), 1))
            with _llm_trace_scope(slug, f"edit_slide_{slide_num:02d}") as tstate:
                try:
                    if is_v6:
                        _deck_v6_mod = importlib.import_module("studio.deck_html_engine")
                        _maybe_dev_reload(_deck_v6_mod)
                        edit_deck_slide_html_v6 = _deck_v6_mod.edit_deck_slide_html_v6

                        res = edit_deck_slide_html_v6(
                            run_dir=rdir,
                            slide_num=slide_num,
                            instruction=instruction,
                        )
                    else:
                        res = rewrite_designer_slide_with_harness(
                            run_dir=rdir,
                            slide_num=slide_num,
                            instruction=instruction,
                        )
                    if isinstance(res, dict):
                        tstate["summary"] = (
                            f"engine={'html_v6' if is_v6 else 'typst'} "
                            f"slide={slide_num} title={str(res.get('title') or '')[:40]}"
                        )
                        _bust_compile_urls(res)
                except Exception as inner_exc:
                    tstate["error"] = str(inner_exc)[:300]
                    raise
            return self._json(200, res)
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid request"})
        except LLMNotAuthenticatedError as e:
            return self._json(401, {"error": str(e), "code": "auth_required"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:400]})

    def _save_key(self):
        from studio.claude_sdk_engine import claude_sdk_status

        try:
            req = json.loads(self._body(8192))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            k = str(req.get("key") or "").strip()
            if not (k.startswith("sk-ant-") or k.startswith("AIza")):
                return self._json(400, {"error": "API key must start with sk-ant- (Anthropic) or AIza (Gemini)"})
            atomic_write_text(KEY_FILES[0], k + "\n")
            if k.startswith("sk-ant-"):
                os.environ["ANTHROPIC_API_KEY"] = k
            else:
                os.environ["GEMINI_API_KEY"] = k
            return self._json(200, {"ok": True, "claude_sdk": claude_sdk_status()})
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": str(e)[:200]})

    def _fetch(self):
        try:
            req = json.loads(self._body(8192))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            url = str(req.get("url") or "").strip()
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {"error": "invalid request"})
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.netloc:
            return self._json(400, {"error": "provide a valid http(s) URL"})
        if not ytdlp_cmd():
            return self._json(500, {"error": "yt-dlp is missing: pip install -U yt-dlp"})
        jid = uuid.uuid4().hex
        with LOCK:
            _prune_job_dict(JOBS)
            JOBS[jid] = {"state": "running", "pct": 0.0, "title": "", "speed": "", "stage": "downloading"}
        threading.Thread(target=run_job, args=(jid, url), daemon=True).start()
        self._json(200, {"id": jid})

    def _ocr(self):
        try:
            sizes = [int(x) for x in (self.headers.get("X-Sizes") or "").split(",") if x]
            body = self._body(OCR_MAX_BYTES)
            if not sizes or len(sizes) > OCR_MAX_IMAGES or sum(sizes) != len(body) or min(sizes) <= 0:
                raise ValueError("X-Sizes header does not match request body")
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        blobs, p = [], 0
        for s in sizes:
            blobs.append(body[p : p + s])
            p += s
        try:
            want_acc = "level=accurate" in (urlparse(self.path).query or "")
            level = "accurate" if (want_acc and len(blobs) <= OCR_ACCURATE_MAX_IMAGES) else "fast"
            lines, faces = run_ocr_full(blobs, level)
            return self._json(200, {"lines": lines, "faces": faces, "level": level})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:400]})

    def _asr(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query or "").items() if v}
        lang = q.get("lang", "en").lower()
        if lang != "auto" and not re.fullmatch(r"[a-z]{2,3}([-_][a-z0-9]{2,8})*", lang):
            return self._json(400, {"error": "invalid language code"})
        if lang != "auto":
            lang = lang[:2]
        if not shutil.which("ffmpeg"):
            return self._json(500, {"error": "ffmpeg is missing: brew install ffmpeg", "code": "unavailable"})
        if jid := q.get("job"):
            job_state = None
            job_path = None
            if re.fullmatch(r"[0-9a-f]{32}", jid):
                with LOCK:
                    job = JOBS.get(jid)
                    if job:
                        job_state = job.get("state")
                        job_path = job.get("path")
            if job_state != "done" or not job_path:
                return self._json(404, {"error": "download job not found"})
            video, owned = Path(str(job_path)), False
        else:
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"error": "invalid Content-Length header"})
            if n <= 0 or n > ASR_MAX_BYTES:
                return self._json(400, {"error": "request body missing or too large"})
            video, owned = WORK / f"in_{uuid.uuid4().hex}", True
            try:
                with video.open("wb") as f:
                    while n > 0:
                        chunk = self.rfile.read(min(n, 4 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        n -= len(chunk)
            except Exception as e:  # noqa: BLE001
                video.unlink(missing_ok=True)
                return self._json(400, {"error": f"failed to read upload: {str(e)[:200]}"})
        aid = uuid.uuid4().hex
        with ASR_LOCK:
            _prune_job_dict(ASR_JOBS)
            ASR_JOBS[aid] = {"state": "running", "dur": 0.0, "segments": [], "audio_peaks": [], "status": "", "engine": ""}
        threading.Thread(target=run_asr, args=(aid, video, lang, owned), daemon=True).start()
        self._json(200, {"id": aid})

    def _select(self):
        try:
            req = json.loads(self._body(SELECT_MAX_BYTES))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            return self._json(200, run_claude(req))
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid request"})
        except RuntimeError as e:
            return self._json(502, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_state(self):
        try:
            eval_judges, _, _ = _load_eval_modules()
            store = _get_eval_store()
            jobs = _get_eval_jobs()
            return self._json(
                200,
                {
                    "ok": True,
                    "judge_status": eval_judges.get_judge_status(),
                    "judge_mode": _EVAL_SETTINGS.get("judge_mode", "auto_panel"),
                    "judge_modes": list(getattr(eval_judges, "JUDGE_MODES", ())),
                    "axes": eval_judges.AXIS_META,
                    "vertical_axes": eval_judges.VERTICAL_AXES,
                    "benchmark": store.list_benchmark(),
                    "snapshots": store.list_snapshots(),
                    "leaderboard": store.get_leaderboard(),
                    "jobs": jobs.list_jobs(),
                },
            )
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_settings(self):
        try:
            eval_judges, _, _ = _load_eval_modules()
            req = json.loads(self._body(16384))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            raw_key = req.get("gemini_api_key")
            if raw_key is not None:
                if not isinstance(raw_key, str):
                    return self._json(400, {"error": "gemini_api_key must be a string"})
                key = raw_key.strip()
                if key:
                    if re.search(r"[\s\x00]", key) or len(key) < 12:
                        return self._json(400, {"error": "invalid Gemini API key format"})
                    atomic_write_text(GEMINI_KEY_FILE, key + "\n")
                    os.chmod(GEMINI_KEY_FILE, 0o600)
                    os.environ["GEMINI_API_KEY"] = key
            raw_mode = req.get("judge_mode")
            if raw_mode is not None:
                jm = str(raw_mode).strip()
                allowed_modes = tuple(getattr(eval_judges, "JUDGE_MODES", ("auto_panel", "claude_haiku", "claude_sonnet", "gemini_flash")))
                if jm not in allowed_modes:
                    return self._json(400, {"error": f"unsupported judge_mode '{jm}'"})
                _EVAL_SETTINGS["judge_mode"] = jm
            return self._json(
                200,
                {
                    "ok": True,
                    "judge_status": eval_judges.get_judge_status(),
                    "judge_mode": _EVAL_SETTINGS.get("judge_mode", "auto_panel"),
                },
            )
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid eval settings payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_ingest_url(self):
        try:
            _, _, eval_runner = _load_eval_modules()
            jobs = _get_eval_jobs()
            req = json.loads(self._body(16384))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            url = str(req.get("url") or "").strip()
            parsed_u = urlparse(url)
            if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
                return self._json(400, {"error": "provide a valid http(s) URL"})
            genre = str(req.get("genre") or "General").strip()[:120] or "General"
            title = str(req.get("title") or "").strip()[:160] or None
            slug_hint = _slugify(title or parsed_u.path or url)

            def _job_fn(progress_cb=None):
                return eval_runner.ingest_video_server_side(
                    RUNS_DIR,
                    youtube_url=url,
                    title=title,
                    genre=genre,
                    progress_cb=progress_cb,
                )

            job_id = _submit_eval_job(jobs, "ingest_url", slug_hint, _job_fn)
            return self._json(200, {"ok": True, "job_id": job_id})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid ingest_url payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_ingest_file(self):
        dest_path: Path | None = None
        try:
            _, _, eval_runner = _load_eval_modules()
            jobs = _get_eval_jobs()
            dest_path, genre, title = _stream_eval_upload(self, RUNS_DIR)
            slug_hint = _slugify(title or dest_path.stem)

            def _job_fn(progress_cb=None, _path=dest_path, _title=title, _genre=genre):
                return eval_runner.ingest_video_server_side(
                    RUNS_DIR,
                    local_video_path=_path,
                    title=_title,
                    genre=_genre,
                    progress_cb=progress_cb,
                )

            job_id = _submit_eval_job(jobs, "ingest_file", slug_hint, _job_fn)
            return self._json(200, {"ok": True, "job_id": job_id})
        except ValueError as e:
            if dest_path is not None:
                dest_path.unlink(missing_ok=True)
            return self._json(400, {"error": str(e) or "invalid video upload"})
        except Exception as e:  # noqa: BLE001
            if dest_path is not None:
                dest_path.unlink(missing_ok=True)
            return self._json(500, {"error": str(e)[:500]})

    def _eval_run(self):
        try:
            eval_judges, _, eval_runner = _load_eval_modules()
            jobs = _get_eval_jobs()
            req = json.loads(self._body(32768))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            slug = _sanitize_slug(req.get("slug"))
            if not slug:
                return self._json(400, {"error": "valid slug is required"})
            if not (RUNS_DIR / slug / "session" / "session.json").is_file():
                return self._json(404, {"error": f"session not found for slug '{slug}'"})
            mode = str(req.get("mode") or "eval_only").strip()
            if mode not in ("eval_only", "full_e2e"):
                return self._json(400, {"error": "mode must be 'eval_only' or 'full_e2e'"})
            version_tag = str(req.get("version_tag") or "").strip()[:64]
            if not version_tag:
                version_tag = "v6.3-baseline" if mode == "eval_only" else "v6.3-run"
            judge_mode = str(req.get("judge_mode") or _EVAL_SETTINGS.get("judge_mode", "auto_panel")).strip()
            allowed_modes = tuple(getattr(eval_judges, "JUDGE_MODES", ("auto_panel", "claude_haiku", "claude_sonnet", "gemini_flash")))
            if judge_mode not in allowed_modes:
                return self._json(400, {"error": f"unsupported judge_mode '{judge_mode}'"})

            raw_verts = req.get("verticals")
            verticals: list[str] | None = None
            if raw_verts is not None:
                if not isinstance(raw_verts, list):
                    return self._json(400, {"error": "verticals must be an array"})
                verticals = [str(v).strip() for v in raw_verts if str(v).strip() in ("deck", "infographic", "charts")]
                if not verticals:
                    return self._json(400, {"error": "at least one valid vertical is required"})
            force_style_preview = bool(req.get("force_style_preview", False))

            if mode == "eval_only":
                def _job_fn(progress_cb=None):
                    return eval_runner.evaluate_existing_session(
                        RUNS_DIR,
                        slug,
                        version_tag=version_tag,
                        judge_mode=judge_mode,
                        verticals=verticals,
                        progress_cb=progress_cb,
                    )
            else:
                def _job_fn(progress_cb=None):
                    return eval_runner.run_full_e2e_benchmark(
                        RUNS_DIR,
                        slug,
                        version_tag=version_tag,
                        judge_mode=judge_mode,
                        verticals=verticals,
                        force_style_preview=force_style_preview,
                        progress_cb=progress_cb,
                    )

            job_id = _submit_eval_job(jobs, mode, slug, _job_fn)
            return self._json(200, {"ok": True, "job_id": job_id})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid eval run payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_get_job(self, job_id: str):
        try:
            jobs = _get_eval_jobs()
            job = jobs.get(job_id)
            if not job:
                return self._json(404, {"error": "eval job not found"})
            return self._json(200, {"ok": True, "job": job})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_get_snapshot(self, snapshot_id: str):
        if ".." in snapshot_id or "/" in snapshot_id or "\\" in snapshot_id:
            return self._json(400, {"error": "invalid snapshot_id"})
        try:
            store = _get_eval_store()
            snap = store.get_snapshot(snapshot_id)
            if not snap:
                return self._json(404, {"error": "snapshot not found"})
            return self._json(200, {"ok": True, "snapshot": snap})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_benchmark_remove(self):
        try:
            store = _get_eval_store()
            req = json.loads(self._body(8192))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            slug = _sanitize_slug(req.get("slug"))
            if not slug:
                return self._json(400, {"error": "valid slug is required"})
            removed = store.remove_benchmark_video(slug)
            return self._json(200, {"ok": True, "slug": slug, "removed": bool(removed), "benchmark": store.list_benchmark()})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid remove payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_arena_match(self):
        try:
            eval_judges, _, eval_runner = _load_eval_modules()
            store = _get_eval_store()
            jobs = _get_eval_jobs()
            req = json.loads(self._body(16384))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            snap_a_id = str(req.get("snapshot_a_id") or "").strip()
            snap_b_id = str(req.get("snapshot_b_id") or "").strip()
            vertical = str(req.get("vertical") or "").strip()
            judge_mode = str(req.get("judge_mode") or _EVAL_SETTINGS.get("judge_mode", "auto_panel")).strip()
            if not snap_a_id or not snap_b_id or snap_a_id == snap_b_id:
                return self._json(400, {"error": "two distinct snapshot IDs are required"})
            if vertical not in ("deck", "infographic", "charts"):
                return self._json(400, {"error": "vertical must be deck, infographic, or charts"})
            allowed_modes = tuple(getattr(eval_judges, "JUDGE_MODES", ("auto_panel", "claude_haiku", "claude_sonnet", "gemini_flash")))
            if judge_mode not in allowed_modes:
                return self._json(400, {"error": f"unsupported judge_mode '{judge_mode}'"})
            snap_a = store.get_snapshot(snap_a_id)
            snap_b = store.get_snapshot(snap_b_id)
            if not snap_a or not snap_b:
                return self._json(404, {"error": "one or both snapshots were not found"})
            slug_hint = _sanitize_slug(snap_a.get("slug") or snap_b.get("slug") or "arena") or "arena"

            def _job_fn(progress_cb=None):
                return eval_runner.run_arena_match(
                    RUNS_DIR,
                    snap_a_id,
                    snap_b_id,
                    vertical,
                    judge_mode=judge_mode,
                    progress_cb=progress_cb,
                )

            job_id = _submit_eval_job(jobs, "arena_match", slug_hint, _job_fn)
            return self._json(200, {"ok": True, "job_id": job_id})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid arena match payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_arena_next_pair(self, query: dict[str, list[str]]):
        try:
            store = _get_eval_store()
            raw_v = str((query.get("vertical") or ["all"])[0]).strip().lower()
            if raw_v not in ("", "all", "deck", "infographic", "charts"):
                return self._json(400, {"error": "vertical must be deck, infographic, charts, or all"})
            vert_arg = None if raw_v in ("", "all") else raw_v
            pair = store.get_next_blind_pair(vertical=vert_arg)
            return self._json(200, {"ok": True, "pair": pair})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _eval_arena_vote(self):
        try:
            store = _get_eval_store()
            req = json.loads(self._body(16384))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"})
            pair_token = str(req.get("pair_token") or "").strip()
            choice = str(req.get("choice") or "").strip().lower()
            note = str(req.get("note") or "").strip()[:500]
            if not pair_token:
                return self._json(400, {"error": "pair_token is required"})
            if choice not in ("left", "right", "tie"):
                return self._json(400, {"error": "choice must be 'left', 'right', or 'tie'"})
            res = store.resolve_blind_vote(pair_token, choice, note=note)
            if not isinstance(res, dict):
                return self._json(500, {"error": "unexpected vote response"})
            return self._json(
                200,
                {
                    "ok": True,
                    "vote": res.get("vote"),
                    "revealed": res.get("revealed"),
                    "leaderboard": res.get("leaderboard"),
                },
            )
        except KeyError as e:
            return self._json(404, {"error": str(e) or "blind pair token not found or expired"})
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid arena vote payload"})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]})

    def _podcast_generate(self):
        try:
            req = json.loads(self._body(32768))
            if not isinstance(req, dict):
                return self._json(400, {"error": "JSON object expected"}, cors=True)
            raw_slug = str(req.get("slug") or "").strip()
            slug = _sanitize_slug(raw_slug) if raw_slug else ""
            if raw_slug and not slug:
                return self._json(400, {"error": "invalid slug"}, cors=True)
            video_path = str(req.get("video_path") or "").strip() or None
            if video_path:
                vp_res = Path(video_path).expanduser().resolve()
                runs_res = RUNS_DIR.resolve()
                try:
                    vp_res.relative_to(runs_res)
                except ValueError:
                    return self._json(400, {"error": "video_path must reside inside runs/"}, cors=True)
                video_path = str(vp_res)
            youtube_url = str(req.get("youtube_url") or "").strip() or None
            if not slug and not video_path and not youtube_url:
                return self._json(
                    400,
                    {"error": "slug, video_path, or youtube_url is required"},
                    cors=True,
                )
            tts_provider = str(req.get("tts_provider") or "auto").strip().lower()
            if tts_provider not in ("auto", "kokoro", "say"):
                return self._json(
                    400,
                    {"error": f"unsupported tts_provider '{tts_provider}'"},
                    cors=True,
                )
            voice_a = str(req.get("voice_a") or "af_heart").strip() or "af_heart"
            voice_b = str(req.get("voice_b") or "am_fenrir").strip() or "am_fenrir"
            if not re.match(r"^[a-z]{2}_[a-z0-9_]+$", voice_a):
                return self._json(400, {"error": f"invalid voice_a '{voice_a}'"}, cors=True)
            if not re.match(r"^[a-z]{2}_[a-z0-9_]+$", voice_b):
                return self._json(400, {"error": f"invalid voice_b '{voice_b}'"}, cors=True)
            if voice_b.lower() == "am_adam":
                voice_b = "am_fenrir"
            force = bool(req.get("force", False))
            job_id = _submit_podcast_job(
                slug=slug or None,
                video_path=video_path,
                youtube_url=youtube_url,
                tts_provider=tts_provider,
                voice_a=voice_a,
                voice_b=voice_b,
                force=force,
            )
            return self._json(200, {"ok": True, "job_id": job_id}, cors=True)
        except (ValueError, json.JSONDecodeError) as e:
            return self._json(400, {"error": str(e) or "invalid podcast generate payload"}, cors=True)
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": str(e)[:500]}, cors=True)

    def _podcast_get_job(self, job_id: str):
        snap = _get_podcast_job_snapshot(job_id)
        if not snap:
            return self._json(404, {"ok": False, "error": "podcast job not found"}, cors=True)
        return self._json(200, {"ok": True, "job": snap}, cors=True)

    def _podcast_get_manifest(self, raw_slug: str):
        slug = _sanitize_slug(raw_slug)
        if not slug:
            return self._json(400, {"ok": False, "error": "invalid slug"}, cors=True)
        try:
            podcast_pipeline = importlib.import_module("studio.podcast_pipeline")
            _maybe_dev_reload(podcast_pipeline)
            manifest = podcast_pipeline.load_podcast_manifest(RUNS_DIR, slug)
        except Exception:
            manifest = None
            mp = RUNS_DIR / slug / "podcast_v7" / "podcast_manifest.json"
            if mp.is_file():
                try:
                    raw = json.loads(mp.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        manifest = raw
                except Exception:
                    manifest = None
        if not manifest:
            return self._json(200, {"ok": False, "exists": False, "slug": slug}, cors=True)
        out = dict(manifest)
        out["ok"] = True
        out["exists"] = True
        out.setdefault("slug", slug)
        return self._json(200, out, cors=True)

    def _file(
        self,
        p: Path,
        ctype: str,
        cache_control: str = "no-store",
        *,
        head_only: bool = False,
        cors: bool | None = None,
    ) -> None:
        if not p.is_file():
            return self._json(404, {"error": f"missing {p.name}"})
        size = p.stat().st_size
        is_head = bool(head_only or getattr(self, "_head_only", False))
        use_cors = self._needs_cors() if cors is None else bool(cors)
        range_spec = parse_http_byte_range(self.headers.get("Range"), size)
        try:
            if range_spec == "invalid":
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", "0")
                if use_cors:
                    self._send_cors_headers()
                self.end_headers()
                return

            if isinstance(range_spec, tuple):
                start, end = range_spec
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", cache_control)
                if use_cors:
                    self._send_cors_headers()
                self.end_headers()
                if is_head:
                    return
                with p.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return

            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", cache_control)
            if use_cors:
                self._send_cors_headers()
            self.end_headers()
            if is_head:
                return
            with p.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> None:
    _autoload_gemini_key()
    url = f"http://{HOST}:{PORT}/"
    try:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        if e.errno != 48:
            raise
        print(
            f"Port {PORT} is already in use (Video Deck Studio may already be running). Opening {url}\n"
            f"Check owner with: lsof -nP -iTCP:{PORT} -sTCP:LISTEN"
        )
        if "--no-open" not in sys.argv:
            webbrowser.open(url)
        return
    for src in (OCR_SRC, ASR_SRC):
        threading.Thread(target=tool_binary, args=(src,), daemon=True).start()
    if mlx_metal_available() and (has_mod("parakeet_mlx") or has_mod("mlx_whisper")):
        if "--no-preload" not in sys.argv:
            threading.Thread(target=preload, daemon=True).start()
    else:
        print("ASR: Apple Neural Engine (local, fast).")
    from studio.claude_sdk_engine import claude_sdk_status

    st = claude_sdk_status()
    if st["ready"]:
        print(
            f"Video Deck Studio started: {url}  (temp workspace: {WORK})\n"
            f"LLM Harness active ({st['mode']})."
        )
    else:
        print(
            f"Video Deck Studio started: {url}  (temp workspace: {WORK})\n"
            "Warning: Claude SDK is not authenticated yet (loggedIn: false).\n"
            "Run `claude auth login` in another terminal or paste an API key in the UI."
        )
    print("Press Ctrl+C to stop.")
    if "--no-open" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
