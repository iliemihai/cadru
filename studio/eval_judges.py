"""5-Axis Cross-Family Pure-LLM Evaluation Engine & Blind Pairwise Arena Judge.

Evaluates generated video artifacts (`deck`, `infographic`, `charts`) using
multimodal vision + structured JSON outputs across independent axes:
  1. `narrative_flow`    (content): Full 00:00 -> end arc, causal bridges, ending/payoff, zero [AD] leaks
  2. `visual_geometry`   (visual):  Overlap, clipping, malformed SVG, contrast, typography density
  3. `charts_substance`  (content): Domain-generic quantitative validity; harsh penalty for trivial/filler charts
  4. `diagram_fidelity`  (content): Redrawn diagram fidelity vs Bucket-B `diagram_refs_sheet.jpg`
  5. `style_anti_slop`   (visual):  Video style match vs Bucket-A `style_ref_sheet.jpg` & anti-SaaS-slop purity

Supports dual-provider cross-examination (`gemini-2.5-flash` + `claude-haiku-4-5`),
single-provider modes (`claude_haiku`, `claude_sonnet`, `gemini_flash`), and
position-debiased blind pairwise A vs B evaluation (`order_1: A|B` + `order_2: B|A`).
"""
from __future__ import annotations

import contextvars
import html as html_lib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from studio import claude_sdk_engine

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
GEMINI_KEY_FILE = WORKSPACE_ROOT / ".gemini_key"

JUDGE_MODES: tuple[str, ...] = (
    "auto_panel",
    "claude_haiku",
    "claude_sonnet",
    "gemini_flash",
)

GEMINI_FLASH_MODEL = "gemini-2.5-flash"
CLAUDE_HAIKU_MODEL = "claude-haiku-4-5"
CLAUDE_SONNET_MODEL = "claude-sonnet-5-5"

DEFAULT_JUDGE_TIMEOUT_S = 65.0
MAX_BAND_BYTES = 220 * 1024
MAX_SHEET_BYTES = 220 * 1024
MAX_CHART_BYTES = 180 * 1024

FORBIDDEN_SCHEMA_KEYS: frozenset[str] = frozenset({
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "pattern",
    "multipleOf",
    "uniqueItems",
})

AXIS_META: dict[str, dict[str, Any]] = {
    "narrative_flow": {
        "id": "narrative_flow",
        "label": "Narrative & Coverage",
        "title": "Narrative Thread & Video Coverage",
        "group": "content",
        "verticals": ["deck", "infographic", "charts"],
        "description": (
            "Full 00:00->end arc, causal bridges & ending payoff for deck/infographic; "
            "core-topic alignment, zero entity duplication, and real data payoff for charts; zero [AD] leaks."
        ),
    },
    "visual_geometry": {
        "id": "visual_geometry",
        "label": "Overlap & Geometry",
        "title": "Overlap, Clipping, Typography & Legibility",
        "group": "visual",
        "verticals": ["deck", "infographic", "charts"],
        "description": (
            "Text overlaps, clipped boxes, malformed SVG curves/arrows, unreadable "
            "contrast, wall-of-text density (advisory DOM physics context included)."
        ),
    },
    "charts_substance": {
        "id": "charts_substance",
        "label": "Charts Substance",
        "title": "Substantive Data & Chart Validity",
        "group": "content",
        "verticals": ["charts"],
        "description": (
            "100% domain-generic substantive data check; harshly penalizes trivial/filler "
            "charts (<= 35), raw scientific notation, misleading scales, and wrong chart types."
        ),
    },
    "diagram_fidelity": {
        "id": "diagram_fidelity",
        "label": "Redrawn Diagrams",
        "title": "Redrawn Diagram Fidelity",
        "group": "content",
        "verticals": ["deck", "infographic"],
        "description": (
            "Structural and scientific accuracy vs Bucket-B diagram_refs_sheet.jpg: "
            "clear labels, accurate arrow directions, zero invented relationships."
        ),
    },
    "style_anti_slop": {
        "id": "style_anti_slop",
        "label": "Style & Anti-Slop",
        "title": "Video Style Fidelity & Anti-Slop Purity",
        "group": "visual",
        "verticals": ["deck", "infographic", "charts"],
        "description": (
            "Same-production-team feel vs Bucket-A style_ref_sheet.jpg and absence of "
            "generic SaaS tells (KPI tile grids, monospace timestamp pills, icon-badge cards)."
        ),
    },
}

VERTICAL_AXES: dict[str, list[str]] = {
    "deck": ["narrative_flow", "visual_geometry", "diagram_fidelity", "style_anti_slop"],
    "infographic": ["narrative_flow", "visual_geometry", "diagram_fidelity", "style_anti_slop"],
    "charts": ["narrative_flow", "visual_geometry", "charts_substance", "style_anti_slop"],
}

AXIS_EVAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "score",
        "summary",
        "passed_checks",
        "failed_checks",
        "defects",
        "evidence",
    ],
    "properties": {
        "score": {"type": "number"},
        "summary": {"type": "string"},
        "passed_checks": {"type": "array", "items": {"type": "string"}},
        "failed_checks": {"type": "array", "items": {"type": "string"}},
        "defects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["severity", "location", "issue", "fix"],
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["critical", "high", "medium", "low"],
                    },
                    "location": {"type": "string"},
                    "issue": {"type": "string"},
                    "fix": {"type": "string"},
                },
            },
        },
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
}

PAIRWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "winner",
        "confidence",
        "content_winner",
        "visual_winner",
        "style_winner",
        "rationale",
    ],
    "properties": {
        "winner": {"type": "string", "enum": ["left", "right", "tie"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "content_winner": {"type": "string", "enum": ["left", "right", "tie"]},
        "visual_winner": {"type": "string", "enum": ["left", "right", "tie"]},
        "style_winner": {"type": "string", "enum": ["left", "right", "tie"]},
        "rationale": {"type": "string"},
    },
}

_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_STATUS_LOCK = threading.RLock()


# ==============================================================================
# Schema Validation & Provider Availability
# ==============================================================================

def find_forbidden_schema_keys(obj: Any, path: str = "$") -> list[str]:
    """Return paths of any JSON Schema constraint keywords forbidden by LLM structured output."""
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_SCHEMA_KEYS:
                found.append(f"{path}.{k}")
            found.extend(find_forbidden_schema_keys(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(find_forbidden_schema_keys(item, f"{path}[{idx}]"))
    return found


def _resolve_gemini_api_key() -> str | None:
    """Resolve Gemini API key from env or workspace `.gemini_key` without logging or exposing it."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = (os.environ.get(env_name) or "").strip()
        if val:
            return val
    try:
        if GEMINI_KEY_FILE.is_file():
            for line in GEMINI_KEY_FILE.read_text(encoding="utf-8").splitlines():
                candidate = line.strip()
                if candidate and not candidate.startswith("#"):
                    return candidate
    except OSError:
        pass
    return None


def _check_gemini_sdk() -> bool:
    try:
        from google import genai  # noqa: F401
        from google.genai import types  # noqa: F401
        return True
    except Exception:
        return False


def _resolve_gemini_cli() -> str | None:
    """Locate the official Google `@google/gemini-cli` binary if installed."""
    found = shutil.which("gemini")
    if found and Path(found).is_file():
        return found
    for cand in (
        Path("/opt/homebrew/bin/gemini"),
        Path("/usr/local/bin/gemini"),
        Path.home() / ".npm-global" / "bin" / "gemini",
        Path.home() / ".local" / "bin" / "gemini",
    ):
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


def _is_gemini_cli_logged_in(cli_path: str | None) -> bool:
    """Detect whether `@google/gemini-cli` has cached Google OAuth credentials (no API key needed)."""
    if not cli_path:
        return False
    gem_home = Path.home() / ".gemini"
    for fname in ("oauth_creds.json", "google_accounts.json"):
        p = gem_home / fname
        try:
            if p.is_file() and p.stat().st_size > 20:
                return True
        except OSError:
            pass
    # Also accept settings.json configured for oauth-personal / login-with-google
    settings_p = gem_home / "settings.json"
    try:
        if settings_p.is_file():
            raw = settings_p.read_text(encoding="utf-8", errors="ignore")
            if "oauth" in raw.lower() or "selectedauthtype" in raw.lower():
                return True
    except OSError:
        pass
    return False


def get_judge_status() -> dict[str, Any]:
    """Return provider availability & active judge panel configuration (never leaks keys)."""
    with _STATUS_LOCK:
        gem_key = _resolve_gemini_api_key()
        gem_configured = bool(gem_key)
        gem_sdk_ok = _check_gemini_sdk()
        gem_api_active = gem_configured and gem_sdk_ok

        gem_cli_path = _resolve_gemini_cli()
        gem_cli_logged_in = _is_gemini_cli_logged_in(gem_cli_path)
        gem_cli_active = bool(gem_cli_path and gem_cli_logged_in)

        gem_active = bool(gem_api_active or gem_cli_active)
        gem_provider = "gemini_api" if gem_api_active else ("gemini_cli" if gem_cli_active else None)

        is_cli_fn = getattr(claude_sdk_engine, "is_claude_cli_available", None)
        claude_st: dict[str, Any] = {}
        try:
            claude_st = claude_sdk_engine.claude_sdk_status() or {}
        except Exception:
            claude_st = {}

        if callable(is_cli_fn):
            try:
                claude_available = bool(is_cli_fn())
            except Exception:
                claude_available = False
        else:
            providers_raw = list(claude_st.get("providers") or [])
            claude_available = bool(
                claude_st.get("claude_logged_in")
                or ("claude_agent_sdk" in providers_raw)
                or ("anthropic_api" in providers_raw)
            )

        claude_providers = [
            p for p in (claude_st.get("providers") or [])
            if p in ("claude_agent_sdk", "anthropic_api")
        ]
        if claude_available and not claude_providers:
            claude_providers = ["claude_agent_sdk"]

        available_modes: list[str] = []
        if gem_active or claude_available:
            available_modes.append("auto_panel")
        if claude_available:
            available_modes.extend(["claude_haiku", "claude_sonnet"])
        if gem_active:
            available_modes.append("gemini_flash")

        auto_dual = bool(gem_active and claude_available)
        if auto_dual:
            via = "CLI OAuth" if gem_provider == "gemini_cli" else "API"
            panel_note = f"Dual-provider panel active: Gemini 2.5 Flash ({via}) + Claude Sonnet 5.5 (CLI low)."
        elif claude_available and gem_cli_path and not gem_cli_logged_in:
            panel_note = "Active judge: Claude Sonnet 5.5 (CLI low) · run `gemini` in Terminal once for dual panel."
        elif claude_available and not gem_configured:
            panel_note = "Active judge: Claude Sonnet 5.5 (CLI low) · login `gemini` CLI or add GEMINI_API_KEY for dual panel."
        elif claude_available and not gem_sdk_ok:
            panel_note = "Active judge: Claude Sonnet 5.5 (CLI low) · google.genai package unavailable."
        elif gem_active:
            via = "CLI OAuth" if gem_provider == "gemini_cli" else "API"
            panel_note = f"Single-provider mode: Gemini 2.5 Flash ({via}; Claude CLI unavailable)."
        else:
            panel_note = "No LLM judge backend authenticated."

        return {
            "gemini_configured": gem_configured,
            "gemini_sdk_installed": gem_sdk_ok,
            "gemini_cli_installed": bool(gem_cli_path),
            "gemini_cli_path": gem_cli_path,
            "gemini_cli_logged_in": gem_cli_logged_in,
            "gemini_provider": gem_provider,
            "gemini_active": gem_active,
            "gemini_model": GEMINI_FLASH_MODEL,
            "claude_available": claude_available,
            "claude_logged_in": bool(claude_st.get("claude_logged_in", claude_available)),
            "claude_cli_path": claude_st.get("cli_path"),
            "claude_providers": claude_providers,
            "claude_models": [CLAUDE_SONNET_MODEL, CLAUDE_HAIKU_MODEL],
            "auto_panel_dual": auto_dual,
            "available_modes": available_modes,
            "default_mode": "claude_sonnet" if (claude_available and not auto_dual) else "auto_panel",
            "panel_note": panel_note,
        }


# ==============================================================================
# Low-Level LLM Provider Calls (Strict Schema & Secret Hygiene)
# ==============================================================================

def _submit_with_context(pool: ThreadPoolExecutor, fn: Any, *args: Any, **kwargs: Any) -> Any:
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args, **kwargs)


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    s_idx, e_idx = txt.find("{"), txt.rfind("}")
    if s_idx >= 0 and e_idx > s_idx:
        parsed = json.loads(txt[s_idx : e_idx + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM judge response did not contain a valid JSON object")


def _clamp_score(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN check
        return default
    return round(max(0.0, min(100.0, num)), 1)


def _normalize_axis_result(raw: dict[str, Any], *, model_label: str, elapsed_s: float) -> dict[str, Any]:
    defects_in = raw.get("defects") if isinstance(raw.get("defects"), list) else []
    defects_out: list[dict[str, str]] = []
    for d in defects_in:
        if not isinstance(d, dict):
            continue
        sev = str(d.get("severity") or "medium").strip().lower()
        if sev not in _SEVERITY_ORDER:
            sev = "medium"
        issue = str(d.get("issue") or "").strip()
        if not issue:
            continue
        defects_out.append({
            "severity": sev,
            "location": str(d.get("location") or "General").strip(),
            "issue": issue,
            "fix": str(d.get("fix") or "").strip(),
        })
    defects_out.sort(key=lambda x: _SEVERITY_ORDER.get(x["severity"], 9))

    return {
        "score": _clamp_score(raw.get("score"), 0.0),
        "summary": str(raw.get("summary") or "").strip(),
        "passed_checks": [str(x).strip() for x in (raw.get("passed_checks") or []) if str(x).strip()],
        "failed_checks": [str(x).strip() for x in (raw.get("failed_checks") or []) if str(x).strip()],
        "defects": defects_out,
        "evidence": [str(x).strip() for x in (raw.get("evidence") or []) if str(x).strip()],
        "model": model_label,
        "elapsed_s": round(elapsed_s, 2),
    }


def _call_gemini_cli(
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str,
    image_files: list[Path],
    *,
    timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
) -> dict[str, Any]:
    """Run structured multimodal evaluation via `@google/gemini-cli` (Google OAuth, zero API key)."""
    gemini_bin = _resolve_gemini_cli()
    if not gemini_bin:
        raise RuntimeError("`gemini` CLI is not installed (`npm install -g @google/gemini-cli`)")

    valid_imgs = [Path(p).resolve() for p in image_files if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    img_dirs = sorted({str(p.parent) for p in valid_imgs})
    cwd_dir = img_dirs[0] if img_dirs else str(WORKSPACE_ROOT)

    img_block = ""
    if valid_imgs:
        refs = "\n".join(f"- Read and inspect this image file: {p}" for p in valid_imgs)
        img_block = f"\n\nIMAGES TO INSPECT FIRST (use your file-read tool on every path below before scoring):\n{refs}\n"

    schema_str = json.dumps(schema, ensure_ascii=False)
    full_prompt = (
        f"{system_prompt}\n"
        f"{img_block}\n"
        f"{prompt}\n\n"
        f"OUTPUT REQUIREMENT: Respond with ONLY a single valid JSON object (no markdown fences, no extra prose) "
        f"strictly matching this JSON Schema:\n{schema_str}\n"
    )

    cmd = [gemini_bin, "-m", GEMINI_FLASH_MODEL, "-o", "json", "-y"]
    for d in img_dirs:
        cmd.extend(["--include-directories", d])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        input=full_prompt,
        capture_output=True,
        text=True,
        cwd=cwd_dir,
        timeout=max(15.0, float(timeout_s)),
    )
    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip()[:300]
        raise RuntimeError(f"gemini CLI exited {proc.returncode}: {err_snip}")

    raw_out = (proc.stdout or "").strip()
    result_obj: dict[str, Any] | None = None
    try:
        outer = json.loads(raw_out)
        if isinstance(outer, dict) and isinstance(outer.get("response"), str):
            result_obj = _extract_json_dict(outer["response"])
        elif isinstance(outer, dict) and any(k in outer for k in (schema.get("required") or [])):
            result_obj = outer
    except Exception:
        result_obj = None
    if result_obj is None:
        result_obj = _extract_json_dict(raw_out)

    return {
        "result": result_obj,
        "model": GEMINI_FLASH_MODEL,
        "provider": "gemini_cli",
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _call_gemini_flash(
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str,
    image_files: list[Path],
    *,
    timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
) -> dict[str, Any]:
    """Run structured multimodal evaluation on Gemini 2.5 Flash via API key OR `gemini` CLI OAuth."""
    bad_keys = find_forbidden_schema_keys(schema)
    if bad_keys:
        raise ValueError(f"Schema contains forbidden keys: {bad_keys}")

    api_key = _resolve_gemini_api_key()
    if not api_key:
        if _resolve_gemini_cli():
            return _call_gemini_cli(prompt, schema, system_prompt, image_files, timeout_s=timeout_s)
        raise RuntimeError("Neither GEMINI_API_KEY nor authenticated `gemini` CLI is available")

    from google import genai
    from google.genai import types

    t0 = time.monotonic()
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(max(5.0, timeout_s) * 1000)),
        )
    except Exception:
        client = genai.Client(api_key=api_key)

    contents: list[Any] = []
    for p in image_files:
        if not p or not Path(p).is_file() or Path(p).stat().st_size <= 0:
            continue
        mtype = "image/png" if Path(p).suffix.lower() == ".png" else "image/jpeg"
        contents.append(types.Part.from_bytes(data=Path(p).read_bytes(), mime_type=mtype))
    contents.append(prompt)

    cfg = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        response_json_schema=schema,
        temperature=0.1,
    )
    resp = client.models.generate_content(
        model=GEMINI_FLASH_MODEL,
        contents=contents,
        config=cfg,
    )
    parsed = getattr(resp, "parsed", None)
    if isinstance(parsed, dict):
        result_obj = parsed
    else:
        result_obj = _extract_json_dict(getattr(resp, "text", "") or "")
    return {
        "result": result_obj,
        "model": GEMINI_FLASH_MODEL,
        "provider": "gemini_api",
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _call_claude_judge(
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str,
    image_files: list[Path],
    *,
    model: str = CLAUDE_SONNET_MODEL,
    timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
) -> dict[str, Any]:
    """Run strictly isolated Claude Haiku 4.5 / Sonnet 5.5 evaluation via `query_claude_sdk_json`."""
    bad_keys = find_forbidden_schema_keys(schema)
    if bad_keys:
        raise ValueError(f"Schema contains forbidden keys: {bad_keys}")

    valid_imgs = [Path(p) for p in image_files if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    prefer_prov: str | None = "claude_agent_sdk"
    try:
        st = claude_sdk_engine.claude_sdk_status() or {}
        provs = list(st.get("providers") or [])
        if "claude_agent_sdk" in provs:
            prefer_prov = "claude_agent_sdk"
        elif "anthropic_api" in provs:
            prefer_prov = "anthropic_api"
    except Exception:
        pass

    t0 = time.monotonic()
    out = claude_sdk_engine.query_claude_sdk_json(
        prompt=prompt,
        schema=schema,
        system_prompt=system_prompt,
        image_files=valid_imgs,
        effort="low",
        model=model,
        prefer_provider=prefer_prov,
        timeout_s=timeout_s,
    )
    res = out.get("result")
    if not isinstance(res, dict):
        raise ValueError("Claude judge returned non-dict result")
    return {
        "result": res,
        "model": str(out.get("model") or model),
        "provider": str(out.get("provider") or "claude_agent_sdk"),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def _run_judge_call(
    *,
    judge_mode: str,
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str,
    image_files: list[Path],
    timeout_s: float = DEFAULT_JUDGE_TIMEOUT_S,
) -> tuple[dict[str, dict[str, Any]], list[str], str]:
    """Execute one evaluation request under the requested judge_mode.

    Returns `(raw_by_judge_key, judges_used, panel_note)` where judge keys are
    from `("gemini_flash", "claude_haiku", "claude_sonnet")`.
    """
    mode = judge_mode if judge_mode in JUDGE_MODES else "auto_panel"

    if mode == "gemini_flash":
        out = _call_gemini_flash(prompt, schema, system_prompt, image_files, timeout_s=timeout_s)
        return {"gemini_flash": out}, [GEMINI_FLASH_MODEL], "Single judge: Gemini 2.5 Flash."

    if mode == "claude_haiku":
        out = _call_claude_judge(
            prompt, schema, system_prompt, image_files, model=CLAUDE_HAIKU_MODEL, timeout_s=timeout_s
        )
        return {"claude_haiku": out}, [CLAUDE_HAIKU_MODEL], "Single judge: Claude Haiku 4.5."

    if mode == "claude_sonnet":
        out = _call_claude_judge(
            prompt, schema, system_prompt, image_files, model=CLAUDE_SONNET_MODEL, timeout_s=timeout_s
        )
        return {"claude_sonnet": out}, [CLAUDE_SONNET_MODEL], "Single judge: Claude Sonnet 5.5 (low effort)."

    # auto_panel
    status = get_judge_status()
    if status["gemini_active"]:
        results: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_gem = _submit_with_context(
                pool,
                _call_gemini_flash,
                prompt,
                schema,
                system_prompt,
                image_files,
                timeout_s=timeout_s,
            )
            f_cld = _submit_with_context(
                pool,
                _call_claude_judge,
                prompt,
                schema,
                system_prompt,
                image_files,
                model=CLAUDE_SONNET_MODEL,
                timeout_s=timeout_s,
            )
            try:
                results["gemini_flash"] = f_gem.result()
            except Exception as exc:
                errors.append(f"gemini_flash: {type(exc).__name__}: {str(exc)[:120]}")
            try:
                results["claude_sonnet"] = f_cld.result()
            except Exception as exc:
                errors.append(f"claude_sonnet: {type(exc).__name__}: {str(exc)[:120]}")

        if not results:
            raise RuntimeError(f"Both auto_panel judges failed: {' | '.join(errors)}")

        judges_used = [
            GEMINI_FLASH_MODEL if k == "gemini_flash" else CLAUDE_SONNET_MODEL
            for k in results
        ]
        if len(results) == 2:
            note = "Dual-provider panel: Gemini 2.5 Flash + Claude Sonnet 5.5 (low)."
        else:
            note = f"Degraded panel ({judges_used[0]} only): {'; '.join(errors)}"
        return results, judges_used, note

    # Gemini absent -> Claude Sonnet 5.5 (low) via Claude CLI cleanly
    out = _call_claude_judge(
        prompt, schema, system_prompt, image_files, model=CLAUDE_SONNET_MODEL, timeout_s=timeout_s
    )
    return (
        {"claude_sonnet": out},
        [CLAUDE_SONNET_MODEL],
        status.get("panel_note") or "Active judge: Claude Sonnet 5.5 (CLI low).",
    )


# ==============================================================================
# Full-Video Stratified Transcript Builder
# ==============================================================================

def _fmt_tc(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _sample_segments_to_budget(
    segments: list[dict[str, Any]],
    budget_chars: int,
    *,
    mode: str = "uniform",
) -> list[str]:
    """Select formatted `[MM:SS] text` lines from `segments` fitting within `budget_chars`."""
    if budget_chars <= 0 or not segments:
        return []

    formatted: list[str] = []
    for seg in segments:
        t_s = float(seg.get("t_s") if seg.get("t_s") is not None else (seg.get("start_s") or seg.get("start") or 0.0))
        txt = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        if not txt:
            continue
        formatted.append(f"[{_fmt_tc(t_s)}] {txt}")

    if not formatted:
        return []

    total_len = sum(len(line) + 1 for line in formatted)
    if total_len <= budget_chars:
        return formatted

    if mode == "head":
        picked: list[str] = []
        used = 0
        for line in formatted:
            if used + len(line) + 1 > budget_chars:
                break
            picked.append(line)
            used += len(line) + 1
        if not picked and formatted:
            picked.append(formatted[0][: max(1, budget_chars)])
        return picked

    if mode == "tail":
        picked_rev: list[str] = []
        used = 0
        for line in reversed(formatted):
            if used + len(line) + 1 > budget_chars:
                break
            picked_rev.append(line)
            used += len(line) + 1
        if not picked_rev and formatted:
            picked_rev.append(formatted[-1][: max(1, budget_chars)])
        return list(reversed(picked_rev))

    # Uniform stratified sampling across start -> middle -> end of the window
    avg_len = max(24.0, total_len / len(formatted))
    target_n = max(1, min(len(formatted), int(budget_chars / avg_len)))
    if target_n == 1:
        return [formatted[0][:budget_chars]]

    chosen_indices: list[int] = []
    seen_idx: set[int] = set()
    for i in range(target_n):
        idx = round(i * (len(formatted) - 1) / (target_n - 1))
        if idx not in seen_idx:
            seen_idx.add(idx)
            chosen_indices.append(idx)

    picked = []
    used = 0
    for idx in chosen_indices:
        line = formatted[idx]
        if used + len(line) + 1 > budget_chars:
            continue
        picked.append(line)
        used += len(line) + 1
    if not picked:
        picked.append(formatted[0][:budget_chars])
    return picked


def build_stratified_transcript(session: dict[str, Any], max_chars: int = 16000) -> str:
    """Build a full-video stratified transcript covering 00:00, every non-AD chapter, and final 3 minutes.

    Never chops off the end of long videos; allocates budget proportionally across all
    non-AD chapters while explicitly reserving space for the opening hook and final 3 minutes.
    """
    max_chars = max(600, int(max_chars))
    raw_transcript = list(session.get("transcript") or [])
    if not raw_transcript:
        return "(No transcript segments available.)"

    # Normalize & sort transcript segments chronologically
    segs: list[dict[str, Any]] = []
    for s in raw_transcript:
        if not isinstance(s, dict):
            continue
        txt = re.sub(r"\s+", " ", str(s.get("text") or "")).strip()
        if not txt:
            continue
        t_s = float(s.get("t_s") if s.get("t_s") is not None else (s.get("start_s") or s.get("start") or 0.0))
        end_s = float(s.get("end_s") if s.get("end_s") is not None else (s.get("end") or t_s))
        segs.append({"t_s": t_s, "end_s": end_s, "text": txt})
    segs.sort(key=lambda x: x["t_s"])
    if not segs:
        return "(No transcript segments available.)"

    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}
    duration_s = float(
        session.get("duration_s")
        or video_meta.get("duration_s")
        or max(s["end_s"] for s in segs)
    )
    duration_s = max(duration_s, max(s["end_s"] for s in segs), 1.0)

    raw_chapters = [c for c in (session.get("chapters") or []) if isinstance(c, dict)]
    ad_ranges: list[tuple[float, float]] = []
    non_ad_chapters: list[dict[str, Any]] = []
    for c in raw_chapters:
        st = float(c.get("start_s") if c.get("start_s") is not None else (c.get("start") or 0.0))
        en = float(c.get("end_s") if c.get("end_s") is not None else (c.get("end") or duration_s))
        if en <= st:
            continue
        if bool(c.get("is_ad")):
            ad_ranges.append((st, en))
        else:
            non_ad_chapters.append({
                "nr": c.get("nr"),
                "title": str(c.get("title") or f"Chapter {len(non_ad_chapters) + 1}").strip(),
                "start_s": st,
                "end_s": en,
            })

    for sk in session.get("skips") or []:
        if isinstance(sk, dict):
            st = float(sk.get("start_s") or sk.get("start") or 0.0)
            en = float(sk.get("end_s") or sk.get("end") or 0.0)
            if en > st:
                ad_ranges.append((st, en))

    def _in_ad(seg: dict[str, Any]) -> bool:
        mid_t = 0.5 * (seg["t_s"] + max(seg["t_s"], seg["end_s"]))
        return any((st - 1.0) <= mid_t <= (en + 5.0) for st, en in ad_ranges)

    clean_segs = [s for s in segs if not _in_ad(s)]
    if not clean_segs:
        clean_segs = segs

    if not non_ad_chapters:
        win = max(180.0, duration_s / 5.0)
        cur = 0.0
        idx = 1
        while cur < duration_s:
            nxt = min(duration_s, cur + win)
            non_ad_chapters.append({
                "nr": idx,
                "title": f"Segment {idx}",
                "start_s": cur,
                "end_s": nxt,
            })
            cur = nxt
            idx += 1

    # Opening hook (~first 90s of clean transcript) & final 3 minutes of video/content
    hook_end_s = min(duration_s, max(90.0, non_ad_chapters[0]["start_s"] + 90.0))
    hook_segs = [s for s in clean_segs if s["t_s"] <= hook_end_s]
    if not hook_segs:
        hook_segs = clean_segs[:3]

    final_anchor_end = max(c["end_s"] for c in non_ad_chapters)
    final_start_s = max(0.0, min(duration_s, final_anchor_end) - 180.0)
    # Also ensure segments within the absolute final 3 minutes of duration_s (non-AD) are caught
    abs_final_start_s = max(0.0, duration_s - 180.0)
    eff_final_start = min(final_start_s, abs_final_start_s)
    tail_segs = [s for s in clean_segs if s["t_s"] >= eff_final_start]
    if not tail_segs:
        tail_segs = clean_segs[-5:]

    header = (
        f"VIDEO DURATION: {_fmt_tc(duration_s)} ({duration_s:.1f}s) | "
        f"NON-AD CHAPTERS: {len(non_ad_chapters)} | "
        f"AD CHAPTERS EXCLUDED: {len(ad_ranges)}\n"
    )
    remaining_budget = max(300, max_chars - len(header) - 80)

    hook_budget = max(120, int(remaining_budget * 0.13))
    tail_budget = max(180, int(remaining_budget * 0.20))
    chapters_budget = max(180, remaining_budget - hook_budget - tail_budget)

    hook_lines = _sample_segments_to_budget(hook_segs, hook_budget, mode="head")
    tail_lines = _sample_segments_to_budget(tail_segs, tail_budget, mode="tail")

    total_ch_dur = sum(max(1.0, c["end_s"] - c["start_s"]) for c in non_ad_chapters)
    min_per_ch = min(140, chapters_budget // max(1, len(non_ad_chapters)))
    distributable = max(0, chapters_budget - min_per_ch * len(non_ad_chapters))

    parts: list[str] = [header]
    parts.append(f"=== OPENING HOOK (00:00 - {_fmt_tc(hook_end_s)}) ===")
    parts.extend(hook_lines)

    for ch in non_ad_chapters:
        ch_dur = max(1.0, ch["end_s"] - ch["start_s"])
        ch_budget = min_per_ch + int(distributable * (ch_dur / total_ch_dur))
        ch_segs = [s for s in clean_segs if ch["start_s"] <= s["t_s"] < ch["end_s"]]
        ch_title = ch["title"]
        ch_head = f"\n=== CHAPTER ({_fmt_tc(ch['start_s'])} - {_fmt_tc(ch['end_s'])}): {ch_title} ==="
        line_budget = max(60, ch_budget - len(ch_head) - 2)
        ch_lines = _sample_segments_to_budget(ch_segs, line_budget, mode="uniform")
        parts.append(ch_head)
        if ch_lines:
            parts.extend(ch_lines)
        else:
            parts.append("(no spoken dialogue in window)")

    tail_head = f"\n=== FINAL 3 MINUTES / ENDING PAYOFF ({_fmt_tc(eff_final_start)} - {_fmt_tc(duration_s)}) ==="
    parts.append(tail_head)
    parts.extend(tail_lines)

    out = "\n".join(parts)
    if len(out) > max_chars:
        # Preserve opening + final 3 minutes strictly while trimming middle chapters if tight
        tail_block = "\n".join([tail_head, *tail_lines])
        keep_prefix = max(100, max_chars - len(tail_block) - 24)
        out = out[:keep_prefix].rstrip() + "\n...\n" + tail_block
        if len(out) > max_chars:
            out = out[:max_chars]
    return out


# ==============================================================================
# High-Res Visual Preparation & Text / DOM Hint Extraction
# ==============================================================================

_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_STYLE_SCRIPT_RE = re.compile(r"<(?:style|script|svg)[^>]*>.*?</(?:style|script|svg)>", re.IGNORECASE | re.DOTALL)


def _html_to_visible_text(html_text: str, max_chars: int = 8000) -> str:
    if not html_text:
        return ""
    cleaned = _STYLE_SCRIPT_RE.sub(" ", html_text)
    cleaned = _TAG_STRIP_RE.sub(" ", cleaned)
    cleaned = html_lib.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _save_jpeg_under_limit(
    img: Image.Image,
    out_path: Path,
    *,
    max_bytes: int,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> Path:
    """Save PIL Image as crisp RGB JPEG strictly `<= max_bytes`, scaling down only if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = img
    if work.mode in ("RGBA", "LA") or (work.mode == "P" and "transparency" in work.info):
        rgba = work.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg_rgb)
        canvas.paste(rgba, mask=rgba.split()[3])
        work = canvas
    elif work.mode != "RGB":
        work = work.convert("RGB")

    for scale in (1.0, 0.88, 0.76, 0.64):
        cur = work if scale == 1.0 else work.resize(
            (max(64, int(work.width * scale)), max(64, int(work.height * scale))),
            Image.Resampling.LANCZOS,
        )
        for q in (90, 84, 78, 72, 65, 58, 50, 42):
            cur.save(out_path, format="JPEG", quality=q, optimize=True)
            if out_path.stat().st_size <= max_bytes:
                return out_path
    return out_path


def _path_to_url(path: Path | None, run_dir: Path) -> str | None:
    if path is None:
        return None
    p = Path(path).resolve()
    runs_root = WORKSPACE_ROOT / "runs"
    try:
        rel = p.relative_to(runs_root.resolve())
        return f"/runs/{rel.as_posix()}"
    except ValueError:
        pass
    try:
        rel = p.relative_to(Path(run_dir).resolve())
        return f"/runs/{Path(run_dir).name}/{rel.as_posix()}"
    except ValueError:
        return str(path)


def _resolve_session_dir(run_dir: Path, session_dir: Path | str | None = None) -> Path | None:
    if session_dir is not None:
        sd = Path(session_dir)
        if sd.is_dir():
            return sd
    direct = run_dir / "session"
    if direct.is_dir():
        return direct
    # Isolated E2E run folder: runs/<slug>/e2e_runs/<run_id>/ -> runs/<slug>/session/
    if run_dir.parent.name == "e2e_runs":
        shared = run_dir.parent.parent / "session"
        if shared.is_dir():
            return shared
    return None


def _resolve_ref_sheets(run_dir: Path, session_dir: Path | str | None = None) -> tuple[Path | None, Path | None]:
    sdir = _resolve_session_dir(run_dir, session_dir)
    style_candidates: list[Path] = []
    diag_candidates: list[Path] = []
    if sdir is not None:
        style_candidates.append(sdir / "style_ref_sheet.jpg")
        diag_candidates.append(sdir / "diagram_refs_sheet.jpg")
    style_candidates.extend([
        run_dir / "session" / "style_ref_sheet.jpg",
        run_dir / "style_refs_sheet.jpg",
        run_dir / "infographic" / "style_refs_sheet.jpg",
    ])
    diag_candidates.extend([
        run_dir / "session" / "diagram_refs_sheet.jpg",
        run_dir / "content_frames_sheet.jpg",
    ])
    style_ref = next((p for p in style_candidates if p.is_file() and p.stat().st_size > 0), None)
    diag_ref = next((p for p in diag_candidates if p.is_file() and p.stat().st_size > 0), None)
    return style_ref, diag_ref


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _slice_infographic_bands(src_png: Path, cache_dir: Path) -> list[Path]:
    """Slice tall infographic into 4-5 overlapping 1120px-wide crisp JPEG bands (<= 220 KB each)."""
    with Image.open(src_png) as raw_im:
        raw_im.load()
        target_w = 1120 if raw_im.width >= 1120 else raw_im.width
        if raw_im.width != target_w:
            new_h = max(1, int(round(raw_im.height * (target_w / raw_im.width))))
            im = raw_im.resize((target_w, new_h), Image.Resampling.LANCZOS)
        else:
            im = raw_im.copy()

    w, h = im.size
    if h <= 1600:
        n_bands = 2 if h > 950 else 1
    elif h <= 3400:
        n_bands = 4
    else:
        n_bands = 5

    band_paths: list[Path] = []
    if n_bands == 1:
        out_p = cache_dir / "band_1.jpg"
        _save_jpeg_under_limit(im, out_p, max_bytes=MAX_BAND_BYTES)
        return [out_p]

    step = h / n_bands
    overlap = max(120, int(round(step * 0.14)))
    for i in range(n_bands):
        y0 = max(0, int(round(i * step)) - (overlap // 2 if i > 0 else 0))
        y1 = min(h, int(round((i + 1) * step)) + (overlap // 2 if i < n_bands - 1 else 0))
        if y1 <= y0:
            continue
        crop = im.crop((0, y0, w, y1))
        out_p = cache_dir / f"band_{i + 1}.jpg"
        _save_jpeg_under_limit(crop, out_p, max_bytes=MAX_BAND_BYTES)
        band_paths.append(out_p)
    return band_paths


def _build_deck_sheets(slide_pngs: list[Path], cache_dir: Path) -> list[Path]:
    """Build crisp 2x2 high-res slide contact sheets with dedicated top header bars (0px slide overlap)."""
    cell_w, cell_h = 920, 518
    header_h = 34
    slot_h = header_h + cell_h
    pad_x, pad_y = 24, 24
    sheet_w = pad_x * 3 + cell_w * 2
    sheet_h = pad_y * 3 + slot_h * 2
    font = _load_font(20)

    sheets: list[Path] = []
    for sheet_idx, start in enumerate(range(0, len(slide_pngs), 4), start=1):
        chunk = slide_pngs[start : start + 4]
        canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 24))
        draw = ImageDraw.Draw(canvas)

        for local_idx, spath in enumerate(chunk):
            slide_num = start + local_idx + 1
            col = local_idx % 2
            row = local_idx // 2
            x0 = pad_x + col * (cell_w + pad_x)
            y0 = pad_y + row * (slot_h + pad_y)

            # Dedicated 34px dark header strip strictly ABOVE the slide thumbnail (zero pixels covered)
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + header_h - 1], fill=(22, 26, 38))
            draw.line([(x0, y0 + header_h - 1), (x0 + cell_w - 1, y0 + header_h - 1)], fill=(48, 56, 78), width=1)
            label = f"SLIDE {slide_num:02d}"
            draw.text((x0 + 14, y0 + 6), label, fill=(245, 247, 255), font=font)

            slide_y = y0 + header_h
            try:
                with Image.open(spath) as s_im:
                    s_im.load()
                    if s_im.mode in ("RGBA", "LA"):
                        bg = Image.new("RGB", s_im.size, (255, 255, 255))
                        bg.paste(s_im, mask=s_im.split()[3])
                        rgb = bg
                    else:
                        rgb = s_im.convert("RGB")
                    thumb = rgb.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                canvas.paste(thumb, (x0, slide_y))
            except Exception:
                draw.rectangle([x0, slide_y, x0 + cell_w, slide_y + cell_h], outline=(90, 90, 110), width=2)

        out_p = cache_dir / f"slides_sheet_{sheet_idx}.jpg"
        _save_jpeg_under_limit(canvas, out_p, max_bytes=MAX_SHEET_BYTES)
        sheets.append(out_p)
    return sheets


def _infer_chart_bg_rgb(manifest: dict[str, Any] | None, img: Image.Image) -> tuple[int, int, int]:
    """Choose a faithful canvas background for RGBA charts (never black-on-black)."""
    tokens = (manifest or {}).get("style_tokens") if isinstance(manifest, dict) else None
    if isinstance(tokens, dict):
        hex_col = str(tokens.get("surface") or tokens.get("bg_canvas") or "").strip()
        if re.fullmatch(r"#[0-9a-fA-F]{6}", hex_col):
            return (
                int(hex_col[1:3], 16),
                int(hex_col[3:5], 16),
                int(hex_col[5:7], 16),
            )
    if img.mode == "RGBA":
        small = img.resize((64, 64), Image.Resampling.BILINEAR)
        opaque = [px[:3] for px in small.getdata() if px[3] > 180]
        if opaque:
            avg_lum = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b in opaque) / len(opaque)
            return (248, 246, 242) if avg_lum < 135 else (15, 17, 24)
    return (248, 246, 242)


def _summarize_dom_audit(raw_audit: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw_audit, dict) or not raw_audit:
        return None
    violations = raw_audit.get("violations") if isinstance(raw_audit.get("violations"), list) else []
    compact_v = [
        {
            "code": v.get("code"),
            "severity": v.get("severity"),
            "target": v.get("plate_id") or v.get("slide_num") or v.get("target_id"),
            "message": str(v.get("message") or "")[:180],
        }
        for v in violations[:15]
        if isinstance(v, dict)
    ]
    return {
        "passed": raw_audit.get("passed"),
        "score": raw_audit.get("score"),
        "violation_count": len(violations),
        "failing_ids": raw_audit.get("failing_ids") or raw_audit.get("failing_slides") or [],
        "violations": compact_v,
    }


def prepare_artifact_visuals(
    run_dir: Path | str,
    vertical: str,
    cache_dir: Path | str,
    *,
    session_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Prepare high-res evaluation images, visible text, DOM hints, and reference sheets."""
    run_path = Path(run_dir)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    vert = str(vertical).strip().lower()
    # Clear stale cached sheets/crops for this vertical before regenerating so prior runs never leak
    _stale_pats = (
        ("slides_sheet_*.jpg", "slides_sheet_*.png")
        if vert == "deck"
        else ("chart_*.jpg", "chart_*.png")
        if vert == "charts"
        else ("infographic_band_*.jpg", "infographic_band_*.png", "band_*.jpg")
    )
    for _pat in _stale_pats:
        for _old in cache_path.glob(_pat):
            try:
                _old.unlink(missing_ok=True)
            except OSError:
                pass

    style_ref, diag_ref = _resolve_ref_sheets(run_path, session_dir=session_dir)
    warnings: list[str] = []
    images: list[Path] = []
    preview_paths: list[Path] = []
    visible_parts: list[str] = []
    dom_hint: dict[str, Any] | None = None
    manifest_summary: Any = None

    if vert == "infographic":
        ig_dir = run_path / "infographic"
        ig_png = ig_dir / "infographic.png"
        if not ig_png.is_file():
            ig_png = run_path / "infographic.png"
        if ig_png.is_file() and ig_png.stat().st_size > 0:
            images = _slice_infographic_bands(ig_png, cache_path)
            preview_paths = list(images)
        else:
            warnings.append("Missing infographic/infographic.png")

        ig_state_path = ig_dir / "infographic_v6_state.json"
        if ig_state_path.is_file():
            try:
                ig_state = json.loads(ig_state_path.read_text(encoding="utf-8"))
                dom_hint = _summarize_dom_audit(ig_state.get("dom_audit"))
                plates = ig_state.get("plates") or []
                for p in plates:
                    if not isinstance(p, dict):
                        continue
                    pid = p.get("plate_id") or "plate"
                    txt = _html_to_visible_text(str(p.get("plate_html") or ""), max_chars=2000)
                    if txt:
                        visible_parts.append(f"[{pid}] {txt}")
                manifest_summary = {
                    "style_name": ig_state.get("style_name"),
                    "style_tier": ig_state.get("style_tier"),
                    "plate_count": len(plates),
                }
            except Exception as exc:
                warnings.append(f"Failed to parse infographic_v6_state.json: {exc}")

        if not visible_parts and (ig_dir / "infographic.html").is_file():
            try:
                visible_parts.append(
                    _html_to_visible_text((ig_dir / "infographic.html").read_text(encoding="utf-8"), max_chars=9000)
                )
            except Exception as exc:
                warnings.append(f"Failed to read infographic.html: {exc}")

    elif vert == "deck":
        slides_dir = run_path / "slides_png"
        dk_state_path = run_path / "deck_v6_state.json"
        expected_slide_nums: list[int] = []
        if dk_state_path.is_file():
            try:
                _dk = json.loads(dk_state_path.read_text(encoding="utf-8"))
                _sm = _dk.get("slides_meta") or _dk.get("slides") or []
                for idx_s, item_s in enumerate(_sm, start=1):
                    sn = int(item_s.get("slide_num") or idx_s) if isinstance(item_s, dict) else idx_s
                    expected_slide_nums.append(sn)
            except Exception:
                expected_slide_nums = []
        if expected_slide_nums and slides_dir.is_dir():
            slide_pngs = [
                slides_dir / f"slide_{sn:02d}.png"
                for sn in expected_slide_nums
                if (slides_dir / f"slide_{sn:02d}.png").is_file()
            ]
        else:
            slide_pngs = sorted(slides_dir.glob("slide_*.png")) if slides_dir.is_dir() else []
        if not slide_pngs and slides_dir.is_dir():
            slide_pngs = sorted(slides_dir.glob("*.png"))
        if slide_pngs:
            images = _build_deck_sheets(slide_pngs, cache_path)
            preview_paths = list(slide_pngs)
        else:
            warnings.append("Missing slides_png/slide_*.png")

        dk_state_path = run_path / "deck_v6_state.json"
        if dk_state_path.is_file():
            try:
                dk_state = json.loads(dk_state_path.read_text(encoding="utf-8"))
                slides = dk_state.get("slides") or []
                titles: list[str] = []
                for sl in slides:
                    if not isinstance(sl, dict):
                        continue
                    num = sl.get("slide_num")
                    role = sl.get("layout_role") or ""
                    title = str(sl.get("title") or "").strip()
                    titles.append(f"Slide {num}: {title}")
                    pts = " | ".join(str(x) for x in (sl.get("key_points") or []) if x)
                    note = str(sl.get("speaker_note") or "").strip()
                    visible_parts.append(
                        f"[SLIDE {num} | {role} | {sl.get('chapter_title') or ''}] {title} -- {pts}"
                        + (f" (Note: {note[:160]})" if note else "")
                    )
                manifest_summary = {
                    "style_name": dk_state.get("style_name"),
                    "tier": dk_state.get("tier"),
                    "slide_count": len(slides),
                    "titles": titles,
                }
            except Exception as exc:
                warnings.append(f"Failed to parse deck_v6_state.json: {exc}")

        kr_path = run_path / "kernel_report.json"
        if kr_path.is_file():
            try:
                kr = json.loads(kr_path.read_text(encoding="utf-8"))
                dom_hint = _summarize_dom_audit(kr)
            except Exception as exc:
                warnings.append(f"Failed to parse kernel_report.json: {exc}")

    elif vert == "charts":
        charts_dir = run_path / "charts"
        manifest: dict[str, Any] = {}
        manifest_path = charts_dir / "charts_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                warnings.append(f"Failed to parse charts_manifest.json: {exc}")

        manifest_charts = [c for c in (manifest.get("charts") or []) if isinstance(c, dict)]
        chart_pngs: list[Path] = []
        if manifest_charts and charts_dir.is_dir():
            for idx_c, ch_m in enumerate(manifest_charts, start=1):
                cid = str(ch_m.get("chart_id") or ch_m.get("id") or f"chart_{idx_c:02d}").strip()
                c2x = charts_dir / f"{cid}_2x.png"
                c1x = charts_dir / f"{cid}.png"
                if c2x.is_file():
                    chart_pngs.append(c2x)
                elif c1x.is_file():
                    chart_pngs.append(c1x)
        if not chart_pngs and charts_dir.is_dir():
            chart_pngs = sorted(charts_dir.glob("chart_*_2x.png"))
        if not chart_pngs and charts_dir.is_dir():
            chart_pngs = sorted(charts_dir.glob("chart_*.png"))
        for idx, cp in enumerate(chart_pngs, start=1):
            try:
                with Image.open(cp) as cim:
                    cim.load()
                    bg_rgb = _infer_chart_bg_rgb(manifest, cim)
                    out_p = cache_path / f"chart_{idx:02d}.jpg"
                    _save_jpeg_under_limit(cim, out_p, max_bytes=MAX_CHART_BYTES, bg_rgb=bg_rgb)
                    images.append(out_p)
            except Exception as exc:
                warnings.append(f"Failed to prepare {cp.name}: {exc}")
        preview_paths = list(images)
        if not images and not manifest:
            warnings.append("Missing charts/chart_*_2x.png and charts_manifest.json")

        chart_items: list[dict[str, Any]] = []
        for ch in manifest.get("charts") or []:
            if not isinstance(ch, dict):
                continue
            rows_compact = []
            for r in (ch.get("data_rows") or [])[:12]:
                if isinstance(r, dict):
                    rows_compact.append({
                        "label": r.get("label"),
                        "value": r.get("value"),
                        "unit": r.get("unit"),
                        "display_text": r.get("display_text"),
                        "timestamp": r.get("timestamp"),
                    })
            item = {
                "chart_id": ch.get("chart_id"),
                "title": ch.get("title"),
                "subtitle": ch.get("subtitle"),
                "takeaway": ch.get("takeaway"),
                "chart_kind": ch.get("chart_kind"),
                "render_kind": ch.get("render_kind"),
                "tier": ch.get("tier") or manifest.get("tier"),
                "honest_notice": ch.get("honest_notice") or manifest.get("honest_notice") or ch.get("policy_note"),
                "data_rows": rows_compact,
            }
            chart_items.append(item)
            visible_parts.append(
                f"[{item['chart_id']} | {item['render_kind']}/{item['chart_kind']}] "
                f"{item['title']} — {item['takeaway']} | rows={json.dumps(rows_compact, ensure_ascii=False)}"
            )
        manifest_summary = {
            "tier": manifest.get("tier"),
            "chart_strategy": manifest.get("chart_strategy") or manifest.get("mode"),
            "data_policy": manifest.get("data_policy"),
            "honest_notice": manifest.get("honest_notice"),
            "chart_count": len(chart_items),
            "charts": chart_items,
        }
    else:
        raise ValueError(f"Unknown vertical: {vertical!r}")

    preview_urls = [u for u in (_path_to_url(p, run_path) for p in preview_paths) if u]
    band_urls = [u for u in (_path_to_url(p, run_path) for p in images) if u]

    return {
        "vertical": vert,
        "images": [str(p) for p in images],
        "preview_paths": [str(p) for p in preview_paths],
        "preview_urls": preview_urls,
        "judge_image_urls": band_urls,
        "style_ref_path": str(style_ref) if style_ref else None,
        "style_ref_url": _path_to_url(style_ref, run_path),
        "diagram_refs_path": str(diag_ref) if diag_ref else None,
        "diagram_refs_url": _path_to_url(diag_ref, run_path),
        "visible_text": "\n".join(visible_parts)[:10000],
        "dom_hint": dom_hint,
        "manifest_summary": manifest_summary,
        "warnings": warnings,
    }


# ==============================================================================
# Axis Rubrics & Prompts
# ==============================================================================

_SYSTEM_PROMPT_JUDGE = (
    "You are a principal-level editorial design and scientific accuracy evaluator. "
    "Base your evaluation strictly on the rendered images, reference sheets, and video transcript provided. "
    "Return valid JSON only matching the requested schema. "
    "Respect strict axis isolation: score ONLY the criteria defined by the current axis and never double-penalize "
    "defects that belong to another axis. "
    "Use these calibrated 0-100 publication anchors:\n"
    "- 88-95: publication-grade, cohesive visual identity, at most 1-2 minor polish items.\n"
    "- 76-87: strong, usable deliverable with 1-3 localized defects (e.g., 10/12 slides clean, 2 with localized overlap).\n"
    "- 60-75: noticeable repeated defects across multiple slides/sections or partial factual/style drift.\n"
    "- < 60: major structural failures, unreadable layouts, polarity inversion, fabricated data, or filler charts."
)


def _build_axis_prompt_and_images(
    axis: str,
    vertical: str,
    session: dict[str, Any],
    transcript_text: str,
    visuals: dict[str, Any],
) -> tuple[str, list[Path]]:
    video_meta = session.get("video") if isinstance(session.get("video"), dict) else {}
    title = str(session.get("title") or video_meta.get("name") or visuals.get("vertical") or "Video")
    duration_s = float(session.get("duration_s") or video_meta.get("duration_s") or 0.0)
    chapters = [
        f"- {_fmt_tc(float(c.get('start_s') or 0))}..{_fmt_tc(float(c.get('end_s') or 0))}: "
        f"{c.get('title')} {'[AD]' if c.get('is_ad') else ''}"
        for c in (session.get("chapters") or [])
        if isinstance(c, dict)
    ]
    chapters_block = "\n".join(chapters) if chapters else "(none)"
    artifact_imgs = [Path(p) for p in visuals.get("images") or [] if Path(p).is_file()]
    vis_text = str(visuals.get("visible_text") or "")[:6000]

    if axis == "narrative_flow":
        if str(vertical).strip().lower() == "charts":
            manifest_json = json.dumps(visuals.get("manifest_summary"), ensure_ascii=False, indent=1)[:4500]
            prompt = (
                f"AXIS: Narrative & Topic Alignment (Vertical: charts)\n"
                f"VIDEO TITLE: {title} (Duration: {_fmt_tc(duration_s)})\n"
                f"CHAPTERS:\n{chapters_block}\n\n"
                f"CHARTS MANIFEST SUMMARY:\n{manifest_json}\n\n"
                f"FULL STRATIFIED TRANSCRIPT (00:00 -> ALL NON-AD CHAPTERS -> FINAL 3 MINUTES):\n"
                f"{transcript_text}\n\n"
                f"EXTRACTED ARTIFACT TEXT:\n{vis_text or '(inspect images directly)'}\n\n"
                "EVALUATION RUBRIC (0-100, CALIBRATED FOR `charts`):\n"
                "1. Core topic alignment: Does the chart set accurately reflect the video's central thesis, "
                "domain subject, and verified quantitative/structural evidence?\n"
                "2. ZERO entity-duplication errors: Catch mistakes where the SAME entity is compared against itself "
                "due to rounded vs exact mentions (e.g., comparing `4,000 m` rounded hook altitude and `4,326 m` exact "
                "summit altitude as two separate mountains!).\n"
                "3. Real data payoff / conclusion: Do the charts & takeaways reflect the video's actual experimental, "
                "analytical, or story conclusion (rather than leaving the climax out or misstating the outcome)?\n"
                "4. Zero [AD] contamination & zero invented claims: Sponsor segments must NEVER appear, and every "
                "plotted claim/takeaway must be grounded in the video.\n"
                "5. CRITICAL CALIBRATION: Do NOT penalize a 3–4 chart set for not making a chart out of a non-numeric "
                "philosophical intro, conversational anecdote, or chapters without chartable data — charts should "
                "visualize only genuine data, matrices/structures, or verified pacing telemetry!\n"
                "6. STRICT AXIS ISOLATION: Score ONLY narrative arc, topic alignment, causal flow, and factual grounding. "
                "Do NOT deduct points for pixel, CSS, or SVG overlaps, clipping, or visual styling — `visual_geometry` "
                "and `style_anti_slop` score those separately.\n"
                "Cite concrete chart IDs or titles in `location` and `evidence`."
            )
            return prompt, artifact_imgs

        prompt = (
            f"AXIS: Narrative Thread & Video Coverage (Vertical: {vertical})\n"
            f"VIDEO TITLE: {title} (Duration: {_fmt_tc(duration_s)})\n"
            f"CHAPTERS:\n{chapters_block}\n\n"
            f"FULL STRATIFIED TRANSCRIPT (00:00 -> ALL NON-AD CHAPTERS -> FINAL 3 MINUTES):\n"
            f"{transcript_text}\n\n"
            f"EXTRACTED ARTIFACT TEXT:\n{vis_text or '(inspect images directly)'}\n\n"
            "EVALUATION RUBRIC (0-100):\n"
            "1. Full 00:00->end arc: Does the artifact cover the opening hook, all non-AD chapters in order, "
            "AND the real ending/payoff in the final 3 minutes?\n"
            "2. Causal 'but/therefore' bridges: Do sections build logically rather than reading like disconnected bullets?\n"
            "3. Real ending vs recycled intro: Penalize heavily if the closing section/slide merely repeats the opening hook.\n"
            "4. Zero [AD] contamination: Sponsor segments/channel promos must NEVER appear.\n"
            "5. Zero invented conclusions or hallucinated claims unsupported by the transcript.\n"
            "6. STRICT AXIS ISOLATION: Score ONLY narrative arc, topic alignment, causal flow, and factual grounding. "
            "Do NOT deduct points for pixel, CSS, or SVG overlaps, clipping, or styling — `visual_geometry` and "
            "`style_anti_slop` score those separately.\n"
            "Cite concrete slide numbers, plate IDs, or chart titles in `location` and `evidence`."
        )
        return prompt, artifact_imgs

    if axis == "visual_geometry":
        dom_json = json.dumps(visuals.get("dom_hint"), ensure_ascii=False) if visuals.get("dom_hint") else "None"
        prompt = (
            f"AXIS: Overlap, Clipping, Typography & Legibility (Vertical: {vertical})\n"
            f"VIDEO TITLE: {title}\n"
            f"ADVISORY DOM PHYSICS HINT (treat as advisory context only; verify against the rendered pixels!):\n"
            f"{dom_json}\n\n"
            "EVALUATION RUBRIC (0-100):\n"
            "1. Text overlaps: Any text colliding with other text, labels, icons, or borders.\n"
            "2. Clipping & overflow: Cut-off words, clipped card borders, or bleeding SVG elements.\n"
            "3. Malformed SVG curves/arrows: Broken paths, floating arrowheads, tangled labels, or overlapping ticks.\n"
            "4. Contrast & legibility: Low-contrast text on colored/textured backgrounds, tiny unreadable captions.\n"
            "5. Wall-of-text density: Cramped cards lacking breathing room or visual hierarchy.\n"
            "Inspect EVERY attached rendered image carefully and name exact slide/band/chart locations."
        )
        return prompt, artifact_imgs

    if axis == "charts_substance":
        manifest_json = json.dumps(visuals.get("manifest_summary"), ensure_ascii=False, indent=1)[:6500]
        imgs = list(artifact_imgs)
        if visuals.get("diagram_refs_path") and Path(visuals["diagram_refs_path"]).is_file():
            imgs.append(Path(visuals["diagram_refs_path"]))
        prompt = (
            f"AXIS: Substantive Data & Chart Validity (Vertical: charts — 100% domain-generic)\n"
            f"VIDEO TITLE: {title} (Duration: {_fmt_tc(duration_s)})\n"
            f"CHARTS MANIFEST & DATA ROWS:\n{manifest_json}\n\n"
            f"STRATIFIED TRANSCRIPT EXCERPT:\n{transcript_text[:7000]}\n\n"
            "EVALUATION RUBRIC (0-100, 100% DOMAIN-GENERIC across science/physics/bio, math/game theory, F1/sports, "
            "finance/business, keynotes, tutorials, documentaries, films, podcasts):\n"
            "1. CRITICAL TRIVIAL/FILLER CHECK: Harshly penalize (SCORE <= 35, severity='critical') any trivial, meta-speech, "
            "or discourse-filler charts — e.g. 'Time Promised for Side Topics', '5 minutes / 10 minutes', "
            "'Three Times He Said 100%', 'How the Final Stretch Was Split', or fabricating bar charts out of conversational filler/rhetoric!\n"
            "2. RECOGNIZE & REWARD ALL 3 VALID SUBSTANTIVE MODES:\n"
            "   - Mode A (Substantive Quantitative Charts): genuine domain measurements, experimental series, physical "
            "constants, race telemetry/gaps, or financial/benchmark comparisons with clean units & accurate scales.\n"
            "   - Mode B (Visual Matrices & Structured Comparisons extracted from board/screen): e.g., Prisoner's Dilemma "
            "2x2 payoff matrices, Fairbot vs PrudentBot vs Bounded Agents comparison grids, algorithm/complexity tables, "
            "or architecture comparisons grounded in video frames & transcript.\n"
            "   - Mode C (Verified Video Pacing / Audio Tension / Act Structure Telemetry): for narrative-driven films, "
            "podcasts, standups, or talks lacking numeric series/matrices, reward verified deterministic telemetry "
            "(editing rhythm / cuts per minute, audio energy / WPM pacing curves, act/chapter breakdown) paired with an "
            "explicit `honest_notice` (OR an honest T0 no-chart refusal).\n"
            "3. Formatting, Entity & Scale Integrity: Penalize raw scientific float notation (e.g. `5.18e+14`, `5e+10`, "
            "`9.19e+09` instead of `518 trillion`, `50 billion`, `9.19 billion`), entity-duplication errors (comparing "
            "rounded vs exact values of the same object), truncated/misleading axes, missing units, or wrong chart types.\n"
            "4. STRICT AXIS ISOLATION: Score ONLY data validity, chart-type suitability, scale accuracy, and non-triviality. "
            "Do NOT deduct points for pixel, CSS, or SVG text overlaps or layout collisions — `visual_geometry` scores those separately.\n"
            "Inspect every chart image + its data rows."
        )
        return prompt, imgs

    if axis == "diagram_fidelity":
        imgs = list(artifact_imgs)
        diag_note = "NOT AVAILABLE (evaluate internal scientific/structural coherence vs transcript)."
        if visuals.get("diagram_refs_path") and Path(visuals["diagram_refs_path"]).is_file():
            imgs.append(Path(visuals["diagram_refs_path"]))
            diag_note = (
                "ATTACHED AS FINAL IMAGE (`diagram_refs_sheet.jpg` — Bucket B video frames). "
                "Compare redrawn diagrams in the artifact directly against these source frames when source diagrams exist."
            )
        prompt = (
            f"AXIS: Redrawn Diagram Fidelity (Vertical: {vertical})\n"
            f"VIDEO TITLE: {title}\n"
            f"BUCKET-B DIAGRAM REFERENCE SHEET: {diag_note}\n"
            f"ARTIFACT TEXT:\n{vis_text[:4500]}\n\n"
            f"STRATIFIED TRANSCRIPT CONTEXT:\n{transcript_text[:6500]}\n\n"
            "EVALUATION RUBRIC (0-100):\n"
            "1. Structural & scientific accuracy vs source frames and transcript.\n"
            "2. Clear, legible diagram labels and annotations.\n"
            "3. Accurate arrow directions, causal ordering, and spatial relationships.\n"
            "4. Zero invented relationships, fabricated numeric axes/curves, decorative nonsense shapes, or mangled formulas/diagrams.\n"
            "5. GENRE-AWARE CALIBRATION: When `diagram_refs_sheet.jpg` contains only live-action, talking-head, "
            "performance, or stage photography (no diagrams, chalkboards, or slides in the source video), score "
            "conceptual clarity, pedagogical accuracy vs the transcript, and clean visual execution — NEVER penalize "
            "original conceptual diagrams for not copying a nonexistent source diagram."
        )
        return prompt, imgs

    if axis == "style_anti_slop":
        imgs = list(artifact_imgs)
        style_note = "NOT AVAILABLE (evaluate visual craft & anti-slop purity standalone)."
        if visuals.get("style_ref_path") and Path(visuals["style_ref_path"]).is_file():
            imgs.append(Path(visuals["style_ref_path"]))
            style_note = (
                "ATTACHED AS FINAL IMAGE (`style_ref_sheet.jpg` — Bucket A video aesthetic reference). "
                "Judge whether the artifact looks made by the SAME production team!"
            )
        prompt = (
            f"AXIS: Video Style Fidelity & Anti-Slop Purity (Vertical: {vertical})\n"
            f"VIDEO TITLE: {title}\n"
            f"BUCKET-A STYLE REFERENCE SHEET: {style_note}\n"
            f"METADATA: {json.dumps(visuals.get('manifest_summary'), ensure_ascii=False)[:1500]}\n\n"
            "EVALUATION RUBRIC (0-100):\n"
            "1. Same-production-team fidelity vs `style_ref_sheet.jpg` (palette, surface texture, typography mood, "
            "dark/light polarity, editorial/illustrative language).\n"
            "2. Anti-Slop Purity: Penalize generic AI SaaS/dashboard tells — KPI metric tile grids, monospace timestamp "
            "pills (e.g. `00:06`), icon-badge 3-column footer cards, sterile white rounded boxes on dark backgrounds, "
            "or generic template badges.\n"
            "3. STRICT AXIS ISOLATION: Score ONLY visual identity cohesion with `style_ref_sheet.jpg`, dark/light "
            "polarity fidelity, and absence of SaaS/AI slop. Do NOT deduct points for isolated 1-2 element pixel/SVG "
            "overlaps or clipping — `visual_geometry` scores those separately."
        )
        return prompt, imgs

    raise ValueError(f"Unsupported evaluation axis: {axis!r}")


# ==============================================================================
# Panel Aggregation & Single-Vertical Evaluation
# ==============================================================================

def _merge_panel_axis_results(
    axis: str,
    raw_by_judge: dict[str, dict[str, Any]],
    judges_used: list[str],
    panel_note: str,
    elapsed_s: float,
) -> dict[str, Any]:
    per_judge: dict[str, dict[str, Any]] = {}
    for j_key, payload in raw_by_judge.items():
        norm = _normalize_axis_result(
            payload.get("result") or {},
            model_label=str(payload.get("model") or j_key),
            elapsed_s=float(payload.get("elapsed_s") or 0.0),
        )
        per_judge[j_key] = norm

    scores = [v["score"] for v in per_judge.values()]
    avg_score = round(sum(scores) / len(scores), 1) if scores else 0.0

    # Deduplicate passed/failed/evidence preserving order
    def _dedup_strings(field: str) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for jv in per_judge.values():
            for item in jv.get(field) or []:
                k = item.lower().strip()
                if k and k not in seen:
                    seen.add(k)
                    out.append(item)
        return out

    # Merge & deduplicate defects, keeping the higher severity on collision
    merged_defects: dict[tuple[str, str], dict[str, str]] = {}
    for j_key, jv in per_judge.items():
        for d in jv.get("defects") or []:
            key = (
                re.sub(r"\s+", " ", d["location"].lower().strip()),
                re.sub(r"\s+", " ", d["issue"].lower().strip())[:80],
            )
            existing = merged_defects.get(key)
            if existing is None:
                merged_defects[key] = dict(d)
            else:
                if _SEVERITY_ORDER.get(d["severity"], 9) < _SEVERITY_ORDER.get(existing["severity"], 9):
                    existing["severity"] = d["severity"]
                if len(d.get("fix") or "") > len(existing.get("fix") or ""):
                    existing["fix"] = d["fix"]

    defects_sorted = sorted(
        merged_defects.values(),
        key=lambda x: _SEVERITY_ORDER.get(x["severity"], 9),
    )

    summaries = [f"{k}: {v['summary']}" if len(per_judge) > 1 else v["summary"] for k, v in per_judge.items() if v["summary"]]
    meta = AXIS_META[axis]
    return {
        "axis": axis,
        "label": meta["label"],
        "title": meta["title"],
        "group": meta["group"],
        "score": avg_score,
        "summary": " | ".join(summaries),
        "passed_checks": _dedup_strings("passed_checks"),
        "failed_checks": _dedup_strings("failed_checks"),
        "defects": defects_sorted,
        "evidence": _dedup_strings("evidence"),
        "per_judge": per_judge,
        "judges_used": judges_used,
        "panel_note": panel_note,
        "elapsed_s": round(elapsed_s, 2),
    }


def _evaluate_single_axis(
    axis: str,
    vertical: str,
    session: dict[str, Any],
    transcript_text: str,
    visuals: dict[str, Any],
    judge_mode: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    prompt, img_files = _build_axis_prompt_and_images(axis, vertical, session, transcript_text, visuals)
    raw_by_judge, judges_used, panel_note = _run_judge_call(
        judge_mode=judge_mode,
        prompt=prompt,
        schema=AXIS_EVAL_SCHEMA,
        system_prompt=_SYSTEM_PROMPT_JUDGE,
        image_files=img_files,
        timeout_s=DEFAULT_JUDGE_TIMEOUT_S,
    )
    return _merge_panel_axis_results(
        axis,
        raw_by_judge,
        judges_used,
        panel_note,
        time.monotonic() - t0,
    )


def evaluate_vertical(
    run_dir: Path | str,
    vertical: str,
    *,
    judge_mode: str = "auto_panel",
    cache_dir: Path | str | None = None,
    session_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate one artifact vertical (`deck`, `infographic`, or `charts`) across its 4 parallel axes."""
    t0 = time.monotonic()
    vert = str(vertical).strip().lower()
    if vert not in VERTICAL_AXES:
        raise ValueError(f"Unsupported vertical {vertical!r}; expected one of {list(VERTICAL_AXES)}")

    run_path = Path(run_dir)
    eff_cache = Path(cache_dir) if cache_dir is not None else (run_path / "eval" / f"judges_cache_{vert}")
    sdir = _resolve_session_dir(run_path, session_dir)
    session_path = (sdir / "session.json") if sdir is not None else (run_path / "session" / "session.json")
    session: dict[str, Any] = {}
    if session_path.is_file():
        session = json.loads(session_path.read_text(encoding="utf-8"))

    transcript_text = build_stratified_transcript(session, max_chars=16000) if session else "(No session.json found.)"
    visuals = prepare_artifact_visuals(run_path, vert, eff_cache, session_dir=sdir)

    if not visuals.get("images") and not visuals.get("visible_text"):
        return {
            "ok": False,
            "vertical": vert,
            "judge_mode": judge_mode,
            "judges_used": [],
            "panel_note": "Artifact images and text are missing on disk.",
            "content_score": 0.0,
            "visual_score": 0.0,
            "overall_score": 0.0,
            "axes": {},
            "top_defects": [],
            "visuals": visuals,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "error": "; ".join(visuals.get("warnings") or ["Missing artifact"]),
        }

    axes_to_run = VERTICAL_AXES[vert]
    axis_results: dict[str, dict[str, Any]] = {}
    axis_errors: list[str] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            ax: _submit_with_context(
                pool,
                _evaluate_single_axis,
                ax,
                vert,
                session,
                transcript_text,
                visuals,
                judge_mode,
            )
            for ax in axes_to_run
        }
        for ax, fut in futures.items():
            try:
                axis_results[ax] = fut.result()
            except Exception as exc:
                axis_errors.append(f"{ax}: {type(exc).__name__}: {str(exc)[:180]}")

    if not axis_results:
        return {
            "ok": False,
            "vertical": vert,
            "judge_mode": judge_mode,
            "judges_used": [],
            "panel_note": "All evaluation axes failed.",
            "content_score": 0.0,
            "visual_score": 0.0,
            "overall_score": 0.0,
            "axes": {},
            "top_defects": [],
            "visuals": visuals,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "error": " | ".join(axis_errors),
        }

    content_scores = [
        res["score"] for ax, res in axis_results.items() if AXIS_META[ax]["group"] == "content"
    ]
    visual_scores = [
        res["score"] for ax, res in axis_results.items() if AXIS_META[ax]["group"] == "visual"
    ]
    content_score = round(sum(content_scores) / len(content_scores), 1) if content_scores else 0.0
    visual_score = round(sum(visual_scores) / len(visual_scores), 1) if visual_scores else 0.0
    overall_score = round(0.5 * content_score + 0.5 * visual_score, 1)

    all_defects: list[dict[str, Any]] = []
    judges_seen: list[str] = []
    panel_notes: list[str] = []
    for ax in axes_to_run:
        res = axis_results.get(ax)
        if not res:
            continue
        for j in res.get("judges_used") or []:
            if j not in judges_seen:
                judges_seen.append(j)
        pn = str(res.get("panel_note") or "").strip()
        if pn and pn not in panel_notes:
            panel_notes.append(pn)
        for d in res.get("defects") or []:
            all_defects.append({
                **d,
                "axis": ax,
                "axis_label": AXIS_META[ax]["label"],
            })

    all_defects.sort(key=lambda x: _SEVERITY_ORDER.get(str(x.get("severity") or "medium"), 9))

    return {
        "ok": True,
        "vertical": vert,
        "judge_mode": judge_mode,
        "judges_used": judges_seen,
        "panel_note": " | ".join(panel_notes),
        "content_score": content_score,
        "visual_score": visual_score,
        "overall_score": overall_score,
        "axes": axis_results,
        "top_defects": all_defects,
        "visuals": visuals,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "errors": axis_errors,
    }


# ==============================================================================
# Blind Pairwise A vs B Judge (Position-Debiased Dual-Order Swap)
# ==============================================================================

def _collect_candidate_images(snap_dir: Path, vertical: str) -> list[Path]:
    """Locate rendered artifact PNG/JPGs in a snapshot directory or run directory."""
    vert = vertical.lower()
    if vert == "deck":
        for sub in (snap_dir / "slides_png", snap_dir / "deck", snap_dir):
            if sub.is_dir():
                pngs = sorted(sub.glob("slide_*.png"))
                if pngs:
                    return pngs
                jpgs = sorted(sub.glob("slides_sheet_*.jpg"))
                if jpgs:
                    return jpgs
    elif vert == "infographic":
        for cand in (
            snap_dir / "infographic" / "infographic.png",
            snap_dir / "infographic.png",
        ):
            if cand.is_file() and cand.stat().st_size > 0:
                return [cand]
        for sub in (snap_dir / "infographic", snap_dir / "eval_visuals" / "infographic", snap_dir):
            if sub.is_dir():
                bands = sorted(sub.glob("band_*.jpg"))
                if bands:
                    return bands
    elif vert == "charts":
        for sub in (snap_dir / "charts", snap_dir):
            if sub.is_dir():
                c2x = sorted(sub.glob("chart_*_2x.png"))
                if c2x:
                    return c2x
                cjpg = sorted(sub.glob("chart_*.jpg"))
                if cjpg:
                    return cjpg
                cpng = sorted(sub.glob("chart_*.png"))
                if cpng:
                    return cpng
    return []


def _slice_tall_into_n(img_path: Path, n_slices: int) -> list[Image.Image]:
    with Image.open(img_path) as raw:
        raw.load()
        target_w = 880 if raw.width > 880 else raw.width
        im = raw.resize((target_w, max(1, int(raw.height * target_w / raw.width))), Image.Resampling.LANCZOS) if raw.width != target_w else raw.copy()
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    slices: list[Image.Image] = []
    step = im.height / max(1, n_slices)
    for i in range(n_slices):
        y0 = int(round(i * step))
        y1 = int(round((i + 1) * step))
        if y1 > y0:
            slices.append(im.crop((0, y0, im.width, y1)))
    return slices


def _make_side_by_side_sheets(
    left_imgs: list[Path],
    right_imgs: list[Path],
    vertical: str,
    out_dir: Path,
    prefix: str,
) -> list[Path]:
    """Render blind LEFT vs RIGHT comparison sheets with clear labels and zero version leaks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _load_font(24)

    if vertical == "infographic" and len(left_imgs) == 1 and len(right_imgs) == 1:
        l_tiles = _slice_tall_into_n(left_imgs[0], 4)
        r_tiles = _slice_tall_into_n(right_imgs[0], 4)
        pairs: list[tuple[Image.Image | None, Image.Image | None, str]] = [
            (
                l_tiles[i] if i < len(l_tiles) else None,
                r_tiles[i] if i < len(r_tiles) else None,
                f"BAND {i + 1}",
            )
            for i in range(max(len(l_tiles), len(r_tiles)))
        ]
    else:
        # Select up to 4 evenly distributed items for crisp side-by-side comparison
        def _pick_up_to_4(paths: list[Path]) -> list[Path]:
            if len(paths) <= 4:
                return paths
            idxs = sorted({round(i * (len(paths) - 1) / 3) for i in range(4)})
            return [paths[idx] for idx in idxs]

        l_sel = _pick_up_to_4(left_imgs)
        r_sel = _pick_up_to_4(right_imgs)
        pairs = []
        for i in range(max(len(l_sel), len(r_sel), 1)):
            l_im = None
            r_im = None
            if i < len(l_sel):
                with Image.open(l_sel[i]) as im:
                    im.load()
                    l_im = im.convert("RGB")
            if i < len(r_sel):
                with Image.open(r_sel[i]) as im:
                    im.load()
                    r_im = im.convert("RGB")
            pairs.append((l_im, r_im, f"ITEM {i + 1:02d}"))

    sheets: list[Path] = []
    col_w = 880
    pad = 24
    header_h = 56
    for idx, (l_im, r_im, tag) in enumerate(pairs, start=1):
        def _fit_col(im: Image.Image | None) -> Image.Image:
            if im is None:
                blank = Image.new("RGB", (col_w, 500), (24, 26, 36))
                return blank
            nh = max(1, int(round(im.height * (col_w / im.width))))
            return im.resize((col_w, nh), Image.Resampling.LANCZOS)

        lf = _fit_col(l_im)
        rf = _fit_col(r_im)
        body_h = max(lf.height, rf.height)
        canvas = Image.new("RGB", (pad * 3 + col_w * 2, header_h + body_h + pad), (12, 14, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 14), f"CANDIDATE LEFT — {tag}", fill=(140, 210, 255), font=font)
        draw.text((pad * 2 + col_w, 14), f"CANDIDATE RIGHT — {tag}", fill=(255, 200, 120), font=font)
        canvas.paste(lf, (pad, header_h))
        canvas.paste(rf, (pad * 2 + col_w, header_h))

        out_p = out_dir / f"{prefix}_{idx}.jpg"
        _save_jpeg_under_limit(canvas, out_p, max_bytes=MAX_SHEET_BYTES)
        sheets.append(out_p)
    return sheets


def _map_side_to_candidate(choice: str, left_is: str) -> str:
    c = str(choice or "tie").strip().lower()
    if c == "left":
        return left_is
    if c == "right":
        return "B" if left_is == "A" else "A"
    return "tie"


def _run_pairwise_order(
    sheets: list[Path],
    style_ref: Path | None,
    vertical: str,
    title: str,
    judge_mode: str,
) -> tuple[dict[str, Any], list[str]]:
    imgs = list(sheets)
    style_hint = "No style reference sheet available."
    if style_ref and style_ref.is_file():
        imgs.append(style_ref)
        style_hint = "The FINAL image attached is `style_ref_sheet.jpg` (Bucket A video visual style reference)."

    prompt = (
        f"BLIND PAIRWISE COMPARISON (Vertical: {vertical})\n"
        f"VIDEO TITLE: {title}\n"
        f"{style_hint}\n\n"
        "Each comparison image shows CANDIDATE LEFT vs CANDIDATE RIGHT side-by-side.\n"
        "Compare them strictly on:\n"
        "1. Content & Narrative Substance (video coverage, accuracy, substantive non-trivial charts/diagrams).\n"
        "2. Visual Craft & Geometry (zero overlaps, zero clipping, crisp hierarchy, legibility).\n"
        "3. Style Fidelity & Anti-Slop Purity (same-production-team feel vs generic SaaS tells).\n\n"
        "Decide `winner` ('left' | 'right' | 'tie'), per-dimension winners (`content_winner`, "
        "`visual_winner`, `style_winner`), `confidence` ('high' | 'medium' | 'low'), and concise `rationale`."
    )
    raw_by_judge, judges_used, _ = _run_judge_call(
        judge_mode=judge_mode,
        prompt=prompt,
        schema=PAIRWISE_SCHEMA,
        system_prompt=_SYSTEM_PROMPT_JUDGE,
        image_files=imgs,
        timeout_s=DEFAULT_JUDGE_TIMEOUT_S,
    )

    # Aggregate across panel judges if dual
    parsed_list = [v["result"] for v in raw_by_judge.values() if isinstance(v.get("result"), dict)]
    if len(parsed_list) == 1:
        return parsed_list[0], judges_used

    def _agg_side(field: str) -> str:
        votes = [str(p.get(field) or "tie").lower() for p in parsed_list]
        if votes[0] == votes[1]:
            return votes[0]
        if "tie" in votes:
            other = [v for v in votes if v != "tie"][0]
            return other
        return "tie"

    return {
        "winner": _agg_side("winner"),
        "confidence": "high" if parsed_list[0].get("winner") == parsed_list[1].get("winner") else "low",
        "content_winner": _agg_side("content_winner"),
        "visual_winner": _agg_side("visual_winner"),
        "style_winner": _agg_side("style_winner"),
        "rationale": " | ".join(str(p.get("rationale") or "").strip() for p in parsed_list if p.get("rationale")),
    }, judges_used


def evaluate_pairwise_match(
    snap_a_dir: Path | str,
    snap_b_dir: Path | str,
    run_dir: Path | str,
    vertical: str,
    *,
    judge_mode: str = "auto_panel",
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run blind A vs B pairwise comparison in BOTH orders (A|B and B|A) to eliminate position bias."""
    t0 = time.monotonic()
    vert = str(vertical).strip().lower()
    if vert not in VERTICAL_AXES:
        raise ValueError(f"Unsupported vertical {vertical!r}; expected one of {list(VERTICAL_AXES)}")

    dir_a = Path(snap_a_dir)
    dir_b = Path(snap_b_dir)
    run_path = Path(run_dir)

    imgs_a = _collect_candidate_images(dir_a, vert)
    imgs_b = _collect_candidate_images(dir_b, vert)
    if not imgs_a or not imgs_b:
        return {
            "ok": False,
            "vertical": vert,
            "winner": "tie",
            "position_consistent": False,
            "confidence": "low",
            "rationale": f"Missing candidate images (A={len(imgs_a)}, B={len(imgs_b)}).",
            "axis_winners": {"content": "tie", "visual": "tie", "style": "tie"},
            "judges_used": [],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    style_ref, _ = _resolve_ref_sheets(dir_a)
    if style_ref is None:
        style_ref, _ = _resolve_ref_sheets(run_path)

    session_title = run_path.name
    session_path = run_path / "session" / "session.json"
    if session_path.is_file():
        try:
            sess = json.loads(session_path.read_text(encoding="utf-8"))
            session_title = str(sess.get("title") or (sess.get("video") or {}).get("name") or session_title)
        except Exception:
            pass

    eff_cache = Path(cache_dir) if cache_dir is not None else (run_path / "eval" / f"pairwise_{vert}_{int(time.time())}")
    order1_sheets = _make_side_by_side_sheets(imgs_a, imgs_b, vert, eff_cache, "order1_AB")
    order2_sheets = _make_side_by_side_sheets(imgs_b, imgs_a, vert, eff_cache, "order2_BA")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = _submit_with_context(pool, _run_pairwise_order, order1_sheets, style_ref, vert, session_title, judge_mode)
        f2 = _submit_with_context(pool, _run_pairwise_order, order2_sheets, style_ref, vert, session_title, judge_mode)
        res1, judges1 = f1.result()
        res2, judges2 = f2.result()

    w1 = _map_side_to_candidate(res1.get("winner", "tie"), left_is="A")
    w2 = _map_side_to_candidate(res2.get("winner", "tie"), left_is="B")

    if w1 == w2:
        final_winner = w1
        position_consistent = True
    else:
        final_winner = "tie"
        position_consistent = False

    axis_winners: dict[str, str] = {}
    for ax_key, src_field in (("content", "content_winner"), ("visual", "visual_winner"), ("style", "style_winner")):
        aw1 = _map_side_to_candidate(res1.get(src_field, "tie"), left_is="A")
        aw2 = _map_side_to_candidate(res2.get(src_field, "tie"), left_is="B")
        axis_winners[ax_key] = aw1 if aw1 == aw2 else "tie"

    conf_levels = {"high": 2, "medium": 1, "low": 0}
    if not position_consistent:
        confidence = "low"
    else:
        c1 = conf_levels.get(str(res1.get("confidence") or "medium").lower(), 1)
        c2 = conf_levels.get(str(res2.get("confidence") or "medium").lower(), 1)
        c_min = min(c1, c2)
        confidence = "high" if c_min >= 2 else ("medium" if c_min == 1 else "low")

    judges_used: list[str] = []
    for j in judges1 + judges2:
        if j not in judges_used:
            judges_used.append(j)

    r1 = str(res1.get("rationale") or "").strip()
    r2 = str(res2.get("rationale") or "").strip()
    if position_consistent:
        rationale = f"[Consistent across A|B & B|A] {r1}" + (f" / Swap check: {r2}" if r2 and r2 != r1 else "")
    else:
        rationale = f"[Position disagreement: A|B->{w1}, B|A->{w2} -> Tie] Order 1: {r1} | Order 2: {r2}"

    return {
        "ok": True,
        "vertical": vert,
        "winner": final_winner,
        "position_consistent": position_consistent,
        "confidence": confidence,
        "rationale": rationale,
        "axis_winners": axis_winners,
        "order_1_mapped": w1,
        "order_2_mapped": w2,
        "judges_used": judges_used,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
