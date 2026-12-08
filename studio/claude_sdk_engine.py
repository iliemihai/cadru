"""Multi-Agent Creative & Adversarial LLM Harness (`claude_agent_sdk` + Anthropic API + Gemini API) for Video-to-Deck Studio.

Architecture (v5 / WP-F):
  1. Frozen StyleSpec v2 & Verified Data Ledger:
     - Consumes read-only frozen `runs/<slug>/session/style_spec.json` (`sha256`) when available;
       never lets the deck generator LLM override `theme_family` or `accent_hex`.
     - Consumes verified `runs/<slug>/session/ledger.json` (`fact_ids`, `0.1s` float provenance,
       ASR primary on OCR-vs-ASR conflict) and secret-redacted session frames (PoC mode: keeps faces).
     - Preserves all chapters evenly for long videos (>45 min up to 3h) via Chapter Map-Reduce
       and enforces duration-aware Density Controller slide budgets.
  2. Deterministic Compilers & Chrome Physics Render (v1):
     - Compiles & audits all vector figures, renders 1920x1080 `deck.html` + `slides_png/`, and runs
       the Lean Physics Kernel (overlap, clipping, WCAG contrast, density, numeric faithfulness).
  3. Multimodal Adversarial Critic Partner (Claude / Gemini cross-examination):
     - Inspects a stitched visual contact sheet of the ACTUAL rendered 1080p slides + transcript evidence
       + Physics Kernel report.
     - Ruthlessly flags weak narrative transitions, cluttered cards, ugly diagrams, or ungrounded claims,
       returning surgical revisions (`REVISE` -> v2 render + final Physics sign-off).
"""
from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import gc
import hashlib
import html
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "/Users/mihai/.local/bin/claude"
KEY_FILES = [
    WORKSPACE_ROOT / "ingest" / "cadru_key.txt",
    Path.home() / "Downloads" / "cadru_key.txt",
    Path.home() / ".config" / "cadru" / "api_key",
]


class LLMNotAuthenticatedError(RuntimeError):
    """Raised when no LLM backend (Claude SDK, Anthropic API, or Gemini API) is authenticated."""


def _load_saved_keys() -> None:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return
    for kf in KEY_FILES:
        try:
            if not kf.is_file():
                continue
            raw = kf.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if raw.startswith("sk-ant-"):
                os.environ["ANTHROPIC_API_KEY"] = raw
                return
            if raw.startswith("AIza"):
                os.environ["GEMINI_API_KEY"] = raw
                return
        except OSError:
            continue


def claude_sdk_status() -> dict[str, Any]:
    """Detect all authenticated LLM backends (`claude_agent_sdk`, `anthropic_api`, `gemini_api`)."""
    _load_saved_keys()
    sdk_ok = False
    sdk_ver = None
    try:
        import claude_agent_sdk
        sdk_ok = True
        sdk_ver = getattr(claude_agent_sdk, "__version__", "installed")
    except ImportError:
        pass

    cli_exists = Path(CLAUDE_BIN).is_file() and os.access(CLAUDE_BIN, os.X_OK)
    claude_logged_in = False
    auth_method = "none"
    if cli_exists:
        try:
            r = subprocess.run([CLAUDE_BIN, "auth", "status"], capture_output=True, text=True, timeout=4)
            txt = (r.stdout or r.stderr or "").strip()
            s_idx, e_idx = txt.find("{"), txt.rfind("}")
            info = json.loads(txt[s_idx : e_idx + 1]) if (s_idx >= 0 and e_idx > s_idx) else {}
            claude_logged_in = bool(info.get("loggedIn"))
            auth_method = str(info.get("authMethod") or ("oauth" if claude_logged_in else "none"))
        except Exception:
            pass

    anth_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    gem_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    providers: list[str] = []
    if sdk_ok and cli_exists and claude_logged_in:
        providers.append("claude_agent_sdk")
    if anth_key:
        providers.append("anthropic_api")
    if gem_key:
        providers.append("gemini_api")

    mode = providers[0] if providers else "unauthenticated"
    return {
        "ready": bool(providers),
        "mode": mode,
        "providers": providers,
        "sdk_installed": sdk_ok,
        "sdk_version": sdk_ver,
        "cli_path": CLAUDE_BIN if cli_exists else None,
        "claude_logged_in": claude_logged_in,
        "logged_in": bool(providers),
        "auth_method": auth_method,
        "login_cmd": "claude auth login",
    }


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    raw = (raw_text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    s_idx, e_idx = raw.find("{"), raw.rfind("}")
    if s_idx >= 0 and e_idx > s_idx:
        return json.loads(raw[s_idx : e_idx + 1])
    raise ValueError(f"LLM did not return valid JSON object: {raw[:240]}")


DEFAULT_LLM_TIMEOUT_S = float(os.environ.get("CADRU_LLM_TIMEOUT_S") or 150.0)

_LLM_TRACE_LOCK = threading.Lock()
_LLM_TRACE_FILE_VAR: contextvars.ContextVar[Path | None] = contextvars.ContextVar(
    "cadru_llm_trace_file",
    default=None,
)


def set_llm_trace_file(path: str | Path | None) -> contextvars.Token[Path | None]:
    """Set (or clear when None) the active per-run LLM trace log file for the current context."""
    target = Path(path) if (path is not None and str(path).strip()) else None
    return _LLM_TRACE_FILE_VAR.set(target)


def reset_llm_trace_file(token: contextvars.Token[Path | None] | None = None) -> None:
    """Reset the active per-run LLM trace log file using a ContextVar token (or clear to None)."""
    if token is not None:
        try:
            _LLM_TRACE_FILE_VAR.reset(token)
            return
        except Exception:
            pass
    _LLM_TRACE_FILE_VAR.set(None)


def get_llm_trace_file() -> Path | None:
    """Return the active per-run LLM trace log file, if any."""
    return _LLM_TRACE_FILE_VAR.get()


def _llm_trace(msg: str, *, trace_file: Path | None = None) -> None:
    """Thread-safe live trace logger writing timestamped lines to stdout and active run log file."""
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] [llm-trace] {msg}"
    tf = trace_file if trace_file is not None else _LLM_TRACE_FILE_VAR.get()
    with _LLM_TRACE_LOCK:
        print(line, flush=True)
        if tf is not None:
            try:
                tf_path = Path(tf)
                tf_path.parent.mkdir(parents=True, exist_ok=True)
                with tf_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
            except Exception:
                pass


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        x = float(val)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine from sync code even if an event loop is already running in this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


def _kill_query_transport(*roots: Any) -> int:
    """Best-effort immediate termination of any live child subprocess owned by a Claude SDK query."""
    killed = 0
    seen: set[int] = set()
    stack: list[Any] = [r for r in roots if r is not None]
    _SKIP_TYPES = (str, bytes, bytearray, int, float, bool, dict, list, tuple, set, frozenset)
    while stack:
        obj = stack.pop()
        if obj is None:
            continue
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)

        proc = getattr(obj, "_process", None)
        if proc is not None and id(proc) not in seen:
            seen.add(id(proc))
            try:
                rc = getattr(proc, "returncode", "unknown")
                if rc is None:
                    kill_fn = getattr(proc, "kill", None)
                    term_fn = getattr(proc, "terminate", None)
                    if callable(kill_fn):
                        kill_fn()
                        killed += 1
                    elif callable(term_fn):
                        term_fn()
                        killed += 1
            except ProcessLookupError:
                pass
            except Exception:
                pass

        for attr in ("ag_frame", "cr_frame", "gi_frame"):
            frame = getattr(obj, attr, None)
            if frame is not None and id(frame) not in seen:
                seen.add(id(frame))
                try:
                    for val in frame.f_locals.values():
                        if val is not None and not isinstance(val, _SKIP_TYPES) and id(val) not in seen:
                            stack.append(val)
                except Exception:
                    pass
        for attr in ("ag_await", "cr_await", "gi_yieldfrom"):
            nxt = getattr(obj, attr, None)
            if nxt is not None and id(nxt) not in seen:
                stack.append(nxt)
        get_coro = getattr(obj, "get_coro", None)
        if callable(get_coro):
            try:
                coro = get_coro()
                if coro is not None and id(coro) not in seen:
                    stack.append(coro)
            except Exception:
                pass
        if type(obj).__name__ in ("async_generator_asend", "async_generator_athrow", "async_generator"):
            try:
                for ref in gc.get_referents(obj):
                    if ref is not None and not isinstance(ref, _SKIP_TYPES) and id(ref) not in seen:
                        stack.append(ref)
            except Exception:
                pass
    return killed


async def _query_claude_sdk_async(
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str = "",
    image_dirs: list[str] | None = None,
    effort: str = "high",
    model: str | None = None,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
    max_turns: int | None = None,
) -> dict[str, Any]:
    import claude_agent_sdk
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, TextBlock, query

    SystemMessage = getattr(claude_agent_sdk, "SystemMessage", None)
    RateLimitEvent = getattr(claude_agent_sdk, "RateLimitEvent", None)
    HookEventMessage = getattr(claude_agent_sdk, "HookEventMessage", None)
    ToolUseBlock = getattr(claude_agent_sdk, "ToolUseBlock", None)
    ThinkingBlock = getattr(claude_agent_sdk, "ThinkingBlock", None)

    raw_timeout = _safe_float(timeout_s, DEFAULT_LLM_TIMEOUT_S)
    eff_timeout = DEFAULT_LLM_TIMEOUT_S if raw_timeout <= 0 else max(0.5, raw_timeout)
    eff_turns = max_turns if (isinstance(max_turns, int) and max_turns > 0) else (
        min(10, max(6, len(image_dirs or []) * 2 + 4)) if image_dirs else 4
    )
    eff_model = model or "claude-opus-5-5"
    eff_effort = effort if effort in ("low", "medium", "high") else "high"

    t_mono = time.monotonic()
    call_tag = f"sdk:{eff_model}:{int(time.time() * 1000) % 100000:05d}"
    stderr_lines = 0
    _MAX_STDERR_LINES = 40

    def on_stderr(line: str) -> None:
        nonlocal stderr_lines
        txt = (line or "").strip()
        if not txt:
            return
        stderr_lines += 1
        elapsed = time.monotonic() - t_mono
        if stderr_lines <= _MAX_STDERR_LINES:
            _llm_trace(f"[{call_tag} +{elapsed:.1f}s] stderr: {txt[:280]}")
        elif stderr_lines == _MAX_STDERR_LINES + 1:
            _llm_trace(f"[{call_tag} +{elapsed:.1f}s] stderr: (further stderr lines suppressed)")

    opts = ClaudeAgentOptions(
        cli_path=CLAUDE_BIN,
        system_prompt=system_prompt or "You are an elite presentation narrative architect and visual designer.",
        permission_mode="bypassPermissions",
        tools=["Read"] if image_dirs else [],
        add_dirs=image_dirs or [],
        effort=eff_effort,
        model=eff_model,
        output_format={"type": "json_schema", "schema": schema},
        max_turns=eff_turns,
        max_buffer_size=8 * 1024 * 1024,
        setting_sources=[],
        strict_mcp_config=True,
        mcp_servers={},
        plugins=[],
        stderr=on_stderr,
    )

    try:
        schema_bytes = len(json.dumps(schema))
    except Exception:
        schema_bytes = 0
    _llm_trace(
        f"[{call_tag} +0.0s] start model={eff_model} effort={eff_effort} "
        f"timeout={eff_timeout:.1f}s prompt_chars={len(prompt or '')} "
        f"schema_bytes={schema_bytes} img_dirs={len(image_dirs or [])} isolated=True"
    )

    structured = None
    last_text = ""
    used_model = model or "claude-agent-sdk"
    usage_dict: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0}
    retry_count = 0
    last_retry_detail = ""
    gen = query(prompt=prompt, options=opts)

    async def _consume() -> None:
        nonlocal structured, last_text, used_model, usage_dict, retry_count, last_retry_detail
        async for msg in gen:
            elapsed = time.monotonic() - t_mono
            mtype = type(msg).__name__

            if (SystemMessage is not None and isinstance(msg, SystemMessage)) or mtype == "SystemMessage":
                subtype = str(getattr(msg, "subtype", "") or "")
                data = getattr(msg, "data", None)
                if subtype == "init":
                    d = data if isinstance(data, dict) else {}
                    _llm_trace(
                        f"[{call_tag} +{elapsed:.1f}s] init model={d.get('model')} "
                        f"tools={len(d.get('tools') or [])} mcp={len(d.get('mcp_servers') or [])} "
                        f"plugins={len(d.get('plugins') or [])}"
                    )
                elif subtype == "api_retry":
                    retry_count += 1
                    try:
                        detail = json.dumps(data, ensure_ascii=False, default=str) if data is not None else "{}"
                    except Exception:
                        detail = repr(data)
                    last_retry_detail = detail[:600]
                    _llm_trace(
                        f"[{call_tag} +{elapsed:.1f}s] api_retry #{retry_count} data={last_retry_detail}"
                    )
                    if retry_count >= 3:
                        raise RuntimeError(
                            f"Claude Agent SDK api_retry storm ({retry_count}x): {last_retry_detail}"
                        )
                else:
                    try:
                        d_str = json.dumps(data, ensure_ascii=False, default=str) if data is not None else ""
                    except Exception:
                        d_str = repr(data)
                    _llm_trace(f"[{call_tag} +{elapsed:.1f}s] SystemMessage({subtype}) {d_str[:240]}")

            elif (RateLimitEvent is not None and isinstance(msg, RateLimitEvent)) or mtype == "RateLimitEvent":
                rl_info = getattr(msg, "rate_limit_info", None)
                _llm_trace(f"[{call_tag} +{elapsed:.1f}s] RateLimitEvent info={repr(rl_info)[:300]}")

            elif (HookEventMessage is not None and isinstance(msg, HookEventMessage)) or mtype == "HookEventMessage":
                _llm_trace(f"[{call_tag} +{elapsed:.1f}s] HookEventMessage(unexpected) {repr(msg)[:240]}")

            elif isinstance(msg, AssistantMessage) or mtype == "AssistantMessage":
                if getattr(msg, "model", None):
                    used_model = msg.model
                tool_names: list[str] = []
                text_chars = 0
                thinking_chars = 0
                other_blocks = 0
                for block in getattr(msg, "content", []) or []:
                    btype = type(block).__name__
                    if isinstance(block, TextBlock) or btype == "TextBlock":
                        btxt = getattr(block, "text", "") or ""
                        if btxt:
                            last_text = btxt
                            text_chars += len(btxt)
                    elif (ToolUseBlock is not None and isinstance(block, ToolUseBlock)) or btype == "ToolUseBlock":
                        tool_names.append(str(getattr(block, "name", "?")))
                    elif (ThinkingBlock is not None and isinstance(block, ThinkingBlock)) or btype == "ThinkingBlock":
                        thinking_chars += len(getattr(block, "thinking", "") or "")
                    else:
                        other_blocks += 1
                _llm_trace(
                    f"[{call_tag} +{elapsed:.1f}s] AssistantMessage model={used_model} "
                    f"tools={tool_names} text_len={text_chars} thinking_len={thinking_chars}"
                    + (f" other={other_blocks}" if other_blocks else "")
                )

            elif isinstance(msg, ResultMessage) or mtype == "ResultMessage":
                is_err = bool(getattr(msg, "is_error", False))
                so = getattr(msg, "structured_output", None)
                so_keys = list(so.keys()) if isinstance(so, dict) else None
                raw_usage = getattr(msg, "usage", None)
                if isinstance(raw_usage, dict):
                    usage_dict = {
                        "input_tokens": int(raw_usage.get("input_tokens") or 0),
                        "output_tokens": int(raw_usage.get("output_tokens") or 0),
                    }
                _llm_trace(
                    f"[{call_tag} +{elapsed:.1f}s] ResultMessage is_error={is_err} "
                    f"subtype={getattr(msg, 'subtype', None)} api_status={getattr(msg, 'api_error_status', None)} "
                    f"usage={usage_dict} structured_keys={so_keys} total={elapsed:.1f}s"
                )
                if is_err:
                    raise RuntimeError(f"Claude Agent SDK error: {getattr(msg, 'result', '')}")
                if isinstance(so, dict):
                    structured = so
                elif isinstance(getattr(msg, "result", None), str) and msg.result.strip():
                    last_text = msg.result.strip()

    task = asyncio.create_task(_consume())
    timed_out = False
    try:
        done, _ = await asyncio.wait({task}, timeout=eff_timeout)
        if task not in done:
            timed_out = True
            elapsed = time.monotonic() - t_mono
            killed = _kill_query_transport(task, gen)
            _llm_trace(
                f"[{call_tag} +{elapsed:.1f}s] TIMEOUT after {eff_timeout:.1f}s "
                f"(killed_procs={killed}); cancelling task"
            )
            task.cancel()
            await asyncio.wait({task}, timeout=0.8)
            if not task.done():
                task.cancel()
                await asyncio.wait({task}, timeout=0.4)
            raise TimeoutError(
                f"Claude Agent SDK timed out after {eff_timeout:.1f}s (model={eff_model})"
            )
        task.result()
    except TimeoutError:
        raise
    except Exception as exc:
        elapsed = time.monotonic() - t_mono
        killed = _kill_query_transport(task, gen)
        _llm_trace(
            f"[{call_tag} +{elapsed:.1f}s] ERROR {type(exc).__name__}: {str(exc)[:260]} (killed_procs={killed})"
        )
        raise
    finally:
        if not timed_out and not task.done():
            _kill_query_transport(task, gen)
            task.cancel()
            try:
                await asyncio.wait({task}, timeout=0.5)
            except Exception:
                pass
        if task.done() and not getattr(gen, "ag_running", False):
            aclose_fn = getattr(gen, "aclose", None)
            if callable(aclose_fn):
                close_task = asyncio.create_task(aclose_fn())
                try:
                    done_c, _ = await asyncio.wait({close_task}, timeout=1.0 if timed_out else 2.5)
                    if close_task not in done_c:
                        _kill_query_transport(close_task, gen)
                        close_task.cancel()
                        await asyncio.wait({close_task}, timeout=0.3)
                    else:
                        try:
                            close_task.result()
                        except BaseException:
                            pass
                except BaseException:
                    pass

    if structured is None:
        structured = _extract_json_dict(last_text)

    return {"result": structured, "model": used_model, "usage": usage_dict}


_LLM_FORBIDDEN_SCHEMA_KEYS = frozenset({
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "multipleOf",
    "uniqueItems",
})


def _sanitize_json_schema_for_llm(obj: Any) -> Any:
    """Recursively strip JSON Schema bounds unsupported by Anthropic/Gemini structured outputs."""
    if isinstance(obj, dict):
        return {
            k: _sanitize_json_schema_for_llm(v)
            for k, v in obj.items()
            if k not in _LLM_FORBIDDEN_SCHEMA_KEYS
        }
    if isinstance(obj, list):
        return [_sanitize_json_schema_for_llm(x) for x in obj]
    return obj


def _run_single_llm_attempt(
    chosen: str,
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str,
    local_imgs: list[Path],
    effort: str,
    model: str | None,
    t0: float,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
) -> dict[str, Any]:
    raw_timeout = _safe_float(timeout_s, DEFAULT_LLM_TIMEOUT_S)
    eff_timeout = DEFAULT_LLM_TIMEOUT_S if raw_timeout <= 0 else max(0.5, raw_timeout)
    valid_imgs = [Path(p) for p in (local_imgs or []) if p and Path(p).is_file() and Path(p).stat().st_size > 0]

    if chosen == "claude_agent_sdk":
        img_dirs = sorted({str(p.parent) for p in valid_imgs})
        full_prompt = prompt
        if valid_imgs:
            refs = "\n".join(f"- Image {i + 1}: {p}" for i, p in enumerate(valid_imgs))
            full_prompt = f"First inspect these image files using Read:\n{refs}\n\n{prompt}"
        out = _run_coro_sync(
            _query_claude_sdk_async(
                prompt=full_prompt,
                schema=schema,
                system_prompt=system_prompt,
                image_dirs=img_dirs,
                effort=effort,
                model=model,
                timeout_s=eff_timeout,
            )
        )
        out["seconds"] = round(time.time() - t0, 1)
        out["provider"] = "claude_agent_sdk"
        return out

    if chosen == "anthropic_api":
        import anthropic

        client = anthropic.Anthropic(timeout=eff_timeout)
        content: list[dict[str, Any]] = []
        for idx, p in enumerate(valid_imgs):
            b64_str = base64.b64encode(p.read_bytes()).decode("ascii")
            mtype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            content.append({"type": "text", "text": f"Image {idx + 1}/{len(valid_imgs)}"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": mtype, "data": b64_str}})
        content.append({"type": "text", "text": prompt})
        resp = client.beta.messages.create(
            model=model or "claude-opus-5-5",
            max_tokens=16000,
            system=system_prompt or "You are an elite presentation narrative architect.",
            output_config={
                "effort": effort if effort in ("low", "medium", "high") else "high",
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[{"role": "user", "content": content}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        return {
            "result": _extract_json_dict(text),
            "model": resp.model,
            "provider": "anthropic_api",
            "seconds": round(time.time() - t0, 1),
            "usage": {
                "input_tokens": int(getattr(resp.usage, "input_tokens", 0)),
                "output_tokens": int(getattr(resp.usage, "output_tokens", 0)),
            },
        }

    # gemini_api
    from google import genai
    from google.genai import types

    gem_model = model if (model and str(model).startswith("gemini-")) else "gemini-2.5-pro"
    try:
        client = genai.Client(http_options=types.HttpOptions(timeout=int(eff_timeout * 1000)))
    except Exception:
        client = genai.Client()
    parts: list[Any] = []
    for p in valid_imgs:
        mtype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        parts.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mtype))
    parts.append(prompt)
    resp = client.models.generate_content(
        model=gem_model,
        contents=parts,
        config={
            "system_instruction": system_prompt or "You are an elite presentation narrative architect.",
            "response_mime_type": "application/json",
            "response_json_schema": schema,
        },
    )
    return {
        "result": _extract_json_dict(resp.text),
        "model": gem_model,
        "provider": "gemini_api",
        "seconds": round(time.time() - t0, 1),
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }


def query_claude_sdk_json(
    prompt: str,
    schema: dict[str, Any],
    system_prompt: str = "",
    images_b64: list[str] | None = None,
    image_files: list[Path] | None = None,
    effort: str = "high",
    model: str | None = None,
    prefer_provider: str | None = None,
    timeout_s: float = DEFAULT_LLM_TIMEOUT_S,
) -> dict[str, Any]:
    """Unified structured multimodal LLM call across Claude Agent SDK, Anthropic API, and Gemini API."""
    st = claude_sdk_status()
    providers = list(st["providers"])
    if prefer_provider and prefer_provider in providers:
        providers.remove(prefer_provider)
        providers.insert(0, prefer_provider)

    if not providers:
        raise LLMNotAuthenticatedError(
            "No LLM provider is authenticated. Run `claude auth login` in Terminal "
            "(or set ANTHROPIC_API_KEY / GEMINI_API_KEY)."
        )

    clean_schema = _sanitize_json_schema_for_llm(schema)
    attempts: list[tuple[str, str | None, bool]] = []
    for prov in providers:
        attempts.append((prov, model, True))
        if prov in ("claude_agent_sdk", "anthropic_api") and (
            model is None or "opus" in str(model).lower()
        ):
            attempts.append((prov, "claude-sonnet-5-5", True))

    t0 = time.time()
    tmp_dir: str | None = None

    try:
        local_imgs: list[Path] = [Path(p) for p in (image_files or []) if p and Path(p).is_file()]
        if images_b64:
            tmp_dir = tempfile.mkdtemp(prefix="cadru_llm_imgs_")
            for idx, b64 in enumerate(images_b64):
                raw_b64 = str(b64).split(",", 1)[-1]
                p = Path(tmp_dir) / f"img_{idx + 1:02d}.jpg"
                p.write_bytes(base64.b64decode(raw_b64))
                local_imgs.append(p)

        # If image Read fails/times out across all multimodal attempts, add one text-only Sonnet safety net
        if local_imgs and providers:
            p0 = providers[0]
            fallback_m = "claude-sonnet-5-5" if p0 in ("claude_agent_sdk", "anthropic_api") else None
            attempts.append((p0, fallback_m, False))

        errors: list[str] = []
        last_exc: Exception | None = None
        for idx, (prov, attempt_model, use_imgs) in enumerate(attempts):
            try:
                out = _run_single_llm_attempt(
                    chosen=prov,
                    prompt=prompt,
                    schema=clean_schema,
                    system_prompt=system_prompt,
                    local_imgs=local_imgs if use_imgs else [],
                    effort=effort,
                    model=attempt_model,
                    t0=t0,
                    timeout_s=timeout_s,
                )
                if not isinstance(out.get("result"), dict) or not out["result"]:
                    raise RuntimeError(f"{prov}/{attempt_model or 'default'} returned empty JSON result")
                return out
            except Exception as exc:
                last_exc = exc
                err_txt = str(exc).strip().replace("\n", " ")[:180]
                mode_tag = "" if use_imgs else ",text-only"
                errors.append(f"{prov}({attempt_model or 'default'}{mode_tag}): {err_txt}")
                if idx + 1 < len(attempts):
                    nxt_p, nxt_m, nxt_img = attempts[idx + 1]
                    nxt_tag = "" if nxt_img else ",text-only"
                    _llm_trace(
                        f"[LLM fallback] {prov}({attempt_model or 'default'}{mode_tag}) failed ({err_txt}) "
                        f"-> retrying {nxt_p}({nxt_m or 'default'}{nxt_tag})"
                    )
        raise RuntimeError(f"All LLM attempts failed: {' | '.join(errors)}") from last_exc
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ==============================================================================
# Creative Storyboard Schema + Multimodal Adversarial Critic Schema
# ==============================================================================

SLIDE_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "layout_kind",
        "kicker",
        "title",
        "subtitle",
        "bullets",
        "metric",
        "metric_unit",
        "formula_display",
        "formula_sub",
        "caption",
        "diagram_ref",
        "custom_svg",
        "frame_id",
        "timestamp",
        "fact_ids",
        "cards",
        "pillars",
        "comparison",
        "speaker_note",
    ],
    "properties": {
        "layout_kind": {
            "type": "string",
            "enum": [
                "hero-cover",
                "chapter-opener",
                "editorial-split",
                "giant-metric",
                "bento-grid",
                "full-canvas-diagram",
                "theorem-or-insight",
                "comparison-matrix",
                "timeline-progression",
                "synthesis-closing",
            ],
        },
        "kicker": {"type": "string"},
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "metric": {"type": "string"},
        "metric_unit": {"type": "string"},
        "formula_display": {"type": "string"},
        "formula_sub": {"type": "string"},
        "caption": {"type": "string"},
        "diagram_ref": {"type": "string", "enum": ["none", "chart", "flow", "custom_svg"]},
        "custom_svg": {"type": "string"},
        "frame_id": {"type": "string"},
        "timestamp": {"type": "string"},
        "fact_ids": {"type": "array", "items": {"type": "string"}},
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tag", "title", "body"],
                "properties": {
                    "tag": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
            },
        },
        "pillars": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "head", "detail"],
                "properties": {
                    "label": {"type": "string"},
                    "head": {"type": "string"},
                    "detail": {"type": "string"},
                },
            },
        },
        "comparison": {
            "type": "object",
            "additionalProperties": False,
            "required": ["columns", "winner_index", "rows"],
            "properties": {
                "columns": {"type": "array", "items": {"type": "string"}},
                "winner_index": {"type": "integer"},
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["criterion", "values"],
                        "properties": {
                            "criterion": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
        "speaker_note": {"type": "string"},
    },
}

HARNESS_STORYBOARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title",
        "kicker",
        "summary",
        "narrative_thesis",
        "skips",
        "chapters",
        "chart_spec",
        "flow_spec",
        "slides_plan",
    ],
    "properties": {
        "title": {"type": "string"},
        "kicker": {"type": "string"},
        "summary": {"type": "string"},
        "narrative_thesis": {"type": "string"},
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
        "chart_spec": {
            "type": "object",
            "additionalProperties": False,
            "required": ["title", "x_label", "bars"],
            "properties": {
                "title": {"type": "string"},
                "x_label": {"type": "string"},
                "bars": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["label", "value", "annotation"],
                        "properties": {
                            "label": {"type": "string"},
                            "value": {"type": "number"},
                            "annotation": {"type": "string"},
                        },
                    },
                },
            },
        },
        "flow_spec": {
            "type": "object",
            "additionalProperties": False,
            "required": ["title", "nodes"],
            "properties": {
                "title": {"type": "string"},
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["tag", "title", "detail", "highlight"],
                        "properties": {
                            "tag": {"type": "string"},
                            "title": {"type": "string"},
                            "detail": {"type": "string"},
                            "highlight": {"type": "boolean"},
                        },
                    },
                },
            },
        },
        "slides_plan": {"type": "array", "items": SLIDE_ITEM_SCHEMA},
    },
}

ADVERSARIAL_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "score_0_100",
        "content_score",
        "design_score",
        "coherence_score",
        "verdict",
        "critique_summary",
        "slide_issues",
        "revised_slides_plan",
    ],
    "properties": {
        "score_0_100": {"type": "number"},
        "content_score": {"type": "number"},
        "design_score": {"type": "number"},
        "coherence_score": {"type": "number"},
        "verdict": {"type": "string", "enum": ["APPROVE", "REVISE"]},
        "critique_summary": {"type": "string"},
        "slide_issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slide_num", "issue", "fix_applied"],
                "properties": {
                    "slide_num": {"type": "integer"},
                    "issue": {"type": "string"},
                    "fix_applied": {"type": "string"},
                },
            },
        },
        "revised_slides_plan": {"type": "array", "items": SLIDE_ITEM_SCHEMA},
    },
}


def _slugify(name: str) -> str:
    stem = Path(name or "video").stem.lower()
    clean = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:26] or "deck"
    digest = hashlib.sha1((name or "video").encode("utf-8")).hexdigest()[:8]
    return f"{digest}_{clean}"


def _round_t_s(sec: float | int | None) -> float:
    """Keep 0.1s float precision internally for exact video deep-linking (B5)."""
    try:
        return round(max(0.0, float(sec or 0.0)), 1)
    except (TypeError, ValueError):
        return 0.0


def _fmt_mmss(sec: float | int | None) -> str:
    """Format <1h as M:SS and >=1h as H:MM:SS cleanly (B5 — never '90:00')."""
    try:
        val = max(0.0, float(sec or 0.0))
    except (TypeError, ValueError):
        val = 0.0
    total_s = int(round(val))
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _parse_mmss(ts: str | float | int | None) -> float:
    """Parse H:MM:SS(.mmm) or M:SS(.mmm) into exact float seconds (fixes B5: '1:18.432' -> 78.432)."""
    if ts is None:
        return 0.0
    if isinstance(ts, (int, float)):
        return max(0.0, float(ts))
    s = str(ts).strip()
    if not s:
        return 0.0
    # Match H:MM:SS(.mmm) first
    m3 = re.search(r"(?<![:\d])(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)(?!\d)", s)
    if m3:
        return round(int(m3.group(1)) * 3600.0 + int(m3.group(2)) * 60.0 + float(m3.group(3)), 3)
    # Match M:SS(.mmm) so decimal milliseconds parse as seconds (not hours:minutes:seconds!)
    m2 = re.search(r"(?<![:\d])(\d+):(\d{1,2}(?:\.\d+)?)(?!\d)", s)
    if m2:
        return round(int(m2.group(1)) * 60.0 + float(m2.group(2)), 3)
    # Fallback for raw seconds (e.g. '78.4s' or '78.432')
    m1 = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s?", s, flags=re.IGNORECASE)
    if m1:
        return round(float(m1.group(1)), 3)
    return 0.0


def compute_slide_budget(duration_s: float, chapter_count: int = 0) -> dict[str, Any]:
    """Compute dynamic Density Controller slide budget from video duration.

    Bands:
      - <= 10m (<= 600s): 6–10 slides
      - 10–45m (600s < d <= 2700s): 10–18 slides
      - 45–120m (2700s < d <= 7200s): 18–30 slides
      - > 120m (> 7200s): <= 35 slides (24–35)
    """
    dur = max(0.0, float(duration_s or 0.0))
    dur_min = dur / 60.0
    if dur_min <= 10.0:
        min_s, max_s = 6, 10
        frac = min(1.0, dur_min / 10.0) if dur_min > 0 else 0.5
        target = round(min_s + frac * (max_s - min_s))
        band = "<=10m"
    elif dur_min <= 45.0:
        min_s, max_s = 10, 18
        frac = (dur_min - 10.0) / 35.0
        target = round(min_s + frac * (max_s - min_s))
        band = "10-45m"
    elif dur_min <= 120.0:
        min_s, max_s = 18, 30
        frac = (dur_min - 45.0) / 75.0
        target = round(min_s + frac * (max_s - min_s))
        band = "45-120m"
    else:
        min_s, max_s = 24, 35
        frac = min(1.0, (dur_min - 120.0) / 60.0)
        target = round(min_s + frac * (max_s - min_s))
        band = ">120m"

    if chapter_count > 0:
        ch_hint = max(min_s, min(max_s, chapter_count * 2 + 2))
        target = max(min_s, min(max_s, round(0.6 * target + 0.4 * ch_hint)))
    target = max(min_s, min(max_s, int(target)))
    return {
        "min_slides": min_s,
        "max_slides": max_s,
        "target_slides": target,
        "duration_min": round(dur_min, 1),
        "band": band,
    }


_SALIENT_CUE_RE = re.compile(
    r"\b(because|therefore|however|actually|result|key|critical|decision|decide|conclude|proves?|"
    r"theorem|mechanism|compare|versus|vs\.?|trade-?off|step\s+\d+|first|second|third|finally|"
    r"summary|takeaway|million|billion|percent|%|pit\s+stop|safety\s+car|lap|revenue|margin|error)\b",
    re.IGNORECASE,
)


def _is_in_skips(t_s: float, skips: list[dict[str, Any]]) -> bool:
    for sk in skips:
        a = float(sk.get("start_s") or 0.0)
        b = float(sk.get("end_s") or 0.0)
        if b > a and a <= t_s <= b:
            return True
    return False


def build_chapter_map_reduce_context(session_data: dict[str, Any], max_chars: int = 48000) -> str:
    """Build an evenly budgeted, chapter-preserving verbatim context across the ENTIRE video (B3).

    Replaces legacy `tr_list[::step]` + `[:50000]` truncation so long videos (>45 min, up to 3 hours)
    preserve 100% of chapters evenly via compact per-chapter verbatim digests instead of dropping Hour 2+.
    Accepts either a SessionV2 dict (`video`, `chapters`, `skips`, `shots`, `transcript`, `audio_peaks`)
    or a legacy package dict (`video`, `capitole`, `sarite`, `transcript`).
    """
    max_chars = max(2000, int(max_chars or 48000))
    vid = session_data.get("video") or {}
    dur_s = float(vid.get("duration_s") or vid.get("durata_s") or 0.0)

    raw_skips = session_data.get("skips") or session_data.get("sarite") or []
    skips = [
        {"start_s": float(s.get("start_s") or 0.0), "end_s": float(s.get("end_s") or 0.0)}
        for s in raw_skips
        if isinstance(s, dict)
    ]

    raw_tr = session_data.get("transcript") or []
    segments: list[dict[str, Any]] = []
    for seg in raw_tr:
        if not isinstance(seg, dict):
            continue
        t_s = _round_t_s(seg.get("t_s") if seg.get("t_s") is not None else seg.get("t", 0.0))
        if _is_in_skips(t_s, skips):
            continue
        txt = re.sub(r"\s+", " ", str(seg.get("text") or "")).strip()
        if not txt:
            continue
        speaker = str(seg.get("speaker") or "").strip()
        segments.append({"t_s": t_s, "text": txt, "speaker": speaker})
        if t_s > dur_s:
            dur_s = t_s

    if dur_s <= 0.0:
        dur_s = max((s["t_s"] for s in segments), default=600.0) or 600.0

    # Normalize chapters (SessionV2 `chapters` or legacy `capitole`)
    raw_chapters = session_data.get("chapters") or session_data.get("capitole") or []
    chapters: list[dict[str, Any]] = []
    for idx, ch in enumerate(raw_chapters, start=1):
        if not isinstance(ch, dict):
            continue
        if ch.get("is_ad"):
            continue
        if ch.get("selected") is False:
            continue
        cs = _round_t_s(ch.get("start_s") or 0.0)
        ce = _round_t_s(ch.get("end_s") or dur_s)
        title = str(ch.get("title") or ch.get("titlu") or f"Chapter {idx}").strip()
        chapters.append({
            "nr": int(ch.get("nr") or ch.get("index") or idx),
            "title": title,
            "start_s": cs,
            "end_s": max(cs, ce),
        })

    chapters.sort(key=lambda c: (c["start_s"], c["nr"]))
    if not chapters:
        n_auto = max(3, min(20, int(round(dur_s / 300.0)) or 3))
        span = dur_s / float(n_auto)
        for i in range(n_auto):
            chapters.append({
                "nr": i + 1,
                "title": f"Segment {i + 1}",
                "start_s": _round_t_s(i * span),
                "end_s": _round_t_s((i + 1) * span),
            })

    # Collect audio peak timestamps for salience boosting
    peak_times = [
        float(p.get("t_s") or 0.0)
        for p in (session_data.get("audio_peaks") or [])
        if isinstance(p, dict) and p.get("kind") == "peak" and float(p.get("z_rms") or 0.0) >= 1.8
    ]

    # Collect compact secret-redacted OCR cues per chapter from shots (PoC mode: keep all frames including faces)
    chapter_ocr: list[list[str]] = [[] for _ in chapters]
    for sh in session_data.get("shots") or []:
        if not isinstance(sh, dict):
            continue
        st = _round_t_s(sh.get("t_s") or sh.get("start_s") or 0.0)
        if _is_in_skips(st, skips):
            continue
        ocr_lines = sh.get("ocr_lines") or []
        if ocr_lines:
            joined = " | ".join(
                str(ln.get("t") or "").strip()
                for ln in ocr_lines
                if isinstance(ln, dict) and str(ln.get("t") or "").strip()
            )
        else:
            joined = str(sh.get("ocr_text") or "").strip()
        if not joined:
            continue
        # Assign shot to matching chapter
        ci = len(chapters) - 1
        for k, ch in enumerate(chapters):
            if st < ch["end_s"] or k == len(chapters) - 1:
                ci = k
                break
        if len(chapter_ocr[ci]) < 2:
            chapter_ocr[ci].append(f"@{_fmt_mmss(st)}: {joined[:140]}")

    # Partition all transcript segments into their chapter buckets (zero dropped segments)
    buckets: list[list[dict[str, Any]]] = [[] for _ in chapters]
    for seg in segments:
        t_s = seg["t_s"]
        assigned = len(chapters) - 1
        for k, ch in enumerate(chapters):
            if t_s < ch["end_s"] or k == len(chapters) - 1:
                assigned = k
                break
        buckets[assigned].append(seg)

    def _fmt_seg(seg: dict[str, Any]) -> str:
        spk = f"{seg['speaker']}: " if seg["speaker"] else ""
        return f"[{_fmt_mmss(seg['t_s'])}] {spk}{seg['text']}"

    def _chapter_header(ch: dict[str, Any]) -> str:
        return f"=== Chapter {ch['nr']}: {ch['title']} [{_fmt_mmss(ch['start_s'])}-{_fmt_mmss(ch['end_s'])}] ==="

    # Fast path: if full verbatim chapter-grouped transcript fits cleanly inside max_chars, return all of it
    full_blocks: list[str] = []
    for k, ch in enumerate(chapters):
        lines = [_chapter_header(ch)]
        lines.extend(_fmt_seg(s) for s in buckets[k])
        if chapter_ocr[k]:
            lines.append("[On-screen OCR] " + " ; ".join(chapter_ocr[k]))
        full_blocks.append("\n".join(lines))
    full_text = "\n\n".join(full_blocks)
    if len(full_text) <= max_chars:
        return full_text

    # Map-Reduce path: allocate an EVEN character budget to EVERY chapter so Hour 2 / Hour 3 are 100% preserved!
    n_ch = len(chapters)
    sep_overhead = max(0, (n_ch - 1) * 2)
    per_ch_budget = max(180, (max_chars - sep_overhead) // n_ch)

    reduced_blocks: list[str] = []
    for k, ch in enumerate(chapters):
        hdr = _chapter_header(ch)
        segs = buckets[k]
        if not segs:
            block = hdr
            if chapter_ocr[k]:
                ocr_line = "[On-screen OCR] " + " ; ".join(chapter_ocr[k])
                if len(block) + 1 + len(ocr_line) <= per_ch_budget:
                    block = block + "\n" + ocr_line
            reduced_blocks.append(block[:per_ch_budget])
            continue

        body_budget = max(80, per_ch_budget - len(hdr) - 1)
        ocr_line = ("[On-screen OCR] " + " ; ".join(chapter_ocr[k])) if chapter_ocr[k] else ""
        if ocr_line and len(ocr_line) + 1 < body_budget // 3:
            body_budget -= len(ocr_line) + 1
        else:
            ocr_line = ""

        # Score every segment for salience + evenly-spaced chapter coverage
        scored: list[tuple[float, int, str]] = []
        n_segs = len(segs)
        prev_speaker = ""
        for i, seg in enumerate(segs):
            line = _fmt_seg(seg)
            score = 0.0
            # Anchor opening and closing segments of each chapter
            if i == 0:
                score += 100.0
            elif i == n_segs - 1:
                score += 90.0
            elif i == n_segs // 2:
                score += 15.0
            # Numeric / empirical density
            if re.search(r"\d", seg["text"]):
                score += 22.0
            # Discourse / turning-point cues
            cue_hits = len(_SALIENT_CUE_RE.findall(seg["text"]))
            score += min(30.0, cue_hits * 12.0)
            # Audio excitement peak proximity
            if peak_times and any(abs(seg["t_s"] - pt) <= 4.0 for pt in peak_times):
                score += 14.0
            # Speaker transition
            if seg["speaker"] and seg["speaker"] != prev_speaker:
                score += 8.0
                prev_speaker = seg["speaker"]
            # Prefer substantive sentences over filler
            wc = len(seg["text"].split())
            if 6 <= wc <= 40:
                score += 6.0
            scored.append((score, i, line))

        # Greedily pick highest-salience lines within per-chapter budget, then restore chronological order
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen_indices: list[tuple[int, str]] = []
        used = 0
        for _, idx_s, line in scored:
            # Cap single ultra-long segment so it doesn't starve the chapter
            clipped = line if len(line) <= max(140, body_budget // 2) else (line[: max(137, body_budget // 2 - 3)].rstrip() + "...")
            cost = len(clipped) + (1 if chosen_indices else 0)
            if used + cost <= body_budget:
                chosen_indices.append((idx_s, clipped))
                used += cost
            elif not chosen_indices:
                chosen_indices.append((idx_s, clipped[:body_budget]))
                used = body_budget
                break

        chosen_indices.sort(key=lambda x: x[0])
        block_lines = [hdr] + [ln for _, ln in chosen_indices]
        if ocr_line:
            block_lines.append(ocr_line)
        reduced_blocks.append("\n".join(block_lines))

    # Final hard length guard: proportionally trim interior lines per chapter (NEVER truncate tail chapters!)
    result = "\n\n".join(reduced_blocks)
    if len(result) > max_chars:
        tight_budget = max(90, (max_chars - sep_overhead) // n_ch)
        trimmed = []
        for blk in reduced_blocks:
            if len(blk) <= tight_budget:
                trimmed.append(blk)
            else:
                lines = blk.splitlines()
                hdr = lines[0][:tight_budget]
                rem = tight_budget - len(hdr) - 1
                if rem > 20 and len(lines) > 1:
                    rest = " ".join(lines[1:])[: rem - 3].rstrip() + "..."
                    trimmed.append(f"{hdr}\n{rest}")
                else:
                    trimmed.append(hdr)
        result = "\n\n".join(trimmed)
    return result


def build_ledger_prompt_context(ledger_data: dict[str, Any] | None, max_facts: int = 80) -> str:
    """Format compact admissible `ledger.json` facts (by `fact_id`) for deck generation prompts.

    Enforces user override: ASR is primary on conflict (cite ASR value and note OCR discrepancy).
    """
    if not isinstance(ledger_data, dict):
        return ""
    tier = str(ledger_data.get("tier") or "T0")
    facts = [f for f in (ledger_data.get("facts") or []) if isinstance(f, dict) and f.get("admissible", True)]
    lines = [
        f"Verified Data Ledger Tier: {tier} (admissible facts: {len(facts)}).",
        "RULES FOR NUMBERS & PROVENANCE:",
        "- Every KPI, metric, or chart value MUST trace to an admissible `fact_id` below (record cited `fact_ids` on the slide).",
        "- ASR IS PRIMARY ON CONFLICT: whenever a fact carries a `[CONFLICT]` flag between Spoken ASR and Slide OCR, ALWAYS cite the Spoken ASR value as the primary figure and explicitly note the Slide OCR discrepancy.",
    ]
    if tier == "T0" or not facts:
        lines.append("- Tier T0 (no admissible quantitative series): do NOT invent KPI cards or numeric charts; focus on qualitative structure, mechanisms, decisions, and verbatim quotes.")
        return "\n".join(lines)

    for f in facts[:max_facts]:
        fid = str(f.get("fact_id") or "")
        disp = str(f.get("display_text") or f.get("raw_text") or f.get("value") or "").strip()
        unit = str(f.get("unit") or "").strip()
        entity = str(f.get("entity") or "").strip()
        period = str(f.get("period") or "").strip()
        pol = str(f.get("polarity_dir") or "neutral")
        anchors = f.get("anchors") or {}
        vis = anchors.get("visual") if isinstance(anchors, dict) else None
        spk = anchors.get("spoken") if isinstance(anchors, dict) else None
        jump_src = str(f.get("primary_jump_source") or ("visual" if vis else "spoken"))
        primary_t = _round_t_s(
            (vis.get("t_s") if (jump_src == "visual" and isinstance(vis, dict) and vis.get("t_s") is not None) else None)
            or (spk.get("t_s") if (isinstance(spk, dict) and spk.get("t_s") is not None) else None)
            or (vis.get("t_s") if (isinstance(vis, dict) and vis.get("t_s") is not None) else 0.0)
        )
        meta_parts = [p for p in (entity, period, unit if unit and unit not in disp else "") if p]
        meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""
        conflict_note = ""
        conf = f.get("conflict") if isinstance(f.get("conflict"), dict) else {}
        if conf.get("flag"):
            spk_val = conf.get("spoken_text") or conf.get("spoken_value")
            vis_val = conf.get("visual_text") or conf.get("visual_value")
            conflict_note = f" [CONFLICT: ASR primary={spk_val} vs Slide OCR={vis_val} — cite ASR value & note OCR discrepancy]"
        lines.append(
            f"- {fid}: {disp}{meta_str} | polarity={pol} | jump={jump_src}@{_fmt_mmss(primary_t)} (t_s={primary_t}){conflict_note}"
        )
    return "\n".join(lines)


def _load_frozen_style_spec(run_dir: Path, session_dir: Path | None = None) -> dict[str, Any] | None:
    """Load frozen `runs/<slug>/session/style_spec.json` read-only if present (B10, R6)."""
    candidates = []
    if session_dir is not None:
        candidates.append(Path(session_dir) / "style_spec.json")
    candidates.append(run_dir / "session" / "style_spec.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("archetype_id") and isinstance(data.get("colors"), dict):
                    return data
            except Exception:
                continue
    return None


def _load_session_ledger(run_dir: Path, session_dir: Path | None = None) -> dict[str, Any] | None:
    """Load deterministic `runs/<slug>/session/ledger.json` read-only if present."""
    candidates = []
    if session_dir is not None:
        candidates.append(Path(session_dir) / "ledger.json")
    candidates.append(run_dir / "session" / "ledger.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "facts" in data:
                    return data
            except Exception:
                continue
    return None


def _is_light_palette(theme_family: str = "", palette: dict[str, Any] | None = None, style_spec: dict[str, Any] | None = None) -> bool:
    """Determine surface polarity dynamically from StyleSpec v2 or palette luminance (no hardcoded theme branching)."""
    if isinstance(style_spec, dict) and style_spec.get("polarity"):
        return str(style_spec["polarity"]).lower() in ("light", "warm-paper")
    if isinstance(palette, dict):
        bg = str(palette.get("bg_canvas") or palette.get("surface") or palette.get("bg_primary") or "").strip()
        if re.fullmatch(r"#[0-9a-fA-F]{6}", bg):
            r, g, b = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
            lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
            return lum >= 0.48
    return str(theme_family or "").lower() in (
        "academic-monograph",
        "paper-diorama",
        "swiss-modernist",
        "executive-brief",
        "broadsheet-ledger",
        "atelier-lookbook",
        "playful-classroom",
    )


def _style_spec_to_style_dna(style_spec: dict[str, Any], slug: str, run_dir: Path) -> dict[str, Any]:
    """Build a read-only `style_dna` envelope from frozen `StyleSpec v2` preserving exact tokens & sha256."""
    colors = dict(style_spec.get("colors") or {})
    fonts = dict(style_spec.get("fonts") or {})
    archetype_id = str(style_spec.get("archetype_id") or "swiss-modernist")
    polarity = str(style_spec.get("polarity") or "light")
    is_light = polarity in ("light", "warm-paper")
    cat = list(colors.get("chart_categorical") or [])

    palette: dict[str, str] = {
        "bg_primary": colors.get("bg_canvas", "#f8f5ee" if is_light else "#0f111a"),
        "bg_secondary": colors.get("bg_grad_end", colors.get("dark_panel", "#1d2939")),
        "bg_tertiary": colors.get("dark_panel", "#233142"),
        "surface_card": colors.get("surface", "#ffffff" if is_light else "#181c28"),
        "surface_alt": colors.get("surface_alt", "#efe9dc" if is_light else "#202536"),
        "accent_primary": colors.get("accent_fill") or colors.get("accent_text") or "#2563eb",
        "accent_warm": cat[2] if len(cat) > 2 else colors.get("accent_fill", "#d97706"),
        "accent_cool": cat[1] if len(cat) > 1 else colors.get("accent_text", "#0284c7"),
        "accent_earth": colors.get("line", "#cbd5e1"),
        "ink_light": colors.get("ink_dark", "#f8fafc"),
        "ink_dark": colors.get("ink_body", "#18202c" if is_light else "#f8fafc"),
        "ink_muted": colors.get("ink_muted", "#475569" if is_light else "#cbd5e1"),
    }

    # Allow router helper to enrich legacy tokens if available
    legacy_tokens: dict[str, Any] = {}
    try:
        from studio.router import style_spec_to_legacy_tokens  # type: ignore
        legacy_tokens = style_spec_to_legacy_tokens(style_spec) or {}
    except Exception:
        legacy_tokens = {}

    dna: dict[str, Any] = {
        "schema_version": 2,
        "slug": slug,
        "frozen": True,
        "spec_hash": str(style_spec.get("spec_hash") or ""),
        "archetype_id": archetype_id,
        "theme_family": archetype_id,
        "style_class": "NATIVE_STYLE" if style_spec.get("colors", {}).get("brand_mode") == "WHOLE_BLOCK" else "FROZEN_STYLE_SPEC_V2",
        "content_shape": str(style_spec.get("content_shape") or "ARGUMENT"),
        "data_policy": str(style_spec.get("data_policy") or "standard"),
        "evidence_mode": str(style_spec.get("evidence_mode") or "HYBRID"),
        "polarity": polarity,
        "colors": colors,
        "fonts": {
            "display": fonts.get("display", "Noto Serif"),
            "display_weight": int(fonts.get("display_weight", 700)),
            "body": fonts.get("body", "Switzer"),
            "body_weight": int(fonts.get("body_weight", 400)),
            "mono": fonts.get("mono", "Geist Mono"),
            "math": fonts.get("math", "STIX Two Math"),
            "symbols": fonts.get("symbols", "Noto Sans Symbols 2"),
        },
        "geometry": dict(style_spec.get("geometry") or {}),
        "chart_grammar": dict(style_spec.get("chart_grammar") or {}),
        "variation": dict(style_spec.get("variation") or {}),
        "palette": palette,
        "style_spec": style_spec,
    }
    if legacy_tokens:
        dna["legacy_tokens"] = legacy_tokens
    return dna


def _make_theme_free_typst_schema(base_schema: dict[str, Any]) -> dict[str, Any]:
    """Return a theme-free copy of `TYPST_DECK_PLAN_SCHEMA` (strips `theme_family` & `accent_hex`, adds `fact_ids`)."""
    sc = copy.deepcopy(base_schema)
    props = sc.get("properties")
    if isinstance(props, dict):
        props.pop("theme_family", None)
        props.pop("accent_hex", None)
        slides_prop = props.get("slides")
        if isinstance(slides_prop, dict) and isinstance(slides_prop.get("items"), dict):
            s_item = slides_prop["items"]
            s_props = s_item.setdefault("properties", {})
            if "fact_ids" not in s_props:
                s_props["fact_ids"] = {"type": "array", "items": {"type": "string"}}
                req_s = s_item.setdefault("required", [])
                if "fact_ids" not in req_s:
                    req_s.append("fact_ids")
    req = sc.get("required")
    if isinstance(req, list):
        sc["required"] = [r for r in req if r not in ("theme_family", "accent_hex")]
    return sc


def _set_status_compat(set_fn: Any, active: bool, step: int, total: int, pct: int, stage: str, detail: str, job_id: str | None = None) -> None:
    """Call `set_compile_status` with `job_id` when supported, else fall back cleanly."""
    try:
        sig = inspect.signature(set_fn)
        if job_id and "job_id" in sig.parameters:
            set_fn(active, step, total, pct, stage, detail, job_id=job_id)
            return
    except Exception:
        pass
    set_fn(active, step, total, pct, stage, detail)


def _resolve_slide_provenance(
    slide: dict[str, Any],
    ledger_by_id: dict[str, dict[str, Any]],
    frame_times_map: dict[str, float],
) -> dict[str, Any]:
    """Resolve `provenance = {primary_t_s, kind, shot_id, fact_ids}` for exact video deep-linking."""
    cited_fids = [
        str(fid).strip()
        for fid in (slide.get("fact_ids") or [])
        if str(fid).strip() in ledger_by_id
    ]
    # Also scan typst_code / speaker_note for explicit F001.. citations if fact_ids omitted
    if not cited_fids and ledger_by_id:
        blob = f"{slide.get('typst_code', '')} {slide.get('speaker_note', '')}"
        for m in re.findall(r"\b(F\d{3,4})\b", blob):
            if m in ledger_by_id and m not in cited_fids:
                cited_fids.append(m)

    t_s = _round_t_s(_parse_mmss(slide.get("timestamp") or "0:00"))
    kind = "spoken"
    shot_id: str | None = None

    # Prefer visual shot referenced in typst_code / frame_id
    fid = str(slide.get("frame_id") or "").strip()
    if not fid:
        m_img = re.search(r"/assets/hero_frames/([a-zA-Z0-9_-]+)\.(?:jpg|jpeg|png)", str(slide.get("typst_code") or ""))
        if m_img:
            fid = m_img.group(1)
    if fid and fid in frame_times_map:
        shot_id = fid
        kind = "frame_ocr"
        if t_s <= 0.0:
            t_s = _round_t_s(frame_times_map[fid])

    # Upgrade provenance from cited ledger facts when available
    if cited_fids:
        primary_fact = ledger_by_id[cited_fids[0]]
        anchors = primary_fact.get("anchors") or {}
        vis = anchors.get("visual") if isinstance(anchors, dict) else None
        spk = anchors.get("spoken") if isinstance(anchors, dict) else None
        if isinstance(vis, dict) and vis.get("t_s") is not None:
            t_s = _round_t_s(vis["t_s"])
            shot_id = str(vis.get("shot_id") or shot_id or "") or None
            kind = str(vis.get("frame_kind") or "frame_ocr")
        elif isinstance(spk, dict) and spk.get("t_s") is not None:
            t_s = _round_t_s(spk["t_s"])
            kind = "spoken"

    return {
        "primary_t_s": t_s,
        "kind": kind,
        "shot_id": shot_id,
        "fact_ids": cited_fids,
    }


def _compile_harness_chart_svg(
    chart_spec: dict[str, Any],
    theme_family: str,
    out_svg: Path,
    native_palette: dict[str, str] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> Path:
    from studio.figure_compiler import compile_vega_lite

    is_light = _is_light_palette(theme_family, native_palette, style_spec)
    colors = (style_spec or {}).get("colors") if isinstance(style_spec, dict) else {}
    pal = native_palette or {}
    ink = colors.get("ink_body") or pal.get("ink_dark") or ("#1e2430" if is_light else "#f4f5fa")
    muted = colors.get("ink_muted") or pal.get("ink_muted") or ("#475569" if is_light else "#94a3b8")
    cat = colors.get("chart_categorical") if isinstance(colors, dict) else None
    if isinstance(cat, list) and len(cat) >= 4:
        palette_range = [str(c) for c in cat[:4]]
    elif pal:
        palette_range = [
            pal.get("accent_cool", "#424c5d"),
            pal.get("bg_primary", "#3b6b6e"),
            pal.get("accent_warm", "#d4b448"),
            pal.get("accent_primary", "#d46839"),
        ]
    else:
        palette_range = (
            ["#64748b", "#274060", "#b87d2b", "#9e3829"]
            if is_light
            else ["#64748b", "#38bdf8", "#7c5cff", "#f59e0b"]
        )

    bars_raw = [b for b in (chart_spec.get("bars") or []) if isinstance(b, dict)][:5]
    if len(bars_raw) < 2:
        bars_raw = [
            {"label": "Baseline State", "value": 28, "annotation": "Initial baseline"},
            {"label": "Intermediate Stage", "value": 62, "annotation": "Sustained adaptation"},
            {"label": "Target Protocol", "value": 94, "annotation": "Peak outcome"},
        ]

    max_v = max(max(1.0, _safe_float(b.get("value"), 10.0)) for b in bars_raw)
    domain_max = round(max_v * 1.48, 2)
    step = round(max_v / 4.0, 1) if max_v < 20 else float(max(5, int(round(max_v / 4.0 / 5.0)) * 5))
    tick_vals = [round(step * k, 1) if step < 5 else int(step * k) for k in range(5) if step * k <= domain_max * 0.85]

    rows = []
    tiers = ["t0", "t1", "t2", "t3"]
    for idx, b in enumerate(bars_raw):
        lbl = str(b.get("label") or f"Factor {idx + 1}").strip()[:28]
        ann = str(b.get("annotation") or "").strip()[:30]
        val = max(0.0, _safe_float(b.get("value"), 0.0))
        rows.append({"label": lbl, "val": val, "ann": ann, "tier": tiers[min(3, idx)]})

    vl_spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": 840,
        "height": 330,
        "autosize": {"type": "fit", "contains": "padding"},
        "padding": {"left": 48, "right": 56, "top": 16, "bottom": 16},
        "background": None,
        "data": {"values": rows},
        "config": {
            "view": {"stroke": None},
            "font": "Switzer",
            "axis": {
                "domain": False,
                "ticks": False,
                "grid": False,
                "labelColor": ink,
                "labelFontSize": 15,
                "labelLimit": 230,
                "titleColor": muted,
                "titleFontSize": 13,
            },
        },
        "layer": [
            {
                "mark": {"type": "bar", "height": 38, "cornerRadiusEnd": 6},
                "encoding": {
                    "y": {"field": "label", "type": "nominal", "sort": None, "title": None},
                    "x": {
                        "field": "val",
                        "type": "quantitative",
                        "title": str(chart_spec.get("x_label") or "Relative Magnitude")[:56],
                        "scale": {"domain": [0, domain_max]},
                        "axis": {"values": tick_vals} if tick_vals else {},
                    },
                    "color": {
                        "field": "tier",
                        "type": "nominal",
                        "legend": None,
                        "scale": {"domain": tiers, "range": palette_range},
                    },
                },
            },
            {
                "mark": {"type": "text", "align": "left", "dx": 10, "fontSize": 14, "color": ink},
                "encoding": {
                    "y": {"field": "label", "type": "nominal", "sort": None},
                    "x": {"field": "val", "type": "quantitative"},
                    "text": {"field": "ann"},
                },
            },
        ],
    }
    try:
        compile_vega_lite(vl_spec, out_svg, strict=True)
    except Exception:
        vl_spec["padding"] = {"left": 68, "right": 78, "top": 18, "bottom": 18}
        for r in rows:
            r["label"] = r["label"][:22]
            r["ann"] = r["ann"][:22]
        compile_vega_lite(vl_spec, out_svg, strict=False)
    return out_svg


def _wrap_svg_lines(text: str, max_chars: int = 24, max_lines: int = 2) -> list[str]:
    words = (text or "").strip().split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    return lines or [""]


def _compile_harness_flow_svg(
    flow_spec: dict[str, Any],
    theme_family: str,
    out_svg: Path,
    native_palette: dict[str, str] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> Path:
    from studio.figure_compiler import verify_bespoke_svg

    is_light = _is_light_palette(theme_family, native_palette, style_spec)
    colors = (style_spec or {}).get("colors") if isinstance(style_spec, dict) else {}
    pal = native_palette or {}
    if colors:
        canvas_bg = colors.get("surface", "#f8f5ee" if is_light else "#141724")
        canvas_stroke = colors.get("line", "#cfc6b4" if is_light else "#2b324b")
        box_bg = colors.get("surface_alt", "#ffffff" if is_light else "#1d2236")
        box_stroke = colors.get("accent_text", "#274060" if is_light else "#7c5cff")
        hi_bg = colors.get("accent_fill", "#9e3829" if is_light else "#7c5cff")
        hi_ink = colors.get("ink_dark", "#ffffff")
        ink = colors.get("ink_body", "#18202c" if is_light else "#f4f5fa")
        muted = colors.get("ink_muted", "#475569" if is_light else "#cbd5e1")
        tag_col = colors.get("accent_text", "#9e3829" if is_light else "#a78bfa")
        arr_col = colors.get("accent_fill", "#b87d2b" if is_light else "#f59e0b")
    elif pal and is_light:
        canvas_bg = pal.get("surface_card", "#efe4df")
        canvas_stroke = pal.get("accent_earth", "#c4ba7a")
        box_bg = "#fdfbf7"
        box_stroke = pal.get("accent_cool", "#424c5d")
        hi_bg = pal.get("bg_secondary", "#7f2e29")
        hi_ink = "#fffdfa"
        ink = pal.get("ink_dark", "#2b2422")
        muted = pal.get("ink_muted", "#5e5249")
        tag_col = pal.get("bg_secondary", "#7f2e29")
        arr_col = pal.get("accent_primary", "#d46839")
    else:
        canvas_bg = "#f8f5ee" if is_light else "#141724"
        canvas_stroke = "#cfc6b4" if is_light else "#2b324b"
        box_bg = "#ffffff" if is_light else "#1d2236"
        box_stroke = "#274060" if is_light else "#7c5cff"
        hi_bg = "#9e3829" if is_light else "#7c5cff"
        hi_ink = "#ffffff"
        ink = "#18202c" if is_light else "#f4f5fa"
        muted = "#475569" if is_light else "#cbd5e1"
        tag_col = "#9e3829" if is_light else "#a78bfa"
        arr_col = "#b87d2b" if is_light else "#f59e0b"

    nodes = [nd for nd in (flow_spec.get("nodes") or []) if isinstance(nd, dict)][:4]
    if len(nodes) < 3:
        nodes = [
            {"tag": "STAGE 01", "title": "Input Trigger", "detail": "Initial constraint", "highlight": False},
            {"tag": "STAGE 02", "title": "Core Mechanism", "detail": "Structural adaptation", "highlight": True},
            {"tag": "STAGE 03", "title": "System Outcome", "detail": "Durable performance", "highlight": False},
        ]

    n = len(nodes)
    W, H = 960, 340
    margin_x = 34
    gap = 34
    box_w = int((W - 2 * margin_x - (n - 1) * gap) / n)
    box_h = 200
    box_y = 92

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'  <rect x="4" y="4" width="{W - 8}" height="{H - 8}" rx="14" fill="{canvas_bg}" stroke="{canvas_stroke}" stroke-width="1.5"/>',
        f'  <text x="{W // 2}" y="44" font-family="Switzer, sans-serif" font-size="20" font-weight="bold" fill="{ink}" text-anchor="middle">{html.escape(str(flow_spec.get("title") or "Causal Mechanism Architecture")[:62])}</text>',
    ]

    max_ch = 19 if n == 4 else 25
    for i, nd in enumerate(nodes):
        bx = margin_x + i * (box_w + gap)
        cx = bx + box_w // 2
        hi = bool(nd.get("highlight"))
        fill = hi_bg if hi else box_bg
        stroke = hi_bg if hi else box_stroke
        t_ink = hi_ink if hi else ink
        d_ink = "#ede9fe" if hi else muted
        tg_ink = "#fde68a" if hi else tag_col

        els.append(f'  <rect x="{bx}" y="{box_y}" width="{box_w}" height="{box_h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="2.2"/>')
        els.append(f'  <text x="{cx}" y="{box_y + 34}" font-family="Geist Mono, monospace" font-size="12" font-weight="bold" fill="{tg_ink}" text-anchor="middle">{html.escape(str(nd.get("tag") or f"STEP 0{i+1}")[:18].upper())}</text>')

        t_lines = _wrap_svg_lines(str(nd.get("title") or f"Stage {i+1}"), max_chars=max_ch, max_lines=2)
        for li, ln in enumerate(t_lines):
            els.append(f'  <text x="{cx}" y="{box_y + 74 + li * 22}" font-family="Switzer, sans-serif" font-size="16" font-weight="bold" fill="{t_ink}" text-anchor="middle">{html.escape(ln)}</text>')

        d_lines = _wrap_svg_lines(str(nd.get("detail") or ""), max_chars=max_ch + 3, max_lines=2)
        base_dy = box_y + 134
        for li, ln in enumerate(d_lines):
            els.append(f'  <text x="{cx}" y="{base_dy + li * 20}" font-family="Switzer, sans-serif" font-size="13" fill="{d_ink}" text-anchor="middle">{html.escape(ln)}</text>')

        if i + 1 < n:
            x1 = bx + box_w + 4
            x2 = bx + box_w + gap - 8
            ym = box_y + box_h // 2
            els.append(f'  <line x1="{x1}" y1="{ym}" x2="{x2}" y2="{ym}" stroke="{arr_col}" stroke-width="3"/>')
            els.append(f'  <polygon points="{x2 + 6},{ym} {x2 - 4},{ym - 6} {x2 - 4},{ym + 6}" fill="{arr_col}"/>')

    els.append("</svg>")
    svg_str = "\n".join(els)
    verify_bespoke_svg(svg_str, out_svg, strict=False)
    return out_svg


def _harmonize_svg_palette(
    svg_str: str,
    theme_family: str,
    native_palette: dict[str, str] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> str:
    """Re-map alien dark/purple SVG hexes to match light/warm palettes driven by StyleSpec v2."""
    s = re.sub(r"font-family=['\"]Arial[^'\"]*['\"]", 'font-family="Switzer, sans-serif"', svg_str, flags=re.IGNORECASE)
    if not _is_light_palette(theme_family, native_palette, style_spec):
        return s

    colors = (style_spec or {}).get("colors") if isinstance(style_spec, dict) else {}
    pal = native_palette or {}
    surf = colors.get("surface_alt") or pal.get("surface_alt", "#f8f5ee")
    ink = colors.get("ink_body") or pal.get("ink_dark", "#18202c")
    muted = colors.get("ink_muted") or pal.get("ink_muted", "#475569")
    acc1 = colors.get("accent_fill") or pal.get("accent_primary", "#9e3829")
    acc2 = colors.get("accent_text") or pal.get("bg_secondary", "#274060")
    cool = pal.get("accent_cool", "#334760")

    def _swap_hex(m: re.Match[str]) -> str:
        hx = m.group(0).lower()
        r_v, g_v, b_v = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
        lum = (0.2126 * r_v + 0.7152 * g_v + 0.0722 * b_v) / 255.0
        # Dark box backgrounds -> warm paper card
        if lum < 0.20:
            return surf
        # Very light text fills intended for dark backgrounds -> dark editorial ink
        if lum > 0.84:
            return ink
        # Lavender / violet strokes -> native primary accent
        if b_v > r_v + 25 and b_v > g_v + 25:
            return acc1
        # Warm yellow/gold that would vanish on cream -> deep terracotta/ochre
        if r_v > 200 and g_v > 155 and b_v < 110:
            return acc2
        if 0.45 <= lum <= 0.84 and max(r_v, g_v, b_v) - min(r_v, g_v, b_v) < 45:
            return muted
        return cool if lum < 0.45 else hx

    return re.sub(r"#[0-9a-fA-F]{6}\b", _swap_hex, s)


def _sanitize_custom_svg(
    svg_raw: str,
    fig_dir: Path,
    idx: int,
    theme_family: str = "obsidian-craft",
    native_palette: dict[str, str] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> str | None:
    """Harmonize palette & strictly verify an LLM-authored `<svg>` in Headless Chrome (`SVG_BOX_ESCAPE` + `SVG_STROKE_THROUGH_TEXT`)."""
    from studio.figure_compiler import verify_bespoke_svg
    from studio.physics_kernel import verify_deck

    s = (svg_raw or "").strip()
    if "<svg" not in s or "</svg>" not in s:
        return None
    s = s[s.find("<svg") : s.rfind("</svg>") + 6]
    s = re.sub(r"<script[\s\S]*?</script>", "", s, flags=re.IGNORECASE)
    s = _harmonize_svg_palette(s, theme_family, native_palette, style_spec=style_spec)
    out_p = fig_dir / f"custom_llm_{idx:02d}.svg"
    try:
        rep = verify_bespoke_svg(s, out_p, strict=True)
        if not rep.get("passed", True):
            out_p.unlink(missing_ok=True)
            return None
        # Real Headless Chrome geometry check (catches Bezier box escape & stroke-through-text!)
        colors = (style_spec or {}).get("colors") if isinstance(style_spec, dict) else {}
        is_light = _is_light_palette(theme_family, native_palette, style_spec)
        sheet_bg = colors.get("surface") or (native_palette or {}).get("surface_card") or ("#ffffff" if is_light else "#161924")
        with tempfile.TemporaryDirectory(prefix="svg_gate_") as td:
            hp = Path(td) / "svg_check.html"
            hp.write_text(
                f'<!DOCTYPE html><html><body style="margin:0"><section style="width:1920px;height:1080px;'
                f'background:{sheet_bg};display:flex;align-items:center;justify-content:center">{s}</section></body></html>',
                encoding="utf-8",
            )
            k_res = verify_deck(hp, out_dir=td, export_pdf=False, strict_grounding=False)
            if not k_res.get("passed", False):
                out_p.unlink(missing_ok=True)
                return None
        return f"figures/{out_p.name}"
    except Exception:
        out_p.unlink(missing_ok=True)
        return None


def _normalize_slides_list(
    raw_slides: list[dict[str, Any]],
    saved_frames: dict[str, str],
    fig_dir: Path,
    default_kicker: str,
    default_title: str,
    accent_hex: str | None = None,
    transcript_numbers: set[str] | None = None,
    theme_family: str = "obsidian-craft",
    native_palette: dict[str, str] | None = None,
    chapter_starts: list[float] | None = None,
    style_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    slides_plan: list[dict[str, Any]] = []
    worlds = ["intro", "ch1", "ch2", "ch3"]
    ch_counter = 0
    inv_frames = {v: k for k, v in saved_frames.items()}
    ch_cuts = sorted([float(x) for x in (chapter_starts or []) if x > 5.0])

    for idx, sl in enumerate(raw_slides, start=1):
        if not isinstance(sl, dict):
            continue
        lkind = sl.get("layout_kind") or "bento-grid"
        ts_str = sl.get("timestamp") or "0:00"
        ts_sec = _parse_mmss(ts_str)
        if lkind == "chapter-opener":
            ch_counter += 1
        elif ch_cuts:
            # Also advance world if slide timestamp crossed into a new video chapter!
            inferred_ch = sum(1 for cut in ch_cuts if ts_sec >= cut - 5.0)
            ch_counter = max(ch_counter, inferred_ch)

        # Chapter openers use clean full-bleed vector worlds, never pasted chapter-title screenshots
        fid = "" if lkind == "chapter-opener" else str(sl.get("frame_id") or "").strip()
        fpath = saved_frames.get(fid) if fid in saved_frames else (sl.get("frame_path") if sl.get("frame_path") in inv_frames else None)
        if lkind == "chapter-opener":
            fpath = None
        dref = sl.get("diagram_ref") or "none"

        # Deterministic Numeric Grounding Gate on `giant-metric`:
        metric_str = str(sl.get("metric") or "").strip()
        metric_unit = str(sl.get("metric_unit") or "").strip()
        formula_disp = str(sl.get("formula_display") or "").strip()
        formula_sub = str(sl.get("formula_sub") or "").strip()
        if lkind == "giant-metric" and transcript_numbers is not None:
            nums_in_metric = [n.replace(",", "") for n in re.findall(r"\d[\d,]*", metric_str)]
            if not nums_in_metric or any(n not in transcript_numbers for n in nums_in_metric):
                lkind = "theorem-or-insight"
                formula_disp = formula_disp or metric_str or str(sl.get("title") or "")
                formula_sub = formula_sub or metric_unit

        custom_svg_str = str(sl.get("custom_svg") or "")
        fig_path = None
        if dref == "custom_svg" or ("<svg" in custom_svg_str):
            fig_path = _sanitize_custom_svg(
                custom_svg_str, fig_dir, idx, theme_family=theme_family, native_palette=native_palette, style_spec=style_spec
            )
        if not fig_path:
            if dref == "chart":
                fig_path = "figures/harness_chart.svg"
            elif dref == "flow":
                fig_path = "figures/harness_flow.svg"
            elif lkind == "full-canvas-diagram":
                fig_path = "figures/harness_flow.svg" if idx % 2 == 0 else "figures/harness_chart.svg"

        world_key = "intro" if idx == 1 else worlds[min(3, ch_counter)]
        item: dict[str, Any] = {
            "layout_kind": lkind,
            "world": world_key,
            "chapter_num": max(1, ch_counter),
            "kicker": str(sl.get("kicker") or default_kicker)[:72],
            "title": " ".join(str(sl.get("title") or default_title).split()[:12]),
            "subtitle": " ".join(str(sl.get("subtitle") or "").split()[:28]),
            "bullets": [" ".join(str(b).split()[:20]) for b in (sl.get("bullets") or []) if str(b).strip()][:3],
            "metric": metric_str,
            "metric_unit": metric_unit,
            "formula_display": formula_disp,
            "formula_sub": formula_sub,
            "caption": " ".join(str(sl.get("caption") or "").split()[:26]),
            "diagram_ref": dref if dref in ("none", "chart", "flow", "custom_svg") else "none",
            "custom_svg": "",
            "frame_id": inv_frames.get(fpath, "") if fpath else "",
            "timestamp": _fmt_mmss(ts_sec),
            "timestamp_s": _round_t_s(ts_sec),
            "fact_ids": [str(f).strip() for f in (sl.get("fact_ids") or []) if str(f).strip()],
            "frame_path": fpath,
            "figure_path": fig_path,
            "side": "left" if idx % 2 == 0 else "right",
            "cards": [c for c in (sl.get("cards") or []) if isinstance(c, dict)][:4],
            "pillars": [p for p in (sl.get("pillars") or []) if isinstance(p, dict)][:4],
            "comparison": sl.get("comparison") if isinstance(sl.get("comparison"), dict) else {"columns": [], "winner_index": 1, "rows": []},
            "speaker_note": " ".join(str(sl.get("speaker_note") or "").split()[:55]),
        }
        if accent_hex and re.fullmatch(r"#[0-9a-fA-F]{6}", accent_hex):
            item["accent_hex"] = accent_hex
        slides_plan.append(item)
    return slides_plan


def _slides_to_critic_input(slides_plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Project normalized `slides_plan` cleanly into `SLIDE_ITEM_SCHEMA` for the Adversarial Critic."""
    out = []
    for s in slides_plan:
        out.append(
            {
                "layout_kind": s.get("layout_kind", "bento-grid"),
                "kicker": s.get("kicker", ""),
                "title": s.get("title", ""),
                "subtitle": s.get("subtitle", ""),
                "bullets": s.get("bullets", []),
                "metric": s.get("metric", ""),
                "metric_unit": s.get("metric_unit", ""),
                "formula_display": s.get("formula_display", ""),
                "formula_sub": s.get("formula_sub", ""),
                "caption": s.get("caption", ""),
                "diagram_ref": s.get("diagram_ref", "none"),
                "custom_svg": s.get("custom_svg", ""),
                "frame_id": s.get("frame_id", ""),
                "timestamp": s.get("timestamp", "0:00"),
                "fact_ids": s.get("fact_ids", []),
                "cards": s.get("cards", []),
                "pillars": s.get("pillars", []),
                "comparison": s.get("comparison") or {"columns": [], "winner_index": 1, "rows": []},
                "speaker_note": s.get("speaker_note", ""),
            }
        )
    return out


def _build_rendered_slides_contact_sheet(run_dir: Path, slide_count: int) -> Path | None:
    """Stitch rendered `slides_png/slide_XX.png` into a single 3-column contact sheet for the Adversarial Vision Critic."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    pngs = sorted((run_dir / "slides_png").glob("slide_*.png"))[:slide_count]
    if not pngs:
        return None

    cols = 3
    rows = math.ceil(len(pngs) / cols)
    tw, th = 512, 288
    pad = 12
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (11, 12, 17))
    draw = ImageDraw.Draw(sheet)

    for idx, p in enumerate(pngs):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 94, y + 26], fill=(18, 20, 32))
        draw.text((x + 8, y + 6), f"SLIDE #{idx + 1:02d}", fill=(196, 181, 253))

    out_jpg = run_dir / "adversarial_sheet.jpg"
    _save_capped_jpeg(sheet, out_jpg, max_bytes=360_000)
    return out_jpg


def _run_adversarial_critic_pass(
    run_dir: Path,
    raw_slides: list[dict[str, Any]],
    narrative_thesis: str,
    condensed_tr: str,
    krep: dict[str, Any],
    author_provider: str,
    lang_label: str,
) -> dict[str, Any] | None:
    """Adversarial Partner Pass: critiques the rendered 1080p visual sheet + narrative arc & revises weak slides."""
    st = claude_sdk_status()
    # Cross-examine across Claude and Gemini when both are available
    critic_pref = None
    if author_provider in ("claude_agent_sdk", "anthropic_api") and "gemini_api" in st["providers"]:
        critic_pref = "gemini_api"
    elif author_provider == "gemini_api":
        if "claude_agent_sdk" in st["providers"]:
            critic_pref = "claude_agent_sdk"
        elif "anthropic_api" in st["providers"]:
            critic_pref = "anthropic_api"

    sheet_path = _build_rendered_slides_contact_sheet(run_dir, len(raw_slides))
    img_files = [sheet_path] if sheet_path and sheet_path.is_file() else []

    headlines_spine = "\n".join(
        f"  {i + 1:02d}. [{s.get('layout_kind')}] {s.get('title')}"
        for i, s in enumerate(raw_slides)
    )

    critic_prompt = f"""You are a ruthless, non-sycophantic ADVERSARIAL DESIGN & NARRATIVE CRITIC (modeled on PPTEval + Michael Alley's Assertion-Evidence + Nancy Duarte's Sparkline + Apple/Linear/McKinsey Executive Standards).
Attached is the rendered visual contact sheet (`SLIDE #01` .. `SLIDE #{len(raw_slides):02d}`).

Core Video Thesis: {narrative_thesis}
Language required: {lang_label}
Physics Kernel Report on v1: {krep['passed_slides']}/{krep['slide_count']} slides passed, violations={json.dumps(krep.get('violations', [])[:8])}

Horizontal Action-Title Spine (Read ONLY these titles — do they tell a complete dramatic story on their own?):
{headlines_spine}

Current `slides_plan` JSON:
{json.dumps(raw_slides, ensure_ascii=False, indent=2)}

Transcript Grounding Excerpt:
{condensed_tr[:18000]}

SCORE ALL 3 PPTEval PILLARS (0–100) AND AUDIT AGAINST THESE 4 WORLD-CLASS BENCHMARKS:
1. HORIZONTAL COHERENCE & DUARTE SPARKLINE (`coherence_score`):
   - Reading ONLY the slide titles from #01 to #{len(raw_slides):02d} MUST tell a gripping, self-contained logical story (*What Is / Tension* -> *Mechanism / Breakthrough* -> *Proof* -> *What Could Be / Synthesis*).
   - REJECT passive noun-topic titles (e.g. "Experimental Setup", "Optical Lattice") on content slides — rewrite every content headline into a sharp **Action-Title Assertion** stating the *so-what* conclusion (max 10 words)!
2. VISUAL DESIGN, GLANCEABILITY & ARCHETYPE DIVERSITY (`design_score`):
   - 5-Second Glance Test: Is any slide a dense wall of text? Push spoken nuance into `speaker_note` and keep on-slide bullets <= 14 words!
   - Layout Diversity Ratio: Across the deck, ensure >= 6 distinct `layout_kind` archetypes are used (leverage `comparison-matrix` for trade-offs/before-vs-after, `timeline-progression` for sequential relays/milestones, `editorial-split` with real video frames + `caption` callouts, `giant-metric`, `bento-grid`, `full-canvas-diagram`, `theorem-or-insight`). Never allow monotonous back-to-back layouts!
3. CONTENT FIDELITY & ASSERTION-EVIDENCE (`content_score`):
   - Zero sponsor/ad leaks, zero hallucinated numbers, and every `editorial-split` with a `frame_id` must have a sharp `caption` pointing out the exact visual evidence in that frame!

If `score_0_100 >= 92` and all 3 pillars pass cleanly, return `verdict="APPROVE"` and keep `revised_slides_plan` equal to input.
Otherwise return `verdict="REVISE"`, list concrete `slide_issues`, and output the upgraded `revised_slides_plan`!"""

    try:
        resp = query_claude_sdk_json(
            prompt=critic_prompt,
            schema=ADVERSARIAL_CRITIC_SCHEMA,
            system_prompt=(
                "You are an Adversarial Executive Keynote Critic. Never rubber-stamp mediocre slides. "
                "Enforce sharp headlines, visual variety, narrative momentum, and strict transcript grounding."
            ),
            image_files=img_files,
            effort="medium",
            prefer_provider=critic_pref,
            timeout_s=60.0,
        )
        out = resp["result"]
        out["_critic_model"] = resp.get("model", "adversarial-critic")
        out["_critic_provider"] = resp.get("provider", "")
        return out
    except Exception as exc:
        return {"verdict": "SKIPPED", "error": str(exc)[:260], "score_0_100": 0, "critique_summary": f"Critic skipped: {str(exc)[:180]}", "slide_issues": []}


def _save_capped_jpeg(img: Any, out_jpg: Path, max_bytes: int = 360_000) -> Path:
    """Save a JPEG contact sheet capped safely below Claude Agent SDK's 1 MiB Read buffer."""
    from PIL import Image

    cur = img
    for scale_attempt in range(3):
        for q in (80, 68, 56, 46):
            cur.save(out_jpg, format="JPEG", quality=q, optimize=True)
            if out_jpg.stat().st_size <= max_bytes:
                return out_jpg
        nw = max(480, int(cur.width * 0.8))
        nh = max(270, int(cur.height * 0.8))
        cur = cur.resize((nw, nh), Image.Resampling.LANCZOS)
    cur.save(out_jpg, format="JPEG", quality=44, optimize=True)
    return out_jpg


def _build_labeled_contact_sheet(items: list[tuple[str, Path]], out_jpg: Path, banner_rgb: tuple[int, int, int] = (20, 22, 34)) -> Path | None:
    """Build a crisp 4-column visual contact sheet with clear ID badges so the LLM sees every frame's content."""
    if not items:
        return None
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None

    valid = [(lbl, p) for lbl, p in items if p.is_file()][:28]
    if not valid:
        return None

    cols = min(4, len(valid))
    rows = math.ceil(len(valid) / cols)
    tw, th = 360, 202
    pad = 10
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (12, 13, 19))
    draw = ImageDraw.Draw(sheet)
    for idx, (lbl, p) in enumerate(valid):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        try:
            im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        except Exception:
            continue
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + min(tw, len(lbl) * 7 + 16), y + 24], fill=banner_rgb)
        draw.text((x + 7, y + 5), lbl[:46], fill=(255, 236, 153))

    _save_capped_jpeg(sheet, out_jpg, max_bytes=360_000)
    return out_jpg


def _ocr_quarantine_chapter_cards(
    saved_frames: dict[str, str],
    run_dir: Path,
    frame_times: dict[str, float],
    idea_meta_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[Path], list[dict[str, Any]], dict[str, str]]:
    """Quarantine any Chapter/Part title card (`is_cover=True` or Vision OCR `Chapter X`) out of `saved_frames` into `STYLE_REFS`."""
    ocr_exe = WORKSPACE_ROOT / "bin" / "cadru_ocr"
    quarantined_paths: list[Path] = []
    detected_cards: list[dict[str, Any]] = []
    ocr_by_id: dict[str, str] = {}
    if not saved_frames:
        return quarantined_paths, detected_cards, ocr_by_id

    card_re = re.compile(
        r"^(chapter|part|act|section)\s+(\d{1,2}|[ivxl]+|one|two|three|four|five)\b\s*[:.\-–—]?\s*(.*)$",
        re.IGNORECASE,
    )
    fids = list(saved_frames.keys())
    data: dict[str, Any] = {}
    if ocr_exe.is_file() and os.access(ocr_exe, os.X_OK):
        with tempfile.TemporaryDirectory(prefix="quarantine_ocr_") as td:
            tdp = Path(td)
            for i, fid in enumerate(fids):
                src = run_dir / saved_frames[fid]
                if src.is_file():
                    shutil.copy2(src, tdp / f"{i:03d}.jpg")
            try:
                r = subprocess.run([str(ocr_exe), str(tdp), "fast"], capture_output=True, timeout=30)
                data = json.loads(r.stdout or b"{}")
            except Exception:
                data = {}

    for i, fid in enumerate(fids):
        raw_entry = data.get(f"{i:03d}.jpg")
        raw_items_list = raw_entry.get("lines") if isinstance(raw_entry, dict) else (raw_entry or [])
        raw_items = sorted(
            [x for x in raw_items_list if isinstance(x, dict)],
            key=lambda x: _safe_float(x.get("y"), 0.0),
        )
        lines = [str(x.get("t") or "").strip() for x in raw_items if str(x.get("t") or "").strip()]
        meta = (idea_meta_map or {}).get(fid) or {}
        if not lines:
            ocr_field = meta.get("ocr_text") or meta.get("pe_cadru") or ""
            if ocr_field:
                lines = [s.strip() for s in str(ocr_field).split("/") if s.strip()]
        joined = " / ".join(lines)
        if joined:
            ocr_by_id[fid] = joined

        is_cover = bool(meta.get("is_cover") or meta.get("deschidere"))
        matched_title = None
        if 1 <= len(lines) <= 6 and len(joined) <= 80:
            for li, ln in enumerate(lines):
                m = card_re.match(ln)
                if m:
                    rest = (m.group(3) or (lines[li + 1] if li + 1 < len(lines) else "")).strip()
                    matched_title = f"{m.group(1).capitalize()} {m.group(2)}{': ' + rest if rest else ''}"
                    break
        if matched_title or is_cover:
            p_abs = run_dir / saved_frames.pop(fid)
            style_dst = run_dir / "raw_style_refs" / f"card_{fid}.jpg"
            if p_abs.is_file():
                shutil.move(str(p_abs), str(style_dst))
                quarantined_paths.append(style_dst)
            if matched_title:
                detected_cards.append({"title": matched_title, "start_s": _round_t_s(frame_times.get(fid, 0.0))})
    return quarantined_paths, detected_cards, ocr_by_id


def _extract_selected_chapter_nrs(selected_chapters: list[Any] | None) -> set[int]:
    """Extract integer chapter numbers from either int/str lists or chapter dict objects."""
    sel_set: set[int] = set()
    for c in selected_chapters or []:
        if isinstance(c, dict):
            nr = c.get("nr") if c.get("nr") is not None else c.get("index")
            if nr is not None:
                try:
                    sel_set.add(int(nr))
                except (TypeError, ValueError):
                    continue
        elif isinstance(c, (int, float)):
            sel_set.add(int(c))
        elif isinstance(c, str) and c.strip().lstrip("-").isdigit():
            sel_set.add(int(c.strip()))
    return sel_set


def compile_cadru_package_with_harness(
    pkg_data: dict[str, Any] | None = None,
    frame_images_b64: dict[str, str] | None = None,
    runs_root: Path | None = None,
    lang_label: str = "English",
    enable_adversarial: bool = True,
    style_refs_b64: list[str] | None = None,
    ocr_texts_extra: list[str] | None = None,
    chapter_cards: list[dict[str, Any]] | None = None,
    slug: str | None = None,
    session_dir: Path | None = None,
    style_spec_sha256: str | None = None,
    selected_chapters: list[Any] | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Full StyleSpec-v2 + Verified-Ledger + Creative Generator ⇄ Adversarial Critic ⇄ Physics Kernel Harness.

    Supports both Session-First (`slug` / `session_dir` with frozen `style_spec.json`, `ledger.json`,
    and secret-redacted `session/frames/` keeping faces in PoC mode) and legacy `pkg_data` payloads.
    """
    from studio.style_engine import (
        CURATED_THEMES,
        classify_video_style,
        extract_oklab_palette,
        fit_illumination_and_grain,
        select_worthy_style_refs,
    )

    runs_dir = runs_root or (WORKSPACE_ROOT / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    pkg_data = dict(pkg_data or {})

    # Resolve slug & optional frozen SessionV2 directory (`runs/<slug>/session/`)
    vid_info = pkg_data.get("video") or {}
    vid_name = str(vid_info.get("name") or vid_info.get("nume") or "video.mp4")
    sess_hint_slug = Path(session_dir).parent.name if session_dir else ""
    resolved_slug = (
        re.sub(r"[^a-zA-Z0-9_-]", "", str(slug or pkg_data.get("slug") or sess_hint_slug or ""))
        or _slugify(vid_name)
    )
    run_dir = Path(session_dir).parent if session_dir else (runs_dir / resolved_slug)
    sess_dir = Path(session_dir) if session_dir else (run_dir / "session")

    session_data: dict[str, Any] | None = None
    sess_json_path = sess_dir / "session.json"
    if sess_json_path.is_file():
        try:
            session_data = json.loads(sess_json_path.read_text(encoding="utf-8"))
        except Exception:
            session_data = None

    if isinstance(session_data, dict):
        s_vid = session_data.get("video") or {}
        vid_name = str(s_vid.get("name") or vid_name)
        dur_s = float(s_vid.get("duration_s") or vid_info.get("duration_s") or vid_info.get("durata_s") or 600.0)
        if selected_chapters:
            sel_set = _extract_selected_chapter_nrs(selected_chapters)
            if sel_set:
                session_data = copy.deepcopy(session_data)
                for ch in session_data.get("chapters") or []:
                    if isinstance(ch, dict):
                        ch["selected"] = int(ch.get("nr") or 0) in sel_set
    else:
        dur_s = float(vid_info.get("duration_s") or vid_info.get("durata_s") or 600.0)

    frozen_style_spec = _load_frozen_style_spec(run_dir, sess_dir)
    ledger_data = _load_session_ledger(run_dir, sess_dir)
    ledger_by_id: dict[str, dict[str, Any]] = {
        str(f.get("fact_id")): f
        for f in ((ledger_data or {}).get("facts") or [])
        if isinstance(f, dict) and f.get("fact_id") and f.get("admissible", True)
    }

    fig_dir = run_dir / "figures"
    hero_dir = run_dir / "assets" / "hero_frames"
    raw_style_dir = run_dir / "raw_style_refs"
    for sub in (fig_dir, hero_dir, raw_style_dir):
        shutil.rmtree(sub, ignore_errors=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    hero_dir.mkdir(parents=True, exist_ok=True)
    raw_style_dir.mkdir(parents=True, exist_ok=True)

    saved_frames: dict[str, str] = {}
    hero_paths: list[Path] = []
    frame_times_map: dict[str, float] = {}
    idea_meta_map: dict[str, dict[str, Any]] = {}

    # 1. Ingest secret-redacted frames from SessionV2 when available (PoC override: KEEP FACES — never drop face frames!)
    if isinstance(session_data, dict) and (session_data.get("shots") or []):
        for sh in session_data.get("shots") or []:
            if not isinstance(sh, dict):
                continue
            sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(sh.get("shot_id") or ""))
            if not sid:
                continue
            frame_rel = sh.get("frame_rel") or sh.get("thumb_rel")
            src_p = None
            if frame_rel:
                for cand in (sess_dir / str(frame_rel), run_dir / str(frame_rel)):
                    if cand.is_file():
                        src_p = cand
                        break
            if src_p is not None:
                rel = f"assets/hero_frames/{sid}.jpg"
                dst_p = run_dir / rel
                try:
                    shutil.copy2(src_p, dst_p)
                    saved_frames[sid] = rel
                    hero_paths.append(dst_p)
                except Exception:
                    continue
            frame_times_map[sid] = _round_t_s(sh.get("t_s") or sh.get("start_s") or 0.0)
            ocr_joined = " / ".join(
                str(ln.get("t") or "").strip()
                for ln in (sh.get("ocr_lines") or [])
                if isinstance(ln, dict) and str(ln.get("t") or "").strip()
            )
            idea_meta_map[sid] = {
                "id": sid,
                "triage": "KEEP_HERO",
                "ocr_text": ocr_joined,
                "frame_kind": str(sh.get("frame_kind") or "none"),
                "media_class": str(sh.get("media_class") or "CAMERA"),
                "redacted_count": int(sh.get("redacted_count") or 0),
                "has_faces": bool(sh.get("faces")),
            }

    # 2. Also ingest any explicit base64 frames (legacy fallback / extra frames)
    for fid, b64 in (frame_images_b64 or {}).items():
        if not b64:
            continue
        clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(fid)) or "f01"
        if clean_id in saved_frames:
            continue
        raw_b64 = str(b64).split(",", 1)[-1]
        try:
            rel = f"assets/hero_frames/{clean_id}.jpg"
            dst_p = run_dir / rel
            dst_p.write_bytes(base64.b64decode(raw_b64))
            saved_frames[clean_id] = rel
            hero_paths.append(dst_p)
        except Exception:
            continue

    style_ref_paths: list[Path] = []
    for s_idx, b64 in enumerate(style_refs_b64 or []):
        if not b64:
            continue
        try:
            sp = raw_style_dir / f"sref_{s_idx + 1:02d}.jpg"
            sp.write_bytes(base64.b64decode(str(b64).split(",", 1)[-1]))
            style_ref_paths.append(sp)
        except Exception:
            continue

    # Map frame_id -> timestamp from legacy pkg_data chapters when not already populated from SessionV2
    for ch in (pkg_data.get("chapters") or pkg_data.get("capitole") or []):
        for idea in (ch.get("ideas") or ch.get("idei") or []):
            iid = re.sub(r"[^a-zA-Z0-9_-]", "", str(idea.get("id") or ""))
            if iid and iid not in frame_times_map:
                frame_times_map[iid] = _round_t_s(idea.get("frame_t_s") or idea.get("cadru_la_s") or idea.get("start_s") or 0.0)
                idea_meta_map[iid] = idea

    tr_list = (session_data.get("transcript") if isinstance(session_data, dict) else None) or pkg_data.get("transcript") or []
    full_tr_str = " ".join(str(x.get("text") or "") for x in tr_list if isinstance(x, dict))

    # Server-side OCR quarantine: move Chapter/Part title cards out of `saved_frames` into `style_ref_paths`
    q_paths, ocr_cards, ocr_by_fid = _ocr_quarantine_chapter_cards(saved_frames, run_dir, frame_times_map, idea_meta_map)
    style_ref_paths.extend(q_paths)
    hero_paths = [run_dir / rel for rel in saved_frames.values() if (run_dir / rel).is_file()]

    merged_chapter_cards: list[dict[str, Any]] = list(chapter_cards or [])
    if not merged_chapter_cards and ocr_cards:
        merged_chapter_cards = sorted(ocr_cards, key=lambda x: float(x.get("start_s") or 0.0))

    # Build unified session envelope for Chapter Map-Reduce (B3 — preserves ALL chapters evenly up to 3h!)
    map_reduce_input: dict[str, Any] = (
        session_data
        if isinstance(session_data, dict)
        else {
            "video": {"name": vid_name, "duration_s": dur_s},
            "chapters": pkg_data.get("chapters") or pkg_data.get("capitole") or [],
            "skips": pkg_data.get("skips") or pkg_data.get("sarite") or [],
            "transcript": tr_list,
            "shots": [
                {
                    "shot_id": fid,
                    "t_s": frame_times_map.get(fid, 0.0),
                    "ocr_text": ocr_by_fid.get(fid, ""),
                }
                for fid in saved_frames
            ],
        }
    )
    condensed_tr = build_chapter_map_reduce_context(map_reduce_input, max_chars=22000)

    active_chapters = [
        c for c in (map_reduce_input.get("chapters") or [])
        if isinstance(c, dict) and not c.get("is_ad") and c.get("selected") is not False
    ]
    slide_budget = compute_slide_budget(dur_s, chapter_count=len(active_chapters))

    # Collect OCR / chapter titles for legacy fallback style routing (ONLY used if frozen StyleSpec v2 is absent)
    ocr_corpus: list[str] = list(ocr_texts_extra or []) + list(ocr_by_fid.values())
    for cc in merged_chapter_cards:
        if cc.get("title"):
            ocr_corpus.append(str(cc["title"]))
    for ch in active_chapters:
        ct = ch.get("title") or ch.get("titlu")
        if ct:
            ocr_corpus.append(str(ct))

    native_palette: dict[str, str] | None = None
    worthy_refs: list[Path] = []
    style_routing: dict[str, Any] = {"style_class": "FROZEN_STYLE_SPEC_V2", "router_metrics": {}}
    palette_meta: dict[str, Any] = {"matched_from_frames": 0}

    if frozen_style_spec is not None:
        detected_style_class = (
            "NATIVE_STYLE"
            if (frozen_style_spec.get("colors") or {}).get("brand_mode") == "WHOLE_BLOCK"
            else "CURATED_DOMAIN_STYLE"
        )
    else:
        all_style_cands = style_ref_paths + hero_paths
        style_routing = classify_video_style(
            candidate_paths=all_style_cands,
            ocr_texts=ocr_corpus,
            transcript_text=full_tr_str[:25000],
            video_name=vid_name,
        )
        detected_style_class = style_routing["style_class"]
        if detected_style_class == "NATIVE_STYLE":
            worthy_refs = select_worthy_style_refs(all_style_cands, max_refs=8) or all_style_cands[:6]
            try:
                from studio.style_engine import PAPER_DIORAMA_ROLES
                native_palette, palette_meta = extract_oklab_palette(worthy_refs, PAPER_DIORAMA_ROLES)
            except Exception:
                native_palette = None

    transcript_numbers = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", full_tr_str)}
    WORD_TO_NUM = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10", "twenty": "20", "thirty": "30", "forty": "40",
        "fifty": "50", "sixty": "60", "hundred": "100", "thousand": "1000",
    }
    low_tr = full_tr_str.lower()
    for w, d_str in WORD_TO_NUM.items():
        if re.search(rf"\b{w}\b", low_tr):
            transcript_numbers.add(d_str)

    # Cap prompt catalog & contact sheet to top <=36 frames (prioritizing selected C* frames + OCR-rich shots)
    # so 500-shot SessionV2 runs don't bloat the Deck prompt to 95KB!
    all_fids_sorted = sorted(saved_frames.keys(), key=lambda k: frame_times_map.get(k, 0.0))
    if len(all_fids_sorted) > 36:
        priority_fids = [
            fid for fid in all_fids_sorted
            if fid.startswith("C") or bool(ocr_by_fid.get(fid) or (idea_meta_map.get(fid) or {}).get("ocr_text"))
        ]
        picked_set: set[str] = set()
        # Keep up to 28 chapter-selected frames (C*) first
        for fid in all_fids_sorted:
            if fid.startswith("C") and len(picked_set) < 28:
                picked_set.add(fid)
        # Fill remaining slots evenly from OCR-rich / all shots
        pool = [f for f in priority_fids if f not in picked_set] or [f for f in all_fids_sorted if f not in picked_set]
        need = max(0, 36 - len(picked_set))
        if pool and need > 0:
            stride = max(1.0, len(pool) / need)
            for k in range(min(need, len(pool))):
                picked_set.add(pool[int(k * stride)])
        catalog_fids = sorted(picked_set, key=lambda k: frame_times_map.get(k, 0.0))
    else:
        catalog_fids = all_fids_sorted

    frame_catalog_lines = []
    content_sheet_items: list[tuple[str, Path]] = []
    for fid in catalog_fids:
        idea = idea_meta_map.get(fid) or {}
        triage = str(idea.get("triage") or "KEEP_HERO")
        fkind = str(idea.get("frame_kind") or "")
        cap = ocr_by_fid.get(fid) or str(idea.get("ocr_text") or idea.get("pe_cadru") or idea.get("title") or idea.get("titlu") or "")
        ts = _fmt_mmss(frame_times_map.get(fid, 0.0))
        kind_tag = f", kind={fkind}" if fkind and fkind != "none" else ""
        frame_catalog_lines.append(
            f'- frame_id="{fid}" at {ts} [triage={triage}{kind_tag}]: {cap[:160] or "(see visual contact sheet)"}'
        )
        content_sheet_items.append((f"{fid} @ {ts}", run_dir / saved_frames[fid]))

    content_sheet_path = _build_labeled_contact_sheet(
        content_sheet_items, run_dir / "content_frames_sheet.jpg", banner_rgb=(18, 22, 36)
    )
    style_sheet_path = (
        _build_labeled_contact_sheet(
            [(f"STYLE REF #{i + 1} (DO NOT PASTE)", p) for i, p in enumerate(worthy_refs[:6])],
            run_dir / "style_refs_sheet.jpg",
            banner_rgb=(110, 38, 26),
        )
        if detected_style_class == "NATIVE_STYLE" and worthy_refs
        else None
    )
    generator_vision_files = [p for p in (style_sheet_path, content_sheet_path) if p and p.is_file()]

    existing_skips = (session_data.get("skips") if isinstance(session_data, dict) else None) or pkg_data.get("skips") or pkg_data.get("sarite") or []
    skips_hint = ", ".join(
        f"{_fmt_mmss(s.get('start_s', 0))}-{_fmt_mmss(s.get('end_s', 0))} ({s.get('label') or s.get('eticheta') or 'ad'})"
        for s in existing_skips
    )

    from studio.typst_engine import (
        build_interactive_typst_html,
        build_typst_preamble,
        compile_single_typst_slide,
        export_typst_pdf,
        extract_palette_tokens,
        save_verified_world_svg,
        verify_typst_deck_visuals,
    )
    from studio.typst_harness import (
        TYPST_DECK_PLAN_SCHEMA,
        build_typst_generator_prompt,
        compile_and_repair_figures,
        compile_verify_and_repair_typst_slides,
        rewrite_figure_refs_in_typst,
        run_typst_adversarial_critic,
        set_compile_status,
    )

    t_start = time.time()
    _set_status_compat(set_compile_status, True, 1, 5, 10, "1/5 Loading Frozen StyleSpec & Video Frames", vid_name, job_id=job_id)

    try:
        # B10 / R6: When frozen `style_spec.json` exists, consume it READ-ONLY!
        if frozen_style_spec is not None:
            style_dna = _style_spec_to_style_dna(frozen_style_spec, resolved_slug, run_dir)
            theme_family = style_dna["archetype_id"]
        elif detected_style_class == "NATIVE_STYLE" and native_palette:
            theme_family = "paper-diorama"
            textures_info = fit_illumination_and_grain(worthy_refs, run_dir / "assets", "NATIVE_STYLE", theme_family)
            style_dna = {
                "slug": resolved_slug,
                "style_class": "NATIVE_STYLE",
                "theme_family": theme_family,
                "domain": style_routing.get("domain", "native-illustrated"),
                "fonts": {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"},
                "palette": native_palette,
                "textures": {
                    "grain_png": textures_info["grain_png"],
                    "light_png": textures_info["light_png"],
                    "grain_std": textures_info["grain_std"],
                    "shadow": textures_info["shadow"],
                },
                "router_metrics": style_routing["router_metrics"],
                "palette_provenance": palette_meta,
            }
        else:
            theme_family = "obsidian-craft" if "obsidian-craft" in CURATED_THEMES else "obsidian-violet"
            textures_info = fit_illumination_and_grain([], run_dir / "assets", "CURATED_DOMAIN_STYLE", theme_family)
            style_dna = {
                "slug": resolved_slug,
                "style_class": "CURATED_DOMAIN_STYLE",
                "theme_family": theme_family,
                "fonts": {"display": "Noto Serif", "body": "Switzer", "mono": "Geist Mono"},
                "palette": (CURATED_THEMES.get(theme_family) or CURATED_THEMES.get("obsidian-violet") or {}).get("palette", {}),
                "textures": {
                    "grain_png": textures_info["grain_png"],
                    "light_png": textures_info["light_png"],
                    "grain_std": textures_info["grain_std"],
                    "shadow": textures_info["shadow"],
                },
                "router_metrics": style_routing["router_metrics"],
            }

        tokens = extract_palette_tokens(style_dna)

        chapter_arc_directive = ""
        if merged_chapter_cards:
            cards_fmt = "\n".join(
                f"  - {_fmt_mmss(c.get('start_s', 0))}: \"{c.get('title')}\""
                for c in merged_chapter_cards
            )
            chapter_arc_directive = (
                f"\n<mandatory_video_chapter_arc>\n"
                f"The video explicitly announces its own chapters on screen:\n{cards_fmt}\n"
                f"- RESPECT THIS EXACT NARRATIVE ARC: open with `Intro` (`world=\"intro\"`), then for EACH chapter above "
                f"create a dedicated chapter-opener slide (`world=\"ch1\"`, `\"ch2\"`, `\"ch3\"`) using that chapter's title "
                f"(with ZERO pasted chapter card images!), followed by content slides covering that chapter's proof/mechanisms, "
                f"and finish with a synthesis closing slide!\n"
                f"</mandatory_video_chapter_arc>\n"
            )

        # Inject WP-F Dynamic Density Controller, Frozen StyleSpec lock, and Verified Data Ledger directives
        budget_directive = (
            f"\n<slide_density_controller>\n"
            f"Video duration: {_fmt_mmss(dur_s)} ({slide_budget['duration_min']} min, band {slide_budget['band']}).\n"
            f"- Author between {slide_budget['min_slides']} and {slide_budget['max_slides']} slides "
            f"(target: ~{slide_budget['target_slides']} slides). Cover ALL chapters evenly from start to finish.\n"
            f"</slide_density_controller>\n"
        )
        frozen_style_directive = ""
        if frozen_style_spec is not None:
            frozen_style_directive = (
                f"\n<frozen_style_spec_v2>\n"
                f"Style is FROZEN by StyleSpec v2 (spec_hash={frozen_style_spec.get('spec_hash', '')}):\n"
                f"- archetype_id={frozen_style_spec.get('archetype_id')}, polarity={frozen_style_spec.get('polarity')}, "
                f"content_shape={frozen_style_spec.get('content_shape')}, data_policy={frozen_style_spec.get('data_policy')}, "
                f"evidence_mode={frozen_style_spec.get('evidence_mode')}.\n"
                f"- NEVER override the archetype, palette, or accent color. Focus 100% on narrative structure, clarity, and evidence.\n"
                f"</frozen_style_spec_v2>\n"
            )
        ledger_context = build_ledger_prompt_context(ledger_data)
        ledger_directive = f"\n<verified_data_ledger>\n{ledger_context}\n</verified_data_ledger>\n" if ledger_context else ""

        prompt = build_typst_generator_prompt(
            vid_name=vid_name,
            dur_fmt=_fmt_mmss(dur_s),
            lang_label=lang_label or "English",
            detected_style_class=detected_style_class,
            tokens=tokens,
            chapter_arc_directive=chapter_arc_directive + budget_directive + frozen_style_directive + ledger_directive,
            frame_catalog_lines=frame_catalog_lines,
            fig_frame_ids=list(saved_frames.keys()),
            skips_hint=skips_hint,
            condensed_tr=condensed_tr,
        )

        # Use theme-free schema when frozen StyleSpec v2 is active so LLM cannot emit theme_family/accent_hex overrides
        active_plan_schema = (
            _make_theme_free_typst_schema(TYPST_DECK_PLAN_SCHEMA)
            if frozen_style_spec is not None
            else TYPST_DECK_PLAN_SCHEMA
        )

        _set_status_compat(
            set_compile_status,
            True, 2, 5, 24,
            "2/5 Authoring SVG Worlds, Figures & Typst Slides",
            "LLM is composing bespoke background art, data figures, and freeform Typst layouts",
            job_id=job_id,
        )
        deck_vision_files = generator_vision_files if (generator_vision_files and len(tr_list) < 15) else None
        llm_resp = query_claude_sdk_json(
            prompt=prompt,
            schema=active_plan_schema,
            system_prompt=(
                "You are a Principal Typst & Keynote Creative Director writing strictly in English. "
                "You author bespoke SVG background worlds, compiled Vega-Lite/Penrose/SVG figures, and rich, "
                "varied, 1-page Typst 0.15 slide compositions grounded strictly in verified ledger facts and transcript evidence."
            ),
            image_files=deck_vision_files,
            effort="medium",
            timeout_s=120.0,
        )
        plan = llm_resp["result"]

        # B10 / R6 HARD GUARD: NEVER let LLM override theme_family or accent_hex when frozen StyleSpec v2 exists!
        if frozen_style_spec is None and detected_style_class != "NATIVE_STYLE":
            chosen_tf = plan.get("theme_family") or theme_family
            if chosen_tf in CURATED_THEMES:
                theme_family = chosen_tf
                style_dna["theme_family"] = theme_family
                style_dna["palette"] = dict(CURATED_THEMES[chosen_tf].get("palette", {}))
            acc_ovr = str(plan.get("accent_hex") or "")
            if re.fullmatch(r"#[0-9a-fA-F]{6}", acc_ovr):
                style_dna.setdefault("palette", {})["accent_primary"] = acc_ovr
            tokens = extract_palette_tokens(style_dna)

        (run_dir / "style_dna.json").write_text(json.dumps(style_dna, indent=2, ensure_ascii=False), encoding="utf-8")

        # Save & verify the 4 video-specific SVG worlds (`worlds/world_*.svg`)
        worlds_raw = plan.get("world_svgs") or {}
        world_files: dict[str, str] = {}
        shutil.rmtree(run_dir / "worlds", ignore_errors=True)
        for wk in ("intro", "ch1", "ch2", "ch3"):
            rel_w = f"worlds/world_{wk}.svg"
            save_verified_world_svg(str(worlds_raw.get(wk) or ""), run_dir / rel_w, wk, tokens)
            world_files[wk] = rel_w

        # Compile & verify specialized figures (Vega-Lite 6.5, Penrose 3.3, Bespoke SVG) + 2.5x Retina PNGs
        _set_status_compat(
            set_compile_status,
            True, 2, 5, 40,
            "2/5 Compiling Vector Figures (Vega-Lite / Penrose / SVG)",
            "Verifying label geometry and rasterizing 2.5× Retina assets with local fonts",
            job_id=job_id,
        )
        fig_paths = compile_and_repair_figures(
            figures_specs=plan.get("figures") or [],
            fig_dir=fig_dir,
            tokens=tokens,
            query_llm_fn=query_claude_sdk_json,
        )

        chapters_out = []
        for ci, ch in enumerate(plan.get("chapters") or [], start=1):
            if not isinstance(ch, dict):
                continue
            cs = _round_t_s(ch.get("start_s") or 0.0)
            ce = _round_t_s(ch.get("end_s") or dur_s)
            chapters_out.append({
                "index": ci,
                "title": ch.get("title") or f"Act {ci}",
                "start_s": cs,
                "end_s": ce,
                "sections": [{
                    "id": f"s{ci:02d}",
                    "title": ch.get("title") or f"Act {ci}",
                    "start_s": cs,
                    "end_s": ce,
                    "triage": "KEEP_HERO",
                    "bullets": [],
                    "transcript": " ".join(
                        str(x.get("text") or "")
                        for x in tr_list
                        if isinstance(x, dict)
                        and cs - 1.0 <= _safe_float(x.get("t_s") if x.get("t_s") is not None else x.get("t"), 0.0) <= ce + 1.0
                    ),
                }],
            })

        bundle: dict[str, Any] = {
            "engine": "typst-0.15",
            "slug": resolved_slug,
            "title": plan.get("title") or vid_name,
            "narrative_thesis": plan.get("narrative_thesis") or "",
            "duration_s": dur_s,
            "source_video": vid_name,
            "style_class": style_dna["style_class"],
            "domain": theme_family,
            "archetype_id": style_dna.get("archetype_id", theme_family),
            "spec_hash": style_dna.get("spec_hash", ""),
            "content_shape": style_dna.get("content_shape", "ARGUMENT"),
            "data_policy": style_dna.get("data_policy", "standard"),
            "evidence_mode": style_dna.get("evidence_mode", "HYBRID"),
            "slide_budget": slide_budget,
            "summary": plan.get("summary") or "",
            "skips": plan.get("skips") or [],
            "chapters": chapters_out,
            "raw_transcript": tr_list,
            "world_files": world_files,
            "fig_paths": fig_paths,
            "valid_frames": saved_frames,
            "typst_slides": plan.get("slides") or [],
        }
        bundle_path = run_dir / "bundle.json"
        bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

        # Pre-attach resolved provenance onto planned slides before initial compile & HTML build
        planned_slides: list[dict[str, Any]] = []
        for raw_sl in plan.get("slides") or []:
            sl_copy = dict(raw_sl) if isinstance(raw_sl, dict) else {}
            prov_init = _resolve_slide_provenance(sl_copy, ledger_by_id, frame_times_map)
            sl_copy["provenance"] = prov_init
            sl_copy["fact_ids"] = prov_init["fact_ids"]
            sl_copy["timestamp_s"] = prov_init["primary_t_s"]
            sl_copy["timestamp"] = _fmt_mmss(prov_init["primary_t_s"])
            planned_slides.append(sl_copy)

        # Compile all Typst slides + 1-page overflow check + Chrome 1920x1080 WCAG pixel check
        compiled_slides, krep = compile_verify_and_repair_typst_slides(
            slides_raw=planned_slides,
            style_dna=style_dna,
            world_files=world_files,
            fig_paths=fig_paths,
            valid_frames=saved_frames,
            deck_title=bundle["title"],
            slug=resolved_slug,
            run_dir=run_dir,
            bundle_path=bundle_path,
            query_llm_fn=query_claude_sdk_json,
        )

        # Multimodal Adversarial Critic Pass (fail-open: never crash an already-compiled deck!)
        critic_report = None
        if enable_adversarial:
            try:
                critic_report = run_typst_adversarial_critic(
                    run_dir=run_dir,
                    compiled_slides=compiled_slides,
                    narrative_thesis=str(bundle["narrative_thesis"] or bundle["summary"]),
                    condensed_tr=condensed_tr,
                    krep=krep,
                    style_sheet_path=style_sheet_path,
                    adversarial_sheet_builder=_build_rendered_slides_contact_sheet,
                    fig_paths=fig_paths,
                    valid_frames=saved_frames,
                    author_provider=str(llm_resp.get("provider") or ""),
                    sdk_status_fn=claude_sdk_status,
                    query_llm_fn=query_claude_sdk_json,
                    lang_label=lang_label or "English",
                )
                rewrites = (critic_report or {}).get("slide_rewrites") or []
                if critic_report and critic_report.get("verdict") == "REVISE" and rewrites:
                    _set_status_compat(
                        set_compile_status,
                        True, 5, 5, 93,
                        f"5/5 Applying Critic Revisions on {len(rewrites)} Slides",
                        "Recompiling Typst, re-verifying WCAG contrast, and exporting final PDF",
                        job_id=job_id,
                    )
                    any_updated = False
                    for rw in rewrites:
                        if not isinstance(rw, dict):
                            continue
                        sn = _safe_int(rw.get("slide_num"), 0)
                        if 1 <= sn <= len(compiled_slides):
                            target_sl = compiled_slides[sn - 1]
                            wk = rw.get("revised_world") if rw.get("revised_world") in world_files else target_sl.get("world", "intro")
                            pre = build_typst_preamble(style_dna, world_files.get(wk))
                            new_code = rewrite_figure_refs_in_typst(str(rw.get("revised_typst_code") or ""), fig_paths, saved_frames)
                            r_chk = compile_single_typst_slide(sn, new_code, pre, run_dir)
                            if r_chk["ok"]:
                                target_sl["title"] = rw.get("revised_title") or target_sl["title"]
                                target_sl["world"] = wk
                                target_sl["typst_code"] = r_chk["sanitized_body"]
                                target_sl["svg_path"] = r_chk["svg_path"]
                                target_sl["typ_path"] = r_chk["typ_path"]
                                any_updated = True
                    if any_updated:
                        build_interactive_typst_html(bundle["title"], resolved_slug, compiled_slides, style_dna, run_dir, run_dir / "deck.html")
                        export_typst_pdf([Path(s["typ_path"]) for s in compiled_slides], run_dir, run_dir / "deck.pdf")
                        krep = verify_typst_deck_visuals(
                            run_dir / "deck.html",
                            [s["typst_code"] for s in compiled_slides],
                            bundle_path=bundle_path,
                            out_dir=run_dir,
                            strict_grounding=False,
                        )
            except Exception as critic_exc:
                print(f"[deck critic skipped] {type(critic_exc).__name__}: {critic_exc}", flush=True)
                critic_report = {
                    "verdict": "SKIPPED",
                    "score_0_100": 0,
                    "critique_summary": f"Critic skipped: {str(critic_exc)[:180]}",
                    "slide_rewrites": [],
                }

            if critic_report:
                bundle["adversarial_critique"] = {
                    "verdict": critic_report.get("verdict"),
                    "initial_score": critic_report.get("score_0_100"),
                    "ppteval_pillars": {
                        "content": critic_report.get("content_score"),
                        "design": critic_report.get("design_score"),
                        "coherence": critic_report.get("coherence_score"),
                    },
                    "summary": critic_report.get("critique_summary"),
                    "fixes": (critic_report.get("slide_rewrites") or []),
                    "critic_model": critic_report.get("_critic_model"),
                }

        # Persist final verified Typst slides + per-slide provenance in compiled_slides, deck.html, bundle.json & eval.json
        ts_bust = int(time.time())
        slides_meta = []
        persisted_slides = []
        for idx, sl in enumerate(compiled_slides, start=1):
            prov = _resolve_slide_provenance(sl, ledger_by_id, frame_times_map)
            ts_s = prov["primary_t_s"]
            ts_disp = _fmt_mmss(ts_s)
            sl["provenance"] = prov
            sl["timestamp"] = ts_disp
            sl["timestamp_s"] = ts_s
            sl["fact_ids"] = prov["fact_ids"]
            persisted_slides.append({
                "slide_num": idx,
                "title": sl.get("title", f"Slide {idx}"),
                "kicker": sl.get("kicker", ""),
                "layout_kind": sl.get("role", "typst-slide"),
                "role": sl.get("role", "typst-slide"),
                "world": sl.get("world", "intro"),
                "timestamp": ts_disp,
                "timestamp_s": ts_s,
                "fact_ids": prov["fact_ids"],
                "provenance": prov,
                "speaker_note": sl.get("speaker_note", ""),
                "typst_code": sl.get("typst_code", ""),
            })
            slides_meta.append({
                "num": idx,
                "title": sl.get("title") or f"Slide {idx}",
                "layout_kind": sl.get("role") or "typst-slide",
                "kicker": sl.get("kicker") or "",
                "timestamp": ts_disp,
                "timestamp_s": ts_s,
                "provenance": prov,
                "png_url": f"/runs/{resolved_slug}/slides_png/slide_{idx:02d}.png?v={ts_bust}",
            })

        # Rebuild deck.html with final attached provenance so every slide's data-primary-t-s & deckSlideChanged are populated
        build_interactive_typst_html(bundle["title"], resolved_slug, compiled_slides, style_dna, run_dir, run_dir / "deck.html")

        bundle["typst_slides"] = persisted_slides
        bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

        final_score = float(
            (critic_report or {}).get("score_0_100")
            or round(88.0 + 10.0 * (krep["passed_slides"] / max(1, krep["slide_count"])), 1)
        )
        (run_dir / "eval.json").write_text(
            json.dumps(
                {
                    "slug": resolved_slug,
                    "engine": "typst-0.15",
                    "spec_hash": style_dna.get("spec_hash", ""),
                    "archetype_id": style_dna.get("archetype_id", theme_family),
                    "creative_score": final_score,
                    "physics_pass_rate": krep["pass_rate_pct"],
                    "adversarial": bundle.get("adversarial_critique"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        _set_status_compat(set_compile_status, False, 5, 5, 100, "Typst Presentation Ready!", bundle["title"], job_id=job_id)
        return {
            "ok": True,
            "slug": resolved_slug,
            "title": bundle["title"],
            "summary": bundle["summary"],
            "narrative_thesis": bundle.get("narrative_thesis", ""),
            "theme_family": theme_family,
            "archetype_id": style_dna.get("archetype_id", theme_family),
            "spec_hash": style_dna.get("spec_hash", ""),
            "content_shape": style_dna.get("content_shape", "ARGUMENT"),
            "data_policy": style_dna.get("data_policy", "standard"),
            "evidence_mode": style_dna.get("evidence_mode", "HYBRID"),
            "slide_budget": slide_budget,
            "deck_url": f"/runs/{resolved_slug}/deck.html?v={ts_bust}",
            "pdf_url": f"/runs/{resolved_slug}/deck.pdf?v={ts_bust}",
            "slides_meta": slides_meta,
            "chapters": plan.get("chapters") or [],
            "skips": plan.get("skips") or [],
            "model": llm_resp.get("model", "llm"),
            "adversarial": bundle.get("adversarial_critique"),
            "seconds": round(time.time() - t_start, 1),
            "kernel": {
                "passed": krep["passed"],
                "passed_slides": krep["passed_slides"],
                "slide_count": krep["slide_count"],
                "violations": len(krep.get("violations") or []),
                "score": final_score,
            },
        }
    finally:
        _set_status_compat(set_compile_status, False, 0, 5, 0, "Idle", "", job_id=job_id)


SINGLE_SLIDE_EDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["layout_kind", "kicker", "title", "subtitle", "bullets", "formula_display", "formula_sub", "caption", "cards", "comparison"],
    "properties": {
        "layout_kind": {
            "type": "string",
            "enum": [
                "hero-cover",
                "chapter-opener",
                "editorial-split",
                "giant-metric",
                "bento-grid",
                "full-canvas-diagram",
                "theorem-or-insight",
                "comparison-matrix",
                "timeline-progression",
                "synthesis-closing",
            ],
        },
        "kicker": {"type": "string"},
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "bullets": {"type": "array", "items": {"type": "string"}},
        "formula_display": {"type": "string"},
        "formula_sub": {"type": "string"},
        "caption": {"type": "string"},
        "cards": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tag", "title", "body"],
                "properties": {
                    "tag": {"type": "string"},
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
            },
        },
        "comparison": {
            "type": "object",
            "additionalProperties": False,
            "required": ["columns", "winner_index", "rows"],
            "properties": {
                "columns": {"type": "array", "items": {"type": "string"}},
                "winner_index": {"type": "integer"},
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["criterion", "values"],
                        "properties": {
                            "criterion": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
            },
        },
    },
}


def rewrite_designer_slide_with_harness(run_dir: Path, slide_num: int, instruction: str) -> dict[str, Any]:
    """Edit one slide in an existing Typst or HTML Designer Deck via LLM Harness and re-verify."""
    from studio.typst_engine import (
        build_interactive_typst_html,
        build_typst_preamble,
        compile_single_typst_slide,
        export_typst_pdf,
        verify_typst_deck_visuals,
    )
    from studio.typst_harness import TYPST_SLIDE_REPAIR_SCHEMA, rewrite_figure_refs_in_typst

    bundle_path = run_dir / "bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    # Typst-native slide rewrite path
    if bundle.get("engine") == "typst-0.15" and bundle.get("typst_slides"):
        style_dna = json.loads((run_dir / "style_dna.json").read_text(encoding="utf-8"))
        t_slides = bundle["typst_slides"]
        idx = max(0, min(len(t_slides) - 1, int(slide_num) - 1))
        cur = t_slides[idx]
        world_files = bundle.get("world_files") or {}
        fig_paths = bundle.get("fig_paths") or {}
        valid_frames = bundle.get("valid_frames") or {}

        prompt = (
            f"Edit Slide #{idx + 1} in Typst presentation '{bundle.get('title')}'.\n"
            f"Available figures: {list(fig_paths.values())}\n"
            f"Available video frames: {['/' + v for v in valid_frames.values()]}\n"
            f"Current slide JSON:\n{json.dumps(cur, ensure_ascii=False, indent=2)}\n\n"
            f"User instruction: {instruction}\n\n"
            "Return updated `title`, `kicker`, `role`, `world`, `speaker_note`, and `typst_code` "
            "(must fit strictly on 1 page of `960pt x 540pt`, using Typst math `(a)/(b)`)."
        )
        res = query_claude_sdk_json(
            prompt=prompt,
            schema=TYPST_SLIDE_REPAIR_SCHEMA,
            system_prompt="You are a Principal Typst Keynote Designer editing one slide cleanly.",
            effort="medium",
            timeout_s=60.0,
        )["result"]

        wk = res.get("world") if res.get("world") in world_files else cur.get("world", "intro")
        pre = build_typst_preamble(style_dna, world_files.get(wk))
        new_code = rewrite_figure_refs_in_typst(str(res.get("typst_code") or ""), fig_paths, valid_frames)
        comp = compile_single_typst_slide(idx + 1, new_code, pre, run_dir)
        if not comp["ok"]:
            raise RuntimeError("; ".join(comp["errors"]))

        cur.update({
            "title": res.get("title") or cur["title"],
            "kicker": res.get("kicker") or cur.get("kicker", ""),
            "role": res.get("role") or cur.get("role", "typst-slide"),
            "layout_kind": res.get("role") or cur.get("role", "typst-slide"),
            "world": wk,
            "speaker_note": res.get("speaker_note") or cur.get("speaker_note", ""),
            "typst_code": comp["sanitized_body"],
        })
        t_slides[idx] = cur
        bundle["typst_slides"] = t_slides
        bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

        slides_info = []
        for s_i in range(len(t_slides)):
            s_obj = t_slides[s_i]
            svg_p = run_dir / "slides_svg" / f"slide_{s_i + 1:02d}.svg"
            typ_p = run_dir / "typst_src" / f"slide_{s_i + 1:02d}.typ"
            if not svg_p.is_file() or not typ_p.is_file():
                wk_i = s_obj.get("world") if s_obj.get("world") in world_files else "intro"
                compile_single_typst_slide(s_i + 1, s_obj.get("typst_code", ""), build_typst_preamble(style_dna, world_files.get(wk_i)), run_dir)
            slides_info.append({
                "svg_path": str(svg_p),
                "typ_path": str(typ_p),
                "speaker_note": s_obj.get("speaker_note", ""),
                "role": s_obj.get("role", "typst-slide"),
                "timestamp": s_obj.get("timestamp", "0:00"),
                "timestamp_s": s_obj.get("timestamp_s"),
                "provenance": s_obj.get("provenance"),
            })

        slug = run_dir.name
        build_interactive_typst_html(bundle["title"], slug, slides_info, style_dna, run_dir, run_dir / "deck.html")
        export_typst_pdf([Path(x["typ_path"]) for x in slides_info], run_dir, run_dir / "deck.pdf")
        krep = verify_typst_deck_visuals(
            run_dir / "deck.html",
            [x.get("typst_code", "") for x in t_slides],
            bundle_path=bundle_path,
            out_dir=run_dir,
            strict_grounding=False,
        )
        ts_v = int(time.time())
        return {
            "ok": True,
            "slide_num": idx + 1,
            "deck_url": f"/runs/{slug}/deck.html?v={ts_v}",
            "png_url": f"/runs/{slug}/slides_png/slide_{idx + 1:02d}.png?v={ts_v}",
            "title": cur["title"],
            "layout_kind": cur["layout_kind"],
            "kernel": {
                "passed": krep["passed"],
                "passed_slides": krep["passed_slides"],
                "slide_count": krep["slide_count"],
            },
        }

    from studio.cli import build_and_verify_with_repair
    slides_plan = bundle.get("slides_plan") or []
    idx = max(0, min(len(slides_plan) - 1, int(slide_num) - 1))
    cur = slides_plan[idx]

    prompt = (
        f"Current slide #{idx + 1} in presentation '{bundle.get('title')}':\n"
        f"{json.dumps(cur, ensure_ascii=False, indent=2)}\n\n"
        f"User instruction: {instruction}\n\n"
        "Return the updated slide fields keeping strict word limits (title <= 9 words, bullets <= 15 words each, "
        "zero hallucinated facts)."
    )
    res = query_claude_sdk_json(
        prompt=prompt,
        schema=SINGLE_SLIDE_EDIT_SCHEMA,
        system_prompt="You are a Principal Keynote Designer editing one slide cleanly while respecting layout constraints.",
        effort="medium",
        timeout_s=60.0,
    )["result"]

    for k in ("layout_kind", "kicker", "title", "subtitle", "bullets", "formula_display", "formula_sub", "caption"):
        if res.get(k) is not None:
            cur[k] = res[k]
    if res.get("cards"):
        cur["cards"] = res["cards"][:4]
    if res.get("comparison") and res["comparison"].get("rows"):
        cur["comparison"] = res["comparison"]
    slides_plan[idx] = cur
    bundle["slides_plan"] = slides_plan
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    krep = build_and_verify_with_repair(run_dir)
    slug = run_dir.name
    ts_v = int(time.time())
    return {
        "ok": True,
        "slide_num": idx + 1,
        "deck_url": f"/runs/{slug}/deck.html?v={ts_v}",
        "png_url": f"/runs/{slug}/slides_png/slide_{idx + 1:02d}.png?v={ts_v}",
        "title": cur["title"],
        "layout_kind": cur["layout_kind"],
        "kernel": {
            "passed": krep["passed"],
            "passed_slides": krep["passed_slides"],
            "slide_count": krep["slide_count"],
        },
    }


def author_narrative_deck_with_claude_sdk(run_dir: Path) -> dict[str, Any]:
    """Synthesize a genuine narrative presentation from `raw_bundle.json` (CLI / batch entrypoint)."""
    raw = json.loads((run_dir / "raw_bundle.json").read_text(encoding="utf-8"))
    pkg_equiv = {
        "video": {"name": raw.get("video_name") or run_dir.name, "duration_s": float(raw.get("duration_s") or 600.0)},
        "transcript": raw.get("transcript") or [],
        "skips": [],
        "chapters": [
            {
                "nr": 1,
                "title": "Source Frames",
                "start_s": 0.0,
                "end_s": float(raw.get("duration_s") or 600.0),
                "ideas": [
                    {
                        "id": f"f{f.get('index', i + 1):02d}",
                        "triage": "KEEP_HERO",
                        "ocr_text": f.get("ocr_text") or "",
                        "frame_t_s": float(f.get("time_s") or 0.0),
                    }
                    for i, f in enumerate(raw.get("frames") or [])
                ],
            }
        ],
    }
    fb64: dict[str, str] = {}
    for i, f in enumerate(raw.get("frames") or []):
        fp = run_dir / str(f.get("path") or "")
        if fp.is_file():
            fb64[f"f{f.get('index', i + 1):02d}"] = base64.b64encode(fp.read_bytes()).decode("ascii")
    return compile_cadru_package_with_harness(pkg_equiv, fb64, runs_root=run_dir.parent, slug=run_dir.name)
