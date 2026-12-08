"""Unified Cost-Aware Decision Model, Tiered Cascade Router & Multi-Provider Engine.

Supports:
1. 4-Tier Cost-Aware Decision Routing (`DecisionRouter`, `route_task`):
   - `TIER_0_LOCAL` ($0.00): WebGPU CLIP triage, e5-small TextTiling, Apple Vision OCR,
     Apple Neural Engine ASR, OKLab k-means, Headless Chrome / Playwright Physics Kernel.
   - `TIER_1_DECISION_LITE` (~$0.08–$0.25 / 1M tok): Gemini Flash-Lite / Decisions / Claude Haiku
     for binary/categorical routing, layout selection, bullet tightening, 1-param CSS repair.
   - `TIER_2_BALANCED` (~$0.50–$3.00 / 1M tok): Gemini Flash / Claude Sonnet for standard
     slide composition (`bento-grid`, `editorial-split`), Vega-Lite specs, section summaries.
   - `TIER_3_FRONTIER` (~$10.00–$15.00 / 1M tok): Gemini Pro-Carbon / Claude Opus reserved strictly
     (~15–20% of LLM calls) for Global Art Direction, Hero/Chapter covers, Penrose/Typst math diagrams,
     and escalated multi-violation surgical repairs.
2. Cascade Escalation (`execute_with_cascade`): starts at the routed cheap tier and only escalates
   to `TIER_2_BALANCED` or `TIER_3_FRONTIER` when validation / Physics Kernel checks fail.
3. Cost & Token Telemetry (`simulate_or_summarize_cost_ledger`): exact tier call breakdown,
   token & USD estimates vs an All-Frontier Naive Baseline, and `cost_reduction_pct` (70%–85% savings).
4. Live Multi-Provider Backends:
   - Claude Code CLI (`/Users/mihai/.local/bin/claude -p ... --output-format json`) + fast non-hanging OAuth probe
   - Anthropic Python SDK (`anthropic`) via `ANTHROPIC_API_KEY`
   - Google GenAI Python SDK (`google.genai`) via `GEMINI_API_KEY` / `GOOGLE_API_KEY`
   - Graceful deterministic studio fallback (`get_provider_status()`)
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_CLAUDE_BIN = Path("/Users/mihai/.local/bin/claude")
DEFAULT_ANTHROPIC_MODEL = os.environ.get("STUDIO_ANTHROPIC_MODEL", "claude-sonnet-5-5")
DEFAULT_GOOGLE_MODEL = os.environ.get("STUDIO_GOOGLE_MODEL", "gemini-2.5-pro")
DEFAULT_OUTPUT_LANGUAGE = "English"
DEFAULT_ENGLISH_SYSTEM_PROMPT = (
    "You are a Video-to-Deck Studio AI assistant. Always respond strictly in clear, concise English."
)

TIER_0_LOCAL = "TIER_0_LOCAL"
TIER_1_DECISION_LITE = "TIER_1_DECISION_LITE"
TIER_2_BALANCED = "TIER_2_BALANCED"
TIER_3_FRONTIER = "TIER_3_FRONTIER"

TIER_ORDER = [
    TIER_0_LOCAL,
    TIER_1_DECISION_LITE,
    TIER_2_BALANCED,
    TIER_3_FRONTIER,
]

TIER_CATALOG: dict[str, dict[str, Any]] = {
    TIER_0_LOCAL: {
        "index": 0,
        "label": "Tier 0 · Local On-Device / Deterministic ($0.00)",
        "input_usd_per_1m": 0.0,
        "output_usd_per_1m": 0.0,
        "blended_usd_per_1m": 0.0,
        "models": {
            "local": "apple-vision-ocr + ane-asr + clip-webgpu + e5-small + oklab-kmeans + physics-kernel",
            "claude_cli": None,
            "anthropic": None,
            "google": None,
        },
        "typical_use": (
            "WebGPU CLIP frame triage, e5-small TextTiling, Apple Vision OCR, "
            "Apple Neural Engine ASR, OKLab k-means palette, Physics Kernel verification"
        ),
    },
    TIER_1_DECISION_LITE: {
        "index": 1,
        "label": "Tier 1 · Decision-Lite (~$0.08–$0.25 / 1M tok)",
        "input_usd_per_1m": 0.10,
        "output_usd_per_1m": 0.25,
        "blended_usd_per_1m": 0.15,
        "models": {
            "claude_cli": "haiku",
            "anthropic": "claude-haiku-4-5-20251001",
            "google": "gemini-2.5-flash-lite",
        },
        "typical_use": (
            "Class 1 vs Class 2 style routing, slide layout selection, "
            "short headline/bullet tightening, single-parameter CSS overflow repair"
        ),
    },
    TIER_2_BALANCED: {
        "index": 2,
        "label": "Tier 2 · Balanced Workhorse (~$0.50–$3.00 / 1M tok)",
        "input_usd_per_1m": 1.00,
        "output_usd_per_1m": 3.00,
        "blended_usd_per_1m": 1.60,
        "models": {
            "claude_cli": "sonnet",
            "anthropic": "claude-sonnet-5-5",
            "google": "gemini-2.5-flash",
        },
        "typical_use": (
            "Standard slide composition (bento-grid, editorial-split), "
            "Vega-Lite 6.5 JSON chart specs, chapter & section synthesis"
        ),
    },
    TIER_3_FRONTIER: {
        "index": 3,
        "label": "Tier 3 · Frontier Art & Math (~$10.00–$15.00 / 1M tok)",
        "input_usd_per_1m": 10.00,
        "output_usd_per_1m": 15.00,
        "blended_usd_per_1m": 11.50,
        "models": {
            "claude_cli": "opus",
            "anthropic": "claude-opus-5-5",
            "google": "gemini-2.5-pro",
        },
        "typical_use": (
            "Global Art Direction, Hero Cover & Chapter Openers, "
            "Penrose 3.3 / Typst 0.15 mathematical diagrams, multi-violation surgical repairs"
        ),
    },
}

# Baseline task profiles: (base_complexity, default_tier, est_input_toks, est_output_toks, description)
TASK_PROFILES: dict[str, tuple[float, str, int, int, str]] = {
    # Tier 0: Local deterministic & on-device silicon
    "ane_asr": (0.02, TIER_0_LOCAL, 0, 0, "Apple Neural Engine speech-to-text transcription"),
    "vision_ocr": (0.04, TIER_0_LOCAL, 0, 0, "Apple Vision framework slide/frame OCR"),
    "clip_frame_triage": (0.06, TIER_0_LOCAL, 0, 0, "WebGPU CLIP visual-semantic frame triage"),
    "texttiling_segmentation": (0.05, TIER_0_LOCAL, 0, 0, "e5-small semantic TextTiling topic boundaries"),
    "oklab_palette_kmeans": (0.05, TIER_0_LOCAL, 0, 0, "OKLab perceptual k-means Style DNA extraction"),
    "physics_kernel_audit": (0.08, TIER_0_LOCAL, 0, 0, "Headless Chrome / Playwright DOM bounding-box & WCAG audit"),

    # Tier 1: Fast categorical / micro-edit decisions over transcript/DOM windows
    "style_class_routing": (0.18, TIER_1_DECISION_LITE, 1800, 140, "Binary Class 1 (Native) vs Class 2 (Synthesized) style decision"),
    "sponsor_skip_detection": (0.16, TIER_1_DECISION_LITE, 2600, 160, "Full-transcript sponsor/outro segment skip classification"),
    "slide_layout_selection": (0.22, TIER_1_DECISION_LITE, 1250, 120, "Categorical slide archetype selection per section"),
    "bullet_tightening": (0.24, TIER_1_DECISION_LITE, 950, 160, "Headline & <=28-word slide density tightening"),
    "css_single_param_repair": (0.28, TIER_1_DECISION_LITE, 850, 150, "Single-parameter CSS overflow/spacing micro-repair"),

    # Tier 2: Balanced multimodal / structured authoring
    "section_summary": (0.46, TIER_2_BALANCED, 2400, 420, "Structured chapter & section takeaway synthesis"),
    "bento_grid_slide": (0.52, TIER_2_BALANCED, 1550, 480, "Standard bento-grid slide composition"),
    "editorial_split_slide": (0.50, TIER_2_BALANCED, 1500, 450, "Standard editorial-split slide composition"),
    "slide_composition": (0.52, TIER_2_BALANCED, 1500, 470, "Standard content slide HTML/CSS composition"),
    "vega_lite_spec": (0.58, TIER_2_BALANCED, 1350, 520, "Vega-Lite 6.5 declarative data visualization spec"),

    # Tier 3: High-leverage Frontier tasks (~15-20% of LLM calls)
    "global_art_direction": (0.88, TIER_3_FRONTIER, 1800, 650, "Global deck art direction, typography & motif system"),
    "hero_cover_slide": (0.86, TIER_3_FRONTIER, 1400, 560, "Bespoke Hero Cover visual composition"),
    "chapter_opener_slide": (0.80, TIER_3_FRONTIER, 1150, 440, "High-impact Chapter Opener composition"),
    "penrose_diagram": (0.92, TIER_3_FRONTIER, 1450, 620, "Penrose 3.3 Substance/Style/Domain constraint diagram"),
    "typst_math_diagram": (0.89, TIER_3_FRONTIER, 1300, 520, "Typst 0.15 mathematical theorem & equation vector block"),
    "multi_violation_surgical_repair": (0.90, TIER_3_FRONTIER, 1600, 580, "Escalated multi-violation layout & geometry surgical repair"),
}


class LLMRouterError(RuntimeError):
    """Base error raised by the multi-model router."""


class LLMProviderUnavailableError(LLMRouterError):
    """Raised when no live LLM provider is authenticated and no fallback was supplied."""

    def __init__(self, message: str, status: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status or {}


def _resolve_claude_binary() -> Path | None:
    env_bin = os.environ.get("CLAUDE_CLI_PATH")
    candidates: list[Path] = []
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(DEFAULT_CLAUDE_BIN)
    which_bin = shutil.which("claude")
    if which_bin:
        candidates.append(Path(which_bin))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\r", "", text or "")


def estimate_cost_usd(tier: str, input_tokens: int, output_tokens: int) -> float:
    """Compute exact USD cost for a call at a given tier."""
    meta = TIER_CATALOG[tier]
    cost = (input_tokens / 1_000_000.0) * meta["input_usd_per_1m"] + (
        output_tokens / 1_000_000.0
    ) * meta["output_usd_per_1m"]
    return round(cost, 6)


def extract_json_payload(text: str) -> Any:
    """Extract a parsed JSON object or array from raw LLM output (fenced or plain)."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty text cannot be parsed as JSON")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            pass

    for pattern in (r"(\{[\s\S]*\})", r"(\[[\s\S]*\])"):
        m = re.search(pattern, cleaned)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Could not locate valid JSON payload in response: {cleaned[:240]!r}")


def check_claude_cli(timeout_s: float = 3.0) -> dict[str, Any]:
    """Fast, non-hanging status probe for Claude Code CLI binary and OAuth session."""
    t0 = time.perf_counter()
    bin_path = _resolve_claude_binary()
    if bin_path is None:
        return {
            "provider": "claude_cli",
            "installed": False,
            "binary_path": None,
            "version": None,
            "raw_version": None,
            "oauth_active": False,
            "auth_method": "none",
            "api_key_fallback": False,
            "needs_login": False,
            "ready": False,
            "status": "not_installed",
            "login_hint": "Install Claude Code CLI or set ANTHROPIC_API_KEY / GEMINI_API_KEY",
            "label": "Claude Code CLI (not installed)",
            "probe_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    raw_version = None
    version = None
    try:
        ver_proc = subprocess.run(
            [str(bin_path), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out_str = _strip_ansi(ver_proc.stdout or ver_proc.stderr).strip()
        raw_version = out_str.splitlines()[0] if out_str else ""
        m = re.search(r"(\d+\.\d+\.\d+)", raw_version)
        version = m.group(1) if m else (raw_version or "unknown")
    except subprocess.TimeoutExpired:
        return {
            "provider": "claude_cli",
            "installed": True,
            "binary_path": str(bin_path),
            "version": None,
            "raw_version": None,
            "oauth_active": False,
            "auth_method": "unknown",
            "api_key_fallback": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "needs_login": True,
            "ready": False,
            "status": "probe_timeout",
            "login_hint": "Claude CLI version probe timed out; check `claude auth status`",
            "label": "Claude Code CLI (probe timeout)",
            "probe_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {
            "provider": "claude_cli",
            "installed": True,
            "binary_path": str(bin_path),
            "version": None,
            "raw_version": None,
            "oauth_active": False,
            "auth_method": "unknown",
            "api_key_fallback": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "needs_login": True,
            "ready": False,
            "status": "error",
            "error": str(exc),
            "login_hint": "Verify Claude Code CLI permissions and run `claude login`",
            "label": "Claude Code CLI (probe error)",
            "probe_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    auth_data: dict[str, Any] = {}
    auth_probe_error: str | None = None
    try:
        auth_proc = subprocess.run(
            [str(bin_path), "auth", "status", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = _strip_ansi((auth_proc.stdout or "") + "\n" + (auth_proc.stderr or ""))
        m_json = re.search(r"\{[\s\S]*?\}", combined)
        if m_json:
            auth_data = json.loads(m_json.group(0))
        elif auth_proc.returncode != 0:
            auth_probe_error = combined.strip()[:240]
    except subprocess.TimeoutExpired:
        auth_probe_error = "auth status timed out"
    except Exception as exc:
        auth_probe_error = str(exc)

    oauth_active = bool(auth_data.get("loggedIn", False))
    auth_method = str(auth_data.get("authMethod", "none"))
    api_key_fallback = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    ready = oauth_active or api_key_fallback
    needs_login = not ready

    ver_tag = f"v{version}" if version else "installed"
    if oauth_active:
        status = "ready"
        login_hint = ""
        label = f"Claude Code CLI {ver_tag} (OAuth active · {auth_method})"
    elif api_key_fallback:
        status = "ready_api_key"
        login_hint = ""
        label = f"Claude Code CLI {ver_tag} (active via ANTHROPIC_API_KEY)"
    else:
        status = "needs_login"
        login_hint = "Run `claude login` (or `claude auth login`) in terminal to refresh OAuth session"
        label = f"Claude Code CLI {ver_tag} (OAuth inactive — run `claude login`)"

    result: dict[str, Any] = {
        "provider": "claude_cli",
        "installed": True,
        "binary_path": str(bin_path),
        "version": version,
        "raw_version": raw_version,
        "oauth_active": oauth_active,
        "auth_method": auth_method,
        "api_provider": auth_data.get("apiProvider", "firstParty"),
        "api_key_fallback": api_key_fallback,
        "needs_login": needs_login,
        "ready": ready,
        "status": status,
        "login_hint": login_hint,
        "label": label,
        "probe_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
    if auth_probe_error:
        result["auth_probe_note"] = auth_probe_error
    return result


def check_anthropic_sdk() -> dict[str, Any]:
    """Check Anthropic Python SDK installation and ANTHROPIC_API_KEY presence."""
    spec = importlib.util.find_spec("anthropic")
    sdk_installed = spec is not None
    version = None
    if sdk_installed:
        try:
            import anthropic  # type: ignore
            version = getattr(anthropic, "__version__", None)
        except Exception:
            sdk_installed = False

    api_key_set = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    ready = sdk_installed and api_key_set
    if ready:
        status = "ready"
        label = f"Anthropic SDK v{version or '?'} ({DEFAULT_ANTHROPIC_MODEL})"
    elif not sdk_installed:
        status = "sdk_missing"
        label = "Anthropic SDK (package not installed)"
    else:
        status = "missing_api_key"
        label = f"Anthropic SDK v{version or '?'} (set ANTHROPIC_API_KEY)"

    return {
        "provider": "anthropic",
        "sdk_installed": sdk_installed,
        "version": version,
        "api_key_set": api_key_set,
        "env_var": "ANTHROPIC_API_KEY",
        "default_model": DEFAULT_ANTHROPIC_MODEL,
        "ready": ready,
        "status": status,
        "label": label,
    }


def check_google_sdk() -> dict[str, Any]:
    """Check Google GenAI Python SDK (`google.genai`) and GEMINI_API_KEY / GOOGLE_API_KEY."""
    sdk_installed = False
    version = None
    try:
        spec = importlib.util.find_spec("google.genai")
        sdk_installed = spec is not None
        if sdk_installed:
            from google import genai  # type: ignore
            version = getattr(genai, "__version__", None)
    except Exception:
        sdk_installed = False

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    google_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    api_key_set = bool(gemini_key or google_key)
    active_env = "GEMINI_API_KEY" if gemini_key else ("GOOGLE_API_KEY" if google_key else "GEMINI_API_KEY")
    ready = sdk_installed and api_key_set

    if ready:
        status = "ready"
        label = f"Google GenAI SDK ({DEFAULT_GOOGLE_MODEL} via {active_env})"
    elif not sdk_installed:
        status = "sdk_missing"
        label = "Google GenAI SDK (package not installed)"
    else:
        status = "missing_api_key"
        label = "Google GenAI SDK (set GEMINI_API_KEY or GOOGLE_API_KEY)"

    return {
        "provider": "google",
        "sdk_installed": sdk_installed,
        "version": version,
        "api_key_set": api_key_set,
        "env_var": active_env,
        "default_model": DEFAULT_GOOGLE_MODEL,
        "ready": ready,
        "status": status,
        "label": label,
    }


def get_provider_status() -> dict[str, Any]:
    """Return live structured multi-model & decision-tier status for Studio UI and server."""
    claude_info = check_claude_cli()
    anthropic_info = check_anthropic_sdk()
    google_info = check_google_sdk()

    if claude_info["ready"]:
        active = "claude_cli"
        ui_badge = f"Claude CLI v{claude_info['version'] or '?'} · 4-Tier Cascade"
        ui_detail = claude_info["label"]
    elif anthropic_info["ready"]:
        active = "anthropic"
        ui_badge = f"Anthropic ({anthropic_info['default_model']}) · 4-Tier Cascade"
        ui_detail = anthropic_info["label"]
    elif google_info["ready"]:
        active = "google"
        ui_badge = f"Google GenAI ({google_info['default_model']}) · 4-Tier Cascade"
        ui_detail = google_info["label"]
    else:
        active = "offline_deterministic"
        if claude_info["installed"] and claude_info["needs_login"]:
            ui_badge = f"Offline Studio Compiler · Claude CLI v{claude_info['version']} (run `claude login`)"
            ui_detail = (
                f"{claude_info['label']}. Deterministic compiler + Tier 0 local engines active; "
                f"run `claude login` or export ANTHROPIC_API_KEY / GEMINI_API_KEY for live Tier 1–3 synthesis."
            )
        else:
            ui_badge = "Offline Deterministic Compiler (Tier 0 Active)"
            ui_detail = "No live cloud LLM credentials active; using deterministic studio compiler."

    return {
        "active_provider": active,
        "live_available": active != "offline_deterministic",
        "output_language": DEFAULT_OUTPUT_LANGUAGE,
        "router_architecture": "DecisionRouter-4Tier-Cascade",
        "ui_badge": ui_badge,
        "ui_detail": ui_detail,
        "claude_cli": claude_info,
        "anthropic": anthropic_info,
        "google": google_info,
        "providers": {
            "claude_cli": claude_info,
            "anthropic": anthropic_info,
            "google": google_info,
        },
        "tiers": TIER_CATALOG,
        "priority_order": ["claude_cli", "anthropic", "google", "offline_deterministic"],
    }


def route_task(task_kind: str, payload_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score task complexity in [0.0, 1.0] and route across the 4 cost tiers."""
    stats = payload_stats or {}
    norm_kind = (task_kind or "slide_composition").strip().lower().replace("-", "_")

    if norm_kind in TASK_PROFILES:
        base_score, base_tier, est_in, est_out, desc = TASK_PROFILES[norm_kind]
    elif any(k in norm_kind for k in ("ocr", "asr", "clip", "triage", "kmeans", "texttiling", "kernel")):
        base_score, base_tier, est_in, est_out, desc = (0.05, TIER_0_LOCAL, 0, 0, f"Local deterministic task ({task_kind})")
    elif any(k in norm_kind for k in ("select", "route", "tighten", "classify", "skip", "micro")):
        base_score, base_tier, est_in, est_out, desc = (0.22, TIER_1_DECISION_LITE, 550, 140, f"Fast categorical decision ({task_kind})")
    elif any(k in norm_kind for k in ("hero", "opener", "art_direction", "penrose", "typst", "theorem", "surgical")):
        base_score, base_tier, est_in, est_out, desc = (0.86, TIER_3_FRONTIER, 2200, 820, f"High-leverage frontier synthesis ({task_kind})")
    else:
        base_score, base_tier, est_in, est_out, desc = (0.52, TIER_2_BALANCED, 1450, 500, f"Balanced structured synthesis ({task_kind})")

    # Feature-driven complexity adjustments from payload_stats
    score = base_score
    reasons: list[str] = [desc]

    if base_tier != TIER_0_LOCAL:
        violations = int(stats.get("violation_count", 0) or 0)
        attempt = int(stats.get("attempt", 0) or stats.get("retry_count", 0) or 0)
        math_density = float(stats.get("math_density", 0.0) or 0.0)
        token_count = int(stats.get("token_count", 0) or stats.get("input_tokens", 0) or 0)
        is_hero = bool(stats.get("is_hero") or stats.get("layout_kind") in ("hero-cover", "chapter-opener"))
        diagram_engine = str(stats.get("diagram_engine", "")).lower()

        if violations >= 3:
            score += 0.42
            reasons.append(f"multi-violation repair ({violations} violations)")
        elif violations == 2:
            score += 0.22
            reasons.append("2-violation layout repair")
        elif violations == 1 and base_score < 0.30:
            reasons.append("single-parameter repair kept at Decision-Lite")

        if attempt >= 2:
            score += 0.35
            reasons.append(f"cascade retry #{attempt}")
        elif attempt == 1:
            score += 0.20
            reasons.append("cascade retry #1")

        if math_density >= 0.5 or diagram_engine in ("penrose", "typst"):
            score = max(score, 0.84)
            reasons.append("formal math / constraint geometry")

        if is_hero:
            score = max(score, 0.82)
            reasons.append("high-visibility hero/chapter slide")

        if token_count > 4000:
            score += 0.10
            reasons.append(f"large context ({token_count} tok)")

    score = round(min(1.0, max(0.0, score)), 3)

    if base_tier == TIER_0_LOCAL and int(stats.get("attempt", 0) or 0) == 0:
        chosen_tier = TIER_0_LOCAL
    elif score < 0.12:
        chosen_tier = TIER_0_LOCAL
    elif score < 0.38:
        chosen_tier = TIER_1_DECISION_LITE
    elif score < 0.75:
        chosen_tier = TIER_2_BALANCED
    else:
        chosen_tier = TIER_3_FRONTIER

    tier_meta = TIER_CATALOG[chosen_tier]
    tier_idx = tier_meta["index"]
    escalation_path = TIER_ORDER[tier_idx:] if chosen_tier != TIER_0_LOCAL else [TIER_0_LOCAL]

    in_toks = int(stats.get("input_tokens", est_in) or est_in)
    out_toks = int(stats.get("output_tokens", est_out) or est_out)
    est_cost = estimate_cost_usd(chosen_tier, in_toks, out_toks)
    frontier_cost = estimate_cost_usd(TIER_3_FRONTIER, in_toks, out_toks) if chosen_tier != TIER_0_LOCAL else 0.0

    return {
        "task_kind": task_kind,
        "normalized_kind": norm_kind,
        "complexity_score": score,
        "tier": chosen_tier,
        "tier_index": tier_idx,
        "tier_label": tier_meta["label"],
        "models": tier_meta["models"],
        "pricing_per_1m_usd": {
            "input": tier_meta["input_usd_per_1m"],
            "output": tier_meta["output_usd_per_1m"],
            "blended": tier_meta["blended_usd_per_1m"],
        },
        "estimated_tokens": {"input": in_toks, "output": out_toks, "total": in_toks + out_toks},
        "estimated_cost_usd": est_cost,
        "naive_frontier_cost_usd": frontier_cost,
        "escalation_path": escalation_path,
        "rationale": "; ".join(reasons),
    }


def call_claude_cli(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Execute a non-interactive completion through Claude Code CLI (`-p ... --output-format json`)."""
    probe = check_claude_cli()
    if not probe["installed"] or not probe["binary_path"]:
        raise LLMProviderUnavailableError("Claude Code CLI binary not found", status=probe)
    if not probe["ready"]:
        raise LLMProviderUnavailableError(
            f"Claude Code CLI is not authenticated: {probe['login_hint']}",
            status=probe,
        )

    cmd = [
        probe["binary_path"],
        "-p",
        prompt,
        "--output-format",
        "json",
        "--tools",
        "",
        "--setting-sources",
        "",
        "--strict-mcp-config",
    ]
    if system_prompt:
        cmd.extend(["--system-prompt", system_prompt])
    if model:
        cmd.extend(["--model", model])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    stdout = _strip_ansi(proc.stdout or "").strip()
    stderr = _strip_ansi(proc.stderr or "").strip()

    if proc.returncode != 0:
        raise LLMRouterError(
            f"Claude Code CLI exited with code {proc.returncode}: {(stderr or stdout)[-600:]}"
        )

    envelope = extract_json_payload(stdout)
    if isinstance(envelope, dict):
        if envelope.get("is_error"):
            raise LLMRouterError(f"Claude Code CLI returned error: {envelope.get('result') or envelope}")
        text = str(envelope.get("result", ""))
        return {
            "provider": "claude_cli",
            "model": envelope.get("model") or model or "claude-code-default",
            "text": text,
            "latency_ms": elapsed_ms,
            "raw": envelope,
        }
    return {
        "provider": "claude_cli",
        "model": model or "claude-code-default",
        "text": str(envelope),
        "latency_ms": elapsed_ms,
        "raw": envelope,
    }


def call_anthropic(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Execute a completion using the Anthropic Python SDK."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise LLMProviderUnavailableError("ANTHROPIC_API_KEY is not set")
    import anthropic  # type: ignore

    chosen_model = model or DEFAULT_ANTHROPIC_MODEL
    client = anthropic.Anthropic(api_key=api_key, timeout=max(5.0, float(timeout_s)))
    kwargs: dict[str, Any] = {
        "model": chosen_model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    t0 = time.perf_counter()
    resp = client.messages.create(**kwargs)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    parts = [getattr(block, "text", "") for block in getattr(resp, "content", []) if getattr(block, "type", "") == "text"]
    text = "\n".join(p for p in parts if p).strip()
    return {
        "provider": "anthropic",
        "model": getattr(resp, "model", chosen_model),
        "text": text,
        "latency_ms": elapsed_ms,
        "usage": {
            "input_tokens": getattr(getattr(resp, "usage", None), "input_tokens", None),
            "output_tokens": getattr(getattr(resp, "usage", None), "output_tokens", None),
        },
    }


def call_google(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    json_mode: bool = False,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Execute a completion using the Google GenAI Python SDK (`google.genai`)."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise LLMProviderUnavailableError("Neither GEMINI_API_KEY nor GOOGLE_API_KEY is set")

    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    chosen_model = model or DEFAULT_GOOGLE_MODEL
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(max(5.0, float(timeout_s)) * 1000)),
        )
    except Exception:
        client = genai.Client(api_key=api_key)
    cfg_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if system_prompt:
        cfg_kwargs["system_instruction"] = system_prompt
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"

    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=chosen_model,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "provider": "google",
        "model": chosen_model,
        "text": (getattr(resp, "text", None) or "").strip(),
        "latency_ms": elapsed_ms,
    }


class LLMRouter:
    """Unified multi-provider router with tier-aware model selection and fallback."""

    def __init__(self, preferred_provider: str | None = None):
        self.preferred_provider = preferred_provider

    def status(self) -> dict[str, Any]:
        return get_provider_status()

    def _ordered_candidates(self, status_snapshot: dict[str, Any], preferred: str | None = None) -> list[str]:
        order = ["claude_cli", "anthropic", "google"]
        pref = preferred or self.preferred_provider
        if pref in order:
            order = [pref] + [p for p in order if p != pref]
        return [p for p in order if status_snapshot["providers"][p]["ready"]]

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        preferred: str | None = None,
        model: str | None = None,
        tier: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        timeout_s: float = 90.0,
        json_mode: bool = False,
        fallback_fn: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        st = self.status()
        candidates = self._ordered_candidates(st, preferred=preferred)
        errors: list[str] = []
        tier_models = TIER_CATALOG.get(tier or "", {}).get("models", {})
        effective_system_prompt = system_prompt.strip() if (system_prompt and system_prompt.strip()) else DEFAULT_ENGLISH_SYSTEM_PROMPT

        for prov in candidates:
            chosen_model = model or tier_models.get(prov)
            try:
                if prov == "claude_cli":
                    res = call_claude_cli(prompt, system_prompt=effective_system_prompt, model=chosen_model, timeout_s=timeout_s)
                    res["tier"] = tier
                    return res
                if prov == "anthropic":
                    res = call_anthropic(
                        prompt,
                        system_prompt=effective_system_prompt,
                        model=chosen_model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout_s=timeout_s,
                    )
                    res["tier"] = tier
                    return res
                if prov == "google":
                    res = call_google(
                        prompt,
                        system_prompt=effective_system_prompt,
                        model=chosen_model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        json_mode=json_mode,
                        timeout_s=timeout_s,
                    )
                    res["tier"] = tier
                    return res
            except Exception as exc:
                errors.append(f"{prov}: {exc}")

        if fallback_fn is not None:
            t0 = time.perf_counter()
            fb_out = fallback_fn()
            text = fb_out if isinstance(fb_out, str) else json.dumps(fb_out, ensure_ascii=False)
            return {
                "provider": "offline_deterministic",
                "model": tier_models.get("google") or "deterministic-fallback",
                "tier": tier or TIER_0_LOCAL,
                "text": text,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                "fallback_used": True,
                "provider_errors": errors,
                "status": st,
            }

        detail = "; ".join(errors) if errors else st["ui_detail"]
        raise LLMProviderUnavailableError(f"No live LLM provider available ({detail})", status=st)

    def complete_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        preferred: str | None = None,
        fallback_fn: Callable[[], Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        res = self.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            preferred=preferred,
            json_mode=True,
            fallback_fn=fallback_fn,
            **kwargs,
        )
        res["data"] = extract_json_payload(res["text"])
        return res


class DecisionRouter(LLMRouter):
    """Cost-Aware Decision Model & 4-Tier Cascade Router with telemetry ledger."""

    def __init__(self, preferred_provider: str | None = None):
        super().__init__(preferred_provider=preferred_provider)
        self.ledger: list[dict[str, Any]] = []

    def route_task(self, task_kind: str, payload_stats: dict[str, Any] | None = None) -> dict[str, Any]:
        return route_task(task_kind=task_kind, payload_stats=payload_stats)

    def execute_with_cascade(
        self,
        task_kind: str,
        prompt: str = "",
        payload_stats: dict[str, Any] | None = None,
        validator_fn: Callable[[dict[str, Any]], tuple[bool, list[str]] | bool] | None = None,
        tier_executors: dict[str, Callable[[str, dict[str, Any]], Any]] | None = None,
        fallback_fn: Callable[..., Any] | None = None,
        max_tier: str = TIER_3_FRONTIER,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Execute at the routed cheap tier and escalate up to `max_tier` only if validation fails."""
        stats = dict(payload_stats or {})
        decision = self.route_task(task_kind, stats)
        start_idx = decision["tier_index"]
        max_idx = TIER_CATALOG.get(max_tier, TIER_CATALOG[TIER_3_FRONTIER])["index"]

        if decision["tier"] == TIER_0_LOCAL:
            candidate_tiers = [TIER_0_LOCAL]
        else:
            candidate_tiers = [t for t in TIER_ORDER if start_idx <= TIER_CATALOG[t]["index"] <= max_idx]
            if not candidate_tiers:
                candidate_tiers = [decision["tier"]]

        attempts: list[dict[str, Any]] = []
        prior_violations: list[str] = []
        final_response: dict[str, Any] | None = None
        passed = False

        for step_num, current_tier in enumerate(candidate_tiers):
            active_prompt = prompt
            if prior_violations:
                active_prompt = (
                    f"{prompt}\n\n[ESCALATED REPAIR FROM {candidate_tiers[step_num - 1]}]\n"
                    f"Fix these exact Physics Kernel / compiler violations:\n- "
                    + "\n- ".join(prior_violations)
                )

            t0 = time.perf_counter()
            if tier_executors and current_tier in tier_executors:
                raw_out = tier_executors[current_tier](active_prompt, {"tier": current_tier, "attempt": step_num, "violations": prior_violations})
                text_out = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
                resp = {
                    "provider": "tier_executor",
                    "model": TIER_CATALOG[current_tier]["models"].get("google") or "local",
                    "tier": current_tier,
                    "text": text_out,
                    "output": raw_out,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            elif current_tier == TIER_0_LOCAL:
                raw_out = fallback_fn() if fallback_fn is not None else {"ok": True, "tier": TIER_0_LOCAL}
                text_out = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
                resp = {
                    "provider": "local_silicon",
                    "model": TIER_CATALOG[TIER_0_LOCAL]["models"]["local"],
                    "tier": TIER_0_LOCAL,
                    "text": text_out,
                    "output": raw_out,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            else:
                fb_callable: Callable[[], Any] | None = None
                if fallback_fn is not None:
                    def _invoke_fb(t: str = current_tier, s: int = step_num, v: list[str] = list(prior_violations)) -> Any:
                        try:
                            return fallback_fn(t, s, v)
                        except TypeError:
                            return fallback_fn()
                    fb_callable = _invoke_fb

                resp = self.complete(
                    prompt=active_prompt,
                    system_prompt=system_prompt,
                    tier=current_tier,
                    fallback_fn=fb_callable,
                )

            in_tok = decision["estimated_tokens"]["input"] + (180 * step_num)
            out_tok = decision["estimated_tokens"]["output"]
            usage = resp.get("usage") or {}
            if usage.get("input_tokens"):
                in_tok = int(usage["input_tokens"])
            if usage.get("output_tokens"):
                out_tok = int(usage["output_tokens"])

            step_cost = estimate_cost_usd(current_tier, in_tok, out_tok)

            if validator_fn is not None:
                val_res = validator_fn(resp)
                if isinstance(val_res, tuple):
                    step_ok, step_violations = bool(val_res[0]), list(val_res[1])
                else:
                    step_ok = bool(val_res)
                    step_violations = [] if step_ok else ["validation_failed"]
            else:
                step_ok, step_violations = True, []

            attempt_record = {
                "attempt_index": step_num,
                "tier": current_tier,
                "model": resp.get("model"),
                "provider": resp.get("provider"),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": step_cost,
                "latency_ms": resp.get("latency_ms", 0.0),
                "passed": step_ok,
                "violations": step_violations,
            }
            attempts.append(attempt_record)
            self.ledger.append({"task_kind": task_kind, **attempt_record})
            final_response = resp

            if step_ok:
                passed = True
                break
            prior_violations = step_violations

        total_cost = round(sum(a["cost_usd"] for a in attempts), 6)
        total_in = sum(a["input_tokens"] for a in attempts)
        total_out = sum(a["output_tokens"] for a in attempts)
        naive_frontier_cost = (
            estimate_cost_usd(TIER_3_FRONTIER, attempts[0]["input_tokens"], attempts[0]["output_tokens"])
            if decision["tier"] != TIER_0_LOCAL
            else 0.0
        )

        return {
            "passed": passed,
            "task_kind": task_kind,
            "initial_tier": decision["tier"],
            "final_tier": attempts[-1]["tier"],
            "escalated": len(attempts) > 1,
            "escalation_count": len(attempts) - 1,
            "complexity_score": decision["complexity_score"],
            "total_cost_usd": total_cost,
            "naive_frontier_cost_usd": naive_frontier_cost,
            "total_tokens": {"input": total_in, "output": total_out, "total": total_in + total_out},
            "attempts": attempts,
            "response": final_response,
        }

    def summarize_ledger(self, slide_count: int = 12) -> dict[str, Any]:
        return simulate_or_summarize_cost_ledger(
            slide_count=slide_count,
            ledger=self.ledger if self.ledger else None,
        )


def execute_with_cascade(
    task_kind: str,
    prompt: str = "",
    payload_stats: dict[str, Any] | None = None,
    validator_fn: Callable[[dict[str, Any]], tuple[bool, list[str]] | bool] | None = None,
    tier_executors: dict[str, Callable[[str, dict[str, Any]], Any]] | None = None,
    fallback_fn: Callable[..., Any] | None = None,
    max_tier: str = TIER_3_FRONTIER,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Module-level helper executing a task with 4-Tier Cascade Escalation."""
    router = DecisionRouter()
    return router.execute_with_cascade(
        task_kind=task_kind,
        prompt=prompt,
        payload_stats=payload_stats,
        validator_fn=validator_fn,
        tier_executors=tier_executors,
        fallback_fn=fallback_fn,
        max_tier=max_tier,
        system_prompt=system_prompt,
    )


def simulate_or_summarize_cost_ledger(
    slide_count: int = 12,
    ledger: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact call distribution, token usage, and USD savings vs All-Frontier baseline."""
    n_slides = max(4, int(slide_count))

    if ledger:
        entries = list(ledger)
        source = "recorded_ledger"
    else:
        source = "canonical_deck_pipeline_model"
        n_chapters = max(2, round(n_slides / 4))
        n_hero_and_openers = 1 + n_chapters  # 1 Hero Cover + chapter openers
        n_standard_slides = max(1, n_slides - n_hero_and_openers)

        planned_tasks: list[tuple[str, int, dict[str, Any]]] = [
            # Tier 0: Local Apple Silicon + WebGPU + Physics Kernel ($0.00)
            ("ane_asr", 1, {}),
            ("vision_ocr", n_slides * 2, {}),
            ("clip_frame_triage", n_slides * 3, {}),
            ("texttiling_segmentation", 1, {}),
            ("oklab_palette_kmeans", 1, {}),
            ("physics_kernel_audit", n_slides + 2, {}),

            # Tier 1: Decision-Lite (~$0.08-$0.25 / 1M tok)
            ("style_class_routing", 1, {}),
            ("sponsor_skip_detection", 1, {}),
            ("slide_layout_selection", n_slides, {}),
            ("bullet_tightening", n_slides, {}),
            ("css_single_param_repair", 2, {"violation_count": 1}),

            # Tier 2: Balanced (~$0.50-$3.00 / 1M tok)
            ("section_summary", n_chapters, {}),
            ("bento_grid_slide", n_standard_slides // 2 + (n_standard_slides % 2), {}),
            ("editorial_split_slide", max(1, n_standard_slides // 2), {}),
            ("vega_lite_spec", 2, {}),

            # Tier 3: Frontier (~$10-$15 / 1M tok, ~15-18% of LLM calls)
            ("global_art_direction", 1, {}),
            ("hero_cover_slide", 1, {"is_hero": True}),
            ("chapter_opener_slide", n_chapters, {"is_hero": True}),
            ("penrose_diagram", 1, {"diagram_engine": "penrose"}),
            ("typst_math_diagram", 1, {"diagram_engine": "typst"}),
            ("multi_violation_surgical_repair", 1, {"violation_count": 3, "attempt": 1}),
        ]

        entries = []
        for kind, count, stats in planned_tasks:
            routed = route_task(kind, stats)
            for _ in range(count):
                entries.append(
                    {
                        "task_kind": kind,
                        "tier": routed["tier"],
                        "input_tokens": routed["estimated_tokens"]["input"],
                        "output_tokens": routed["estimated_tokens"]["output"],
                        "cost_usd": routed["estimated_cost_usd"],
                    }
                )

    by_tier: dict[str, dict[str, Any]] = {
        t: {
            "tier": t,
            "label": TIER_CATALOG[t]["label"],
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
        for t in TIER_ORDER
    }

    routed_cost_usd = 0.0
    naive_frontier_usd = 0.0
    total_in = 0
    total_out = 0

    for item in entries:
        t = item["tier"]
        in_tok = int(item.get("input_tokens", 0) or 0)
        out_tok = int(item.get("output_tokens", 0) or 0)
        c_usd = float(item.get("cost_usd", estimate_cost_usd(t, in_tok, out_tok)))

        bucket = by_tier[t]
        bucket["calls"] += 1
        bucket["input_tokens"] += in_tok
        bucket["output_tokens"] += out_tok
        bucket["total_tokens"] += in_tok + out_tok
        bucket["cost_usd"] = round(bucket["cost_usd"] + c_usd, 6)

        routed_cost_usd += c_usd
        total_in += in_tok
        total_out += out_tok

        if t != TIER_0_LOCAL:
            # Naive baseline sends every LLM prompt to Tier 3 Frontier
            naive_frontier_usd += estimate_cost_usd(TIER_3_FRONTIER, in_tok, out_tok)

    total_calls = sum(b["calls"] for b in by_tier.values())
    llm_calls = sum(by_tier[t]["calls"] for t in (TIER_1_DECISION_LITE, TIER_2_BALANCED, TIER_3_FRONTIER))
    frontier_calls = by_tier[TIER_3_FRONTIER]["calls"]

    for t, bucket in by_tier.items():
        bucket["share_of_all_calls_pct"] = round((bucket["calls"] / total_calls) * 100.0, 1) if total_calls else 0.0
        bucket["share_of_llm_calls_pct"] = (
            round((bucket["calls"] / llm_calls) * 100.0, 1)
            if (llm_calls and t != TIER_0_LOCAL)
            else 0.0
        )

    routed_cost_usd = round(routed_cost_usd, 4)
    naive_frontier_usd = round(naive_frontier_usd, 4)
    savings_usd = round(max(0.0, naive_frontier_usd - routed_cost_usd), 4)
    cost_reduction_pct = round((savings_usd / naive_frontier_usd) * 100.0, 1) if naive_frontier_usd > 0 else 0.0
    frontier_llm_share_pct = round((frontier_calls / llm_calls) * 100.0, 1) if llm_calls > 0 else 0.0

    return {
        "source": source,
        "slide_count": n_slides,
        "total_pipeline_ops": total_calls,
        "total_llm_calls": llm_calls,
        "frontier_llm_share_pct": frontier_llm_share_pct,
        "tokens": {
            "input": total_in,
            "output": total_out,
            "total": total_in + total_out,
        },
        "routed_cost_usd": routed_cost_usd,
        "naive_frontier_baseline_usd": naive_frontier_usd,
        "savings_usd": savings_usd,
        "cost_reduction_pct": cost_reduction_pct,
        "tier_breakdown": by_tier,
    }


def generate_text(prompt: str, system_prompt: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience module-level text completion helper."""
    return DecisionRouter().complete(prompt=prompt, system_prompt=system_prompt, **kwargs)


def generate_json(prompt: str, system_prompt: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience module-level JSON completion helper."""
    return DecisionRouter().complete_json(prompt=prompt, system_prompt=system_prompt, **kwargs)


if __name__ == "__main__":
    router = DecisionRouter()
    sample_routes = [
        router.route_task("clip_frame_triage"),
        router.route_task("style_class_routing"),
        router.route_task("css_single_param_repair", {"violation_count": 1}),
        router.route_task("vega_lite_spec"),
        router.route_task("penrose_diagram", {"diagram_engine": "penrose"}),
        router.route_task("css_single_param_repair", {"violation_count": 3, "attempt": 1}),
    ]

    # Self-test cascade escalation: Tier 1 fails Physics Kernel overflow check -> escalates to Tier 2 and passes
    cascade_demo = router.execute_with_cascade(
        task_kind="css_single_param_repair",
        prompt="Fix card padding overflow on slide 4",
        payload_stats={"violation_count": 1},
        tier_executors={
            TIER_1_DECISION_LITE: lambda p, ctx: {"css_patch": "padding: 20px;", "overflow_px": 6},
            TIER_2_BALANCED: lambda p, ctx: {"css_patch": "padding: 14px; font-size: 0.94rem;", "overflow_px": 0},
        },
        validator_fn=lambda resp: (
            resp["output"]["overflow_px"] == 0,
            [] if resp["output"]["overflow_px"] == 0 else [f"TEXT_OVERFLOW_{resp['output']['overflow_px']}PX"],
        ),
    )

    report = {
        "provider_status": get_provider_status(),
        "sample_routes": [
            {
                "task_kind": r["task_kind"],
                "complexity_score": r["complexity_score"],
                "tier": r["tier"],
                "estimated_cost_usd": r["estimated_cost_usd"],
                "rationale": r["rationale"],
            }
            for r in sample_routes
        ],
        "cascade_escalation_demo": {
            "task_kind": cascade_demo["task_kind"],
            "initial_tier": cascade_demo["initial_tier"],
            "final_tier": cascade_demo["final_tier"],
            "escalated": cascade_demo["escalated"],
            "passed": cascade_demo["passed"],
            "total_cost_usd": cascade_demo["total_cost_usd"],
            "naive_frontier_cost_usd": cascade_demo["naive_frontier_cost_usd"],
            "attempts": cascade_demo["attempts"],
        },
        "cost_telemetry_12_slides": simulate_or_summarize_cost_ledger(12),
    }
    print(json.dumps(report, indent=2))
