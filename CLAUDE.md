# CLAUDE.md — Cadru / Video Deck Studio (v6.5)

> **Purpose of this file:** You are working on **Cadru (Video-to-Content Studio & Eval Lab v6.5)** — a local-first Python + Playwright + HTML/SVG + Multimodal LLM system that turns any video (YouTube URL or local MP4/MOV/MKV/WebM up to 2 GB) into **three video-native editorial artifacts** (`Slide Deck`, `Mega-Infographic`, `Data Charts / Conceptual Frameworks`) and evaluates them automatically in a **5-Axis Multimodal Eval Lab + Bradley-Terry Elo Arena**.
>
> Read this guide first before editing any code. Everything below reflects the exact live v6.5 codebase.

---

## 1. First-Time Setup on a New Laptop (Run in Order)

```bash
# 1. Prerequisites (macOS Homebrew)
brew install ffmpeg yt-dlp node

# 2. Authenticate Claude CLI (primary LLM engine) — verify with `claude --version`
claude login   # or export ANTHROPIC_API_KEY=...

# 3. Install Python venv, Playwright Chromium, Node deps, and compile macOS Vision OCR / ASR helpers
chmod +x setup.sh && ./setup.sh

# 4. Boot Studio & Eval Lab (runs on http://127.0.0.1:8765)
source .venv/bin/activate
python serve.py
```

- **Studio UI:** `http://127.0.0.1:8765/` (`ingest/cadru.html`)
- **Eval Lab & Elo Arena:** `http://127.0.0.1:8765/eval` (`ingest/eval.html`)
- **Optional Dual-Provider Judge:** Run `gemini` once in Terminal (Google OAuth) or set `GEMINI_API_KEY` to enable dual `Gemini 2.5 Flash + Claude Sonnet 5.5` judging. Without Gemini, default judge is **`Claude Sonnet 5.5 (low)`**.

### Quick Health Verification Commands
```bash
# Syntax-check all core v6.5 modules
python3 -m py_compile serve.py ingest/cadru_server.py \
  studio/dom_physics_kernel.py studio/style_preview_engine.py studio/style_fidelity_gate.py \
  studio/visual_intel.py studio/video_brief.py studio/ledger.py studio/frame_roles.py \
  studio/charts_engine.py studio/deck_html_engine.py studio/infographic_html_engine.py \
  studio/eval_runner.py studio/eval_judges.py studio/eval_elo.py studio/eval_store.py

# Verify JS syntax inside ingest/eval.html & ingest/cadru.html
python3 -c '
import re, subprocess, tempfile
from pathlib import Path
for rel in ("ingest/eval.html", "ingest/cadru.html"):
    html = Path(rel).read_text(encoding="utf-8")
    for idx, m in enumerate(re.finditer(r"<script([^>]*)>(.*?)</script>", html, re.S), 1):
        ext = ".mjs" if "module" in m.group(1) else ".js"
        with tempfile.NamedTemporaryFile("w", suffix=ext, delete=True) as tf:
            tf.write(m.group(2)); tf.flush()
            subprocess.check_call(["node", "--check", tf.name])
    print("JS OK:", rel)
'
```

---

## 2. Standing Engineering Rules (DO NOT VIOLATE)

1. **LLM Effort & Models:** Keep **`effort="low"`** across `claude-opus-5-5` (Orchestrator / Art Director) and `claude-sonnet-5-5` (Execution / Repair / Eval Judge). Default Eval Lab judge is `Claude Sonnet 5.5 (low)`. **Never use `codex_cli`.**
2. **Strict JSON Schema Hygiene:** Claude CLI / Gemini structured output schemas MUST NEVER contain unsupported JSON Schema bounds keys (`minimum`, `maximum`, `minItems`, `maxItems`, `minLength`, `maxLength`, `multipleOf`, `pattern`, `uniqueItems`). Stick to `type`, `properties`, `required`, `items`, `enum`, `description`.
3. **Privacy & Trust Invariants:** Always preserve `keep_faces: true`, pre-LLM secret redaction (OCR text + frame pixel masking), and ASR-primary conflict policy.
4. **Never Mix Runs on Disk:**
   - Shared heavy inputs live in `runs/<slug>/session/` (keyframes, ASR, OCR, `ledger.json`, `visual_facts.json`, `video_brief.json`, `approved_style_kit.json`).
   - Every Eval E2E run executes **100% isolated** inside `runs/<slug>/e2e_runs/<run_id>/` (`run_meta.json`, `llm_trace.log`, `slides_png/`, `infographic/`, `charts/`).
   - Every vertical renderer purges stale `slide_*.png`, `infographic.png/.pdf`, and `chart_*.*` files before writing, and `eval_judges.py` + `eval_store.py` load strictly from `deck_v6_state.json` & `charts_manifest.json` (never blind `glob()`).
5. **English-Only Artifacts & Prompts:** All UI labels, system prompts, and generated content must remain strictly English.
6. **Clean Process Hygiene:** Never leave background `serve.py` daemons orphaned after automated scripts.

---

## 3. Architecture & File Map (What Exists & What Each File Owns)

### Entry & Server Layer
- `serve.py` — Boots `ingest/cadru_server.py` on `127.0.0.1:8765`.
- `ingest/cadru_server.py` — HTTP API for Studio (`/api/session/*`, `/api/compile_*`, `/api/deck/*`) and Eval Lab (`/api/eval/*`), streaming local uploads up to 2 GB, static `/runs/*` serving (blocking `_eval/*.json` leaks).
- `ingest/cadru.html` — Main interactive Studio UI (video ingest, chapter selection, style preview approval, live slide editor, infographic & charts viewer).
- `ingest/eval.html` — 4-tab Eval Lab UI (`Benchmark Suite`, `Diagnostics & Defects`, `Elo Arena A vs B`, `Snapshots & Compare`).
- `ingest/cadru_ocr.swift` & `ingest/cadru_asr.swift` — Native macOS Apple Vision OCR (+ face detection) and Apple Speech ASR sources (compiled to `bin/cadru_ocr` and `bin/cadru_asr` by `setup.sh`).

### Intelligence & Data Grounding (`studio/`)
- `studio/frame_roles.py` — Splits frames into **Bucket A** (`style_ref_sheet.jpg`, aesthetic references) and **Bucket B** (`diagram_refs_sheet.jpg`, boards/charts/equations).
- `studio/visual_intel.py` — Batches top content frames into 2×2 high-res sheets and extracts structured equations, payoff matrices, and tables into `session/visual_facts.json`.
- `studio/video_brief.py` — Builds full-video stratified transcripts (`build_stratified_transcript_v64`: `00:00 → all non-AD chapters → final 3 minutes`, never truncating endings) and chooses `chart_strategy` (`QUANTITATIVE_SERIES`, `VISUAL_MATRICES_AND_STRUCTURES`, `STORY_AND_PACING_TELEMETRY`) in `session/video_brief.json`.
- `studio/ledger.py` (v2.1) — Deterministic empirical number extractor (`T0` / `T1` / `T2`), filters meta-speech/rhetorical filler, formats editorial human numbers (`518 trillion`, `9.19 billion`, `2.89 × 10⁻¹³`, zero raw `e+` floats).

### Visual DNA & Style Fidelity (`studio/`)
- `studio/style_preview_engine.py` —
  - `analyze_style_ref_visual_dna()` measures real luminance (`L_med`, `dark_frac`, `light_frac`) and dominant hex swatches from `style_ref_sheet.jpg`.
  - Enforces **Dark Polarity Lock** (`required_polarity="dark"` when `L_med < 0.28` & `dark_frac >= 0.52`, e.g., dark stage concerts/lessons) with a post-LLM WCAG contrast guard (`enforce_polarity_guard()`), while keeping warm cut-paper / chalkboard talks as `"auto"`.
  - Injects bundled SIL-OFL fonts (`fonts/manifest.json`) + automatic `'STIX Two Math'` & `'Noto Sans Symbols 2'` fallback chains (eliminates `□` missing math glyphs).
- `studio/style_fidelity_gate.py` — Deterministic polarity-mismatch check (`check_polarity_mismatch()`) + fast Vision style fidelity verification.

### Rendering, Physics Kernel & Vertical Engines (`studio/`)
- `studio/dom_physics_kernel.py` — Playwright Chromium renderer & DOM/SVG auditor:
  - Catches HTML overlaps, `SVG_TEXT_OVERLAP`, `SVG_HTML_COLLISION` (works on fixed slides AND variable-height posters via `effCanvasH`), `SVG_TEXT_CLIP` (viewport + pill padding), `BROKEN_SVG`, `FONT_LOAD_ERROR`, `TEMPLATE_LEAK`.
  - Exports fail-open `run_vision_pixel_critic(image_paths, *, kind, context_hint, max_targets, timeout_s)` (`claude-sonnet-5-5`, `effort="low"`).
  - Includes PNG-to-PDF fallback (`_write_pdf_from_pngs`) to avoid Chromium 512 MB V8 crashes on heavy SVG `feTurbulence` decks.
- `studio/deck_html_engine.py` — Parallel `1920×1080` HTML+SVG Slide Deck compiler (`compile_deck_html_v6`, supports isolated `output_dir`), causal `but/therefore` bridges, anti-slop / anti-hallucination rules, DOM + Vision Critic surgical repair (`<= 3` slides).
- `studio/infographic_html_engine.py` — Multi-plate vertical Mega-Infographic compiler (`compile_infographic_html_v6`, supports isolated `output_dir`), DOM + Vision Critic surgical repair (`<= 2` plates).
- `studio/charts_engine.py` — 100% video-native HTML+SVG Data Charts compiler (`compile_data_charts_with_harness`, supports isolated `output_dir`):
  - **Mode A (`QUANTITATIVE_SERIES`):** strictly ledger-grounded charts.
  - **Mode B / B+ (`VISUAL_MATRICES_AND_STRUCTURES`):** `payoff_matrix`, `comparison_grid`, `process_ladder`, `proportional_ladder` (with same-unit scale integrity guard), `table_card`; requires `>= 2` distinct visual encodings per set; retains best rendered HTML+SVG attempt (`score >= 4.0`, no `BROKEN_SVG`) instead of dropping to legacy cream fallback on minor clips.
  - **Mode C (`STORY_AND_PACING_TELEMETRY`):** deterministic pacing/audio/act telemetry; skips degenerate equal auto-chunks (`7.1%` bars) and single-camera cut noise (`< 1.2 cuts/min`), auto-falling back to Mode B+ when `< 2` substantive telemetry charts remain.
- `studio/claude_sdk_engine.py` — Claude CLI / Agent SDK wrapper with `effort="low"`, schema enforcement, and per-run `llm_trace.log` routing (`set_llm_trace_file`).

### Eval Lab & Bradley-Terry Elo Arena (`studio/`)
- `studio/eval_runner.py` — Self-contained server-side ingest (`ingest_video_server_side`, adaptive 24–140 frames, slug deduplication, preserves trailing `_` slugs), `evaluate_existing_session`, `run_full_e2e_benchmark` (isolated `runs/<slug>/e2e_runs/<run_id>/`), `run_arena_match`, and thread-safe `EvalJobManager`.
- `studio/eval_judges.py` — 5 independent parallel LLM judge axes (`narrative_flow`, `visual_geometry`, `charts_substance`, `diagram_fidelity`, `style_anti_slop`), dedicated `34px` top-strip `SLIDE NN` contact sheets (0px slide overlap), strict axis isolation, calibrated `0–100` anchors, genre-aware `diagram_fidelity`, and dual-order `A|B` + `B|A` pairwise swap judge.
- `studio/eval_elo.py` — Exact MM Bradley-Terry MLE ratings with 200-sample bootstrap 95% CI and order-invariant Human↔LLM Cohen's κ.
- `studio/eval_store.py` — Atomic `runs/_eval/` store (`benchmark.json`, `snapshots/<opaque_id>/meta.json` with `run_id`, `matches.json`, `human_votes.json`, `blind_pairs.json`).

---

## 4. What We Built & Verified Up to v6.5 (History Summary)

- **v6.3:** Unified HTML+CSS+Inline SVG engines for Deck, Infographic, and Charts; Bucket A/B `frame_roles.py`; `style_preview_engine.py`; Playwright `dom_physics_kernel.py`; Eval Lab + Bradley-Terry Elo Arena (`/eval`).
- **v6.4:** Multimodal 2×2 `visual_intel.py` + `video_brief.py` (stratified 00:00→end transcript, zero ending truncation); Ledger v2.1 editorial number formatting + meta-speech filler filter; 3 semantic Chart modes (A/B/C) rendered natively in HTML+SVG.
- **v6.5 (Current):**
  - Isolated per-run E2E storage (`runs/<slug>/e2e_runs/<run_id>/`) + manifest-strict snapshot/eval loading (zero cross-run artifact mixing).
  - Real `<svg>` physics auditing (`SVG_TEXT_OVERLAP`, `SVG_HTML_COLLISION`, `SVG_TEXT_CLIP`, `TEMPLATE_LEAK`) + fail-open `run_vision_pixel_critic()` repair loop across all 3 verticals.
  - Deterministic luminance **Dark Polarity Lock** (`style_preview_engine.py` + `style_fidelity_gate.py`) + `'STIX Two Math'` / `'Noto Sans Symbols 2'` math font fallback.
  - Fixed Mode C telemetry bugs (`-0.85σ` on WPM, equal `7.1%` auto-chunks, single-camera cut noise) + added Mode B+ Conceptual Frameworks (`process_ladder`, `proportional_ladder`) + best-attempt HTML+SVG retention.
  - Fixed `SLIDE NN` contact-sheet overlap + strict axis isolation + calibrated `0–100` judge anchors + trailing-underscore slug fix (`2c037db8_f1_classics_1995_european_`).
  - **Measured v6.3 → v6.5 gains:** Tsimerman `67.0 → 81.2` (`+14.2`), Veritasium `63.2 → 78.2` (`+15.0`), Steve Vai `46.0 → 76.9` (`+30.9`, Charts `35.0 → 75.5`), **0 critical defects across all 9 verticals**.

---

## 5. Recommended Hackathon Next Steps (v7.0 Ideas)

When extending this repo during the hackathon:
1. **Expand Benchmark Diversity First:** Add 4–5 new genres via `/eval` (`+ Add YouTube URL` / `+ Upload Local Video`): Product Launch Keynote (Apple/Stripe/NVIDIA), Finance/Earnings Call, Vector Science (3Blue1Brown/Kurzgesagt), Sports Broadcast (F1/Tennis), and Film/Documentary. Run `Run Full E2E` with a new `Version Tag` (e.g., `v7.0-exp`) and compare blind in **Elo Arena** against `v6.5-baseline`.
2. **High-Leverage Product Features for Hackathon Demo:**
   - One-click **Export Bundle** (ZIP with interactive HTML deck, PDF deck, 2× PNG infographic, CSV+SVG charts, and speaker notes).
   - **Live Video-Linked Interactive Player** (clicking any slide, infographic plate, or chart bar seeks the embedded YouTube/local video to `data-t` with instant source quote overlay).
   - **Real-Time Streaming Progress & Per-Slide Regenerate** in Studio UI with custom user instruction (`"make slide 4 darker"`, `"turn chart 2 into a timeline"`).
3. **Never Overfit Without Eval Evidence:** Always freeze a baseline snapshot before modifying prompts/engines, run deterministic checks (`py_compile` + Playwright DOM/SVG checks) before burning LLM tokens, and verify wins via blind A/B Arena matches.
