# Cadru — Video-to-Content Studio & Eval Lab (v6.5)

Transform any video (YouTube URL or local MP4/MOV/MKV/WebM up to 2 GB) into **three cohesive, video-native editorial deliverables** — a **1920×1080 Slide Deck**, a **Mega-Infographic Poster**, and **Verified Data Charts / Conceptual Frameworks** — backed by an automated **5-Axis Multimodal Eval Lab & Bradley-Terry Elo Arena**.

---

## Highlights (v6.5)

- **Video-Native Style DNA & Polarity Lock:** Samples keyframe aesthetics (`style_ref_sheet.jpg`), measures real canvas luminance (`dark` vs `light` vs `auto`), locks dark-stage videos (e.g., live concerts/lessons) to faithful dark themes with WCAG contrast guards, and bundles local SIL-OFL fonts + automatic math/symbol fallbacks (`STIX Two Math`, `Noto Sans Symbols 2`).
- **Multimodal Visual Intelligence & Verified Data Ledger:** Combines full-video stratified ASR (`00:00 → end`), Apple Vision OCR, high-res 2×2 batch vision extraction (`visual_facts.json`), semantic `video_brief.json`, and deterministic numeric verification (`T0` / `T1` / `T2`) with zero raw `e+` scientific float leaks.
- **3 Domain-Generic Chart Modes:**
  - **Mode A (`QUANTITATIVE_SERIES`):** Strictly ledger-grounded empirical charts.
  - **Mode B / B+ (`VISUAL_MATRICES_AND_STRUCTURES`):** Payoff matrices, comparison grids, `process_ladder` progressions, and `proportional_ladder` visualizations (ideal for math talks, lessons, masterclasses, and keynotes).
  - **Mode C (`STORY_AND_PACING_TELEMETRY`):** Deterministic pacing/editing/act telemetry for dynamic multi-cut broadcasts & films (auto-falls back to Mode B+ on low-cut single-camera talks).
- **DOM + `<svg>` Physics Kernel & Vision-Guided Pixel Repair:** Headless Playwright Chromium detects HTML + `<svg>` text overlaps (`SVG_TEXT_OVERLAP`), foreground graphic collisions (`SVG_HTML_COLLISION`), edge/pill clipping (`SVG_TEXT_CLIP`), and template leaks (`TEMPLATE_LEAK`), paired with a fail-open Vision Critic pass for surgical per-slide / per-plate / per-chart repair.
- **Isolated `run_id` E2E Pipeline & Eval Lab (`/eval`):**
  - Every E2E benchmark writes strictly inside `runs/<slug>/e2e_runs/<run_id>/` (zero cross-run contamination).
  - 5 independent parallel LLM judge axes (`narrative_flow`, `visual_geometry`, `charts_substance`, `diagram_fidelity`, `style_anti_slop`), dual-order `A|B` + `B|A` blind pairwise Arena, exact Bradley-Terry Elo MLE with bootstrap 95% CI, and human↔LLM Cohen's κ calibration.

---

## Benchmark Progression (`v6.3-baseline` → `v6.5-baseline`)

Evaluated with `Claude Sonnet 5.5 (low)` across 4 distinct video genres (all snapshots + 12 blind human Arena votes included in `runs/_eval/` so `/eval` works out-of-the-box after clone):

- **Chalkboard Math / Game Theory** *(Jacob Tsimerman — 53m)*: `67.0` → **`81.2`** (`+14.2` · Deck `81.0`, Infographic `80.0`, Charts `82.5`)
- **Science Explainer** *(Veritasium Relativity — 34m)*: `63.2` → **`78.2`** (`+15.0` · Deck `81.0`, Infographic `79.5`, Charts `74.2`)
- **Dark Live-Action Lesson (T0)** *(Steve Vai Guitar Lesson — 59m)*: `46.0` → **`76.9`** (`+30.9` · Deck `77.2`, Infographic `78.0`, Charts `75.5`)
- **Sports Broadcast (Visual-Only, 0 ASR)** *(1995 F1 European GP — 2h 02m)*: `71.7` → **`74.6`** (`+2.9` · Deck `73.2`, Infographic `75.0`, Charts `75.5`)
- **Blind Human Arena (12 votes):** `v6.5-baseline` **`7W–4L–1T` (`62.5%` win rate, Elo `1544` vs `1456`)** — Infographic `87.5%` (`3W–0L–1T`), Deck `75.0%` (`3W–1L`).

---

## Quickstart (macOS / Hackathon Setup)

### Prerequisites
- Python 3.11+ (`python3`)
- `ffmpeg` (`brew install ffmpeg`) and `yt-dlp` (`brew install yt-dlp`)
- Authenticated **Claude CLI** (`claude` — primary LLM backend, runs with `effort="low"`), or `ANTHROPIC_API_KEY`
- *(Optional)* Node.js 18+ (for Vega-Lite fallback) and **Gemini CLI** (`gemini`) or `GEMINI_API_KEY` for dual-provider eval panel

### 1. Clone & Setup
```bash
git clone https://github.com/iliemihai/cadru.git
cd cadru
chmod +x setup.sh && ./setup.sh
```

### 2. Start Studio & Eval Lab
```bash
source .venv/bin/activate
python serve.py
```

- **Main Studio UI:** `http://127.0.0.1:8765/`
- **Eval Lab & Elo Arena:** `http://127.0.0.1:8765/eval`

---

## Project Layout

- `serve.py` — Entrypoint launching the local HTTP Studio & Eval server (`127.0.0.1:8765`)
- `ingest/` — Server (`cadru_server.py`), Studio UI (`cadru.html`), Eval Lab UI (`eval.html`), and native macOS Vision OCR / Speech ASR Swift helpers (`cadru_ocr.swift`, `cadru_asr.swift`)
- `studio/` — Core engines: visual intel, video brief, ledger, frame roles, style preview + polarity lock, HTML+SVG deck/infographic/charts compilers, DOM/SVG physics kernel, Claude SDK router, and Eval Lab (`eval_runner.py`, `eval_judges.py`, `eval_elo.py`, `eval_store.py`)
- `fonts/` — Bundled local SIL-OFL display, editorial, mono, and math/symbol fonts (`manifest.json`)
- `docs/schemas/` — Frozen JSON schemas (`session_v2.json`, `ledger_v2.json`, `style_spec_v2.json`)
- `ARCHITECTURE.md` — Detailed 5-layer system architecture & data flow
