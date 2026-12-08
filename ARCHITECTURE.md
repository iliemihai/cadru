# Architecture — Cadru / Video Deck Studio (v6.5)

## System Overview (5 Layers)

```mermaid
flowchart TB
    IN["1. Ingest & Local ML\ningest/cadru_server.py + cadru.html\nYouTube / MP4 -> Keyframes (24-140), ASR, Apple Vision OCR"] --> INTEL

    INTEL["2. Semantic & Visual Intelligence\nstudio/visual_intel.py + video_brief.py + ledger.py + frame_roles.py\nvisual_facts.json · video_brief.json · ledger.json (T0/T1/T2) · Bucket A/B"] --> STYLE

    STYLE["3. Style DNA & Polarity Lock\nstudio/style_preview_engine.py + style_fidelity_gate.py\nLuminance polarity lock (dark/light/auto) · approved_style_kit.json · SIL-OFL + Math fonts"] --> GEN

    subgraph GEN["4. Parallel HTML+SVG Generators + Physics/Vision Repair"]
        DECK["deck_html_engine.py\n1920x1080 Slides (PNG/PDF)"]
        INFO["infographic_html_engine.py\nMulti-Plate Poster (PNG/PDF)"]
        CHARTS["charts_engine.py\nMode A / Mode B+ / Mode C"]
        PHYS["dom_physics_kernel.py\nPlaywright HTML+SVG Audit + Vision Pixel Critic"]
        DECK <--> PHYS
        INFO <--> PHYS
        CHARTS <--> PHYS
    end

    GEN --> EVAL["5. Isolated E2E & Eval Lab\nstudio/eval_runner.py + eval_judges.py + eval_elo.py + eval_store.py\nruns/<slug>/e2e_runs/<run_id>/ · 5-Axis Judge · Blind A/B · Bradley-Terry Elo"]
```

---

## Layer-by-Layer Breakdown

### 1. Ingest & Privacy Layer (`ingest/`)
- **Server & UI:** `serve.py` boots `ingest/cadru_server.py` on `http://127.0.0.1:8765`, serving Studio (`/`) and Eval Lab (`/eval`).
- **Adaptive Frame Budget:** `studio/eval_runner.py` (`compute_adaptive_frame_budget`) scales extracted keyframes (`24–140`) by video duration using scene-change detection + uniform fallback + near-duplicate pruning.
- **Local macOS ML:** `ingest/cadru_ocr.swift` (Apple Vision OCR + face detection) and `ingest/cadru_asr.swift` / `mlx-whisper` (local transcription).
- **Privacy & Trust:** `keep_faces: true`, pre-LLM secret redaction (API keys/tokens redacted in both OCR text and frame pixels), ASR-primary conflict policy.

### 2. Semantic & Visual Intelligence (`studio/`)
- **`visual_intel.py`:** Batches top content frames into 2×2 high-res sheets to extract exact on-screen equations, payoff matrices, tables, and diagrams (`session/visual_facts.json`).
- **`video_brief.py`:** Builds full-video stratified transcripts (`00:00 → all non-AD chapters → final 3 minutes`, never silently truncating endings) and classifies `domain_kind` + `chart_strategy` (`session/video_brief.json`).
- **`ledger.py` (v2.1):** Deterministically mines and reconciles quantitative facts (`T0` / `T1` / `T2`), filters conversational/meta-speech filler, and formats numbers editorially (`518 trillion`, `2.89 × 10⁻¹³`, zero raw `e+` notation).
- **`frame_roles.py`:** Separates Bucket A (aesthetic/style references → `style_ref_sheet.jpg`) from Bucket B (board/diagram content references → `diagram_refs_sheet.jpg`).

### 3. Unified Style DNA & Polarity Lock (`studio/`)
- **`style_preview_engine.py`:**
  - `analyze_style_ref_visual_dna()` measures median luminance, dark/light pixel fractions, and dominant hex swatches directly from `style_ref_sheet.jpg`.
  - Locks `required_polarity = "dark"` for low-key/dark-stage videos (with a post-LLM WCAG contrast guard) while preserving `"auto"` for mid-tone cut-paper / chalkboard aesthetics.
  - Injects bundled local SIL-OFL fonts (`fonts/manifest.json`) plus automatic `'STIX Two Math'` & `'Noto Sans Symbols 2'` fallback chains.
- **`style_fidelity_gate.py`:** Deterministic polarity-mismatch check + fast Vision style fidelity verification.

### 4. Vertical Generators & Physics/Vision Repair (`studio/`)
- **Shared LLM Router (`claude_sdk_engine.py`):** Runs Claude CLI / SDK with `effort="low"` (`claude-opus-5-5` for orchestration/art direction, `claude-sonnet-5-5` for execution/repair/judging), strict schema validation, and per-run `llm_trace.log`.
- **DOM + `<svg>` Physics Kernel (`dom_physics_kernel.py`):**
  - Renders HTML+CSS+SVG via Playwright Chromium and audits HTML text overlaps, `SVG_TEXT_OVERLAP`, `SVG_HTML_COLLISION`, `SVG_TEXT_CLIP` (viewport + pill padding), `BROKEN_SVG`, `FONT_LOAD_ERROR`, and `TEMPLATE_LEAK`.
  - Exports fail-open `run_vision_pixel_critic()` (`claude-sonnet-5-5`, `effort="low"`) for surgical post-render repair on at most 3 slides / 2 infographic plates / 1 retry per chart.
- **Verticals:**
  - `deck_html_engine.py` — 1920×1080 slides (`slides_png/`, `deck.html`, `deck.pdf`, `deck_v6_state.json`).
  - `infographic_html_engine.py` — Multi-plate vertical mega-poster (`infographic/infographic.png`, `.pdf`, `.html`, `infographic_v6_state.json`).
  - `charts_engine.py` — 100% video-native HTML+SVG charts across Mode A (`QUANTITATIVE_SERIES`), Mode B+ (`payoff_matrix`, `comparison_grid`, `process_ladder`, `proportional_ladder`, `table_card`), and Mode C (`STORY_AND_PACING_TELEMETRY`), retaining best rendered HTML+SVG attempt before any legacy fallback.

### 5. Isolated E2E Runs & Eval Lab (`studio/eval_*.py`, `ingest/eval.html`)
- **Run Isolation (`runs/<slug>/e2e_runs/<run_id>/`):** Shared immutable inputs stay in `runs/<slug>/session/`; every E2E run executes in its own timestamped `run_id` directory (`run_meta.json`, `llm_trace.log`, slides, infographic, charts), with clean sync of succeeded verticals to `runs/<slug>/` + `latest_run.json`.
- **Multi-Axis Judge (`eval_judges.py`):** Evaluates 4 parallel axes per vertical with strict axis isolation, top-strip `SLIDE NN` contact sheets (0px slide overlap), calibrated `0–100` anchors, and genre-aware `diagram_fidelity`.
- **Arena & Store (`eval_elo.py`, `eval_store.py`):** Immutable opaque snapshots under `runs/_eval/snapshots/`, blind dual-order `A|B` + `B|A` matches, exact MM Bradley-Terry Elo MLE with bootstrap 95% CI, and Human↔LLM Cohen's κ agreement.
