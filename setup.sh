#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "=== Cadru / Video Deck Studio v6.5 — Hackathon Setup ==="

# 1. Python virtual environment + dependencies
if [ ! -d ".venv" ]; then
  echo "[1/5] Creating Python .venv..."
  python3 -m venv .venv
fi
source .venv/bin/activate
echo "[2/5] Installing Python dependencies..."
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

# Optional Apple Silicon ASR (best-effort)
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  echo "      macOS Apple Silicon detected — installing optional mlx-whisper (best-effort)..."
  pip install mlx-whisper >/dev/null 2>&1 || echo "      (skipped mlx-whisper; Apple Speech / fallback ASR still works)"
fi

# 2. Playwright Chromium for DOM/SVG physics kernel + 2x rendering
echo "[3/5] Installing Playwright Chromium..."
python -m playwright install chromium

# 3. Node dependencies (Vega-Lite / Canvas fallbacks)
if command -v npm >/dev/null 2>&1; then
  echo "[4/5] Installing Node dependencies..."
  npm install --no-audit --no-fund
else
  echo "[4/5] npm not found — skipping optional Vega-Lite Node deps (HTML+SVG engine still works natively)"
fi

# 4. Compile native macOS Vision OCR & Speech ASR helpers from Swift sources
if [[ "$(uname -s)" == "Darwin" ]] && command -v swiftc >/dev/null 2>&1; then
  echo "[5/5] Compiling native macOS Swift helpers into bin/..."
  mkdir -p bin
  swiftc -O ingest/cadru_ocr.swift -o bin/cadru_ocr || echo "      (warning: cadru_ocr.swift compile skipped)"
  swiftc -O ingest/cadru_asr.swift -o bin/cadru_asr || echo "      (warning: cadru_asr.swift compile skipped)"
else
  echo "[5/5] Skipping macOS Swift helpers (non-macOS or swiftc not installed)"
fi

echo ""
echo "=== Checking External Tools ==="
for tool in ffmpeg yt-dlp claude gemini; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "  [OK] $tool -> $(command -v "$tool")"
  else
    echo "  [--] $tool not in PATH"
  fi
done

echo ""
echo "Setup complete! Start the Studio & Eval Lab with:"
echo "  source .venv/bin/activate && python serve.py"
echo "  Studio UI : http://127.0.0.1:8765/"
echo "  Eval Lab  : http://127.0.0.1:8765/eval"
