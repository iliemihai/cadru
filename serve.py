#!/usr/bin/env python3
"""Entrypoint unificat pentru Cadru · Video-to-Presentation Studio (Black & Purple UI + Claude SDK Harness).

Pornește serverul local pe http://127.0.0.1:8765 (sau --port=XXXX).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "ingest") not in sys.path:
    sys.path.insert(0, str(ROOT / "ingest"))

from ingest.cadru_server import main

if __name__ == "__main__":
    main()
