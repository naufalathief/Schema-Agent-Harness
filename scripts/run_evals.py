#!/usr/bin/env python3
"""CLI wrapper for running the schema-agent-harness evaluation suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_runner import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
