"""Vercel Flask entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from beantrace.cloud import from_environment

app = from_environment()
