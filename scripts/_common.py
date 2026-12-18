"""Shared helpers for the numbered pipeline scripts."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gestureflow.config import load_config  # noqa: E402

CFG = load_config()
DATA = CFG.data_dir
PROCESSED = DATA / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS = CFG.reports_dir
FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
MODELS = CFG.models_dir
MODELS.mkdir(parents=True, exist_ok=True)
