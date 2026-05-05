#!/usr/bin/env python3
"""Compatibility wrapper for calibration/calibrate_eye_to_hand.py."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "calibration" / "calibrate_eye_to_hand.py"), run_name="__main__")
