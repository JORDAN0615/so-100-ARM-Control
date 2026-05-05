#!/usr/bin/env python3
"""Compatibility wrapper for debug_tools/arm_camera_tag_viewer.py."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "debug_tools" / "arm_camera_tag_viewer.py"), run_name="__main__")
