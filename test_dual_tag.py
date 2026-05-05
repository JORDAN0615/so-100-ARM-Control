#!/usr/bin/env python3
"""Compatibility wrapper for debug_tools/test_dual_tag.py."""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "debug_tools" / "test_dual_tag.py"), run_name="__main__")
