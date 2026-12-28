"""Resolve resources in source and PyInstaller builds."""
from pathlib import Path
import sys
import os

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
ASSETS = ROOT / "assets"
RESEARCH = ROOT / "research"
USER_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".local/share"))) / "GestureOS"
