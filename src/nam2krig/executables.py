"""Resolve bundled helper executables without searching the caller's directory."""
import os
import sys
from pathlib import Path


def executable(name: str) -> str:
    if not getattr(sys, "frozen", False):
        return name
    filename = name + (".exe" if os.name == "nt" else "")
    return str(Path(sys._MEIPASS) / "helpers" / filename)


FFMPEG = executable("ffmpeg")
