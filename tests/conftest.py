"""Test path setup: keep helper modules and sibling test packages importable."""
from __future__ import annotations

import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
for _p in (_TESTS, _TESTS / "integration", _TESTS / "golden", _TESTS / "unit"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
