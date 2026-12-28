"""Compatibility alias: rail checking lives in :mod:`nam2krig.measure.source`."""
from __future__ import annotations

import sys

from .measure import source as _source

if __name__ == "__main__":
    raise SystemExit(_source.main())
sys.modules[__name__] = _source
