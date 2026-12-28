"""Compatibility alias: dense knee measurement lives in :mod:`nam2krig.measure.compression`."""
from __future__ import annotations

import sys

from .measure import compression as _compression

sys.modules[__name__] = _compression
