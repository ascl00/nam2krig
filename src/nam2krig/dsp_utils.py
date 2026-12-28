"""Compatibility facade: DSP helpers live in :mod:`nam2krig.measure.spectrum`."""
from __future__ import annotations

import sys

from .measure import spectrum as _spectrum

sys.modules[__name__] = _spectrum
