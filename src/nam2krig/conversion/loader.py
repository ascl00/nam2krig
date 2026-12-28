"""Compatibility alias: calibration loading lives in :mod:`nam2krig.calibration.loader`."""
from __future__ import annotations

import sys

from ..calibration import loader as _loader

sys.modules[__name__] = _loader
