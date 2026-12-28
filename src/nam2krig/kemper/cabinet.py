"""Compatibility alias: implementation lives in :mod:`nam2krig.kemper.banks`."""
from __future__ import annotations

import sys

from nam2krig.kemper import banks as _banks

sys.modules[__name__] = _banks
