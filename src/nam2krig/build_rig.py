"""Compatibility alias: bank/rig assembly lives in :mod:`nam2krig.kemper.banks`."""
from __future__ import annotations

import sys

from .kemper import banks as _banks

sys.modules[__name__] = _banks
