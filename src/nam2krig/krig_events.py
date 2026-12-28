"""Compatibility alias: wire codec lives in :mod:`nam2krig.kemper.codec`."""
from __future__ import annotations

import sys

from .kemper import codec as _codec

sys.modules[__name__] = _codec
