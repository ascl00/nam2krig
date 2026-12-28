"""Compatibility alias: composition lives in :mod:`nam2krig.conversion.record`.

The approved conversion owners are the six stage modules; this historical path
re-exports the record/composition implementation and outcome types.
"""
from __future__ import annotations

import sys

from . import record as _record

sys.modules[__name__] = _record
