"""Compatibility alias for the historical pipeline module path.

The implementation lives in :mod:`nam2krig.pipeline`; aliasing the module
object preserves attribute patching for existing callers and tests.
"""
from __future__ import annotations

import sys

from . import pipeline as _pipeline

sys.modules[__name__] = _pipeline
