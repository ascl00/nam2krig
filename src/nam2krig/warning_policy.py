"""Compatibility alias: warning classification is owned by :mod:`nam2krig.report`."""
from __future__ import annotations

import sys

from . import report as _report

sys.modules[__name__] = _report
