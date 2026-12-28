"""Structured refusal vocabulary for the conversion stages.

The failure type lives in :mod:`nam2krig.errors` (shared failure types); this
module re-exports it for conversion-layer callers and historical imports.
"""
from __future__ import annotations

from ..errors import CompositionRefusal

__all__ = ["CompositionRefusal"]
