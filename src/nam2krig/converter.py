#!/usr/bin/env python3
"""Public Python conversion API.

``convert(request)`` keeps the historical ``int`` calling convention (returns 0
for normal/warning builds and raises :class:`nam2krig.errors.Refusal` for a
refused or error outcome) while routing every conversion through
:func:`nam2krig.pipeline.convert`.
"""
from __future__ import annotations

from .errors import Refusal


def convert(req, *, emit=print) -> int:
    """Run one conversion and return 0 or raise :class:`Refusal`."""
    from . import pipeline

    result = pipeline.convert(req)
    if result.status in ("normal", "warning"):
        return 0
    if result.status == "refused":
        refusal = result.refusal or {}
        raise Refusal(refusal.get("reason") or "conversion refused")
    error = result.error or {}
    raise Refusal(error.get("reason") or "conversion error")


__all__ = ["convert"]
