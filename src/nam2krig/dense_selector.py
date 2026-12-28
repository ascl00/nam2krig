"""Compatibility facade: selector/law live in :mod:`nam2krig.conversion.operating_point`."""
from __future__ import annotations

from .conversion import operating_point as _op

for _name in dir(_op):
    if not _name.startswith("__"):
        globals().setdefault(_name, getattr(_op, _name))

LawResult = _op.SelectorLawResult
__all__ = [name for name in globals() if not name.startswith("_")]
