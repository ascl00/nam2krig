"""Compatibility facade: rendering lives in measure.renderer, spectral analysis in measure.spectrum."""
from __future__ import annotations

from .measure import renderer as _renderer
from .measure import spectrum as _spectrum

# Expose the historical single-module namespace.
for _mod in (_renderer, _spectrum):
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals().setdefault(_name, getattr(_mod, _name))
__all__ = sorted(k for k in globals() if not k.startswith("_"))
