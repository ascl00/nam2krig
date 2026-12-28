"""Compatibility facade: bounded retries live in :mod:`nam2krig.measure.compression`."""
from __future__ import annotations

from .measure import compression as _compression
from .measure.compression import *  # noqa: F401,F403

MODULE_VERSION = _compression.RETRY_MODULE_VERSION
__all__ = [name for name in dir(_compression) if not name.startswith("__")] + ["MODULE_VERSION"]
