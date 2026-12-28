"""Compatibility alias: string metadata lives in :mod:`nam2krig.kemper.metadata`."""
from __future__ import annotations

import sys

from .kemper import metadata as _metadata

if __name__ == "__main__":
    raise SystemExit(_metadata.main())
sys.modules[__name__] = _metadata
