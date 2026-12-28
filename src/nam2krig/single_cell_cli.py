"""Compatibility alias for the historical CLI module path.

The implementation lives in :mod:`nam2krig.cli`; this module aliases the same
module object so monkeypatching and module invocation keep the historical
behaviour.
"""
from __future__ import annotations

import sys

from . import cli as _cli

sys.modules[__name__] = _cli

if __name__ == "__main__":
    raise SystemExit(_cli.main())
