#!/usr/bin/env python3
"""Repository command line for NAM-to-Kemper conversion.

Thin entry point over :mod:`nam2krig.cli`: the installed ``nam2krig`` console
script and ``python -m nam2krig.cli`` share the same parser, pipeline and
presentation.  Exit status: 0 normal/warning, 2 refused, 1 I/O error.
"""
from __future__ import annotations

import sys

from nam2krig import calibration                      # noqa: F401
from nam2krig import cli                               # noqa: F401  (shared public CLI)
from nam2krig import krig_meta as km                   # noqa: F401
from nam2krig.errors import Refusal, RefusedSilently   # noqa: F401
from nam2krig.request import (                         # noqa: F401
    Request, ResolvedPaths, resolve_paths,
    NAM_CORE, SHIPPED_TABLE,
    DEFAULT_DI, DEFAULT_PROBE,
)
from nam2krig.cli import (                             # noqa: F401
    CAB_MODES, DEFAULT_CAB_ASSET, DEFAULT_DS, DEFAULT_TABLE, DRIVE_FLAT, DS_LADDER,
    build_parser, parse_request,
)


def main(argv=None):
    """CLI wrapper returning 0 (normal/warning), 2 (refused) or 1 (error)."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    return cli.main(args_list)


if __name__ == "__main__":
    raise SystemExit(main())
