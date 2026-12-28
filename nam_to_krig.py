#!/usr/bin/env python3
"""nam_to_krig - the repository command line for NAM-to-Kemper conversion.

Ordinary conversions run the validated single-cell pipeline for both Direct and
C80 rigs.  The same parser and presentation are exposed by the installed
``nam2krig`` console script (``python -m nam2krig.single_cell_cli`` also works):
no strategy flag, service injection, emulator or research data is required.

Exit status: 0 on normal/warning builds (warnings publish the verified rig),
2 on a refusal (the reason is printed once, no new rig is published) and 1 on an
I/O error.  Programmer errors propagate.

The legacy converter stays in the package for task 94 and for its focused unit
tests (``converter.convert_legacy`` / ``main_legacy`` here).  It is never a
runtime fallback: incompatible legacy options are refused by the default
pipeline with a structured report and no rig.
"""

from __future__ import annotations

import sys

# Public request types and defaults re-exported for existing callers/tests.
from nam2krig import calibration                      # noqa: F401
from nam2krig import krig_meta as km                   # noqa: F401
from nam2krig import single_cell_cli                    # noqa: F401  (shared public CLI)
from nam2krig.errors import Refusal, RefusedSilently   # noqa: F401
from nam2krig.request import (                         # noqa: F401
    Request, ResolvedPaths, resolve_paths,
    NAM_CORE, SHIPPED_TABLE,
    DEFAULT_DI, DEFAULT_PROBE,
)

# The single public parser and request constructor live in the CLI adapter so
# the root script and the installed console command cannot drift apart again.
from nam2krig.single_cell_cli import (                 # noqa: F401
    CAB_MODES, DEFAULT_CAB_ASSET, DEFAULT_DS, DEFAULT_TABLE, DRIVE_FLAT, DS_LADDER,
    build_parser, parse_request,
)


def _run(argv=None) -> int:
    """Parse the command line and run one default conversion; returns exit status."""
    request = parse_request(argv)
    return single_cell_cli.run_request(request)


def main(argv=None):
    """CLI wrapper returning 0 (normal/warning), 2 (refused) or 1 (error)."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    return _run(args_list)


# ---------------------------------------------------------------------------
# Legacy pipeline entry points retained for task 94 and its focused tests.
# Ordinary CLI/API calls never reach these functions.
# ---------------------------------------------------------------------------

def parse_request_legacy(argv=None) -> Request:
    """Legacy parser defaults (the old root ``--ds`` default 14336) for focused tests."""
    return single_cell_cli.parse_request(argv, default_ds=calibration.DEFAULT_DS)


def _run_legacy(argv=None) -> int:
    """Legacy converter run used only by the retained compatibility tests."""
    request = parse_request_legacy(argv)
    from nam2krig import converter
    return converter.convert_legacy(request, emit=print)


def main_legacy(argv=None):
    """Legacy wrapper: turn a legacy Refusal into its reason and exit status 2."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run_legacy(args_list)
    except RefusedSilently:
        return 2
    except Refusal as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
