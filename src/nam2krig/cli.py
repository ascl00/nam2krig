#!/usr/bin/env python3
"""Public CLI adapter for the validated single-cell conversion pipeline.

This is the default conversion interface for both Direct and C80 rigs, exposed
by the installed ``nam2krig`` console script and by the repository's
``nam_to_krig.py`` entry point.  It parses the request options, calls
:func:`nam2krig.pipeline.convert`, prints grouped actionable warnings
to stderr, prints the verbose view from the same trace, optionally writes the JSON
report and maps normal/warning to exit 0, refused to 2 and I/O errors to 1.

The module can also be invoked as ``python -m nam2krig.cli``.
Programmer errors are never caught or converted into warnings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TextIO

from .request import DEFAULT_DI, DEFAULT_PROBE, Request
from .pipeline import PipelineServices, convert
from .kemper import metadata as km


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a NAM model using the validated single-cell pipeline "
                    "with no runtime fallback.",
        allow_abbrev=False,
    )
    basic = parser.add_argument_group("Conversion")
    basic.add_argument("--nam", type=Path, required=True, help="Input NAM model")
    basic.add_argument("--out", type=Path, required=True, help="Output .krig file")
    basic.add_argument("--cab", choices=("auto", "off", "on"), default="auto",
                       help="Detect the cabinet (default), force Direct (off) or use bundled C80 (on)")
    basic.add_argument("--instrument", choices=tuple(km.INSTRUMENTS), help="Rig instrument tag")
    basic.add_argument("--verbose", action="store_true", help="Show diagnostic details")
    basic.add_argument("--json", dest="report_json", metavar="PATH", type=Path,
                       help="Save a JSON report (default: rig only)")
    advanced = parser.add_argument_group("Advanced")
    advanced.add_argument("--di", type=Path, default=DEFAULT_DI, help="44.1 kHz reference DI WAV")
    advanced.add_argument("--nam-core", type=Path, help="NAM renderer executable")
    advanced.add_argument("--work", type=Path, metavar="DIR",
                          help="Keep renders and measurements here for reuse (default: temporary)")
    advanced.add_argument("--strict-rail", action="store_true", help="Refuse railed sources")
    advanced.add_argument("--no-metadata", action="store_true", help="Omit source metadata from rig tags")
    advanced.add_argument("--probe", type=Path, default=DEFAULT_PROBE, help="Measurement probe WAV")
    return parser


def parse_request(argv: list[str] | None = None) -> Request:
    return Request(**vars(build_parser().parse_args(argv)))


from .report import (  # noqa: F401
    _exact_text,
    _compact_bins,
    _event_extras,
    format_warning,
    format_actionable_warning,
    format_diagnostic_event,
    format_cause_event,
    _print_verbose,
)


def run_request(request: Request, *, services: PipelineServices | None = None,
                stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    """Run one already-parsed request through the default pipeline and print its outcome."""
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    result = convert(request, services=services)
    classification = result.warning_classification

    # Default mode: one concise actionable warning per distinct issue on
    # stderr.  Diagnostics never print a warning banner or count as warnings.
    for item in classification.actionable:
        print(format_actionable_warning(item), file=stderr)
    if request.verbose:
        _print_verbose(result, classification, stream=stdout)

    if result.status in ("normal", "warning"):
        print(
            f"built {result.rig_path} sha256={result.rig_sha256} "
            f"warnings={classification.warning_count} "
            f"diagnostics={classification.diagnostic_count}",
            file=stdout,
        )
        return 0
    if result.status == "refused":
        refusal = result.trace.get("refusal") or {}
        print(f"REFUSED [{refusal.get('stage')}/{refusal.get('code')}]: "
              f"{refusal.get('reason')}", file=stderr)
        print(f"REFUSED [{refusal.get('stage')}/{refusal.get('code')}]: "
              f"{refusal.get('reason')}", file=stdout)
        return 2
    error = result.trace.get("error") or {}
    print(f"ERROR [{error.get('stage')}/{error.get('code')}]: {error.get('reason')}",
          file=stderr)
    print(f"ERROR [{error.get('stage')}/{error.get('code')}]: {error.get('reason')}",
          file=stdout)
    return 1


def main(argv: list[str] | None = None, *, services: PipelineServices | None = None,
         stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    """Run the public CLI; returns the process exit status."""
    request = parse_request(list(sys.argv[1:] if argv is None else argv))
    return run_request(request, services=services, stdout=stdout, stderr=stderr)


__all__ = [
    "build_parser", "parse_request", "run_request", "main",
    "format_warning", "format_actionable_warning", "format_diagnostic_event",
    "format_cause_event",
]


if __name__ == "__main__":
    raise SystemExit(main())
