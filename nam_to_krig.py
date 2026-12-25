#!/usr/bin/env python3
"""nam_to_krig - the command line of the NAM-to-Kemper conversion pipeline.

Task 09 reduced this file to its CLI responsibilities: argument parsing, request
construction, invoking `nam2krig.converter.convert` and mapping outcomes to
console output and exit status. Every stage of the conversion -- acquisition,
decisions, policy, composition, guards, verification, publication and reporting
-- lives in the runtime package (`src/nam2krig/`), which never imports this
module; see `nam2krig/converter.py` for the reading order of a conversion.

Exit status: 0 on success, 2 on any refusal (the reason is printed once). A
refusal whose report is already written exits quietly.

Side effects of a refusal: a source the bank cannot represent is also appended,
best effort, to a fixed open-case register at <repo>/out/open/refused.json (a
cross-run triage list, not per-run output; it never changes conversion results).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# `nam2krig` and `tonekemper` come from the installed package (`pip install -e .`
# from the repo root); this file contributes no path setup of its own.
from nam2krig import calibration                      # noqa: E402  (table defaults)
from nam2krig import krig_meta as km                   # noqa: E402  (instrument choices)
from nam2krig import converter                        # noqa: E402  (the pipeline)
from nam2krig.errors import Refusal, RefusedSilently  # noqa: E402
from nam2krig.request import (Request, ResolvedPaths,  # noqa: E402,F401  (CLI types)
                              resolve_paths,
                              NAM_CORE, SHIPPED_TABLE,   # noqa: E402,F401  (re-exported
                              DEFAULT_DI, DEFAULT_PROBE)  # noqa: E402,F401   names)

#: Repo-relative defaults the parser offers; single owner is `nam2krig.request`.
DEFAULT_TABLE = SHIPPED_TABLE

# Re-exported defaults the parser offers and the public surface names.
DEFAULT_DS = calibration.DEFAULT_DS
DRIVE_FLAT = calibration.DRIVE_FLAT
DEFAULT_CAB_ASSET = calibration.DEFAULT_CAB_ASSET
DS_LADDER = (16383, 14336, 12288, 10240, 8192)
CAB_MODES = ("off", "on", "flat")

def build_parser() -> argparse.ArgumentParser:
    """The CLI surface, grouped by how often an option is touched.

    Parsing is separated from per-run state: `parse_request` turns the namespace into a
    frozen `Request`, and `_run` derives effective settings from it without mutating it.
    Every accepted command, option and default is preserved; the groups only organise
    help. Research rationale for the experimental options lives in docs/CONVERTER.md.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    everyday = ap.add_argument_group(
        "everyday options",
        "the conversion itself: model, stimulus, output and level.")
    everyday.add_argument("--nam", type=Path, required=True)
    everyday.add_argument("--out", type=Path, required=True)
    everyday.add_argument("--di", type=Path, default=DEFAULT_DI)
    everyday.add_argument("--instrument", choices=tuple(km.INSTRUMENTS),
                          help="instrument classification (default guitar for generated "
                               "rigs, preserve the original for --container). "
                               "Independent of --no-metadata.")
    everyday.add_argument("--cab", choices=("auto",) + CAB_MODES, default="auto",
                          help="cabinet path. `auto` (default) measures the source's own "
                               "render: a **cab-in** source becomes a cab-on rig (a real "
                               "cabinet asset in 0x31/0x41, the amp record derived "
                               "subtractively, the cab swappable), a cab-out (DI) source "
                               "stays Direct Amp. `off` = Direct Amp (the cab magnitude "
                               "baked into the record); `on` = cab-on with --cab-preset; "
                               "`flat` = cab-on with the shipped generated synthetic flat "
                               "control asset. The default cab-on asset is generated "
                               "first-party; a missing asset/row makes auto fall back to "
                               "Direct Amp and say so, while an explicit unknown or changed "
                               "preset is refused.")
    everyday.add_argument("--cab-preset", type=Path, default=None,
                          help="cabinet .kpreset asset: used by --cab on, and an explicit "
                               "override of the default asset under --cab auto (its sha256 "
                               "must match a compiled cab row at --ds; missing, changed or "
                               "uncompiled assets are refused). The default is the "
                               "generated first-party asset " + DEFAULT_CAB_ASSET)
    everyday.add_argument("--dense-drive", action=argparse.BooleanOptionalAction, default=None,
                          help="measure breakup at 40 frequencies and correct drive and record EQ "
                               "by default on eligible automatic C80 rigs. Use --no-dense-drive "
                               "for the original conversion. Gain and volume are unchanged.")
    everyday.add_argument("--drive-correction", action="store_true",
                          help="measure three extra NAM knees to adjust pre-distortion EQ "
                               "on eligible automatic Direct Amp conversions. Keeps scalar Gain. "
                               "Unsupported settings retain stock. Conflicts with non-flat "
                               "--drive and --record-json.")
    everyday.add_argument("--single-cell", action="store_true",
                          help="opt-in renderer-free single-cell path using the reviewer-approved "
                               "revised 89D v2 asset (explicit fallback on unsupported cases; "
                               "bins at/above 11 kHz may be capped to the 26 dB shipping peak "
                               "limit). Rebuilds drive 0x11, record 0x21 and clean-parent "
                               "controls from source measurements. Does not change the default "
                               "path. Conflicts with explicit dense flags, "
                               "--drive-correction, manual drive/record/cab/operating-point "
                               "options and --container.")
    everyday.add_argument("--volume-db", type=float, default=0.0,
                          help="output level trim: offset the amp's `Volume` (1280:3) by this "
                               "many dB (700 units/dB). A level-only control - it does not "
                               "change the record or the tone.")
    everyday.add_argument("--gate", type=int, default=None,
                          help="input noise gate (`input/NoiseGate`, 1152:3) written into a "
                               "rig, in encoder units. The shipped default is the owner's own "
                               "value (measured inert on every metric we have); `--gate 0` "
                               "restores the neutral-cell build.")
    everyday.add_argument("--verbose", action="store_true",
                          help="print every metric the build decided on and what it did with "
                               "it; the same list is written to the report as `decisions`.")
    everyday.add_argument("--json", type=Path, default=None,
                          help="build report (default <out>.json)")

    advanced = ap.add_argument_group(
        "advanced options",
        "renderers and caches, cells and rungs, fixed Gain, strict policies, metadata.")
    advanced.add_argument("--nam-core", type=Path, default=None,
                          help="the NAM core `render` binary (default: this repo's vendor/…"
                               "/build/tools/render). Point it elsewhere to use a core built "
                               "outside the tree.")
    advanced.add_argument("--asset-root", type=Path, default=None,
                          help="resolve relative paths **stored in the table** (cabinet "
                               "assets) against this root instead of this repository. Use it "
                               "to run a table written for another tree; CLI paths are "
                               "unaffected.")
    advanced.add_argument("--work", type=Path, default=None,
                          help="work directory for the source render/measurements (default "
                               "`<out>_work`); giving several builds the same one shares the "
                               "NAM render, the tone renders and the rail check.")
    advanced.add_argument("--cell", choices=("high", "clean", "auto"), default="auto",
                          help="amp cell: `auto` (default - pick from the source's "
                               "playing-level H3), `high` (the calibrated high-gain cell) or "
                               "`clean` (the owner's clean rig's ordinary parameters; it "
                               "bypasses the high-cell class gate).")
    advanced.add_argument("--ds", type=int, default=DEFAULT_DS,
                          help=f"high cell / record DistortionSense rung (default "
                               f"{DEFAULT_DS}; ladder {', '.join(map(str, DS_LADDER))}). The "
                               f"legacy per-NAM H3 law has compiled rows only at 16383 and "
                               f"14336; on other rungs automatic resolution falls back to the "
                               f"Gain map (or the fixed base Gain) where the law does not "
                               f"apply, while an explicit --gain compression composes on any "
                               f"rung. This is not the clean cell's rung -- see --clean-ds.")
    advanced.add_argument("--fixed-gain", type=int, default=None, metavar="N",
                          help="pin the **fixed** Gain to N and recompose the record at it "
                               "(research sweep knob for the far class; see "
                               "docs/CONVERTER.md). Refused with --gain h3/map and with "
                               "--record-json.")
    advanced.add_argument("--strict-record", action="store_true",
                          help="refuse when the composed record does not fit the bank's window "
                               "(~+42 dB) instead of fitting it automatically.")
    advanced.add_argument("--strict-envelope", action="store_true",
                          help="refuse a source outside the calibrated characteristic envelope "
                               "(the default is a warning).")
    advanced.add_argument("--strict-rail", action="store_true",
                          help="refuse a railed source instead of warning (default: warn and "
                               "convert).")
    advanced.add_argument("--force", action="store_true",
                          help="convert even outside the class, silently (the default outside "
                               "the class is a warning).")
    advanced.add_argument("--no-metadata", action="store_true",
                          help="keep the container template's own strings; the default fills "
                               "them from the NAM's metadata, which changes the file bytes.")

    research = ap.add_argument_group(
        "compatibility and research options",
        "isolated experiments and legacy strategies; isolated behind narrow functions and "
        "documented in docs/CONVERTER.md. Nothing here is needed for a normal build.")
    research.add_argument("--gain", choices=("auto", "h3", "map", "compression", "flat"),
                          default="auto",
                          help="amp Gain strategy. `auto` (default) uses the compression rule "
                               "and falls back to the legacy chain where it cannot compose; "
                               "`compression`, `h3`, `map` and `flat` select those strategies "
                               "directly (legacy ones kept for reproducible builds).")
    research.add_argument("--hot-clean", action=argparse.BooleanOptionalAction, default=True,
                          help="with --cell auto, retry clean builds scoring above the cut on "
                               "the hot knee row (experimental; enabled by default; "
                               "--no-hot-clean keeps the selected clean cell regardless of "
                               "score).")
    research.add_argument("--hot-clean-cut", type=float, default=0.7,
                          help="far-build score at which --hot-clean switches the cell "
                               "(default 0.70; experimental).")
    research.add_argument("--h3-offset-db", type=float, default=0.0,
                          help="development knob: shift the per-NAM law's H3 target by this "
                               "many dB (negative = less drive). Recorded in the provenance; "
                               "not for production.")
    research.add_argument("--clean-ds", type=int, default=None,
                          help="with `--cell clean`: use the clean cell compiled at this "
                               "DistortionSense rung (every rung has its own clean-cell law "
                               "and parameters). Default: the shipped clean cell.")
    research.add_argument("--drive", default=DRIVE_FLAT,
                          help=f"pre-shaper drive bank (`0x11`) row: `{DRIVE_FLAT}` (default) "
                               f"or a compiled shape from the table (a missing row is a "
                               f"refusal).")
    research.add_argument("--record-json", type=Path, default=None,
                          help="use this 256-entry record verbatim, skipping S1-S3 "
                               "(tests/offline).")
    research.add_argument("--record-eq-json", type=Path, default=None,
                          help="add a fixed static-EQ curve to the composed record "
                               "(experimental; interpolated and mean-centred so the level does "
                               "not move).")
    research.add_argument("--record-fit", action="store_true",
                          help="experimental: spectrally refine the composed record against "
                               "the fine band-power grid. A cab-on build needs a measured "
                               "fine response for that asset at the selected --ds rung, "
                               "otherwise it refuses visibly. Distinct from the **automatic "
                               "range compensation** every build applies (an over-ceiling "
                               "record is shifted down and Volume compensated); see "
                               "docs/CONVERTER.md.")
    research.add_argument("--fit-record", action="store_true",
                          help="deprecated and does nothing: range fitting is the **default** "
                               "(a record above the bank's window is shifted down by the "
                               "minimum, with the same amount added to amp Volume, so the "
                               "level is held); use --strict-record to refuse instead. This "
                               "flag will be removed in a future release.")
    research.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    research.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    research.add_argument("--rate", type=int, default=44100)
    research.add_argument("--container", type=Path, default=None,
                          help="use this existing rig as the container template instead of "
                               "generating one from char/rig_defaults.json (reference "
                               "cross-check / legacy workflow).")
    return ap


def parse_request(argv=None) -> Request:
    """Parse the command line into a frozen `Request`.

    Spaced and equals-style arguments are both argparse-native. Omitted values
    stay None here; they are resolved to effective settings by `_run` (or by
    `dataclasses.replace` when an automatic switch applies), never by mutating
    this object.
    """
    ns = build_parser().parse_args(argv)
    if ns.fit_record:
        print("WARNING: --fit-record is deprecated and does nothing (range fitting is the "
              "default; use --strict-record to refuse instead). It will be removed in a "
              "future release.", file=sys.stderr)
    return Request(
        nam=ns.nam, di=ns.di, probe=ns.probe, table=ns.table,
        container=ns.container, cab_preset=ns.cab_preset,
        record_json=ns.record_json, record_eq_json=ns.record_eq_json,
        out=ns.out, report_json=ns.json, work=ns.work,
        nam_core=ns.nam_core, asset_root=ns.asset_root,
        rate=ns.rate, ds=ns.ds, cab=ns.cab, drive=ns.drive, cell=ns.cell,
        drive_correction=ns.drive_correction, dense_drive=ns.dense_drive,
        single_cell=ns.single_cell,
        gain=ns.gain, fixed_gain=ns.fixed_gain, h3_offset_db=ns.h3_offset_db,
        volume_db=ns.volume_db, gate=ns.gate, clean_ds=ns.clean_ds,
        hot_clean=ns.hot_clean, hot_clean_cut=ns.hot_clean_cut,
        record_fit=ns.record_fit, fit_record=ns.fit_record,
        force=ns.force, strict_record=ns.strict_record,
        strict_envelope=ns.strict_envelope, strict_rail=ns.strict_rail,
        verbose=ns.verbose, instrument=ns.instrument, no_metadata=ns.no_metadata,
    )




def _run(argv=None) -> int:
    """Parse the command line and run one conversion; 0 on success."""
    req = parse_request(argv)
    return converter.convert(req)


def main(argv=None):
    """CLI wrapper: turn a `Refusal` into a reason and exit status 2.

    The bounded selection sequence inside the converter owns every retry (task
    08); this wrapper only maps the terminal outcomes: a refusal prints once and
    exits 2, a refusal whose report is already written exits quietly.
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args_list)
    except RefusedSilently:
        return 2
    except Refusal as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
