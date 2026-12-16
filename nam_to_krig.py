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
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# The package must be importable when this file runs from anywhere: the repo
# root goes on sys.path before `nam2krig` is imported (the runtime package
# itself never needs it -- it is imported by name from site-packages installs).
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nam2krig import calibration                      # noqa: E402  (table defaults)
from nam2krig import krig_meta as km                   # noqa: E402  (instrument choices)
from nam2krig import converter                        # noqa: E402  (the pipeline)
from nam2krig.errors import Refusal, _RefusedSilently  # noqa: E402
from nam2krig.request import (Request, ResolvedPaths,  # noqa: E402,F401  (CLI types)
                              resolve_paths)

#: Where the NAM core renderer lives by default (build it from the vendor submodule).
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
DEFAULT_DI = ROOT / "fixtures/di441.wav"
DEFAULT_TABLE = ROOT / "char/table.json"
DEFAULT_PROBE = ROOT / "fixtures/probe.wav"

# Re-exported defaults the parser offers and the public surface names.
DEFAULT_DS = calibration.DEFAULT_DS
DRIVE_FLAT = calibration.DRIVE_FLAT
DEFAULT_CAB_ASSET = calibration.DEFAULT_CAB_ASSET
DS_LADDER = (16383, 14336, 12288, 10240, 8192)
CAB_MODES = ("off", "on", "flat")

def build_parser() -> argparse.ArgumentParser:
    """The CLI surface: every accepted command, option and default is preserved here.

    Parsing is separated from per-run state: `parse_request` turns the namespace into a
    frozen `Request`, and `_run` derives effective settings from it without mutating it.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--di", type=Path, default=DEFAULT_DI)
    ap.add_argument("--container", type=Path, default=None,
                    help="use this existing rig as the container template instead of "
                         "generating one from char/rig_defaults.json "
                         "(reference cross-check / legacy workflow)")
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--nam-core", type=Path, default=None,
                    help="the NAM core `render` binary (default: this repo's "
                         "vendor/…/build/tools/render). Point it elsewhere to use a core built "
                         "outside the tree.")
    ap.add_argument("--asset-root", type=Path, default=None,
                    help="resolve relative paths **stored in the table** (cabinet assets) against "
                         "this root instead of this repository. Use it to run a table written for "
                         "another tree; CLI paths are unaffected.")
    ap.add_argument("--rate", type=int, default=44100)
    ap.add_argument("--ds", type=int, default=DEFAULT_DS,
                    help=f"high cell / record DistortionSense rung (default {DEFAULT_DS}; ladder "
                         f"{', '.join(map(str, DS_LADDER))}). The high cell's Gain law is compiled "
                         f"at 16383 and 14336; other rungs build with the fixed base Gain. This is "
                         f"not the clean cell's rung -- see --clean-ds")
    ap.add_argument("--json", type=Path, default=None, help="build report (default <out>.json)")
    ap.add_argument("--record-json", type=Path, default=None,
                    help="use this 256-entry record verbatim, skipping S1-S3 (tests/offline)")
    ap.add_argument("--force", action="store_true",
                    help="convert even outside the class, silently (now the default is a warning)")
    ap.add_argument("--fit-record", action="store_true",
                    help="accepted for compatibility: fitting is now the **default** (a record above the "
                         "bank's window is shifted down by the minimum, with the same amount added to amp "
                         "Volume, so the level is held); use --strict-record to refuse instead")
    ap.add_argument("--verbose", action="store_true",
                    help="print every metric the build decided on and what it did with it (rail, class "
                         "gate, cell, Gain law, composed record, fit, guards, far score, hot-row switch, "
                         "read-back); the same list is written to the report as `decisions`")
    ap.add_argument("--instrument", choices=tuple(km.INSTRUMENTS),
                    help="instrument classification (default guitar for generated rigs, "
                         "preserve the original for --container). Independent of --no-metadata.")
    ap.add_argument("--no-metadata", action="store_true",
                    help="keep the container template's own strings; the "
                         "default fills them from the NAM's metadata, which changes the file bytes")
    ap.add_argument("--record-eq-json", type=Path, default=None,
                    help="add a fixed correction to the composed record: a JSON `{\"hz\": [...], "
                         "\"db\": [...]}` curve, interpolated onto the record's 86.13 Hz bins and "
                         "mean-centred so the level does not move (the static-EQ experiment's knob)")
    ap.add_argument("--strict-record", action="store_true",
                    help="refuse when the composed record does not fit the bank's window (~+42 dB) instead "
                         "of fitting it")
    ap.add_argument("--strict-envelope", action="store_true",
                    help="refuse a source outside the calibrated characteristic envelope (the "
                         "default is a warning: the ear rated most of them 7-9)")
    ap.add_argument("--strict-rail", action="store_true",
                    help="refuse a railed source instead of warning (default: warn and convert)")
    ap.add_argument("--cab", choices=("auto",) + CAB_MODES, default="auto",
                    help="cabinet path. `auto` (default) measures the source's own render: a "
                         "**cab-in** source becomes a cab-on rig (a real cabinet asset in "
                         "0x31/0x41, the amp record derived subtractively, the cab swappable — the "
                         "legacy krig shape), a cab-out (DI) source stays Direct-Amp. `off` = "
                         "Direct-Amp (the old default, the cab magnitude baked into the record); "
                         "`on` = cab-on with --cab-preset; `flat` = cab-on with a flat cabinet "
                         "record. An amp label keeps auto in Direct Amp mode unless a preset is specified.")
    ap.add_argument("--drive", default=DRIVE_FLAT,
                    help=f"pre-shaper drive bank (`0x11`) row: `{DRIVE_FLAT}` (default) or a "
                         f"compiled shape from the table (a missing row is a refusal)")
    ap.add_argument("--cab-preset", type=Path, default=None,
                    help="cabinet .kpreset asset: used by --cab on, and an explicit override of "
                         "the default asset under --cab auto (its sha256 must match a compiled cab "
                         "row at --ds). The default is " + DEFAULT_CAB_ASSET)
    ap.add_argument("--work", type=Path, default=None,
                    help="work directory for the source render/measurements (default `<out>_work`); "
                         "giving several builds the same one shares the NAM render, the tone renders "
                         "and the rail check")
    ap.add_argument("--h3-offset-db", type=float, default=0.0,
                    help="development knob: shift the per-NAM law's H3 target by this many dB (negative = "
                         "less drive). Recorded in the provenance; not for production")
    ap.add_argument("--volume-db", type=float, default=0.0,
                    help="output level trim: offset the amp's `Volume` (1280:3) by this many dB "
                         "(700 units/dB). A level-only control — it does not change the record or "
                         "the tone. Use it to match another rig's loudness instead of cranking the "
                         "device's output (which adds analogue noise).")
    ap.add_argument("--gate", type=int, default=None,
                    help="input noise gate (`input/NoiseGate`, 1152:3) written into the rig; "
                         "the neutral cell's value is 0 (the `--gate` default is the shipped "
                         "policy, see the docstring). The gate is a downward expander: it is "
                         "inert on a clean digital signal but lifts crest in the engine")
    ap.add_argument("--hot-clean", action="store_true", default=True,
                    help="with --cell auto, retry clean builds at or above the score threshold "
                         "using --ds 12288 (enabled by default)")
    ap.add_argument("--no-hot-clean", dest="hot_clean", action="store_false",
                    help="keep the selected clean cell regardless of score")
    ap.add_argument("--hot-clean-cut", type=float, default=0.7,
                    help="far-build score at which --hot-clean switches the cell (default 0.70)")
    ap.add_argument("--clean-ds", type=int, default=None,
                    help="with `--cell clean`: use the clean cell compiled at this DistortionSense "
                         "rung (16383/14336/12288/10240/8192; every rung has a clean-cell law and "
                         "its own parameters). Default: the shipped clean cell (DS 8192, the "
                         "ear-validated one). This selects the *clean* cell's rung; `--ds` still "
                         "selects the record/high-cell rung.")
    ap.add_argument("--cell", choices=("high", "clean", "auto"), default="auto",
                    help="amp cell: `auto` (default — pick from the source's playing-level H3: the "
                         "high cell for a driven source, the clean cell for a clean one), `high` "
                         "(the calibrated high-gain cell), or `clean` (the owner's clean rig's "
                         "ordinary parameters). The clean cell bypasses the high-cell class gate.")
    ap.add_argument("--gain", choices=("auto", "h3", "map", "compression", "flat"), default="auto",
                    help="amp Gain: `auto` (default — the **compression rule**: one source-only "
                         "straight line `Gain = 179.55*(-knee) + 736` from the 220 Hz stepped-swell "
                         "compression knee; falls back to the legacy H3 law / Gain map / fixed "
                         "base on paths or rungs where compression cannot compose), `compression` "
                         "(force the compression rule), `h3` (force the legacy per-NAM H3 law; "
                         "refuses where it cannot resolve), `map` (the legacy Gain map `Gain = "
                         "f(source H3 growth slope)`, per-Gain record at the mapped Gain), or "
                         "`flat` (the fixed base Gain, the archival reproducible build). The "
                         "law/map require --drive flat; compression needs the per-Gain rows in "
                         "the selected cell and --ds where they exist")
    ap.add_argument("--record-fit", action="store_true",
                    help="opt-in experiment: fit the 256-bin record to the fine band target "
                         "through the player's minimum-phase response model (default: the "
                         "point-sampled 86 Hz-bin record)")
    ap.add_argument("--fixed-gain", type=int, default=None, metavar="N",
                    help="pin the **fixed** Gain to N and recompose the record at it (the band "
                         "power target is per-Gain, `R(G) = p_nam - p_flat(G)`). This is the sweep "
                         "knob for the far class: a fixed-Gain build sits on the shaper's plateau, "
                         "so the 'too much gain' notes need a sweep of the constant "
                         "(12000/10000/8000/6000), not a +-2 dB trim. Refused with --gain h3/map "
                         "and with --record-json")
    return ap


def parse_request(argv=None) -> Request:
    """Parse the command line into a frozen `Request`.

    Spaced and equals-style arguments are both argparse-native. Omitted values
    stay None here; they are resolved to effective settings by `_run` (or by
    `dataclasses.replace` when an automatic switch applies), never by mutating
    this object.
    """
    ns = build_parser().parse_args(argv)
    return Request(
        nam=ns.nam, di=ns.di, probe=ns.probe, table=ns.table,
        container=ns.container, cab_preset=ns.cab_preset,
        record_json=ns.record_json, record_eq_json=ns.record_eq_json,
        out=ns.out, report_json=ns.json, work=ns.work,
        nam_core=ns.nam_core, asset_root=ns.asset_root,
        rate=ns.rate, ds=ns.ds, cab=ns.cab, drive=ns.drive, cell=ns.cell,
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
    except _RefusedSilently:
        return 2
    except Refusal as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
