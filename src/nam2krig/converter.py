#!/usr/bin/env python3
"""The conversion pipeline: one readable pass from request to published rig.

Task 09 of the refactor handover moved the orchestration out of the root CLI so
the command line keeps only argument parsing, request construction, invoking
this module and mapping outcomes to CLI output and exit status. The runtime
package never imports the CLI; every acquisition, decision, policy and format
call below goes to its owning module:

    nam2krig.calibration   table / cabinet / drive rows      nam2krig.measurements  render + measures
    nam2krig.record        record composition                nam2krig.decisions     solvers + policy
    nam2krig.validation    guards + class envelope           nam2krig.report        trace/refusal formatting
    nam2krig.build_rig     bank assembly                     nam2krig.krig_meta     string metadata
    nam2krig.gen_container container skeleton                nam2krig.far_score     build-distance advice
    nam2krig.record_fit    range fit + fine refinement       nam2krig.request       typed request + paths

The reading order of `convert` is the conversion itself:

    1 validate request and load calibration          (load_inputs)
    2 supplied-record branch converges before writing (check_supplied_record)
    3 render or load the source signals               (render_sources)
    4 measure source and determine cabinet path      (in load_inputs / render_sources)
    5 select operating point and compose candidate   (select_and_compose, incl. guards + range fit)
    6 resolve eligible retries                       (inside select_and_compose: the bounded sequence)
    7 apply final volume trim and direct headroom    (apply_volume_trim, apply_direct_headroom)
    8 build temporary rig, verify, write metadata, verify again  (build_verify_publish)
    9 publish verified rig and report the outcome    (write_report)

Every major decision is one named function call; stages communicate through the
small frozen results below -- never through a mutable dict of unspecified keys.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from tonekemper.formats import inspect_file

from nam2krig import build_rig as br
from nam2krig import calibration
from nam2krig import decisions
from nam2krig import far_score as fs
from nam2krig import gen_container
from nam2krig import krig_events as ke
from nam2krig import krig_meta as km
from nam2krig import measurements
from nam2krig import n1_measure as m
from nam2krig import record_fit as rf
from nam2krig import record as record_ops
from nam2krig import nam_source_check as nsc
from nam2krig import validation
from nam2krig.validation import check_class, guard_values
from nam2krig.errors import GainUnavailable, Refusal, _RefusedSilently
from nam2krig.request import (Request, ResolvedPaths, resolve_paths,
                              _check_input_collision)
from nam2krig.report import build_trace, operating_point_dict, print_trace, write_refusal
from nam2krig.measurements import (GAIN_REF_HZ, GAIN_REF_LEVEL_DBFS, GAIN_TONE_S,
                                   GAIN_MAP_HZ, GAIN_MAP_LEVELS)

#: Where this checkout lives; table-relative assets and the open-case register
#: resolve against it, so a run works from any working directory.
ROOT = Path(__file__).resolve().parents[2]
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
SHIPPED_TABLE = ROOT / "char" / "table.json"

DEFAULT_DS = calibration.DEFAULT_DS
CAB_SPLIT = "R_amp = p_nam - p_flat(cab)"
FLAT = tuple([br.FLAT_UNIT] * 256)
CAB_ON_PARAMS = calibration.CAB_ON_PARAMS
#: The input noise gate written into a rig (`input/NoiseGate`, 1152:3): the owner's
#: own rig's value, inert on every measured metric (see root CLI comment history);
#: `--gate 0` restores the neutral-cell build.
DEFAULT_GATE = 10100
#: Fine-record fit weight floor: the reference DI has little energy below ~86 Hz.
RECORD_FIT_LOW_HZ = 90.0
RECORD_FIT_LOW_BOOST_DB = 10.0
#: `--hot-clean`'s fixed row is the wrong operating point when this far (dB) from
#: the source's playing-level H3; 8 dB covers the six ear-rated cases.
HOT_DRIVE_ERR_DB = 8.0
RECORD_CEILING_DB = record_ops.RECORD_CEILING_DB
VOLUME_UNITS_PER_DB = record_ops.VOLUME_UNITS_PER_DB
COMPRESSION_GAIN_SLOPE = decisions.COMPRESSION_GAIN_SLOPE
COMPRESSION_GAIN_INTERCEPT = decisions.COMPRESSION_GAIN_INTERCEPT
GAIN_MAP_NODES = decisions.GAIN_MAP_NODES
HOT_CLEAN_MIN_H3_DBC = decisions.HOT_CLEAN_MIN_H3_DBC

RAIL_REFUSAL = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot represent it, and this will not translate")
RAIL_WARNING = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot be its transfer function, so expect a poor transfer")

sha256_file = measurements.sha256_file



def _decide(fn, *args, **kwargs):
    """Run a pure decision, mapping its error onto this pipeline's refusal type."""
    try:
        return fn(*args, **kwargs)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc


def _load_calibration(path: Path, rate: int, ds: int) -> calibration.Calibration:
    """One parse per conversion: the cell row, cab row and drive row share it."""
    try:
        return calibration.Calibration.load(path, rate, ds)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))


def measure_h3_target(nam: Path, nam_rate: int, work: Path,
                      level_dbfs: float = GAIN_REF_LEVEL_DBFS,
                      nam_core: Path | None = None) -> dict:
    """The H3 acquisition lives in `nam2krig.measurements.harmonics`."""
    return measurements.harmonics(nam, nam_rate, work, level_dbfs=level_dbfs,
                                  nam_core=nam_core).as_dict()


def measure_h3_growth(nam: Path, nam_rate: int, work: Path,
                      nam_core: Path | None = None) -> dict:
    """The Gain map's slope acquisition lives in `nam2krig.measurements.h3_growth`."""
    return measurements.h3_growth(nam, nam_rate, work, nam_core=nam_core).as_dict()


def measure_swell_knee(nam: Path, nam_rate: int, work: Path,
                       nam_core: Path | None = None) -> dict:
    """Acquisition and the pure knee calculation live in `nam2krig.measurements`."""
    try:
        return measurements.acquire_swell(nam, nam_rate, work,
                                          nam_core=nam_core).as_dict()
    except measurements.MeasurementError as exc:
        raise Refusal(str(exc))


def render_nam(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
               work: Path, nam_core: Path | None = None) -> dict:
    """The render stage lives in `nam2krig.measurements.render_work`."""
    return measurements.render_work(nam, di, probe, nam_rate, rate, work,
                                    nam_core=nam_core)


def measure_nam(nam_out: Path, di: Path) -> list[float | None]:
    """The H1 transfer lives in `nam2krig.measurements.h1_transfer`."""
    return measurements.h1_transfer(nam_out, di)


def measure_nam_power(nam_out: Path) -> list[float]:
    """Band power lives in `nam2krig.measurements.band_power`."""
    return measurements.band_power(nam_out)


def measure_nam_fine_power(nam_out: Path, fine: dict) -> list[float] | None:
    """The optional fine grid lives in `nam2krig.measurements.fine_band_power`."""
    return measurements.fine_band_power(nam_out, fine)


def nam_metrics(nam_out: Path, probe_out: Path, nam_rate: int, row: dict) -> dict:
    """Dynamics/crest/decay live in `nam2krig.measurements.dynamics`; the table's
    flat-probe reference is calibration data supplied by the caller."""
    return measurements.dynamics(nam_out, probe_out, nam_rate,
                                 row.get("flat_probe_rms_dbfs")).as_dict()


def compose_record(p_nam, row: dict) -> list[float]:
    """Composition lives in `nam2krig.record`."""
    return record_ops.compose_record(p_nam, row)


def compose_fixed_gain(p_nam, table: dict, gain: int,
                       cab_add: list[float] | None = None,
                       want_fine: bool = True) -> dict:
    try:
        return record_ops.compose_fixed_gain(p_nam, table, gain, cab_add,
                                             want_fine=want_fine)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc)) from exc


def compose_cell_gain(p_nam, table: dict, cell: str, cc: dict | None, gain: int,
                      cab_add: list[float] | None = None,
                      want_fine: bool = True) -> dict:
    try:
        return record_ops.compose_cell_gain(p_nam, table, cell, cc, gain, cab_add,
                                            want_fine=want_fine)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc)) from exc


def apply_record_eq(record: list[float], spec: dict, rate: int) -> tuple[list[float], dict]:
    try:
        return record_ops.apply_record_eq(record, spec, rate)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc)) from exc











def build_rig(record: list[float], row: dict, container: Path, out: Path,
              cab_row: dict | None = None, drive: dict | None = None,
              gain_override: int | None = None, gate: int | None = None,
              rig_volume: int | None = None) -> dict:
    """Assemble the rig from bank plans. `cab_row` selects the cab-enabled path
    (asset banks, cabinet on); `drive` is a pre-shaper row written to `0x11`.

    Banks: `0x21` is always the computed record; with `cab_row` the two cabinet
    banks are the asset's own records verbatim and `0x41` its companion, without
    it they are computed (`0x41 := 0x11`, inert but kept by convention)."""
    bins = tuple(br.FLAT_UNIT * 10.0 ** (v / 20.0) for v in record)
    drive_bins = (FLAT if drive is None
                  else tuple(br.FLAT_UNIT * 10.0 ** (v / 20.0) for v in drive["bins_db"]))
    plans = {
        0x21: br.BankPlan("derive", bins),
        0x31: br.BankPlan("derive", FLAT),
        0x11: br.BankPlan("derive", drive_bins),
        0x41: br.BankPlan("derive", drive_bins, reason="0x41 := 0x11 (computed convention)"),
    }
    explicit = {}
    for unit, values in row["param_units"].items():
        for index, value in enumerate(values):
            explicit[(int(unit), index)] = int(value)
    for key, value in (row.get("cabinet") or {}).items():
        unit, index = key.split(":")
        explicit[(int(unit), int(index))] = int(value)
    if gain_override is not None:
        # the law's Gain replaces the table's fixed 12000 in both amp Gain fields
        # (`1280:4` and its `*Original` twin `1280:13`). Nothing else in the cell moves.
        explicit[(1280, 4)] = int(gain_override)
        explicit[(1280, 13)] = int(gain_override)
    if gate is not None:
        # the input noise gate (`input/NoiseGate`, 1152:3); the neutral cell ships 0
        explicit[(1152, 3)] = int(gate)
    if rig_volume is not None:
        # direct-amp headroom correction writes only Rig Volume 513:0 through
        # the existing explicit override path; every other 513 entry stays.
        explicit[(513, 0)] = int(rig_volume)
    note = "nam_to_krig (band-power record, cabinet off, all banks computed)"
    if drive is not None:
        note = (f"nam_to_krig (band-power record, cabinet "
                f"{'on' if cab_row else 'off'}, drive {drive.get('id', 'drive')} in 0x11)")
    if cab_row is not None:
        preset = Path(cab_row["preset_path"])
        plans[0x31] = br.BankPlan("asset", source=preset,
                                  reason="cabinet asset, verbatim (IR-like input)")
        plans[0x41] = br.BankPlan("asset", source=preset,
                                  reason="cabinet asset companion, verbatim")
        for key, value in CAB_ON_PARAMS.items():
            unit, index = key.split(":")
            explicit[(int(unit), int(index))] = int(value)
        note = (f"nam_to_krig (band-power record, cabinet on = 1/1, asset "
                f"{cab_row['asset']['name']}, split {CAB_SPLIT})")
    result = br.build_rig(container, out, plans=plans, explicit_params=explicit,
                          note=note, write_report=False)
    return result.report


def verify(rig: Path, record: list[float], row: dict, report: dict,
           cab_row: dict | None = None, drive: dict | None = None) -> dict:
    """Read-back verification: every computed bank within 0.05 dB rms of the
    requested curve, asset banks byte-identical to the preset, structure valid."""
    worst = 0.0
    for bank in ("0x11", "0x21", "0x31", "0x41"):
        info = report["banks"][bank]
        if info["bins"] is None:          # an asset bank carries no requested curve
            continue
        worst = max(worst, info["bins"]["rms_db_vs_request"], info["bins"]["max_db_vs_request"])
    if report["banks"]["0x21"]["bins"]["rms_db_vs_request"] > 0.05:
        # A **known** refusal: the composed curve needs more range than the 7-bit
        # bank carries. It is arithmetic, not an envelope guess.
        raise Refusal(
            f"the composed record cannot be represented in the 7-bit profile bank: read-back 0x21 "
            f"rms {report['banks']['0x21']['bins']['rms_db_vs_request']:.4f} dB against the requested "
            f"curve (limit 0.05). The source needs more dynamic range than the format carries")
    if drive is not None and report["banks"]["0x11"]["bins"]["rms_db_vs_request"] > 0.05:
        raise Refusal(f"drive row {drive.get('id', 'drive')}: read-back 0x11 rms "
                      f"{report['banks']['0x11']['bins']['rms_db_vs_request']} dB exceeds 0.05")
    cab_blocks = {}
    if cab_row is not None:
        for bank in (0x31, 0x41):
            label = f"0x{bank:02x}"
            info = report["banks"][label]
            if info["provenance"] != "asset" or info["mode"] != "asset":
                raise Refusal(f"{label}: provenance {info['provenance']} / mode "
                              f"{info['mode']}, expected asset")
            want = cab_row["asset"]["blocks"][label]["md5"]
            if info["block"]["md5"] != want:
                raise Refusal(f"{label}: md5 {info['block']['md5']} != the preset's {want}")
            cab_blocks[label] = want
    info = inspect_file(rig)
    if not info.get("valid"):
        raise Refusal(f"structural validation failed: {info.get('errors')}")
    if info.get("warnings"):
        raise Refusal(f"structural warnings: {info['warnings']}")
    return {"worst_bin_rms_db": round(worst, 5), "structure_valid": True,
            "structure_warnings": [], "structure_errors": [],
            "cab_blocks_md5": cab_blocks}


def hot_row_drive_error(table: dict, h3_play: float | None) -> float | None:
    """The hot row's fixed operating point minus the source's playing-level H3."""
    hr = table.get("hot_row") or {}
    rows = hr.get("rows") or []
    if not rows or h3_play is None:
        return None
    g = int(hr.get("fixed_gain", 12000))
    row = min(rows, key=lambda r: abs(int(r["gain"]) - g))
    return round(float(row["A_30_dbc"]) - float(h3_play), 2)


def hot_clean_applies(req, gain_prov: dict | None, table: dict, far: dict) -> bool:
    """`--hot-clean` (default on): a clean-cell source the far score puts above the
    cut goes to the hot knee row. The gate is the far score plus a hot-enough
    source floor; both fitted numbers live in `nam2krig.decisions`.
    """
    h3 = (gain_prov or {}).get("h3_playing_level")
    decision = decisions.hot_clean_eligible(
        mode=(gain_prov or {}).get("mode"), cell=(gain_prov or {}).get("cell"),
        requested_cell=getattr(req, "cell", "auto"), h3_play_dbc=h3,
        ds=int(table.get("ds", DEFAULT_DS)), score=(far or {}).get("score"),
        cut=float(getattr(req, "hot_clean_cut", 0.7)),
        enabled=bool(getattr(req, "hot_clean", False))
        and not os.environ.get("NAM_HOT_CLEAN_OFF"))
    return bool(decision.applies)


def suppress_far_advice(far: dict) -> dict:
    """No advice from a cab-on build: the far score was fitted on cab-off conversions."""
    return dict(far, far_advised=False, refine_advised=False, cab_on_uncalibrated=True)



def drive_provision(entry, row):
    """The `0x11` pre-shaper bank's provenance block for one rung's drive row."""
    return {
        "id": entry["id"],
        "description": entry.get("description"),
        "recipe": entry.get("recipe"),
        "bins_db_min_max": [round(min(entry["bins_db"][1:]), 3),
                            round(max(entry["bins_db"][1:]), 3)],
        "row": {"id": row["id"], "ds": int(row["ds"]),
                "kind": row.get("kind"),
                "asset_sha256": row.get("asset_sha256"),
                "level_offset_db": float(row["level_offset_db"]),
                "delivered": row.get("delivered")},
        "stage": "pre-shaper `0x11` (a separate stage from the record)",
        "convention": ("bins encoded with the computed neutral header and the flat DC unit; "
                       "cab-off also writes 0x41 := 0x11 (measured inert)"),
    }


def cab_provision(cab, mode):
    """The cabinet asset's provenance block for one rung's cab row."""
    return {
        "mode": mode,
        "cabinet": cab["cabinet"],
        "asset": {"name": cab["asset"]["name"],
                  "sha256": cab["asset"]["sha256"],
                  "path": cab["asset"]["path"],
                  "blocks": cab["asset"]["blocks"]},
        "row": {"id": cab["id"], "ds": int(cab["ds"]),
                "kind": cab.get("kind"),
                "composed": bool(cab.get("composed")),
                "measured_ds": int(cab.get("measured_ds", cab["ds"])),
                "p_flat_row": (cab.get("cache") or {}).get("flat_cell"),
                "split": CAB_SPLIT,
                "level_offset_db": cab["level_offset_db"],
                "delivered": cab.get("delivered"),
                "hf_excess_db": cab.get("hf_excess_db")},
        "banks": {"0x11": "computed", "0x21": "computed",
                  "0x31": "asset", "0x41": "asset"},
        "note": ("0x31/0x41 are the cabinet asset carried verbatim (an IR-like input, "
                 "not a profile bank); 0x41 is the cabinet's companion here, not 0x11"),
    }




gain_from_slope = decisions.gain_from_slope
gain_from_compression = decisions.gain_from_compression

@dataclass(frozen=True, kw_only=True)
class SelectionSpec:
    """One bounded selection attempt: local overlays on the request.

    The selection sequence applies these to *copies* of the request and table --
    never by rewriting argv or recursing. `legacy_chain` skips compression in the
    mode resolution (the old `NAM_GAIN_LEGACY_AUTO` hook, now explicit); `ds` /
    `clean_ds` re-validate the table at another rung via `Calibration.at_ds`;
    `hot_alt` marks a hot-clean alternative attempt.
    """

    gain: str | None = None
    cell: str | None = None
    ds: int | None = None
    clean_ds: int | None = None
    legacy_chain: bool = False
    hot_alt: str | None = None          # "fitted" / "hot"

    def describe(self) -> dict:
        return {"gain": self.gain, "cell": self.cell, "ds": self.ds,
                "clean_ds": self.clean_ds, "legacy_chain": self.legacy_chain,
                "hot_alt": self.hot_alt}



@dataclass(frozen=True, kw_only=True)
class AttemptResult:
    """One successful selection attempt: everything S4 and the report need.

    Values are captured *inside* the attempt (its own request overlay, its own
    table copy, its own composed record), so attempts never share mutable state
    and the winner's facts reach the pipeline unchanged."""

    gain_decision: object = None
    spec: SelectionSpec
    gain_mode: str
    cell_mode: str
    a_req: object
    table: dict
    gain_prov: dict
    gain_override: int | None
    record: list[float]
    measured: dict
    guards: dict
    guard_reasons: list
    guards_enforced: bool
    forced: bool
    record_offset: dict
    fixed_sweep: dict | None
    p_flat_fine_target: list | None
    record_fine: dict
    record_eq: dict | None
    op_cell: object = None
    op_switch: object = None
    op_knee: object = None
    op_raw: int | None = None
    op_applied: int | None = None
    op_clamped: str | None = None
    op_cell_requested: str | None = None
    op_cell_reason: str | None = None
    # the winning attempt's *effective* decision: the report renders
    # these, never the prelude's proposal nor a failed alternative's.
    gain_decision: object = None
    law_block: tuple = ()
    cab_row: object = None
    drive_entry: object = None
    drive_row: object = None




# ---------------------------------------------------------------------------
# Stage results: small frozen records, explicit fields, never mutated in place.
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class LoadedInputs:
    """Stage 1: the request as resolved, every loaded input and first-pass decision."""

    req: Request
    nam_core: Path
    asset_root: Path
    resolved: ResolvedPaths
    out: Path
    json_path: Path
    prov_path: Path
    work: Path
    build_path: Path
    container_path: Path
    container_tmp: object
    container_generated: bool
    container_sha_generated: str | None
    nam_info: dict
    nam_rate: int
    cal: calibration.Calibration
    table: dict
    gain_law: dict | None
    cab_decision: object
    gain_decision: object = None
    gain_mode: str = "flat"
    cell_mode: str = "high"
    op_cab: object = None
    cab_auto: dict | None
    cab_class_render: dict | None
    cab_row: dict | None
    cab_add: list | None
    cab_add_fine: list | None
    drive_entry: dict | None
    drive_row: dict | None
    cab_prov: dict | None
    drive_prov: dict | None
    di_x: object
    law_block: list = field(default_factory=list)
    cell_reason_initial: str | None = None
    op_cell_reason: str | None = None
    prelude_gain_mode: str = "flat"
    prelude_cell_mode: str = "high"
    s0_guards: dict | None = None
    s0_guard_reasons: list | None = None
    forced_s0: bool = False
    supplied_record: list | None = None


@dataclass(frozen=True, kw_only=True)
class RenderedSource:
    """Stage 3: the rendered paths, the rail verdict and the source measurements."""

    paths: dict
    rail: dict | None
    rail_status: str
    rail_warning: str | None
    rail_reasons: list
    forced_rail: bool
    h_nam: list | None
    p_nam: list | None
    fine_spec: dict | None
    p_nam_fine: list | None
    obs: object = None          # the typed SourceMeasurements the stages read


@dataclass
class ComposeScratch:
    """What one composition attempt produces."""

    record: list | None = None
    table: dict | None = None
    gain_prov: dict | None = None
    gain_override: int | None = None
    op_cell: object = None
    op_switch: object = None
    op_knee: object = None
    op_raw: int | None = None
    op_applied: int | None = None
    op_clamped: str | None = None
    p_flat_fine_target: list | None = None
    fixed_sweep: dict | None = None
    guards_enforced: bool = True
    record_fine: dict = field(default_factory=lambda: {"applied": False})
    record_eq: dict | None = None


@dataclass(frozen=True, kw_only=True)
class Selected:
    """Stage 4-7: the winning attempt plus everything the build and report read.

    The values are the *winning* attempt's effective decision:
    the Gain decision and its blockers, the guards state, the cabinet/drive rows
    of the rung that composed and the sequence's own history.
    """

    attempt: AttemptResult
    history: list
    hot_info: dict | None
    far: dict | None
    cab_row: dict | None
    drive_entry: dict | None
    drive_row: dict | None
    cab_prov: dict | None
    drive_prov: dict | None
    gain_decision: object
    law_block: list
    gain_mode: str
    cell_mode: str
    guards_enforced: bool
    guards: dict
    guard_reasons: list
    measured: dict
    forced: bool
    rail: dict | None
    rail_status: str
    rail_warning: str | None
    rail_reasons: list
    headroom: object = None


@dataclass(frozen=True, kw_only=True)
class PublishedRig:
    """Stage 8: the verified rig's read-back checks and metadata outcome."""

    checks: dict
    report: dict
    source_meta: dict
    meta_written: dict
    instrument: str | None


# ---------------------------------------------------------------------------
# Stage 1: validate the request, load the calibration and resolve first-pass choices.
# ---------------------------------------------------------------------------

def load_inputs(req: Request, *, emit=print) -> LoadedInputs:
    # Static option validation (no measurement, no writes): an explicit preset is only
    # meaningful for --cab on|auto, and --cab on must name the asset to ship.
    if req.cab in ("off", "flat") and req.cab_preset is not None:
        raise Refusal(f"--cab-preset is only used with --cab on|auto (got --cab {req.cab})")
    if req.cab == "on" and req.cab_preset is None:
        raise Refusal("--cab on needs --cab-preset PATH (the cabinet asset to ship)")

    # Effective runtime paths: an explicit request wins; nothing is written back to a
    # module global, so consecutive runs in one process each see their own defaults.
    nam_core = NAM_CORE if req.nam_core is None else Path(req.nam_core)
    asset_root = ROOT if req.asset_root is None else Path(req.asset_root)

    # Output, JSON, provenance and work paths are derived once here; the collision
    # checks inside run before any write, including a refusal report. The effective
    # renderer is an input too: an output must never alias it.
    resolved = resolve_paths(req, nam_core=nam_core)
    out = resolved.out
    json_path = resolved.report_json
    prov_path = resolved.provenance
    work = resolved.work
    # The rig is written to a sibling temp file and renamed only after verification, so a
    # failed build never truncates a rig that is already at `out` (atomic replace).
    build_path = resolved.build
    record_fine = {"applied": False}

    # ---- S0 preflight: every external dependency, before anything runs --------------
    # A missing tool or input file must be a clean refusal, never a subprocess traceback.
    if shutil.which("ffmpeg") is None:
        raise Refusal("ffmpeg is not on PATH (the converter reads and resamples audio with it; "
                      "install ffmpeg with soxr support)")
    # ---- container: generated from first-party defaults unless one is given -------
    _container_tmp = None
    container_sha_generated = None
    if req.container is not None:
        container_path = Path(req.container)
    else:
        try:
            generated = gen_container.generate()
        except gen_container.GenError as exc:
            raise Refusal(f"cannot generate the container from char/rig_defaults.json: {exc}")
        _container_tmp = tempfile.TemporaryDirectory(prefix="nam2krig-container-")
        container_path = Path(_container_tmp.name) / "generated_container.krig"
        container_path.write_bytes(generated)
        container_sha_generated = hashlib.sha256(generated).hexdigest()
    container_generated = container_sha_generated is not None

    for p, label in ([(req.di, "--di")] + ([(req.container, "--container")]
                                             if not container_generated else [])):
        if not Path(p).is_file():
            hint = ""
            if label == "--di":
                hint = ("\n  a stimulus is required (the record is measured on it). Fetch the "
                        "reference with\n    python3 fetch_reference_di.py\n"
                        "  or pass --di with any DI you have. It is not bundled: see "
                        "README.md (Get the reference recording).")
            raise Refusal(f"{label} not found: {p}{hint}")
    if req.record_json is None:
        # the probe and the NAM core are only needed by a real render pass
        if not Path(req.probe).is_file():
            raise Refusal(f"--probe not found: {req.probe}")
        if not Path(nam_core).is_file():
            raise Refusal(f"NAM core render binary not found: {nam_core} — build it from the "
                          f"vendor/NeuralAmpModelerPlugin submodule (see README)")

    # ---- S0: validate -------------------------------------------------------------
    if not req.nam.is_file():
        raise Refusal(f"NAM not found: {req.nam}")
    nam_info = inspect_file(req.nam)
    if not nam_info.get("valid"):
        raise Refusal(f"NAM is not valid: {nam_info.get('errors')}")
    nam_rate = int(nam_info["nam"]["sample_rate"] or 48000)
    if nam_rate not in (44100, 48000):
        raise Refusal(f"NAM sample rate {nam_rate} is not supported (44.1/48 k only)")
    # a NAM of a different rate is out of the calibrated class unless forced
    cal = _load_calibration(req.table, req.rate, req.ds)   # one parse per conversion
    table = cal.row
    gain_law = table.get("gain_law")

    # ---- resolve --cab auto from the source's *measured* class ---------------------
    # The decision lives in `nam2krig.decisions.decide_cabinet`; this block keeps the
    # acquisition (the shared render, the model metadata) and applies the effective settings.
    # `amp_cab` NAMs become cab-on rigs (the legacy krig shape: a real, swappable cabinet in
    # 0x31/0x41 and the amp record derived subtractively). The class comes from the model's own
    # render (5-10 k / 1-3 k against the gain trend), which is the corpus rule — `gear_type` is
    # only 93 % right. An explicit --cab-preset with auto forces cab-on with that asset.
    cab_decision = None   # the cabinet decision bundle; resolved once in stage 1
    cab_auto = None
    cab_class_render = None   # the cab-classification render, reused by S1 when present
    if req.cab == "auto":
        if req.record_json is not None:
            cab_decision = decisions.decide_cabinet("auto", record_supplied=True)
        elif req.cab_preset is not None:
            cab_decision = decisions.decide_cabinet("auto", explicit_preset=req.cab_preset)
        else:
            # one render serves both the cabinet classification and S1/S2 measurement
            cab_class_render = render_nam(req.nam, req.di, req.probe, nam_rate, req.rate,
                                          work, nam_core=nam_core)
            paths = cab_class_render
            meta = (nam_info.get("nam") or {}).get("metadata") or {}
            ratio, reason = measurements.hf_ratio(paths["nam_out"], req.rate)
            cab_decision = decisions.decide_cabinet(
                "auto", metadata_gain=meta.get("gain"), gear_type=meta.get("gear_type"),
                hf=measurements.HFRatio(ratio_db=ratio, reason=reason),
                default_preset=cal.default_cab_preset(asset_root=asset_root))
        cab_auto = cab_decision.as_dict()
        if cab_decision.effective == "on" and cab_decision.asset is not None:
            req = replace(req, cab="on", cab_preset=cab_decision.asset)
        else:
            req = replace(req, cab="off")
        emit(f"   cab     auto -> {req.cab}  (class {cab_decision.legacy_class}"
              + (f", residual {cab_decision.residual_db:+.2f} dB" if cab_decision.residual_db is not None else "")
              + (f"; asset {cab_decision.asset.name}" if cab_decision.asset else "") + ")")
        if cab_decision.why:
            emit(f"note: {cab_decision.why}")
    else:
        # Explicit --cab on/off/flat: capture the decision as well so every build shows a cabinet path in the trace, not only
        # automatic ones.
        cab_decision = decisions.decide_cabinet(req.cab)

    # ---- resolve the two defaults: --cell auto / --gain auto -----------------------
    # A good result must not need a manual choice. The clean cell has no calibrated fixed Gain, so
    # it exists only together with the law; the law is compiled on the cab-off / flat-drive /
    # base-`--ds` path only. So `auto` resolves to the law where it applies and to the fixed base
    # Gain where it does not, and the cell follows (clean only under the law).
    # The mode resolution and its applicability blockers live in
    # `nam2krig.decisions.decide_gain_mode`; the notes render at the same points.
    # the decision bundle the trace/report renders. Filled by the S3
    # branches below; a skipped path keeps None -- never a fabricated observation.
    op_cab = cab_decision
    op_cell = op_switch = op_knee = None
    op_raw = op_applied = op_clamped = None
    op_cell_requested = req.cell
    # Why the cell selection is what it is, captured at the point of selection:
    # the report layer must never infer it from the absence of a cascade object.
    # A supplied record selects no cell at all; otherwise the resolution note says
    # why (or "explicit" when --cell named one).

    rows = resolve_rung_rows(cal, cab_requested=req.cab, cab_preset=req.cab_preset,
                             drive=req.drive, ds=req.ds, asset_root=asset_root)
    if rows.cab_row is not None and rows.cab_row.get("preset_path"):
        # the automatically selected or flat cabinet asset is an input like any other
        _check_input_collision(resolved, "the cabinet asset", Path(rows.cab_row["preset_path"]))
    cab_row, cab_add, cab_add_fine = rows.cab_row, rows.cab_add, rows.cab_add_fine
    drive_entry, drive_row = rows.drive_entry, rows.drive_row
    table = overlay_rows(table, rows)
    drive_prov = None
    drive_prov = (drive_provision(drive_entry, drive_row)
                  if drive_entry is not None else None)
    cab_prov = cab_provision(cab_row, req.cab) if cab_row is not None else None
    # (existence was checked in the S0 preflight, before anything rendered)
    di_x = m.rd(req.di)
    if len(di_x) < 10 * req.rate:
        raise Refusal(f"DI is {len(di_x) / req.rate:.1f} s; need at least 10 s")
    # the supplied record is parsed and validated once here; every later stage
    # consumes the validated list
    supplied_record = None
    if req.record_json is not None:
        try:
            payload = json.loads(req.record_json.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise Refusal(f"--record-json is not readable JSON ({exc})") from exc
        except OSError as exc:
            raise Refusal(f"--record-json cannot be read ({exc})") from exc
        if not isinstance(payload, dict) or "record_db" not in payload:
            raise Refusal('--record-json needs a "record_db" array of 256 entries')
        supplied_record = validate_supplied_record(payload["record_db"])
    cinfo = inspect_file(container_path)
    if not cinfo.get("valid"):
        raise Refusal(f"container is not a valid rig: {cinfo.get('errors')}")

    rail_reasons: list[str] = []
    return LoadedInputs(
        req=req, nam_core=nam_core, asset_root=asset_root, resolved=resolved,
        out=out, json_path=json_path, prov_path=prov_path, work=work,
        build_path=build_path, container_path=container_path,
        container_tmp=_container_tmp, container_generated=container_generated,
        container_sha_generated=container_sha_generated, nam_info=nam_info,
        nam_rate=nam_rate, cal=cal, table=table, gain_law=gain_law,
        cab_decision=cab_decision, op_cab=op_cab, cab_auto=cab_auto,
        cab_class_render=cab_class_render, cab_row=cab_row, cab_add=cab_add,
        cab_add_fine=cab_add_fine, drive_entry=drive_entry, drive_row=drive_row,
        cab_prov=cab_prov, drive_prov=drive_prov, di_x=di_x,
        supplied_record=supplied_record)


# ---------------------------------------------------------------------------
# Stage 2: the supplied-record branch -- a small explicit path that converges
# before writing (no render, no selection; guards on the record verbatim).
# ---------------------------------------------------------------------------

def check_supplied_record(loaded: LoadedInputs, *, emit=print) -> LoadedInputs:
    req = loaded.req
    table = loaded.table
    out = loaded.out
    json_path = loaded.json_path
    prov_path = loaded.prov_path
    cab_prov = loaded.cab_prov
    drive_prov = loaded.drive_prov
    record = loaded.supplied_record   # parsed and validated once, in load_inputs
    rail = None
    forced = False
    if req.record_json is not None:
        # the record was parsed and validated once, in load_inputs (LoadedInputs)
        s0_guards = guard_values(None, record, table)
        s0_guard_reasons = check_class(None, table, s0_guards)
        emit(f"S0 ok  (record from {req.record_json}; S1-S3 skipped)")
        # Captured at the point of selection: this path composes
        # nothing -- the rig ships the table's fixed Gain and no cell was selected.
        op_applied = int(table["params"]["1280:4"])
        op_cell_reason = "none"
        emit(f"   record mean shift {s0_guards['record_mean_shift_db']:+.2f} dB  rms distance "
              f"{s0_guards['record_rms_dist_db']:.2f} dB")
        if s0_guard_reasons:
            if not req.force:
                for reason in s0_guard_reasons:
                    emit(f"REFUSED: {reason}")
                emit("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, s0_guard_reasons, s0_guards,
                              reason="guards", cab=cab_prov, drive=drive_prov)
                raise _RefusedSilently(" | ".join(s0_guard_reasons))
            forced = True
            for reason in s0_guard_reasons:
                emit(f"forced past: {reason}")
    return replace(loaded, s0_guards=s0_guards, s0_guard_reasons=s0_guard_reasons,
                   forced_s0=forced)


# ---------------------------------------------------------------------------
# Stage 3: render (or reuse the classification render), check the rail verdict
# and measure the source. Never measures what policy will not read.
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class AcquiredSignals:
    """Stage 3a: the silent half -- one render plus the typed measurements.

    `collect` acquires the core stages; the optional stages are acquired **only
    where the requested mode will read them** (lazy ordering preserved per mode:
    an explicit --gain flat/map never measures swell or harmonics).
    """

    paths: dict
    obs: object
    rail: dict | None = None
    rail_pending_refusal: bool = False


def acquire_source_signals(loaded: LoadedInputs) -> AcquiredSignals:
    req = loaded.req
    paths = (loaded.cab_class_render if loaded.cab_class_render is not None
             else render_nam(req.nam, req.di, req.probe, loaded.nam_rate, req.rate,
                             loaded.work, nam_core=loaded.nam_core))
    # The rail verdict is computed here (it gates everything downstream) but its
    # prints and refusal stay with the reporting stage, so the console order is
    # unchanged: cab/gain/cell notes, S0, S1, rail -- and nothing is measured on
    # a path that will refuse at the rail check anyway.
    rail = nsc.check(req.nam, req.di, nam_core=loaded.nam_core)
    pending = bool(rail["railed"] and req.strict_rail and not req.force)
    if pending:
        return AcquiredSignals(paths=paths, obs=measurements.SourceMeasurements(),
                               rail=rail, rail_pending_refusal=True)
    fine_spec = loaded.table.get("fine")
    # The fine grid stays lazy: acquire it only when the fine fit could consume it
    #. Acquisition goes
    # through the CLI's error-mapped seams; the typed bundle is what later stages
    # read, so every consumer gets one record per observation.
    obs = measurements.SourceMeasurements(
        h_nam=measure_nam(paths["nam_out"], req.di),
        p_nam=measure_nam_power(paths["nam_out"]),
        p_nam_fine=(measure_nam_fine_power(paths["nam_out"], fine_spec)
                    if req.record_fit and req.record_eq_json is None
                    and isinstance(fine_spec, dict) else None))
    if loaded.gain_mode == "compression":
        obs = replace(obs, swell=_swell_obs(measure_swell_knee(
            req.nam, loaded.nam_rate, loaded.work, nam_core=loaded.nam_core)))
    # harmonics serve the cascade / class gate: only where the effective mode
    # will read them (an explicit compression cell never needs an H3)
    if loaded.gain_mode == "h3" or (loaded.gain_mode == "compression"
                                    and req.cell in (None, "auto")):
        cg = ((loaded.table.get("gain_law") or {}).get("class_gate") or {})
        try:
            obs = replace(obs, harmonics_ref=_harmonics_obs(measure_h3_target(
                req.nam, loaded.nam_rate, loaded.work, nam_core=loaded.nam_core)))
        except measurements.MeasurementError:
            pass                      # unavailable, like the legacy swallow in S3
        if cg:
            try:
                obs = replace(obs, harmonics_play=_harmonics_obs(measure_h3_target(
                    req.nam, loaded.nam_rate, loaded.work,
                    float(cg["level_dbfs"]), nam_core=loaded.nam_core)))
            except measurements.MeasurementError:
                pass
    return AcquiredSignals(paths=paths, obs=obs, rail=rail)


def validate_supplied_record(values):
    """Task 11 item 4: the supplied record is data, validated before any coercion.

    Exactly 256 finite JSON numbers -- int or float, never bool, null, string,
    object or nested array -- each convertible to float without overflow. Zero
    and negatives are ordinary values; an unusable entry refuses here as a
    normal refusal instead of crashing later arithmetic with a bare TypeError.
    """
    if isinstance(values, (str, bytes, dict)) or not isinstance(values, list):
        raise Refusal('--record-json needs a "record_db" array of 256 entries')
    if len(values) != 256:
        raise Refusal("record-json needs 256 entries")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise Refusal('--record-json record_db must contain only finite numbers '
                          '(no nulls, strings, objects, booleans or nested arrays)')
        try:
            f = float(v)
        except OverflowError as exc:
            raise Refusal("--record-json record_db contains a number too large to "
                          "convert") from exc
        if not math.isfinite(f):
            raise Refusal('--record-json record_db must contain only finite numbers '
                          '(no NaN or infinity)')
        out.append(f)
    return out


def ensure_growth_measurement(measured, a_req, nam_rate, work, nam_core):
    """Fill `SourceMeasurements.growth` at first demand.

    Acquisition skips the H3 growth slope when the effective mode is compression,
    because nothing on that path reads it. The automatic fallback to the legacy
    Gain map does read it, so the slope is measured here -- at the point of first
    demand, never eagerly and never inside the pure planner -- which keeps every
    measurement gated on what policy actually consumes, at most once per build.
    """
    if measured.growth is not None:
        return measured
    return replace(measured, growth=measurements.h3_growth(
        a_req.nam, nam_rate, work, nam_core=nam_core))


def _swell_obs(d: dict) -> "measurements.SwellMeasurement":
    """The legacy swell dict into the typed record (pairs stay acquisition-only)."""
    levels = list(d["levels_dbfs"])
    return measurements.SwellMeasurement(
        hz=d["hz"], levels_dbfs=(levels[0], levels[-1]), step_db=d["step_db"],
        pairs=(), small_signal_gain_db=d["small_signal_gain_db"],
        knee_dbfs=d["knee_dbfs"], compression_at_30_db=d["compression_at_30_db"])


def _harmonics_obs(d: dict) -> "measurements.Harmonics":
    """The legacy H3 dict into the typed record; stubs may carry only `h3_dbc`."""
    return measurements.Harmonics(
        hz=d.get("hz"), level_dbfs=d.get("level_dbfs"), nam_rate=d.get("nam_rate"),
        fundamental_dbfs=d.get("fundamental_dbfs"), h3_dbc=d.get("h3_dbc"),
        window_s=tuple(d.get("window_s") or ()), tone_s=d.get("tone_s"))


def resolve_operating_point(loaded: LoadedInputs, *, emit=print) -> LoadedInputs:
    """Resolve the operating point for this request -- one authoritative chain.

    An automatic request runs `nam2krig.decisions.plan_automatic` over the typed
    observations; an explicit --gain request bypasses the automatic chain and
    resolves with the same pure primitives plan_automatic uses internally. The
    notes and applicability validations render here, at the point of resolution.
    """
    req = loaded.req
    table = loaded.table
    gain_law = table.get("gain_law")
    # The console notes and applicability validations resolve with the pure mode
    # decision. The authoritative automatic chain runs per attempt inside the
    # bounded sequence.
    gain_decision = _decide(decisions.decide_gain_mode, req.gain, drive=req.drive,
                            record_supplied=req.record_json is not None,
                            fixed_gain=req.fixed_gain, law_present=gain_law is not None,
                            flat_rows_present=table.get("gain_flat") is not None,
                            table_ds=table["ds"], law_ds=(gain_law or {}).get("ds"),
                            flat_for_ds_present=table.get("gain_flat_for_ds") is not None,
                            legacy_auto_fallback=False)
    gain_mode = gain_decision.effective
    law_block = [b.text for b in gain_decision.law_blockers]
    if gain_decision.note == "use-map":
        emit(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
              f"source's Gain map (H3 growth slope -> Gain)")
    elif gain_decision.note == "use-flat":
        emit(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
              f"fixed base Gain")

    cell_mode, cell_note = _decide(decisions.resolve_cell_mode, req.cell, gain_mode, req.gain)
    if cell_note == "clean-needs-law":
        emit("note: the clean cell needs the per-NAM Gain law; auto resolves to the high cell")
    # The sweep is only meaningful where the fixed Gain is what ships: the law (or the map)
    # picks its own Gain. Refuse rather than silently ignore it.
    _decide(decisions.validate_fixed_gain, req.fixed_gain, gain_mode,
            req.record_json is not None)

    if gain_mode == "h3":
        # The law's `A(Gain)` was compiled with the fixed cab-off cell, the flat drive bank and
        # the base `--ds`; anything else is a different operating point and is not validated.
        _decide(decisions.validate_h3_mode, table_label=req.table, drive=req.drive,
                record_supplied=req.record_json is not None, law_present=gain_law is not None,
                flat_rows_present=table.get("gain_flat") is not None, table_ds=table["ds"],
                law_ds=(gain_law or {}).get("ds"), law_rungs=table.get("gain_law_rungs"))
    if gain_mode == "compression":
        _decide(decisions.validate_compression_mode, drive=req.drive,
                record_supplied=req.record_json is not None)

    # Why the cell selection is what it is, captured at the point of selection:
    # the report layer must never infer it from the absence of a cascade object.
    cell_reason_initial = ("none" if req.record_json is not None
                           else cell_note or ("explicit" if req.cell != "auto" else None))
    return replace(loaded, gain_decision=gain_decision, law_block=law_block,
                   gain_mode=gain_mode, cell_mode=cell_mode,
                   prelude_gain_mode=gain_mode, prelude_cell_mode=cell_mode,
                   cell_reason_initial=cell_reason_initial,
                   op_cell_reason=cell_reason_initial)


def report_source_stage(loaded: LoadedInputs, acquired: AcquiredSignals, *, emit=print) -> RenderedSource:
    req = loaded.req
    req = loaded.req
    nam_rate = loaded.nam_rate
    work = loaded.work
    nam_core = loaded.nam_core
    cab_class_render = loaded.cab_class_render
    cab_row = loaded.cab_row
    table = loaded.table
    di_x = loaded.di_x
    out = loaded.out
    json_path = loaded.json_path
    prov_path = loaded.prov_path
    cab_prov = loaded.cab_prov
    drive_prov = loaded.drive_prov
    forced = False
    rail_warning = None
    rail_reasons: list[str] = []
    paths = acquired.paths
    obs = acquired.obs
    table = loaded.table
    cab_row = loaded.cab_row
    di_x = loaded.di_x
    nam_rate = loaded.nam_rate
    out = loaded.out
    json_path = loaded.json_path
    prov_path = loaded.prov_path
    cab_prov = loaded.cab_prov
    drive_prov = loaded.drive_prov
    rail_reasons: list[str] = []
    forced = False
    emit(f"S0 ok  nam={req.nam.name} rate={req.rate} table={table['cell']} "
          f"ds={table['ds']}"
          + (f" cab={req.cab} asset={cab_row['asset']['name']}" if cab_row else ""))
    emit(f"S1 rendered  NAM {nam_rate}->{req.rate} Hz (soxr 28) -> {paths['nam_out'].name}")
    # ---- rail: does the model's output still respond to its input? -------------
    rail = acquired.rail
    rail_status = "warning" if rail["railed"] else "ok"
    emit(f"   rail    {'RAILED' if rail['railed'] else 'ok'}  delta "
          f"{rail['delta_db']:+.2f} dB  slope {rail['slope_db_per_db']:+.4f} "
          f"(drop {rail['drop_db']:.0f} dB at {rail['level_db']:+.0f} dB reference)")
    if rail["railed"]:
        rail_warning = RAIL_WARNING
        emit(f"WARNING: {RAIL_WARNING}")
        emit(f"measured: output fell {abs(rail['delta_db']):.2f} dB for a "
              f"{rail['drop_db']:.0f} dB input cut (slope "
              f"{rail['slope_db_per_db']:+.3f}); a linear record is not a transfer "
              f"function of this source.")
        _lo, _hi = int(2 * m.RATE), int(15 * m.RATE)
        _seg = di_x[_lo:_hi] if len(di_x) >= _hi else di_x
        _seg = _seg - _seg.mean()
        _rms = float(np.sqrt(float(np.mean(_seg ** 2)))) or 1e-12
        emit(f"          the flag is a threshold on a **drive** axis, not a property of the "
              f"model: your DI is {20 * math.log10(_rms):+.1f} dBFS rms (2-15 s) with crest "
              f"{float(np.percentile(np.abs(_seg), 99.9)) / _rms:.2f}, tested at the "
              f"{rail['level_db']:+.0f} dB reference (the model's output there: rms "
              f"{rail.get('rms_0_db', float('nan')):+.1f} dBFS, crest "
              f"{rail.get('crest_0', float('nan')):.2f}). A denser or hotter DI reports "
              f"railed where a quieter one does not, on the same model (measured: the slope "
              f"is monotone in the stimulus crest at fixed level, 0.155 -> 0.275 over crest "
              f"5.82 -> 7.22). Quote the DI with this flag.")
        if req.strict_rail and not req.force:
            emit(f"REFUSED (--strict-rail): {RAIL_REFUSAL}")
            emit("pass --force to convert anyway (the result will not be trustworthy).")
            write_refusal(out, json_path, prov_path, req, rail, [RAIL_REFUSAL],
                          reason="railed source", cab=cab_prov, drive=drive_prov)
            raise _RefusedSilently(RAIL_REFUSAL)
        if req.strict_rail:
            rail_reasons.append(RAIL_REFUSAL)
            forced = True
            emit(f"forced past: {RAIL_REFUSAL}")
        else:
            emit("continuing: railing is a warning (pass --strict-rail to refuse)")
    # ---- S2: the measured quantities come from the typed bundle --------------
    h_nam, p_nam, p_nam_fine = obs.h_nam, obs.p_nam, obs.p_nam_fine
    fine_spec = loaded.table.get("fine")
    emit(f"S2 measured  {sum(1 for v in h_nam if v is not None)} H1 bins; band power "
          f"(record target) {min(p_nam[1:]):+.1f}..{max(p_nam[1:]):+.1f} dB")
    return RenderedSource(paths=paths, rail=rail, rail_status=rail_status,
                          rail_warning=rail_warning, rail_reasons=rail_reasons,
                          forced_rail=forced, h_nam=h_nam, p_nam=p_nam,
                          fine_spec=fine_spec, p_nam_fine=p_nam_fine, obs=obs)


def compose_supplied_record(scratch, a_req, law_block_local, supplied_record, *, emit=print):
    """One algorithm-specific composition attempt.

    Every value the attempt produces lands on `scratch` (explicit fields);
    recoverable failures raise `GainUnavailable`, terminal ones `Refusal`.
    """
    # A supplied record is composed by nobody: the rig ships it at the
    # table's fixed Gain and no cell is selected (captured here, at the
    # point of selection -- the report renders these facts, never guesses).
    scratch.record = supplied_record
    scratch.op_applied = int(scratch.table["params"]["1280:4"])
    scratch.gain_override = None
    scratch.gain_prov = {"mode": "fixed", "value": scratch.op_applied, "cell": "high",
                 "record_policy": "base_cell", "requested": a_req.gain,
                 "fallback_reason": ("; ".join(law_block_local)
                                     if law_block_local else None),
                 "why": ("the compiled base cell's Gain; `--gain h3` forces the per-NAM law, "
                         "`--gain auto` (default) uses it where it applies")}



def compose_compression_attempt(env, rungs, scratch, a_req, cell_mode, gain_law,
                               p_nam, req, spec, state, obs, op=None, *, emit=print):
    """One algorithm-specific composition attempt.

    Every value the attempt produces lands on `scratch` (explicit fields);
    recoverable failures raise `GainUnavailable`, terminal ones `Refusal`.
    """
    nam_core = env.nam_core
    nam_rate = env.nam_rate
    work = env.work
    a_cal = rungs.cal
    a_cab_add = rungs.cab_add
    # One source-only Gain curve: Gain = f(220 Hz stepped-swell compression knee).
    # The cell is still chosen by the physical cell rule (existing H3 gate/cascade), then
    # the record is composed at the compression Gain in that cell.
    cg_gate = (gain_law or {}).get("class_gate") or {}
    # the clean-cell rung is a distinct capability of the loaded table
    cc = a_cal.capabilities.clean_block(scratch.table, a_req.clean_ds)
    if cc is None and a_req.clean_ds is not None:
        raise Refusal(f"no clean cell compiled at --clean-ds {a_req.clean_ds}")
    cell = cell_mode
    h3_play = h3_target = None
    if cell == "auto":
        try:
            if obs is not None and getattr(obs, "harmonics_ref", None) is not None:
                h3_target = obs.harmonics_ref.as_dict()  # acquired once, typed (09b)
                play = (obs.harmonics_play.as_dict() if obs.harmonics_play
                        else {"h3_dbc": None})
            else:
                h3_target = measure_h3_target(a_req.nam, nam_rate, work, nam_core=nam_core)
                play = (measure_h3_target(a_req.nam, nam_rate, work, float(cg_gate["level_dbfs"]),
                      nam_core=nam_core)
                        if cg_gate else {"h3_dbc": None})
            h3_play = play["h3_dbc"]
        except Refusal:
            pass
        # The cascade decision lives in `nam2krig.decisions.decide_cell_compression_auto`
        #: candidate order from the playing-level H3 gate, feasibility through
        # the original solvers, every attempt recorded with a reason code; if neither
        # candidate is viable the default high cell takes over.
        if op is not None and getattr(op, "cell", None) is not None:
            cell_decision = op.cell          # the authoritative cascade (plan_automatic)
        else:
            try:
                cell_decision = decisions.decide_cell_compression_auto(
                    class_gate=cg_gate, clean_block=cc, law=gain_law,
                    flat_rows=scratch.table.get("gain_flat"),
                    h3_target_dbc=(h3_target.get("h3_dbc") if h3_target else None),
                    h3_play_dbc=h3_play, p_nam=p_nam, table=scratch.table,
                    rate=a_req.rate, cab_add=a_cab_add)
            except decisions.DecisionsError as exc:
                raise GainUnavailable("cascade-unresolved", str(exc)) from exc
        cell = cell_decision.chosen
        emit(f"   cell    auto -> {cell}  (compression Gain; H3"
              + (f"@{float(cg_gate['level_dbfs']):+.0f} {h3_play:+.2f} dBc)" if cg_gate and h3_play is not None else " unavailable)"))
    if obs is not None and getattr(obs, "swell", None) is not None:
        swell = obs.swell.as_dict()          # acquired once, typed
    else:
        try:
            swell = measure_swell_knee(a_req.nam, nam_rate, work, nam_core=nam_core)
        except Refusal as exc:
            raise GainUnavailable("swell-unavailable", str(exc)) from exc
    if op is not None and getattr(op, "knee", None) is not None:
        knee_decision = op.knee              # authoritative knee + post-check switch
        raw_gain = knee_decision.raw_gain
        switch = op.cell_switch
    else:
        knee_decision = decisions.compression_knee_gain(swell["knee_dbfs"])
        raw_gain = knee_decision.raw_gain
        switch = decisions.compression_cell_switch(
            cell, cell_mode, raw_gain, cc, swell.get("knee_dbfs"),
            swell.get("compression_at_30_db"))
    if switch.new_cell != cell:
        emit(f"   cell    clean Gain {raw_gain} clamps at {int(cc['gain_max'])} "
              f"(H3@-30 {h3_play if h3_play is None else round(h3_play, 2)} dBc, "
              f"comp@-30 {swell.get('compression_at_30_db')} dB; {switch.why}) "
              f"-> switching to high cell")
        state["switched"] = True
        cell = switch.new_cell
    if cell == "clean":
        _decide(decisions.require_clean_block, cc, for_compression=True)
        try:
            comp = compose_cell_gain(p_nam, scratch.table, "clean", cc, raw_gain,
                                     a_cab_add, want_fine=a_req.record_fit)
        except Refusal as exc:
            raise GainUnavailable("compose-rejected", str(exc)) from exc
        scratch.record = comp["record"]
        scratch.p_flat_fine_target = comp.get("p_flat_fine_db")
        scratch.table = dict(scratch.table)
        scratch.table["param_units"] = cc["param_units"]
        scratch.table["cabinet"] = cc["cabinet"]
        scratch.table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
        scratch.table["shelf_db"] = float(cc.get("shelf_db", 0.0))
        scratch.table["p_flat_db"] = comp["p_flat_db"]
        scratch.guards_enforced = False
    else:
        try:
            comp = compose_cell_gain(p_nam, scratch.table, "high", None, raw_gain,
                                     a_cab_add, want_fine=a_req.record_fit)
        except Refusal as exc:
            raise GainUnavailable("compose-rejected", str(exc)) from exc
        scratch.record = comp["record"]
        scratch.p_flat_fine_target = comp.get("p_flat_fine_db")
        scratch.table = dict(scratch.table)
        scratch.table["p_flat_db"] = comp["p_flat_db"]
        scratch.table["reference_record_db"] = comp["reference_record_db"]
    scratch.op_cell = cell_decision if cell_mode == "auto" else None
    if cell_mode == "auto":
        scratch.op_cell_reason = "cascade"
    elif spec.cell is not None and req.cell == "auto":
        scratch.op_cell_reason = "retry"
    scratch.op_switch = switch
    scratch.op_knee = knee_decision
    scratch.op_raw, scratch.op_applied, scratch.op_clamped = raw_gain, comp["gain"], comp.get("clamped_at")
    scratch.gain_override = comp["gain"]
    scratch.gain_prov = {
        "mode": "compression", "cell": comp["cell"],
        "value": comp["gain"], "raw_gain": raw_gain,
        "record_gain": comp["gain"], "record_policy": "per_gain_compression",
        "requested_gain": comp.get("requested_gain", raw_gain),
        "clamped_at": comp.get("clamped_at"),
        "clean_ds": getattr(a_req, "clean_ds", None),
        "h3_playing_level": h3_play,
        "class_gate": ({k: cg_gate.get(k) for k in ("variable", "hz", "level_dbfs",
                                                     "threshold_dbc")}
                       if cg_gate else None),
        "compression": {
            "metric": "220 Hz stepped-swell compression knee (input where dL_fund/dL_in = 0.5)",
            "knee_dbfs": swell["knee_dbfs"],
            "small_signal_gain_db": swell["small_signal_gain_db"],
            "compression_at_30_db": swell.get("compression_at_30_db"),
            "levels_dbfs": swell["levels_dbfs"], "step_db": swell["step_db"],
            "formula": {"slope": COMPRESSION_GAIN_SLOPE, "intercept": COMPRESSION_GAIN_INTERCEPT,
                        "y": 0.0 if swell["knee_dbfs"] is None else -swell["knee_dbfs"]}},
        "p_flat_row": comp.get("p_flat_row"),
        "why": ("single source-only rule: Gain = f(220 Hz stepped-swell compression knee); "
                "one straight-line curve over the whole clean/high Gain range"),
    }
    emit(f"S3 compression gain  knee {swell['knee_dbfs']} dBFS  ->  Gain {raw_gain}"
          + ("  (clamped to %d)" % comp["gain"] if comp.get("clamped_at") else "")
          + f"  cell {comp['cell']}  (small-signal gain {swell['small_signal_gain_db']} dB)")



def compose_h3_law_attempt(env, rungs, scratch, a_req, cell_mode, gain_law, measured,
                          p_nam, rail, req, spec, obs, op=None, *, emit=print):
    """One algorithm-specific composition attempt.

    Every value the attempt produces lands on `scratch` (explicit fields);
    recoverable failures raise `GainUnavailable`, terminal ones `Refusal`.
    """
    nam_core = env.nam_core
    nam_rate = env.nam_rate
    work = env.work
    out = env.out
    json_path = env.json_path
    prov_path = env.prov_path
    cab_prov = env.cab_prov
    drive_prov = env.drive_prov
    a_cal = rungs.cal
    a_cab_add = rungs.cab_add
    # The record is per-Gain: it is derived **at the Gain the law picks**
    # (`R(G) = p_nam - p_flat(G)`), which is what removes the fixed record's FR cost.
    cg = gain_law.get("class_gate") or {}
    # the clean-cell rung is a distinct capability of the loaded table
    cc = a_cal.capabilities.clean_block(scratch.table, a_req.clean_ds)
    if cc is None and a_req.clean_ds is not None:
        raise Refusal(f"no clean cell compiled at --clean-ds {a_req.clean_ds}; the table has "
                      f"{sorted((scratch.table.get('clean_ds') or {}), reverse=True)}")
    try:
        if obs is not None and getattr(obs, "harmonics_ref", None) is not None:
            h3_target = obs.harmonics_ref.as_dict()          # acquired once, typed
            play = (obs.harmonics_play.as_dict() if obs.harmonics_play
                    else {"h3_dbc": None})
        else:
            h3_target = measure_h3_target(a_req.nam, nam_rate, work, nam_core=nam_core)
            play = (measure_h3_target(a_req.nam, nam_rate, work, float(cg["level_dbfs"]),
                      nam_core=nam_core)
                    if cg else {"h3_dbc": None})
    except Refusal as exc:
        raise GainUnavailable("h3-target-unavailable", str(exc)) from exc
    if h3_target is None or h3_target.get("h3_dbc") is None:
        # a completed stage whose fundamental was unmeasurable is unavailable, not
        # a zero: refuse (or let the sequence fall through) instead of arithmetic on None
        raise GainUnavailable("h3-target-unavailable",
                              "the H3 target is unmeasurable (no fundamental in the tone render)")
    h3_play = play["h3_dbc"]
    if a_req.h3_offset_db:
        # a development shift of the drive target: negative = less drive in the same cell
        h3_target = dict(h3_target)
        h3_target["h3_dbc"] = round(float(h3_target["h3_dbc"]) + a_req.h3_offset_db, 3)
        if h3_play is not None and cell_mode != "high":
            h3_play = round(float(h3_play) + a_req.h3_offset_db, 3)
    cell = cell_mode
    plan = None
    if cell == "auto":
        # The cascade decision lives in `nam2krig.decisions.decide_cell_h3_auto`
        #: try the natural cell for the source's playing-level H3 first and
        # fall through only when that cell's law **cannot resolve** the source. A clean
        # clamp at max disqualifies; a clamping min floor is an allowed solution; a
        # high-cell clamp is unresolved; both-fail raises the combined legacy refusal.
        if op is not None and getattr(op, "cell", None) is not None:
            cell_decision = op.cell          # the authoritative cascade (plan_automatic)
        else:
            try:
                cell_decision = decisions.decide_cell_h3_auto(
                    class_gate=cg, clean_block=cc, law=gain_law,
                    flat_rows=scratch.table["gain_flat"], h3_target_dbc=h3_target["h3_dbc"],
                    h3_play_dbc=h3_play, p_nam=p_nam, table=scratch.table, rate=a_req.rate,
                    cab_add=a_cab_add, clamp_out_of_range=(a_req.gain == "auto"))
            except decisions.DecisionsError as exc:
                raise GainUnavailable("law-unresolved", str(exc)) from exc
        plan = cell_decision.plan
        cell = cell_decision.chosen
        scratch.op_cell_reason = "cascade"
        # the playing-level H3 and the class gate are both optional: a table without a
        # compiled gate, or a source whose fundamental is unmeasurable at that level,
        # still resolves a cell — say so instead of crashing on None.
        if cg and h3_play is not None:
            emit(f"   cell    auto -> {cell}  (H3@"
                  f"{float(cg['level_dbfs']):+.0f} {h3_play:+.2f} dBc"
                  + ("; the other cell's law refuses)" if cell != cell_decision.order[0] else ")"))
        else:
            emit(f"   cell    auto -> {cell}  (playing-level H3 unavailable"
                  + ("; the other cell's law refuses)" if cell != cell_decision.order[0] else ")"))
    elif spec.cell is not None and req.cell == "auto":
        scratch.op_cell_reason = "retry"
    if cell == "clean":
        _decide(decisions.require_clean_block, cc)
        if plan is None:
            try:
                plan = decisions.choose_gain_play(cc, p_nam, h3_play, a_req.rate,
                                                  cab_add=a_cab_add)
            except decisions.DecisionsError as exc:
                raise GainUnavailable("solver-refused", str(exc)) from exc
        scratch.op_cell = cell_decision if cell_mode == "auto" else None
        scratch.op_raw = scratch.op_applied = plan["gain"]
        scratch.op_clamped = plan.get("clamped_at")
        scratch.gain_override = plan["gain"]
        scratch.record = plan["record"]
        scratch.table = dict(scratch.table)
        scratch.table["param_units"] = cc["param_units"]
        scratch.table["cabinet"] = cc["cabinet"]
        scratch.table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
        scratch.table["shelf_db"] = float(cc.get("shelf_db", 0.0))
        scratch.table["p_flat_db"] = plan["p_flat_db"]
        scratch.guards_enforced = False          # the clean cell is uncalibrated for the envelope
        scratch.gain_prov = {
            "mode": "h3", "cell": "clean",
            "clean_ds": getattr(a_req, "clean_ds", None),
            "value": plan["gain"], "record_gain": plan["gain"],
            "record_policy": "per_gain",
            "law": {"kind": "playing-level", "variable": "A_30_dbc",
                    "level_dbfs": float(cc["level_dbfs"]),
                    "interpolation": ("continuous: A_30 and p_flat interpolated linearly "
                                      "between compiled rows, target solved and Gain "
                                      "rounded to the stored integer"),
                    "gain_range": [cc["gain_min"], cc["gain_max"]],
                    "floor_dbc": float(cc["h3_playing_floor_dbc"])},
            "p_flat_row": plan["p_flat_row"],
            "h3_playing_level": h3_play,
            "offset_db": plan["offset_db"],
            "A_30_db": plan["A_30_db"],
            "predicted_delivered_dbc": plan["predicted_delivered_dbc"],
            "predicted_residual_dbc": plan["residual_dbc"],
            "clamped_at": plan.get("clamped_at"),
            "below_floor_dbc": plan.get("below_floor_dbc"),
            "class_ok": None, "class_gate": "bypassed (clean cell)",
        }
        if plan.get("clamped_at"):
            how = ("cleaner than the cell's floor" if plan["clamped_at"] == "min"
                   else "beyond what this cell reaches at the playing level")
            extra = (f", {plan['below_floor_dbc']:+.2f} dB below the floor"
                     if plan.get("below_floor_dbc") is not None else "")
            emit(f"note: the clean cell clamps at its {plan['clamped_at']} Gain "
                  f"({plan['gain']}) — the source is {how}{extra}; the build is the "
                  f"closest this cell can do")
        emit(f"S3b clean cell  Gain {plan['gain']}  (H3@"
              f"{float(cc['level_dbfs']):+.0f} {h3_play:+.2f} dBc, A_30 "
              f"{plan['A_30_db']:+.2f}, predicted {plan['predicted_delivered_dbc']:+.2f}, "
              f"law residual {plan['residual_dbc']:+.2f} dB)")
    else:
        # ---- the high cell: the clean-source (class) gate on the playing level --------
        gate_decision = decisions.decide_class_gate(h3_play, cg)
        h3_play_gate, class_margin = h3_play, gate_decision.margin_dbc
        if plan is None:
            try:
                plan = decisions.choose_gain(gain_law, scratch.table["gain_flat"],
                                             h3_target["h3_dbc"], p_nam, scratch.table,
                                             a_req.rate, cab_add=a_cab_add,
                                             clamp_out_of_range=(a_req.gain == "auto"))
            except decisions.DecisionsError as exc:
                raise GainUnavailable("solver-refused", str(exc)) from exc
        if not gate_decision.ok:
            reason = gate_decision.reason
            gp = {"mode": "h3", "cell": "high", "value": plan["row"]["gain"],
                  "record_gain": plan["record_gain"],
                  "h3_playing_level": h3_play,
                  "rail_margin_db": round(class_margin, 3),
                  "class_gate": {k: cg.get(k) for k in
                                 ("variable", "hz", "level_dbfs", "threshold_dbc")},
                  "refused_reason": reason}
            if a_req.gain == "auto":
                # a *default* must not refuse: the sequence falls through to the map
                raise GainUnavailable("class-gate-rejected",
                                      f"the high cell's class gate rejects this source ({reason})")
            emit(f"REFUSED (--gain h3, class gate): {reason}")
            write_refusal(out, json_path, prov_path, a_req, rail, [reason],
                          measured=measured, reason="class gate (--gain h3)",
                          cab=cab_prov, drive=drive_prov, extra={"gain": gp})
            raise _RefusedSilently(reason)
        scratch.op_cell = cell_decision if cell_mode == "auto" else None
        scratch.op_raw = scratch.op_applied = plan["row"]["gain"]
        scratch.op_clamped = plan["row"].get("clamped_at")
        scratch.record = plan["record"]
        scratch.table = dict(scratch.table)
        scratch.table["p_flat_db"] = plan["p_flat_db"]
        scratch.table["reference_record_db"] = plan["reference_record_db"]
        scratch.gain_override = plan["row"]["gain"]
        scratch.gain_prov = {
            "mode": "h3", "cell": "high",
            "value": plan["row"]["gain"],
            "record_gain": plan["record_gain"],
            "record_policy": "per_gain",
            "law": {"schema": gain_law.get("schema"), "source": gain_law.get("source"),
                    "reference": gain_law.get("reference"),
                    "shipped": gain_law.get("shipped"),
                    "interpolation": gain_law.get("interpolation"),
                    "extrapolation": gain_law.get("extrapolation"),
                    "gate_knee_pass": (gain_law.get("gate") or {}).get("knee_pass"),
                    "gate_low_gain_pass": (gain_law.get("gate") or {}).get("low_gain_pass"),
                    "scatter_dbc": gain_law.get("scatter_dbc")},
            "row": plan["row"],
            "p_flat_row": plan["p_flat_row"],
            "iteration": {"steps": plan["steps"], "path": plan["iteration"]},
            "h3_target_dbc": h3_target["h3_dbc"],
            "h3_target": h3_target,
            "offset_db": round(plan["offset_db"], 3),
            "target_minus_offset_db": round(h3_target["h3_dbc"] - plan["offset_db"], 3),
            "predicted_residual_dbc": plan["row"]["predicted_residual_dbc"],
            "reference_level": {"hz": GAIN_REF_HZ, "level_dbfs": GAIN_REF_LEVEL_DBFS},
            "default_value": int(scratch.table["params"]["1280:4"]),
            "h3_playing_level": h3_play,
            "clamped_at": plan["row"].get("clamped_at"),
            "shortfall_dbc": plan["row"].get("shortfall_dbc"),
            "rail_margin_db": (None if class_margin is None else round(class_margin, 3)),
            "class_gate": ({k: cg.get(k) for k in ("variable", "hz", "level_dbfs",
                                                   "threshold_dbc")}
                           if cg else None),
            "class_ok": True,
        }
        gate_note = (f", H3@{float(cg['level_dbfs']):+.0f} {h3_play:+.2f} vs "
                     f"{float(cg['threshold_dbc']):+.1f} gate"
                     if cg and h3_play is not None else "")
        if plan["row"].get("clamped_at"):
            emit(f"note: the high cell's law clamps at its {plan['row']['clamped_at']} "
                  f"Gain ({plan['row']['gain']}) — the source's H3 target is "
                  f"{abs(plan['row'].get('shortfall_dbc') or 0):.1f} dB outside the "
                  f"compiled A range; the build is the closest this cell can do")
        emit(f"S3b gain law  H3 target {h3_target['h3_dbc']:+.2f} dBc "
              f"({GAIN_REF_HZ:.1f} Hz @ {GAIN_REF_LEVEL_DBFS:+.0f} dBFS)  record at Gain "
              f"{plan['record_gain']}  offset {plan['offset_db']:+.2f} dB  -> Gain "
              f"{plan['row']['gain']} ({plan['steps']} fixed-point steps; A "
              f"{plan['row']['A_db']:+.2f}, spread {plan['row']['spread_db']:.2f} dBc"
              + gate_note + ")")



def compose_fixed_map_base_attempts(env, rungs, scratch, a_req, gain_mode,
                                   law_block_local, p_nam, req, state, *, obs=None, emit=print):
    """One algorithm-specific composition attempt.

    Every value the attempt produces lands on `scratch` (explicit fields);
    recoverable failures raise `GainUnavailable`, terminal ones `Refusal`.
    """
    nam_core = env.nam_core
    nam_rate = env.nam_rate
    work = env.work
    a_cab_add = rungs.cab_add
    if a_req.fixed_gain is not None:
        sweep = compose_fixed_gain(p_nam, scratch.table, int(a_req.fixed_gain), a_cab_add,
                                   want_fine=a_req.record_fit)
        scratch.table = dict(scratch.table)
        scratch.table["p_flat_db"] = sweep["p_flat_db"]
        scratch.table["reference_record_db"] = sweep["reference_record_db"]
        scratch.record = sweep["record"]
        scratch.fixed_sweep = {k: v for k, v in sweep.items()
                       if k not in ("record", "p_flat_db", "reference_record_db")}
        scratch.fixed_sweep["gain"] = int(a_req.fixed_gain)
        scratch.op_raw = scratch.op_applied = int(a_req.fixed_gain)
        scratch.op_clamped = scratch.fixed_sweep.get("clamped_at")
        scratch.gain_override = int(a_req.fixed_gain)
        emit(f"S3 fixed Gain {sweep['base_gain']} -> {int(a_req.fixed_gain)}  (per-Gain "
              f"record, p_flat row {sweep['p_flat_row']['between']}"
              + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
    elif gain_mode == "map":
        # The single Gain rule: one continuous map from the source's own H3 growth
        # slope. The slope is already in hand when upstream acquired it lazily for
        # the same effective mode; otherwise measure here.
        if obs is not None and obs.growth is not None:
            slope_measure = obs.growth.as_dict()
        else:
            slope_measure = measure_h3_growth(a_req.nam, nam_rate, work, nam_core=nam_core)
        map_slope = slope_measure["slope_db_per_db"]
        if map_slope is None:
            raise Refusal("the H3 growth slope is unmeasurable (no fundamental in the "
                          "220 Hz tone render); --gain flat uses the fixed base Gain")
        map_gain = gain_from_slope(map_slope)
        sweep = compose_fixed_gain(p_nam, scratch.table, map_gain, a_cab_add,
                                   want_fine=a_req.record_fit)
        scratch.table = dict(scratch.table)
        scratch.table["p_flat_db"] = sweep["p_flat_db"]
        scratch.table["reference_record_db"] = sweep["reference_record_db"]
        scratch.record = sweep["record"]
        scratch.fixed_sweep = {k: v for k, v in sweep.items()
                       if k not in ("record", "p_flat_db", "reference_record_db")}
        scratch.fixed_sweep["gain"] = map_gain
        scratch.fixed_sweep["gain_map"] = {"slope_db_per_db": map_slope,
                                   "h3_dbc": slope_measure["h3_dbc"],
                                   "hz": slope_measure["hz"],
                                   "levels_dbfs": slope_measure["levels_dbfs"]}
        scratch.op_raw = scratch.op_applied = map_gain
        scratch.op_clamped = scratch.fixed_sweep.get("clamped_at")
        scratch.gain_override = map_gain
        emit(f"S3 gain map  H3 slope {map_slope:+.3f} dB/dB (-40..-12 dBFS @ "
              f"{GAIN_MAP_HZ:g} Hz)  ->  Gain {map_gain}  (per-Gain record, p_flat row "
              f"{sweep['p_flat_row']['between']}"
              + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
    else:
        scratch.record = compose_record(p_nam, scratch.table)
        scratch.gain_override = None          # the rig ships the table's fixed base Gain
        scratch.op_applied = int(scratch.table["params"]["1280:4"])
    def _fixed_prov(value, policy):
        return {"mode": "fixed", "value": value, "cell": "high",
                "record_policy": policy, "requested": a_req.gain,
                "fallback_reason": (state["law_detail"]
                                    or ("; ".join(law_block_local)
                                        if law_block_local else None)),
                "why": ("the compiled base cell's Gain; `--gain h3` forces the per-NAM law, "
                        "`--gain auto` (default) uses it where it applies")}
    if a_req.fixed_gain is not None:
        scratch.gain_prov = _fixed_prov(int(a_req.fixed_gain), "per_gain_fixed")
    elif gain_mode == "map":
        scratch.gain_prov = {"mode": "map", "value": map_gain, "cell": "high",
                     "record_policy": "per_gain_map", "requested": a_req.gain,
                     "h3_slope_db_per_db": map_slope,
                     "h3_growth_dbc": slope_measure["h3_dbc"],
                     "hz": GAIN_MAP_HZ, "levels_dbfs": list(GAIN_MAP_LEVELS),
                     "fallback_reason": ((state["law_detail"]
                                          or ("; ".join(law_block_local) or None))
                                         if req.gain in (None, "auto") else None),
                     "why": ("the single Gain map: Gain = f(the source's H3 growth slope), a "
                             "continuous source-only rule ear-confirmed on far and shoulder pairs")}
    else:
        scratch.gain_prov = _fixed_prov(int(scratch.table["params"]["1280:4"]), "base_cell")



# ---------------------------------------------------------------------------
# Stage 4: the bounded selection sequence. Every attempt composes its
# own candidate; recoverable failures append the next finite transition from the
# policy table; guards and the range fit ride inside the attempt. The winning
# attempt's effective decision is what stages 5-9 read.
# ---------------------------------------------------------------------------

def apply_record_refinements(record, *, gain_mode, a_req, fine_spec, p_nam_fine,
                             p_flat_fine_target, cab_row, cab_add_fine, table,
                             emit=print):
    """The optional spectral-refinement and static-EQ stages.

    Neither runs on the normal path: the fine grid is acquired only for --record-fit
    and the EQ curve only when --record-eq-json names one, so a default build
    performs no extra measurement or render. The **automatic range compensation**
    every build applies (an over-ceiling record shifted down with equal Volume
    compensation) lives in `fit_record_encoding`, not here: it is level policy,
    while --record-fit refines spectral shape. Returns (record, record_fine,
    record_eq); a supplied record skips both.
    """
    record_fine = {"applied": False}
    record_eq = None
    if a_req.record_json is None:
        # ---- fine spectral refinement (optional stage; never measure what policy will not read)
        if (gain_mode == "compression" and a_req.record_fit
                and isinstance(fine_spec, dict)
                and p_nam_fine is not None and p_flat_fine_target is not None
                and a_req.record_eq_json is None
                and a_req.record_json is None):
            centres = fine_spec.get("centres_hz") or []
            pf = list(p_flat_fine_target)
            if cab_row is not None:
                if (cab_add_fine is not None and len(cab_add_fine) == len(pf)):
                    pf = [x + y for x, y in zip(pf, cab_add_fine)]
                else:
                    # --record-fit must not silently become a no-op when a cabinet
                    # asset has no compiled fine-grid response at this rung.
                    raise Refusal(
                        f"--record-fit with cabinet asset {cab_row['asset']['name']} "
                        f"needs an explicit 95-band fine response (cab_response_fine_db) "
                        f"for that asset at --ds {int(table.get('ds', 0))}; this table "
                        f"does not carry one. Omit --record-fit or supply the explicit "
                        f"fine-grid cabinet measurement.")
            if (pf is not None and len(centres) == len(pf) == len(p_nam_fine)
                    and abs(float(table.get("shelf_db", 0.0))) <= 1e-9):
                level = float(table.get("level_offset_db", 0.0))
                target_fine = [p_nam_fine[i] - pf[i] + level for i in range(len(centres))]
                # The reference DI carries little energy below ~86 Hz, so pure power weighting
                # lets the fit trade the sub-first-bin band (60-86 Hz) away for the 100-160 Hz
                # region. A +10 dB weight floor for bands below 90 Hz keeps the fit's residual
                # near the old point-sampled record's while retaining most of the 86-8000 gain.
                fit_weights = [v + RECORD_FIT_LOW_BOOST_DB if c < RECORD_FIT_LOW_HZ else v
                               for v, c in zip(p_nam_fine, centres)]
                rec2, info = rf.refine_record(
                    record, target_fine, fit_weights, centres,
                    int(fine_spec.get("rate", a_req.rate)),
                    fine_spec.get("bin1_response_db"))
                record_fine = info
                if info.get("applied"):
                    record = rec2
                    emit(f"   record fine  {info['n_bands']} bands 86-8000 Hz: predicted residual "
                          f"{info['fit_rms_before_db']:.2f} -> {info['fit_rms_after_db']:.2f} dB; "
                          f"record change rms {info['rms_change_db']:.2f} dB "
                          f"(max {info['max_change_db']:.2f})")
        if a_req.record_eq_json is not None:
            try:
                eq_spec = json.loads(Path(a_req.record_eq_json).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise Refusal(f"--record-eq-json: cannot read {a_req.record_eq_json} ({exc})")
            record, record_eq = apply_record_eq(record, eq_spec, a_req.rate)
            record_eq["path"] = str(a_req.record_eq_json)
            emit(f"note: --record-eq-json applied ({record_eq['points']} points, "
                  f"{record_eq['min_db']:+.2f} .. {record_eq['max_db']:+.2f} dB, mean removed "
                  f"{record_eq['mean_removed_db']:+.2f})")
    return record, record_fine, record_eq


@dataclass(frozen=True, kw_only=True)
class ConversionEnv:
    """The conversion-invariant inputs one attempt reads.

    Stage 1 (`load_inputs`) resolves the request, the table, the calibration and
    the cabinet decision; the render supplies measurements and paths. An attempt
    takes this object and a `SelectionSpec` and touches nothing outside them, so
    what a read needs is visible in its signature instead of hidden in a closure.
    """

    loaded: LoadedInputs
    rendered: RenderedSource | None

    @property
    def req(self): return self.loaded.req
    @property
    def table(self): return self.loaded.table
    @property
    def cal(self): return self.loaded.cal
    @property
    def nam_rate(self): return self.loaded.nam_rate
    @property
    def work(self): return self.loaded.work
    @property
    def nam_core(self): return self.loaded.nam_core
    @property
    def out(self): return self.loaded.out
    @property
    def json_path(self): return self.loaded.json_path
    @property
    def prov_path(self): return self.loaded.prov_path
    @property
    def cab_prov(self): return self.loaded.cab_prov
    @property
    def drive_prov(self): return self.loaded.drive_prov
    @property
    def law_block(self): return list(self.loaded.law_block)
    @property
    def gain_decision(self): return self.loaded.gain_decision
    @property
    def cab_decision(self): return self.loaded.cab_decision
    @property
    def cell_reason_initial(self): return self.loaded.cell_reason_initial
    @property
    def prelude_gain_mode(self): return self.loaded.prelude_gain_mode
    @property
    def prelude_cell_mode(self): return self.loaded.prelude_cell_mode
    @property
    def s0_guards(self): return self.loaded.s0_guards
    @property
    def s0_guard_reasons(self): return self.loaded.s0_guard_reasons
    @property
    def supplied_record(self): return self.loaded.supplied_record
    @property
    def asset_root(self): return self.loaded.asset_root
    @property
    def cab_row(self): return self.loaded.cab_row
    @property
    def cab_add(self): return self.loaded.cab_add
    @property
    def cab_add_fine(self): return self.loaded.cab_add_fine
    @property
    def drive_entry(self): return self.loaded.drive_entry
    @property
    def drive_row(self): return self.loaded.drive_row
    @property
    def meta(self): return (self.loaded.nam_info.get("nam") or {}).get("metadata") or {}
    @property
    def paths(self): return self.rendered.paths if self.rendered is not None else None
    @property
    def obs(self): return self.rendered.obs if self.rendered is not None else None
    @property
    def rail(self): return self.rendered.rail if self.rendered is not None else None
    @property
    def h_nam(self): return self.rendered.h_nam if self.rendered is not None else None
    @property
    def p_nam(self): return self.rendered.p_nam if self.rendered is not None else None
    @property
    def fine_spec(self): return self.rendered.fine_spec if self.rendered is not None else None
    @property
    def p_nam_fine(self): return self.rendered.p_nam_fine if self.rendered is not None else None


def apply_cab(row, cab):
    """The cab-on overlay for one rung's raw row (a copy; source rows stay clean)."""
    if cab is None:
        return dict(row)
    out = dict(row)
    out.update({"p_flat_db": cab["p_flat_db"],
                "reference_record_db": cab["reference_record_db"],
                "level_offset_db": cab["level_offset_db"],
                "shelf_db": cab["shelf_db"],
                "hf_excess_db": cab.get("hf_excess_db", row.get("hf_excess_db")),
                "cabinet": cab["cabinet"],
                "param_units": cab.get("param_units") or row["param_units"]})
    return out



@dataclass(frozen=True, kw_only=True)
class RungRows:
    """One DistortionSense rung's calibration view.

    The rung's own `Calibration`, its cabinet and drive rows and the overlays
    derived from them (`C = p_flat(cab) - p_flat(cab off)` and the per-asset fine
    response). Source rows stay immutable: every consumer copies before overlaying.
    """

    cal: object
    cab_row: dict | None
    cab_add: list[float] | None
    cab_add_fine: list[float] | None
    drive_entry: dict | None
    drive_row: dict | None


def resolve_rung_rows(cal, *, base=None, cab_requested="auto", cab_preset=None,
                      drive=calibration.DRIVE_FLAT, ds=None, asset_root=None) -> RungRows:
    """The cabinet/drive calibration for one rung.

    The initial rung reuses the prelude's resolved rows verbatim (`base`); another
    --ds is another realisation with its own cab row, its own fine-response key and
    its own pre-shaper drive row. A missing or incompatible input refuses here, so
    it terminates before any algorithm retry can act on it."""
    if base is not None:
        return base
    try:
        cab_row = cal.cab_row(cab_requested, cab_preset, asset_root=asset_root)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc)) from exc
    off_flat = list(cal.row["p_flat_db"])
    cab_add = None
    if cab_row is not None:
        cab_add = [round(cab_row["p_flat_db"][k] - off_flat[k], 6) for k in range(256)]
    cab_add_fine = None
    if cab_row is not None and isinstance(cal.row.get("cab_response_fine_db"), dict):
        by_asset = cal.row["cab_response_fine_db"].get((cab_row.get("asset") or {}).get("sha256"))
        if isinstance(by_asset, dict):
            resp = by_asset.get(str(ds))
            if isinstance(resp, list) and resp:
                cab_add_fine = resp
    try:
        drive_entry, drive_row = cal.drive_row(drive, cab_row)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc)) from exc
    return RungRows(cal=cal, cab_row=cab_row, cab_add=cab_add, cab_add_fine=cab_add_fine,
                    drive_entry=drive_entry, drive_row=drive_row)


def overlay_rows(table, rows: RungRows):
    """Copy `table` and apply the rung's cabinet then drive overlays. The order is
    the measurement path: the pre-shaper curve is measured in the cabinet path it
    will be played in, while the characteristic envelope stays the table's."""
    table = apply_cab(table, rows.cab_row)
    if rows.drive_row is not None:
        table = dict(table)
        table.update({"p_flat_db": rows.drive_row["p_flat_db"],
                      "reference_record_db": rows.drive_row["reference_record_db"],
                      "level_offset_db": rows.drive_row["level_offset_db"],
                      "shelf_db": rows.drive_row["shelf_db"],
                      "hf_excess_db": rows.drive_row.get("hf_excess_db",
                                                         table.get("hf_excess_db"))})
    return table


def compose_attempt(env, spec, state, *, emit=print):
    """One attempt: resolve the selection for `spec`, compose it, fit it.

    Module-level on purpose: the outer loop owns the bounded queue, history and
    transition policy, while this function owns exactly one attempt and reads its
    dependencies from `env` by name. Raises GainUnavailable for recoverable
    failures (classified here, at the seam that knows the context), Refusal /
    _RefusedSilently for terminal ones, and returns an AttemptResult.
    """
    req = env.req
    cal = env.cal
    nam_rate = env.nam_rate
    work = env.work
    nam_core = env.nam_core
    out = env.out
    json_path = env.json_path
    prov_path = env.prov_path
    cab_prov = env.cab_prov
    drive_prov = env.drive_prov
    law_block = env.law_block
    gain_decision = env.gain_decision
    cab_decision = env.cab_decision
    cell_reason_initial = env.cell_reason_initial
    prelude_gain_mode = env.prelude_gain_mode
    prelude_cell_mode = env.prelude_cell_mode
    s0_guards = env.s0_guards
    s0_guard_reasons = env.s0_guard_reasons
    supplied_record = env.supplied_record
    asset_root = env.asset_root
    cab_row = env.cab_row
    cab_add = env.cab_add
    cab_add_fine = env.cab_add_fine
    drive_entry = env.drive_entry
    drive_row = env.drive_row
    paths = env.paths
    obs = env.obs
    meta = env.meta
    rail = env.rail
    h_nam = env.h_nam
    p_nam = env.p_nam
    fine_spec = env.fine_spec
    p_nam_fine = env.p_nam_fine
    a_req = replace(req, gain=spec.gain or req.gain, cell=spec.cell or req.cell)
    if spec.clean_ds is not None:
        a_req = replace(a_req, clean_ds=spec.clean_ds)
    a_cal = cal if spec.ds is None else cal.at_ds(spec.ds)
    # one resolution for every rung: the initial rung reuses the prelude's rows,
    # another --ds re-resolves cab/drive/fine-response for that realisation.
    base = None
    if spec.ds is None:
        base = RungRows(cal=cal, cab_row=cab_row, cab_add=cab_add,
                        cab_add_fine=cab_add_fine, drive_entry=drive_entry,
                        drive_row=drive_row)
    rows = resolve_rung_rows(a_cal, base=base, cab_requested=req.cab,
                             cab_preset=req.cab_preset, drive=req.drive,
                             ds=spec.ds, asset_root=asset_root)
    table = overlay_rows(a_cal.row, rows)
    scratch = ComposeScratch()
    scratch.table = table          # branches read and may overlay the row
    scratch.op_cell_reason = cell_reason_initial   # provenance survives the split
    measured: dict = {}            # dynamics metrics land later (guards)
    law_block_local = list(law_block)
    gain_law = table.get("gain_law")
    if spec.gain or spec.cell or spec.legacy_chain or spec.ds or spec.clean_ds:
        gdec = _decide(decisions.decide_gain_mode, a_req.gain, drive=a_req.drive,
                       record_supplied=a_req.record_json is not None,
                       fixed_gain=a_req.fixed_gain, law_present=gain_law is not None,
                       flat_rows_present=table.get("gain_flat") is not None,
                       table_ds=table["ds"], law_ds=(gain_law or {}).get("ds"),
                       flat_for_ds_present=table.get("gain_flat_for_ds") is not None,
                       legacy_auto_fallback=spec.legacy_chain)
        gain_mode = gdec.effective
        law_block_local = [b.text for b in gdec.law_blockers]
        a_gain_decision = gdec
        cell_mode, _note = _decide(decisions.resolve_cell_mode, a_req.cell,
                                   gain_mode, a_req.gain)
    else:
        gain_mode, cell_mode = prelude_gain_mode, prelude_cell_mode
        a_gain_decision = gain_decision
    state["mode"] = gain_mode
    # The legacy Gain map reads the H3 growth slope; the default compression
    # path never acquires it. Measure at first demand, never before.
    if gain_mode == "map" and obs is not None and obs.growth is None:
        obs_eff = ensure_growth_measurement(obs, a_req, nam_rate, work, nam_core)
    else:
        obs_eff = obs
    if gain_mode == "h3":
        _decide(decisions.validate_h3_mode, table_label=a_req.table, drive=a_req.drive,
                record_supplied=a_req.record_json is not None, law_present=gain_law is not None,
                flat_rows_present=table.get("gain_flat") is not None, table_ds=table["ds"],
                law_ds=(gain_law or {}).get("ds"), law_rungs=table.get("gain_law_rungs"))
    if gain_mode == "compression":
        _decide(decisions.validate_compression_mode, drive=a_req.drive,
                record_supplied=a_req.record_json is not None)
    _decide(decisions.validate_fixed_gain, a_req.fixed_gain, gain_mode,
            a_req.record_json is not None)

    op_cell_requested = req.cell
    op_cell_reason = cell_reason_initial
    forced_local = False

    # The automatic chain resolves here, per attempt and per rung, over the typed
    # observations; `want_record=False` leaves the composition to the attempt so
    # every decision and every measurement happens exactly once. The planner is
    # invoked only for the strategies it decides (compression, and the H3 retry of
    # an automatic request): a map/flat attempt would discard its OperatingPoint,
    # so re-planning there would be a second decision of the same kind (task 12a).
    op = None
    if (req.gain in (None, "auto") and a_req.record_json is None
            and gain_mode in ("compression", "h3")):
        try:
            op = decisions.plan_automatic(
                decisions.AutomaticRequest(
                    metadata_gain=meta.get("gain"), gear_type=meta.get("gear_type"),
                    drive=a_req.drive, fixed_gain=a_req.fixed_gain,
                    requested_cell=(spec.cell or req.cell) or "auto",
                    clean_ds=spec.clean_ds or req.clean_ds,
                    legacy_auto_fallback=spec.legacy_chain),
                a_cal, obs_eff,
                cab_decision=cab_decision,
                cab_add=rows.cab_add, want_record=False)
        except decisions.PlanError as exc:
            raise GainUnavailable(exc.code, str(exc)) from exc
        except decisions.DecisionsError as exc:
            # sites whose old behaviour was a terminal refusal stay terminal
            raise Refusal(str(exc)) from exc
    if a_req.record_json is not None:
        compose_supplied_record(scratch, a_req, law_block_local, supplied_record, emit=emit)
    elif gain_mode == "compression":
        compose_compression_attempt(env, rows, scratch, a_req=a_req, cell_mode=cell_mode,
                                   gain_law=gain_law, p_nam=p_nam, req=req, spec=spec,
                                   state=state, obs=obs_eff, op=op, emit=emit)
    elif gain_mode == "h3":
        compose_h3_law_attempt(env, rows, scratch, a_req=a_req, cell_mode=cell_mode,
                               gain_law=gain_law, measured=measured, p_nam=p_nam, rail=rail,
                               req=req, spec=spec, obs=obs_eff, op=op, emit=emit)
    else:
        compose_fixed_map_base_attempts(env, rows, scratch, a_req=a_req,
                                       gain_mode=gain_mode, law_block_local=law_block_local,
                                       p_nam=p_nam, req=req, state=state, obs=obs_eff, emit=emit)
    record = scratch.record
    table = scratch.table
    gain_prov = scratch.gain_prov
    gain_override = scratch.gain_override
    op_cell = scratch.op_cell
    op_switch = scratch.op_switch
    op_knee = scratch.op_knee
    op_raw = scratch.op_raw
    op_applied = scratch.op_applied
    op_clamped = scratch.op_clamped
    p_flat_fine_target = scratch.p_flat_fine_target
    fixed_sweep = scratch.fixed_sweep
    guards_enforced = scratch.guards_enforced
    record_fine = scratch.record_fine
    record_eq = scratch.record_eq
    op_cell_reason = scratch.op_cell_reason
    if a_req.record_json is None:
        record, record_fine, record_eq = apply_record_refinements(
            record, gain_mode=gain_mode, a_req=a_req, fine_spec=fine_spec,
            p_nam_fine=p_nam_fine, p_flat_fine_target=p_flat_fine_target,
            cab_row=rows.cab_row, cab_add_fine=rows.cab_add_fine, table=table, emit=emit)
        emit(f"S3 composed  bin0=0  min {min(record[1:]):+.2f}  max {max(record[1:]):+.2f} dB "
              f"(band power, offset {float(table['level_offset_db']):+.1f}, shelf "
              f"{float(table.get('shelf_db', 0.0)):+.2f}, "
              + (f"cabinet {a_req.cab}: {CAB_SPLIT}" if rows.cab_row else "cabinet off") + ")")
        # ---- guards: characteristic coverage + composed record + class ------------
        a_measured = nam_metrics(paths["nam_out"], paths["probe_out"], nam_rate, table)
        a_guards = guard_values(h_nam, record, table)
        a_guard_reasons = check_class(a_measured, table, a_guards) if guards_enforced else []
        if not guards_enforced:
            a_guards["enforced"] = False
            a_guards["note"] = ("reported only: the clean cell is not calibrated for the high cell's "
                                "characteristic/composed-record envelope")
        lim = table["guards"]
        emit(f"   guards  d {a_guards['model_d_db']:+.2f} dB (limit "
              f"{float(lim['model_transfer_d_max_db']):.1f})  mean "
              f"{a_guards['record_mean_shift_db']:+.2f} dB (limit "
              f"+-{float(lim['record_mean_shift_max_db']):.1f})  rms "
              f"{a_guards['record_rms_dist_db']:.2f} dB (limit "
              f"{float(lim['record_rms_dist_max_db']):.1f})")
        emit(f"   class   ss_gain {a_measured['ss_gain_db']:+.2f} dB  crest {a_measured['crest']:.3f}  "
              f"decay {a_measured['decay_2_8k_dbs']:.1f} dB/s (n={a_measured['decay_n']})")
        # The characteristic envelope is a **warning by default**: it measures the
        # distance from the Mesa-1 calibration, and the listening test found 7 of 10 refused sources
        # rated 7-9 with 0 false accepts. Refusal is opt-in.
        if a_guard_reasons:
            if a_req.strict_envelope and not a_req.force:
                for reason in a_guard_reasons:
                    emit(f"REFUSED: {reason}")
                emit("this source is outside the calibrated characteristic envelope/class; "
                      "pass --force to convert anyway, or drop --strict-envelope for a warning.")
                write_refusal(out, json_path, prov_path, a_req, rail, a_guard_reasons,
                              a_guards, a_measured, reason="guards", cab=cab_prov,
                              drive=drive_prov)
                raise _RefusedSilently(" | ".join(a_guard_reasons))
            a_guards["policy"] = "force" if a_req.force else "warn"
            a_guards["envelope_warning"] = not a_req.force
            if a_req.force:
                forced_local = True
                for reason in a_guard_reasons:
                    emit(f"forced past: {reason}")
            else:
                for reason in a_guard_reasons:
                    emit(f"WARNING: {reason}")
                emit("continuing: this source is outside the calibrated characteristic envelope "
                      "(a warning, not a refusal) — pass --strict-envelope to refuse, --force to "
                      "silence")
        else:
            a_guards["policy"] = "ok" if not a_guard_reasons else a_guards.get("policy")
        emit("   guards satisfied" + ("  [FORCED: values above were overridden]" if forced_local else ""))
    else:
        # The supplied-record path measured nothing itself: S0 computed its guards
        # on the record verbatim, and there is no probe to characterise.
        a_measured = {}
        a_guards = s0_guards
        a_guard_reasons = s0_guard_reasons

    # ---- range fit: shift a record that is outside the bank's window -------------------
    # Range fitting (`nam2krig.record.fit_record_range`) lowers an over-ceiling record and
    # compensates with Volume; it is distinct from the optional --record-fit spectral
    # refinement above. The arithmetic lives in the module; only the console stays here.
    try:
        fit = record_ops.fit_record_range(
            record, ceiling_db=RECORD_CEILING_DB, param_units=table["param_units"],
            units_per_db=VOLUME_UNITS_PER_DB, strict=a_req.strict_record)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc))
    a_fit = fit.as_dict()
    # expose the Volume bookkeeping from the result (requested vs
    # actually stored vs saturated at the 14-bit rail); `as_dict()` stays legacy.
    a_fit["volume_applied"] = fit.volume_applied
    a_fit["volume_saturated"] = fit.volume_saturated
    if fit.applied:
        record = fit.bins
        table = dict(table)
        table["param_units"] = fit.param_units
        emit(f"note: the composed record maxes at {fit.before_max_db:+.1f} dB (window {RECORD_CEILING_DB:+.0f}); "
              f"shifted it by {fit.shift_db:.1f} dB and added {fit.volume_units} units to Volume "
              f"({fit.volume_value}) — automatic record fit. If the source is "
              f"hot the delivered peak can reach full scale; check the render")
        emit("warning: a record this far above the window is the **boost sub-class** — on the "
              "99-source corpus it held 14 of its 17 far builds (82 % recall, 9 % false flags there), "
              "but it does not fire on railed high-cell sources, which are far the other way. "
              "The fit recovers buildability, not the drive")
    elif fit.skip_reason == "strict-record":
        emit(f"note: the composed record maxes at {fit.before_max_db:+.1f} dB (window "
              f"{RECORD_CEILING_DB:+.0f}); --strict-record given, so it will not be fitted "
              f"(the build will refuse)")

    return AttemptResult(
        spec=spec, gain_mode=gain_mode, cell_mode=cell_mode, a_req=a_req, table=table,
        gain_prov=gain_prov, gain_override=gain_override, record=record,
        measured=a_measured, guards=a_guards, guard_reasons=a_guard_reasons,
        guards_enforced=guards_enforced, forced=forced_local,
        record_offset=a_fit, fixed_sweep=fixed_sweep, p_flat_fine_target=p_flat_fine_target,
        record_fine=record_fine, record_eq=record_eq,
        op_cell=op_cell, op_switch=op_switch, op_knee=op_knee,
        op_raw=op_raw, op_applied=op_applied, op_clamped=op_clamped,
        op_cell_requested=op_cell_requested, op_cell_reason=op_cell_reason,
        gain_decision=a_gain_decision, law_block=tuple(law_block_local),
        cab_row=rows.cab_row, drive_entry=rows.drive_entry, drive_row=rows.drive_row)



def select_and_compose(loaded: LoadedInputs, rendered: RenderedSource | None,
                       *, emit=print) -> Selected:
    req = loaded.req
    cab_prov = loaded.cab_prov
    drive_prov = loaded.drive_prov
    law_block = list(loaded.law_block)
    gain_decision = loaded.gain_decision
    cab_row = loaded.cab_row
    drive_entry = loaded.drive_entry
    drive_row = loaded.drive_row
    rail_status = rendered.rail_status if rendered is not None else "skipped"
    rail_warning = rendered.rail_warning if rendered is not None else None
    rail_reasons = list(rendered.rail_reasons) if rendered is not None else []
    rail = rendered.rail if rendered is not None else None
    forced = loaded.forced_s0 or (rendered is not None and rendered.forced_rail)
    env = ConversionEnv(loaded=loaded, rendered=rendered)

    # ---- S3: the selection sequence ------------------------------------
    # Bounded and per-conversion: every attempt is a local SelectionSpec applied to
    # copies of the request and the table; recoverable failures append the next
    # finite transition from the policy table in `_next_transition`; input, guard,
    # strict-record and verification refusals propagate untouched. No argv rewriting,
    # no recursion into main/_run, no process environment, no mutable global: the
    # `history` list below is the only retry state, and it logs every attempt and its
    # outcome exactly once. Identical settings are never attempted twice.
    def far_for(result):
        """The far-build score for one composed attempt (advice only, as before)."""
        fit = result.record_offset
        f = fs.advice({"fit": fit.get("shift_db") or 0.0,
                       "r_mean": fit.get("before_mean_db"),
                       "rail_slope": (rail or {}).get("slope_db_per_db"),
                       "residual": (result.gain_prov or {}).get("predicted_residual_dbc"),
                       "crest": (result.measured or {}).get("crest"),
                       "model_d": (result.guards or {}).get("model_d_db")})
        if cab_row is not None and f.get("score") is not None:
            # The score was fitted on **cab-off** conversions; in the cab-on path it
            # saturates, so report the number but do not advise on it.
            f = suppress_far_advice(f)
        return f

    state = {"switched": False, "mode": None, "law_detail": None}

    def _next_transition(spec, gu, state):
        """The finite policy table: which transition follows which recoverable failure.

        Returns the next SelectionSpec -- printing its one-time note -- or None when
        the failure stands as a refusal. The *context* (which attempt failed, what
        was requested) decides recovery; exception messages are never matched."""
        auto_cell = req.cell in (None, "auto")
        if spec.hot_alt is not None:
            return None                        # keep-original handled at the catch site
        if state["switched"] and req.gain in (None, "auto", "compression") and auto_cell \
                and not spec.legacy_chain:
            if spec.cell is None:
                emit(f"note: the switched high-cell compression build refused ({gu.detail}); "
                      f"retrying the clean cell at its clamped Gain")
                return SelectionSpec(cell="clean")
            # the clamped-clean retry itself failed: broader fallback now -- but only
            # where the request was automatic. An explicit --gain compression has no
            # legacy chain to fall into (it would resolve to compression again), so it
            # terminates once its permitted alternative is exhausted.
            if req.gain not in (None, "auto"):
                return None
            emit(f"note: compression Gain cannot build this source ({gu.detail}); falling back to "
                  f"the legacy Gain law / map / fixed-base chain")
            return SelectionSpec(legacy_chain=True)
        if (not spec.legacy_chain and state["mode"] == "compression"
                and req.gain in (None, "auto") and auto_cell):
            emit(f"note: compression Gain cannot build this source ({gu.detail}); falling back to "
                  f"the legacy Gain law / map / fixed-base chain")
            return SelectionSpec(legacy_chain=True)
        if state["mode"] == "h3" and auto_cell and req.gain in (None, "auto"):
            state["law_detail"] = gu.detail[:400]
            emit(f"note: the per-NAM Gain law cannot resolve this source ({gu.detail}); falling "
                  f"back to the source's Gain map (H3 growth slope -> Gain) in the high cell")
            return SelectionSpec(gain="map", cell="high")
        return None

    history: list[dict] = []
    hot_info: dict | None = None
    sequence: list[SelectionSpec] = [SelectionSpec()]
    tried: set = {()}
    winner: "AttemptResult | None" = None
    fallback_winner: "AttemptResult | None" = None
    hot_tried = False
    far: dict | None = None
    idx = 0
    while idx < len(sequence):
        spec = sequence[idx]
        idx += 1
        key = (spec.gain, spec.cell, spec.ds, spec.clean_ds, spec.legacy_chain)
        if key in tried:
            continue                           # never repeat identical settings
        tried.add(key)
        history.append({"selection": spec.describe(), "outcome": "attempted"})
        try:
            result = compose_attempt(env, spec, state, emit=emit)
        except _RefusedSilently:
            history[-1]["outcome"] = "refused"
            raise
        except GainUnavailable as gu:
            history[-1]["outcome"] = f"unavailable:{gu.code}"
            if spec.hot_alt is not None and fallback_winner is not None:
                emit(f"note: the hot knee row cannot build this source ({gu.detail}); "
                      f"keeping the clean-cell build")
                winner = fallback_winner
                break
            nxt = _next_transition(spec, gu, state)
            if nxt is None:
                raise Refusal(gu.detail) from None
            sequence.append(nxt)
            continue
        except Refusal:
            history[-1]["outcome"] = "refused"
            raise
        history[-1]["outcome"] = "ok"
        far = far_for(result)
        if spec.hot_alt is not None:
            winner = result                    # the alternative composed: it replaces the original
            break
        # hot-clean: an eligible clean-cell H3 build gets ONE alternative attempt;
        # its failure keeps the viable original (the kill switch stays honoured).
        if not hot_tried and hot_clean_applies(req, result.gain_prov, result.table, far):
            err = hot_row_drive_error(result.table,
                                      (result.gain_prov or {}).get("h3_playing_level"))
            mode = ("fitted" if err is not None and abs(err) > HOT_DRIVE_ERR_DB else "hot")
            why = ((f"the hot row's fixed `Gain` 12000 is {err:+.1f} dB from the source's "
                    f"playing-level H3, so it is rebuilt on the **fitted clean cell** "
                    f"(`--cell clean --clean-ds 12288`, per-source Gain) instead")
                   if mode == "fitted" else
                   ("it is rebuilt on the **hot knee row** (`--ds 12288`: `Gain` 12000, "
                    f"`DS` 12288, `Comp` 16383)"))
            emit(f"note: hot-clean — the clean-cell build scores {far['score']:.2f} on the "
                  f"far-build scale (cut {req.hot_clean_cut:.2f}), so {why}; `--no-hot-clean` "
                  f"keeps the clean cell")
            hot_tried = True
            fallback_winner = result
            hot_info = {"score": float(f"{far['score']:.4f}"),
                        "cut": float(f"{req.hot_clean_cut:.2f}"), "mode": mode,
                        "drive_error_db": (None if err is None else round(err, 2)),
                        "from_cell": "clean"}
            sequence.append(SelectionSpec(cell="clean", clean_ds=12288, hot_alt="fitted")
                           if mode == "fitted" else SelectionSpec(ds=12288, hot_alt="hot"))
            continue
        winner = result
        break

    # ---- the winning attempt's values feed S4 and the report ------------------------------
    measured = winner.measured
    guards = winner.guards
    guard_reasons = winner.guard_reasons
    forced = forced or winner.forced
    gain_mode = winner.gain_mode
    cell_mode = winner.cell_mode
    guards_enforced = winner.guards_enforced
    gain_decision = winner.gain_decision
    law_block = list(winner.law_block)
    # S4 and the provenance describe the winning attempt's rung, not the proposal
    gain_decision = winner.gain_decision or gain_decision
    cab_row = winner.cab_row
    drive_entry = winner.drive_entry
    drive_row = winner.drive_row
    cab_prov = cab_provision(cab_row, req.cab) if cab_row is not None else None
    drive_prov = (drive_provision(drive_entry, drive_row)
                  if drive_entry is not None else None)
    return Selected(attempt=winner, history=history, hot_info=hot_info, far=far,
                    cab_row=cab_row, drive_entry=drive_entry, drive_row=drive_row,
                    cab_prov=cab_prov, drive_prov=drive_prov,
                    gain_decision=gain_decision, law_block=law_block,
                    gain_mode=gain_mode, cell_mode=cell_mode,
                    guards_enforced=guards_enforced, guards=guards,
                    guard_reasons=guard_reasons, measured=measured,
                    forced=forced, rail=rail, rail_status=rail_status,
                    rail_warning=rail_warning, rail_reasons=rail_reasons)


# ---------------------------------------------------------------------------
# Stage 5: the final volume trim (the record's own headroom policy).
# ---------------------------------------------------------------------------

def apply_volume_trim(selected: Selected, *, emit=print) -> Selected:
    req = selected.attempt.a_req
    record = selected.attempt.record
    table = selected.attempt.table
    if req.volume_db:
        # a level-only trim on the *cell's* Volume, after the cell (and any clean block) is resolved
        pu = dict(table["param_units"])
        amp = list(pu["1280"])
        amp[3] = max(0, min(16383, int(round(amp[3] + VOLUME_UNITS_PER_DB * req.volume_db))))
        pu["1280"] = amp
        table = dict(table, param_units=pu)
    return replace(selected, attempt=replace(selected.attempt, record=record, table=table))


def _param_key(table: dict, unit: int):
    """Find the table's param_units key for a numeric unit (string or int key)."""
    pu = table.get("param_units") or {}
    for key in pu:
        try:
            if int(key) == int(unit):
                return key
        except (TypeError, ValueError):
            continue
    return None


def _param_value(table: dict, unit: int, index: int):
    """Read one ordinary parameter value from a table row, or None if unavailable."""
    key = _param_key(table, unit)
    if key is None:
        return None
    values = (table.get("param_units") or {}).get(key)
    if not isinstance(values, (list, tuple)) or index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _container_param_value(path, unit: int, index: int):
    """Read one ordinary parameter value from the container (existing parser)."""
    try:
        params, _ = ke.parse_krig_events(path)
    except Exception:
        return None
    values = params.get(int(unit))
    if not isinstance(values, list) or index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _headroom_cab_evidence(loaded: LoadedInputs, selected: Selected, req) -> tuple[bool, bool]:
    """Return (automatic_cab, measured_direct_cab_off) from the resolved decision."""
    cab = loaded.cab_decision
    if cab is None:
        return False, False
    codes = set(getattr(cab, "codes", ()) or ())
    automatic = bool(getattr(cab, "requested", None) == "auto"
                     and not getattr(cab, "explicit", False)
                     and getattr(req, "cab_preset", None) is None)
    direct_off = bool(
        automatic
        and getattr(cab, "measured", False)
        and getattr(cab, "measured_class", None) == "cab_out"
        and getattr(cab, "effective", None) == "off"
        and "measured-cab-out" in codes
        and "no-preset-fallback" not in codes
        and "classification-unavailable" not in codes
        and "supplied-record" not in codes
        and getattr(cab, "asset", None) is None
        and getattr(req, "cab", None) == "off"
        and selected.cab_row is None
        and selected.attempt.cab_row is None
    )
    return automatic, direct_off


def apply_direct_headroom(loaded: LoadedInputs, selected: Selected, *, emit=print) -> Selected:
    """Stage 7b: automatic direct-amp headroom correction (pure decision + copies).

    Runs after the explicit volume trim and before build/verify/publish.  Only
    the ordinary automatic high-cell compression direct path can be corrected;
    every other path receives no parameter edits and keeps a clear JSON skip
    reason.  Table lists are copied, never mutated.
    """
    req = loaded.req
    attempt = selected.attempt
    a_req = attempt.a_req
    table = attempt.table
    record = attempt.record

    # Final resolved settings and the original request are both inspected.
    automatic_gain = bool(req.gain in (None, "auto")
                          and getattr(a_req, "gain", req.gain) in (None, "auto"))
    automatic_cell = bool(req.cell in (None, "auto")
                          and getattr(a_req, "cell", req.cell) in (None, "auto"))
    automatic_cab, measured_direct_cab_off = _headroom_cab_evidence(loaded, selected, req)
    builtin_container = bool(loaded.container_generated and req.container is None)
    try:
        shipped_calibration = Path(req.table).resolve() == SHIPPED_TABLE.resolve()
    except (TypeError, OSError):
        shipped_calibration = False
    gain_prov = attempt.gain_prov or {}
    gdec = attempt.gain_decision
    effective_compression = bool(
        selected.gain_mode == "compression"
        and attempt.gain_mode == "compression"
        and gain_prov.get("mode") == "compression"
        and (gdec is None or getattr(gdec, "effective", None) == "compression")
    )
    high_cell = bool(gain_prov.get("cell") == "high")
    forced = bool(getattr(req, "force", False) or selected.forced or attempt.forced)
    spec = attempt.spec
    spec_plain = bool(
        spec is not None and spec.gain is None and spec.cell is None and spec.ds is None
        and spec.clean_ds is None and not spec.legacy_chain and spec.hot_alt is None
    )
    history = selected.history
    history_plain = bool(isinstance(history, list) and len(history) == 1
                         and isinstance(history[0], dict)
                         and history[0].get("outcome") == "ok")
    fallback_or_retry = not (spec_plain and history_plain and selected.hot_info is None)
    supplied_record = bool(req.record_json is not None or loaded.supplied_record is not None)
    fixed_or_manual_mode = bool(
        req.fixed_gain is not None or attempt.fixed_sweep is not None
        or req.drive != calibration.DRIVE_FLAT or req.clean_ds is not None
    )
    custom_record_eq = bool(req.record_eq_json is not None or attempt.record_eq is not None)
    fine_fit = bool(req.record_fit or (attempt.record_fine or {}).get("applied"))
    range_fit_applied = bool((attempt.record_offset or {}).get("applied"))

    evidence = decisions.DirectHeadroomEvidence(
        automatic_gain=automatic_gain, automatic_cell=automatic_cell,
        automatic_cab=automatic_cab, builtin_container=builtin_container,
        shipped_calibration=shipped_calibration,
        effective_compression=effective_compression, high_cell=high_cell,
        measured_direct_cab_off=measured_direct_cab_off, forced=forced,
        fallback_or_retry=fallback_or_retry, supplied_record=supplied_record,
        fixed_or_manual_mode=fixed_or_manual_mode, custom_record_eq=custom_record_eq,
        fine_fit=fine_fit, range_fit_applied=range_fit_applied,
    )
    amp_before = _param_value(table, 1280, 3)
    table_rig = _param_value(table, 513, 0)
    container_rig = _container_param_value(loaded.container_path, 513, 0)
    rig_before = table_rig if table_rig is not None else container_rig
    requested_ds = req.ds if isinstance(req.ds, int) and not isinstance(req.ds, bool) else None
    table_ds = table.get("ds")
    resolved_ds = table_ds if isinstance(table_ds, int) and not isinstance(table_ds, bool) else None
    param_ds = _param_value(table, 1152, 5)
    if resolved_ds == 14336:
        # The actual written DS parameter is 1152:5; missing/mismatched evidence
        # is not accepted as an ordinary DS-14336 build.
        if param_ds is None:
            resolved_ds = None
        elif param_ds != 14336:
            resolved_ds = param_ds

    decision = decisions.direct_headroom_decision(
        record, amp_before=amp_before, rig_before=rig_before,
        requested_ds=requested_ds, resolved_ds=resolved_ds,
        evidence=evidence, volume_trim_db=req.volume_db,
    )
    if decision.applied:
        pu = dict(table["param_units"])
        key = _param_key(table, 1280)
        if key is None or not isinstance(pu.get(key), (list, tuple)) or len(pu[key]) <= 3:
            # Defensive: the decision cannot be applied without writable 1280:3.
            raise Refusal("headroom correction: table row has no writable Amp Volume 1280:3")
        amp = list(pu[key])
        amp[3] = int(decision.amp_after)
        pu[key] = amp
        table_new = dict(table, param_units=pu)
        emit(f"note: direct-amp headroom: peak {decision.peak_db:.4f} dB -> cut "
             f"{decision.applied_cut_db} dB; Amp Volume {decision.amp_before} -> "
             f"{decision.amp_after}, Rig Volume {decision.rig_before} -> {decision.rig_after}")
        return replace(selected, attempt=replace(attempt, table=table_new),
                       headroom=decision)
    if decision.reason == "out_of_range":
        emit(f"WARNING: direct-amp headroom correction skipped: {decision.skip_reason}")
    return replace(selected, headroom=decision)


# ---------------------------------------------------------------------------
# Stage 6: build the temporary rig, verify it, write metadata and verify again;
# publish by atomic replace only once everything verified.
# ---------------------------------------------------------------------------

def build_verify_publish(loaded: LoadedInputs, selected: Selected,
                         *, emit=print) -> PublishedRig:
    req = loaded.req
    out = loaded.out
    json_path = loaded.json_path
    prov_path = loaded.prov_path
    build_path = loaded.build_path
    container_path = loaded.container_path
    container_generated = loaded.container_generated
    nam_info = loaded.nam_info
    cab_row = selected.cab_row
    drive_entry = selected.drive_entry
    cab_prov = selected.cab_prov
    drive_prov = selected.drive_prov
    record = selected.attempt.record
    table = selected.attempt.table
    gain_override = selected.attempt.gain_override
    guards = selected.guards
    guard_reasons = selected.guard_reasons
    guards_enforced = selected.guards_enforced
    far = selected.far
    gain_prov = selected.attempt.gain_prov
    measured = selected.measured
    rail = selected.rail
    # ---- S4: build -----------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    headroom = getattr(selected, "headroom", None)
    rig_volume = (headroom.rig_after if headroom is not None and headroom.applied else None)
    report = build_rig(record, table, container_path, build_path, cab_row=cab_row,
                       gate=(req.gate if req.gate is not None else DEFAULT_GATE),
                       drive=drive_entry, gain_override=gain_override,
                       rig_volume=rig_volume)
    if headroom is not None and headroom.applied:
        eq = (report.get("params") or {}).get("equal_requested") or {}
        if not (eq.get("1280") and eq.get("513")):
            build_path.unlink(missing_ok=True)
            raise Refusal("headroom correction parameter read-back did not confirm "
                          "Amp Volume 1280:3 and Rig Volume 513:0")
    emit(f"S4 built   {out}  ({report['output']['bytes']} B, "
          f"{report['params']['edits']} parameter writes)")
    # ---- S5: verify ----------------------------------------------------------------
    try:
        checks = verify(build_path, record, table, report, cab_row=cab_row, drive=drive_entry)
    except Refusal as exc:
        build_path.unlink(missing_ok=True)       # a refused build must not leave a stale rig behind
        write_refusal(out, json_path, prov_path, req, rail, [str(exc)], guards or None,
                      measured or None, reason="verification", cab=cab_prov, drive=drive_prov)
        if "cannot be represented" in str(exc):
            register_open_case(req, nam_info, record, gain_prov, str(exc))
            emit(f"open case: registered {req.nam.name} in {OPEN_REGISTER.name} "
                  f"(a source the bank cannot represent is a task, not a lost item)")
        raise
    # ---- metadata: fill the template's string slots from the NAM -------------------------------
    source_meta, meta_written = {}, {}
    if not req.no_metadata:
        try:
            source_meta = (json.loads(req.nam.read_text()).get("metadata") or {})
        except (OSError, json.JSONDecodeError):
            source_meta = {}
        meta_written = km.nam_strings(
            source_meta, req.nam, table, req.rate,
            cab_asset=(cab_prov["asset"]["name"] if cab_prov else None))
    instrument = req.instrument or ("guitar" if container_generated else None)
    if meta_written or instrument:
        try:
            km.set_strings(build_path, meta_written, instrument=instrument)
            checks = verify(build_path, record, table, report, cab_row=cab_row, drive=drive_entry)
            report["output"]["sha256"] = sha256_file(build_path)
            report["output"]["bytes"] = build_path.stat().st_size
            emit(f"   metadata {len(meta_written)} strings (instrument={instrument or 'preserved'}; "
                  f"file bytes now {report['output']['bytes']})")
        except (ValueError, OSError) as exc:
            build_path.unlink(missing_ok=True)
            raise Refusal(f"could not write the rig metadata: {exc}") from exc
        except Refusal as exc:
            build_path.unlink(missing_ok=True)   # a post-metadata structural failure must not leave a rig
            write_refusal(out, json_path, prov_path, req, rail, [str(exc)], guards or None,
                          measured or None, reason="verification", cab=cab_prov, drive=drive_prov)
            raise
    emit(f"S5 verified  read-back worst {checks['worst_bin_rms_db']:.4f} dB rms; "
          f"structure valid, warnings empty")
    try:
        os.replace(build_path, out)       # atomic: the destination changes only once it verifies
    except OSError as exc:
        build_path.unlink(missing_ok=True)
        raise Refusal(f"could not move the verified rig into place ({out}): {exc}") from exc
    if far.get("far_advised"):
        emit(f"note: far-build score {far['score']:.2f} (cut {far['cut']:.2f}) — this conversion is "
              f"likely to land further from the source than the default build. The score is fitted on "
              f"758 conversions (AUC {far['auc']:.2f} leave-one-out), not ear-validated, and it is "
              f"advice, not a refusal")
    elif far.get("score") is None and guards_enforced and any(
            "record mean shift" in r for r in guard_reasons):
        # the far score needs the Gain law's residual; a fixed-Gain build of an extreme record gets
        # no score. Say the class out loud — the ear rated one of these (a bass amp, record mean
        # -20 dB) **1/10** while the report only carried the generic envelope warnings.
        emit(f"warning: this is the **far class** — the record is "
              f"{float(guards['record_mean_shift_db']):+.1f} dB from the flat response, outside the "
              f"±4 dB the conversion is calibrated on. On the corpus the class is caught by the far "
              f"score (84 %) and the ear rates it much lower (the one ear-rated fixed-Gain case: "
              f"1/10)")
    return PublishedRig(checks=checks, report=report, source_meta=source_meta,
                        meta_written=meta_written, instrument=instrument)


# ---------------------------------------------------------------------------
# Stage 7: assemble the provenance report, render the trace and publish both
# files; the final line names the rig and its hash.
# ---------------------------------------------------------------------------

def write_report(loaded: LoadedInputs, selected: Selected, published: PublishedRig,
                 *, emit=print) -> None:
    req = loaded.req
    out = loaded.out
    json_path = loaded.json_path
    prov_path = loaded.prov_path
    container_generated = loaded.container_generated
    container_sha_generated = loaded.container_sha_generated
    attempt = selected.attempt
    table = attempt.table
    record = attempt.record
    history = selected.history
    hot_info = selected.hot_info
    far = selected.far
    cab_auto = loaded.cab_auto
    cab_row = selected.cab_row
    cab_prov = selected.cab_prov
    drive_prov = selected.drive_prov
    gain_decision = selected.gain_decision
    law_block = selected.law_block
    guards = selected.guards
    guard_reasons = selected.guard_reasons
    forced = selected.forced
    gain_prov = attempt.gain_prov
    measured = selected.measured
    rail = selected.rail
    rail_status = selected.rail_status
    rail_warning = selected.rail_warning
    rail_reasons = list(selected.rail_reasons)
    record_offset = attempt.record_offset
    fixed_sweep = attempt.fixed_sweep
    record_fine = attempt.record_fine
    record_eq = attempt.record_eq
    headroom = getattr(selected, "headroom", None)
    op_cab = loaded.op_cab
    op_cell = attempt.op_cell
    op_switch = attempt.op_switch
    op_knee = attempt.op_knee
    op_raw = attempt.op_raw
    op_applied = attempt.op_applied
    op_clamped = attempt.op_clamped
    op_cell_requested = attempt.op_cell_requested
    op_cell_reason = attempt.op_cell_reason
    checks = published.checks
    report = published.report
    source_meta = published.source_meta
    meta_written = published.meta_written
    instrument = published.instrument
    operating_point = decisions.OperatingPoint(
        cab=op_cab, gain_mode=gain_decision, cell=op_cell, cell_switch=op_switch,
        knee=op_knee, raw_gain=op_raw, applied_gain=op_applied, clamped_at=op_clamped,
        cell_requested=op_cell_requested, cell_reason=op_cell_reason)
    provenance = {
        "tool": "nam_to_krig",
        "schema": "nam-krig-build/2",
        "status": "converted",
        "selection_attempts": history,
        "operating_point": operating_point_dict(
            operating_point, requested_gain_mode=req.gain,
            fallback_reason=("; ".join(law_block) or None) if gain_decision.note else None),
        "table": {"path": str(req.table), "cell": table["cell"],
                  "ds": int(table["ds"]), "sha256": sha256_file(req.table)},
        "nam": ({"path": str(req.nam), "sha256": sha256_file(req.nam)} if req.nam.is_file() else None),
        "di": {"path": str(req.di), "sha256": sha256_file(req.di)},
        "container": ({"source": "generated",
                       "defaults_sha256": sha256_file(gen_container.DEFAULTS_PATH),
                       "sha256": container_sha_generated} if container_generated else
                      {"path": str(req.container), "sha256": sha256_file(req.container)}),
        "rate": req.rate,
        "ds": int(table["ds"]),
        "cab": cab_prov,
        "cab_auto": cab_auto,
        "drive": drive_prov,
        "gain": {**gain_prov, "h3_offset_db": req.h3_offset_db},
        "forced": forced,
        "rail_railed": bool(rail and rail.get("railed")),
        "rail": {"values": rail,
                 "status": rail_status,
                 "warning": rail_warning,
                 "reasons": rail_reasons,
                 "strict": bool(req.strict_rail),
                 "overridden": bool(rail_status == "warning" and req.strict_rail and forced),
                 "skipped": "record-json" if req.record_json is not None else None},
        "measured": measured,
        "guards": {
            "values": guards,
            "thresholds": {k: table["guards"][k] for k in
                           ("model_transfer_d_max_db", "record_mean_shift_max_db",
                            "record_rms_dist_max_db")},
            "reasons": guard_reasons,
            "policy": guards.get("policy"),
            "envelope_warning": bool(guards.get("envelope_warning")),
            "overridden": bool(guard_reasons) and req.force,
            "calibration_model": table.get("model"),
        },
        "record_fit": record_offset,
        "record_fine": record_fine,
        "fixed_gain_sweep": fixed_sweep,
        "record_eq": record_eq,
        "headroom": (headroom.as_dict() if headroom is not None else None),
        "source_metadata": source_meta,
        "instrument": instrument,
        "metadata_written": {f"{k:#08x}": v for k, v in meta_written.items()},
        "far_score": far,
        # applied only when the alternative itself became the build; its row_ds is the
        # rung that actually composed
        "hot_clean": ((dict(hot_info, applied=True, row_ds=int(table["ds"]))
                       if hot_info and attempt.spec.hot_alt is not None
                       else {"applied": False})),
        "record": {"kind": "band_power",
                   "source": ("supplied" if req.record_json is not None else "composed"),
                   "cabinet": table.get("cabinet"),
                   "cabinet_policy": (f"on (1536:0 = 1, 1536:2 = 1; asset "
                                      f"{cab_row['asset']['name']})" if cab_row
                                      else "off (1536:2 = 0)"),
                   "level_offset_db": table["level_offset_db"],
                   "level_solved": table.get("level_solved"),
                   "hf_excess_db": table.get("hf_excess_db"),
                   "shelf_db": float(table.get("shelf_db", 0.0)),
                   "min_db": round(min(record[1:]), 4), "max_db": record_ops.record_peak_db(record),
                   "mean_db": round(sum(record[1:]) / len(record[1:]), 4),
                   "span_db": round(max(record[1:]) - min(record[1:]), 4)},
        "record_policy": {"kind": "band_power",
                          "target": ("10log10(P_nam/P_flat(cab))" if cab_row
                                     else "10log10(P_nam/P_flat)") + ", 86 Hz-15.5 kHz, bin 0 flat",
                          "ds": int(table["ds"]),
                          "offset": float(table["level_offset_db"]),
                          "shelf_db": float(table.get("shelf_db", 0.0)),
                          "cabinet_off": cab_row is None,
                          "split": CAB_SPLIT if cab_row else None,
                          "per_source_correction": False},
        "banks": {b: {"provenance": v["provenance"], "origin": v["origin"],
                      "header": v["header"],
                      "bins_rms_db": (v["bins"] or {}).get("rms_db_vs_request"),
                      "block_md5": v["block"]["md5"]}
                  for b, v in report["banks"].items()},
        "params": report["params"],
        "verify": checks,
        "output": {"path": str(out), "sha256": report["output"]["sha256"],
                   "bytes": report["output"]["bytes"],
                   "bytes_changed_vs_container": report["output"]["bytes_changed_vs_container"]},
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    trace_rows = build_trace(provenance, operating_point=operating_point)
    provenance["decisions"] = trace_rows
    if req.verbose:
        print_trace(trace_rows)
    json_path.write_text(json.dumps(provenance, indent=2) + "\n")
    origins = "; ".join(f"{b}={v['provenance']}" for b, v in report["banks"].items())
    guard_line = (f"record=band_power cabinet={'on' if cab_row else 'off'} "
                  f"ds={int(table['ds'])} "
                  f"offset={float(table['level_offset_db']):+.1f} "
                  f"shelf={float(table.get('shelf_db', 0.0)):+.2f} "
                  f"d={guards.get('model_d_db')} mean={guards.get('record_mean_shift_db')} "
                  f"rms={guards.get('record_rms_dist_db')} forced={forced}")
    cab_line = (f" cab={req.cab} asset={cab_row['asset']['name']} "
                f"sha256={cab_row['asset']['sha256'][:16]} row={cab_row['id']} "
                f"p_flat={cab_prov['row']['p_flat_row']} split={CAB_SPLIT}" if cab_row else "")
    drive_line = (f" drive={drive_prov['id']} drive_row={drive_prov['row']['id']} "
                  f"drive_stage=preshaper-0x11" if drive_prov else " drive=flat")
    if gain_prov["mode"] == "h3" and gain_prov.get("cell") == "clean":
        gain_line = (f" gain=h3 cell=clean gain_row={gain_prov['value']} "
                     f"record_gain={gain_prov['record_gain']} "
                     f"h3_playing={gain_prov['h3_playing_level']:+.2f} "
                     f"A_30={gain_prov['A_30_db']:+.2f} "
                     f"predicted={gain_prov['predicted_delivered_dbc']:+.2f} "
                     f"law_residual={gain_prov['predicted_residual_dbc']:+.2f} "
                     f"reference={gain_prov['law']['level_dbfs']:+.0f}dBFS "
                     f"class_ok=bypassed")
    elif gain_prov["mode"] == "h3":
        rows = gain_prov["p_flat_row"]["between"]
        # the playing-level H3 and its rail margin are optional (a table without a compiled
        # class gate, or an unmeasurable fundamental, leaves them None) — format what exists.
        play_note = (f" h3_playing={gain_prov['h3_playing_level']:+.2f}"
                     if gain_prov.get("h3_playing_level") is not None else "")
        margin_note = (f" rail_margin={gain_prov['rail_margin_db']:+.2f}"
                       if gain_prov.get("rail_margin_db") is not None else "")
        gain_line = (f" gain=h3 gain_row={gain_prov['value']} "
                     f"record_gain={gain_prov['record_gain']} "
                     f"p_flat_row={rows[0]}-{rows[1]}@{gain_prov['p_flat_row']['t']:g} "
                     f"h3_target={gain_prov['h3_target_dbc']:+.2f} "
                     f"offset={gain_prov['offset_db']:+.2f} "
                     f"reference={gain_prov['reference_level']['hz']:.1f}Hz@"
                     f"{gain_prov['reference_level']['level_dbfs']:+.0f}dBFS "
                     f"predicted_residual={gain_prov['predicted_residual_dbc']:.2f}"
                     f"{play_note}{margin_note} "
                     f"class_ok={gain_prov['class_ok']}")
    elif gain_prov["mode"] == "map":
        gain_line = (f" gain=map gain_row={gain_prov['value']} "
                     f"slope={gain_prov['h3_slope_db_per_db']:+.3f}")
    elif gain_prov["mode"] == "compression":
        comp = gain_prov.get("compression") or {}
        gain_line = (f" gain=compression gain_row={gain_prov['value']} cell={gain_prov['cell']} "
                     f"knee={comp.get('knee_dbfs')} raw={gain_prov.get('raw_gain')}")
    else:
        gain_line = f" gain=fixed gain_row={gain_prov['value']}"
    overridden = (" overridden=" + " | ".join(rail_reasons + guard_reasons)) if forced else ""
    if rail is None:
        rail_line = "rail=skipped rail_railed=false"
    elif rail.get("railed"):
        rail_line = (f"rail={rail_status} rail_railed=true delta={rail['delta_db']:+.2f} "
                     f"slope={rail['slope_db_per_db']:+.3f}")
    else:
        rail_line = f"rail=ok rail_railed=false delta={rail['delta_db']:+.2f}"
    prov_path.write_text(
        f"nam_to_krig: nam={provenance['nam']['sha256'] if provenance['nam'] else 'record-json'} "
        f"di={provenance['di']['sha256'][:16]} container={provenance['container']['sha256'][:16]} "
        f"table={provenance['table']['cell']} ds={int(table['ds'])} rate={req.rate} "
        f"{rail_line} {guard_line}{cab_line}{drive_line}{gain_line}{overridden} "
        f"instrument={instrument or 'preserved'} {origins} out={out.name} sha256={report['output']['sha256']}\n")
    emit(f"done  {out}  sha256 {report['output']['sha256'][:16]}  report {json_path.name}")
    return 0


# ---------------------------------------------------------------------------
# The conversion itself: the reading order of the handover, one named call each.
# ---------------------------------------------------------------------------

def convert(req: Request, *, emit=print) -> int:
    """Run one conversion end to end; 0 on success, `Refusal` on any terminal outcome.

    The bounded selection sequence inside stage 4 owns every retry;
    this function only threads the stages and cleans the container scratch file.
    """
    loaded = load_inputs(req, emit=emit)
    container_tmp = loaded.container_tmp
    try:
        if loaded.req.record_json is not None:
            # supplied-record mode converges before writing: no render, no selection;
            # the automatic chain resolves from the request and table alone
            loaded = resolve_operating_point(loaded, emit=emit)
            loaded = check_supplied_record(loaded, emit=emit)
            rendered = None
        else:
            loaded = resolve_operating_point(loaded, emit=emit)
            acquired = acquire_source_signals(loaded)
            rendered = report_source_stage(loaded, acquired, emit=emit)
        selected = select_and_compose(loaded, rendered, emit=emit)
        selected = apply_volume_trim(selected, emit=emit)
        selected = apply_direct_headroom(loaded, selected, emit=emit)
        published = build_verify_publish(loaded, selected, emit=emit)
        write_report(loaded, selected, published, emit=emit)
        return 0
    finally:
        if container_tmp is not None:
            container_tmp.cleanup()

OPEN_REGISTER = ROOT / "out" / "open" / "refused.json"


def register_open_case(req, nam_info: dict, record: list[float], gain_prov: dict,
                       reason: str) -> None:
    """Keep a source the 7-bit bank cannot represent as an **open conversion task**, not a lost item.

    A refusal is the *encoding* hitting its range on this record, not a judgement that the amp cannot
    be represented: all cases measured so far have a record that is almost entirely positive and +43…+54
    dB (a level offset, not a shape), so a record offset with a `Volume` compensation — or a quieter
    `p_flat` cell — is the first thing to try.
    """
    try:
        doc = json.loads(OPEN_REGISTER.read_text()) if OPEN_REGISTER.is_file() else {}
    except Exception:                                    # a corrupt register must not break a build
        doc = {}
    doc.setdefault("schema", "open-case/1")
    cases = doc.setdefault("cases", {})
    sha = sha256_file(req.nam)
    vals = [float(v) for v in record[1:]]
    import datetime as dt
    entry = cases.get(sha, {})
    entry.update({
        "nam": {"path": str(req.nam), "sha256": sha,
                "name": getattr(req.nam, "name", str(req.nam)),
                "rate": nam_info.get("nam", {}).get("sample_rate")},
        "reason": reason,
        "record_db": {"min": round(min(vals), 3), "max": round(max(vals), 3),
                      "span": round(max(vals) - min(vals), 3),
                      "mean": round(sum(vals) / len(vals), 3)},
        "cell": gain_prov.get("cell"), "gain_mode": gain_prov.get("mode"),
        "gain": gain_prov.get("value"),
        "next": ("measured: the record is a positive offset; shifting it down so its max is "
                 "<= +42 dB encodes at 0.015 dB (minimal shift = max - 42), the rest is a Volume "
                 "compensation"),
        "last_seen": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    cases[sha] = entry
    OPEN_REGISTER.parent.mkdir(parents=True, exist_ok=True)
    OPEN_REGISTER.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
