#!/usr/bin/env python3
"""Convert a NAM model into a Kemper `.krig`, fully offline.

Requires the NAM core render binary and ffmpeg. See README.md for setup
and docs/CONVERTER.md for the conversion pipeline, options and limitations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# The builder and its support modules live in the src/nam2krig package.
from nam2krig import build_rig as br  # noqa: E402
from nam2krig import n1_measure as m  # noqa: E402
from nam2krig import dsp_utils as G  # noqa: E402  (self-contained psd / sample_psd / shelf / decay_rate)
from nam2krig.dsp_utils import shelf  # noqa: E402
from nam2krig.dsp_utils import decay_rate  # noqa: E402
from tonekemper.formats import inspect_file  # noqa: E402
from nam2krig import far_score as fs
from nam2krig import record_fit as rf
from nam2krig import krig_meta as km
from nam2krig import nam_source_check as nsc  # noqa: E402
from nam2krig import gen_container  # noqa: E402
from nam2krig import measurements  # noqa: E402
from nam2krig import calibration  # noqa: E402  (task 05: table access)
from nam2krig import record as record_ops  # noqa: E402  (task 05: record arithmetic)
from nam2krig import decisions  # noqa: E402  (task 06: cabinet/cell/Gain decisions)
from nam2krig import validation  # noqa: E402  (task 07: guard/class-envelope policy)
from nam2krig.report import build_trace, operating_point_dict, print_trace, write_refusal  # noqa: E402  (task 07: report formatting)

# Table schema/cell constants live in `nam2krig.calibration` (task 05); re-exported here.
SCHEMA = calibration.SCHEMA
LEGACY_SCHEMAS = calibration.LEGACY_SCHEMAS   # /1 one cell; /2 five; /3 cab rows; /4 drive rows;
#                                             /5 the gain law; /6 p_flat(Gain)
DEFAULT_DS = calibration.DEFAULT_DS   # 4 dB less DistortionSense than the rail
DS_LADDER = (16383, 14336, 12288, 10240, 8192)
CAB_MODES = ("off", "on", "flat")
# The cabinet stage's two live switches (`nam2krig.calibration`): `1536:0` Type selects the
# stage state and `1536:2` EnableParam is the record switch; a cab-enabled rig sets both.
CAB_ON_PARAMS = calibration.CAB_ON_PARAMS
DRIVE_FLAT = calibration.DRIVE_FLAT
CAB_SPLIT = "R_amp = p_nam - p_flat(cab)"
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
DEFAULT_DI = ROOT / "fixtures/di441.wav"
DEFAULT_TABLE = ROOT / "char/table.json"
DEFAULT_PROBE = ROOT / "fixtures/probe.wav"
FLAT = tuple([br.FLAT_UNIT] * 256)
# The per-NAM `--gain h3` law's reference stimulus (compiled offline into the table).
# The corpus' measured cabinet rule (n = 272) and its thresholds: the policy lives in
# `nam2krig.decisions` (task 06); re-exported here for the CLI's public surface.
CAB_RULE_INTERCEPT_DB = decisions.CAB_RULE_INTERCEPT_DB
CAB_RULE_SLOPE_DB_PER_GAIN = decisions.CAB_RULE_SLOPE_DB_PER_GAIN
CAB_RULE_RESIDUAL_THRESHOLD_DB = decisions.CAB_RULE_RESIDUAL_THRESHOLD_DB
# The asset a cab-in source gets when none is named. A NAM's cabinet is not separable (there is no
# IR in the file), so this is a **chosen** asset; it is named in the report and in the rig metadata.
# **The legacy 524 B Mesa Boogie 4x12 beats the modern MesaOversizedSM57VR2 on every tested source**
# (2026-12-12, 5 sources incl. a bass amp): 18-log 2.48 vs 3.43 on `Mesa 1`, and -0.3..-0.6 dB on the
# pack's sources, with the ear distance better on 3 of 4.
DEFAULT_CAB_ASSET = calibration.DEFAULT_CAB_ASSET
#: The input noise gate written into a rig (`input/NoiseGate`, 1152:3). **10100 is the owner's own
#: rig's value** — the re-save of `RZ_92MesaDR_S01` carries it and the device UI reads 0.0, i.e. it
#: is the neutral setting — so it is the shipped default. Measured:
#: the gate is **inert on every metric we have** (FR <=0.03 dB,
#: p99.9 crest 2.803 at 0/4096/8192/10100, ear distance 6.42 -> 6.47 dB) and only attenuates inputs
#: below ~-85 dBFS (gate 4096 ~-98, 8192 ~-92, 10100 ~-85), which is the analogue noise range.
#: `--gate 0` restores the neutral-cell build.
DEFAULT_GATE = 10100
#: Fine-record fit: the reference DI has little energy in the 60-86 Hz band, so the fit uses
#: a +10 dB weight floor below 90 Hz to avoid trading that band away for the 100-160 Hz region.
RECORD_FIT_LOW_HZ = 90.0
RECORD_FIT_LOW_BOOST_DB = 10.0

#: `--hot-clean` needs a source hot enough to under-drive; the hot row is a fixed ~-10 dBc point.
#: The gate itself lives in `nam2krig.decisions` (task 06).
HOT_CLEAN_MIN_H3_DBC = decisions.HOT_CLEAN_MIN_H3_DBC
#: `--hot-clean`'s fixed row (`Gain` 12000 at `DS` 12288) delivers ~-9.1 dBc; when that is this far
#: from the source's playing-level H3 (either way) the row is the wrong operating point and the
#: **fitted** clean cell is used instead. 8 dB is the smallest round value that covers the six
#: ear-rated cases (8.7-14.9 dB) and leaves the 186 nearest builds on the validated hot row.
HOT_DRIVE_ERR_DB = 8.0
# Record arithmetic constants live in `nam2krig.record` (task 05).
RECORD_CEILING_DB = record_ops.RECORD_CEILING_DB      # a record maxing <= +42 dB encodes
VOLUME_UNITS_PER_DB = record_ops.VOLUME_UNITS_PER_DB  # amp/Volume: ~700 units/dB
# Stimulus/measurement constants live in `nam2krig.measurements` (task 04); the Gain-policy
# constants below stay here — they decide what to *do* with the measurements.
from nam2krig.measurements import (GAIN_REF_HZ, GAIN_REF_LEVEL_DBFS, GAIN_TONE_S,
                                   GAIN_TONE_WINDOW, GAIN_MAP_HZ, GAIN_MAP_LEVELS,
                                   SWELL_HZ, SWELL_START_DBFS, SWELL_STOP_DBFS,
                                   SWELL_STEP_DB, SWELL_STEP_S, SWELL_RAMP_S,
                                   SWELL_DISCARD_S, SWELL_MEASURE_S)
#: The single **Gain map** (2026-12-15): `Gain = f(source H3 growth slope)` — the nodes, their
#: measured provenance and the interpolation live in `nam2krig.decisions` (task 06).
GAIN_MAP_NODES = decisions.GAIN_MAP_NODES
#: The compression-Gain curve (`--gain compression`) and the clean-cell post-check constants:
#: the rule, its refit provenance and the switch live in `nam2krig.decisions` (task 06).
COMPRESSION_GAIN_SLOPE = decisions.COMPRESSION_GAIN_SLOPE
COMPRESSION_GAIN_INTERCEPT = decisions.COMPRESSION_GAIN_INTERCEPT
COMPRESSION_CLEAN_KEEP_KNEE_DB = decisions.COMPRESSION_CLEAN_KEEP_KNEE_DB
COMPRESSION_CLEAN_KEEP_COMP30_DB = decisions.COMPRESSION_CLEAN_KEEP_COMP30_DB


class Refusal(RuntimeError):
    """Raised when the source is outside the calibrated class (exit status 2)."""


def _decide(fn, *args, **kwargs):
    """Call a `nam2krig.decisions` function, mapping its refusals onto this CLI's type."""
    try:
        return fn(*args, **kwargs)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc


@dataclass(frozen=True, kw_only=True)
class SelectionSpec:
    """One bounded selection attempt: local overlays on the request (task 08).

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


class GainUnavailable(Refusal):
    """A selection/composition failure the bounded sequence may recover from.

    Classified at the source (the seam that knows whether the failure is a known
    recoverable one); `code` is stable and `detail` is the legacy refusal text. The
    loop's policy table decides per attempt context whether to append a transition
    or let it stand as a refusal -- exception *messages* are never matched. Left
    unhandled at the end of the sequence it behaves exactly like a refusal (exit 2).
    """

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail or code
        super().__init__(self.detail)


@dataclass(frozen=True, kw_only=True)
class AttemptResult:
    """One successful selection attempt: everything S4 and the report need.

    Values are captured *inside* the attempt (its own request overlay, its own
    table copy, its own composed record), so attempts never share mutable state
    and the winner's facts reach the pipeline unchanged."""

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
    # the winning attempt's *effective* decision (task 08 review): the report renders
    # these, never the prelude's proposal nor a failed alternative's.
    gain_decision: object = None
    law_block: tuple = ()
    cab_row: object = None
    drive_entry: object = None
    drive_row: object = None


class _RefusedSilently(Refusal):
    """The refusal report is written and the reason printed; exit 2 without a second line.

    The guard/class envelope path used to `return 2` from inside the pipeline after
    writing its own refusal file; the attempt loop re-raises instead of returning, so
    `main()` must not print another REFUSED line for it."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- S0 table
# Table access lives in `nam2krig.calibration` and record composition in
# `nam2krig.record` (task 05). These adapters keep the legacy call sites and map
# the modules' errors onto this CLI's refusal type; the runtime package never
# imports the CLI. DEFAULT_GUARDS is re-exported from calibration.
DEFAULT_GUARDS = calibration.DEFAULT_GUARDS


def load_table(path: Path, rate: int, ds: int = DEFAULT_DS) -> dict:
    """Adapter — `nam2krig.calibration.load_table` (one parse per call)."""
    try:
        return calibration.load_table(path, rate, ds)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))


def _load_calibration(path: Path, rate: int, ds: int) -> calibration.Calibration:
    """One parse per conversion: the cell row, cab row and drive row share it."""
    try:
        return calibration.Calibration.load(path, rate, ds)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))


def load_cab_row(path: Path, rate: int, ds: int, cab: str,
                 preset: Path | None = None, asset_root: Path | None = None) -> dict | None:
    """Adapter — `nam2krig.calibration.load_cab_row` (standalone; _run shares one parse)."""
    try:
        return calibration.load_cab_row(path, rate, ds, cab, preset, asset_root)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))


def load_drive_row(table_path: Path, rate: int, ds: int, drive: str,
                   cab_row: dict | None) -> tuple[dict, dict] | tuple[None, None]:
    """Adapter — `nam2krig.calibration.load_drive_row` (standalone)."""
    try:
        return calibration.load_drive_row(table_path, rate, ds, drive, cab_row)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))


def compose_record(p_nam, row: dict) -> list[float]:
    """Adapter — `nam2krig.record.compose_record`."""
    return record_ops.compose_record(p_nam, row)


fine_at_rows = record_ops.fine_at_rows
p_flat_at = record_ops.p_flat_at


def compose_fixed_gain(p_nam, table: dict, gain: int,
                       cab_add: list[float] | None = None,
                       want_fine: bool = True) -> dict:
    """Adapter — `nam2krig.record.compose_fixed_gain`."""
    try:
        return record_ops.compose_fixed_gain(p_nam, table, gain, cab_add,
                                             want_fine=want_fine)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc))


def compose_cell_gain(p_nam, table: dict, cell: str, cc: dict | None, gain: int,
                      cab_add: list[float] | None = None,
                      want_fine: bool = True) -> dict:
    """Adapter — `nam2krig.record.compose_cell_gain`."""
    try:
        return record_ops.compose_cell_gain(p_nam, table, cell, cc, gain, cab_add,
                                            want_fine=want_fine)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc))


def apply_record_eq(record: list[float], spec: dict, rate: int) -> tuple[list[float], dict]:
    """Adapter — `nam2krig.record.apply_record_eq`."""
    try:
        return record_ops.apply_record_eq(record, spec, rate)
    except record_ops.RecordError as exc:
        raise Refusal(str(exc))


def math_lerp(xs: list[float], ys: list[float], x: float) -> float:
    """Piecewise-linear interpolation, flat outside the range (kept local: no numpy here)."""
    return record_ops.lerp_curve(xs, ys, x)


# ------------------------------------------------------------------- `--gain h3`: the law

record_offset = decisions.record_offset  # adapter (task 06): the offset lives in nam2krig.decisions

def measure_h3_target(nam: Path, nam_rate: int, work: Path,
                      level_dbfs: float = GAIN_REF_LEVEL_DBFS,
                      nam_core: Path | None = None) -> dict:
    """Adapter — the acquisition lives in `nam2krig.measurements.harmonics`."""
    return measurements.harmonics(nam, nam_rate, work, level_dbfs=level_dbfs,
                                  nam_core=nam_core).as_dict()


def measure_h3_growth(nam: Path, nam_rate: int, work: Path,
                      nam_core: Path | None = None) -> dict:
    """Adapter — `nam2krig.measurements.h3_growth` (legacy Gain map stage only)."""
    return measurements.h3_growth(nam, nam_rate, work, nam_core=nam_core).as_dict()


gain_from_slope = decisions.gain_from_slope  # adapter (task 06): the Gain map lives in nam2krig.decisions

gain_from_compression = decisions.gain_from_compression  # adapter (task 06): the knee formula lives in nam2krig.decisions

def compression_cell_for_auto(cell: str, cell_mode: str, raw_gain: int, cc: dict | None,
                              knee_dbfs: float | None, comp30: float | None,
                              table: dict | None = None) -> tuple[str, str | None]:
    """Adapter — the post-check decision lives in `nam2krig.decisions.compression_cell_switch`."""
    sw = decisions.compression_cell_switch(cell, cell_mode, raw_gain, cc, knee_dbfs, comp30)
    return sw.new_cell, sw.why

def measure_swell_knee(nam: Path, nam_rate: int, work: Path,
                       nam_core: Path | None = None) -> dict:
    """Adapter — acquisition and the pure knee calculation live in
    `nam2krig.measurements`. The Gain formula is policy: it stays out of the
    measurement result, and the report builder adds its own constants.
    """
    try:
        return measurements.acquire_swell(nam, nam_rate, work,
                                          nam_core=nam_core).as_dict()
    except measurements.MeasurementError as exc:
        raise Refusal(str(exc))


def gain_from_h3(law: dict, h3_target: float, offset: float,
                 check_segment: bool = True, clamp_out_of_range: bool = False) -> dict:
    """Adapter — the law inversion lives in `nam2krig.decisions` (task 06); refusals keep their wording."""
    try:
        return decisions.gain_from_h3(law, h3_target, offset, check_segment=check_segment,
                                      clamp_out_of_range=clamp_out_of_range)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc


#: Where relative paths **stored in the table** (cabinet assets) are resolved. Defaults to this
#: repository; `--asset-root` overrides it so another tree's table can be used verbatim (the
#: research harness does this: its `char/table.json` names assets under `rig packs/`).
ASSET_ROOT = ROOT


def _resolve(path, asset_root: Path | None = None) -> Path:
    """Resolve a table-relative path against the explicit asset root (None: the repo)."""
    p = Path(path)
    return p if p.is_absolute() else (ASSET_ROOT if asset_root is None else Path(asset_root)) / p


# --------------------------------------------------------------------------- S1 render
def render_nam(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
               work: Path, nam_core: Path | None = None) -> dict:
    """Adapter — the render stage lives in `nam2krig.measurements.render_work`."""
    return measurements.render_work(nam, di, probe, nam_rate, rate, work,
                                    nam_core=nam_core)


# --------------------------------------------------------------------------- S2/S3
def measure_nam(nam_out: Path, di: Path) -> list[float | None]:
    """Adapter — `nam2krig.measurements.h1_transfer`."""
    return measurements.h1_transfer(nam_out, di)


def measure_nam_power(nam_out: Path) -> list[float]:
    """Adapter — `nam2krig.measurements.band_power`."""
    return measurements.band_power(nam_out)


def measure_nam_fine_power(nam_out: Path, fine: dict) -> list[float] | None:
    """Adapter — `nam2krig.measurements.fine_band_power` (optional refinement stage)."""
    return measurements.fine_band_power(nam_out, fine)


# --------------------------------------------------------------------------- class check
def nam_metrics(nam_out: Path, probe_out: Path, nam_rate: int, row: dict) -> dict:
    """Adapter — `nam2krig.measurements.dynamics`; the table's flat-probe reference is
    calibration data supplied by the caller."""
    return measurements.dynamics(nam_out, probe_out, nam_rate,
                                 row.get("flat_probe_rms_dbfs")).as_dict()


# The guard/class-envelope policy lives in `nam2krig.validation` (task 07);
# re-exported here so every caller and test keeps its symbol.
BAND = validation.BAND               # 86 Hz .. 15.5 kHz, the record's measured band
guard_values = validation.guard_values
check_class = validation.check_class





# --------------------------------------------------------------------------- S4/S5



def choose_gain_play(cc: dict, p_nam: list[float], h3_play: float, rate: int,
                     cab_add: list[float] | None = None) -> dict:
    """Adapter — the clean-cell solver lives in `nam2krig.decisions` (task 06)."""
    try:
        return decisions.choose_gain_play(cc, p_nam, h3_play, rate, cab_add=cab_add)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc

def choose_gain(law: dict, gain_flat: dict, h3_target: float, p_nam: list[float],
                table: dict, rate: int, cab_add: list[float] | None = None,
                clamp_out_of_range: bool = False) -> dict:
    """Adapter — the high-cell solver lives in `nam2krig.decisions` (task 06)."""
    try:
        return decisions.choose_gain(law, gain_flat, h3_target, p_nam, table, rate,
                                     cab_add=cab_add, clamp_out_of_range=clamp_out_of_range)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc

def build_rig(record: list[float], row: dict, container: Path, out: Path,
              cab_row: dict | None = None, drive: dict | None = None,
              gain_override: int | None = None, gate: int | None = None) -> dict:
    """Assemble the rig. `cab_row` selects the cab-enabled path (asset banks, cabinet on).

    Banks: `0x21` is always the computed record; `0x11` is the computed **flat** drive bank
    unless a `drive` row is given (`{"bins_db": [...256]}`), in which case its curve is written
    there. With `cab_row` the two cabinet banks are the **asset**'s own records (verbatim,
    provenance `asset`) and `0x41` is the cabinet's companion, *not* `0x11`; without it they are
    computed (the v2 cab-off build, with `0x41 := 0x11`, which is inert but kept by convention).
    """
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
        # `--gain h3`: the law's Gain replaces the table's fixed 12000 in both amp Gain fields
        # (`1280:4` and its `*Original` twin `1280:13`). Nothing else in the cell moves.
        explicit[(1280, 4)] = int(gain_override)
        explicit[(1280, 13)] = int(gain_override)
    if gate is not None:
        # the input noise gate (`input/NoiseGate`, 1152:3); the neutral cell ships 0
        explicit[(1152, 3)] = int(gate)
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
    # bins: re-read every bank; the requested curve must be within 0.05 dB rms
    worst = 0.0
    for bank in ("0x11", "0x21", "0x31", "0x41"):
        info = report["banks"][bank]
        if info["bins"] is None:          # an asset bank carries no requested curve
            continue
        worst = max(worst, info["bins"]["rms_db_vs_request"], info["bins"]["max_db_vs_request"])
    if report["banks"]["0x21"]["bins"]["rms_db_vs_request"] > 0.05:
        # A **known** refusal: the composed curve needs more range than the 7-bit bank carries. It
        # is arithmetic, not an envelope guess.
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


RAIL_REFUSAL = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot represent it, and this will not translate")
RAIL_WARNING = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot be its transfer function, so expect a poor transfer")





def cab_class_of(nam_out: Path, rate: int, meta: dict) -> dict:
    """The corpus' measured cabinet class from the model's own render.

    Acquisition (the 5-10 k / 1-3 k ratio) lives in `nam2krig.measurements.hf_ratio`;
    the fitted rule and its thresholds are policy and stay here. `residual =
    (5-10 k)/(1-3 k) - (intercept + slope * metadata.gain)`; `cab_in` when the
    residual is more than 6 dB below the gain trend. The rule was fitted on 272
    labelled models (93.4 % agreement); `gear_type` is *not* used.
    """
    try:
        gain = float(meta.get("gain"))
    except (TypeError, ValueError):
        return {"class": None, "reason": "metadata.gain is absent; --cab auto cannot classify"}
    ratio, reason = measurements.hf_ratio(nam_out, rate)
    if ratio is None:
        return {"class": None, "reason": reason}
    return cab_class_from(ratio, gain)


def cab_class_from(hf_ratio_db: float, gain: float) -> dict:
    """Adapter — the corpus rule lives in `nam2krig.decisions.cabinet_class_from` (task 06)."""
    return decisions.cabinet_class_from(hf_ratio_db, gain)

def _same_file(a, b) -> bool:
    """True when two paths resolve to the same file (a missing target still resolves)."""
    try:
        return Path(a).resolve() == Path(b).resolve() or Path(a).samefile(b)
    except OSError:
        return False


def suppress_far_advice(far: dict) -> dict:
    """No advice from a cab-on build: the far score was fitted on cab-off conversions.

    The output gate reads `far_advised` (`if far.get("far_advised")`), so that is the flag that
    has to go quiet; `refine_advised` is kept in the report for anyone reading the JSON.
    """
    return dict(far, far_advised=False, refine_advised=False, cab_on_uncalibrated=True)


def default_cab_preset(table_path: Path, ds: int,
                       asset_root: Path | None = None) -> Path | None:
    """Adapter — `nam2krig.calibration.default_cab_preset` (standalone; `_run` uses the
    shared parse via `Calibration.default_cab_preset`)."""
    return calibration.default_cab_preset(table_path, ds, asset_root)


def nam_strings(meta: dict, nam: Path, table: dict, rate: int,
                cab_asset: str | None = None) -> dict[int, str]:
    """The container's string slots, filled from the NAM's metadata (slot addresses follow the container format).

    The date is the **model's own** (`metadata.date`), not "now": a build must stay byte-deterministic, and two
    runs of the same NAM are the same rig. Missing dates are left blank.
    """
    name = str(meta.get("name") or nam.stem)[:40]
    author = str(meta.get("modeled_by") or "")[:40]
    amp = str(meta.get("gear_model") or meta.get("gear_make") or name)[:40]
    gear = str(meta.get("gear_type") or "")
    if cab_asset:
        short = str(cab_asset).split(" - ")[0][:34]
        cab = f"cab on: {short} (chosen; swap it)"
    else:
        cab = ("cab baked, cab module off" if gear == "amp_cab" else "DI, no cab")
    comment = f"NAM {nam.stem} / {author or 'unknown'} / {amp} / {cab} / {rate // 1000} k"
    return {
        0x000001: name,                       # Rig Name
        0x000002: author,                     # Rig Author
        0x000003: _nam_date(meta),              # Rig Date (the model's own, for determinism)
        0x000004: comment[:120],              # Rig Comment
        # No source for the template's extra attribution and cabinet timestamps.
        0x000006: "", 0x000021: "", 0x000022: "", 0x000023: "",
        0x000010: amp,                        # Amp Name
        0x000011: author,                     # Amp Author
        0x000020: ((str(cab_asset).split(" - ")[0][:40] if cab_asset else "")
                   or ("NAM cabinet (baked)" if gear == "amp_cab" else "")),  # Cabinet Name
    }


def _nam_date(meta: dict) -> str:
    d = meta.get("date") or {}
    try:
        return (f"{int(d['year']):04d}-{int(d['month']):02d}-{int(d['day']):02d} "
                f"{int(d.get('hour', 0)):02d}:{int(d.get('minute', 0)):02d}:{int(d.get('second', 0)):02d}")
    except (KeyError, TypeError, ValueError):
        return ""


def hot_row_drive_error(table: dict, h3_play: float | None) -> float | None:
    """The hot row's fixed operating point minus the source's playing-level H3 (positive = too dirty)."""
    hr = table.get("hot_row") or {}
    rows = hr.get("rows") or []
    if not rows or h3_play is None:
        return None
    g = int(hr.get("fixed_gain", 12000))
    row = min(rows, key=lambda r: abs(int(r["gain"]) - g))
    return round(float(row["A_30_dbc"]) - float(h3_play), 2)


def hot_clean_applies(args, gain_prov: dict | None, table: dict, far: dict) -> bool:
    """`--hot-clean` (default on): a clean-cell source the far score puts above the cut goes to the hot knee row.

    Measured: on 366 clean-cell sources the gated hot row lifts the
    <=6 dB rate from 30 % to 52 % (89 far repaired, 7 near broken) — but the **ungated** hot row breaks 171 of
    172 near sources, so it must be gated, and the gate is the far score (not the cell's own H3). The ear test
    was unanimous on the gated population: **10/10 pairs preferred the hot row**
    (clean rated 4 "severely lacking gain", hot 8-9; usable 0/10 -> 10/10), so the switch is the default.

    The gate is the **far score**, which was fitted on **cab-off** conversions (2026-12-10, 758 of
    them). In the cab-on path its record features shift by the asset's contribution and the score
    **saturates** — measured 2026-12-13, **158 of 220** applications were cab-on at 0.70-1.00 — so it
    is reported but not advised on there (`far_score.cab_on_uncalibrated`). It is deliberately **not**
    gated off: over those 158, removing the switch made **126 worse** (median +6.3 dB) and 22 better,
    so the hot row is the right default in cab-on too and the 22 are the exceptions.

    **The gate also requires a hot enough source** (`HOT_CLEAN_MIN_H3_DBC`): the hot row is a fixed
    ~-10 dBc operating point, so a source cleaner than that can never need it. Measured 2026-12-13:
    excluding sources below **-27 dBc** keeps the clean build on **8 of the 22** damaged cab-on ones
    and loses **0 of 114** hot-labelled wins there; on the cab-off side the same rule repaired the one
    the ear rated **1** ("way off"). So it applies to both paths.
    """
    h3 = (gain_prov or {}).get("h3_playing_level")
    decision = decisions.hot_clean_eligible(
        mode=(gain_prov or {}).get("mode"), cell=(gain_prov or {}).get("cell"),
        requested_cell=getattr(args, "cell", "auto"), h3_play_dbc=h3,
        ds=int(table.get("ds", DEFAULT_DS)), score=(far or {}).get("score"),
        cut=float(getattr(args, "hot_clean_cut", 0.7)),
        enabled=bool(getattr(args, "hot_clean", False))
        and not os.environ.get("NAM_HOT_CLEAN_OFF"))
    return bool(decision.applies)


# ---------------------------------------------------------------------------
# The request: what the CLI asked for, typed and frozen.
#
# `Request` holds *requested* values only -- omitted options stay None (for
# example `instrument`, which a custom container may later supply). Effective
# settings (the cabinet `auto` resolves to, the cell a cascade picks, retry
# chains) are derived locals or `dataclasses.replace` results; the original
# request is never mutated. Field defaults would duplicate the parser's, so
# every field is keyword-required and `parse_request` fills it from the
# namespace in one place.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Request:
    """One conversion as requested on the command line."""

    # inputs and assets
    nam: Path
    di: Path
    probe: Path
    table: Path
    container: Path | None
    cab_preset: Path | None
    record_json: Path | None
    record_eq_json: Path | None
    # outputs
    out: Path
    report_json: Path | None
    work: Path | None
    # runtime paths (None = the repository default, resolved once per run)
    nam_core: Path | None
    asset_root: Path | None
    # signal chain and cell/gain policy
    rate: int
    ds: int
    cab: str
    drive: str
    cell: str
    gain: str
    fixed_gain: int | None
    h3_offset_db: float
    volume_db: float
    gate: int | None
    clean_ds: int | None
    hot_clean: bool
    hot_clean_cut: float
    record_fit: bool
    fit_record: bool
    # policy switches and report knobs
    force: bool
    strict_record: bool
    strict_envelope: bool
    strict_rail: bool
    verbose: bool
    instrument: str | None
    no_metadata: bool


@dataclass(frozen=True, kw_only=True)
class ResolvedPaths:
    """Every path the run touches, derived once from the request."""

    out: Path
    report_json: Path
    provenance: Path
    work: Path
    build: Path  # sibling temp file; renamed over `out` only after verification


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


def _check_input_collision(paths: ResolvedPaths, label: str, value) -> None:
    """Refuse when an output aliases an input. Symlink/hard-link aliases included."""
    for side_label, side in (("--out", paths.out), ("--json", paths.report_json),
                             ("the provenance path", paths.provenance)):
        if _same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; the "
                          f"converter would overwrite an input. Choose another path.")


def resolve_paths(req: Request, nam_core: Path | None = None) -> ResolvedPaths:
    """Derive out/report/provenance/work/build once and check every collision.

    Refusals can also write reports, so the collision checks must run before
    any write. Symlink and hard-link aliases are detected (`_same_file`), and
    an output may never alias an input — including the **effective renderer**
    when given (cabinet assets are checked where they become effective, in
    `_run`, because only the loaded table can select them).
    """
    out = req.out
    paths = ResolvedPaths(
        out=out,
        report_json=req.report_json if req.report_json is not None
        else out.with_suffix(out.suffix + ".json"),
        provenance=out.with_suffix(out.suffix + ".provenance.txt"),
        work=req.work if req.work is not None else out.parent / (out.stem + "_work"),
        build=out.with_name(f".{out.name}.{os.getpid()}.partial"),
    )
    outputs = (("--out", paths.out), ("--json", paths.report_json),
               ("the provenance path", paths.provenance))
    for i, (label, path) in enumerate(outputs):
        for other_label, other in outputs[:i]:
            if _same_file(path, other):
                raise Refusal(f"{label} {path} is the same file as {other_label} {other}. "
                              "Choose separate output paths.")

    for label, value in (("--nam", req.nam), ("--di", req.di), ("--probe", req.probe),
                         ("--table", req.table), ("--container", req.container),
                         ("--cab-preset", req.cab_preset), ("--record-json", req.record_json),
                         ("--record-eq-json", req.record_eq_json),
                         ("--nam-core", nam_core)):
        if value is None:
            continue
        _check_input_collision(paths, label, value)
    return paths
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


def _run(argv=None) -> int:
    req = parse_request(argv)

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
    record_eq = None          # set by `--record-eq-json`; None on every other path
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
    # The decision lives in `nam2krig.decisions.decide_cabinet` (task 06); this block keeps the
    # acquisition (the shared render, the model metadata) and applies the effective settings.
    # `amp_cab` NAMs become cab-on rigs (the legacy krig shape: a real, swappable cabinet in
    # 0x31/0x41 and the amp record derived subtractively). The class comes from the model's own
    # render (5-10 k / 1-3 k against the gain trend), which is the corpus rule — `gear_type` is
    # only 93 % right. An explicit --cab-preset with auto forces cab-on with that asset.
    cab_decision = None   # task 06/07: the cabinet decision bundle (auto path only)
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
        print(f"   cab     auto -> {req.cab}  (class {cab_decision.legacy_class}"
              + (f", residual {cab_decision.residual_db:+.2f} dB" if cab_decision.residual_db is not None else "")
              + (f"; asset {cab_decision.asset.name}" if cab_decision.asset else "") + ")")
        if cab_decision.why:
            print(f"note: {cab_decision.why}")
    else:
        # Explicit --cab on/off/flat: capture the decision as well (task 07
        # review) so every build shows a cabinet path in the trace, not only
        # automatic ones.
        cab_decision = decisions.decide_cabinet(req.cab)

    # ---- resolve the two defaults: --cell auto / --gain auto -----------------------
    # A good result must not need a manual choice. The clean cell has no calibrated fixed Gain, so
    # it exists only together with the law; the law is compiled on the cab-off / flat-drive /
    # base-`--ds` path only. So `auto` resolves to the law where it applies and to the fixed base
    # Gain where it does not, and the cell follows (clean only under the law).
    # The mode resolution and its applicability blockers live in
    # `nam2krig.decisions.decide_gain_mode` (task 06); the notes render at the same points.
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
        print(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
              f"source's Gain map (H3 growth slope -> Gain)")
    elif gain_decision.note == "use-flat":
        print(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
              f"fixed base Gain")

    cell_mode, cell_note = _decide(decisions.resolve_cell_mode, req.cell, gain_mode, req.gain)
    if cell_note == "clean-needs-law":
        print("note: the clean cell needs the per-NAM Gain law; auto resolves to the high cell")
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
    # Task 07: the decision bundle the trace/report renders. Filled by the S3
    # branches below; a skipped path keeps None -- never a fabricated observation.
    op_cab = cab_decision
    op_cell = op_switch = op_knee = None
    op_raw = op_applied = op_clamped = None
    op_cell_requested = req.cell
    # Why the cell selection is what it is, captured at the point of selection:
    # the report layer must never infer it from the absence of a cascade object.
    # A supplied record selects no cell at all; otherwise the resolution note says
    # why (or "explicit" when --cell named one).
    cell_reason_initial = ("none" if req.record_json is not None
                           else cell_note or ("explicit" if req.cell != "auto" else None))
    op_cell_reason = cell_reason_initial
    # Aliases the per-attempt selection sequence falls back to for the initial spec.
    prelude_gain_mode, prelude_cell_mode = gain_mode, cell_mode

    off_p_flat = list(table["p_flat_db"])
    try:
        cab_row = cal.cab_row(req.cab, req.cab_preset, asset_root=asset_root)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))
    if cab_row is not None and cab_row.get("preset_path"):
        # the automatically selected or flat cabinet asset is an input like any other
        _check_input_collision(resolved, "the cabinet asset", Path(cab_row["preset_path"]))
    # `C = p_flat(cab) - p_flat(cab off)`: the asset's contribution, which composes onto the
    # per-Gain curve (`p_flat(cab, G) = p_flat(G) + C`). Measured to be Gain-independent to
    # 0.5 dB over 0.34-8.6 kHz (four Gains) and `--ds`-independent to
    # 0.009 dB rms (the table's own cab_path offset). None for the Direct-Amp path.
    cab_add = None
    if cab_row is not None:
        cab_add = [round(cab_row["p_flat_db"][k] - off_p_flat[k], 6) for k in range(256)]
    cab_add_fine = None
    if cab_row is not None and isinstance(table.get("cab_response_fine_db"), dict):
        by_asset = table["cab_response_fine_db"].get(
            (cab_row.get("asset") or {}).get("sha256"))
        if isinstance(by_asset, dict):
            resp = by_asset.get(str(req.ds))
            if isinstance(resp, list) and resp:
                cab_add_fine = resp
    if cab_row is not None:
        # The cab-on path is a different realisation with its own flat measurement: the record
        # target, the level rule (fixed 0 dB) and the cabinet switches come from the cab row,
        # while the characteristic/class envelope stays the table's.
        table = dict(table)
        table.update({"p_flat_db": cab_row["p_flat_db"],
                      "reference_record_db": cab_row["reference_record_db"],
                      "level_offset_db": cab_row["level_offset_db"],
                      "shelf_db": cab_row["shelf_db"],
                      "hf_excess_db": cab_row.get("hf_excess_db", table.get("hf_excess_db")),
                      "cabinet": cab_row["cabinet"],
                      "param_units": cab_row.get("param_units") or table["param_units"]})
    try:
        drive_entry, drive_row = cal.drive_row(req.drive, cab_row)
    except calibration.CalibrationError as exc:
        raise Refusal(str(exc))
    if drive_row is not None:
        # `0x11` is a **pre-shaper** stage: its flat measurement has its own record target and
        # its own reference record, taken in the path it will be played in. The class envelope
        # and the cabinet policy stay exactly as they were.
        table = dict(table)
        table.update({"p_flat_db": drive_row["p_flat_db"],
                      "reference_record_db": drive_row["reference_record_db"],
                      "level_offset_db": drive_row["level_offset_db"],
                      "shelf_db": drive_row["shelf_db"],
                      "hf_excess_db": drive_row.get("hf_excess_db", table.get("hf_excess_db"))})
    drive_prov = None
    def drive_provision(entry, row):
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

    def cab_provision(cab):
        return {
            "mode": req.cab,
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

    drive_prov = drive_provision(drive_entry, drive_row) if drive_entry is not None else None
    cab_prov = cab_provision(cab_row) if cab_row is not None else None
    # (existence was checked in the S0 preflight, before anything rendered)
    di_x = m.rd(req.di)
    if len(di_x) < 10 * req.rate:
        raise Refusal(f"DI is {len(di_x) / req.rate:.1f} s; need at least 10 s")
    cinfo = inspect_file(container_path)
    if not cinfo.get("valid"):
        raise Refusal(f"container is not a valid rig: {cinfo.get('errors')}")

    forced = False
    measured: dict = {}
    fixed_sweep: dict | None = None
    guard_reasons: list[str] = []
    guards: dict = {}
    guards_enforced = False          # the record-json path never runs the class envelope
    rail = None
    rail_status = "skipped"
    rail_warning = None
    rail_reasons: list[str] = []
    if req.record_json is not None:
        record = list(json.loads(req.record_json.read_text())["record_db"])
        if len(record) != 256:
            raise Refusal("record-json needs 256 entries")
        s0_guards = guard_values(None, record, table)
        s0_guard_reasons = check_class(None, table, s0_guards)
        print(f"S0 ok  (record from {req.record_json}; S1-S3 skipped)")
        # Captured at the point of selection (task 07 review): this path composes
        # nothing -- the rig ships the table's fixed Gain and no cell was selected.
        op_applied = int(table["params"]["1280:4"])
        op_cell_reason = "none"
        print(f"   record mean shift {s0_guards['record_mean_shift_db']:+.2f} dB  rms distance "
              f"{s0_guards['record_rms_dist_db']:.2f} dB")
        if s0_guard_reasons:
            if not req.force:
                for reason in s0_guard_reasons:
                    print(f"REFUSED: {reason}")
                print("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, s0_guard_reasons, s0_guards,
                              reason="guards", cab=cab_prov, drive=drive_prov)
                return 2
            forced = True
            for reason in s0_guard_reasons:
                print(f"forced past: {reason}")
    else:
        print(f"S0 ok  nam={req.nam.name} rate={req.rate} table={table['cell']} "
              f"ds={table['ds']}"
              + (f" cab={req.cab} asset={cab_row['asset']['name']}" if cab_row else ""))
        # ---- S1: render (reused from the cabinet-classification stage when there) --
        paths = cab_class_render if cab_class_render is not None else render_nam(
            req.nam, req.di, req.probe, nam_rate, req.rate, work, nam_core=nam_core)
        print(f"S1 rendered  NAM {nam_rate}->{req.rate} Hz (soxr 28) -> {paths['nam_out'].name}")
        # ---- rail: does the model's output still respond to its input? -------------
        rail = nsc.check(req.nam, req.di, nam_core=nam_core)
        rail_status = "warning" if rail["railed"] else "ok"
        print(f"   rail    {'RAILED' if rail['railed'] else 'ok'}  delta "
              f"{rail['delta_db']:+.2f} dB  slope {rail['slope_db_per_db']:+.4f} "
              f"(drop {rail['drop_db']:.0f} dB at {rail['level_db']:+.0f} dB reference)")
        if rail["railed"]:
            rail_warning = RAIL_WARNING
            print(f"WARNING: {RAIL_WARNING}")
            print(f"measured: output fell {abs(rail['delta_db']):.2f} dB for a "
                  f"{rail['drop_db']:.0f} dB input cut (slope "
                  f"{rail['slope_db_per_db']:+.3f}); a linear record is not a transfer "
                  f"function of this source.")
            _lo, _hi = int(2 * m.RATE), int(15 * m.RATE)
            _seg = di_x[_lo:_hi] if len(di_x) >= _hi else di_x
            _seg = _seg - _seg.mean()
            _rms = float(np.sqrt(float(np.mean(_seg ** 2)))) or 1e-12
            print(f"          the flag is a threshold on a **drive** axis, not a property of the "
                  f"model: your DI is {20 * math.log10(_rms):+.1f} dBFS rms (2-15 s) with crest "
                  f"{float(np.percentile(np.abs(_seg), 99.9)) / _rms:.2f}, tested at the "
                  f"{rail['level_db']:+.0f} dB reference (the model's output there: rms "
                  f"{rail.get('rms_0_db', float('nan')):+.1f} dBFS, crest "
                  f"{rail.get('crest_0', float('nan')):.2f}). A denser or hotter DI reports "
                  f"railed where a quieter one does not, on the same model (measured: the slope "
                  f"is monotone in the stimulus crest at fixed level, 0.155 -> 0.275 over crest "
                  f"5.82 -> 7.22). Quote the DI with this flag.")
            if req.strict_rail and not req.force:
                print(f"REFUSED (--strict-rail): {RAIL_REFUSAL}")
                print("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, [RAIL_REFUSAL],
                              reason="railed source", cab=cab_prov, drive=drive_prov)
                return 2
            if req.strict_rail:
                rail_reasons.append(RAIL_REFUSAL)
                forced = True
                print(f"forced past: {RAIL_REFUSAL}")
            else:
                print("continuing: railing is a warning (pass --strict-rail to refuse)")
        # ---- S2: measure ---------------------------------------------------------
        h_nam = measure_nam(paths["nam_out"], req.di)
        p_nam = measure_nam_power(paths["nam_out"])
        fine_spec = table.get("fine")
        # The fine grid is an optional stage: acquire it only when the fine fit could
        # actually consume it (task 04 — never measure what policy will not read).
        p_nam_fine = None
        if (req.record_fit and isinstance(fine_spec, dict)
                and req.record_eq_json is None and req.record_json is None):
            p_nam_fine = measure_nam_fine_power(paths["nam_out"], fine_spec)
        print(f"S2 measured  {sum(1 for v in h_nam if v is not None)} H1 bins; band power "
              f"(record target) {min(p_nam[1:]):+.1f}..{max(p_nam[1:]):+.1f} dB")
    # ---- S3: the selection sequence (task 08) ------------------------------------
    # Bounded and per-conversion: every attempt is a local SelectionSpec applied to
    # copies of the request and the table; recoverable failures append the next
    # finite transition from the policy table in `_next_transition`; input, guard,
    # strict-record and verification refusals propagate untouched. No argv rewriting,
    # no recursion into main/_run, no process environment, no mutable global: the
    # `history` list below is the only retry state, and it logs every attempt and its
    # outcome exactly once. Identical settings are never attempted twice.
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

    def select_and_compose(spec):
        """One attempt: resolve the selection for `spec`, compose it, fit it.

        Raises GainUnavailable for the failures the sequence may recover from
        (classified here, at the seam that knows the context), and Refusal /
        _RefusedSilently for the terminal ones. Returns an AttemptResult; the
        outer loop owns the transition policy, so this function never appends.
        """
        a_req = replace(req, gain=spec.gain or req.gain, cell=spec.cell or req.cell)
        if spec.clean_ds is not None:
            a_req = replace(a_req, clean_ds=spec.clean_ds)
        a_cal = cal if spec.ds is None else cal.at_ds(spec.ds)
        # Cab and drive calibration resolve **for the rung being attempted** (task 08
        # review): another --ds is another realisation with its own cab row, its own
        # fine-response key and its own pre-shaper drive row. The initial rung is the
        # one the prelude already resolved, so its calibration is reused verbatim.
        if spec.ds is None:
            a_cab_row, a_cab_add, a_cab_add_fine = cab_row, cab_add, cab_add_fine
            a_drive_entry, a_drive_row = drive_entry, drive_row
        else:
            try:
                a_cab_row = a_cal.cab_row(req.cab, req.cab_preset, asset_root=asset_root)
            except calibration.CalibrationError as exc:
                raise Refusal(str(exc)) from exc
            off_flat = list(a_cal.row["p_flat_db"])
            a_cab_add = None
            if a_cab_row is not None:
                a_cab_add = [round(a_cab_row["p_flat_db"][k] - off_flat[k], 6)
                             for k in range(256)]
            a_cab_add_fine = None
            if a_cab_row is not None and isinstance(a_cal.row.get("cab_response_fine_db"), dict):
                by_asset = a_cal.row["cab_response_fine_db"].get(
                    (a_cab_row.get("asset") or {}).get("sha256"))
                if isinstance(by_asset, dict):
                    resp = by_asset.get(str(spec.ds))
                    if isinstance(resp, list) and resp:
                        a_cab_add_fine = resp
            try:
                a_drive_entry, a_drive_row = a_cal.drive_row(req.drive, a_cab_row)
            except calibration.CalibrationError as exc:
                raise Refusal(str(exc)) from exc
        table = apply_cab(a_cal.row, a_cab_row)
        if a_drive_row is not None:
            table = dict(table)
            table.update({"p_flat_db": a_drive_row["p_flat_db"],
                          "reference_record_db": a_drive_row["reference_record_db"],
                          "level_offset_db": a_drive_row["level_offset_db"],
                          "shelf_db": a_drive_row["shelf_db"],
                          "hf_excess_db": a_drive_row.get("hf_excess_db",
                                                          table.get("hf_excess_db"))})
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

        op_cell = op_switch = op_knee = None
        op_raw = op_applied = op_clamped = None
        op_cell_requested = req.cell
        op_cell_reason = cell_reason_initial
        p_flat_fine_target = fixed_sweep = record_eq = None
        record_fine = {"applied": False}
        guards_enforced = True
        forced_local = False

        if a_req.record_json is not None:
            # A supplied record is composed by nobody: the rig ships it at the
            # table's fixed Gain and no cell is selected (captured here, at the
            # point of selection -- the report renders these facts, never guesses).
            record = list(json.loads(a_req.record_json.read_text())["record_db"])
            if len(record) != 256:
                raise Refusal("record-json needs 256 entries")
            op_applied = int(table["params"]["1280:4"])
            gain_override = None
            gain_prov = {"mode": "fixed", "value": op_applied, "cell": "high",
                         "record_policy": "base_cell", "requested": a_req.gain,
                         "fallback_reason": ("; ".join(law_block_local)
                                             if law_block_local else None),
                         "why": ("the compiled base cell's Gain; `--gain h3` forces the per-NAM law, "
                                 "`--gain auto` (default) uses it where it applies")}
        elif gain_mode == "compression":
            # One source-only Gain curve: Gain = f(220 Hz stepped-swell compression knee).
            # The cell is still chosen by the physical cell rule (existing H3 gate/cascade), then
            # the record is composed at the compression Gain in that cell.
            cg_gate = (gain_law or {}).get("class_gate") or {}
            # the clean-cell rung is a distinct capability of the loaded table (task 05)
            cc = a_cal.capabilities.clean_block(table, a_req.clean_ds)
            if cc is None and a_req.clean_ds is not None:
                raise Refusal(f"no clean cell compiled at --clean-ds {a_req.clean_ds}")
            cell = cell_mode
            h3_play = h3_target = None
            if cell == "auto":
                try:
                    h3_target = measure_h3_target(a_req.nam, nam_rate, work, nam_core=nam_core)
                    play = (measure_h3_target(a_req.nam, nam_rate, work, float(cg_gate["level_dbfs"]),
                          nam_core=nam_core)
                            if cg_gate else {"h3_dbc": None})
                    h3_play = play["h3_dbc"]
                except Refusal:
                    pass
                # The cascade decision lives in `nam2krig.decisions.decide_cell_compression_auto`
                # (task 06): candidate order from the playing-level H3 gate, feasibility through
                # the original solvers, every attempt recorded with a reason code; if neither
                # candidate is viable the default high cell takes over.
                try:
                    cell_decision = decisions.decide_cell_compression_auto(
                        class_gate=cg_gate, clean_block=cc, law=gain_law,
                        flat_rows=table.get("gain_flat"),
                        h3_target_dbc=(h3_target.get("h3_dbc") if h3_target else None),
                        h3_play_dbc=h3_play, p_nam=p_nam, table=table,
                        rate=a_req.rate, cab_add=a_cab_add)
                except decisions.DecisionsError as exc:
                    raise GainUnavailable("cascade-unresolved", str(exc)) from exc
                cell = cell_decision.chosen
                print(f"   cell    auto -> {cell}  (compression Gain; H3"
                      + (f"@{float(cg_gate['level_dbfs']):+.0f} {h3_play:+.2f} dBc)" if cg_gate and h3_play is not None else " unavailable)"))
            try:
                swell = measure_swell_knee(a_req.nam, nam_rate, work, nam_core=nam_core)
            except Refusal as exc:
                raise GainUnavailable("swell-unavailable", str(exc)) from exc
            knee_decision = decisions.compression_knee_gain(swell["knee_dbfs"])
            raw_gain = knee_decision.raw_gain
            switch = decisions.compression_cell_switch(
                cell, cell_mode, raw_gain, cc, swell.get("knee_dbfs"),
                swell.get("compression_at_30_db"))
            if switch.new_cell != cell:
                print(f"   cell    clean Gain {raw_gain} clamps at {int(cc['gain_max'])} "
                      f"(H3@-30 {h3_play if h3_play is None else round(h3_play, 2)} dBc, "
                      f"comp@-30 {swell.get('compression_at_30_db')} dB; {switch.why}) "
                      f"-> switching to high cell")
                state["switched"] = True
                cell = switch.new_cell
            if cell == "clean":
                _decide(decisions.require_clean_block, cc, for_compression=True)
                try:
                    comp = compose_cell_gain(p_nam, table, "clean", cc, raw_gain,
                                             a_cab_add, want_fine=a_req.record_fit)
                except Refusal as exc:
                    raise GainUnavailable("compose-rejected", str(exc)) from exc
                record = comp["record"]
                p_flat_fine_target = comp.get("p_flat_fine_db")
                table = dict(table)
                table["param_units"] = cc["param_units"]
                table["cabinet"] = cc["cabinet"]
                table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
                table["shelf_db"] = float(cc.get("shelf_db", 0.0))
                table["p_flat_db"] = comp["p_flat_db"]
                guards_enforced = False
            else:
                try:
                    comp = compose_cell_gain(p_nam, table, "high", None, raw_gain,
                                             a_cab_add, want_fine=a_req.record_fit)
                except Refusal as exc:
                    raise GainUnavailable("compose-rejected", str(exc)) from exc
                record = comp["record"]
                p_flat_fine_target = comp.get("p_flat_fine_db")
                table = dict(table)
                table["p_flat_db"] = comp["p_flat_db"]
                table["reference_record_db"] = comp["reference_record_db"]
            op_cell = cell_decision if cell_mode == "auto" else None
            if cell_mode == "auto":
                op_cell_reason = "cascade"
            elif spec.cell is not None and req.cell == "auto":
                op_cell_reason = "retry"
            op_switch = switch
            op_knee = knee_decision
            op_raw, op_applied, op_clamped = raw_gain, comp["gain"], comp.get("clamped_at")
            gain_override = comp["gain"]
            gain_prov = {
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
            print(f"S3 compression gain  knee {swell['knee_dbfs']} dBFS  ->  Gain {raw_gain}"
                  + ("  (clamped to %d)" % comp["gain"] if comp.get("clamped_at") else "")
                  + f"  cell {comp['cell']}  (small-signal gain {swell['small_signal_gain_db']} dB)")
        elif gain_mode == "h3":
            # The record is per-Gain: it is derived **at the Gain the law picks**
            # (`R(G) = p_nam - p_flat(G)`), which is what removes the fixed record's FR cost.
            cg = gain_law.get("class_gate") or {}
            # the clean-cell rung is a distinct capability of the loaded table (task 05)
            cc = a_cal.capabilities.clean_block(table, a_req.clean_ds)
            if cc is None and a_req.clean_ds is not None:
                raise Refusal(f"no clean cell compiled at --clean-ds {a_req.clean_ds}; the table has "
                              f"{sorted((table.get('clean_ds') or {}), reverse=True)}")
            try:
                h3_target = measure_h3_target(a_req.nam, nam_rate, work, nam_core=nam_core)
            except Refusal as exc:
                raise GainUnavailable("h3-target-unavailable", str(exc)) from exc
                # recoverable where the sequence may fall through (the policy decides);
                # an explicit --gain h3 still ends here as a refusal
                raise GainUnavailable("h3-target-unavailable",
                                      "the H3 target is unmeasurable (no fundamental in the tone render)")
            play = (measure_h3_target(a_req.nam, nam_rate, work, float(cg["level_dbfs"]),
                      nam_core=nam_core)
                    if cg else {"h3_dbc": None})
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
                # (task 06): try the natural cell for the source's playing-level H3 first and
                # fall through only when that cell's law **cannot resolve** the source. A clean
                # clamp at max disqualifies; a clamping min floor is an allowed solution; a
                # high-cell clamp is unresolved; both-fail raises the combined legacy refusal.
                try:
                    cell_decision = decisions.decide_cell_h3_auto(
                        class_gate=cg, clean_block=cc, law=gain_law,
                        flat_rows=table["gain_flat"], h3_target_dbc=h3_target["h3_dbc"],
                        h3_play_dbc=h3_play, p_nam=p_nam, table=table, rate=a_req.rate,
                        cab_add=a_cab_add, clamp_out_of_range=(a_req.gain == "auto"))
                except decisions.DecisionsError as exc:
                    raise GainUnavailable("law-unresolved", str(exc)) from exc
                plan = cell_decision.plan
                cell = cell_decision.chosen
                op_cell_reason = "cascade"
                # the playing-level H3 and the class gate are both optional: a table without a
                # compiled gate, or a source whose fundamental is unmeasurable at that level,
                # still resolves a cell — say so instead of crashing on None.
                if cg and h3_play is not None:
                    print(f"   cell    auto -> {cell}  (H3@"
                          f"{float(cg['level_dbfs']):+.0f} {h3_play:+.2f} dBc"
                          + ("; the other cell's law refuses)" if cell != cell_decision.order[0] else ")"))
                else:
                    print(f"   cell    auto -> {cell}  (playing-level H3 unavailable"
                          + ("; the other cell's law refuses)" if cell != cell_decision.order[0] else ")"))
            elif spec.cell is not None and req.cell == "auto":
                op_cell_reason = "retry"
            if cell == "clean":
                _decide(decisions.require_clean_block, cc)
                if plan is None:
                    try:
                        plan = decisions.choose_gain_play(cc, p_nam, h3_play, a_req.rate,
                                                          cab_add=a_cab_add)
                    except decisions.DecisionsError as exc:
                        raise GainUnavailable("solver-refused", str(exc)) from exc
                op_cell = cell_decision if cell_mode == "auto" else None
                op_raw = op_applied = plan["gain"]
                op_clamped = plan.get("clamped_at")
                gain_override = plan["gain"]
                record = plan["record"]
                table = dict(table)
                table["param_units"] = cc["param_units"]
                table["cabinet"] = cc["cabinet"]
                table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
                table["shelf_db"] = float(cc.get("shelf_db", 0.0))
                table["p_flat_db"] = plan["p_flat_db"]
                guards_enforced = False          # the clean cell is uncalibrated for the envelope
                gain_prov = {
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
                    print(f"note: the clean cell clamps at its {plan['clamped_at']} Gain "
                          f"({plan['gain']}) — the source is {how}{extra}; the build is the "
                          f"closest this cell can do")
                print(f"S3b clean cell  Gain {plan['gain']}  (H3@"
                      f"{float(cc['level_dbfs']):+.0f} {h3_play:+.2f} dBc, A_30 "
                      f"{plan['A_30_db']:+.2f}, predicted {plan['predicted_delivered_dbc']:+.2f}, "
                      f"law residual {plan['residual_dbc']:+.2f} dB)")
            else:
                # ---- the high cell: the clean-source (class) gate on the playing level --------
                gate_decision = decisions.decide_class_gate(h3_play, cg)
                h3_play_gate, class_margin = h3_play, gate_decision.margin_dbc
                if plan is None:
                    try:
                        plan = decisions.choose_gain(gain_law, table["gain_flat"],
                                                     h3_target["h3_dbc"], p_nam, table,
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
                    print(f"REFUSED (--gain h3, class gate): {reason}")
                    write_refusal(out, json_path, prov_path, a_req, rail, [reason],
                                  measured=measured, reason="class gate (--gain h3)",
                                  cab=cab_prov, drive=drive_prov, extra={"gain": gp})
                    raise _RefusedSilently(reason)
                op_cell = cell_decision if cell_mode == "auto" else None
                op_raw = op_applied = plan["row"]["gain"]
                op_clamped = plan["row"].get("clamped_at")
                record = plan["record"]
                table = dict(table)
                table["p_flat_db"] = plan["p_flat_db"]
                table["reference_record_db"] = plan["reference_record_db"]
                gain_override = plan["row"]["gain"]
                gain_prov = {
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
                    "default_value": int(table["params"]["1280:4"]),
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
                    print(f"note: the high cell's law clamps at its {plan['row']['clamped_at']} "
                          f"Gain ({plan['row']['gain']}) — the source's H3 target is "
                          f"{abs(plan['row'].get('shortfall_dbc') or 0):.1f} dB outside the "
                          f"compiled A range; the build is the closest this cell can do")
                print(f"S3b gain law  H3 target {h3_target['h3_dbc']:+.2f} dBc "
                      f"({GAIN_REF_HZ:.1f} Hz @ {GAIN_REF_LEVEL_DBFS:+.0f} dBFS)  record at Gain "
                      f"{plan['record_gain']}  offset {plan['offset_db']:+.2f} dB  -> Gain "
                      f"{plan['row']['gain']} ({plan['steps']} fixed-point steps; A "
                      f"{plan['row']['A_db']:+.2f}, spread {plan['row']['spread_db']:.2f} dBc"
                      + gate_note + ")")
        else:
            if a_req.fixed_gain is not None:
                sweep = compose_fixed_gain(p_nam, table, int(a_req.fixed_gain), a_cab_add,
                                           want_fine=a_req.record_fit)
                table = dict(table)
                table["p_flat_db"] = sweep["p_flat_db"]
                table["reference_record_db"] = sweep["reference_record_db"]
                record = sweep["record"]
                fixed_sweep = {k: v for k, v in sweep.items()
                               if k not in ("record", "p_flat_db", "reference_record_db")}
                fixed_sweep["gain"] = int(a_req.fixed_gain)
                op_raw = op_applied = int(a_req.fixed_gain)
                op_clamped = fixed_sweep.get("clamped_at")
                gain_override = int(a_req.fixed_gain)
                print(f"S3 fixed Gain {sweep['base_gain']} -> {int(a_req.fixed_gain)}  (per-Gain "
                      f"record, p_flat row {sweep['p_flat_row']['between']}"
                      + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
            elif gain_mode == "map":
                # The single Gain rule: one continuous map from the source's own H3 growth slope.
                slope_measure = measure_h3_growth(a_req.nam, nam_rate, work, nam_core=nam_core)
                map_slope = slope_measure["slope_db_per_db"]
                if map_slope is None:
                    raise Refusal("the H3 growth slope is unmeasurable (no fundamental in the "
                                  "220 Hz tone render); --gain flat uses the fixed base Gain")
                map_gain = gain_from_slope(map_slope)
                sweep = compose_fixed_gain(p_nam, table, map_gain, a_cab_add,
                                           want_fine=a_req.record_fit)
                table = dict(table)
                table["p_flat_db"] = sweep["p_flat_db"]
                table["reference_record_db"] = sweep["reference_record_db"]
                record = sweep["record"]
                fixed_sweep = {k: v for k, v in sweep.items()
                               if k not in ("record", "p_flat_db", "reference_record_db")}
                fixed_sweep["gain"] = map_gain
                fixed_sweep["gain_map"] = {"slope_db_per_db": map_slope,
                                           "h3_dbc": slope_measure["h3_dbc"],
                                           "hz": slope_measure["hz"],
                                           "levels_dbfs": slope_measure["levels_dbfs"]}
                op_raw = op_applied = map_gain
                op_clamped = fixed_sweep.get("clamped_at")
                gain_override = map_gain
                print(f"S3 gain map  H3 slope {map_slope:+.3f} dB/dB (-40..-12 dBFS @ "
                      f"{GAIN_MAP_HZ:g} Hz)  ->  Gain {map_gain}  (per-Gain record, p_flat row "
                      f"{sweep['p_flat_row']['between']}"
                      + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
            else:
                record = compose_record(p_nam, table)
                gain_override = None          # the rig ships the table's fixed base Gain
                op_applied = int(table["params"]["1280:4"])
            def _fixed_prov(value, policy):
                return {"mode": "fixed", "value": value, "cell": "high",
                        "record_policy": policy, "requested": a_req.gain,
                        "fallback_reason": (state["law_detail"]
                                            or ("; ".join(law_block_local)
                                                if law_block_local else None)),
                        "why": ("the compiled base cell's Gain; `--gain h3` forces the per-NAM law, "
                                "`--gain auto` (default) uses it where it applies")}

            if a_req.fixed_gain is not None:
                gain_prov = _fixed_prov(int(a_req.fixed_gain), "per_gain_fixed")
            elif gain_mode == "map":
                gain_prov = {"mode": "map", "value": map_gain, "cell": "high",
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
                gain_prov = _fixed_prov(int(table["params"]["1280:4"]), "base_cell")
        if a_req.record_json is None:
            # ---- fine spectral refinement (optional stage; never measure what policy will not read)
            if (gain_mode == "compression" and a_req.record_fit
                    and isinstance(fine_spec, dict)
                    and p_nam_fine is not None and p_flat_fine_target is not None
                    and a_req.record_eq_json is None
                    and a_req.record_json is None):
                centres = fine_spec.get("centres_hz") or []
                pf = list(p_flat_fine_target)
                if a_cab_row is not None:
                    if (a_cab_add_fine is not None and len(a_cab_add_fine) == len(pf)):
                        pf = [x + y for x, y in zip(pf, a_cab_add_fine)]
                    else:
                        pf = None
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
                        print(f"   record fine  {info['n_bands']} bands 86-8000 Hz: predicted residual "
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
                print(f"note: --record-eq-json applied ({record_eq['points']} points, "
                      f"{record_eq['min_db']:+.2f} .. {record_eq['max_db']:+.2f} dB, mean removed "
                      f"{record_eq['mean_removed_db']:+.2f})")
            print(f"S3 composed  bin0=0  min {min(record[1:]):+.2f}  max {max(record[1:]):+.2f} dB "
                  f"(band power, offset {float(table['level_offset_db']):+.1f}, shelf "
                  f"{float(table.get('shelf_db', 0.0)):+.2f}, "
                  + (f"cabinet {a_req.cab}: {CAB_SPLIT}" if a_cab_row else "cabinet off") + ")")
            # ---- guards: characteristic coverage + composed record + class ------------
            a_measured = nam_metrics(paths["nam_out"], paths["probe_out"], nam_rate, table)
            a_guards = guard_values(h_nam, record, table)
            a_guard_reasons = check_class(a_measured, table, a_guards) if guards_enforced else []
            if not guards_enforced:
                a_guards["enforced"] = False
                a_guards["note"] = ("reported only: the clean cell is not calibrated for the high cell's "
                                    "characteristic/composed-record envelope")
            lim = table["guards"]
            print(f"   guards  d {a_guards['model_d_db']:+.2f} dB (limit "
                  f"{float(lim['model_transfer_d_max_db']):.1f})  mean "
                  f"{a_guards['record_mean_shift_db']:+.2f} dB (limit "
                  f"+-{float(lim['record_mean_shift_max_db']):.1f})  rms "
                  f"{a_guards['record_rms_dist_db']:.2f} dB (limit "
                  f"{float(lim['record_rms_dist_max_db']):.1f})")
            print(f"   class   ss_gain {a_measured['ss_gain_db']:+.2f} dB  crest {a_measured['crest']:.3f}  "
                  f"decay {a_measured['decay_2_8k_dbs']:.1f} dB/s (n={a_measured['decay_n']})")
            # The characteristic envelope is a **warning by default**: it measures the
            # distance from the Mesa-1 calibration, and the listening test found 7 of 10 refused sources
            # rated 7-9 with 0 false accepts. Refusal is opt-in.
            if a_guard_reasons:
                if a_req.strict_envelope and not a_req.force:
                    for reason in a_guard_reasons:
                        print(f"REFUSED: {reason}")
                    print("this source is outside the calibrated characteristic envelope/class; "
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
                        print(f"forced past: {reason}")
                else:
                    for reason in a_guard_reasons:
                        print(f"WARNING: {reason}")
                    print("continuing: this source is outside the calibrated characteristic envelope "
                          "(a warning, not a refusal) — pass --strict-envelope to refuse, --force to "
                          "silence")
            else:
                a_guards["policy"] = "ok" if not a_guard_reasons else a_guards.get("policy")
            print("   guards satisfied" + ("  [FORCED: values above were overridden]" if forced_local else ""))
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
        # Task 07: expose the Volume bookkeeping from the result (requested vs
        # actually stored vs saturated at the 14-bit rail); `as_dict()` stays legacy.
        a_fit["volume_applied"] = fit.volume_applied
        a_fit["volume_saturated"] = fit.volume_saturated
        if fit.applied:
            record = fit.bins
            table = dict(table)
            table["param_units"] = fit.param_units
            print(f"note: the composed record maxes at {fit.before_max_db:+.1f} dB (window {RECORD_CEILING_DB:+.0f}); "
                  f"shifted it by {fit.shift_db:.1f} dB and added {fit.volume_units} units to Volume "
                  f"({fit.volume_value}) — automatic record fit. If the source is "
                  f"hot the delivered peak can reach full scale; check the render")
            print("warning: a record this far above the window is the **boost sub-class** — on the "
                  "99-source corpus it held 14 of its 17 far builds (82 % recall, 9 % false flags there), "
                  "but it does not fire on railed high-cell sources, which are far the other way. "
                  "The fit recovers buildability, not the drive")
        elif fit.skip_reason == "strict-record":
            print(f"note: the composed record maxes at {fit.before_max_db:+.1f} dB (window "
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
            cab_row=a_cab_row, drive_entry=a_drive_entry, drive_row=a_drive_row)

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
                print(f"note: the switched high-cell compression build refused ({gu.detail}); "
                      f"retrying the clean cell at its clamped Gain")
                return SelectionSpec(cell="clean")
            # the clamped-clean retry itself failed: broader fallback now -- but only
            # where the request was automatic. An explicit --gain compression has no
            # legacy chain to fall into (it would resolve to compression again), so it
            # terminates once its permitted alternative is exhausted.
            if req.gain not in (None, "auto"):
                return None
            print(f"note: compression Gain cannot build this source ({gu.detail}); falling back to "
                  f"the legacy Gain law / map / fixed-base chain")
            return SelectionSpec(legacy_chain=True)
        if (not spec.legacy_chain and state["mode"] == "compression"
                and req.gain in (None, "auto") and auto_cell):
            print(f"note: compression Gain cannot build this source ({gu.detail}); falling back to "
                  f"the legacy Gain law / map / fixed-base chain")
            return SelectionSpec(legacy_chain=True)
        if state["mode"] == "h3" and auto_cell and req.gain in (None, "auto"):
            state["law_detail"] = gu.detail[:400]
            print(f"note: the per-NAM Gain law cannot resolve this source ({gu.detail}); falling "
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
            result = select_and_compose(spec)
        except _RefusedSilently:
            history[-1]["outcome"] = "refused"
            raise
        except GainUnavailable as gu:
            history[-1]["outcome"] = f"unavailable:{gu.code}"
            if spec.hot_alt is not None and fallback_winner is not None:
                print(f"note: the hot knee row cannot build this source ({gu.detail}); "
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
            print(f"note: hot-clean — the clean-cell build scores {far['score']:.2f} on the "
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
    record = winner.record
    table = winner.table
    gain_prov = winner.gain_prov
    gain_override = winner.gain_override
    measured = winner.measured
    guards = winner.guards
    guard_reasons = winner.guard_reasons
    forced = forced or winner.forced
    record_offset = winner.record_offset
    fixed_sweep = winner.fixed_sweep
    p_flat_fine_target = winner.p_flat_fine_target
    record_fine = winner.record_fine
    record_eq = winner.record_eq
    op_cell = winner.op_cell
    op_switch = winner.op_switch
    op_knee = winner.op_knee
    op_raw, op_applied, op_clamped = (winner.op_raw, winner.op_applied,
                                      winner.op_clamped)
    op_cell_requested = winner.op_cell_requested
    op_cell_reason = winner.op_cell_reason
    gain_mode = winner.gain_mode
    cell_mode = winner.cell_mode
    guards_enforced = winner.guards_enforced
    gain_decision = winner.gain_decision
    law_block = list(winner.law_block)
    # S4 and the provenance describe the winning attempt's rung, not the proposal
    cab_row = winner.cab_row
    drive_entry = winner.drive_entry
    drive_row = winner.drive_row
    cab_prov = cab_provision(cab_row) if cab_row is not None else None
    drive_prov = (drive_provision(drive_entry, drive_row)
                  if drive_entry is not None else None)

    if req.volume_db:
        # a level-only trim on the *cell's* Volume, after the cell (and any clean block) is resolved
        pu = dict(table["param_units"])
        amp = list(pu["1280"])
        amp[3] = max(0, min(16383, int(round(amp[3] + VOLUME_UNITS_PER_DB * req.volume_db))))
        pu["1280"] = amp
        table = dict(table, param_units=pu)

    # ---- S4: build -----------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    report = build_rig(record, table, container_path, build_path, cab_row=cab_row,
                       gate=(req.gate if req.gate is not None else DEFAULT_GATE),
                       drive=drive_entry, gain_override=gain_override)
    print(f"S4 built   {out}  ({report['output']['bytes']} B, "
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
            print(f"open case: registered {req.nam.name} in {OPEN_REGISTER.name} "
                  f"(a source the bank cannot represent is a task, not a lost item)")
        raise
    # ---- metadata: fill the template's string slots from the NAM -------------------------------
    source_meta, meta_written = {}, {}
    if not req.no_metadata:
        try:
            source_meta = (json.loads(req.nam.read_text()).get("metadata") or {})
        except (OSError, json.JSONDecodeError):
            source_meta = {}
        meta_written = nam_strings(
            source_meta, req.nam, table, req.rate,
            cab_asset=(cab_prov["asset"]["name"] if cab_prov else None))
    instrument = req.instrument or ("guitar" if container_generated else None)
    if meta_written or instrument:
        try:
            km.set_strings(build_path, meta_written, instrument=instrument)
            checks = verify(build_path, record, table, report, cab_row=cab_row, drive=drive_entry)
            report["output"]["sha256"] = sha256_file(build_path)
            report["output"]["bytes"] = build_path.stat().st_size
            print(f"   metadata {len(meta_written)} strings (instrument={instrument or 'preserved'}; "
                  f"file bytes now {report['output']['bytes']})")
        except (ValueError, OSError) as exc:
            build_path.unlink(missing_ok=True)
            raise Refusal(f"could not write the rig metadata: {exc}") from exc
        except Refusal as exc:
            build_path.unlink(missing_ok=True)   # a post-metadata structural failure must not leave a rig
            write_refusal(out, json_path, prov_path, req, rail, [str(exc)], guards or None,
                          measured or None, reason="verification", cab=cab_prov, drive=drive_prov)
            raise
    print(f"S5 verified  read-back worst {checks['worst_bin_rms_db']:.4f} dB rms; "
          f"structure valid, warnings empty")
    try:
        os.replace(build_path, out)       # atomic: the destination changes only once it verifies
    except OSError as exc:
        build_path.unlink(missing_ok=True)
        raise Refusal(f"could not move the verified rig into place ({out}): {exc}") from exc
    if far.get("far_advised"):
        print(f"note: far-build score {far['score']:.2f} (cut {far['cut']:.2f}) — this conversion is "
              f"likely to land further from the source than the default build. The score is fitted on "
              f"758 conversions (AUC {far['auc']:.2f} leave-one-out), not ear-validated, and it is "
              f"advice, not a refusal")
    elif far.get("score") is None and guards_enforced and any(
            "record mean shift" in r for r in guard_reasons):
        # the far score needs the Gain law's residual; a fixed-Gain build of an extreme record gets
        # no score. Say the class out loud — the ear rated one of these (a bass amp, record mean
        # -20 dB) **1/10** while the report only carried the generic envelope warnings.
        print(f"warning: this is the **far class** — the record is "
              f"{float(guards['record_mean_shift_db']):+.1f} dB from the flat response, outside the "
              f"±4 dB the conversion is calibrated on. On the corpus the class is caught by the far "
              f"score (84 %) and the ear rates it much lower (the one ear-rated fixed-Gain case: "
              f"1/10)")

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
        "source_metadata": source_meta,
        "instrument": instrument,
        "metadata_written": {f"{k:#08x}": v for k, v in meta_written.items()},
        "far_score": far,
        # applied only when the alternative itself became the build; its row_ds is the
        # rung that actually composed (task 08 review)
        "hot_clean": ((dict(hot_info, applied=True, row_ds=int(table["ds"]))
                       if hot_info and winner.spec.hot_alt is not None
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
                   "min_db": round(min(record[1:]), 4), "max_db": round(max(record[1:]), 4),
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
    print(f"done  {out}  sha256 {report['output']['sha256'][:16]}  report {json_path.name}")
    return 0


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





def main(argv=None):
    """CLI wrapper: turn a `Refusal` into a reason and exit status 2.

    The bounded selection sequence inside `_run` owns every retry (task 08); this
    wrapper only maps the terminal outcomes: a refusal prints once and exits 2, a
    refusal whose report is already written exits quietly.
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
