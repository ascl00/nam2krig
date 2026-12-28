#!/usr/bin/env python3
"""The conversion pipeline: one readable pass from request to published rig.

The orchestration lives here, out of the root CLI, so the command line keeps
only argument parsing, request construction, invoking this module and mapping
outcomes to CLI output and exit status. The runtime package never imports the
CLI; every acquisition, decision, policy and format
call below goes to its owning module:

    nam2krig.calibration   table / cabinet / drive rows      nam2krig.measurements  render + measures
    nam2krig.record        record composition                nam2krig.decisions     solvers + policy
    nam2krig.validation    guards + class envelope           nam2krig.report        trace/refusal formatting
    nam2krig.build_rig     bank assembly                     nam2krig.krig_meta     string metadata
    nam2krig.gen_container container skeleton                nam2krig.far_score     build-distance advice
    nam2krig.record_fit    range fit + fine refinement       nam2krig.request       typed request + paths
    nam2krig.attempts      one composition attempt: the gain strategies, rung resolution
                           and the attempt bookkeeping (compose_attempt and friends)

The reading order of `convert` is the conversion itself:

    1 validate request and load calibration          (load_inputs)
    2 resolve the operating point                     (resolve_operating_point)
    3 supplied-record branch converges before writing (check_supplied_record)
    4 render or load the source signals and report
      the source stage, incl. cabinet path           (acquire_source_signals,
                                                      report_source_stage)
    5 select operating point and compose candidate   (select_and_compose, incl. guards + range fit)
    6 resolve eligible retries                       (inside select_and_compose: the bounded sequence)
    7 apply final volume trim and direct headroom    (apply_volume_trim, apply_direct_headroom)
    8 build temporary rig, verify, write metadata, verify again  (build_verify_publish)
    9 publish verified rig and report the outcome    (write_report)

Every major decision is one named function call; stages communicate through the
small frozen results below -- never through a mutable dict of unspecified keys.
"""

from __future__ import annotations

import contextlib
import copy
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
from nam2krig import record as record_ops
from nam2krig import nam_source_check as nsc
# The composition strategies live in nam2krig.attempts. Every public top-level name
# the pre-split converter.py defined is re-exported below (noqa: F401) so callers and
# monkeypatch targets keep resolving against `converter.*`; internal code uses the
# attempts.* path. Only the private `_decide` was not carried over (its public alias
# `decide` is).
from nam2krig.attempts import (AttemptResult, CAB_SPLIT, ComposeScratch, ConversionEnv,  # noqa: F401
                               RetryState, RungRows, SelectionSpec, apply_cab,  # noqa: F401
                               apply_record_eq, apply_record_refinements,  # noqa: F401
                               compose_attempt, compose_cell_gain,  # noqa: F401
                               compose_compression_attempt, compose_fixed_gain,  # noqa: F401
                               compose_fixed_map_base_attempts, compose_h3_law_attempt,  # noqa: F401
                               compose_record, compose_supplied_record, decide,  # noqa: F401
                               ensure_growth_measurement, measure_h3_growth,  # noqa: F401
                               measure_h3_target, measure_swell_knee, nam_metrics,  # noqa: F401
                               overlay_rows, resolve_rung_rows)
from nam2krig.validation import check_class, guard_values
from nam2krig.errors import GainUnavailable, Refusal, RefusedSilently
from nam2krig.request import (Request, ResolvedPaths, resolve_paths,
                              check_input_collision,
                              ROOT, NAM_CORE, SHIPPED_TABLE)
from nam2krig.report import build_trace, operating_point_dict, print_trace, write_refusal

DEFAULT_DS = calibration.DEFAULT_DS
FLAT = tuple([br.FLAT_UNIT] * 256)
CAB_ON_PARAMS = calibration.CAB_ON_PARAMS
#: The input noise gate written into a rig (`input/NoiseGate`, 1152:3): the owner's
#: own rig's value, inert on every measured metric (see root CLI comment history);
#: `--gate 0` restores the neutral-cell build.
DEFAULT_GATE = 10100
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


def _load_calibration(path: Path, rate: int, ds: int) -> calibration.Calibration:
    """One parse per conversion: the cell row, cab row and drive row share it."""
    try:
        return calibration.Calibration.load(path, rate, ds)
    except calibration.CalibrationError as exc:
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


def build_rig(record: list[float], row: dict, container: Path, out: Path,
              cab_row: dict | None = None, drive: dict | None = None,
              gain_override: int | None = None, gate: int | None = None,
              rig_volume: int | None = None,
              companion_flat: bool = False) -> dict:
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
        0x41: br.BankPlan(
            "derive",
            FLAT if companion_flat else drive_bins,
            reason=("single-cell Direct route: 0x41 stays the flat zero bank"
                    if companion_flat else "0x41 := 0x11 (computed convention)"),
        ),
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
    correction: dict | None = None
    dense_correction: dict | None = None
    dense_readback: dict | None = None
    single_cell: dict | None = None
    single_cell_readback: dict | None = None


@dataclass(frozen=True, kw_only=True)
class PublishedRig:
    """Stage 8: the verified rig's read-back checks and metadata outcome."""

    checks: dict
    report: dict
    source_meta: dict
    meta_written: dict
    instrument: str | None
    dense_verification: dict | None = None
    single_cell_verification: dict | None = None


# ---------------------------------------------------------------------------
# Stage 1: validate the request, load the calibration and resolve first-pass choices.
# ---------------------------------------------------------------------------


def load_inputs(req: Request, *, emit=print) -> LoadedInputs:
    if req.drive_correction:
        if req.drive != "flat":
            raise Refusal("--drive-correction conflicts with non-flat --drive")
        if req.record_json is not None:
            raise Refusal("--drive-correction conflicts with --record-json")
    if req.use_dense_drive:
        if req.drive_correction:
            raise Refusal("--dense-drive conflicts with --drive-correction")
        if req.drive != "flat":
            raise Refusal("--dense-drive conflicts with non-flat --drive")
        if req.record_json is not None:
            raise Refusal("--dense-drive conflicts with --record-json")
    if getattr(req, "single_cell", False):
        from . import dense_single_cell
        dense_single_cell.validate_request(req)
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
        # Explicit --cab on/off/flat: capture the decision as well so every build shows a cabinet path
        # in the trace, not only automatic ones.
        cab_decision = decisions.decide_cabinet(req.cab)

    # ---- resolve the two defaults: --cell auto / --gain auto -----------------------
    # A good result must not need a manual choice. The clean cell has no calibrated fixed Gain, so
    # it exists only together with the law; the law is compiled on the cab-off / flat-drive /
    # base-`--ds` path only. So `auto` resolves to the law where it applies and to the fixed base
    # Gain where it does not, and the cell follows (clean only under the law).
    # The mode resolution and its applicability blockers live in
    # `nam2krig.decisions.decide_gain_mode`; the notes render at the same points.
    # The cab decision joins the operating-point bundle; the gain/cell fields are
    # filled by the selection itself and read back from the attempt (write_report).
    op_cab = cab_decision
    # Why the cell selection is what it is, captured at the point of selection:
    # the report layer must never infer it from the absence of a cascade object.
    # A supplied record selects no cell at all; otherwise the resolution note says
    # why (or "explicit" when --cell named one).

    rows = resolve_rung_rows(cal, cab_requested=req.cab, cab_preset=req.cab_preset,
                             drive=req.drive, ds=req.ds, asset_root=asset_root)
    if rows.cab_row is not None and rows.cab_row.get("preset_path"):
        # the automatically selected or flat cabinet asset is an input like any other
        check_input_collision(resolved, "the cabinet asset", Path(rows.cab_row["preset_path"]))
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
        emit(f"   record mean shift {s0_guards['record_mean_shift_db']:+.2f} dB  rms distance "
              f"{s0_guards['record_rms_dist_db']:.2f} dB")
        if s0_guard_reasons:
            if not req.force:
                for reason in s0_guard_reasons:
                    emit(f"REFUSED: {reason}")
                emit("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, s0_guard_reasons, s0_guards,
                              reason="guards", cab=cab_prov, drive=drive_prov)
                raise RefusedSilently(" | ".join(s0_guard_reasons))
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
        with contextlib.suppress(measurements.MeasurementError):
            obs = replace(obs, harmonics_ref=_harmonics_obs(measure_h3_target(
                req.nam, loaded.nam_rate, loaded.work, nam_core=loaded.nam_core)))
            # unavailable, like the legacy swallow in S3
        if cg:
            with contextlib.suppress(measurements.MeasurementError):
                obs = replace(obs, harmonics_play=_harmonics_obs(measure_h3_target(
                    req.nam, loaded.nam_rate, loaded.work,
                    float(cg["level_dbfs"]), nam_core=loaded.nam_core)))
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


def _swell_obs(d: dict) -> measurements.SwellMeasurement:
    """The legacy swell dict into the typed record (pairs stay acquisition-only)."""
    levels = list(d["levels_dbfs"])
    return measurements.SwellMeasurement(
        hz=d["hz"], levels_dbfs=(levels[0], levels[-1]), step_db=d["step_db"],
        pairs=(), small_signal_gain_db=d["small_signal_gain_db"],
        knee_dbfs=d["knee_dbfs"], compression_at_30_db=d["compression_at_30_db"])


def _harmonics_obs(d: dict) -> measurements.Harmonics:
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
    gain_decision = decide(decisions.decide_gain_mode, req.gain, drive=req.drive,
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

    cell_mode, cell_note = decide(decisions.resolve_cell_mode, req.cell, gain_mode, req.gain)
    if cell_note == "clean-needs-law":
        emit("note: the clean cell needs the per-NAM Gain law; auto resolves to the high cell")
    # The sweep is only meaningful where the fixed Gain is what ships: the law (or the map)
    # picks its own Gain. Refuse rather than silently ignore it.
    decide(decisions.validate_fixed_gain, req.fixed_gain, gain_mode,
            req.record_json is not None)

    if gain_mode == "h3":
        # The law's `A(Gain)` was compiled with the fixed cab-off cell, the flat drive bank and
        # the base `--ds`; anything else is a different operating point and is not validated.
        decide(decisions.validate_h3_mode, table_label=req.table, drive=req.drive,
                record_supplied=req.record_json is not None, law_present=gain_law is not None,
                flat_rows_present=table.get("gain_flat") is not None, table_ds=table["ds"],
                law_ds=(gain_law or {}).get("ds"), law_rungs=table.get("gain_law_rungs"))
    if gain_mode == "compression":
        decide(decisions.validate_compression_mode, drive=req.drive,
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
    nam_rate = loaded.nam_rate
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
            raise RefusedSilently(RAIL_REFUSAL)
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


# ---------------------------------------------------------------------------
# Stage 4: the bounded selection sequence. Every attempt composes its
# own candidate; recoverable failures append the next finite transition from the
# policy table; guards and the range fit ride inside the attempt. The winning
# attempt's effective decision is what stages 5-9 read.
# ---------------------------------------------------------------------------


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

    state = RetryState()

    def _next_transition(spec, gu, state):
        """The finite policy table: which transition follows which recoverable failure.

        Returns the next SelectionSpec -- printing its one-time note -- or None when
        the failure stands as a refusal. The *context* (which attempt failed, what
        was requested) decides recovery; exception messages are never matched."""
        auto_cell = req.cell in (None, "auto")
        if spec.hot_alt is not None:
            return None                        # keep-original handled at the catch site
        if state.switched and req.gain in (None, "auto", "compression") and auto_cell \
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
        if (not spec.legacy_chain and state.mode == "compression"
                and req.gain in (None, "auto") and auto_cell):
            emit(f"note: compression Gain cannot build this source ({gu.detail}); falling back to "
                  f"the legacy Gain law / map / fixed-base chain")
            return SelectionSpec(legacy_chain=True)
        if state.mode == "h3" and auto_cell and req.gain in (None, "auto"):
            state.law_detail = gu.detail[:400]
            emit(f"note: the per-NAM Gain law cannot resolve this source ({gu.detail}); falling "
                  f"back to the source's Gain map (H3 growth slope -> Gain) in the high cell")
            return SelectionSpec(gain="map", cell="high")
        return None

    history: list[dict] = []
    hot_info: dict | None = None
    sequence: list[SelectionSpec] = [SelectionSpec()]
    tried: set = {()}
    winner: AttemptResult | None = None
    fallback_winner: AttemptResult | None = None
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
        except RefusedSilently:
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
                    "`DS` 12288, `Comp` 16383)"))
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
    except (ke.KrigParseError, OSError):    # malformed or missing container: evidence unavailable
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


def _fallback_or_retry(selected: Selected) -> bool:
    """Headroom and drive correction both require the first ordinary selection."""
    attempt = selected.attempt
    spec = attempt.spec
    spec_plain = bool(
        spec is not None and spec.gain is None and spec.cell is None and spec.ds is None
        and spec.clean_ds is None and not spec.legacy_chain and spec.hot_alt is None
    )
    history = selected.history
    history_plain = bool(isinstance(history, list) and len(history) == 1
                         and isinstance(history[0], dict)
                         and history[0].get("outcome") == "ok")
    return not (spec_plain and history_plain and selected.hot_info is None)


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
    fallback_or_retry = _fallback_or_retry(selected)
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


def apply_drive_correction(req, loaded, rendered, stock):
    """Verify a private stock preview before acquiring additional source measurements."""
    from . import drive_correction as dc, drive_prediction as dp

    _, direct = _headroom_cab_evidence(loaded, stock, loaded.req)
    trace = dict(requested=True, applied=False, route="cab_on" if stock.cab_row else "direct")
    reason = dc.skip_reason(req, loaded, stock, direct)
    if not reason and _fallback_or_retry(stock):
        reason = "fallback_or_retry"
    if reason:
        return replace(stock, correction=dict(trace, status="skipped", reason=reason))
    try:
        cal = dp.load_calibration()
    except dp.DriveCalibrationError as exc:
        raise Refusal(f"drive correction calibration: {exc}") from exc
    if cal.asset_sha256 != dc.ASSET_SHA256:
        raise Refusal("drive correction calibration digest mismatch")
    a = stock.attempt
    head = stock.headroom
    with tempfile.TemporaryDirectory(dir=loaded.work) as tmp:
        preview = Path(tmp) / "stock.krig"
        report = build_rig(a.record, a.table, loaded.container_path, preview,
                           cab_row=stock.cab_row, gate=DEFAULT_GATE, gain_override=a.gain_override,
                           rig_volume=head.rig_after if head and head.applied else None)
        verify(preview, a.record, a.table, report, cab_row=stock.cab_row)
        return dc.apply(loaded, rendered, stock, preview, cal, trace)


def apply_dense_drive(req, loaded, rendered, stock, *, calibration=None,
                      measure=None, asset_path=None, expected_asset_sha256=None):
    """Stage 7c: dense drive correction (private preview, no stock move)."""
    from . import dense_correction as dd

    decision = dd.apply(
        req, loaded, rendered, stock,
        calibration=calibration, measure=measure, asset_path=asset_path,
        expected_asset_sha256=expected_asset_sha256,
        build_rig_fn=build_rig, verify_fn=verify,
        gate=(req.gate if req.gate is not None else DEFAULT_GATE),
        work=loaded.work, container_path=loaded.container_path)
    if decision.applied:
        return decision.replacement
    return replace(stock, dense_correction=dict(decision.trace))


def apply_single_cell(req, loaded, rendered, stock, *, calibration=None,
                      measure=None, asset_path=None, expected_asset_sha256=None):
    """Stage 7d: opt-in renderer-free single-cell path (no stock mutation)."""
    from . import dense_single_cell as sc

    decision = sc.apply(
        req, loaded, rendered, stock,
        calibration=calibration, measure=measure, asset_path=asset_path,
        expected_asset_sha256=expected_asset_sha256,
        build_rig_fn=build_rig, verify_fn=verify,
        gate=(req.gate if req.gate is not None else DEFAULT_GATE),
        work=loaded.work, container_path=loaded.container_path)
    if decision.applied:
        return decision.replacement
    return replace(stock, single_cell=dict(decision.trace))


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
    correction = getattr(selected, "correction", None)
    if correction and correction["applied"]:
        rig_volume = correction["protection"]["rig_after"]
    single_cell_trace = getattr(selected, "single_cell", None)
    single_cell_applied = bool(
        single_cell_trace and single_cell_trace.get("status") == "applied")
    report = build_rig(record, table, container_path, build_path, cab_row=cab_row,
                       gate=(req.gate if req.gate is not None else DEFAULT_GATE),
                       drive=drive_entry, gain_override=gain_override,
                       rig_volume=rig_volume,
                       companion_flat=bool(single_cell_applied
                                           and single_cell_trace.get("route") == "Direct"))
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
    if correction and correction["applied"]:
        from .drive_correction import verify_candidate
        try:
            verify_candidate(build_path, correction)
        except Refusal:
            build_path.unlink(missing_ok=True)
            raise
    dense_verification = None
    dense_trace = getattr(selected, "dense_correction", None)
    if dense_trace and dense_trace.get("status") == "applied":
        from .dense_correction import verify_candidate as verify_dense_candidate
        dense_readback = getattr(selected, "dense_readback", None)
        if not isinstance(dense_readback, dict):
            build_path.unlink(missing_ok=True)
            raise Refusal("dense drive: missing candidate read-back expectation")
        try:
            dense_verification = verify_dense_candidate(build_path, dense_readback)
        except Refusal:
            build_path.unlink(missing_ok=True)
            raise
    single_cell_verification = None
    if single_cell_applied:
        from .dense_single_cell import verify_single_cell_candidate
        single_cell_readback = getattr(selected, "single_cell_readback", None)
        if not isinstance(single_cell_readback, dict):
            build_path.unlink(missing_ok=True)
            raise Refusal("single cell: missing candidate read-back expectation")
        try:
            single_cell_verification = verify_single_cell_candidate(
                build_path, single_cell_readback)
        except Refusal:
            build_path.unlink(missing_ok=True)
            raise
    emit(f"S5 verified  read-back worst {checks['worst_bin_rms_db']:.4f} dB rms; "
          f"structure valid, warnings empty")
    try:
        os.replace(build_path, out)       # atomic: the destination changes only once it verifies
    except OSError as exc:
        build_path.unlink(missing_ok=True)
        raise Refusal(f"could not move the verified rig into place ({out}): {exc}") from exc
    if correction and correction["applied"]:
        emit(f"drive correction verified: record peak {record_ops.record_peak_db(record):.4f} dB, "
             f"Amp Volume {correction['protection']['amp_after']}, Rig Volume {rig_volume}. "
             "Envelope checks and far-build advice refer to the stock selection.")
    if dense_trace and dense_trace.get("status") == "applied":
        emit(f"dense drive verified: record peak {record_ops.record_peak_db(record):.4f} dB; "
             "0x11/0x21 changed, parameters and 0x31/0x41 preserved. "
             "Envelope checks, rail and far-build advice refer to the stock selection.")
    if single_cell_applied:
        emit(f"single cell verified: record peak {record_ops.record_peak_db(record):.4f} dB; "
             "0x11/0x21 and clean parent controls rebuilt from source measurements; "
             "0x31/0x41 preserved. Opt-in approved 89D v2 asset (shipping cap at "
             ">=11 kHz may apply); stock guards/rail/far-build advice refer to the "
             "stock selection.")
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
        label = "stock record" if correction and correction["applied"] else "record"
        emit(f"warning: this is the **far class** — the {label} is "
              f"{float(guards['record_mean_shift_db']):+.1f} dB from the flat response, outside the "
              f"±4 dB the conversion is calibrated on. On the corpus the class is caught by the far "
              f"score (84 %) and the ear rates it much lower (the one ear-rated fixed-Gain case: "
              f"1/10)")
    return PublishedRig(checks=checks, report=report, source_meta=source_meta,
                        meta_written=meta_written, instrument=instrument,
                        dense_verification=dense_verification,
                        single_cell_verification=single_cell_verification)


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
        "hot_clean": (dict(hot_info, applied=True, row_ds=int(table["ds"]))
                       if hot_info and attempt.spec.hot_alt is not None
                       else {"applied": False}),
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
    correction = getattr(selected, "correction", None)
    dense_correction = getattr(selected, "dense_correction", None)
    if correction:
        provenance["drive_correction"] = {k: v for k, v in correction.items() if k != "expected_params"}
        if correction["applied"]:
            provenance["record_policy"]["per_source_correction"] = True
            provenance["guards"]["scope"] = "stock_selection"
            provenance["record"]["source"] = "drive_corrected"
            provenance["record_policy"]["target"] = "p_nam - (stock p_flat + predicted drive change)"
            provenance["headroom"] = dict(correction["protection"], policy="drive_correction",
                                          applied=bool(correction["protection"]["applied_cut_db"]))
    if dense_correction:
        dense_section = copy.deepcopy(dense_correction)
        if published.dense_verification is not None:
            dense_section.setdefault("verification", {})["final"] = published.dense_verification
        provenance["dense_drive"] = dense_section
        if dense_section.get("status") == "applied":
            provenance["record_policy"]["per_source_correction"] = True
            provenance["guards"]["scope"] = "stock_selection"
            provenance["guards"]["basis"] = (
                "stock final selection; dense drive changes only 0x11 and 0x21")
            provenance["record"]["source"] = "dense_drive_corrected"
            provenance["record_policy"]["target"] = (
                "p_nam - (stock p_flat + predicted decoded-drive flat change)")
    single_cell = getattr(selected, "single_cell", None)
    if single_cell:
        single_section = copy.deepcopy(single_cell)
        if published.single_cell_verification is not None:
            single_section.setdefault("verification", {})["final"] = (
                published.single_cell_verification)
        if single_section.get("status") == "applied":
            delivered_method = "single_cell"
        elif dense_correction and dense_correction.get("status") == "applied":
            delivered_method = "dense_drive_v1_fallback"
        else:
            delivered_method = "stock_default_fallback"
        single_section["effective_method"] = delivered_method
        single_section["requested_method"] = "single_cell_v2_opt_in"
        provenance["single_cell"] = single_section
        if single_section.get("status") == "applied":
            provenance["record_policy"]["per_source_correction"] = True
            provenance["guards"]["scope"] = "stock_selection"
            provenance["guards"]["basis"] = (
                "stock final selection; single-cell rebuilds 0x11/0x21 and clean "
                "parent controls from source measurements and the v2 asset")
            provenance["record"]["source"] = "single_cell"
            provenance["record_policy"]["target"] = (
                "p_nam - (mapped neutral base + predicted decoded-drive delta)")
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
    drive_line = " drive=flat"
    single_cell = getattr(selected, "single_cell", None)
    if single_cell and single_cell.get("status") == "applied":
        drive_line = " drive=single_cell drive_stage=preshaper-0x11"
    elif dense_correction:
        if dense_correction["status"] == "applied":
            drive_line = " drive=dense_drive drive_stage=preshaper-0x11"
        drive_line += f" dense_drive={dense_correction['status']}"
        if dense_correction.get("reason"):
            drive_line += f" dense_reason={dense_correction['reason']}"
    elif correction and correction["applied"]:
        drive_line = " drive=measured drive_stage=preshaper-0x11"
    elif drive_prov:
        row_id = (drive_prov.get("row") or {}).get("id") \
            if isinstance(drive_prov.get("row"), dict) else None
        if row_id is not None:
            drive_line = (f" drive={drive_prov['id']} drive_row={row_id} "
                          "drive_stage=preshaper-0x11")
        else:
            drive_line = (f" drive={drive_prov.get('id', 'drive')} "
                          "drive_stage=preshaper-0x11")
    if correction:
        drive_line += f" drive_correction={correction['status']}"
        if correction["reason"]:
            drive_line += f" drive_reason={correction['reason']}"
    if single_cell:
        if single_cell.get("status") == "applied":
            drive_line = " drive=single_cell drive_stage=preshaper-0x11"
        drive_line += f" single_cell={single_cell['status']}"
        if single_cell.get("reason"):
            drive_line += f" single_cell_reason={single_cell['reason']}"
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
# The conversion itself: one named call per stage, in pipeline order.
# ---------------------------------------------------------------------------


def convert(req: Request, *, emit=print) -> int:
    """Default Python conversion API: route to the validated single-cell pipeline.

    Every ordinary conversion, for both Direct and C80, runs
    :func:`nam2krig.single_cell_pipeline.convert` with no strategy flag,
    research data, emulator or service injection.  The historical calling
    convention is preserved: return 0 for normal/warning builds (the rig is
    published and the versioned JSON report records all warnings/evidence) and
    raise :class:`nam2krig.errors.Refusal` for a refused or error outcome, whose
    reason is the structured terminal reason.  ``emit`` is accepted for
    signature compatibility; the pipeline has no progress callback and user
    facing warnings/diagnostics are presented by the CLI adapter
    (:func:`nam2krig.single_cell_cli.main`).  Call
    :func:`nam2krig.single_cell_pipeline.convert` directly for the full
    :class:`BuildResult` and its warning classification.
    """
    from . import single_cell_pipeline

    result = single_cell_pipeline.convert(req)
    if result.status in ("normal", "warning"):
        return 0
    if result.status == "refused":
        refusal = result.refusal or {}
        raise Refusal(refusal.get("reason") or "conversion refused")
    error = result.error or {}
    raise Refusal(error.get("reason") or "conversion error")


def convert_legacy(req: Request, *, emit=print) -> int:
    """Legacy conversion pipeline retained for task 94 and its focused tests.

    This is *not* the default API and is never called by the CLI or by
    :func:`convert`; there is no runtime fallback to it.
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
        # Opt-in single-cell path: built from the stock selection's source
        # measurements/route before any trim/headroom/correction; on fallback the
        # original post-selection sequence below runs unchanged (fallback parity).
        single_cell_applied = False
        if getattr(req, "single_cell", False):
            try:
                selected = apply_single_cell(req, loaded, rendered, selected)
            except (OSError, br.BuildError) as exc:
                raise Refusal(f"single cell failed: {exc}") from exc
            result = selected.single_cell
            if result is not None and result.get("status") == "applied":
                single_cell_applied = True
                emit("single cell applied (opt-in approved 89D v2 asset; 0x11/0x21 and "
                     "clean parent controls rebuilt from source measurements; shipping "
                     ">=11 kHz cap may apply)")
            else:
                reason = result.get("reason") if isinstance(result, dict) else None
                status = result.get("status") if isinstance(result, dict) else "fallback"
                emit(f"single cell {status} {reason} -> original conversion path")
        if not single_cell_applied:
            selected = apply_volume_trim(selected, emit=emit)
            selected = apply_direct_headroom(loaded, selected, emit=emit)
            if req.drive_correction:
                try:
                    selected = apply_drive_correction(req, loaded, rendered, selected)
                except (OSError, br.BuildError) as exc:
                    raise Refusal(f"drive correction failed: {exc}") from exc
                result = selected.correction
                if not result["applied"]:
                    emit(f"drive correction {result['status']} {result['reason']}")
            if req.use_dense_drive:
                try:
                    selected = apply_dense_drive(req, loaded, rendered, selected)
                except (OSError, br.BuildError) as exc:
                    raise Refusal(f"dense drive failed: {exc}") from exc
                result = selected.dense_correction
                if result["status"] != "applied":
                    emit(f"dense drive {result['status']} {result['reason']}")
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

    Side effects and failure policy: the registry is a **fixed cross-run file** at
    `<repo>/out/open/refused.json` (deliberately not under `--out`, so refusals accumulate in one
    place for triage). Concurrent builds are serialised by an advisory lock file next to it and the
    register is replaced atomically (temp file + `os.replace`), so interleaved runs cannot corrupt
    or clobber each other's entries. The registry is best-effort telemetry: nothing in here may
    break the refused build that triggered it.
    """
    try:
        OPEN_REGISTER.parent.mkdir(parents=True, exist_ok=True)
        with OPEN_REGISTER.with_name(OPEN_REGISTER.name + ".lock").open("a") as lock:
            try:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)   # POSIX: serialise the read-modify-write
            except ImportError:
                pass                                        # non-POSIX: best effort without a lock
            _update_open_register(req, nam_info, record, gain_prov, reason)
    except Exception:                                    # a register failure must never break the build
        pass


def _update_open_register(req, nam_info: dict, record: list[float], gain_prov: dict,
                          reason: str) -> None:
    """Merge one entry into the register document (caller holds the lock)."""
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
    tmp = OPEN_REGISTER.with_name(f"{OPEN_REGISTER.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, OPEN_REGISTER)                      # atomic: readers never see a half-written file
