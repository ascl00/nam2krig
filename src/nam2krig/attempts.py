#!/usr/bin/env python3
"""One composition attempt: the gain strategies, rung resolution and attempt bookkeeping.

Split out of `nam2krig.converter` (handover/review_todo.md item 3). The converter
keeps the pipeline order -- load inputs, acquire signals, select, trim, verify,
publish; this module owns the machinery of a single `SelectionSpec` realisation:
resolving the table rows for a rung (`resolve_rung_rows` / `overlay_rows`), the
per-strategy record composition (`compose_supplied_record`,
`compose_compression_attempt`, `compose_h3_law_attempt`,
`compose_fixed_map_base_attempts`), the refinement pass
(`apply_record_refinements`) and the attempt entry point (`compose_attempt`)
with its typed results (`ComposeScratch`, `AttemptResult`, `ConversionEnv`).

Import direction: the converter imports this module; nothing here imports the
converter at runtime -- the two pipeline stage types appear only in annotations,
under TYPE_CHECKING.

The acquisition wrappers (`measure_h3_target`, `measure_swell_knee`, ...) live
here because the composition strategies are their main consumers; the
converter's acquire stage borrows them back through this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from nam2krig import calibration
from nam2krig import decisions
from nam2krig import measurements
from nam2krig import record as record_ops
from nam2krig import record_fit as rf
from nam2krig.errors import GainUnavailable, Refusal, RefusedSilently
from nam2krig.measurements import (GAIN_MAP_HZ, GAIN_MAP_LEVELS, GAIN_REF_HZ,
                                   GAIN_REF_LEVEL_DBFS)
from nam2krig.report import write_refusal
from nam2krig.validation import check_class, guard_values

if TYPE_CHECKING:
    from nam2krig.converter import LoadedInputs, RenderedSource

#: The subtraction the cab-on amp record encodes; quoted in the report trace.
CAB_SPLIT = "R_amp = p_nam - p_flat(cab)"

# Fine-record fit weight floor: the reference DI has little energy below ~86 Hz.
RECORD_FIT_LOW_HZ = 90.0
RECORD_FIT_LOW_BOOST_DB = 10.0

#: Aliases the strategies quote (the pipeline keeps its own copies).
COMPRESSION_GAIN_SLOPE = decisions.COMPRESSION_GAIN_SLOPE
COMPRESSION_GAIN_INTERCEPT = decisions.COMPRESSION_GAIN_INTERCEPT
gain_from_slope = decisions.gain_from_slope
RECORD_CEILING_DB = record_ops.RECORD_CEILING_DB
VOLUME_UNITS_PER_DB = record_ops.VOLUME_UNITS_PER_DB


def decide(fn, *args, **kwargs):
    """Run a pure decision, mapping its error onto this pipeline's refusal type."""
    try:
        return fn(*args, **kwargs)
    except decisions.DecisionsError as exc:
        raise Refusal(str(exc)) from exc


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


@dataclass
class RetryState:
    """The bounded sequence's memory of earlier attempts (read by the transition policy).

    A typed mutable dataclass rather than a string-keyed dict: exactly these three
    fields exist, so cross-attempt memory is greppable and cannot accrete ad-hoc keys.
    """
    switched: bool = False         #: the sequence already moved off the requested cell
    mode: str | None = None        #: gain mode of the most recent attempt
    law_detail: str | None = None  #: the H3 law's failure detail, quoted in fallback provenance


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
    # the winning attempt's *effective* decision: the report renders
    # these, never the prelude's proposal nor a failed alternative's.
    gain_decision: object = None
    law_block: tuple = ()
    cab_row: object = None
    drive_entry: object = None
    drive_row: object = None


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
             + (f"@{float(cg_gate['level_dbfs']):+.0f} {h3_play:+.2f} dBc)"
                if cg_gate and h3_play is not None else " unavailable)"))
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
        state.switched = True
        cell = switch.new_cell
    if cell == "clean":
        decide(decisions.require_clean_block, cc, for_compression=True)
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
          + (f"  (clamped to {comp['gain']:d})" if comp.get("clamped_at") else "")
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
        decide(decisions.require_clean_block, cc)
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
        class_margin = gate_decision.margin_dbc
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
            raise RefusedSilently(reason)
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
                "fallback_reason": (state.law_detail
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
                     "fallback_reason": ((state.law_detail
                                          or ("; ".join(law_block_local) or None))
                                         if req.gain in (None, "auto") else None),
                     "why": ("the single Gain map: Gain = f(the source's H3 growth slope), a "
                             "continuous source-only rule ear-confirmed on far and shoulder pairs")}
    else:
        scratch.gain_prov = _fixed_prov(int(scratch.table["params"]["1280:4"]), "base_cell")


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
    RefusedSilently for terminal ones, and returns an AttemptResult.
    """
    a_req = replace(env.req, gain=spec.gain or env.req.gain, cell=spec.cell or env.req.cell)
    if spec.clean_ds is not None:
        a_req = replace(a_req, clean_ds=spec.clean_ds)
    a_cal = env.cal if spec.ds is None else env.cal.at_ds(spec.ds)
    # one resolution for every rung: the initial rung reuses the prelude's rows,
    # another --ds re-resolves cab/drive/fine-response for that realisation.
    base = None
    if spec.ds is None:
        base = RungRows(cal=env.cal, cab_row=env.cab_row, cab_add=env.cab_add,
                        cab_add_fine=env.cab_add_fine, drive_entry=env.drive_entry,
                        drive_row=env.drive_row)
    rows = resolve_rung_rows(a_cal, base=base, cab_requested=env.req.cab,
                             cab_preset=env.req.cab_preset, drive=env.req.drive,
                             ds=spec.ds, asset_root=env.asset_root)
    table = overlay_rows(a_cal.row, rows)
    scratch = ComposeScratch()
    scratch.table = table          # branches read and may overlay the row
    scratch.op_cell_reason = env.cell_reason_initial   # provenance survives the split
    measured: dict = {}            # dynamics metrics land later (guards)
    law_block_local = list(env.law_block)
    gain_law = table.get("gain_law")
    if spec.gain or spec.cell or spec.legacy_chain or spec.ds or spec.clean_ds:
        gdec = decide(decisions.decide_gain_mode, a_req.gain, drive=a_req.drive,
                       record_supplied=a_req.record_json is not None,
                       fixed_gain=a_req.fixed_gain, law_present=gain_law is not None,
                       flat_rows_present=table.get("gain_flat") is not None,
                       table_ds=table["ds"], law_ds=(gain_law or {}).get("ds"),
                       flat_for_ds_present=table.get("gain_flat_for_ds") is not None,
                       legacy_auto_fallback=spec.legacy_chain)
        gain_mode = gdec.effective
        law_block_local = [b.text for b in gdec.law_blockers]
        a_gain_decision = gdec
        cell_mode, _note = decide(decisions.resolve_cell_mode, a_req.cell,
                                   gain_mode, a_req.gain)
    else:
        gain_mode, cell_mode = env.prelude_gain_mode, env.prelude_cell_mode
        a_gain_decision = env.gain_decision
    state.mode = gain_mode
    # The legacy Gain map reads the H3 growth slope; the default compression
    # path never acquires it. Measure at first demand, never before.
    if gain_mode == "map" and env.obs is not None and env.obs.growth is None:
        obs_eff = ensure_growth_measurement(env.obs, a_req, env.nam_rate, env.work, env.nam_core)
    else:
        obs_eff = env.obs
    if gain_mode == "h3":
        decide(decisions.validate_h3_mode, table_label=a_req.table, drive=a_req.drive,
                record_supplied=a_req.record_json is not None, law_present=gain_law is not None,
                flat_rows_present=table.get("gain_flat") is not None, table_ds=table["ds"],
                law_ds=(gain_law or {}).get("ds"), law_rungs=table.get("gain_law_rungs"))
    if gain_mode == "compression":
        decide(decisions.validate_compression_mode, drive=a_req.drive,
                record_supplied=a_req.record_json is not None)
    decide(decisions.validate_fixed_gain, a_req.fixed_gain, gain_mode,
            a_req.record_json is not None)

    op_cell_requested = env.req.cell
    op_cell_reason = env.cell_reason_initial
    forced_local = False

    # The automatic chain resolves here, per attempt and per rung, over the typed
    # observations; `want_record=False` leaves the composition to the attempt so
    # every decision and every measurement happens exactly once. The planner is
    # invoked only for the strategies it decides (compression, and the H3 retry of
    # an automatic request): a map/flat attempt would discard its OperatingPoint,
    # so re-planning there would be a second decision of the same kind (task 12a).
    op = None
    if (env.req.gain in (None, "auto") and a_req.record_json is None
            and gain_mode in ("compression", "h3")):
        try:
            op = decisions.plan_automatic(
                decisions.AutomaticRequest(
                    metadata_gain=env.meta.get("gain"), gear_type=env.meta.get("gear_type"),
                    drive=a_req.drive, fixed_gain=a_req.fixed_gain,
                    requested_cell=(spec.cell or env.req.cell) or "auto",
                    clean_ds=spec.clean_ds or env.req.clean_ds,
                    legacy_auto_fallback=spec.legacy_chain),
                a_cal, obs_eff,
                cab_decision=env.cab_decision,
                cab_add=rows.cab_add, want_record=False)
        except decisions.PlanError as exc:
            raise GainUnavailable(exc.code, str(exc)) from exc
        except decisions.DecisionsError as exc:
            # sites whose old behaviour was a terminal refusal stay terminal
            raise Refusal(str(exc)) from exc
    if a_req.record_json is not None:
        compose_supplied_record(scratch, a_req, law_block_local, env.supplied_record, emit=emit)
    elif gain_mode == "compression":
        compose_compression_attempt(env, rows, scratch, a_req=a_req, cell_mode=cell_mode,
                                   gain_law=gain_law, p_nam=env.p_nam, req=env.req, spec=spec,
                                   state=state, obs=obs_eff, op=op, emit=emit)
    elif gain_mode == "h3":
        compose_h3_law_attempt(env, rows, scratch, a_req=a_req, cell_mode=cell_mode,
                               gain_law=gain_law, measured=measured, p_nam=env.p_nam, rail=env.rail,
                               req=env.req, spec=spec, obs=obs_eff, op=op, emit=emit)
    else:
        compose_fixed_map_base_attempts(env, rows, scratch, a_req=a_req,
                                       gain_mode=gain_mode, law_block_local=law_block_local,
                                       p_nam=env.p_nam, req=env.req, state=state, obs=obs_eff, emit=emit)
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
            record, gain_mode=gain_mode, a_req=a_req, fine_spec=env.fine_spec,
            p_nam_fine=env.p_nam_fine, p_flat_fine_target=p_flat_fine_target,
            cab_row=rows.cab_row, cab_add_fine=rows.cab_add_fine, table=table, emit=emit)
        emit(f"S3 composed  bin0=0  min {min(record[1:]):+.2f}  max {max(record[1:]):+.2f} dB "
              f"(band power, offset {float(table['level_offset_db']):+.1f}, shelf "
              f"{float(table.get('shelf_db', 0.0)):+.2f}, "
              + (f"cabinet {a_req.cab}: {CAB_SPLIT}" if rows.cab_row else "cabinet off") + ")")
        # ---- guards: characteristic coverage + composed record + class ------------
        a_measured = nam_metrics(env.paths["nam_out"], env.paths["probe_out"], env.nam_rate, table)
        a_guards = guard_values(env.h_nam, record, table)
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
                write_refusal(env.out, env.json_path, env.prov_path, a_req, env.rail, a_guard_reasons,
                              a_guards, a_measured, reason="guards", cab=env.cab_prov,
                              drive=env.drive_prov)
                raise RefusedSilently(" | ".join(a_guard_reasons))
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
        a_guards = env.s0_guards
        a_guard_reasons = env.s0_guard_reasons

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
