#!/usr/bin/env python3
"""Report formatting: the decisions rows, the refusal payload and the trace table.

The contract this module holds to:

* **The decision functions own rules and outcomes.** The formatter here may
  choose labels, precision and units, but it never reruns a threshold
  comparison to infer a winner: rail verdicts come from `rail.railed`, cell
  order/attempts from the task-06 decision bundle, score advice from its
  stored flags. Exact numeric values live in the typed records; this module
  only shapes them for JSON and stdout.
* **The same ordered events are shared between JSON and verbose output**:
  `build_trace` returns the rows that go into provenance `decisions`, and
  `--verbose` prints exactly those rows.
* Row keys stay `(group, metric, value, rule, decision)`. Existing JSON keys,
  output names, text provenance and exit codes are preserved; structured data
  for the requested mode, attempted paths, selected mode and fallback reasons
  is added where it was missing (`operating_point_dict`).
* **Nothing is fabricated on skipped paths**: a row appears only when its
  observation exists. A score that was not measured is "unavailable", never a
  low score; a cell that was chosen explicitly has no cascade attempts.

The report layer owns the rendered trace; the contradictions that lived in the CLI are
fixed here: the actual ordered attempts render instead of an inferred
"no gate / clean first"; the rail rule states the signed pre-registered rule
instead of the invented slope/|delta| ones; passing is "passed", not
"linear"). The root keeps calling these names.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import validation


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_refusal(out: Path, json_path: Path, prov_path: Path, req, rail, reasons,
                  guards=None, measured=None, reason=None, cab=None, drive=None,
                  extra=None) -> None:
    """Record a refusal so the reason survives the exit status (rail and/or guards)."""
    rail_railed = bool(rail and rail.get("railed"))
    payload = {
        "tool": "nam_to_krig",
        "schema": "nam-krig-build/2",
        "status": "refused",
        "reason": reason or ("railed source" if rail_railed else "guards"),
        "reasons": list(reasons),
        "rail": rail,
        "rail_railed": rail_railed,
        "guards": guards,
        "measured": measured,
        "cab": cab,
        "drive": drive,
        "nam": ({"path": str(req.nam), "sha256": sha256_file(req.nam)}
                if Path(req.nam).is_file() else None),
        "di": ({"path": str(req.di), "sha256": sha256_file(req.di)}
               if Path(req.di).is_file() else None),
        "rate": req.rate,
        "output": str(out),
    }
    if extra:
        payload.update(extra)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    if not rail:
        rail_line = "rail=skipped"
    else:
        rail_line = (f"rail=refused rail_railed={'true' if rail_railed else 'false'} "
                     f"delta={rail.get('delta_db')} slope={rail.get('slope_db_per_db')}")
    cab_line = f" cab={cab.get('mode')} row={cab.get('row', {}).get('id')} " if cab else ""
    prov_path.write_text(
        f"nam_to_krig: REFUSED nam={payload['nam']['sha256'] if payload['nam'] else '?'} "
        f"rate={req.rate} {rail_line}{cab_line}reasons={' | '.join(reasons)} "
        f"out={Path(out).name}\n")


def print_trace(rows: list[dict]) -> None:
    """`--verbose`: the metrics table — exactly the rows JSON `decisions` carries."""
    print("\nmetrics (--verbose) — what the build decided on and what it did")
    print(f"  {'group':7s} {'metric':18s} {'value':44s} {'rule':40s} decision")
    for r in rows:
        print(f"  {r['group']:7s} {r['metric']:18s} {r['value']:44s} {r['rule']:40s} "
              f"{r['decision']}")


def operating_point_dict(operating_point, *, requested_gain_mode: str | None = None,
                         fallback_reason: str | None = None) -> dict | None:
    """Serializable form of the task-06 decision bundle for provenance.

    Structured data that was missing before: the requested mode, the ordered
    candidate attempts (including rejected ones and the switch), the selected
    mode and the fallback reason. Typed values stay exact; only shaping
    happens here. `None` on a skipped path means "did not happen" — it is
    never filled with a fabricated observation.
    """
    if operating_point is None:
        return None
    cab = operating_point.cab
    cell = operating_point.cell
    sw = operating_point.cell_switch
    knee = operating_point.knee
    return {
        "requested_gain_mode": requested_gain_mode,
        "effective_gain_mode": (operating_point.gain_mode.effective
                                if operating_point.gain_mode else None),
        "fallback_reason": fallback_reason,
        "cab": ({
            "requested": cab.requested, "effective": cab.effective,
            "chosen": cab.chosen, "measured_class": cab.measured_class,
            "hf_ratio_db": cab.hf_ratio_db, "residual_db": cab.residual_db,
            "threshold_db": cab.threshold_db, "model_gain": cab.model_gain,
            "gear_type": cab.gear_type, "why": cab.why, "codes": list(cab.codes),
        } if cab is not None else None),
        "cell": ({
            "mode": cell.mode, "order": list(cell.order), "chosen": cell.chosen,
            "fallback": cell.fallback, "reason": cell.reason,
            "gate_threshold_dbc": cell.gate_threshold_dbc,
            "gate_level_dbfs": cell.gate_level_dbfs, "h3_play_dbc": cell.h3_play_dbc,
            "attempts": [{"candidate": a.candidate, "ok": a.ok, "reason": a.reason,
                          "gain": a.gain, "clamped_at": a.clamped_at,
                          "shortfall_dbc": a.shortfall_dbc} for a in cell.attempts],
        } if cell is not None else None),
        "cell_switch": ({"applies": sw.applies, "new_cell": sw.new_cell,
                         "reason": sw.reason, "why": sw.why} if sw is not None else None),
        "knee": ({"knee_dbfs": knee.knee_dbfs, "raw_gain": knee.raw_gain,
                  "knee_available": knee.knee_available} if knee is not None else None),
        "raw_gain": operating_point.raw_gain,
        "applied_gain": operating_point.applied_gain,
        "clamped_at": operating_point.clamped_at,
        "cell_requested": operating_point.cell_requested,
        "cell_reason": operating_point.cell_reason,
    }


def build_trace(report: dict, *, operating_point=None) -> list[dict]:
    """Every metric the build decided on, and what it did with it.

    The rows are the shared ordered events: they are written to provenance
    `decisions` and printed verbatim by `--verbose`. Verdicts are read from
    the decision results and stored flags — no threshold is recomputed here.
    """
    rows: list[dict] = []

    def add(group: str, metric: str, value: str, rule: str, decision: str) -> None:
        rows.append({"group": group, "metric": metric, "value": value, "rule": rule,
                     "decision": decision})

    # --- cabinet: measured classification vs the effective path ------
    op_cab = getattr(operating_point, "cab", None)
    if op_cab is not None:
        if op_cab.measured_class is not None or op_cab.legacy_class is not None:
            cls_value = (f"{op_cab.measured_class} (residual {op_cab.residual_db:+.2f} dB)"
                         if op_cab.residual_db is not None
                         else (op_cab.measured_class or op_cab.legacy_class))
            add("cab", "class", cls_value,
                "5-10 k / 1-3 k ratio vs the gain trend; gear_type: amp is a hard override",
                f"effective {op_cab.effective}")
        else:
            # explicit --cab on/off/flat: no classification applies (captured at selection)
            add("cab", "mode", op_cab.requested,
                "explicit --cab; the measured class does not apply",
                f"effective {op_cab.effective}")
        if op_cab.why:
            add("cab", "override", op_cab.chosen,
                "the measured class was overridden or its asset is missing", op_cab.why)

    # --- rail: the pre-registered signed rule; slope is descriptive ------------
    rail_report = report.get("rail") or {}
    rail = rail_report.get("values") or {}
    if rail:
        add("rail", "slope", f"{rail.get('slope_db_per_db', float('nan')):+.3f} dB/dB",
            "descriptive only — not part of the railed rule", "observed")
        thr = rail.get("threshold_db")
        delta_decision = ("railed (forced past --strict-rail)"
                          if rail_report.get("overridden")
                          else "railed" if rail.get("railed") else "passed")
        add("rail", "delta", f"{rail.get('delta_db', float('nan')):+.2f} dB for a "
            f"{rail.get('drop_db', 6):.0f} dB input cut",
            (f"railed when signed delta > {-abs(float(thr)):+.2f} dB "
             f"(threshold {float(thr):.1f} dB)" if thr is not None
             else "railed when the signed output delta misses the cut threshold"),
            # a passing source may still be compressed: say what was measured
            delta_decision)

    g = report.get("gain") or {}
    op_cell = getattr(operating_point, "cell", None)
    gate = g.get("class_gate")
    gate = gate if isinstance(gate, dict) else {}
    if op_cell is not None:
        # The actual ordered attempts, rejected candidates included.
        h3 = op_cell.h3_play_dbc
        thr = op_cell.gate_threshold_dbc
        add("class", "H3@playing", f"{h3:+.2f} dBc" if h3 is not None else "unavailable",
            (f"gate {thr:+.1f} dBc at {op_cell.gate_level_dbfs:+.0f} dBFS"
             if thr is not None and h3 is not None
             else ("no compiled gate" if thr is None else "playing level unmeasurable")),
            "high first" if op_cell.order[0] == "high" else "clean first")
        for i, att in enumerate(op_cell.attempts):
            step = f"cascade step {i + 1} of {len(op_cell.order)}"
            if att.ok:
                add("cell", f"attempt {att.candidate}",
                    f"Gain {att.gain}" + (f" clamped at {att.clamped_at}" if att.clamped_at else ""),
                    step, "resolved")
            else:
                add("cell", f"attempt {att.candidate}",
                    att.detail or att.reason or "rejected",
                    f"{step}; code {att.reason}", "rejected")
        op_sw = getattr(operating_point, "cell_switch", None)
        if op_sw is not None and op_sw.applies:
            add("cell", "switch", f"clean -> {op_sw.new_cell}",
                op_sw.why or op_sw.reason or "post-check", "applied")
    elif g.get("h3_playing_level") is not None or gate:
        # No cascade ran (an explicit cell, or a mode without one): render the
        # stored facts, never an inferred order.
        h3 = g.get("h3_playing_level")
        thr = gate.get("threshold_dbc")
        decision = ("bypassed (clean cell)" if g.get("cell") == "clean"
                    else "passed" if g.get("class_ok") is True else "not applied")
        add("class", "H3@playing",
            f"{float(h3):+.2f} dBc" if h3 is not None else "unavailable",
            (f"gate {float(thr):+.1f} dBc" if thr is not None else "no gate"), decision)

    if g:
        op_cell_reason = getattr(operating_point, "cell_reason", None)
        if op_cell is not None:
            cell_rule = ("auto cascade resolved" if not op_cell.fallback
                         else "auto: neither candidate viable -> default high")
        elif op_cell_reason == "retry":
            cell_rule = (f"selected by a bounded retry attempt inside this conversion "
                         f"({g.get('cell')} cell)")
        elif op_cell_reason == "clean-needs-law":
            cell_rule = (f"auto resolved to {g.get('cell')}: the clean cell needs "
                         f"the per-NAM Gain law")
        elif op_cell_reason == "none":
            cell_rule = "no cell composition on this path (supplied record)"
        elif op_cell_reason == "explicit":
            cell_rule = "explicit --cell selection"
        else:
            cell_rule = f"auto -> {g.get('cell')}"
        add("cell", "cell", f"{g.get('cell')} ({g.get('mode')})", cell_rule,
            ("n/a (supplied record)" if op_cell_reason == "none"
             else f"clamped at {g.get('clamped_at')}" if g.get("clamped_at")
             else "resolved"))
        add("gain", "Gain", str(g.get("value")),
            ("law A^-1(target) + fixed point" if g.get("mode") == "h3"
             else "H3 growth slope map" if g.get("mode") == "map"
             else "220 Hz compression knee straight line" if g.get("mode") == "compression"
             else ("user-pinned Gain (--fixed-gain)"
                   if g.get("record_policy") == "per_gain_fixed"
                   else "calibrated base cell Gain")),
            g.get("mode", "?"))
        if g.get("mode") == "compression":
            op_knee = getattr(operating_point, "knee", None)
            if op_knee is not None:
                add("gain", "knee (swell)",
                    (f"{op_knee.knee_dbfs:+.3f} dBFS" if op_knee.knee_available
                     else "no knee — the sweep never crossed slope 0.5"),
                    "input level where dL_fund/dL_in falls to 0.5; no knee -> intercept, before any clamp",
                    f"raw Gain {op_knee.raw_gain}")
                add("gain", "Gain from knee",
                    f"raw {operating_point.raw_gain} -> applied {operating_point.applied_gain}",
                    f"round({op_knee.slope:g} * -knee + {op_knee.intercept:g})",
                    (f"clamped at {operating_point.clamped_at}"
                     if operating_point.clamped_at else "within the selected cell"))
        if g.get("h3_slope_db_per_db") is not None:
            add("gain", "H3 growth slope", f"{float(g['h3_slope_db_per_db']):+.3f} dB/dB",
                "Gain map node", f"Gain {g.get('value')}")
        if g.get("predicted_residual_dbc") is not None:
            add("gain", "law residual", f"{float(g['predicted_residual_dbc']):+.2f} dBc",
                "predicted delivered H3 vs target", "kept")
        if g.get("offset_db") is not None:
            add("gain", "record-Gain offset", f"{float(g['offset_db']):+.2f} dB",
                "per-Gain flat level", "kept")
        # The two small-signal gains are different measurements; label them.
        comp_ss = (g.get("compression") or {}).get("small_signal_gain_db")
        if comp_ss is not None:
            add("gain", "ss gain (swell)", f"{float(comp_ss):+.2f} dB",
                "220 Hz stepped-swell reference level — the knee's input, not the probe",
                "sweep")

    correction = report.get("drive_correction")
    if correction:
        add("drive", "correction", correction["route"],
            correction.get("reason") or "stock knee minus source knee at 440/880/1760 Hz",
            correction["status"])
        if correction["applied"]:
            protection = correction["protection"]
            add("drive", "record peak", f"{protection['peak_db']:.4f} dB",
                "cut above 26 dB, up to 6 dB makeup",
                f"AMP {protection['amp_after']}, Rig {protection['rig_after']}")
    dense = report.get("dense_drive")
    if dense:
        add("drive", "dense drive", dense.get("route") or "cab_on",
            dense.get("reason") or "40 measured dense NAM knees; support-gated prediction",
            dense.get("status") or "skipped")
        if dense.get("status") == "applied":
            protection = dense.get("protection") or {}
            stock = protection.get("stock") or {}
            candidate = protection.get("candidate") or {}
            add("drive", "dense record peak",
                f"stock {stock.get('peak_db')} dB / candidate {candidate.get('peak_db')} dB",
                "no protection cut; limit 26 dB, ceiling +42 dB",
                f"route {dense.get('route')}")
    rec = report.get("record") or {}
    if rec:
        supplied = rec.get("source") == "supplied"
        add("record", "range", f"{rec.get('min_db', 0):+.2f} .. {rec.get('max_db', 0):+.2f} dB "
            f"(mean {rec.get('mean_db', 0):+.2f})",
            ("--record-json record; S1-S3 skipped, nothing composed" if supplied
             else "band power p_nam - p_flat"),
            "supplied" if supplied else "composed")
        if (report.get("record_eq") or {}).get("points"):
            eq = report["record_eq"]
            add("record", "static EQ", f"{eq['min_db']:+.2f} .. {eq['max_db']:+.2f} dB "
                f"(mean removed {eq['mean_removed_db']:+.2f})", "--record-eq-json", "applied")
    fit = report.get("record_fit") or {}
    if fit.get("shift_db"):
        if fit.get("volume_saturated"):
            dec = (f"range shift {fit['shift_db']:+.2f} dB, Volume compensation "
                   f"{fit.get('volume_applied'):+d} applied of {fit['volume_units']:+d} "
                   f"requested (saturated at the 14-bit rail)")
        else:
            dec = (f"range shift {fit['shift_db']:+.2f} dB, Volume compensation "
                   f"{fit['volume_units']:+d}")
        add("fit", "record max", f"{fit.get('before_max_db', float('nan')):+.2f} dB",
            "window +42 dB", dec)
    guards_report = report.get("guards") or {}
    guards = guards_report.get("values") or {}
    if guards:
        lim = guards_report.get("thresholds") or {}
        # the policy module owns the comparisons; the formatter renders states
        states = validation.guard_states(guards, lim)
        overridden = bool(guards_report.get("overridden"))

        def _gdec(state):
            if state == "skipped":
                return "skipped (not measured)"
            if state == "exceeded":
                return "forced past (--force)" if overridden else "advisory (warning only)"
            return "within limits"

        def _num(value, fmt):
            return fmt.format(float(value)) if value is not None else "not measured"

        add("guards", "model d", _num(guards.get("model_d_db"), "{:+.2f} dB"),
            f"limit {lim.get('model_transfer_d_max_db', 6):.1f}",
            _gdec(states["model_d"]))
        mean_state, dist_state = states["mean_shift"], states["rms_dist"]
        combined = ("exceeded" if "exceeded" in (mean_state, dist_state)
                    else "skipped" if "skipped" in (mean_state, dist_state) else "within")
        add("guards", "stock record mean/rms" if guards_report.get("scope") else "record mean/rms",
            f"{_num(guards.get('record_mean_shift_db'), '{:+.2f}')} / "
            f"{_num(guards.get('record_rms_dist_db'), '{:.2f}')} dB",
            f"limits {lim.get('record_mean_shift_max_db', 4):.1f} / "
            f"{lim.get('record_rms_dist_max_db', 8):.1f}", _gdec(combined))
        if guards_report.get("envelope_warning"):
            model = guards_report.get("calibration_model") or {}
            name = model.get("name") if isinstance(model, dict) else None
            add("guards", "envelope", f"outside the {name or 'calibrated'} envelope",
                "warning by default", "warned")
    meas = report.get("measured") or {}
    if meas.get("ss_gain_db") is not None:
        add("class", "ss gain (probe)", f"{float(meas['ss_gain_db']):+.2f} dB",
            "probe render at the cell's flat level — not the swell's small-signal gain",
            "measured")
    far = report.get("far_score") or {}
    if far:
        if far.get("score") is not None:
            add("score", "far-build", f"{float(far['score']):.3f}",
                f"cut {float(far['cut']):.2f} (AUC {float(far['auc']):.2f} LOO)",
                ("above cut (advised)" if far.get("far_advised")
                 else "reported; advice suppressed (cab-on scores uncalibrated)"
                 if far.get("cab_on_uncalibrated") else "below cut (not advised)"))
        else:
            # an unavailable score is not a low one; do not attribute a cause
            add("score", "far-build", "unavailable",
                "the score was not computed for this build; unavailable != low",
                "not scored")
    hot = report.get("hot_clean") or {}
    if hot.get("applied"):
        add("switch", "hot row", f"score {float(hot['score']):.2f} >= {float(hot['cut']):.2f}",
            "clean cell -> hot knee row", f"applied (ds {hot.get('row_ds')})")
    ver = report.get("verify") or {}
    if ver.get("worst_bin_rms_db") is not None:
        add("verify", "read-back", f"worst bin {float(ver['worst_bin_rms_db']):.4f} dB",
            "refusal if 0x21 rms > 0.05", "encoded")
    return rows
