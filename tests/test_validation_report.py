"""Tests for task 07: validation policy move + report formatting contract.

Fixture-independent by construction: the trace/formatter tests build synthetic
report dicts and task-06 decision bundles, so they need no renderer, NAM or
table. The rail rule is pinned at non-default thresholds with concrete
reference values; the contradictions that motivated this task are regression-tested
here (actual ordered attempts instead of an inferred "no gate / clean first";
"passed" instead of "linear"; no-knee policy explicit; unavailable score not a
low one). One fixture-backed test checks verbose on/off emits identical rigs.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from nam2krig import calibration

from nam2krig import decisions, report, validation
from nam2krig.measurements import HFRatio
from nam2krig.nam_source_check import decide as rail_decide

NAM = ROOT / "fixtures" / "Mesa 1.nam"
DI = ROOT / "fixtures" / "di441.wav"
PROBE = ROOT / "fixtures" / "probe.wav"


def _gain_prov(**over):
    base = {"mode": "compression", "cell": "high", "value": 9818, "raw_gain": 9818,
            "clamped_at": None, "h3_playing_level": None}
    base.update(over)
    return base


def _rail(values, status="ok"):
    return {"values": values, "status": status}


class RailRuleTest(unittest.TestCase):
    """The pre-registered signed rule, at the reference values below and a custom
    threshold. Slope stays descriptive; verdict never consults it."""

    def test_the_reference_numbers_at_a_1_db_threshold(self):
        self.assertFalse(rail_decide(-1.42, 6.0, 1.0)["railed"])   # passed
        self.assertFalse(rail_decide(-1.00, 6.0, 1.0)["railed"])   # at the threshold: passed
        self.assertTrue(rail_decide(-0.99, 6.0, 1.0)["railed"])    # above it: railed

    def test_a_non_default_threshold_moves_the_boundary(self):
        self.assertTrue(rail_decide(-1.5, 6.0, 2.0)["railed"])     # -1.5 > -2.0
        self.assertFalse(rail_decide(-2.0, 6.0, 2.0)["railed"])    # at it: passed
        self.assertFalse(rail_decide(-2.5, 6.0, 2.0)["railed"])

    def test_the_threshold_is_absolute_and_the_slope_descriptive(self):
        d = rail_decide(-1.42, 6.0, -1.0)        # a negative threshold behaves like +1
        self.assertFalse(d["railed"])
        self.assertAlmostEqual(d["slope_db_per_db"], -1.42 / -6.0, places=6)
        # slope is returned for description only; the verdict above did not use it


class TraceRailTest(unittest.TestCase):
    def test_passing_says_passed_and_states_the_signed_rule(self):
        rows = report.build_trace({"rail": _rail(
            {"delta_db": -1.42, "drop_db": 6.0, "slope_db_per_db": 0.236,
             "threshold_db": 1.0, "railed": False})})
        delta = next(r for r in rows if r["metric"] == "delta")
        self.assertEqual(delta["decision"], "passed")
        self.assertIn("signed delta > -1.00 dB", delta["rule"])
        slope = next(r for r in rows if r["metric"] == "slope")
        self.assertIn("descriptive only", slope["rule"])
        self.assertNotIn("linear", str(rows))
        self.assertNotIn("0.7", str(rows))

    def test_a_custom_threshold_renders_its_own_number(self):
        rows = report.build_trace({"rail": _rail(
            {"delta_db": -1.5, "drop_db": 6.0, "slope_db_per_db": 0.25,
             "threshold_db": 2.0, "railed": True})})
        delta = next(r for r in rows if r["metric"] == "delta")
        self.assertEqual(delta["decision"], "railed")
        self.assertIn("-2.00 dB", delta["rule"])

    def test_a_skipped_rail_renders_nothing(self):
        rows = report.build_trace({"rail": None})
        self.assertEqual([r for r in rows if r["group"] == "rail"], [])


def _op(*, cell=None, switch=None, knee=None, cab=None, mode="compression",
        raw=None, applied=None, clamped=None, cell_requested=None, cell_reason=None):
    gain_mode = decisions.GainDecision(requested="auto", effective=mode) \
        if mode is not None else None
    return decisions.OperatingPoint(cab=cab, gain_mode=gain_mode, cell=cell,
                                    cell_switch=switch, knee=knee, raw_gain=raw,
                                    applied_gain=applied, clamped_at=clamped,
                                    cell_requested=cell_requested,
                                    cell_reason=cell_reason)


def _cell_dec(order=("high", "clean"), chosen="high", attempts=(), fallback=False,
              thr=-6.5, level=-30.0, play=5.443):
    return decisions.CellDecision(mode="compression", order=tuple(order), chosen=chosen,
                                  attempts=tuple(attempts), fallback=fallback,
                                  gate_threshold_dbc=thr, gate_level_dbfs=level,
                                  h3_play_dbc=play)


class TraceCascadeTest(unittest.TestCase):
    """The trace renders the actual ordered attempts from task 06 — rejected
    candidates and switches included — and never infers an order."""

    def test_mesa_auto_renders_the_real_high_first_attempt(self):
        op = _op(cell=_cell_dec(attempts=[
            decisions.CellAttempt(candidate="high", ok=True, gain=11965)]))
        rows = report.build_trace({"gain": _gain_prov()}, operating_point=op)
        h3row = next(r for r in rows if r["metric"] == "H3@playing")
        self.assertEqual(h3row["decision"], "high first")
        self.assertIn("gate -6.5 dBc", h3row["rule"])
        attempt = next(r for r in rows if r["metric"] == "attempt high")
        self.assertIn("Gain 11965", attempt["value"])
        self.assertEqual(attempt["decision"], "resolved")
        # the contradiction is gone: no invented "no gate" / "clean first"
        self.assertNotIn("no gate", str(rows))
        self.assertNotIn("clean first", str(rows))

    def test_a_failed_candidate_is_rendered_with_its_code(self):
        op = _op(cell=_cell_dec(attempts=[
            decisions.CellAttempt(candidate="clean", ok=False,
                                  reason="clean-clamps-at-max",
                                  detail="clean cell: clamps at its max Gain (8000) — the "
                                         "source is out of its reach",
                                  gain=8000, clamped_at="max"),
            decisions.CellAttempt(candidate="high", ok=True, gain=11965)]))
        rows = report.build_trace({"gain": _gain_prov()}, operating_point=op)
        rejected = next(r for r in rows if r["metric"] == "attempt clean")
        self.assertEqual(rejected["decision"], "rejected")
        self.assertIn("clean-clamps-at-max", rejected["rule"])
        self.assertIn("out of its reach", rejected["value"])
        self.assertEqual(next(r for r in rows if r["metric"] == "attempt high")["decision"],
                         "resolved")

    def test_a_switched_cell_renders_the_switch(self):
        op = _op(cell=_cell_dec(order=("clean", "high"), chosen="high", attempts=[
            decisions.CellAttempt(candidate="clean", ok=True, gain=8000, clamped_at="max"),
            decisions.CellAttempt(candidate="high", ok=True, gain=11965)]),
            switch=decisions.CellSwitch(applies=True, new_cell="high",
                                        reason="clean-clamps-at-max",
                                        why="clean cell would clamp at max"))
        rows = report.build_trace({"gain": _gain_prov()}, operating_point=op)
        sw = next(r for r in rows if r["metric"] == "switch")
        self.assertEqual(sw["value"], "clean -> high")
        self.assertIn("clamp at max", sw["rule"])
        self.assertEqual(sw["decision"], "applied")

    def test_a_forced_clean_cell_has_no_fabricated_attempts(self):
        # explicit --cell clean: no cascade ran, the playing level was not measured
        op = _op(cell=None, mode="compression", cell_requested="clean",
                 cell_reason="explicit")
        rows = report.build_trace(
            {"gain": _gain_prov(cell="clean", value=8000, clamped_at="max",
                                class_gate={"threshold_dbc": -6.5})},
            operating_point=op)
        self.assertEqual([r for r in rows if r["metric"].startswith("attempt")], [])
        h3row = next(r for r in rows if r["metric"] == "H3@playing")
        self.assertEqual(h3row["value"], "unavailable")
        self.assertEqual(h3row["decision"], "bypassed (clean cell)")
        cellrow = next(r for r in rows if r["metric"] == "cell")
        self.assertIn("explicit", cellrow["rule"])

    def test_the_compression_fallback_says_so(self):
        op = _op(cell=_cell_dec(order=("clean", "high"), chosen="high", fallback=True,
                                attempts=[decisions.CellAttempt(candidate="clean", ok=False,
                                                                reason="no-clean-cell-or-playing-h3")]))
        rows = report.build_trace({"gain": _gain_prov(value=4000, clamped_at="min")},
                                  operating_point=op)
        cellrow = next(r for r in rows if r["metric"] == "cell")
        self.assertIn("neither candidate viable", cellrow["rule"])


class TraceKneeTest(unittest.TestCase):
    def _knee_rows(self, knee, raw=9818, applied=9818, clamped=None):
        op = _op(knee=knee, raw=raw, applied=applied, clamped=clamped)
        return [r for r in report.build_trace({"gain": _gain_prov(value=applied)},
                                              operating_point=op)
                if r["metric"].startswith(("knee", "Gain from"))]

    def test_the_measured_knee_shows_dbfs_formula_and_gains(self):
        rows = self._knee_rows(decisions.KneeGain(knee_dbfs=-50.581, raw_gain=9818,
                                                  knee_available=True))
        knee = next(r for r in rows if r["metric"].startswith("knee"))
        self.assertEqual(knee["value"], "-50.581 dBFS")
        formula = next(r for r in rows if r["metric"] == "Gain from knee")
        self.assertIn("round(179.55 * -knee + 736)", formula["rule"])
        self.assertIn("raw 9818 -> applied 9818", formula["value"])
        self.assertEqual(formula["decision"], "within the selected cell")

    def test_the_no_knee_policy_is_explicit(self):
        # a completed sweep that never crossed slope 0.5: intercept before clamping
        rows = self._knee_rows(decisions.KneeGain(knee_dbfs=None, raw_gain=736,
                                                  knee_available=False),
                               raw=736, applied=4000, clamped="min")
        knee = next(r for r in rows if r["metric"].startswith("knee"))
        self.assertIn("no knee", knee["value"])
        self.assertIn("intercept", knee["rule"])
        formula = next(r for r in rows if r["metric"] == "Gain from knee")
        self.assertIn("raw 736 -> applied 4000", formula["value"])
        self.assertEqual(formula["decision"], "clamped at min")

    def test_a_skipped_swell_fabricates_nothing(self):
        # the plan refuses a skipped stage; if one ever reached the report it
        # must render as absent, not as 736
        rows = report.build_trace({"gain": _gain_prov()}, operating_point=_op())
        self.assertEqual([r for r in rows if r["metric"].startswith("knee")], [])


class TraceScoreTest(unittest.TestCase):
    def _row(self, far):
        rows = report.build_trace({"far_score": far})
        return next(r for r in rows if r["metric"] == "far-build")

    def test_unavailable_is_not_low(self):
        row = self._row({"score": None, "cut": 0.7, "auc": 0.9, "far_advised": False})
        self.assertEqual(row["value"], "unavailable")
        self.assertEqual(row["decision"], "not scored")

    def test_a_low_score_is_not_unavailable(self):
        row = self._row({"score": 0.31, "cut": 0.7, "auc": 0.9, "far_advised": False,
                         "cab_on_uncalibrated": False})
        self.assertEqual(row["decision"], "below cut (not advised)")

    def test_cab_on_advice_suppression_is_distinct_from_a_low_score(self):
        row = self._row({"score": 0.95, "cut": 0.7, "auc": 0.9, "far_advised": False,
                         "cab_on_uncalibrated": True})
        self.assertIn("uncalibrated", row["decision"])

    def test_an_advised_score(self):
        row = self._row({"score": 0.95, "cut": 0.7, "auc": 0.9, "far_advised": True})
        self.assertEqual(row["decision"], "above cut (advised)")


class TraceSmallSignalTest(unittest.TestCase):
    def test_the_swell_and_probe_gains_are_labelled_apart(self):
        rows = report.build_trace({
            "gain": _gain_prov(compression={"small_signal_gain_db": 17.05}),
            "measured": {"ss_gain_db": -0.6}})
        swell = next(r for r in rows if r["metric"] == "ss gain (swell)")
        probe = next(r for r in rows if r["metric"] == "ss gain (probe)")
        self.assertEqual(swell["value"], "+17.05 dB")
        self.assertIn("not the probe", swell["rule"])
        self.assertEqual(probe["value"], "-0.60 dB")
        self.assertIn("not the swell", probe["rule"])


class TraceSkippedPathTest(unittest.TestCase):
    def test_a_record_json_style_plan_renders_only_what_ran(self):
        # supplied record: cab decision + flat mode, no rail/measurements/cascade
        cab = decisions.decide_cabinet("auto", record_supplied=True)
        op = _op(cab=cab, cell=None, mode="flat")
        rows = report.build_trace(
            {"gain": _gain_prov(mode="flat", cell="high", value=12000)}, operating_point=op)
        groups = {r["group"] for r in rows}
        self.assertIn("cab", groups)          # from the real decision bundle
        self.assertNotIn("rail", groups)      # skipped: nothing rendered
        # no cascade ran: no attempt rows, and nothing fabricated to replace them
        self.assertEqual([r for r in rows if r["metric"].startswith("attempt")], [])
        self.assertEqual(cab.effective, "off")


class OperatingPointDictTest(unittest.TestCase):
    def test_the_structured_summary_carries_modes_attempts_and_reasons(self):
        op = _op(
            cell=_cell_dec(attempts=[decisions.CellAttempt(candidate="high", ok=True,
                                                           gain=11965)]),
            knee=decisions.KneeGain(knee_dbfs=-50.581, raw_gain=9818, knee_available=True),
            cab=decisions.decide_cabinet("auto", metadata_gain=0.797,
                                         hf=HFRatio(ratio_db=-25.0, reason=None)),
            raw=9818, applied=9818)
        out = report.operating_point_dict(op, requested_gain_mode="auto",
                                          fallback_reason=None)
        self.assertEqual(out["requested_gain_mode"], "auto")
        self.assertEqual(out["effective_gain_mode"], "compression")
        self.assertEqual(out["cell"]["order"], ["high", "clean"])
        self.assertEqual(out["cell"]["attempts"][0]["candidate"], "high")
        self.assertEqual(out["knee"]["raw_gain"], 9818)
        self.assertTrue(out["knee"]["knee_available"])
        self.assertEqual(out["cab"]["effective"], "off")   # no default preset -> fallback

    def test_skipped_fields_stay_null(self):
        op = _op(cell=None, mode="flat")
        out = report.operating_point_dict(op, requested_gain_mode="auto")
        self.assertIsNone(out["cell"])
        self.assertIsNone(out["knee"])
        self.assertIsNone(out["cell_switch"])
        self.assertIsNone(report.operating_point_dict(None))


class VerboseJsonSharedEventsTest(unittest.TestCase):
    def test_print_trace_emits_exactly_the_json_rows(self):
        op = _op(cell=_cell_dec(attempts=[
            decisions.CellAttempt(candidate="high", ok=True, gain=11965)]))
        rep = {"gain": _gain_prov(),
               "rail": _rail({"delta_db": -1.42, "drop_db": 6.0, "slope_db_per_db": 0.236,
                              "threshold_db": 1.0, "railed": False})}
        rows = report.build_trace(rep, operating_point=op)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            report.print_trace(rows)
        printed = [line for line in buf.getvalue().splitlines()
                   if line.startswith("  ") and len(line) > 3 and line[2:9].strip() != "group"]
        expected = [f"  {r['group']:7s} {r['metric']:18s} {r['value']:44s} "
                    f"{r['rule']:40s} {r['decision']}" for r in rows]
        self.assertEqual(printed, expected)


class ValidationMoveTest(unittest.TestCase):
    def test_the_moved_policy_lives_in_validation_and_not_in_the_cli(self):
        # task 09: the guard/class policy is owned by `nam2krig.validation`; the CLI
        # neither re-implements nor re-exports it (the runtime package never imports
        # the CLI, and callers target the owning module).
        import importlib.util
        spec = importlib.util.spec_from_file_location("nk_t07", ROOT / "nam_to_krig.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(spec.name, mod)   # before exec: dataclass annotation lookup
        spec.loader.exec_module(mod)
        for gone in ("guard_values", "check_class", "BAND"):
            self.assertFalse(hasattr(mod, gone),
                             f"the CLI must not carry the moved policy as {gone}")
        self.assertTrue(callable(validation.guard_values))
        self.assertTrue(callable(validation.check_class))


@unittest.skipUnless(NAM.is_file() and DI.is_file() and PROBE.is_file(), "fixtures absent")
class VerboseOutputDoesNotChangeTheRigTest(unittest.TestCase):
    def test_verbose_on_and_off_emit_identical_rigs(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("nk_t07_rig", ROOT / "nam_to_krig.py")
        nk = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(spec.name, nk)    # before exec: dataclass annotation lookup
        spec.loader.exec_module(nk)
        with tempfile.TemporaryDirectory() as d:
            quiet = Path(d) / "quiet.krig"
            loud = Path(d) / "loud.krig"
            rc1 = nk.main_legacy(["--nam", str(NAM), "--out", str(quiet),
                           "--work", str(Path(d) / "w1"), "--di", str(DI)])
            rc2 = nk.main_legacy(["--nam", str(NAM), "--out", str(loud),
                           "--work", str(Path(d) / "w2"), "--di", str(DI), "--verbose"])
            self.assertEqual((rc1, rc2), (0, 0))
            self.assertEqual(quiet.read_bytes(), loud.read_bytes())


class TraceCellReasonTest(unittest.TestCase):
    """The reason a cell path was selected is captured at selection; the report
    renders it instead of inferring from a missing cascade object."""

    def _cell_row(self, **op_kw):
        op = _op(cell=None, mode="map", **op_kw)
        rows = report.build_trace(
            {"gain": _gain_prov(mode="map", cell="high", value=8000)}, operating_point=op)
        return next(r for r in rows if r["metric"] == "cell")

    def test_auto_resolved_to_high_says_why(self):
        row = self._cell_row(cell_requested="auto", cell_reason="clean-needs-law")
        self.assertIn("auto resolved to high", row["rule"])
        self.assertIn("clean cell needs the per-NAM Gain law", row["rule"])
        self.assertNotIn("explicit", row["rule"])

    def test_a_supplied_record_path_says_no_cell_was_selected(self):
        row = self._cell_row(cell_requested="auto", cell_reason="none")
        self.assertIn("no cell composition", row["rule"])
        self.assertEqual(row["decision"], "n/a (supplied record)")

    def test_an_explicit_cell_still_says_explicit(self):
        row = self._cell_row(cell_requested="clean", cell_reason="explicit")
        self.assertIn("explicit --cell selection", row["rule"])

    def test_the_dict_carries_the_captured_reason(self):
        out = report.operating_point_dict(
            _op(cell_requested="auto", cell_reason="clean-needs-law", mode="flat"),
            requested_gain_mode="auto")
        self.assertEqual(out["cell_requested"], "auto")
        self.assertEqual(out["cell_reason"], "clean-needs-law")


class TraceRecordSourceTest(unittest.TestCase):
    def test_a_supplied_record_is_identified_and_not_claimed_as_composed(self):
        rows = report.build_trace({"record": {"min_db": -36.5, "max_db": 1.5,
                                              "mean_db": -25.1, "source": "supplied"}})
        row = next(r for r in rows if r["metric"] == "range")
        self.assertEqual(row["decision"], "supplied")
        self.assertIn("nothing composed", row["rule"])

    def test_a_composed_record_says_so(self):
        rows = report.build_trace({"record": {"min_db": -14.4, "max_db": 7.3,
                                              "mean_db": -8.0, "source": "composed"}})
        row = next(r for r in rows if r["metric"] == "range")
        self.assertEqual(row["decision"], "composed")
        self.assertIn("p_nam - p_flat", row["rule"])


class TraceCabModeTest(unittest.TestCase):
    def test_explicit_cab_modes_get_a_decision_row(self):
        for mode in ("off", "flat", "on"):
            cab = decisions.decide_cabinet(mode)
            rows = report.build_trace({}, operating_point=_op(cab=cab, mode="flat"))
            row = next(r for r in rows if r["group"] == "cab")
            self.assertEqual(row["metric"], "mode")
            self.assertEqual(row["value"], mode)
            self.assertEqual(row["decision"], f"effective {mode}")

    def test_the_supplied_record_reason_renders_instead_of_unavailable(self):
        cab = decisions.decide_cabinet("auto", record_supplied=True)
        rows = report.build_trace({}, operating_point=_op(cab=cab, mode="flat"))
        row = next(r for r in rows if r["metric"] == "class")
        self.assertIn("supplied record", row["value"])


class TraceGainSourceTest(unittest.TestCase):
    def test_a_pinned_gain_is_not_called_the_base_gain(self):
        pinned = _gain_prov(mode="fixed", value=9000, record_policy="per_gain_fixed")
        base = _gain_prov(mode="fixed", value=12000, record_policy="base_cell")
        p_row = next(r for r in report.build_trace({"gain": pinned}) if r["metric"] == "Gain")
        b_row = next(r for r in report.build_trace({"gain": base}) if r["metric"] == "Gain")
        self.assertIn("user-pinned Gain (--fixed-gain)", p_row["rule"])
        self.assertEqual(b_row["rule"], "calibrated base cell Gain")


class GuardStateTest(unittest.TestCase):
    TH = {"model_transfer_d_max_db": 6.0, "record_mean_shift_max_db": 4.0,
          "record_rms_dist_max_db": 8.0}

    def test_states_cover_skipped_within_and_exceeded(self):
        s = validation.guard_states({"model_d_db": None, "record_mean_shift_db": 0.0,
                                     "record_rms_dist_db": 8.0}, self.TH)
        self.assertEqual(s["model_d"], "skipped")
        self.assertEqual(s["mean_shift"], "within")
        self.assertEqual(s["rms_dist"], "within")     # exactly at the limit: within
        s = validation.guard_states({"model_d_db": 6.1, "record_mean_shift_db": -4.01,
                                     "record_rms_dist_db": None}, self.TH)
        self.assertEqual(s["model_d"], "exceeded")
        self.assertEqual(s["mean_shift"], "exceeded")  # the mean shift is absolute
        self.assertEqual(s["rms_dist"], "skipped")

    def test_check_class_agrees_with_the_states(self):
        row = {"guards": dict(self.TH), "model": {"name": "X"}, "crest_flat": 0.0,
               "decay_flat_dbs": 0.0, "ss_gain_db": 0.0}
        within = {"model_d_db": 1.0, "record_mean_shift_db": 0.5,
                  "record_rms_dist_db": 1.0}
        self.assertEqual(validation.check_class(None, row, within), [])
        exceeded = {"model_d_db": 9.0, "record_mean_shift_db": 0.0,
                    "record_rms_dist_db": 0.0}
        reasons = validation.check_class(None, row, exceeded)
        self.assertEqual(len(reasons), 1)              # only the model-d check trips
        states = validation.guard_states(exceeded, self.TH)
        self.assertEqual(states["model_d"], "exceeded")
        self.assertEqual(states["mean_shift"], "within")

    def _guard_rows(self, values, overridden=False):
        rep = {"guards": {"values": values, "thresholds": dict(self.TH),
                          "overridden": overridden}}
        return [r for r in report.build_trace(rep) if r["group"] == "guards"
                and not r["metric"].startswith("envelope")]

    def test_skipped_uncalibrated_advisory_and_overridden_are_distinct(self):
        # a supplied record: the transfer check never ran; the record checks did
        rows = self._guard_rows({"model_d_db": None, "record_mean_shift_db": 0.1,
                                 "record_rms_dist_db": 0.5})
        model_row = next(r for r in rows if r["metric"] == "model d")
        self.assertEqual(model_row["value"], "not measured")
        self.assertEqual(model_row["decision"], "skipped (not measured)")
        # an exceeded check, advisory unless forced
        breach = {"model_d_db": 9.0, "record_mean_shift_db": 0.1,
                  "record_rms_dist_db": 0.5}
        adv = next(r for r in self._guard_rows(breach) if r["metric"] == "model d")
        self.assertEqual(adv["decision"], "advisory (warning only)")
        forced = next(r for r in self._guard_rows(breach, overridden=True)
                      if r["metric"] == "model d")
        self.assertEqual(forced["decision"], "forced past (--force)")


class RailStrictTest(unittest.TestCase):
    def test_a_forced_rail_says_forced_past(self):
        rep = {"rail": {"values": {"delta_db": -0.85, "drop_db": 6.0,
                                   "slope_db_per_db": 0.14, "threshold_db": 1.0,
                                   "railed": True},
                        "overridden": True}}
        rows = report.build_trace(rep)
        delta = next(r for r in rows if r["metric"] == "delta")
        self.assertEqual(delta["decision"], "railed (forced past --strict-rail)")


class FitSaturationTest(unittest.TestCase):
    def test_saturated_volume_reports_applied_of_requested(self):
        rep = {"record_fit": {"applied": True, "shift_db": 3.5,
                              "volume_units": 245, "volume_applied": 120,
                              "volume_saturated": True, "before_max_db": 45.5}}
        row = next(r for r in report.build_trace(rep) if r["metric"] == "record max")
        self.assertIn("+120 applied of +245 requested", row["decision"])
        self.assertIn("saturated at the 14-bit rail", row["decision"])

    def test_an_unsaturated_fit_reports_the_compensation(self):
        rep = {"record_fit": {"applied": True, "shift_db": 1.0,
                              "volume_units": 70, "volume_applied": 70,
                              "volume_saturated": False, "before_max_db": 43.0}}
        row = next(r for r in report.build_trace(rep) if r["metric"] == "record max")
        self.assertEqual(row["decision"], "range shift +1.00 dB, Volume compensation +70")

    def test_the_result_exposes_the_saturation_fields(self):
        # a synthetic over-ceiling record whose Volume rail cannot hold the request;
        # the report layer copies these onto the provenance field at assembly
        import nam2krig.record as rec_mod
        record = [0.0] + [45.0] * 255
        pu = {"1280": [0, 0, 0, 16300]}          # near the 14-bit rail already
        fit = rec_mod.fit_record_range(record, param_units=pu, units_per_db=70)
        self.assertTrue(fit.volume_saturated)
        self.assertEqual(fit.volume_applied, 83)    # 16383 - 16300
        self.assertLess(fit.volume_applied, fit.volume_units)
        # the legacy as_dict shape stays pinned (task-05 contract)
        self.assertEqual(list(fit.as_dict())[:4],
                         ["applied", "shift_db", "volume_units", "before_max_db"])


class FarUnavailableTextTest(unittest.TestCase):
    def test_no_cause_is_attributed_to_an_unavailable_score(self):
        rows = report.build_trace({"far_score": {"score": None, "cut": 0.7}})
        row = next(r for r in rows if r["metric"] == "far-build")
        self.assertEqual(row["value"], "unavailable")
        self.assertNotIn("probe", row["rule"])


@unittest.skipUnless(NAM.is_file() and DI.is_file() and PROBE.is_file(), "fixtures absent")
class SuppliedRecordReportTest(unittest.TestCase):
    """End-to-end: the supplied-record path reports what it actually did."""

    def test_applied_gain_and_record_source_are_captured(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("nk_t07_supp", ROOT / "nam_to_krig.py")
        nk = importlib.util.module_from_spec(spec)
        sys.modules.setdefault(spec.name, nk)
        spec.loader.exec_module(nk)
        table = calibration.load_table(ROOT / "char/table.json", 44100)
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps({"record_db": table["reference_record_db"]}))
            out = Path(d) / "rig.krig"
            rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out),
                          "--work", str(Path(d) / "w"), "--record-json", str(rec)])
            self.assertEqual(rc, 0)
            rep = json.loads((Path(d) / "rig.krig.json").read_text())
        op = rep["operating_point"]
        # the rig ships the table's fixed Gain -- report it, do not leave it null
        self.assertEqual(op["applied_gain"], int(table["params"]["1280:4"]))
        self.assertIsNone(op["raw_gain"])          # no knee rule ran
        self.assertEqual(op["cell_reason"], "none")
        self.assertEqual(rep["record"]["source"], "supplied")
        supplied_row = next(r for r in rep["decisions"] if r["metric"] == "range")
        self.assertEqual(supplied_row["decision"], "supplied")


if __name__ == "__main__":
    unittest.main()
