"""Tests for `nam2krig.decisions` (task 06).

The cabinet, gain-mode and cell decisions are pure functions with stable
reason codes; these tests pin the codes, the legacy refusal wording, the
boundary behaviour of the cascades/switch/class gate and the knee formula,
and check `plan_automatic` against the shipped table with the Mesa fixture's
measured numbers (gate threshold -6.5 dBc from the compiled class gate,
playing H3 +5.443 dBc, knee -50.581 dBFS -> raw Gain 9818). No renders:
the law/cell fixtures are synthetic, like `FloorClampTest` in
test_nam_to_krig.py.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig import decisions
from nam2krig.calibration import Calibration
from nam2krig.measurements import (Harmonics, HFRatio, H3Growth, SourceMeasurements,
                                   SwellMeasurement)

TABLE = ROOT / "char/table.json"

# Synthetic compiled law + clean cell (same shape as FloorClampTest.LAW).
LAW = {
    "rows": [
        {"gain": 0, "A_mean_db": -67.0, "spread_db": 4.0, "fr_cost_db": {}},
        {"gain": 2000, "A_mean_db": -64.0, "spread_db": 2.0, "fr_cost_db": {}},
        {"gain": 4000, "A_mean_db": -56.0, "spread_db": 2.0, "fr_cost_db": {}},
        {"gain": 8000, "A_mean_db": -44.0, "spread_db": 2.0, "fr_cost_db": {}},
        {"gain": 16000, "A_mean_db": -9.0, "spread_db": 3.0, "fr_cost_db": {}},
    ],
    "shipped": {"gain_min": 4000, "gain_max": 16000},
    "ambiguous_a_band": [-55.0, -50.0],
    "monotone_segments": [[0, 2000, 4000, 8000, 16000]],
}
FLAT_ROWS = {"rows": [{"gain": g, "p_flat_db": [0.0] * 256} for g in (4000, 8000, 16000)]}
TABLE_ROW = {"ds": 14336, "p_flat_db": [0.0] * 256,
             "reference_record_db": [0.0] * 256,
             "level_offset_db": 0.0,
             "params": {"1280:4": 12000}}
# A narrow clean cell: predictions span [-80, -60] dBc over Gains 2000..4000.
CLEAN_CELL = {
    "rows": [{"gain": 2000, "A_30_dbc": -80.0, "p_flat_db": [0.0] * 256},
             {"gain": 4000, "A_30_dbc": -60.0, "p_flat_db": [0.0] * 256}],
    "gain_min": 2000, "gain_max": 4000,
    "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
    "level_offset_db": 0.0, "shelf_db": 0.0,
}
# The shipped table's compiled class gate (char/table.json, pernam-class-gate/1).
GATE = {"variable": "h3_playing_level", "hz": 1102.5, "level_dbfs": -30.0,
        "threshold_dbc": -6.5, "rail_flat_dbc": -9.09}
ZEROS = [0.0] * 256


class CabinetRuleTest(unittest.TestCase):
    def test_the_corpus_rule_values(self):
        got = decisions.cabinet_class_from(-25.0, 0.797)
        self.assertEqual(got["class"], "cab_in")
        self.assertEqual(got["residual_db"], -19.481)
        self.assertEqual(got["threshold_db"], -6.0)
        self.assertEqual(decisions.cabinet_class_from(-2.0, 0.797)["class"], "cab_out")

    def test_the_rule_constants_are_the_legacy_ones(self):
        self.assertEqual(decisions.CAB_RULE_INTERCEPT_DB, -24.5015)
        self.assertEqual(decisions.CAB_RULE_SLOPE_DB_PER_GAIN, 23.817)
        self.assertEqual(decisions.CAB_RULE_RESIDUAL_THRESHOLD_DB, -6.0)


class DecideCabinetTest(unittest.TestCase):
    def test_a_supplied_record_stays_off_with_the_legacy_block(self):
        dec = decisions.decide_cabinet("auto", record_supplied=True)
        self.assertEqual(dec.effective, "off")
        self.assertEqual(dec.codes, ("supplied-record",))
        self.assertEqual(dec.as_dict(),
                         {"chosen": "off", "class": "n/a (a supplied record is Direct-Amp)"})

    def test_an_explicit_preset_forces_cab_on(self):
        dec = decisions.decide_cabinet("auto", explicit_preset=Path("X.kpreset"),
                                       metadata_gain=None, gear_type=None)
        self.assertEqual(dec.effective, "on")
        self.assertEqual(dec.asset, Path("X.kpreset"))
        self.assertEqual(dec.as_dict(),
                         {"chosen": "on", "class": "explicit (--cab-preset)", "explicit": True})

    def test_measured_cab_in_takes_the_default_preset(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=0.797,
                                       hf=HFRatio(ratio_db=-25.0, reason=None),
                                       default_preset=Path("Mesa.kpreset"))
        self.assertEqual(dec.effective, "on")
        self.assertEqual(dec.measured_class, "cab_in")
        self.assertIn("auto-preset", dec.codes)
        # The legacy cab_auto block, key order included.
        self.assertEqual(list(dec.as_dict()),
                         ["chosen", "class", "hf_ratio_db", "residual_db", "threshold_db",
                          "gain", "gear_type", "asset"])
        self.assertEqual(dec.as_dict()["asset"], "Mesa.kpreset")

    def test_measured_cab_in_without_a_preset_falls_back_to_direct_amp(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=0.797,
                                       hf=HFRatio(ratio_db=-25.0, reason=None),
                                       default_preset=None)
        self.assertEqual(dec.effective, "off")
        self.assertEqual(dec.chosen, "off (no compiled cab asset)")
        self.assertEqual(dec.why, decisions.CAB_WHY_NO_PRESET)
        self.assertIn("no-preset-fallback", dec.codes)
        # The typed measurement survives the fallback: the class was measured.
        self.assertEqual(dec.measured_class, "cab_in")

    def test_gear_type_amp_overrides_a_measured_cab_in(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=0.797, gear_type="amp",
                                       hf=HFRatio(ratio_db=-25.0, reason=None),
                                       default_preset=Path("Mesa.kpreset"))
        self.assertEqual(dec.effective, "off")
        self.assertEqual(dec.measured_class, "cab_in")     # observation kept
        self.assertEqual(dec.why, decisions.CAB_WHY_GEAR_OVERRIDE)
        self.assertIn("gear-type-override", dec.codes)

    def test_measured_cab_out_is_off_without_a_note(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=0.797,
                                       hf=HFRatio(ratio_db=-2.0, reason=None))
        self.assertEqual(dec.effective, "off")
        self.assertEqual(dec.chosen, "off")
        self.assertIsNone(dec.why)
        self.assertIn("measured-cab-out", dec.codes)

    def test_a_missing_metadata_gain_is_an_unavailable_classification(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=None,
                                       hf=HFRatio(ratio_db=-25.0, reason=None))
        self.assertEqual(dec.reason, "metadata.gain is absent; --cab auto cannot classify")
        self.assertTrue(dec.measured)
        self.assertIsNone(dec.measured_class)
        self.assertEqual(dec.as_dict(),
                         {"chosen": "off", "class": None,
                          "reason": "metadata.gain is absent; --cab auto cannot classify",
                          "gear_type": None})

    def test_an_unmeasurable_hf_ratio_carries_its_reason(self):
        dec = decisions.decide_cabinet("auto", metadata_gain=0.797,
                                       hf=HFRatio(ratio_db=None,
                                                  reason="the source render is shorter than 2 s"))
        self.assertEqual(dec.reason, "the source render is shorter than 2 s")
        self.assertIn("classification-unavailable", dec.codes)

    def test_explicit_modes_pass_through_untouched(self):
        dec = decisions.decide_cabinet("off")
        self.assertEqual(dec.effective, "off")
        self.assertEqual(dec.codes, ("explicit-mode",))


class GainModeTest(unittest.TestCase):
    def _auto(self, **over):
        kwargs = dict(drive="flat", record_supplied=False, fixed_gain=None,
                      law_present=True, flat_rows_present=True, table_ds=14336,
                      law_ds=14336, flat_for_ds_present=True)
        kwargs.update(over)
        return decisions.decide_gain_mode("auto", **kwargs)

    def test_auto_is_compression_where_it_can_compose(self):
        dec = self._auto()
        self.assertEqual(dec.effective, "compression")
        self.assertEqual(dec.chosen_by, "auto-compression")
        self.assertEqual(dec.law_blockers, ())
        self.assertIsNone(dec.note)

    def test_the_legacy_chain_prefers_law_then_map_then_flat(self):
        # The chain only runs when compression is unavailable (here: the
        # retry hook forces the legacy path).
        dec = self._auto(law_present=False, legacy_auto_fallback=True)
        self.assertEqual(dec.effective, "map")                 # map applies, law does not
        self.assertEqual(dec.effective, "map")
        self.assertEqual(dec.note, "use-map")
        self.assertEqual(dec.chosen_by, "auto-legacy-chain")
        self.assertEqual([b.code for b in dec.law_blockers], ["no_compiled_law"])
        dec = self._auto(law_present=False, flat_rows_present=False,
                         legacy_auto_fallback=True)
        # still map: the per-Gain rows are needed by the law, not by the map here
        self.assertEqual(dec.effective, "map")
        dec = self._auto(law_present=False, flat_for_ds_present=False,
                         legacy_auto_fallback=True)
        self.assertEqual(dec.effective, "flat")             # neither applies
        self.assertEqual(dec.note, "use-flat")
        self.assertEqual([b.code for b in dec.map_blockers], ["no_flat_at_ds"])

    def test_a_supplied_record_blocks_both_lists(self):
        dec = self._auto(record_supplied=True)
        self.assertEqual(dec.effective, "flat")
        self.assertIn("record_supplied", [b.code for b in dec.law_blockers])
        self.assertIn("record_supplied", [b.code for b in dec.map_blockers])

    def test_the_blocker_wording_is_the_legacy_one(self):
        dec = decisions.decide_gain_mode("auto", drive="hot", record_supplied=False,
                                         fixed_gain=None, law_present=True,
                                         flat_rows_present=True, table_ds=12288,
                                         law_ds=16383, flat_for_ds_present=True)
        self.assertEqual([b.text for b in dec.law_blockers],
                         ["--drive hot (the law is flat)",
                          "--ds 12288 (the law is compiled at 16383)"])
        self.assertEqual([b.text for b in dec.map_blockers], ["--drive hot"])

    def test_legacy_auto_fallback_skips_compression(self):
        dec = self._auto(legacy_auto_fallback=True)
        self.assertEqual(dec.effective, "h3")
        self.assertEqual(dec.chosen_by, "auto-legacy-chain")

    def test_an_explicit_map_that_does_not_apply_is_refused(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.decide_gain_mode("map", drive="hot", record_supplied=False,
                                       fixed_gain=None, law_present=True,
                                       flat_rows_present=True, table_ds=14336,
                                       law_ds=14336, flat_for_ds_present=True)
        self.assertEqual(str(ctx.exception), "--gain map is not applicable here (--drive hot)")

    def test_explicit_options_keep_their_meaning(self):
        for mode in ("h3", "flat", "compression"):
            dec = decisions.decide_gain_mode(mode, drive="hot", record_supplied=True,
                                             fixed_gain=9000, law_present=False,
                                             flat_rows_present=False, table_ds=8192,
                                             law_ds=None, flat_for_ds_present=False)
            self.assertEqual(dec.effective, mode)


class CellModeAndValidationTest(unittest.TestCase):
    def test_auto_cell_resolves_to_high_without_the_law(self):
        self.assertEqual(decisions.resolve_cell_mode("auto", "flat", "flat"),
                         ("high", "clean-needs-law"))
        self.assertEqual(decisions.resolve_cell_mode("auto", "compression", "auto"),
                         ("auto", None))

    def test_an_explicit_clean_cell_without_the_law_is_refused(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.resolve_cell_mode("clean", "map", "map")
        self.assertEqual(
            str(ctx.exception),
            "--cell clean needs the per-NAM Gain law (got --gain map); the "
            "clean cell has no calibrated fixed Gain")

    def test_fixed_gain_is_only_refused_where_something_else_picks_it(self):
        decisions.validate_fixed_gain(None, "h3", False)     # nothing pinned: no refusal
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_fixed_gain(9000, "compression", False)
        self.assertEqual(
            str(ctx.exception),
            "--fixed-gain pins the *fixed* Gain; the per-NAM law / the Gain map / "
            "the compression rule chooses it. Pass --gain flat to sweep the fallback")
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_fixed_gain(9000, "flat", True)
        self.assertEqual(
            str(ctx.exception),
            "--fixed-gain composes its own record at that Gain; --record-json fixes "
            "one and is incompatible")

    def test_h3_applicability_refusals_keep_their_wording(self):
        base = dict(table_label="char/table.json", drive="flat", record_supplied=False,
                    law_present=True, flat_rows_present=True, table_ds=14336,
                    law_ds=14336, law_rungs=[14336])
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_h3_mode(**{**base, "law_present": False})
        self.assertEqual(str(ctx.exception),
                         "--gain h3 needs a compiled gain law in char/table.json; the table "
                         "must be recompiled offline with a gain table")
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_h3_mode(**{**base, "drive": "hot"})
        self.assertEqual(str(ctx.exception), "--gain h3 is compiled with --drive flat (got hot)")
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_h3_mode(**{**base, "table_ds": 12288, "law_ds": 16383,
                                          "law_rungs": [16383, 14336]})
        self.assertEqual(
            str(ctx.exception),
            "--gain h3 is compiled at --ds 16383, 14336 (got --ds 12288); other rungs use "
            "the Gain map or the fixed base Gain (--gain auto, map or flat)")

    def test_compression_applicability_refusals(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_compression_mode(drive="hot", record_supplied=False)
        self.assertEqual(str(ctx.exception),
                         "--gain compression is composed with --drive flat (got hot)")
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.validate_compression_mode(drive="flat", record_supplied=True)
        self.assertEqual(
            str(ctx.exception),
            "--gain compression composes its own per-Gain record; "
            "--record-json fixes one and is incompatible")

    def test_the_clean_block_guard(self):
        cell = {"gain_min": 1}
        self.assertIs(decisions.require_clean_block(cell), cell)
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.require_clean_block(None)
        self.assertEqual(str(ctx.exception),
                         "--cell clean needs a compiled clean cell in the table; "
                         "the table must be recompiled offline with one")
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.require_clean_block(None, for_compression=True)
        self.assertEqual(str(ctx.exception),
                         "--gain compression --cell clean needs a compiled clean cell")


class CascadeOrderTest(unittest.TestCase):
    """The playing-level H3 gate sets the candidate order (both sides of the
    threshold, and the unavailable observation)."""

    def _order(self, play):
        dec = decisions.decide_cell_compression_auto(
            class_gate=GATE, clean_block=None, law=None, flat_rows=None,
            h3_target_dbc=None, h3_play_dbc=play, p_nam=ZEROS, table=TABLE_ROW, rate=44100)
        return dec.order

    def test_hot_enough_sources_try_the_high_cell_first(self):
        self.assertEqual(self._order(5.443), ("high", "clean"))   # Mesa's playing level
        self.assertEqual(self._order(-6.5), ("high", "clean"))    # exactly at the threshold
        self.assertEqual(self._order(-6.51), ("clean", "high"))   # just below it

    def test_an_unavailable_observation_tries_clean_first(self):
        self.assertEqual(self._order(None), ("clean", "high"))

    def test_without_a_gate_clean_is_tried_first(self):
        dec = decisions.decide_cell_compression_auto(
            class_gate={}, clean_block=None, law=None, flat_rows=None,
            h3_target_dbc=None, h3_play_dbc=5.0, p_nam=ZEROS, table=TABLE_ROW, rate=44100)
        self.assertEqual(dec.order, ("clean", "high"))


class CompressionCascadeTest(unittest.TestCase):
    def _decide(self, **over):
        kwargs = dict(class_gate=None, clean_block=CLEAN_CELL, law=LAW, flat_rows=FLAT_ROWS,
                      h3_target_dbc=-44.0, h3_play_dbc=-70.0, p_nam=ZEROS,
                      table=TABLE_ROW, rate=44100)
        kwargs.update(over)
        return decisions.decide_cell_compression_auto(**kwargs)

    def test_a_viable_clean_cell_is_chosen_first(self):
        dec = self._decide()
        self.assertEqual(dec.chosen, "clean")
        self.assertFalse(dec.fallback)
        self.assertTrue(dec.attempts[0].ok)
        self.assertIsNotNone(dec.plan)

    def test_a_clean_cell_clamping_at_max_falls_through_to_a_resolving_high(self):
        dec = self._decide(h3_play_dbc=-50.0)       # hotter than every clean prediction
        first = dec.attempts[0]
        self.assertEqual((first.candidate, first.ok, first.reason),
                         ("clean", False, "clean-clamps-at-max"))
        self.assertEqual(dec.chosen, "high")
        self.assertFalse(dec.fallback)
        self.assertEqual(dec.attempts[1].candidate, "high")
        self.assertTrue(dec.attempts[1].ok)

    def test_with_no_inputs_for_either_candidate_the_default_high_takes_over(self):
        dec = self._decide(clean_block=None, h3_play_dbc=None, law=None, flat_rows=None)
        self.assertEqual(dec.chosen, "high")
        self.assertTrue(dec.fallback)
        self.assertEqual(dec.reason, "neither-viable")
        self.assertEqual([a.reason for a in dec.attempts],
                         ["no-clean-cell-or-playing-h3", "no-high-cell-law"])

    def test_a_clamping_high_law_is_recorded_not_silent(self):
        dec = self._decide(clean_block=None, h3_play_dbc=None, h3_target_dbc=-100.0)
        self.assertEqual(dec.chosen, "high")
        self.assertTrue(dec.fallback)
        high = dec.attempts[-1]
        self.assertEqual((high.candidate, high.ok, high.reason),
                         ("high", False, "high-law-clamps"))
        self.assertEqual(high.clamped_at, "min")

    def test_the_gate_observation_is_carried_on_the_decision(self):
        dec = self._decide(class_gate=GATE, h3_play_dbc=5.443)
        self.assertEqual(dec.gate_threshold_dbc, -6.5)
        self.assertEqual(dec.gate_level_dbfs, -30.0)
        self.assertEqual(dec.h3_play_dbc, 5.443)


class H3CascadeTest(unittest.TestCase):
    """The legacy H3 cascade keeps its different refusal behaviour: a clamping
    max disqualifies, a clamping min floor is an allowed solution, a high-cell
    clamp is unresolved, and both-fail raises the combined legacy refusal."""

    def _decide(self, **over):
        kwargs = dict(class_gate=None, clean_block=CLEAN_CELL, law=LAW, flat_rows=FLAT_ROWS,
                      h3_target_dbc=-44.0, h3_play_dbc=-70.0, p_nam=ZEROS,
                      table=TABLE_ROW, rate=44100, clamp_out_of_range=True)
        kwargs.update(over)
        return decisions.decide_cell_h3_auto(**kwargs)

    def test_a_clean_cell_clamped_at_its_floor_is_an_allowed_solution(self):
        dec = self._decide(h3_play_dbc=-80.5)       # below the cell's floor
        self.assertEqual(dec.chosen, "clean")
        attempt = dec.attempts[0]
        self.assertTrue(attempt.ok)
        self.assertEqual(attempt.clamped_at, "min")

    def test_a_clean_cell_clamping_at_max_disqualifies_and_high_resolves(self):
        dec = self._decide(h3_play_dbc=-50.0)
        first = dec.attempts[0]
        self.assertEqual((first.candidate, first.ok), ("clean", False))
        self.assertEqual(first.reason, "clean-clamps-at-max")
        self.assertEqual(first.detail,
                         "clean cell: clamps at its max Gain (4000) — the source is out of its reach")
        self.assertEqual(dec.chosen, "high")
        self.assertTrue(dec.attempts[1].ok)

    def test_a_solver_refusal_is_a_code_not_a_crash_and_high_resolves(self):
        dec = self._decide(h3_play_dbc=None)        # clean first, but unmeasurable
        first = dec.attempts[0]
        self.assertEqual((first.candidate, first.ok, first.reason),
                         ("clean", False, "solver-refused"))
        self.assertEqual(first.detail,
                         "clean cell: the playing-level H3 is unmeasurable; --cell clean needs it")
        self.assertEqual(dec.chosen, "high")

    def test_both_failing_raises_the_combined_legacy_refusal(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            self._decide(clean_block=None, h3_target_dbc=-100.0)
        message = str(ctx.exception)
        self.assertTrue(message.startswith(
            "--cell auto: neither cell's Gain law resolves this source ("))
        # the last failure's text is what the combined refusal carries
        self.assertIn("high cell: its law clamps at the floor (4000), 44.0 dB short", message)
        self.assertIn("the source is outside the compiled A range", message)

    def test_a_missing_clean_block_is_recorded_with_its_legacy_text(self):
        # high resolves, so no raise: inspect the recorded clean attempt.
        dec = self._decide(clean_block=None)
        first = dec.attempts[0]
        self.assertEqual((first.candidate, first.ok, first.reason),
                         ("clean", False, "no-clean-cell"))
        self.assertEqual(first.detail, "clean cell: no clean cell compiled")
        self.assertEqual(dec.chosen, "high")


class ClassGateTest(unittest.TestCase):
    def test_a_hot_source_passes_and_reports_its_margin(self):
        gate = decisions.decide_class_gate(5.443, GATE)
        self.assertTrue(gate.applies)
        self.assertTrue(gate.ok)
        self.assertAlmostEqual(gate.margin_dbc, 5.443 - (-9.09), places=6)

    def test_exactly_at_the_threshold_passes(self):
        self.assertTrue(decisions.decide_class_gate(-6.5, GATE).ok)

    def test_below_the_threshold_is_refused_with_the_legacy_text(self):
        gate = decisions.decide_class_gate(-6.51, GATE)
        self.assertFalse(gate.ok)
        self.assertTrue(gate.reason.startswith("this source is too clean for --gain h3"))
        self.assertIn("-0.01 dB below the class threshold", gate.reason)
        self.assertIn("`--cell clean` or `--cell auto` uses the clean cell instead",
                      gate.reason)

    def test_no_gate_or_no_observation_means_the_gate_does_not_apply(self):
        for play, gate in ((None, GATE), (5.443, None), (None, {})):
            dec = decisions.decide_class_gate(play, gate)
            self.assertFalse(dec.applies)
            self.assertTrue(dec.ok)
            self.assertIsNone(dec.margin_dbc)


class KneeGainTest(unittest.TestCase):
    def test_an_absent_knee_yields_the_intercept_before_clamping(self):
        knee = decisions.compression_knee_gain(None)
        self.assertEqual(knee.raw_gain, 736)
        self.assertFalse(knee.knee_available)

    def test_a_measured_zero_knee_is_available_and_also_the_intercept(self):
        knee = decisions.compression_knee_gain(0.0)
        self.assertEqual(knee.raw_gain, 736)
        self.assertTrue(knee.knee_available)

    def test_the_formula_and_the_mesa_fixture_value(self):
        self.assertEqual(decisions.gain_from_compression(-14.02), 3253)
        # Mesa 1's measured knee (baseline report): raw Gain 9818.
        self.assertEqual(decisions.compression_knee_gain(-50.581).raw_gain, 9818)
        self.assertEqual(decisions.gain_from_compression(-50.581),
                         decisions.compression_knee_gain(-50.581).raw_gain)


class CellSwitchTest(unittest.TestCase):
    CC = {"gain_min": 2000, "gain_max": 8000}

    def _switch(self, **over):
        kwargs = dict(cell="clean", cell_mode="auto", raw_gain=9000, cc=self.CC,
                      knee_dbfs=-50.0, comp30=20.0)
        kwargs.update(over)
        return decisions.compression_cell_switch(**kwargs)

    def test_a_gain_within_the_clean_max_never_switches(self):
        self.assertFalse(self._switch(raw_gain=8000).applies)   # exactly at the max
        self.assertEqual(self._switch(raw_gain=6000).new_cell, "clean")

    def test_a_clamping_gain_switches_to_high_with_the_legacy_note(self):
        sw = self._switch()
        self.assertTrue(sw.applies)
        self.assertEqual(sw.new_cell, "high")
        self.assertEqual(sw.reason, "clean-clamps-at-max")
        self.assertEqual(sw.why, "clean cell would clamp at max")

    def test_the_extreme_knee_family_stays_clean_at_both_boundaries(self):
        # knee exactly -80 is NOT below the threshold -> switches
        sw = self._switch(knee_dbfs=-80.0, comp30=25.0)
        self.assertTrue(sw.applies)
        # knee just below with comp30 exactly 25 -> keeps (<= boundary)
        kept = self._switch(knee_dbfs=-80.1, comp30=25.0)
        self.assertFalse(kept.applies)
        self.assertEqual(kept.reason, "extreme-knee-family")
        # comp30 just above 25 -> switches
        self.assertTrue(self._switch(knee_dbfs=-80.1, comp30=25.1).applies)

    def test_an_explicit_cell_is_never_switched(self):
        self.assertFalse(self._switch(cell_mode="clean").applies)
        self.assertEqual(self._switch(cell_mode="clean").new_cell, "clean")

    def test_a_high_cell_or_a_missing_clean_block_never_switches(self):
        self.assertFalse(self._switch(cell="high").applies)
        self.assertFalse(self._switch(cc=None).applies)


class HotCleanEligibilityTest(unittest.TestCase):
    def _eligible(self, **over):
        kwargs = dict(mode="h3", cell="clean", requested_cell="auto", h3_play_dbc=-5.0,
                      ds=14336, score=0.9, cut=0.7, enabled=True)
        kwargs.update(over)
        return decisions.hot_clean_eligible(**kwargs)

    def test_a_gated_hot_clean_source_is_eligible(self):
        dec = self._eligible()
        self.assertTrue(dec.applies)
        self.assertIsNone(dec.reason)
        # exactly at the cut passes (>=), exactly at the H3 floor passes
        self.assertTrue(self._eligible(score=0.7).applies)
        self.assertTrue(self._eligible(h3_play_dbc=-27.0).applies)

    def test_every_gate_has_its_own_code(self):
        cases = [
            ({"h3_play_dbc": None}, "no-playing-h3"),
            ({"h3_play_dbc": -27.1}, "source-too-clean"),
            ({"enabled": False}, "disabled"),
            ({"requested_cell": "clean"}, "explicit-cell"),
            ({"cell": "high"}, "not-clean-cell"),
            ({"mode": "compression"}, "not-h3-mode"),   # legacy eligibility is H3-only
            ({"ds": 12288}, "wrong-ds"),
            ({"score": None}, "no-score"),              # availability, not advice
            ({"score": 0.69}, "below-cut"),
        ]
        for over, code in cases:
            dec = self._eligible(**over)
            self.assertFalse(dec.applies, over)
            self.assertEqual(dec.reason, code, over)


class MapAndFormulaTest(unittest.TestCase):
    def test_the_growth_map_nodes(self):
        self.assertEqual(decisions.gain_from_slope(-0.5), 12000)
        self.assertEqual(decisions.gain_from_slope(0.05), 12000)
        self.assertEqual(decisions.gain_from_slope(0.35), 8000)
        self.assertEqual(decisions.gain_from_slope(0.647), 6906)
        self.assertEqual(decisions.gain_from_slope(1.054), 6571)
        self.assertEqual(decisions.gain_from_slope(1.551), 6000)
        self.assertEqual(decisions.gain_from_slope(5.0), 6000)

    def test_an_unmeasurable_slope_is_a_refusal_not_a_default(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.map_gain(None)
        self.assertEqual(str(ctx.exception),
                         "the H3 growth slope is unmeasurable (no fundamental in the "
                         "220 Hz tone render); --gain flat uses the fixed base Gain")
        self.assertEqual(decisions.map_gain(1.054), 6571)

    def test_the_solvers_raise_decisions_errors_with_legacy_wording(self):
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.gain_from_h3(LAW, -100.0, 0.0)
        message = str(ctx.exception)
        self.assertIn("is outside the compiled A(Gain) range", message)
        self.assertIn("refusing to extrapolate", message)
        with self.assertRaises(decisions.DecisionsError):
            decisions.choose_gain_play(CLEAN_CELL, ZEROS, None, 44100)


class PlanAutomaticTest(unittest.TestCase):
    """`plan_automatic` on the shipped table with the Mesa fixture's measured
    numbers: gate -6.5 dBc, playing H3 +5.443 dBc -> high first; knee
    -50.581 dBFS -> raw Gain 9818, applied unclamped in the high cell."""

    @classmethod
    def setUpClass(cls):
        cls.cal = Calibration.load(TABLE, 44100, 14336)

    def _obs(self, **over):
        kwargs = dict(
            p_nam=ZEROS,
            harmonics_ref=Harmonics(hz=1102.5, level_dbfs=-64.0, nam_rate=48000,
                                    fundamental_dbfs=-20.0, h3_dbc=-19.0,
                                    window_s=(0.0, 0.3), tone_s=0.3),
            harmonics_play=Harmonics(hz=1102.5, level_dbfs=-30.0, nam_rate=48000,
                                     fundamental_dbfs=-20.0, h3_dbc=5.443,
                                     window_s=(0.0, 0.3), tone_s=0.3),
            swell=SwellMeasurement(hz=220.0, levels_dbfs=(-100.0, -6.0), step_db=2.0,
                                   pairs=(), small_signal_gain_db=1.2, knee_dbfs=-50.581,
                                   compression_at_30_db=13.454),
            hf=HFRatio(ratio_db=-25.0, reason=None),
        )
        kwargs.update(over)
        return SourceMeasurements(**kwargs)

    def test_the_default_chain_reproduces_the_mesa_decisions(self):
        req = decisions.AutomaticRequest(metadata_gain=0.797, gear_type=None)
        # A synthetic *available* preset: the compiled cabinet asset is a private,
        # user-supplied file, so this pure decision test must not depend on it --
        # on a public checkout the real lookup returns None and the decision is
        # correctly cab-off (there is a dedicated test for that fallback).
        with tempfile.TemporaryDirectory() as d:
            preset = Path(d) / "synthetic-cab.kpreset"
            preset.write_bytes(b"synthetic asset stand-in")
            op = decisions.plan_automatic(req, self.cal, self._obs(),
                                          default_preset=preset)
        # 1. cabinet: measured cab-in takes the compiled preset
        self.assertEqual(op.cab.effective, "on")
        self.assertIn("auto-preset", op.cab.codes)
        # 2. gain mode: compression is the automatic default
        self.assertEqual(op.gain_mode.effective, "compression")
        # 3. cell: the compiled gate (-6.5) puts a +5.443 dBc source high-first
        self.assertEqual(op.cell.order[0], "high")
        self.assertEqual(op.cell.gate_threshold_dbc, -6.5)
        self.assertEqual(op.cell.h3_play_dbc, 5.443)
        self.assertEqual(op.cell.chosen, "high")
        # 4./5. the operating point is the knee's raw Gain, not the solver's:
        # the selected solver plan only gated the cell choice.
        self.assertEqual(op.knee.raw_gain, 9818)
        self.assertTrue(op.knee.knee_available)
        self.assertFalse(op.cell_switch.applies)
        self.assertEqual(op.raw_gain, 9818)
        self.assertEqual(op.applied_gain, 9818)     # inside the high cell: no clamp
        self.assertIsNone(op.clamped_at)

    def test_a_supplied_record_resolves_without_any_measurement(self):
        # A supplied record is a Direct-Amp artifact: no render, no S1/S2/S3,
        # so the plan must resolve from the request and the table alone.
        req = decisions.AutomaticRequest(record_supplied=True)
        op = decisions.plan_automatic(req, self.cal, SourceMeasurements())
        self.assertEqual(op.cab.effective, "off")
        self.assertIn("supplied-record", op.cab.codes)
        self.assertEqual(op.gain_mode.effective, "flat")
        self.assertIsNone(op.cell)                  # no cascade for a fixed cell
        self.assertEqual(op.applied_gain, int(self.cal.row["params"]["1280:4"]))

    def test_a_composed_plan_needs_the_band_powers(self):
        obs = self._obs(p_nam=None)                 # S1 skipped/unavailable
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.plan_automatic(decisions.AutomaticRequest(), self.cal, obs)
        self.assertIn("band powers are unmeasured", str(ctx.exception))

    def test_a_skipped_swell_stage_is_not_a_fabricated_knee(self):
        # The swell stage missing is not a measurement that found no knee:
        # refusing beats silently building at the intercept clamped into a cell.
        obs = self._obs(swell=None)
        with self.assertRaises(decisions.DecisionsError) as ctx:
            decisions.plan_automatic(decisions.AutomaticRequest(), self.cal, obs)
        self.assertIn("swell stage was not measured", str(ctx.exception))

    def test_a_completed_measurement_without_a_knee_falls_back_to_the_intercept(self):
        # knee_from_levels returns None when the slope never crosses 0.5: a
        # *completed* measurement -- the legacy intercept fallback applies, and
        # the result records it as unavailable (raw vs applied stays visible).
        no_knee = SwellMeasurement(hz=220.0, levels_dbfs=(-100.0, -6.0), step_db=2.0,
                                   pairs=(), small_signal_gain_db=1.2, knee_dbfs=None,
                                   compression_at_30_db=None)
        op = decisions.plan_automatic(decisions.AutomaticRequest(), self.cal,
                                      self._obs(swell=no_knee))
        self.assertEqual(op.knee.raw_gain, 736)
        self.assertFalse(op.knee.knee_available)
        self.assertEqual(op.applied_gain, 4000)     # clamped into the high cell's floor
        self.assertEqual(op.clamped_at, "min")

    def test_the_map_branch_uses_the_observed_slope_or_refuses(self):
        # No law in the row -> the legacy chain lands on the Gain map. A
        # Calibration-shaped stand-in is enough: the map branch touches only
        # the row's `ds`/`gain_flat_for_ds` and the observations.
        class _Cal:
            rate = 44100
            ds = 14336
            row = {"ds": 14336, "params": {"1280:4": 12000},
                   "gain_flat_for_ds": {"rows": FLAT_ROWS["rows"]}}
            capabilities = None

        cal = _Cal()
        # compression composes without a law; force the legacy chain so the
        # map branch is the one under test.
        req = decisions.AutomaticRequest(legacy_auto_fallback=True)
        growth_ok = SourceMeasurements(
            p_nam=ZEROS,
            growth=H3Growth(hz=220.0, levels_dbfs=(-40.0, -12.0),
                            h3_dbc={"-40": -60.0, "-12": -50.0}, slope_db_per_db=0.49))
        op = decisions.plan_automatic(req, cal, growth_ok)
        self.assertEqual(op.gain_mode.effective, "map")
        self.assertEqual(op.applied_gain, 8000)     # node (0.49, 8000)

        growth_none = SourceMeasurements(
            p_nam=ZEROS,
            growth=H3Growth(hz=220.0, levels_dbfs=(-40.0, -12.0),
                            h3_dbc={}, slope_db_per_db=None))
        with self.assertRaises(decisions.DecisionsError):
            decisions.plan_automatic(req, cal, growth_none)


if __name__ == "__main__":
    unittest.main()