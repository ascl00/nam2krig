"""Tests for `nam2krig.calibration` and `nam2krig.record` (task 05).

Covers the regression surface added after the module split: switching candidates
cannot change a previously selected row, Volume saturation, the missing
writable Volume field, the two distinctly named fit operations, and the
capability distinctions.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from nam2krig import converter
from nam2krig import record as record_ops
from nam2krig.request import check_input_collision
from nam2krig import calibration


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


nk = _load("nam_to_krig", "nam_to_krig.py")
cal = nk.calibration
rec = record_ops

TABLE = ROOT / "char/table.json"


def _flat_table():
    """A minimal synthetic cell row with per-Gain flat rows (no fixtures needed)."""
    return {
        "ds": 14336,
        "p_flat_db": [0.0] + [-10.0] * 255,
        "reference_record_db": [0.0] + [-8.0] * 255,
        "params": {"1280:4": 12000},
        "level_offset_db": 0.0,
        "shelf_db": 0.0,
        "gain_flat_rungs": [14336],
        "gain_flat_for_ds": {"rows": [
            {"gain": 8000, "p_flat_db": [0.0] + [-12.0] * 255},
            {"gain": 12000, "p_flat_db": [0.0] + [-10.0] * 255},
            {"gain": 16000, "p_flat_db": [0.0] + [-8.0] * 255}]},
        "gain_flat": None,
    }


class CandidateSwitchingTest(unittest.TestCase):
    """Evaluating one candidate must not mutate a previously selected row."""

    def test_switching_fixed_gains_leaves_the_source_row_untouched(self):
        table = _flat_table()
        before = copy.deepcopy(table)
        p_nam = [0.0] + [20.0] * 255
        first = rec.compose_fixed_gain(p_nam, table, 8000)
        second = rec.compose_fixed_gain(p_nam, table, 16000)
        third = rec.compose_fixed_gain(p_nam, table, 8000)     # back to the first candidate
        self.assertEqual(first, third, "re-evaluating a candidate reproduces it exactly")
        self.assertNotEqual(first["record"], second["record"])
        self.assertEqual(table, before, "the source row is never edited while candidates run")

    def test_cell_gain_candidates_do_not_touch_the_table(self):
        table = _flat_table()
        before = copy.deepcopy(table)
        p_nam = [0.0] + [25.0] * 255
        cc = {"rows": [{"gain": 2000, "p_flat_db": [0.0] + [-4.0] * 255},
                       {"gain": 8000, "p_flat_db": [0.0] + [-6.0] * 255}],
              "gain_min": 2000, "gain_max": 8000, "level_offset_db": 0.0, "shelf_db": 0.0}
        clean = rec.compose_cell_gain(p_nam, table, "clean", cc, 9055)
        high = rec.compose_cell_gain(p_nam, table, "high", None, 9055)
        self.assertEqual(clean["clamped_at"], "max")
        self.assertIsNotNone(high["p_flat_row"])
        self.assertEqual(table, before)

    def test_calibration_copy_row_is_isolated(self):
        if not TABLE.is_file():
            self.skipTest("table absent")
        c = cal.Calibration.load(TABLE, 44100)
        copy_row = c.copy_row()
        snapshot = copy.deepcopy(copy_row)
        copy_row["p_flat_db"][5] = 999.0
        copy_row["param_units"]["1280"] = [0, 0, 0, 12345]
        self.assertEqual(c.row["p_flat_db"][5], snapshot["p_flat_db"][5],
                         "mutating the copy cannot touch the source row")
        self.assertNotEqual(copy_row["p_flat_db"][5], c.row["p_flat_db"][5])
        self.assertNotEqual(copy_row["param_units"], c.row["param_units"])


class CapabilitiesTest(unittest.TestCase):
    # Explicit expected values against the shipped table (task 05a review): a law
    # applies at a rung only when the selected law's own compiled ds equals it —
    # per-rung blocks exist for 16383/14336; at lower rungs the loader falls back
    # to the base law (ds 16383), which compression's class gate still uses, but
    # that fallback is NOT applicability at the requested DS.
    EXPECTED_H3_LAW = {16383: True, 14336: True, 12288: False, 10240: False, 8192: False}

    def test_all_five_shipped_rungs_have_the_expected_law_applicability(self):
        if not TABLE.is_file():
            self.skipTest("table absent")
        for ds, expected in self.EXPECTED_H3_LAW.items():
            with self.subTest(ds=ds):
                caps = cal.Calibration.load(TABLE, 44100, ds).capabilities
                self.assertEqual(caps.has_h3_law, expected)

    def test_all_five_shipped_rungs_keep_the_other_capabilities_consistent(self):
        if not TABLE.is_file():
            self.skipTest("table absent")
        for ds in nk.DS_LADDER:
            with self.subTest(ds=ds):
                c = cal.Calibration.load(TABLE, 44100, ds)
                row = calibration.load_table(TABLE, 44100, ds)
                caps = c.capabilities
                self.assertEqual(caps.ds, ds)
                # the loader's fallback behaviour is preserved even where the law
                # does not apply at this rung (compression's class gate uses it)
                self.assertIsNotNone(row["gain_law"])
                self.assertIsInstance(caps.flat_for_ds, dict | type(None))
                self.assertIs(caps.flat_for_ds is None, ds not in caps.flat_rungs)
                self.assertEqual(
                    caps.clean_rungs,
                    tuple(sorted((int(k) for k in (row.get("clean_ds") or {})), reverse=True)))

    def test_rungs_and_laws_are_distinct_capabilities(self):
        raw = {"clean_ds": {"12288": {"rows": []}},
               "gain_law_ds": {"16383": {"ds": 16383}},
               "gain_flat_ds": {"14336": {"rows": []}}}
        caps = cal.Capabilities.from_raw(raw, 14336)
        self.assertEqual(caps.clean_rungs, (12288,))
        self.assertEqual(caps.flat_rungs, (14336,))
        self.assertIn(16383, caps.h3_law_rungs)      # every rung the law has rows for
        self.assertFalse(caps.has_h3_law,            # ... but none applies at this rung:
                         "no per-rung block and no base fallback at ds 14336")
        self.assertIsNotNone(caps.flat_for_ds)
        # a base fallback law applies at every rung
        raw_base = dict(raw, gain_law={"ds": 14336})
        caps_base = cal.Capabilities.from_raw(raw_base, 14336)
        self.assertTrue(caps_base.has_h3_law)
        self.assertIn(14336, caps_base.h3_law_rungs)
        # compression can compose where there is no H3 law at all:
        raw2 = {"gain_flat_ds": {"14336": {"rows": []}}}
        caps2 = cal.Capabilities.from_raw(raw2, 14336)
        self.assertFalse(caps2.has_h3_law)
        self.assertIsNotNone(caps2.flat_for_ds)

    def test_clean_block_selects_requested_rung_or_shipped(self):
        row = {"clean_cell": {"id": "shipped"}, "clean_ds": {"12288": {"id": "rung"}}}
        self.assertEqual(cal.Capabilities.from_raw({}, 14336).clean_block(row, None),
                         {"id": "shipped"})
        self.assertEqual(cal.Capabilities.from_raw({}, 14336).clean_block(row, 12288),
                         {"id": "rung"})


class RangeFitTest(unittest.TestCase):
    def _units(self, volume=8000):
        return {"1280": [0, 0, 0, volume], "1536": [0] * 4}

    def test_fit_lowers_an_over_ceiling_record_and_compensates(self):
        record = [0.0] + [10.0] * 255
        record[5] = 45.0
        result = rec.fit_record_range(record, param_units=self._units())
        self.assertTrue(result.applied)
        self.assertAlmostEqual(result.shift_db, 3.0, places=3)
        self.assertEqual(result.volume_units, int(round(3.0 * 700)))
        self.assertEqual(result.bins[5], round(45.0 - 3.0, 6))
        self.assertEqual(result.bins[0], 0.0)
        self.assertEqual(result.param_units["1280"][3], 8000 + result.volume_units)
        self.assertIsNone(result.skip_reason)

    def test_within_window_is_skipped_not_zeroed(self):
        record = [0.0] + [41.0] * 255
        result = rec.fit_record_range(record, param_units=self._units())
        self.assertFalse(result.applied)
        self.assertEqual(result.skip_reason, "within-window")
        self.assertIsNone(result.bins)
        self.assertIsNotNone(result.before_max_db)

    def test_no_record_is_a_distinct_skip(self):
        result = rec.fit_record_range(None, param_units=self._units())
        self.assertEqual(result.skip_reason, "no-record")
        self.assertFalse(result.stats_measured)
        self.assertEqual(list(result.as_dict()), ["applied", "shift_db", "volume_units",
                                                  "before_max_db"])

    def test_strict_records_the_shift_without_applying_it(self):
        record = [0.0] + [50.0] * 255
        result = rec.fit_record_range(record, param_units=self._units(), strict=True)
        self.assertFalse(result.applied)
        self.assertEqual(result.skip_reason, "strict-record")
        self.assertAlmostEqual(result.shift_db, 8.0, places=3)
        self.assertIsNone(result.bins)

    def test_volume_saturates_at_the_14_bit_rail(self):
        record = [0.0] + [47.0] * 255          # shift 5 dB -> 3500 units
        result = rec.fit_record_range(record, param_units=self._units(volume=16000))
        self.assertTrue(result.applied)
        self.assertEqual(result.volume_units, 3500)
        self.assertEqual(result.param_units["1280"][3], 16383, "stored value clamps at the rail")
        self.assertEqual(result.volume_value, 16383)

    def test_volume_saturation_exposes_requested_applied_and_flag(self):
        record = [0.0] + [47.0] * 255          # shift 5 dB -> 3500 units
        result = rec.fit_record_range(record, param_units=self._units(volume=16000))
        self.assertTrue(result.applied)
        self.assertEqual(result.volume_units, 3500)
        self.assertEqual(result.volume_before, 16000)
        self.assertEqual(result.volume_requested, 19500)
        self.assertEqual(result.param_units["1280"][3], 16383, "stored value clamps at the rail")
        self.assertEqual(result.volume_value, 16383)
        self.assertEqual(result.volume_applied, 383)
        self.assertTrue(result.volume_saturated)
        # legacy report shape is untouched
        self.assertEqual(list(result.as_dict()), ["applied", "shift_db", "volume_units",
                                                  "before_max_db", "before_mean_db",
                                                  "before_min_db"])

    def test_unsaturated_fit_reports_the_exact_compensation(self):
        record = [0.0] + [45.0] * 255
        result = rec.fit_record_range(record, param_units=self._units(volume=8000))
        self.assertFalse(result.volume_saturated)
        self.assertEqual(result.volume_before, 8000)
        self.assertEqual(result.volume_requested, 8000 + result.volume_units)
        self.assertEqual(result.volume_applied, result.volume_units)

    def test_missing_writable_volume_field_is_an_error(self):
        record = [0.0] + [45.0] * 255
        with self.assertRaises(rec.RecordError) as ctx:
            rec.fit_record_range(record, param_units={"1536": [0, 0, 0, 0]})
        self.assertIn("no writable Volume field", str(ctx.exception))
        # the root adapter maps it onto the CLI refusal with the same text
        mapped = nk.Refusal(str(ctx.exception))
        self.assertIn("recompile the table", str(mapped))

    def test_source_param_units_are_never_mutated_in_place(self):
        record = [0.0] + [45.0] * 255
        units = self._units()
        before = copy.deepcopy(units)
        rec.fit_record_range(record, param_units=units)
        self.assertEqual(units, before)


class FitNamingTest(unittest.TestCase):
    """The two fit operations are named distinctly; --fit-record does nothing."""

    def test_range_fit_and_spectral_refinement_are_different_operations(self):
        self.assertTrue(hasattr(rec, "fit_record_range"))       # range fit: here
        from nam2krig import record_fit
        self.assertTrue(hasattr(record_fit, "refine_record"))   # fine refinement: separate module
        self.assertFalse(hasattr(rec, "refine_record"),
                         "record.py must not absorb the spectral refinement")

    def test_fit_record_cli_flag_is_accepted_and_inert(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            req = nk.parse_request(["--nam", "a.nam", "--out", "a.krig", "--fit-record"])
        self.assertTrue(req.fit_record)          # spelling still accepted (until task 10)
        req2 = nk.parse_request(["--nam", "a.nam", "--out", "a.krig", "--record-fit"])
        self.assertTrue(req2.record_fit)         # the real experiment's flag

    def test_fit_record_warns_on_stderr(self):
        """The deprecated spelling says so once, on stderr; the clean path stays quiet."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            nk.parse_request(["--nam", "a.nam", "--out", "a.krig", "--fit-record"])
        self.assertIn("--fit-record is deprecated", err.getvalue())
        quiet = io.StringIO()
        with contextlib.redirect_stderr(quiet):
            nk.parse_request(["--nam", "a.nam", "--out", "a.krig"])
        self.assertEqual(quiet.getvalue(), "")


class FineInterpolationTest(unittest.TestCase):
    """Fine calibration interpolation runs only when spectral refinement is enabled."""

    def _table_with_fine_rows(self):
        table = _flat_table()
        for r in table["gain_flat_for_ds"]["rows"]:
            r["p_flat_fine_db"] = [1.0, 2.0]
        return table

    def test_fixed_gain_skips_the_fine_grid_when_disabled(self):
        table = self._table_with_fine_rows()
        p_nam = [0.0] + [20.0] * 255
        on = rec.compose_fixed_gain(p_nam, table, 9000)            # default: enabled
        off = rec.compose_fixed_gain(p_nam, table, 9000, want_fine=False)
        self.assertIsNotNone(on["p_flat_fine_db"])
        self.assertEqual(len(on["p_flat_fine_db"]), 2)
        self.assertIsNone(off["p_flat_fine_db"])
        self.assertEqual(on["record"], off["record"])              # the record never depends on it

    def test_cell_gain_skips_the_fine_grid_when_disabled(self):
        table = self._table_with_fine_rows()
        cc = {"rows": [{"gain": 2000, "p_flat_db": [0.0] + [-4.0] * 255,
                        "p_flat_fine_db": [3.0, 4.0]},
                       {"gain": 8000, "p_flat_db": [0.0] + [-6.0] * 255,
                        "p_flat_fine_db": [3.0, 4.0]}],
              "gain_min": 2000, "gain_max": 8000, "level_offset_db": 0.0, "shelf_db": 0.0}
        p_nam = [0.0] + [10.0] * 255
        on = rec.compose_cell_gain(p_nam, table, "clean", cc, 5000)
        off = rec.compose_cell_gain(p_nam, table, "clean", cc, 5000, want_fine=False)
        self.assertIsNotNone(on["p_flat_fine_db"])
        self.assertIsNone(off["p_flat_fine_db"])


class CollisionProtectionTest(unittest.TestCase):
    """Outputs must never alias the renderer or a selected cabinet asset (disposable files)."""

    def test_out_cannot_alias_the_renderer(self):
        with tempfile.TemporaryDirectory() as d:
            core = Path(d) / "render"
            core.write_bytes(b"#!/bin/sh\nexit 0\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(Path(d) / "x.nam"), "--out", str(core),
                              "--cab", "off", "--nam-core", str(core)])
            self.assertEqual(rc, 2)
            self.assertIn("would overwrite an input", buf.getvalue())
            self.assertIn("--nam-core", buf.getvalue())

    def test_helper_labels_the_auto_selected_asset(self):
        with tempfile.TemporaryDirectory() as d:
            asset = Path(d) / "cab.kpreset"
            asset.write_bytes(b"asset")
            req = nk.parse_request(["--nam", str(Path(d) / "x.nam"), "--out", str(asset)])
            paths = nk.resolve_paths(req)
            with self.assertRaises(nk.Refusal) as ctx:
                check_input_collision(paths, "the cabinet asset", asset)
            self.assertIn("would overwrite an input", str(ctx.exception))
            self.assertIn("the cabinet asset", str(ctx.exception))


class AdapterMappingTest(unittest.TestCase):
    def test_root_adapters_map_module_errors_to_refusals(self):
        table = _flat_table()
        table.pop("gain_flat_for_ds")
        table["gain_flat"] = None
        # the pipeline seam maps the record module's error onto the CLI refusal type
        with self.assertRaises(nk.Refusal) as ctx:
            converter.compose_fixed_gain([0.0] + [10.0] * 255, table, 9000)
        self.assertIn("per-Gain record needs", str(ctx.exception))

    def test_load_table_refusals_keep_their_wording(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(calibration.CalibrationError) as ctx:
            calibration.load_table(Path(d) / "nope.json", 44100)
        self.assertIn("characterisation table not found", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
