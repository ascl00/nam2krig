"""Fixtureless tests for `src/nam2krig/drive_prediction.py` and its exporter."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from nam2krig import drive_prediction as dp

ROOT = Path(__file__).resolve().parents[1]
ASSET_PATH = ROOT / "char" / "drive_correction_v1.json"
FLAT_DRIVE_SHA = "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4"
CLEAN_RECORD_SHA = "a54a99e7f3ce237a882024eb05276cc247ea7148410067da39b750ed2e73d7bb"
HIGH_RECORD_SHA = "5d41100b5c94eaf2434e9c46454c81dda843b44b089d6e9c8deda95e80d4b193"
DIRECT_UNIT = (1, 1, 0, 8192, 8192, 8192, 8192, 0, 127)
CAB_UNIT = (1, 1, 1, 8192, 8192, 8192, 8192, 0, 127)
KNEES = {440: -23.3, 880: -29.3, 1760: -35.5}


def _load_exporter():
    spec = importlib.util.spec_from_file_location(
        "export_drive_calibration", ROOT / "tools" / "export_drive_calibration.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _raw_asset() -> dict:
    return json.loads(ASSET_PATH.read_text(encoding="utf-8"))


def _clean_settings(**overrides) -> dp.DriveSettings:
    values = dict(
        cell="clean", gain=3917, ds=8192, definition=8192, gate_playback=10100,
        cab_enable=0, unit_1536=DIRECT_UNIT, drive_bank_sha256=FLAT_DRIVE_SHA,
    )
    values.update(overrides)
    return dp.DriveSettings(**values)


def _high_settings(**overrides) -> dp.DriveSettings:
    values = dict(
        cell="high", gain=9000, ds=14336, definition=12288, gate_playback=10100,
        cab_enable=0, unit_1536=DIRECT_UNIT, drive_bank_sha256=FLAT_DRIVE_SHA,
    )
    values.update(overrides)
    return dp.DriveSettings(**values)


class LoaderAndAssetTest(unittest.TestCase):
    def test_tracked_asset_loads_and_is_complete(self):
        cal = dp.load_calibration()
        self.assertEqual(cal.schema, "nam2krig-drive-calibration/1")
        self.assertEqual(cal.asset_version, "drive-correction-v1")
        self.assertEqual(cal.binary_rate_hz, 44100)
        self.assertEqual(cal.bins, 256)
        self.assertEqual(cal.drive_interpolation_hz, (220.0, 440.0, 880.0, 1760.0, 3520.0))
        self.assertEqual(cal.required_anchor_hz, (440, 880, 1760))
        self.assertEqual(cal.h, 13.0)
        self.assertEqual(cal.coordinate_limit_db, 13.0)
        self.assertEqual(cal.combination_l1_limit_db, 26.0)
        self.assertEqual(cal.linear_terms, dp.LINEAR_TERMS)
        self.assertEqual(cal.quadratic_terms, dp.QUADRATIC_TERMS)
        self.assertEqual(set(cal.cells), {"clean", "high"})
        self.assertEqual(cal.cells["clean"].ds, 8192)
        self.assertEqual(cal.cells["clean"].definition, 8192)
        self.assertEqual(cal.cells["high"].ds, 14336)
        self.assertEqual(cal.cells["high"].definition, 12288)
        self.assertEqual(cal.cells["clean"].calibrated_gains, (3500, 6000, 8000))
        self.assertEqual(cal.cells["high"].calibrated_gains, (8000, 10000, 12000, 13500))
        self.assertEqual(cal.cells["clean"].parent_gain, 5994)
        self.assertEqual(cal.cells["high"].parent_gain, 13102)
        self.assertEqual(cal.supported_routes["direct_amp"]["authorized"], True)
        self.assertEqual(cal.supported_routes["cab_on"]["authorized"], False)
        self.assertEqual(len(cal.asset_sha256), 64)
        for cell in cal.cells.values():
            for hz in (440, 880, 1760):
                knots = cell.knots[hz]
                self.assertEqual([k.gain for k in knots], sorted({k.gain for k in knots}))
                self.assertTrue(all(k.knee_dbfs == k.knee_dbfs for k in knots))
                self.assertEqual([k.gain for k in knots if k.is_parent], [cell.parent_gain])
            for entry in cell.coefficients:
                self.assertEqual(entry.h, 13.0)
                self.assertEqual(entry.coordinate_limit_db, 13.0)
                self.assertEqual(entry.combination_l1_limit_db, 26.0)
                self.assertEqual(len(entry.linear), 256)
                self.assertEqual(len(entry.quadratic), 256)
                self.assertTrue(all(len(row) == 3 for row in entry.linear))
                self.assertTrue(all(len(row) == 9 for row in entry.quadratic))
                self.assertEqual(entry.linear[0], (0.0, 0.0, 0.0))
                self.assertEqual(entry.quadratic[0], (0.0,) * 9)

    def test_asset_strips_research_identifiers_paths_and_raw_curves(self):
        raw = _raw_asset()
        text = ASSET_PATH.read_text(encoding="utf-8")
        for forbidden in ("subject_id", "out/research", "/Users/", "source_file",
                          "classification_file", "curve_id", "design_curves",
                          "created_utc", "role"):
            self.assertNotIn(forbidden, text)
        self.assertNotIn("n04", text)
        self.assertNotIn('"003"', text)
        self.assertEqual(raw["provenance"]["q2_freeze_sha256"],
                         dp.EXPECTED_KNOT_SOURCE_PINS["q2_freeze_sha256"])
        self.assertEqual(raw["provenance"]["r_build_freeze_sha256"],
                         dp.EXPECTED_KNOT_SOURCE_PINS["r_build_freeze_sha256"])

    def test_exporter_deterministic_bytes_and_pin_failure(self):
        exporter = _load_exporter()
        raw = _raw_asset()
        first = exporter.serialize_asset(raw)
        second = exporter.serialize_asset(copy.deepcopy(raw))
        self.assertEqual(first, second)
        self.assertEqual(first, ASSET_PATH.read_bytes())
        self.assertEqual(exporter.asset_content_sha256(raw),
                         dp.validate_calibration(raw).asset_sha256)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(exporter.ExportError):
                exporter.build_asset(Path(td))
            q2 = Path(td) / "q2"
            r = Path(td) / "r"
            q2.mkdir()
            r.mkdir()
            (q2 / "freeze_manifest.json").write_text("{}", encoding="utf-8")
            (r / "build_freeze.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(exporter.ExportError) as ctx:
                exporter.build_asset(Path(td))
        self.assertIn("pin", str(ctx.exception))

    def test_corrupt_assets_fail_clearly(self):
        base = _raw_asset()

        def bad(mutator):
            raw = copy.deepcopy(base)
            mutator(raw)
            with self.assertRaises(dp.DriveCalibrationError):
                dp.validate_calibration(raw)

        bad(lambda d: d.update(schema="wrong"))
        bad(lambda d: d.update(asset_version="wrong"))
        bad(lambda d: d.update(binary_rate_hz=48000))
        bad(lambda d: d.update(bins=128))
        bad(lambda d: d.update(h=6.0))
        bad(lambda d: d.update(coordinate_limit_db=6.0))
        bad(lambda d: d.update(combination_l1_limit_db=13.0))
        bad(lambda d: d["linear_terms"].reverse())
        bad(lambda d: d["quadratic_terms"].reverse())
        bad(lambda d: d["required_anchor_hz"].pop())
        bad(lambda d: d.pop("units"))
        bad(lambda d: d["cells"].pop("high"))
        bad(lambda d: d["cells"]["clean"]["settings"].update(ds=14336))
        bad(lambda d: d["cells"]["clean"]["settings"].update(definition=12288))
        bad(lambda d: d["cells"]["clean"]["settings"].update(cab_enable=1))
        bad(lambda d: d["cells"]["clean"]["settings"].update(unit_1536=CAB_UNIT))
        bad(lambda d: d["cells"]["clean"]["settings"].update(accepted_playback_gate=[10100]))
        bad(lambda d: d["cells"]["clean"]["settings"].update(flat_drive_sha256="0" * 64))
        bad(lambda d: d["cells"]["clean"].update(cell="high"))
        bad(lambda d: d["cells"]["clean"].update(parent_gain=6000))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0].update(h=6.0))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0].update(coordinate_limit_db=12.0))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0].update(combination_l1_limit_db=24.0))
        bad(lambda d: d["cells"]["clean"]["coefficients"].pop(1))
        bad(lambda d: d["cells"]["clean"]["coefficients"].reverse())
        bad(lambda d: d["cells"]["clean"]["coefficients"][0]["linear"][1].append(0.0))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0]["quadratic"][1].__setitem__(0, float("nan")))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0]["linear"][0].__setitem__(0, 1.0))
        bad(lambda d: d["cells"]["clean"]["coefficients"][0]["linear"].pop())
        bad(lambda d: d["cells"]["clean"]["knots"]["440"].pop())
        bad(lambda d: d["cells"]["clean"]["knots"]["440"][0].update(gain=3000))
        bad(lambda d: d["cells"]["clean"]["knots"]["440"][1].update(knee_dbfs=-999.0))
        bad(lambda d: d["cells"]["clean"]["knots"]["440"][0].update(status="ambiguous"))
        bad(lambda d: d["cells"]["clean"]["knots"]["440"][0].update(is_parent=True))
        bad(lambda d: d["cells"]["clean"]["knots"]["440"].pop())
        bad(lambda d: d["nam_development_ranges_dbfs"].pop("440"))
        bad(lambda d: d["provenance"].update(q2_freeze_sha256="0" * 64))
        bad(lambda d: d["supported_routes"]["direct_amp"].update(authorized=False))
        bad(lambda d: d["cells"]["clean"]["settings"].update(amp_volume=True))


class PureNumericTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = dp.load_calibration()

    def test_drive_curve_zero_endpoints_log_interpolation_and_dc(self):
        zeros = dp.drive_curve_from_anchors([0.0, 0.0, 0.0])
        self.assertEqual(len(zeros), 256)
        self.assertTrue(all(v == 0.0 for v in zeros))
        curve = dp.drive_curve_from_anchors([1.0, 2.0, -3.0])
        self.assertEqual(len(curve), 256)
        self.assertEqual(curve[0], 0.0)
        # Bins below/at 220 Hz and above/at 3520 Hz stay zero.
        for i in range(0, 3):
            self.assertEqual(curve[i], 0.0)
        for i in range(41, 256):
            self.assertEqual(curve[i], 0.0)
        hz3 = 3 * 44100 / 512
        expected3 = ((math.log2(hz3) - math.log2(220.0))
                     / (math.log2(440.0) - math.log2(220.0)))
        self.assertAlmostEqual(curve[3], expected3, places=12)
        self.assertTrue(all(math.isfinite(v) for v in curve))

    def test_coordinate_flags_boundaries_and_per_axis_flags(self):
        cases = [
            ([0, 0, 0], True, False, False, False),
            ([13, -13, 0], True, True, False, False),
            ([8, 8, 8], True, False, False, False),
            ([13, 0, 0], True, True, False, False),
            ([14, 0, 0], False, False, True, False),
            ([10, 10, 10], False, False, False, True),
            ([14, -14, 1], False, False, True, True),
        ]
        for xyz, inside, boundary, coord, combo in cases:
            with self.subTest(xyz=xyz):
                flags = dp.coordinate_flags(xyz, h=13.0)
                self.assertTrue(flags["valid"])
                self.assertEqual(flags["inside_sampled_region"], inside)
                self.assertEqual(flags["outside_sampled_region"], not inside)
                self.assertEqual(flags["at_sampled_region_boundary"], boundary)
                self.assertEqual(flags["coordinate_beyond_h"], coord)
                self.assertEqual(flags["combination_outside_sampled_region"], combo)
                for idx, hz in enumerate(("440", "880", "1760")):
                    self.assertEqual(flags["axis_beyond_h"][hz], abs(xyz[idx]) > 13.0 + 1e-9)
        self.assertFalse(dp.coordinate_flags([float("nan"), 0, 0])["valid"])
        self.assertFalse(dp.coordinate_flags([0, 0, 0], h=0)["valid"])

    def test_change_and_flat_composition_dc_and_order(self):
        anchors = (2.0, -3.0, 4.0)
        zero_change = dp.predict_change_db(
            self.cal.cells["clean"].coefficients[0].quadratic, (0.0, 0.0, 0.0),
            "quadratic", expected_h=13.0)
        self.assertEqual(zero_change, [0.0] * 256)
        coeff = self.cal.cells["clean"].coefficients[0].quadratic
        change = dp.predict_change_db(coeff, anchors, "quadratic", expected_h=13.0)
        x1, x2, x3 = anchors
        row = coeff[1]
        expected1 = (row[0] * x1 + row[1] * x2 + row[2] * x3
                     + row[3] * x1 * x1 + row[4] * x2 * x2 + row[5] * x3 * x3
                     + row[6] * x1 * x2 + row[7] * x1 * x3 + row[8] * x2 * x3)
        self.assertEqual(change[0], 0.0)
        self.assertEqual(change[1], expected1)
        base = [0.0] + [10.0 + i * 0.25 for i in range(1, 256)]
        flat = dp.predict_flat_db(base, coeff, anchors, "quadratic", expected_h=13.0)
        self.assertEqual(flat[0], 0.0)
        self.assertEqual(flat[1], base[1] + change[1])
        with self.assertRaises(ValueError):
            dp.predict_change_db({"h": 13.0, "quadratic": coeff}, anchors,
                                 "quadratic", expected_h=6.0)
        with self.assertRaises(ValueError):
            dp.predict_change_db(coeff, (float("nan"), 0.0, 0.0), "quadratic")
        with self.assertRaises(ValueError):
            dp.predict_flat_db([0.0] * 255, coeff, anchors, "quadratic")

    def test_gain_bracket_interpolation_and_failures(self):
        exact = dp.interpolate_coefficients(self.cal, "clean", 6000, "quadratic",
                                            expected_h=13.0)
        self.assertEqual(exact["status"], "supported")
        self.assertTrue(exact["exact_gain"])
        self.assertEqual(exact["bracket_low_gain"], 6000.0)
        self.assertEqual(exact["bracket_high_gain"], 6000.0)
        self.assertEqual(exact["t"], 0.0)
        entry = self.cal.cells["clean"].coefficient_entry(6000)
        assert entry is not None
        self.assertEqual(exact["coefficients"], [list(r) for r in entry.quadratic])
        mid = dp.interpolate_coefficients(self.cal, "clean", 5000, "linear",
                                          expected_h=13.0)
        self.assertEqual(mid["status"], "supported")
        self.assertFalse(mid["exact_gain"])
        self.assertEqual(mid["bracket_low_gain"], 3500.0)
        self.assertEqual(mid["bracket_high_gain"], 6000.0)
        self.assertAlmostEqual(mid["t"], 1500 / 2500)
        lo = self.cal.cells["clean"].coefficient_entry(3500)
        hi = self.cal.cells["clean"].coefficient_entry(6000)
        assert lo is not None and hi is not None
        t = 1500 / 2500
        for j in range(3):
            self.assertAlmostEqual(
                mid["coefficients"][1][j],
                lo.linear[1][j] + t * (hi.linear[1][j] - lo.linear[1][j]))
        high_mid = dp.interpolate_coefficients(self.cal, "high", 9000, "quadratic",
                                               expected_h=13.0)
        self.assertEqual(high_mid["status"], "supported")
        self.assertEqual(high_mid["bracket_low_gain"], 8000.0)
        self.assertEqual(high_mid["bracket_high_gain"], 10000.0)
        self.assertEqual(high_mid["t"], 0.5)
        for gain, reason in ((7999, "gain_below_calibrated_bracket"),
                             (13501, "gain_above_calibrated_bracket")):
            bad = dp.interpolate_coefficients(self.cal, "high", gain, "quadratic",
                                              expected_h=13.0)
            self.assertEqual(bad["status"], "unsupported")
            self.assertIn(reason, bad["reasons"])
        self.assertEqual(dp.interpolate_coefficients(
            self.cal, "clean", 9000, "linear", expected_h=13.0)["status"], "unsupported")
        self.assertEqual(dp.interpolate_coefficients(
            self.cal, "clean", 6000, "linear", expected_h=6.0)["status"], "unsupported")
        self.assertEqual(dp.interpolate_coefficients(
            self.cal, "missing", 6000, "linear")["status"], "unsupported")
        self.assertEqual(dp.interpolate_coefficients(
            self.cal, "clean", 6000.5, "linear")["status"], "unsupported")
        self.assertEqual(dp.interpolate_coefficients(
            self.cal, "clean", True, "linear")["status"], "unsupported")

    def test_design_anchor_points_shape(self):
        pts = dp.design_anchor_points(13.0)
        self.assertEqual(len(pts), 19)
        self.assertEqual(pts[0], ("zero", (0.0, 0.0, 0.0)))
        self.assertTrue(all(len(a) == 3 for _, a in pts))
        self.assertEqual(sum(1 for label, _ in pts if label.startswith("pair_")), 12)


class PredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = dp.load_calibration()

    def test_clean_prediction_fields_mapping_immutability_and_flags(self):
        pred = dp.predict_drive(_clean_settings(), KNEES, self.cal)
        self.assertEqual(pred.status, "supported")
        self.assertTrue(pred.usable)
        self.assertTrue(pred.supported)
        self.assertIsNone(pred.reason)
        self.assertEqual(pred.reasons, ())
        self.assertEqual(pred.route, "direct_amp")
        self.assertTrue(pred.route_eligible)
        self.assertIsNone(pred.route_reason)
        self.assertEqual(pred.asset_version, "drive-correction-v1")
        self.assertEqual(pred.asset_sha256, self.cal.asset_sha256)
        self.assertEqual(list(pred.stock_knees), [440, 880, 1760])
        self.assertEqual(list(pred.anchors), [440, 880, 1760])
        self.assertTrue(all(pred.stock_knees[hz] is not None for hz in (440, 880, 1760)))
        for hz in (440, 880, 1760):
            self.assertEqual(pred.anchors[hz], pred.stock_knees[hz] - KNEES[hz])
        self.assertEqual(pred.anchors_full_db[0], 0.0)
        self.assertEqual(pred.anchors_full_db[4], 0.0)
        self.assertEqual(len(pred.drive_bins), 256)
        self.assertEqual(len(pred.flat_changes), 256)
        self.assertEqual(pred.drive_bins[0], 0.0)
        self.assertEqual(pred.flat_changes[0], 0.0)
        self.assertEqual(len(pred.bin_hz), 256)
        self.assertEqual(pred.bin_hz[1], 44100 / 512)
        self.assertIsNotNone(pred.bracket)
        self.assertEqual(pred.bracket.low_gain, 3500.0)
        self.assertEqual(pred.bracket.high_gain, 6000.0)
        self.assertAlmostEqual(pred.bracket.t, (3917 - 3500) / (6000 - 3500))
        self.assertIsNotNone(pred.drive_domain)
        self.assertTrue(pred.drive_domain.passed)
        self.assertFalse(pred.drive_extrapolated)
        self.assertEqual(pred.flags["440_record_matches_calibration_parent"], None)
        self.assertEqual(pred.flags["440_record_transfer_required"], None)
        self.assertFalse(pred.flags["calibration_parent_overlap"])
        self.assertFalse(pred.flags["out_of_development_range"])
        self.assertIn("missing_record_bank_hash", pred.warnings)
        self.assertEqual(pred.settings_used["cell"], "clean")
        self.assertEqual(pred.settings_used["gain"], 3917)
        with self.assertRaises(FrozenInstanceError):
            pred.status = "fallback_stock"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            _clean_settings().gain = 1  # type: ignore[misc]

    def test_high_and_clean_8000_selected_cell_and_brackets(self):
        clean8 = dp.predict_drive(
            _clean_settings(gain=8000),
            {440: -42.0, 880: -44.4, 1760: -45.3}, self.cal)
        high8 = dp.predict_drive(
            _high_settings(gain=8000),
            {440: -48.8, 880: -53.6, 1760: -56.7}, self.cal)
        self.assertEqual(clean8.status, "supported")
        self.assertEqual(high8.status, "supported")
        self.assertEqual(clean8.bracket.exact_gain, True)
        self.assertEqual(high8.bracket.exact_gain, True)
        self.assertEqual(clean8.flat_changes, tuple(
            dp.predict_change_db(self.cal.cells["clean"].coefficient_entry(8000).quadratic,
                                 (clean8.anchors[440], clean8.anchors[880], clean8.anchors[1760]),
                                 "quadratic", expected_h=13.0)))
        self.assertEqual(high8.flat_changes, tuple(
            dp.predict_change_db(self.cal.cells["high"].coefficient_entry(8000).quadratic,
                                 (high8.anchors[440], high8.anchors[880], high8.anchors[1760]),
                                 "quadratic", expected_h=13.0)))
        self.assertNotEqual(clean8.flat_changes, high8.flat_changes)
        self.assertNotEqual(clean8.stock_knees, high8.stock_knees)
        mid = dp.predict_drive(
            _high_settings(gain=11000),
            {440: -63.6, 880: -68.4, 1760: -71.5}, self.cal)
        self.assertEqual(mid.status, "supported")
        self.assertEqual(mid.bracket.low_gain, 10000.0)
        self.assertEqual(mid.bracket.high_gain, 12000.0)
        self.assertEqual(mid.bracket.t, 0.5)
        self.assertEqual(mid.bracket.exact_gain, False)

    def test_parent_gain_flags_and_record_volume_flags(self):
        parent = dp.predict_drive(
            _clean_settings(gain=5994, record_bank_sha256=CLEAN_RECORD_SHA,
                            amp_volume=7160, rig_volume=8192), KNEES, self.cal)
        self.assertEqual(parent.status, "supported")
        self.assertTrue(parent.flags["calibration_parent_overlap"])
        self.assertTrue(parent.flags["440_calibration_parent_gain_exact"])
        self.assertTrue(parent.flags["440_record_matches_calibration_parent"])
        self.assertFalse(parent.flags["440_record_transfer_required"])
        self.assertEqual(parent.warnings, ())
        transfer = dp.predict_drive(
            _clean_settings(record_bank_sha256="0" * 64, amp_volume=1, rig_volume=2),
            KNEES, self.cal)
        self.assertEqual(transfer.status, "supported")
        self.assertFalse(transfer.flags["440_record_matches_calibration_parent"])
        self.assertTrue(transfer.flags["440_record_transfer_required"])
        self.assertTrue(transfer.flags["440_amp_volume_differs_from_parent"])
        self.assertTrue(transfer.flags["440_rig_volume_differs_from_parent"])
        self.assertIn("record_differs_from_calibration_parent_transfer_assumed",
                      transfer.warnings)
        high_parent = dp.predict_drive(
            _high_settings(gain=13102, record_bank_sha256=HIGH_RECORD_SHA),
            {440: -73.9, 880: -78.6, 1760: -81.8}, self.cal)
        self.assertEqual(high_parent.status, "supported")
        self.assertTrue(high_parent.flags["calibration_parent_overlap"])

    def test_out_of_development_nam_range_flag(self):
        knees = {440: -79.0, 880: -80.0, 1760: -83.0}
        pred = dp.predict_drive(_high_settings(gain=13102), knees, self.cal)
        self.assertEqual(pred.status, "supported")
        self.assertTrue(pred.flags["out_of_development_range"])
        self.assertIn("nam_440_outside_development_range",
                      pred.flags["out_of_development_reasons"])

    def test_domain_guard_boundaries_fallback_flags_and_no_projection(self):
        basic = _high_settings(gain=13102)
        base = dp.predict_drive(basic, {
            440: -73.909228, 880: -78.661799, 1760: -81.835218}, self.cal)
        self.assertEqual(base.status, "supported")
        stocks = base.stock_knees
        # [13, -13, 0] -> max 13, L1 26: inside at the inclusive boundary.
        inside_knees = {
            440: stocks[440] - 13.0,
            880: stocks[880] + 13.0,
            1760: stocks[1760],
        }
        inside = dp.predict_drive(basic, inside_knees, self.cal)
        self.assertEqual(inside.status, "supported")
        self.assertTrue(inside.route_eligible)
        self.assertTrue(inside.drive_domain.inside_sampled_region)
        self.assertTrue(inside.drive_domain.at_sampled_region_boundary)
        self.assertFalse(inside.flags["axis_440_beyond_h"])
        self.assertFalse(inside.flags["combination_outside_sampled_region"])
        self.assertEqual(len(inside.drive_bins), 256)

        # [14, 0, 0] -> per-axis violation, stock fallback, flags preserved.
        axis_knees = {440: stocks[440] - 14.0, 880: stocks[880], 1760: stocks[1760]}
        axis = dp.predict_drive(basic, axis_knees, self.cal)
        self.assertEqual(axis.status, "fallback_stock")
        self.assertFalse(axis.usable)
        self.assertEqual(axis.reason, "drive_vector_outside_h13_admission")
        self.assertIsNone(axis.drive_bins)
        self.assertIsNone(axis.flat_changes)
        self.assertTrue(axis.drive_extrapolated)
        self.assertIsNotNone(axis.drive_domain)
        self.assertTrue(axis.flags["axis_440_beyond_h"])
        self.assertFalse(axis.flags["axis_880_beyond_h"])
        self.assertFalse(axis.flags["axis_1760_beyond_h"])
        self.assertTrue(axis.drive_domain.coordinate_beyond_h)
        self.assertFalse(axis.drive_domain.combination_outside_sampled_region)
        self.assertTrue(axis.drive_domain.axis_within_h["880"])
        self.assertIsNotNone(axis.bracket)
        self.assertIsNotNone(axis.anchors[440])

        # [10, 10, 10] -> combined L1 violation only.
        combo_knees = {
            440: stocks[440] - 10.0,
            880: stocks[880] - 10.0,
            1760: stocks[1760] - 10.0,
        }
        combo = dp.predict_drive(basic, combo_knees, self.cal)
        self.assertEqual(combo.status, "fallback_stock")
        self.assertIsNone(combo.drive_bins)
        self.assertIsNone(combo.flat_changes)
        self.assertTrue(combo.drive_extrapolated)
        self.assertFalse(combo.flags["coordinate_beyond_h"])
        self.assertTrue(combo.flags["combination_outside_sampled_region"])
        self.assertFalse(any(combo.flags[f"axis_{hz}_beyond_h"] for hz in ("440", "880", "1760")))
        self.assertAlmostEqual(combo.drive_domain.l1_norm_db, 30.0)

    def test_cab_route_is_distinct_never_rewritten_and_falls_back(self):
        cab = _clean_settings(cab_enable=1, unit_1536=CAB_UNIT)
        pred = dp.predict_drive(cab, KNEES, self.cal)
        self.assertFalse(pred.usable)
        self.assertEqual(pred.status, "fallback_stock")
        self.assertFalse(pred.route_eligible)
        self.assertEqual(pred.route, "cab_on")
        self.assertEqual(pred.route_reason, "cab_route_not_validated")
        self.assertIn("cab_route_not_validated", pred.reasons)
        self.assertIn("unsupported_cab_routing", pred.reasons)
        self.assertIsNone(pred.drive_bins)
        self.assertIsNone(pred.flat_changes)
        self.assertEqual(pred.settings_used["cab_enable"], 1)
        self.assertEqual(pred.settings_used["unit_1536"], list(CAB_UNIT))
        self.assertEqual(pred.settings.cab_enable, 1)
        self.assertEqual(pred.settings.unit_1536, CAB_UNIT)

        explicit_cab = _clean_settings(route="cab_on")
        pred2 = dp.predict_drive(explicit_cab, KNEES, self.cal)
        self.assertFalse(pred2.usable)
        self.assertFalse(pred2.route_eligible)
        self.assertEqual(pred2.route, "cab_on")
        self.assertIsNone(pred2.drive_bins)
        self.assertIsNone(pred2.flat_changes)
        self.assertEqual(pred2.settings_used["cab_enable"], 0)
        self.assertEqual(pred2.settings_used["route"], "cab_on")

    def test_missing_or_incompatible_settings_follow_stock_fallback(self):
        for settings, want_reason in (
            (None, "missing_settings"),
            ({}, "missing_settings"),
            (_clean_settings(ds=14336), "unsupported_ds"),
            (_clean_settings(ds=None), "missing_ds"),
            (_clean_settings(definition=12288), "unsupported_definition"),
            (_clean_settings(gate_playback=None), "missing_gate"),
            (_clean_settings(cab_enable=None), "missing_cab_setting"),
            (_clean_settings(unit_1536=None), "missing_routing"),
            (_clean_settings(drive_bank_sha256="0" * 64), "unsupported_nonflat_drive"),
            (_clean_settings(drive_bank_sha256=None), "missing_drive_bank"),
            (_clean_settings(cell="other"), "unsupported_cell"),
            (_clean_settings(cell=None), "missing_cell"),
            (_clean_settings(gain=True), "missing_or_invalid_gain"),
            (_clean_settings(gain=None), "missing_or_invalid_gain"),
            (_clean_settings(gain=3499), "missing_calibration_or_gain_bracket"),
            (_high_settings(gain=7999), "missing_calibration_or_gain_bracket"),
            (_high_settings(gain=13501), "missing_calibration_or_gain_bracket"),
        ):
            with self.subTest(settings=settings):
                pred = dp.predict_drive(settings, KNEES, self.cal)
                self.assertEqual(pred.status, "fallback_stock")
                self.assertFalse(pred.usable)
                self.assertIsNone(pred.drive_bins)
                self.assertIsNone(pred.flat_changes)
                self.assertEqual(pred.reason, want_reason, pred.reasons)
        # gate 0 is accepted by the frozen calibration support predicate.
        gate0 = dp.predict_drive(_clean_settings(gate_playback=0), KNEES, self.cal)
        self.assertEqual(gate0.status, "supported")

    def test_missing_malformed_and_out_of_range_nam_knees(self):
        base = dp.predict_drive(_clean_settings(), KNEES, self.cal)
        self.assertEqual(base.status, "supported")
        cases = [
            (None, "missing_nam_knees"),
            ({880: -29.3, 1760: -35.5}, "nam_440_nam_missing"),
            ({440: None, 880: -29.3, 1760: -35.5}, "nam_440_nam_missing"),
            ({440: float("nan"), 880: -29.3, 1760: -35.5}, "nam_440_nam_invalid_value"),
            ({440: float("inf"), 880: -29.3, 1760: -35.5}, "nam_440_nam_invalid_value"),
            ({440: True, 880: -29.3, 1760: -35.5}, "nam_440_nam_invalid_value"),
            ({440: "bad", 880: -29.3, 1760: -35.5}, "nam_440_nam_invalid_value"),
            ({440: -120.0, 880: -29.3, 1760: -35.5},
             "nam_440_nam_knee_outside_probe_range"),
            ({440: -5.0, 880: -29.3, 1760: -35.5},
             "nam_440_nam_knee_outside_probe_range"),
            ({440: {"knee_dbfs": -23.3, "status": "ambiguous"},
              880: -29.3, 1760: -35.5}, "nam_440_nam_nonunique_ambiguous"),
        ]
        for knees, want_reason in cases:
            with self.subTest(knees=knees):
                pred = dp.predict_drive(_clean_settings(), knees, self.cal)
                self.assertEqual(pred.status, "fallback_stock")
                self.assertFalse(pred.usable)
                self.assertIn(want_reason, pred.reasons)
                self.assertIsNone(pred.drive_bins)
                self.assertIsNone(pred.flat_changes)
        # A string numeric key and an unrelated extra key are accepted.
        accepted = dp.predict_drive(_clean_settings(), {
            "440": -23.3, "880": -29.3, 1760: -35.5, 311.13: -10.0}, self.cal)
        self.assertEqual(accepted.status, "supported")

    def test_extra_model_identity_fields_are_ignored_and_missing_calibration(self):
        base = dp.predict_drive(_clean_settings(), KNEES, self.cal)
        mapping = {
            "cell": "clean", "gain": 3917, "ds": 8192, "definition": 8192,
            "gate_playback": 10100, "cab_enable": 0, "unit_1536": list(DIRECT_UNIT),
            "drive_bank_sha256": FLAT_DRIVE_SHA, "subject_id": "secret",
            "model_path": "/private/model.nam", "model_sha256": "deadbeef",
        }
        predicted = dp.predict_drive(mapping, KNEES, self.cal)
        self.assertEqual(predicted.status, "supported")
        self.assertEqual(predicted.drive_bins, base.drive_bins)
        self.assertEqual(predicted.flat_changes, base.flat_changes)
        self.assertNotIn("subject_id", predicted.settings_used)
        self.assertNotIn("model_path", predicted.settings_used)
        missing = dp.predict_drive(_clean_settings(), KNEES, None)
        self.assertEqual(missing.status, "fallback_stock")
        self.assertEqual(missing.reason, "missing_calibration")
        self.assertIsNone(missing.asset_version)
        self.assertIsNone(missing.asset_sha256)
        # A corrupt mapping fails clearly rather than becoming a usable prediction.
        bad = _raw_asset()
        bad["h"] = 6.0
        with self.assertRaises(dp.DriveCalibrationError):
            dp.predict_drive(_clean_settings(), KNEES, bad)


if __name__ == "__main__":
    unittest.main()
