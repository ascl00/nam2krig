"""Exercise the optional stage with synthetic source power and measured knees."""
from dataclasses import fields, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import tempfile

from nam2krig import (attempts, build_rig as br, calibration, converter, drive_correction as dc,
                      drive_measurement as dm, drive_prediction as dp, gen_container, record)
from nam2krig.errors import Refusal
from nam2krig.request import resolve_paths
from support import nk


def request(*opts):
    return nk.parse_request_legacy(["--nam", "unused.nam", "--out", "unused.krig", *opts])


class DriveOptions(TestCase):
    def test_opt_in_and_conflicts_before_work(self):
        self.assertFalse(request().drive_correction)
        for args in (("--drive", "cool"), ("--record-json", "missing.json")):
            with self.assertRaisesRegex(Refusal, "conflicts"):
                converter.convert_legacy(request("--drive-correction", *args))

    def test_no_calibration_clobber(self):
        req = request("--drive-correction")
        for field in ("out", "report_json"):
            with self.assertRaisesRegex(Refusal, "drive calibration"):
                resolve_paths(replace(req, **{field: dp.calibration_path()}))

    def test_volume_limits_and_makeup(self):
        support = dp.load_calibration().cells["clean"]
        for peak, expected in [(26, 0), (26.01, 1), (33, 7), (36, 10), (36.1, None), (43, None)]:
            curve, protection = dc.compose_candidate(
                [peak]*256, [0.]*256, [0.]*256, {"level_offset_db": 0}, support)
            if expected is None:
                self.assertIsNone(curve)
            else:
                self.assertEqual(curve[1], peak)
                self.assertEqual(protection.amp_after, 7160 - 700*expected)
                self.assertEqual(protection.rig_after, 8192 + round(8192*min(expected, 6)/12))

    def test_stock_range_fit_is_verified_separately(self):
        support = dp.load_calibration().cells["clean"]
        shifted = [0., 42.] + [-1.]*254
        settings = dp.DriveSettings(amp_volume=7860, rig_volume=8192,
                                    record_bank_sha256=sha256(br.computed_block(br.db_to_bins(shifted))).hexdigest())
        base = {"record": [0., 43.] + [0.]*254}
        fit = {"applied": True, "volume_units": 700}
        self.assertTrue(dc.baseline_matches(base, fit, 0, settings, support))
        self.assertFalse(dc.baseline_matches(base, fit, 0, replace(settings, amp_volume=7160), support))


class CorrectionStage(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.req = request("--drive-correction")
        cal = calibration.Calibration.load(self.req.table, 44100, 14336)
        container = d / "source.krig"
        container.write_bytes(gen_container.generate())
        cab = SimpleNamespace(requested="auto", measured=True, measured_class="cab_out",
                              effective="off", codes=["measured-cab-out"])
        self.loaded = SimpleNamespace(req=replace(self.req, cab="off"), cal=cal, cab_add=None,
                                      cab_decision=cab, container_path=container, container_generated=True,
                                      work=d, nam_rate=48000, nam_core=None)
        flat = record.compose_cell_gain([0.]*256, cal.row, "high", cal.row["clean_cell"], 12000)
        self.rendered = SimpleNamespace(p_nam=flat["p_flat_db"])
        spec = SimpleNamespace(gain=None, cell=None, ds=None, clean_ds=None, legacy_chain=False, hot_alt=None)
        a = attempts.AttemptResult(**{f.name: None for f in fields(attempts.AttemptResult)})
        a = replace(a, table=cal.row, record=[0.]*256, gain_override=12000, spec=spec,
                    gain_mode="compression", gain_prov={"cell": "high", "mode": "compression"})
        stock = converter.Selected(**{f.name: None for f in fields(converter.Selected)})
        self.stock = replace(stock, attempt=a, history=[{"outcome": "ok"}], gain_mode="compression")
        support = dp.load_calibration().cells["high"]
        knees = {hz: next(k.knee_dbfs for k in knots if k.gain == 12000) - 2
                 for hz, knots in support.knots.items()}
        self.obs = dm.DriveMeasurements(**{f.name: None for f in fields(dm.DriveMeasurements)})
        self.obs = replace(self.obs, knees_dbfs=knees, observations=(), status="ok", valid=True)

    def apply(self, stock=None, **opts):
        return converter.apply_drive_correction(replace(self.req, **opts), self.loaded,
                                                self.rendered, stock or self.stock)

    def test_lazy_skips(self):
        with mock.patch.object(dm, "measure_drive_knees") as probe:
            for kwargs in (dict(fixed_gain=6000), dict(force=True), dict(gain="map"), dict(ds=8192),
                           dict(record_fit=True), dict(volume_db=-2), dict(cab="off"), dict(gate=0),
                           dict(container=Path("custom")), dict(table=Path("custom"))):
                selected = self.apply(**kwargs)
                self.assertIs(selected.attempt, self.stock.attempt)
                self.assertEqual(selected.correction["status"], "skipped")
            self.assertEqual(self.apply(replace(self.stock, cab_row={})).correction["reason"],
                             "cab_route_not_validated")
            self.assertEqual(self.apply(replace(self.stock, history=[])).correction["reason"],
                             "fallback_or_retry")
            self.loaded.nam_rate = 44100
            self.assertEqual(self.apply().correction["reason"], "unsupported_rate")
            probe.assert_not_called()

    def test_missing_asset_refuses(self):
        with (mock.patch.object(dp, "calibration_path", return_value=self.loaded.work / "missing.json"),
              self.assertRaisesRegex(Refusal, "asset not found")):
            self.apply()

    def test_measure_once_and_verify_all_banks(self):
        with mock.patch.object(dm, "measure_drive_knees", return_value=self.obs) as probe:
            selected = self.apply()
            probe.assert_called_once()
        trace = selected.correction
        self.assertTrue(trace["applied"], trace.get("reason"))
        self.assertEqual(self.stock.attempt.record, [0.]*256)
        self.assertEqual(trace["expected_banks"]["0x11"], trace["expected_banks"]["0x41"])
        self.assertEqual(trace["stock_banks"]["0x31"], trace["expected_banks"]["0x31"])
        dst = self.loaded.work / "candidate.krig"
        a = selected.attempt
        converter.build_rig(a.record, a.table, self.loaded.container_path, dst,
                            drive=selected.drive_entry, gain_override=a.gain_override,
                            gate=converter.DEFAULT_GATE, rig_volume=trace["protection"]["rig_after"])
        dc.verify_candidate(dst, trace)
        with self.assertRaisesRegex(Refusal, "read-back"):
            dc.verify_candidate(dst, dict(trace, expected_banks=trace["stock_banks"]))

    def test_unknown_cell_falls_back_without_probing(self):
        bad = replace(self.stock, attempt=replace(
            self.stock.attempt, gain_prov={"cell": "weird", "mode": "compression"}))
        with mock.patch.object(dm, "measure_drive_knees") as probe:
            selected = self.apply(bad)
        self.assertIs(selected.attempt, bad.attempt)
        self.assertEqual(selected.correction["status"], "fallback_stock")
        self.assertEqual(selected.correction["reason"], "unsupported_cell")
        probe.assert_not_called()

    def test_analysis_failed_refuses(self):
        bad = dm.DriveObservation(frequency_hz=440, knee_dbfs=None, status="invalid",
                                  reason="analysis_failed", crossing_count=0, valid=False,
                                  cache_hit=False, cache_key=None, stimulus_sha256=None)
        with (mock.patch.object(dm, "measure_drive_knees",
                                return_value=replace(self.obs, status="invalid", valid=False,
                                                     reason="analysis_failed",
                                                     observations=(bad,))),
              self.assertRaisesRegex(Refusal, "analysis_failed")):
            self.apply()

    def test_invalid_window_retains_stock_but_bad_rate_refuses(self):
        invalid = replace(self.obs, status="invalid", valid=False, reason="window_not_settled")
        with mock.patch.object(dm, "measure_drive_knees", return_value=invalid):
            selected = self.apply()
            self.assertIs(selected.attempt, self.stock.attempt)
            self.assertEqual(selected.correction["reason"], "window_not_settled")
        bad = dm.DriveObservation(frequency_hz=440, knee_dbfs=None, status="invalid",
                                  reason="rate_mismatch", crossing_count=0, valid=False,
                                  cache_hit=False, cache_key=None, stimulus_sha256=None)
        with (mock.patch.object(dm, "measure_drive_knees", return_value=replace(invalid, observations=(bad,))),
              self.assertRaisesRegex(Refusal, "rate_mismatch")):
            self.apply()
