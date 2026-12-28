from __future__ import annotations

import contextlib
import io
import numpy as np
import os
import tempfile
import unittest

from pathlib import Path
from unittest import mock

from nam2krig import calibration
from nam2krig import converter
from nam2krig import decisions
from nam2krig import measurements

from support import NAM, nk, TABLE, _fake_run_writes_dest


class GainMapTest(unittest.TestCase):
    """`Gain = f(source H3 growth slope)`: one continuous, non-increasing map.

    Measured over the 215 fixed-Gain sources (44 far at the metric's per-source best Gain, 171
    near from the measured 12000-vs-8000 preference) and ear-confirmed: 8/8 far preferred the
    mapped lower Gain, 3/3 shoulder preferred 8000 over 12000.
    """

    def test_endpoints_and_clamps(self):
        self.assertEqual(decisions.gain_from_slope(-0.5), 12000)
        self.assertEqual(decisions.gain_from_slope(0.0), 12000)
        self.assertEqual(decisions.gain_from_slope(0.05), 12000)
        self.assertEqual(decisions.gain_from_slope(1.054), 6571)
        self.assertEqual(decisions.gain_from_slope(1.551), 6000)
        self.assertEqual(decisions.gain_from_slope(5.0), 6000)

    def test_monotone_non_increasing(self):
        prev = None
        for i in range(-50, 300):
            g = decisions.gain_from_slope(i / 100.0)
            if prev is not None:
                self.assertLessEqual(g, prev)
            prev = g

    def test_shoulder_is_the_ear_confirmed_8000(self):
        # round 2: 12000 vs 8000 was 3/3 for 8000 at slope 0.17-0.185; round 3: 8000 vs 6000 2:1
        for s in (0.13, 0.17, 0.185, 0.30, 0.49):
            self.assertLessEqual(decisions.gain_from_slope(s), 8000)
        self.assertEqual(decisions.gain_from_slope(0.13), 8000)
        self.assertEqual(decisions.gain_from_slope(0.49), 8000)

    def test_steep_sources_get_lower_values(self):
        self.assertLess(decisions.gain_from_slope(0.85), decisions.gain_from_slope(0.35))
        self.assertLess(decisions.gain_from_slope(0.35), decisions.gain_from_slope(0.10))

    def test_map_needs_per_gain_rows_at_the_rung(self):
        # compose_fixed_gain must use the p_flat rows measured at THIS ds, never another rung's
        t = {"ds": 12288, "gain_flat": {"ds": 16383, "rows": []},
             "gain_flat_for_ds": None, "gain_flat_rungs": [12288, 14336, 16383],
             "params": {"1280:4": 12000}, "reference_record_db": [0.0] * 256}
        with self.assertRaises(nk.Refusal) as cm:
            converter.compose_fixed_gain([None] + [30.0] * 255, t, 8000)
        self.assertIn("12288", str(cm.exception))

    def test_map_records_exist_at_the_three_rungs(self):
        # the shipped table carries p_flat(Gain) rows at 16383 / 14336 / 12288 — the hot row is
        # where 159 of the 215 fixed-Gain sources are built, and it had no rows (the 12288 defect)
        for ds in (16383, 14336, 12288):
            t = calibration.load_table(TABLE, 44100, ds)
            self.assertIsNotNone(t.get("gain_flat_for_ds"), f"no p_flat rows at --ds {ds}")
            self.assertEqual(len(t["gain_flat_for_ds"]["rows"]), 29)
        t = calibration.load_table(TABLE, 44100, 10240)
        self.assertIsNone(t.get("gain_flat_for_ds"))
        self.assertEqual(t.get("gain_flat_rungs"), [16383, 14336, 12288])


class FloorClampTest(unittest.TestCase):
    """A source *cleaner* than the compiled grid clamps to the floor instead of the hot base cell.

    Measured 2026-12-12 on a clean bass NAM: its playing-level H3 sits 0.18 dB below the clean
    cell's floor while the old fallback (`Gain` 12000) is 71 dB hotter — a 21 dB metric difference.
    The rail side keeps its validated fallback, so only `target < floor` clamps; an explicit
    `--gain h3` still refuses. No fixtures: the law and cell here are synthetic.
    """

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

    def test_below_the_floor_clamps_to_the_shipped_floor(self):
        got = decisions.gain_from_h3(self.LAW, -100.0, 0.0, clamp_out_of_range=True)
        self.assertEqual(got["clamped_at"], "min")
        self.assertEqual(got["gain"], 4000)
        self.assertLess(got["shortfall_dbc"], 0.0)

    def test_above_the_rail_still_refuses(self):
        with self.assertRaises(decisions.DecisionsError):
            decisions.gain_from_h3(self.LAW, 10.0, 0.0, clamp_out_of_range=True)

    def test_explicit_gain_still_refuses_below_the_floor(self):
        with self.assertRaises(decisions.DecisionsError):
            decisions.gain_from_h3(self.LAW, -100.0, 0.0)        # clamp_out_of_range defaults False

    def test_in_range_is_untouched_by_the_flag(self):
        plain = decisions.gain_from_h3(self.LAW, -44.0, 0.0)
        clamped = decisions.gain_from_h3(self.LAW, -44.0, 0.0, clamp_out_of_range=True)
        self.assertEqual(plain, clamped)

    def test_the_clean_cell_clamps_at_its_floor_and_says_how_far(self):
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -80.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -60.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 8000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        got = decisions.choose_gain_play(cell, [0.0] * 256, -80.5, 44100)
        self.assertEqual(got["gain"], 2000)
        self.assertEqual(got["clamped_at"], "min")
        self.assertAlmostEqual(got["below_floor_dbc"], -0.5, places=3)

    def test_the_clean_cell_gain_is_continuous_between_rows(self):
        # Rows 2000/-30 and 4000/-10: target -25 lies between them at Gain 2500. The old
        # nearest-row pick snapped to 2000 (-30) or 4000 (-10), leaving a 5 dB residual and a
        # fixed step. The solver now returns the in-between integer Gain and ~0 residual.
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -30.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -10.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 4000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        got = decisions.choose_gain_play(cell, [10.0] * 256, -25.0, 44100)
        self.assertEqual(got["gain"], 2500)
        self.assertIsNone(got["clamped_at"])
        self.assertAlmostEqual(got["residual_dbc"], 0.0, places=2)
        self.assertEqual(got["p_flat_row"]["between"], [2000, 4000])
        self.assertAlmostEqual(got["p_flat_row"]["t"], 0.25, places=3)

    def test_the_clean_cell_carries_the_cab_contribution(self):
        # Explicit `--cell clean` used to omit cab_add at its call site, so cab-on builds wrote
        # the cab-off p_flat and applied the cabinet curve twice (the pack caught c9557d4f).
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -30.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -10.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 4000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        cab_add = [0.0] + [1.5] * 255
        got = decisions.choose_gain_play(cell, [10.0] * 256, -25.0, 44100, cab_add=cab_add)
        self.assertEqual(got["gain"], 2500)
        self.assertAlmostEqual(got["p_flat_db"][1], 1.5, places=3)


class CompressionGainTest(unittest.TestCase):
    """`--gain compression`: one logistic curve over the 220 Hz swell compression knee."""

    def test_gain_from_compression_is_monotone_and_handles_no_knee(self):
        self.assertEqual(decisions.gain_from_compression(None), decisions.gain_from_compression(0.0))
        g_late = decisions.gain_from_compression(-14.0)
        g_mid = decisions.gain_from_compression(-40.0)
        g_early = decisions.gain_from_compression(-70.0)
        self.assertLess(decisions.gain_from_compression(0.0), g_late)
        self.assertLess(g_late, g_mid)
        self.assertLess(g_mid, g_early)
        # the krig-sweep refit's cross-checked values (linear rule over the compression knee)
        self.assertEqual(decisions.gain_from_compression(-14.02), 3253)
        self.assertEqual(decisions.gain_from_compression(-44.78), 8776)

    def test_measure_swell_knee_tracks_a_synthetic_compressor(self):
        rate = 8000
        levels = [-100.0 + 2.0 * k for k in range(48)]
        t = np.arange(int(round(0.3 * rate * len(levels)))) / rate
        # phase is arbitrary here; per-step amplitude is all the measurement reads
        x = np.zeros_like(t)
        for k, lvl in enumerate(levels):
            out_db = lvl + 10.0 if lvl <= -40.0 else -30.0 + 0.2 * (lvl + 40.0)
            a = 10.0 ** (out_db / 20.0)
            i0 = int(round(k * 0.3 * rate))
            i1 = i0 + int(round(0.3 * rate))
            x[i0:i1] = a * np.sin(2 * np.pi * measurements.SWELL_HZ * t[i0:i1])
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest), \
                mock.patch.object(measurements, "read_wav", return_value=x):
                got = converter.measure_swell_knee(nam, rate, Path(d) / "w")
        self.assertAlmostEqual(got["small_signal_gain_db"], 10.0, places=1)
        self.assertIsNotNone(got["knee_dbfs"])
        self.assertGreater(got["knee_dbfs"], -41.0)
        self.assertLess(got["knee_dbfs"], -36.0)

    def test_compression_cell_switch_rule(self):
        def _compression_switch(cell, cell_mode, gain, cc, knee, comp30):
            sw = decisions.compression_cell_switch(cell, cell_mode, gain, cc,
                                                   knee, comp30)
            return sw.new_cell, sw.why

        cc = {"gain_max": 8000}
        # no clamp -> stays clean
        self.assertEqual(_compression_switch("clean", "auto", 6000, cc, -50.0, 20.0),
                         ("clean", None))
        # clamped clean, ordinary knee -> switches to high
        cell, why = _compression_switch("clean", "auto", 10311, cc, -53.0, 24.0)
        self.assertEqual(cell, "high")
        # extreme-knee snapshot family (knee < -80 and comp@-30 <= 25) stays clean
        self.assertEqual(_compression_switch("clean", "auto", 16590, cc, -88.0, 15.0),
                         ("clean", None))
        self.assertEqual(_compression_switch("clean", "auto", 16590, cc, -88.0, 25.0),
                         ("clean", None))
        # extreme knee but hard compression at -30 -> switches to high
        self.assertEqual(_compression_switch("clean", "auto", 15180, cc, -88.0, 26.0)[0],
                         "high")
        # explicit --cell clean never switches
        self.assertEqual(_compression_switch("clean", "clean", 16590, cc, -50.0, 15.0),
                         ("clean", None))

    def test_clean_cell_composition_clamps_and_reports(self):
        cc = {"rows": [{"gain": 2000, "p_flat_db": [0.0] * 256},
                       {"gain": 8000, "p_flat_db": [0.0] * 256}],
              "gain_min": 2000, "gain_max": 8000, "level_offset_db": 0.0, "shelf_db": 0.0}
        got = converter.compose_cell_gain([0.0] * 256, {"ds": 14336}, "clean", cc, 9055)
        self.assertEqual(got["gain"], 8000)
        self.assertEqual(got["clamped_at"], "max")


class HotCleanTest(unittest.TestCase):
    """`--hot-clean`: a gated clean-cell source is rebuilt on the hot knee row."""

    def args(self, **over):
        import types
        base = dict(hot_clean=True, cell="auto", hot_clean_cut=0.7)
        base.update(over)
        return types.SimpleNamespace(**base)

    def test_it_fires_only_for_a_gated_clean_law_build(self):
        gain = {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}
        table = {"ds": calibration.DEFAULT_DS}
        self.assertTrue(converter.hot_clean_applies(self.args(), gain, table, {"score": 0.9}))
        self.assertFalse(converter.hot_clean_applies(self.args(), gain, table, {"score": 0.69}))
        self.assertFalse(converter.hot_clean_applies(self.args(), gain, table, {"score": None}))

    def test_it_never_fires_for_an_explicit_cell_a_high_cell_or_a_fixed_gain(self):
        table = {"ds": calibration.DEFAULT_DS}
        cases = [
            (self.args(cell="clean"), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}, table),
            (self.args(), {"cell": "high", "mode": "h3", "h3_playing_level": -5.0}, table),
            (self.args(), {"cell": "clean", "mode": "fixed", "h3_playing_level": -5.0}, table),
            (self.args(), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}, {"ds": 12288}),
            (self.args(hot_clean=False), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}, table),
        ]
        for args, far, tbl in cases:
            self.assertFalse(converter.hot_clean_applies(args, far, tbl, {"score": 0.99}))

    def test_retry_does_not_rewrite_argv(self):
        """Task 08: the old hot-clean re-entry rewrote argv with helper functions that
        could eat a value-taking switch's token. Retries are now `SelectionSpec` attempts
        inside one run, so there is no argv to rewrite -- and no rewriting helpers left."""
        for gone in ("_argv_without_switch", "_argv_without", "_argv_value"):
            self.assertFalse(hasattr(nk, gone),
                             f"{gone} rewrote argv for retries and must be gone")

    def test_the_switch_is_on_by_default_and_can_be_disabled(self):
        """The pair is one BooleanOptionalAction: on by default, both spellings work."""
        base = ["--nam", "a.nam", "--out", "a.krig"]
        self.assertTrue(nk.parse_request(base).hot_clean)          # on by default
        self.assertTrue(nk.parse_request([*base, "--hot-clean"]).hot_clean)
        self.assertFalse(nk.parse_request([*base, "--no-hot-clean"]).hot_clean)

    def test_the_fallback_env_kill_switch(self):
        gain = {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}
        os.environ["NAM_HOT_CLEAN_OFF"] = "1"
        try:
            self.assertFalse(converter.hot_clean_applies(self.args(), gain, {"ds": calibration.DEFAULT_DS},
                                                 {"score": 0.99}))
        finally:
            os.environ.pop("NAM_HOT_CLEAN_OFF", None)


class HotRowDriveErrorTest(unittest.TestCase):
    """`--hot-clean`'s fixed row is fitted only when its operating point is far from the source.

    The row is `Gain` 12000 at `DS` 12288, which delivers ~-9.1 dBc at the playing level; when that is
    more than `HOT_DRIVE_ERR_DB` from the source's H3 (either way) the switch rebuilds on the fitted
    clean cell (`--clean-ds 12288`) instead. Measured 2026-12-13: the six ear-rated (all 9) cases sit
    8.7-14.9 dB out; the builds that the hot row already served sit near the median (+2.2).
    """

    TABLE = {"hot_row": {"fixed_gain": 12000,
                         "rows": [{"gain": 10000, "A_30_dbc": -20.0},
                                  {"gain": 12000, "A_30_dbc": -9.12},
                                  {"gain": 16000, "A_30_dbc": -9.0}]}}

    def test_it_reads_the_nearest_fixed_gain_row(self):
        self.assertAlmostEqual(converter.hot_row_drive_error(self.TABLE, -23.37), 14.25, places=2)
        self.assertAlmostEqual(converter.hot_row_drive_error(self.TABLE, -7.0), -2.12, places=2)

    def test_it_is_none_without_the_data_or_a_source_h3(self):
        self.assertIsNone(converter.hot_row_drive_error({}, -20.0))
        self.assertIsNone(converter.hot_row_drive_error({"hot_row": None}, -20.0))
        self.assertIsNone(converter.hot_row_drive_error(self.TABLE, None))

    def test_the_threshold_is_the_documented_one(self):
        self.assertEqual(converter.HOT_DRIVE_ERR_DB, 8.0)


class GainLawRungTest(unittest.TestCase):
    """The high-cell law exists at two rungs; the refusal must say which, not just one."""

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_gain_h3_names_the_compiled_rungs(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(Path(d) / "x.krig"),
                              "--ds", "12288", "--gain", "h3", "--cab", "off"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertIn("16383, 14336", buf.getvalue())
            self.assertIn("fixed base Gain", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
