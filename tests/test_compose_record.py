from __future__ import annotations

import unittest

from nam2krig import converter
from nam2krig import measurements
from nam2krig import record as record_ops
from nam2krig import validation

from support import BIN_HZ, nk, row


class ComposeRecordTest(unittest.TestCase):
    def test_bin_zero_is_flat_and_length_is_256(self):
        p_nam = [99.0] + [10.0] * 255
        rec = record_ops.compose_record(p_nam, row())
        self.assertEqual(len(rec), 256)
        self.assertEqual(rec[0], 0.0)

    def test_band_power_minus_flat(self):
        p_nam = [0.0] + [10.0] * 255
        p_flat = [0.0] + [2.0] * 255
        rec = record_ops.compose_record(p_nam, row(p_flat_db=p_flat))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 8.0, places=9)

    def test_held_curve_holds_above_15_5_khz(self):
        curve = [None] + [10.0] * 179 + [0.0] * 76   # 0 above the support
        held = measurements._held(curve)
        k_hold = int(15500.0 // BIN_HZ)              # 179
        self.assertLessEqual(k_hold * BIN_HZ, 15500.0)
        self.assertGreater((k_hold + 1) * BIN_HZ, 15500.0)
        for k in range(1, 180):
            self.assertAlmostEqual(held[k], 10.0, places=6)
        for k in range(180, 256):                    # held at the last measured value
            self.assertAlmostEqual(held[k], 10.0, places=6)

    def test_level_offset_shifts_every_bin(self):
        rec = record_ops.compose_record([0.0] * 256, row(level_offset_db=3.0))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 3.0, places=9)

    def test_shelf_is_a_cosine_taper_from_2k_to_4k(self):
        rec = record_ops.compose_record([0.0] * 256, row(shelf_db=-2.0))

        def at(hz):
            return rec[int(round(hz / BIN_HZ))]
        self.assertAlmostEqual(at(1000.0), 0.0, places=9)      # below the taper
        self.assertAlmostEqual(at(1900.0), 0.0, places=9)
        first_full = next(k for k in range(1, 256) if k * BIN_HZ >= 4000.0)
        self.assertAlmostEqual(rec[first_full], -2.0, places=9)   # full cut at/above 4 kHz
        self.assertGreater(rec[first_full - 1], -2.0)            # still tapering just below
        self.assertAlmostEqual(at(8000.0), -2.0, places=9)
        taper = [rec[k] for k in range(256) if 2000.0 <= k * BIN_HZ <= 4000.0]
        diffs = [b - a for a, b in zip(taper, taper[1:])]
        self.assertTrue(all(d <= 1e-12 for d in diffs), "shelf taper must be monotone")

    def test_zero_shelf_is_identity(self):
        rec = record_ops.compose_record([0.0] + [7.0] * 255, row(shelf_db=0.0))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 7.0, places=9)


class FixedGainSweepTest(unittest.TestCase):
    """`--fixed-gain`: the fixed path's record is per-Gain, so a sweep of the constant moves both.

    The far class's largest group is the fixed-`Gain` fallback (12000), and its "too much gain"
    notes need a sweep of that *constant* — a fixed-Gain build sits on the shaper's plateau, so a
    +-2 dB trim of `A` is inaudible (measured 2026-12-14: -31..-47 dB, corr 1.000).
    """

    def _table(self, base_gain: int = 12000) -> dict:
        rows = [{"gain": g, "p_flat_db": [0.0] + [g / 1000.0] * 255}
                for g in (0, 6000, 8000, 12000, 16000)]
        p_flat = next(r["p_flat_db"] for r in rows if r["gain"] == base_gain)
        p_nam = [None] + [30.0] * 255
        # a calibrated reference record at the base Gain: ref = p_ref - p_flat(base), p_ref == p_nam
        ref = [0.0] + [round(p_nam[k] - p_flat[k], 6) for k in range(1, 256)]
        return row(p_flat_db=p_flat, reference_record_db=ref, gain_flat={"rows": rows},
                   params={"1280:4": base_gain})

    def test_record_moves_by_the_flat_term(self):
        t = self._table()
        p_nam = [None] + [30.0] * 255
        base = record_ops.compose_record(p_nam, t)
        sw = converter.compose_fixed_gain(p_nam, t, 8000)
        # R(G) = p_nam - p_flat(G): p_flat falls 4 dB from 12000 to 8000, so the record rises 4
        for k in range(1, 256):
            self.assertAlmostEqual(sw["record"][k] - base[k], 4.0, places=6)

    def test_guard_reference_moves_with_it_so_the_class_check_is_a_no_op(self):
        t = self._table()
        p_nam = [None] + [30.0] * 255
        base_shift = validation.guard_values(None, record_ops.compose_record(p_nam, t), t)["record_mean_shift_db"]
        sw = converter.compose_fixed_gain(p_nam, t, 8000)
        swept_shift = validation.guard_values(None, sw["record"], {**t, "reference_record_db":
                                                          sw["reference_record_db"]})
        self.assertAlmostEqual(base_shift, 0.0, places=6)
        self.assertAlmostEqual(swept_shift["record_mean_shift_db"], 0.0, places=6)

    def test_out_of_grid_is_flagged_not_silent(self):
        t = self._table()
        sw = converter.compose_fixed_gain([None] + [30.0] * 255, t, 20000)
        self.assertEqual(sw["clamped_at"], "max")
        self.assertEqual(sw["p_flat_row"]["between"], [16000, 16000])

    def test_needs_the_per_gain_rows(self):
        t = self._table()
        del t["gain_flat"]
        with self.assertRaises(nk.Refusal):
            converter.compose_fixed_gain([None] + [30.0] * 255, t, 8000)


class RecordEqTest(unittest.TestCase):
    """`--record-eq-json`: a static correction curve on the composed record, mean-centred."""

    def test_the_curve_is_interpolated_and_mean_centred(self):
        rec = [0.0] + [0.0] * 255
        spec = {"hz": [86.0, 172.0, 1000.0], "db": [2.0, 0.0, 0.0]}
        out, meta = converter.apply_record_eq(rec, spec, 44100)
        self.assertEqual(len(out), 256)
        self.assertEqual(out[0], 0.0)                 # bin 0 stays flat
        # `db` is what to add: a +2 dB request raises the record in that band
        self.assertGreater(out[1], out[2])
        self.assertAlmostEqual(meta["mean_removed_db"],
                               sum(-g for g in
                                   [(2.0 - 2.0 / 3) if i == 0 else (-2.0 / 3) for i in range(3)]) / 3,
                               delta=0.2)

    def test_the_mean_is_removed_over_the_audible_band(self):
        rec = [0.0] + [10.0] * 255
        out, meta = converter.apply_record_eq(rec, {"hz": [100.0, 8000.0], "db": [3.0, 3.0]}, 44100)
        # a flat request is entirely a level change -> removed, so the record is unchanged
        self.assertAlmostEqual(sum(out[1:]) / 255, 10.0, places=3)
        self.assertAlmostEqual(meta["mean_removed_db"], 3.0, places=3)

    def test_a_malformed_spec_is_refused(self):
        with self.assertRaises(nk.Refusal):
            converter.apply_record_eq([0.0] + [0.0] * 255, {"hz": [100.0], "db": []}, 44100)


if __name__ == "__main__":
    unittest.main()
