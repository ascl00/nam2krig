from __future__ import annotations

import unittest

from nam2krig import report as validation

from support import row


class CheckClassTest(unittest.TestCase):
    def test_reference_like_metrics_pass(self):
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 5}
        self.assertEqual(validation.check_class(metrics, row()), [])

    def test_class_reference_overrides_the_cell_stats(self):
        # A fast-decay source that would fail against a low-DS cell's delivered decay must
        # still be admitted when the cell-invariant class reference says it is in class.
        cell = row(decay_flat_dbs=-125.5, crest_flat=6.639)
        cell["guards"] = {"class": {"crest": 5.964, "decay_2_8k_dbs": -94.26}}
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -72.4, "decay_n": 1}
        self.assertEqual(validation.check_class(metrics, cell), [])
        # ... and the same cell's own stats alone would have refused it
        without = dict(cell, guards={})
        self.assertTrue(any("decay" in r for r in validation.check_class(metrics, without)))

    def test_out_of_class_metrics_produce_reasons(self):
        metrics = {"ss_gain_db": 0.0, "crest": 4.0, "decay_2_8k_dbs": -40.0, "decay_n": 3}
        reasons = validation.check_class(metrics, row())
        self.assertGreaterEqual(len(reasons), 3)

    def test_missing_note_is_a_reason(self):
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 0}
        self.assertTrue(any("note" in r for r in validation.check_class(metrics, row())))


class GuardValuesTest(unittest.TestCase):
    def test_identity_gives_zero(self):
        g = validation.guard_values([0.0] * 256, [0.0] * 256, row())
        self.assertAlmostEqual(g["model_d_db"], 0.0, places=6)
        self.assertAlmostEqual(g["record_mean_shift_db"], 0.0, places=6)
        self.assertAlmostEqual(g["record_rms_dist_db"], 0.0, places=6)

    def test_mode_is_none_without_h_nam(self):
        g = validation.guard_values(None, [0.0] * 256, row())
        self.assertNotIn("model_d_db", g)

    def test_a_transfer_offset_raises_d(self):
        h_nam = [0.0] + [20.0] * 255
        g = validation.guard_values(h_nam, [0.0] * 256, row())
        self.assertAlmostEqual(g["model_d_db"], 20.0, places=6)

    def test_record_shift_and_distance(self):
        record = [0.0] + [5.0] * 255
        g = validation.guard_values([0.0] * 256, record, row())
        self.assertAlmostEqual(g["record_mean_shift_db"], 5.0, places=6)
        self.assertAlmostEqual(g["record_rms_dist_db"], 5.0, places=6)


class GuardRefusalTest(unittest.TestCase):
    METRICS_OK = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 5}

    def test_within_limits_passes(self):
        g = {"model_d_db": 1.0, "record_mean_shift_db": 0.5, "record_rms_dist_db": 2.0}
        self.assertEqual(validation.check_class(self.METRICS_OK, row(), g), [])

    def test_characteristic_distance_refused(self):
        g = {"model_d_db": 20.0, "record_mean_shift_db": 0.0, "record_rms_dist_db": 0.0}
        reasons = validation.check_class(self.METRICS_OK, row(), g)
        self.assertTrue(any("characteristic envelope" in r for r in reasons), reasons)

    def test_record_guards_refused(self):
        g = {"model_d_db": 0.0, "record_mean_shift_db": 9.0, "record_rms_dist_db": 20.0}
        reasons = validation.check_class(self.METRICS_OK, row(), g)
        self.assertTrue(any("mean shift" in r for r in reasons), reasons)
        self.assertTrue(any("rms from the calibrated record" in r for r in reasons), reasons)


if __name__ == "__main__":
    unittest.main()
