"""The fine band-power record fit (minimum-phase player response model)."""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nam2krig import record_fit as rf  # noqa: E402


def _bands(lo=60.0, hi=8000.0, div=12):
    out, f = [], lo
    while f * 2 ** (1 / div) <= hi:
        out.append((f, f * 2 ** (1 / div)))
        f *= 2 ** (1 / div)
    return out


class RecordFitTest(unittest.TestCase):
    def setUp(self):
        bands = _bands()
        self.freqs = np.array([math.sqrt(a * b) for a, b in bands])
        self.weights = np.zeros(len(self.freqs))
        self.g1 = np.zeros(len(self.freqs))

    def test_refine_recovers_a_known_curve_and_keeps_bin_zero_flat(self):
        true = np.zeros(256)
        true[2] = 5.0
        true[8] = -4.0
        true[25] = 3.0
        target = rf.predict_response(true, self.freqs, 44100, self.g1)
        start = np.zeros(256)
        out, info = rf.refine_record(start, target, self.weights, self.freqs, 44100,
                                     self.g1, lam=1e-4)
        self.assertTrue(info["applied"])
        self.assertEqual(out[0], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in out))
        self.assertLess(info["fit_rms_after_db"], 0.5 * info["fit_rms_before_db"])
        self.assertLess(info["fit_rms_after_db"], 0.6)

    def test_refine_can_hold_bin_one_fixed(self):
        true = np.zeros(256)
        true[1] = 4.0
        true[6] = -3.0
        target = rf.predict_response(true, self.freqs, 44100, self.g1)
        start = np.zeros(256)
        out, info = rf.refine_record(start, target, self.weights, self.freqs, 44100,
                                     self.g1, lam=1e-4, free_bin1=False)
        self.assertTrue(info["applied"])
        self.assertEqual(out[1], 0.0)
        self.assertEqual(out[0], 0.0)

    def test_predict_response_is_zero_for_the_flat_record(self):
        out = rf.predict_response(np.zeros(256), self.freqs, 44100, self.g1)
        self.assertLess(float(np.max(np.abs(out))), 1e-9)


if __name__ == "__main__":
    unittest.main()
