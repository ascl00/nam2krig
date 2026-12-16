#!/usr/bin/env python3
"""Tests for `src/nam2krig/far_score.py` — the far-build score's shape and two known points."""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class ScoreTest(unittest.TestCase):
    def row(self, **over):
        base = {"fit": 0.0, "r_mean": -11.8, "rail_slope": 0.57, "residual": 0.7,
                "crest": 4.7, "model_d": 12.6}
        base.update(over)
        return base

    def test_the_module_is_importable_and_carries_its_provenance(self):
        from nam2krig import far_score as fs
        self.assertEqual(fs.COEFFICIENTS["schema"], "far-score/1")
        self.assertEqual(len(fs.COEFFICIENTS["features"]), len(fs.COEFFICIENTS["mu"]))
        self.assertEqual(len(fs.COEFFICIENTS["features"]) + 1, len(fs.COEFFICIENTS["w"]))
        self.assertGreater(fs.COEFFICIENTS["auc"], 0.85)
        self.assertEqual(fs.DEFAULT_CUT, 0.7)

    def test_a_far_build_scores_high_and_a_near_one_low(self):
        from nam2krig import far_score as fs
        # measured: the bogner-uberschall far build (distance 13.3) and Mesa 1 (distance ~2)
        far = fs.score(self.row(fit=15.09, r_mean=27.97, rail_slope=0.211, residual=0.28,
                                crest=2.996, model_d=35.59))
        # measured: the corpus's median near build (distance 5.48 dB, score 0.163)
        near = fs.score(self.row(fit=0.0, r_mean=-20.418, rail_slope=0.3486, residual=1.935,
                                 crest=4.277, model_d=9.676))
        self.assertGreater(far, 0.9)
        self.assertLess(near, 0.2)
        self.assertTrue(fs.advice(self.row(fit=15.09, r_mean=27.97, rail_slope=0.211,
                                           residual=0.28, crest=2.996, model_d=35.59))["far_advised"])

    def test_a_missing_feature_makes_it_unknown_not_a_guess(self):
        from nam2krig import far_score as fs
        row = self.row()
        row["residual"] = None
        self.assertIsNone(fs.score(row))
        advice = fs.advice(row)
        self.assertIsNone(advice["score"])
        self.assertIsNone(advice["far_advised"])
        self.assertIn("advice, not a verdict", advice["basis"])

    def test_the_report_carries_the_score(self):
        src = (ROOT / "src" / "nam2krig" / "converter.py").read_text()
        self.assertIn('"far_score": far', src)
        self.assertIn("from nam2krig import far_score as fs", src)


if __name__ == "__main__":
    unittest.main()
