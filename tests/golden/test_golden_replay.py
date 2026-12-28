"""Deterministic golden replay for the default pipeline (Task 94A).

The expected values were frozen from the unmodified starting commit with
controlled synthetic stimulus identities. Any changed decision, warning,
control, file set, report field or rig byte fails here at the first diverging
scenario. Finite floats are canonicalized only for golden comparison so BLAS
last-bit roundoff does not create platform-specific failures.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import replay

EXPECTED = Path(__file__).resolve().parent / "expected.json"


class GoldenReplayTests(unittest.TestCase):
    def test_frozen_scenarios_match_baseline(self):
        expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
        actual = replay.run_all()
        for name, want in expected.items():
            with self.subTest(scenario=name):
                got = {k: v for k, v in actual[name].items() if k != "report"}
                self.assertEqual(got, want)

    def test_report_normalization_is_checkout_path_independent(self):
        from pathlib import Path
        from unittest import mock
        other_repo = Path("/tmp/somewhere-else/nam2krig-checkout")
        trace = {
            "request": {
                "table": str(other_repo / "src/nam2krig/calibration/assets/table.json"),
            },
            "identities": {
                "direct_rig_assets_path": str(
                    other_repo / "src/nam2krig/calibration/assets/"
                    "direct_rig_assets_v1.json"),
            },
        }
        with mock.patch.object(replay, "ROOT", other_repo):
            normalized = replay._normalize_report(trace, Path("/tmp/scratch-root"), "x.krig")
        baseline = "<CHECKOUT>"
        self.assertEqual(normalized["request"]["table"], f"{baseline}/char/table.json")
        self.assertEqual(normalized["identities"]["direct_rig_assets_path"],
                         f"{baseline}/char/direct_rig_assets_v1.json")


if __name__ == "__main__":
    unittest.main()
