#!/usr/bin/env python3
"""Tests for the converter's own .krig/.kipr reader.

Uses the first-party generated container skeleton and the shipped cabinet
preset, so the tests run without any private reference rig fixture.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from nam2krig.kemper import container as gen_container  # noqa: E402
from nam2krig.kemper.codec import (  # noqa: E402
    KrigParseError, parse_events, parse_krig_events, unit_values,
)

CAB_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"


class KrigEventsTest(unittest.TestCase):
    def _container(self, directory: str) -> Path:
        path = Path(directory) / "generated.krig"
        path.write_bytes(gen_container.generate())
        return path

    def test_rejects_non_rig_bytes(self):
        with self.assertRaises(KrigParseError):
            parse_events(b"not a kemper rig at all")

    def test_container_parses_into_params_and_blobs(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._container(d)
            params, blobs = parse_krig_events(path)
        self.assertTrue(params, "no parameter units found")
        for unit, values in params.items():
            self.assertIsInstance(unit, int)
            for v in values:
                self.assertLessEqual(v, 0x3FFF, f"unit {unit}: value out of 14-bit range")
        self.assertEqual(sorted(blobs), [0x11, 0x21, 0x31, 0x41])

    def test_cab_preset_blobs(self):
        _, blobs = parse_krig_events(CAB_PRESET)
        self.assertIn(0x31, blobs)
        self.assertGreater(len(blobs[0x31]), 100)

    def test_write_then_readback_round_trip(self):
        """The converter's contract: patch a parameter, re-parse, see the same value."""
        from nam2krig.kemper.codec import locate, scan

        with tempfile.TemporaryDirectory() as d:
            container = self._container(d)
            data = container.read_bytes()
            events = scan(data)
            counts: dict[int, int] = {}
            for event in events:
                if event.get("nrpn") and event["value_count"] > 0:
                    counts[event["nrpn"]] = counts.get(event["nrpn"], 0) + 1
            nrpn = next(u for u, c in sorted(counts.items()) if c == 1)
            params_before, blobs_before = parse_krig_events(container)
            self.assertIn(nrpn, params_before)
            offset_hi, offset_lo, _current = locate(
                nrpn, 0, params_before[nrpn][0], data, events)
            patched = bytearray(data)
            patched[offset_hi] = (params_before[nrpn][0] >> 7) & 0x7F
            patched[offset_lo] = params_before[nrpn][0] & 0x7F
            out = Path(d) / "rt.krig"
            out.write_bytes(bytes(patched))
            params_after, blobs_after = parse_krig_events(out)
        self.assertEqual(params_after, params_before)
        self.assertEqual(blobs_after, blobs_before)

    def test_unit_values_helper(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._container(d)
            params, _ = parse_krig_events(path)
            some_unit = sorted(params)[0]
            self.assertEqual(unit_values(path, some_unit), params[some_unit])
            self.assertIsNone(unit_values(path, 0x3FFF))


if __name__ == "__main__":
    unittest.main()
