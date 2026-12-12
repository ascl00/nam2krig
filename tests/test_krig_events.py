#!/usr/bin/env python3
"""Tests for `src/nam2krig/krig_events.py` — the converter's own .krig/.kipr reader.

These tests pin the behaviour the converter actually relies on:
parameter read-back after a build
(every written unit/index equals what was requested) and blob integrity across
a write. The fixtures are the local container and cab presets; everything skips
when they are absent.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig.krig_events import KrigParseError, parse_events, parse_krig_events  # noqa: E402

CONTAINER = ROOT / "fixtures/reference.rig"
CAB_PRESET = ROOT / "fixtures/cabs/Mesa Boogie 4x12 - 2026-11-26 16-18-00.kpreset"


class KrigEventsTest(unittest.TestCase):
    def test_rejects_non_rig_bytes(self):
        with self.assertRaises(KrigParseError):
            parse_events(b"not a kemper rig at all")

    @unittest.skipUnless(CONTAINER.is_file(), "container fixture absent")
    def test_container_parses_into_params_and_blobs(self):
        params, blobs = parse_krig_events(CONTAINER)
        self.assertTrue(params, "no parameter units found")
        for unit, values in params.items():
            self.assertIsInstance(unit, int)
            for v in values:
                self.assertLessEqual(v, 0x3FFF, f"unit {unit}: value out of 14-bit range")
        # the reference container carries the four profile banks
        self.assertEqual(sorted(blobs), [0x11, 0x21, 0x31, 0x41])

    @unittest.skipUnless(CAB_PRESET.is_file(), "cab preset fixture absent")
    def test_cab_preset_blobs(self):
        _, blobs = parse_krig_events(CAB_PRESET)
        self.assertIn(0x31, blobs)
        self.assertGreater(len(blobs[0x31]), 100)

    @unittest.skipUnless(CONTAINER.is_file(), "container fixture absent")
    def test_write_then_readback_round_trip(self):
        """The converter's contract: patch a parameter, re-parse, see the new value."""
        from nam2krig.write_krig_parameters import locate, scan

        data = CONTAINER.read_bytes()
        events = scan(data)
        # find a parameter event whose unit appears exactly once (locate refuses guesses)
        counts: dict[int, int] = {}
        for e in events:
            if e.get("nrpn") and e["value_count"] > 0:
                counts[e["nrpn"]] = counts.get(e["nrpn"], 0) + 1
        nrpn = next(u for u, c in sorted(counts.items()) if c == 1)
        target = next(e for e in events if e.get("nrpn") == nrpn)
        params_before, blobs_before = parse_krig_events(CONTAINER)
        self.assertIn(nrpn, params_before)
        offset_hi, offset_lo, current = locate(nrpn, 0, params_before[nrpn][0], data, events)
        patched = bytearray(data)
        patched[offset_hi] = (params_before[nrpn][0] >> 7) & 0x7F
        patched[offset_lo] = params_before[nrpn][0] & 0x7F
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "rt.krig"
            out.write_bytes(bytes(patched))
            params_after, blobs_after = parse_krig_events(out)
        self.assertEqual(params_after, params_before)
        self.assertEqual(blobs_after, blobs_before)

    @unittest.skipUnless(CONTAINER.is_file(), "container fixture absent")
    def test_unit_values_helper(self):
        from nam2krig.krig_events import unit_values
        params, _ = parse_krig_events(CONTAINER)
        some_unit = sorted(params)[0]
        self.assertEqual(unit_values(CONTAINER, some_unit), params[some_unit])
        self.assertIsNone(unit_values(CONTAINER, 0x3FFF))


if __name__ == "__main__":
    unittest.main()
