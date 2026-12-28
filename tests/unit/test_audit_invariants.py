"""Independent hand-calculated invariants added by Task 94A.

These do not freeze implementation output: they assert simple physical and
protocol invariants (frequency grid, exact linked-law arithmetic, protection
boundaries and bank round-trips) plus negative cases that fail if a boundary is
weakened.
"""
from __future__ import annotations

import math
import unittest

from nam2krig.conversion.operating_point import apply_linked_law
from nam2krig.conversion.errors import CompositionRefusal
from nam2krig.conversion.protection import (
    PROTECTION_PEAK_LIMIT_DB,
    REPRESENTATION_CEILING_DB,
    compose_protected_record,
    decode_bank_db,
    encode_drive_bank,
    encode_record_bank,
    protection_info,
)
from nam2krig.conversion.record import BIN_COUNT, BIN_HZ, compose_record_curve
from nam2krig.dense_types import KNEE_BINS
from nam2krig.measure.source import KNEE_HZ


class MeasurementGridInvariants(unittest.TestCase):
    def test_frequency_grid_and_knee_bins(self):
        self.assertEqual(BIN_COUNT, 256)
        self.assertAlmostEqual(BIN_HZ, 44100.0 / 512.0, places=12)
        self.assertEqual(KNEE_BINS, tuple(range(2, 42)))
        self.assertEqual(len(KNEE_BINS), 40)
        for k in KNEE_BINS:
            self.assertAlmostEqual(KNEE_HZ[k], k * 44100.0 / 512.0, places=10)


class LinkedLawInvariants(unittest.TestCase):
    def test_exact_base_and_shifted_examples(self):
        base = apply_linked_law(12000)
        self.assertEqual((base.ds, base.written_gain), (8192, 12000))
        self.assertFalse(base.ds_activated)

        # E=12001: shift=1 -> 3072/925 = 3.321 -> half-up DS 8195;
        # actual shift = 3*925/3072 = 0.9033 -> written = half-up(12000.0967)
        shifted = apply_linked_law(12001)
        self.assertEqual((shifted.ds, shifted.written_gain), (8195, 12000))

    def test_legal_saturation_is_separate_from_policy(self):
        sat = apply_linked_law(14975)
        self.assertTrue(sat.ds_legal_saturation)
        self.assertEqual(sat.ds, 16383)
        self.assertEqual(sat.ds_raw, 18072)
        # written = half-up(14975 - 8191*925/3072) = half-up(12509.14) = 12509
        self.assertEqual(sat.written_gain, 12509)
        self.assertEqual(len(sat.adjustments), 1)
        self.assertEqual(sat.adjustments[0].code, "control_legal_saturation")

    def test_negative_wrong_domain_value_is_not_silently_rounded(self):
        with self.assertRaises(CompositionRefusal):
            apply_linked_law(-1)  # type: ignore[arg-type]
        with self.assertRaises(CompositionRefusal):
            apply_linked_law(True)  # type: ignore[arg-type]


class RecordProtectionBoundaries(unittest.TestCase):
    def _compose_with_peak(self, k: int, peak_db: float):
        target = [0.0] * BIN_COUNT
        target[k] = peak_db
        return compose_protected_record(
            target, [0.0] * BIN_COUNT, [0.0] * BIN_COUNT)

    def test_threshold_and_ceiling_are_distinct(self):
        self.assertEqual(PROTECTION_PEAK_LIMIT_DB, 26.0)
        self.assertEqual(REPRESENTATION_CEILING_DB, 42.0)
        self.assertTrue(protection_info([0.0] + [26.0] * 255)["safe"])
        self.assertFalse(protection_info([0.0] + [26.0001] * 255)["safe"])
        self.assertFalse(protection_info([0.0] + [42.0] * 255)["safe"])

    def test_k127_refused_at_and_above_limit_k128_capped(self):
        # k=127 is below 11 kHz (11025 Hz): no shipping upper-band cap applies.
        below = self._compose_with_peak(127, 30.0)
        self.assertEqual(below.status, "refused")
        self.assertEqual(below.reason, "candidate_protection_required")

        at = self._compose_with_peak(128, 30.0)
        self.assertEqual(at.status, "supported")
        self.assertTrue(at.shipping_upper_band_cap)
        self.assertEqual(at.cap_edits[0]["k"], 128)
        self.assertEqual(at.cap_edits[0]["after"], 26.0)

        # The 42 dB representation ceiling still refuses above-range requests.
        above = self._compose_with_peak(128, 43.0)
        self.assertEqual(above.status, "refused")
        self.assertEqual(above.reason, "candidate_record_range_exceeded")

    def test_record_composition_is_coordinatewise_and_rounds_to_six_decimals(self):
        target = [0.0] + [1.2345678] * 255
        base = [0.0] + [0.5] * 255
        delta = [0.0] + [-0.25] * 255
        record = compose_record_curve(target, base, delta)
        self.assertEqual(record[0], 0.0)
        for value in record[1:]:
            self.assertEqual(value, round(1.2345678 - 0.5 + 0.25, 6))
        # Changing one target bin changes only that output bin.
        changed = list(target)
        changed[128] += 3.0
        other = compose_record_curve(changed, base, delta)
        self.assertNotEqual(other[128], record[128])
        for k in range(1, BIN_COUNT):
            if k != 128:
                self.assertEqual(other[k], record[k])


class WireRoundTripInvariants(unittest.TestCase):
    def test_drive_and_record_banks_round_trip_within_format_bound(self):
        drive = [0.0] * BIN_COUNT
        for k in KNEE_BINS:
            drive[k] = -0.5 * math.sin(k)
        enc = encode_drive_bank(drive)
        self.assertIsNotNone(enc)
        self.assertEqual(len(enc["block"]), 524)
        self.assertEqual(len(enc["decoded_db"]), BIN_COUNT)
        for k in KNEE_BINS:
            self.assertLessEqual(abs(enc["decoded_db"][k] - drive[k]), 0.05)

        record = [0.0] + [-6.0 + 0.1 * (k % 5) for k in range(1, BIN_COUNT)]
        rec = encode_record_bank(record)
        self.assertIsNotNone(rec)
        self.assertEqual(len(rec["block"]), 524)
        decoded = decode_bank_db(rec["block"], 0x21)
        self.assertEqual(len(decoded), BIN_COUNT)
        for k in range(1, BIN_COUNT):
            self.assertLessEqual(abs(decoded[k] - record[k]), 0.05)

    def test_wrong_shapes_are_rejected_not_padded(self):
        self.assertIsNone(encode_drive_bank([0.0] * 255))
        self.assertIsNone(encode_record_bank([0.0] * 255))


if __name__ == "__main__":
    unittest.main()
