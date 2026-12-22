"""Tests for the pure dense-drive evaluator and canonical calibration loader (72A)."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nam2krig import dense_fixture as fx
from nam2krig import dense_prediction as dp
from nam2krig import dense_types as dt

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests" / "data" / "dense_synthetic_v1.json"
FIXTURE_SHA256 = "0d3c37a073eb190775c4653d50f7cb208a62d6a2a05d7feb56e4d2ba7518b967"


def _raw() -> dict:
    return fx.fixture_data()


def _cal(raw: dict | None = None) -> dt.DenseCalibration:
    return dp.validate_dense_calibration(_raw() if raw is None else raw)


def _unchecked_canonical(raw: dict) -> bytes:
    return (json.dumps(raw, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_bytes(td: str, payload: bytes, name: str = "dense.json") -> Path:
    path = Path(td) / name
    path.write_bytes(payload)
    return path


def _settings(cell: str = "clean", gain: int = 6000, **overrides):
    info = fx.FIXTURE_CELLS.get(cell, fx.FIXTURE_CELLS["clean"])
    values = {
        "cell": cell,
        "gain": gain,
        "ds": info["ds"],
        "definition": info["definition"],
        "c80_sha256": dt.C80_SHA256,
        "neutral_settings_fingerprint": info["settings_fingerprint"],
        "amp_volume": info["amp_volume"],
        "rig_volume": info["rig_volume"],
    }
    values.update(overrides)
    return dt.DenseSettings(**values)


def _zeros_drive() -> tuple[float, ...]:
    return (0.0,) * dt.BIN_COUNT


def _drive(**bins: float) -> tuple[float, ...]:
    values = [0.0] * dt.BIN_COUNT
    for key, value in bins.items():
        values[int(key)] = float(value)
    return tuple(values)


class FixtureAndLoaderTest(unittest.TestCase):
    def test_fixture_is_canonical_and_digest_matches_checked_in_file(self):
        payload = fx.fixture_bytes()
        self.assertEqual(payload, FIXTURE_PATH.read_bytes())
        import hashlib
        self.assertEqual(hashlib.sha256(payload).hexdigest(), FIXTURE_SHA256)
        self.assertEqual(fx.fixture_sha256(), FIXTURE_SHA256)
        self.assertTrue(payload.endswith(b"\n") and not payload.endswith(b"\n\n"))
        self.assertNotIn(b"\r", payload)
        parsed = json.loads(payload.decode("utf-8"))
        canonical = (json.dumps(parsed, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.assertEqual(payload, canonical)

    def test_loader_accepts_fixture_and_hashes_exact_bytes(self):
        cal = dp.load_dense_calibration(FIXTURE_PATH, FIXTURE_SHA256)
        self.assertEqual(cal.schema, "nam2krig.dense.v1")
        self.assertEqual(cal.asset_version, "dense-drive-v1")
        self.assertEqual(cal.binary_rate_hz, 44100)
        self.assertEqual(cal.nam_rate_hz, 48000)
        self.assertEqual(cal.bins, 256)
        self.assertEqual(cal.knee_bins, tuple(range(2, 42)))
        self.assertEqual(cal.taper_bins, tuple(range(42, 48)))
        self.assertEqual(cal.feature_scale_db, 12.0)
        self.assertEqual(cal.feature_order, dt.FEATURE_ORDER)
        self.assertEqual(len(cal.feature_order), 119)
        self.assertEqual(cal.support_tolerance_db, 1e-9)
        self.assertEqual(cal.asset_sha256, FIXTURE_SHA256)
        self.assertEqual(set(cal.cells), {"clean", "high"})
        self.assertEqual([k.gain for k in cal.cells["clean"].knots], [6000, 8000])
        self.assertEqual([k.gain for k in cal.cells["high"].knots], [8000, 10000])
        raw = _raw()
        self.assertNotIn("asset_sha256", raw)
        self.assertNotIn(FIXTURE_SHA256, json.dumps(raw))
        for cell in cal.cells.values():
            for knot in cell.knots:
                self.assertEqual(len(knot.knees_dbfs), 40)
                self.assertEqual(len(knot.valid_mask), 40)
                self.assertEqual(len(knot.weights), 119)
                self.assertTrue(all(len(row) == 256 for row in knot.weights))

    def test_asset_contains_no_embedded_asset_hash_or_model_identity(self):
        text = FIXTURE_PATH.read_text(encoding="utf-8")
        for forbidden in ("rig_key", "model_id", "model_name", "family", "mesa",
                          "matchless", "supro", "out/research", "/Users/",
                          "asset_sha256"):
            self.assertNotIn(forbidden, text.lower())
        raw = _raw()
        self.assertNotIn("asset_sha256", raw)
        # Frozen contract records carry no raw model identifier field.
        for cls in (dt.DenseSettings, dt.KneePoint, dt.DenseMeasurement, dt.DenseCalibration,
                    dt.DensePrediction, dt.DenseDecision):
            names = {f.name for f in dataclasses.fields(cls)}
            self.assertFalse(any("model" in n or "rig_key" in n or "family" in n
                                 for n in names), cls.__name__)

    def test_generator_returns_fresh_copies_and_writes_atomically(self):
        first = _raw()
        second = _raw()
        self.assertEqual(first, second)
        first["cells"]["clean"]["knots"][0]["gain"] = 1
        self.assertEqual(_raw()["cells"]["clean"]["knots"][0]["gain"], 6000)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture.json"
            digest = fx.write_fixture(path)
            self.assertEqual(digest, FIXTURE_SHA256)
            self.assertEqual(path.read_bytes(), FIXTURE_PATH.read_bytes())
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_loader_rejects_digest_mismatch(self):
        with self.assertRaises(dt.DenseCalibrationError):
            dp.load_dense_calibration(FIXTURE_PATH, "0" * 64)
        with self.assertRaises(dt.DenseCalibrationError):
            dp.load_dense_calibration(FIXTURE_PATH, FIXTURE_SHA256.upper() + "x")
        with self.assertRaises(dt.DenseCalibrationError):
            dp.load_dense_calibration(Path("/nonexistent/dense.json"), FIXTURE_SHA256)

    def test_loader_rejects_noncanonical_bytes(self):
        parsed = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        unsorted = dict(reversed(list(parsed.items())))
        bad_payloads = [
            json.dumps(unsorted, sort_keys=False, separators=(",", ":")).encode() + b"\n",
            json.dumps(parsed, sort_keys=True, separators=(", ", ": ")).encode() + b"\n",
            json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode(),
            json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode() + b"\n\n",
            FIXTURE_PATH.read_bytes().replace(b"\n", b"\r\n"),
        ]
        for payload in bad_payloads:
            import hashlib
            digest = hashlib.sha256(payload).hexdigest()
            with tempfile.TemporaryDirectory() as td:
                path = _write_bytes(td, payload)
                with self.subTest(digest=digest[:8]), self.assertRaises(dt.DenseCalibrationError):
                    dp.load_dense_calibration(path, digest)

    def test_loader_rejects_duplicate_keys(self):
        text = FIXTURE_PATH.read_text(encoding="utf-8")
        top_dup = text.replace('{"asset_version":', '{"schema":"nam2krig.dense.v1","asset_version":', 1)
        nested_marker = '"amp_volume":7160,"cell":"clean"'
        nested_dup = text.replace(nested_marker, '"amp_volume":7160,"amp_volume":7160,"cell":"clean"', 1)
        for candidate in (top_dup, nested_dup):
            payload = candidate.encode("utf-8")
            import hashlib
            digest = hashlib.sha256(payload).hexdigest()
            with tempfile.TemporaryDirectory() as td:
                path = _write_bytes(td, payload)
                with self.assertRaises(dt.DenseCalibrationError) as ctx:
                    dp.load_dense_calibration(path, digest)
                self.assertIn("duplicate", str(ctx.exception).lower())

    def test_loader_rejects_nonfinite_json_numbers(self):
        text = FIXTURE_PATH.read_text(encoding="utf-8")
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            payload = text.replace("12.0", token, 1).encode("utf-8")
            import hashlib
            digest = hashlib.sha256(payload).hexdigest()
            with tempfile.TemporaryDirectory() as td:
                path = _write_bytes(td, payload)
                with self.subTest(token=token), self.assertRaises(dt.DenseCalibrationError):
                    dp.load_dense_calibration(path, digest)

    def test_loader_rejects_every_invalid_schema_mutation(self):
        def mutate(path, value):
            raw = _raw()
            target = raw
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            return raw

        def drop(path):
            raw = _raw()
            target = raw
            for key in path[:-1]:
                target = target[key]
            del target[path[-1]]
            return raw

        bad_cases = {
            "schema": mutate(["schema"], "nam2krig.dense.v2"),
            "asset_version": mutate(["asset_version"], "dense-drive-v2"),
            "binary_rate": mutate(["binary_rate_hz"], 48000),
            "nam_rate": mutate(["nam_rate_hz"], 44100),
            "bins": mutate(["bins"], 128),
            "knee_bins": mutate(["knee_bins"], list(range(3, 43))),
            "taper_bins": mutate(["taper_bins"], [42, 43, 44, 45, 46]),
            "feature_scale": mutate(["feature_scale_db"], 6.0),
            "feature_order_reverse": mutate(["feature_order"], list(reversed(dt.FEATURE_ORDER))),
            "feature_order_len": mutate(["feature_order"], list(dt.FEATURE_ORDER[:-1])),
            "tolerance": mutate(["support_tolerance_db"], 1e-6),
            "protocol_bad": mutate(["protocol_sha256"], "abc"),
            "protocol_missing": drop(["protocol_sha256"]),
            "table_digest": mutate(["table_sha256"], "0" * 64),
            "c80_digest": mutate(["c80_sha256"], "0" * 64),
            "di_digest": mutate(["di_sha256"], "0" * 64),
            "extra_root_key": mutate(["unknown"], 1),
            "cells_empty": mutate(["cells"], {}),
            "cell_unknown": mutate(["cells"], {"other": _raw()["cells"]["clean"]}),
            "cell_key_mismatch": mutate(["cells", "clean", "cell"], "high"),
            "cell_fingerprint": mutate(["cells", "clean", "settings_fingerprint"], "xyz"),
            "cell_ds_bool": mutate(["cells", "clean", "ds"], True),
            "cell_definition": mutate(["cells", "clean", "definition"], -1),
            "cell_amp_volume_range": mutate(["cells", "clean", "amp_volume"], 20000),
            "cell_rig_volume_range": mutate(["cells", "clean", "rig_volume"], 20000),
            "cell_extra": mutate(["cells", "clean", "extra"], 1),
            "knots_empty": mutate(["cells", "clean", "knots"], []),
            "knot_gain_float": mutate(["cells", "clean", "knots", 0, "gain"], 6000.0),
            "knot_gain_bool": mutate(["cells", "clean", "knots", 0, "gain"], True),
            "knot_gain_negative": mutate(["cells", "clean", "knots", 0, "gain"], -1),
            "knot_duplicate": mutate(["cells", "clean", "knots", 1, "gain"], 6000),
            "knot_unsorted": mutate(["cells", "clean", "knots"],
                                    list(reversed(_raw()["cells"]["clean"]["knots"]))),
            "knot_knees_len": mutate(["cells", "clean", "knots", 0, "knees_dbfs"],
                                     _raw()["cells"]["clean"]["knots"][0]["knees_dbfs"][:-1]),
            "knot_knees_bool": mutate(["cells", "clean", "knots", 0, "knees_dbfs", 0], True),
            "knot_knees_nonfinite": mutate(["cells", "clean", "knots", 0, "knees_dbfs", 0],
                                           float("nan")),
            "mask_len": mutate(["cells", "clean", "knots", 0, "valid_mask"], [True] * 39),
            "mask_int": mutate(["cells", "clean", "knots", 0, "valid_mask", 0], 1),
            "mask_true_null": mutate(["cells", "clean", "knots", 0, "knees_dbfs", 0], None),
            "weights_rows": mutate(["cells", "clean", "knots", 0, "weights"],
                                   _raw()["cells"]["clean"]["knots"][0]["weights"][:-1]),
            "weights_cols": mutate(["cells", "clean", "knots", 0, "weights", 0],
                                   [0] * 255),
            "weights_bool": mutate(["cells", "clean", "knots", 0, "weights", 0, 0], True),
            "weights_nonfinite": mutate(["cells", "clean", "knots", 0, "weights", 0, 0],
                                        float("inf")),
            "support_keys": mutate(["cells", "clean", "knots", 0, "support"], {}),
            "support_min_len": mutate(["cells", "clean", "knots", 0, "support", "min_db"],
                                      [-30.0] * 39),
            "support_min_max": mutate(["cells", "clean", "knots", 0, "support", "min_db"],
                                      [30.0] * 40),
            "support_max_bool": mutate(["cells", "clean", "knots", 0, "support", "max_db", 0], True),
            "support_diff_negative": mutate(
                ["cells", "clean", "knots", 0, "support", "max_abs_first_difference_db"], -1.0),
            "support_diff_bool": mutate(
                ["cells", "clean", "knots", 0, "support", "max_abs_first_difference_db"], False),
            "support_l2_negative": mutate(
                ["cells", "clean", "knots", 0, "support", "max_l2_norm_db"], -1.0),
            "support_l2_nonfinite": mutate(
                ["cells", "clean", "knots", 0, "support", "max_l2_norm_db"], float("nan")),
        }
        for name, raw in bad_cases.items():
            with self.subTest(name=name), self.assertRaises(dt.DenseCalibrationError):
                dp.validate_dense_calibration(raw)

    def test_invalid_mask_false_with_null_knee_is_representable_but_unsupported(self):
        raw = _raw()
        raw["cells"]["clean"]["knots"][0]["valid_mask"][5] = False
        raw["cells"]["clean"]["knots"][0]["knees_dbfs"][5] = None
        cal = dp.validate_dense_calibration(raw)
        self.assertIsNone(cal.cells["clean"].knots[0].knees_dbfs[5])
        result = dp.predict_neutral(_settings("clean", 6000), cal)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "missing_neutral_knee")
        self.assertEqual(result.first_failing_coordinate, 7)
        self.assertIsNone(result.neutral_knees_dbfs[5])

    def test_settings_fingerprint_excludes_only_named_mutable_fields(self):
        params = {
            513: [8192],
            1152: [1, 1, 1, 10100, 8192, 14336],
            1280: [1, 1, 1, 9567, 9441, 16383, 12288, 0, 0, 8192, 0, 5376, 0, 9441, 12288, 0, 0],
            1536: [1, 1, 1, 8192, 8192, 8192, 8192, 0, 127],
        }
        banks = {0x11: b"drive", 0x21: b"record", 0x31: b"cab31", 0x41: b"cab41"}
        base = dt.neutral_settings_fingerprint(params, banks)
        self.assertEqual(base, dt.neutral_settings_fingerprint(copy.deepcopy(params), banks))
        # Gain, volumes, record and drive banks are excluded.
        changed = copy.deepcopy(params)
        changed[1280][3] = 1234
        changed[1280][4] = 7777
        changed[1280][13] = 7777
        changed[513][0] = 4321
        changed_banks = dict(banks)
        changed_banks[0x11] = b"other-drive"
        changed_banks[0x21] = b"other-record"
        self.assertEqual(base, dt.neutral_settings_fingerprint(changed, changed_banks))
        # Invariant params and cab banks are included.
        changed[1152][3] = 0
        self.assertNotEqual(base, dt.neutral_settings_fingerprint(changed, banks))
        changed_cab = dict(banks)
        changed_cab[0x31] = b"changed-cab"
        self.assertNotEqual(base, dt.neutral_settings_fingerprint(params, changed_cab))
        # Bytes and precomputed digest strings are equivalent.
        import hashlib
        bank_hashes = {0x31: hashlib.sha256(b"cab31").hexdigest(),
                       0x41: hashlib.sha256(b"cab41").hexdigest()}
        self.assertEqual(base, dt.neutral_settings_fingerprint(params, bank_hashes))
        with self.assertRaises(dt.DenseIntegrityError):
            dt.neutral_settings_fingerprint(params, {0x31: b"cab31"})
        bad_params = copy.deepcopy(params)
        bad_params[1280][0] = True
        with self.assertRaises(dt.DenseIntegrityError):
            dt.neutral_settings_fingerprint(bad_params, banks)


class NeutralPredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = _cal()

    def test_exact_knot_and_raw_gain_interpolation(self):
        exact = dp.predict_neutral(_settings("clean", 6000), self.cal)
        self.assertEqual(exact.status, "supported")
        self.assertTrue(exact.usable)
        self.assertTrue(exact.bracket.exact_gain)
        self.assertEqual(exact.bracket.low_gain, 6000)
        self.assertEqual(exact.bracket.high_gain, 6000)
        self.assertEqual(exact.bracket.weight, 0.0)
        self.assertEqual(exact.used_knot_gains, (6000,))
        self.assertEqual(exact.neutral_knees_dbfs[10], 0.0)
        self.assertEqual(exact.neutral_knees_dbfs[0], -30.0)

        mid = dp.predict_neutral(_settings("clean", 7000), self.cal)
        self.assertEqual(mid.status, "supported")
        self.assertFalse(mid.bracket.exact_gain)
        self.assertEqual((mid.bracket.low_gain, mid.bracket.high_gain), (6000, 8000))
        self.assertEqual(mid.bracket.weight, 0.5)
        self.assertEqual(mid.used_knot_gains, (6000, 8000))
        self.assertAlmostEqual(mid.neutral_knees_dbfs[1], (-30.25 + -32.25) / 2.0)

        high_mid = dp.predict_neutral(_settings("high", 9000), self.cal)
        self.assertEqual(high_mid.status, "supported")
        self.assertEqual((high_mid.bracket.low_gain, high_mid.bracket.high_gain), (8000, 10000))
        self.assertEqual(high_mid.bracket.weight, 0.5)
        self.assertAlmostEqual(high_mid.neutral_knees_dbfs[0], (-40.0 + -45.0) / 2.0)

    def test_both_cell_choices_at_gain_8000_are_distinct(self):
        clean = dp.predict_neutral(_settings("clean", 8000), self.cal)
        high = dp.predict_neutral(_settings("high", 8000), self.cal)
        self.assertEqual(clean.status, "supported")
        self.assertEqual(high.status, "supported")
        self.assertNotEqual(clean.settings_fingerprint, high.settings_fingerprint)
        self.assertEqual(clean.neutral_knees_dbfs[0], -32.0)
        self.assertEqual(high.neutral_knees_dbfs[0], -40.0)
        self.assertNotEqual(clean.neutral_knees_dbfs, high.neutral_knees_dbfs)
        # Selecting the other cell's fingerprint with the first cell name fails.
        mixed = _settings("clean", 8000,
                          neutral_settings_fingerprint=fx.FIXTURE_CELLS["high"]["settings_fingerprint"])
        result = dp.predict_neutral(mixed, self.cal)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("settings_fingerprint_mismatch", result.reasons)
        self.assertEqual(result.neutral_knees_dbfs, (None,) * 40)

    def test_gain_out_of_calibrated_range_is_typed_unsupported(self):
        cases = [
            ("clean", 5999, "gain_below_calibrated_range"),
            ("clean", 8001, "gain_above_calibrated_range"),
            ("high", 7999, "gain_below_calibrated_range"),
            ("high", 10001, "gain_above_calibrated_range"),
        ]
        for cell, gain, reason in cases:
            with self.subTest(cell=cell, gain=gain):
                result = dp.predict_neutral(_settings(cell, gain), self.cal)
                self.assertEqual(result.status, "unsupported")
                self.assertFalse(result.usable)
                self.assertEqual(result.reason, reason)
                self.assertEqual(result.neutral_knees_dbfs, (None,) * 40)

    def test_settings_mismatch_reasons_are_unsupported_not_exceptions(self):
        cases = [
            ("cell", dict(cell="other"), "unsupported_cell"),
            ("c80", dict(c80_sha256="0" * 64), "c80_digest_mismatch"),
            ("fingerprint", dict(neutral_settings_fingerprint="0" * 64),
             "settings_fingerprint_mismatch"),
            ("ds", dict(ds=14336), "unsupported_ds"),
            ("definition", dict(definition=12288), "unsupported_definition"),
            ("amp", dict(amp_volume=1234), "unsupported_amp_volume"),
            ("rig", dict(rig_volume=1234), "unsupported_rig_volume"),
        ]
        for name, overrides, reason in cases:
            with self.subTest(name=name):
                settings = dataclasses.replace(_settings("clean", 7000), **overrides)
                result = dp.predict_neutral(settings, self.cal)
                self.assertEqual(result.status, "unsupported")
                self.assertIn(reason, result.reasons)

    def test_missing_mask_values_make_whole_rig_unsupported_without_filling(self):
        raw = _raw()
        raw["cells"]["clean"]["knots"][1]["valid_mask"][3] = False
        raw["cells"]["clean"]["knots"][1]["knees_dbfs"][3] = None
        cal = dp.validate_dense_calibration(raw)
        exact = dp.predict_neutral(_settings("clean", 6000), cal)
        self.assertEqual(exact.status, "supported")
        interp = dp.predict_neutral(_settings("clean", 7000), cal)
        self.assertEqual(interp.status, "unsupported")
        self.assertIsNone(interp.neutral_knees_dbfs[3])
        self.assertIsNotNone(interp.neutral_knees_dbfs[2])
        self.assertEqual(interp.first_failing_coordinate, 5)
        # A different cell at the same Gain is unaffected.
        high = dp.predict_neutral(_settings("high", 8000), cal)
        self.assertEqual(high.status, "supported")

    def test_input_shape_and_nonfinite_calibration_are_integrity_errors(self):
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_neutral({"cell": "clean"}, self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_neutral(dataclasses.replace(_settings("clean", 6000), gain=True), self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_neutral(_settings("clean", 6000, ds=True), self.cal)  # type: ignore[arg-type]
        raw = _raw()
        raw["cells"]["clean"]["knots"][0]["knees_dbfs"][0] = float("nan")
        with self.assertRaises(dt.DenseCalibrationError):
            dp.predict_neutral(_settings("clean", 6000), raw)  # type: ignore[arg-type]
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_neutral(_settings("clean", 6000), None)  # type: ignore[arg-type]


class DriveBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = _cal()

    def _neutral(self, cell="clean", gain=6000):
        result = dp.predict_neutral(_settings(cell, gain), self.cal)
        self.assertEqual(result.status, "supported")
        return result

    def _points(self, neutral, drives: dict[int, float]):
        points = []
        for index, k in enumerate(dt.KNEE_BINS):
            value = neutral.neutral_knees_dbfs[index]
            self.assertIsNotNone(value)
            drive = float(drives.get(k, 0.0))
            points.append(fx.fixture_knee_point(k, value - drive))
        return tuple(points)

    def test_exact_grid_and_feature_order(self):
        self.assertEqual(dp.KNEE_HZ[2], 172.265625)
        self.assertEqual(dp.KNEE_HZ[41], 3531.4453125)
        self.assertEqual(len(dp.KNEE_HZ), 40)
        self.assertEqual(dt.FEATURE_ORDER[:40], tuple(f"u[{k}]" for k in range(2, 42)))
        self.assertEqual(dt.FEATURE_ORDER[40:80], tuple(f"u[{k}]^2" for k in range(2, 42)))
        self.assertEqual(dt.FEATURE_ORDER[80:],
                         tuple(f"u[{k}]*u[{k + 1}]" for k in range(2, 41)))
        self.assertEqual(len(dt.FEATURE_ORDER), 119)

    def test_build_drive_law_taper_boundaries_and_sign(self):
        neutral = self._neutral("clean", 6000)
        drives = {2: 1.25, 3: -25.928, 12: 0.0, 41: 4.0}
        result = dp.build_drive(self._points(neutral, drives), neutral)
        self.assertEqual(result.status, "supported")
        self.assertTrue(result.usable)
        requested = result.requested_drive_db
        self.assertEqual(len(requested), 256)
        self.assertEqual(requested[0], 0.0)
        self.assertEqual(requested[1], 0.0)
        self.assertEqual(requested[2], 1.25)  # positive keeps sign
        self.assertEqual(requested[3], -25.928)  # no +/-6 dB cap
        self.assertEqual(requested[12], 0.0)
        self.assertEqual(requested[41], 4.0)
        self.assertEqual(result.drive_bins_db[10], 0.0)
        # Measured zero is valid and distinct from missing.
        self.assertEqual(result.taper_db[0],
                         4.0 * (1.0 + math.cos(math.pi * (42 - 41) / 7.0)) / 2.0)
        self.assertEqual(result.taper_db[-1],
                         4.0 * (1.0 + math.cos(math.pi * (47 - 41) / 7.0)) / 2.0)
        for offset, k in enumerate(dt.TAPER_BINS):
            self.assertEqual(requested[k], result.taper_db[offset])
        for k in range(48, 256):
            self.assertEqual(requested[k], 0.0)
        self.assertEqual(requested[255], 0.0)
        self.assertFalse(result.taper_provenance["measured"])
        self.assertEqual(result.taper_provenance["anchor_bin"], 41)

    def test_build_drive_negative_25_928_and_measured_zero(self):
        neutral = self._neutral("clean", 6000)
        # Fixture clean/6000 has neutral knee 0.0 at bin 12; a NAM knee of
        # +25.928 gives a negative drive -25.928 dB without any cap.
        points = list(self._points(neutral, {}))
        points[10] = fx.fixture_knee_point(12, 25.928)
        result = dp.build_drive(tuple(points), neutral)
        self.assertEqual(result.status, "supported")
        self.assertEqual(result.requested_drive_db[12], -25.928)
        # A NAM knee of exactly 0.0 with non-zero neutral is a valid measurement.
        points[0] = fx.fixture_knee_point(2, 0.0)
        zero = dp.build_drive(tuple(points), neutral)
        self.assertEqual(zero.status, "supported")
        self.assertEqual(zero.requested_drive_db[2], -30.0)
        self.assertEqual(zero.nam_knees_dbfs[0], 0.0)

    def test_zero_drive_is_exact_zero_identity(self):
        neutral = self._neutral("high", 8000)
        result = dp.build_drive(self._points(neutral, {}), neutral)
        self.assertEqual(result.status, "supported")
        self.assertEqual(result.requested_drive_db, (0.0,) * 256)
        self.assertEqual(result.drive_bins_db, (0.0,) * 40)
        self.assertEqual(result.taper_db, (0.0,) * 6)

    def test_missing_duplicate_wrong_frequency_and_bad_status_are_typed(self):
        neutral = self._neutral("clean", 6000)
        base = list(self._points(neutral, {}))

        missing = dp.build_drive(tuple(base[:-1]), neutral)
        self.assertEqual(missing.status, "unsupported")
        self.assertEqual(missing.reason, "missing_knee_bin")
        self.assertEqual(missing.first_failing_k, 41)
        self.assertIsNone(missing.requested_drive_db)

        duplicate = list(base)
        duplicate[-1] = copy.deepcopy(base[-2])
        result = dp.build_drive(tuple(duplicate), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("duplicate_knee_bin", result.reasons)
        self.assertIn("missing_knee_bin", result.reasons)
        self.assertEqual(result.first_failing_k, 40)

        wrong = list(base)
        wrong[0] = dataclasses.replace(wrong[0], hz=wrong[0].hz + 0.5)
        result = dp.build_drive(tuple(wrong), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "wrong_frequency")
        self.assertEqual(result.first_failing_k, 2)

        unavailable = list(base)
        unavailable[0] = dataclasses.replace(
            unavailable[0], status="unavailable", knee_dbfs=None, reason="no_crossing")
        result = dp.build_drive(tuple(unavailable), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("knee_point_not_ok", result.reasons)
        self.assertIn("no_crossing", result.reasons)
        self.assertEqual(result.first_failing_k, 2)

        missing_value = list(base)
        missing_value[0] = dataclasses.replace(missing_value[0], knee_dbfs=None)
        result = dp.build_drive(tuple(missing_value), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "missing_knee_value")

        extra = list(base) + [fx.fixture_knee_point(41, -10.0)]
        result = dp.build_drive(tuple(extra), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("duplicate_knee_bin", result.reasons)

        out_of_range = list(base) + [dataclasses.replace(base[0], k=42)]
        result = dp.build_drive(tuple(out_of_range), neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("unexpected_knee_bin", result.reasons)

    def test_build_drive_accepts_measurement_and_requires_supported_neutral(self):
        neutral = self._neutral("clean", 8000)
        measurement = fx.fixture_measurement(
            {k: neutral.neutral_knees_dbfs[k - 2] for k in dt.KNEE_BINS},
            {2: 1.0, 41: -2.0},
        )
        result = dp.build_drive(measurement, neutral)
        self.assertEqual(result.status, "supported")
        self.assertEqual(result.requested_drive_db[2], 1.0)
        self.assertEqual(result.requested_drive_db[41], -2.0)

        unsupported_neutral = dp.predict_neutral(_settings("clean", 5999), self.cal)
        result = dp.build_drive(measurement, unsupported_neutral)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "gain_below_calibrated_range")
        self.assertIsNone(result.requested_drive_db)

    def test_build_drive_integrity_errors(self):
        neutral = self._neutral("clean", 6000)
        base = list(self._points(neutral, {}))
        with self.assertRaises(dt.DenseIntegrityError):
            dp.build_drive(base, None)  # type: ignore[arg-type]
        with self.assertRaises(dt.DenseIntegrityError):
            dp.build_drive(base, {"status": "supported"})  # type: ignore[arg-type]
        for bad in (
            dataclasses.replace(base[0], hz=float("nan")),
            dataclasses.replace(base[0], knee_dbfs=float("inf")),
            dataclasses.replace(base[0], knee_dbfs=True),  # type: ignore[arg-type]
            dataclasses.replace(base[0], k=True),  # type: ignore[arg-type]
            dataclasses.replace(base[0], stimulus_digest="not-a-digest"),
            dataclasses.replace(base[0], quality_flags="not-a-tuple"),  # type: ignore[arg-type]
        ):
            with self.subTest(point=bad), self.assertRaises(dt.DenseIntegrityError):
                dp.build_drive([bad] + base[1:], neutral)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.build_drive(["not a point"], neutral)  # type: ignore[list-item]
        with self.assertRaises(dt.DenseIntegrityError):
            dp.build_drive(None, neutral)  # type: ignore[arg-type]
        broken = dataclasses.replace(neutral, usable=True,
                                     neutral_knees_dbfs=(None,) * 40)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.build_drive(base, broken)


class PredictFlatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = _cal()

    def _feature_formula(self, knot, decoded):
        linear, quadratic, adjacent = fx._KNOT_SCALES[
            (next(name for name, cell in self.cal.cells.items()
                  if cell is not None and knot in cell.knots),
             knot.gain)]
        d40 = decoded[2:42]
        u = [value / 12.0 for value in d40]
        out = [0.0] * 256
        for index in range(40):
            out[2 + index] = (linear * u[index] + quadratic * u[index] * u[index]
                              + (adjacent * u[index] * u[index + 1]
                                 if index < 39 else 0.0))
        return out

    def test_zero_drive_identity_and_determinism(self):
        settings = _settings("clean", 7000)
        zero = _zeros_drive()
        first = dp.predict_flat(settings, zero, self.cal)
        second = dp.predict_flat(settings, zero, self.cal)
        self.assertEqual(first.status, "supported")
        self.assertEqual(first.flat_change_db, (0.0,) * 256)
        self.assertTrue(all(v == 0.0 for v in first.flat_change_db))
        self.assertEqual(first, second)
        self.assertEqual(first.feature_vector, (0.0,) * 119)
        self.assertTrue(all(c.passed for c in first.support_checks))

    def test_feature_groups_sign_adjacent_and_boundary_bins(self):
        # Clean/6000 exact knot: exercise linear, quadratic and adjacent product.
        decoded = _drive(**{"2": 6.0, "3": -12.0, "41": 3.0})
        result = dp.predict_flat(_settings("clean", 6000), decoded, self.cal)
        self.assertEqual(result.status, "supported")
        self.assertTrue(result.bracket.exact_gain)
        self.assertEqual(result.bracket.low_gain, 6000)
        knot = self.cal.cells["clean"].knots[0]
        expected = self._feature_formula(knot, decoded)
        for index in range(256):
            self.assertAlmostEqual(result.flat_change_db[index], expected[index], places=12)
        self.assertGreater(result.flat_change_db[2], 0.0)  # positive drive -> positive delta
        self.assertLess(result.flat_change_db[3], 0.0)  # negative drive -> negative delta
        # Output bins outside the fixture's diagonal support are exactly zero.
        for k in (0, 1, 42, 47, 48, 255):
            self.assertEqual(result.flat_change_db[k], 0.0)
        # Boundary bins 0, 1 and 42..255 are not inputs to the regression and
        # do not change the prediction (as long as support first-diff passes).
        boundary_changed = list(decoded)
        boundary_changed[0] = boundary_changed[1] = 0.0
        boundary_changed[42] = boundary_changed[47] = 1.0
        boundary_changed[48] = boundary_changed[255] = 0.5
        again = dp.predict_flat(_settings("clean", 6000), tuple(boundary_changed), self.cal)
        self.assertEqual(again.status, "supported")
        self.assertEqual(again.flat_change_db, result.flat_change_db)
        self.assertEqual(again.feature_vector, result.feature_vector)
        # Features: exact order and values.
        d40 = decoded[2:42]
        u = [value / 12.0 for value in d40]
        self.assertEqual(result.feature_vector[:40], tuple(u))
        self.assertEqual(result.feature_vector[40:80], tuple(v * v for v in u))
        self.assertEqual(result.feature_vector[80:],
                         tuple(u[i] * u[i + 1] for i in range(39)))

    def test_both_cells_at_8000_use_distinct_knots(self):
        decoded = _drive(**{"2": 12.0})
        clean = dp.predict_flat(_settings("clean", 8000), decoded, self.cal)
        high = dp.predict_flat(_settings("high", 8000), decoded, self.cal)
        self.assertEqual(clean.status, "supported")
        self.assertEqual(high.status, "supported")
        self.assertNotEqual(clean.cell, high.cell)
        self.assertNotEqual(clean.flat_change_db, high.flat_change_db)
        self.assertGreater(clean.flat_change_db[2], 0.0)
        self.assertLess(high.flat_change_db[2], 0.0)
        self.assertEqual(clean.flat_change_db[2], 15.0)  # 18*u - 3*u^2 at u=1
        self.assertEqual(high.flat_change_db[2], -4.5)  # -6*u + 1.5*u^2 at u=1

    def test_linear_gain_interpolation_and_exact_knots(self):
        decoded = _drive(**{"2": 6.0, "3": -6.0, "41": 12.0})
        low = dp.predict_flat(_settings("clean", 6000), decoded, self.cal)
        high = dp.predict_flat(_settings("clean", 8000), decoded, self.cal)
        mid = dp.predict_flat(_settings("clean", 7000), decoded, self.cal)
        self.assertEqual(mid.status, "supported")
        self.assertEqual((mid.bracket.low_gain, mid.bracket.high_gain), (6000, 8000))
        self.assertEqual(mid.bracket.weight, 0.5)
        self.assertEqual(len(mid.flat_change_db), 256)
        for index in range(256):
            self.assertAlmostEqual(
                mid.flat_change_db[index],
                low.flat_change_db[index]
                + 0.5 * (high.flat_change_db[index] - low.flat_change_db[index]),
                places=12)
        # Exact knots use that knot only, not interpolation.
        self.assertEqual(dp.predict_flat(_settings("clean", 6000), decoded, self.cal),
                         low)
        self.assertEqual(dp.predict_flat(_settings("clean", 8000), decoded, self.cal),
                         high)
        # High cell interpolation at the shared Gain 8000 uses high knots only.
        hlow = dp.predict_flat(_settings("high", 8000), decoded, self.cal)
        hhigh = dp.predict_flat(_settings("high", 10000), decoded, self.cal)
        hmid = dp.predict_flat(_settings("high", 9000), decoded, self.cal)
        self.assertEqual(hmid.bracket.weight, 0.5)
        for index in range(256):
            self.assertAlmostEqual(
                hmid.flat_change_db[index],
                0.5 * (hlow.flat_change_db[index] + hhigh.flat_change_db[index]),
                places=12)

    def test_out_of_range_gain_and_settings_mismatch_are_unsupported(self):
        zero = _zeros_drive()
        for cell, gain, reason in (
            ("clean", 5999, "gain_below_calibrated_range"),
            ("clean", 8001, "gain_above_calibrated_range"),
            ("high", 7999, "gain_below_calibrated_range"),
            ("high", 10001, "gain_above_calibrated_range"),
        ):
            with self.subTest(cell=cell, gain=gain):
                result = dp.predict_flat(_settings(cell, gain), zero, self.cal)
                self.assertEqual(result.status, "unsupported")
                self.assertEqual(result.reason, reason)
                self.assertIsNone(result.flat_change_db)
                self.assertIsNone(result.bracket)
        for overrides, reason in (
            (dict(cell="other"), "unsupported_cell"),
            (dict(c80_sha256="0" * 64), "c80_digest_mismatch"),
            (dict(neutral_settings_fingerprint="0" * 64), "settings_fingerprint_mismatch"),
            (dict(ds=1234), "unsupported_ds"),
            (dict(definition=1234), "unsupported_definition"),
            (dict(amp_volume=1), "unsupported_amp_volume"),
            (dict(rig_volume=1), "unsupported_rig_volume"),
        ):
            with self.subTest(reason=reason):
                settings = dataclasses.replace(_settings("clean", 7000), **overrides)
                result = dp.predict_flat(settings, zero, self.cal)
                self.assertEqual(result.status, "unsupported")
                self.assertIn(reason, result.reasons)
                self.assertIsNone(result.flat_change_db)

    def test_support_coordinate_bounds_inclusive_and_one_step_outside(self):
        # Inclusive min/max coordinates pass (first-diff = 30 at min is inclusive).
        at_min = dp.predict_flat(_settings("clean", 6000), _drive(**{"2": -30.0}), self.cal)
        self.assertEqual(at_min.status, "supported", at_min.reason)
        at_max = dp.predict_flat(_settings("clean", 6000), _drive(**{"2": 25.0}), self.cal)
        self.assertEqual(at_max.status, "supported", at_max.reason)
        below = dp.predict_flat(_settings("clean", 6000),
                                _drive(**{"2": -30.0 - 1e-6}), self.cal)
        self.assertEqual(below.status, "unsupported")
        self.assertEqual(below.reason, "support_coordinate_below_min")
        self.assertEqual(below.first_failing_coordinate, 2)
        self.assertIsNone(below.flat_change_db)
        self.assertEqual(len(below.support_checks), 1)
        self.assertFalse(below.support_checks[0].passed)
        self.assertEqual(below.support_checks[0].limit_value, -30.0)
        above = dp.predict_flat(_settings("clean", 6000),
                                _drive(**{"2": 25.0 + 1e-6}), self.cal)
        self.assertEqual(above.status, "unsupported")
        self.assertEqual(above.reason, "support_coordinate_above_max")
        self.assertEqual(above.first_failing_coordinate, 2)
        self.assertAlmostEqual(above.support_checks[0].limit_value, 25.0)

    def test_support_first_difference_bound_inclusive_and_one_step_outside(self):
        # Bins 2=15, 3=-15 give consecutive differences 15, 30, 15.
        at_bound = dp.predict_flat(_settings("clean", 6000),
                                   _drive(**{"2": 15.0, "3": -15.0}), self.cal)
        self.assertEqual(at_bound.status, "supported", at_bound.reason)
        self.assertAlmostEqual(at_bound.support_checks[0].actual_max_abs_first_difference_db,
                               30.0)
        outside = dp.predict_flat(_settings("clean", 6000),
                                  _drive(**{"2": 15.0 + 2e-6, "3": -15.0}), self.cal)
        self.assertEqual(outside.status, "unsupported")
        self.assertEqual(outside.reason, "support_first_difference_exceeded")
        self.assertIsNotNone(outside.first_failing_coordinate)
        self.assertIsNone(outside.flat_change_db)
        self.assertAlmostEqual(outside.support_checks[0].limit_value, 30.0)
        # The stock boundary bin 1 -> 2 is part of the same first-difference limit.
        boundary = list(_zeros_drive())
        boundary[2] = 15.0
        boundary[1] = -16.0
        result = dp.predict_flat(_settings("clean", 6000), tuple(boundary), self.cal)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "support_first_difference_exceeded")

    def test_support_l2_bound_inclusive_and_one_step_outside(self):
        value = 80.0 / math.sqrt(40.0)
        decoded = list(_zeros_drive())
        for k in range(2, 42):
            decoded[k] = value
        at_bound = dp.predict_flat(_settings("clean", 6000), tuple(decoded), self.cal)
        self.assertEqual(at_bound.status, "supported", at_bound.reason)
        self.assertAlmostEqual(at_bound.support_checks[0].actual_l2_norm_db, 80.0, places=9)
        outside = list(decoded)
        outside[2] = value * (1.0 + 1e-6)
        # Add enough excess to exceed the 1e-9 tolerance while remaining in coordinate bounds.
        outside[2] += 1e-4
        result = dp.predict_flat(_settings("clean", 6000), tuple(outside), self.cal)
        self.assertEqual(result.status, "unsupported")
        self.assertEqual(result.reason, "support_l2_exceeded")
        self.assertIsNone(result.first_failing_coordinate)
        self.assertIsNone(result.flat_change_db)
        self.assertAlmostEqual(result.support_checks[0].limit_value, 80.0)

    def test_support_required_at_every_used_knot_exact_ignores_neighbour(self):
        raw = _raw()
        raw["cells"]["clean"]["knots"][0]["support"]["max_l2_norm_db"] = 10.0
        cal = dp.validate_dense_calibration(raw)
        decoded = _drive(**{"2": 15.0})
        interp = dp.predict_flat(_settings("clean", 7000), decoded, cal)
        self.assertEqual(interp.status, "unsupported")
        self.assertEqual(interp.reason, "support_l2_exceeded")
        self.assertEqual(len(interp.support_checks), 2)
        self.assertFalse(interp.support_checks[0].passed)
        self.assertTrue(interp.support_checks[1].passed)
        self.assertEqual(interp.support_checks[0].knot_gain, 6000)
        self.assertEqual(interp.support_checks[1].knot_gain, 8000)
        # Exact 8000 uses only the 8000 knot, whose support is unchanged.
        exact = dp.predict_flat(_settings("clean", 8000), decoded, cal)
        self.assertEqual(exact.status, "supported")
        self.assertEqual(len(exact.support_checks), 1)
        self.assertEqual(exact.support_checks[0].knot_gain, 8000)
        # The high cell has its own distinct support/knots at Gain 8000.
        high = dp.predict_flat(_settings("high", 8000), decoded, cal)
        self.assertEqual(high.status, "supported")

    def test_predict_flat_integrity_errors_for_nonfinite_or_bad_shapes(self):
        settings = _settings("clean", 6000)
        for bad in (float("nan"), float("inf"), -float("inf"), True, "1.0", None):
            with self.subTest(value=bad):
                decoded = list(_zeros_drive())
                decoded[2] = bad
                with self.assertRaises(dt.DenseIntegrityError):
                    dp.predict_flat(settings, tuple(decoded), self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(settings, [0.0] * 255, self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(settings, [0.0] * 257, self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(settings, "0" * 256, self.cal)  # type: ignore[arg-type]
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(settings, None, self.cal)  # type: ignore[arg-type]
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(dataclasses.replace(_settings("clean", 6000), gain=True),
                            _zeros_drive(), self.cal)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(settings, _zeros_drive(), None)  # type: ignore[arg-type]
        raw = _raw()
        raw["cells"]["clean"]["knots"][0]["weights"][0][0] = float("nan")
        with self.assertRaises(dt.DenseCalibrationError):
            dp.predict_flat(settings, _zeros_drive(), raw)  # type: ignore[arg-type]

    def test_no_disk_io_during_prediction_and_no_raw_model_id(self):
        cal = dp.load_dense_calibration(FIXTURE_PATH, FIXTURE_SHA256)
        settings = _settings("clean", 7000)
        zero = _zeros_drive()
        with mock.patch("builtins.open", side_effect=AssertionError("disk I/O")), \
                mock.patch.object(Path, "read_bytes", side_effect=AssertionError("disk I/O")), \
                mock.patch.object(Path, "write_bytes", side_effect=AssertionError("disk I/O")):
            neutral = dp.predict_neutral(settings, cal)
            drive = dp.build_drive(fx.fixture_measurement(
                {k: neutral.neutral_knees_dbfs[k - 2] for k in dt.KNEE_BINS}), neutral)
            prediction = dp.predict_flat(settings, zero, cal)
        self.assertEqual(drive.status, "supported")
        self.assertEqual(prediction.status, "supported")
        self.assertEqual(prediction.flat_change_db, (0.0,) * 256)
        # Public signatures accept only settings/points/neutral/decoded/calibration.
        self.assertEqual(list(inspect.signature(dp.load_dense_calibration).parameters),
                         ["path", "expected_sha256"])
        self.assertEqual(list(inspect.signature(dp.predict_neutral).parameters),
                         ["settings", "calibration"])
        self.assertEqual(list(inspect.signature(dp.build_drive).parameters),
                         ["points", "neutral"])
        self.assertEqual(list(inspect.signature(dp.predict_flat).parameters),
                         ["settings", "decoded_drive", "calibration"])
        with self.assertRaises(TypeError):
            dt.DenseSettings(  # type: ignore[call-arg]
                cell="clean", gain=6000, ds=8192, definition=8192,
                c80_sha256=dt.C80_SHA256,
                neutral_settings_fingerprint=fx.FIXTURE_CELLS["clean"]["settings_fingerprint"],
                amp_volume=7160, rig_volume=8192, model_id="forbidden")

    def test_typed_unsupported_results_are_separate_from_integrity_exceptions(self):
        unsupported = dp.predict_flat(_settings("clean", 9999), _zeros_drive(), self.cal)
        self.assertIsInstance(unsupported, dt.DensePrediction)
        self.assertEqual(unsupported.status, "unsupported")
        self.assertFalse(unsupported.usable)
        with self.assertRaises(dt.DenseCalibrationError):
            dp.load_dense_calibration(FIXTURE_PATH, "0" * 64)
        with self.assertRaises(dt.DenseIntegrityError):
            dp.predict_flat(_settings("clean", 6000), [float("nan")] * 256, self.cal)

    def test_dense_decision_record_marks_unchanged_by_identity(self):
        original = object()
        unchanged = dt.DenseDecision(original=original, replacement=original,
                                     trace={"status": "skipped"},
                                     expected_readback={})
        self.assertFalse(unchanged.applied)
        changed = dt.DenseDecision(original=original, replacement=object(),
                                   trace={"status": "applied"},
                                   expected_readback={"params": {}})
        self.assertTrue(changed.applied)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            unchanged.trace = {}  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
