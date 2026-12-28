"""Tests for the packaged dense-response predictor and calibration asset (Task 93C).

Uses the shipped packaged asset plus synthetic calibration parts; no research
files, NAM identifiers, native renderer or KRIG tools are required.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nam2krig import contracts as stage_contracts
from nam2krig.calibration import loader as pl
from nam2krig.calibration import loader as v2
from nam2krig import dense_types as dt
from nam2krig.conversion import predictor as pr

ROOT = Path(__file__).resolve().parents[2]
ASSET_PATH = ROOT / "src" / "nam2krig" / "calibration" / "assets" / pl.ASSET_FILENAME


def _drive(core=None, *, taper=False):
    values = [0.0] * 256
    if core is not None:
        for i, k in enumerate(dt.KNEE_BINS):
            values[k] = float(core[i])
    if taper and core is not None:
        top = float(core[-1])
        for k in dt.TAPER_BINS:
            values[k] = top * (1.0 + math.cos(math.pi * (k - 41) / 7.0)) / 2.0
    return values


def _response(scale=0.01, shift=0.0):
    values = [shift + scale * (k - 128) for k in range(256)]
    values[0] = 0.0
    return values


def _slopes(scale=0.001, bias=0.0):
    rows = []
    for i in range(40):
        row = [bias + scale * ((i - 19) * (k - 110)) for k in range(256)]
        row[0] = 0.0
        rows.append(row)
    return rows


def _parts(c80_knots=None, direct_knots=None):
    if c80_knots is None:
        c80_knots = [
            {
                "effective_gain": 6000,
                "basis_drives": [
                    [0.0] * 40,
                    [(j + 1) / 10.0 for j in range(40)],
                ],
                "basis_responses": [_response(0.01), _response(-0.02, 0.3)],
                "central_slopes": _slopes(0.001, 0.02),
            },
        ]
    if direct_knots is None:
        direct_knots = [
            {
                "effective_gain": 6000,
                "basis_drives": [[1.0 if j == 3 else 0.0 for j in range(40)]],
                "basis_responses": [_response(0.03, -0.1)],
                "central_slopes": _slopes(0.002, -0.01),
            },
        ]
    return {"routes": {"C80": c80_knots, "Direct": direct_knots}}


def _asset(c80_knots=None, direct_knots=None):
    raw = pl.build_predictor_asset(_parts(c80_knots, direct_knots))
    return pl.validate_predictor_asset(raw), raw


def _request(route="C80", E=6000, gain=6000, ds=8192, definition=8192,
             core=None, *, requested_drive=None, decoded_drive=None):
    if core is None:
        core = [0.0] * 40
    decoded = _drive(core, taper=True) if decoded_drive is None else decoded_drive
    requested = _drive(core, taper=True) if requested_drive is None else requested_drive
    return pr.make_prediction_request(
        route=route, effective_gain=E, written_gain=gain, ds=ds,
        definition=definition, requested_drive_db=requested,
        decoded_drive_db=decoded)


def _law_request(route, E, core=None, *, requested_drive=None, decoded_drive=None):
    law = v2.law_at(E)
    return _request(route=route, E=E, gain=law.written_gain, ds=law.ds,
                    definition=8192, core=core,
                    requested_drive=requested_drive, decoded_drive=decoded_drive)


class PackagedAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asset = pl.load_packaged_predictor_asset()

    def test_packaged_asset_hash_versions_units_dimensions(self):
        self.assertEqual(pl.APPROVED_ASSET_SHA256,
                         "cc4a9265430e0dc24b68f87f66baa78047323fa0437448cff480f24ff4ca4ec3")
        self.assertEqual(hashlib.sha256(ASSET_PATH.read_bytes()).hexdigest(),
                         pl.APPROVED_ASSET_SHA256)
        self.assertEqual(self.asset.asset_sha256, pl.APPROVED_ASSET_SHA256)
        self.assertEqual(self.asset.schema, "nam2krig.dense.predictor.v1")
        self.assertEqual(self.asset.schema_version, 1)
        self.assertEqual(self.asset.asset_version, "dense-predictor-v1")
        self.assertEqual(self.asset.calibration_revision, "dense-predictor-rev1")
        self.assertEqual(self.asset.binary_rate_hz, 44100)
        self.assertEqual(self.asset.bins, 256)
        self.assertEqual(self.asset.input_bins, tuple(range(2, 42)))
        self.assertEqual(self.asset.units.basis_drives,
                         "dB decoded 0x11 drive bins 2..41")
        self.assertEqual(self.asset.protocol.version, pl.PROTOCOL_VERSION)
        self.assertEqual(self.asset.protocol.sha256, pl.PROTOCOL_SHA256)
        self.assertEqual(self.asset.protocol.stimulus_sha256, dt.DI_SHA256)
        self.assertEqual(set(self.asset.routes), {"C80", "Direct"})
        self.assertEqual([k.effective_gain for k in self.asset.routes["C80"].knots],
                         [6000, 10000, 13500])
        self.assertEqual([k.effective_gain for k in self.asset.routes["Direct"].knots],
                         [6000, 10000, 13500])
        self.assertEqual([k.basis_count for k in self.asset.routes["C80"].knots],
                         [23, 24, 24])
        self.assertEqual([k.basis_count for k in self.asset.routes["Direct"].knots],
                         [23, 24, 24])
        for route in self.asset.routes.values():
            for knot in route.knots:
                self.assertEqual(len(knot.basis_drives), knot.basis_count)
                self.assertTrue(all(len(r) == 40 for r in knot.basis_drives))
                self.assertEqual(len(knot.basis_responses), knot.basis_count)
                self.assertTrue(all(len(r) == 256 for r in knot.basis_responses))
                self.assertEqual(len(knot.central_slopes), 40)
                self.assertTrue(all(len(r) == 256 for r in knot.central_slopes))
                self.assertTrue(all(math.isfinite(v) for r in knot.basis_drives for v in r))
                self.assertTrue(all(math.isfinite(v) for r in knot.basis_responses for v in r))
                self.assertTrue(all(math.isfinite(v) for r in knot.central_slopes for v in r))
                law = v2.law_at(knot.effective_gain)
                self.assertEqual(knot.written_gain, law.written_gain)
                self.assertEqual(knot.ds, law.ds)
                self.assertEqual(knot.definition, 8192)
                self.assertEqual(knot.operating.amp_volume, 7160)
                self.assertEqual(knot.operating.rig_volume, 8192)
                self.assertEqual(knot.operating.gate, 0)
                self.assertEqual(knot.operating.unit_1408_0, 1)

    def test_asset_contains_only_generic_metadata(self):
        text = ASSET_PATH.read_text(encoding="utf-8").lower()
        for forbidden in (
            "out/research", "handover/", "/users/", ".nam", ".krig", ".wav",
            "render_krig", "native_render", "zamphenom", "nam_sha256",
            "model_id", "model_name", "family", "71c43f03", "dcfd94ba",
            "a48e26d0", "3558fe68", "54fb1de7", "b65f149c", "a21c89cc",
            "09afdbbf", "0bea7701",
        ):
            self.assertNotIn(forbidden, text)

    def test_pyproject_packages_asset_and_old_assets_stay_present(self):
        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn('"nam2krig.calibration"', text)
        self.assertIn('"nam2krig.conversion"', text)
        self.assertIn('"nam2krig.calibration" = [', text)
        self.assertIn('assets/*.json', text)
        self.assertIn('assets/*.kpreset', text)
        self.assertIn('"nam2krig.kemper"', text)
        self.assertIn('"nam2krig.measure"', text)

    def test_runtime_source_has_no_research_paths_renderer_or_model_ids(self):
        for path in (ROOT / "src" / "nam2krig" / "calibration" / "loader.py",
                     ROOT / "src" / "nam2krig" / "conversion" / "predictor.py"):
            name = path.name
            source = path.read_text()
            for forbidden in ("out" + "/research", "handover" + "/", "/" + "Users" + "/",
                              "http" + "://", "https" + "://", "render_krig",
                              "native_render", "subprocess", "socket", "urllib"):
                self.assertNotIn(forbidden, source.lower(), (name, forbidden))
            tree = ast.parse(source)
            imports = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.update(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imports.add(node.module or "")
            self.assertFalse(any(
                module.startswith(("tools", "out", "handover"))
                or "dense_experimental" in module or "converter" in module
                for module in imports), imports)


class AssetLoaderCorruptionTests(unittest.TestCase):
    def setUp(self):
        _, self.raw = _asset()
        self.good_bytes = pl.serialize_predictor_asset(self.raw)
        self.good_sha = hashlib.sha256(self.good_bytes).hexdigest()

    def _reload(self, raw):
        data = pl.serialize_predictor_asset(raw)
        return pl.load_predictor_asset_bytes(data, hashlib.sha256(data).hexdigest())

    def test_loader_round_trip_and_bytes_checks(self):
        loaded = pl.load_predictor_asset_bytes(self.good_bytes, self.good_sha)
        self.assertEqual(loaded.asset_sha256, self.good_sha)
        self.assertEqual(loaded.routes["C80"].knots[0].basis_count, 2)
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(self.good_bytes, "0" * 64)
        # non-canonical bytes
        pretty = json.dumps(self.raw, sort_keys=True, indent=1).encode() + b"\n"
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(pretty, hashlib.sha256(pretty).hexdigest())
        for payload in (
            self.good_bytes.rstrip(b"\n"),
            self.good_bytes + b"\n",
            self.good_bytes.replace(b"\n", b"\r\n"),
            b"\xff\xfe",
            b'{"schema": NaN}\n',
            b'{"a": 1, "a": 2}\n',
        ):
            with self.assertRaises(pl.PredictorCalibrationError):
                pl.load_predictor_asset_bytes(payload, hashlib.sha256(payload).hexdigest())

    def test_missing_file_is_distinct_from_corrupt_asset(self):
        with self.assertRaises(pl.PredictorCalibrationMissingError) as cm:
            pl.load_predictor_asset(Path("/nonexistent/predictor.json"), self.good_sha)
        self.assertIsInstance(cm.exception, pl.PredictorCalibrationError)
        self.assertEqual(cm.exception.kind, "missing_calibration_file")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corrupt.json"
            p.write_bytes(self.good_bytes)
            with self.assertRaises(pl.PredictorCalibrationError) as cm2:
                pl.load_predictor_asset(p, "0" * 64)
            self.assertNotIsInstance(cm2.exception, pl.PredictorCalibrationMissingError)
        # packaged loader missing resource is also the missing class, not corrupt
        with mock.patch.object(pl.resources, "files", side_effect=ModuleNotFoundError("absent")), \
                self.assertRaises(pl.PredictorCalibrationMissingError):
            pl.load_packaged_predictor_asset()
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(self.good_bytes, "not-a-sha")

    def test_validator_rejects_every_corruption_class(self):
        mutations = []

        def add(name, fn):
            raw = copy.deepcopy(self.raw)
            fn(raw)
            mutations.append((name, raw))

        add("schema", lambda r: r.__setitem__("schema", "bad"))
        add("schema_version", lambda r: r.__setitem__("schema_version", 2))
        add("asset_version", lambda r: r.__setitem__("asset_version", "bad"))
        add("revision", lambda r: r.__setitem__("calibration_revision", "bad revision"))
        add("rate", lambda r: r.__setitem__("binary_rate_hz", 48000))
        add("bins", lambda r: r.__setitem__("bins", 255))
        add("input_bins", lambda r: r.__setitem__("input_bins", [1] * 40))
        add("frequency_formula", lambda r: r.__setitem__("frequency_formula", "bad"))
        add("units_missing", lambda r: r["units"].__setitem__("basis_drives", ""))
        add("units_wrong", lambda r: r["units"].__setitem__("basis_drives", "dB"))
        add("protocol_sha", lambda r: r["protocol"].__setitem__("sha256", "0" * 64))
        add("protocol_version", lambda r: r["protocol"].__setitem__("version", "bad"))
        add("protocol_stimulus", lambda r: r["protocol"].__setitem__("stimulus_sha256", "0" * 64))
        add("interp_between", lambda r: r["interpolation"].__setitem__("between_knots", "bad"))
        add("interp_out", lambda r: r["interpolation"].__setitem__("out_of_range", "bad"))
        add("interp_unvalidated", lambda r: r["interpolation"].__setitem__("unvalidated_for_f", []))
        add("solver_name", lambda r: r["solver"].__setitem__("name", "bad"))
        add("solver_tol", lambda r: r["solver"].__setitem__("tolerance", 0.1))
        add("warning_threshold", lambda r: r["warning_policy"].__setitem__(
            "large_residual_warn_db", float("nan")))
        add("warning_threshold_neg", lambda r: r["warning_policy"].__setitem__(
            "large_residual_warn_db", -1.0))
        add("warning_note", lambda r: r["warning_policy"].__setitem__("note", "bad"))
        add("validation_note", lambda r: r["validation"].__setitem__("exact_knots", "bad"))
        add("missing_route", lambda r: r["routes"].pop("Direct"))
        add("extra_root_key", lambda r: r.__setitem__("extra", 1))
        add("route_name", lambda r: r["routes"]["C80"].__setitem__("route", "Direct"))
        add("knot_count", lambda r: r["routes"]["C80"].__setitem__("knot_count", 9))
        add("knot_order_dup", lambda r: r["routes"]["C80"].__setitem__("knots", [
            r["routes"]["C80"]["knots"][0], r["routes"]["C80"]["knots"][0]]))
        add("written_gain_law", lambda r: r["routes"]["C80"]["knots"][0].__setitem__(
            "written_gain", 6001))
        add("ds_law", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("ds", 8193))
        add("definition", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("definition", 4096))
        add("amp_volume", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("amp_volume", 100))
        add("rig_volume", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("rig_volume", 100))
        add("gate", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("gate", 10100))
        add("unit_1408", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("unit_1408_0", 0))
        add("basis_count", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("basis_count", 3))
        add("input_count", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("input_count", 39))
        add("output_count", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("output_count", 255))
        add("basis_drive_short", lambda r: r["routes"]["C80"]["knots"][0]["basis_drives"][0].pop())
        add("basis_response_short", lambda r: r["routes"]["C80"]["knots"][0]["basis_responses"][0].pop())
        add("slope_row_missing", lambda r: r["routes"]["C80"]["knots"][0]["central_slopes"].pop())
        add("nonfinite_drive", lambda r: r["routes"]["C80"]["knots"][0]["basis_drives"][0].__setitem__(0, float("inf")))
        add("bool_value", lambda r: r["routes"]["C80"]["knots"][0]["basis_drives"][0].__setitem__(0, True))
        add("drive_hash", lambda r: r["routes"]["C80"]["knots"][0].__setitem__(
            "basis_drives_sha256", "0" * 64))
        add("response_hash", lambda r: r["routes"]["C80"]["knots"][0].__setitem__(
            "basis_responses_sha256", "0" * 64))
        add("slope_hash", lambda r: r["routes"]["C80"]["knots"][0].__setitem__(
            "central_slopes_sha256", "0" * 64))
        add("knot_extra_key", lambda r: r["routes"]["C80"]["knots"][0].__setitem__("extra", 1))
        add("route_knots_not_list", lambda r: r["routes"]["C80"].__setitem__("knots", {}))
        for name, raw in mutations:
            with self.subTest(name=name):
                with self.assertRaises(pl.PredictorCalibrationError):
                    pl.validate_predictor_asset(raw)
                # Even if internal hash changed, serialization only happens after validation.
                with self.assertRaises(pl.PredictorCalibrationError):
                    pl.serialize_predictor_asset(raw)

    def test_build_from_parts_rejects_bad_parts(self):
        good = _parts()
        bad_cases = []
        p = copy.deepcopy(good)
        p["extra"] = 1
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"].pop("C80")
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"] = []
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"][0]["extra"] = 1
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"][0]["effective_gain"] = 16000
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"][0]["basis_drives"] = []
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"][0]["central_slopes"][0].pop()
        bad_cases.append(p)
        p = copy.deepcopy(good)
        p["routes"]["C80"][0]["basis_drives"][0][0] = float("nan")
        bad_cases.append(p)
        for i, parts in enumerate(bad_cases):
            with self.subTest(case=i), self.assertRaises(pl.PredictorCalibrationError):
                pl.build_predictor_asset(parts)


class PredictorBehaviorTests(unittest.TestCase):
    def test_exact_knot_fit_broad_plus_incremental_and_preserves_drives(self):
        asset, _ = _asset()
        # exact basis drive: weights [0, 1], residual 0, broad = Y1, incremental 0
        core = [(j + 1) / 10.0 for j in range(40)]
        req = _request(core=core)
        res = pr.predict_delta(asset, req)
        self.assertTrue(res.supported)
        self.assertEqual(res.evaluation_kind, pr.EVALUATION_EXACT_KNOT)
        self.assertTrue(res.exact_knot)
        self.assertFalse(res.between_knots)
        self.assertFalse(res.out_of_domain)
        self.assertEqual(res.warnings, ())
        self.assertEqual(res.unvalidated_regions, ())
        self.assertEqual(res.weights_sum, 1.0)
        self.assertEqual(len(res.weights), 2)
        self.assertTrue(all(w >= 0.0 for w in res.weights))
        self.assertAlmostEqual(sum(res.weights), 1.0, places=12)
        self.assertAlmostEqual(res.weights[0], 0.0, places=12)
        self.assertAlmostEqual(res.weights[1], 1.0, places=12)
        self.assertLess(res.residual_max_abs_db, 1e-9)
        self.assertEqual(res.broad_response_db, res.fits[0].broad_response_db)
        for actual, expected in zip(
                res.fits[0].broad_response_db, _response(-0.02, 0.3), strict=True):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertTrue(all(abs(v) < 1e-12 for v in res.incremental_response_db))
        for actual, expected in zip(res.delta_db, res.broad_response_db, strict=True):
            self.assertAlmostEqual(actual, expected, places=12)
        self.assertEqual(res.requested_drive_db, req.requested_drive_db)
        self.assertEqual(res.decoded_drive_db, req.decoded_drive_db)

    def test_decompose_broad_plus_residual_central_slope(self):
        asset, _ = _asset()
        core = [0.2 * (j + 1) / 4.0 for j in range(40)]
        req = _request(core=core)
        res = pr.predict_delta(asset, req)
        self.assertTrue(res.supported)
        self.assertIsNotNone(res.weights)
        self.assertIsNotNone(res.residual_db)
        # verify fit independently
        B = asset.routes["C80"].knots[0].basis_drives
        fitted_manual = [
            sum(res.weights[i] * B[i][j] for i in range(len(B))) for j in range(40)
        ]
        for a, b in zip(fitted_manual, res.fitted_drive_db, strict=True):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(sum(res.weights), 1.0, places=12)
        self.assertTrue(all(w >= -1e-15 for w in res.weights))
        # residual = decoded - fitted
        expected_res = [core[j] - fitted_manual[j] for j in range(40)]
        for a, b in zip(expected_res, res.residual_db, strict=True):
            self.assertAlmostEqual(a, b, places=12)
        # incremental = residual @ central_slopes (rows 2..41, cols 0..255)
        S = asset.routes["C80"].knots[0].central_slopes
        for k in (0, 2, 50, 128, 255):
            inc = sum(res.residual_db[i] * S[i][k] for i in range(40))
            self.assertAlmostEqual(inc, res.incremental_response_db[k], places=11)
        # delta = broad + incremental
        for k in range(256):
            self.assertAlmostEqual(res.delta_db[k],
                                   res.broad_response_db[k] + res.incremental_response_db[k],
                                   places=12)
        # request and decoded preserved exactly; mixture not written back
        self.assertEqual(res.requested_drive_db, req.requested_drive_db)
        self.assertEqual(res.decoded_drive_db, req.decoded_drive_db)
        self.assertNotEqual(list(res.decoded_drive_db[2:42]), list(res.fitted_drive_db))

    def test_requested_drive_is_preserved_even_when_different_from_decoded(self):
        asset, _ = _asset()
        core = [1.0] * 40
        requested = _drive([0.0] * 40)  # deliberately different encoded request
        decoded = _drive(core, taper=True)
        req = _request(core=core, requested_drive=requested, decoded_drive=decoded)
        res = pr.predict_delta(asset, req)
        self.assertTrue(res.supported)
        self.assertEqual(res.requested_drive_db, tuple(requested))
        self.assertEqual(res.decoded_drive_db, tuple(decoded))
        # prediction came from decoded (not requested)
        res_zero = pr.predict_delta(asset, _request(core=[0.0] * 40,
                                                    requested_drive=requested,
                                                    decoded_drive=decoded))
        self.assertEqual(res.delta_db, res_zero.delta_db)

    def test_single_bin_perturbation_orientation_and_sign_both_routes(self):
        base_core = [0.2 * (j + 1) for j in range(40)]
        # One basis vector per route -> weights are always exactly [1.0], so the
        # incremental term is exactly residual @ central_slopes.
        asset = pl.validate_predictor_asset(pl.build_predictor_asset(_parts(
            c80_knots=[{
                "effective_gain": 6000,
                "basis_drives": [base_core],
                "basis_responses": [_response(0.01)],
                "central_slopes": _slopes(0.001, 0.02),
            }],
            direct_knots=[{
                "effective_gain": 6000,
                "basis_drives": [base_core],
                "basis_responses": [_response(0.03, -0.1)],
                "central_slopes": _slopes(0.002, -0.01),
            }],
        )))
        for route, E in (("C80", 6000), ("Direct", 6000)):
            knot = asset.routes[route].knot(E)
            base_req = _request(route=route, E=E, gain=6000, ds=8192, core=base_core)
            base_res = pr.predict_delta(asset, base_req)
            self.assertTrue(base_res.supported)
            self.assertEqual(base_res.weights, (1.0,))
            S = knot.central_slopes
            eps = 0.125
            for j in (0, 2, 19, 39):
                core_plus = list(base_core)
                core_plus[j] += eps
                core_minus = list(base_core)
                core_minus[j] -= eps
                rp = pr.predict_delta(asset, _request(route=route, E=E, gain=6000,
                                                      ds=8192, core=core_plus))
                rm = pr.predict_delta(asset, _request(route=route, E=E, gain=6000,
                                                      ds=8192, core=core_minus))
                self.assertEqual(rp.weights, (1.0,))
                self.assertEqual(rm.weights, (1.0,))
                self.assertEqual(rp.broad_response_db, base_res.broad_response_db)
                # Orientation: input bin j changes output bin k by eps * slope[j][k].
                for k in (0, 2, 17, 64, 128, 200, 255):
                    self.assertAlmostEqual(
                        rp.incremental_response_db[k] - base_res.incremental_response_db[k],
                        eps * S[j][k], places=11)
                    self.assertAlmostEqual(
                        rm.incremental_response_db[k] - base_res.incremental_response_db[k],
                        -eps * S[j][k], places=11)
                # Sign reversal and orientation row mapping.
                diff = [a - b for a, b in zip(rp.delta_db, rm.delta_db, strict=True)]
                for k in range(256):
                    self.assertAlmostEqual(diff[k], 2.0 * eps * S[j][k], places=11)
                self.assertEqual(rp.requested_drive_db[2 + j],
                                 base_req.requested_drive_db[2 + j] + eps)

    def test_real_asset_exact_knots_both_routes_and_ds_boundary_estimate(self):
        asset = pl.load_packaged_predictor_asset()
        for route in ("C80", "Direct"):
            for E in (6000, 10000, 13500):
                law = v2.law_at(E)
                knot = asset.routes[route].knot(E)
                core = list(knot.basis_drives[0])
                req = _request(route=route, E=E, gain=law.written_gain,
                               ds=law.ds, core=core)
                res = pr.predict_delta(asset, req)
                self.assertTrue(res.supported)
                self.assertEqual(res.evaluation_kind, pr.EVALUATION_EXACT_KNOT)
                self.assertEqual(res.evaluated_coordinates.effective_gain, E)
                self.assertTrue(res.evaluated_coordinates.requested_matches_evaluated)
                self.assertEqual(len(res.delta_db), 256)
                self.assertTrue(all(math.isfinite(v) for v in res.delta_db))
                self.assertAlmostEqual(sum(res.weights), 1.0, places=12)
                self.assertTrue(all(w >= -1e-15 for w in res.weights))
        # real between-knot estimate inside the shared 6000..10000 base-DS span
        req_between = _law_request("C80", 9000, core=[0.0] * 40)
        res_between = pr.predict_delta(asset, req_between)
        self.assertTrue(res_between.supported)
        self.assertEqual(res_between.evaluation_kind, pr.EVALUATION_BETWEEN_KNOTS)
        self.assertTrue(res_between.between_knots)
        self.assertTrue(res_between.unvalidated_for_f)
        self.assertEqual(res_between.warning_codes, (pr.WARN_BETWEEN_KNOT,))
        self.assertEqual(res_between.evaluated_coordinates.bracket_low_effective_gain, 6000)
        self.assertEqual(res_between.evaluated_coordinates.bracket_high_effective_gain, 10000)
        # crossing the 10000..13500 DS regime boundary warns and remains unvalidated
        req_cross = _law_request("C80", 12000, core=[0.0] * 40)
        res_cross = pr.predict_delta(asset, req_cross)
        self.assertTrue(res_cross.supported)
        self.assertIn(pr.WARN_BETWEEN_KNOT, res_cross.warning_codes)
        self.assertIn(pr.WARN_DS_REGIME_CROSSED, res_cross.warning_codes)
        self.assertEqual(res_cross.evaluated_coordinates.bracket_low_effective_gain, 10000)
        self.assertEqual(res_cross.evaluated_coordinates.bracket_high_effective_gain, 13500)
        # Direct E8000 is now a supported between-knot estimate (no longer out-of-domain)
        req_direct_between = _law_request("Direct", 8000, core=[0.0] * 40)
        res_direct_between = pr.predict_delta(asset, req_direct_between)
        self.assertTrue(res_direct_between.supported)
        self.assertEqual(res_direct_between.evaluation_kind, pr.EVALUATION_BETWEEN_KNOTS)
        self.assertEqual(res_direct_between.evaluated_coordinates.bracket_low_effective_gain, 6000)
        self.assertEqual(res_direct_between.evaluated_coordinates.bracket_high_effective_gain, 10000)
        # above-range request estimates at the preserved 13500 boundary for both routes
        for route in ("C80", "Direct"):
            req_boundary = _law_request(route, 13700, core=[0.0] * 40)
            res_boundary = pr.predict_delta(asset, req_boundary)
            self.assertTrue(res_boundary.supported)
            self.assertEqual(res_boundary.evaluation_kind,
                             pr.EVALUATION_OUT_OF_DOMAIN_BOUNDARY)
            self.assertTrue(res_boundary.out_of_domain)
            self.assertFalse(res_boundary.exact_knot)
            self.assertEqual(res_boundary.requested_coordinates.effective_gain, 13700)
            self.assertEqual(res_boundary.evaluated_coordinates.effective_gain, 13500)
            self.assertFalse(res_boundary.evaluated_coordinates.requested_matches_evaluated)
            self.assertIn(pr.WARN_OUT_OF_DOMAIN_BOUNDARY, res_boundary.warning_codes)
            self.assertIn(pr.WARN_DS_REGIME_CROSSED, res_boundary.warning_codes)
            self.assertTrue(res_boundary.unvalidated_for_f)

    def test_large_residual_warns_and_band_is_diagnostic(self):
        asset, _ = _asset()
        # N=2 basis contains zero drive; target one-bin +1.5 has max residual 1.5 -> no warning
        core = [0.0] * 40
        core[5] = 1.5
        res_small = pr.predict_delta(asset, _request(core=core))
        self.assertNotIn(pr.WARN_LARGE_RESIDUAL, res_small.warning_codes)
        core[5] = 3.0
        res_large = pr.predict_delta(asset, _request(core=core))
        self.assertIn(pr.WARN_LARGE_RESIDUAL, res_large.warning_codes)
        warning = next(w for w in res_large.warnings if w.code == pr.WARN_LARGE_RESIDUAL)
        self.assertEqual(warning.stage, "predicted_response")
        self.assertEqual(warning.action, "warn_and_continue")
        self.assertEqual(warning.observed["diagnostic_band"], ">2_to_5")
        self.assertEqual(warning.observed["threshold_db"], 2.0)
        self.assertIn("not rejection", warning.applicable_range)
        self.assertTrue(warning.consequence)
        core[5] = 7.0
        res_very_large = pr.predict_delta(asset, _request(core=core))
        w2 = next(w for w in res_very_large.warnings if w.code == pr.WARN_LARGE_RESIDUAL)
        self.assertEqual(w2.observed["diagnostic_band"], ">5")

    def test_between_knot_linear_blend_same_ds_regime(self):
        # Build two C80 knots both in the base DS regime (6000 and 12000).
        k6000 = {
            "effective_gain": 6000,
            "basis_drives": [[0.0] * 40, [1.0] * 40],
            "basis_responses": [_response(0.01), _response(-0.02, 0.3)],
            "central_slopes": _slopes(0.001, 0.02),
        }
        k12000 = {
            "effective_gain": 12000,
            "basis_drives": [[0.0] * 40, [2.0] * 40],
            "basis_responses": [_response(0.05, 1.0), _response(-0.04, 0.7)],
            "central_slopes": _slopes(0.003, -0.04),
        }
        asset, _ = _asset(c80_knots=[k6000, k12000])
        core = [0.5] * 40
        low = pr.predict_delta(asset, _law_request("C80", 6000, core=core))
        high = pr.predict_delta(asset, _law_request("C80", 12000, core=core))
        for E, t in ((9000, 0.5), (8000, 1.0 / 3.0), (10000, 2.0 / 3.0)):
            res = pr.predict_delta(asset, _law_request("C80", E, core=core))
            self.assertTrue(res.supported)
            self.assertTrue(res.between_knots)
            self.assertEqual(res.evaluation_kind, pr.EVALUATION_BETWEEN_KNOTS)
            self.assertIsNone(res.weights)
            self.assertIsNone(res.residual_db)
            self.assertEqual(len(res.fits), 2)
            self.assertEqual(res.unvalidated_regions, ("between_knot_effective_gain",))
            self.assertEqual(res.warning_codes, (pr.WARN_BETWEEN_KNOT,))
            self.assertNotIn(pr.WARN_DS_REGIME_CROSSED, res.warning_codes)
            self.assertAlmostEqual(res.blend_weight, t, places=12)
            for k in (0, 2, 128, 255):
                self.assertAlmostEqual(
                    res.delta_db[k],
                    (1 - t) * low.delta_db[k] + t * high.delta_db[k], places=11)
                self.assertAlmostEqual(
                    res.broad_response_db[k],
                    (1 - t) * low.broad_response_db[k] + t * high.broad_response_db[k],
                    places=11)
                self.assertAlmostEqual(
                    res.incremental_response_db[k],
                    (1 - t) * low.incremental_response_db[k] +
                    t * high.incremental_response_db[k], places=11)
        # Exact knot at high has no between warning and uses high only.
        res_high = pr.predict_delta(asset, _law_request("C80", 12000, core=core))
        self.assertTrue(res_high.exact_knot)
        self.assertEqual(res_high.warning_codes, ())

    def test_between_knot_warning_order_and_ds_crossing_with_large_residual(self):
        asset = pl.load_packaged_predictor_asset()
        # large residual + between 10000/13500 (DS crossing) -> ordered warnings
        core = [0.0] * 40
        core[0] = 12.0
        core[1] = 9.0
        res = pr.predict_delta(asset, _law_request("C80", 12000, core=core))
        self.assertTrue(res.supported)
        self.assertEqual(
            res.warning_codes,
            (pr.WARN_BETWEEN_KNOT, pr.WARN_DS_REGIME_CROSSED, pr.WARN_LARGE_RESIDUAL))
        self.assertEqual(
            res.unvalidated_regions,
            ("between_knot_effective_gain", "ds_regime_boundary_crossing"))
        self.assertTrue(res.unvalidated_for_f)
        # between 6000/10000 stays in one DS regime: no DS crossing warning
        res_base = pr.predict_delta(asset, _law_request("C80", 9000, core=core))
        self.assertEqual(
            res_base.warning_codes,
            (pr.WARN_BETWEEN_KNOT, pr.WARN_LARGE_RESIDUAL))

    def test_out_of_range_boundary_preserves_requested_controls_and_reports_both(self):
        asset, _ = _asset(c80_knots=[
            {
                "effective_gain": 6000,
                "basis_drives": [[0.0] * 40, [1.0] * 40],
                "basis_responses": [_response(0.01), _response(-0.02, 0.3)],
                "central_slopes": _slopes(0.001, 0.02),
            },
            {
                "effective_gain": 13500,
                "basis_drives": [[0.0] * 40, [2.0] * 40],
                "basis_responses": [_response(0.05, 1.0), _response(-0.04, 0.7)],
                "central_slopes": _slopes(0.003, -0.04),
            },
        ])
        core = [0.4] * 40
        # below minimum (same base DS regime)
        req_low = _law_request("C80", 3000, core=core)
        res_low = pr.predict_delta(asset, req_low)
        self.assertTrue(res_low.supported)
        self.assertEqual(res_low.evaluation_kind, pr.EVALUATION_OUT_OF_DOMAIN_BOUNDARY)
        self.assertTrue(res_low.out_of_domain)
        self.assertEqual(res_low.requested_coordinates.effective_gain, 3000)
        self.assertEqual(res_low.requested_coordinates.written_gain, 3000)
        self.assertEqual(res_low.requested_coordinates.ds, 8192)
        self.assertEqual(res_low.evaluated_coordinates.effective_gain, 6000)
        self.assertFalse(res_low.evaluated_coordinates.requested_matches_evaluated)
        self.assertIn(pr.WARN_OUT_OF_DOMAIN_BOUNDARY, res_low.warning_codes)
        self.assertNotIn(pr.WARN_DS_REGIME_CROSSED, res_low.warning_codes)
        exact6000 = pr.predict_delta(asset, _law_request("C80", 6000, core=core))
        self.assertEqual(res_low.delta_db, exact6000.delta_db)
        self.assertEqual(res_low.requested_drive_db, req_low.requested_drive_db)
        self.assertEqual(res_low.decoded_drive_db, req_low.decoded_drive_db)
        # above maximum (crosses DS regime)
        req_high = _law_request("C80", 15000, core=core)
        res_high = pr.predict_delta(asset, req_high)
        self.assertTrue(res_high.supported)
        self.assertEqual(res_high.requested_coordinates.effective_gain, 15000)
        self.assertEqual(res_high.requested_coordinates.ds, v2.law_at(15000).ds)
        self.assertEqual(res_high.evaluated_coordinates.effective_gain, 13500)
        self.assertEqual(res_high.evaluated_coordinates.ds, 13174)
        self.assertIn(pr.WARN_OUT_OF_DOMAIN_BOUNDARY, res_high.warning_codes)
        self.assertIn(pr.WARN_DS_REGIME_CROSSED, res_high.warning_codes)
        self.assertIn("ds_regime_boundary_crossing", res_high.unvalidated_regions)
        self.assertTrue(res_high.out_of_domain)
        exact13500 = pr.predict_delta(asset, _law_request("C80", 13500, core=core))
        self.assertEqual(res_high.delta_db, exact13500.delta_db)
        # Direct only has E=6000, so any other legal E estimates at that boundary
        req_direct = _law_request("Direct", 9000, core=core)
        res_direct = pr.predict_delta(asset, req_direct)
        self.assertTrue(res_direct.supported)
        self.assertEqual(res_direct.evaluated_coordinates.effective_gain, 6000)
        self.assertEqual(res_direct.requested_coordinates.effective_gain, 9000)
        self.assertIn(pr.WARN_OUT_OF_DOMAIN_BOUNDARY, res_direct.warning_codes)

    def test_unsupported_out_of_domain_is_typed_not_missing_file(self):
        asset, _ = _asset()
        req = _request(route="Bogus", E=6000, gain=6000, ds=8192, core=[0.0] * 40)
        res = pr.predict_delta(asset, req)
        self.assertFalse(res.supported)
        self.assertEqual(res.status, "unsupported")
        self.assertEqual(res.reason, pr.REASON_ROUTE_NOT_CALIBRATED)
        self.assertTrue(res.out_of_domain)
        self.assertIsNone(res.delta_db)
        self.assertEqual(res.requested_drive_db, req.requested_drive_db)
        self.assertEqual(res.decoded_drive_db, req.decoded_drive_db)
        # outside law domain
        req_law = _request(route="C80", E=1999, gain=1999, ds=8192, core=[0.0] * 40)
        res_law = pr.predict_delta(asset, req_law)
        self.assertEqual(res_law.reason, pr.REASON_LAW_DOMAIN_UNVALIDATED)
        req_law2 = _request(route="C80", E=15001, gain=15001, ds=8192, core=[0.0] * 40)
        self.assertEqual(pr.predict_delta(asset, req_law2).reason,
                         pr.REASON_LAW_DOMAIN_UNVALIDATED)
        # definition mismatch
        req_def = _request(route="C80", E=6000, gain=6000, ds=8192, definition=4096,
                           core=[0.0] * 40)
        self.assertEqual(pr.predict_delta(asset, req_def).reason,
                         pr.REASON_DEFINITION_NOT_CALIBRATED)
        # requested controls not on the frozen law (do not silently rewrite)
        req_ctrl = _request(route="C80", E=6000, gain=6001, ds=8192, core=[0.0] * 40)
        res_ctrl = pr.predict_delta(asset, req_ctrl)
        self.assertEqual(res_ctrl.reason,
                         pr.REASON_OPERATING_POINT_NOT_LAW_CONSISTENT)
        self.assertEqual(res_ctrl.requested_coordinates.written_gain, 6001)
        req_ds = _request(route="C80", E=6000, gain=6000, ds=8193, core=[0.0] * 40)
        self.assertEqual(pr.predict_delta(asset, req_ds).reason,
                         pr.REASON_OPERATING_POINT_NOT_LAW_CONSISTENT)

    def test_degenerate_fits_nonnegative_sum_one_and_deterministic(self):
        zero = [0.0] * 40
        one = [1.0] * 40
        cases = {
            "single_basis": ([[0.0] * 40], [_response(0.01)], _slopes(0.001)),
            "duplicate_rows": ([[1.0] * 40, [1.0] * 40],
                               [_response(0.01), _response(0.02)], _slopes(0.001)),
            "all_zero_basis": ([[0.0] * 40, [0.0] * 40],
                               [_response(0.01), _response(-0.01)], _slopes(0.001)),
            "collinear_three": ([[1.0] * 40, [2.0] * 40, [3.0] * 40],
                                [_response(0.01), _response(0.02), _response(0.03)],
                                _slopes(0.001)),
        }
        cores = {"zero": zero, "one": one, "outside": [10.0] * 40}
        for case_name, (drives, responses, slopes) in cases.items():
            parts = _parts(
                c80_knots=[{
                    "effective_gain": 6000, "basis_drives": drives,
                    "basis_responses": responses, "central_slopes": slopes,
                }],
                direct_knots=[{
                    "effective_gain": 6000, "basis_drives": drives,
                    "basis_responses": responses, "central_slopes": slopes,
                }])
            asset = pl.validate_predictor_asset(pl.build_predictor_asset(parts))
            for core_name, core in cores.items():
                with self.subTest(case=case_name, core=core_name):
                    req = _request(route="C80", core=core)
                    r1 = pr.predict_delta(asset, req)
                    r2 = pr.predict_delta(asset, req)
                    self.assertTrue(r1.supported)
                    self.assertEqual(r1.delta_db, r2.delta_db)
                    self.assertEqual(r1.weights, r2.weights)
                    self.assertAlmostEqual(sum(r1.weights), 1.0, places=12)
                    self.assertTrue(all(w >= -1e-15 for w in r1.weights))
                    self.assertTrue(all(math.isfinite(v) for v in r1.delta_db))
                    self.assertTrue(all(math.isfinite(v) for v in r1.fitted_drive_db))
                    self.assertTrue(all(math.isfinite(v) for v in r1.residual_db))
        # fit_broad_drive public helper handles degenerate matrices deterministically
        w, fitted, residual = pr.fit_broad_drive([[1.0] * 40, [1.0] * 40], [1.0] * 40)
        self.assertAlmostEqual(sum(w), 1.0, places=12)
        self.assertTrue(all(v >= -1e-15 for v in w))
        self.assertTrue(all(abs(v) < 1e-12 for v in residual))
        self.assertEqual(fitted, tuple(1.0 for _ in range(40)))

    def test_request_integrity_errors_differ_from_out_of_domain(self):
        asset, _ = _asset()
        good = _request()
        with self.assertRaises(pr.PredictorIntegrityError):
            pr.predict_delta(asset, {"not": "a request"})
        with self.assertRaises(pr.PredictorIntegrityError):
            pr.make_prediction_request(
                route="C80", effective_gain=6000, written_gain=6000, ds=8192,
                definition=8192, requested_drive_db=[0.0] * 256,
                decoded_drive_db=[0.0] * 39)
        with self.assertRaises(pr.PredictorIntegrityError):
            _request(requested_drive=[float("nan")] * 256)
        with self.assertRaises(pr.PredictorIntegrityError):
            _request(decoded_drive=[True] * 256)
        with self.assertRaises(pr.PredictorIntegrityError):
            pr.predict_delta(asset, pr.PredictionRequest(
                coordinates=pr.RequestedCoordinates(
                    route="C80", effective_gain=6000, written_gain=6000, ds=8192,
                    definition=8192),
                requested_drive_db=(0.0,) * 255,
                decoded_drive_db=good.decoded_drive_db))

    def test_result_as_dict_is_json_serializable(self):
        asset, _ = _asset()
        res = pr.predict_delta(asset, _request(core=[0.1] * 40))
        doc = res.as_dict(include_arrays=True)
        json.dumps(doc, allow_nan=False)
        self.assertEqual(doc["status"], "supported")
        self.assertEqual(doc["asset_sha256"], asset.asset_sha256)
        self.assertIn("warnings", doc)
        self.assertIn("requested_coordinates", doc)
        self.assertIn("evaluated_coordinates", doc)

    def test_93a_predicted_response_contract_exact_and_boundary(self):
        self.assertEqual(stage_contracts.CONTRACT_VERSION, "93a-stage-contracts/1")
        asset = pl.load_packaged_predictor_asset()
        self.assertEqual({route for route in stage_contracts.ROUTE_CONTROLS},
                         {"C80", "Direct"})
        base = [0.0] * 256
        for route in ("C80", "Direct"):
            for E in (6000, 10000, 13500):
                law = v2.law_at(E)
                knot = asset.routes[route].knot(E)
                core = list(knot.basis_drives[0])
                res = pr.predict_delta(asset, _request(
                    route=route, E=E, gain=law.written_gain, ds=law.ds, core=core))
                contract = res.to_predicted_response_contract(base)
                stage_contracts.validate_contract(contract)
                self.assertEqual(contract.status, "supported")
                self.assertEqual(contract.requested_route, route)
                self.assertEqual(contract.evaluated_route, route)
                self.assertEqual(contract.requested_effective_gain_E, E)
                self.assertEqual(contract.evaluated_effective_gain_E, E)
                self.assertFalse(contract.out_of_domain)
                self.assertFalse(contract.missing_calibration)
                self.assertEqual(contract.predicted_delta_256_db, res.delta_db)
                self.assertEqual(contract.knots_used, (E,))
                self.assertTrue(contract.central_slopes_applied)
                self.assertTrue(contract.support_ok)
                self.assertAlmostEqual(sum(w.weight for w in contract.mixture_weights), 1.0,
                                       places=12)
                self.assertAlmostEqual(contract.mixture_weight_sum, 1.0, places=12)
                self.assertTrue(all(not w.example_id.startswith("92") for w in contract.mixture_weights))
        # between-knot contract keeps bracket and unvalidated warning
        res_between = pr.predict_delta(asset, _law_request("C80", 12000, core=[0.0] * 40))
        contract_between = res_between.to_predicted_response_contract(base)
        stage_contracts.validate_contract(contract_between)
        self.assertEqual(contract_between.status, "supported")
        self.assertFalse(contract_between.out_of_domain)
        self.assertEqual(contract_between.bracket[0], 10000)
        self.assertEqual(contract_between.bracket[1], 13500)
        self.assertAlmostEqual(contract_between.bracket[2], 4.0 / 7.0, places=12)
        self.assertEqual(contract_between.knots_used, (10000, 13500))
        self.assertEqual([w.code for w in contract_between.warnings],
                         [pr.WARN_BETWEEN_KNOT, pr.WARN_DS_REGIME_CROSSED])
        self.assertTrue(all(w.stage == "predicted_response"
                            for w in contract_between.warnings))
        # out-of-domain boundary contract status separates requested/evaluated
        res_bound = pr.predict_delta(asset, _law_request("Direct", 13700, core=[0.0] * 40))
        contract_bound = res_bound.to_predicted_response_contract(base)
        stage_contracts.validate_contract(contract_bound)
        self.assertEqual(contract_bound.status, "out_of_domain_boundary_evaluation")
        self.assertTrue(contract_bound.out_of_domain)
        self.assertEqual(contract_bound.requested_effective_gain_E, 13700)
        self.assertEqual(contract_bound.evaluated_effective_gain_E, 13500)
        self.assertEqual(contract_bound.requested_route, "Direct")
        self.assertEqual(contract_bound.evaluated_route, "Direct")
        self.assertEqual([w.code for w in contract_bound.warnings],
                         [pr.WARN_OUT_OF_DOMAIN_BOUNDARY, pr.WARN_DS_REGIME_CROSSED])
        # large residual contract warning carries observed value/bins and validates
        core = [0.0] * 40
        core[0] = 12.0
        core[1] = 9.0
        res_large = pr.predict_delta(asset, _law_request("C80", 12000, core=core))
        contract_large = res_large.to_predicted_response_contract(base)
        stage_contracts.validate_contract(contract_large)
        codes = [w.code for w in contract_large.warnings]
        self.assertEqual(codes, [pr.WARN_BETWEEN_KNOT, pr.WARN_DS_REGIME_CROSSED,
                                 pr.WARN_LARGE_RESIDUAL])
        large_w = contract_large.warnings[-1]
        self.assertEqual(large_w.observed_unit, "dB")
        self.assertEqual(large_w.observed_bins, (res_large.residual_worst_bin,))
        self.assertEqual(len(large_w.observed_bin_values), 1)
        self.assertTrue(large_w.details)
        # unsupported contract carries no prediction arrays
        res_unsupported = pr.predict_delta(
            asset, pr.make_prediction_request(
                route="C80", effective_gain=1999, written_gain=1999, ds=8192,
                definition=8192, requested_drive_db=[0.0] * 256,
                decoded_drive_db=[0.0] * 256))
        contract_unsupported = res_unsupported.to_predicted_response_contract()
        stage_contracts.validate_contract(contract_unsupported)
        self.assertEqual(contract_unsupported.status, "unsupported")
        self.assertIsNone(contract_unsupported.predicted_delta_256_db)
        self.assertEqual(contract_unsupported.reason, pr.REASON_LAW_DOMAIN_UNVALIDATED)
        with self.assertRaises(pr.PredictorIntegrityError):
            res_large.to_predicted_response_contract(None)

    def test_clean_installed_copy_predicts_without_checkout_or_research_files(self):
        # Copy only the package source (simulating an installed wheel) and run
        # from an empty temp cwd with no repo/out/research path available.
        with tempfile.TemporaryDirectory() as td:
            temp = Path(td)
            lib = temp / "lib"
            for package in ("nam2krig", "tonekemper"):
                shutil.copytree(ROOT / "src" / package, lib / package,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (temp / "work").mkdir()
            script = f"""
import json, sys
sys.path.insert(0, {str(lib)!r})
from nam2krig.calibration import loader
from nam2krig.conversion import predictor
asset = loader.load_packaged_predictor_asset()
req = predictor.make_prediction_request(
    route="C80", effective_gain=6000, written_gain=6000, ds=8192,
    definition=8192,
    requested_drive_db=[0.0] * 256,
    decoded_drive_db=[0.0] * 256,
)
res = predictor.predict_delta(asset, req)
print(json.dumps({{"sha": asset.asset_sha256, "status": res.status,
                   "kind": res.evaluation_kind, "n": len(res.delta_db),
                   "file": loader.__file__}}))
"""
            proc = subprocess.run(
                [sys.executable, "-c", script], cwd=temp / "work",
                capture_output=True, text=True, check=True,
                env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin:/opt/local/bin",
                     "HOME": str(temp)})
            out = json.loads(proc.stdout)
            self.assertEqual(out["sha"], pl.APPROVED_ASSET_SHA256)
            self.assertEqual(out["status"], "supported")
            self.assertEqual(out["kind"], "exact_knot")
            self.assertEqual(out["n"], 256)
            self.assertTrue(out["file"].startswith(str(lib)))


if __name__ == "__main__":
    unittest.main()
