"""Task 93N fixture-independent tests for the shared calibration response.

The packaged predictor asset is the selected shared driven-minus-neutral
model at E=6000, 10000 and 13500 for both physical routes (C80 and Direct).
Neutral bases/knees remain route-specific in the unchanged v2 asset; C80
applies the synthetic cabinet once and Direct preserves K1/O1/volume order.
No DI/Mesa/NAM/renderer fixtures are used here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nam2krig.calibration import loader as pl
from nam2krig.calibration import loader as v2
from nam2krig.conversion import predictor as pr
from nam2krig.conversion import protection as prot
from nam2krig.conversion import record as record_mod
from nam2krig.conversion.record import compose
from nam2krig.kemper import codec as krig_events
from replay_common import canonical_curve_sha
from nam2krig.conversion.contracts import (
    CompositionInputs,
    DriveContract,
    ExplicitRequest,
    ModelContract,
    OperatingPointContract,
    PredictionContract,
    RigAssets,
    RigMetadata,
    RouteContract,
)
ROOT = Path(__file__).resolve().parents[2]
REF_PATH = ROOT / "tests" / "data" / "93n_shared_reference_vectors.json"
V2_ASSET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json"
ZERO = [0.0] * 256
SELECTED_BINS = [0, 1, 2, 3, 5, 9, 13, 21, 41, 50, 64, 93, 127, 128, 200, 255]


def _drive(core):
    values = [0.0] * 256
    for j, k in enumerate(range(2, 42)):
        values[k] = float(core[j])
    return values


def _sha_curve(values):
    # LAPACK backends may differ in the last bits of the fit.  Keep the
    # reference-vector check, but canonicalize roundoff before hashing.
    return "sha256:" + canonical_curve_sha(values)


def _request(route, E, core, *, requested=None):
    law = v2.law_at(E)
    decoded = _drive(core)
    requested = decoded if requested is None else requested
    return pr.make_prediction_request(
        route=route, effective_gain=E, written_gain=law.written_gain,
        ds=law.ds, definition=8192, requested_drive_db=requested,
        decoded_drive_db=decoded)


def _composition_inputs(route, E, delta, requested, decoded, block_sha):
    target = list(ZERO)
    target[2] = 5.0
    base = list(ZERO)
    return CompositionInputs(
        model=ModelContract(model_sha256="a" * 64, model_name="synthetic"),
        route=RouteContract(route=route, confirmed=True),
        operating_point=OperatingPointContract(effective_gain=E),
        prediction=PredictionContract(
            target_spectrum_db=target, neutral_base_db=base,
            predicted_delta_db=delta),
        drive=DriveContract(
            requested_drive_db=requested, decoded_drive_db=decoded,
            block_sha256=block_sha),
        explicit_request=ExplicitRequest(), warnings=(), rail=None,
        metadata=RigMetadata(), applied_operations=(),
        assets=RigAssets())


class SharedReferenceVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        cls.asset = pl.load_packaged_predictor_asset()

    def test_asset_is_pinned_selected_three_knot_shared_model(self):
        self.assertEqual(self.asset.asset_sha256, pl.APPROVED_ASSET_SHA256)
        self.assertEqual(self.ref["asset_sha256"], pl.APPROVED_ASSET_SHA256)
        for route in ("C80", "Direct"):
            route_obj = self.asset.routes[route]
            self.assertEqual([k.effective_gain for k in route_obj.knots],
                             [6000, 10000, 13500])
            self.assertEqual([k.basis_count for k in route_obj.knots],
                             [23, 24, 24])
        # Both physical routes carry exactly the same driven-minus-neutral
        # response tables; neutral bases remain in the separate v2 asset.
        for kc, kd in zip(self.asset.routes["C80"].knots,
                          self.asset.routes["Direct"].knots, strict=True):
            self.assertEqual(kc.effective_gain, kd.effective_gain)
            self.assertEqual(kc.basis_drives, kd.basis_drives)
            self.assertEqual(kc.basis_responses, kd.basis_responses)
            self.assertEqual(kc.central_slopes, kd.central_slopes)
            self.assertEqual(kc.basis_drives_sha256, kd.basis_drives_sha256)
            self.assertEqual(kc.basis_responses_sha256, kd.basis_responses_sha256)
            self.assertEqual(kc.central_slopes_sha256, kd.central_slopes_sha256)

    def test_independently_frozen_reference_vectors_both_routes_and_special_gains(self):
        core = self.ref["core"]
        self.assertEqual(len(core), 40)
        self.assertEqual(set(self.ref["cases"]), {
            f"{route}:{E}" for route in ("C80", "Direct")
            for E in (6000, 8000, 10000, 12000, 13500, 13700)})
        for key, expected in sorted(self.ref["cases"].items()):
            route = expected["route"]
            E = expected["E"]
            with self.subTest(case=key):
                law = v2.law_at(E)
                self.assertEqual(expected["written_gain"], law.written_gain)
                self.assertEqual(expected["ds"], law.ds)
                res = pr.predict_delta(self.asset, _request(route, E, core))
                self.assertTrue(res.supported)
                self.assertEqual(res.evaluation_kind, expected["evaluation_kind"])
                self.assertEqual(res.exact_knot, expected["exact_knot"])
                self.assertEqual(res.between_knots, expected["between_knots"])
                self.assertEqual(res.out_of_domain, expected["out_of_domain"])
                self.assertEqual(res.evaluated_coordinates.as_dict(),
                                 expected["evaluated"])
                self.assertEqual(sorted({f.effective_gain for f in res.fits}),
                                 expected["knots_used"])
                self.assertEqual(list(res.warning_codes),
                                 expected["warning_codes"])
                self.assertEqual(list(res.unvalidated_regions),
                                 expected["unvalidated_regions"])
                self.assertAlmostEqual(res.residual_max_abs_db,
                                       expected["residual_max_abs_db"], places=12)
                self.assertAlmostEqual(res.residual_rms_db,
                                       expected["residual_rms_db"], places=12)
                self.assertEqual(res.residual_worst_bin,
                                 expected["residual_worst_bin"])
                self.assertAlmostEqual(res.weights_sum, expected["weights_sum"],
                                       places=12)
                self.assertEqual(_sha_curve(res.delta_db),
                                 expected["delta_sha256"])
                for k in SELECTED_BINS:
                    self.assertAlmostEqual(
                        res.delta_db[k],
                        float(expected["delta_selected"][str(k)]), places=12)

    def test_c80_endpoint_parity_with_frozen_baseline(self):
        core = self.ref["core"]
        parity = self.ref["c80_endpoint_parity"]
        self.assertEqual(parity["6000"]["equal"], True)
        self.assertEqual(parity["13500"]["equal"], True)
        for E in (6000, 13500):
            res = pr.predict_delta(self.asset, _request("C80", E, core))
            self.assertEqual(_sha_curve(res.delta_db),
                             parity[str(E)]["old_delta_sha"])
            knot = self.asset.routes["C80"].knot(E)
            self.assertEqual(knot.basis_drives_sha256,
                             parity[str(E)]["knot_basis_drives_sha256"])
            self.assertEqual(knot.basis_responses_sha256,
                             parity[str(E)]["knot_basis_responses_sha256"])
            self.assertEqual(knot.central_slopes_sha256,
                             parity[str(E)]["knot_central_slopes_sha256"])

    def test_shared_delta_identical_across_routes_but_neutral_bases_preserved(self):
        core = self.ref["core"]
        cal = v2.load_dense_v2(V2_ASSET)
        # Frozen neutral-base digests from the unchanged v2 asset.
        frozen_bases = {
            ("C80", 6000): "6fc3f3c4d8a2efad14f9d9c02838a74caf369ea22566378602cc83a03da24bdc",
            ("C80", 10000): "625fb53f4a696b42743a3b9c0f4b42518b3acc0f775616220af7f26456cded6e",
            ("C80", 13500): "1dd19d860d3e82cbaf30ca0ce22f1a6aede5a1103cf7df021e02563b78aa9421",
            ("Direct", 6000): "1c17c1261244a0a4172771463cd5bfb241b5e8209eff7ae42c4d55d3c0dc1290",
            ("Direct", 10000): "d6f7e700a3242133874b56a49dd39a54ed0c0bcd3edc8208e08f2cfe87e1b9c9",
            ("Direct", 13500): "45468d74189202a75834e8d504607b1a59373d8f818afb1b7a86be0603726616",
        }
        for E in (6000, 8000, 10000, 12000, 13500, 13700):
            c80 = pr.predict_delta(self.asset, _request("C80", E, core))
            direct = pr.predict_delta(self.asset, _request("Direct", E, core))
            self.assertEqual(c80.delta_db, direct.delta_db)
            self.assertEqual(c80.asset_sha256, direct.asset_sha256)
        for E in (6000, 10000, 13500):
            base_c80 = [float(v) for v in
                        pr.predict_base_v2(cal, "C80", E).values]
            base_direct = [float(v) for v in
                           pr.predict_base_v2(cal, "Direct", E).values]
            self.assertNotEqual(base_c80, base_direct)
            sha_c80 = hashlib.sha256(
                json.dumps(base_c80, separators=(",", ":")).encode()).hexdigest()
            sha_direct = hashlib.sha256(
                json.dumps(base_direct, separators=(",", ":")).encode()).hexdigest()
            self.assertEqual(sha_c80, frozen_bases[("C80", E)])
            self.assertEqual(sha_direct, frozen_bases[("Direct", E)])
            delta = pr.predict_delta(
                self.asset, _request("C80", E, core)).delta_db
            contract_c80 = pr.predict_delta(
                self.asset, _request("C80", E, core)
            ).to_predicted_response_contract(base_c80)
            contract_direct = pr.predict_delta(
                self.asset, _request("Direct", E, core)
            ).to_predicted_response_contract(base_direct)
            self.assertEqual(contract_c80.predicted_delta_256_db, delta)
            self.assertEqual(contract_direct.predicted_delta_256_db, delta)
            self.assertEqual(
                contract_c80.neutral_base_256_db, tuple(base_c80))
            self.assertEqual(
                contract_direct.neutral_base_256_db, tuple(base_direct))
            self.assertEqual(
                contract_c80.predicted_response_256_db,
                tuple(base_c80[k] + delta[k] for k in range(256)))
            self.assertEqual(
                contract_direct.predicted_response_256_db,
                tuple(base_direct[k] + delta[k] for k in range(256)))
            # The neutral bases differ; using them with the shared delta must
            # not collapse the two physical routes into one response.
            self.assertNotEqual(contract_c80.response_sha256,
                                contract_direct.response_sha256)


class SharedCompositionAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
        cls.asset = pl.load_packaged_predictor_asset()
        cls.core = cls.ref["core"]
        cls.requested = _drive(cls.core)
        encoded = prot.encode_drive_bank(cls.requested)
        assert encoded is not None
        cls.decoded = list(encoded["decoded_db"])
        cls.block_sha = hashlib.sha256(encoded["block"]).hexdigest()
        cls.delta = list(pr.predict_delta(
            cls.asset, _request("C80", 10000, cls.core)).delta_db)

    def _compose(self, tmp, route, delta):
        out = Path(tmp) / f"{route}-{id(delta)}.krig"
        res = compose(_composition_inputs(
            route, 10000, delta, self.requested, self.decoded,
            self.block_sha), out)
        self.assertEqual(res.status, "applied")
        return out, res

    def test_single_cabinet_accounting_direct_order_and_record_effect(self):
        with tempfile.TemporaryDirectory() as td:
            results = {}
            for route in ("C80", "Direct"):
                out_new, res_new = self._compose(td, route, self.delta)
                out_zero, res_zero = self._compose(td, route, list(ZERO))
                results[route] = (out_new, res_new, out_zero, res_zero)
                # Only the record bank changes between the shared delta and a
                # zero delta; controls, drive and cabinet are preserved.
                self.assertEqual(res_new.drive["decoded_drive_db"],
                                 res_zero.drive["decoded_drive_db"])
                self.assertEqual(res_new.bank_sha256["0x11"],
                                 res_zero.bank_sha256["0x11"])
                self.assertEqual(res_new.bank_sha256["0x31"],
                                 res_zero.bank_sha256["0x31"])
                self.assertEqual(res_new.bank_sha256["0x41"],
                                 res_zero.bank_sha256["0x41"])
                self.assertNotEqual(res_new.bank_sha256["0x21"],
                                    res_zero.bank_sha256["0x21"])
                self.assertEqual((res_new.written_gain, res_new.ds),
                                 (res_zero.written_gain, res_zero.ds))
                self.assertEqual(res_new.route_controls, res_zero.route_controls)
                self.assertEqual(res_new.transform_counts,
                                 res_zero.transform_counts)
                self.assertEqual(res_new.amp_volume, res_zero.amp_volume)
                self.assertEqual(res_new.rig_volume, res_zero.rig_volume)
                self.assertEqual(res_new.operations_applied,
                                 res_zero.operations_applied)
                # Effective record composition is the frozen formula using the
                # shared delta exactly once, then round(., 6) with clean offsets.
                target = [5.0 if k == 2 else 0.0 for k in range(256)]
                expected_record = record_mod.compose_record_curve(
                    target, ZERO, self.delta,
                    level_offset_db=prot.CLEAN_OFFSETS[0],
                    shelf_db=prot.CLEAN_OFFSETS[1])
                self.assertEqual(list(res_new.record["requested_curve_db"]),
                                 expected_record)
                self.assertEqual(list(res_zero.record["requested_curve_db"]),
                                 record_mod.compose_record_curve(
                                     target, ZERO, ZERO,
                                     level_offset_db=prot.CLEAN_OFFSETS[0],
                                     shelf_db=prot.CLEAN_OFFSETS[1]))
                self.assertNotEqual(res_new.record["decoded_curve_db"],
                                    res_zero.record["decoded_curve_db"])
                self.assertTrue(res_new.record["decoded_protection"]["safe"])
                # Bank 0x21 on disk is the composed record; no other blob differs.
                _, banks_new = krig_events.parse_krig_events(out_new)
                _, banks_zero = krig_events.parse_krig_events(out_zero)
                changed = [b for b in sorted(set(banks_new) | set(banks_zero))
                           if banks_new.get(b) != banks_zero.get(b)]
                self.assertEqual(changed, [0x21])
                params_new, _ = krig_events.parse_krig_events(out_new)
                params_zero, _ = krig_events.parse_krig_events(out_zero)
                self.assertEqual(params_new, params_zero)

            # C80: cabinet applied once (banks equal the pinned preset blocks),
            # no Direct-only transforms, fixed C80 volume pair.
            _, c80_new, _, _ = results["C80"]
            self.assertEqual(c80_new.route_controls, (1, 1, 1))
            self.assertEqual((c80_new.amp_volume, c80_new.rig_volume),
                             (7160, 8192))
            self.assertEqual(c80_new.transform_counts,
                             {"K1": 0, "volume_redistribution": 0, "O1": 0})
            self.assertEqual(c80_new.operations_applied, ())
            preset_blocks = __import__(
                "nam2krig.kemper.banks", fromlist=["asset_banks"]
            ).asset_banks(RigAssets.c80_asset_path)
            self.assertEqual(c80_new.bank_sha256["0x31"],
                             hashlib.sha256(preset_blocks[0x31]).hexdigest())
            self.assertEqual(c80_new.bank_sha256["0x41"],
                             hashlib.sha256(preset_blocks[0x41]).hexdigest())

            # Direct: neutral (zero) cabinet banks, K1/volume/O1 exactly once,
            # fixed Direct volume pair and lower drive preserved below k93.
            _, direct_new, _, _ = results["Direct"]
            self.assertEqual(direct_new.route_controls, (1, 1, 0))
            self.assertEqual((direct_new.amp_volume, direct_new.rig_volume),
                             (1560, 13653))
            self.assertEqual(direct_new.transform_counts,
                             {"K1": 1, "volume_redistribution": 1, "O1": 1})
            self.assertEqual(direct_new.operations_applied,
                             ("K1", "volume_redistribution", "O1"))
            self.assertEqual(direct_new.bank_sha256["0x31"],
                             direct_new.bank_sha256["0x41"])
            self.assertTrue(all(abs(v) < 1e-9 for v in
                                direct_new.drive["decoded_drive_db"][93:]))
            # The shared delta is identical on both routes while the composed
            # records remain route-specific only through their own assets; with
            # synthetic zero neutral bases here the record formula matches,
            # while the real v2 neutral bases are verified in the tests above.

    def test_loader_missing_corrupt_wrong_digest_and_schema_failures(self):
        raw = (ROOT / "src" / "nam2krig" / "calibration" / "assets" /
               pl.ASSET_FILENAME).read_bytes()
        good = hashlib.sha256(raw).hexdigest()
        self.assertEqual(good, pl.APPROVED_ASSET_SHA256)
        loaded = pl.load_predictor_asset_bytes(raw)
        self.assertEqual(loaded.asset_sha256, good)
        # missing file/resource -> explicit missing class, distinct from corrupt
        with self.assertRaises(pl.PredictorCalibrationMissingError) as cm:
            pl.load_predictor_asset(Path("/nonexistent/93n-predictor.json"))
        self.assertEqual(cm.exception.kind, "missing_calibration_file")
        with (mock.patch.object(pl.resources, "files",
                                side_effect=ModuleNotFoundError("absent")),
              self.assertRaises(pl.PredictorCalibrationMissingError)):
            pl.load_packaged_predictor_asset()
        # old digest and byte-tampered asset both fail before schema use
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(
                raw, "f774825a45b96ab496489cb18f71dcb4476c5ec55e6c9313de7158201495783f")
        tampered = raw.replace(b'"tolerance":1e-12', b'"tolerance":1.1e-12', 1)
        self.assertNotEqual(tampered, raw)
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(tampered,
                                          hashlib.sha256(tampered).hexdigest())
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(tampered)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "predictor.json"
            p.write_bytes(tampered)
            with self.assertRaises(pl.PredictorCalibrationError):
                pl.load_predictor_asset(p)
        # A well-formed asset with a knot removed is schema-valid in general
        # (loader is generic), but its digest is rejected under the pinned hash.
        doc = json.loads(raw)
        bad = copy.deepcopy(doc)
        bad["routes"]["Direct"]["knots"] = bad["routes"]["Direct"]["knots"][:2]
        bad["routes"]["Direct"]["knot_count"] = 2
        bad_bytes = pl.serialize_predictor_asset(bad)
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.load_predictor_asset_bytes(bad_bytes, good)
        # A malformed route/knot structure is rejected by schema validation.
        invalid = copy.deepcopy(doc)
        invalid["routes"]["C80"]["knots"][1]["effective_gain"] = 14000
        with self.assertRaises(pl.PredictorCalibrationError):
            pl.validate_predictor_asset(invalid)

    def test_legacy_defaults_and_opt_in_entry_unchanged(self):
        # Legacy/v2 assets and defaults keep their frozen digests.
        expected = {
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json":
                "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010",
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "table.json":
                "dcd13a612095cd159262c3334a17e6962da892d0d3735474a9ef139c76551f71",
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "rig_defaults.json":
                "7529c562d1a474c06b9736cb34b55a46f8250363ade1aefc9fdbb97c3de04136",
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "direct_rig_assets_v1.json":
                "a0990aead3d67af9290740388beacbfd437fe38b8ce1a92005b2db1a0f925b08",
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset":
                "99cb45d657e8f19fffb1789f9cd9b6a2efb5e9a4184e57ce54da6c89bd003109",
        }
        for path, want in expected.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), want)
        self.assertEqual(v2.V2_APPROVED_ASSET_SHA256, expected[
            ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json"])
        # 93G: the default CLI entrypoint routes to the validated single-cell
        # pipeline through the shared public adapter; legacy conversion is
        # retained only behind the explicit legacy test entrypoint.
        entry = (ROOT / "nam_to_krig.py").read_text(encoding="utf-8")
        self.assertIn("from nam2krig import cli", entry)
        self.assertIn("cli.main(args_list)", entry)
        self.assertNotIn("converter.convert(req)", entry)
        # The installed console command uses the same public parser/pipeline.
        self.assertIn('nam2krig = "nam2krig.cli:main"',
                      (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        # Packaged predictor is a single canonical calibration source.
        self.assertFalse(any(
            p.name != pl.ASSET_FILENAME and "predictor" in p.name.lower()
            for p in (ROOT / "src" / "nam2krig" / "calibration" / "assets").iterdir()))
        self.assertIn('"nam2krig.calibration" = [',
                      (ROOT / "pyproject.toml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
