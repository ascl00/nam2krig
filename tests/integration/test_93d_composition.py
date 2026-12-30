"""Task 93D boundary tests: composition, protection, readback and contracts.

All tests use shipped first-party assets and synthetic stage inputs only; no
private captures, audio, research fixtures or native renderer are required.
"""

from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nam2krig import contracts as a
from nam2krig.conversion import operating_point as op_mod
from nam2krig.conversion import protection as prot
from nam2krig.conversion import record as comp_mod
from nam2krig.conversion import record as direct_mod
from nam2krig.conversion import record as record_mod
from nam2krig.kemper import banks as br
from nam2krig.kemper import codec as krig_events
from nam2krig.kemper import metadata as krig_meta
from nam2krig.conversion.contracts import (
    CabinetSpec,
    CompositionInputs,
    DriveContract,
    ExplicitRequest,
    ModelContract,
    OperatingPointContract,
    PredictionContract,
    RailObservation,
    RigAssets,
    RigMetadata,
    RouteContract,
)
from nam2krig.conversion.contract_adapter import compose_a_contracts
from nam2krig.conversion.record import compose, refusal_to_outcome_contract
from nam2krig.conversion.errors import CompositionRefusal
from nam2krig.kemper import verify as verify_mod
from nam2krig.kemper.metadata import VOLATILE_METADATA_ADDRESSES

ROOT = Path(__file__).resolve().parents[2]
C80_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"
FLAT_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-flat-control.kpreset"
ZERO = [0.0] * 256
SHA_MODEL = "a" * 64


def _base_inputs(*, route: str = "C80", E: int = 6000,
                 target=None, base=None, delta=None, requested=None,
                 decoded=None, warnings=(), rail=None, explicit=None,
                 metadata=None, op_kwargs=None, assets=None,
                 model=None, route_contract=None, drive_kwargs=None,
                 prediction_kwargs=None, applied_operations=()):
    target = list(ZERO if target is None else target)
    base = list(ZERO if base is None else base)
    delta = list(ZERO if delta is None else delta)
    requested = list(ZERO if requested is None else requested)
    decoded = list(ZERO if decoded is None else decoded)
    op = OperatingPointContract(effective_gain=E, **(op_kwargs or {}))
    pred_kwargs = dict(target_spectrum_db=target, neutral_base_db=base,
                       predicted_delta_db=delta)
    pred_kwargs.update(prediction_kwargs or {})
    drive_kwargs = dict(drive_kwargs or {})
    drive_kwargs.setdefault("requested_drive_db", requested)
    drive_kwargs.setdefault("decoded_drive_db", decoded)
    return CompositionInputs(
        model=model or ModelContract(model_sha256=SHA_MODEL, model_name="synthetic"),
        route=route_contract or RouteContract(route=route, confirmed=True),
        operating_point=op,
        prediction=PredictionContract(**pred_kwargs),
        drive=DriveContract(**drive_kwargs),
        explicit_request=explicit if explicit is not None else ExplicitRequest(),
        warnings=tuple(warnings),
        rail=rail,
        metadata=metadata if metadata is not None else RigMetadata(),
        applied_operations=tuple(applied_operations or ()),
        assets=assets if assets is not None else RigAssets(),
    )


def _target_with_bins(**bins: float) -> list[float]:
    out = list(ZERO)
    for key, value in bins.items():
        out[int(key[1:])] = float(value)
    return out


class CompositionBaseTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def out(self, name: str = "out.krig") -> Path:
        return self.tmp / name


class DirectAndC80CompositionTests(CompositionBaseTest):
    def test_neutral_playback_preserves_calibrated_gain_and_gate(self):
        for route in ("C80", "Direct"):
            for e, gain, ds in ((6000, 6000, 8192), (13500, 12000, 13174)):
                with self.subTest(route=route, E=e):
                    path = self.out(f"{route}-{e}.krig")
                    inputs = _base_inputs(route=route, E=e, op_kwargs={"ds": ds})
                    res = compose(inputs, path)
                    params, _ = krig_events.parse_krig_events(path)
                    self.assertEqual((params[1280][4], params[1280][13]), (gain, gain))
                    self.assertEqual((params[1152][3], params[1152][5]), (10100, 8192))
                    self.assertEqual(res.requested_controls["ds"], ds)
                    self.assertEqual(res.applied_controls["ds"], 8192)
                    self.assertEqual(res.applied_controls.get("ds_policy"),
                                     "neutral_playback" if ds != 8192 else None)

    def test_c80_composition_controls_banks_and_readback(self):
        out = self.out("c80.krig")
        res = compose(_base_inputs(route="C80", E=13500), out)
        self.assertEqual(res.status, "applied")
        self.assertEqual(res.route_controls, (1, 1, 1))
        self.assertEqual((res.amp_volume, res.rig_volume), (7160, 8192))
        self.assertEqual((res.written_gain, res.ds), (12000, 8192))
        self.assertEqual(res.transform_counts,
                         {"K1": 0, "volume_redistribution": 0, "O1": 0})
        self.assertEqual(res.operations_applied, ())
        self.assertEqual(res.rig_sha256, hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertTrue(res.verification["runtime_checks_measure_internal_dsp_clipping"] is False)
        self.assertIn("not_internal_dsp_clipping", res.verification["runtime_verification_scope"])
        # C80 cabinet banks are the pinned synthetic asset blocks.
        _, banks = krig_events.parse_krig_events(out)
        blocks = br.asset_banks(C80_PRESET)
        self.assertEqual(banks[0x31], blocks[0x31])
        self.assertEqual(banks[0x41], blocks[0x41])
        oc = res.outcome_contract()
        self.assertEqual(oc.status, "normal")
        pc = res.protections_contract()
        self.assertEqual(pc.route, "C80")
        self.assertEqual(len(pc.volume_edits), 0)
        self.assertEqual(pc.protection_peak_limit_db, 26.0)
        self.assertEqual(pc.record_ceiling_db, 42.0)

    def test_direct_frozen_order_exactly_once_and_volumes(self):
        out = self.out("direct.krig")
        res = compose(_base_inputs(route="Direct", E=6000), out)
        self.assertEqual(res.route_controls, (1, 1, 0))
        self.assertEqual((res.amp_volume, res.rig_volume), (1560, 13653))
        self.assertEqual(res.transform_counts,
                         {"K1": 1, "volume_redistribution": 1, "O1": 1})
        self.assertEqual(res.operations_applied, ("K1", "volume_redistribution", "O1"))
        self.assertNotEqual(res.pre_o1_rig_sha256, res.rig_sha256)
        self.assertAlmostEqual(res.drive["final_decoded_drive_db"][139], -24.975, delta=0.05)
        self.assertTrue(all(abs(v) < 1e-9 for v in res.drive["decoded_drive_db"][93:]))
        # Direct cabinet banks are the zero computed block.
        zero_block = br.computed_block(br.db_to_bins(ZERO))
        self.assertEqual(res.bank_sha256["0x31"], hashlib.sha256(zero_block).hexdigest())
        self.assertEqual(res.bank_sha256["0x41"], hashlib.sha256(zero_block).hexdigest())
        # Volume redistribution reported in protections volume_edits.
        pc = res.protections_contract()
        pairs = {(v.unit, v.index): (v.before, v.after) for v in pc.volume_edits}
        self.assertEqual(pairs[(1280, 3)], (7160, 1560))
        self.assertEqual(pairs[(513, 0)], (8192, 13653))

    def test_c80_upper_drive_encoding_invariant(self):
        requested = list(ZERO)
        requested[93] = -3.0
        self.assertIsNone(prot.encode_drive_bank(requested))
        out = self.out("c80-nonzero-upper.krig")
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="C80", requested=requested, decoded=requested), out)
        self.assertEqual(ctx.exception.code, "drive_encoding_error")
        self.assertFalse(out.exists())

        # A tiny requested value may quantize to flat; the encoded invariant,
        # not the requested floating-point value, is authoritative.
        tiny = list(ZERO)
        tiny[93] = 1.0e-6
        encoded = prot.encode_drive_bank(tiny)
        self.assertIsNotNone(encoded)
        self.assertEqual(encoded["decoded_db"][93], 0.0)
        out = self.out("c80-quantized-flat-upper.krig")
        res = compose(_base_inputs(
            route="C80", requested=tiny, decoded=encoded["decoded_db"],
            drive_kwargs={"block_sha256": hashlib.sha256(encoded["block"]).hexdigest()}), out)
        self.assertEqual(res.transform_counts["O1"], 0)
        self.assertTrue(all(abs(v) < 1.0e-9 for v in res.drive["final_decoded_drive_db"][48:]))

    def test_direct_o1_preserves_lower_drive_once(self):
        requested = list(ZERO)
        requested[2] = -2.0
        requested[41] = -1.0
        requested[47] = -0.5
        encoded = prot.encode_drive_bank(requested)
        self.assertIsNotNone(encoded)
        res = compose(_base_inputs(
            route="Direct",
            drive_kwargs={
                "requested_drive_db": requested,
                "decoded_drive_db": encoded["decoded_db"],
                "block_sha256": hashlib.sha256(encoded["block"]).hexdigest(),
            }), self.out("direct-o1-lower-drive.krig"))
        initial = res.drive["decoded_drive_db"]
        final = res.drive["final_decoded_drive_db"]
        self.assertEqual(final[:93], initial[:93])
        self.assertEqual(res.transform_counts["O1"], 1)
        self.assertTrue(any(abs(final[k] - initial[k]) > 1.0e-9
                            for k in range(93, 256)))

    def test_production_volume_pairs_and_readback(self):
        from nam2krig.kemper.codec import parse_krig_events

        for route, expected, redistribution_count in (
                ("C80", (7160, 8192), 0), ("Direct", (1560, 13653), 1)):
            out = self.out(f"volume-{route}.krig")
            res = compose(_base_inputs(route=route), out)
            params, _ = parse_krig_events(out)
            self.assertEqual((res.amp_volume, res.rig_volume), expected)
            self.assertEqual((params[1280][3], params[513][0]), expected)
            self.assertEqual(res.transform_counts["volume_redistribution"],
                             redistribution_count)
            edits = [e for e in res.protection_edits
                     if e.get("kind") == "volume_redistribution"]
            self.assertEqual(len(edits), redistribution_count)

    def test_direct_k1_changes_target_above_knee_only_once(self):
        target = list(ZERO)
        target[128] = 20.0
        target[200] = 5.0
        k1 = direct_mod.apply_k1(target, ZERO, ZERO, 6000, "Direct")
        self.assertEqual(k1[:128], target[:128])
        self.assertLess(k1[200], target[200])
        self.assertGreaterEqual(k1[200], -120.0)
        # Non-Direct routes are untouched by K1.
        self.assertEqual(direct_mod.apply_k1(target, ZERO, ZERO, 6000, "C80"), target)
        self.assertEqual(direct_mod.o1_requested_drive(ZERO, tuple([-1.0] * 255))[:93], ZERO[:93])

    def test_direct_k1_and_o1_double_application_guards(self):
        for op in ("K1", "O1", "volume_redistribution"):
            with self.subTest(op=op):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route="Direct", applied_operations=(op,)),
                            self.out(f"{op}.krig"))
                self.assertEqual(ctx.exception.code, "duplicate_transform")
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="Direct", applied_operations=("K1", "K1")),
                    self.out("dup.krig"))
        self.assertEqual(ctx.exception.code, "duplicate_transform")
        bad_o1 = list(ZERO)
        bad_o1[100] = 1.0
        with self.assertRaises(CompositionRefusal) as ctx:
            direct_mod.o1_requested_drive(bad_o1, tuple([-1.0] * 255))
        self.assertEqual(ctx.exception.code, "direct_o1_invalid")

    def test_metadata_roundtrip_verification_and_volatile_addresses(self):
        out = self.out("meta.krig")
        meta = RigMetadata(strings={1: "Rig Name", 2: "Author", 3: "2026-01-01 00:00:00",
                                    4: "comment", 16: "Amp", 17: "Author",
                                    32: "Cabinet"}, instrument="bass")
        res = compose(_base_inputs(route="C80", metadata=meta), out)
        strings = krig_meta.read_strings(out)
        self.assertEqual(strings[1], "Rig Name")
        self.assertEqual(strings[32], "Cabinet")
        self.assertEqual(res.metadata["instrument"], "bass")
        self.assertTrue(res.metadata["written"])
        self.assertTrue(res.verification["metadata_verified"])
        self.assertEqual(set(VOLATILE_METADATA_ADDRESSES),
                         {1, 2, 3, 4, 16, 17, 32})
        self.assertEqual(res.outcome_contract().status, "normal")


class WarningTests(CompositionBaseTest):
    def _warnings(self):
        rng = a.ApplicableRange(description="test range", low=0.0, high=1.0, unit="x")
        return (
            a.Warning(code="weak_excitation", stage="predicted_response",
                      applicable_range=rng, action="continue_with_estimate",
                      consequence="Weak high-band excitation; estimate kept.",
                      observed_value=-74.0, observed_unit="dBFS",
                      observed_bins=(41,), inferred_bins=(41,)),
            a.Warning(code="partial_knee_evidence_selected", stage="operating_point",
                      applicable_range=rng, action="continue_with_usable_estimate",
                      consequence="Knee coverage was incomplete; usable estimate kept.",
                      observed_bins=(32,), measured_bins=(2, 3), inferred_bins=(32,)),
            a.Warning(code="prediction_large_drive_fit_residual", stage="predicted_response",
                      applicable_range=rng, action="warn_and_continue",
                      consequence="Broad drive fit residual is large.",
                      observed_value=5.2, observed_unit="dB", observed_bins=(5,)),
            a.Warning(code="calibration_distance", stage="outcome",
                      applicable_range=rng, action="warn_and_continue",
                      consequence="Source is far from typical calibration distance.",
                      observed_value=0.8),
            a.Warning(code="predicted_tonal_error", stage="predicted_response",
                      applicable_range=rng, action="warn_and_continue",
                      consequence="Predicted tonal difference is large.",
                      observed_value=3.4, observed_unit="dB"),
        )

    def test_all_uncertainty_warnings_warn_and_continue_in_order(self):
        out = self.out("warnings.krig")
        ws = self._warnings()
        res = compose(_base_inputs(route="C80", warnings=ws), out)
        self.assertTrue(out.is_file())
        self.assertEqual(tuple(w.code for w in res.warnings), tuple(w.code for w in ws))
        oc = res.outcome_contract()
        self.assertEqual(oc.status, "warning")
        self.assertEqual(len(oc.warnings), 5)
        self.assertEqual([w.code for w in oc.warnings],
                         ["weak_excitation", "partial_knee_evidence_selected",
                          "prediction_large_drive_fit_residual", "calibration_distance",
                          "predicted_tonal_error"])
        # measured and inferred bins remain separate on the knee warning
        knee_w = oc.warnings[1]
        self.assertEqual(knee_w.measured_bins, (2, 3))
        self.assertEqual(knee_w.inferred_bins, (32,))

    def test_each_uncertainty_warning_alone_continues(self):
        for warning in self._warnings():
            with self.subTest(code=warning.code):
                out = self.out(f"{warning.code}.krig")
                res = compose(_base_inputs(route="C80", warnings=(warning,)), out)
                self.assertTrue(out.is_file())
                self.assertEqual(res.outcome_contract().status, "warning")
                self.assertEqual(res.warnings[0].code, warning.code)

    def test_isolated_weak_hf_ratio_is_not_a_stock_or_g3_veto(self):
        # A weak-excitation HF warning alone still publishes; the module also
        # contains no stock eligibility/G3 selection import.
        w = self._warnings()[0]
        out = self.out("weak_hf.krig")
        res = compose(_base_inputs(route="C80", warnings=(w,)), out)
        self.assertTrue(out.is_file())
        src_dir = ROOT / "src" / "nam2krig" / "conversion"
        forbidden = ("dense_single_cell", "converter", "decisions", "validation",
                     "far_score", "dense_measurement")
        for path in list(src_dir.glob("*.py")) + list((ROOT / "src" / "nam2krig" / "kemper").glob("*.py")):
            text = path.read_text()
            for name in forbidden:
                self.assertNotIn(f"import {name}", text)
                self.assertNotIn(f"from ..{name}", text)
                self.assertNotIn(f"from .. import {name}", text)
        self.assertEqual(res.outcome_contract().status, "warning")


class ProtectionBoundaryTests(CompositionBaseTest):
    def test_shipping_cap_success_and_warning_shape(self):
        out = self.out("cap.krig")
        target = _target_with_bins(k128=30.0)
        res = compose(_base_inputs(route="C80", target=target), out)
        self.assertTrue(out.is_file())
        rec = res.record
        self.assertTrue(rec["shipping_upper_band_cap"])
        self.assertFalse(rec["lab_only_upper_band_cap"])
        self.assertEqual(rec["requested_curve_db"][128], 30.0)
        self.assertEqual(rec["used_curve_db"][128], 26.0)
        self.assertEqual(len(rec["cap_edits"]), 1)
        self.assertEqual(rec["cap_edits"][0]["k"], 128)
        self.assertEqual(len(res.warnings), 1)
        w = res.warnings[0]
        self.assertEqual((w.code, w.stage), ("shipping_upper_cap_applied", "protections"))
        self.assertEqual(w.observed_bins, (128,))
        self.assertEqual(w.observed_bin_values, (26.0,))
        self.assertEqual(w.observed_value, 30.0)
        self.assertEqual(w.observed_unit, "dB")
        self.assertEqual(w.action, "apply_documented_legal_edit_and_recheck")
        self.assertIn("26 dB shipping protection limit", w.consequence)
        self.assertEqual((w.applicable_range.low, w.applicable_range.high,
                          w.applicable_range.unit), (26.0, None, "dB"))
        pc = res.protections_contract()
        self.assertTrue(pc.shipping_upper_cap_applied)
        self.assertEqual(len(pc.edits), 1)
        self.assertEqual(pc.edits[0].rule, "shipping_upper_band_cap_ge_11khz_26db")
        self.assertFalse(pc.requested_safe)
        self.assertTrue(pc.used_safe)
        self.assertTrue(pc.decoded_safe)
        self.assertTrue(pc.shipping_protection_compliant)
        self.assertEqual(pc.requested_peak_db, 30.0)
        self.assertEqual(pc.used_curve_256_db[128], 26.0)

    def test_26_db_boundary_exact_vs_fractional(self):
        # Exactly 26 dB is already safe with no edit/warning.
        res = compose(_base_inputs(route="C80", target=_target_with_bins(k128=26.0)),
                      self.out("exact26.krig"))
        self.assertFalse(res.record["shipping_upper_band_cap"])
        self.assertEqual(res.warnings, ())
        # A fraction over 26 at k128 is capped and warned.
        res2 = compose(_base_inputs(route="C80", target=_target_with_bins(k128=26.0001)),
                       self.out("over26.krig"))
        self.assertTrue(res2.record["shipping_upper_band_cap"])
        self.assertEqual(res2.record["used_curve_db"][128], 26.0)
        self.assertEqual(len(res2.warnings), 1)

    def test_protection_info_uses_full_precision_for_policy(self):
        for k in (127, 128):
            for value, expected_safe in ((25.99996, True), (26.0, True),
                                         (26.00004, False), (26.0001, False)):
                curve = list(ZERO)
                curve[k] = value
                info = prot.protection_info(curve)
                self.assertEqual(info["safe"], expected_safe)
                self.assertEqual(info["max_non_dc_db"], value)
                # Reporting remains rounded even when policy uses raw precision.
                self.assertEqual(info["peak_db"], round(value, 4))
                if not expected_safe:
                    self.assertGreater(info["cut_db"], 0)

    def test_composition_protection_precision_at_k127_and_k128(self):
        for k in (127, 128):
            for value in (25.99996, 26.0):
                out = self.out(f"pass-{k}-{value}.krig")
                res = compose(_base_inputs(
                    route="C80", target=_target_with_bins(**{f"k{k}": value})), out)
                self.assertEqual(res.record["requested_curve_db"][k], value)
                self.assertEqual(res.record["used_curve_db"][k], value)
                self.assertFalse(res.record["shipping_upper_band_cap"])
                self.assertTrue(res.record["decoded_protection"]["safe"])
                self.assertAlmostEqual(res.record["decoded_curve_db"][k],
                                       25.993414008, places=6)
            for value in (26.00004, 26.0001):
                out = self.out(f"limit-{k}-{value}.krig")
                if k == 127:
                    with self.assertRaises(CompositionRefusal) as ctx:
                        compose(_base_inputs(
                            route="C80", target=_target_with_bins(k127=value)), out)
                    self.assertEqual(ctx.exception.code, "candidate_protection_required")
                    self.assertFalse(out.exists())
                else:
                    res = compose(_base_inputs(
                        route="C80", target=_target_with_bins(k128=value)), out)
                    self.assertEqual(res.record["requested_curve_db"][k], value)
                    self.assertEqual(res.record["used_curve_db"][k], 26.0)
                    self.assertEqual([e["k"] for e in res.record["cap_edits"]], [128])
                    self.assertFalse(res.record["requested_protection"]["safe"])
                    self.assertTrue(res.record["used_protection"]["safe"])
                    self.assertTrue(res.record["decoded_protection"]["safe"])
                    self.assertTrue(res.record["shipping_upper_band_cap"])
                    self.assertIn("shipping_upper_cap_applied",
                                  [w.code for w in res.warnings])
                    self.assertAlmostEqual(res.record["decoded_curve_db"][k],
                                           25.993414008, places=6)

    def test_protection_exact_ceiling_mixed_and_nonfinite_inputs(self):
        for k in (127, 128):
            with self.assertRaises(CompositionRefusal) as ctx:
                compose(_base_inputs(
                    route="C80", target=_target_with_bins(**{f"k{k}": 42.0001})),
                    self.out(f"above-ceiling-{k}.krig"))
            self.assertEqual(ctx.exception.code, "candidate_record_range_exceeded")

        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="C80", target=_target_with_bins(k127=42.0)),
                    self.out("exact-42-k127.krig"))
        self.assertEqual(ctx.exception.code, "candidate_protection_required")
        res = compose(_base_inputs(route="C80", target=_target_with_bins(k128=42.0)),
                      self.out("exact-42-k128.krig"))
        self.assertEqual(res.record["used_curve_db"][128], 26.0)
        self.assertEqual(res.record["cap_edits"][0]["before"], 42.0)
        self.assertTrue(res.record["decoded_protection"]["safe"])

        mixed = prot.compose_protected_record(
            _target_with_bins(k127=30.0, k128=30.0), ZERO, ZERO)
        self.assertEqual(mixed.status, "refused")
        self.assertEqual(mixed.reason, "candidate_protection_required")
        self.assertEqual([e["k"] for e in mixed.cap_provenance["requested_gt26_bins"]],
                         [127, 128])
        self.assertFalse(mixed.cap_provenance["gt26_exclusively_at_or_above_11khz"])
        self.assertEqual(mixed.cap_edits, ())
        self.assertFalse(mixed.requested_protection["safe"])

        for index, bad in enumerate((float("nan"), float("inf"), float("-inf"))):
            curve = list(ZERO)
            curve[128] = bad
            info = prot.protection_info(curve)
            self.assertFalse(info["safe"])
            self.assertEqual(info["reason"], "nonfinite_record")
            out = self.out(f"nonfinite-{index}.krig")
            with self.assertRaises(CompositionRefusal):
                compose(_base_inputs(route="C80", target=_target_with_bins(k128=bad)), out)
            self.assertFalse(out.exists())

    def test_protection_excess_below_k128_refuses_and_preserves_output(self):
        out = self.out("existing.krig")
        out.write_bytes(b"previous-good-rig")
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="C80", target=_target_with_bins(k127=26.0001)), out)
        self.assertEqual(ctx.exception.code, "candidate_protection_required")
        self.assertEqual(out.read_bytes(), b"previous-good-rig")
        oc = refusal_to_outcome_contract(ctx.exception, route="C80")
        self.assertEqual(oc.status, "refused")
        self.assertEqual(oc.refusal.code, "candidate_protection_required")
        self.assertEqual(oc.refusal.stage, "protections")
        self.assertIsNone(oc.output_path)
        self.assertIsNone(oc.output_sha256)

    def test_26_policy_distinct_from_42_representation_ceiling(self):
        # 42.0 dB below 11 kHz is within the 42 dB ceiling but fails the 26 dB
        # protection policy -> candidate_protection_required.
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="C80", target=_target_with_bins(k127=42.0)),
                    self.out("p42.krig"))
        self.assertEqual(ctx.exception.code, "candidate_protection_required")
        # Just above 42 dB below 11 kHz is a representation-ceiling refusal.
        with self.assertRaises(CompositionRefusal) as ctx2:
            compose(_base_inputs(route="C80", target=_target_with_bins(k127=42.001)),
                    self.out("p42b.krig"))
        self.assertEqual(ctx2.exception.code, "candidate_record_range_exceeded")
        # The 42 dB representation ceiling is distinct and hard even at k>=128.
        with self.assertRaises(CompositionRefusal) as ctx50:
            compose(_base_inputs(route="C80", target=_target_with_bins(k128=50.0)),
                    self.out("cap50.krig"))
        self.assertEqual(ctx50.exception.code, "candidate_record_range_exceeded")
        # <=42 dB only at/above 11 kHz is legally capped to 26 dB.
        res = compose(_base_inputs(route="C80", target=_target_with_bins(k128=30.0)),
                      self.out("cap30.krig"))
        self.assertTrue(res.record["shipping_upper_band_cap"])
        self.assertEqual(res.record["used_curve_db"][128], 26.0)
        self.assertEqual(res.record["threshold_db"], 26.0)
        self.assertEqual(res.record["ceiling_db"], 42.0)
        self.assertTrue(res.protections_contract().shipping_protection_compliant)
        # Mixed low+high >26 bins are never silently capped.
        with self.assertRaises(CompositionRefusal) as ctx3:
            compose(_base_inputs(route="C80", target=_target_with_bins(k127=30.0, k128=30.0)),
                    self.out("mixed.krig"))
        self.assertEqual(ctx3.exception.code, "candidate_protection_required")

    def test_protection_bypass_and_lab_cap_requests_refused(self):
        for request, code in (
            (ExplicitRequest(bypass_protection=True), "incompatible_explicit_request"),
            (ExplicitRequest(use_lab_cap=True), "incompatible_explicit_request"),
            (ExplicitRequest(manual_controls={"amp_volume": 7160}), "incompatible_explicit_request"),
        ):
            with self.subTest(request=request):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route="C80", explicit=request),
                            self.out("bypass.krig"))
                self.assertEqual(ctx.exception.code, code)

    def test_record_arithmetic_matches_frozen_order_and_rounding(self):
        target = [0.0] + [10.0] * 255
        base = [0.0] + [2.0] * 255
        delta = [0.0] + [0.5] * 255
        curve = record_mod.compose_record_curve(target, base, delta)
        self.assertEqual(len(curve), 256)
        self.assertEqual(curve[0], 0.0)
        for k in range(1, 256):
            self.assertEqual(curve[k], round(10.0 - 2.0 - 0.5, 6))
        self.assertTrue(prot.protection_info(curve)["safe"])
        unsafe = record_mod.compose_record_curve(
            [0.0] + [40.0] * 255, base, delta)
        self.assertFalse(prot.protection_info(unsafe)["safe"])
        self.assertEqual(prot.protection_info(unsafe)["threshold_db"], 26.0)
        self.assertEqual(prot.protection_info(unsafe)["ceiling_db"], 42.0)

    def test_unsafe_decoded_record_is_rejected_by_codec(self):
        # encode_record_bank refuses any record whose decoded protection is unsafe.
        unsafe = [0.0] + [40.0] * 255
        self.assertIsNone(prot.encode_record_bank(unsafe))


class ControlAndLegalSaturationTests(CompositionBaseTest):
    def test_law_exact_values_and_legal_saturation(self):
        cases = {6000: (8192, 6000), 12000: (8192, 12000),
                 13500: (13174, 12000), 14466: (16382, 12000),
                 14467: (16383, 12001), 14975: (16383, 12509),
                 15000: (16383, 12534)}
        for E, (ds, gain) in cases.items():
            with self.subTest(E=E):
                law = op_mod.apply_linked_law(E)
                self.assertEqual((law.ds, law.written_gain), (ds, gain))
                self.assertEqual(law.ds_legal_saturation, ds == 16383)
        law = op_mod.apply_linked_law(15000)
        self.assertTrue(law.ds_saturated)
        self.assertTrue(law.ds_legal_saturation)
        self.assertEqual(len(law.adjustments), 1)
        self.assertEqual(law.adjustments[0].code, "control_legal_saturation")
        self.assertEqual(law.adjustments[0].applied, 16383)
        self.assertEqual(law.adjustments[0].recomputed["written_gain"], 12534)
        self.assertEqual(op_mod.delivery_refusal_reason(law)[0], "ds_saturation_not_supported")
        self.assertEqual(op_mod.delivery_refusal_reason(op_mod.apply_linked_law(16000))[0],
                         "law_domain_unvalidated")

    def test_both_bogner_ds_cases_stop_with_specific_cause(self):
        for E, gain in ((14975, 12509), (15000, 12534)):
            with self.subTest(E=E):
                out = self.out(f"bogner_{E}.krig")
                out.write_bytes(b"older-rig")
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route="Direct", E=E), out)
                refusal = ctx.exception
                self.assertEqual(refusal.code, "ds_saturation_not_supported")
                self.assertEqual(refusal.stage, "operating_point")
                self.assertEqual(refusal.details["E"], E)
                self.assertEqual(refusal.details["ds"], 16383)
                self.assertEqual(refusal.details["written_gain"], gain)
                self.assertEqual([w.code for w in refusal.warnings],
                                 ["legal_control_adjustment"])
                self.assertIn("16383", refusal.detail)
                self.assertEqual(out.read_bytes(), b"older-rig")
                oc = refusal_to_outcome_contract(refusal, route="Direct")
                self.assertEqual(oc.status, "refused")
                self.assertEqual(oc.refusal.code, "ds_saturation_not_supported")
                self.assertEqual(oc.refusal.stage, "operating_point")
                self.assertEqual(len(oc.warnings), 1)
                self.assertEqual(oc.warnings[0].code, "legal_control_adjustment")

    def test_requested_controls_beyond_field_range_or_mismatched_refuse(self):
        cases = [
            ({"amp_volume": 20000}, "control_out_of_physical_range"),
            ({"rig_volume": -1}, "control_out_of_physical_range"),
            ({"written_gain": 16384}, "control_out_of_physical_range"),
            ({"ds": -1}, "control_out_of_physical_range"),
            ({"definition": 16384}, "control_out_of_physical_range"),
            ({"gate": 16384}, "control_out_of_physical_range"),
            ({"written_gain": 6001}, "invalid_operating_point"),
            ({"ds": 8193}, "invalid_operating_point"),
            ({"definition": 12288}, "invalid_operating_point"),
            ({"gate": 0}, "invalid_operating_point"),
            ({"amp_volume": 16383}, "incompatible_explicit_request"),
            ({"rig_volume": 13653}, "incompatible_explicit_request"),
        ]
        for kwargs, code in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route="C80", op_kwargs=kwargs),
                            self.out("ctrl.krig"))
                self.assertEqual(ctx.exception.code, code)
        for kwargs in ({"amp_volume": 16383}, {"rig_volume": 16383}):
            with self.subTest(route="Direct", kwargs=kwargs):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route="Direct", op_kwargs=kwargs),
                            self.out("ctrl_direct.krig"))
                self.assertEqual(ctx.exception.code, "invalid_operating_point")

    def test_direct_volume_policy_refuses_out_of_range_and_no_clamp(self):
        with self.assertRaises(CompositionRefusal) as ctx:
            record_mod.redistribute_direct_volumes(amp_cut_db=20.0)
        self.assertEqual(ctx.exception.code, "control_out_of_physical_range")
        with self.assertRaises(CompositionRefusal) as ctx2:
            record_mod.redistribute_direct_volumes(amp_cut_db=-1.0)
        self.assertEqual(ctx2.exception.code, "control_out_of_physical_range")
        with self.assertRaises(CompositionRefusal) as ctx3:
            record_mod.redistribute_direct_volumes(route=(1, 1, 1))
        self.assertEqual(ctx3.exception.code, "incompatible_explicit_request")
        # The frozen pair M is exact.
        result = record_mod.redistribute_direct_volumes()
        self.assertEqual((result.amp_volume, result.rig_volume, result.label),
                         (1560, 13653, "M"))


class CabinetTests(CompositionBaseTest):
    def _flat_spec(self) -> CabinetSpec:
        blocks = br.asset_banks(FLAT_PRESET)
        return CabinetSpec(
            name=FLAT_PRESET.name, kind="flat",
            block_sha256={"0x31": hashlib.sha256(blocks[0x31]).hexdigest(),
                          "0x41": hashlib.sha256(blocks[0x41]).hexdigest()},
            asset_path=FLAT_PRESET,
            asset_sha256=hashlib.sha256(FLAT_PRESET.read_bytes()).hexdigest(),
        )

    def test_mismatched_cabinet_requests_stop(self):
        wrong_preset = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-flat-control.kpreset"
        cases = [
            _base_inputs(route="Direct", explicit=ExplicitRequest(cabinet="on")),
            _base_inputs(route="Direct", explicit=ExplicitRequest(cabinet="flat")),
            _base_inputs(route="Direct", explicit=ExplicitRequest(
                cabinet="on", cabinet_preset=C80_PRESET)),
            _base_inputs(route="C80", explicit=ExplicitRequest(cabinet="off")),
            _base_inputs(route="C80", explicit=ExplicitRequest(cabinet="flat")),
            _base_inputs(route="C80", explicit=ExplicitRequest(
                cabinet="on", cabinet_preset=wrong_preset)),
        ]
        for idx, inputs in enumerate(cases):
            with self.subTest(idx=idx):
                out = self.out(f"cab_bad_{idx}.krig")
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(inputs, out)
                self.assertEqual(ctx.exception.code, "cab_route_mismatch")
                self.assertFalse(out.exists())

    def test_swappable_validated_c80_cabinet_block(self):
        spec = self._flat_spec()
        out = self.out("flat.krig")
        inputs = _base_inputs(
            route="C80",
            route_contract=RouteContract(route="C80", confirmed=True, cabinet=spec),
            explicit=ExplicitRequest(cabinet="flat", cabinet_preset=FLAT_PRESET),
        )
        res = compose(inputs, out)
        self.assertEqual(res.route, "C80")
        self.assertEqual(res.route_controls, (1, 1, 1))
        self.assertEqual((res.amp_volume, res.rig_volume), (7160, 8192))
        self.assertEqual(res.cabinet["spec_name"], FLAT_PRESET.name)
        _, banks = krig_events.parse_krig_events(out)
        flat_blocks = br.asset_banks(FLAT_PRESET)
        self.assertEqual(banks[0x31], flat_blocks[0x31])
        self.assertEqual(banks[0x41], flat_blocks[0x41])

    def test_direct_route_cannot_use_nonzero_cabinet_spec(self):
        spec = self._flat_spec()
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(
                route="Direct",
                route_contract=RouteContract(route="Direct", confirmed=True, cabinet=spec)),
                self.out("directflat.krig"))
        self.assertEqual(ctx.exception.code, "incompatible_explicit_request")


class HardStopTests(CompositionBaseTest):
    def test_invalid_model_and_rate_stop(self):
        cases = [
            (ModelContract(model_sha256=SHA_MODEL, valid=False), "invalid_model"),
            (ModelContract(model_sha256="not-a-sha"), "invalid_model"),
            (ModelContract(model_sha256="z" * 64), "invalid_model"),
            (ModelContract(model_sha256=SHA_MODEL, model_rate_hz=44100), "invalid_rate"),
            (ModelContract(model_sha256=SHA_MODEL, grid_rate_hz=48000), "invalid_rate"),
            (ModelContract(model_sha256=SHA_MODEL, model_rate_hz=None), "invalid_rate"),
        ]
        for model, code in cases:
            with self.subTest(model=model):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(model=model), self.out("model.krig"))
                self.assertEqual(ctx.exception.code, code)

    def test_indeterminate_route_stops(self):
        for route in (RouteContract(route=None, confirmed=True),
                      RouteContract(route="C80", confirmed=False),
                      RouteContract(route="Other", confirmed=True),
                      RouteContract(route="Direct", confirmed=False)):
            with self.subTest(route=route):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(route_contract=route), self.out("route.krig"))
                self.assertEqual(ctx.exception.code, "indeterminate_route")

    def test_no_computable_estimate_stops(self):
        cases = [
            _base_inputs(prediction_kwargs={"status": "unsupported", "reason": "x"}),
            _base_inputs(prediction_kwargs={"target_spectrum_db": None}),
            _base_inputs(prediction_kwargs={"neutral_base_db": None}),
            _base_inputs(prediction_kwargs={"predicted_delta_db": None}),
            _base_inputs(prediction_kwargs={"target_spectrum_db": [0.0] * 255}),
            _base_inputs(prediction_kwargs={"target_spectrum_db": [float("nan")] * 256}),
            _base_inputs(prediction_kwargs={"predicted_response_db": [1.0] * 256}),
        ]
        for idx, inputs in enumerate(cases):
            with self.subTest(idx=idx):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(inputs, self.out(f"pred_{idx}.krig"))
                self.assertIn(ctx.exception.code,
                              {"no_computable_estimate", "inconsistent_prediction_contract"})
        # Drive-side missing/invalid estimates stop specifically.
        for kwargs, code in (
            ({"drive_kwargs": {"status": "refused", "reason": "no_estimate"}}, "no_computable_estimate"),
            ({"drive_kwargs": {"requested_drive_db": None}}, "no_computable_estimate"),
            ({"drive_kwargs": {"requested_drive_db": [0.0] * 255}}, "invalid_drive"),
            ({"drive_kwargs": {"decoded_drive_db": [0.1] * 256}}, "inconsistent_drive_contract"),
            ({"drive_kwargs": {"block_sha256": "0" * 64}}, "decoded_drive_mismatch"),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CompositionRefusal) as ctx:
                    compose(_base_inputs(**kwargs), self.out("drive.krig"))
                self.assertEqual(ctx.exception.code, code)

    def test_corrupt_required_assets_stop_and_preserve_output(self):
        from nam2krig.kemper import banks as cabinet_ops
        from nam2krig.kemper import container as container_ops
        out = self.out("assets.krig")
        out.write_bytes(b"prior")
        # Damaged / missing v2 calibration asset.
        bad_v2 = self.tmp / "bad_v2.json"
        raw = bytearray((ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json").read_bytes())
        raw[10] = ord("X") if raw[10] != ord("X") else ord("Y")
        bad_v2.write_bytes(bytes(raw))
        assets_bad_v2 = RigAssets(v2_asset_path=bad_v2)
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(assets=assets_bad_v2), out)
        self.assertEqual(ctx.exception.code, "corrupt_required_asset")
        self.assertEqual(out.read_bytes(), b"prior")
        # Wrong expected digest on otherwise valid asset.
        with self.assertRaises(CompositionRefusal) as ctx2:
            compose(_base_inputs(assets=RigAssets(v2_expected_sha256="0" * 64)), out)
        self.assertEqual(ctx2.exception.code, "corrupt_required_asset")
        # Damaged table / defaults / direct transform asset.
        for name, path_obj in (
            ("table", ROOT / "src" / "nam2krig" / "calibration" / "assets" / "table.json"),
            ("defaults", ROOT / "src" / "nam2krig" / "calibration" / "assets" / "rig_defaults.json"),
            ("direct", ROOT / "src" / "nam2krig" / "calibration" / "assets" / "direct_rig_assets_v1.json"),
        ):
            with self.subTest(asset=name):
                bad = self.tmp / f"bad_{name}.json"
                data = bytearray(path_obj.read_bytes())
                data[0] = ord("[") if data[0] != ord("[") else ord("{")
                bad.write_bytes(bytes(data))
                if name == "table":
                    assets = RigAssets(table_path=bad)
                    inputs = _base_inputs(route="C80", assets=assets)
                elif name == "defaults":
                    assets = RigAssets(defaults_path=bad)
                    inputs = _base_inputs(route="C80", assets=assets)
                else:
                    assets = RigAssets(direct_asset_path=bad)
                    inputs = _base_inputs(route="Direct", assets=assets)
                with self.assertRaises(CompositionRefusal) as ctx3:
                    compose(inputs, out)
                self.assertEqual(ctx3.exception.code, "corrupt_required_asset")
                self.assertEqual(out.read_bytes(), b"prior")
        # Damaged C80 cabinet asset.
        bad_cab = self.tmp / "bad_cab.kpreset"
        cab_raw = bytearray(C80_PRESET.read_bytes())
        cab_raw[-1] ^= 0x01
        bad_cab.write_bytes(bytes(cab_raw))
        cal = container_ops.load_v2_asset(RigAssets().v2_asset_path,
                                         RigAssets().v2_expected_sha256)
        default_spec = cabinet_ops.default_c80_cabinet_spec(cal, RigAssets())
        with self.assertRaises(CompositionRefusal) as ctx4:
            compose(_base_inputs(
                route="C80",
                route_contract=RouteContract(
                    route="C80", confirmed=True,
                    cabinet=CabinetSpec(
                        name="bad", kind="preset",
                        block_sha256=dict(default_spec.block_sha256),
                        asset_path=bad_cab,
                        asset_sha256=RigAssets().c80_expected_sha256,
                    ))),
                out)
        self.assertEqual(ctx4.exception.code, "corrupt_required_asset")
        # Missing direct asset.
        with self.assertRaises(CompositionRefusal) as ctx5:
            compose(_base_inputs(route="Direct",
                                 assets=RigAssets(direct_asset_path=self.tmp / "missing.json")),
                    out)
        self.assertEqual(ctx5.exception.code, "corrupt_required_asset")
        self.assertEqual(out.read_bytes(), b"prior")

    def test_strict_rail_failure_and_non_strict_warning(self):
        out = self.out("rail.krig")
        out.write_bytes(b"prior")
        strict_rail = RailObservation(railed=True, strict=True, peak_dbfs=-0.1,
                                      detail="rail slope 0.01")
        with self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(rail=strict_rail), out)
        self.assertEqual(ctx.exception.code, "strict_rail_failure")
        self.assertEqual(ctx.exception.stage, "outcome")
        self.assertEqual(out.read_bytes(), b"prior")
        # Non-strict rail warns and continues with the same calculation.
        out2 = self.out("rail2.krig")
        res = compose(_base_inputs(rail=RailObservation(
            railed=True, strict=False, peak_dbfs=-0.5, detail="rail slope 0.05")), out2)
        self.assertTrue(out2.is_file())
        self.assertEqual([w.code for w in res.warnings], ["source_railed"])
        self.assertEqual(res.warnings[0].stage, "observations")
        self.assertEqual(res.outcome_contract().status, "warning")
        # Clean rail adds no warning.
        res2 = compose(_base_inputs(rail=RailObservation(railed=False)), self.out("rail3.krig"))
        self.assertEqual(res2.warnings, ())

    def test_readback_mismatch_stops_and_preserves_existing_output(self):
        out = self.out("readback.krig")
        out.write_bytes(b"existing-good")
        original = comp_mod.verify_rig_readback
        calls = {"n": 0}

        def failing_on_final(path, expectation):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise CompositionRefusal("readback_mismatch", stage="verification",
                                         detail="injected final readback mismatch")
            return original(path, expectation)

        with mock.patch.object(comp_mod, "verify_rig_readback", side_effect=failing_on_final), \
                self.assertRaises(CompositionRefusal) as ctx:
            compose(_base_inputs(route="Direct"), out)
        self.assertEqual(ctx.exception.code, "readback_mismatch")
        self.assertEqual(out.read_bytes(), b"existing-good")
        leftovers = list(self.tmp.glob(".readback.krig.*.partial"))
        self.assertEqual(leftovers, [])

    def test_verify_readback_detects_parameter_bank_and_metadata_mismatch(self):
        out = self.out("verify.krig")
        compose(_base_inputs(route="C80"), out)
        # Build a valid expectation from the written rig then mutate it.
        from nam2krig.kemper.codec import parse_krig_events
        params, banks = parse_krig_events(out)
        params = {int(k): [int(x) for x in v] for k, v in params.items()}
        banks = {int(k): bytes(v) for k, v in banks.items()}
        spec_blocks = {f"0x{k:02x}": hashlib.sha256(v).hexdigest()
                       for k, v in banks.items() if k in (0x31, 0x41)}
        expectation = verify_mod.VerifyExpectation(
            route="C80", effective_gain=6000, written_gain=6000, ds=8192,
            definition=8192, gate=10100, amp_volume=7160, rig_volume=8192,
            route_controls=(1, 1, 1), unit_1408_0=1,
            expected_params=params, expected_banks=banks,
            cabinet_block_sha256=spec_blocks,
            expected_metadata=krig_meta.read_strings(out),
            expected_instrument=verify_mod.read_instrument(out),
        )
        self.assertTrue(verify_mod.verify_rig_readback(out, expectation)["params_equal"])
        # Tamper a parameter expectation -> readback mismatch.
        bad_params = copy.deepcopy(params)
        bad_params[1152][5] = 8193
        bad_expectation = verify_mod.VerifyExpectation(
            **{**expectation.__dict__, "expected_params": bad_params})
        with self.assertRaises(CompositionRefusal) as ctx:
            verify_mod.verify_rig_readback(out, bad_expectation)
        self.assertEqual(ctx.exception.code, "readback_mismatch")
        # Tamper one bank byte in the file -> bank/checksum mismatch.
        tampered = self.tmp / "tampered.krig"
        data = bytearray(out.read_bytes())
        marker = banks[0x21]
        offset = data.find(marker)
        self.assertGreater(offset, 0)
        data[offset + 100] ^= 0x01
        tampered.write_bytes(bytes(data))
        with self.assertRaises(CompositionRefusal) as ctx2:
            verify_mod.verify_rig_readback(tampered, expectation)
        self.assertEqual(ctx2.exception.code, "readback_mismatch")
        # Metadata expectation mismatch.
        bad_meta = dict(expectation.expected_metadata)
        bad_meta[1] = "wrong name"
        meta_expectation = verify_mod.VerifyExpectation(
            **{**expectation.__dict__, "expected_metadata": bad_meta})
        with self.assertRaises(CompositionRefusal) as ctx3:
            verify_mod.verify_rig_readback(out, meta_expectation)
        self.assertEqual(ctx3.exception.code, "readback_mismatch")


class FrozenAContractTests(CompositionBaseTest):
    def _a_warning(self, code, stage, bins=()):
        w = a.Warning(
            code=code, stage=stage,
            applicable_range=a.ApplicableRange(description="test"),
            action="warn_and_continue", consequence=f"{code} consequence",
            observed_bins=tuple(bins), observed_bin_values=tuple(0.0 for _ in bins),
        )
        w.validate()
        return w

    def _contracts(self, *, route="C80", E=6000, target=None,
                   requested=None, decoded=None, warnings_by_stage=None,
                   pred_status="supported", out_of_domain=False,
                   obs_rail=None, metadata_rail=None):
        warnings_by_stage = warnings_by_stage or {}
        target = list(ZERO if target is None else target)
        law = op_mod.apply_linked_law(E)
        if route == "C80":
            rc = a.RouteContract(
                requested="auto", route="C80", effective_cab_mode="on",
                metadata_gear_type="amp_cab", metadata_gain=0.8,
                measured_class="cab_in", hf_ratio_db=None, residual_db=None,
                threshold_db=-6.0, override=None,
                evidence_codes=("measured-cab-in", "auto-preset"),
                asset_name=C80_PRESET.name, asset_sha256=a.C80_SHA256,
                route_controls=(1, 1, 1), cabinet_banks=("asset", "asset"),
                warnings=tuple(warnings_by_stage.get("route", ())), reason=None)
        else:
            rc = a.RouteContract(
                requested="auto", route="Direct", effective_cab_mode="off",
                metadata_gear_type="amp", metadata_gain=0.8,
                measured_class="cab_out", hf_ratio_db=-3.0, residual_db=2.0,
                threshold_db=-6.0, override=None,
                evidence_codes=("measured-cab-out", "gear-type-override"),
                asset_name=None, asset_sha256=None,
                route_controls=(1, 1, 0),
                cabinet_banks=("computed_zero", "computed_zero"),
                warnings=tuple(warnings_by_stage.get("route", ())), reason=None)
        rc.validate()
        obs = a.ObservationsContract(
            nam_sha256="b" * 64, di_sha256=a.DI_SHA256, probe_sha256=a.PROBE_SHA256,
            nam_native_rate_hz=48000, kemper_rate_hz=44100, bin_hz=a.BIN_HZ,
            protocol_digest=a.DENSE_MEASUREMENT_PROTOCOL_SHA256,
            retry_protocol_digests=(),
            knee_bins=a.KNEE_BINS, knee_values_dbfs=tuple(0.0 for _ in a.KNEE_BINS),
            knee_statuses=tuple("ok" for _ in a.KNEE_BINS),
            knee_reasons=tuple(None for _ in a.KNEE_BINS),
            knee_valid_mask=(True,) * a.KNEE_COUNT,
            knee_measured_mask=(True,) * a.KNEE_COUNT,
            rail=obs_rail,
            warnings=tuple(warnings_by_stage.get("observations", ())), reason=None)
        obs.validate()
        op = a.OperatingPointContract(
            route=route, effective_gain_E=E, written_gain=law.written_gain,
            ds=law.ds, definition=8192, amp_volume=7160, rig_volume=8192,
            gate=10100, unit_1408_0=1,
            route_controls=(1, 1, 1) if route == "C80" else (1, 1, 0),
            law_version="task85c-single-cell-law/v1", evidence_tier="complete_40/40",
            evidence_mask=(True,) * a.KNEE_COUNT, valid_bins=a.KNEE_BINS,
            inferred_bins=(), knots_used=(E,), bracket=(E, E, 0.0),
            warnings=tuple(warnings_by_stage.get("operating_point", ())), reason=None)
        op.validate()
        if requested is None or decoded is None:
            enc = prot.encode_drive_bank(ZERO)
            requested = tuple(ZERO)
            decoded = tuple(enc["decoded_db"])
            block_sha = hashlib.sha256(enc["block"]).hexdigest()
        else:
            requested = tuple(float(v) for v in requested)
            decoded = tuple(float(v) for v in decoded)
            enc = prot.encode_drive_bank(list(requested))
            block_sha = hashlib.sha256(enc["block"]).hexdigest()
        drive = a.DecodedDriveContract(
            route=route, effective_gain_E=E,
            requested_256_db=requested, decoded_256_db=decoded,
            requested_sha256=a.sha256_compact_json(requested),
            decoded_sha256=a.sha256_compact_json(decoded),
            block_sha256=block_sha, valid_mask=(True,) * a.KNEE_COUNT,
            measured_bins=a.KNEE_BINS, inferred_bins=(),
            quant_rms_db_vs_request=0.0, max_request_decode_error_db=0.0,
            warnings=tuple(warnings_by_stage.get("decoded_drive", ())), reason=None)
        drive.validate()
        base = tuple(ZERO)
        delta = tuple(ZERO)
        response = tuple(0.0 for _ in range(256))
        if pred_status in ("supported", "out_of_domain_boundary_evaluation"):
            base_sha = a.sha256_compact_json(base)
            delta_sha = a.sha256_compact_json(delta)
            response_sha = a.sha256_compact_json(response)
        else:
            base = delta = response = None
            base_sha = delta_sha = response_sha = None
        pred = a.PredictedResponseContract(
            status=pred_status, requested_route=route, requested_effective_gain_E=E,
            evaluated_route=route, evaluated_effective_gain_E=E,
            out_of_domain=bool(out_of_domain),
            missing_calibration=(pred_status == "missing_calibration"),
            neutral_base_256_db=base, predicted_delta_256_db=delta,
            predicted_response_256_db=response,
            base_sha256=base_sha, delta_sha256=delta_sha,
            response_sha256=response_sha,
            asset_sha256=(None if pred_status == "missing_calibration"
                          else a.DENSE_V2_SHA256),
            protocol_sha256=a.DENSE_V2_PROTOCOL_SHA256,
            asset_version="single-cell-v5", knots_used=(E,),
            bracket=(E, E, 0.0), mixture_weights=(), mixture_weight_sum=None,
            residual_peak_db=None, residual_rms_db=None,
            central_slopes_applied=True, support_ok=True, support_reason=None,
            first_failing_coordinate=None,
            warnings=tuple(warnings_by_stage.get("predicted_response", ())),
            reason=None)
        pred.validate()
        return rc, obs, op, drive, pred, target

    def test_a_contracts_compose_and_preserve_warning_order(self):
        ws = {
            "route": (self._a_warning("route_scope_warning", "route"),),
            "observations": (self._a_warning("weak_excitation", "observations", (41,)),),
            "operating_point": (self._a_warning("partial_knee_evidence_selected",
                                                 "operating_point", (32,)),),
            "decoded_drive": (self._a_warning("drive_corrections_interpolated",
                                               "decoded_drive", (20,)),),
            "predicted_response": (self._a_warning("prediction_large_drive_fit_residual",
                                                    "predicted_response", (5,)),),
        }
        rc, obs, op, drive, pred, target = self._contracts(
            route="C80", warnings_by_stage=ws)
        out = self.out("acontract.krig")
        res = compose_a_contracts(
            route=rc, observations=obs, operating_point=op, decoded_drive=drive,
            predicted_response=pred, target_spectrum_db=target, out_path=out,
        )
        self.assertTrue(out.is_file())
        self.assertEqual([w.code for w in res.warnings],
                         ["route_scope_warning", "weak_excitation",
                          "partial_knee_evidence_selected",
                          "drive_corrections_interpolated",
                          "prediction_large_drive_fit_residual"])
        oc = res.outcome_contract()
        self.assertEqual(oc.status, "warning")
        self.assertEqual(len(oc.warnings), 5)
        self.assertTrue(a.validate_warnings_in_order(oc.warnings))
        pc = res.protections_contract()
        self.assertTrue(pc.shipping_protection_compliant)

    def test_a_contract_boundary_evaluation_continues_with_warning(self):
        rc, obs, op, drive, pred, target = self._contracts(
            route="C80", pred_status="out_of_domain_boundary_evaluation",
            out_of_domain=True)
        res = compose_a_contracts(
            route=rc, observations=obs, operating_point=op, decoded_drive=drive,
            predicted_response=pred, target_spectrum_db=target,
            out_path=self.out("boundary.krig"),
        )
        self.assertEqual([w.code for w in res.warnings],
                         ["prediction_out_of_domain_boundary_estimate"])
        self.assertEqual(res.warnings[0].stage, "predicted_response")
        self.assertEqual(res.outcome_contract().status, "warning")

    def test_a_contract_missing_calibration_is_no_estimate(self):
        rc, obs, op, drive, pred, target = self._contracts(
            route="C80", pred_status="missing_calibration")
        with self.assertRaises(CompositionRefusal) as ctx:
            compose_a_contracts(
                route=rc, observations=obs, operating_point=op, decoded_drive=drive,
                predicted_response=pred, target_spectrum_db=target,
                out_path=self.out("missing.krig"))
        self.assertEqual(ctx.exception.code, "no_computable_estimate")
        self.assertEqual(ctx.exception.stage, "prediction")

    def test_a_contract_route_and_drive_consistency_refusals(self):
        rc, obs, op, drive, pred, target = self._contracts(route="C80")
        # operating point route mismatch is caught by A validation first when
        # constructed inconsistently; here we mutate via replace-like construct.
        bad_pred = a.PredictedResponseContract(
            **{**pred.__dict__, "predicted_response_256_db": tuple([1.0] * 256)})
        with self.assertRaises(CompositionRefusal) as ctx:
            compose_a_contracts(
                route=rc, observations=obs, operating_point=op, decoded_drive=drive,
                predicted_response=bad_pred, target_spectrum_db=target,
                out_path=self.out("badpred.krig"))
        self.assertEqual(ctx.exception.code, "invalid_contract")
        rc_direct, obs_d, op_d, drive_d, pred_d, target_d = self._contracts(route="Direct")
        with self.assertRaises(CompositionRefusal) as ctx2:
            compose_a_contracts(
                route=rc, observations=obs_d, operating_point=op_d,
                decoded_drive=drive_d, predicted_response=pred_d,
                target_spectrum_db=target_d, out_path=self.out("badroute.krig"))
        self.assertEqual(ctx2.exception.code, "incompatible_explicit_request")

    def test_a_contract_rail_status_maps_to_strict_or_warning(self):
        strict_rail = a.RailObservation(
            railed=True, delta_db=0.1, slope_db_per_db=0.02, drop_db=6.0,
            level_db=-1.0, threshold_db=-1.0, status="refused", warning="railed")
        rc, obs, op, drive, pred, target = self._contracts(route="C80", obs_rail=strict_rail)
        with self.assertRaises(CompositionRefusal) as ctx:
            compose_a_contracts(
                route=rc, observations=obs, operating_point=op, decoded_drive=drive,
                predicted_response=pred, target_spectrum_db=target,
                out_path=self.out("rail_strict.krig"))
        self.assertEqual(ctx.exception.code, "strict_rail_failure")
        warn_rail = a.RailObservation(
            railed=True, delta_db=-1.5, slope_db_per_db=0.2, drop_db=6.0,
            level_db=-8.0, threshold_db=-1.0, status="warning", warning="railed")
        rc2, obs2, op2, drive2, pred2, target2 = self._contracts(route="C80", obs_rail=warn_rail)
        res = compose_a_contracts(
            route=rc2, observations=obs2, operating_point=op2, decoded_drive=drive2,
            predicted_response=pred2, target_spectrum_db=target2,
            out_path=self.out("rail_warn.krig"))
        self.assertEqual([w.code for w in res.warnings], ["source_railed"])

    def test_a_operating_point_contract_refuses_ds_saturation(self):
        # Frozen 93A contract itself rejects both Bogner DS saturation values.
        for E, gain in ((14975, 12509), (15000, 12534)):
            with self.subTest(E=E), self.assertRaises(a.ContractError):
                a.OperatingPointContract(
                    route="Direct", effective_gain_E=E, written_gain=gain,
                    ds=16383, definition=8192, amp_volume=7160, rig_volume=8192,
                    gate=10100, unit_1408_0=1, route_controls=(1, 1, 0),
                    law_version="task85c-single-cell-law/v1",
                    evidence_tier="complete_40/40",
                    evidence_mask=(True,) * a.KNEE_COUNT,
                    valid_bins=a.KNEE_BINS, inferred_bins=(), knots_used=(15000,),
                    bracket=(15000, 15000, 0.0), support_status="supported",
                ).validate()


if __name__ == "__main__":
    unittest.main()
