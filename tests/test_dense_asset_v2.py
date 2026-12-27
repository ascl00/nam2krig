"""Synthetic and contract tests for the versioned single-cell asset v2 (Task 89D)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from nam2krig import dense_asset_v2 as v2
from nam2krig import dense_selector as ds

ROOT = Path(__file__).resolve().parents[1]


def _require_optional_research(testcase, *relative_paths):
    """Skip only when the named optional research archive files are absent.

    A supplied but corrupt or mismatched archive is never skipped: loading or
    asserting against it raises/fails as usual.
    """
    missing = [rel for rel in relative_paths if not (ROOT / rel).is_file()]
    if missing:
        testcase.skipTest("optional research archive prerequisite(s) absent: "
                          + ", ".join(missing))


def _controlled_deep_cut_drive(low=-10.0, tail=-1.0):
    values = [0.0] * 256
    for k in range(2, 26):
        values[k] = float(low)
    for k in range(26, 42):
        values[k] = float(tail)
    return tuple(values)


def _controlled_mixed_drive():
    values = [0.0] * 256
    for k in range(2, 12):
        values[k] = -10.0
    for k in range(26, 42):
        values[k] = 9.0
    return tuple(values)


def _law_fields(E):
    law = v2.law_at(E)
    return {"E": E, "written_gain": law.written_gain, "ds": law.ds,
            "definition": 8192, "amp_volume": 7160, "rig_volume": 8192,
            "gate": 0, "unit_1408_0": 1}


def _knee(E, value=0.0):
    vals = [float(value + i * 0.01) for i in range(40)]
    return {**_law_fields(E), "values_dbfs": vals, "curve_sha256": v2.curve_sha256(vals)}


def _base(E, value=0.0):
    vals = [0.0] + [float(value + i * 0.01) for i in range(1, 256)]
    return {**_law_fields(E), "values_db": vals, "curve_sha256": v2.curve_sha256(vals)}


def _support(min_db=-12.0, max_db=9.0, fd=12.0, l2=118.0,
             pos_mass=1000.0, neg_mass=1000.0):
    return {"kind": "coordinate_box_plus_first_difference_plus_l2_plus_signed_mass",
            "version": "bounded-decoded-v2",
            "min_db": [min_db] * 40, "max_db": [max_db] * 40,
            "max_abs_first_difference_db": fd, "max_l2_norm_db": l2,
            "max_positive_mass_db": pos_mass, "max_negative_mass_db": neg_mass,
            "tolerance_db": 1e-9}


def _weights(scale=1.0):
    # deterministic simple matrix: each of 119 features contributes scale to each bin
    return [[float(scale * (1 + (f % 3))) for _ in range(256)] for f in range(119)]


def _knot(gain, support=None, scale=1.0, origin="synthetic_test"):
    w = _weights(scale)
    return {
        "gain": gain, "weights": w,
        "support": _support() if support is None else support,
        "provenance": {
            "origin": origin, "weights_sha256_f64le": v2.weights_sha256_f64le(w),
            "training_digest": "1" * 64, "response_digest": "2" * 64,
        },
    }


def _policy(status="supported", gains=(6000, 8000, 10000, 12000, 13850),
            support=None, scale=1.0):
    # Distinct weights per gain so exact-knot and interpolation math are genuinely exercised.
    knots = [] if status == "fallback" else [_knot(g, support, scale + g / 100000.0) for g in gains]
    return {
        "status": status,
        "reason": "route_fallback_insufficient_evidence" if status == "fallback" else None,
        "route_policy": "synthetic_policy",
        "interpolation_rule": v2.INTERPOLATION_RULES["coefficients"],
        "knots": knots,
        "shifted_segment": ({
            "mode": "standard_linear_interpolation", "anchor_gain": None,
            "min_effective_gain": None, "max_effective_gain": None,
            "validation_digest": None,
            "decision": "synthetic_standard_linear_interpolation",
        } if status == "supported" else {
            "mode": "not_applicable_route_fallback", "anchor_gain": None,
            "min_effective_gain": None, "max_effective_gain": None,
            "validation_digest": None, "decision": "synthetic_route_fallback",
        }),
        "training_provenance": {
            "digests": {"prior_training": "3" * 64, "dev_curves": "4" * 64},
            "rows_by_knot": {str(g): 264 for g in gains} if status == "supported" else {},
            "overlap_documented": "synthetic_test_overlap_none",
        },
    }


def _correction_db(scale=1.0):
    out = [0.0] * 256
    for k in range(1, v2.DEEP_CUT_TAPER_START_BIN):
        out[k] = float((k % 7) - 3) * 0.25 * scale
    for k in range(v2.DEEP_CUT_TAPER_START_BIN, v2.DEEP_CUT_TAPER_END_BIN):
        factor = 0.5 * (1.0 + math.cos(math.pi * (k - 85) / 8.0))
        out[k] = float((k % 7) - 3) * 0.25 * scale * factor
    out[0] = 0.0
    return out


def _band_defs():
    return {
        "m_low": {"first_bin": 2, "last_bin": 25},
        "m_tail": {"first_bin": 26, "last_bin": 41},
        "correction_taper": {
            "start_bin": 85, "end_bin": 93,
            "rule": "half_cosine_full_at_start_to_zero_at_end",
        },
    }


def _alpha_consts_t1():
    return {
        "alpha_tail_lo": -3.5, "alpha_tail_hi": -1.5,
        "alpha_lowmass_lo": 7.5, "alpha_lowmass_hi": 9.5,
        "alpha_E_lo": 8000, "alpha_E_hi": 8500,
    }


def _alpha_consts_t2():
    return {
        "alpha_tail_lo": -4.8, "alpha_tail_hi": -4.0,
        "alpha_tail_upper_lo": -2.5, "alpha_tail_upper_hi": -1.5,
        "alpha_lowmass_lo": 7.5, "alpha_lowmass_hi": 9.5,
        "alpha_mixed_min_lo": 4.0, "alpha_mixed_min_hi": 5.0,
        "alpha_mixed_max_lo": 7.2, "alpha_mixed_max_hi": 7.8,
        "alpha_mixed_tailmean_lo": 3.8, "alpha_mixed_tailmean_hi": 4.5,
        "alpha_E_lo": 8000, "alpha_E_hi": 8500,
    }


def _deep_cut_term(name, idx, corr, corr_hi=None):
    if corr_hi is None:
        corr_hi = corr
    formula = (v2.DEEP_CUT_ACTIVATION_FORMULA_T1 if idx == 0
               else v2.DEEP_CUT_ACTIVATION_FORMULA_T2)
    consts = _alpha_consts_t1() if idx == 0 else _alpha_consts_t2()
    ids = list(v2.DEEP_CUT_DEV_SHAPE_IDS_BY_TERM[idx])
    return {
        "name": name,
        "activation_formula": formula,
        "alpha_constants": consts,
        "band_definitions": _band_defs(),
        "gain_interpolation_rule": v2.DEEP_CUT_GAIN_RULE,
        "correction_db": list(corr),
        "gain_knots": [
            {"E": 6000, "correction_db": list(corr)},
            {"E": 8000, "correction_db": list(corr_hi)},
        ],
        "training_provenance": {
            "dev_shape_ids": ids,
            "measured_delta_digests": {f"E6000:{sid}": "a" * 64 for sid in ids},
            "fit_script_sha256": "b" * 64,
            "asset_pin_sha256": "c" * 64,
        },
    }


def _deep_cut_corrections(correction=None, correction2=None, correction_hi=None):
    corr1 = _correction_db() if correction is None else list(correction)
    corr1_hi = corr1 if correction_hi is None else list(correction_hi)
    corr2 = _correction_db(scale=-0.5) if correction2 is None else list(correction2)
    return [
        _deep_cut_term("deep_scoop_gain_extended", 0, corr1, corr1_hi),
        _deep_cut_term("mixed_and_persistent_tail", 1, corr2, corr2),
    ]


def _parts(delivery_max=13850, gains=(6000, 8000, 10000, 12000, 13850),
           support=None, direct_status="fallback", correction=None,
           correction2=None, correction_hi=None):
    knee_es = list(gains)
    base_es = [e for e in (6000, 8000, 10000, 12000, 13850) if e <= delivery_max]
    return {"routes": {
        "C80": {"delivery_max_E": delivery_max,
                "selection_grid": v2.default_selection_grid("C80"),
                "knee_knots": [_knee(e) for e in knee_es],
                "base_knots": [_base(e) for e in base_es],
                "coefficient_policy": _policy("supported", gains, support)},
        "Direct": {"delivery_max_E": delivery_max,
                   "selection_grid": v2.default_selection_grid("Direct"),
                   "knee_knots": [_knee(e) for e in (6000, 8000, 10000, 12000, 13850) if e <= delivery_max],
                   "base_knots": [_base(e) for e in base_es],
                   "coefficient_policy": _policy(direct_status, gains, support)},
    }, "deep_cut_corrections": _deep_cut_corrections(
        correction, correction2, correction_hi)}


def _drive(**bins):
    values = [0.0] * 256
    for k, v in bins.items():
        idx = int(k)
        if idx in v2.KNEE_BINS or idx in v2.TAPER_BINS:
            values[idx] = float(v)
    return tuple(values)


def _tail_drive(value=-5.0):
    values = [0.0] * 256
    for k in range(2, 42):
        values[k] = float(value)
    return tuple(values)


class LawAndSchemaTest(unittest.TestCase):
    def test_law_matches_selector_over_entire_domain(self):
        for E in range(2000, 15001):
            a = v2.law_at(E)
            b = ds.effective_law(E)
            self.assertEqual((a.ds, a.written_gain, a.shift_target, a.ds_activated, a.ds_saturated),
                             (b.ds, b.written_gain, b.shift_target, b.ds_activated, b.ds_saturated), E)
            if not a.ds_saturated:
                self.assertEqual(a.actual_shift_fraction, b.actual_shift_fraction, E)
        self.assertEqual(v2.law_at(14467).ds, 16383)
        self.assertTrue(v2.law_at(14467).ds_saturated)
        self.assertFalse(v2.law_at(14466).ds_saturated)
        self.assertEqual(v2.law_at(13850).written_gain, 12000)

    def test_build_validate_serialize_canonical_and_roundtrip(self):
        asset = v2.build_calibration_v2(_parts())
        cal = v2.validate_dense_v2(asset)
        self.assertEqual(cal.schema, "nam2krig.dense.v5")
        self.assertEqual(cal.asset_version, "single-cell-v5")
        self.assertEqual(cal.asset_sha256, hashlib.sha256(v2.serialize_dense_v2(asset)).hexdigest())
        raw = v2.serialize_dense_v2(asset)
        self.assertTrue(raw.endswith(b"\n") and not raw.endswith(b"\n\n"))
        self.assertEqual(v2.load_dense_v2_bytes(raw, cal.asset_sha256).asset_sha256, cal.asset_sha256)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dense_drive_v2.json"
            p.write_bytes(raw)
            loaded = v2.load_dense_v2(p, cal.asset_sha256)
            self.assertEqual(loaded.asset_sha256, cal.asset_sha256)

    def test_selection_grid_explicit_gaps_and_route_identities(self):
        asset = v2.build_calibration_v2(_parts())
        cal = v2.validate_dense_v2(asset)
        c80 = cal.routes["C80"]
        self.assertEqual(c80.selection_grid.complete_knots, (6000, 8000, 10000, 12000, 13500))
        self.assertEqual(c80.selection_grid.incomplete_knots[1][0], 5000)
        self.assertEqual(c80.selection_grid.incomplete_knots[1][1], (2, 37))
        self.assertEqual(len(c80.selection_grid.knots), 7)
        self.assertFalse(c80.selection_grid.knots[0].complete)
        self.assertEqual(c80.selection_grid.knots[0].missing_bins, (2,))
        self.assertIsNone(c80.selection_grid.knots[0].values_dbfs[0])
        self.assertIsNotNone(c80.selection_grid.knots[4].values_dbfs[0])
        self.assertEqual(cal.routes["Direct"].selection_grid.complete_knots,
                         (6000, 8000, 10000, 12000, 13500, 15000))
        self.assertEqual(c80.invariant_fingerprint, v2.ROUTE_INVARIANT_FINGERPRINTS["C80"])
        self.assertEqual(cal.routes["Direct"].cab_bank_digests["0x31"], v2.ZERO_BANK_SHA256)

    def test_malformed_and_integrity_failures(self):
        asset = v2.build_calibration_v2(_parts())
        cases = []
        a = copy.deepcopy(asset)
        a["extra"] = 1
        cases.append(a)
        a = copy.deepcopy(asset)
        a["schema"] = "nam2krig.dense.v1"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["route"] = "Direct"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["coefficient_policy"]["knots"][0]["weights"][0][0] += 1.0
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["knee_knots"][0]["values_dbfs"][0] += 0.5
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["base_knots"][0]["values_db"][0] = 1.0
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["coefficient_policy"]["training_provenance"]["digests"]["x"] = "notsha"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["coefficient_policy"]["knots"][0]["provenance"]["origin"] = (
            "/" + "Users" + "/private")
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["coefficient_policy"]["knots"][0]["support"]["min_db"][0] = float("nan")
        cases.append(a)
        a = copy.deepcopy(asset)
        a["routes"]["C80"]["selection_grid"]["knots"][4]["values_dbfs"][0] += 0.5
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["extra"] = 1
        cases.append(a)
        a = copy.deepcopy(asset)
        del a["deep_cut_corrections"][0]["band_definitions"]
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["correction_db"] = a["deep_cut_corrections"][0]["correction_db"][:-1]
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["correction_db"][95] = 1.0
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["correction_db"][0] = 1.0
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["alpha_constants"]["alpha_tail_lo"] = 0.0
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["band_definitions"]["m_low"]["last_bin"] = 24
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["band_definitions"]["correction_taper"]["rule"] = "linear"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["activation_formula"] = "other"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["training_provenance"]["dev_shape_ids"] = ["DEV_NEG_00"]
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["training_provenance"]["measured_delta_digests"]["E6000:DEV_NEG_00"] = "bad"
        cases.append(a)
        a = copy.deepcopy(asset)
        a["deep_cut_corrections"][0]["training_provenance"]["extra"] = "x"
        cases.append(a)
        for bad in cases:
            with self.assertRaises(v2.DenseAssetV2Error):
                v2.validate_dense_v2(bad)
        # noncanonical bytes / duplicate key / digest mismatch
        raw = v2.serialize_dense_v2(asset)
        sha = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(v2.DenseAssetV2Error):
            v2.load_dense_v2_bytes(raw.replace(b"\n", b""), sha)
        with self.assertRaises(v2.DenseAssetV2Error):
            v2.load_dense_v2_bytes(raw, "0" * 64)
        dup = raw.replace(b'"schema":', b'"schema":"x","schema":', 1)
        with self.assertRaises(v2.DenseAssetV2Error):
            v2.load_dense_v2_bytes(dup, hashlib.sha256(dup).hexdigest())

    def test_no_private_paths_or_renderer_imports(self):
        asset = v2.build_calibration_v2(_parts())
        raw = v2.serialize_dense_v2(asset).decode()
        forbidden = ("out" + "/research", "/" + "Users", "." + "krig",
                     "zamphenom", "render" + "_krig", "sealed")
        for needle in forbidden:
            self.assertNotIn(needle, raw)
        import ast
        src = (ROOT / "src" / "nam2krig" / "dense_asset_v2.py").read_text()
        tree = ast.parse(src)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
        allowed = {"__future__", "hashlib", "json", "math", "re", "struct",
                   "collections.abc", "dataclasses", "fractions", "typing",
                   "dense_types", "pathlib"}
        self.assertTrue(imports <= allowed, imports - allowed)
        self.assertNotIn("subprocess", imports)


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.cal = v2.validate_dense_v2(v2.build_calibration_v2(_parts()))

    def test_zero_drive_exact_identity_all_knots_and_interpolation(self):
        zero = (0.0,) * 256
        for E in (6000, 8000, 10000, 12000, 13850):
            pred = v2.predict_delta_v2(self.cal, "C80", E, zero)
            self.assertEqual(pred.status, "supported")
            self.assertEqual(pred.delta_db, (0.0,) * 256)
        # Direct fallback explicitly refuses delta but knees/base remain available
        pred_d = v2.predict_delta_v2(self.cal, "Direct", 6000, zero)
        self.assertEqual(pred_d.status, "unsupported")
        self.assertEqual(pred_d.reason, "route_delta_fallback")
        self.assertTrue(pred_d.reasons)
        self.assertEqual(v2.predict_base_v2(self.cal, "Direct", 6000).status, "supported")

    def test_exact_knot_and_interpolation_exact_math(self):
        drive = _tail_drive(-1.0)
        feats = v2.drive_features_v2(drive)
        pred = v2.predict_delta_v2(self.cal, "C80", 8000, drive)
        self.assertEqual(pred.status, "supported")
        self.assertTrue(pred.exact_gain)
        self.assertEqual(pred.bracket, (8000, 8000, 0.0))
        self.assertEqual(pred.used_knots, (8000,))
        w = self.cal.routes["C80"].coefficient_policy.knots[1].weights
        expected = [0.0] * 256
        for fi, f in enumerate(feats):
            for bi in range(256):
                expected[bi] += f * w[fi][bi]
        self.assertEqual(list(pred.delta_db), expected)
        mid = v2.predict_delta_v2(self.cal, "C80", 9000, drive)
        self.assertEqual(mid.status, "supported")
        self.assertFalse(mid.exact_gain)
        self.assertEqual(mid.bracket, (8000, 10000, 0.5))
        self.assertEqual(mid.used_knots, (8000, 10000))
        self.assertAlmostEqual(mid.delta_db[10], 0.5 * (pred.delta_db[10] + v2.predict_delta_v2(
            self.cal, "C80", 10000, drive).delta_db[10]), places=12)

    def test_support_required_at_both_bracketing_knots_and_all_joint_checks(self):
        # Make knot 8000 narrow enough to fail only when bracketing 9000
        support_bad = _support(min_db=-0.5, max_db=0.5)
        parts = _parts(support=support_bad)
        cal = v2.validate_dense_v2(v2.build_calibration_v2(parts))
        drive = _tail_drive(-1.0)
        # all knots same narrow support -> tail -1 below min -0.5 fails
        fail = v2.predict_delta_v2(cal, "C80", 9000, drive)
        self.assertEqual(fail.status, "unsupported")
        self.assertEqual(fail.reason, "support_coordinate_below_min")
        self.assertEqual(fail.first_failing_coordinate, 2)
        self.assertEqual(fail.used_knots, (8000, 10000))
        self.assertEqual(len(fail.support_checks), 2)
        # coordinate above max
        fail2 = v2.predict_delta_v2(cal, "C80", 8000, _tail_drive(1.0))
        self.assertEqual(fail2.reason, "support_coordinate_above_max")
        # first difference and L2 checks individually
        sup_fd = _support(min_db=-30, max_db=12, fd=0.5, l2=1000)
        cal_fd = v2.validate_dense_v2(v2.build_calibration_v2(_parts(support=sup_fd)))
        self.assertEqual(v2.predict_delta_v2(cal_fd, "C80", 8000, _tail_drive(-1.0)).reason,
                         "support_first_difference_exceeded")
        sup_l2 = _support(min_db=-30, max_db=12, fd=1000, l2=1.0)
        cal_l2 = v2.validate_dense_v2(v2.build_calibration_v2(_parts(support=sup_l2)))
        self.assertEqual(v2.predict_delta_v2(cal_l2, "C80", 8000, _tail_drive(-2.0)).reason,
                         "support_l2_exceeded")
        # signed core mass budgets individually
        sup_pos = _support(min_db=-30, max_db=12, fd=1000, l2=1000, pos_mass=1.0)
        cal_pos = v2.validate_dense_v2(v2.build_calibration_v2(_parts(support=sup_pos)))
        self.assertEqual(v2.predict_delta_v2(cal_pos, "C80", 8000, _tail_drive(1.0)).reason,
                         "support_positive_mass_exceeded")
        sup_neg = _support(min_db=-30, max_db=12, fd=1000, l2=1000, neg_mass=1.0)
        cal_neg = v2.validate_dense_v2(v2.build_calibration_v2(_parts(support=sup_neg)))
        self.assertEqual(v2.predict_delta_v2(cal_neg, "C80", 8000, _tail_drive(-1.0)).reason,
                         "support_negative_mass_exceeded")
        # Genuinely asymmetric brackets: one bracketing knot fails while the other passes.
        narrow = _support(min_db=-0.2, max_db=0.2)
        wide = _support()

        def _asym(support_by_gain):
            bp = _parts()
            bp["routes"]["C80"]["coefficient_policy"]["knots"] = [
                _knot(kk["gain"], support_by_gain.get(kk["gain"], wide),
                      1.0 + kk["gain"] / 100000.0)
                for kk in bp["routes"]["C80"]["coefficient_policy"]["knots"]
            ]
            return v2.validate_dense_v2(v2.build_calibration_v2(bp))

        narrow_low = v2.predict_delta_v2(
            _asym({8000: narrow, 10000: wide}), "C80", 9000, _tail_drive(-0.5))
        self.assertEqual(narrow_low.status, "unsupported")
        self.assertEqual(narrow_low.reason, "support_coordinate_below_min")
        self.assertEqual([c.passed for c in narrow_low.support_checks], [False, True])
        self.assertEqual(narrow_low.used_knots, (8000, 10000))
        narrow_high = v2.predict_delta_v2(
            _asym({8000: wide, 10000: narrow}), "C80", 9000, _tail_drive(-0.5))
        self.assertEqual(narrow_high.status, "unsupported")
        self.assertEqual(narrow_high.reason, "support_coordinate_below_min")
        self.assertEqual([c.passed for c in narrow_high.support_checks], [True, False])
        self.assertEqual(narrow_high.used_knots, (8000, 10000))

    def test_ds_regime_boundary_anchor_and_saturation_rules(self):
        # Build asset with knots 10000, 12000, 13850 only
        parts = _parts(delivery_max=13850, gains=(10000, 12000, 13850))
        for route in ("C80", "Direct"):
            parts["routes"][route]["knee_knots"] = [x for x in parts["routes"][route]["knee_knots"]
                                                   if x["E"] in (10000, 12000, 13850)]
            parts["routes"][route]["base_knots"] = [x for x in parts["routes"][route]["base_knots"]
                                                    if x["E"] in (10000, 12000, 13850)]
        cal = v2.validate_dense_v2(v2.build_calibration_v2(parts))
        drive = _tail_drive(-0.1)
        # bracket 10000->12000 both DS8192 is allowed
        self.assertEqual(v2.predict_delta_v2(cal, "C80", 11000, drive).status, "supported")
        # 12000->13850 shifted anchor allowed
        self.assertEqual(v2.predict_delta_v2(cal, "C80", 12900, drive).status, "supported")
        # no 12000 anchor: 10000->13850 must refuse DS regime boundary
        parts2 = _parts(delivery_max=13850, gains=(10000, 13850))
        for route in ("C80", "Direct"):
            parts2["routes"][route]["knee_knots"] = [x for x in parts2["routes"][route]["knee_knots"]
                                                     if x["E"] in (10000, 13850)]
            parts2["routes"][route]["base_knots"] = [x for x in parts2["routes"][route]["base_knots"]
                                                      if x["E"] in (10000, 13850)]
        cal2 = v2.validate_dense_v2(v2.build_calibration_v2(parts2))
        r = v2.predict_delta_v2(cal2, "C80", 11000, drive)
        self.assertEqual(r.status, "unsupported")
        self.assertEqual(r.reason, "ds_regime_boundary_not_interpolated")
        # below/above range and delivery max/saturation
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 5000, drive).reason,
                         "gain_below_calibrated_range")
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 14000, drive).reason,
                         "effective_gain_above_asset_maximum")
        parts_sat = _parts(delivery_max=14466, gains=(6000, 8000, 10000, 12000, 13850))
        cal_sat = v2.validate_dense_v2(v2.build_calibration_v2(parts_sat))
        self.assertEqual(v2.predict_delta_v2(cal_sat, "C80", 14000, drive).reason,
                         "gain_above_calibrated_range")
        self.assertEqual(v2.predict_delta_v2(cal_sat, "C80", 14467, drive).reason,
                         "ds_saturation_not_supported")

    def test_shifted_segment_12000_policy(self):
        parts = _parts(delivery_max=13850, gains=(6000, 8000, 10000, 12000, 13850))
        pol = parts["routes"]["C80"]["coefficient_policy"]
        pol["knots"] = [k for k in pol["knots"] if k["gain"] != 13850]
        pol["shifted_segment"] = {
            "mode": "use_12000_coefficients", "anchor_gain": 12000,
            "min_effective_gain": 12001, "max_effective_gain": 13850,
            "validation_digest": "5" * 64,
            "decision": "synthetic_validated_shifted_segment",
        }
        cal = v2.validate_dense_v2(v2.build_calibration_v2(parts))
        drive = _tail_drive(-0.1)
        e12 = v2.predict_delta_v2(cal, "C80", 12000, drive)
        e13 = v2.predict_delta_v2(cal, "C80", 12900, drive)
        e138 = v2.predict_delta_v2(cal, "C80", 13850, drive)
        for p in (e13, e138):
            self.assertEqual(p.status, "supported")
            self.assertEqual(p.used_knots, (12000,))
            self.assertEqual(p.delta_db, e12.delta_db)
        self.assertEqual(v2.predict_delta_v2(cal, "C80", 14000, drive).reason,
                         "effective_gain_above_asset_maximum")
        # malformed shifted range rejected
        bad = copy.deepcopy(parts)
        bad["routes"]["C80"]["coefficient_policy"]["shifted_segment"]["min_effective_gain"] = 12000
        with self.assertRaises(v2.DenseAssetV2Error):
            v2.build_calibration_v2(bad)

    def test_knee_and_base_exact_knots_and_interpolation(self):
        k = v2.predict_knees_v2(self.cal, "C80", 8000)
        b = v2.predict_base_v2(self.cal, "C80", 8000)
        self.assertEqual(k.status, "supported")
        self.assertTrue(k.exact_gain)
        self.assertEqual(k.bracket, (8000, 8000, 0.0))
        self.assertEqual(len(k.values), 40)
        self.assertEqual(b.status, "supported")
        self.assertEqual(len(b.values), 256)
        self.assertEqual(b.values[0], 0.0)
        km = v2.predict_knees_v2(self.cal, "C80", 9000)
        self.assertEqual(km.bracket, (8000, 10000, 0.5))
        self.assertAlmostEqual(km.values[3], 0.5 * (k.values[3] + v2.predict_knees_v2(
            self.cal, "C80", 10000).values[3]), places=12)
        # shifted anchor interpolation and refusals
        self.assertEqual(v2.predict_base_v2(self.cal, "C80", 12900).status, "supported")
        self.assertEqual(v2.predict_knees_v2(self.cal, "C80", 5000).reason,
                         "effective_gain_below_path_support")
        self.assertEqual(v2.predict_base_v2(self.cal, "C80", 14000).reason,
                         "effective_gain_above_asset_maximum")
        parts = _parts(delivery_max=14466, gains=(6000, 8000, 10000, 12000, 13850))
        cal2 = v2.validate_dense_v2(v2.build_calibration_v2(parts))
        self.assertEqual(v2.predict_base_v2(cal2, "C80", 14000).reason,
                         "effective_gain_above_path_support")

    def test_route_component_holes_refuse(self):
        parts = _parts()
        # Remove the C80 base knot at 12000; the matching knee knot remains, so this
        # specifically exercises an explicit component-path hole rather than Direct fallback.
        parts["routes"]["C80"]["base_knots"] = [x for x in parts["routes"]["C80"]["base_knots"]
                                                if x["E"] != 12000]
        # base 12000 has matching knee still; validation allows separate knot sets
        cal = v2.validate_dense_v2(v2.build_calibration_v2(parts))
        # 12000 exact base now refuses because absent? It lies between 10000 and 13850
        r = v2.predict_base_v2(cal, "C80", 12000)
        self.assertEqual(r.status, "unsupported")
        self.assertIn(r.reason, {"ds_regime_boundary_not_interpolated",
                                 "effective_gain_above_path_support"})

    def test_direct_fallback_explicit_and_components_available(self):
        drive = _tail_drive(-0.5)
        for E in (6000, 8000, 9000, 12000, 13850):
            p = v2.predict_delta_v2(self.cal, "Direct", E, drive)
            self.assertEqual(p.status, "unsupported")
            self.assertEqual(p.reason, "route_delta_fallback")
            self.assertIsNone(p.delta_db)
        for E in (6000, 8000, 10000, 12000, 13850):
            self.assertEqual(v2.predict_knees_v2(self.cal, "Direct", E).status, "supported")
            self.assertEqual(v2.predict_base_v2(self.cal, "Direct", E).status, "supported")

    def test_exporter_double_export_and_check_only(self):
        spec = Path(ROOT / "tools" / "export_dense_v2.py")
        mod_spec = importlib.util.spec_from_file_location("export_dense_v2_test", spec)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            parts_path = Path(td) / "parts.json"
            parts_path.write_text(json.dumps(_parts()))
            out = Path(td) / "asset.json"
            d1 = mod.write_asset(parts_path, out)
            raw1 = out.read_bytes()
            d2 = mod.write_asset(parts_path, out)
            self.assertEqual(d1, d2)
            self.assertEqual(out.read_bytes(), raw1)
            self.assertEqual(mod.main(["--parts", str(parts_path), "--out", str(out), "--check-only"]), 0)
            # malformed spec rejected
            bad = copy.deepcopy(_parts())
            bad["extra"] = 1
            bp = Path(td) / "bad.json"
            bp.write_text(json.dumps(bad))
            with self.assertRaises(mod.ExportError):
                mod.build_asset_bytes(bp)


class DeepCutCorrectionTest(unittest.TestCase):
    def setUp(self):
        self.cal = v2.validate_dense_v2(v2.build_calibration_v2(_parts()))

    def _deep_cut_drive(self, low=-10.0, tail=-1.0):
        values = [0.0] * 256
        for k in range(2, 26):
            values[k] = float(low)
        for k in range(26, 42):
            values[k] = float(tail)
        return tuple(values)

    def _mixed_drive(self, low=-10.0, high=9.0):
        values = [0.0] * 256
        for k in range(2, 12):
            values[k] = float(low)
        for k in range(28, 38):
            values[k] = float(high)
        return tuple(values)

    def test_activation_smoothstep_continuity_and_monotonicity(self):
        prev_tail = None
        for i in range(81):
            tail = -4.0 + 4.0 * i / 80.0
            acts = v2.deep_cut_activations_v2(self.cal, "C80", 6000,
                                              self._deep_cut_drive(-11.0, tail))
            alpha = acts[0]
            if prev_tail is not None:
                self.assertGreaterEqual(alpha + 1e-15, prev_tail)
                self.assertLessEqual(alpha - prev_tail, 0.04)
            prev_tail = alpha
        self.assertEqual(prev_tail, 1.0)
        prev_mass = None
        for i in range(41):
            low = -7.0 - 3.0 * i / 40.0
            alpha = v2.deep_cut_activations_v2(
                self.cal, "C80", 6000, self._deep_cut_drive(low, -1.0))[0]
            if prev_mass is not None:
                self.assertGreaterEqual(alpha + 1e-15, prev_mass)
                self.assertLessEqual(alpha - prev_mass, 0.06)
            prev_mass = alpha
        self.assertEqual(prev_mass, 1.0)
        # Gain window: full through 8000 then smooth fade 8000..8500 to zero.
        for E in (6000, 7000, 8000):
            self.assertEqual(v2.deep_cut_activations_v2(
                self.cal, "C80", E, self._deep_cut_drive(-11.0, -1.0))[0], 1.0)
        self.assertAlmostEqual(v2.deep_cut_activations_v2(
            self.cal, "C80", 8250, self._deep_cut_drive(-11.0, -1.0))[0], 0.5, places=15)
        for E in (8500, 8975, 10000, 12900):
            self.assertEqual(v2.deep_cut_activations_v2(
                self.cal, "C80", E, self._deep_cut_drive(-11.0, -1.0))[0], 0.0)

    def test_term2_mixed_and_tail_gates(self):
        mixed = self._mixed_drive()
        tail = self._deep_cut_drive(-11.0, -3.0)
        tk_like = self._deep_cut_drive(-12.3, -6.8)
        fast = self._deep_cut_drive(-11.0, -0.1)
        mixed_acts = v2.deep_cut_activations_v2(self.cal, "C80", 6000, mixed)
        tail_acts = v2.deep_cut_activations_v2(self.cal, "C80", 8000, tail)
        self.assertEqual(mixed_acts[1], 1.0)
        self.assertEqual(tail_acts[1], 1.0)
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, tk_like),
                         (0.0, 0.0))
        fast_acts = v2.deep_cut_activations_v2(self.cal, "C80", 6000, fast)
        self.assertEqual(fast_acts[0], 1.0)
        self.assertEqual(fast_acts[1], 0.0)
        for E in (8500, 8975, 12900):
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", E, mixed),
                             (0.0, 0.0))
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", E, tail),
                             (0.0, 0.0))

    def test_exact_correction_arithmetic_and_zero_cases(self):
        corr1 = _correction_db()
        corr1_hi = _correction_db(scale=2.0)
        corr2 = _correction_db(scale=-0.5)
        drive = self._deep_cut_drive(-10.0, -3.0)
        base_cal = v2.validate_dense_v2(v2.build_calibration_v2(
            _parts(correction=[0.0] * 256, correction2=[0.0] * 256)))
        cal = v2.validate_dense_v2(v2.build_calibration_v2(
            _parts(correction=corr1, correction2=corr2, correction_hi=corr1_hi)))
        p0 = v2.predict_delta_v2(base_cal, "C80", 6000, drive)
        p1 = v2.predict_delta_v2(cal, "C80", 6000, drive)
        self.assertEqual(p0.status, "supported")
        self.assertEqual(p1.status, "supported")
        a1, a2 = p1.deep_cut_activations
        self.assertGreater(a1, 0.0)
        self.assertEqual(a2, 1.0)
        self.assertAlmostEqual(p1.deep_cut_activation, a1 + a2, places=15)
        # zero-correction calibration still reports activations
        self.assertEqual(p0.deep_cut_activations, p1.deep_cut_activations)
        for k in range(256):
            self.assertAlmostEqual(p1.delta_db[k],
                                   p0.delta_db[k] - a1 * corr1[k] - a2 * corr2[k],
                                   places=12)
        # E=7000 interpolates C_scoop smoothly (smoothstep w=0.5) and alpha_E=1
        p0m = v2.predict_delta_v2(base_cal, "C80", 7000, drive)
        p1m = v2.predict_delta_v2(cal, "C80", 7000, drive)
        a1m, a2m = p1m.deep_cut_activations
        mid = [0.5 * (corr1[k] + corr1_hi[k]) for k in range(256)]
        for k in range(256):
            self.assertAlmostEqual(p1m.delta_db[k],
                                   p0m.delta_db[k] - a1m * mid[k] - a2m * corr2[k],
                                   places=12)
        # zero activation cases: zero drive, E>=8500, Direct, positive drive
        zero = (0.0,) * 256
        for route, E, d in (("C80", 6000, zero),
                            ("C80", 8500, drive), ("C80", 12000, drive),
                            ("Direct", 6000, drive),
                            ("C80", 6000, _tail_drive(1.0))):
            self.assertEqual(v2.deep_cut_activations_v2(cal, route, E, d),
                             (0.0, 0.0))
        zp = v2.predict_delta_v2(cal, "C80", 6000, zero)
        self.assertEqual(zp.delta_db, zero)
        self.assertEqual(zp.deep_cut_activations, (0.0, 0.0))


def _real_dev_shape(sid):
    manifest = json.loads((ROOT / "out/research/88/pilot/manifest88c.json").read_text())
    shapes = {s["id"]: s for s in manifest["shapes"]["development_shapes"]}
    return [float(v) for v in shapes[sid]["decoded_256_db"]]


def _real_held_shape(sid):
    manifest = json.loads(
        (ROOT / "out/research/88/pilot/sealed_holdout_shapes88c.json").read_text())
    shapes = {s["id"]: s for s in manifest["shapes"]}
    return [float(v) for v in shapes[sid]["decoded_256_db"]]


class RealAssetDeepCutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = v2.load_dense_v2(ROOT / "char" / v2.ASSET_FILENAME)

    def test_alpha_one_on_dev_and_held_deep_cuts(self):
        _require_optional_research(
            self,
            "out/research/88/pilot/manifest88c.json",
            "out/research/88/pilot/sealed_holdout_shapes88c.json")
        for sid in ("DEV_NEG_00", "DEV_NEG_01", "DEV_NEG_02", "DEV_NEG_03"):
            d = _real_dev_shape(sid)
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, d),
                             (1.0, 0.0))
        for sid in ("HELD_BROAD_NEG_00", "HELD_BROAD_NEG_01"):
            d = _real_held_shape(sid)
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, d),
                             (1.0, 0.0))

    def test_alpha_zero_toneking_val_cases_e_window_and_direct(self):
        _require_optional_research(
            self,
            "out/research/87/arms87.json",
            "out/research/89/b/pilot_manifest89b.json",
            "out/research/88/pilot/manifest88c.json")
        arms = json.loads((ROOT / "out/research/87/arms87.json").read_text())["sources"]
        tk = [float(v) for v in arms["toneking_b901"]["D"]["drive_decoded_db"]]
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, tk),
                         (0.0, 0.0))
        manifest = json.loads(
            (ROOT / "out/research/89/b/pilot_manifest89b.json").read_text())
        val_ids = sorted({j["shape_id"] for j in manifest["jobs"]
                          if j["role"] == "validation_reserved_distinct_family"})
        self.assertEqual(len(val_ids), 3)
        for sid in val_ids:
            d = [float(v) for v in manifest["shapes"][sid]["decoded_256_db"]]
            for E in (8975, 12900):
                self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", E, d),
                                 (0.0, 0.0))
        dev = _real_dev_shape("DEV_NEG_00")
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 8000, dev),
                         (1.0, 0.0))
        for E in (8500, 8975, 10000, 12000, 12900):
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", E, dev),
                             (0.0, 0.0))
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "Direct", 6000, dev),
                         (0.0, 0.0))

    def test_dev_mixed_and_tail_family_activation(self):
        _require_optional_research(
            self,
            "out/research/89/b/pilot_manifest89b.json",
            "out/research/88/pilot/manifest88c.json")
        m89 = json.loads(
            (ROOT / "out/research/89/b/pilot_manifest89b.json").read_text())
        for sid in ("MIXED_SIGN_00", "NEG_BROAD_TAIL_00", "NEG_BROAD_TAIL_01",
                    "NEG_TAIL_ASYM_00"):
            d = [float(v) for v in m89["shapes"][sid]["decoded_256_db"]]
            acts = v2.deep_cut_activations_v2(self.cal, "C80", 8000, d)
            self.assertGreater(acts[1], 0.0, sid)
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 8975, d),
                             (0.0, 0.0), sid)
        mixed = _real_dev_shape("DEV_MIXED_00")
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, mixed)[1], 1.0)
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 6000, mixed)[0], 0.0)

    def test_real_coefficient_matrices_and_provenance_invariants(self):
        expected = {
            6000: "aec4158c4284c3a5e4eb291cc7a018ff04aef32cd66611299106323fa7236a74",
            8000: "901dec074a0ba00bc6e2aa1420ab06d73aceabf3bcbfccd622b579928b92b109",
            10000: "0ac85451e62499758456395481bfbe70a0bbbf4a051671d1dfa88b682fdaf682",
            12000: "b862d01b9a76fa0e19b6d07f079d710201c803534c6dae9784bcb38659a93811",
        }
        knots = self.cal.routes["C80"].coefficient_policy.knots
        self.assertEqual([k.gain for k in knots], [6000, 8000, 10000, 12000])
        for k in knots:
            self.assertEqual(k.provenance.weights_sha256_f64le, expected[k.gain])
        terms = self.cal.deep_cut_corrections
        self.assertEqual([t.name for t in terms],
                         ["deep_scoop_gain_extended", "mixed_and_persistent_tail"])
        self.assertEqual(terms[0].provenance.asset_pin_sha256,
                         "a88378d019ac6bce8510550950b93d7c1fe04d8ffee528d3f284b1755ade5c15")
        self.assertEqual(terms[1].provenance.asset_pin_sha256,
                         "b0887a5d9c2a79c6990b24ec1142335742fee7287782a3e90454c322eb00ad40")
        for t in terms:
            self.assertEqual([k.E for k in t.gain_knots], [6000, 8000])
            self.assertEqual(t.correction_db, t.gain_knots[0].correction_db)
            self.assertEqual(t.correction_db[0], 0.0)
            for k in range(93, 256):
                self.assertEqual(t.correction_db[k], 0.0)
        self.assertEqual(terms[0].provenance.dev_shape_ids[:4],
                         ("DEV_NEG_00", "DEV_NEG_01", "DEV_NEG_02", "DEV_NEG_03"))
        self.assertAlmostEqual(terms[0].correction_db[14], 2.0526, places=3)
        self.assertAlmostEqual(terms[0].correction_db[40], -5.6105, places=3)
        self.assertAlmostEqual(terms[1].correction_db[14], 0.1270, places=3)
        self.assertAlmostEqual(terms[1].correction_db[40], -1.8986, places=3)

    def test_real_coefficient_matrices_archive_comparisons(self):
        _require_optional_research(
            self,
            "out/research/89/g2/dense_drive_v2_pre_g2.json",
            "out/research/89/g3/scripts/recalibrate_e800089g3.py",
            "out/research/89/g2/scripts/fit_family89g2.py",
            "out/research/89/g/deep_cut_fit89g.json",
            "out/research/89/g3/correction_recalibration89g3.json")
        knots = self.cal.routes["C80"].coefficient_policy.knots
        pre = json.loads(
            (ROOT / "out/research/89/g2/dense_drive_v2_pre_g2.json").read_text())
        pre_knots = {k["gain"]: k["weights"]
                     for k in pre["routes"]["C80"]["coefficient_policy"]["knots"]}
        for k in knots:
            self.assertEqual(k.weights, tuple(tuple(row) for row in pre_knots[k.gain]))
        terms = self.cal.deep_cut_corrections
        self.assertEqual(terms[0].provenance.fit_script_sha256,
                         hashlib.sha256((ROOT / "out/research/89/g3/scripts/"
                                         "recalibrate_e800089g3.py").read_bytes()).hexdigest())
        self.assertEqual(terms[1].provenance.fit_script_sha256,
                         hashlib.sha256((ROOT / "out/research/89/g2/scripts/"
                                         "fit_family89g2.py").read_bytes()).hexdigest())
        g_fit = json.loads(
            (ROOT / "out/research/89/g/deep_cut_fit89g.json").read_text())
        self.assertEqual(terms[0].correction_db,
                         tuple(float(v) for v in g_fit["correction_db"]))
        rec = json.loads(
            (ROOT / "out/research/89/g3/correction_recalibration89g3.json").read_text())
        self.assertEqual(terms[0].gain_knots[1].correction_db,
                         tuple(float(v) for v in
                               rec["terms"][0]["gain_knots"][1]["correction_db"]))
        self.assertEqual(v2.curve_sha256(terms[0].gain_knots[1].correction_db),
                         rec["c1_8000_curve_sha256"])
        before = rec["band_means_before_after"]
        self.assertGreater(before["c1_8000_before"]["tilt_C_pres_minus_low_db"], 0.0)
        self.assertLess(before["c1_8000_after"]["tilt_C_pres_minus_low_db"], 0.0)
        self.assertEqual(before["c1_6000_unchanged"]["tilt_C_pres_minus_low_db"], -2.7920233883729924)

    def test_eleven_listened_rigs_and_toneking_bank_pins_unchanged(self):
        _require_optional_research(
            self, "out/research/89/f/freeze_manifest89f.json")
        pins = {
            "013267b012": "3f75f7e8c3ca42dfd042457c40acaceaa59a3a036435a8e0da7d146a6fb48500",
            "50106f8ec2": "8fd3ecdf62f958eab0d78ee39d0e6574e80df12fcb4ae5b2b458c59062b44f7c",
            "59ae71a5d7": "0cad50f87b506a1471356098b105ddb9a667dff0976c141491ff5ae577ebbe00",
            "7b67dc57fc": "20661cf7775e33942010a47d9ce51be7250dbbcbe881b1f1decc3facab4e7f07",
            "8498a3c80e": "2aec811dc14e5d1d0cfb4d3487476907430aa6aa70ee0d3be200e1e23c3dd624",
            "blackstar_4ece": "a10ab66a72031cef30767988991cd7b9ac4bf7bbccd9ed48870d17b3cbe5f2cb",
            "dualrect90_14aa": "16950b6c1061d95dc81573b998c3d04c1fabb3e271e4bcad999584bc869515eb",
            "magnatone_33f6": "4fe5ce4a580628303eafaf4ac0a0909e6bdb4bb7aecb97c304387a9661f213d8",
            "matchless": "47faa24a8836ee1bb38e9e92c2e9dd7e897b9ff1b53203c64dbc0bd6b2abd1cd",
            "supro": "ff1f82bf3eb0af8c4bca667265307f897369cdf173d0066d2e0305f127a37ef7",
            "toneking_b901": "6e3a125f99b36e1308b46cd36abc6832f866926db855f50ed47a4e9acc178e6a",
        }
        freeze = json.loads(
            (ROOT / "out/research/89/f/freeze_manifest89f.json").read_text())
        self.assertEqual(set(freeze["sources"]), set(pins))
        for key, rec in freeze["sources"].items():
            report = json.loads((ROOT / rec["candidate"]["report"]).read_text())
            sc = report["single_cell"]
            d = [float(v) for v in sc["drive"]["decoded_drive_db"]]
            E = int(sc["selection"]["E"])
            self.assertEqual(sc["banks"]["after"]["0x21"], pins[key], key)
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, rec["route"], E, d),
                             (0.0, 0.0), key)
            pred = v2.predict_delta_v2(self.cal, rec["route"], E, d)
            self.assertEqual(pred.status, "supported", key)
            self.assertEqual(list(pred.delta_db), sc["delta"]["delta_db"], key)
            self.assertEqual(pred.deep_cut_activations, (0.0, 0.0), key)
            self.assertEqual(pred.deep_cut_activation, 0.0, key)
        self.assertEqual(pins["toneking_b901"],
                         "6e3a125f99b36e1308b46cd36abc6832f866926db855f50ed47a4e9acc178e6a")

    def test_vht_mesa_shipping_cap_reports_unchanged(self):
        _require_optional_research(
            self,
            "out/research/89/f/cap_vht_mesa/mesa/mesa_single_cell.krig.json",
            "out/research/89/f/cap_vht_mesa/vht_7d5e/vht_7d5e_single_cell.krig.json")
        for rel in ("mesa/mesa_single_cell.krig.json",
                    "vht_7d5e/vht_7d5e_single_cell.krig.json"):
            report = json.loads(
                (ROOT / "out/research/89/f/cap_vht_mesa" / rel).read_text())
            sc = report["single_cell"]
            rec = sc["record"]
            self.assertTrue(rec["shipping_upper_band_cap"])
            self.assertFalse(rec["lab_only_upper_band_cap"])
            self.assertTrue(rec["shipping_protection_compliant"])
            self.assertEqual(len(rec["cap_edits"]), 1)
            self.assertEqual(rec["cap_edits"][0]["k"], 128)
            self.assertEqual(rec["cap_edits"][0]["after"], 26.0)
            self.assertAlmostEqual(rec["decoded_protection"]["peak_db"], 25.9934, places=4)
            d = [float(v) for v in sc["drive"]["decoded_drive_db"]]
            E = int(sc["selection"]["E"])
            self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", E, d),
                             (0.0, 0.0))
            pred = v2.predict_delta_v2(self.cal, "C80", E, d)
            self.assertEqual(list(pred.delta_db), sc["delta"]["delta_db"])

    def test_controlled_deep_cut_family_activation_without_research(self):
        # Independent smoothstep gates on deterministic drive shapes:
        # tail=-1.0 is above the term-1 tail band and outside the term-2 tail
        # band, so the deep scoop saturates while mixed/tail stays off.
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 6000,
                                       _controlled_deep_cut_drive(-10.0, -1.0)),
            (1.0, 0.0))
        # tail=-2.5 is the midpoint of the term-1 tail window (smoothstep 0.5)
        # and saturates the term-2 tail window.
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 6000,
                                       _controlled_deep_cut_drive(-10.0, -2.5)),
            (0.5, 1.0))
        # tail=-3.0 gives smoothstep(0.25)=0.15625 for term 1 and 1 for term 2.
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 6000,
                                       _controlled_deep_cut_drive(-10.0, -3.0)),
            (0.15625, 1.0))
        # Mixed-sign core activates only the mixed/persistent-tail term.
        mixed = _controlled_mixed_drive()
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 6000, mixed),
            (0.0, 1.0))
        self.assertGreater(
            v2.deep_cut_activations_v2(self.cal, "C80", 8000, mixed)[1], 0.0)
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 8975, mixed),
            (0.0, 0.0))
        for drive in ((0.0,) * 256, _tail_drive(1.0),
                      _controlled_deep_cut_drive(0.0, 0.0)):
            self.assertEqual(
                v2.deep_cut_activations_v2(self.cal, "C80", 6000, drive),
                (0.0, 0.0))

    def test_controlled_deep_cut_gain_window_and_direct_zero(self):
        deep = _controlled_deep_cut_drive(-10.5, -1.0)
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 6000, deep),
            (1.0, 0.0))
        self.assertEqual(
            v2.deep_cut_activations_v2(self.cal, "C80", 8000, deep),
            (1.0, 0.0))
        self.assertEqual(v2.deep_cut_activations_v2(self.cal, "C80", 8250, deep),
                         (0.5, 0.0))
        for E in (8500, 8975, 10000, 12000, 12900):
            self.assertEqual(
                v2.deep_cut_activations_v2(self.cal, "C80", E, deep),
                (0.0, 0.0))
        for E in (6000, 8000, 8975, 12900):
            self.assertEqual(
                v2.deep_cut_activations_v2(self.cal, "Direct", E, deep),
                (0.0, 0.0))

    def test_shipping_upper_cap_policy_without_research(self):
        from nam2krig import dense_experimental as dx

        table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
        p_nam = [0.0] * 256
        base = [0.0] * 256
        delta = [0.0] * 256
        delta[128] = -30.0  # +30 dB record peak at k=128 (11025 Hz, >= 11 kHz)
        comp = dx.compose_experimental_record(p_nam, base, delta, table)
        self.assertEqual(comp.status, "supported")
        self.assertTrue(comp.shipping_upper_band_cap)
        self.assertFalse(comp.lab_only_upper_band_cap)
        self.assertTrue(comp.shipping_protection_compliant)
        self.assertEqual(len(comp.cap_edits), 1)
        self.assertEqual(comp.cap_edits[0]["k"], 128)
        self.assertEqual(comp.cap_edits[0]["after"], 26.0)
        self.assertAlmostEqual(comp.decoded_protection["peak_db"], 25.9934, places=4)
        # The real shipped asset predicts the controlled deep-cut shape without
        # needing any archived report.
        drive = _controlled_deep_cut_drive(-10.0, -1.0)
        pred = v2.predict_delta_v2(self.cal, "C80", 6000, drive)
        self.assertEqual(pred.status, "supported")
        self.assertEqual(pred.deep_cut_activations, (1.0, 0.0))
        self.assertEqual(pred.deep_cut_activation, 1.0)


class RealAssetContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asset_path = ROOT / "char" / v2.ASSET_FILENAME
        cls.raw = cls.asset_path.read_bytes()
        cls.sha = hashlib.sha256(cls.raw).hexdigest()
        cls.cal = v2.load_dense_v2(cls.asset_path)

    def test_real_asset_pin_canonical_and_no_private_refs(self):
        self.assertEqual(self.cal.schema, "nam2krig.dense.v5")
        self.assertEqual(self.cal.asset_version, "single-cell-v5")
        self.assertEqual(self.cal.asset_sha256, self.sha)
        self.assertEqual(self.cal.asset_sha256, v2.APPROVED_ASSET_SHA256)
        self.assertEqual(v2._canonical_bytes(v2._parse_strict_json(self.raw)), self.raw)
        text = self.raw.decode("utf-8")
        for needle in ("out" + "/research", "/" + "Users", "." + "krig",
                       "zamphenom", "render" + "_krig", "native" + "_render"):
            self.assertNotIn(needle, text)
        c80 = self.cal.routes["C80"]
        self.assertEqual([k.gain for k in c80.coefficient_policy.knots],
                         [6000, 8000, 10000, 12000])
        self.assertEqual(c80.coefficient_policy.shifted_segment.mode, "use_12000_coefficients")
        self.assertEqual(self.cal.routes["Direct"].coefficient_policy.status, "fallback")
        self.assertEqual([k.gain for k in c80.selection_grid.knots],
                         [4000, 5000, 6000, 8000, 10000, 12000, 13500])
        self.assertEqual(c80.selection_grid.knots[1].missing_bins, (2, 37))
        self.assertEqual([k.E for k in c80.knee_knots], [6000, 8000, 10000, 12000, 12900, 12925, 13850])
        self.assertEqual([k.E for k in c80.base_knots], [6000, 8000, 10000, 12000, 13850])

    def test_real_baseline_clean_6000_8000_weights_unchanged(self):
        v1 = json.loads((ROOT / "char" / "dense_drive_v1.json").read_text())
        v1_knots = {int(k["gain"]): k for k in v1["cells"]["clean"]["knots"]}
        v2_json = json.loads(self.raw)
        v2_knots = {int(k["gain"]): k for k in
                    v2_json["routes"]["C80"]["coefficient_policy"]["knots"]}
        for g in (6000, 8000):
            self.assertEqual(v2_knots[g]["weights"], v1_knots[g]["weights"])

    def test_real_zero_drive_exact_and_exact_knot_evaluation(self):
        zero = (0.0,) * 256
        for E in (6000, 8000, 10000, 12000, 12001, 12900, 13500, 13850):
            p = v2.predict_delta_v2(self.cal, "C80", E, zero)
            self.assertEqual(p.status, "supported")
            self.assertEqual(p.delta_db, zero)
        drive = _tail_drive(-0.5)
        for E in (6000, 8000, 10000, 12000):
            p = v2.predict_delta_v2(self.cal, "C80", E, drive)
            self.assertEqual(p.status, "supported")
            self.assertTrue(p.exact_gain)
            knot = next(k for k in self.cal.routes["C80"].coefficient_policy.knots if k.gain == E)
            feats = v2.drive_features_v2(drive)
            expected = [0.0] * 256
            for fi, f in enumerate(feats):
                if f != 0.0:
                    for bi in range(256):
                        expected[bi] += f * knot.weights[fi][bi]
            self.assertEqual(list(p.delta_db), expected)
        e12 = v2.predict_delta_v2(self.cal, "C80", 12000, drive)
        e13 = v2.predict_delta_v2(self.cal, "C80", 12900, drive)
        self.assertEqual(e13.status, "supported")
        self.assertEqual(e13.delta_db, e12.delta_db)
        self.assertEqual(e13.used_knots, (12000,))
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 13850, drive).delta_db, e12.delta_db)
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 13851, drive).reason,
                         "effective_gain_above_asset_maximum")
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 14467, drive).reason,
                         "ds_saturation_not_supported")
        self.assertEqual(v2.predict_delta_v2(self.cal, "Direct", 6000, drive).reason,
                         "route_delta_fallback")

    def test_real_support_bounded_full_width_negative_tail_and_fallbacks(self):
        tail = _tail_drive(-12.0)
        p = v2.predict_delta_v2(self.cal, "C80", 6000, tail)
        self.assertEqual(p.status, "supported")
        # outside per-coordinate bound fails
        bad = list(tail)
        bad[2] = -12.5
        self.assertEqual(v2.predict_delta_v2(self.cal, "C80", 6000, tuple(bad)).reason,
                         "support_coordinate_below_min")
        # all-minimum corner passes box but fails joint limits
        corner = [0.0] * 256
        sup = self.cal.routes["C80"].coefficient_policy.knots[0].support
        for i, k in enumerate(v2.KNEE_BINS):
            corner[k] = sup.min_db[i]
        self.assertIn(v2.predict_delta_v2(self.cal, "C80", 6000, tuple(corner)).reason,
                      {"support_first_difference_exceeded", "support_l2_exceeded",
                       "support_negative_mass_exceeded"})
        # all-maximum corner passes the box/fd/L2 but fails the signed positive-mass budget
        max_corner = [0.0] * 256
        for i, k in enumerate(v2.KNEE_BINS):
            max_corner[k] = sup.max_db[i]
        self.assertEqual(sup.version, "bounded-decoded-v2")
        self.assertGreater(v2.drive_support_mass_metrics_v2(tuple(max_corner))[0],
                           sup.max_positive_mass_db)
        rmax = v2.predict_delta_v2(self.cal, "C80", 6000, tuple(max_corner))
        self.assertEqual(rmax.status, "unsupported")
        self.assertEqual(rmax.reason, "support_positive_mass_exceeded")

    def test_real_asset_validation_metadata_corrected(self):
        c80 = self.cal.routes["C80"]
        pol = c80.coefficient_policy
        decision = pol.shifted_segment.decision
        self.assertNotIn("transfer_validated", decision)
        self.assertNotIn("small_residual", decision)
        self.assertIn("policy_judgement", decision)
        dig = pol.training_provenance.digests
        self.assertEqual(dig["expansion_manifest_sha256"],
                         "4630eadd6cbf2f52e6547edabe7505be0a20f2061669fd5c8a63df18a429b849")
        self.assertEqual(dig["expansion_manifest_prereview_sha256"],
                         "89aabf4f91788b0f3443029255aa323ec3d4e7b6d87ac16aef3119164909a6ee")
        sup = pol.knots[0].support
        self.assertEqual(sup.kind,
                         "coordinate_box_plus_first_difference_plus_l2_plus_signed_mass")
        self.assertEqual(sup.version, "bounded-decoded-v2")
        self.assertAlmostEqual(sup.max_positive_mass_db, 359.75623952606355, places=9)
        self.assertAlmostEqual(sup.max_negative_mass_db, 573.1925002619797, places=9)
        for knot in pol.knots:
            self.assertEqual(knot.provenance.weights_sha256_f64le,
                             v2.weights_sha256_f64le(knot.weights))
        terms = self.cal.deep_cut_corrections
        self.assertEqual(len(terms), 2)
        t1, t2 = terms
        self.assertEqual(t1.name, "deep_scoop_gain_extended")
        self.assertEqual(t2.name, "mixed_and_persistent_tail")
        self.assertEqual(t1.alpha_constants["alpha_tail_lo"], -3.5)
        self.assertEqual(t1.alpha_constants["alpha_tail_hi"], -1.5)
        self.assertEqual(t1.alpha_constants["alpha_E_lo"], 8000.0)
        self.assertEqual(t1.alpha_constants["alpha_E_hi"], 8500.0)
        self.assertEqual(t2.alpha_constants["alpha_mixed_max_lo"], 7.2)
        self.assertEqual(t2.alpha_constants["alpha_tail_lo"], -4.8)
        for t in terms:
            self.assertEqual(t.taper_start_bin, 85)
            self.assertEqual(t.taper_end_bin, 93)
            self.assertTrue(all(v == 0.0 for v in t.correction_db[93:]))
            self.assertEqual(t.correction_db[0], 0.0)
        self.assertAlmostEqual(t1.correction_db[14], 2.0526, places=3)
        self.assertAlmostEqual(t1.correction_db[40], -5.6105, places=3)


if __name__ == "__main__":
    unittest.main()
