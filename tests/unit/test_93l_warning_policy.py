"""Task 93L warning-presentation policy tests (pure, fixture-independent)."""

from __future__ import annotations

import copy
import unittest

from nam2krig.report import (
    CATEGORY_APPROVED_UPPER_CAP,
    CATEGORY_DS_REGIME_CROSSING,
    CATEGORY_INCOMPLETE_EVIDENCE,
    CATEGORY_LARGE_RESIDUAL,
    CATEGORY_LEGAL_ADJUSTMENT,
    CATEGORY_UNAVAILABLE_CALIBRATION,
    CATEGORY_UNKNOWN,
    CATEGORY_UNRELIABLE_INPUT_RAIL,
    CATEGORY_UNSUPPORTED_BOUNDARY,
    CATEGORY_UNVERIFIED_DIAGNOSTIC,
    CATEGORY_WITHIN_DOMAIN_INTERPOLATION,
    DISPOSITION_ACTIONABLE,
    DISPOSITION_DIAGNOSTIC,
    classify_warnings,
    warning_context_from_trace,
)


def event(code: str, stage: str = "predicted_response", **overrides):
    base = {
        "code": code,
        "stage": stage,
        "applicable_range": {
            "description": "structured range",
            "low": None, "high": None, "unit": None, "inclusive": True,
        },
        "action": "warn_and_continue",
        "consequence": f"consequence for {code}",
        "observed_value": None,
        "observed_unit": None,
        "observed_bins": [],
        "observed_bin_values": [],
        "measured_bins": [],
        "inferred_bins": [],
        "details": [],
    }
    base.update(overrides)
    return base


def between_event(**overrides):
    details = [
        ["blend_weight", "0.24666666666666667"],
        ["bracket_high_effective_gain", "13500.0"],
        ["bracket_low_effective_gain", "6000.0"],
        ["evaluated_effective_gain", "7850.0"],
        ["requested_effective_gain", "7850.0"],
        ["unvalidated_for_f", "true"],
    ]
    return event(
        "prediction_between_knot_estimate",
        observed_value=7850.0,
        observed_unit="effective_gain",
        details=overrides.pop("details", details),
        **overrides,
    )


def ds_cross_event(**overrides):
    details = [
        ["bracket_high_ds", "13174.0"],
        ["bracket_high_effective_gain", "13500.0"],
        ["bracket_low_ds", "8192.0"],
        ["bracket_low_effective_gain", "6000.0"],
        ["ds_regime_high", "shifted"],
        ["ds_regime_low", "base"],
        ["requested_ds", "8192.0"],
        ["requested_effective_gain", "7850.0"],
    ]
    return event(
        "prediction_ds_regime_boundary_crossed",
        observed_value=7850.0,
        observed_unit="effective_gain",
        details=overrides.pop("details", details),
        **overrides,
    )


def residual_event(**overrides):
    details = [
        ["diagnostic_band", ">5"],
        ["evaluated_effective_gains", "[6000,13500]"],
        ["fit_count", "2.0"],
        ["max_abs_residual_db", "9.678692051895716"],
        ["rms_residual_db", "4.913437770196637"],
        ["threshold_db", "2.0"],
        ["worst_bin", "41.0"],
    ]
    observed = overrides.pop("observed_value", 9.678692051895716)
    return event(
        "prediction_large_drive_fit_residual",
        observed_value=observed,
        observed_unit="dB",
        observed_bins=[41],
        observed_bin_values=[9.678692051895716],
        details=overrides.pop("details", details),
        **overrides,
    )


def cap_event(**overrides):
    bins = overrides.pop("observed_bins", [128])
    bin_values = overrides.pop("observed_bin_values", [26.0])
    observed = overrides.pop("observed_value", 30.566026)
    return event(
        "shipping_upper_cap_applied",
        stage="protections",
        applicable_range={
            "description": "shipping protection cap at/above 11 kHz (k>=128)",
            "low": 26.0, "high": None, "unit": "dB", "inclusive": True,
        },
        action="apply_documented_legal_edit_and_recheck",
        consequence=(
            "Requested record bins above 11 kHz were capped to the 26 dB shipping "
            "protection limit; all other bins were preserved and the decoded record "
            "was rechecked safe."
        ),
        observed_value=observed,
        observed_unit="dB",
        observed_bins=bins,
        observed_bin_values=bin_values,
        details=overrides.pop("details", []),
        **overrides,
    )


def cap_context(**overrides):
    protections = {
        "status": "supported",
        "shipping_upper_cap_applied": True,
        "shipping_protection_compliant": True,
        "lab_only_upper_cap": False,
        "requested_safe": False,
        "used_safe": True,
        "decoded_safe": True,
        "edits": [{"k": 128, "after": 26.0, "before": 30.566026,
                   "rule": "shipping_upper_band_cap_ge_11khz_26db"}],
        "reason": None,
    }
    protections.update(overrides)
    return {"protections": protections}


def legal_context(**overrides):
    context = {
        "evaluation_kind": "between_knots",
        "law": {
            "E": 7850, "ds": 8192, "written_gain": 7850,
            "ds_saturated": False, "ds_legal_saturation": False,
            "within_validated_domain": True,
        },
        "applied_controls": {
            "effective_gain": 7850, "ds": 8192, "written_gain": 7850,
            "definition": 8192, "gate": 10100,
        },
    }
    context.update(overrides)
    return context


def boundary_event(**overrides):
    details = [
        ["boundary_side", "above_maximum"],
        ["calibrated_range", "[6000,6000]"],
        ["evaluated_effective_gain", "6000.0"],
        ["requested_ds_saturated", "false"],
        ["requested_effective_gain", "8275.0"],
        ["requested_operating_controls_preserved", "true"],
    ]
    return event(
        "prediction_out_of_domain_boundary_estimate",
        consequence=(
            "Requested operating coordinate is outside the calibrated range for this "
            "route; the response was estimated at the nearest valid boundary without "
            "changing the requested controls."
        ),
        observed_value=8275.0,
        observed_unit="effective_gain",
        details=overrides.pop("details", details),
        **overrides,
    )


class IsolatedDiagnosticsTests(unittest.TestCase):
    def test_neutral_playback_preserves_calibration_diagnostic(self):
        ctx = legal_context()
        ctx["law"].update(E=13500, ds=13174, written_gain=12000)
        ctx["applied_controls"].update(effective_gain=13500, written_gain=12000,
                                       ds_policy="neutral_playback")
        warning = ds_cross_event(details=[["requested_ds", "13174"],
                                          ["requested_effective_gain", "13500"]])
        self.assertEqual(classify_warnings([warning], context=ctx).diagnostic_count, 1)
        ctx["applied_controls"]["ds"] = 9000
        self.assertEqual(classify_warnings([warning], context=ctx).warning_count, 1)

    def test_isolated_diagnostics_are_not_user_warnings(self):
        cases = [
            (between_event(), legal_context(),
             CATEGORY_WITHIN_DOMAIN_INTERPOLATION, "prediction_between_knot_estimate"),
            (ds_cross_event(), legal_context(),
             CATEGORY_DS_REGIME_CROSSING, "prediction_ds_regime_boundary_crossed"),
            (residual_event(), {},
             CATEGORY_LARGE_RESIDUAL, "prediction_large_drive_fit_residual"),
            (cap_event(), cap_context(),
             CATEGORY_APPROVED_UPPER_CAP, "shipping_upper_cap_applied"),
        ]
        for warning, context, category, code in cases:
            with self.subTest(code=code):
                result = classify_warnings([warning], context=context)
                self.assertEqual(result.warning_count, 0)
                self.assertEqual(result.diagnostic_count, 1)
                self.assertEqual(result.actionable, ())
                self.assertEqual(result.events[0].disposition, DISPOSITION_DIAGNOSTIC)
                self.assertEqual(result.events[0].category, category)
                self.assertEqual(result.diagnostics[0].code, code)
                # Exact values stay in the machine-facing classification.
                payload = result.to_dict()
                self.assertEqual(payload["events"][0]["event"]["code"], code)
                self.assertIn("details", payload["diagnostics"][0]["values"])
                self.assertEqual(
                    payload["diagnostics"][0]["values"]["observed_value"],
                    warning["observed_value"],
                )

    def test_exact_diagnostic_values_are_preserved(self):
        result = classify_warnings([residual_event()], context={})
        values = result.diagnostics[0].values
        self.assertEqual(values["observed_value"], 9.678692051895716)
        self.assertEqual(values["details"]["threshold_db"], "2.0")
        self.assertEqual(values["details"]["max_abs_residual_db"],
                         "9.678692051895716")
        self.assertEqual(values["observed_bins"], [41])
        cap = classify_warnings([cap_event()], context=cap_context())
        cap_values = cap.diagnostics[0].values
        self.assertEqual(cap_values["observed_value"], 30.566026)
        self.assertEqual(cap_values["observed_bin_values"], [26.0])
        self.assertEqual(cap_values["applicable_range"]["low"], 26.0)


class NeverSuppressTests(unittest.TestCase):
    def test_ds_crossing_with_saturated_or_invalid_controls_is_visible(self):
        bad_law = legal_context()
        bad_law["law"]["ds_saturated"] = True
        result = classify_warnings([ds_cross_event()], context=bad_law)
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.diagnostic_count, 0)
        self.assertEqual(result.actionable[0].category, CATEGORY_UNVERIFIED_DIAGNOSTIC)
        self.assertEqual(result.actionable[0].codes,
                         ("prediction_ds_regime_boundary_crossed",))

        saturated_event = ds_cross_event(details=[
            ["requested_ds", "16383.0"],
            ["requested_effective_gain", "14467.0"],
        ])
        result2 = classify_warnings([saturated_event], context=legal_context())
        self.assertEqual(result2.warning_count, 1)
        self.assertIn("unverified_diagnostic", result2.actionable[0].issue)

        bad_controls = legal_context()
        bad_controls["applied_controls"]["definition"] = 4096
        result3 = classify_warnings([between_event()], context=bad_controls)
        self.assertEqual(result3.warning_count, 1)
        self.assertEqual(result3.actionable[0].category,
                         CATEGORY_UNVERIFIED_DIAGNOSTIC)

    def test_cap_with_unresolved_or_lab_only_protection_is_visible(self):
        for overrides in (
            {"lab_only_upper_cap": True},
            {"shipping_protection_compliant": False},
            {"used_safe": False},
            {"decoded_safe": False},
            {"shipping_upper_cap_applied": False},
            {"status": "refused"},
            {"edits": [{"k": 127, "after": 26.0}]},
            {"edits": [{"k": 128, "after": 27.0}]},
        ):
            with self.subTest(overrides=overrides):
                result = classify_warnings(
                    [cap_event()], context=cap_context(**overrides))
                self.assertEqual(result.warning_count, 1)
                self.assertEqual(result.diagnostic_count, 0)
                self.assertEqual(result.actionable[0].category,
                                 CATEGORY_UNVERIFIED_DIAGNOSTIC)
        below_band = classify_warnings(
            [cap_event(observed_bins=[127, 128], observed_bin_values=[26.0, 26.0])],
            context=cap_context(),
        )
        self.assertEqual(below_band.warning_count, 1)

    def test_malformed_or_contradicted_diagnostics_are_visible(self):
        bad_between = between_event(details=[
            ["requested_effective_gain", "7850.0"],
            ["evaluated_effective_gain", "6000.0"],
        ])
        self.assertEqual(classify_warnings([bad_between]).warning_count, 1)
        bad_residual = residual_event(observed_value=1.0)
        self.assertEqual(classify_warnings([bad_residual]).warning_count, 1)
        no_threshold = residual_event(details=[["max_abs_residual_db", "9.67"]])
        self.assertEqual(classify_warnings([no_threshold]).warning_count, 1)
        bad_cap = cap_event(observed_value=25.0)
        self.assertEqual(
            classify_warnings([bad_cap], context=cap_context()).warning_count, 1)


class ActionableAndGroupingTests(unittest.TestCase):
    def test_boundary_estimate_is_one_actionable_warning(self):
        result = classify_warnings([boundary_event()], context={"route": "Direct"})
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.diagnostic_count, 0)
        item = result.actionable[0]
        self.assertEqual(item.category, CATEGORY_UNSUPPORTED_BOUNDARY)
        self.assertEqual(item.codes, ("prediction_out_of_domain_boundary_estimate",))
        self.assertIn("E=8275", item.message)
        self.assertIn("E=6000", item.message)
        self.assertIn("[6000,6000]", item.message)
        self.assertIn("controls preserved", item.message)
        self.assertIn("not established", item.message)

    def test_overlapping_partial_onset_and_edge_notices_consolidate(self):
        warnings = [
            event(
                "partial_knee_evidence_selected", stage="operating_point",
                measured_bins=list(range(2, 40)),
                inferred_bins=[40, 41],
                observed_bins=[40, 41],
                details=[["observed", "reliable points 38/40; missing bins 40,41"]],
            ),
            event(
                "unresolved_onset_evidence", stage="operating_point",
                observed_bins=[40, 41],
                details=[["observed", "ambiguous/unresolved breakup onset retained"]],
            ),
            event(
                "drive_corrections_interpolated", stage="decoded_drive",
                observed_bins=[40, 41],
            ),
            event(
                "unresolved_onset_used_for_interpolation", stage="decoded_drive",
                observed_bins=[40, 41],
            ),
            event(
                "drive_correction_edge_held_treble", stage="decoded_drive",
                observed_bins=[40, 41],
                consequence="High-frequency breakup above 3445 Hz was not measured.",
            ),
            residual_event(),
            event("source_railed", stage="observations", observed_value=-3.0,
                  observed_unit="dBFS",
                  consequence="The model output may be railed; the linear record may transfer poorly."),
        ]
        result = classify_warnings(warnings, context={})
        # incomplete group + independent rail issue; residual stays diagnostic
        self.assertEqual(result.warning_count, 2)
        self.assertEqual(result.diagnostic_count, 1)
        incomplete = next(a for a in result.actionable
                          if a.category == CATEGORY_INCOMPLETE_EVIDENCE)
        self.assertEqual(incomplete.codes, (
            "partial_knee_evidence_selected",
            "unresolved_onset_evidence",
            "drive_corrections_interpolated",
            "unresolved_onset_used_for_interpolation",
            "drive_correction_edge_held_treble",
        ))
        self.assertEqual(incomplete.event_indices, (0, 1, 2, 3, 4))
        self.assertEqual(incomplete.affected_bins, (40, 41))
        self.assertIn("k=40..41", incomplete.message)
        self.assertIn("not assumed clean", incomplete.message)
        self.assertIn("edge-held", incomplete.message)
        self.assertEqual(len(incomplete.values["events"]), 5)
        # Every original event is still accounted for with its disposition.
        self.assertEqual([e.disposition for e in result.events], [
            DISPOSITION_ACTIONABLE, DISPOSITION_ACTIONABLE,
            DISPOSITION_ACTIONABLE, DISPOSITION_ACTIONABLE,
            DISPOSITION_ACTIONABLE, DISPOSITION_DIAGNOSTIC,
            DISPOSITION_ACTIONABLE,
        ])
        rail = next(a for a in result.actionable
                    if a.category == CATEGORY_UNRELIABLE_INPUT_RAIL)
        self.assertEqual(rail.codes, ("source_railed",))
        self.assertIn("railed", rail.message)
        self.assertEqual(result.diagnostics[0].code,
                         "prediction_large_drive_fit_residual")

    def test_legal_adjustment_and_unknown_warnings_stay_visible(self):
        adjust = event(
            "legal_control_adjustment", stage="operating_point",
            consequence=("DS was saturated at the legal field maximum and written Gain "
                         "was recomputed from the applied DS."),
            details=[["requested_ds", "18072"], ["applied_ds", "16383"],
                     ["written_gain", "12509"]],
        )
        result = classify_warnings([adjust], context={})
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.actionable[0].category, CATEGORY_LEGAL_ADJUSTMENT)
        self.assertIn("requested DS=18072", result.actionable[0].message)
        self.assertIn("applied DS=16383", result.actionable[0].message)
        self.assertIn("written Gain=12509", result.actionable[0].message)

        unknown = event(
            "some_future_unregistered_code", stage="outcome",
            consequence="A new warning the classifier does not know.",
            observed_value=1.5, observed_unit="dB", observed_bins=[3, 4],
        )
        result2 = classify_warnings([unknown], context={})
        self.assertEqual(result2.warning_count, 1)
        self.assertEqual(result2.diagnostic_count, 0)
        self.assertEqual(result2.actionable[0].category, CATEGORY_UNKNOWN)
        self.assertIn("some_future_unregistered_code", result2.actionable[0].message)
        self.assertEqual(result2.events[0].disposition, DISPOSITION_ACTIONABLE)

    def test_refusal_warnings_remain_actionable_and_codes_preserved(self):
        warnings = [
            event("partial_knee_evidence_refused", stage="operating_point",
                  measured_bins=[], inferred_bins=list(range(2, 42)),
                  observed_bins=list(range(2, 42)),
                  details=[["observed", "reliable points 0/40; missing bins 2..41"]]),
            event("missing_frequency_band_low_k2_10", stage="operating_point",
                  observed_bins=list(range(2, 11))),
            event("missing_frequency_band_mid_k11_23", stage="operating_point",
                  observed_bins=list(range(11, 24))),
            event("missing_frequency_band_high_k24_41", stage="operating_point",
                  observed_bins=list(range(24, 42))),
            event("unresolved_onset_evidence", stage="operating_point",
                  observed_bins=list(range(2, 42))),
        ]
        result = classify_warnings(warnings, context={"status": "refused"})
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.actionable[0].issue, CATEGORY_INCOMPLETE_EVIDENCE)
        self.assertEqual(result.actionable[0].codes, (
            "partial_knee_evidence_refused",
            "missing_frequency_band_low_k2_10",
            "missing_frequency_band_mid_k11_23",
            "missing_frequency_band_high_k24_41",
            "unresolved_onset_evidence",
        ))
        self.assertIn("refused", result.actionable[0].message)
        self.assertEqual(len(result.events), 5)
        self.assertTrue(all(e.disposition == DISPOSITION_ACTIONABLE
                            for e in result.events))

    def test_unavailable_calibration_warning_is_actionable(self):
        warning = event(
            "neutral_knees_unavailable", stage="decoded_drive",
            consequence="The calibrated neutral knees response is unavailable.",
            details=[["component", "knees"], ["route", "C80"], ["E", "5000"],
                     ["component_reason", "effective_gain_below_path_support"]],
        )
        result = classify_warnings([warning], context={"status": "refused"})
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.actionable[0].category,
                         CATEGORY_UNAVAILABLE_CALIBRATION)
        self.assertIn("knees", result.actionable[0].message)
        self.assertIn("refused", result.actionable[0].message)


class InventoryCoverageTests(unittest.TestCase):
    def test_all_defined_actionable_codes_are_visible(self):
        expected = {
            "source_railed": CATEGORY_UNRELIABLE_INPUT_RAIL,
            "calibration_scope_not_guitar": CATEGORY_UNRELIABLE_INPUT_RAIL,
            "pedal_calibration_unvalidated": CATEGORY_UNRELIABLE_INPUT_RAIL,
            "cabinet_classification_unavailable": CATEGORY_UNRELIABLE_INPUT_RAIL,
            "automatic_cabinet_asset_missing": CATEGORY_UNRELIABLE_INPUT_RAIL,
            "partial_knee_evidence_selected": CATEGORY_INCOMPLETE_EVIDENCE,
            "partial_knee_evidence_refused": CATEGORY_INCOMPLETE_EVIDENCE,
            "unresolved_onset_evidence": CATEGORY_INCOMPLETE_EVIDENCE,
            "unresolved_onset_used_for_interpolation": CATEGORY_INCOMPLETE_EVIDENCE,
            "drive_corrections_interpolated": CATEGORY_INCOMPLETE_EVIDENCE,
            "drive_correction_edge_held_bass": CATEGORY_INCOMPLETE_EVIDENCE,
            "drive_correction_edge_held_treble": CATEGORY_INCOMPLETE_EVIDENCE,
            "missing_frequency_band_low_k2_10": CATEGORY_INCOMPLETE_EVIDENCE,
            "missing_frequency_band_mid_k11_23": CATEGORY_INCOMPLETE_EVIDENCE,
            "missing_frequency_band_high_k24_41": CATEGORY_INCOMPLETE_EVIDENCE,
            "measurement_retry_failed": CATEGORY_INCOMPLETE_EVIDENCE,
            "legal_control_adjustment": CATEGORY_LEGAL_ADJUSTMENT,
            "neutral_response_unavailable": CATEGORY_UNAVAILABLE_CALIBRATION,
            "neutral_knees_unavailable": CATEGORY_UNAVAILABLE_CALIBRATION,
            "neutral_base_unavailable": CATEGORY_UNAVAILABLE_CALIBRATION,
            "prediction_out_of_domain_boundary_estimate": CATEGORY_UNSUPPORTED_BOUNDARY,
        }
        for code, category in expected.items():
            with self.subTest(code=code):
                result = classify_warnings([event(code)], context={})
                self.assertEqual(result.warning_count, 1)
                self.assertEqual(result.diagnostic_count, 0)
                self.assertEqual(result.actionable[0].category, category)
                self.assertEqual(result.actionable[0].codes, (code,))
                self.assertEqual(result.events[0].disposition, DISPOSITION_ACTIONABLE)

    def test_all_defined_diagnostic_codes_suppress_only_when_verified(self):
        cases = [
            (between_event(), legal_context(), CATEGORY_WITHIN_DOMAIN_INTERPOLATION),
            (ds_cross_event(), legal_context(), CATEGORY_DS_REGIME_CROSSING),
            (residual_event(), {}, CATEGORY_LARGE_RESIDUAL),
            (cap_event(), cap_context(), CATEGORY_APPROVED_UPPER_CAP),
        ]
        for warning, context, category in cases:
            with self.subTest(code=warning["code"]):
                ok = classify_warnings([warning], context=context)
                self.assertEqual(ok.warning_count, 0)
                self.assertEqual(ok.diagnostics[0].category, category)
                # Removing required structured evidence makes it visible.
                broken = copy.deepcopy(warning)
                broken["details"] = []
                broken["observed_value"] = None
                broken["observed_bins"] = []
                bad = classify_warnings([broken], context=context)
                self.assertEqual(bad.warning_count, 1)
                self.assertEqual(bad.diagnostic_count, 0)


class PurityAndContextTests(unittest.TestCase):
    def test_classification_does_not_mutate_events_and_is_deterministic(self):
        warnings = [between_event(), residual_event(), boundary_event(), cap_event()]
        original = copy.deepcopy(warnings)
        first = classify_warnings(warnings, context={**legal_context(), **cap_context()})
        second = classify_warnings(warnings, context={**legal_context(), **cap_context()})
        self.assertEqual(warnings, original)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_identity_g3_watch_and_listening_fields_are_ignored(self):
        trace = {
            "status": "warning",
            "route_name": "Direct",
            "identities": {"nam_name": "secret.nam", "nam_sha256": "a" * 64},
            "prediction": {"evaluation_kind": "out_of_domain_boundary",
                           "result": {"residual_max_abs_db": 17.0}},
            "composition": {},
            "contracts": {},
            "G3_soft_pass": False,
            "watch_hits_total": 3,
            "listening": {"score": 1},
            "nam_name": "secret.nam",
            "nam_sha256": "b" * 64,
        }
        context = warning_context_from_trace(trace)
        for forbidden in ("identities", "nam_name", "nam_sha256",
                          "G3_soft_pass", "watch_hits_total", "listening"):
            self.assertNotIn(forbidden, context)
        warnings = [between_event(), residual_event(), boundary_event(), cap_event()]
        baseline = classify_warnings(
            warnings, context={**legal_context(), **cap_context(), "route": "Direct"})
        polluted = dict({**legal_context(), **cap_context(), "route": "Direct"})
        polluted.update({
            "nam_name": "changed.nam",
            "nam_sha256": "c" * 64,
            "G3_soft_pass": True,
            "watch_hits_total": 0,
            "listening": {"score": 9},
        })
        changed = classify_warnings(warnings, context=polluted)
        self.assertEqual(baseline.to_dict(), changed.to_dict())

    def test_classifier_handles_invalid_warning_shape_without_dropping_it(self):
        result = classify_warnings(["not-a-mapping"], context={})
        self.assertEqual(result.warning_count, 1)
        self.assertEqual(result.events[0].code, "unknown_warning")
        self.assertEqual(result.actionable[0].category, CATEGORY_UNKNOWN)


if __name__ == "__main__":
    unittest.main()
