"""Task 93B Direct/C80 route stage tests (no stock dependency)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nam2krig.conversion.cabinet import (
    CabinetAssets,
    RouteContractError,
    RouteRequest,
    SourceRouteEvidence,
    resolve_route,
)


def _ev(gain=0.5, gear="amp_cab", hf=None, valid=True, reason=None):
    # residual = hf - (-24.5015 + 23.817 * gain)
    trend = -24.5015 + 23.817 * float(gain or 0.5)
    if hf is None:
        hf = trend + 1.0  # measured cab_out by default
    return SourceRouteEvidence(metadata_gain=gain, gear_type=gear,
                               hf_ratio_db=hf, hf_reason=reason,
                               measurement_valid=valid)


def test_explicit_choices_take_precedence():
    off = resolve_route(RouteRequest(cab="off"), _ev())
    assert off.selected and off.route == "Direct" and off.effective_cab == "off"
    assert off.explicit and off.codes == ("explicit-mode",)
    on = resolve_route(RouteRequest(cab="on"), _ev())
    assert on.selected and on.route == "C80" and on.effective_cab == "on"
    assert on.asset_mode == "synthetic_c80" and on.asset_name
    flat = resolve_route(RouteRequest(cab="flat"), _ev())
    assert flat.selected and flat.route == "C80" and flat.effective_cab == "flat"
    assert flat.asset_mode == "flat" and "explicit-flat-cabinet" in flat.codes
    preset = resolve_route(
        RouteRequest(cab="auto", cab_preset="custom.kpreset"),
        _ev(), CabinetAssets(preset_available=True, preset_asset_name="custom.kpreset"))
    assert preset.selected and preset.route == "C80" and preset.explicit
    assert preset.codes == ("explicit-preset",)
    assert preset.asset_name == "custom.kpreset" and preset.asset_mode == "preset"
    # Explicit choices take precedence over contradictory metadata evidence.
    assert resolve_route(RouteRequest(cab="off"), _ev(gear="amp_cab")).route == "Direct"
    assert resolve_route(RouteRequest(cab="on"), _ev(gear="amp")).route == "C80"


def test_unavailable_or_incompatible_explicit_selections_are_refused():
    with pytest.raises(RouteContractError):
        RouteRequest(cab="invalid")
    with pytest.raises(RouteContractError):
        RouteRequest(cab="off", cab_preset="")
    refused = resolve_route(RouteRequest(cab="on"), _ev(),
                            CabinetAssets(c80_available=False))
    assert refused.status == "refused"
    assert refused.reason == "explicit_cabinet_asset_unavailable"
    refused = resolve_route(RouteRequest(cab="on"), _ev(),
                            CabinetAssets(c80_sha256="0" * 64))
    assert refused.status == "refused" and refused.reason == "c80_asset_digest_mismatch"
    refused = resolve_route(RouteRequest(cab="flat"), _ev(),
                            CabinetAssets(flat_available=False))
    assert refused.status == "refused"
    assert refused.reason == "explicit_cabinet_asset_unavailable"
    refused = resolve_route(
        RouteRequest(cab="auto", cab_preset="missing.kpreset"), _ev(),
        CabinetAssets(preset_available=False))
    assert refused.status == "refused" and refused.reason == "explicit_preset_unavailable"
    refused = resolve_route(
        RouteRequest(cab="on", cab_preset="missing.kpreset"), _ev(),
        CabinetAssets(preset_available=False))
    assert refused.reason == "explicit_preset_unavailable"
    refused = resolve_route(RouteRequest(cab="off", cab_preset="x.kpreset"), _ev())
    assert refused.status == "refused"
    assert refused.reason == "incompatible_explicit_request"
    assert "cab_preset_only_with_on_or_auto" in refused.reasons
    refused = resolve_route(RouteRequest(cab="flat", cab_preset="x.kpreset"), _ev())
    assert refused.reason == "incompatible_explicit_request"


def test_policy_b_amp_cab_overrides_measured_cab_out_with_original_evidence_kept():
    # Numbers from the real 1c7cab2c cabinet evidence: measured residual -5.931 > -6.
    ev = SourceRouteEvidence(metadata_gain=0.811801, gear_type="amp_cab",
                             hf_ratio_db=-11.098, hf_reason=None, measurement_valid=True)
    d = resolve_route(RouteRequest(cab="auto"), ev)
    assert d.selected and d.route == "C80" and d.effective_cab == "on"
    assert d.metadata_override is True
    assert d.codes == ("measured-cab-in", "amp-cab-metadata-override", "auto-preset")
    assert d.measured_class == "cab_out" and d.effective_class == "cab_in"
    assert d.hf_ratio_db == -11.098 and d.residual_db == -5.931
    assert d.threshold_db == -6.0 and d.model_gain == 0.811801


def test_policy_b_amp_cab_measured_cab_in_has_no_override_code():
    ev = _ev(gain=0.8, gear="amp_cab", hf=-40.0)
    d = resolve_route(RouteRequest(cab="auto"), ev)
    assert d.route == "C80" and d.metadata_override is False
    assert d.codes == ("measured-cab-in", "auto-preset")
    assert d.measured_class == "cab_in"


def test_amp_is_hard_direct_override_and_missing_label_uses_measured_rule():
    amp = resolve_route(RouteRequest(cab="auto"),
                        _ev(gain=0.5, gear="amp", hf=-60.0))
    assert amp.route == "Direct" and amp.metadata_override is False
    assert "measured-cab-in" in amp.codes and "gear-type-override" in amp.codes
    missing = resolve_route(RouteRequest(cab="auto"),
                            _ev(gain=0.5, gear=None, hf=-60.0))
    assert missing.route == "C80" and missing.metadata_override is False
    assert missing.codes == ("measured-cab-in", "auto-preset")
    unknown = resolve_route(RouteRequest(cab="auto"),
                            _ev(gain=0.5, gear="preamp", hf=-10.0))
    assert unknown.route == "Direct" and unknown.codes == ("measured-cab-out",)
    missing_out = resolve_route(RouteRequest(cab="auto"),
                                _ev(gain=0.5, gear=None, hf=-10.0))
    assert missing_out.route == "Direct" and missing_out.codes == ("measured-cab-out",)


def test_unavailable_measurement_and_malformed_metadata_keep_direct_with_warning():
    for ev in (
        SourceRouteEvidence(metadata_gain=0.8, gear_type="amp_cab",
                            hf_ratio_db=None, hf_reason="short render",
                            measurement_valid=False),
        SourceRouteEvidence(metadata_gain=None, gear_type="amp_cab",
                            hf_ratio_db=-11.0, measurement_valid=True),
        SourceRouteEvidence(metadata_gain="bad", gear_type="amp_cab",
                            hf_ratio_db=-11.0, measurement_valid=True),
        SourceRouteEvidence(metadata_gain=True, gear_type=17,
                            hf_ratio_db=-11.0, measurement_valid=True),
        SourceRouteEvidence(metadata_gain=0.8, gear_type="amp_cab",
                            hf_ratio_db=float("nan"), measurement_valid=True),
    ):
        d = resolve_route(RouteRequest(cab="auto"), ev)
        assert d.selected and d.route == "Direct" and d.metadata_override is False
        assert "classification-unavailable" in d.codes
        assert len(d.warnings) == 1
        w = d.warnings[0]
        assert w.code == "cabinet_classification_unavailable"
        assert w.stage == "route" and w.action and w.consequence


def test_missing_optional_auto_cabinet_asset_warns_and_routes_direct():
    ev = _ev(gain=0.5, gear="amp_cab", hf=-60.0)
    d = resolve_route(RouteRequest(cab="auto"), ev,
                      CabinetAssets(c80_available=False))
    assert d.selected and d.route == "Direct" and d.effective_cab == "off"
    assert "no-preset-fallback" in d.codes
    assert d.warnings[-1].code == "automatic_cabinet_asset_missing"
    assert "Direct" in d.warnings[-1].action


def test_c80_digest_mismatch_is_corruption_refusal():
    d = resolve_route(RouteRequest(cab="auto"),
                      _ev(gain=0.5, gear="amp_cab", hf=-60.0),
                      CabinetAssets(c80_sha256="f" * 64))
    assert d.status == "refused" and d.reason == "c80_asset_digest_mismatch"


def test_pedal_and_non_guitar_are_never_metadata_reclassified():
    pedal_in = resolve_route(RouteRequest(cab="auto"),
                             _ev(gain=0.5, gear="pedal", hf=-60.0))
    assert pedal_in.metadata_override is False
    assert "pedal-excluded" in pedal_in.codes
    assert pedal_in.warnings[-1].code == "pedal_calibration_unvalidated"
    pedal_out = resolve_route(RouteRequest(cab="auto"),
                              _ev(gain=0.5, gear="pedal", hf=-10.0))
    assert pedal_out.route == "Direct" and pedal_out.metadata_override is False
    assert "pedal-excluded" in pedal_out.codes
    bass = resolve_route(RouteRequest(cab="auto", instrument="bass"),
                         _ev(gain=0.5, gear="amp_cab", hf=-60.0))
    assert bass.route == "C80"
    assert any(w.code == "calibration_scope_not_guitar" for w in bass.warnings)
    guitar = resolve_route(RouteRequest(cab="auto", instrument="guitar"),
                           _ev(gain=0.5, gear="amp_cab", hf=-60.0))
    assert not any(w.code == "calibration_scope_not_guitar" for w in guitar.warnings)


def test_supplied_record_stays_direct():
    d = resolve_route(RouteRequest(cab="auto", record_supplied=True),
                      _ev(gain=0.5, gear="amp_cab", hf=-60.0))
    assert d.selected and d.route == "Direct"
    assert d.codes == ("supplied-record",)


def test_route_stage_does_not_import_stock_conversion_modules():
    failures = []
    for path in (Path(__file__).resolve().parents[1] / "src/nam2krig/conversion/cabinet.py",
                 Path(__file__).resolve().parents[1] / "src/nam2krig/conversion/operating_point.py",
                 Path(__file__).resolve().parents[1] / "src/nam2krig/conversion/drive.py",
                 Path(__file__).resolve().parents[1] / "src/nam2krig/measure/source.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.endswith(("converter", "attempts", "dense_single_cell")):
                    failures.append((path.name, mod))
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.endswith(("converter", "attempts", "dense_single_cell")):
                        failures.append((path.name, alias.name))
    assert failures == []
