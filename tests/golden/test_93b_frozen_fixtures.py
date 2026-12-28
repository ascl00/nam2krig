"""Optional frozen-fixture reproduction checks for the real named captures.

The compact fixture JSON is a private research artifact (gitignored under
``out/research/93/b/``), not a committed test input.  These tests run when the
fixture file is available (set ``NAM2KRIG_93B_FIXTURES`` or use the main checkout
research directory) and skip cleanly in a fixture-free install.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from nam2krig import dense_asset_v2 as v2
from nam2krig.conversion.cabinet import (
    RouteRequest, SourceRouteEvidence, resolve_route,
)
from nam2krig.conversion.drive import build_drive_with_inferred_corrections
from nam2krig.conversion import protection as dc
from nam2krig.conversion.operating_point import (
    CleanEvidence, neutral_grid_from_v2, operating_limits_from_v2,
    resolve_operating_point,
)
from nam2krig.dense_types import KNEE_BINS, TAPER_BINS
from nam2krig.measure.source import (
    SourceObservationError, observations_from_records,
)

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "src/nam2krig/calibration/assets" / "dense_drive_v2.json"
ASSET_SHA = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"
DEFAULT_FIXTURES = ROOT / "out" / "research" / "93" / "b" / "fixtures" / "fixtures93b.json"


def _fixture_path() -> Path | None:
    raw = os.environ.get("NAM2KRIG_93B_FIXTURES")
    path = Path(raw) if raw else DEFAULT_FIXTURES
    return path if path.is_file() else None


@pytest.fixture(scope="module")
def frozen():
    path = _fixture_path()
    if path is None:
        pytest.skip("93B private frozen fixtures not available")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    cal = v2.load_dense_v2(ASSET, ASSET_SHA)
    return manifest, cal


def _obs(fixture):
    m = fixture["measurement"]
    return observations_from_records(
        m["points"], original_points=m.get("original_points"),
        source_digest=m.get("source_digest") or "",
        core_digest=m.get("core_digest") or "",
        protocol_digest=m.get("protocol_digest") or "",
        original_protocol_digest=m.get("original_protocol_digest"),
        retry_applied=bool(m.get("retry_applied")),
        retry_attempted=bool(m.get("retry_attempted")),
        retry_protocols=tuple(m.get("retry_protocols") or ()),
        retry_recovered_bins=tuple(m.get("retry_recovered_bins") or ()))


def test_frozen_named_captures_route_and_controls_reproduce(frozen):
    manifest, cal = frozen
    by_name = {f["name"]: f for f in manifest["fixtures"]}
    for required in ("partial_c80_diezel_ced9edf0", "partial_c80_tweed_b9d3966a",
                     "partial_c80_windsor_59b0ad00"):
        assert required in by_name
    for fixture in manifest["fixtures"]:
        ev_raw = fixture["route_evidence"]
        evidence = SourceRouteEvidence(
            metadata_gain=ev_raw.get("metadata_gain"),
            gear_type=ev_raw.get("gear_type"),
            hf_ratio_db=ev_raw.get("hf_ratio_db"),
            hf_reason=ev_raw.get("hf_reason"),
            measurement_valid=bool(ev_raw.get("measurement_valid", True)))
        route = resolve_route(RouteRequest(), evidence)
        assert route.route == fixture["route_expected"], fixture["name"]
        assert list(route.codes) == list(fixture["expected_codes"]), fixture["name"]
        if fixture["expected_status"] == "error":
            with pytest.raises(SourceObservationError,
                               match=fixture["expected_error"]):
                _obs(fixture)
            continue
        obs = _obs(fixture)
        grid = neutral_grid_from_v2(cal, fixture["route_expected"])
        limits = operating_limits_from_v2(cal, fixture["route_expected"])
        clean = (CleanEvidence(positive=True, source="frozen_fixture")
                 if fixture.get("clean_evidence_positive") else None)
        op = resolve_operating_point(obs, grid, limits=limits, clean_evidence=clean)
        if fixture["expected_status"] == "selected":
            assert op.selected, (fixture["name"], op.reason, op.impossibility)
            assert op.definition == 8192
            assert op.written_gain == op.law.written_gain
            assert op.ds == op.law.ds
            if fixture.get("expected_E") is not None:
                assert (op.E, op.written_gain, op.ds, op.definition) == (
                    fixture["expected_E"], fixture["expected_written_gain"],
                    fixture["expected_ds"], fixture["expected_definition"]
                ), fixture["name"]
            knees = v2.predict_knees_v2(cal, fixture["route_expected"], int(op.E))
            assert knees.status == "supported"
            drive = build_drive_with_inferred_corrections(
                obs, tuple(float(v) for v in knees.values),
                route=fixture["route_expected"], E=int(op.E))
            assert drive.supported, fixture["name"]
            assert drive.measured_mask == obs.effective_mask
            assert drive.inferred_mask == tuple(not v for v in obs.effective_mask)
            for i, _k in enumerate(KNEE_BINS):
                if obs.points[i].ok:
                    expected = float(knees.values[i]) - float(obs.points[i].knee_dbfs)
                    assert drive.measured_corrections_db[i] == expected
                    assert drive.drive_bins_db[i] == expected
            top = drive.drive_bins_db[-1]
            for i, k in enumerate(TAPER_BINS):
                expected = top * (1.0 + math.cos(math.pi * (k - 41) / 7.0)) / 2.0
                assert drive.taper_db[i] == expected
        else:
            assert op.status == "refused", fixture["name"]
            assert op.reason == fixture["expected_reason"], fixture["name"]
            assert op.reasons and op.mask == obs.effective_mask
            if op.tier != "complete":
                assert op.impossibility
            assert op.written_gain is None and op.ds is None
            if op.tier != "complete":
                assert op.E is None
            else:
                # Complete-evidence refusals retain the selected E for traceability.
                assert op.E is not None and op.law is not None


def test_diezel_tweed_windsor_keep_masks_and_unresolved_onsets_visible(frozen):
    manifest, cal = frozen
    by_name = {f["name"]: f for f in manifest["fixtures"]}

    diezel = by_name["partial_c80_diezel_ced9edf0"]
    obs = _obs(diezel)
    assert obs.valid_bins and len(obs.valid_bins) == 33
    assert set(obs.invalid_bins) == {5, 6, 7, 8, 9, 10, 33}
    assert all(r == "marker_drift_exceeded" for k, r in obs.invalid_reasons)
    op = resolve_operating_point(obs, neutral_grid_from_v2(cal, "C80"),
                                 limits=operating_limits_from_v2(cal, "C80"))
    assert (op.E, op.written_gain, op.ds, op.definition) == (12025, 12000, 8275, 8192)
    knees = v2.predict_knees_v2(cal, "C80", op.E)
    drive = build_drive_with_inferred_corrections(
        obs, tuple(float(v) for v in knees.values), route="C80", E=op.E)
    assert drive.supported
    assert [k for k, v in zip(KNEE_BINS, drive.inferred_mask) if v] == [
        5, 6, 7, 8, 9, 10, 33]
    assert drive.unresolved_onset_bins == ()
    assert {w.code for w in drive.warnings} == {"drive_corrections_interpolated"}

    for name, k, expected in (
        ("partial_c80_tweed_b9d3966a", 32, (6000, 6000, 8192, 8192)),
        ("partial_c80_windsor_59b0ad00", 39, (11675, 11675, 8192, 8192)),
    ):
        fixture = by_name[name]
        obs = _obs(fixture)
        assert len(obs.valid_bins) == 39 and obs.invalid_bins == (k,)
        assert dict(obs.invalid_reasons)[k] == "multiple_knee_slope_crossings"
        assert obs.unresolved_onset_bins == (k,)
        op = resolve_operating_point(obs, neutral_grid_from_v2(cal, "C80"),
                                     limits=operating_limits_from_v2(cal, "C80"))
        assert (op.E, op.written_gain, op.ds, op.definition) == expected
        assert any(w.code == "unresolved_onset_evidence" and w.bins == (k,)
                   for w in op.warnings)
        knees = v2.predict_knees_v2(cal, "C80", op.E)
        drive = build_drive_with_inferred_corrections(
            obs, tuple(float(v) for v in knees.values), route="C80", E=op.E)
        assert drive.supported
        assert drive.unresolved_onset_bins == (k,)
        assert drive.inferred_mask[KNEE_BINS.index(k)] is True
        assert drive.measured_mask[KNEE_BINS.index(k)] is False
        assert any(w.code == "unresolved_onset_used_for_interpolation" and w.bins == (k,)
                   for w in drive.warnings)


def test_frozen_retry_fixture_keeps_original_reason_and_effective_curve(frozen):
    manifest, cal = frozen
    fixture = next(f for f in manifest["fixtures"]
                   if f["name"] == "complete_c80_1c7cab2c")
    assert fixture["measurement"]["retry_applied"] is True
    obs = _obs(fixture)
    assert obs.retries.applied is True and obs.retries.recovered_bins == (7,)
    assert obs.retries.protocols == ("EXT",)
    assert obs.original_points[KNEE_BINS.index(7)].reason == "window_not_settled"
    assert obs.original_points[KNEE_BINS.index(7)].ok is False
    assert obs.points[KNEE_BINS.index(7)].retry_protocol == "EXT"
    assert obs.points[KNEE_BINS.index(7)].origin == "retry"
    op = resolve_operating_point(obs, neutral_grid_from_v2(cal, "C80"),
                                 limits=operating_limits_from_v2(cal, "C80"))
    assert op.selected and op.conditioning.retry_recovered_bins == (7,)
    assert (op.E, op.written_gain, op.ds, op.definition) == (13500, 12000, 13174, 8192)


def test_frozen_fixtures_adapt_to_93a_contracts_and_shipping_decode(frozen):
    manifest, cal = frozen
    from nam2krig.conversion import contract_adapter as CA

    for fixture in manifest["fixtures"]:
        if fixture["expected_status"] == "error":
            continue
        ev_raw = fixture["route_evidence"]
        route = resolve_route(RouteRequest(), SourceRouteEvidence(
            metadata_gain=ev_raw.get("metadata_gain"),
            gear_type=ev_raw.get("gear_type"),
            hf_ratio_db=ev_raw.get("hf_ratio_db"),
            hf_reason=ev_raw.get("hf_reason"),
            measurement_valid=bool(ev_raw.get("measurement_valid", True))))
        route_contract = CA.route_to_contract(route)
        assert route_contract.route == fixture["route_expected"]
        obs = _obs(fixture)
        obs_contract = CA.observations_to_contract(
            obs, nam_sha256=fixture.get("nam_sha256") or "0" * 64,
            clean_useful=bool(fixture.get("clean_evidence_positive")))
        assert obs_contract.nam_native_rate_hz == 48000
        assert obs_contract.kemper_rate_hz == 44100
        op = resolve_operating_point(
            obs, neutral_grid_from_v2(cal, fixture["route_expected"]),
            limits=operating_limits_from_v2(cal, fixture["route_expected"]),
            clean_evidence=(CleanEvidence(positive=True, source="frozen_fixture")
                            if fixture.get("clean_evidence_positive") else None))
        if op.selected:
            knees = v2.predict_knees_v2(cal, fixture["route_expected"], int(op.E))
            drive = build_drive_with_inferred_corrections(
                obs, tuple(float(v) for v in knees.values),
                route=fixture["route_expected"], E=int(op.E))
            inferred = tuple(k for k, flag in zip(KNEE_BINS, drive.inferred_mask) if flag)
            op_contract = CA.operating_point_to_contract(op, inferred_bins=inferred)
            assert op_contract.effective_gain_E == op.E
            assert op_contract.definition == 8192
            assert [w.code for w in op_contract.warnings] == [
                w.code for w in op.warnings]
            assert a_roundtrip(op_contract)
            enc = dc.encode_drive_bank(list(drive.requested_drive_db))
            assert enc is not None
            drive_contract = CA.drive_to_contract(
                drive,
                decoded_256_db=tuple(float(v) for v in enc["decoded_db"]),
                block_sha256=__import__("hashlib").sha256(enc["block"]).hexdigest(),
                quant_rms_db_vs_request=float(
                    enc["check"]["bins"]["rms_db_vs_request"]),
                max_request_decode_error_db=float(enc["max_request_decode_error_db"]))
            assert drive_contract.measured_bins == tuple(
                k for k, flag in zip(KNEE_BINS, drive.measured_mask) if flag)
            assert drive_contract.inferred_bins == inferred
            assert drive_contract.projection_written_back_as_requested is False
            assert [w.code for w in drive_contract.warnings] == [
                w.code for w in drive.warnings]
            assert a_roundtrip(drive_contract)
        else:
            refusal = CA.operating_point_refusal(op)
            assert refusal.code == op.reason
            assert refusal.stage == "operating_point"


def a_roundtrip(record):
    from nam2krig import contracts as A

    return A.to_dict(A.contract_from_dict(A.to_dict(record))) == A.to_dict(record)
