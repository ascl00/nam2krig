"""Task 93A frozen-contract adoption for Task 93B stage records."""
from __future__ import annotations

from pathlib import Path

import pytest

from nam2krig import contracts as a
from nam2krig.conversion import operating_point as ds
from nam2krig.conversion import contract_adapter as ca
from nam2krig.conversion.cabinet import (
    RouteRequest, SourceRouteEvidence, resolve_route,
)
from nam2krig.conversion.drive import build_drive_with_inferred_corrections
from nam2krig.conversion.operating_point import (
    resolve_operating_point,
)
from nam2krig.dense_types import KNEE_BINS
from nam2krig.measure.source import (
    KNEE_HZ, observations_from_records,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
SRC = "a" * 64
CORE = "b" * 64


def _grid():
    knots = []
    for gain in (6000, 8000, 10000, 12000, 13500):
        vals = tuple(-30.0 - 0.001 * (gain - 6000) - 0.01 * k for k in KNEE_BINS)
        knots.append(ds.NeutralKnot(gain=gain, values=vals))
    return ds.NeutralGrid(route="C80", ds=8192, definition=8192,
                          grid_version=ds.ROUTE_GRID_SPECS["C80"]["grid_version"],
                          knots=tuple(knots))


def _records(*, missing=(), values=None):
    values = values or {k: -32.0 - 0.01 * k for k in KNEE_BINS}
    out = []
    for k in KNEE_BINS:
        if k in missing:
            out.append({"k": k, "hz": KNEE_HZ[k], "status": "unavailable",
                        "knee_dbfs": None, "reason": "multiple_knee_slope_crossings"})
        else:
            out.append({"k": k, "hz": KNEE_HZ[k], "status": "ok",
                        "knee_dbfs": values[k], "reason": None})
    return out


def _obs(*, missing=(), values=None):
    return observations_from_records(
        _records(missing=missing, values=values), source_digest=SRC,
        core_digest=CORE, protocol_digest=PROTOCOL)


def test_copied_contracts_module_is_frozen_93a_interface():
    assert a.CONTRACT_VERSION == "93a-stage-contracts/1"
    assert a.FIXED_DEFINITION == 8192
    assert a.ROUTE_CONTROLS == {"C80": (1, 1, 1), "Direct": (1, 1, 0)}
    # No research-tree imports in the runtime copy.
    source = (ROOT / "src/nam2krig/contracts.py").read_text()
    assert "out/research" not in source
    assert "import nam2krig" not in source


def test_route_and_observations_adapter_validate_and_roundtrip():
    ev = SourceRouteEvidence(metadata_gain=0.811801, gear_type="amp_cab",
                             hf_ratio_db=-11.098, hf_reason=None,
                             measurement_valid=True)
    route = resolve_route(RouteRequest(), ev)
    contract = ca.route_to_contract(route)
    assert contract.route == "C80" and contract.effective_cab_mode == "on"
    assert contract.evidence_codes == route.codes
    assert contract.override == "amp_cab_metadata_override"
    assert contract.metadata_gain == 0.811801
    assert contract.asset_sha256 == a.C80_SHA256
    roundtrip = a.contract_from_dict(a.to_dict(contract))
    assert a.to_dict(roundtrip) == a.to_dict(contract)

    obs = _obs(missing=(5, 6, 7, 8, 9, 10, 33))
    oc = ca.observations_to_contract(obs, nam_sha256="c" * 64)
    assert oc.nam_native_rate_hz == 48000 and oc.kemper_rate_hz == 44100
    assert oc.knee_bins == tuple(KNEE_BINS)
    assert oc.valid_bins == tuple(k for k in KNEE_BINS if k not in (5, 6, 7, 8, 9, 10, 33))
    assert oc.invalid_bins == (5, 6, 7, 8, 9, 10, 33)
    roundtrip = a.contract_from_dict(a.to_dict(oc))
    assert a.to_dict(roundtrip) == a.to_dict(oc)


def test_explicit_flat_route_is_documented_outside_frozen_route_contract():
    flat = resolve_route(RouteRequest(cab="flat"), SourceRouteEvidence())
    assert flat.selected and flat.route == "C80"
    with pytest.raises(a.ContractError, match="shipped C80 digest"):
        ca.route_to_contract(flat)


def test_operating_point_adapter_complete_and_partial_with_order():
    grid = _grid()
    complete = resolve_operating_point(_obs(), grid)
    assert complete.selected
    opc = ca.operating_point_to_contract(complete)
    assert opc.effective_gain_E == complete.E
    assert opc.written_gain == complete.written_gain
    assert opc.ds == complete.ds
    assert opc.definition == 8192
    assert opc.route_controls == (1, 1, 1)
    assert opc.evidence_tier == "complete"
    assert opc.warnings == ()
    roundtrip = a.contract_from_dict(a.to_dict(opc))
    assert a.to_dict(roundtrip) == a.to_dict(opc)

    partial = resolve_operating_point(_obs(missing=(5, 6, 7, 8, 9, 10, 33)), grid)
    assert partial.selected and partial.tier == "partial"
    missing = tuple(partial.invalid_bins)
    popc = ca.operating_point_to_contract(partial, inferred_bins=missing)
    assert popc.evidence_tier == "partial"
    assert popc.evidence_mask == partial.mask
    assert popc.valid_bins == partial.valid_bins
    assert popc.inferred_bins == missing
    codes = [w.code for w in popc.warnings]
    assert "partial_knee_evidence_selected" in codes
    # Multiple warnings keep their emission order.
    assert codes == [w.code for w in partial.warnings]
    assert all(w.stage == "operating_point" for w in popc.warnings)


def test_refusal_adapter_has_specific_stage_and_bins():
    grid = _grid()
    absent = resolve_operating_point(
        _obs(missing=tuple(KNEE_BINS)), grid)
    assert absent.status == "refused"
    refusal = ca.operating_point_refusal(absent)
    assert refusal.stage == "operating_point"
    assert refusal.code == absent.reason
    assert refusal.observed_bins == tuple(KNEE_BINS)
    assert refusal.reason and "missing knee" in refusal.reason
    assert refusal.applicable_range is not None
    with pytest.raises(a.ContractError):
        ca.operating_point_refusal(resolve_operating_point(_obs(), grid))


def test_drive_adapter_preserves_warning_order_and_masks():
    neutral = tuple(-25.0 - 0.2 * k for k in KNEE_BINS)
    missing = (5, 6, 7, 8, 9, 10, 33)
    obs = _obs(missing=missing, values={k: -30.0 - 0.1 * k for k in KNEE_BINS})
    drive = build_drive_with_inferred_corrections(obs, neutral, route="C80", E=12025)
    assert drive.supported
    # Synthetic decode equal to requested satisfies the contract's stock-zero
    # and hash invariants for this pure adapter test.
    decoded = tuple(float(v) for v in drive.requested_drive_db)
    block = "d" * 64
    dc = ca.drive_to_contract(
        drive, decoded_256_db=decoded, block_sha256=block,
        quant_rms_db_vs_request=0.0, max_request_decode_error_db=0.0)
    assert dc.route == "C80" and dc.effective_gain_E == 12025
    assert dc.requested_sha256 == a.sha256_compact_json(drive.requested_drive_db)
    assert dc.decoded_sha256 == dc.requested_sha256
    assert dc.projection_written_back_as_requested is False
    assert dc.measured_bins == tuple(k for k in KNEE_BINS if k not in missing)
    assert dc.inferred_bins == missing
    assert [w.code for w in dc.warnings] == [w.code for w in drive.warnings]
    assert all(w.stage == "decoded_drive" for w in dc.warnings)
    assert dc.warnings[0].inferred_bins == missing
    roundtrip = a.contract_from_dict(a.to_dict(dc))
    assert a.to_dict(roundtrip) == a.to_dict(dc)


def test_observation_attempt_and_valid_masks_and_serialization():
    missing = (5, 6, 7, 8, 9, 10, 33)
    obs = _obs(missing=missing)
    contract = ca.observations_to_contract(obs, nam_sha256="c" * 64)
    # All 40 probes were attempted; only 33 produced usable knees.
    assert contract.knee_measured_mask == (True,) * len(KNEE_BINS)
    assert sum(contract.knee_valid_mask) == 33
    assert tuple(k for k, valid in zip(KNEE_BINS, contract.knee_valid_mask)
                 if not valid) == missing
    roundtrip = a.contract_from_dict(a.to_dict(contract))
    assert a.to_dict(roundtrip) == a.to_dict(contract)

    neutral = tuple(-25.0 - 0.2 * k for k in KNEE_BINS)
    drive = build_drive_with_inferred_corrections(obs, neutral, route="C80", E=12025)
    assert drive.supported
    assert sum(drive.measured_mask) == 33
    assert tuple(k for k, inferred in zip(KNEE_BINS, drive.inferred_mask)
                 if inferred) == missing
    decoded = tuple(float(v) for v in drive.requested_drive_db)
    drive_contract = ca.drive_to_contract(
        drive, decoded_256_db=decoded, block_sha256="d" * 64,
        quant_rms_db_vs_request=0.0, max_request_decode_error_db=0.0)
    assert drive_contract.measured_bins == tuple(
        k for k in KNEE_BINS if k not in missing)
    assert drive_contract.inferred_bins == missing


def test_observation_zero_skip_and_attempt_serialization():
    records = _records()
    records[0]["knee_dbfs"] = 0.0
    zero_obs = observations_from_records(
        records, source_digest=SRC, core_digest=CORE, protocol_digest=PROTOCOL)
    zero_contract = ca.observations_to_contract(zero_obs, nam_sha256="c" * 64)
    assert zero_contract.knee_measured_mask[0] is True
    assert zero_contract.knee_valid_mask[0] is True
    assert zero_contract.knee_values_dbfs[0] == 0.0

    records[0].update(status="skipped", knee_dbfs=None, reason="probe_skipped")
    skipped_obs = observations_from_records(
        records, source_digest=SRC, core_digest=CORE, protocol_digest=PROTOCOL)
    assert skipped_obs.attempted_mask[0] is False
    assert skipped_obs.effective_mask[0] is False
    skipped_contract = ca.observations_to_contract(skipped_obs, nam_sha256="c" * 64)
    assert skipped_contract.knee_measured_mask[0] is False
    assert skipped_contract.knee_valid_mask[0] is False
    assert skipped_contract.skipped_bins == (2,)
    roundtrip = a.contract_from_dict(a.to_dict(skipped_contract))
    assert a.to_dict(roundtrip) == a.to_dict(skipped_contract)
    assert skipped_obs.to_dict()["attempted_mask"][0] is False
    assert skipped_obs.to_dict()["points"][0]["attempted"] is False


def test_warning_conversion_keeps_all_required_fields():
    ev = SourceRouteEvidence(metadata_gain=0.8, gear_type="amp_cab",
                             hf_ratio_db=-11.0, measurement_valid=False)
    route = resolve_route(RouteRequest(), ev)
    assert route.warnings and route.warnings[0].code == "cabinet_classification_unavailable"
    warning = ca.warning_to_contract(route.warnings[0], stage="route")
    warning.validate()
    assert warning.code == route.warnings[0].code
    assert warning.stage == "route"
    assert warning.applicable_range.description
    assert warning.action and warning.consequence
    assert warning.observed_bins == ()
