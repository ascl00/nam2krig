#!/usr/bin/env python3
"""Adapters from Task 93B stage decisions to the frozen Task 93A contracts.

The 93A contracts module is copied verbatim into ``nam2krig.contracts`` (same
SHA-256 as ``out/research/93/a/contracts.py``).  These pure adapters let the
measurement/selection/drive stages hand typed 93A records to later stages
(E/D) without depending on any research tree at runtime.
"""
from __future__ import annotations


from .. import contracts as a
from ..measure.source import SourceObservationSet
from ..stage_contracts import StageWarning
from .cabinet import RouteDecision
from .drive import DriveInferenceResult
from .operating_point import OperatingPointDecision

STAGE_MAP = {
    "route": "route",
    "measurement": "observations",
    "selection": "operating_point",
    "drive": "decoded_drive",
}


def warning_to_contract(
    warning: StageWarning,
    *,
    stage: str | None = None,
    measured_bins: tuple[int, ...] = (),
    inferred_bins: tuple[int, ...] = (),
    observed_value: float | None = None,
    observed_unit: str | None = None,
    applicable_range: a.ApplicableRange | None = None,
) -> a.Warning:
    """Convert one ordered internal warning into a validated 93A Warning."""
    mapped_stage = stage or STAGE_MAP.get(warning.stage)
    if mapped_stage is None:
        raise ValueError(f"warning stage {warning.stage!r} has no 93A mapping")
    bins = tuple(sorted(set(int(k) for k in warning.bins)))
    if mapped_stage == "decoded_drive" and warning.stage == "drive":
        inferred = tuple(sorted(set(inferred_bins or bins)))
        measured = tuple(sorted(set(measured_bins)))
    else:
        measured = tuple(sorted(set(int(k) for k in measured_bins)))
        inferred = tuple(sorted(set(int(k) for k in inferred_bins)))
    if applicable_range is None:
        description = warning.applicable_range or "k=2..41"
        low = high = None
        unit = None
        if warning.ranges_hz:
            low = float(min(a0 for a0, _ in warning.ranges_hz))
            high = float(max(b0 for _, b0 in warning.ranges_hz))
            unit = "Hz"
        applicable_range = a.ApplicableRange(
            description=description, low=low, high=high, unit=unit, inclusive=True)
    details: list[tuple[str, str]] = []
    if warning.observed:
        details.append(("observed", str(warning.observed)))
    return a.Warning(
        code=warning.code,
        stage=mapped_stage,
        applicable_range=applicable_range,
        action=warning.action or "continue_with_declared_stage_result",
        consequence=warning.consequence or warning.code,
        observed_value=observed_value,
        observed_unit=observed_unit,
        observed_bins=bins,
        measured_bins=measured,
        inferred_bins=inferred,
        details=tuple(details),
    )


def warnings_to_contracts(
    warnings: tuple[StageWarning, ...] | list[StageWarning], *,
    stage: str | None = None,
) -> tuple[a.Warning, ...]:
    out = tuple(warning_to_contract(w, stage=stage) for w in warnings)
    a.validate_warnings_in_order(out)
    return out


def route_to_contract(decision: RouteDecision) -> a.RouteContract:
    """Adapt a selected RouteDecision to 93A RouteContract.

    The 93A RouteContract pins the C80 route to the shipped synthetic C80
    asset digest; explicit flat/preset assets with a different digest are
    outside that contract and are reported as an open integration decision.
    """
    if not decision.selected or decision.route not in ("C80", "Direct"):
        raise a.ContractError(
            f"route decision is not selected (reason={decision.reason!r})")
    route = decision.route
    if route == "C80" and decision.asset_sha256 != a.C80_SHA256:
        raise a.ContractError(
            "93A RouteContract requires the shipped C80 digest for route C80; "
            f"got asset={decision.asset_name!r} sha={decision.asset_sha256!r}")
    warnings = tuple(
        warning_to_contract(w, stage="route") for w in decision.warnings)
    contract = a.RouteContract(
        requested=decision.requested,
        route=route,
        effective_cab_mode="on" if route == "C80" else "off",
        metadata_gear_type=(decision.gear_type if isinstance(decision.gear_type, str)
                            else None),
        metadata_gain=decision.model_gain,
        measured_class=decision.measured_class,
        hf_ratio_db=decision.hf_ratio_db,
        residual_db=decision.residual_db,
        threshold_db=decision.threshold_db,
        override=("amp_cab_metadata_override" if decision.metadata_override else None),
        evidence_codes=tuple(decision.codes),
        asset_name=decision.asset_name if route == "C80" else None,
        asset_sha256=decision.asset_sha256 if route == "C80" else None,
        route_controls=tuple(a.ROUTE_CONTROLS[route]),
        cabinet_banks=(("asset", "asset") if route == "C80"
                       else ("computed_zero", "computed_zero")),
        warnings=warnings,
        reason=None,
    )
    contract.validate()
    return contract


def _retry_protocol_digests(protocols: tuple[str, ...]) -> tuple[str, ...]:
    mapping = {
        "EXT": "4b4b4a460c5022b65c099d069c64bebdfc85d81363f4f1cbfcd42f4b054ffbe2",
        "M2A": "3a992b95f6dda7dc0eee8586bb03028931c5391cdb0e496657eee08c16242852",
    }
    out: list[str] = []
    for protocol in protocols:
        if protocol in mapping:
            out.append(mapping[protocol])
        else:
            # A validated effective protocol digest may already be a hex digest;
            # unknown protocol identifiers are not invented here.
            if len(protocol) == 64 and all(c in "0123456789abcdef" for c in protocol):
                out.append(protocol)
            else:
                raise a.ContractError(f"unknown retry protocol {protocol!r}")
    return tuple(dict.fromkeys(out))


def observations_to_contract(
    observations: SourceObservationSet,
    *,
    nam_sha256: str,
    di_sha256: str = a.DI_SHA256,
    probe_sha256: str = a.PROBE_SHA256,
    clean_useful: bool | None = None,
    swell_knee_dbfs: float | None = None,
    source_power_256_db: tuple[float, ...] | None = None,
    h_nam_256_db: tuple[float | None, ...] | None = None,
    rail: a.RailObservation | None = None,
) -> a.ObservationsContract:
    """Adapt SourceObservationSet to 93A ObservationsContract."""
    protocol = observations.protocol_digest
    if not protocol:
        protocol = "0" * 64
    retry_digests = _retry_protocol_digests(tuple(observations.retries.protocols))
    values = tuple(None if p.knee_dbfs is None else float(p.knee_dbfs)
                   for p in observations.points)
    statuses = tuple(str(p.status) for p in observations.points)
    reasons = tuple(p.reason for p in observations.points)
    valid_mask = tuple(bool(p.ok) for p in observations.points)
    # Attempt evidence is distinct from validity: attempted-but-invalid
    # probes remain measured, while explicitly skipped probes are not.
    measured_mask = observations.attempted_mask
    warnings = tuple(
        warning_to_contract(w, stage="observations") for w in observations.warnings)
    contract = a.ObservationsContract(
        nam_sha256=nam_sha256,
        di_sha256=di_sha256,
        probe_sha256=probe_sha256,
        nam_native_rate_hz=int(observations.native_rate_hz),
        kemper_rate_hz=int(observations.kemper_rate_hz),
        bin_hz=float(observations.bin_hz),
        protocol_digest=protocol,
        retry_protocol_digests=retry_digests,
        knee_bins=tuple(int(k) for k in observations.knee_bins),
        knee_values_dbfs=values,
        knee_statuses=statuses,
        knee_reasons=reasons,
        knee_valid_mask=valid_mask,
        knee_measured_mask=measured_mask,
        source_power_256_db=source_power_256_db,
        h_nam_256_db=h_nam_256_db,
        rail=rail,
        swell_knee_dbfs=swell_knee_dbfs,
        clean_useful=clean_useful,
        warnings=warnings,
        reason=None,
    )
    contract.validate()
    return contract


def operating_point_to_contract(
    decision: OperatingPointDecision,
    *,
    inferred_bins: tuple[int, ...] = (),
    law_version: str = "task85c-single-cell-law/v1",
    support_status: str = "supported",
) -> a.OperatingPointContract:
    """Adapt a selected OperatingPointDecision to 93A OperatingPointContract."""
    if not decision.selected or decision.E is None or decision.route not in ("C80", "Direct"):
        raise a.ContractError(
            f"operating point is not selected (reason={decision.reason!r})")
    valid_bins = tuple(sorted(int(k) for k in decision.valid_bins))
    inferred = tuple(sorted(set(int(k) for k in inferred_bins)))
    overlap = set(valid_bins) & set(inferred)
    if overlap:
        raise a.ContractError(
            f"inferred_bins overlap measured valid bins: {sorted(overlap)}")
    knots = tuple(sorted(set(int(g) for g in decision.complete_knots)))
    if not knots and decision.bracket_low is not None and decision.bracket_high is not None:
        knots = tuple(sorted({int(decision.bracket_low), int(decision.bracket_high)}))
    if not knots:
        # The contract requires a non-empty knots_used tuple; an exact or
        # interpolated selection always has bracket endpoints, otherwise the
        # decision is malformed for this contract.
        raise a.ContractError("operating point carries no knot/bracket endpoints")
    bracket = None
    if (decision.bracket_low is not None and decision.bracket_high is not None
            and decision.bracket_weight is not None):
        bracket = (int(decision.bracket_low), int(decision.bracket_high),
                   float(decision.bracket_weight))
    measured_bins = tuple(int(k) for k in valid_bins)
    warnings = tuple(
        warning_to_contract(w, stage="operating_point",
                            measured_bins=measured_bins, inferred_bins=inferred)
        for w in decision.warnings)
    contract = a.OperatingPointContract(
        route=decision.route,
        effective_gain_E=int(decision.E),
        written_gain=int(decision.written_gain),
        ds=int(decision.ds),
        definition=int(decision.definition),
        amp_volume=a.FIXED_AMP_VOLUME,
        rig_volume=a.FIXED_RIG_VOLUME,
        gate=a.SHIPPED_GATE_PLAYBACK,
        unit_1408_0=a.UNIT_1408_0_EXPECTED,
        route_controls=tuple(a.ROUTE_CONTROLS[decision.route]),
        law_version=law_version,
        evidence_tier=str(decision.tier),
        evidence_mask=tuple(bool(v) for v in decision.mask),
        valid_bins=valid_bins,
        inferred_bins=inferred,
        knots_used=knots,
        bracket=bracket,
        rms_db=decision.rms_db,
        max_abs_db=decision.max_abs_db,
        tie_break="round(RMS,12) asc, round(max_abs,12) asc, lower Gain asc",
        support_status=support_status,
        warnings=warnings,
        reason=None,
    )
    contract.validate()
    return contract


def operating_point_refusal(decision: OperatingPointDecision) -> a.RefusalReason:
    """Adapt a refused OperatingPointDecision to a specific 93A refusal."""
    if decision.selected or not decision.reason:
        raise a.ContractError("operating point refusal requires a refused decision")
    missing = tuple(int(k) for k in decision.invalid_bins)
    applicable = None
    if decision.band_support:
        present = [b for b in decision.band_support if b.present]
        if present:
            applicable = a.ApplicableRange(
                description="measured reliable source knee support k=2..41",
                low=min(b.hz_low for b in present),
                high=max(b.hz_high for b in present),
                unit="Hz",
                inclusive=True)
        else:
            applicable = a.ApplicableRange(
                description="measured reliable source knee support k=2..41 (none present)",
                low=172.265625, high=3530.2734375, unit="Hz", inclusive=True)
    refusal = a.RefusalReason(
        code=decision.reason,
        stage="operating_point",
        reason=(decision.impossibility or decision.reason),
        observed_value=float(decision.evidence_count),
        observed_unit="reliable_bins",
        observed_bins=tuple(sorted(missing)),
        applicable_range=applicable,
    )
    refusal.validate()
    return refusal


def drive_to_contract(
    drive: DriveInferenceResult,
    *,
    decoded_256_db: tuple[float, ...],
    block_sha256: str,
    quant_rms_db_vs_request: float | None = None,
    max_request_decode_error_db: float | None = None,
) -> a.DecodedDriveContract:
    """Adapt a supported DriveInferenceResult + shipping decode to 93A contract."""
    if not drive.supported or drive.requested_drive_db is None:
        raise a.ContractError(f"drive inference is not supported (reason={drive.reason!r})")
    if drive.route not in ("C80", "Direct") or drive.E is None:
        raise a.ContractError("drive inference lacks route/effective gain")
    measured = tuple(int(k) for k, v in zip(range(2, 42), drive.measured_mask) if v)
    inferred = tuple(int(k) for k, v in zip(range(2, 42), drive.inferred_mask) if v)
    warnings = tuple(
        warning_to_contract(w, stage="decoded_drive", measured_bins=measured,
                            inferred_bins=inferred)
        for w in drive.warnings)
    contract = a.DecodedDriveContract(
        route=drive.route,
        effective_gain_E=int(drive.E),
        requested_256_db=tuple(float(v) for v in drive.requested_drive_db),
        decoded_256_db=tuple(float(v) for v in decoded_256_db),
        requested_sha256=a.sha256_compact_json(drive.requested_drive_db),
        decoded_sha256=a.sha256_compact_json(decoded_256_db),
        block_sha256=block_sha256,
        valid_mask=tuple(bool(v) for v in drive.source_valid_mask),
        measured_bins=measured,
        inferred_bins=inferred,
        quant_rms_db_vs_request=quant_rms_db_vs_request,
        max_request_decode_error_db=max_request_decode_error_db,
        warnings=warnings,
        reason=None,
    )
    contract.validate()
    return contract


__all__ = [
    "STAGE_MAP", "warning_to_contract", "warnings_to_contracts",
    "route_to_contract", "observations_to_contract",
    "operating_point_to_contract", "operating_point_refusal",
    "drive_to_contract",
]
