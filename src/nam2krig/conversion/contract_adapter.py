#!/usr/bin/env python3
"""Adapters from Task 93B stage decisions to the frozen Task 93A contracts.

The 93A contracts module is copied verbatim into ``nam2krig.contracts`` (same
SHA-256 as ``out/research/93/a/contracts.py``).  These pure adapters let the
measurement/selection/drive stages hand typed 93A records to later stages
(E/D) without depending on any research tree at runtime.
"""
from __future__ import annotations

from .record import CompositionOutcome, compose
from .contracts import (
    CompositionInputs, DriveContract, ExplicitRequest, ModelContract,
    OperatingPointContract, PredictionContract, RailObservation, RigAssets,
    RigMetadata, RouteContract,
)
from .errors import CompositionRefusal
from .warnings import coerce_warning

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


from .. import contracts as a
from ..dense_types import KNEE_BINS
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


# --------------------------------------------------------------------------- rail evidence adapter
def rail_observation_from_check(rail: Mapping[str, Any], *, strict: bool) -> a.RailObservation:
    railed = bool(rail.get("railed", False))
    if railed and strict:
        status = "refused"
    elif railed:
        status = "warning"
    else:
        status = "ok"
    warning = None
    if railed:
        warning = (
            "at this stimulus drive the model's output does not respond to input level — it "
            "is railed; a linear record cannot be its transfer function, so expect a poor "
            "transfer")
    return a.RailObservation(
        railed=railed,
        delta_db=float(rail["delta_db"]),
        slope_db_per_db=(None if rail.get("slope_db_per_db") is None
                         else float(rail["slope_db_per_db"])),
        drop_db=float(rail["drop_db"]),
        level_db=(None if rail.get("level_db") is None else float(rail["level_db"])),
        threshold_db=float(rail["threshold_db"]),
        status=status,
        warning=warning,
    )


# --------------------------------------------------------------------------- stage contract consistency check
def verify_stage_consistency(*, route_contract: a.RouteContract,
                              observations_contract: a.ObservationsContract,
                              op_contract: a.OperatingPointContract,
                              drive_contract: a.DecodedDriveContract,
                              pred_contract: a.PredictedResponseContract,
                              prediction: Any, predictor_asset: Any,
                              op_decision: Any, di_sha: str,
                              decoded_drive: Sequence[float],
                              requested_drive: Sequence[float]) -> None:
    route = route_contract.route
    if not (op_contract.route == route and drive_contract.route == route
            and pred_contract.requested_route == route
            and pred_contract.evaluated_route == route):
        raise a.ContractError("stage contracts disagree on the physical route")
    E = int(op_contract.effective_gain_E)
    if not (int(drive_contract.effective_gain_E) == E
            and int(pred_contract.requested_effective_gain_E) == E
            and int(prediction.requested_coordinates.effective_gain) == E):
        raise a.ContractError("stage contracts disagree on the effective Gain E")
    req_coords = prediction.requested_coordinates
    if (int(req_coords.written_gain) != int(op_contract.written_gain)
            or int(req_coords.ds) != int(op_contract.ds)
            or int(req_coords.definition) != int(op_contract.definition)):
        raise a.ContractError("prediction requested controls disagree with the operating point")
    if tuple(float(v) for v in prediction.requested_drive_db) != tuple(
            float(v) for v in requested_drive):
        raise a.ContractError("prediction did not preserve the requested drive")
    if tuple(float(v) for v in prediction.decoded_drive_db) != tuple(
            float(v) for v in decoded_drive):
        raise a.ContractError("prediction did not preserve the decoded drive")
    if tuple(float(v) for v in drive_contract.requested_256_db) != tuple(
            float(v) for v in requested_drive):
        raise a.ContractError("decoded drive contract requested vector mismatch")
    if tuple(float(v) for v in drive_contract.decoded_256_db) != tuple(
            float(v) for v in decoded_drive):
        raise a.ContractError("decoded drive contract decoded vector mismatch")
    if op_contract.definition != 8192 or op_contract.gate != 10100:
        raise a.ContractError("operating point fixed controls mismatch")
    if route_contract.route_controls != op_contract.route_controls:
        raise a.ContractError("route controls disagree between route and operating point")
    if observations_contract.nam_sha256 != observations_contract.nam_sha256.lower():
        raise a.ContractError("model digest is not canonical")
    if observations_contract.di_sha256 != di_sha \
            or observations_contract.di_sha256 != a.DI_SHA256:
        raise a.ContractError("observation DI identity mismatch")
    if predictor_asset.protocol.stimulus_sha256 != observations_contract.di_sha256:
        raise a.ContractError("predictor protocol stimulus disagrees with observations DI")
    if pred_contract.protocol_sha256 != predictor_asset.protocol.sha256:
        raise a.ContractError("predicted response protocol digest mismatch")
    if drive_contract.measured_bins != tuple(
            k for k, flag in zip(KNEE_BINS, op_decision.mask) if flag):
        raise a.ContractError("drive measured bins disagree with operating-point evidence mask")
    if pred_contract.neutral_base_256_db is None or pred_contract.predicted_delta_256_db is None:
        raise a.ContractError("predicted response contract lacks base/delta arrays")


# --------------------------------------------------------------------------- outcome adapter




# --------------------------------------------------------------------------- frozen 93A contract composition adapter


def _validate(contract: Any, label: str) -> Any:
    try:
        a.validate_contract(contract)
    except (a.ContractError, ValueError, TypeError) as exc:
        raise CompositionRefusal(
            "invalid_contract", stage="outcome",
            detail=f"{label} contract failed validation", cause=str(exc)) from exc
    return contract


def compose_a_contracts(
    *,
    route: a.RouteContract,
    operating_point: a.OperatingPointContract,
    decoded_drive: a.DecodedDriveContract,
    predicted_response: a.PredictedResponseContract,
    target_spectrum_db: Sequence[float] | None,
    out_path: str | Path,
    observations: a.ObservationsContract | None = None,
    model: ModelContract | None = None,
    warnings: Sequence[a.Warning] | None = None,
    rail: RailObservation | None = None,
    explicit_request: ExplicitRequest | None = None,
    metadata: RigMetadata | None = None,
    assets: RigAssets | None = None,
    applied_operations: tuple[str, ...] = (),
    work_dir: str | Path | None = None,
) -> CompositionOutcome:
    """Compose a rig from the frozen 93A route/operating-point/drive/prediction contracts."""
    _validate(route, "route")
    _validate(operating_point, "operating_point")
    _validate(decoded_drive, "decoded_drive")
    _validate(predicted_response, "predicted_response")
    if observations is not None:
        _validate(observations, "observations")

    # Model identity/rate from observations when supplied, else explicit model.
    if observations is not None:
        model_contract = ModelContract(
            model_sha256=observations.nam_sha256,
            valid=True,
            model_rate_hz=observations.nam_native_rate_hz,
            grid_rate_hz=observations.kemper_rate_hz,
        )
        if model is not None and model.model_sha256 is not None \
                and str(model.model_sha256).lower() != observations.nam_sha256.lower():
            raise CompositionRefusal(
                "invalid_model", stage="outcome",
                detail="model contract source digest disagrees with the observations contract")
    elif model is not None:
        model_contract = model
    else:
        raise CompositionRefusal(
            "invalid_model", stage="outcome",
            detail="a model contract or observations contract is required for model identity/rate")

    # Physical route consistency across the four stage contracts.
    route_name = route.route
    if operating_point.route != route_name:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="operating-point route disagrees with the resolved physical route")
    if decoded_drive.route != route_name:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="decoded-drive route disagrees with the resolved physical route")
    if predicted_response.requested_route != route_name \
            or predicted_response.evaluated_route != route_name:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="predicted-response route disagrees with the resolved physical route")
    if int(decoded_drive.effective_gain_E) != int(operating_point.effective_gain_E):
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="decoded-drive effective Gain disagrees with the operating point")
    if int(predicted_response.requested_effective_gain_E) != int(operating_point.effective_gain_E):
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="predicted-response requested effective Gain disagrees with the operating point")
    if route.asset_sha256 is not None and route_name == "C80" \
            and str(route.asset_sha256).lower() != a.C80_SHA256:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="outcome",
            detail="C80 route asset digest is not the validated shipped C80 digest")

    # Warnings: explicit ordered tuple, else canonical stage order.
    if warnings is None:
        collected: list[a.Warning] = []
        collected.extend(route.warnings)
        if observations is not None:
            collected.extend(observations.warnings)
        collected.extend(operating_point.warnings)
        collected.extend(decoded_drive.warnings)
        collected.extend(predicted_response.warnings)
        warning_tuple = tuple(collected)
    else:
        warning_tuple = tuple(coerce_warning(w) for w in warnings)
    a.validate_warnings_in_order(warning_tuple)

    if predicted_response.status == "out_of_domain_boundary_evaluation" \
            and not any("out_of_domain" in w.code or "boundary" in w.code
                        for w in warning_tuple):
        boundary_warning = a.Warning(
            code="prediction_out_of_domain_boundary_estimate",
            stage="predicted_response",
            applicable_range=a.ApplicableRange(
                description="validated same-route calibration domain"),
            action="continue_with_boundary_estimate",
            consequence=("The requested coordinate was outside the calibrated domain; the "
                         "response was estimated at the nearest valid same-route calibration "
                         "boundary without changing any physical control."),
            observed_value=float(predicted_response.requested_effective_gain_E),
            observed_unit="effective_gain",
            details=(("requested_effective_gain", str(predicted_response.requested_effective_gain_E)),
                     ("evaluated_effective_gain", str(predicted_response.evaluated_effective_gain_E))),
        )
        boundary_warning.validate()
        warning_tuple = warning_tuple + (boundary_warning,)

    # Rail observation from the observations contract when present.
    rail_contract = rail
    if rail_contract is None and observations is not None and observations.rail is not None:
        obs_rail = observations.rail
        strict = bool(obs_rail.railed and obs_rail.status == "refused")
        rail_contract = RailObservation(
            railed=bool(obs_rail.railed),
            strict=strict,
            peak_dbfs=(None if obs_rail.level_db is None else float(obs_rail.level_db)),
            detail=obs_rail.warning or obs_rail.status,
        )

    internal_route = RouteContract(
        route=route_name,
        confirmed=True,
        cabinet=None,
        reasons=tuple(route.evidence_codes),
        evidence={
            "requested": route.requested,
            "effective_cab_mode": route.effective_cab_mode,
            "asset_name": route.asset_name,
            "asset_sha256": route.asset_sha256,
            "metadata_gear_type": route.metadata_gear_type,
            "measured_class": route.measured_class,
            "hf_ratio_db": route.hf_ratio_db,
            "override": route.override,
        },
    )
    internal_op = OperatingPointContract(
        effective_gain=int(operating_point.effective_gain_E),
        written_gain=int(operating_point.written_gain),
        ds=int(operating_point.ds),
        definition=int(operating_point.definition),
        gate=int(operating_point.gate),
        amp_volume=int(operating_point.amp_volume),
        rig_volume=int(operating_point.rig_volume),
    )
    internal_pred = PredictionContract(
        target_spectrum_db=target_spectrum_db,
        neutral_base_db=predicted_response.neutral_base_256_db,
        predicted_delta_db=predicted_response.predicted_delta_256_db,
        predicted_response_db=predicted_response.predicted_response_256_db,
        status=predicted_response.status,
        reason=predicted_response.reason,
        fit_residual_db=predicted_response.residual_peak_db,
    )
    internal_drive = DriveContract(
        requested_drive_db=decoded_drive.requested_256_db,
        decoded_drive_db=decoded_drive.decoded_256_db,
        block_sha256=decoded_drive.block_sha256,
        status="supported",
        reason=None,
    )
    if explicit_request is None:
        explicit_request = ExplicitRequest(cabinet=route.requested)
    inputs = CompositionInputs(
        model=model_contract,
        route=internal_route,
        operating_point=internal_op,
        prediction=internal_pred,
        drive=internal_drive,
        explicit_request=explicit_request,
        warnings=warning_tuple,
        rail=rail_contract,
        metadata=metadata if metadata is not None else RigMetadata(),
        applied_operations=tuple(applied_operations or ()),
        assets=assets if assets is not None else RigAssets(),
    )
    return compose(inputs, out_path, work_dir=work_dir)
