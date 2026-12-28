"""Adapters accepting the frozen Task 93A/B/C stage contracts (Task 93D).

93B and 93C adapt their decisions to the frozen 93A contracts
(``nam2krig.contracts``); 93D consumes those records directly here.  The
adapter never reads a research fixture, a stock ``Selected`` object or a
model-specific answer: every field comes from the typed contracts or the
explicit source target spectrum.

Contract warnings are preserved in stage order and emitted as validated
``contracts.Warning`` records.  Any missing/incompatible contract field stops
with a structured refusal before an output can be published.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import contracts as a
from .composition import CompositionOutcome, compose
from .contracts import (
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
from .errors import CompositionRefusal
from .warnings import coerce_warning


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


__all__ = ["compose_a_contracts"]
