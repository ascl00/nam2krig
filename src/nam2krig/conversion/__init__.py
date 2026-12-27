"""Conversion stages for the single-cell converter (Tasks 93B, 93C, 93D).

The package combines the frozen 93A-facing stage implementations:

* 93B route, partial-evidence operating point and drive inference;
* 93C validated predictor asset loader and 92I response predictor;
* 93D composition, protection and independent rig read-back.

The frozen public stage contracts live in :mod:`nam2krig.contracts`; the
private composition stage types live in :mod:`nam2krig.conversion.contracts`.
"""

from __future__ import annotations

from .cabinet import (
    CabinetAssets,
    RouteDecision,
    RouteRequest,
    SourceRouteEvidence,
    resolve_route,
)
from .operating_point import (
    BAND_DEFS,
    CleanEvidence,
    ConditioningSummary,
    FrequencyBandSupport,
    MaskedError,
    MaskedSelectionResult,
    OperatingLimits,
    OperatingPointDecision,
    SelectionPolicy,
    neutral_grid_from_v2,
    operating_limits_from_v2,
    resolve_operating_point,
    select_effective_gain_masked,
)
from .drive import (
    DRIVE_PROPOSAL_STATUS,
    DriveInferenceResult,
    build_drive_with_inferred_corrections,
)
from .contract_adapter import (
    drive_to_contract,
    observations_to_contract,
    operating_point_refusal,
    operating_point_to_contract,
    route_to_contract,
    warning_to_contract,
    warnings_to_contracts,
)
from .loader import (
    DensePredictorAsset,
    DensePredictorKnot,
    DensePredictorRoute,
    PredictorCalibrationError,
    PredictorCalibrationMissingError,
    load_packaged_predictor_asset,
    load_predictor_asset,
    load_predictor_asset_bytes,
    validate_predictor_asset,
)
from .predictor import (
    PredictionResult,
    PredictionRequest,
    RequestedCoordinates,
    EvaluatedCoordinates,
    make_prediction_request,
    predict_delta,
)
from .a_adapter import compose_a_contracts
from .composition import (
    CompositionOutcome,
    compose,
    refusal_to_outcome_contract,
)
from .errors import CompositionRefusal
from .contracts import (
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
from .warnings import coerce_warning, warning_to_dict

__all__ = [
    # 93B
    "CabinetAssets",
    "RouteDecision",
    "RouteRequest",
    "SourceRouteEvidence",
    "resolve_route",
    "BAND_DEFS",
    "CleanEvidence",
    "ConditioningSummary",
    "FrequencyBandSupport",
    "MaskedError",
    "MaskedSelectionResult",
    "OperatingLimits",
    "OperatingPointDecision",
    "SelectionPolicy",
    "neutral_grid_from_v2",
    "operating_limits_from_v2",
    "resolve_operating_point",
    "select_effective_gain_masked",
    "DRIVE_PROPOSAL_STATUS",
    "DriveInferenceResult",
    "build_drive_with_inferred_corrections",
    "warning_to_contract",
    "warnings_to_contracts",
    "route_to_contract",
    "observations_to_contract",
    "operating_point_to_contract",
    "operating_point_refusal",
    "drive_to_contract",
    # 93C
    "DensePredictorAsset",
    "DensePredictorKnot",
    "DensePredictorRoute",
    "PredictorCalibrationError",
    "PredictorCalibrationMissingError",
    "load_packaged_predictor_asset",
    "load_predictor_asset",
    "load_predictor_asset_bytes",
    "validate_predictor_asset",
    "PredictionResult",
    "PredictionRequest",
    "RequestedCoordinates",
    "EvaluatedCoordinates",
    "make_prediction_request",
    "predict_delta",
    # 93D
    "CabinetSpec",
    "CompositionRefusal",
    "CompositionInputs",
    "CompositionOutcome",
    "DriveContract",
    "ExplicitRequest",
    "ModelContract",
    "OperatingPointContract",
    "PredictionContract",
    "RailObservation",
    "RigAssets",
    "RigMetadata",
    "RouteContract",
    "coerce_warning",
    "compose",
    "compose_a_contracts",
    "refusal_to_outcome_contract",
    "warning_to_dict",
]
