"""Conversion stages for the single-cell converter.

Submodules are imported lazily by package-level name so importing a leaf stage
does not pull in the composition/CLI layers (and avoids circular imports).
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    # cabinet / route
    "CabinetAssets": "cabinet", "RouteDecision": "cabinet",
    "RouteRequest": "cabinet", "SourceRouteEvidence": "cabinet",
    "resolve_route": "cabinet",
    # operating point
    "BAND_DEFS": "operating_point", "CleanEvidence": "operating_point",
    "ConditioningSummary": "operating_point",
    "FrequencyBandSupport": "operating_point", "MaskedError": "operating_point",
    "MaskedSelectionResult": "operating_point", "OperatingLimits": "operating_point",
    "OperatingPointDecision": "operating_point", "SelectionPolicy": "operating_point",
    "neutral_grid_from_v2": "operating_point",
    "operating_limits_from_v2": "operating_point",
    "resolve_operating_point": "operating_point",
    "select_effective_gain_masked": "operating_point",
    # drive
    "DRIVE_PROPOSAL_STATUS": "drive", "DriveInferenceResult": "drive",
    "build_drive_with_inferred_corrections": "drive",
    # contracts / warnings
    "CabinetSpec": "contracts", "CompositionInputs": "contracts",
    "DriveContract": "contracts", "ExplicitRequest": "contracts",
    "ModelContract": "contracts", "OperatingPointContract": "contracts",
    "PredictionContract": "contracts", "RailObservation": "contracts",
    "RigAssets": "contracts", "RigMetadata": "contracts",
    "RouteContract": "contracts", "CompositionRefusal": "errors",
    "coerce_warning": "warnings", "warning_to_dict": "warnings",
    # adapters
    "warning_to_contract": "contract_adapter",
    "warnings_to_contracts": "contract_adapter",
    "route_to_contract": "contract_adapter",
    "observations_to_contract": "contract_adapter",
    "operating_point_to_contract": "contract_adapter",
    "operating_point_refusal": "contract_adapter",
    "drive_to_contract": "contract_adapter",
    # predictor / calibration loader (compatibility re-exports)
    "DensePredictorAsset": "calibration.loader",
    "DensePredictorKnot": "calibration.loader",
    "DensePredictorRoute": "calibration.loader",
    "PredictorCalibrationError": "calibration.loader",
    "PredictorCalibrationMissingError": "calibration.loader",
    "load_packaged_predictor_asset": "calibration.loader",
    "load_predictor_asset": "calibration.loader",
    "load_predictor_asset_bytes": "calibration.loader",
    "validate_predictor_asset": "calibration.loader",
    "PredictionResult": "predictor", "PredictionRequest": "predictor",
    "RequestedCoordinates": "predictor", "EvaluatedCoordinates": "predictor",
    "make_prediction_request": "predictor", "predict_delta": "predictor",
    "CompositionOutcome": "composition", "compose": "composition",
    "refusal_to_outcome_contract": "composition",
    "compose_a_contracts": "a_adapter",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(name)
    if module.startswith("calibration."):
        import importlib as _il
        target = _il.import_module("nam2krig." + module)
    else:
        target = importlib.import_module(f".{module}", __name__)
    value = getattr(target, name)
    globals()[name] = value
    return value
