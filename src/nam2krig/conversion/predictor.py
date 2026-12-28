#!/usr/bin/env python3
"""Pure 92I dense-response predictor and typed stage contract.

Given a validated :class:`~nam2krig.calibration.loader.DensePredictorAsset`, a
requested operating coordinate and the pair of encoded/decoded 256-bin drive
vectors, this module:

1. fits the 40 decoded drive inputs (bins 2..41) with nonnegative weights that
   sum to one over the route/operating-knot basis drives, minimising the
   least-squares drive residual;
2. computes the broad response as the same convex mixture of the calibrated
   broad driven-minus-neutral responses;
3. applies the paired central slopes to the 40-coordinate residual to obtain a
   full-spectrum incremental response;
4. returns the sum ``broad + incremental`` (predicted driven-minus-neutral
   response change in dB power).

It never writes the fitted mixture back into the requested or decoded drive.
The requested drive and decoded drive are preserved verbatim.  Missing/corrupt
calibration resources raise at load time; ordinary unsupported or
out-of-domain requested coordinates return typed records, never exceptions.

Interpolation and domain rules (also stored in the asset metadata):

* exact route/operating knot: exact calibrated model;
* between adjacent same-route operating knots: linear blend of the two
  endpoint predictions in effective gain (flagged unvalidated for F; a DS
  regime crossing is additionally flagged);
* outside the route's calibrated operating range: evaluation at the nearest
  same-route valid boundary knot is attempted while the requested coordinates
  and controls are preserved and reported separately (estimate only, flagged
  unvalidated for F);
* large drive-fit residual: warn and continue (diagnostic only, not a
  rejection threshold).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import contracts as stage_contracts
from ..calibration.loader import (
    DS_BASE, DS_SATURATION_START_E, FIXED_DEFINITION, LAW_DOMAIN_END,
    LAW_DOMAIN_START, SHIFT_GAIN_REFERENCE, ASSET_VERSION, UNVALIDATED_FOR_F,
    DensePredictorAsset, DensePredictorKnot, validate_predictor_asset,
    DenseAssetV2Error, DenseCalibrationV2, DeltaPredictionV2,
    ComponentPredictionV2, SupportCheckV2, V2CoefficientKnot, V2DeepCutTerm,
    V2Route, V2Support, FEATURE_SCALE_DB,
    validate_dense_v2, _v2_assert_float as _assert_float, law_at,
)
from ..dense_types import BIN_COUNT, KNEE_BINS, DenseIntegrityError
from .contracts import CompositionInputs
from ..errors import CompositionRefusal
from ..io_utils import jsonable

INPUT_COUNT = len(KNEE_BINS)  # 40
OUTPUT_COUNT = BIN_COUNT  # 256

WARNING_STAGE = "predicted_response"
WARN_BETWEEN_KNOT = "prediction_between_knot_estimate"
WARN_OUT_OF_DOMAIN_BOUNDARY = "prediction_out_of_domain_boundary_estimate"
WARN_DS_REGIME_CROSSED = "prediction_ds_regime_boundary_crossed"
WARN_LARGE_RESIDUAL = "prediction_large_drive_fit_residual"

REASON_ROUTE_NOT_CALIBRATED = "route_not_calibrated"
REASON_DEFINITION_NOT_CALIBRATED = "definition_not_calibrated"
REASON_OPERATING_POINT_NOT_LAW_CONSISTENT = "requested_operating_point_not_law_consistent"
REASON_LAW_DOMAIN_UNVALIDATED = "law_domain_unvalidated"

EVALUATION_EXACT_KNOT = "exact_knot"
EVALUATION_BETWEEN_KNOTS = "between_knots"
EVALUATION_OUT_OF_DOMAIN_BOUNDARY = "out_of_domain_boundary"

WARNING_CODES: dict[str, str] = {
    WARN_BETWEEN_KNOT: "response estimated by linear interpolation between adjacent operating knots",
    WARN_OUT_OF_DOMAIN_BOUNDARY: "response estimated at nearest same-route calibration boundary",
    WARN_DS_REGIME_CROSSED: "evaluation spans or targets a different DS regime than a calibrated knot",
    WARN_LARGE_RESIDUAL: "decoded drive is far from the convex basis fit",
}


class PredictorIntegrityError(DenseIntegrityError):
    """Malformed request shape, nonfinite input or internal solver failure."""


@dataclass(frozen=True, kw_only=True)
class RequestedCoordinates:
    """Requested operating coordinates/controls (never rewritten by prediction)."""

    route: str
    effective_gain: int
    written_gain: int
    ds: int
    definition: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "effective_gain": self.effective_gain,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
        }


@dataclass(frozen=True, kw_only=True)
class EvaluatedCoordinates:
    """Coordinates actually used for the calibration estimate."""

    route: str
    effective_gain: int
    written_gain: int
    ds: int
    definition: int
    evaluation_kind: str
    requested_matches_evaluated: bool
    bracket_low_effective_gain: int | None
    bracket_high_effective_gain: int | None
    blend_weight: float | None
    ds_regime_low: str | None
    ds_regime_high: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "effective_gain": self.effective_gain,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
            "evaluation_kind": self.evaluation_kind,
            "requested_matches_evaluated": self.requested_matches_evaluated,
            "bracket_low_effective_gain": self.bracket_low_effective_gain,
            "bracket_high_effective_gain": self.bracket_high_effective_gain,
            "blend_weight": self.blend_weight,
            "ds_regime_low": self.ds_regime_low,
            "ds_regime_high": self.ds_regime_high,
        }


@dataclass(frozen=True, kw_only=True)
class PredictionWarning:
    """Stable warning record suitable for a shared decision trace."""

    code: str
    stage: str
    observed: Mapping[str, Any]
    applicable_range: str
    action: str
    consequence: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "stage": self.stage,
            "observed": dict(self.observed),
            "applicable_range": self.applicable_range,
            "action": self.action,
            "consequence": self.consequence,
        }

    def to_contract_warning(self) -> stage_contracts.Warning:
        """Convert to the frozen Task 93A ``Warning`` stage contract."""
        observed = dict(self.observed)
        observed_value: float | None = None
        observed_unit: str | None = None
        observed_bins: tuple[int, ...] = ()
        observed_bin_values: tuple[float | None, ...] = ()
        if self.code == WARN_LARGE_RESIDUAL:
            observed_value = float(observed["max_abs_residual_db"])
            observed_unit = "dB"
            worst_bin = int(observed["worst_bin"])
            observed_bins = (worst_bin,)
            observed_bin_values = (observed_value,)
        elif self.code in (WARN_OUT_OF_DOMAIN_BOUNDARY, WARN_BETWEEN_KNOT):
            observed_value = float(observed["requested_effective_gain"])
            observed_unit = "effective_gain"
        elif self.code == WARN_DS_REGIME_CROSSED:
            if "requested_effective_gain" in observed:
                observed_value = float(observed["requested_effective_gain"])
            elif "bracket_low_effective_gain" in observed:
                observed_value = float(observed["bracket_low_effective_gain"])
            observed_unit = "effective_gain"

        def _detail_text(value: Any) -> str:
            if isinstance(value, str):
                return value
            if isinstance(value, bool) or value is None:
                return json.dumps(value)
            if isinstance(value, (int, float)):
                return json.dumps(float(value), allow_nan=False)
            return json.dumps(value, sort_keys=True, separators=(",", ":"),
                              allow_nan=False)

        details = tuple((str(k), _detail_text(v)) for k, v in sorted(observed.items()))
        warning = stage_contracts.Warning(
            code=self.code,
            stage=self.stage,
            applicable_range=stage_contracts.ApplicableRange(
                description=self.applicable_range),
            action=self.action,
            consequence=self.consequence,
            observed_value=observed_value,
            observed_unit=observed_unit,
            observed_bins=observed_bins,
            observed_bin_values=observed_bin_values,
            measured_bins=(),
            inferred_bins=(),
            details=details,
        )
        warning.validate()
        return warning


@dataclass(frozen=True, kw_only=True)
class PredictionRequest:
    """Typed stage input: requested coordinates plus preserved drive pair."""

    coordinates: RequestedCoordinates
    requested_drive_db: tuple[float, ...]
    decoded_drive_db: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class KnotFitResult:
    """One operating-knot evaluation (before any between-knot blending)."""

    effective_gain: int
    basis_weights: tuple[float, ...]
    fitted_drive_db: tuple[float, ...]
    residual_db: tuple[float, ...]
    residual_max_abs_db: float
    residual_rms_db: float
    residual_worst_bin: int
    broad_response_db: tuple[float, ...]
    incremental_response_db: tuple[float, ...]
    delta_db: tuple[float, ...]

    @property
    def weights_sum(self) -> float:
        return float(math.fsum(self.basis_weights))

    def as_dict(self, *, include_arrays: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "effective_gain": self.effective_gain,
            "basis_weights": list(self.basis_weights),
            "weights_sum": self.weights_sum,
            "residual_max_abs_db": self.residual_max_abs_db,
            "residual_rms_db": self.residual_rms_db,
            "residual_worst_bin": self.residual_worst_bin,
        }
        if include_arrays:
            out.update({
                "fitted_drive_db": list(self.fitted_drive_db),
                "residual_db": list(self.residual_db),
                "broad_response_db": list(self.broad_response_db),
                "incremental_response_db": list(self.incremental_response_db),
                "delta_db": list(self.delta_db),
            })
        return out


@dataclass(frozen=True, kw_only=True)
class PredictionResult:
    """Typed stage output.  ``requested_drive_db`` and ``decoded_drive_db`` are
    always exact copies of the request; the fitted mixture is internal only."""

    status: str
    reason: str | None
    reasons: tuple[str, ...]
    reason_details: Mapping[str, Any]
    out_of_domain: bool
    request: PredictionRequest
    requested_coordinates: RequestedCoordinates
    evaluated_coordinates: EvaluatedCoordinates | None
    evaluation_kind: str | None
    exact_knot: bool
    between_knots: bool
    blend_weight: float | None
    weights: tuple[float, ...] | None
    weights_sum: float | None
    fitted_drive_db: tuple[float, ...] | None
    residual_db: tuple[float, ...] | None
    residual_max_abs_db: float | None
    residual_rms_db: float | None
    residual_worst_bin: int | None
    broad_response_db: tuple[float, ...] | None
    incremental_response_db: tuple[float, ...] | None
    delta_db: tuple[float, ...] | None
    fits: tuple[KnotFitResult, ...]
    warnings: tuple[PredictionWarning, ...]
    unvalidated_regions: tuple[str, ...]
    unvalidated_for_f: bool
    requested_drive_db: tuple[float, ...]
    decoded_drive_db: tuple[float, ...]
    asset_sha256: str
    calibration_revision: str
    protocol_sha256: str
    solver: str

    @property
    def supported(self) -> bool:
        return self.status == "supported"

    @property
    def warning_codes(self) -> tuple[str, ...]:
        return tuple(w.code for w in self.warnings)

    @property
    def contract_warnings(self) -> tuple[stage_contracts.Warning, ...]:
        return tuple(w.to_contract_warning() for w in self.warnings)

    def to_predicted_response_contract(
        self,
        neutral_base_256_db: Sequence[float] | None = None,
    ) -> stage_contracts.PredictedResponseContract:
        """Build and validate the frozen Task 93A ``PredictedResponseContract``.

        ``neutral_base_256_db`` is the calibrated neutral response for the same
        physical route (supplied by the conversion stage); predicted response is
        ``neutral_base + predicted_delta``.  Requested and evaluated coordinates
        remain separate.
        """
        warnings = self.contract_warnings
        req_route = self.requested_coordinates.route
        req_E = self.requested_coordinates.effective_gain
        if self.status == "supported":
            if neutral_base_256_db is None:
                raise PredictorIntegrityError(
                    "neutral_base_256_db is required for a supported prediction contract")
            base = _coerce_drive(neutral_base_256_db, "neutral_base_256_db")
            if self.delta_db is None or self.evaluated_coordinates is None:
                raise PredictorIntegrityError("supported prediction missing evaluated result")
            delta = tuple(float(v) for v in self.delta_db)
            response = tuple(float(base[k]) + delta[k] for k in range(OUTPUT_COUNT))
            base_sha = stage_contracts.sha256_compact_json(base)
            delta_sha = stage_contracts.sha256_compact_json(delta)
            response_sha = stage_contracts.sha256_compact_json(response)
            status = ("out_of_domain_boundary_evaluation"
                      if self.evaluation_kind == EVALUATION_OUT_OF_DOMAIN_BOUNDARY
                      else "supported")
            mix: list[stage_contracts.MixWeight] = []
            if len(self.fits) == 1:
                fit = self.fits[0]
                for index, weight in enumerate(fit.basis_weights):
                    if weight > 0.0:
                        mix.append(stage_contracts.MixWeight(
                            example_id=f"knot_{fit.effective_gain}_basis_{index}",
                            weight=float(weight)))
            else:
                t = float(self.blend_weight or 0.0)
                for fit, scale in zip(self.fits, (1.0 - t, t), strict=True):
                    if scale <= 0.0:
                        continue
                    for index, weight in enumerate(fit.basis_weights):
                        if weight > 0.0:
                            mix.append(stage_contracts.MixWeight(
                                example_id=f"knot_{fit.effective_gain}_basis_{index}",
                                weight=float(scale * weight)))
            if not mix:
                raise PredictorIntegrityError("supported prediction requires mixture weights")
            mix_sum = float(math.fsum(w.weight for w in mix))
            knots_used = tuple(sorted({fit.effective_gain for fit in self.fits}))
            evaluated = self.evaluated_coordinates
            if self.between_knots and evaluated.bracket_low_effective_gain is not None \
                    and evaluated.bracket_high_effective_gain is not None:
                bracket = (int(evaluated.bracket_low_effective_gain),
                           int(evaluated.bracket_high_effective_gain),
                           float(evaluated.blend_weight or 0.0))
            else:
                bracket = (int(evaluated.effective_gain), int(evaluated.effective_gain), 0.0)
            contract = stage_contracts.PredictedResponseContract(
                status=status,
                requested_route=req_route,
                requested_effective_gain_E=req_E,
                evaluated_route=evaluated.route,
                evaluated_effective_gain_E=evaluated.effective_gain,
                out_of_domain=bool(self.out_of_domain),
                missing_calibration=False,
                neutral_base_256_db=base,
                predicted_delta_256_db=delta,
                predicted_response_256_db=response,
                base_sha256=base_sha,
                delta_sha256=delta_sha,
                response_sha256=response_sha,
                asset_sha256=self.asset_sha256,
                protocol_sha256=self.protocol_sha256,
                asset_version=ASSET_VERSION,
                knots_used=knots_used,
                bracket=bracket,
                mixture_weights=tuple(mix),
                mixture_weight_sum=mix_sum,
                residual_peak_db=self.residual_max_abs_db,
                residual_rms_db=self.residual_rms_db,
                central_slopes_applied=True,
                support_ok=True,
                support_reason=None,
                first_failing_coordinate=None,
                warnings=warnings,
                reason=None,
            )
            contract.validate()
            return contract
        # Unsupported typed result: contract carries no prediction arrays.
        if req_route not in stage_contracts.ROUTE_CONTROLS:
            raise PredictorIntegrityError(
                "cannot represent an unsupported non-C80/Direct route in the 93A contract")
        eval_route = req_route
        eval_E = req_E
        if self.evaluated_coordinates is not None:
            eval_route = self.evaluated_coordinates.route
            eval_E = self.evaluated_coordinates.effective_gain
        contract = stage_contracts.PredictedResponseContract(
            status="unsupported",
            requested_route=req_route,
            requested_effective_gain_E=req_E,
            evaluated_route=eval_route,
            evaluated_effective_gain_E=eval_E,
            out_of_domain=bool(self.out_of_domain),
            missing_calibration=False,
            neutral_base_256_db=None,
            predicted_delta_256_db=None,
            predicted_response_256_db=None,
            base_sha256=None,
            delta_sha256=None,
            response_sha256=None,
            asset_sha256=self.asset_sha256,
            protocol_sha256=self.protocol_sha256,
            asset_version=ASSET_VERSION,
            knots_used=(),
            bracket=None,
            mixture_weights=(),
            mixture_weight_sum=None,
            residual_peak_db=None,
            residual_rms_db=None,
            central_slopes_applied=False,
            support_ok=False,
            support_reason=self.reason,
            first_failing_coordinate=None,
            warnings=warnings,
            reason=self.reason,
        )
        contract.validate()
        return contract

    to_contract = to_predicted_response_contract

    def as_dict(self, *, include_arrays: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "reason_details": dict(self.reason_details),
            "out_of_domain": self.out_of_domain,
            "requested_coordinates": self.requested_coordinates.as_dict(),
            "evaluated_coordinates": (
                self.evaluated_coordinates.as_dict()
                if self.evaluated_coordinates is not None else None),
            "evaluation_kind": self.evaluation_kind,
            "exact_knot": self.exact_knot,
            "between_knots": self.between_knots,
            "blend_weight": self.blend_weight,
            "weights": list(self.weights) if self.weights is not None else None,
            "weights_sum": self.weights_sum,
            "residual_max_abs_db": self.residual_max_abs_db,
            "residual_rms_db": self.residual_rms_db,
            "residual_worst_bin": self.residual_worst_bin,
            "fits": [f.as_dict(include_arrays=include_arrays) for f in self.fits],
            "warnings": [w.as_dict() for w in self.warnings],
            "unvalidated_regions": list(self.unvalidated_regions),
            "unvalidated_for_f": self.unvalidated_for_f,
            "requested_drive_sha256": _tuple_json_sha(self.requested_drive_db),
            "decoded_drive_sha256": _tuple_json_sha(self.decoded_drive_db),
            "asset_sha256": self.asset_sha256,
            "calibration_revision": self.calibration_revision,
            "protocol_sha256": self.protocol_sha256,
            "solver": self.solver,
        }
        if include_arrays:
            out.update({
                "requested_drive_db": list(self.requested_drive_db),
                "decoded_drive_db": list(self.decoded_drive_db),
                "fitted_drive_db": list(self.fitted_drive_db) if self.fitted_drive_db is not None else None,
                "residual_db": list(self.residual_db) if self.residual_db is not None else None,
                "broad_response_db": (
                    list(self.broad_response_db) if self.broad_response_db is not None else None),
                "incremental_response_db": (
                    list(self.incremental_response_db)
                    if self.incremental_response_db is not None else None),
                "delta_db": list(self.delta_db) if self.delta_db is not None else None,
            })
        return out


# --------------------------------------------------------------------------- helpers
def _tuple_json_sha(values: Sequence[float]) -> str:
    return stage_contracts.sha256_compact_json(values)


def _coerce_drive(values: Any, label: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise PredictorIntegrityError(f"{label} must be a 256-element numeric sequence")
    try:
        items = list(values)
    except TypeError as exc:
        raise PredictorIntegrityError(
            f"{label} must be a 256-element numeric sequence") from exc
    if len(items) != OUTPUT_COUNT:
        raise PredictorIntegrityError(f"{label} must have exactly {OUTPUT_COUNT} bins")
    out: list[float] = []
    for i, value in enumerate(items):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PredictorIntegrityError(f"{label}[{i}] must be a finite number")
        try:
            number = float(value)
        except OverflowError as exc:
            raise PredictorIntegrityError(f"{label}[{i}] is not finite") from exc
        if not math.isfinite(number):
            raise PredictorIntegrityError(f"{label}[{i}] must be finite")
        out.append(number)
    return tuple(out)


def _validate_request(request: PredictionRequest) -> PredictionRequest:
    if not isinstance(request, PredictionRequest):
        raise PredictorIntegrityError("request must be a PredictionRequest record")
    c = request.coordinates
    if not isinstance(c, RequestedCoordinates):
        raise PredictorIntegrityError("request.coordinates must be RequestedCoordinates")
    if not isinstance(c.route, str) or not c.route:
        raise PredictorIntegrityError("requested route must be a non-empty string")
    for name in ("effective_gain", "written_gain", "ds", "definition"):
        value = getattr(c, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise PredictorIntegrityError(f"requested {name} must be an integer")
    req = _coerce_drive(request.requested_drive_db, "requested_drive_db")
    dec = _coerce_drive(request.decoded_drive_db, "decoded_drive_db")
    if req is request.requested_drive_db and dec is request.decoded_drive_db:
        return request
    return PredictionRequest(coordinates=c, requested_drive_db=req, decoded_drive_db=dec)


def make_prediction_request(
    *,
    route: str,
    effective_gain: int,
    written_gain: int,
    ds: int,
    definition: int,
    requested_drive_db: Sequence[float],
    decoded_drive_db: Sequence[float],
) -> PredictionRequest:
    """Construct and validate a typed prediction request."""
    return _validate_request(PredictionRequest(
        coordinates=RequestedCoordinates(
            route=route, effective_gain=effective_gain, written_gain=written_gain,
            ds=ds, definition=definition),
        requested_drive_db=_coerce_drive(requested_drive_db, "requested_drive_db"),
        decoded_drive_db=_coerce_drive(decoded_drive_db, "decoded_drive_db"),
    ))


# --------------------------------------------------------------------------- solver
def _solve_simplex_qp(basis_drives: np.ndarray, target: np.ndarray,
                      *, tolerance: float) -> np.ndarray:
    """Primal active-set solver for min ||B^T w - x||^2, w>=0, sum(w)=1.

    NumPy-only deterministic implementation.  Degenerate/rank-deficient KKT
    systems use a minimum-norm least-squares equality solution; multiple
    optima are resolved deterministically (minimum norm within the free set).
    """
    n = basis_drives.shape[0]
    if n == 1:
        return np.ones(1, dtype=np.float64)
    G = basis_drives @ basis_drives.T
    c = basis_drives @ target
    free = np.ones(n, dtype=bool)
    w = np.full(n, 1.0 / n, dtype=np.float64)
    feasibility_tol = max(1e-12, float(tolerance))
    reduced_tol = max(1e-12, float(tolerance) * 100.0)
    max_iter = max(200, 100 * n + 100)
    for _ in range(max_iter):
        F = np.flatnonzero(free)
        m = len(F)
        K = np.zeros((m + 1, m + 1), dtype=np.float64)
        K[:m, :m] = G[np.ix_(F, F)]
        K[:m, m] = 1.0
        K[m, :m] = 1.0
        rhs = np.concatenate((c[F], np.array([1.0], dtype=np.float64)))
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        if (not np.all(np.isfinite(sol))
                or float(np.max(np.abs(K @ sol - rhs))) > 1e-6 * (1.0 + float(np.max(np.abs(rhs))))):
            sol = np.linalg.pinv(K, rcond=1e-13) @ rhs
        wF = sol[:m]
        if not np.all(np.isfinite(wF)):
            raise PredictorIntegrityError("simplex solver produced nonfinite weights")
        if float(np.min(wF)) < -feasibility_tol:
            wcur = w[F]
            direction = wF - wcur
            neg = direction < -1e-15
            if np.any(neg):
                ratios = wcur[neg] / (-direction[neg])
                alpha = min(1.0, float(np.min(ratios)))
            else:
                alpha = 1.0
            wnew = wcur + alpha * direction
            w[F] = wnew
            w[w < 1e-14] = 0.0
            dropped = False
            for idx, val in zip(F, wnew, strict=True):
                if val <= feasibility_tol:
                    free[idx] = False
                    w[idx] = 0.0
                    dropped = True
            if not dropped:
                # Degenerate zero-step: remove the most negative free coordinate.
                j = int(F[int(np.argmin(wnew))])
                free[j] = False
                w[j] = 0.0
            continue
        wF = np.maximum(wF, 0.0)
        total = float(wF.sum())
        if total <= 0.0 or not math.isfinite(total):
            # Fall back to a deterministic vertex if an equality solve degenerates.
            w[:] = 0.0
            w[int(np.argmin(np.sum((basis_drives - target) ** 2, axis=1)))] = 1.0
            return w
        wF /= total
        w[:] = 0.0
        w[F] = wF
        grad = G @ w - c
        lam = -float(np.mean(grad[F]))
        reduced = grad + lam
        red_other = np.where(free, np.inf, reduced)
        j = int(np.argmin(red_other))
        if float(red_other[j]) < -reduced_tol:
            free[j] = True
            continue
        break
    else:
        raise PredictorIntegrityError("simplex solver did not converge")
    w = np.maximum(w, 0.0)
    total = float(w.sum())
    if total <= 0.0 or not math.isfinite(total):
        raise PredictorIntegrityError("simplex solver returned invalid weights")
    w /= total
    # Make the floating sum exactly one in Python's summation order.
    largest = int(np.argmax(w))
    w[largest] += 1.0 - float(w.sum())
    if w[largest] < 0.0:
        w[largest] = 0.0
        w /= float(w.sum())
    return w


def fit_broad_drive(
    basis_drives: Sequence[Sequence[float]],
    decoded_core_db: Sequence[float],
    *,
    tolerance: float = 1e-12,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Fit ``decoded_core`` with nonnegative sum-one weights over basis drives.

    Returns ``(weights, fitted_drive_db, residual_db)`` with all arrays in the
    canonical 40 input-bin order (bins 2..41).
    """
    B = _coerce_drive_matrix(basis_drives, "basis_drives")
    x = _coerce_core(decoded_core_db, "decoded_core_db")
    w = _solve_simplex_qp(B, x, tolerance=tolerance)
    fitted = w @ B
    residual = x - fitted
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(fitted))
            and np.all(np.isfinite(residual))):
        raise PredictorIntegrityError("drive fit produced nonfinite values")
    if float(np.min(w)) < -1e-15:
        raise PredictorIntegrityError("drive fit produced negative weights")
    return (tuple(float(v) for v in w), tuple(float(v) for v in fitted),
            tuple(float(v) for v in residual))


def _coerce_drive_matrix(values: Any, label: str) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray)):
        raise PredictorIntegrityError(f"{label} must be a matrix of 40-input drives")
    try:
        rows = list(values)
    except TypeError as exc:
        raise PredictorIntegrityError(f"{label} must be a matrix of 40-input drives") from exc
    if not rows:
        raise PredictorIntegrityError(f"{label} must be non-empty")
    out: list[list[float]] = []
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes, bytearray)):
            raise PredictorIntegrityError(f"{label}[{i}] must have 40 finite numbers")
        try:
            items = list(row)
        except TypeError as exc:
            raise PredictorIntegrityError(f"{label}[{i}] must have 40 finite numbers") from exc
        if len(items) != INPUT_COUNT:
            raise PredictorIntegrityError(f"{label}[{i}] must have exactly {INPUT_COUNT} values")
        converted: list[float] = []
        for j, value in enumerate(items):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise PredictorIntegrityError(f"{label}[{i}][{j}] must be a finite number")
            v = float(value)
            if not math.isfinite(v):
                raise PredictorIntegrityError(f"{label}[{i}][{j}] must be finite")
            converted.append(v)
        out.append(converted)
    return np.asarray(out, dtype=np.float64)


def _coerce_core(values: Any, label: str) -> np.ndarray:
    if isinstance(values, (str, bytes, bytearray)):
        raise PredictorIntegrityError(f"{label} must have 40 finite values")
    try:
        items = list(values)
    except TypeError as exc:
        raise PredictorIntegrityError(f"{label} must have 40 finite values") from exc
    if len(items) != INPUT_COUNT:
        raise PredictorIntegrityError(f"{label} must have exactly {INPUT_COUNT} values")
    out: list[float] = []
    for i, value in enumerate(items):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise PredictorIntegrityError(f"{label}[{i}] must be a finite number")
        fv = float(value)
        if not math.isfinite(fv):
            raise PredictorIntegrityError(f"{label}[{i}] must be finite")
        out.append(fv)
    return np.asarray(out, dtype=np.float64)


def _evaluate_knot(knot: DensePredictorKnot, decoded_core: tuple[float, ...]) -> KnotFitResult:
    B = np.asarray(knot.basis_drives, dtype=np.float64)
    Y = np.asarray(knot.basis_responses, dtype=np.float64)
    S = np.asarray(knot.central_slopes, dtype=np.float64)
    x = np.asarray(decoded_core, dtype=np.float64)
    w = _solve_simplex_qp(B, x, tolerance=1e-12)
    fitted = w @ B
    residual = x - fitted
    broad = w @ Y
    incremental = residual @ S
    delta = broad + incremental
    for label, array in (("fitted", fitted), ("residual", residual), ("broad", broad),
                         ("incremental", incremental), ("delta", delta)):
        if not np.all(np.isfinite(array)):
            raise PredictorIntegrityError(f"prediction produced nonfinite {label} values")
    abs_res = np.abs(residual)
    worst_idx = int(np.argmax(abs_res))
    max_abs = float(abs_res[worst_idx])
    rms = float(math.sqrt(float(np.mean(residual * residual))))
    return KnotFitResult(
        effective_gain=knot.effective_gain,
        basis_weights=tuple(float(v) for v in w),
        fitted_drive_db=tuple(float(v) for v in fitted),
        residual_db=tuple(float(v) for v in residual),
        residual_max_abs_db=max_abs,
        residual_rms_db=rms,
        residual_worst_bin=int(KNEE_BINS[worst_idx]),
        broad_response_db=tuple(float(v) for v in broad),
        incremental_response_db=tuple(float(v) for v in incremental),
        delta_db=tuple(float(v) for v in delta),
    )


def _coordinates_from_knot(route: str, knot: DensePredictorKnot,
                           *, kind: str, requested_matches: bool,
                           bracket_low: int | None, bracket_high: int | None,
                           blend_weight: float | None,
                           ds_low: str | None, ds_high: str | None) -> EvaluatedCoordinates:
    op = knot.operating
    return EvaluatedCoordinates(
        route=route, effective_gain=op.effective_gain, written_gain=op.written_gain,
        ds=op.ds, definition=op.definition, evaluation_kind=kind,
        requested_matches_evaluated=requested_matches,
        bracket_low_effective_gain=bracket_low,
        bracket_high_effective_gain=bracket_high,
        blend_weight=blend_weight,
        ds_regime_low=ds_low,
        ds_regime_high=ds_high,
    )


def _unsupported(asset: DensePredictorAsset, request: PredictionRequest,
                 reason: str, *, detail: Mapping[str, Any] | None = None,
                 out_of_domain: bool = True) -> PredictionResult:
    return PredictionResult(
        status="unsupported", reason=reason, reasons=(reason,),
        reason_details=dict(detail or {}), out_of_domain=out_of_domain,
        request=request, requested_coordinates=request.coordinates,
        evaluated_coordinates=None, evaluation_kind=None, exact_knot=False,
        between_knots=False, blend_weight=None, weights=None, weights_sum=None,
        fitted_drive_db=None, residual_db=None, residual_max_abs_db=None,
        residual_rms_db=None, residual_worst_bin=None, broad_response_db=None,
        incremental_response_db=None, delta_db=None, fits=(), warnings=(),
        unvalidated_regions=(), unvalidated_for_f=False,
        requested_drive_db=request.requested_drive_db,
        decoded_drive_db=request.decoded_drive_db,
        asset_sha256=asset.asset_sha256,
        calibration_revision=asset.calibration_revision,
        protocol_sha256=asset.protocol.sha256, solver=asset.solver.method)


def _domain_warning(code: str, observed: Mapping[str, Any], applicable_range: str,
                    consequence: str) -> PredictionWarning:
    action = ("warn_and_continue_estimate_only"
              if code == WARN_OUT_OF_DOMAIN_BOUNDARY else "warn_and_continue")
    return PredictionWarning(
        code=code, stage=WARNING_STAGE, observed=dict(observed),
        applicable_range=applicable_range, action=action, consequence=consequence)


def _large_residual_warning(asset: DensePredictorAsset, fits: Sequence[KnotFitResult],
                            threshold: float) -> PredictionWarning | None:
    if not fits:
        return None
    worst_fit = max(fits, key=lambda f: f.residual_max_abs_db)
    if not (worst_fit.residual_max_abs_db > threshold):
        return None
    band = ">5" if worst_fit.residual_max_abs_db > 5.0 else ">2_to_5"
    observed: dict[str, Any] = {
        "max_abs_residual_db": worst_fit.residual_max_abs_db,
        "rms_residual_db": worst_fit.residual_rms_db,
        "worst_bin": worst_fit.residual_worst_bin,
        "threshold_db": threshold,
        "diagnostic_band": band,
        "fit_count": len(fits),
        "evaluated_effective_gains": [f.effective_gain for f in fits],
    }
    return PredictionWarning(
        code=WARN_LARGE_RESIDUAL, stage=WARNING_STAGE, observed=observed,
        applicable_range=f"<= {threshold:g} dB diagnostic warning boundary (not rejection)",
        action=asset.warning_policy.large_residual_action,
        consequence=(
            "Decoded drive shape lies far from the calibrated broad basis; the "
            "residual response uses the central slopes and tonal accuracy may differ."
        ))


def predict_delta(asset: Any, request: PredictionRequest) -> PredictionResult:
    """Predict the 256-bin driven-minus-neutral response change in dB power.

    Pure and deterministic: no file I/O, renderer, network, model identity or
    write-back of the fitted mixture into any drive field.
    """
    if not isinstance(asset, DensePredictorAsset):
        asset = validate_predictor_asset(asset)
    req = _validate_request(request)
    coords = req.coordinates
    route = coords.route
    requested_E = coords.effective_gain
    decoded_core = tuple(req.decoded_drive_db[k] for k in KNEE_BINS)

    if route not in asset.routes:
        return _unsupported(
            asset, req, REASON_ROUTE_NOT_CALIBRATED,
            detail={"route": route, "calibrated_routes": sorted(asset.routes)})
    if not (LAW_DOMAIN_START <= requested_E <= LAW_DOMAIN_END):
        return _unsupported(
            asset, req, REASON_LAW_DOMAIN_UNVALIDATED,
            detail={"requested_effective_gain": requested_E,
                    "law_domain": [LAW_DOMAIN_START, LAW_DOMAIN_END]})
    law = law_at(requested_E)
    if coords.definition != FIXED_DEFINITION:
        return _unsupported(
            asset, req, REASON_DEFINITION_NOT_CALIBRATED,
            detail={"requested_definition": coords.definition,
                    "calibrated_definition": FIXED_DEFINITION})
    if coords.written_gain != law.written_gain or coords.ds != law.ds:
        return _unsupported(
            asset, req, REASON_OPERATING_POINT_NOT_LAW_CONSISTENT,
            detail={
                "requested": coords.as_dict(),
                "law_at_requested_effective_gain": {
                    "written_gain": law.written_gain,
                    "ds": law.ds,
                    "definition": FIXED_DEFINITION,
                },
            })

    route_obj = asset.routes[route]
    knots = route_obj.knots
    warnings: list[PredictionWarning] = []
    unvalidated: list[str] = []

    exact = route_obj.knot(requested_E)
    if requested_E < route_obj.min_effective_gain or requested_E > route_obj.max_effective_gain:
        boundary = (knots[0] if requested_E < route_obj.min_effective_gain else knots[-1])
        side = ("below_minimum" if requested_E < route_obj.min_effective_gain
                else "above_maximum")
        fit = _evaluate_knot(boundary, decoded_core)
        fits = (fit,)
        evaluated = _coordinates_from_knot(
            route, boundary, kind=EVALUATION_OUT_OF_DOMAIN_BOUNDARY,
            requested_matches=False,
            bracket_low=boundary.effective_gain,
            bracket_high=boundary.effective_gain,
            blend_weight=0.0,
            ds_low=boundary.operating.ds_regime,
            ds_high=boundary.operating.ds_regime)
        unvalidated.append(UNVALIDATED_FOR_F[1])
        warnings.append(_domain_warning(
            WARN_OUT_OF_DOMAIN_BOUNDARY,
            {
                "requested_effective_gain": requested_E,
                "evaluated_effective_gain": boundary.effective_gain,
                "calibrated_range": [route_obj.min_effective_gain,
                                     route_obj.max_effective_gain],
                "boundary_side": side,
                "requested_ds_saturated": bool(law.ds_saturated),
                "requested_operating_controls_preserved": True,
            },
            f"calibrated effective_gain [{route_obj.min_effective_gain}, "
            f"{route_obj.max_effective_gain}]",
            (
                "Requested operating coordinate is outside the calibrated range for "
                "this route; the response was estimated at the nearest valid boundary "
                "without changing the requested controls. This is an estimate to "
                "validate, never permission to change a physical control silently."
            )))
        boundary_law = law_at(boundary.effective_gain)
        if law.ds != boundary_law.ds:
            unvalidated.append(UNVALIDATED_FOR_F[2])
            warnings.append(_domain_warning(
                WARN_DS_REGIME_CROSSED,
                {
                    "requested_effective_gain": requested_E,
                    "requested_ds": law.ds,
                    "evaluated_effective_gain": boundary.effective_gain,
                    "evaluated_ds": boundary.ds,
                    "requested_ds_regime": "base" if law.ds == DS_BASE else "shifted",
                    "evaluated_ds_regime": boundary.operating.ds_regime,
                },
                "same DS regime as requested coordinate",
                (
                    "The requested coordinate and nearest calibration boundary use "
                    "different DS regimes; the boundary estimate is unvalidated for F."
                )))
        evaluation_kind = EVALUATION_OUT_OF_DOMAIN_BOUNDARY
        out_of_domain = True
        between = False
        blend_weight = 0.0
        exact_flag = False
    elif exact is not None:
        fit = _evaluate_knot(exact, decoded_core)
        fits = (fit,)
        evaluated = _coordinates_from_knot(
            route, exact, kind=EVALUATION_EXACT_KNOT, requested_matches=True,
            bracket_low=exact.effective_gain, bracket_high=exact.effective_gain,
            blend_weight=0.0, ds_low=exact.operating.ds_regime,
            ds_high=exact.operating.ds_regime)
        evaluation_kind = EVALUATION_EXACT_KNOT
        out_of_domain = False
        between = False
        blend_weight = 0.0
        exact_flag = True
    else:
        low = max((k for k in knots if k.effective_gain < requested_E),
                  key=lambda k: k.effective_gain)
        high = min((k for k in knots if k.effective_gain > requested_E),
                   key=lambda k: k.effective_gain)
        # Asset knots are validated strictly ascending; there is no interior hole.
        between_knots_between = [k for k in knots if low.effective_gain < k.effective_gain < high.effective_gain]
        if between_knots_between:
            return _unsupported(
                asset, req, "path_hole_between_knots",
                detail={"bracket": [low.effective_gain, high.effective_gain]})
        weight = (requested_E - low.effective_gain) / float(high.effective_gain - low.effective_gain)
        fit_low = _evaluate_knot(low, decoded_core)
        fit_high = _evaluate_knot(high, decoded_core)
        fits = (fit_low, fit_high)
        blend_weight = float(weight)
        evaluated = EvaluatedCoordinates(
            route=route, effective_gain=requested_E,
            written_gain=law.written_gain, ds=law.ds, definition=FIXED_DEFINITION,
            evaluation_kind=EVALUATION_BETWEEN_KNOTS,
            requested_matches_evaluated=True,
            bracket_low_effective_gain=low.effective_gain,
            bracket_high_effective_gain=high.effective_gain,
            blend_weight=blend_weight,
            ds_regime_low=low.operating.ds_regime,
            ds_regime_high=high.operating.ds_regime)
        unvalidated.append(UNVALIDATED_FOR_F[0])
        warnings.append(_domain_warning(
            WARN_BETWEEN_KNOT,
            {
                "requested_effective_gain": requested_E,
                "evaluated_effective_gain": requested_E,
                "bracket_low_effective_gain": low.effective_gain,
                "bracket_high_effective_gain": high.effective_gain,
                "blend_weight": blend_weight,
                "unvalidated_for_f": True,
            },
            f"adjacent calibrated knots [{low.effective_gain}, {high.effective_gain}]",
            (
                "Response is a linear blend of predictions at the two adjacent "
                "calibrated operating knots and is flagged as an unvalidated estimate "
                "for F; it does not rewrite the requested coordinate or controls."
            )))
        if law_at(low.effective_gain).ds != law_at(high.effective_gain).ds:
            unvalidated.append(UNVALIDATED_FOR_F[2])
            warnings.append(_domain_warning(
                WARN_DS_REGIME_CROSSED,
                {
                    "requested_effective_gain": requested_E,
                    "bracket_low_effective_gain": low.effective_gain,
                    "bracket_low_ds": low.ds,
                    "bracket_high_effective_gain": high.effective_gain,
                    "bracket_high_ds": high.ds,
                    "requested_ds": law.ds,
                    "ds_regime_low": low.operating.ds_regime,
                    "ds_regime_high": high.operating.ds_regime,
                },
                "calibrated knots in the same DS regime",
                (
                    "The bracketing calibration knots use different DS regimes; the "
                    "between-knot estimate bridges that boundary and is flagged as "
                    "unvalidated for F."
                )))
        evaluation_kind = EVALUATION_BETWEEN_KNOTS
        out_of_domain = False
        between = True
        exact_flag = False

    # Combine responses (blend for between knots; single fit otherwise).
    if len(fits) == 1:
        broad = fits[0].broad_response_db
        incremental = fits[0].incremental_response_db
        delta = fits[0].delta_db
        weights = fits[0].basis_weights
        weights_sum = fits[0].weights_sum
        fitted = fits[0].fitted_drive_db
        residual = fits[0].residual_db
        residual_max = fits[0].residual_max_abs_db
        residual_rms = fits[0].residual_rms_db
        residual_worst = fits[0].residual_worst_bin
    else:
        t = float(blend_weight or 0.0)
        lo, hi = fits
        broad = tuple(a + t * (b - a)
                      for a, b in zip(lo.broad_response_db, hi.broad_response_db, strict=True))
        incremental = tuple(a + t * (b - a)
                            for a, b in zip(lo.incremental_response_db,
                                            hi.incremental_response_db, strict=True))
        delta = tuple(a + t * (b - a)
                      for a, b in zip(lo.delta_db, hi.delta_db, strict=True))
        weights = None
        weights_sum = None
        fitted = None
        residual = None
        worst_fit = max(fits, key=lambda f: f.residual_max_abs_db)
        residual_max = worst_fit.residual_max_abs_db
        residual_rms = worst_fit.residual_rms_db
        residual_worst = worst_fit.residual_worst_bin

    large_warning = _large_residual_warning(
        asset, fits, float(asset.warning_policy.large_residual_warn_db))
    if large_warning is not None:
        warnings.append(large_warning)

    unvalidated_tuple = tuple(dict.fromkeys(unvalidated))
    return PredictionResult(
        status="supported", reason=None, reasons=(), reason_details={},
        out_of_domain=out_of_domain, request=req,
        requested_coordinates=coords, evaluated_coordinates=evaluated,
        evaluation_kind=evaluation_kind, exact_knot=exact_flag,
        between_knots=between, blend_weight=blend_weight,
        weights=weights, weights_sum=weights_sum,
        fitted_drive_db=fitted, residual_db=residual,
        residual_max_abs_db=residual_max, residual_rms_db=residual_rms,
        residual_worst_bin=residual_worst,
        broad_response_db=broad, incremental_response_db=incremental,
        delta_db=delta, fits=fits, warnings=tuple(warnings),
        unvalidated_regions=unvalidated_tuple,
        unvalidated_for_f=bool(unvalidated_tuple),
        requested_drive_db=req.requested_drive_db,
        decoded_drive_db=req.decoded_drive_db,
        asset_sha256=asset.asset_sha256,
        calibration_revision=asset.calibration_revision,
        protocol_sha256=asset.protocol.sha256,
        solver=asset.solver.method,
    )




# --------------------------------------------------------------------------- v2 pure evaluator
def _drive_tuple(decoded: Sequence[float]) -> tuple[float, ...]:
    if isinstance(decoded, (str, bytes, bytearray)):
        raise DenseAssetV2Error("decoded drive must be a 256-element numeric sequence")
    try:
        values = list(decoded)
    except TypeError as exc:
        raise DenseAssetV2Error("decoded drive must be a 256-element numeric sequence") from exc
    if len(values) != BIN_COUNT:
        raise DenseAssetV2Error("decoded drive must have exactly 256 bins")
    out = []
    for i, v in enumerate(values):
        out.append(_assert_float(v, f"decoded_drive_db[{i}]"))
    return tuple(out)


def drive_features_v2(decoded: Sequence[float]) -> tuple[float, ...]:
    values = _drive_tuple(decoded)
    u = [values[k] / FEATURE_SCALE_DB for k in KNEE_BINS]
    return tuple(u + [x * x for x in u] + [u[i] * u[i + 1] for i in range(len(u) - 1)])


def drive_support_metrics_v2(decoded: Sequence[float]) -> tuple[float, float]:
    values = _drive_tuple(decoded)
    max_diff = 0.0
    for i in range(1, BIN_COUNT):
        d = abs(values[i] - values[i - 1])
        if d > max_diff:
            max_diff = d
    l2 = math.sqrt(sum(values[k] * values[k] for k in KNEE_BINS))
    return float(max_diff), float(l2)


def drive_support_mass_metrics_v2(decoded: Sequence[float]) -> tuple[float, float]:
    """Signed core-coordinate mass budgets: (sum(max(v,0)), sum(max(-v,0)))."""
    values = _drive_tuple(decoded)
    pos = sum(max(values[k], 0.0) for k in KNEE_BINS)
    neg = sum(max(-values[k], 0.0) for k in KNEE_BINS)
    return float(pos), float(neg)


def _smoothstep05(x: float, lo: float, hi: float) -> float:
    if not hi > lo:
        raise DenseAssetV2Error("smoothstep requires hi > lo")
    t = (float(x) - lo) / (hi - lo)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def _activation_for_term(term: V2DeepCutTerm, decoded: Sequence[float],
                         E: int) -> float:
    core = decoded[term.m_low_first_bin:term.m_low_last_bin + 1]
    m_low = sum(core) / float(term.m_low_last_bin - term.m_low_first_bin + 1)
    tail = decoded[term.m_tail_first_bin:term.m_tail_last_bin + 1]
    m_tail = sum(tail) / float(term.m_tail_last_bin - term.m_tail_first_bin + 1)
    c = term.alpha_constants
    if term.name == "deep_scoop_gain_extended":
        alpha_drive = (
            _smoothstep05(m_tail, c["alpha_tail_lo"], c["alpha_tail_hi"])
            * _smoothstep05(-m_low, c["alpha_lowmass_lo"], c["alpha_lowmass_hi"])
        )
        alpha_e = 1.0 - _smoothstep05(float(E), c["alpha_E_lo"], c["alpha_E_hi"])
        return float(alpha_drive * alpha_e)
    if term.name == "mixed_and_persistent_tail":
        core_full = decoded[2:42]
        min_core = min(core_full)
        max_core = max(core_full)
        a_mixed = (
            _smoothstep05(-min_core, c["alpha_mixed_min_lo"], c["alpha_mixed_min_hi"])
            * _smoothstep05(max_core, c["alpha_mixed_max_lo"], c["alpha_mixed_max_hi"])
            * _smoothstep05(m_tail, c["alpha_mixed_tailmean_lo"],
                            c["alpha_mixed_tailmean_hi"])
        )
        a_tail = (
            _smoothstep05(m_tail, c["alpha_tail_lo"], c["alpha_tail_hi"])
            * (1.0 - _smoothstep05(m_tail, c["alpha_tail_upper_lo"],
                                   c["alpha_tail_upper_hi"]))
            * _smoothstep05(-m_low, c["alpha_lowmass_lo"], c["alpha_lowmass_hi"])
        )
        alpha_drive = a_mixed + a_tail - a_mixed * a_tail
        alpha_e = 1.0 - _smoothstep05(float(E), c["alpha_E_lo"], c["alpha_E_hi"])
        return float(alpha_drive * alpha_e)
    raise DenseAssetV2Error(f"unknown deep-cut term {term.name!r}")


def deep_cut_activations_v2(calibration: DenseCalibrationV2 | Mapping[str, Any],
                            route: str, effective_gain: int,
                            decoded_drive_db: Sequence[float]) -> tuple[float, ...]:
    """Pure render-free per-term activation tuple in [0, 1] (C80 only)."""
    cal = validate_dense_v2(calibration)
    if route != "C80":
        return tuple(0.0 for _ in cal.deep_cut_corrections)
    if isinstance(effective_gain, bool) or not isinstance(effective_gain, int):
        raise DenseAssetV2Error("effective_gain must be an integer")
    decoded = _drive_tuple(decoded_drive_db)
    return tuple(_activation_for_term(term, decoded, int(effective_gain))
                 for term in cal.deep_cut_corrections)


def deep_cut_activation_v2(calibration: DenseCalibrationV2 | Mapping[str, Any],
                           route: str, effective_gain: int,
                           decoded_drive_db: Sequence[float]) -> float:
    """Legacy scalar diagnostic: sum of per-term activations."""
    return float(sum(deep_cut_activations_v2(calibration, route, effective_gain,
                                             decoded_drive_db)))


def _interpolate_term_correction(term: V2DeepCutTerm, E: int) -> tuple[float, ...]:
    knots = term.gain_knots
    if E <= knots[0].E:
        return knots[0].correction_db
    if E >= knots[-1].E:
        return knots[-1].correction_db
    for i in range(len(knots) - 1):
        a, b = knots[i], knots[i + 1]
        if a.E <= E <= b.E:
            w = _smoothstep05(float(E), float(a.E), float(b.E))
            return tuple(
                a.correction_db[k] + w * (b.correction_db[k] - a.correction_db[k])
                for k in range(BIN_COUNT))
    raise DenseAssetV2Error("gain knots do not cover effective gain")


def check_support_v2(support: V2Support, decoded: Sequence[float], *,
                     knot_gain: int) -> SupportCheckV2:
    values = _drive_tuple(decoded)
    fd, l2 = drive_support_metrics_v2(values)
    tol = support.tolerance_db
    for i, k in enumerate(KNEE_BINS):
        v = values[k]
        if v < support.min_db[i] - tol:
            return SupportCheckV2(
                knot_gain=knot_gain, passed=False, reason="support_coordinate_below_min",
                first_failing_coordinate=k, actual_value=v, limit_value=support.min_db[i],
                actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
        if v > support.max_db[i] + tol:
            return SupportCheckV2(
                knot_gain=knot_gain, passed=False, reason="support_coordinate_above_max",
                first_failing_coordinate=k, actual_value=v, limit_value=support.max_db[i],
                actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
    if fd > support.max_abs_first_difference_db + tol:
        where = max(range(1, BIN_COUNT), key=lambda i: abs(values[i] - values[i - 1]))
        return SupportCheckV2(
            knot_gain=knot_gain, passed=False, reason="support_first_difference_exceeded",
            first_failing_coordinate=where, actual_value=fd,
            limit_value=support.max_abs_first_difference_db,
            actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
    if l2 > support.max_l2_norm_db + tol:
        return SupportCheckV2(
            knot_gain=knot_gain, passed=False, reason="support_l2_exceeded",
            first_failing_coordinate=None, actual_value=l2,
            limit_value=support.max_l2_norm_db,
            actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
    pos_mass, neg_mass = drive_support_mass_metrics_v2(values)
    if pos_mass > support.max_positive_mass_db + tol:
        return SupportCheckV2(
            knot_gain=knot_gain, passed=False, reason="support_positive_mass_exceeded",
            first_failing_coordinate=None, actual_value=pos_mass,
            limit_value=support.max_positive_mass_db,
            actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
    if neg_mass > support.max_negative_mass_db + tol:
        return SupportCheckV2(
            knot_gain=knot_gain, passed=False, reason="support_negative_mass_exceeded",
            first_failing_coordinate=None, actual_value=neg_mass,
            limit_value=support.max_negative_mass_db,
            actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)
    return SupportCheckV2(
        knot_gain=knot_gain, passed=True, reason=None, first_failing_coordinate=None,
        actual_value=None, limit_value=None,
        actual_max_abs_first_difference_db=fd, actual_l2_norm_db=l2)


def _evaluate_weights_v2(weights: Sequence[Sequence[float]],
                         features: Sequence[float]) -> list[float]:
    out = [0.0] * BIN_COUNT
    for fi, feature in enumerate(features):
        if feature == 0.0:
            continue
        row = weights[fi]
        for bi in range(BIN_COUNT):
            out[bi] += float(feature) * row[bi]
    return out


def _delta_bracket(route_obj: V2Route, E: int) -> tuple[V2CoefficientKnot | None,
                                                       V2CoefficientKnot | None,
                                                       V2CoefficientKnot | None,
                                                       float, str | None]:
    knots = route_obj.coefficient_policy.knots
    if knots[0].gain > E:
        return None, None, None, 0.0, "gain_below_calibrated_range"
    if knots[-1].gain < E:
        return None, None, None, 0.0, "gain_above_calibrated_range"
    exact = next((k for k in knots if k.gain == E), None)
    if exact is not None:
        return exact, None, exact, 0.0, None
    low = max((k for k in knots if k.gain < E), key=lambda k: k.gain)
    high = min((k for k in knots if k.gain > E), key=lambda k: k.gain)
    return None, low, high, (E - low.gain) / float(high.gain - low.gain), None


def _regime_refusal(low_E: int, low_ds: int, high_E: int, high_ds: int,
                    E: int | None) -> str | None:
    low_shifted = low_ds != DS_BASE
    high_shifted = high_ds != DS_BASE
    if low_shifted != high_shifted:
        allowed = (low_E == SHIFT_GAIN_REFERENCE and low_ds == DS_BASE and high_shifted)
        if not allowed:
            return "ds_regime_boundary_not_interpolated"
    low_law = law_at(low_E)
    high_law = law_at(high_E)
    if low_law.ds_saturated != high_law.ds_saturated:
        return "ds_saturation_bend_not_interpolated"
    if low_law.ds_saturated or high_law.ds_saturated or (E is not None and E >= DS_SATURATION_START_E):
        return "ds_saturation_not_supported"
    return None


def predict_delta_v2(calibration: DenseCalibrationV2 | Mapping[str, Any], route: str,
                     effective_gain: int, decoded_drive_db: Sequence[float]) -> DeltaPredictionV2:
    """Predict the 256-bin driven-minus-neutral delta from a decoded drive."""
    cal = validate_dense_v2(calibration)
    if route not in cal.routes:
        raise DenseAssetV2Error(f"unsupported route {route!r}")
    if isinstance(effective_gain, bool) or not isinstance(effective_gain, int):
        raise DenseAssetV2Error("effective_gain must be an integer")
    E = int(effective_gain)
    decoded = _drive_tuple(decoded_drive_db)
    route_obj = cal.routes[route]
    activations = deep_cut_activations_v2(cal, route, E, decoded)
    base = dict(
        route=route, effective_gain=E, asset_sha256=cal.asset_sha256,
        bracket=None, exact_gain=False, used_knots=(), support_checks=(),
        feature_vector=None, delta_db=None, first_failing_coordinate=None,
        deep_cut_activations=activations,
        deep_cut_activation=float(sum(activations)),
    )

    def refuse(reason: str, *extra: str, **updates: Any) -> DeltaPredictionV2:
        vals = dict(base)
        vals.update(updates)
        return DeltaPredictionV2(status="unsupported", reason=reason,
                                 reasons=tuple(dict.fromkeys((reason,) + extra)), **vals)

    law = law_at(E)
    if not law.within_domain:
        return refuse("law_domain_unvalidated")
    if E >= DS_SATURATION_START_E or law.ds_saturated:
        return refuse("ds_saturation_not_supported")
    if route_obj.operating_law.delivery_max_E < E:
        return refuse("effective_gain_above_asset_maximum")
    pol = route_obj.coefficient_policy
    if pol.status != "supported":
        return refuse("route_delta_fallback")
    exact, low, high, weight, reason = _delta_bracket(route_obj, E)
    shifted_used = False
    if reason == "gain_above_calibrated_range" and pol.shifted_segment.mode == "use_12000_coefficients":
        sp = pol.shifted_segment
        if (sp.anchor_gain is not None and sp.min_effective_gain is not None
                and sp.max_effective_gain is not None
                and sp.min_effective_gain <= E <= sp.max_effective_gain):
            anchor_knot = next((k for k in pol.knots if k.gain == sp.anchor_gain), None)
            if anchor_knot is None:
                return refuse("shifted_segment_anchor_missing")
            reg = _regime_refusal(sp.anchor_gain, DS_BASE, sp.max_effective_gain,
                                  law_at(sp.max_effective_gain).ds, E)
            if reg is not None:
                return refuse(reg)
            used = (anchor_knot,)
            bracket = (sp.anchor_gain, sp.max_effective_gain, 0.0)
            exact_flag = False
            shifted_used = True
            reason = None
    if reason is not None:
        return refuse(reason)
    if exact is not None:
        used = (exact,)
        bracket = (E, E, 0.0)
        exact_flag = True
    elif not shifted_used:
        assert low is not None and high is not None
        reg = _regime_refusal(low.gain, law_at(low.gain).ds, high.gain,
                              law_at(high.gain).ds, E)
        if reg is not None:
            return refuse(reg, bracket=(low.gain, high.gain, weight))
        used = (low, high)
        bracket = (low.gain, high.gain, weight)
        exact_flag = False
    checks = tuple(check_support_v2(k.support, decoded, knot_gain=k.gain) for k in used)
    failed = [c for c in checks if not c.passed]
    if failed:
        first = failed[0]
        return refuse(first.reason or "support_failed", *[c.reason for c in failed if c.reason],
                      bracket=bracket, exact_gain=exact_flag, used_knots=tuple(k.gain for k in used),
                      support_checks=checks, first_failing_coordinate=first.first_failing_coordinate)
    features = drive_features_v2(decoded)
    if len(used) == 1:
        delta = _evaluate_weights_v2(used[0].weights, features)
    else:
        dlo = _evaluate_weights_v2(used[0].weights, features)
        dhi = _evaluate_weights_v2(used[1].weights, features)
        delta = [dlo[i] + weight * (dhi[i] - dlo[i]) for i in range(BIN_COUNT)]
    # enforce exact zero-drive identity independent of accumulation order
    if all(d == 0.0 for d in decoded):
        delta = [0.0] * BIN_COUNT
        activations = tuple(0.0 for _ in activations)
    else:
        for term, activation in zip(cal.deep_cut_corrections, activations, strict=True):
            if activation == 0.0:
                continue
            correction = _interpolate_term_correction(term, E)
            delta = [float(delta[k]) - activation * correction[k] for k in range(BIN_COUNT)]
    return DeltaPredictionV2(
        status="supported", reason=None, reasons=(), route=route, effective_gain=E,
        asset_sha256=cal.asset_sha256, bracket=bracket, exact_gain=exact_flag,
        used_knots=tuple(k.gain for k in used), support_checks=checks,
        feature_vector=features, delta_db=tuple(float(v) for v in delta),
        first_failing_coordinate=None, deep_cut_activations=activations,
        deep_cut_activation=float(sum(activations)))


def _interpolate_component(cal: DenseCalibrationV2, route: str, E: int, component: str
                           ) -> ComponentPredictionV2:
    if route not in cal.routes:
        raise DenseAssetV2Error(f"unsupported route {route!r}")
    if component not in ("knees", "base"):
        raise DenseAssetV2Error("component must be 'knees' or 'base'")
    if isinstance(E, bool) or not isinstance(E, int):
        raise DenseAssetV2Error("effective_gain must be an integer")
    route_obj = cal.routes[route]
    knots = route_obj.knee_knots if component == "knees" else route_obj.base_knots
    vals_attr = "values_dbfs" if component == "knees" else "values_db"
    base = dict(route=route, effective_gain=E, component=component,
                asset_sha256=cal.asset_sha256, bracket=None, exact_gain=False,
                used_knots=(), values=None)

    def refuse(reason: str, *extra: str, **updates: Any) -> ComponentPredictionV2:
        v = dict(base)
        v.update(updates)
        return ComponentPredictionV2(status="unsupported", reason=reason,
                                     reasons=tuple(dict.fromkeys((reason,) + extra)), **v)

    law = law_at(E)
    if not law.within_domain:
        return refuse("law_domain_unvalidated")
    if E >= DS_SATURATION_START_E or law.ds_saturated:
        return refuse("ds_saturation_not_supported")
    if route_obj.operating_law.delivery_max_E < E:
        return refuse("effective_gain_above_asset_maximum")
    if E < knots[0].E:
        return refuse("effective_gain_below_path_support")
    if E > knots[-1].E:
        return refuse("effective_gain_above_path_support")
    exact = next((k for k in knots if k.E == E), None)
    if exact is not None:
        vals = tuple(float(v) for v in getattr(exact, vals_attr))
        return ComponentPredictionV2(
            status="supported", reason=None, reasons=(), route=route, effective_gain=E,
            component=component, asset_sha256=cal.asset_sha256,
            bracket=(E, E, 0.0), exact_gain=True, used_knots=(E,), values=vals)
    low = max((k for k in knots if k.E < E), key=lambda k: k.E)
    high = min((k for k in knots if k.E > E), key=lambda k: k.E)
    between = [k for k in knots if low.E < k.E < high.E]
    if between:
        return refuse("path_hole_between_knots")
    reg = _regime_refusal(low.E, low.ds, high.E, high.ds, E)
    if reg is not None:
        return refuse(reg, bracket=(low.E, high.E, (E - low.E) / float(high.E - low.E)))
    weight = (E - low.E) / float(high.E - low.E)
    a = getattr(low, vals_attr)
    b = getattr(high, vals_attr)
    vals = tuple(float(x) + weight * (float(y) - float(x)) for x, y in zip(a, b, strict=True))
    return ComponentPredictionV2(
        status="supported", reason=None, reasons=(), route=route, effective_gain=E,
        component=component, asset_sha256=cal.asset_sha256,
        bracket=(low.E, high.E, float(weight)), exact_gain=False,
        used_knots=(low.E, high.E), values=vals)


def predict_knees_v2(calibration: Any, route: str, effective_gain: int) -> ComponentPredictionV2:
    return _interpolate_component(validate_dense_v2(calibration), route, effective_gain, "knees")


def predict_base_v2(calibration: Any, route: str, effective_gain: int) -> ComponentPredictionV2:
    return _interpolate_component(validate_dense_v2(calibration), route, effective_gain, "base")

__all__ = [
    "INPUT_COUNT", "OUTPUT_COUNT", "WARNING_STAGE", "WARNING_CODES",
    "WARN_BETWEEN_KNOT", "WARN_OUT_OF_DOMAIN_BOUNDARY", "WARN_DS_REGIME_CROSSED",
    "WARN_LARGE_RESIDUAL",
    "REASON_ROUTE_NOT_CALIBRATED", "REASON_DEFINITION_NOT_CALIBRATED",
    "REASON_OPERATING_POINT_NOT_LAW_CONSISTENT", "REASON_LAW_DOMAIN_UNVALIDATED",
    "EVALUATION_EXACT_KNOT", "EVALUATION_BETWEEN_KNOTS",
    "EVALUATION_OUT_OF_DOMAIN_BOUNDARY",
    "PredictorIntegrityError", "RequestedCoordinates", "EvaluatedCoordinates",
    "PredictionWarning", "PredictionRequest", "KnotFitResult", "PredictionResult",
    "make_prediction_request", "fit_broad_drive", "predict_delta",
]


# --------------------------------------------------------------------------- prediction availability trace helper
def stage_availabilities(calibration: Any, route: str, E: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for component, fn in (("knees", predict_knees_v2), ("base", predict_base_v2)):
        try:
            pred = fn(calibration, route, int(E))
            out[component] = {
                "status": pred.status,
                "reason": pred.reason,
                "reasons": list(pred.reasons),
                "component": pred.component,
                "route": pred.route,
                "effective_gain": pred.effective_gain,
                "bracket": jsonable(pred.bracket),
                "exact_gain": bool(pred.exact_gain),
                "used_knots": list(pred.used_knots),
                "values": (None if pred.values is None
                           else [float(v) for v in pred.values]),
            }
        except (DenseAssetV2Error, ValueError, TypeError) as exc:
            out[component] = {"status": "error", "reason": "calibration_error",
                              "detail": str(exc)}
    return out


# --------------------------------------------------------------------------- prediction input validation
def validate_prediction_input(inputs: CompositionInputs) -> tuple[list[float], list[float], list[float]]:
    pred = inputs.prediction
    if pred is None or pred.status not in ("supported",
                                           "out_of_domain_boundary_evaluation"):
        raise CompositionRefusal(
            "no_computable_estimate", stage="prediction",
            detail="the driven response estimate is unavailable or unsupported",
            details={"reason": getattr(pred, "reason", None)})
    if pred.target_spectrum_db is None or pred.neutral_base_db is None \
            or pred.predicted_delta_db is None:
        raise CompositionRefusal(
            "no_computable_estimate", stage="prediction",
            detail="target spectrum, neutral response or predicted delta is missing")
    try:
        target = list(_validate_spectrum_tuple(pred.target_spectrum_db, "target_spectrum_db"))
        base = list(_validate_spectrum_tuple(pred.neutral_base_db, "neutral_base_db"))
        delta = list(_validate_spectrum_tuple(pred.predicted_delta_db, "predicted_delta_db"))
    except CompositionRefusal as exc:
        raise CompositionRefusal("no_computable_estimate", stage="prediction",
                                 detail=exc.detail, cause=exc.cause) from exc
    if pred.predicted_response_db is not None:
        try:
            response = list(_validate_spectrum_tuple(pred.predicted_response_db,
                                              "predicted_response_db"))
        except CompositionRefusal as exc:
            raise CompositionRefusal("inconsistent_prediction_contract", stage="prediction",
                                     detail=exc.detail) from exc
        worst = max(abs(response[k] - (base[k] + delta[k])) for k in range(BIN_COUNT))
        if worst > 1.0e-7:
            raise CompositionRefusal(
                "inconsistent_prediction_contract", stage="prediction",
                detail="predicted response does not equal neutral base + predicted delta",
                details={"max_abs_diff": worst})
    return target, base, delta


def _validate_spectrum_tuple(values: Any, label: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} must be a 256-bin sequence")
    if len(values) != BIN_COUNT:
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} has {len(values)} bins, expected 256")
    out = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or value is None:
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is not a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is not numeric") from None
        if not math.isfinite(number):
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is non-finite")
        out.append(number)
    return tuple(out)
