#!/usr/bin/env python3
"""Strict loader and validator for the packaged dense-response predictor asset.

The asset packages only generic calibrated numerical data needed by the 92I
predictor: per route and operating knot, a set of basis decoded drives, their
measured broad driven-minus-neutral responses, and the paired central slopes.
No NAM identifiers, target profiles, private paths, renderer calls or KRIG
render outputs are part of the asset.

The packaged revision carries one shared driven-minus-neutral response model
at effective gains 6000, 10000 and 13500 for both physical routes (C80 and
Direct).  Route-specific neutral bases and knees stay in the separate v2
calibration asset; cabinet routing and Direct composition remain route
specific.  Only redistributable generic numerical tables are packaged, and
the exact canonical asset digest is pinned in :data:`APPROVED_ASSET_SHA256`.

This module owns all disk/resource access and integrity validation for the
asset.  The pure prediction function lives in
:mod:`nam2krig.conversion.predictor`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from ..dense_asset_v2 import (
    DS_BASE,
    DS_SATURATION_START_E,
    FIXED_AMP_VOLUME,
    FIXED_DEFINITION,
    FIXED_RIG_VOLUME,
    LAW_DOMAIN_END,
    LAW_DOMAIN_START,
    MEASUREMENT_GATE_OPEN,
    UNIT_1408_0_EXPECTED,
    law_at,
)
from ..dense_prediction import DenseCalibrationError
from ..dense_types import BINARY_RATE_HZ, BIN_COUNT, DI_SHA256, KNEE_BINS

SCHEMA = "nam2krig.dense.predictor.v1"
SCHEMA_VERSION = 1
ASSET_VERSION = "dense-predictor-v1"
ASSET_FILENAME = "dense_predictor_v1.json"
CALIBRATION_REVISION = "dense-predictor-rev1"

PROTOCOL_VERSION = "flat-di441-open-gate-44k1/v1"
PROTOCOL_SHA256 = "7800ccac9d2702c8f4e19cc2470d5a61a3f93722ca5d71b00bae621cf3e0f5d2"
PROTOCOL_DESCRIPTION = "DI441 open-gate 44.1 kHz flat driven-minus-neutral power response"
FREQUENCY_FORMULA = "k * 44100 / 512"

INPUT_COUNT = len(KNEE_BINS)  # 40
OUTPUT_COUNT = BIN_COUNT  # 256

UNITS: dict[str, str] = {
    "basis_drives": "dB decoded 0x11 drive bins 2..41",
    "basis_responses": "dB power driven-minus-neutral bins 0..255",
    "central_slopes": (
        "dB output power per dB decoded drive input; rows input bins 2..41, "
        "columns output bins 0..255"
    ),
}

BETWEEN_KNOT_RULE = "linear_blend_of_endpoint_predictions_in_effective_gain"
OUT_OF_RANGE_RULE = "nearest_same_route_boundary_estimate_preserve_requested_controls"
DS_REGIME_RULE = "warn_and_estimate_never_rewrite_controls"
UNVALIDATED_FOR_F = (
    "between_knot_effective_gain",
    "out_of_domain_boundary_estimate",
    "ds_regime_boundary_crossing",
)

SOLVER_NAME = "simplex_nonnegative_least_squares"
SOLVER_METHOD = "primal_active_set_qp"
SOLVER_OBJECTIVE = "minimize_sum_squared_residual_over_40_decoded_drive_inputs"
SOLVER_CONSTRAINTS = "weights >= 0 and sum(weights) = 1"
SOLVER_TOLERANCE = 1.0e-12

LARGE_RESIDUAL_METRIC = "max_abs_db_over_40_inputs"
LARGE_RESIDUAL_WARN_DB = 2.0
LARGE_RESIDUAL_ACTION = "warn_and_continue"
LARGE_RESIDUAL_NOTE = (
    "Diagnostic warning only; 2 dB and 5 dB groups are research diagnostics, "
    "never rejection or coverage thresholds."
)

VALIDATION_EXACT_KNOTS = "validated_on_frozen_implementation_records"
VALIDATION_UNVALIDATED = "unvalidated_for_f"

ROUTE_NAMES = ("C80", "Direct")
PACKAGED_RESOURCE_PACKAGE = "nam2krig.calibration_assets"
PACKAGED_RESOURCE_NAME = f"{PACKAGED_RESOURCE_PACKAGE}/{ASSET_FILENAME}"

#: Set by the frozen package export (digest of the exact canonical asset bytes).
APPROVED_ASSET_SHA256: str | None = "cc4a9265430e0dc24b68f87f66baa78047323fa0437448cff480f24ff4ca4ec3"

_FORBIDDEN_TEXT = (
    "out" + "/" + "research", "handover" + "/", "/" + "Users" + "/",
    "\\" + "Users" + "\\", "." + "krig", "." + "nam", "." + "wav",
    "." + "kpreset", "zamphenom", "render" + "_krig", "native" + "_render",
    "sealed_" + "holdout", "sealed_" + "validation", "http" + "://", "https" + "://",
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:/;()+*=-]+$")


class PredictorCalibrationError(DenseCalibrationError):
    """Missing, malformed, non-canonical, corrupt or unsupported asset."""


class PredictorCalibrationMissingError(PredictorCalibrationError):
    """The requested calibration resource/file does not exist (not out-of-domain)."""

    kind = "missing_calibration_file"

    def __init__(self, location: str, message: str | None = None):
        self.location = str(location)
        self.missing_path = self.location
        super().__init__(message or f"predictor calibration asset not found: {self.location}")


# --------------------------------------------------------------------------- records
@dataclass(frozen=True, kw_only=True)
class OperatingPointMetadata:
    effective_gain: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int

    @property
    def ds_regime(self) -> str:
        return "base" if self.ds == DS_BASE else "shifted"

    def as_dict(self) -> dict[str, int]:
        return {
            "effective_gain": self.effective_gain,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
            "amp_volume": self.amp_volume,
            "rig_volume": self.rig_volume,
            "gate": self.gate,
            "unit_1408_0": self.unit_1408_0,
        }


@dataclass(frozen=True, kw_only=True)
class DensePredictorKnot:
    operating: OperatingPointMetadata
    basis_count: int
    input_count: int
    output_count: int
    basis_drives: tuple[tuple[float, ...], ...]
    basis_responses: tuple[tuple[float, ...], ...]
    central_slopes: tuple[tuple[float, ...], ...]
    basis_drives_sha256: str
    basis_responses_sha256: str
    central_slopes_sha256: str

    @property
    def effective_gain(self) -> int:
        return self.operating.effective_gain

    @property
    def written_gain(self) -> int:
        return self.operating.written_gain

    @property
    def ds(self) -> int:
        return self.operating.ds

    @property
    def definition(self) -> int:
        return self.operating.definition


@dataclass(frozen=True, kw_only=True)
class DensePredictorRoute:
    route: str
    knot_count: int
    knots: tuple[DensePredictorKnot, ...]

    def knot(self, effective_gain: int) -> DensePredictorKnot | None:
        return next((k for k in self.knots if k.effective_gain == effective_gain), None)

    @property
    def min_effective_gain(self) -> int:
        return self.knots[0].effective_gain

    @property
    def max_effective_gain(self) -> int:
        return self.knots[-1].effective_gain


@dataclass(frozen=True, kw_only=True)
class PredictorUnits:
    basis_drives: str
    basis_responses: str
    central_slopes: str


@dataclass(frozen=True, kw_only=True)
class PredictorProtocol:
    version: str
    sha256: str
    description: str
    stimulus_sha256: str


@dataclass(frozen=True, kw_only=True)
class PredictorInterpolation:
    between_knots: str
    out_of_range: str
    ds_regime_boundary: str
    unvalidated_for_f: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class PredictorSolver:
    name: str
    method: str
    objective: str
    constraints: str
    tolerance: float


@dataclass(frozen=True, kw_only=True)
class PredictorWarningPolicy:
    large_residual_metric: str
    large_residual_warn_db: float
    large_residual_action: str
    note: str


@dataclass(frozen=True, kw_only=True)
class PredictorValidationNotes:
    exact_knots: str
    between_knots: str
    out_of_domain_boundary: str


@dataclass(frozen=True, kw_only=True)
class DensePredictorAsset:
    schema: str
    schema_version: int
    asset_version: str
    calibration_revision: str
    binary_rate_hz: int
    bins: int
    input_bins: tuple[int, ...]
    frequency_formula: str
    units: PredictorUnits
    protocol: PredictorProtocol
    interpolation: PredictorInterpolation
    solver: PredictorSolver
    warning_policy: PredictorWarningPolicy
    validation: PredictorValidationNotes
    routes: Mapping[str, DensePredictorRoute]
    asset_sha256: str


# --------------------------------------------------------------------------- JSON helpers
def _canonical_bytes(data: Any) -> bytes:
    try:
        text = json.dumps(data, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PredictorCalibrationError(f"asset is not finite JSON data: {exc}") from exc
    return (text + "\n").encode("utf-8")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise PredictorCalibrationError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> Any:
    raise PredictorCalibrationError(f"nonfinite JSON constant {value!r} is not allowed")


def _parse_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise PredictorCalibrationError(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise PredictorCalibrationError(f"nonfinite JSON number {text!r} is not allowed")
    return value


def _parse_strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PredictorCalibrationError(f"asset is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant, parse_float=_parse_finite)
    except PredictorCalibrationError:
        raise
    except (ValueError, TypeError) as exc:
        raise PredictorCalibrationError(f"asset JSON is invalid: {exc}") from exc


def _require_exact_keys(obj: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise PredictorCalibrationError(f"{label} must be an object")
    actual = set(obj.keys())
    if actual != set(keys):
        missing = sorted(set(keys) - actual)
        extra = sorted(str(k) for k in actual - set(keys))
        raise PredictorCalibrationError(f"{label} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _assert_int(value: Any, label: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PredictorCalibrationError(f"{label} must be an integer")
    if nonnegative and value < 0:
        raise PredictorCalibrationError(f"{label} must be >= 0")
    return int(value)


def _assert_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PredictorCalibrationError(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise PredictorCalibrationError(f"{label} is not finite") from exc
    if not math.isfinite(out):
        raise PredictorCalibrationError(f"{label} must be finite")
    return out


def _assert_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise PredictorCalibrationError(f"{label} must be a lowercase 64-char sha256")
    return value


def _assert_text(value: Any, label: str, *, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise PredictorCalibrationError(f"{label} must be a non-empty bounded string")
    if not _SAFE_LABEL.match(value):
        raise PredictorCalibrationError(f"{label} contains unsupported characters")
    lower = value.lower()
    for needle in _FORBIDDEN_TEXT:
        if needle.lower() in lower:
            raise PredictorCalibrationError(f"{label} leaks a private/forbidden reference")
    return value


def _coerce_matrix(value: Any, rows: int, cols: int, label: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise PredictorCalibrationError(f"{label} must be a {rows}x{cols} matrix")
    out: list[tuple[float, ...]] = []
    for i, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise PredictorCalibrationError(f"{label}[{i}] must have exactly {cols} finite numbers")
        out.append(tuple(_assert_float(v, f"{label}[{i}][{j}]") for j, v in enumerate(row)))
    return tuple(out)


def _matrix_sha256_f64le(rows: Sequence[Sequence[float]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(struct.pack(f"<{len(row)}d", *(float(v) for v in row)))
    return h.hexdigest()


def matrix_sha256_f64le(rows: Sequence[Sequence[float]]) -> str:
    """Public deterministic row-major little-endian float64 digest."""
    return _matrix_sha256_f64le(rows)


# --------------------------------------------------------------------------- schema
_ROOT_KEYS = frozenset({
    "schema", "schema_version", "asset_version", "calibration_revision",
    "binary_rate_hz", "bins", "input_bins", "frequency_formula", "units", "protocol",
    "interpolation", "solver", "warning_policy", "validation", "routes",
})
_UNITS_KEYS = frozenset({"basis_drives", "basis_responses", "central_slopes"})
_PROTOCOL_KEYS = frozenset({"version", "sha256", "description", "stimulus_sha256"})
_INTERPOLATION_KEYS = frozenset({"between_knots", "out_of_range", "ds_regime_boundary",
                                 "unvalidated_for_f"})
_SOLVER_KEYS = frozenset({"name", "method", "objective", "constraints", "tolerance"})
_WARNING_KEYS = frozenset({"large_residual_metric", "large_residual_warn_db",
                           "large_residual_action", "note"})
_VALIDATION_KEYS = frozenset({"exact_knots", "between_knots", "out_of_domain_boundary"})
_ROUTE_KEYS = frozenset({"route", "knot_count", "knots"})
_KNOT_KEYS = frozenset({
    "effective_gain", "written_gain", "ds", "definition", "amp_volume", "rig_volume",
    "gate", "unit_1408_0", "basis_count", "input_count", "output_count",
    "basis_drives", "basis_responses", "central_slopes",
    "basis_drives_sha256", "basis_responses_sha256", "central_slopes_sha256",
})
_PARTS_KNOT_KEYS = frozenset({"effective_gain", "basis_drives", "basis_responses",
                              "central_slopes"})


def _validate_metadata(data: Mapping[str, Any]) -> None:
    if data["schema"] != SCHEMA:
        raise PredictorCalibrationError(f"schema must be {SCHEMA!r}")
    if _assert_int(data["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise PredictorCalibrationError(f"schema_version must be {SCHEMA_VERSION}")
    if data["asset_version"] != ASSET_VERSION:
        raise PredictorCalibrationError(f"asset_version must be {ASSET_VERSION!r}")
    revision = data["calibration_revision"]
    if not isinstance(revision, str) or not revision or len(revision) > 100:
        raise PredictorCalibrationError("calibration_revision must be a non-empty bounded string")
    if not re.match(r"^[A-Za-z0-9_.-]+$", revision):
        raise PredictorCalibrationError("calibration_revision contains unsupported characters")
    if _assert_int(data["binary_rate_hz"], "binary_rate_hz") != BINARY_RATE_HZ:
        raise PredictorCalibrationError(f"binary_rate_hz must be {BINARY_RATE_HZ}")
    if _assert_int(data["bins"], "bins") != BIN_COUNT:
        raise PredictorCalibrationError(f"bins must be {BIN_COUNT}")
    ib = data["input_bins"]
    if (not isinstance(ib, list) or len(ib) != INPUT_COUNT
            or any(isinstance(v, bool) or not isinstance(v, int) for v in ib)
            or tuple(ib) != KNEE_BINS):
        raise PredictorCalibrationError("input_bins must be exactly [2..41]")
    if data["frequency_formula"] != FREQUENCY_FORMULA:
        raise PredictorCalibrationError("frequency_formula mismatch")

    units = _require_exact_keys(data["units"], _UNITS_KEYS, "units")
    for key, want in UNITS.items():
        if units[key] != want:
            raise PredictorCalibrationError(f"units.{key} mismatch")
    protocol = _require_exact_keys(data["protocol"], _PROTOCOL_KEYS, "protocol")
    if protocol["version"] != PROTOCOL_VERSION:
        raise PredictorCalibrationError("protocol.version mismatch")
    if _assert_sha(protocol["sha256"], "protocol.sha256") != PROTOCOL_SHA256:
        raise PredictorCalibrationError("protocol.sha256 does not match frozen protocol")
    if protocol["description"] != PROTOCOL_DESCRIPTION:
        raise PredictorCalibrationError("protocol.description mismatch")
    if _assert_sha(protocol["stimulus_sha256"], "protocol.stimulus_sha256") != DI_SHA256:
        raise PredictorCalibrationError("protocol.stimulus_sha256 mismatch")

    interp = _require_exact_keys(data["interpolation"], _INTERPOLATION_KEYS, "interpolation")
    if interp["between_knots"] != BETWEEN_KNOT_RULE:
        raise PredictorCalibrationError("interpolation.between_knots mismatch")
    if interp["out_of_range"] != OUT_OF_RANGE_RULE:
        raise PredictorCalibrationError("interpolation.out_of_range mismatch")
    if interp["ds_regime_boundary"] != DS_REGIME_RULE:
        raise PredictorCalibrationError("interpolation.ds_regime_boundary mismatch")
    uf = interp["unvalidated_for_f"]
    if (not isinstance(uf, list) or len(uf) != len(UNVALIDATED_FOR_F)
            or any(not isinstance(v, str) for v in uf)
            or tuple(uf) != UNVALIDATED_FOR_F):
        raise PredictorCalibrationError("interpolation.unvalidated_for_f mismatch")

    solver = _require_exact_keys(data["solver"], _SOLVER_KEYS, "solver")
    if solver["name"] != SOLVER_NAME:
        raise PredictorCalibrationError("solver.name mismatch")
    if solver["method"] != SOLVER_METHOD:
        raise PredictorCalibrationError("solver.method mismatch")
    if solver["objective"] != SOLVER_OBJECTIVE:
        raise PredictorCalibrationError("solver.objective mismatch")
    if solver["constraints"] != SOLVER_CONSTRAINTS:
        raise PredictorCalibrationError("solver.constraints mismatch")
    tol = _assert_float(solver["tolerance"], "solver.tolerance")
    if tol != SOLVER_TOLERANCE:
        raise PredictorCalibrationError("solver.tolerance mismatch")

    wp = _require_exact_keys(data["warning_policy"], _WARNING_KEYS, "warning_policy")
    if wp["large_residual_metric"] != LARGE_RESIDUAL_METRIC:
        raise PredictorCalibrationError("warning_policy.large_residual_metric mismatch")
    thr = _assert_float(wp["large_residual_warn_db"], "warning_policy.large_residual_warn_db")
    if not 0.0 < thr <= 100.0:
        raise PredictorCalibrationError("warning_policy.large_residual_warn_db out of range")
    if wp["large_residual_action"] != LARGE_RESIDUAL_ACTION:
        raise PredictorCalibrationError("warning_policy.large_residual_action mismatch")
    if wp["note"] != LARGE_RESIDUAL_NOTE:
        raise PredictorCalibrationError("warning_policy.note mismatch")

    notes = _require_exact_keys(data["validation"], _VALIDATION_KEYS, "validation")
    if notes["exact_knots"] != VALIDATION_EXACT_KNOTS:
        raise PredictorCalibrationError("validation.exact_knots mismatch")
    if notes["between_knots"] != VALIDATION_UNVALIDATED:
        raise PredictorCalibrationError("validation.between_knots mismatch")
    if notes["out_of_domain_boundary"] != VALIDATION_UNVALIDATED:
        raise PredictorCalibrationError("validation.out_of_domain_boundary mismatch")


def _validate_knot(raw: Any, route: str, index: int) -> DensePredictorKnot:
    label = f"routes.{route}.knots[{index}]"
    k = _require_exact_keys(raw, _KNOT_KEYS, label)
    E = _assert_int(k["effective_gain"], f"{label}.effective_gain")
    if not (LAW_DOMAIN_START <= E <= LAW_DOMAIN_END) or E >= DS_SATURATION_START_E:
        raise PredictorCalibrationError(f"{label}.effective_gain outside non-saturated law domain")
    law = law_at(E)
    written = _assert_int(k["written_gain"], f"{label}.written_gain")
    ds = _assert_int(k["ds"], f"{label}.ds")
    definition = _assert_int(k["definition"], f"{label}.definition")
    amp_volume = _assert_int(k["amp_volume"], f"{label}.amp_volume")
    rig_volume = _assert_int(k["rig_volume"], f"{label}.rig_volume")
    gate = _assert_int(k["gate"], f"{label}.gate")
    unit = _assert_int(k["unit_1408_0"], f"{label}.unit_1408_0")
    if written != law.written_gain:
        raise PredictorCalibrationError(f"{label}.written_gain does not match frozen law")
    if ds != law.ds:
        raise PredictorCalibrationError(f"{label}.ds does not match frozen law")
    if definition != FIXED_DEFINITION:
        raise PredictorCalibrationError(f"{label}.definition must be {FIXED_DEFINITION}")
    if amp_volume != FIXED_AMP_VOLUME:
        raise PredictorCalibrationError(f"{label}.amp_volume must be {FIXED_AMP_VOLUME}")
    if rig_volume != FIXED_RIG_VOLUME:
        raise PredictorCalibrationError(f"{label}.rig_volume must be {FIXED_RIG_VOLUME}")
    if gate != MEASUREMENT_GATE_OPEN:
        raise PredictorCalibrationError(f"{label}.gate must be open measurement gate 0")
    if unit != UNIT_1408_0_EXPECTED:
        raise PredictorCalibrationError(f"{label}.unit_1408_0 must be 1")

    basis_count = _assert_int(k["basis_count"], f"{label}.basis_count")
    input_count = _assert_int(k["input_count"], f"{label}.input_count")
    output_count = _assert_int(k["output_count"], f"{label}.output_count")
    if basis_count < 1:
        raise PredictorCalibrationError(f"{label}.basis_count must be >= 1")
    if input_count != INPUT_COUNT:
        raise PredictorCalibrationError(f"{label}.input_count must be {INPUT_COUNT}")
    if output_count != OUTPUT_COUNT:
        raise PredictorCalibrationError(f"{label}.output_count must be {OUTPUT_COUNT}")
    drives = _coerce_matrix(k["basis_drives"], basis_count, INPUT_COUNT,
                            f"{label}.basis_drives")
    responses = _coerce_matrix(k["basis_responses"], basis_count, OUTPUT_COUNT,
                               f"{label}.basis_responses")
    slopes = _coerce_matrix(k["central_slopes"], INPUT_COUNT, OUTPUT_COUNT,
                            f"{label}.central_slopes")
    dsha = _assert_sha(k["basis_drives_sha256"], f"{label}.basis_drives_sha256")
    rsha = _assert_sha(k["basis_responses_sha256"], f"{label}.basis_responses_sha256")
    ssha = _assert_sha(k["central_slopes_sha256"], f"{label}.central_slopes_sha256")
    if dsha != _matrix_sha256_f64le(drives):
        raise PredictorCalibrationError(f"{label}.basis_drives_sha256 mismatch")
    if rsha != _matrix_sha256_f64le(responses):
        raise PredictorCalibrationError(f"{label}.basis_responses_sha256 mismatch")
    if ssha != _matrix_sha256_f64le(slopes):
        raise PredictorCalibrationError(f"{label}.central_slopes_sha256 mismatch")
    if any(row[0] != 0.0 for row in responses):
        raise PredictorCalibrationError(f"{label}.basis_responses DC bin 0 must be 0.0 dB")
    if any(row[0] != 0.0 for row in slopes):
        raise PredictorCalibrationError(f"{label}.central_slopes DC bin 0 must be 0.0 dB")
    return DensePredictorKnot(
        operating=OperatingPointMetadata(
            effective_gain=E, written_gain=written, ds=ds, definition=definition,
            amp_volume=amp_volume, rig_volume=rig_volume, gate=gate,
            unit_1408_0=unit),
        basis_count=basis_count, input_count=input_count, output_count=output_count,
        basis_drives=drives, basis_responses=responses, central_slopes=slopes,
        basis_drives_sha256=dsha, basis_responses_sha256=rsha,
        central_slopes_sha256=ssha)


def _validate_route(raw: Any, route: str) -> DensePredictorRoute:
    label = f"routes.{route}"
    r = _require_exact_keys(raw, _ROUTE_KEYS, label)
    if r["route"] != route:
        raise PredictorCalibrationError(f"{label}.route must match key {route!r}")
    knot_count = _assert_int(r["knot_count"], f"{label}.knot_count")
    knots_raw = r["knots"]
    if not isinstance(knots_raw, list) or not knots_raw or len(knots_raw) != knot_count:
        raise PredictorCalibrationError(f"{label}.knots count mismatch")
    knots: list[DensePredictorKnot] = []
    prev: int | None = None
    for index, item in enumerate(knots_raw):
        knot = _validate_knot(item, route, index)
        if prev is not None and knot.effective_gain <= prev:
            raise PredictorCalibrationError(
                f"{label}.knots effective_gain must be strictly ascending")
        prev = knot.effective_gain
        knots.append(knot)
    return DensePredictorRoute(route=route, knot_count=knot_count, knots=tuple(knots))


def validate_predictor_asset(data: Any) -> DensePredictorAsset:
    """Validate an asset mapping and return immutable typed records (no disk I/O)."""
    if isinstance(data, DensePredictorAsset):
        return data
    root = _require_exact_keys(data, _ROOT_KEYS, "predictor asset")
    _validate_metadata(root)
    routes_raw = root["routes"]
    if (not isinstance(routes_raw, Mapping)
            or set(routes_raw.keys()) != set(ROUTE_NAMES)):
        raise PredictorCalibrationError("routes must contain exactly C80 and Direct")
    routes = {name: _validate_route(routes_raw[name], name) for name in ROUTE_NAMES}
    digest = hashlib.sha256(_canonical_bytes(root)).hexdigest()
    return DensePredictorAsset(
        schema=SCHEMA, schema_version=SCHEMA_VERSION, asset_version=ASSET_VERSION,
        calibration_revision=root["calibration_revision"],
        binary_rate_hz=BINARY_RATE_HZ, bins=BIN_COUNT, input_bins=KNEE_BINS,
        frequency_formula=FREQUENCY_FORMULA,
        units=PredictorUnits(**{k: root["units"][k] for k in UNITS}),
        protocol=PredictorProtocol(
            version=root["protocol"]["version"], sha256=root["protocol"]["sha256"],
            description=root["protocol"]["description"],
            stimulus_sha256=root["protocol"]["stimulus_sha256"]),
        interpolation=PredictorInterpolation(
            between_knots=root["interpolation"]["between_knots"],
            out_of_range=root["interpolation"]["out_of_range"],
            ds_regime_boundary=root["interpolation"]["ds_regime_boundary"],
            unvalidated_for_f=tuple(root["interpolation"]["unvalidated_for_f"])),
        solver=PredictorSolver(
            name=root["solver"]["name"], method=root["solver"]["method"],
            objective=root["solver"]["objective"],
            constraints=root["solver"]["constraints"],
            tolerance=float(root["solver"]["tolerance"])),
        warning_policy=PredictorWarningPolicy(
            large_residual_metric=root["warning_policy"]["large_residual_metric"],
            large_residual_warn_db=float(root["warning_policy"]["large_residual_warn_db"]),
            large_residual_action=root["warning_policy"]["large_residual_action"],
            note=root["warning_policy"]["note"]),
        validation=PredictorValidationNotes(**{k: root["validation"][k] for k in _VALIDATION_KEYS}),
        routes=routes, asset_sha256=digest)


def serialize_predictor_asset(data: Any) -> bytes:
    """Validate and serialize an asset as canonical UTF-8 JSON + one trailing LF."""
    validate_predictor_asset(data)
    return _canonical_bytes(data)


def load_predictor_asset_bytes(raw: bytes, expected_sha256: str | None = None) -> DensePredictorAsset:
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _HEX64.match(expected.lower()):
        raise PredictorCalibrationError("predictor asset is not approved (no pinned sha256)")
    expected = expected.lower()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise PredictorCalibrationError(
            f"predictor asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _parse_strict_json(raw)
    if _canonical_bytes(parsed) != raw:
        raise PredictorCalibrationError(
            "predictor asset bytes are not canonical UTF-8 JSON with one trailing LF")
    asset = validate_predictor_asset(parsed)
    if asset.asset_sha256 != actual:
        raise PredictorCalibrationError("internal predictor asset digest mismatch")
    return asset


def load_predictor_asset(path: str | Path, expected_sha256: str | None = None) -> DensePredictorAsset:
    """Load a predictor asset from a file, distinguishing missing from corrupt."""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except FileNotFoundError as exc:
        raise PredictorCalibrationMissingError(str(p)) from exc
    except OSError as exc:
        raise PredictorCalibrationError(f"predictor asset is unreadable: {exc}") from exc
    return load_predictor_asset_bytes(raw, expected_sha256)


def load_packaged_predictor_asset(expected_sha256: str | None = None) -> DensePredictorAsset:
    """Load the pinned asset from installed package resources (no checkout needed)."""
    try:
        resource = resources.files(PACKAGED_RESOURCE_PACKAGE).joinpath(ASSET_FILENAME)
        raw = resource.read_bytes()
    except (ModuleNotFoundError, FileNotFoundError, IsADirectoryError, OSError) as exc:
        raise PredictorCalibrationMissingError(
            PACKAGED_RESOURCE_NAME,
            f"packaged predictor calibration resource missing: {PACKAGED_RESOURCE_NAME}") from exc
    return load_predictor_asset_bytes(raw, expected_sha256)


# --------------------------------------------------------------------------- export builder
def _kernel_fields(E: int) -> dict[str, int]:
    law = law_at(E)
    return {
        "effective_gain": E,
        "written_gain": law.written_gain,
        "ds": law.ds,
        "definition": FIXED_DEFINITION,
        "amp_volume": FIXED_AMP_VOLUME,
        "rig_volume": FIXED_RIG_VOLUME,
        "gate": MEASUREMENT_GATE_OPEN,
        "unit_1408_0": UNIT_1408_0_EXPECTED,
    }


def build_predictor_asset(parts: Any) -> dict[str, Any]:
    """Assemble a complete predictor asset mapping from generic numerical parts.

    ``parts`` must be ``{"routes": {"C80": [knot, ...], "Direct": [knot, ...]}}``
    where each knot has exactly ``effective_gain``, ``basis_drives``,
    ``basis_responses`` and ``central_slopes``.  All metadata and hashes are
    filled from the frozen schema constants; caller text is never trusted for
    units, protocol, operating law or solver identity.
    """
    p = _require_exact_keys(parts, frozenset({"routes"}), "parts")
    routes_parts = p["routes"]
    if (not isinstance(routes_parts, Mapping)
            or set(routes_parts.keys()) != set(ROUTE_NAMES)):
        raise PredictorCalibrationError("parts.routes must contain exactly C80 and Direct")
    routes_out: dict[str, Any] = {}
    for route in ROUTE_NAMES:
        knot_items = routes_parts[route]
        if not isinstance(knot_items, (list, tuple)) or not knot_items:
            raise PredictorCalibrationError(f"parts.routes.{route} must be a non-empty list")
        parsed: list[tuple[int, dict[str, Any]]] = []
        for i, item in enumerate(knot_items):
            label = f"parts.routes.{route}[{i}]"
            kp = _require_exact_keys(item, _PARTS_KNOT_KEYS, label)
            E = _assert_int(kp["effective_gain"], f"{label}.effective_gain")
            if not (LAW_DOMAIN_START <= E <= LAW_DOMAIN_END) or E >= DS_SATURATION_START_E:
                raise PredictorCalibrationError(f"{label}.effective_gain outside non-saturated law domain")
            drives_raw = kp["basis_drives"]
            if not isinstance(drives_raw, (list, tuple)) or not drives_raw:
                raise PredictorCalibrationError(f"{label}.basis_drives must be a non-empty matrix")
            basis_count = len(drives_raw)
            drives = _coerce_matrix(drives_raw, basis_count, INPUT_COUNT,
                                    f"{label}.basis_drives")
            responses = _coerce_matrix(kp["basis_responses"], basis_count, OUTPUT_COUNT,
                                       f"{label}.basis_responses")
            slopes = _coerce_matrix(kp["central_slopes"], INPUT_COUNT, OUTPUT_COUNT,
                                    f"{label}.central_slopes")
            knot = {
                **_kernel_fields(E),
                "basis_count": basis_count,
                "input_count": INPUT_COUNT,
                "output_count": OUTPUT_COUNT,
                "basis_drives": [list(row) for row in drives],
                "basis_responses": [list(row) for row in responses],
                "central_slopes": [list(row) for row in slopes],
                "basis_drives_sha256": _matrix_sha256_f64le(drives),
                "basis_responses_sha256": _matrix_sha256_f64le(responses),
                "central_slopes_sha256": _matrix_sha256_f64le(slopes),
            }
            parsed.append((E, knot))
        parsed.sort(key=lambda pair: pair[0])
        if len({E for E, _ in parsed}) != len(parsed):
            raise PredictorCalibrationError(f"parts.routes.{route} has duplicate effective_gain")
        routes_out[route] = {
            "route": route,
            "knot_count": len(parsed),
            "knots": [knot for _, knot in parsed],
        }
    asset = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "asset_version": ASSET_VERSION,
        "calibration_revision": CALIBRATION_REVISION,
        "binary_rate_hz": BINARY_RATE_HZ,
        "bins": BIN_COUNT,
        "input_bins": list(KNEE_BINS),
        "frequency_formula": FREQUENCY_FORMULA,
        "units": dict(UNITS),
        "protocol": {
            "version": PROTOCOL_VERSION,
            "sha256": PROTOCOL_SHA256,
            "description": PROTOCOL_DESCRIPTION,
            "stimulus_sha256": DI_SHA256,
        },
        "interpolation": {
            "between_knots": BETWEEN_KNOT_RULE,
            "out_of_range": OUT_OF_RANGE_RULE,
            "ds_regime_boundary": DS_REGIME_RULE,
            "unvalidated_for_f": list(UNVALIDATED_FOR_F),
        },
        "solver": {
            "name": SOLVER_NAME,
            "method": SOLVER_METHOD,
            "objective": SOLVER_OBJECTIVE,
            "constraints": SOLVER_CONSTRAINTS,
            "tolerance": SOLVER_TOLERANCE,
        },
        "warning_policy": {
            "large_residual_metric": LARGE_RESIDUAL_METRIC,
            "large_residual_warn_db": LARGE_RESIDUAL_WARN_DB,
            "large_residual_action": LARGE_RESIDUAL_ACTION,
            "note": LARGE_RESIDUAL_NOTE,
        },
        "validation": {
            "exact_knots": VALIDATION_EXACT_KNOTS,
            "between_knots": VALIDATION_UNVALIDATED,
            "out_of_domain_boundary": VALIDATION_UNVALIDATED,
        },
        "routes": routes_out,
    }
    validate_predictor_asset(asset)
    return asset


__all__ = [
    "SCHEMA", "SCHEMA_VERSION", "ASSET_VERSION", "ASSET_FILENAME", "CALIBRATION_REVISION",
    "PROTOCOL_VERSION", "PROTOCOL_SHA256", "PROTOCOL_DESCRIPTION", "FREQUENCY_FORMULA",
    "INPUT_COUNT", "OUTPUT_COUNT", "UNITS", "BETWEEN_KNOT_RULE", "OUT_OF_RANGE_RULE",
    "DS_REGIME_RULE", "UNVALIDATED_FOR_F", "SOLVER_NAME", "SOLVER_METHOD",
    "SOLVER_OBJECTIVE", "SOLVER_CONSTRAINTS", "SOLVER_TOLERANCE",
    "LARGE_RESIDUAL_METRIC", "LARGE_RESIDUAL_WARN_DB", "LARGE_RESIDUAL_ACTION",
    "LARGE_RESIDUAL_NOTE", "VALIDATION_EXACT_KNOTS", "VALIDATION_UNVALIDATED",
    "ROUTE_NAMES", "PACKAGED_RESOURCE_PACKAGE", "PACKAGED_RESOURCE_NAME",
    "APPROVED_ASSET_SHA256",
    "PredictorCalibrationError", "PredictorCalibrationMissingError",
    "OperatingPointMetadata", "DensePredictorKnot", "DensePredictorRoute",
    "PredictorUnits", "PredictorProtocol", "PredictorInterpolation", "PredictorSolver",
    "PredictorWarningPolicy", "PredictorValidationNotes", "DensePredictorAsset",
    "matrix_sha256_f64le", "validate_predictor_asset", "serialize_predictor_asset",
    "load_predictor_asset_bytes", "load_predictor_asset", "load_packaged_predictor_asset",
    "build_predictor_asset",
]
