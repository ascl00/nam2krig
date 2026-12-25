#!/usr/bin/env python3
"""Pure versioned single-cell calibration asset v5 (Tasks 89D + 89G + 89G2 + 89G3).

This module is additive beside the frozen v1 dense path.  It changes no v1
loader, evaluator, asset, CLI or default.  It defines and strictly validates
the distinct ``nam2krig.dense.v5`` calibration asset, canonical JSON bytes and
the pure component/delta evaluator used by the 89D replay/validation scripts,
the 89E integration and the 89G/89G2/89G3 render-free correction family.  Every
correction activation is a pure deterministic function of decoded drive,
effective gain and route: no native render, watch, output inspection or sealed
data is used.

The asset contains only finite numerical constants, fixed route/law metadata
and provenance digests.  It never contains private paths, captured rig banks,
model identifiers, renderer dependencies or network data.  Loading is strict:
exact canonical bytes, exact schema keys, pinned protocol/table/DI/C80 and
route identities, finite values, rank/shape checks and integrity digests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .dense_types import (
    BINARY_RATE_HZ,
    BIN_COUNT,
    C80_SHA256,
    DI_SHA256,
    FEATURE_COUNT,
    FEATURE_SCALE_DB,
    KNEE_BINS,
    NAM_RATE_HZ,
    SUPPORT_TOLERANCE_DB,
    TABLE_SHA256,
    TAPER_BINS,
    dense_feature_order,
)

SCHEMA = "nam2krig.dense.v5"
ASSET_VERSION = "single-cell-v5"
ASSET_FILENAME = "dense_drive_v2.json"

PROTOCOL_SHA256 = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
ROUTE_INVARIANT_FINGERPRINTS: Mapping[str, str] = {
    "C80": "62900185744ab91c027911c42bbe4e627487e199dce808a0bb503994793f3e20",
    "Direct": "f2972a665b301af1267f038b2cf70767c44abd6b7124e9187c5f37a0ec067777",
}
ZERO_BANK_SHA256 = "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4"
ROUTE_CAB_BANK_DIGESTS: Mapping[str, Mapping[str, str]] = {
    "C80": {
        "0x31": "45553bc88c9445e87424caaa1c4c7c84286296c6efcb37faf150865f3a487641",
        "0x41": "276afdc6ce663a40fde1d20e4c48e99f871a83fac3bc7a6e3df912a5cbee52ad",
    },
    "Direct": {"0x31": ZERO_BANK_SHA256, "0x41": ZERO_BANK_SHA256},
}
LAW_VERSION = "task85c-single-cell-law/v1"
LAW_DOMAIN_START = 2000
LAW_DOMAIN_END = 15000
DS_BASE = 8192
SHIFT_GAIN_REFERENCE = 12000
DS_NUMERATOR = 3072
DS_DENOMINATOR = 925
DS_MAX = 16383
DS_SATURATION_START_E = 14467
LAW_ROUNDING = "nearest_half_up_exact_rational_no_double_rounding"
LAW_WRITTEN_GAIN_RULE = "half_up(effective_gain - (ds - 8192) * 925 / 3072)"
FIXED_DEFINITION = 8192
FIXED_AMP_VOLUME = 7160
FIXED_RIG_VOLUME = 8192
MEASUREMENT_GATE_OPEN = 0
UNIT_1408_0_EXPECTED = 1

INTERPOLATION_RULES = {
    "knees": (
        "linear_in_effective_gain_between_adjacent_complete_knots;exact_knot_retained;"
        "refuse_holes_extrapolation_ds_regime_boundary_without_12000_anchor_and_saturation"
    ),
    "base": (
        "linear_in_effective_gain_between_adjacent_complete_knots;exact_knot_retained;"
        "refuse_holes_extrapolation_ds_regime_boundary_without_12000_anchor_and_saturation"
    ),
    "coefficients": (
        "linear_in_effective_gain_between_adjacent_coefficient_knots;exact_knot_retained;"
        "require_explicit_support_at_both_bracketing_knots;refuse_holes_extrapolation_"
        "ds_regime_boundary_without_12000_anchor_and_saturation;zero_drive_exact_zero"
    ),
}
SELECTION_INTERPOLATION_RULE = (
    "exact_complete_40_bin_knots_and_25_gain_steps_only_between_adjacent_complete_knots_"
    "with_no_incomplete_knot_between;tiebreak_round_rms_12_round_maxabs_12_lower_gain"
)
DELIVERY_POLICY = "delivery_stops_at_asset_max_and_before_ds_saturation_at_14467"

# Verified route-specific DS8192 selection grids with explicit gaps.
_GRID_SPECS: dict[str, dict[str, Any]] = {
    "C80": {
        "grid_version": "task87-base-ds8192-c80/v1",
        "complete_knots": [6000, 8000, 10000, 12000, 13500],
        "incomplete_knots": [
            {"gain": 4000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
            {"gain": 5000, "missing_bins": [2, 37],
             "reasons": {"multiple_knee_slope_crossings": 1, "window_not_settled": 1}},
        ],
    },
    "Direct": {
        "grid_version": "task87-base-ds8192-direct/v1",
        "complete_knots": [6000, 8000, 10000, 12000, 13500, 15000],
        "incomplete_knots": [
            {"gain": 4000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
            {"gain": 5000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
        ],
    },
}
KNOWN_GRID_GAINS: dict[str, tuple[int, ...]] = {
    "C80": (4000, 5000, 6000, 8000, 10000, 12000, 13500),
    "Direct": (4000, 5000, 6000, 8000, 10000, 12000, 13500, 15000),
}

#: Set by the frozen 89D export (pinned canonical asset digest).
APPROVED_ASSET_SHA256: str | None = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"

_FORBIDDEN_TEXT = (
    "out" + "/" + "research", "handover" + "/", "/" + "Users" + "/",
    "\\" + "Users" + "\\", "." + "krig", "." + "nam", "." + "wav",
    "." + "kpreset", "zamphenom", "render" + "_krig", "native" + "_render",
    "sealed_" + "holdout", "sealed_" + "validation", "http" + "://", "https" + "://",
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:/;()+*=-]+$")


class DenseAssetV2Error(ValueError):
    """Malformed, non-canonical, corrupt or unsupported v2 asset."""


# --------------------------------------------------------------------------- dataclasses
@dataclass(frozen=True, kw_only=True)
class LawResult:
    E: int
    ds: int
    written_gain: int
    shift_target: int
    actual_shift_fraction: Fraction
    residual_exact: float
    residual_written_minus_12000: int
    ds_activated: bool
    ds_saturated: bool
    within_domain: bool


@dataclass(frozen=True, kw_only=True)
class V2SelectionKnot:
    gain: int
    complete: bool
    values_dbfs: tuple[float | None, ...]
    valid_mask: tuple[bool, ...]
    missing_bins: tuple[int, ...]
    reasons: Mapping[str, int]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2SelectionGrid:
    grid_version: str
    ds: int
    definition: int
    complete_knots: tuple[int, ...]
    incomplete_knots: tuple[tuple[int, tuple[int, ...], Mapping[str, int]], ...]
    knots: tuple[V2SelectionKnot, ...]
    interpolation_rule: str


@dataclass(frozen=True, kw_only=True)
class V2OperatingLaw:
    law_version: str
    domain_start: int
    domain_end: int
    ds_base: int
    shift_gain_reference: int
    ds_numerator: int
    ds_denominator: int
    ds_max: int
    ds_saturation_start_E: int
    rounding: str
    written_gain_rule: str
    delivery_max_E: int
    delivery_policy: str


@dataclass(frozen=True, kw_only=True)
class V2KneeKnot:
    E: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int
    values_dbfs: tuple[float, ...]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2BaseKnot:
    E: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int
    values_db: tuple[float, ...]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2Support:
    kind: str
    version: str
    min_db: tuple[float, ...]
    max_db: tuple[float, ...]
    max_abs_first_difference_db: float
    max_l2_norm_db: float
    max_positive_mass_db: float
    max_negative_mass_db: float
    tolerance_db: float


@dataclass(frozen=True, kw_only=True)
class V2Provenance:
    origin: str
    weights_sha256_f64le: str
    training_digest: str
    response_digest: str


@dataclass(frozen=True, kw_only=True)
class V2CoefficientKnot:
    gain: int
    weights: tuple[tuple[float, ...], ...]
    support: V2Support
    provenance: V2Provenance


@dataclass(frozen=True, kw_only=True)
class V2TrainingProvenance:
    digests: Mapping[str, str]
    rows_by_knot: Mapping[str, int]
    overlap_documented: str


@dataclass(frozen=True, kw_only=True)
class V2DeepCutProvenance:
    dev_shape_ids: tuple[str, ...]
    measured_delta_digests: Mapping[str, str]
    fit_script_sha256: str
    asset_pin_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2GainKnot:
    E: int
    correction_db: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class V2DeepCutTerm:
    name: str
    activation_formula: str
    alpha_constants: Mapping[str, float]
    m_low_first_bin: int
    m_low_last_bin: int
    m_tail_first_bin: int
    m_tail_last_bin: int
    taper_start_bin: int
    taper_end_bin: int
    taper_rule: str
    gain_interpolation_rule: str
    correction_db: tuple[float, ...]
    gain_knots: tuple[V2GainKnot, ...]
    provenance: V2DeepCutProvenance


@dataclass(frozen=True, kw_only=True)
class V2ShiftedSegmentPolicy:
    mode: str
    anchor_gain: int | None
    min_effective_gain: int | None
    max_effective_gain: int | None
    validation_digest: str | None
    decision: str


@dataclass(frozen=True, kw_only=True)
class V2CoefficientPolicy:
    status: str
    reason: str | None
    route_policy: str
    interpolation_rule: str
    knots: tuple[V2CoefficientKnot, ...]
    shifted_segment: V2ShiftedSegmentPolicy
    training_provenance: V2TrainingProvenance


@dataclass(frozen=True, kw_only=True)
class V2Route:
    route: str
    invariant_fingerprint: str
    cab_bank_digests: Mapping[str, str]
    selection_grid: V2SelectionGrid
    operating_law: V2OperatingLaw
    interpolation_rules: Mapping[str, str]
    knee_knots: tuple[V2KneeKnot, ...]
    base_knots: tuple[V2BaseKnot, ...]
    coefficient_policy: V2CoefficientPolicy


@dataclass(frozen=True, kw_only=True)
class DenseCalibrationV2:
    schema: str
    asset_version: str
    binary_rate_hz: int
    nam_rate_hz: int
    bins: int
    knee_bins: tuple[int, ...]
    taper_bins: tuple[int, ...]
    feature_scale_db: float
    feature_order: tuple[str, ...]
    support_tolerance_db: float
    protocol_sha256: str
    table_sha256: str
    c80_sha256: str
    di_sha256: str
    routes: Mapping[str, V2Route]
    deep_cut_corrections: tuple[V2DeepCutTerm, ...]
    asset_sha256: str


@dataclass(frozen=True, kw_only=True)
class SupportCheckV2:
    knot_gain: int
    passed: bool
    reason: str | None
    first_failing_coordinate: int | None
    actual_value: float | None
    limit_value: float | None
    actual_max_abs_first_difference_db: float
    actual_l2_norm_db: float


@dataclass(frozen=True, kw_only=True)
class DeltaPredictionV2:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    route: str
    effective_gain: int
    asset_sha256: str
    bracket: tuple[int, int, float] | None
    exact_gain: bool
    used_knots: tuple[int, ...]
    support_checks: tuple[SupportCheckV2, ...]
    feature_vector: tuple[float, ...] | None
    delta_db: tuple[float, ...] | None
    first_failing_coordinate: int | None
    deep_cut_activations: tuple[float, ...]
    deep_cut_activation: float


@dataclass(frozen=True, kw_only=True)
class ComponentPredictionV2:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    route: str
    effective_gain: int
    component: str
    asset_sha256: str
    bracket: tuple[int, int, float] | None
    exact_gain: bool
    used_knots: tuple[int, ...]
    values: tuple[float, ...] | None


# --------------------------------------------------------------------------- canonical JSON / law
def _canonical_bytes(data: Any) -> bytes:
    try:
        text = json.dumps(data, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DenseAssetV2Error(f"asset is not finite JSON data: {exc}") from exc
    return (text + "\n").encode("utf-8")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DenseAssetV2Error(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> Any:
    raise DenseAssetV2Error(f"nonfinite JSON constant {value!r} is not allowed")


def _parse_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise DenseAssetV2Error(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise DenseAssetV2Error(f"nonfinite JSON number {text!r} is not allowed")
    return value


def _parse_strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DenseAssetV2Error(f"asset is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant, parse_float=_parse_finite)
    except DenseAssetV2Error:
        raise
    except (ValueError, TypeError) as exc:
        raise DenseAssetV2Error(f"asset JSON is invalid: {exc}") from exc


def _require_exact_keys(obj: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise DenseAssetV2Error(f"{label} must be an object")
    actual = set(obj.keys())
    if actual != set(keys):
        missing = sorted(set(keys) - actual)
        extra = sorted(str(k) for k in actual - set(keys))
        raise DenseAssetV2Error(f"{label} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _assert_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DenseAssetV2Error(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise DenseAssetV2Error(f"{label} is not finite") from exc
    if not math.isfinite(out):
        raise DenseAssetV2Error(f"{label} must be finite")
    return out


def _assert_int(value: Any, label: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DenseAssetV2Error(f"{label} must be an integer")
    if nonnegative and value < 0:
        raise DenseAssetV2Error(f"{label} must be >= 0")
    return int(value)


def _assert_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise DenseAssetV2Error(f"{label} must be a lowercase 64-char sha256")
    return value


def _assert_text(value: Any, label: str, *, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise DenseAssetV2Error(f"{label} must be a non-empty bounded string")
    if not _SAFE_LABEL.match(value):
        raise DenseAssetV2Error(f"{label} contains unsupported characters")
    lower = value.lower()
    for needle in _FORBIDDEN_TEXT:
        if needle.lower() in lower:
            raise DenseAssetV2Error(f"{label} leaks a private/forbidden reference")
    return value


def _assert_float_list(value: Any, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise DenseAssetV2Error(f"{label} must have exactly {length} elements")
    return tuple(_assert_float(v, f"{label}[{i}]") for i, v in enumerate(value))


def _assert_int_list(value: Any, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise DenseAssetV2Error(f"{label} must be a list of integers")
    return tuple(int(v) for v in value)


def _half_up(value: Fraction) -> int:
    if value < 0:
        raise DenseAssetV2Error("negative half-up value is not supported")
    return int((value + Fraction(1, 2)).__floor__())


def law_at(E: int) -> LawResult:
    """Exact frozen single-cell integer/rational law at effective Gain E."""
    if isinstance(E, bool) or not isinstance(E, int):
        raise DenseAssetV2Error("effective gain must be an integer")
    within = LAW_DOMAIN_START <= E <= LAW_DOMAIN_END
    shift_target = max(0, E - SHIFT_GAIN_REFERENCE)
    ds_raw = 0
    if shift_target:
        numerator = shift_target * DS_NUMERATOR
        ds_raw = _half_up(Fraction(numerator, DS_DENOMINATOR))
        ds = min(DS_MAX, DS_BASE + ds_raw)
        ds_raw_used = (DS_MAX - DS_BASE if ds == DS_MAX and ds_raw > DS_MAX - DS_BASE
                       else ds_raw)
        ds_num = ds_raw_used
        actual_shift = Fraction(ds_num * DS_DENOMINATOR, DS_NUMERATOR)
        written_gain = _half_up(Fraction(E) - actual_shift)
    else:
        ds = DS_BASE
        actual_shift = Fraction(0)
        written_gain = E
    residual = float(Fraction(written_gain) - actual_shift)
    return LawResult(
        E=E, ds=ds, written_gain=written_gain, shift_target=shift_target,
        actual_shift_fraction=actual_shift, residual_exact=residual,
        residual_written_minus_12000=written_gain - SHIFT_GAIN_REFERENCE,
        ds_activated=ds != DS_BASE, ds_saturated=ds == DS_MAX, within_domain=within,
    )


def curve_sha256(values: Sequence[float]) -> str:
    raw = json.dumps([float(v) for v in values], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def nullable_curve_sha256(values: Sequence[float | None]) -> str:
    raw = json.dumps([None if v is None else float(v) for v in values],
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def weights_sha256_f64le(weights: Sequence[Sequence[float]]) -> str:
    """SHA-256 over little-endian float64 (`<d`) weight bytes."""
    h = hashlib.sha256()
    for row in weights:
        for value in row:
            h.update(struct.pack("<d", float(value)))
    return h.hexdigest()


# Historical alias kept for old evidence scripts; hashes little-endian bytes.
weights_sha256_f64be = weights_sha256_f64le


# --------------------------------------------------------------------------- schema defaults/build helpers
def default_selection_grid(route: str) -> dict[str, Any]:
    """Synthetic zero-filled grid with the exact route gaps (tests/build default)."""
    if route not in _GRID_SPECS:
        raise DenseAssetV2Error(f"unsupported route {route!r}")
    spec = _GRID_SPECS[route]
    complete = set(spec["complete_knots"])
    inc_by_gain = {x["gain"]: x for x in spec["incomplete_knots"]}
    knots_out = []
    for gain in sorted(KNOWN_GRID_GAINS[route]):
        if gain in complete:
            vals: list[float | None] = [0.0] * len(KNEE_BINS)
            mask = [True] * len(KNEE_BINS)
            missing: list[int] = []
            reasons: dict[str, int] = {}
            is_complete = True
        else:
            x = inc_by_gain[gain]
            vals = [None if k in x["missing_bins"] else 0.0 for k in KNEE_BINS]
            mask = [k not in x["missing_bins"] for k in KNEE_BINS]
            missing = list(x["missing_bins"])
            reasons = dict(x["reasons"])
            is_complete = False
        knots_out.append({
            "gain": gain, "complete": is_complete, "values_dbfs": vals,
            "valid_mask": mask, "missing_bins": missing, "reasons": reasons,
            "curve_sha256": nullable_curve_sha256(vals),
        })
    return {
        "grid_version": spec["grid_version"], "ds": DS_BASE, "definition": FIXED_DEFINITION,
        "complete_knots": list(spec["complete_knots"]),
        "incomplete_knots": [dict(x, missing_bins=list(x["missing_bins"]), reasons=dict(x["reasons"]))
                             for x in spec["incomplete_knots"]],
        "knots": knots_out,
        "interpolation_rule": SELECTION_INTERPOLATION_RULE,
    }


def default_operating_law(delivery_max_E: int) -> dict[str, Any]:
    return {
        "law_version": LAW_VERSION,
        "domain_start": LAW_DOMAIN_START, "domain_end": LAW_DOMAIN_END,
        "ds_base": DS_BASE, "shift_gain_reference": SHIFT_GAIN_REFERENCE,
        "ds_numerator": DS_NUMERATOR, "ds_denominator": DS_DENOMINATOR,
        "ds_max": DS_MAX, "ds_saturation_start_E": DS_SATURATION_START_E,
        "rounding": LAW_ROUNDING, "written_gain_rule": LAW_WRITTEN_GAIN_RULE,
        "delivery_max_E": int(delivery_max_E), "delivery_policy": DELIVERY_POLICY,
    }


def _check_fixed_identity(route: str, obj: Mapping[str, Any], E: int, label: str) -> None:
    law = law_at(E)
    if obj["written_gain"] != law.written_gain:
        raise DenseAssetV2Error(f"{label}.written_gain does not match frozen law")
    if obj["ds"] != law.ds:
        raise DenseAssetV2Error(f"{label}.ds does not match frozen law")
    if obj["definition"] != FIXED_DEFINITION:
        raise DenseAssetV2Error(f"{label}.definition must be {FIXED_DEFINITION}")
    if obj["amp_volume"] != FIXED_AMP_VOLUME:
        raise DenseAssetV2Error(f"{label}.amp_volume must be {FIXED_AMP_VOLUME}")
    if obj["rig_volume"] != FIXED_RIG_VOLUME:
        raise DenseAssetV2Error(f"{label}.rig_volume must be {FIXED_RIG_VOLUME}")
    if obj["gate"] != MEASUREMENT_GATE_OPEN:
        raise DenseAssetV2Error(f"{label}.gate must be open measurement gate 0")
    if obj["unit_1408_0"] != UNIT_1408_0_EXPECTED:
        raise DenseAssetV2Error(f"{label}.unit_1408_0 must be 1")
    if route not in ROUTE_INVARIANT_FINGERPRINTS:
        raise DenseAssetV2Error(f"unsupported route {route!r}")


# --------------------------------------------------------------------------- validation
_ROOT_KEYS = frozenset({
    "schema", "asset_version", "binary_rate_hz", "nam_rate_hz", "bins", "knee_bins",
    "taper_bins", "feature_scale_db", "feature_order", "support_tolerance_db",
    "protocol_sha256", "table_sha256", "c80_sha256", "di_sha256", "routes",
    "deep_cut_corrections",
})
_ROUTE_KEYS = frozenset({
    "route", "invariant_fingerprint", "cab_bank_digests", "selection_grid",
    "operating_law", "interpolation_rules", "knee_knots", "base_knots",
    "coefficient_policy",
})
_GRID_KEYS = frozenset({"grid_version", "ds", "definition", "complete_knots",
                       "incomplete_knots", "knots", "interpolation_rule"})
_GRID_KNOT_KEYS = frozenset({"gain", "complete", "values_dbfs", "valid_mask",
                             "missing_bins", "reasons", "curve_sha256"})
_INCOMPLETE_KEYS = frozenset({"gain", "missing_bins", "reasons"})
_LAW_KEYS = frozenset({
    "law_version", "domain_start", "domain_end", "ds_base", "shift_gain_reference",
    "ds_numerator", "ds_denominator", "ds_max", "ds_saturation_start_E",
    "rounding", "written_gain_rule", "delivery_max_E", "delivery_policy",
})
_INTERP_KEYS = frozenset({"knees", "base", "coefficients"})
_KNEE_KEYS = frozenset({"E", "written_gain", "ds", "definition", "amp_volume",
                        "rig_volume", "gate", "unit_1408_0", "values_dbfs", "curve_sha256"})
_BASE_KEYS = frozenset({"E", "written_gain", "ds", "definition", "amp_volume",
                        "rig_volume", "gate", "unit_1408_0", "values_db", "curve_sha256"})
_POLICY_KEYS = frozenset({"status", "reason", "route_policy", "interpolation_rule",
                          "knots", "shifted_segment", "training_provenance"})
_SHIFTED_KEYS = frozenset({"mode", "anchor_gain", "min_effective_gain", "max_effective_gain",
                          "validation_digest", "decision"})
_KNOT_KEYS = frozenset({"gain", "weights", "support", "provenance"})
_SUPPORT_KEYS = frozenset({"kind", "version", "min_db", "max_db",
                           "max_abs_first_difference_db", "max_l2_norm_db",
                           "max_positive_mass_db", "max_negative_mass_db", "tolerance_db"})
_PROV_KEYS = frozenset({"origin", "weights_sha256_f64le", "training_digest", "response_digest"})
SUPPORT_KIND = "coordinate_box_plus_first_difference_plus_l2_plus_signed_mass"
SUPPORT_VERSION = "bounded-decoded-v2"
_TRAIN_KEYS = frozenset({"digests", "rows_by_knot", "overlap_documented"})

# Render-free deep-cut correction family owned by the C80 route (Task 89G2).
DEEP_CUT_TERM_NAMES = ("deep_scoop_gain_extended", "mixed_and_persistent_tail")
DEEP_CUT_M_LOW_BINS = (2, 25)
DEEP_CUT_M_TAIL_BINS = (26, 41)
DEEP_CUT_TAPER_START_BIN = 85
DEEP_CUT_TAPER_END_BIN = 93
DEEP_CUT_TAPER_RULE = "half_cosine_full_at_start_to_zero_at_end"
DEEP_CUT_GAIN_KNOTS = (6000, 8000)
DEEP_CUT_DEV_SHAPE_IDS_BY_TERM = (
    ("DEV_NEG_00", "DEV_NEG_01", "DEV_NEG_02", "DEV_NEG_03",
     "NEG_BROAD_TAIL_00", "NEG_BROAD_TAIL_01", "NEG_DEEP_NARROW_00", "NEG_TAIL_ASYM_00"),
    ("DEV_MIXED_00", "DEV_MIXED_01", "MIXED_SIGN_00",
     "NEG_BROAD_TAIL_00", "NEG_BROAD_TAIL_01", "NEG_TAIL_ASYM_00"),
)
DEEP_CUT_GAIN_RULE = (
    "smoothstep_in_E_between_gain_knots_6000_and_8000;clamp_outside_knot_range;"
    "reference_correction_db_equals_first_knot"
)
DEEP_CUT_ACTIVATION_FORMULA_T1 = (
    "ss(m_tail;alpha_tail_lo;alpha_tail_hi)*"
    "ss(-m_low;alpha_lowmass_lo;alpha_lowmass_hi)*"
    "(1-ss(E;alpha_E_lo;alpha_E_hi));C80_only;"
    "delta_corrected_minus_pred_plus_alpha_times_C"
)
DEEP_CUT_ACTIVATION_FORMULA_T2 = (
    "a_mixed=ss(-min_core;alpha_mixed_min_lo;alpha_mixed_min_hi)*"
    "ss(max_core;alpha_mixed_max_lo;alpha_mixed_max_hi)*"
    "ss(m_tail;alpha_mixed_tailmean_lo;alpha_mixed_tailmean_hi);"
    "a_tail=ss(m_tail;alpha_tail_lo;alpha_tail_hi)*"
    "(1-ss(m_tail;alpha_tail_upper_lo;alpha_tail_upper_hi))*"
    "ss(-m_low;alpha_lowmass_lo;alpha_lowmass_hi);"
    "alpha_drive=a_mixed+a_tail-a_mixed*a_tail;"
    "alpha=alpha_drive*(1-ss(E;alpha_E_lo;alpha_E_hi));C80_only;"
    "delta_corrected_minus_pred_plus_alpha_times_C"
)
_ALPHA_KEYS_T1 = frozenset({
    "alpha_tail_lo", "alpha_tail_hi", "alpha_lowmass_lo", "alpha_lowmass_hi",
    "alpha_E_lo", "alpha_E_hi",
})
_ALPHA_KEYS_T2 = frozenset({
    "alpha_tail_lo", "alpha_tail_hi", "alpha_tail_upper_lo", "alpha_tail_upper_hi",
    "alpha_lowmass_lo", "alpha_lowmass_hi", "alpha_mixed_min_lo",
    "alpha_mixed_min_hi", "alpha_mixed_max_lo", "alpha_mixed_max_hi",
    "alpha_mixed_tailmean_lo", "alpha_mixed_tailmean_hi", "alpha_E_lo", "alpha_E_hi",
})
_DEEP_CUT_TERM_KEYS = frozenset({
    "name", "activation_formula", "alpha_constants", "band_definitions",
    "gain_interpolation_rule", "correction_db", "gain_knots", "training_provenance",
})
_GAIN_KNOT_KEYS = frozenset({"E", "correction_db"})
_DEEP_CUT_BAND_KEYS = frozenset({"m_low", "m_tail", "correction_taper"})
_DEEP_CUT_RANGE_KEYS = frozenset({"first_bin", "last_bin"})
_DEEP_CUT_TAPER_KEYS = frozenset({"start_bin", "end_bin", "rule"})
_DEEP_CUT_PROV_KEYS = frozenset({
    "dev_shape_ids", "measured_delta_digests", "fit_script_sha256", "asset_pin_sha256",
})


def _validate_grid(raw: Any, route: str) -> V2SelectionGrid:
    label = f"routes.{route}.selection_grid"
    g = _require_exact_keys(raw, _GRID_KEYS, label)
    spec = _GRID_SPECS[route]
    if g["grid_version"] != spec["grid_version"]:
        raise DenseAssetV2Error(f"{label}.grid_version mismatch")
    if _assert_int(g["ds"], f"{label}.ds") != DS_BASE:
        raise DenseAssetV2Error(f"{label}.ds must be {DS_BASE}")
    if _assert_int(g["definition"], f"{label}.definition") != FIXED_DEFINITION:
        raise DenseAssetV2Error(f"{label}.definition must be {FIXED_DEFINITION}")
    complete = _assert_int_list(g["complete_knots"], f"{label}.complete_knots")
    if complete != tuple(spec["complete_knots"]):
        raise DenseAssetV2Error(f"{label}.complete_knots mismatch")
    inc_raw = g["incomplete_knots"]
    if not isinstance(inc_raw, list) or len(inc_raw) != len(spec["incomplete_knots"]):
        raise DenseAssetV2Error(f"{label}.incomplete_knots count mismatch")
    incomplete: list[tuple[int, tuple[int, ...], Mapping[str, int]]] = []
    for i, (item, exp) in enumerate(zip(inc_raw, spec["incomplete_knots"])):
        it = _require_exact_keys(item, _INCOMPLETE_KEYS, f"{label}.incomplete[{i}]")
        gain = _assert_int(it["gain"], f"{label}.incomplete[{i}].gain")
        missing = _assert_int_list(it["missing_bins"], f"{label}.incomplete[{i}].missing_bins")
        reasons_raw = it["reasons"]
        if not isinstance(reasons_raw, Mapping) or not reasons_raw:
            raise DenseAssetV2Error(f"{label}.incomplete[{i}].reasons must be nonempty mapping")
        reasons: dict[str, int] = {}
        for k, v in reasons_raw.items():
            if not isinstance(k, str):
                raise DenseAssetV2Error(f"{label}.incomplete[{i}].reasons key not string")
            reasons[_assert_text(k, f"{label}.incomplete[{i}].reasons key", max_len=80)] = \
                _assert_int(v, f"{label}.incomplete[{i}].reasons[{k}]", nonnegative=True)
        if (gain != exp["gain"] or missing != tuple(exp["missing_bins"])
                or reasons != dict(exp["reasons"])):
            raise DenseAssetV2Error(f"{label}.incomplete[{i}] does not match explicit grid gap")
        incomplete.append((gain, missing, reasons))
    if g["interpolation_rule"] != SELECTION_INTERPOLATION_RULE:
        raise DenseAssetV2Error(f"{label}.interpolation_rule mismatch")
    if any(gain in complete for gain, _, _ in incomplete):
        raise DenseAssetV2Error(f"{label} has complete/incomplete overlap")
    all_gains = set(complete) | {x[0] for x in incomplete}
    if all_gains != set(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label} known gain set mismatch")
    knots_raw = g["knots"]
    if not isinstance(knots_raw, list) or len(knots_raw) != len(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label}.knots count mismatch")
    inc_map = {gain: (missing, reasons) for gain, missing, reasons in incomplete}
    complete_set = set(complete)
    parsed_knots: list[V2SelectionKnot] = []
    seen_gains: list[int] = []
    for i, (item, expected_gain) in enumerate(zip(knots_raw, sorted(KNOWN_GRID_GAINS[route]))):
        kl = f"{label}.knots[{i}]"
        kk = _require_exact_keys(item, _GRID_KNOT_KEYS, kl)
        gain = _assert_int(kk["gain"], f"{kl}.gain")
        if gain != expected_gain:
            raise DenseAssetV2Error(f"{kl}.gain must be {expected_gain}")
        seen_gains.append(gain)
        complete_flag = kk["complete"]
        if not isinstance(complete_flag, bool):
            raise DenseAssetV2Error(f"{kl}.complete must be boolean")
        vals_raw = kk["values_dbfs"]
        if not isinstance(vals_raw, list) or len(vals_raw) != len(KNEE_BINS):
            raise DenseAssetV2Error(f"{kl}.values_dbfs must have 40 values")
        mask_raw = kk["valid_mask"]
        if not isinstance(mask_raw, list) or len(mask_raw) != len(KNEE_BINS) or any(
                not isinstance(v, bool) for v in mask_raw):
            raise DenseAssetV2Error(f"{kl}.valid_mask must have 40 booleans")
        vals_grid: list[float | None] = []
        for j, v in enumerate(vals_raw):
            if not mask_raw[j]:
                if v is not None:
                    raise DenseAssetV2Error(f"{kl}.values_dbfs[{j}] must be null when invalid")
                vals_grid.append(None)
            else:
                vals_grid.append(_assert_float(v, f"{kl}.values_dbfs[{j}]"))
        missing = _assert_int_list(kk["missing_bins"], f"{kl}.missing_bins")
        reasons_raw = kk["reasons"]
        if not isinstance(reasons_raw, Mapping):
            raise DenseAssetV2Error(f"{kl}.reasons must be mapping")
        reasons_k: dict[str, int] = {}
        for rk, rv in reasons_raw.items():
            if not isinstance(rk, str):
                raise DenseAssetV2Error(f"{kl}.reasons key not string")
            reasons_k[_assert_text(rk, f"{kl}.reasons key", max_len=80)] = \
                _assert_int(rv, f"{kl}.reasons[{rk}]", nonnegative=True)
        csha = _assert_sha(kk["curve_sha256"], f"{kl}.curve_sha256")
        if csha != nullable_curve_sha256(vals_grid):
            raise DenseAssetV2Error(f"{kl}.curve_sha256 mismatch")
        if gain in complete_set:
            if not complete_flag or not all(mask_raw) or missing or reasons_k:
                raise DenseAssetV2Error(f"{kl} marked complete must have 40 valid values/no gaps")
        else:
            exp_missing, exp_reasons = inc_map[gain]
            if (complete_flag or missing != exp_missing or reasons_k != dict(exp_reasons)
                    or any(mask_raw[j] for j, k in enumerate(KNEE_BINS) if k in exp_missing)
                    or not all(mask_raw[j] for j, k in enumerate(KNEE_BINS) if k not in exp_missing)):
                raise DenseAssetV2Error(f"{kl} incomplete gap does not match explicit grid gap")
        parsed_knots.append(V2SelectionKnot(
            gain=gain, complete=complete_flag, values_dbfs=tuple(vals_grid),
            valid_mask=tuple(mask_raw), missing_bins=missing, reasons=reasons_k,
            curve_sha256=csha))
    if seen_gains != sorted(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label}.knots order mismatch")
    return V2SelectionGrid(
        grid_version=g["grid_version"], ds=DS_BASE, definition=FIXED_DEFINITION,
        complete_knots=complete, incomplete_knots=tuple(incomplete),
        knots=tuple(parsed_knots), interpolation_rule=g["interpolation_rule"])


def _validate_law(raw: Any, route: str) -> V2OperatingLaw:
    label = f"routes.{route}.operating_law"
    lw = _require_exact_keys(raw, _LAW_KEYS, label)
    expect = {
        "law_version": LAW_VERSION, "domain_start": LAW_DOMAIN_START,
        "domain_end": LAW_DOMAIN_END, "ds_base": DS_BASE,
        "shift_gain_reference": SHIFT_GAIN_REFERENCE, "ds_numerator": DS_NUMERATOR,
        "ds_denominator": DS_DENOMINATOR, "ds_max": DS_MAX,
        "ds_saturation_start_E": DS_SATURATION_START_E, "rounding": LAW_ROUNDING,
        "written_gain_rule": LAW_WRITTEN_GAIN_RULE, "delivery_policy": DELIVERY_POLICY,
    }
    for key, val in expect.items():
        if lw[key] != val:
            raise DenseAssetV2Error(f"{label}.{key} mismatch")
    dmax = _assert_int(lw["delivery_max_E"], f"{label}.delivery_max_E")
    if not LAW_DOMAIN_START <= dmax < DS_SATURATION_START_E:
        raise DenseAssetV2Error(f"{label}.delivery_max_E must be inside domain and before DS saturation")
    _assert_text(lw["delivery_policy"], f"{label}.delivery_policy")
    return V2OperatingLaw(
        law_version=LAW_VERSION, domain_start=LAW_DOMAIN_START, domain_end=LAW_DOMAIN_END,
        ds_base=DS_BASE, shift_gain_reference=SHIFT_GAIN_REFERENCE,
        ds_numerator=DS_NUMERATOR, ds_denominator=DS_DENOMINATOR, ds_max=DS_MAX,
        ds_saturation_start_E=DS_SATURATION_START_E, rounding=LAW_ROUNDING,
        written_gain_rule=LAW_WRITTEN_GAIN_RULE, delivery_max_E=dmax,
        delivery_policy=DELIVERY_POLICY)


def _validate_knee_knots(raw: Any, route: str, delivery_max_E: int) -> tuple[V2KneeKnot, ...]:
    if not isinstance(raw, list) or not raw:
        raise DenseAssetV2Error(f"routes.{route}.knee_knots must be nonempty list")
    out: list[V2KneeKnot] = []
    prev: int | None = None
    for i, item in enumerate(raw):
        label = f"routes.{route}.knee_knots[{i}]"
        k = _require_exact_keys(item, _KNEE_KEYS, label)
        E = _assert_int(k["E"], f"{label}.E")
        if prev is not None and prev >= E:
            raise DenseAssetV2Error(f"{label}.E must be strictly ascending")
        prev = E
        if not LAW_DOMAIN_START <= E <= delivery_max_E or E >= DS_SATURATION_START_E:
            raise DenseAssetV2Error(f"{label}.E outside supported delivery range")
        _check_fixed_identity(route, k, E, label)
        vals = _assert_float_list(k["values_dbfs"], len(KNEE_BINS), f"{label}.values_dbfs")
        csha = _assert_sha(k["curve_sha256"], f"{label}.curve_sha256")
        if csha != curve_sha256(vals):
            raise DenseAssetV2Error(f"{label}.curve_sha256 mismatch")
        out.append(V2KneeKnot(
            E=E, written_gain=k["written_gain"], ds=k["ds"], definition=k["definition"],
            amp_volume=k["amp_volume"], rig_volume=k["rig_volume"], gate=k["gate"],
            unit_1408_0=k["unit_1408_0"], values_dbfs=vals, curve_sha256=csha))
    return tuple(out)


def _validate_base_knots(raw: Any, route: str, delivery_max_E: int) -> tuple[V2BaseKnot, ...]:
    if not isinstance(raw, list) or not raw:
        raise DenseAssetV2Error(f"routes.{route}.base_knots must be nonempty list")
    out: list[V2BaseKnot] = []
    prev: int | None = None
    for i, item in enumerate(raw):
        label = f"routes.{route}.base_knots[{i}]"
        k = _require_exact_keys(item, _BASE_KEYS, label)
        E = _assert_int(k["E"], f"{label}.E")
        if prev is not None and prev >= E:
            raise DenseAssetV2Error(f"{label}.E must be strictly ascending")
        prev = E
        if not LAW_DOMAIN_START <= E <= delivery_max_E or E >= DS_SATURATION_START_E:
            raise DenseAssetV2Error(f"{label}.E outside supported delivery range")
        _check_fixed_identity(route, k, E, label)
        vals = _assert_float_list(k["values_db"], BIN_COUNT, f"{label}.values_db")
        if vals[0] != 0.0:
            raise DenseAssetV2Error(f"{label}.values_db[0] must be 0.0")
        csha = _assert_sha(k["curve_sha256"], f"{label}.curve_sha256")
        if csha != curve_sha256(vals):
            raise DenseAssetV2Error(f"{label}.curve_sha256 mismatch")
        out.append(V2BaseKnot(
            E=E, written_gain=k["written_gain"], ds=k["ds"], definition=k["definition"],
            amp_volume=k["amp_volume"], rig_volume=k["rig_volume"], gate=k["gate"],
            unit_1408_0=k["unit_1408_0"], values_db=vals, curve_sha256=csha))
    return tuple(out)


def _validate_support(raw: Any, label: str, tolerance: float) -> V2Support:
    s = _require_exact_keys(raw, _SUPPORT_KEYS, label)
    if s["kind"] != SUPPORT_KIND:
        raise DenseAssetV2Error(f"{label}.kind mismatch")
    if s["version"] != SUPPORT_VERSION:
        raise DenseAssetV2Error(f"{label}.version mismatch")
    mins = _assert_float_list(s["min_db"], len(KNEE_BINS), f"{label}.min_db")
    maxs = _assert_float_list(s["max_db"], len(KNEE_BINS), f"{label}.max_db")
    for i, (lo, hi) in enumerate(zip(mins, maxs)):
        if lo > hi:
            raise DenseAssetV2Error(f"{label} coordinate {i} min > max")
    fd = _assert_float(s["max_abs_first_difference_db"], f"{label}.max_abs_first_difference_db")
    l2 = _assert_float(s["max_l2_norm_db"], f"{label}.max_l2_norm_db")
    pos_mass = _assert_float(s["max_positive_mass_db"], f"{label}.max_positive_mass_db")
    neg_mass = _assert_float(s["max_negative_mass_db"], f"{label}.max_negative_mass_db")
    if fd < 0 or l2 < 0 or pos_mass < 0 or neg_mass < 0:
        raise DenseAssetV2Error(f"{label} combination limits must be >= 0")
    tol = _assert_float(s["tolerance_db"], f"{label}.tolerance_db")
    if tol != tolerance:
        raise DenseAssetV2Error(f"{label}.tolerance_db must equal root support_tolerance_db")
    return V2Support(kind=s["kind"], version=s["version"], min_db=mins, max_db=maxs,
                     max_abs_first_difference_db=fd, max_l2_norm_db=l2,
                     max_positive_mass_db=pos_mass, max_negative_mass_db=neg_mass,
                     tolerance_db=tol)


def _validate_weights(raw: Any, label: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(raw, list) or len(raw) != FEATURE_COUNT:
        raise DenseAssetV2Error(f"{label} must be a {FEATURE_COUNT}x{BIN_COUNT} matrix")
    out = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != BIN_COUNT:
            raise DenseAssetV2Error(f"{label}[{i}] must have {BIN_COUNT} finite numbers")
        out.append(tuple(_assert_float(v, f"{label}[{i}][{j}]") for j, v in enumerate(row)))
    return tuple(out)


def _validate_coefficient_policy(raw: Any, route: str, tolerance: float,
                                 delivery_max_E: int) -> V2CoefficientPolicy:
    label = f"routes.{route}.coefficient_policy"
    p = _require_exact_keys(raw, _POLICY_KEYS, label)
    if p["status"] not in ("supported", "fallback"):
        raise DenseAssetV2Error(f"{label}.status must be 'supported' or 'fallback'")
    if p["interpolation_rule"] != INTERPOLATION_RULES["coefficients"]:
        raise DenseAssetV2Error(f"{label}.interpolation_rule mismatch")
    route_policy = _assert_text(p["route_policy"], f"{label}.route_policy")
    reason = p["reason"]
    if reason is not None:
        reason = _assert_text(reason, f"{label}.reason")
    knots_raw = p["knots"]
    if not isinstance(knots_raw, list):
        raise DenseAssetV2Error(f"{label}.knots must be a list")
    if p["status"] == "fallback":
        if knots_raw or reason is None:
            raise DenseAssetV2Error(f"{label} fallback requires empty knots and a reason")
    else:
        if not knots_raw or reason is not None:
            raise DenseAssetV2Error(f"{label} supported requires knots and no reason")
    knots: list[V2CoefficientKnot] = []
    prev: int | None = None
    for i, item in enumerate(knots_raw):
        kl = f"{label}.knots[{i}]"
        k = _require_exact_keys(item, _KNOT_KEYS, kl)
        gain = _assert_int(k["gain"], f"{kl}.gain", nonnegative=True)
        if prev is not None and gain <= prev:
            raise DenseAssetV2Error(f"{kl}.gain must be strictly ascending")
        prev = gain
        if gain > delivery_max_E or gain >= DS_SATURATION_START_E or not LAW_DOMAIN_START <= gain <= LAW_DOMAIN_END:
            raise DenseAssetV2Error(f"{kl}.gain outside delivery/domain range")
        weights = _validate_weights(k["weights"], f"{kl}.weights")
        support = _validate_support(k["support"], f"{kl}.support", tolerance)
        prov = _require_exact_keys(k["provenance"], _PROV_KEYS, f"{kl}.provenance")
        origin = _assert_text(prov["origin"], f"{kl}.provenance.origin")
        wsha = _assert_sha(prov["weights_sha256_f64le"], f"{kl}.provenance.weights_sha256_f64le")
        if wsha != weights_sha256_f64le(weights):
            raise DenseAssetV2Error(f"{kl}.provenance.weights_sha256_f64le mismatch")
        td = _assert_sha(prov["training_digest"], f"{kl}.provenance.training_digest")
        rd = _assert_sha(prov["response_digest"], f"{kl}.provenance.response_digest")
        knots.append(V2CoefficientKnot(
            gain=gain, weights=weights, support=support,
            provenance=V2Provenance(origin=origin, weights_sha256_f64le=wsha,
                                    training_digest=td, response_digest=rd)))
    if knots and knots[-1].gain > delivery_max_E:
        raise DenseAssetV2Error(f"{label} knot above delivery_max_E")
    tp_raw = _require_exact_keys(p["training_provenance"], _TRAIN_KEYS,
                                 f"{label}.training_provenance")
    dig_raw = tp_raw["digests"]
    if not isinstance(dig_raw, Mapping) or not dig_raw:
        raise DenseAssetV2Error(f"{label}.training_provenance.digests must be nonempty mapping")
    digests: dict[str, str] = {}
    for k, v in dig_raw.items():
        if not isinstance(k, str):
            raise DenseAssetV2Error(f"{label}.training_provenance.digests key not string")
        _assert_text(k, f"{label}.training_provenance.digests key", max_len=100)
        digests[k] = _assert_sha(v, f"{label}.training_provenance.digests[{k}]")
    rows_raw = tp_raw["rows_by_knot"]
    if not isinstance(rows_raw, Mapping):
        raise DenseAssetV2Error(f"{label}.training_provenance.rows_by_knot must be mapping")
    rows: dict[str, int] = {}
    for k, v in rows_raw.items():
        if not isinstance(k, str):
            raise DenseAssetV2Error(f"{label}.rows_by_knot key not string")
        rows[_assert_text(k, f"{label}.rows_by_knot key", max_len=40)] = \
            _assert_int(v, f"{label}.rows_by_knot[{k}]", nonnegative=True)
    overlap = _assert_text(tp_raw["overlap_documented"],
                           f"{label}.training_provenance.overlap_documented", max_len=1000)
    sh_raw = _require_exact_keys(p["shifted_segment"], _SHIFTED_KEYS,
                                 f"{label}.shifted_segment")
    mode = sh_raw["mode"]
    if mode not in ("standard_linear_interpolation", "use_12000_coefficients",
                    "not_applicable_route_fallback"):
        raise DenseAssetV2Error(f"{label}.shifted_segment.mode invalid")
    decision = _assert_text(sh_raw["decision"], f"{label}.shifted_segment.decision", max_len=200)
    if mode == "use_12000_coefficients":
        if p["status"] != "supported":
            raise DenseAssetV2Error(f"{label}.shifted_segment requires supported policy")
        anchor = _assert_int(sh_raw["anchor_gain"], f"{label}.shifted_segment.anchor_gain")
        min_e = _assert_int(sh_raw["min_effective_gain"], f"{label}.shifted_segment.min_effective_gain")
        max_e = _assert_int(sh_raw["max_effective_gain"], f"{label}.shifted_segment.max_effective_gain")
        if anchor != SHIFT_GAIN_REFERENCE or min_e != anchor + 1 or max_e != delivery_max_E:
            raise DenseAssetV2Error(f"{label}.shifted_segment range must be 12001..delivery_max_E")
        if not knots or knots[-1].gain != anchor:
            raise DenseAssetV2Error(f"{label}.shifted_segment anchor knot must be last coefficient knot")
        vdig = _assert_sha(sh_raw["validation_digest"], f"{label}.shifted_segment.validation_digest")
    elif mode == "standard_linear_interpolation":
        if p["status"] != "supported" or not knots or knots[-1].gain <= SHIFT_GAIN_REFERENCE:
            raise DenseAssetV2Error(f"{label}.shifted_segment standard requires fitted shifted knot >12000")
        for key in ("anchor_gain", "min_effective_gain", "max_effective_gain", "validation_digest"):
            if sh_raw[key] is not None:
                raise DenseAssetV2Error(f"{label}.shifted_segment.{key} must be null for standard mode")
        anchor = min_e = max_e = vdig = None
    else:
        if p["status"] != "fallback":
            raise DenseAssetV2Error(f"{label}.shifted_segment fallback mode requires fallback policy")
        for key in ("anchor_gain", "min_effective_gain", "max_effective_gain", "validation_digest"):
            if sh_raw[key] is not None:
                raise DenseAssetV2Error(f"{label}.shifted_segment.{key} must be null for fallback mode")
        anchor = min_e = max_e = vdig = None
    shifted = V2ShiftedSegmentPolicy(
        mode=mode, anchor_gain=anchor, min_effective_gain=min_e,
        max_effective_gain=max_e, validation_digest=vdig, decision=decision)
    return V2CoefficientPolicy(
        status=p["status"], reason=reason, route_policy=route_policy,
        interpolation_rule=p["interpolation_rule"], knots=tuple(knots),
        shifted_segment=shifted,
        training_provenance=V2TrainingProvenance(digests=digests, rows_by_knot=rows,
                                                 overlap_documented=overlap))


def _validate_route(raw: Any, route: str, tolerance: float,
                    delivery_max_E: int) -> V2Route:
    label = f"routes.{route}"
    r = _require_exact_keys(raw, _ROUTE_KEYS, label)
    if r["route"] != route:
        raise DenseAssetV2Error(f"{label}.route must match key {route!r}")
    fp = _assert_sha(r["invariant_fingerprint"], f"{label}.invariant_fingerprint")
    if fp != ROUTE_INVARIANT_FINGERPRINTS[route]:
        raise DenseAssetV2Error(f"{label}.invariant_fingerprint mismatch")
    cabs_raw = r["cab_bank_digests"]
    if not isinstance(cabs_raw, Mapping) or set(cabs_raw.keys()) != {"0x31", "0x41"}:
        raise DenseAssetV2Error(f"{label}.cab_bank_digests must have keys 0x31 and 0x41")
    cabs = {str(k): _assert_sha(v, f"{label}.cab_bank_digests.{k}") for k, v in cabs_raw.items()}
    if cabs != dict(ROUTE_CAB_BANK_DIGESTS[route]):
        raise DenseAssetV2Error(f"{label}.cab_bank_digests mismatch frozen route identity")
    grid = _validate_grid(r["selection_grid"], route)
    law = _validate_law(r["operating_law"], route)
    if law.delivery_max_E != delivery_max_E:
        raise DenseAssetV2Error(f"{label}.operating_law.delivery_max_E inconsistent across routes")
    interp = _require_exact_keys(r["interpolation_rules"], _INTERP_KEYS, f"{label}.interpolation_rules")
    for component in ("knees", "base", "coefficients"):
        if interp[component] != INTERPOLATION_RULES[component]:
            raise DenseAssetV2Error(f"{label}.interpolation_rules.{component} mismatch")
    knees = _validate_knee_knots(r["knee_knots"], route, delivery_max_E)
    bases = _validate_base_knots(r["base_knots"], route, delivery_max_E)
    knee_es = {k.E for k in knees}
    for b in bases:
        if b.E not in knee_es:
            raise DenseAssetV2Error(f"{label} base knot E={b.E} has no matching knee knot")
    policy = _validate_coefficient_policy(r["coefficient_policy"], route, tolerance, delivery_max_E)
    return V2Route(
        route=route, invariant_fingerprint=fp, cab_bank_digests=cabs,
        selection_grid=grid, operating_law=law, interpolation_rules=dict(interp),
        knee_knots=knees, base_knots=bases, coefficient_policy=policy)


def _validate_deep_cut_corrections(raw: Any) -> tuple[V2DeepCutTerm, ...]:
    if not isinstance(raw, list) or len(raw) != len(DEEP_CUT_TERM_NAMES):
        raise DenseAssetV2Error(
            f"deep_cut_corrections must be a list of exactly {len(DEEP_CUT_TERM_NAMES)} terms")
    out: list[V2DeepCutTerm] = []
    for idx, expected_name in enumerate(DEEP_CUT_TERM_NAMES):
        label = f"deep_cut_corrections[{idx}]"
        term = _require_exact_keys(raw[idx], _DEEP_CUT_TERM_KEYS, label)
        if term["name"] != expected_name:
            raise DenseAssetV2Error(f"{label}.name mismatch")
        expected_formula = (DEEP_CUT_ACTIVATION_FORMULA_T1 if idx == 0
                            else DEEP_CUT_ACTIVATION_FORMULA_T2)
        formula = _assert_text(term["activation_formula"], f"{label}.activation_formula",
                               max_len=700)
        if formula != expected_formula:
            raise DenseAssetV2Error(f"{label}.activation_formula mismatch")
        alpha_raw = term["alpha_constants"]
        expected_alpha_keys = _ALPHA_KEYS_T1 if idx == 0 else _ALPHA_KEYS_T2
        alpha_obj = _require_exact_keys(alpha_raw, expected_alpha_keys,
                                       f"{label}.alpha_constants")
        alpha_consts = {
            str(k): _assert_float(v, f"{label}.alpha_constants.{k}")
            for k, v in alpha_obj.items()
        }
        for lo_key in sorted(expected_alpha_keys):
            if lo_key.endswith("_lo"):
                hi_key = lo_key[:-3] + "_hi"
                if hi_key in alpha_consts and not alpha_consts[lo_key] < alpha_consts[hi_key]:
                    raise DenseAssetV2Error(
                        f"{label}.alpha_constants.{lo_key} must be < {hi_key}")
        bands = _require_exact_keys(term["band_definitions"], _DEEP_CUT_BAND_KEYS,
                                    f"{label}.band_definitions")
        ml = _require_exact_keys(bands["m_low"], _DEEP_CUT_RANGE_KEYS,
                                 f"{label}.band_definitions.m_low")
        mt = _require_exact_keys(bands["m_tail"], _DEEP_CUT_RANGE_KEYS,
                                 f"{label}.band_definitions.m_tail")
        tp = _require_exact_keys(bands["correction_taper"], _DEEP_CUT_TAPER_KEYS,
                                 f"{label}.band_definitions.correction_taper")
        ml_first = _assert_int(ml["first_bin"], f"{label}.band_definitions.m_low.first_bin")
        ml_last = _assert_int(ml["last_bin"], f"{label}.band_definitions.m_low.last_bin")
        mt_first = _assert_int(mt["first_bin"], f"{label}.band_definitions.m_tail.first_bin")
        mt_last = _assert_int(mt["last_bin"], f"{label}.band_definitions.m_tail.last_bin")
        tp_start = _assert_int(tp["start_bin"],
                               f"{label}.band_definitions.correction_taper.start_bin")
        tp_end = _assert_int(tp["end_bin"], f"{label}.band_definitions.correction_taper.end_bin")
        if (ml_first, ml_last) != DEEP_CUT_M_LOW_BINS:
            raise DenseAssetV2Error(f"{label}.band_definitions.m_low mismatch")
        if (mt_first, mt_last) != DEEP_CUT_M_TAIL_BINS:
            raise DenseAssetV2Error(f"{label}.band_definitions.m_tail mismatch")
        if (tp_start, tp_end) != (DEEP_CUT_TAPER_START_BIN, DEEP_CUT_TAPER_END_BIN):
            raise DenseAssetV2Error(f"{label}.band_definitions.correction_taper bins mismatch")
        if tp["rule"] != DEEP_CUT_TAPER_RULE:
            raise DenseAssetV2Error(f"{label}.band_definitions.correction_taper.rule mismatch")
        gain_rule = _assert_text(term["gain_interpolation_rule"],
                                 f"{label}.gain_interpolation_rule", max_len=300)
        if gain_rule != DEEP_CUT_GAIN_RULE:
            raise DenseAssetV2Error(f"{label}.gain_interpolation_rule mismatch")
        corr = _assert_float_list(term["correction_db"], BIN_COUNT,
                                  f"{label}.correction_db")
        if corr[0] != 0.0:
            raise DenseAssetV2Error(f"{label}.correction_db[0] must be 0.0")
        if any(v != 0.0 for v in corr[DEEP_CUT_TAPER_END_BIN:]):
            raise DenseAssetV2Error(
                f"{label}.correction_db must be zero at/after bin {DEEP_CUT_TAPER_END_BIN}")
        knots_raw = term["gain_knots"]
        if not isinstance(knots_raw, list) or len(knots_raw) != len(DEEP_CUT_GAIN_KNOTS):
            raise DenseAssetV2Error(f"{label}.gain_knots count mismatch")
        knots: list[V2GainKnot] = []
        for ki, expected_E in enumerate(DEEP_CUT_GAIN_KNOTS):
            kl = f"{label}.gain_knots[{ki}]"
            kk = _require_exact_keys(knots_raw[ki], _GAIN_KNOT_KEYS, kl)
            E = _assert_int(kk["E"], f"{kl}.E")
            if expected_E != E:
                raise DenseAssetV2Error(f"{kl}.E must be {expected_E}")
            kc = _assert_float_list(kk["correction_db"], BIN_COUNT, f"{kl}.correction_db")
            if kc[0] != 0.0:
                raise DenseAssetV2Error(f"{kl}.correction_db[0] must be 0.0")
            if any(v != 0.0 for v in kc[DEEP_CUT_TAPER_END_BIN:]):
                raise DenseAssetV2Error(
                    f"{kl}.correction_db must be zero at/after bin {DEEP_CUT_TAPER_END_BIN}")
            knots.append(V2GainKnot(E=E, correction_db=kc))
        if knots[0].correction_db != corr:
            raise DenseAssetV2Error(
                f"{label}.correction_db must equal the first gain knot correction_db")
        prov_raw = _require_exact_keys(term["training_provenance"], _DEEP_CUT_PROV_KEYS,
                                       f"{label}.training_provenance")
        ids_raw = prov_raw["dev_shape_ids"]
        if not isinstance(ids_raw, list) or not ids_raw or any(
                not isinstance(x, str) for x in ids_raw):
            raise DenseAssetV2Error(f"{label}.training_provenance.dev_shape_ids must be a list")
        ids = tuple(_assert_text(x, f"{label}.training_provenance.dev_shape_ids", max_len=80)
                    for x in ids_raw)
        if ids != DEEP_CUT_DEV_SHAPE_IDS_BY_TERM[idx]:
            raise DenseAssetV2Error(
                f"{label}.training_provenance.dev_shape_ids mismatch")
        dig_raw = prov_raw["measured_delta_digests"]
        if not isinstance(dig_raw, Mapping) or not dig_raw:
            raise DenseAssetV2Error(
                f"{label}.training_provenance.measured_delta_digests must be nonempty")
        digests = {}
        for k, v in dig_raw.items():
            if not isinstance(k, str):
                raise DenseAssetV2Error(
                    f"{label}.training_provenance.measured_delta_digests key not string")
            digests[_assert_text(k, f"{label}.training_provenance.measured_delta_digests key",
                                 max_len=100)] = _assert_sha(
                v, f"{label}.training_provenance.measured_delta_digests[{k}]")
        fit_sha = _assert_sha(prov_raw["fit_script_sha256"],
                              f"{label}.training_provenance.fit_script_sha256")
        asset_pin = _assert_sha(prov_raw["asset_pin_sha256"],
                                f"{label}.training_provenance.asset_pin_sha256")
        out.append(V2DeepCutTerm(
            name=expected_name, activation_formula=formula,
            alpha_constants=alpha_consts,
            m_low_first_bin=ml_first, m_low_last_bin=ml_last,
            m_tail_first_bin=mt_first, m_tail_last_bin=mt_last,
            taper_start_bin=tp_start, taper_end_bin=tp_end, taper_rule=tp["rule"],
            gain_interpolation_rule=gain_rule, correction_db=corr,
            gain_knots=tuple(knots),
            provenance=V2DeepCutProvenance(
                dev_shape_ids=ids, measured_delta_digests=digests,
                fit_script_sha256=fit_sha, asset_pin_sha256=asset_pin)))
    return tuple(out)


def validate_dense_v2(data: Any) -> DenseCalibrationV2:
    """Validate a v2 asset mapping or return an already validated immutable record."""
    if isinstance(data, DenseCalibrationV2):
        return data
    root = _require_exact_keys(data, _ROOT_KEYS, "v2 asset")
    if root["schema"] != SCHEMA:
        raise DenseAssetV2Error(f"schema must be {SCHEMA!r}")
    if root["asset_version"] != ASSET_VERSION:
        raise DenseAssetV2Error(f"asset_version must be {ASSET_VERSION!r}")
    if _assert_int(root["binary_rate_hz"], "binary_rate_hz") != BINARY_RATE_HZ:
        raise DenseAssetV2Error(f"binary_rate_hz must be {BINARY_RATE_HZ}")
    if _assert_int(root["nam_rate_hz"], "nam_rate_hz") != NAM_RATE_HZ:
        raise DenseAssetV2Error(f"nam_rate_hz must be {NAM_RATE_HZ}")
    if _assert_int(root["bins"], "bins") != BIN_COUNT:
        raise DenseAssetV2Error(f"bins must be {BIN_COUNT}")
    if tuple(root["knee_bins"]) != KNEE_BINS if isinstance(root["knee_bins"], list) else True:
        raise DenseAssetV2Error("knee_bins must be exactly [2..41]")
    if tuple(root["taper_bins"]) != TAPER_BINS if isinstance(root["taper_bins"], list) else True:
        raise DenseAssetV2Error("taper_bins must be exactly [42..47]")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in root["knee_bins"]):
        raise DenseAssetV2Error("knee_bins must be integers")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in root["taper_bins"]):
        raise DenseAssetV2Error("taper_bins must be integers")
    if _assert_float(root["feature_scale_db"], "feature_scale_db") != FEATURE_SCALE_DB:
        raise DenseAssetV2Error(f"feature_scale_db must be {FEATURE_SCALE_DB}")
    fo = root["feature_order"]
    if not isinstance(fo, list) or tuple(fo) != dense_feature_order():
        raise DenseAssetV2Error("feature_order does not match frozen 119-feature order")
    tol = _assert_float(root["support_tolerance_db"], "support_tolerance_db")
    if tol != SUPPORT_TOLERANCE_DB:
        raise DenseAssetV2Error("support_tolerance_db mismatch")
    sha_fields = {
        "protocol_sha256": PROTOCOL_SHA256, "table_sha256": TABLE_SHA256,
        "c80_sha256": C80_SHA256, "di_sha256": DI_SHA256,
    }
    for key, want in sha_fields.items():
        got = _assert_sha(root[key], key)
        if got != want:
            raise DenseAssetV2Error(f"{key} does not match frozen identity")
    routes_raw = root["routes"]
    if not isinstance(routes_raw, Mapping) or set(routes_raw.keys()) != {"C80", "Direct"}:
        raise DenseAssetV2Error("routes must contain exactly C80 and Direct")
    # derive common delivery max from C80 then verify Direct matches inside route validator
    c80_raw = routes_raw["C80"] if isinstance(routes_raw["C80"], Mapping) else None
    c80_law_raw = c80_raw["operating_law"] if c80_raw is not None else None
    c80_law = _require_exact_keys(c80_law_raw, _LAW_KEYS, "routes.C80.operating_law")
    delivery_max = _assert_int(c80_law["delivery_max_E"], "routes.C80.operating_law.delivery_max_E")
    routes = {name: _validate_route(routes_raw[name], name, tol, delivery_max)
              for name in ("C80", "Direct")}
    for name in ("C80", "Direct"):
        pol = routes[name].coefficient_policy
        if pol.knots and max(k.gain for k in pol.knots) > delivery_max:
            raise DenseAssetV2Error(f"routes.{name} coefficient knot above delivery_max_E")
    deep_cut = _validate_deep_cut_corrections(root["deep_cut_corrections"])
    asset_sha = hashlib.sha256(_canonical_bytes(root)).hexdigest()
    return DenseCalibrationV2(
        schema=SCHEMA, asset_version=ASSET_VERSION, binary_rate_hz=BINARY_RATE_HZ,
        nam_rate_hz=NAM_RATE_HZ, bins=BIN_COUNT, knee_bins=KNEE_BINS,
        taper_bins=TAPER_BINS, feature_scale_db=FEATURE_SCALE_DB,
        feature_order=dense_feature_order(), support_tolerance_db=tol,
        protocol_sha256=PROTOCOL_SHA256, table_sha256=TABLE_SHA256,
        c80_sha256=C80_SHA256, di_sha256=DI_SHA256, routes=routes,
        deep_cut_corrections=deep_cut, asset_sha256=asset_sha)


def serialize_dense_v2(data: Any) -> bytes:
    validate_dense_v2(data)
    return _canonical_bytes(data)


def load_dense_v2(path: Any, expected_sha256: str | None = None) -> DenseCalibrationV2:
    from pathlib import Path
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _HEX64.match(expected.lower()):
        raise DenseAssetV2Error("v2 asset is not approved (no pinned sha256)")
    expected = expected.lower()
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise DenseAssetV2Error(f"v2 asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _parse_strict_json(raw)
    if _canonical_bytes(parsed) != raw:
        raise DenseAssetV2Error("v2 asset bytes are not canonical UTF-8 JSON with one trailing LF")
    cal = validate_dense_v2(parsed)
    if cal.asset_sha256 != actual:
        raise DenseAssetV2Error("internal v2 asset digest mismatch")
    return cal


def load_dense_v2_bytes(raw: bytes, expected_sha256: str | None = None) -> DenseCalibrationV2:
    """Validate exact canonical bytes of a v2 asset without filesystem I/O."""
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _HEX64.match(expected.lower()):
        raise DenseAssetV2Error("v2 asset is not approved (no pinned sha256)")
    expected = expected.lower()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise DenseAssetV2Error(f"v2 asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _parse_strict_json(raw)
    if _canonical_bytes(parsed) != raw:
        raise DenseAssetV2Error("v2 asset bytes are not canonical UTF-8 JSON with one trailing LF")
    cal = validate_dense_v2(parsed)
    if cal.asset_sha256 != actual:
        raise DenseAssetV2Error("internal v2 asset digest mismatch")
    return cal


# --------------------------------------------------------------------------- pure evaluator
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


def build_calibration_v2(parts: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble a v2 asset mapping from frozen parts (used by exporter/tests).

    ``parts`` must contain ``routes`` keyed C80/Direct, each with
    ``delivery_max_E``, ``knee_knots``, ``base_knots`` and ``coefficient_policy``.
    Selection grid, law metadata, route identities, fixed feature order and
    identities are filled from the frozen v2 contract, never from caller text.
    """
    if not isinstance(parts, Mapping) or set(parts.keys()) != {"routes", "deep_cut_corrections"}:
        raise DenseAssetV2Error("parts must contain exactly routes and deep_cut_corrections")
    routes_raw = parts["routes"]
    if not isinstance(routes_raw, Mapping) or set(routes_raw.keys()) != {"C80", "Direct"}:
        raise DenseAssetV2Error("parts.routes must contain exactly C80 and Direct")
    # delivery max must be consistent; take C80 and verify Direct equals it
    if not isinstance(routes_raw["C80"], Mapping) or "delivery_max_E" not in routes_raw["C80"]:
        raise DenseAssetV2Error("C80 parts must include delivery_max_E")
    dmax = routes_raw["C80"]["delivery_max_E"]
    if isinstance(dmax, bool) or not isinstance(dmax, int):
        raise DenseAssetV2Error("delivery_max_E must be an integer")
    routes: dict[str, Any] = {}
    for route in ("C80", "Direct"):
        p = routes_raw[route]
        if not isinstance(p, Mapping) or set(p.keys()) != {
                "delivery_max_E", "knee_knots", "base_knots", "coefficient_policy",
                "selection_grid"}:
            raise DenseAssetV2Error(f"parts.routes.{route} keys mismatch")
        if p["delivery_max_E"] != dmax:
            raise DenseAssetV2Error("delivery_max_E must be identical across routes")
        routes[route] = {
            "route": route,
            "invariant_fingerprint": ROUTE_INVARIANT_FINGERPRINTS[route],
            "cab_bank_digests": dict(ROUTE_CAB_BANK_DIGESTS[route]),
            "selection_grid": p["selection_grid"],
            "operating_law": default_operating_law(dmax),
            "interpolation_rules": dict(INTERPOLATION_RULES),
            "knee_knots": list(p["knee_knots"]),
            "base_knots": list(p["base_knots"]),
            "coefficient_policy": p["coefficient_policy"],
        }
    asset = {
        "schema": SCHEMA, "asset_version": ASSET_VERSION,
        "binary_rate_hz": BINARY_RATE_HZ, "nam_rate_hz": NAM_RATE_HZ,
        "bins": BIN_COUNT, "knee_bins": list(KNEE_BINS), "taper_bins": list(TAPER_BINS),
        "feature_scale_db": FEATURE_SCALE_DB, "feature_order": list(dense_feature_order()),
        "support_tolerance_db": SUPPORT_TOLERANCE_DB,
        "protocol_sha256": PROTOCOL_SHA256, "table_sha256": TABLE_SHA256,
        "c80_sha256": C80_SHA256, "di_sha256": DI_SHA256,
        "routes": routes,
        "deep_cut_corrections": parts["deep_cut_corrections"],
    }
    validate_dense_v2(asset)
    return asset


__all__ = [
    "SCHEMA", "ASSET_VERSION", "ASSET_FILENAME", "APPROVED_ASSET_SHA256",
    "DenseAssetV2Error", "DenseCalibrationV2", "DeltaPredictionV2", "ComponentPredictionV2",
    "SupportCheckV2", "LawResult", "V2Route", "V2KneeKnot", "V2BaseKnot",
    "V2CoefficientKnot", "V2Support", "V2Provenance", "V2TrainingProvenance",
    "V2CoefficientPolicy", "V2ShiftedSegmentPolicy", "V2SelectionGrid", "V2SelectionKnot", "V2OperatingLaw",
    "V2DeepCutTerm", "V2GainKnot", "V2DeepCutProvenance",
    "deep_cut_activations_v2", "deep_cut_activation_v2",
    "law_at", "validate_dense_v2", "serialize_dense_v2", "load_dense_v2", "load_dense_v2_bytes",
    "build_calibration_v2", "default_selection_grid", "default_operating_law",
    "curve_sha256", "nullable_curve_sha256", "weights_sha256_f64le",
    "weights_sha256_f64be", "drive_features_v2",
    "drive_support_metrics_v2", "drive_support_mass_metrics_v2", "check_support_v2",
    "SUPPORT_KIND", "SUPPORT_VERSION", "predict_delta_v2",
    "predict_knees_v2", "predict_base_v2", "INTERPOLATION_RULES",
]
