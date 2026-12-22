#!/usr/bin/env python3
"""Pure dense-drive evaluator and canonical calibration loader (task 72A).

Public measure-independent API
------------------------------
``load_dense_calibration(path, expected_sha256)``
    Read, hash and validate the frozen ``nam2krig.dense.v1`` asset.  Loader and
    integrity checks are the ONLY code in this module that touches the disk.

``predict_neutral(settings, calibration)``
    Interpolate the 40 neutral/stock knees in raw Gain for one calibrated cell.

``build_drive(points, neutral)``
    Build the 256-bin requested drive from 40 measured NAM points and the
    neutral prediction (bins 2..41 = neutral - NAM; deterministic half-cosine
    continuation on bins 42..47; stock zeros elsewhere).

``predict_flat(settings, decoded_drive, calibration)``
    Evaluate the 119-feature regularised regression per knot, require support
    at every used knot, and linearly interpolate the 256-bin response change
    in Gain.  Accepts the *decoded* 0x11 drive, never an unverified request.

No prediction function reads or writes files, invokes a renderer, or consumes
any model identifier/name/family/author field.  Unsupported outcomes are typed
records (``status="unsupported"``); malformed assets and nonfinite/bad-shape
inputs raise :class:`DenseCalibrationError` / :class:`DenseIntegrityError`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .dense_types import (
    ALLOWED_CELLS,
    ASSET_VERSION,
    BINARY_RATE_HZ,
    BIN_COUNT,
    C80_SHA256,
    DI_SHA256,
    FEATURE_COUNT,
    FEATURE_SCALE_DB,
    KNEE_BINS,
    KNEE_COUNT,
    NAM_RATE_HZ,
    SCHEMA,
    SUPPORT_TOLERANCE_DB,
    TABLE_SHA256,
    TAPER_BINS,
    TAPER_SPAN,
    VALID_KNEE_STATUSES,
    DenseCalibration,
    DenseCalibrationError,
    DenseCell,
    DenseDecision,
    DenseIntegrityError,
    DenseKnot,
    DenseMeasurement,
    DensePrediction,
    DenseSettings,
    DenseSupportLimits,
    DriveBuild,
    GainBracket,
    KneePoint,
    NeutralPrediction,
    SupportCheck,
)
from .dense_types import dense_feature_order

KNEE_HZ = {k: k * BINARY_RATE_HZ / 512.0 for k in KNEE_BINS}

_ROOT_KEYS = frozenset({
    "schema", "asset_version", "binary_rate_hz", "nam_rate_hz", "bins",
    "knee_bins", "taper_bins", "feature_scale_db", "feature_order",
    "support_tolerance_db", "protocol_sha256", "table_sha256", "c80_sha256",
    "di_sha256", "cells",
})
_CELL_KEYS = frozenset({
    "cell", "settings_fingerprint", "ds", "definition", "amp_volume",
    "rig_volume", "knots",
})
_KNOT_KEYS = frozenset({
    "gain", "knees_dbfs", "valid_mask", "weights", "support",
})
_SUPPORT_KEYS = frozenset({
    "min_db", "max_db", "max_abs_first_difference_db", "max_l2_norm_db",
})


# --------------------------------------------------------------------------- canonical JSON / loader helpers
def _canonical_bytes(data: Any) -> bytes:
    try:
        text = json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise DenseCalibrationError(f"calibration is not finite JSON data: {exc}") from exc
    return (text + "\n").encode("utf-8")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DenseCalibrationError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> Any:
    raise DenseCalibrationError(f"nonfinite JSON constant {value!r} is not allowed")


def _parse_finite_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise DenseCalibrationError(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise DenseCalibrationError(f"nonfinite JSON number {text!r} is not allowed")
    return value


def _parse_strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DenseCalibrationError(f"calibration is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except DenseCalibrationError:
        raise
    except (ValueError, TypeError) as exc:
        raise DenseCalibrationError(f"calibration JSON is invalid: {exc}") from exc


def _require_exact_keys(obj: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise DenseCalibrationError(f"{label} must be an object")
    actual = set(obj.keys())
    if actual != set(keys):
        missing = sorted(set(keys) - actual)
        extra = sorted(str(k) for k in actual - set(keys))
        raise DenseCalibrationError(
            f"{label} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _schema_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DenseCalibrationError(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise DenseCalibrationError(f"{label} is not a finite float") from exc
    if not math.isfinite(out):
        raise DenseCalibrationError(f"{label} must be finite")
    return out


def _schema_int(value: Any, label: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DenseCalibrationError(f"{label} must be an integer")
    if nonnegative and value < 0:
        raise DenseCalibrationError(f"{label} must be >= 0")
    return int(value)


def _schema_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise DenseCalibrationError(f"{label} must be a 64-character sha256 string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise DenseCalibrationError(f"{label} must be hexadecimal") from exc
    return value.lower()


def _schema_float_list(value: Any, length: int, label: str,
                       *, allow_none_mask: Sequence[bool] | None = None
                       ) -> tuple[float | None, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise DenseCalibrationError(f"{label} must have exactly {length} elements")
    out: list[float | None] = []
    for index, item in enumerate(value):
        if item is None:
            if allow_none_mask is None or allow_none_mask[index]:
                out.append(None)
                continue
            raise DenseCalibrationError(f"{label}[{index}] must be finite, not null")
        out.append(_schema_float(item, f"{label}[{index}]"))
    return tuple(out)


def _validate_support(raw: Any, label: str, tolerance: float) -> DenseSupportLimits:
    support = _require_exact_keys(raw, _SUPPORT_KEYS, f"{label}.support")
    min_raw = support["min_db"]
    max_raw = support["max_db"]
    mins = _schema_float_list(min_raw, KNEE_COUNT, f"{label}.support.min_db")
    maxs = _schema_float_list(max_raw, KNEE_COUNT, f"{label}.support.max_db")
    # The helper above may return None only when allowed, which it is not here.
    assert all(v is not None for v in mins) and all(v is not None for v in maxs)
    min_floats = tuple(float(v) for v in mins)
    max_floats = tuple(float(v) for v in maxs)
    for index, (lo, hi) in enumerate(zip(min_floats, max_floats)):
        if lo > hi:
            raise DenseCalibrationError(
                f"{label}.support coordinate {index} has min {lo} > max {hi}")
    first_diff = _schema_float(support["max_abs_first_difference_db"],
                               f"{label}.support.max_abs_first_difference_db")
    l2_norm = _schema_float(support["max_l2_norm_db"],
                            f"{label}.support.max_l2_norm_db")
    if first_diff < 0.0:
        raise DenseCalibrationError(f"{label}.support.max_abs_first_difference_db must be >= 0")
    if l2_norm < 0.0:
        raise DenseCalibrationError(f"{label}.support.max_l2_norm_db must be >= 0")
    return DenseSupportLimits(
        min_db=min_floats, max_db=max_floats,
        max_abs_first_difference_db=first_diff, max_l2_norm_db=l2_norm,
        tolerance_db=tolerance,
    )


def _validate_knot(raw: Any, label: str, tolerance: float) -> DenseKnot:
    knot = _require_exact_keys(raw, _KNOT_KEYS, label)
    gain = _schema_int(knot["gain"], f"{label}.gain", nonnegative=True)
    mask_raw = knot["valid_mask"]
    if not isinstance(mask_raw, list) or len(mask_raw) != KNEE_COUNT:
        raise DenseCalibrationError(f"{label}.valid_mask must have exactly {KNEE_COUNT} booleans")
    if any(not isinstance(flag, bool) for flag in mask_raw):
        raise DenseCalibrationError(f"{label}.valid_mask entries must be booleans")
    mask = tuple(mask_raw)
    knees_raw = knot["knees_dbfs"]
    if not isinstance(knees_raw, list) or len(knees_raw) != KNEE_COUNT:
        raise DenseCalibrationError(f"{label}.knees_dbfs must have exactly {KNEE_COUNT} values")
    knees: list[float | None] = []
    for index, item in enumerate(knees_raw):
        if item is None:
            if mask[index]:
                raise DenseCalibrationError(
                    f"{label}.knees_dbfs[{index}] is null but valid_mask is true")
            knees.append(None)
            continue
        value = _schema_float(item, f"{label}.knees_dbfs[{index}]")
        knees.append(value)

    weights_raw = knot["weights"]
    if not isinstance(weights_raw, list) or len(weights_raw) != FEATURE_COUNT:
        raise DenseCalibrationError(
            f"{label}.weights must be a {FEATURE_COUNT}x{BIN_COUNT} matrix")
    weights: list[tuple[float, ...]] = []
    for row_index, row in enumerate(weights_raw):
        if not isinstance(row, list) or len(row) != BIN_COUNT:
            raise DenseCalibrationError(
                f"{label}.weights[{row_index}] must have exactly {BIN_COUNT} finite numbers")
        weights.append(tuple(
            _schema_float(item, f"{label}.weights[{row_index}][{bin_index}]")
            for bin_index, item in enumerate(row)
        ))
    support = _validate_support(knot["support"], label, tolerance)
    return DenseKnot(
        gain=gain, knees_dbfs=tuple(knees), valid_mask=mask,
        weights=tuple(weights), support=support,
    )


def _validate_cell(raw: Any, cell_name: str, tolerance: float) -> DenseCell:
    label = f"cells.{cell_name}"
    cell = _require_exact_keys(raw, _CELL_KEYS, label)
    if cell["cell"] != cell_name:
        raise DenseCalibrationError(
            f"{label}.cell must match its key {cell_name!r}, got {cell['cell']!r}")
    fingerprint = _schema_sha256(cell["settings_fingerprint"], f"{label}.settings_fingerprint")
    ds = _schema_int(cell["ds"], f"{label}.ds", nonnegative=True)
    definition = _schema_int(cell["definition"], f"{label}.definition", nonnegative=True)
    amp_volume = _schema_int(cell["amp_volume"], f"{label}.amp_volume", nonnegative=True)
    rig_volume = _schema_int(cell["rig_volume"], f"{label}.rig_volume", nonnegative=True)
    if amp_volume > 16383:
        raise DenseCalibrationError(f"{label}.amp_volume must be <= 16383")
    if rig_volume > 16383:
        raise DenseCalibrationError(f"{label}.rig_volume must be <= 16383")
    knots_raw = cell["knots"]
    if not isinstance(knots_raw, list) or not knots_raw:
        raise DenseCalibrationError(f"{label}.knots must be a non-empty list")
    knots: list[DenseKnot] = []
    prev_gain: int | None = None
    for index, raw_knot in enumerate(knots_raw):
        knot = _validate_knot(raw_knot, f"{label}.knots[{index}]", tolerance)
        if prev_gain is not None and knot.gain <= prev_gain:
            if knot.gain == prev_gain:
                raise DenseCalibrationError(
                    f"{label}.knots duplicate Gain {knot.gain}")
            raise DenseCalibrationError(
                f"{label}.knots Gains must be strictly ascending")
        prev_gain = knot.gain
        knots.append(knot)
    return DenseCell(
        name=cell_name, settings_fingerprint=fingerprint, ds=ds, definition=definition,
        amp_volume=amp_volume, rig_volume=rig_volume, knots=tuple(knots),
    )


def validate_dense_calibration(data: Any) -> DenseCalibration:
    """Validate a dense calibration mapping and return an immutable asset.

    Does no disk I/O.  Raises :class:`DenseCalibrationError` for any schema,
    shape, duplicate, finiteness, pin or digest failure.
    """
    if isinstance(data, DenseCalibration):
        return data
    root = _require_exact_keys(data, _ROOT_KEYS, "calibration")
    if root["schema"] != SCHEMA:
        raise DenseCalibrationError(
            f"calibration schema must be {SCHEMA!r}, got {root['schema']!r}")
    if root["asset_version"] != ASSET_VERSION:
        raise DenseCalibrationError(
            f"calibration asset_version must be {ASSET_VERSION!r}, "
            f"got {root['asset_version']!r}")
    binary_rate = _schema_int(root["binary_rate_hz"], "binary_rate_hz")
    if binary_rate != BINARY_RATE_HZ:
        raise DenseCalibrationError(f"binary_rate_hz must be {BINARY_RATE_HZ}")
    nam_rate = _schema_int(root["nam_rate_hz"], "nam_rate_hz")
    if nam_rate != NAM_RATE_HZ:
        raise DenseCalibrationError(f"nam_rate_hz must be {NAM_RATE_HZ}")
    bins = _schema_int(root["bins"], "bins")
    if bins != BIN_COUNT:
        raise DenseCalibrationError(f"bins must be {BIN_COUNT}")
    knee_bins = root["knee_bins"]
    if (not isinstance(knee_bins, list) or len(knee_bins) != KNEE_COUNT
            or any(isinstance(v, bool) or not isinstance(v, int) for v in knee_bins)
            or tuple(knee_bins) != KNEE_BINS):
        raise DenseCalibrationError("knee_bins must be exactly [2..41]")
    taper_bins = root["taper_bins"]
    if (not isinstance(taper_bins, list) or len(taper_bins) != len(TAPER_BINS)
            or any(isinstance(v, bool) or not isinstance(v, int) for v in taper_bins)
            or tuple(taper_bins) != TAPER_BINS):
        raise DenseCalibrationError("taper_bins must be exactly [42..47]")
    feature_scale = _schema_float(root["feature_scale_db"], "feature_scale_db")
    if feature_scale != FEATURE_SCALE_DB:
        raise DenseCalibrationError(f"feature_scale_db must be {FEATURE_SCALE_DB}")
    feature_order = root["feature_order"]
    if (not isinstance(feature_order, list)
            or tuple(feature_order) != dense_feature_order()):
        raise DenseCalibrationError("feature_order does not match the frozen 119-feature order")
    tolerance = _schema_float(root["support_tolerance_db"], "support_tolerance_db")
    if tolerance != SUPPORT_TOLERANCE_DB:
        raise DenseCalibrationError(f"support_tolerance_db must be {SUPPORT_TOLERANCE_DB!r}")

    protocol_sha = _schema_sha256(root["protocol_sha256"], "protocol_sha256")
    table_sha = _schema_sha256(root["table_sha256"], "table_sha256")
    c80_sha = _schema_sha256(root["c80_sha256"], "c80_sha256")
    di_sha = _schema_sha256(root["di_sha256"], "di_sha256")
    if table_sha != TABLE_SHA256:
        raise DenseCalibrationError("table_sha256 does not match the shipped calibration table")
    if c80_sha != C80_SHA256:
        raise DenseCalibrationError("c80_sha256 does not match the shipped C80 cabinet asset")
    if di_sha != DI_SHA256:
        raise DenseCalibrationError("di_sha256 does not match the shipped DI asset")

    cells_raw = root["cells"]
    if not isinstance(cells_raw, Mapping) or not cells_raw:
        raise DenseCalibrationError("cells must be a non-empty object")
    cells: dict[str, DenseCell] = {}
    for cell_name, raw_cell in cells_raw.items():
        if not isinstance(cell_name, str) or cell_name not in ALLOWED_CELLS:
            raise DenseCalibrationError(
                f"unsupported cell name {cell_name!r}; allowed {list(ALLOWED_CELLS)}")
        cells[cell_name] = _validate_cell(raw_cell, cell_name, tolerance)

    asset_sha = hashlib.sha256(_canonical_bytes(root)).hexdigest()
    return DenseCalibration(
        schema=SCHEMA, asset_version=ASSET_VERSION,
        binary_rate_hz=binary_rate, nam_rate_hz=nam_rate, bins=bins,
        knee_bins=KNEE_BINS, taper_bins=TAPER_BINS,
        feature_scale_db=feature_scale, feature_order=dense_feature_order(),
        support_tolerance_db=tolerance, protocol_sha256=protocol_sha,
        table_sha256=table_sha, c80_sha256=c80_sha, di_sha256=di_sha,
        cells=cells, asset_sha256=asset_sha,
    )


def serialize_dense_calibration(data: Mapping[str, Any]) -> bytes:
    """Validate and serialize an asset as canonical UTF-8 JSON + one trailing LF.

    Intended for the calibration exporter and fixture generator.  The asset
    itself never contains its own SHA-256; callers hash the returned bytes.
    """
    validate_dense_calibration(data)
    return _canonical_bytes(data)


def load_dense_calibration(path: str | Path, expected_sha256: str) -> DenseCalibration:
    """Load and validate the dense calibration asset from disk.

    The SHA-256 of the exact file bytes is compared to ``expected_sha256`` and
    the bytes must be exactly the canonical UTF-8 JSON form (sorted keys,
    compact separators, finite numbers, one trailing LF).  No other function
    in this module performs disk I/O.
    """
    expected = _schema_sha256(expected_sha256, "expected_sha256")
    asset_path = Path(path)
    try:
        raw = asset_path.read_bytes()
    except OSError as exc:
        raise DenseCalibrationError(f"dense calibration asset is unreadable: {exc}") from exc
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise DenseCalibrationError(
            f"dense calibration sha256 mismatch: expected {expected}, got {actual}")
    parsed = _parse_strict_json(raw)
    canonical = _canonical_bytes(parsed)
    if canonical != raw:
        raise DenseCalibrationError(
            "dense calibration bytes are not canonical UTF-8 JSON with one trailing LF")
    calibration = validate_dense_calibration(parsed)
    # validate_dense_calibration hashes the same canonical bytes; assert the
    # exact-byte identity explicitly so future edits cannot drift.
    if calibration.asset_sha256 != actual:
        raise DenseCalibrationError("internal dense calibration digest mismatch")
    return calibration


# --------------------------------------------------------------------------- evaluator validation helpers
def _as_calibration(calibration: Any) -> DenseCalibration:
    if isinstance(calibration, DenseCalibration):
        return calibration
    if isinstance(calibration, Mapping):
        return validate_dense_calibration(calibration)
    raise DenseIntegrityError("calibration must be a validated DenseCalibration or mapping")


def _validate_sha_input(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise DenseIntegrityError(f"{label} must be a 64-character sha256 string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise DenseIntegrityError(f"{label} must be hexadecimal") from exc
    return value.lower()


def _validate_settings_shape(settings: Any) -> DenseSettings:
    if not isinstance(settings, DenseSettings):
        raise DenseIntegrityError("settings must be a DenseSettings record")
    if not isinstance(settings.cell, str) or not settings.cell:
        raise DenseIntegrityError("settings.cell must be a non-empty string")
    for name in ("gain", "ds", "definition", "amp_volume", "rig_volume"):
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise DenseIntegrityError(f"settings.{name} must be an integer")
    if settings.ds < 0 or settings.definition < 0:
        raise DenseIntegrityError("settings ds/definition must be non-negative")
    if not 0 <= settings.amp_volume <= 16383:
        raise DenseIntegrityError("settings.amp_volume must be in 0..16383")
    if not 0 <= settings.rig_volume <= 16383:
        raise DenseIntegrityError("settings.rig_volume must be in 0..16383")
    _validate_sha_input(settings.c80_sha256, "settings.c80_sha256")
    _validate_sha_input(settings.neutral_settings_fingerprint,
                        "settings.neutral_settings_fingerprint")
    return settings


def _settings_compatibility(settings: DenseSettings, calibration: DenseCalibration
                            ) -> tuple[DenseCell | None, tuple[str, ...]]:
    cell = calibration.cells.get(settings.cell)
    if cell is None:
        return None, ("unsupported_cell",)
    reasons: list[str] = []
    if settings.c80_sha256.lower() != calibration.c80_sha256:
        reasons.append("c80_digest_mismatch")
    if settings.neutral_settings_fingerprint.lower() != cell.settings_fingerprint:
        reasons.append("settings_fingerprint_mismatch")
    if settings.ds != cell.ds:
        reasons.append("unsupported_ds")
    if settings.definition != cell.definition:
        reasons.append("unsupported_definition")
    if settings.amp_volume != cell.amp_volume:
        reasons.append("unsupported_amp_volume")
    if settings.rig_volume != cell.rig_volume:
        reasons.append("unsupported_rig_volume")
    return cell, tuple(dict.fromkeys(reasons))


def _gain_bracket(cell: DenseCell, gain: int) -> tuple[GainBracket | None,
                                                       tuple[DenseKnot, ...],
                                                       str | None]:
    knots = cell.knots
    if gain < knots[0].gain:
        return None, (), "gain_below_calibrated_range"
    if gain > knots[-1].gain:
        return None, (), "gain_above_calibrated_range"
    exact = cell.knot(gain)
    if exact is not None:
        return GainBracket(low_gain=gain, high_gain=gain, weight=0.0, exact_gain=True), (exact,), None
    low = max((k for k in knots if k.gain < gain), key=lambda k: k.gain)
    high = min((k for k in knots if k.gain > gain), key=lambda k: k.gain)
    weight = (gain - low.gain) / float(high.gain - low.gain)
    return (GainBracket(low_gain=low.gain, high_gain=high.gain, weight=weight,
                        exact_gain=False),
            (low, high), None)


def _coerce_drive(decoded_drive_db: Any, *, label: str = "decoded_drive_db"
                  ) -> tuple[float, ...]:
    if isinstance(decoded_drive_db, (str, bytes, bytearray)):
        raise DenseIntegrityError(f"{label} must be a 256-element numeric sequence")
    try:
        values = list(decoded_drive_db)
    except TypeError as exc:
        raise DenseIntegrityError(f"{label} must be a 256-element numeric sequence") from exc
    if len(values) != BIN_COUNT:
        raise DenseIntegrityError(f"{label} must have exactly {BIN_COUNT} bins")
    out: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DenseIntegrityError(f"{label}[{index}] must be a finite number")
        try:
            number = float(value)
        except OverflowError as exc:
            raise DenseIntegrityError(f"{label}[{index}] is not finite") from exc
        if not math.isfinite(number):
            raise DenseIntegrityError(f"{label}[{index}] must be finite")
        out.append(number)
    return tuple(out)


def drive_support_metrics(decoded_drive_db: Sequence[float]) -> tuple[float, float]:
    """Return ``(max_abs_first_difference_db, l2_norm_db)`` for a decoded drive.

    This is the single shared definition used by the C2 exporter to measure
    support and by the runtime evaluator to check it:

    * first difference is over the complete decoded 256-bin vector, so it
      includes the stock boundaries (bin 1->2 and 47->48) and the tapered
      bins 42..47;
    * L2 norm is over the 40 decoded input coordinates (bins 2..41).
    """
    values = _coerce_drive(decoded_drive_db)
    max_diff = 0.0
    for index in range(1, BIN_COUNT):
        diff = abs(values[index] - values[index - 1])
        if diff > max_diff:
            max_diff = diff
    l2 = math.sqrt(sum(values[k] * values[k] for k in KNEE_BINS))
    return float(max_diff), float(l2)


def drive_features(decoded_drive_db: Sequence[float]) -> tuple[float, ...]:
    """Return the frozen 119-feature vector for a decoded 256-bin drive.

    Coordinates are the decoded bins 2..41, ``u = d / 12``; the ordered groups
    are ``u`` (40), ``u**2`` (40), and adjacent products ``u[k] * u[k+1]``
    (39).  There is no intercept, so zero drive maps to all-zero features.
    """
    values = _coerce_drive(decoded_drive_db)
    d40 = values[2:42]
    u = [value / FEATURE_SCALE_DB for value in d40]
    linear = u
    squared = [value * value for value in u]
    adjacent = [u[index] * u[index + 1] for index in range(KNEE_COUNT - 1)]
    return tuple(linear + squared + adjacent)


# --------------------------------------------------------------------------- public evaluator functions
def predict_neutral(settings: DenseSettings, calibration: DenseCalibration
                    ) -> NeutralPrediction:
    """Predict the 40 neutral/stock knees for one calibrated cell and Gain.

    At an exact knot only that knot is used; otherwise the two bracketing knots
    in the *selected* cell are linearly interpolated in raw integer Gain.  No
    cross-cell interpolation, extrapolation, filling, projection or zero
    substitution is performed.  A missing/invalid required value makes the
    whole rig unsupported while reporting ``None`` for the unavailable
    coordinates.
    """
    cal = _as_calibration(calibration)
    settings_obj = _validate_settings_shape(settings)
    base = dict(
        cell=settings_obj.cell, gain=settings_obj.gain, bracket=None,
        neutral_knees_dbfs=(None,) * KNEE_COUNT,
        first_failing_coordinate=None, used_knot_gains=(),
        settings_fingerprint=settings_obj.neutral_settings_fingerprint,
        asset_sha256=cal.asset_sha256, asset_version=cal.asset_version,
        schema=cal.schema,
    )
    cell, compatibility = _settings_compatibility(settings_obj, cal)
    if compatibility:
        return NeutralPrediction(
            status="unsupported", reason=compatibility[0], reasons=compatibility,
            usable=False, **base)
    assert cell is not None
    bracket, used_knots, gain_reason = _gain_bracket(cell, settings_obj.gain)
    if gain_reason is not None:
        return NeutralPrediction(
            status="unsupported", reason=gain_reason, reasons=(gain_reason,),
            usable=False, **base)
    assert bracket is not None
    base["bracket"] = bracket
    base["used_knot_gains"] = tuple(k.gain for k in used_knots)

    knees: list[float | None] = []
    missing: list[int] = []
    for index, coordinate in enumerate(KNEE_BINS):
        available = True
        samples: list[float] = []
        for knot in used_knots:
            value = knot.knees_dbfs[index]
            if not knot.valid_mask[index] or value is None:
                available = False
                break
            samples.append(value)
        if not available:
            knees.append(None)
            missing.append(coordinate)
            continue
        if len(samples) == 1:
            knees.append(float(samples[0]))
        else:
            knees.append(float(samples[0] + bracket.weight * (samples[1] - samples[0])))
    base["neutral_knees_dbfs"] = tuple(knees)
    if missing:
        reasons = ("missing_neutral_knee",) + tuple(
            f"missing_neutral_knee_bin_{k}" for k in missing)
        base["first_failing_coordinate"] = missing[0]
        return NeutralPrediction(
            status="unsupported", reason="missing_neutral_knee",
            reasons=tuple(dict.fromkeys(reasons)), usable=False, **base)
    return NeutralPrediction(
        status="supported", reason=None, reasons=(), usable=True, **base)


def _empty_taper_provenance() -> dict[str, Any]:
    return {
        "kind": "half_cosine_continuation",
        "formula": "d[41]*(1+cos(pi*(k-41)/7))/2",
        "anchor_bin": 41,
        "bins": list(TAPER_BINS),
        "measured": False,
        "stock_bins_zero": "0, 1, 48..255",
    }


def build_drive(points: Sequence[KneePoint] | DenseMeasurement,
                neutral: NeutralPrediction) -> DriveBuild:
    """Build the requested 256-bin drive from 40 NAM points + neutral knees.

    The drive law is exactly ``d[k] = neutral_knee[k] - nam_knee[k]`` for
    k=2..41 (positive drives earlier), the deterministic continuation
    ``d[k] = d[41] * (1 + cos(pi * (k - 41) / 7)) / 2`` for k=42..47, and stock
    zero for bins 0, 1 and 48..255.  There is no cap, smoothing, Gain change or
    low-bin solve.  Missing, duplicate, wrong-frequency or non-ok points yield
    a typed unsupported result; malformed/nonfinite records raise.
    """
    if not isinstance(neutral, NeutralPrediction):
        raise DenseIntegrityError("neutral must be a NeutralPrediction record")
    neutral_knees = neutral.neutral_knees_dbfs
    if not isinstance(neutral_knees, tuple) or len(neutral_knees) != KNEE_COUNT:
        raise DenseIntegrityError("neutral.neutral_knees_dbfs must be a 40-tuple")
    neutral_neutral_tuple = neutral_knees
    if neutral.usable:
        for index, value in enumerate(neutral_neutral_tuple):
            if value is None:
                raise DenseIntegrityError(
                    f"supported neutral prediction has missing coordinate {index + 2}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DenseIntegrityError(
                    f"supported neutral coordinate {index + 2} must be a finite number")
            try:
                finite = math.isfinite(float(value))
            except OverflowError as exc:
                raise DenseIntegrityError(
                    f"supported neutral coordinate {index + 2} is not finite") from exc
            if not finite:
                raise DenseIntegrityError(
                    f"supported neutral coordinate {index + 2} is not finite")

    raw_points: Any = points.points if isinstance(points, DenseMeasurement) else points
    if isinstance(raw_points, (str, bytes, bytearray)):
        raise DenseIntegrityError("points must be a sequence of KneePoint records")
    try:
        point_list = list(raw_points)
    except TypeError as exc:
        raise DenseIntegrityError("points must be a sequence of KneePoint records") from exc

    base = dict(
        neutral_knees_dbfs=tuple(neutral_knees),
        taper_provenance=_empty_taper_provenance(),
    )
    if not neutral.usable:
        reason = neutral.reason or "neutral_prediction_unsupported"
        reasons = (reason,) + tuple(r for r in neutral.reasons if r != reason)
        return DriveBuild(
            status="unsupported", reason=reason, reasons=tuple(dict.fromkeys(reasons)),
            usable=False, requested_drive_db=None, drive_bins_db=None, taper_db=None,
            nam_knees_dbfs=(None,) * KNEE_COUNT, first_failing_k=None, **base)

    by_k: dict[int, KneePoint] = {}
    problems: list[tuple[int, str]] = []
    nam_knees: list[float | None] = [None] * KNEE_COUNT
    for index, point in enumerate(point_list):
        if not isinstance(point, KneePoint):
            raise DenseIntegrityError(f"points[{index}] must be a KneePoint record")
        if isinstance(point.k, bool) or not isinstance(point.k, int):
            raise DenseIntegrityError(f"points[{index}].k must be an integer")
        if isinstance(point.hz, bool) or not isinstance(point.hz, (int, float)):
            raise DenseIntegrityError(f"points[{index}].hz must be a finite number")
        hz = float(point.hz)
        if not math.isfinite(hz):
            raise DenseIntegrityError(f"points[{index}].hz must be finite")
        if point.knee_dbfs is not None:
            if isinstance(point.knee_dbfs, bool) or not isinstance(point.knee_dbfs, (int, float)):
                raise DenseIntegrityError(f"points[{index}].knee_dbfs must be a finite number or None")
            try:
                knee_value = float(point.knee_dbfs)
            except OverflowError as exc:
                raise DenseIntegrityError(f"points[{index}].knee_dbfs is not finite") from exc
            if not math.isfinite(knee_value):
                raise DenseIntegrityError(f"points[{index}].knee_dbfs must be finite")
        else:
            knee_value = None
        if not isinstance(point.status, str):
            raise DenseIntegrityError(f"points[{index}].status must be a string")
        if point.reason is not None and not isinstance(point.reason, str):
            raise DenseIntegrityError(f"points[{index}].reason must be a string or None")
        if isinstance(point.quality_flags, (str, bytes)):
            raise DenseIntegrityError(f"points[{index}].quality_flags must be a sequence of strings")
        try:
            flags = tuple(point.quality_flags)
        except TypeError as exc:
            raise DenseIntegrityError(
                f"points[{index}].quality_flags must be a sequence of strings") from exc
        if any(not isinstance(flag, str) for flag in flags):
            raise DenseIntegrityError(f"points[{index}].quality_flags entries must be strings")
        if point.stimulus_digest is not None:
            _validate_sha_input(point.stimulus_digest, f"points[{index}].stimulus_digest")

        k = point.k
        if k not in KNEE_BINS:
            problems.append((k, "unexpected_knee_bin"))
            continue
        if k in by_k:
            problems.append((k, "duplicate_knee_bin"))
            continue
        by_k[k] = point
        if hz != KNEE_HZ[k]:
            problems.append((k, "wrong_frequency"))
        if point.status not in VALID_KNEE_STATUSES:
            problems.append((k, "knee_point_not_ok"))
            if point.reason:
                problems.append((k, point.reason))
            continue
        if knee_value is None:
            problems.append((k, "missing_knee_value"))
            continue
        nam_knees[KNEE_BINS.index(k)] = knee_value

    for coordinate in KNEE_BINS:
        if coordinate not in by_k:
            problems.append((coordinate, "missing_knee_bin"))

    if problems:
        # Primary reason follows the lowest failing bin, then insertion code.
        ordered = sorted(problems, key=lambda item: item[0])
        reason = ordered[0][1]
        reasons = tuple(dict.fromkeys(code for _, code in ordered))
        return DriveBuild(
            status="unsupported", reason=reason, reasons=reasons, usable=False,
            requested_drive_db=None, drive_bins_db=None, taper_db=None,
            nam_knees_dbfs=tuple(nam_knees), first_failing_k=ordered[0][0], **base)

    drive_bins: list[float] = []
    for index in range(KNEE_COUNT):
        neutral_value = neutral_neutral_tuple[index]
        nam_value = nam_knees[index]
        assert neutral_value is not None and nam_value is not None
        drive_bins.append(float(neutral_value) - float(nam_value))
    top = drive_bins[-1]
    taper = tuple(
        float(top * (1.0 + math.cos(math.pi * (k - 41) / TAPER_SPAN)) / 2.0)
        for k in TAPER_BINS
    )
    requested = [0.0] * BIN_COUNT
    for index, coordinate in enumerate(KNEE_BINS):
        requested[coordinate] = drive_bins[index]
    for coordinate, value in zip(TAPER_BINS, taper, strict=True):
        requested[coordinate] = value
    # Bins 0, 1 and 48..255 remain exactly 0.0 (stock).
    requested[0] = requested[1] = 0.0
    return DriveBuild(
        status="supported", reason=None, reasons=(), usable=True,
        requested_drive_db=tuple(requested), drive_bins_db=tuple(drive_bins),
        taper_db=taper, nam_knees_dbfs=tuple(nam_knees), first_failing_k=None, **base)


def _check_support(knot: DenseKnot, decoded: tuple[float, ...]) -> SupportCheck:
    tolerance = knot.support.tolerance_db
    d40 = decoded[2:42]
    max_diff, l2_norm = drive_support_metrics(decoded)
    for index, coordinate in enumerate(KNEE_BINS):
        value = d40[index]
        low = knot.support.min_db[index]
        high = knot.support.max_db[index]
        if value < low - tolerance:
            return SupportCheck(
                knot_gain=knot.gain, passed=False, reason="support_coordinate_below_min",
                first_failing_coordinate=coordinate, actual_value=float(value),
                limit_value=float(low),
                actual_max_abs_first_difference_db=max_diff, actual_l2_norm_db=l2_norm,
            )
        if value > high + tolerance:
            return SupportCheck(
                knot_gain=knot.gain, passed=False, reason="support_coordinate_above_max",
                first_failing_coordinate=coordinate, actual_value=float(value),
                limit_value=float(high),
                actual_max_abs_first_difference_db=max_diff, actual_l2_norm_db=l2_norm,
            )
    if max_diff > knot.support.max_abs_first_difference_db + tolerance:
        # Report the bin that closes the largest adjacent step.
        where = 1
        best = -1.0
        for index in range(1, BIN_COUNT):
            diff = abs(decoded[index] - decoded[index - 1])
            if diff > best:
                best = diff
                where = index
        return SupportCheck(
            knot_gain=knot.gain, passed=False, reason="support_first_difference_exceeded",
            first_failing_coordinate=where, actual_value=float(max_diff),
            limit_value=float(knot.support.max_abs_first_difference_db),
            actual_max_abs_first_difference_db=max_diff, actual_l2_norm_db=l2_norm,
        )
    if l2_norm > knot.support.max_l2_norm_db + tolerance:
        return SupportCheck(
            knot_gain=knot.gain, passed=False, reason="support_l2_exceeded",
            first_failing_coordinate=None, actual_value=float(l2_norm),
            limit_value=float(knot.support.max_l2_norm_db),
            actual_max_abs_first_difference_db=max_diff, actual_l2_norm_db=l2_norm,
        )
    return SupportCheck(
        knot_gain=knot.gain, passed=True, reason=None,
        first_failing_coordinate=None, actual_value=None, limit_value=None,
        actual_max_abs_first_difference_db=max_diff, actual_l2_norm_db=l2_norm,
    )


def _evaluate_knot(knot: DenseKnot, features: tuple[float, ...]) -> list[float]:
    out = [0.0] * BIN_COUNT
    for feature_index, feature in enumerate(features):
        if feature == 0.0:
            continue
        row = knot.weights[feature_index]
        for bin_index in range(BIN_COUNT):
            out[bin_index] += float(feature) * row[bin_index]
    return out


def predict_flat(settings: DenseSettings, decoded_drive: Sequence[float],
                 calibration: DenseCalibration) -> DensePrediction:
    """Predict the 256-bin flat-response change from a decoded 0x11 drive.

    The caller must pass the *decoded* drive produced by the shipping codec.
    Support limits are required at every bracketing knot; the 119-feature
    regression is evaluated independently per used knot with deterministic
    float64 accumulation and the two response deltas are linearly interpolated
    in Gain.  Zero decoded drive yields exact all-zero predicted change.
    """
    cal = _as_calibration(calibration)
    settings_obj = _validate_settings_shape(settings)
    decoded = _coerce_drive(decoded_drive)
    base = dict(
        settings=settings_obj, cell=settings_obj.cell, gain=settings_obj.gain,
        bracket=None, neutral_knees_dbfs=None, requested_drive_db=None,
        decoded_drive_db=decoded, support_checks=(), first_failing_coordinate=None,
        flat_change_db=None, feature_vector=None,
        asset_sha256=cal.asset_sha256, asset_version=cal.asset_version,
        schema=cal.schema,
    )
    cell, compatibility = _settings_compatibility(settings_obj, cal)
    if compatibility:
        return DensePrediction(
            status="unsupported", reason=compatibility[0], reasons=compatibility,
            usable=False, **base)
    assert cell is not None
    bracket, used_knots, gain_reason = _gain_bracket(cell, settings_obj.gain)
    if gain_reason is not None:
        return DensePrediction(
            status="unsupported", reason=gain_reason, reasons=(gain_reason,),
            usable=False, **base)
    assert bracket is not None
    base["bracket"] = bracket

    checks = tuple(_check_support(knot, decoded) for knot in used_knots)
    base["support_checks"] = checks
    failed = [check for check in checks if not check.passed]
    if failed:
        first = failed[0]
        reasons = tuple(dict.fromkeys(check.reason for check in failed if check.reason))
        base["first_failing_coordinate"] = first.first_failing_coordinate
        return DensePrediction(
            status="unsupported", reason=first.reason, reasons=reasons,
            usable=False, **base)

    features = drive_features(decoded)
    if len(used_knots) == 1:
        delta = _evaluate_knot(used_knots[0], features)
    else:
        low_delta = _evaluate_knot(used_knots[0], features)
        high_delta = _evaluate_knot(used_knots[1], features)
        weight = bracket.weight
        delta = [
            low_delta[bin_index] + weight * (high_delta[bin_index] - low_delta[bin_index])
            for bin_index in range(BIN_COUNT)
        ]
    base["flat_change_db"] = tuple(float(v) for v in delta)
    base["feature_vector"] = features
    return DensePrediction(
        status="supported", reason=None, reasons=(), usable=True, **base)


__all__ = [
    "KNEE_HZ",
    "validate_dense_calibration",
    "serialize_dense_calibration",
    "load_dense_calibration",
    "drive_support_metrics",
    "drive_features",
    "predict_neutral",
    "build_drive",
    "predict_flat",
    "DenseIntegrityError",
    "DenseCalibrationError",
    "DenseDecision",
]
