#!/usr/bin/env python3
"""Pure runtime drive-correction predictor and validated calibration loader.

The predictor is a deterministic, pure function of runtime :class:`DriveSettings`,
the three measured NAM source knees supplied by B as a plain integer-keyed
440/880/1760 mapping, and a validated calibration asset. It performs no audio
processing, file reads/writes, model-identity lookup, rendering, or publishing.

Conventions copied from the frozen 67Q2/67R research implementation:

* 256 drive bins at ``i * 44100 / 512`` Hz with the drive curve linear in
  ``log2(frequency)`` through anchors ``[0, a440, a880, a1760, 0]`` at
  ``[220, 440, 880, 1760, 3520]`` Hz;
* a drive anchor is ``predicted stock KRIG knee - measured NAM knee`` in dBFS
  (positive means the KRIG needs louder input to reach the knee);
* Gain interpolation is linear per coefficient inside a valid bracket in the
  same selected cell; no Gain extrapolation;
* Q2 quadratic per-bin response change includes all nine terms in the frozen
  order ``x440, x880, x1760, x440^2, x880^2, x1760^2,
  x440*x880, x440*x1760, x880*x1760`` with h=13 dB, coordinate limit 13 dB and
  L1 limit 26 dB;
* the exact R admission guard is max|coordinate| <= 13 and sum|coordinate| <= 26,
  inclusive at the boundary. Out-of-domain vectors return stock, flagged, and
  are never projected or clipped.

Route eligibility is separate from numeric support. Only ``direct_amp`` is
authorised by the frozen asset; cabinet routing is never converted into a
cab-off request and never receives a correction until a validated route is
added.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CALIBRATION_SCHEMA = "nam2krig-drive-calibration/1"
ASSET_VERSION = "drive-correction-v1"
RATE_HZ = 44100
BIN_COUNT = 256
BIN_HZ = RATE_HZ / 512.0
DRIVE_HZ = (220.0, 440.0, 880.0, 1760.0, 3520.0)
ANCHORS_HZ = (440, 880, 1760)
ANCHOR_FREQUENCIES_HZ = ANCHORS_HZ
PROBE_VALID_RANGE_DBFS = (-100.0, -6.0)
DESIGN_H = 13.0
COORDINATE_LIMIT_DB = 13.0
COMBINATION_L1_LIMIT_DB = 26.0
LINEAR_TERMS = ("x_440", "x_880", "x_1760")
QUADRATIC_TERMS = (
    "x_440", "x_880", "x_1760",
    "x_440^2", "x_880^2", "x_1760^2",
    "x_440*x_880", "x_440*x_1760", "x_880*x_1760",
)
ROUTE_DIRECT_AMP = "direct_amp"
ROUTE_CAB_ON = "cab_on"
UNITS = {
    "input_knee": "dBFS peak",
    "stock_knee": "dBFS peak",
    "drive_anchor": "dB",
    "drive_bins": "dB",
    "flat_response_change": "dB",
    "bin_frequency": "Hz",
    "gain": "linked Gain units",
    "design_step_h": "dB",
}
EXPECTED_CELL_SETTINGS = {
    "clean": {
        "ds": 8192,
        "definition": 8192,
        "accepted_playback_gate": (0, 10100),
        "cab_enable": 0,
        "unit_1536": (1, 1, 0, 8192, 8192, 8192, 8192, 0, 127),
        "flat_drive_sha256": "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4",
        "parent_record_sha256": "a54a99e7f3ce237a882024eb05276cc247ea7148410067da39b750ed2e73d7bb",
        "amp_volume": 7160,
        "rig_volume": 8192,
        "parent_gain": 5994,
        "calibrated_gains": (3500, 6000, 8000),
    },
    "high": {
        "ds": 14336,
        "definition": 12288,
        "accepted_playback_gate": (0, 10100),
        "cab_enable": 0,
        "unit_1536": (1, 1, 0, 8192, 8192, 8192, 8192, 0, 127),
        "flat_drive_sha256": "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4",
        "parent_record_sha256": "5d41100b5c94eaf2434e9c46454c81dda843b44b089d6e9c8deda95e80d4b193",
        "amp_volume": 9567,
        "rig_volume": 8192,
        "parent_gain": 13102,
        "calibrated_gains": (8000, 10000, 12000, 13500),
    },
}
EXPECTED_KNOT_SOURCE_PINS = {
    "q2_freeze_sha256": "ab4381a12aa48b229fb3ad0897f7f30186d14621be12f8d7a3c029584c119eda",
    "r_build_freeze_sha256": "fee81bdb0228fd597d131e6e0e9554b35725328321c210b888b1c24727aff834",
}


class DriveCalibrationError(ValueError):
    """The drive calibration asset is missing, malformed, or corrupt."""


# --------------------------------------------------------------------------- low-level finite/type helpers


def _finite_number(value: Any) -> bool:
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _finite(value: Any, name: str) -> float:
    if not _finite_number(value):
        raise DriveCalibrationError(f"{name} must be a finite number")
    return float(value)


def _integer(value: Any, name: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DriveCalibrationError(f"{name} must be an integer")
    if nonnegative and value < 0:
        raise DriveCalibrationError(f"{name} must be >= 0")
    return int(value)


def _finite_number_for_prediction(value: Any) -> bool:
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _canonical_json(data: Mapping[str, Any]) -> str:
    try:
        return json.dumps(data, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DriveCalibrationError(f"calibration is not finite JSON data: {exc}") from exc


# --------------------------------------------------------------------------- pure numeric functions (shared with D)


def _require_h(h: Any) -> float:
    if h is None or isinstance(h, bool) or not _finite_number(h) or float(h) <= 0.0:
        raise ValueError(f"explicit positive finite h required, got {h!r}")
    return float(h)


def _require_anchors3(anchors3: Sequence[float]) -> tuple[float, float, float]:
    try:
        values = list(anchors3)
    except TypeError as exc:
        raise ValueError("anchors must be three numbers") from exc
    if len(values) != 3 or not all(_finite_number(v) for v in values):
        raise ValueError("anchors must be three finite numbers")
    return (float(values[0]), float(values[1]), float(values[2]))


def design_anchor_points(h: float = DESIGN_H) -> list[tuple[str, tuple[float, float, float]]]:
    """Return the canonical 19 design anchor triples at explicit step ``h``."""
    h = _require_h(h)
    points: list[tuple[str, tuple[float, float, float]]] = [("zero", (0.0, 0.0, 0.0))]
    for i, name in enumerate(("440", "880", "1760")):
        for sign, tag in ((1.0, "p"), (-1.0, "m")):
            values = [0.0, 0.0, 0.0]
            values[i] = sign * h
            points.append((f"axis_{name}_{tag}", tuple(values)))
    for i, j, ni, nj in ((0, 1, "440", "880"),
                         (0, 2, "440", "1760"),
                         (1, 2, "880", "1760")):
        for si, ti in ((1.0, "p"), (-1.0, "m")):
            for sj, tj in ((1.0, "p"), (-1.0, "m")):
                values = [0.0, 0.0, 0.0]
                values[i] = si * h
                values[j] = sj * h
                points.append((f"pair_{ni}_{nj}_{ti}{tj}", tuple(values)))
    return points


def _log_interp_drive(hz: float, anchors5: Sequence[float]) -> float:
    if hz <= DRIVE_HZ[0] or hz >= DRIVE_HZ[-1]:
        return 0.0
    x = math.log2(max(1.0, hz))
    xs = [math.log2(h) for h in DRIVE_HZ]
    for i in range(4):
        if xs[i] <= x <= xs[i + 1]:
            if x == xs[i]:
                return anchors5[i]
            if x == xs[i + 1]:
                return anchors5[i + 1]
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return anchors5[i] + t * (anchors5[i + 1] - anchors5[i])
    return 0.0


def drive_curve_from_anchors(anchors3: Sequence[float]) -> list[float]:
    """Return 256 drive dB bins from the three anchor coordinates (440,880,1760)."""
    a = _require_anchors3(anchors3)
    full = [0.0, a[0], a[1], a[2], 0.0]
    out = [0.0]
    for k in range(1, BIN_COUNT):
        out.append(_log_interp_drive(k * BIN_HZ, full))
    out[0] = 0.0
    return out


def drive_bins_from_anchors(anchors3: Sequence[float]) -> list[float]:
    """Alias with the 67N naming for the 256 drive bins."""
    return drive_curve_from_anchors(anchors3)


def coordinate_flags(anchors3: Sequence[float], *, h: float = DESIGN_H) -> dict[str, Any]:
    """Mark per-axis and combined domain flags relative to the 19-point design.

    The sampled region is ``|x_i| <= h`` and ``sum|x_i| <= 2h`` with the same
    inclusive 1e-9 boundary tolerance as the frozen R admission rule.
    """
    try:
        h_value = _require_h(h)
    except ValueError:
        return {"valid": False, "reason": "invalid_h", "h": None, "step_db": None}
    try:
        a = _require_anchors3(anchors3)
    except ValueError:
        return {"valid": False, "reason": "invalid_anchors", "h": h_value,
                "step_db": h_value}
    max_abs = max(abs(v) for v in a)
    l1 = sum(abs(v) for v in a)
    axis_beyond = [abs(v) > h_value + 1e-9 for v in a]
    axis_at = [abs(abs(v) - h_value) <= 1e-9 for v in a]
    beyond = any(axis_beyond)
    combo_outside = l1 > 2.0 * h_value + 1e-9
    outside = beyond or combo_outside
    at_limit = (not outside) and (any(axis_at) or abs(l1 - 2.0 * h_value) <= 1e-9)
    return {
        "valid": True,
        "anchors": list(a),
        "h": h_value,
        "step_db": h_value,
        "coordinate_limit_db": h_value,
        "combination_l1_limit_db": 2.0 * h_value,
        "max_abs_coordinate_db": max_abs,
        "l1_norm_db": l1,
        "axis_beyond_h": {
            "440": bool(axis_beyond[0]),
            "880": bool(axis_beyond[1]),
            "1760": bool(axis_beyond[2]),
        },
        "axis_within_h": {
            "440": not axis_beyond[0],
            "880": not axis_beyond[1],
            "1760": not axis_beyond[2],
        },
        "axis_at_limit": {
            "440": bool(axis_at[0]),
            "880": bool(axis_at[1]),
            "1760": bool(axis_at[2]),
        },
        "coordinate_beyond_h": bool(beyond),
        "combination_outside_sampled_region": bool(combo_outside),
        "outside_sampled_region": bool(outside),
        "inside_sampled_region": bool(not outside),
        "at_sampled_region_boundary": bool(at_limit),
        "region": "extrapolation" if outside else "interpolation",
        "sampled_region": (
            f"convex hull of 19 design points: |x_i| <= {h_value:g} and "
            f"sum|x_i| <= {2.0 * h_value:g}"
        ),
    }


def _validate_coeff_table(table: Any, model: str, label: str) -> None:
    if not isinstance(table, (list, tuple)) or len(table) != BIN_COUNT:
        raise ValueError(f"{label} {model} coefficients must have 256 bins")
    n = 3 if model == "linear" else 9
    for k, row in enumerate(table):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"{label} {model} coefficients bin {k} wrong length")
        if any(not _finite_number_for_prediction(v) for v in row):
            raise ValueError(f"{label} {model} coefficients bin {k} non-finite")
    if any(float(v) != 0.0 for v in table[0]):
        raise ValueError(f"{label} {model} DC bin must be zero")


def predict_change_db(coeffs: Any, anchors3: Sequence[float], model: str = "linear", *,
                      expected_h: float | None = None) -> list[float]:
    """Evaluate per-bin dB change from coefficients at anchor coordinates.

    Preserves the frozen Q2 evaluation order and forces DC bin 0 to zero.
    """
    if model not in ("linear", "quadratic"):
        raise ValueError(f"unknown model {model!r}")
    a = _require_anchors3(anchors3)
    if isinstance(coeffs, Mapping):
        if coeffs.get("status") not in (None, "ok", "supported"):
            raise ValueError(f"coefficients unsupported: {coeffs.get('reasons')}")
        if expected_h is not None:
            ch = coeffs.get("h")
            if not _finite_number(ch) or abs(float(ch) - _require_h(expected_h)) > 1e-12:
                raise ValueError(f"coefficient h {ch!r} != expected {expected_h!r}")
        table = coeffs.get(model)
    else:
        table = coeffs
    _validate_coeff_table(table, model, "evaluated")
    x1, x2, x3 = a
    out = [0.0]
    n = 3 if model == "linear" else 9
    for k in range(1, BIN_COUNT):
        row = table[k]
        if len(row) != n:
            raise ValueError(f"{model} coefficients bin {k} wrong length")
        if model == "linear":
            val = row[0] * x1 + row[1] * x2 + row[2] * x3
        else:
            val = (row[0] * x1 + row[1] * x2 + row[2] * x3
                   + row[3] * x1 * x1 + row[4] * x2 * x2 + row[5] * x3 * x3
                   + row[6] * x1 * x2 + row[7] * x1 * x3 + row[8] * x2 * x3)
        if not math.isfinite(float(val)):
            raise ValueError(f"{model} predicted change bin {k} non-finite")
        out.append(float(val))
    out[0] = 0.0
    return out


def predict_flat_db(stock_p_flat_db: Sequence[float], coeffs: Any,
                    anchors3: Sequence[float], model: str = "linear", *,
                    expected_h: float | None = None) -> list[float]:
    """Production table baseline + estimated change; DC bin fixed 0."""
    try:
        base = [float(v) for v in stock_p_flat_db]
    except TypeError as exc:
        raise ValueError("stock_p_flat_db must be a length-256 sequence") from exc
    if len(base) != BIN_COUNT or not all(_finite_number_for_prediction(v) for v in base):
        raise ValueError("stock_p_flat_db must be 256 finite values")
    if base[0] != 0.0:
        raise ValueError("stock_p_flat_db[0] must be 0")
    delta = predict_change_db(coeffs, anchors3, model, expected_h=expected_h)
    out = [0.0]
    for k in range(1, BIN_COUNT):
        out.append(base[k] + delta[k])
    out[0] = 0.0
    return out


# --------------------------------------------------------------------------- calibration data model and validation


@dataclass(frozen=True, kw_only=True)
class Knot:
    """One stock-knee knot for a fixed anchor frequency and gain."""

    gain: int
    knee_dbfs: float
    status: str
    is_parent: bool


@dataclass(frozen=True, kw_only=True)
class CoefficientEntry:
    """One Gain setting's 256-bin linear and quadratic response coefficients."""

    gain: int
    h: float
    coordinate_limit_db: float
    combination_l1_limit_db: float
    linear: tuple[tuple[float, float, float], ...]
    quadratic: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, kw_only=True)
class CellCalibration:
    """Support predicates, anchor knots and Q2 coefficients for one selected cell."""

    name: str
    ds: int
    definition: int
    accepted_playback_gate: tuple[int, ...]
    cab_enable: int
    unit_1536: tuple[int, ...]
    flat_drive_sha256: str
    parent_record_sha256: str
    amp_volume: int
    rig_volume: int
    parent_gain: int
    calibrated_gains: tuple[int, ...]
    knots: dict[int, tuple[Knot, ...]]
    coefficients: tuple[CoefficientEntry, ...]

    def coefficient_entry(self, gain: int) -> CoefficientEntry | None:
        return next((e for e in self.coefficients if e.gain == gain), None)


@dataclass(frozen=True, kw_only=True)
class DriveCalibration:
    """Validated immutable calibration asset (loader result; no I/O in prediction)."""

    schema: str
    asset_version: str
    binary_rate_hz: int
    bins: int
    drive_interpolation_hz: tuple[float, ...]
    required_anchor_hz: tuple[int, ...]
    h: float
    coordinate_limit_db: float
    combination_l1_limit_db: float
    probe_valid_range_dbfs: tuple[float, float]
    linear_terms: tuple[str, ...]
    quadratic_terms: tuple[str, ...]
    model_versions: dict[str, str]
    units: dict[str, str]
    supported_routes: dict[str, dict[str, Any]]
    nam_development_ranges_dbfs: dict[int, tuple[float, float]]
    provenance: dict[str, Any]
    cells: dict[str, CellCalibration]
    asset_sha256: str


@dataclass(frozen=True, kw_only=True)
class DriveSettings:
    """Immutable runtime settings used by the predictor (no model identity).

    Values mirror effective readback settings: selected ``cell``, linked
    ``gain``, ``ds``, ``definition``, ``gate_playback``, ``cab_enable``,
    ``unit_1536`` routing, drive/record bank digests and optional reported
    amp/rig volumes. ``route`` is optional; when omitted it is inferred from
    the actual routing shape (never by rewriting a cab-on setting as cab-off).
    """

    cell: str | None = None
    gain: int | None = None
    ds: int | None = None
    definition: int | None = None
    gate_playback: int | None = None
    cab_enable: int | None = None
    unit_1536: tuple[int, ...] | None = None
    drive_bank_sha256: str | None = None
    record_bank_sha256: str | None = None
    amp_volume: int | None = None
    rig_volume: int | None = None
    route: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> DriveSettings:
        """Build typed settings from a mapping, preserving missing/invalid values."""
        if not isinstance(data, Mapping):
            return cls()
        raw_route = data.get("unit_1536")
        route = None
        if isinstance(raw_route, (list, tuple)):
            route = tuple(raw_route)
        return cls(
            cell=data.get("cell"),
            gain=data.get("gain"),
            ds=data.get("ds"),
            definition=data.get("definition"),
            gate_playback=data.get("gate_playback"),
            cab_enable=data.get("cab_enable"),
            unit_1536=route,
            drive_bank_sha256=data.get("drive_bank_sha256"),
            record_bank_sha256=data.get("record_bank_sha256"),
            amp_volume=data.get("amp_volume"),
            rig_volume=data.get("rig_volume"),
            route=data.get("route"),
        )


@dataclass(frozen=True, kw_only=True)
class GainBracket:
    """Gain interpolation bracket and weight actually used."""

    low_gain: float
    high_gain: float
    t: float
    exact_gain: bool


@dataclass(frozen=True, kw_only=True)
class DriveDomain:
    """Exact R domain guard flags, including per-axis and combined flags."""

    anchors_db: tuple[float, float, float]
    h: float
    coordinate_limit_db: float
    combination_l1_limit_db: float
    max_abs_coordinate_db: float
    l1_norm_db: float
    coordinate_beyond_h: bool
    combination_outside_sampled_region: bool
    inside_sampled_region: bool
    outside_sampled_region: bool
    at_sampled_region_boundary: bool
    region: str
    axis_beyond_h: dict[str, bool]
    axis_within_h: dict[str, bool]
    axis_at_limit: dict[str, bool]
    passed: bool


@dataclass(frozen=True, kw_only=True)
class DrivePrediction:
    """Frozen prediction result; no Gain/EQ/record policy is applied here.

    ``status`` is ``"supported"`` only when settings, route, measured NAM
    anchors, Gain bracket and the exact R domain guard all pass. Otherwise it
    is ``"fallback_stock"`` with ``usable=False`` and ``drive_bins`` /
    ``flat_changes`` are ``None`` (no usable correction). ``flags`` and
    ``drive_domain`` remain populated whenever anchors are computable,
    including domain fallbacks. ``flat_changes`` are per-bin **changes** to
    add to the absolute flat baseline by E; it is not an absolute spectrum.
    """

    status: str
    reason: str | None
    reasons: tuple[str, ...]
    usable: bool
    route: str | None
    route_eligible: bool
    route_reason: str | None
    settings: DriveSettings | None
    settings_used: dict[str, Any]
    stock_knees: dict[int, float | None]
    anchors: dict[int, float | None]
    anchors_full_db: tuple[float, ...] | None
    drive_bins: tuple[float, ...] | None
    flat_changes: tuple[float, ...] | None
    bin_hz: tuple[float, ...]
    bracket: GainBracket | None
    drive_domain: DriveDomain | None
    drive_extrapolated: bool
    flags: dict[str, Any]
    warnings: tuple[str, ...]
    asset_version: str | None
    asset_sha256: str | None

    @property
    def supported(self) -> bool:
        return self.usable

    @property
    def stock_knees_dbfs(self) -> dict[int, float | None]:
        return self.stock_knees

    @property
    def drive_bins_db(self) -> tuple[float, ...] | None:
        return self.drive_bins

    @property
    def flat_changes_db(self) -> tuple[float, ...] | None:
        return self.flat_changes


def _validate_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise DriveCalibrationError(f"{name} must be a 64-character sha256 string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise DriveCalibrationError(f"{name} must be hexadecimal") from exc
    return value.lower()


def _validate_coeff_rows(rows: Any, n: int, name: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(rows, list) or len(rows) != BIN_COUNT:
        raise DriveCalibrationError(f"{name} must have exactly {BIN_COUNT} bins")
    out = []
    for k, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != n:
            raise DriveCalibrationError(f"{name}[{k}] must have {n} values")
        vals = []
        for j, v in enumerate(row):
            if not _finite_number(v):
                raise DriveCalibrationError(f"{name}[{k}][{j}] is not finite")
            vals.append(float(v))
        if k == 0 and any(v != 0.0 for v in vals):
            raise DriveCalibrationError(f"{name} DC bin must be zero")
        out.append(tuple(vals))
    return tuple(out)


def _validate_knots(raw_knots: Any, cell_name: str, expected_cell: Mapping[str, Any]
                    ) -> dict[int, tuple[Knot, ...]]:
    if not isinstance(raw_knots, Mapping):
        raise DriveCalibrationError(f"{cell_name}: knots must be a mapping")
    keys = sorted(str(k) for k in raw_knots)
    required = [str(hz) for hz in ANCHORS_HZ]
    if keys != sorted(required):
        raise DriveCalibrationError(
            f"{cell_name}: knots must contain exactly the anchors {required}, got {keys}")
    out: dict[int, tuple[Knot, ...]] = {}
    parent_gains = []
    for hz in ANCHORS_HZ:
        entries = raw_knots.get(str(hz))
        if entries is None:
            entries = raw_knots.get(hz)  # type: ignore[assignment]
        if not isinstance(entries, list) or not entries:
            raise DriveCalibrationError(f"{cell_name}: missing knots for {hz} Hz")
        knots: list[Knot] = []
        prev_gain = None
        prev_knee = None
        for idx, item in enumerate(entries):
            if not isinstance(item, Mapping):
                raise DriveCalibrationError(f"{cell_name}/{hz}: knot {idx} must be an object")
            gain = _integer(item.get("gain"), f"{cell_name}/{hz} knot {idx} gain",
                            nonnegative=True)
            knee = _finite(item.get("knee_dbfs"), f"{cell_name}/{hz} knot {idx} knee_dbfs")
            status = item.get("status")
            if status not in ("unique", "valid", "ok"):
                raise DriveCalibrationError(
                    f"{cell_name}/{hz} knot {idx} has invalid status {status!r}")
            is_parent = item.get("is_parent")
            if not isinstance(is_parent, bool):
                raise DriveCalibrationError(
                    f"{cell_name}/{hz} knot {idx} is_parent must be boolean")
            if prev_gain is not None and gain <= prev_gain:
                raise DriveCalibrationError(
                    f"{cell_name}/{hz}: knot gains must be strictly increasing")
            if prev_knee is not None and knee >= prev_knee:
                raise DriveCalibrationError(
                    f"{cell_name}/{hz}: knot knees must be strictly decreasing with gain")
            prev_gain, prev_knee = gain, knee
            if is_parent:
                parent_gains.append(gain)
            knots.append(Knot(gain=gain, knee_dbfs=knee, status=status, is_parent=is_parent))
        if not any(knot.is_parent for knot in knots):
            raise DriveCalibrationError(f"{cell_name}/{hz}: missing parent knot")
        out[hz] = tuple(knots)
    unique_parent = sorted(set(parent_gains))
    if (len(parent_gains) != len(ANCHORS_HZ) or len(unique_parent) != 1
            or unique_parent[0] != expected_cell["parent_gain"]):
        raise DriveCalibrationError(
            f"{cell_name}: parent knots must be one per anchor at gain {expected_cell['parent_gain']}")
    for hz in ANCHORS_HZ:
        gains = [k.gain for k in out[hz]]
        if gains[0] > min(expected_cell["calibrated_gains"]) or \
                gains[-1] < max(expected_cell["calibrated_gains"]):
            raise DriveCalibrationError(f"{cell_name}/{hz}: knots do not cover calibrated Gain range")
    return out


def _validate_coefficients(raw_coeffs: Any, cell_name: str,
                           expected_cell: Mapping[str, Any], asset_h: float,
                           coord_limit: float, combo_limit: float
                           ) -> tuple[CoefficientEntry, ...]:
    if not isinstance(raw_coeffs, list) or not raw_coeffs:
        raise DriveCalibrationError(f"{cell_name}: coefficients must be a non-empty list")
    entries: list[CoefficientEntry] = []
    prev_gain = None
    required_gains = list(expected_cell["calibrated_gains"])
    for idx, item in enumerate(raw_coeffs):
        if not isinstance(item, Mapping):
            raise DriveCalibrationError(f"{cell_name}: coefficient entry {idx} must be an object")
        gain = _integer(item.get("gain"), f"{cell_name} coefficient entry {idx} gain",
                        nonnegative=True)
        if prev_gain is not None and gain <= prev_gain:
            raise DriveCalibrationError(f"{cell_name}: coefficient gains must be strictly increasing")
        prev_gain = gain
        h = _finite(item.get("h"), f"{cell_name}/{gain} h")
        c_limit = _finite(item.get("coordinate_limit_db"), f"{cell_name}/{gain} coordinate_limit_db")
        l_limit = _finite(item.get("combination_l1_limit_db"),
                          f"{cell_name}/{gain} combination_l1_limit_db")
        if abs(h - asset_h) > 1e-12:
            raise DriveCalibrationError(f"{cell_name}/{gain}: incompatible h {h} != {asset_h}")
        if abs(c_limit - coord_limit) > 1e-12 or abs(c_limit - asset_h) > 1e-12:
            raise DriveCalibrationError(f"{cell_name}/{gain}: inconsistent coordinate limit")
        if abs(l_limit - combo_limit) > 1e-12 or abs(l_limit - 2.0 * asset_h) > 1e-12:
            raise DriveCalibrationError(f"{cell_name}/{gain}: inconsistent combination L1 limit")
        linear = _validate_coeff_rows(item.get("linear"), 3,
                                      f"{cell_name}/{gain} linear")
        quadratic = _validate_coeff_rows(item.get("quadratic"), 9,
                                         f"{cell_name}/{gain} quadratic")
        entries.append(CoefficientEntry(
            gain=gain, h=h, coordinate_limit_db=c_limit,
            combination_l1_limit_db=l_limit, linear=linear, quadratic=quadratic))
    gains = [e.gain for e in entries]
    if len(set(gains)) != len(gains):
        raise DriveCalibrationError(f"{cell_name}: duplicate coefficient gains")
    if gains != sorted(gains):
        raise DriveCalibrationError(f"{cell_name}: coefficient gains must be sorted")
    missing = [g for g in required_gains if g not in gains]
    if missing:
        raise DriveCalibrationError(f"{cell_name}: missing calibrated Gain coverage {missing}")
    return tuple(entries)


def _validate_cell(raw: Any, cell_name: str) -> CellCalibration:
    expected = EXPECTED_CELL_SETTINGS.get(cell_name)
    if expected is None:
        raise DriveCalibrationError(f"unsupported calibration cell {cell_name!r}")
    if not isinstance(raw, Mapping):
        raise DriveCalibrationError(f"{cell_name}: cell must be an object")
    if raw.get("cell") != cell_name:
        raise DriveCalibrationError(f"{cell_name}: cell name mismatch {raw.get('cell')!r}")
    settings = raw.get("settings")
    if not isinstance(settings, Mapping):
        raise DriveCalibrationError(f"{cell_name}: missing settings")
    for key in ("ds", "definition", "cab_enable", "amp_volume", "rig_volume"):
        val = _integer(settings.get(key), f"{cell_name}.settings.{key}", nonnegative=True)
        if val != expected[key]:
            raise DriveCalibrationError(
                f"{cell_name}: wrong cell setting {key}={val}, expected {expected[key]}")
    gate = settings.get("accepted_playback_gate")
    if not isinstance(gate, (list, tuple)) or tuple(gate) != expected["accepted_playback_gate"]:
        raise DriveCalibrationError(f"{cell_name}: wrong accepted playback gate policy")
    unit = settings.get("unit_1536")
    if not isinstance(unit, (list, tuple)) or tuple(unit) != expected["unit_1536"]:
        raise DriveCalibrationError(f"{cell_name}: wrong direct-amp routing unit_1536")
    flat_sha = _validate_sha256(settings.get("flat_drive_sha256"),
                                f"{cell_name}.settings.flat_drive_sha256")
    parent_rec_sha = _validate_sha256(settings.get("parent_record_sha256"),
                                      f"{cell_name}.settings.parent_record_sha256")
    if flat_sha != expected["flat_drive_sha256"]:
        raise DriveCalibrationError(f"{cell_name}: wrong flat drive digest")
    if parent_rec_sha != expected["parent_record_sha256"]:
        raise DriveCalibrationError(f"{cell_name}: wrong parent record digest")
    parent_gain = _integer(raw.get("parent_gain"), f"{cell_name}.parent_gain", nonnegative=True)
    if parent_gain != expected["parent_gain"]:
        raise DriveCalibrationError(f"{cell_name}: wrong parent gain {parent_gain}")
    knots = _validate_knots(raw.get("knots"), cell_name, {**expected, "parent_gain": parent_gain})
    h = _finite(raw.get("h", None), f"{cell_name}.h") if "h" in raw else None
    # Coefficients carry their own h/limits; top-level cell h is optional metadata.
    if h is not None and abs(h - DESIGN_H) > 1e-12:
        raise DriveCalibrationError(f"{cell_name}: incompatible h {h}")
    coefficients = _validate_coefficients(
        raw.get("coefficients"), cell_name, expected, DESIGN_H,
        COORDINATE_LIMIT_DB, COMBINATION_L1_LIMIT_DB)
    return CellCalibration(
        name=cell_name, ds=expected["ds"], definition=expected["definition"],
        accepted_playback_gate=tuple(expected["accepted_playback_gate"]),
        cab_enable=expected["cab_enable"], unit_1536=tuple(expected["unit_1536"]),
        flat_drive_sha256=flat_sha, parent_record_sha256=parent_rec_sha,
        amp_volume=expected["amp_volume"], rig_volume=expected["rig_volume"],
        parent_gain=parent_gain, calibrated_gains=tuple(expected["calibrated_gains"]),
        knots=knots, coefficients=coefficients)


def validate_calibration(data: Any) -> DriveCalibration:
    """Validate a calibration mapping and return an immutable typed asset.

    Raises :class:`DriveCalibrationError` with a clear message on malformed,
    duplicate, non-monotonic, non-finite, inconsistent or incomplete data.
    """
    if isinstance(data, DriveCalibration):
        return data
    if not isinstance(data, Mapping):
        raise DriveCalibrationError("calibration must be a mapping")
    if data.get("schema") != CALIBRATION_SCHEMA:
        raise DriveCalibrationError(
            f"calibration schema must be {CALIBRATION_SCHEMA!r}, got {data.get('schema')!r}")
    if data.get("asset_version") != ASSET_VERSION:
        raise DriveCalibrationError(
            f"calibration asset_version must be {ASSET_VERSION!r}, got {data.get('asset_version')!r}")
    rate = _integer(data.get("binary_rate_hz"), "binary_rate_hz")
    if rate != RATE_HZ:
        raise DriveCalibrationError(f"binary_rate_hz must be {RATE_HZ}")
    bins = _integer(data.get("bins"), "bins")
    if bins != BIN_COUNT:
        raise DriveCalibrationError(f"bins must be {BIN_COUNT}")
    interp = data.get("drive_interpolation_hz")
    if not isinstance(interp, (list, tuple)) or tuple(interp) != DRIVE_HZ:
        raise DriveCalibrationError("drive_interpolation_hz must be 220/440/880/1760/3520")
    anchors = data.get("required_anchor_hz")
    if not isinstance(anchors, (list, tuple)) or tuple(anchors) != ANCHORS_HZ:
        raise DriveCalibrationError("required_anchor_hz must be [440, 880, 1760]")
    h = _finite(data.get("h"), "h")
    if abs(h - DESIGN_H) > 1e-12:
        raise DriveCalibrationError(f"incompatible design step h {h}; expected {DESIGN_H}")
    coord_limit = _finite(data.get("coordinate_limit_db"), "coordinate_limit_db")
    combo_limit = _finite(data.get("combination_l1_limit_db"), "combination_l1_limit_db")
    if abs(coord_limit - COORDINATE_LIMIT_DB) > 1e-12:
        raise DriveCalibrationError("coordinate_limit_db must be 13")
    if abs(combo_limit - COMBINATION_L1_LIMIT_DB) > 1e-12:
        raise DriveCalibrationError("combination_l1_limit_db must be 26")
    if abs(combo_limit - 2.0 * h) > 1e-12 or abs(coord_limit - h) > 1e-12:
        raise DriveCalibrationError("inconsistent coordinate/combination limits for h")
    probe_range = data.get("probe_valid_range_dbfs")
    if (not isinstance(probe_range, (list, tuple)) or len(probe_range) != 2
            or not all(_finite_number(v) for v in probe_range)):
        raise DriveCalibrationError("probe_valid_range_dbfs must be two finite numbers")
    probe_range = (float(probe_range[0]), float(probe_range[1]))
    if probe_range[0] > probe_range[1]:
        raise DriveCalibrationError("probe_valid_range_dbfs is inverted")
    linear_terms = data.get("linear_terms")
    if not isinstance(linear_terms, (list, tuple)) or tuple(linear_terms) != LINEAR_TERMS:
        raise DriveCalibrationError("linear_terms order mismatch")
    quad_terms = data.get("quadratic_terms")
    if not isinstance(quad_terms, (list, tuple)) or tuple(quad_terms) != QUADRATIC_TERMS:
        raise DriveCalibrationError("quadratic_terms order mismatch")
    model_versions = data.get("model_versions")
    if not isinstance(model_versions, Mapping) or not all(
            isinstance(v, str) and v for v in model_versions.values()):
        raise DriveCalibrationError("model_versions must map names to version strings")
    units = data.get("units")
    if not isinstance(units, Mapping) or dict(units) != UNITS:
        raise DriveCalibrationError("units metadata mismatch")
    routes = data.get("supported_routes")
    if not isinstance(routes, Mapping):
        raise DriveCalibrationError("supported_routes must be a mapping")
    clean_routes: dict[str, dict[str, Any]] = {}
    for route_name, route_info in routes.items():
        if not isinstance(route_name, str) or not isinstance(route_info, Mapping):
            raise DriveCalibrationError("supported_routes entries must be named mappings")
        authorized = route_info.get("authorized")
        if not isinstance(authorized, bool):
            raise DriveCalibrationError(f"supported_routes[{route_name}].authorized must be boolean")
        reason = route_info.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise DriveCalibrationError(f"supported_routes[{route_name}].reason must be string")
        clean_routes[route_name] = {"authorized": authorized, "reason": reason}
    if not clean_routes.get(ROUTE_DIRECT_AMP, {}).get("authorized"):
        raise DriveCalibrationError("calibration must authorise direct_amp")
    ranges = data.get("nam_development_ranges_dbfs")
    if not isinstance(ranges, Mapping):
        raise DriveCalibrationError("nam_development_ranges_dbfs must be a mapping")
    clean_ranges: dict[int, tuple[float, float]] = {}
    for hz in ANCHORS_HZ:
        item = ranges.get(str(hz), ranges.get(hz))
        if not isinstance(item, Mapping):
            raise DriveCalibrationError(f"missing development range for {hz} Hz")
        lo = _finite(item.get("min_dbfs"), f"range {hz} min_dbfs")
        hi = _finite(item.get("max_dbfs"), f"range {hz} max_dbfs")
        if lo > hi:
            raise DriveCalibrationError(f"development range for {hz} Hz is inverted")
        clean_ranges[hz] = (lo, hi)
    provenance = data.get("provenance")
    if not isinstance(provenance, Mapping):
        raise DriveCalibrationError("provenance must be a mapping")
    for key in ("q2_freeze_sha256", "r_build_freeze_sha256"):
        value = _validate_sha256(provenance.get(key), f"provenance.{key}")
        if value != EXPECTED_KNOT_SOURCE_PINS[key]:
            raise DriveCalibrationError(f"provenance.{key} pin mismatch")
    for key in ("source_protocol_sha256", "source_calibration_sha256",
                "source_predict_knees_sha256", "source_predict_driven_sha256"):
        _validate_sha256(provenance.get(key), f"provenance.{key}")
    coeff_hashes = provenance.get("source_coefficients_sha256")
    if not isinstance(coeff_hashes, Mapping) or not coeff_hashes:
        raise DriveCalibrationError("provenance.source_coefficients_sha256 must be a mapping")
    for key, value in coeff_hashes.items():
        if not isinstance(key, str):
            raise DriveCalibrationError("coefficient provenance keys must be strings")
        _validate_sha256(value, f"provenance.source_coefficients_sha256[{key}]")
    if not isinstance(provenance.get("algorithm"), Mapping):
        raise DriveCalibrationError("provenance.algorithm must be a mapping")
    cells_raw = data.get("cells")
    if not isinstance(cells_raw, Mapping):
        raise DriveCalibrationError("cells must be a mapping")
    if set(cells_raw.keys()) != set(EXPECTED_CELL_SETTINGS.keys()):
        raise DriveCalibrationError(
            f"cells must contain exactly {sorted(EXPECTED_CELL_SETTINGS)}, got {sorted(cells_raw)}")
    cells: dict[str, CellCalibration] = {}
    for cell_name in sorted(EXPECTED_CELL_SETTINGS):
        cells[cell_name] = _validate_cell(cells_raw[cell_name], cell_name)
    canonical = _canonical_json(data)
    asset_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return DriveCalibration(
        schema=CALIBRATION_SCHEMA, asset_version=ASSET_VERSION,
        binary_rate_hz=rate, bins=bins, drive_interpolation_hz=DRIVE_HZ,
        required_anchor_hz=ANCHORS_HZ, h=h, coordinate_limit_db=coord_limit,
        combination_l1_limit_db=combo_limit, probe_valid_range_dbfs=probe_range,
        linear_terms=LINEAR_TERMS, quadratic_terms=QUADRATIC_TERMS,
        model_versions=dict(model_versions), units=dict(UNITS),
        supported_routes=clean_routes,
        nam_development_ranges_dbfs=clean_ranges, provenance=copy.deepcopy(dict(provenance)),
        cells=cells, asset_sha256=asset_sha)


def calibration_path() -> Path:
    """Use the wheel resource when installed, or the checkout's char directory."""
    packaged = Path(__file__).parent / "drive_data" / "drive_correction_v1.json"
    return packaged if packaged.is_file() else Path(__file__).resolve().parents[2] / "char" / packaged.name


def load_calibration(path: str | Path | None = None) -> DriveCalibration:
    """Load and validate the calibration asset from disk (loader only; no I/O in prediction)."""
    if path is None:
        path = calibration_path()
    path = Path(path)
    if not path.is_file():
        raise DriveCalibrationError(f"drive calibration asset not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"),
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             ValueError(f"nonfinite JSON constant {value!r}")))
    except (OSError, ValueError, TypeError) as exc:
        raise DriveCalibrationError(f"drive calibration asset unreadable: {exc}") from exc
    return validate_calibration(raw)


# --------------------------------------------------------------------------- prediction helpers


def _infer_route(settings: DriveSettings | None) -> str | None:
    if settings is None:
        return None
    if isinstance(settings.route, str) and settings.route:
        return settings.route
    if settings.cab_enable is None and settings.unit_1536 is None:
        return None
    unit = (tuple(settings.unit_1536)
            if isinstance(settings.unit_1536, (list, tuple)) else settings.unit_1536)
    if settings.cab_enable == 0 and unit == EXPECTED_CELL_SETTINGS["clean"]["unit_1536"]:
        return ROUTE_DIRECT_AMP
    if settings.cab_enable not in (None, 0):
        return ROUTE_CAB_ON
    return "non_direct"


def _settings_empty(settings: DriveSettings | None) -> bool:
    if settings is None:
        return True
    return all(getattr(settings, name) is None for name in (
        "cell", "gain", "ds", "definition", "gate_playback", "cab_enable",
        "unit_1536", "drive_bank_sha256", "record_bank_sha256", "amp_volume",
        "rig_volume", "route"))


def _validate_settings(settings: DriveSettings, support: CellCalibration
                       ) -> tuple[list[str], list[str], dict[str, Any]]:
    reasons: list[str] = []
    warnings: list[str] = []
    flags: dict[str, Any] = {}
    if settings.ds is None:
        reasons.append("missing_ds")
    elif settings.ds != support.ds:
        reasons.append("unsupported_ds")
    if settings.definition is None:
        reasons.append("missing_definition")
    elif settings.definition != support.definition:
        reasons.append("unsupported_definition")
    if settings.gate_playback is None:
        reasons.append("missing_gate")
    elif isinstance(settings.gate_playback, bool) or \
            settings.gate_playback not in support.accepted_playback_gate:
        reasons.append("unsupported_gate_policy")
    if settings.cab_enable is None:
        reasons.append("missing_cab_setting")
    elif isinstance(settings.cab_enable, bool) or settings.cab_enable != support.cab_enable:
        reasons.append("unsupported_cab_routing")
    if settings.unit_1536 is None:
        reasons.append("missing_routing")
    else:
        try:
            route_list = list(settings.unit_1536)
        except TypeError:
            route_list = None
        if route_list != list(support.unit_1536):
            reasons.append("unsupported_cab_routing")
    if settings.drive_bank_sha256 is None:
        reasons.append("missing_drive_bank")
    elif settings.drive_bank_sha256 != support.flat_drive_sha256:
        reasons.append("unsupported_nonflat_drive")
    if settings.record_bank_sha256 is None:
        warnings.append("missing_record_bank_hash")
        flags["record_matches_calibration_parent"] = None
        flags["record_transfer_required"] = None
    else:
        match = settings.record_bank_sha256 == support.parent_record_sha256
        flags["record_matches_calibration_parent"] = bool(match)
        flags["record_transfer_required"] = bool(not match)
        if not match:
            warnings.append("record_differs_from_calibration_parent_transfer_assumed")
    if settings.amp_volume is not None and settings.amp_volume != support.amp_volume:
        warnings.append("runtime_amp_volume_differs_from_calibration_parent")
        flags["amp_volume_differs_from_parent"] = True
    if settings.rig_volume is not None and settings.rig_volume != support.rig_volume:
        warnings.append("runtime_rig_volume_differs_from_calibration_parent")
        flags["rig_volume_differs_from_parent"] = True
    return sorted(set(reasons)), sorted(set(warnings)), flags


def _validate_gain(value: Any) -> tuple[int | None, bool]:
    if value is None or isinstance(value, bool) or not _finite_number(value):
        return None, True
    f = float(value)
    if not f.is_integer():
        return None, True
    return int(f), False


def _predict_stock_knee(gain: int, knots: tuple[Knot, ...]) -> dict[str, Any]:
    gains = [k.gain for k in knots]
    out: dict[str, Any] = {
        "status": "unsupported", "reason_codes": [], "knee_dbfs": None,
        "flags": {}, "interpolation": None,
    }
    if gain < gains[0]:
        out["reason_codes"] = ["gain_below_calibrated_range"]
        return out
    if gain > gains[-1]:
        out["reason_codes"] = ["gain_above_calibrated_range"]
        return out
    exact = next((k for k in knots if k.gain == gain), None)
    if exact is not None:
        out.update({
            "status": "supported", "reason_codes": [], "knee_dbfs": exact.knee_dbfs,
            "flags": {"calibration_parent_gain_exact": bool(exact.is_parent)},
            "interpolation": {
                "kind": "exact_knot", "bracket_low_gain": gain,
                "bracket_high_gain": gain, "t": 0.0, "exact_knot": True,
            },
        })
        return out
    low = max((k for k in knots if k.gain < gain), key=lambda k: k.gain)
    high = min((k for k in knots if k.gain > gain), key=lambda k: k.gain)
    t = (gain - low.gain) / float(high.gain - low.gain)
    knee = low.knee_dbfs + t * (high.knee_dbfs - low.knee_dbfs)
    out.update({
        "status": "supported", "reason_codes": [], "knee_dbfs": knee,
        "flags": {"calibration_parent_gain_exact": False},
        "interpolation": {
            "kind": "linear_gain_between_bracketing_knots",
            "bracket_low_gain": low.gain, "bracket_high_gain": high.gain,
            "t": t, "exact_knot": False,
        },
    })
    return out


def interpolate_coefficients(calibration: Any, cell: str, gain: Any, model: str = "linear",
                             *, expected_h: float | None = None) -> dict[str, Any]:
    """Shared pure Gain-bracket coefficient interpolation inside one cell.

    Accepts a validated :class:`DriveCalibration`. No extrapolation and no
    cross-cell fallback; returns the frozen ``ok/supported`` result shape.
    """
    cal = calibration if isinstance(calibration, DriveCalibration) else validate_calibration(calibration)
    out: dict[str, Any] = {
        "status": "unsupported", "reasons": [], "cell": cell, "gain": gain,
        "model": model, "coefficients": None, "h": None,
        "bracket_low_gain": None, "bracket_high_gain": None, "t": None,
        "exact_gain": False,
    }
    if model not in ("linear", "quadratic"):
        out["reasons"].append("unknown_coefficient_model")
        return out
    if not _finite_number(gain):
        out["reasons"].append("invalid_gain")
        return out
    gain_f = float(gain)
    if not gain_f.is_integer():
        out["reasons"].append("invalid_gain")
        return out
    gain_i = int(gain_f)
    if expected_h is not None:
        try:
            expected_h_f = _require_h(expected_h)
        except ValueError:
            out["reasons"].append("invalid_expected_h")
            return out
    else:
        expected_h_f = cal.h
    if abs(expected_h_f - cal.h) > 1e-12:
        out["reasons"].append("coefficient_h_mismatch")
        return out
    cell_obj = cal.cells.get(cell)
    if cell_obj is None:
        out["reasons"].append("no_calibrated_settings_for_cell")
        return out
    entries = cell_obj.coefficients
    if not entries:
        out["reasons"].append("no_valid_calibrated_settings_for_model")
        return out
    h_used = entries[0].h
    if any(abs(e.h - h_used) > 1e-12 for e in entries):
        out["reasons"].append("inconsistent_coefficient_h")
        return out
    if expected_h is not None and abs(h_used - expected_h_f) > 1e-12:
        out["reasons"].append("coefficient_h_mismatch")
        return out
    out["h"] = h_used
    exact = next((e for e in entries if e.gain == gain_i), None)
    if exact is not None:
        table = exact.linear if model == "linear" else exact.quadratic
        out.update({
            "status": "supported", "coefficients": [list(row) for row in table],
            "h": h_used, "bracket_low_gain": float(exact.gain),
            "bracket_high_gain": float(exact.gain), "t": 0.0, "exact_gain": True,
        })
        return out
    low = next((e for e in reversed(entries) if e.gain < gain_i), None)
    high = next((e for e in entries if e.gain > gain_i), None)
    if low is None:
        out["reasons"].append("gain_below_calibrated_bracket")
        return out
    if high is None:
        out["reasons"].append("gain_above_calibrated_bracket")
        return out
    t = (gain_i - low.gain) / (high.gain - low.gain)
    lo_table = low.linear if model == "linear" else low.quadratic
    hi_table = high.linear if model == "linear" else high.quadratic
    n = 3 if model == "linear" else 9
    table = [[0.0] * n for _ in range(BIN_COUNT)]
    for k in range(BIN_COUNT):
        lo = lo_table[k]
        hi = hi_table[k]
        if len(lo) != n or len(hi) != n:
            out["reasons"].append("coefficient_shape_mismatch")
            return out
        table[k] = [lo[j] + t * (hi[j] - lo[j]) for j in range(n)]
    table[0] = [0.0] * n
    out.update({
        "status": "supported", "coefficients": table, "h": h_used,
        "bracket_low_gain": float(low.gain), "bracket_high_gain": float(high.gain),
        "t": t, "exact_gain": False,
    })
    return out


def _normalize_nam_knees(knees: Any) -> tuple[dict[int, float | None], dict[int, list[str]]]:
    values: dict[int, float | None] = {hz: None for hz in ANCHORS_HZ}
    reasons: dict[int, list[str]] = {hz: [] for hz in ANCHORS_HZ}
    if not isinstance(knees, Mapping):
        return values, {hz: ["missing_nam_knees"] for hz in ANCHORS_HZ}

    def _find(hz: int):
        found_key = None
        found = None
        for key, val in knees.items():
            if isinstance(key, bool):
                continue
            try:
                if abs(float(key) - hz) < 1e-9:
                    found_key, found = key, val
                    break
            except (TypeError, ValueError):
                continue
        return found_key, found

    for hz in ANCHORS_HZ:
        key, val = _find(hz)
        if key is None:
            reasons[hz].append("nam_missing")
            continue
        if val is None:
            reasons[hz].append("nam_missing")
            continue
        if isinstance(val, Mapping):
            raw = val.get("knee_dbfs")
            status = val.get("status")
            if val.get("trusted") is False:
                reasons[hz].append("nam_marked_untrusted")
            if val.get("ambiguous") is True:
                reasons[hz].append("nam_nonunique_ambiguous")
            if status is not None:
                s = str(status).strip().lower()
                if s in ("ambiguous", "nonunique", "multiple_crossings"):
                    reasons[hz].append("nam_nonunique_ambiguous")
                elif s in ("unavailable", "no_descending_0.5_crossing", "none"):
                    reasons[hz].append("nam_unavailable_no_crossing")
                elif s in ("invalid", "invalid_run", "rejected", "unreliable"):
                    reasons[hz].append("nam_invalid")
                elif s in ("censored", "floor_limited", "missing", "below_floor"):
                    reasons[hz].append("nam_censored_or_missing")
                elif s not in ("unique", "valid", "ok", "complete"):
                    reasons[hz].append(f"nam_invalid_status_{s}")
            if val.get("reliable") is False:
                reasons[hz].append("nam_unreliable")
            if val.get("window_valid") is False:
                reasons[hz].append("nam_invalid_window")
            if not _finite_number(raw):
                reasons[hz].append("nam_missing_knee")
                continue
            knee = float(raw)
        else:
            if not _finite_number(val):
                reasons[hz].append("nam_invalid_value")
                continue
            knee = float(val)
        if not (PROBE_VALID_RANGE_DBFS[0] <= knee <= PROBE_VALID_RANGE_DBFS[1]):
            reasons[hz].append("nam_knee_outside_probe_range")
            continue
        if reasons[hz]:
            values[hz] = None
            reasons[hz] = sorted(set(reasons[hz]))
            continue
        values[hz] = knee
    for hz in ANCHORS_HZ:
        if values[hz] is None:
            reasons[hz] = sorted(set(reasons[hz] or ["nam_missing_knee"]))
    return values, reasons


def _settings_dict(settings: DriveSettings | None, route: str | None) -> dict[str, Any]:
    if settings is None:
        return {}
    return {
        "cell": settings.cell,
        "gain": settings.gain,
        "ds": settings.ds,
        "definition": settings.definition,
        "gate_playback": settings.gate_playback,
        "cab_enable": settings.cab_enable,
        "unit_1536": list(settings.unit_1536) if isinstance(settings.unit_1536, (list, tuple))
        else settings.unit_1536,
        "drive_bank_sha256": settings.drive_bank_sha256,
        "record_bank_sha256": settings.record_bank_sha256,
        "amp_volume": settings.amp_volume,
        "rig_volume": settings.rig_volume,
        "route": route,
    }


def _domain_object(anchors3: tuple[float, float, float], h: float) -> DriveDomain:
    flags = coordinate_flags(anchors3, h=h)
    max_abs = float(flags["max_abs_coordinate_db"])
    l1 = float(flags["l1_norm_db"])
    passed = bool(max_abs <= float(h) + 1e-9 and l1 <= 2.0 * float(h) + 1e-9
                  and flags["inside_sampled_region"])
    return DriveDomain(
        anchors_db=anchors3, h=float(h), coordinate_limit_db=float(h),
        combination_l1_limit_db=2.0 * float(h),
        max_abs_coordinate_db=max_abs, l1_norm_db=l1,
        coordinate_beyond_h=bool(flags["coordinate_beyond_h"]),
        combination_outside_sampled_region=bool(flags["combination_outside_sampled_region"]),
        inside_sampled_region=bool(flags["inside_sampled_region"]),
        outside_sampled_region=bool(flags["outside_sampled_region"]),
        at_sampled_region_boundary=bool(flags["at_sampled_region_boundary"]),
        region=str(flags["region"]),
        axis_beyond_h=dict(flags["axis_beyond_h"]),
        axis_within_h=dict(flags["axis_within_h"]),
        axis_at_limit=dict(flags["axis_at_limit"]),
        passed=passed,
    )


def _empty_prediction(*, status: str = "fallback_stock", reason: str | None = None,
                      reasons: Sequence[str] = (), route: str | None = None,
                      route_eligible: bool = False, route_reason: str | None = None,
                      settings: DriveSettings | None = None,
                      settings_used: dict[str, Any] | None = None,
                      stock_knees: dict[int, float | None] | None = None,
                      anchors: dict[int, float | None] | None = None,
                      anchors_full_db: tuple[float, ...] | None = None,
                      drive_bins: tuple[float, ...] | None = None,
                      flat_changes: tuple[float, ...] | None = None,
                      bracket: GainBracket | None = None,
                      drive_domain: DriveDomain | None = None,
                      drive_extrapolated: bool = False,
                      flags: dict[str, Any] | None = None,
                      warnings: Sequence[str] = (),
                      asset_version: str | None = None,
                      asset_sha256: str | None = None) -> DrivePrediction:
    return DrivePrediction(
        status=status, reason=reason, reasons=tuple(reasons), usable=status == "supported",
        route=route, route_eligible=route_eligible, route_reason=route_reason,
        settings=settings, settings_used={} if settings_used is None else settings_used,
        stock_knees={hz: None for hz in ANCHORS_HZ} if stock_knees is None else stock_knees,
        anchors={hz: None for hz in ANCHORS_HZ} if anchors is None else anchors,
        anchors_full_db=anchors_full_db, drive_bins=drive_bins,
        flat_changes=flat_changes, bin_hz=tuple(i * BIN_HZ for i in range(BIN_COUNT)),
        bracket=bracket, drive_domain=drive_domain,
        drive_extrapolated=drive_extrapolated,
        flags={} if flags is None else flags, warnings=tuple(warnings),
        asset_version=asset_version, asset_sha256=asset_sha256)


def predict_drive(settings: DriveSettings | Mapping[str, Any] | None,
                  knees_dbfs: Mapping[Any, Any] | None, calibration: Any) -> DrivePrediction:
    """Predict drive bins and flat-response changes from measured NAM anchors.

    Pure: no filesystem, audio, subprocess or model identity access. Corrupt
    calibration mappings raise :class:`DriveCalibrationError`; missing or
    incompatible settings, route, knees, Gain bracket or domain-guard inputs
    return ``status="fallback_stock"`` / ``usable=False`` with no usable
    correction arrays.
    """
    if isinstance(calibration, DriveCalibration):
        cal = calibration
    elif isinstance(calibration, Mapping):
        cal = validate_calibration(calibration)
    elif calibration is None:
        return _empty_prediction(reason="missing_calibration",
                                 reasons=("missing_calibration",))
    else:
        return _empty_prediction(reason="invalid_calibration",
                                 reasons=("invalid_calibration",))

    if isinstance(settings, DriveSettings):
        settings_obj = settings
    elif isinstance(settings, Mapping):
        settings_obj = DriveSettings.from_mapping(settings)
    else:
        settings_obj = None
    if _settings_empty(settings_obj):
        return _empty_prediction(
            reason="missing_settings", reasons=("missing_settings",),
            route=None, route_eligible=False, route_reason="missing_route",
            settings=None, settings_used={},
            flags={"out_of_development_range": False,
                   "out_of_development_reasons": [],
                   "calibration_parent_overlap": False},
            asset_version=cal.asset_version, asset_sha256=cal.asset_sha256)

    route = _infer_route(settings_obj)
    route_info = cal.supported_routes.get(route, {}) if route is not None else {}
    route_eligible = bool(route is not None and route_info.get("authorized") is True)
    route_reason = None if route_eligible else (
        route_info.get("reason") if isinstance(route_info, dict) and route_info.get("reason")
        else ("missing_route" if route is None else "route_not_authorized"))

    settings_used = _settings_dict(settings_obj, route)
    reasons: list[str] = []
    warnings: list[str] = []
    flags: dict[str, Any] = {
        "out_of_development_range": False,
        "out_of_development_reasons": [],
        "calibration_parent_overlap": False,
    }
    stock_knees: dict[int, float | None] = {hz: None for hz in ANCHORS_HZ}
    anchors: dict[int, float | None] = {hz: None for hz in ANCHORS_HZ}
    nam_values, nam_reasons = _normalize_nam_knees(knees_dbfs)
    if not isinstance(knees_dbfs, Mapping):
        reasons.append("missing_nam_knees")
    for hz in ANCHORS_HZ:
        for reason in nam_reasons[hz]:
            reasons.append(f"nam_{hz}_{reason}")

    if settings_obj is None:
        reasons.insert(0, "missing_settings")
        return _empty_prediction(
            reason="missing_settings", reasons=reasons, route=route,
            route_eligible=route_eligible, route_reason=route_reason,
            settings=None, settings_used=settings_used,
            flags=flags, warnings=warnings,
            asset_version=cal.asset_version, asset_sha256=cal.asset_sha256)

    support = cal.cells.get(settings_obj.cell) if isinstance(settings_obj.cell, str) else None
    if settings_obj.cell is None:
        reasons.append("missing_cell")
    elif support is None:
        reasons.append("unsupported_cell")
    if support is not None:
        setting_reasons, setting_warnings, setting_flags = _validate_settings(settings_obj, support)
        reasons.extend(setting_reasons)
        warnings.extend(setting_warnings)
        gain, gain_bad = _validate_gain(settings_obj.gain)
        if gain_bad or gain is None:
            reasons.append("missing_or_invalid_gain")
            gain = None
        if not setting_reasons and gain is not None:
            for hz in ANCHORS_HZ:
                kinfo = _predict_stock_knee(gain, support.knots[hz])
                if kinfo["status"] == "supported" and kinfo["knee_dbfs"] is not None:
                    stock_knees[hz] = float(kinfo["knee_dbfs"])
                for key in ("record_matches_calibration_parent", "record_transfer_required",
                            "calibration_parent_gain_exact", "amp_volume_differs_from_parent",
                            "rig_volume_differs_from_parent"):
                    if key in setting_flags:
                        flags[f"{hz}_{key}"] = setting_flags[key]
                if "calibration_parent_gain_exact" in kinfo["flags"]:
                    exact_parent = bool(kinfo["flags"]["calibration_parent_gain_exact"])
                    flags[f"{hz}_calibration_parent_gain_exact"] = exact_parent
                    if exact_parent:
                        flags["calibration_parent_overlap"] = True
                if nam_values[hz] is not None and kinfo["status"] == "supported":
                    anchors[hz] = float(kinfo["knee_dbfs"]) - float(nam_values[hz])
                lo, hi = cal.nam_development_ranges_dbfs[hz]
                if nam_values[hz] is not None and not (lo <= nam_values[hz] <= hi):
                    flags["out_of_development_reasons"].append(
                        f"nam_{hz}_outside_development_range")
                if kinfo["status"] != "supported":
                    for code in kinfo["reason_codes"]:
                        reasons.append(f"krig_{hz}_{code}")
        else:
            # Still expose settings-derived flags/warnings without predicting knees.
            for hz in ANCHORS_HZ:
                for key in ("record_matches_calibration_parent", "record_transfer_required",
                            "calibration_parent_gain_exact", "amp_volume_differs_from_parent",
                            "rig_volume_differs_from_parent"):
                    if key in setting_flags:
                        flags[f"{hz}_{key}"] = setting_flags[key]
    flags["out_of_development_reasons"] = sorted(set(flags["out_of_development_reasons"]))
    flags["out_of_development_range"] = bool(flags["out_of_development_reasons"])
    warnings_sorted = tuple(sorted(set(warnings)))

    all_anchors = all(anchors[hz] is not None for hz in ANCHORS_HZ)
    anchors_full: tuple[float, ...] | None = None
    domain_obj: DriveDomain | None = None
    if all_anchors:
        anchors3 = (float(anchors[440]), float(anchors[880]), float(anchors[1760]))
        anchors_full = (0.0, anchors3[0], anchors3[1], anchors3[2], 0.0)
        domain_obj = _domain_object(anchors3, cal.h)
        flags["axis_440_beyond_h"] = bool(domain_obj.axis_beyond_h["440"])
        flags["axis_880_beyond_h"] = bool(domain_obj.axis_beyond_h["880"])
        flags["axis_1760_beyond_h"] = bool(domain_obj.axis_beyond_h["1760"])
        flags["coordinate_beyond_h"] = domain_obj.coordinate_beyond_h
        flags["combination_outside_sampled_region"] = domain_obj.combination_outside_sampled_region
        flags["outside_sampled_region"] = domain_obj.outside_sampled_region
        flags["inside_sampled_region"] = domain_obj.inside_sampled_region
        flags["at_sampled_region_boundary"] = domain_obj.at_sampled_region_boundary

    bracket_obj: GainBracket | None = None
    vquad = None
    if isinstance(settings_obj.cell, str) and settings_obj.cell in cal.cells \
            and settings_obj.gain is not None:
        vlin = interpolate_coefficients(cal, settings_obj.cell, settings_obj.gain,
                                        "linear", expected_h=cal.h)
        vquad = interpolate_coefficients(cal, settings_obj.cell, settings_obj.gain,
                                         "quadratic", expected_h=cal.h)
        if vquad.get("status") == "supported" and vquad.get("bracket_low_gain") is not None:
            bracket_obj = GainBracket(
                low_gain=float(vquad["bracket_low_gain"]),
                high_gain=float(vquad["bracket_high_gain"]),
                t=float(vquad["t"]), exact_gain=bool(vquad["exact_gain"]))
        if vlin.get("status") != "supported" or vquad.get("status") != "supported":
            reasons.append("missing_calibration_or_gain_bracket")
            for code in sorted(set((vlin.get("reasons") or []) + (vquad.get("reasons") or []))):
                reasons.append(str(code))

    if not route_eligible:
        reasons.append(str(route_reason))
    if not route_eligible or reasons:
        primary_reason = reasons[0] if reasons else "unsupported"
        return _empty_prediction(
            reason=primary_reason, reasons=tuple(dict.fromkeys(reasons)),
            route=route, route_eligible=route_eligible, route_reason=route_reason,
            settings=settings_obj, settings_used=settings_used,
            stock_knees=stock_knees, anchors=anchors, anchors_full_db=anchors_full,
            bracket=bracket_obj, drive_domain=domain_obj,
            drive_extrapolated=bool(domain_obj.outside_sampled_region) if domain_obj else False,
            flags=flags, warnings=warnings_sorted,
            asset_version=cal.asset_version, asset_sha256=cal.asset_sha256)

    assert domain_obj is not None and all_anchors and vquad is not None
    if not domain_obj.passed:
        reason = "drive_vector_outside_h13_admission"
        reasons_list = [reason]
        return _empty_prediction(
            reason=reason, reasons=reasons_list, route=route,
            route_eligible=route_eligible, route_reason=route_reason,
            settings=settings_obj, settings_used=settings_used,
            stock_knees=stock_knees, anchors=anchors, anchors_full_db=anchors_full,
            bracket=bracket_obj, drive_domain=domain_obj,
            drive_extrapolated=bool(domain_obj.outside_sampled_region),
            flags=flags, warnings=warnings_sorted,
            asset_version=cal.asset_version, asset_sha256=cal.asset_sha256)

    anchors3 = (float(anchors[440]), float(anchors[880]), float(anchors[1760]))
    drive_bins = tuple(drive_curve_from_anchors(anchors3))
    flat_changes = tuple(predict_change_db(
        vquad["coefficients"], anchors3, "quadratic", expected_h=cal.h))
    flags["out_of_development_range"] = bool(flags["out_of_development_reasons"])
    return DrivePrediction(
        status="supported", reason=None, reasons=(), usable=True,
        route=route, route_eligible=True, route_reason=None,
        settings=settings_obj, settings_used=settings_used,
        stock_knees=stock_knees, anchors=anchors, anchors_full_db=anchors_full,
        drive_bins=drive_bins, flat_changes=flat_changes,
        bin_hz=tuple(i * BIN_HZ for i in range(BIN_COUNT)),
        bracket=bracket_obj, drive_domain=domain_obj, drive_extrapolated=False,
        flags=flags, warnings=warnings_sorted,
        asset_version=cal.asset_version, asset_sha256=cal.asset_sha256)


__all__ = [
    "CALIBRATION_SCHEMA", "ASSET_VERSION", "RATE_HZ", "BIN_COUNT", "BIN_HZ",
    "DRIVE_HZ", "ANCHORS_HZ", "ANCHOR_FREQUENCIES_HZ", "PROBE_VALID_RANGE_DBFS",
    "DESIGN_H", "COORDINATE_LIMIT_DB", "COMBINATION_L1_LIMIT_DB",
    "LINEAR_TERMS", "QUADRATIC_TERMS", "ROUTE_DIRECT_AMP", "ROUTE_CAB_ON", "UNITS",
    "EXPECTED_CELL_SETTINGS", "EXPECTED_KNOT_SOURCE_PINS", "DriveCalibrationError",
    "Knot", "CoefficientEntry", "CellCalibration", "DriveCalibration",
    "DriveSettings", "GainBracket", "DriveDomain", "DrivePrediction",
    "design_anchor_points", "drive_curve_from_anchors", "drive_bins_from_anchors",
    "coordinate_flags", "predict_change_db", "predict_flat_db",
    "interpolate_coefficients", "validate_calibration", "load_calibration",
    "predict_drive",
]
