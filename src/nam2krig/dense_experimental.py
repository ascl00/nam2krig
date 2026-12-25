#!/usr/bin/env python3
"""Versioned experimental single-cell response prediction interface (Tasks 88 B/89 A).

This module sits beside the frozen v1 dense path.  It changes no v1 default,
asset, loader or fallback: the v1 calibration asset is still loaded and
hash/protocol checked with :func:`nam2krig.dense_correction.load_calibration_asset`
and every regression evaluation still goes through
:func:`nam2krig.dense_prediction.predict_flat`, including its settings
fingerprint, DS/Definition/volume compatibility and support-envelope checks.

The experimental interface never invents a neutral knee, neutral base, decoded
drive or predicted delta.  Each stage is computed and reported separately with
an explicit status/reason; absence of support at any stage leaves that field
``None`` and is listed in ``reasons``.  It does not read lab files, render
KRIG, fit coefficients or look up an amplifier by identity.

Public entry points
-------------------
``load_v1_calibration(path=None, expected_sha256=None)``
    Hash/protocol-pinned v1 calibration loader (delegates to v1).
``operating_invariant_fingerprint(params, banks)``
    Hash the invariant DSP parameters and cabinet banks after normalising only
    the documented variable controls (gate, DS, linked Gain, amp/rig volume).
``validate_operating_settings(params, banks, ...)``
    Independently verify route, fixed cell invariants, cabinet bytes, variable
    controls against the frozen law and the invariant fingerprint.
``OperatingPath`` / ``OperatingPathKnot``
    One-dimensional effective-Gain path of measured operating knots carrying
    actual written Gain and DS at each knot (distinct from the DS 8192
    selection grid).
``mapped_record_base(...)``
    Task 87 mapped neutral-base convention (cabinet counted exactly once).
``compose_experimental_record(...)``
    Compose via v1 ``compose_candidate_record`` with verified clean offsets,
    check requested/decoded protection and return block/provenance.  The
    default shipping rule caps bins at/above 11 kHz to the 26 dB shipping peak
    limit when all >26 dB bins are at/above 11 kHz; the separate lab-only
    >8 kHz 25.5 dB cap remains opt-in and is never labelled shipping protection.
``predict_single_cell(...)``
    Production-safe pure prediction entry point: no archived-component or
    diagnostic override inputs.  Separate neutral knees, neutral base, decoded
    drive, predicted delta and final record with support provenance and an
    explicit fallback flag.  Stops at the validated clean-cell asset maximum
    and before DS saturation at E=14467.
``predict_single_cell_diagnostic(...)``
    Clearly isolated LAB/TEST-ONLY adapter for archived component replays.
    Never called by production; requires explicit opt-in and a separate
    ``DiagnosticComponentOverrides`` record.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, is_dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

from . import dense_correction as dc
from . import dense_prediction as dp
from .dense_selector import (
    KNEE_BINS,
    KNEE_COUNT,
    BIN_HZ,
    BINARY_RATE_HZ,
    effective_law,
    LawResult,
)
from .dense_types import (
    BIN_COUNT,
    C80_SHA256,
    DI_SHA256,
    TABLE_SHA256,
    DenseCalibration,
    DenseIntegrityError,
    DensePrediction,
    DenseSettings,
    GainBracket,
    KneePoint,
    NeutralPrediction,
    VALID_KNEE_STATUSES,
    neutral_settings_fingerprint,
)

EXPERIMENTAL_SCHEMA = "nam2krig.dense.experimental/1"
EXPERIMENTAL_VERSION = "single-cell-experimental/1"
POLICY_ID = "task85c-single-cell-law/v1"
OPERATING_PATH_VERSION = "effective-gain-path/v1"
SELECTION_GRID_DS = 8192
FIXED_DEFINITION = 8192
FIXED_AMP_VOLUME = 7160
FIXED_RIG_VOLUME = 8192
SHIPPED_GATE_PLAYBACK = 10100
MEASUREMENT_GATE_OPEN = 0
#: Task 85C/87 law saturates DS at 16383 from E=14467; E<=14466 is unsaturated.
DS_SATURATION_START_E = 14467
PILOT_MAX_E = 14466
#: Route-pinned invariant settings fingerprints and cab-bank identities verified
#: from the frozen v1 clean cell (C80) and the Task 79C/84C dry Direct rigs.
ROUTE_INVARIANT_FINGERPRINTS: Mapping[str, str] = {
    "C80": "62900185744ab91c027911c42bbe4e627487e199dce808a0bb503994793f3e20",
    "Direct": "f2972a665b301af1267f038b2cf70767c44abd6b7124e9187c5f37a0ec067777",
}
ROUTE_CAB_BANK_DIGESTS: Mapping[str, Mapping[str, str]] = {
    "C80": {
        "0x31": "45553bc88c9445e87424caaa1c4c7c84286296c6efcb37faf150865f3a487641",
        "0x41": "276afdc6ce663a40fde1d20e4c48e99f871a83fac3bc7a6e3df912a5cbee52ad",
    },
    "Direct": {
        "0x31": "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4",
        "0x41": "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4",
    },
}
CLEAN_OFFSETS = (0.0, 0.0)
LAB_CAP_LIMIT_DB = 25.5
LAB_CAP_FREQUENCY_HZ = 8000.0
#: Promoted shipping upper-band protection cap: bins at or above 11 kHz are
#: capped to the 26 dB shipping peak limit (never the lab 25.5 dB/8 kHz rule).
SHIPPING_UPPER_CAP_FREQUENCY_HZ = 11000.0
SHIPPING_UPPER_CAP_LIMIT_DB = dc.PROTECTION_PEAK_LIMIT_DB
PROTECTION_PEAK_LIMIT_DB = dc.PROTECTION_PEAK_LIMIT_DB
RECORD_CEILING_DB = dc.RECORD_CEILING_DB
CELL_CLEAN = "clean"
UNIT_1408_0_EXPECTED = 1
#: The frozen single-cell delivery path never reaches DS saturation.  The law
#: itself is defined through E=15000; delivery stops at E<=14466.
DELIVERY_MAX_E = PILOT_MAX_E


class ExperimentalIntegrityError(DenseIntegrityError):
    """Malformed shape or internal contract failure in experimental records."""


def route_identity(route: str,
                   calibration: DenseCalibration | None = None
                   ) -> tuple[str, dict[str, str]]:
    """Return route-pinned invariant fingerprint and cab-bank digests.

    Identifiers are verified constants, not caller-provided values.  For C80
    the fingerprint is additionally checked against the validated clean-cell
    asset so a corrupted/inconsistent asset fails explicitly; Direct has no
    cell in the v1 asset and is pinned to the verified Task 79C/84C dry route.
    """
    if route not in ROUTE_INVARIANT_FINGERPRINTS:
        raise ExperimentalIntegrityError("route must be 'C80' or 'Direct'")
    fp = ROUTE_INVARIANT_FINGERPRINTS[route]
    cabs = dict(ROUTE_CAB_BANK_DIGESTS[route])
    if route == "C80":
        if not isinstance(calibration, DenseCalibration):
            raise ExperimentalIntegrityError(
                "validated calibration is required to bind the C80 route identity")
        cell = calibration.cells.get(CELL_CLEAN)
        if cell is None:
            raise ExperimentalIntegrityError(
                "validated calibration has no clean cell for the C80 route identity")
        if str(cell.settings_fingerprint).lower() != fp:
            raise ExperimentalIntegrityError(
                "validated clean-cell fingerprint disagrees with pinned C80 route identity")
    return fp, cabs


def _validate_sha_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ExperimentalIntegrityError(f"{label} must be a 64-character sha256 string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ExperimentalIntegrityError(f"{label} must be hexadecimal") from exc
    return value.lower()


def validated_asset_max_gain(calibration: DenseCalibration,
                             cell: str = CELL_CLEAN) -> int:
    """Maximum calibrated Gain knot of the validated clean cell asset."""
    if not isinstance(calibration, DenseCalibration):
        raise ExperimentalIntegrityError("calibration must be a validated DenseCalibration")
    if cell != CELL_CLEAN:
        raise ExperimentalIntegrityError("single-cell delivery uses only the clean cell")
    cell_obj = calibration.cells.get(cell)
    if cell_obj is None or not cell_obj.knots:
        raise ExperimentalIntegrityError(
            "validated calibration clean cell has no calibrated Gain knots")
    gains: list[int] = []
    for knot in cell_obj.knots:
        gain = getattr(knot, "gain", None)
        if isinstance(gain, bool) or not isinstance(gain, int):
            raise ExperimentalIntegrityError("calibrated knot gain must be an integer")
        gains.append(int(gain))
    if gains != sorted(gains) or len(set(gains)) != len(gains):
        raise ExperimentalIntegrityError(
            "validated calibration knots must be strictly ascending unique Gains")
    return int(gains[-1])


def delivery_max_effective_gain(calibration: DenseCalibration) -> int:
    """min(validated clean-cell asset maximum, before DS saturation at 14467)."""
    return min(validated_asset_max_gain(calibration), DELIVERY_MAX_E)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    return str(value)


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExperimentalIntegrityError(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ExperimentalIntegrityError(f"{label} is not finite") from exc
    if not math.isfinite(out):
        raise ExperimentalIntegrityError(f"{label} must be finite")
    return out


def _vector256(values: Sequence[float] | None, label: str,
               *, allow_none: bool = False) -> tuple[float | None, ...] | None:
    if values is None:
        if allow_none:
            return None
        raise ExperimentalIntegrityError(f"{label} must have 256 entries")
    if isinstance(values, (str, bytes, bytearray)):
        raise ExperimentalIntegrityError(f"{label} must be a 256-element numeric sequence")
    try:
        raw = list(values)
    except TypeError as exc:
        raise ExperimentalIntegrityError(f"{label} must be a 256-element numeric sequence") from exc
    if len(raw) != BIN_COUNT:
        raise ExperimentalIntegrityError(f"{label} must have exactly 256 entries")
    out: list[float | None] = []
    for index, item in enumerate(raw):
        if item is None:
            if not allow_none:
                raise ExperimentalIntegrityError(f"{label}[{index}] must be finite")
            out.append(None)
        else:
            out.append(_finite_float(item, f"{label}[{index}]"))
    return tuple(out)


# --------------------------------------------------------------------------- calibration loader
def load_v1_calibration(path: str | None = None,
                        expected_sha256: str | None = None) -> DenseCalibration:
    """Preserve the v1 hash/protocol-pinned loader (no bypass)."""
    return dc.load_calibration_asset(path, expected_sha256)


# --------------------------------------------------------------------------- settings / fingerprint
@dataclass(frozen=True, kw_only=True)
class SettingsValidation:
    ok: bool
    reasons: tuple[str, ...]
    route: str | None
    effective_gain: int
    law: LawResult
    computed_invariant_fingerprint: str | None
    expected_invariant_fingerprint: str | None
    cab_bank_digests: Mapping[str, str]
    expected_cab_bank_digests: Mapping[str, str]
    c80_sha256: str | None
    checks: Mapping[str, bool]


def _get_param(params: Mapping[Any, Any], unit: int, index: int) -> int | None:
    values = params.get(unit)
    if values is None:
        values = params.get(str(unit))
    if not isinstance(values, (list, tuple)) or isinstance(values, (str, bytes)):
        return None
    if index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _bank(banks: Mapping[Any, Any], name: str) -> bytes | None:
    if name in banks:
        value = banks[name]
    else:
        try:
            value = banks.get(int(name, 16))
        except (ValueError, TypeError):
            value = None
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return None


def operating_invariant_fingerprint(params: Mapping[Any, Sequence[Any]],
                                    banks: Mapping[Any, Any]) -> str:
    """Fingerprint invariant parameters + cabinet banks at fixed policy.

    Uses the v1 :func:`neutral_settings_fingerprint` on a *copy* with only the
    documented variable controls normalised: measurement gate ``1152:3=0``,
    DS ``1152:5=8192`` and linked Gain already excluded by v1; Amp/Rig volume
    are excluded by v1.  All other DSP parameters and cab banks 0x31/0x41 are
    therefore still fingerprint-checked.  Callers must verify the actual
    gate/DS/Gain/volume/law values separately via ``validate_operating_settings``.
    """
    if not isinstance(params, Mapping):
        raise ExperimentalIntegrityError("params must be a mapping")
    copy_params: dict[int, list[int]] = {}
    for raw_unit, values in params.items():
        unit = int(raw_unit)
        if not isinstance(values, (list, tuple)) or isinstance(values, (str, bytes)):
            raise ExperimentalIntegrityError(f"param unit {unit} must be a sequence")
        row = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ExperimentalIntegrityError(
                    f"param {unit}:{index} must be an integer")
            row.append(int(value))
        copy_params[unit] = row
    if 1152 not in copy_params or len(copy_params[1152]) <= 5:
        raise ExperimentalIntegrityError("missing variable controls 1152:3/1152:5")
    if 1280 not in copy_params or len(copy_params[1280]) <= 14:
        raise ExperimentalIntegrityError("missing linked controls 1280:4/:13/:6/:14")
    copy_params[1152][3] = MEASUREMENT_GATE_OPEN
    copy_params[1152][5] = SELECTION_GRID_DS
    copy_banks: dict[int, bytes] = {}
    for label in ("0x31", "0x41"):
        block = _bank(banks, label)
        if block is None:
            raise ExperimentalIntegrityError(f"missing cab bank {label}")
        copy_banks[int(label, 16)] = block
    return neutral_settings_fingerprint(copy_params, copy_banks)


def validate_operating_settings(
    params: Mapping[Any, Sequence[Any]],
    banks: Mapping[Any, Any],
    *,
    route: str,
    effective_gain: int,
    expected_invariant_fingerprint: str,
    expected_cab_bank_digests: Mapping[str, str] | None = None,
    expected_gate: int = SHIPPED_GATE_PLAYBACK,
    c80_sha256: str | None = None,
    expected_c80_sha256: str | None = C80_SHA256,
    enforce_pinned_route_identity: bool = False,
) -> SettingsValidation:
    """Validate invariant parameters/cab bytes and law-linked variable controls.

    Route is ``"C80"`` (cab route ``[1,1,1]``, non-zero matching C80 blocks) or
    ``"Direct"`` (``[1,1,0]``, zero blocks).  All varying controls (DS, linked
    Gain, gate, volumes) are checked explicitly against the frozen law and
    fixed cell constants; the invariant fingerprint still includes everything
    else and both cab banks.  No v1 loader asset check is bypassed.

    When ``enforce_pinned_route_identity`` is true the caller-provided expected
    fingerprint/cab digests must also equal the route-pinned verified constants;
    a caller cannot weaken identity by supplying its own expected values.
    """
    law = effective_law(effective_gain)
    reasons: list[str] = []

    def fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    if route not in ("C80", "Direct"):
        fail("unsupported_route")
    if enforce_pinned_route_identity:
        if route in ROUTE_INVARIANT_FINGERPRINTS:
            if str(expected_invariant_fingerprint).lower() != ROUTE_INVARIANT_FINGERPRINTS[route]:
                fail("expected_invariant_fingerprint_route_mismatch")
            pinned = dict(ROUTE_CAB_BANK_DIGESTS[route])
            if expected_cab_bank_digests is None:
                fail("route_bank_identity_missing")
            else:
                given = {k: str(v).lower() for k, v in expected_cab_bank_digests.items()}
                if given != pinned:
                    fail("route_bank_identity_mismatch")
    if not law.within_validated_domain:
        fail("law_domain_unvalidated")
    gate = _get_param(params, 1152, 3)
    ds = _get_param(params, 1152, 5)
    gain4 = _get_param(params, 1280, 4)
    gain13 = _get_param(params, 1280, 13)
    def6 = _get_param(params, 1280, 6)
    def14 = _get_param(params, 1280, 14)
    amp = _get_param(params, 1280, 3)
    rig = _get_param(params, 513, 0)
    route_vals = [_get_param(params, 1536, i) for i in range(3)]
    unit1408 = _get_param(params, 1408, 0)

    checks: dict[str, bool] = {
        "gate_matches_expected": gate == int(expected_gate),
        "ds_matches_law": ds == law.ds,
        "linked_gain_equal": gain4 is not None and gain4 == gain13,
        "written_gain_matches_law": gain4 == law.written_gain,
        "definition_matches_fixed": def6 == FIXED_DEFINITION and def14 == FIXED_DEFINITION,
        "amp_volume_matches_fixed": amp == FIXED_AMP_VOLUME,
        "rig_volume_matches_fixed": rig == FIXED_RIG_VOLUME,
        "route_controls_match": route_vals == ([1, 1, 1] if route == "C80" else [1, 1, 0]),
        "unit_1408_0_matches": unit1408 == 1,
    }
    for name, ok in checks.items():
        if not ok:
            fail(name)

    computed: str | None = None
    try:
        computed = operating_invariant_fingerprint(params, banks)
    except ExperimentalIntegrityError:
        fail("invalid_settings_shape")
    if computed is not None and computed != str(expected_invariant_fingerprint).lower():
        fail("invariant_fingerprint_mismatch")
    if expected_cab_bank_digests is not None:
        for label in ("0x31", "0x41"):
            block = _bank(banks, label)
            digest = _sha256_bytes(block) if block is not None else None
            if digest != str(expected_cab_bank_digests.get(label, "")).lower():
                fail(f"cab_bank_{label}_mismatch")
    digests = {}
    for label in ("0x31", "0x41"):
        block = _bank(banks, label)
        digests[label] = _sha256_bytes(block) if block is not None else ""
    if route == "C80":
        if expected_c80_sha256 is not None and expected_c80_sha256 != C80_SHA256:
            fail("c80_pin_mismatch")
        # The C80 preset blocks are verified by their pinned digests when provided;
        # a zero block is never acceptable for C80.
        if all(block is None or not any(block) for block in
               (_bank(banks, "0x31"), _bank(banks, "0x41"))):
            fail("c80_cab_missing")
    elif route == "Direct":
        zero_block = dc.br.computed_block(dc.br.db_to_bins([0.0] * 256))
        for label in ("0x31", "0x41"):
            if _bank(banks, label) != zero_block:
                fail(f"direct_cab_bank_{label}_not_zero")
    if c80_sha256 is not None and c80_sha256.lower() != C80_SHA256:
        fail("c80_digest_mismatch")
    return SettingsValidation(
        ok=not reasons, reasons=tuple(reasons), route=route,
        effective_gain=int(effective_gain), law=law,
        computed_invariant_fingerprint=computed,
        expected_invariant_fingerprint=str(expected_invariant_fingerprint).lower(),
        cab_bank_digests=digests,
        expected_cab_bank_digests={k: str(v).lower() for k, v in
                                   (expected_cab_bank_digests or {}).items()},
        c80_sha256=c80_sha256, checks=checks,
    )


# --------------------------------------------------------------------------- operating path
@dataclass(frozen=True, kw_only=True)
class OperatingPathKnot:
    """One measured/calibrated knot on the fixed-policy effective-Gain path.

    ``effective_gain`` is the selection/policy Gain E; ``written_gain`` and
    ``ds`` are the actual controls at this knot and must equal the frozen law.
    This is distinct from the DS 8192 neutral selection grid.  ``route``,
    invariant fingerprint and cab digests must match across the path.
    """

    route: str
    effective_gain: int
    written_gain: int
    ds: int
    definition: int = FIXED_DEFINITION
    amp_volume: int = FIXED_AMP_VOLUME
    rig_volume: int = FIXED_RIG_VOLUME
    #: Neutral path measurements are made at the open measurement gate; the
    #: delivered rig's playback gate is validated separately at 10100.
    gate: int = MEASUREMENT_GATE_OPEN
    #: Unit 1408 index 0 is fixed at 1 on every verified route rig.
    unit_1408_0: int = UNIT_1408_0_EXPECTED
    invariant_fingerprint: str | None = None
    cab_bank_digests: Mapping[str, str] = field(default_factory=dict)
    neutral_knees_dbfs: tuple[float | None, ...] = (None,) * KNEE_COUNT
    neutral_base_db: tuple[float | None, ...] | None = None
    knees_available: bool = True
    base_available: bool | None = None
    source: str = ""

    def law_matches(self) -> bool:
        try:
            law = effective_law(self.effective_gain)
        except Exception:
            return False
        return (
            law.within_validated_domain
            and self.ds == law.ds
            and self.written_gain == law.written_gain
            and self.definition == FIXED_DEFINITION
            and self.amp_volume == FIXED_AMP_VOLUME
            and self.rig_volume == FIXED_RIG_VOLUME
            and self.gate == MEASUREMENT_GATE_OPEN
            and self.unit_1408_0 == UNIT_1408_0_EXPECTED
        )


@dataclass(frozen=True, kw_only=True)
class OperatingPath:
    route: str
    path_version: str = OPERATING_PATH_VERSION
    knots: tuple[OperatingPathKnot, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def knot(self, E: int) -> OperatingPathKnot | None:
        return next((k for k in self.knots if k.effective_gain == int(E)), None)


@dataclass(frozen=True, kw_only=True)
class PathComponentPrediction:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    component: str
    route: str | None
    effective_gain: int
    values: tuple[float | None, ...] | None
    bracket_low_E: int | None
    bracket_high_E: int | None
    bracket_weight: float | None
    used_knots: tuple[int, ...]
    knots_law_verified: bool
    path_version: str | None


def _validate_knot_component(knot: OperatingPathKnot, component: str) -> tuple[tuple[float, ...] | None, str | None]:
    if component == "knees":
        vals = knot.neutral_knees_dbfs
        if vals is None or len(vals) != KNEE_COUNT:
            return None, "malformed_neutral_knees"
        out: list[float] = []
        for index, item in enumerate(vals):
            if item is None:
                return None, f"missing_neutral_knee_bin_{KNEE_BINS[index]}"
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None, f"malformed_neutral_knee_bin_{KNEE_BINS[index]}"
            try:
                f = float(item)
            except OverflowError:
                return None, f"nonfinite_neutral_knee_bin_{KNEE_BINS[index]}"
            if not math.isfinite(f):
                return None, f"nonfinite_neutral_knee_bin_{KNEE_BINS[index]}"
            out.append(f)
        return tuple(out), None
    if component == "base":
        vals = knot.neutral_base_db
        if vals is None:
            return None, "missing_neutral_base"
        if len(vals) != BIN_COUNT:
            return None, "malformed_neutral_base"
        out_b: list[float] = []
        for index, item in enumerate(vals):
            if item is None:
                return None, f"missing_neutral_base_bin_{index}"
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None, f"malformed_neutral_base_bin_{index}"
            try:
                f = float(item)
            except OverflowError:
                return None, f"nonfinite_neutral_base_bin_{index}"
            if not math.isfinite(f):
                return None, f"nonfinite_neutral_base_bin_{index}"
            out_b.append(f)
        if out_b[0] != 0.0:
            return None, "neutral_base_bin0_not_zero"
        return tuple(out_b), None
    raise ExperimentalIntegrityError(f"unknown path component {component!r}")


def predict_path_component(path: OperatingPath, effective_gain: int,
                           component: str) -> PathComponentPrediction:
    """Interpolate one component on the effective-Gain operating path.

    Only adjacent path knots on the same route and compatible invariant
    fingerprint/cab digest may bracket.  Exact knot values are retained;
    between knots linear interpolation uses effective Gain E.  Holes (missing
    component at either knot), out-of-range E, law-mismatched knots, mixed
    routes/fingerprints and unsupported DS segments are explicit refusals.
    """
    if not isinstance(path, OperatingPath):
        raise ExperimentalIntegrityError("path must be an OperatingPath record")
    if component not in ("knees", "base"):
        raise ExperimentalIntegrityError("component must be 'knees' or 'base'")
    if isinstance(effective_gain, bool) or not isinstance(effective_gain, int):
        raise ExperimentalIntegrityError("effective_gain must be an integer")
    E = int(effective_gain)
    base = dict(
        component=component, route=path.route, effective_gain=E,
        values=None, bracket_low_E=None, bracket_high_E=None,
        bracket_weight=None, used_knots=(), knots_law_verified=False,
        path_version=path.path_version,
    )

    def refuse(reason: str, *extra: str, **updates: Any) -> PathComponentPrediction:
        reasons = tuple(dict.fromkeys((reason,) + extra))
        vals = dict(base)
        vals.update(updates)
        return PathComponentPrediction(status="unsupported", reason=reason,
                                       reasons=reasons, **vals)

    if path.route not in ("C80", "Direct"):
        return refuse("unsupported_route")
    if not path.knots:
        return refuse("missing_operating_knots")
    seen: set[int] = set()
    for knot in path.knots:
        if not isinstance(knot, OperatingPathKnot):
            return refuse("malformed_operating_knot")
        if isinstance(knot.effective_gain, bool) or not isinstance(knot.effective_gain, int):
            return refuse("malformed_operating_knot")
        if knot.effective_gain in seen:
            return refuse("duplicate_operating_knot")
        seen.add(knot.effective_gain)
        if knot.route != path.route:
            return refuse("route_mismatch_operating_path")
        if knot.invariant_fingerprint is not None and not isinstance(knot.invariant_fingerprint, str):
            return refuse("malformed_operating_knot")
        if not isinstance(knot.cab_bank_digests, Mapping):
            return refuse("malformed_operating_knot")
        if any(not isinstance(k, str) or not isinstance(v, str)
               for k, v in knot.cab_bank_digests.items()):
            return refuse("malformed_operating_knot")
        if not knot.law_matches():
            return refuse("knot_does_not_match_fixed_law")
    if not all(k.law_matches() for k in path.knots):
        return refuse("knot_does_not_match_fixed_law")
    knots = sorted(path.knots, key=lambda k: k.effective_gain)
    base["knots_law_verified"] = True
    # Fingerprint/cab compatibility: if any knot declares one, all must agree.
    fps = {k.invariant_fingerprint for k in knots if k.invariant_fingerprint is not None}
    if len(fps) > 1:
        return refuse("mixed_invariant_fingerprints")
    for label in ("0x31", "0x41"):
        digs = {str(k.cab_bank_digests.get(label)) for k in knots if k.cab_bank_digests}
        if len(digs) > 1:
            return refuse("mixed_cab_bank_digests")
    def _declared(knot: OperatingPathKnot) -> bool:
        if component == "knees":
            return knot.knees_available is not False
        return knot.base_available is not False
    knots = [k for k in knots if _declared(k)]
    if not knots:
        return refuse("missing_operating_knots")
    if E < knots[0].effective_gain:
        return refuse("effective_gain_below_path_support")
    if E > knots[-1].effective_gain:
        return refuse("effective_gain_above_path_support")
    exact = next((k for k in knots if k.effective_gain == E), None)
    if exact is not None:
        exact_law = effective_law(E)
        if exact_law.ds_saturated:
            return refuse("ds_saturation_not_supported",
                          bracket_low_E=E, bracket_high_E=E,
                          used_knots=(E,))
        vals, reason = _validate_knot_component(exact, component)
        if vals is None:
            return refuse(reason or "missing_path_component",
                          bracket_low_E=E, bracket_high_E=E,
                          bracket_weight=0.0, used_knots=(E,))
        return PathComponentPrediction(
            status="supported", reason=None, reasons=(), values=vals,
            bracket_low_E=E, bracket_high_E=E, bracket_weight=0.0,
            used_knots=(E,), knots_law_verified=True,
            path_version=path.path_version, component=component,
            route=path.route, effective_gain=E,
        )
    low = max((k for k in knots if k.effective_gain < E),
              key=lambda k: k.effective_gain)
    high = min((k for k in knots if k.effective_gain > E),
               key=lambda k: k.effective_gain)
    # Refuse to interpolate across an unsupported hole: adjacent knots only.
    between = [k for k in knots if low.effective_gain < k.effective_gain < high.effective_gain]
    if between:
        return refuse("path_hole_between_knots")
    low_vals, low_reason = _validate_knot_component(low, component)
    if low_vals is None:
        return refuse(low_reason or "missing_path_component",
                      bracket_low_E=low.effective_gain,
                      bracket_high_E=high.effective_gain,
                      used_knots=(low.effective_gain, high.effective_gain))
    high_vals, high_reason = _validate_knot_component(high, component)
    if high_vals is None:
        return refuse(high_reason or "missing_path_component",
                      bracket_low_E=low.effective_gain,
                      bracket_high_E=high.effective_gain,
                      used_knots=(low.effective_gain, high.effective_gain))
    # Distinguish the DS 8192 regime from the shifted-DS operating regime.
    # The measured E=12000 knot is the explicit shared endpoint of both
    # segments: a bracket whose lower endpoint is exactly E=12000 and whose
    # upper endpoint is shifted is allowed per component.  Any other bracket
    # straddling 12000 (e.g. 10000 -> 13850) or crossing from shifted back to
    # DS 8192 is refused rather than bridging control regimes.
    low_shifted = low.ds != SELECTION_GRID_DS
    high_shifted = high.ds != SELECTION_GRID_DS
    if low_shifted != high_shifted:
        allowed_anchor_bracket = (
            low.effective_gain == 12000
            and low.ds == SELECTION_GRID_DS
            and high_shifted
            and high.effective_gain > 12000
        )
        if not allowed_anchor_bracket:
            return refuse("ds_regime_boundary_not_interpolated",
                          bracket_low_E=low.effective_gain,
                          bracket_high_E=high.effective_gain,
                          used_knots=(low.effective_gain, high.effective_gain))
    # Respect the DS saturation bend: 16383 saturation begins at E=14467.
    # Interpolation must not silently bridge the unsaturated and saturated
    # written-Gain slopes (measured pilot support ends at E=14466).
    low_law = effective_law(low.effective_gain)
    high_law = effective_law(high.effective_gain)
    if low_law.ds_saturated != high_law.ds_saturated:
        return refuse("ds_saturation_bend_not_interpolated",
                      bracket_low_E=low.effective_gain,
                      bracket_high_E=high.effective_gain,
                      used_knots=(low.effective_gain, high.effective_gain))
    if low_law.ds_saturated or high_law.ds_saturated or E >= DS_SATURATION_START_E:
        return refuse("ds_saturation_not_supported",
                      bracket_low_E=low.effective_gain,
                      bracket_high_E=high.effective_gain,
                      used_knots=(low.effective_gain, high.effective_gain))
    weight = (E - low.effective_gain) / float(high.effective_gain - low.effective_gain)
    values = tuple(
        float(a) + weight * (float(b) - float(a))
        for a, b in zip(low_vals, high_vals, strict=True)
    )
    return PathComponentPrediction(
        status="supported", reason=None, reasons=(), values=values,
        bracket_low_E=low.effective_gain, bracket_high_E=high.effective_gain,
        bracket_weight=float(weight),
        used_knots=(low.effective_gain, high.effective_gain),
        knots_law_verified=True, path_version=path.path_version,
        component=component, route=path.route, effective_gain=E,
    )


# --------------------------------------------------------------------------- mapped base / record
def mapped_record_base(measured_neutral_flat_db: Sequence[float],
                       mapping_mean_residual_db: Sequence[float]
                       ) -> tuple[float, ...]:
    """Recover the Task 87 mapped record base convention.

    ``base[0] = 0`` and ``base[k] = measured_neutral_flat[k] -
    mapping_mean_residual[k]`` for k=1..255.  The measured neutral flat already
    contains the C80 cabinet contribution exactly once (or Direct zero banks);
    no additional cabinet term is added or subtracted here.
    """
    flat = _vector256(measured_neutral_flat_db, "measured_neutral_flat_db")
    mean = _vector256(mapping_mean_residual_db, "mapping_mean_residual_db")
    assert flat is not None and mean is not None
    out = [0.0]
    for k in range(1, BIN_COUNT):
        a = flat[k]
        b = mean[k]
        assert a is not None and b is not None
        out.append(float(a) - float(b))
    if not all(math.isfinite(v) for v in out):
        raise ExperimentalIntegrityError("mapped record base is not finite")
    return tuple(out)


@dataclass(frozen=True, kw_only=True)
class RecordComposition:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    cell: str
    level_offset_db: float
    shelf_db: float
    requested_curve_db: tuple[float, ...] | None
    used_curve_db: tuple[float, ...] | None
    decoded_record_db: tuple[float, ...] | None
    block_sha256: str | None
    requested_protection: Mapping[str, Any] | None
    used_protection: Mapping[str, Any] | None
    decoded_protection: Mapping[str, Any] | None
    lab_only_upper_band_cap: bool
    shipping_upper_band_cap: bool
    shipping_protection_compliant: bool | None
    cap_edits: tuple[Mapping[str, Any], ...]
    cap_provenance: Mapping[str, Any]
    max_request_decode_error_db: float | None
    quantization_rms_db_vs_request: float | None
    reproducible_twice: bool | None
    requested_count: int
    decoded_count: int | None
    flat_change_db: tuple[float, ...] | None


def compose_experimental_record(
    p_nam: Sequence[float],
    base_flat_db: Sequence[float],
    delta_db: Sequence[float],
    table: Mapping[str, Any],
    *,
    cell: str = "clean",
    allow_lab_upper_band_cap: bool = False,
    cap_limit_db: float = LAB_CAP_LIMIT_DB,
    cap_frequency_hz: float = LAB_CAP_FREQUENCY_HZ,
    allow_shipping_upper_cap: bool = True,
) -> RecordComposition:
    """Compose and verify a record with explicit protection/cap provenance.

    Reuses v1 ``compose_candidate_record`` only after verifying 256-bin shapes,
    finite values, ``cell == 'clean'`` and the clean winning offsets.  The
    default shipping rule caps bins at or above 11 kHz to the 26 dB shipping
    peak limit when all >26 dB bins are at/above 11 kHz (never low frequency);
    this is reported as ``shipping_upper_band_cap=True`` and remains
    shipping-protection compliant.  The separate research-only >8 kHz 25.5 dB
    cap is opt-in via ``allow_lab_upper_band_cap`` and is labelled
    ``lab_only_upper_band_cap=True`` and never shipping-protection compliant.
    Requested and decoded protection are both checked; block bytes and decoded
    record are 256 bins.
    """
    p_target = _vector256(p_nam, "p_nam")
    base = _vector256(base_flat_db, "base_flat_db")
    delta = _vector256(delta_db, "delta_db")
    assert p_target is not None and base is not None and delta is not None
    base_list = [float(v) for v in base]  # type: ignore[arg-type]
    delta_list = [float(v) for v in delta]  # type: ignore[arg-type]
    target_list = [float(v) for v in p_target]  # type: ignore[arg-type]
    reasons: list[str] = []

    def refuse(reason: str, *extra: str, **updates: Any) -> RecordComposition:
        vals = dict(
            cell=cell, level_offset_db=float("nan"), shelf_db=float("nan"),
            requested_curve_db=None, used_curve_db=None, decoded_record_db=None,
            block_sha256=None, requested_protection=None, used_protection=None,
            decoded_protection=None, lab_only_upper_band_cap=False,
            shipping_upper_band_cap=False,
            shipping_protection_compliant=None, cap_edits=(),
            cap_provenance={"cap_policy": "none"}, max_request_decode_error_db=None,
            quantization_rms_db_vs_request=None, reproducible_twice=None,
            requested_count=0, decoded_count=None, flat_change_db=None,
        )
        vals.update(updates)
        allr = tuple(dict.fromkeys((reason,) + extra))
        return RecordComposition(status="unsupported", reason=reason,
                                 reasons=allr, **vals)

    if cell != "clean":
        return refuse("unsupported_cell", "experimental_single_cell_uses_clean_offsets")
    try:
        offset, shelf = dc.winning_offsets(dict(table), "clean")
    except Exception:
        return refuse("invalid_composition_table")
    if not (math.isfinite(offset) and math.isfinite(shelf)):
        return refuse("nonfinite_clean_offsets")
    if (offset, shelf) != CLEAN_OFFSETS:
        return refuse("unexpected_clean_offsets",
                      f"got_{offset}_{shelf}")
    try:
        curve, flat, used_offset, used_shelf = dc.compose_candidate_record(
            target_list, base_list, delta_list, dict(table), "clean")
    except (DenseIntegrityError, ValueError, TypeError, KeyError, OverflowError) as exc:
        return refuse("record_composition_failed", type(exc).__name__)
    if len(curve) != BIN_COUNT or len(flat) != BIN_COUNT:
        return refuse("record_shape_invalid")
    if any(not math.isfinite(float(v)) for v in curve):
        return refuse("nonfinite_record")
    requested = tuple(float(v) for v in curve)
    pre_req = dc.protection_info(list(requested))
    used = list(requested)
    cap_edits: list[dict[str, Any]] = []
    lab_cap_applied = False
    shipping_cap_applied = False
    cap_prov: dict[str, Any] = {
        "cap_policy": "lab_only_upper_band_cap_enabled" if allow_lab_upper_band_cap
        else "no_cap_default_shipping_protection",
        "limit_db": cap_limit_db,
        "frequency_hz": cap_frequency_hz,
        "requested_safe": bool(pre_req.get("safe")),
    }
    if not pre_req.get("safe"):
        gt26 = [k for k in range(1, BIN_COUNT)
                if requested[k] > PROTECTION_PEAK_LIMIT_DB]
        above8k = bool(gt26) and all(
            k * BIN_HZ > cap_frequency_hz for k in gt26)
        above11k = bool(gt26) and all(
            k * BIN_HZ >= SHIPPING_UPPER_CAP_FREQUENCY_HZ for k in gt26)
        cap_prov["requested_gt26_bins"] = [
            {"k": k, "hz": k * BIN_HZ, "db": requested[k]} for k in gt26
        ]
        cap_prov["gt26_exclusively_above_8khz"] = above8k
        cap_prov["gt26_exclusively_at_or_above_11khz"] = above11k
        if allow_lab_upper_band_cap:
            if not gt26 or not above8k or pre_req.get("max_non_dc_db") is None \
                    or pre_req["max_non_dc_db"] > RECORD_CEILING_DB:
                return refuse("candidate_protection_required",
                              "lab_cap_conditions_not_met",
                              requested_protection=pre_req,
                              cap_provenance=cap_prov,
                              requested_count=len(requested))
            for k in range(1, BIN_COUNT):
                if k * BIN_HZ > cap_frequency_hz and used[k] > cap_limit_db:
                    cap_edits.append({"k": k, "hz": k * BIN_HZ,
                                      "before": used[k], "after": cap_limit_db})
                    used[k] = cap_limit_db
            lab_cap_applied = True
            cap_prov["lab_only_upper_band_cap_applied"] = True
            cap_prov["cap_rule"] = (
                "Task 81/87 lab experimental cap on coefficients above 8 kHz at "
                "25.5 dB; not shipping protection; no low-band cut, makeup or volume change")
            pre_used = dc.protection_info(list(used))
            if not pre_used.get("safe"):
                return refuse("candidate_protection_required",
                              "lab_cap_did_not_satisfy_policy",
                              requested_protection=pre_req,
                              used_protection=pre_used,
                              cap_provenance=cap_prov,
                              cap_edits=tuple(cap_edits),
                              requested_count=len(requested))
        elif allow_shipping_upper_cap and above11k:
            for k in range(1, BIN_COUNT):
                if k * BIN_HZ >= SHIPPING_UPPER_CAP_FREQUENCY_HZ \
                        and used[k] > SHIPPING_UPPER_CAP_LIMIT_DB:
                    cap_edits.append({"k": k, "hz": k * BIN_HZ,
                                      "before": used[k],
                                      "after": SHIPPING_UPPER_CAP_LIMIT_DB})
                    used[k] = SHIPPING_UPPER_CAP_LIMIT_DB
            shipping_cap_applied = True
            cap_prov["cap_policy"] = "shipping_upper_band_cap_ge_11khz_26db"
            cap_prov["limit_db"] = SHIPPING_UPPER_CAP_LIMIT_DB
            cap_prov["frequency_hz"] = SHIPPING_UPPER_CAP_FREQUENCY_HZ
            cap_prov["shipping_upper_band_cap_applied"] = True
            cap_prov["cap_rule"] = (
                "Shipping protection cap: bins at or above 11 kHz capped to the "
                "26.0 dB shipping peak limit; no low-frequency cut, makeup or volume change")
            pre_used = dc.protection_info(list(used))
            if not pre_used.get("safe"):
                return refuse("candidate_protection_required",
                              "shipping_cap_did_not_satisfy_policy",
                              requested_protection=pre_req,
                              used_protection=pre_used,
                              cap_provenance=cap_prov,
                              cap_edits=tuple(cap_edits),
                              requested_count=len(requested))
        else:
            reason = ("candidate_record_range_exceeded"
                      if (pre_req.get("max_non_dc_db") is not None
                          and pre_req["max_non_dc_db"] > RECORD_CEILING_DB)
                      else "candidate_protection_required")
            return refuse(reason, requested_protection=pre_req,
                          cap_provenance=cap_prov,
                          requested_count=len(requested))
    else:
        pre_used = dict(pre_req)
        cap_prov["lab_only_upper_band_cap_applied"] = False
        cap_prov["shipping_upper_band_cap_applied"] = False
    used_tuple = tuple(float(v) for v in used)
    if len(used_tuple) != BIN_COUNT:
        return refuse("record_shape_invalid", requested_protection=pre_req,
                      used_protection=pre_used, requested_count=len(requested))
    enc = dc.encode_record_bank(list(used_tuple))
    if enc is None:
        return refuse("candidate_record_encoding_error",
                      "decoded_record_protection_failure",
                      requested_protection=pre_req, used_protection=pre_used,
                      cap_provenance=cap_prov,
                      lab_only_upper_band_cap=lab_cap_applied,
                      shipping_upper_band_cap=shipping_cap_applied,
                      cap_edits=tuple(cap_edits), requested_count=len(requested))
    enc2 = dc.encode_record_bank(list(used_tuple))
    decoded = tuple(float(v) for v in enc["decoded_db"])
    if len(decoded) != BIN_COUNT:
        return refuse("record_shape_invalid", requested_protection=pre_req,
                      used_protection=pre_used, requested_count=len(requested))
    post = dc.protection_info(list(decoded))
    max_err = max(abs(decoded[k] - used_tuple[k]) for k in range(BIN_COUNT))
    block_sha = _sha256_bytes(enc["block"])
    quant = enc["check"]["bins"]
    reproducible = bool(enc2 is not None
                        and _sha256_bytes(enc2["block"]) == block_sha)
    shipping_ok = bool((not lab_cap_applied) and post.get("safe"))
    cap_prov = dict(cap_prov)
    cap_prov.update({
        "lab_only_upper_band_cap": bool(lab_cap_applied),
        "shipping_upper_band_cap": bool(shipping_cap_applied),
        "cap_edits_count": len(cap_edits),
        "shipping_protection_compliant": shipping_ok,
        "decoded_safe": bool(post.get("safe")),
    })
    status = "supported"
    if not post.get("safe"):
        return refuse("decoded_record_protection_failure",
                      requested_protection=pre_req, used_protection=pre_used,
                      decoded_protection=post, lab_only_upper_band_cap=lab_cap_applied,
                      shipping_upper_band_cap=shipping_cap_applied,
                      cap_provenance=cap_prov, cap_edits=tuple(cap_edits),
                      shipping_protection_compliant=False,
                      requested_curve_db=requested, used_curve_db=used_tuple,
                      decoded_record_db=decoded, block_sha256=block_sha,
                      max_request_decode_error_db=max_err,
                      quantization_rms_db_vs_request=quant.get("rms_db_vs_request"),
                      reproducible_twice=reproducible,
                      requested_count=len(requested), decoded_count=len(decoded),
                      flat_change_db=tuple(float(v) for v in flat),
                      level_offset_db=used_offset, shelf_db=used_shelf)
    return RecordComposition(
        status=status, reason=None, reasons=(), cell=cell,
        level_offset_db=used_offset, shelf_db=used_shelf,
        requested_curve_db=requested, used_curve_db=used_tuple,
        decoded_record_db=decoded, block_sha256=block_sha,
        requested_protection=pre_req, used_protection=pre_used,
        decoded_protection=post, lab_only_upper_band_cap=lab_cap_applied,
        shipping_upper_band_cap=shipping_cap_applied,
        shipping_protection_compliant=shipping_ok,
        cap_edits=tuple(cap_edits), cap_provenance=cap_prov,
        max_request_decode_error_db=max_err,
        quantization_rms_db_vs_request=quant.get("rms_db_vs_request"),
        reproducible_twice=reproducible, requested_count=len(requested),
        decoded_count=len(decoded), flat_change_db=tuple(float(v) for v in flat),
    )


# --------------------------------------------------------------------------- main prediction
@dataclass(frozen=True, kw_only=True)
class ExperimentalPrediction:
    schema: str = EXPERIMENTAL_SCHEMA
    experimental_version: str = EXPERIMENTAL_VERSION
    policy: str = POLICY_ID
    status: str = "unsupported"
    reason: str | None = None
    reasons: tuple[str, ...] = ()
    route: str | None = None
    effective_gain: int | None = None
    law: LawResult | None = None
    neutral_knees_status: str = "unsupported"
    neutral_knees_reason: str | None = None
    neutral_knees_dbfs: tuple[float | None, ...] | None = None
    neutral_knees_bracket: tuple[int, int, float] | None = None
    neutral_base_status: str = "unsupported"
    neutral_base_reason: str | None = None
    neutral_base_db: tuple[float | None, ...] | None = None
    neutral_base_bracket: tuple[int, int, float] | None = None
    drive_status: str = "unsupported"
    drive_reason: str | None = None
    requested_drive_db: tuple[float, ...] | None = None
    decoded_drive_db: tuple[float, ...] | None = None
    drive_bracket: tuple[int, int, float] | None = None
    drive_quantization: Mapping[str, Any] | None = None
    delta_status: str = "unsupported"
    delta_reason: str | None = None
    predicted_delta_db: tuple[float, ...] | None = None
    delta_asset_sha256: str | None = None
    delta_feature_vector: tuple[float, ...] | None = None
    support_checks: tuple[Any, ...] = ()
    record_status: str = "unsupported"
    record_reason: str | None = None
    final_record_status: str = "unsupported"
    final_record_db: tuple[float, ...] | None = None
    final_record_used_db: tuple[float, ...] | None = None
    final_record_decoded_db: tuple[float, ...] | None = None
    final_record_block_sha256: str | None = None
    record_composition: RecordComposition | None = None
    support: Mapping[str, Any] = field(default_factory=dict)
    production_fallback: bool = False

    @property
    def usable(self) -> bool:
        return self.status == "supported"


@dataclass(frozen=True, kw_only=True)
class DiagnosticComponentOverrides:
    """LAB/TEST-ONLY archived component overrides for diagnostic replays.

    Production :func:`predict_single_cell` has no way to accept these.  Only
    the explicitly isolated :func:`predict_single_cell_diagnostic` adapter may
    consume them and only with ``allow_diagnostic_overrides=True``.
    """

    neutral_knees: tuple[float, ...] | None = None
    neutral_base: tuple[float, ...] | None = None
    decoded_drive: tuple[float, ...] | None = None
    delta: tuple[float, ...] | None = None

    @property
    def any(self) -> bool:
        return any(v is not None for v in (
            self.neutral_knees, self.neutral_base,
            self.decoded_drive, self.delta))


def _make_neutral_prediction(route: str, E: int, calibration: DenseCalibration,
                             knees: tuple[float | None, ...]) -> NeutralPrediction:
    return NeutralPrediction(
        status="supported", reason=None, reasons=(), usable=True,
        cell=route, gain=E,
        bracket=GainBracket(low_gain=E, high_gain=E, weight=0.0,
                            exact_gain=True),
        neutral_knees_dbfs=tuple(knees), first_failing_coordinate=None,
        used_knot_gains=(E,), settings_fingerprint=None,
        asset_sha256=calibration.asset_sha256,
        asset_version=calibration.asset_version, schema=calibration.schema,
    )


def predict_single_cell(
    *,
    route: str,
    effective_gain: int,
    nam_points: Sequence[KneePoint] | Any,
    path: OperatingPath,
    calibration: DenseCalibration,
    settings: DenseSettings | None,
    target_p_nam: Sequence[float],
    composition_table: Mapping[str, Any],
    rig_params: Mapping[Any, Any] | None = None,
    rig_banks: Mapping[Any, Any] | None = None,
    expected_invariant_fingerprint: str | None = None,
    expected_cab_bank_digests: Mapping[str, str] | None = None,
) -> ExperimentalPrediction:
    """Production-safe pure prediction entry point.

    There are deliberately no archived-component overrides, diagnostic opt-ins
    or lab-cap inputs here.  Before any stage may report support, the route,
    effective Gain E, linked written Gain, DS, Definition 8192, Amp 7160,
    Rig 8192, unit 1408:0=1, route-pinned cab-bank digests and invariant
    fingerprint are bound; path knot route/law/gate/unit/fingerprint/cab
    identities are checked; and delivery stops at the validated clean-cell
    asset maximum and before DS saturation at E=14467.  Inconsistent inputs
    return an explicit unsupported record with ``production_fallback=True``.
    When ``rig_params``/``rig_banks`` are supplied (production integration),
    the actual delivered rig controls (including playback gate 10100, linked
    Gain mirror and unit 1408) are also validated against the pinned route
    identity.  ``decoded_drive`` uses the shipping 0x11 codec and
    ``predicted_delta`` uses v1 ``predict_flat`` with all compatibility and
    support guards intact.
    """
    return _predict_single_cell(
        route=route, effective_gain=effective_gain, nam_points=nam_points,
        path=path, calibration=calibration, settings=settings,
        target_p_nam=target_p_nam, composition_table=composition_table,
        rig_params=rig_params, rig_banks=rig_banks,
        expected_invariant_fingerprint=expected_invariant_fingerprint,
        expected_cab_bank_digests=expected_cab_bank_digests,
        overrides=None, allow_lab_upper_band_cap=False,
        diagnostic=False, bypass_validated_asset_max=False)


def predict_single_cell_diagnostic(
    *,
    route: str,
    effective_gain: int,
    nam_points: Sequence[KneePoint] | Any,
    path: OperatingPath,
    calibration: DenseCalibration,
    settings: DenseSettings | None,
    target_p_nam: Sequence[float],
    composition_table: Mapping[str, Any],
    overrides: DiagnosticComponentOverrides | None = None,
    allow_diagnostic_overrides: bool = False,
    allow_lab_upper_band_cap: bool = False,
    rig_params: Mapping[Any, Any] | None = None,
    rig_banks: Mapping[Any, Any] | None = None,
    expected_invariant_fingerprint: str | None = None,
    expected_cab_bank_digests: Mapping[str, str] | None = None,
) -> ExperimentalPrediction:
    """LAB/TEST-ONLY adapter for archived component replays and ablations.

    Never called by production conversion.  Requires a structured
    ``DiagnosticComponentOverrides`` and explicit ``allow_diagnostic_overrides
    = True``; archived components bypass only the validated-asset-maximum
    delivery cap (never the DS-saturation cap, law, route, settings or
    fingerprint checks).  This keeps diagnostic replay distinct from complete
    predictions.
    """
    if overrides is None or not isinstance(overrides, DiagnosticComponentOverrides):
        raise ExperimentalIntegrityError(
            "diagnostic adapter requires a DiagnosticComponentOverrides record")
    if not overrides.any:
        raise ExperimentalIntegrityError(
            "diagnostic adapter requires at least one archived component override")
    if not allow_diagnostic_overrides:
        raise ExperimentalIntegrityError(
            "diagnostic overrides require allow_diagnostic_overrides=True")
    return _predict_single_cell(
        route=route, effective_gain=effective_gain, nam_points=nam_points,
        path=path, calibration=calibration, settings=settings,
        target_p_nam=target_p_nam, composition_table=composition_table,
        rig_params=rig_params, rig_banks=rig_banks,
        expected_invariant_fingerprint=expected_invariant_fingerprint,
        expected_cab_bank_digests=expected_cab_bank_digests,
        overrides=overrides, allow_lab_upper_band_cap=bool(allow_lab_upper_band_cap),
        diagnostic=True, bypass_validated_asset_max=True)


def _predict_single_cell(
    *,
    route: str,
    effective_gain: int,
    nam_points: Sequence[KneePoint] | Any,
    path: OperatingPath,
    calibration: DenseCalibration,
    settings: DenseSettings | None,
    target_p_nam: Sequence[float],
    composition_table: Mapping[str, Any],
    rig_params: Mapping[Any, Any] | None = None,
    rig_banks: Mapping[Any, Any] | None = None,
    expected_invariant_fingerprint: str | None = None,
    expected_cab_bank_digests: Mapping[str, str] | None = None,
    overrides: DiagnosticComponentOverrides | None = None,
    allow_lab_upper_band_cap: bool = False,
    diagnostic: bool = False,
    bypass_validated_asset_max: bool = False,
) -> ExperimentalPrediction:
    reasons: list[str] = []
    if route not in ("C80", "Direct"):
        raise ExperimentalIntegrityError("route must be 'C80' or 'Direct'")
    law = effective_law(effective_gain)
    # Validate universal pure inputs up front so malformed shapes/nonfinite
    # values fail explicitly even when the semantic precheck later refuses.
    target_vector = _vector256(target_p_nam, "target_p_nam")
    if not isinstance(composition_table, Mapping):
        raise ExperimentalIntegrityError("composition_table must be a mapping")
    if not isinstance(calibration, DenseCalibration):
        raise ExperimentalIntegrityError("calibration must be a validated DenseCalibration")
    for label, value, expected in (
        ("protocol_sha256", calibration.protocol_sha256, dc.PROTOCOL_SHA256),
        ("table_sha256", calibration.table_sha256, TABLE_SHA256),
        ("c80_sha256", calibration.c80_sha256, C80_SHA256),
        ("di_sha256", calibration.di_sha256, DI_SHA256),
    ):
        if str(value).lower() != expected:
            raise ExperimentalIntegrityError(
                f"calibration {label} does not match frozen identity")
    _validate_sha_text(calibration.asset_sha256, "calibration.asset_sha256")
    asset_max = validated_asset_max_gain(calibration, CELL_CLEAN)
    delivery_max = min(asset_max, DELIVERY_MAX_E)
    if (rig_params is None) != (rig_banks is None):
        raise ExperimentalIntegrityError(
            "rig_params and rig_banks must be supplied together")
    if rig_params is not None and (not isinstance(rig_params, Mapping)
                                   or not isinstance(rig_banks, Mapping)):
        raise ExperimentalIntegrityError("rig_params and rig_banks must be mappings")
    if settings is not None and not isinstance(settings, DenseSettings):
        raise ExperimentalIntegrityError("settings must be a DenseSettings record")
    if settings is not None:
        # Reuse v1 shape validation (finite/integer/range/hex) without
        # duplicating its codec or predictor logic.
        try:
            dp._validate_settings_shape(settings)
        except DenseIntegrityError as exc:
            raise ExperimentalIntegrityError(f"invalid settings shape: {exc}") from exc
    override = overrides if overrides is not None else DiagnosticComponentOverrides()
    override_neutral_knees = override.neutral_knees
    override_neutral_base = override.neutral_base
    override_decoded_drive = override.decoded_drive
    override_delta = override.delta
    any_override = override.any
    if any_override and not diagnostic:
        raise ExperimentalIntegrityError(
            "production prediction rejects archived component overrides")
    path_info = {
        "path_version": path.path_version if isinstance(path, OperatingPath) else None,
        "path_route": getattr(path, "route", None),
        "path_knots": [k.effective_gain for k in path.knots]
        if isinstance(path, OperatingPath) else None,
        "path_provenance": _jsonable(getattr(path, "provenance", {})),
        "overrides": {
            "neutral_knees": override_neutral_knees is not None,
            "neutral_base": override_neutral_base is not None,
            "decoded_drive": override_decoded_drive is not None,
            "delta": override_delta is not None,
        },
        "calibration": {
            "schema": calibration.schema,
            "asset_version": calibration.asset_version,
            "asset_sha256": calibration.asset_sha256,
            "protocol_sha256": calibration.protocol_sha256,
            "table_sha256": calibration.table_sha256,
            "c80_sha256": calibration.c80_sha256,
        },
        "route": route,
        "effective_gain": int(effective_gain),
        "law": _jsonable(law),
        "settings": _jsonable(settings),
        "diagnostic_mode": bool(diagnostic),
        "diagnostic_overrides_allowed": bool(diagnostic),
    }

    # ---- precheck: route/path/settings/law/invariant-fingerprint/bank identity
    # This must reject inconsistent inputs before any stage reports support.
    precheck: list[str] = []

    def _precheck_fail(code: str) -> None:
        if code not in precheck:
            precheck.append(code)

    pinned_fp, pinned_cabs = route_identity(route, calibration)
    exp_fp = (pinned_fp if expected_invariant_fingerprint is None
              else str(expected_invariant_fingerprint).lower())
    if exp_fp != pinned_fp:
        _precheck_fail("expected_invariant_fingerprint_route_mismatch")
    if expected_cab_bank_digests is None:
        exp_cabs = pinned_cabs
    else:
        exp_cabs = {
            label: str(expected_cab_bank_digests.get(label, "")).lower()
            for label in ("0x31", "0x41")
        }
        if exp_cabs != pinned_cabs:
            _precheck_fail("route_bank_identity_mismatch")
    # Delivery stops before DS saturation (law still defined through 15000) and
    # at the validated clean-cell asset maximum.  Diagnostic archived-component
    # replays bypass only the asset-maximum cap; saturation is always excluded.
    if int(effective_gain) >= DS_SATURATION_START_E:
        _precheck_fail("ds_saturation_not_supported")
    if not bypass_validated_asset_max and int(effective_gain) > asset_max:
        _precheck_fail("effective_gain_above_validated_asset_maximum")
    settings_validation: dict[str, Any] = {
        "route": route,
        "effective_gain": int(effective_gain),
        "law": _jsonable(law),
        "expected_cell": CELL_CLEAN,
        "route_pinned_invariant_fingerprint": pinned_fp,
        "expected_invariant_fingerprint": exp_fp,
        "route_pinned_cab_bank_digests": pinned_cabs,
        "expected_cab_bank_digests": exp_cabs,
        "validated_asset_max_gain": asset_max,
        "delivery_max_effective_gain": delivery_max,
        "ds_saturation_start_E": DS_SATURATION_START_E,
        "rig_controls_bound": rig_params is not None,
        "path_route": getattr(path, "route", None),
        "path_knot_checks": [],
        "settings_gain": getattr(settings, "gain", None),
        "settings_ds": getattr(settings, "ds", None),
        "settings_definition": getattr(settings, "definition", None),
        "settings_amp_volume": getattr(settings, "amp_volume", None),
        "settings_rig_volume": getattr(settings, "rig_volume", None),
        "settings_cell": getattr(settings, "cell", None),
        "settings_fingerprint": getattr(settings, "neutral_settings_fingerprint", None),
        "settings_c80_sha256": getattr(settings, "c80_sha256", None),
    }
    if not isinstance(path, OperatingPath):
        _precheck_fail("path_must_be_operating_path")
    else:
        if path.route != route:
            _precheck_fail("route_path_mismatch")
        if not path.knots:
            _precheck_fail("path_has_no_knots")
        for knot in path.knots:
            kc: dict[str, Any] = {"effective_gain": getattr(knot, "effective_gain", None)}
            if not isinstance(knot, OperatingPathKnot):
                kc["ok"] = False
                kc["reason"] = "malformed_operating_knot"
                _precheck_fail("malformed_operating_knot")
                settings_validation["path_knot_checks"].append(kc)
                continue
            if knot.route != route:
                kc["route_mismatch"] = True
                _precheck_fail("route_path_mismatch")
            if not knot.law_matches():
                kc["law_mismatch"] = True
                _precheck_fail("path_knot_law_mismatch")
            if getattr(knot, "gate", None) != MEASUREMENT_GATE_OPEN:
                kc["gate_mismatch"] = getattr(knot, "gate", None)
                _precheck_fail("path_knot_gate_mismatch")
            if getattr(knot, "unit_1408_0", None) != UNIT_1408_0_EXPECTED:
                kc["unit_1408_0_mismatch"] = getattr(knot, "unit_1408_0", None)
                _precheck_fail("path_knot_unit_1408_mismatch")
            kfp = knot.invariant_fingerprint
            if kfp is None or not str(kfp).strip():
                kc["invariant_fingerprint"] = None
                _precheck_fail("path_invariant_fingerprint_missing")
            elif str(kfp).lower() != exp_fp:
                kc["invariant_fingerprint_mismatch"] = str(kfp).lower()
                _precheck_fail("path_invariant_fingerprint_mismatch")
            kcabs = {
                label: str((knot.cab_bank_digests or {}).get(label, "")).lower()
                for label in ("0x31", "0x41")
            }
            if kcabs != exp_cabs:
                kc["cab_bank_digests"] = kcabs
                kc["cab_bank_identity_mismatch"] = True
                _precheck_fail("path_route_bank_identity_mismatch")
            kc["ok"] = not any(k in kc for k in (
                "route_mismatch", "law_mismatch", "gate_mismatch",
                "unit_1408_0_mismatch", "invariant_fingerprint",
                "invariant_fingerprint_mismatch", "cab_bank_identity_mismatch"))
            settings_validation["path_knot_checks"].append(kc)
    if settings is None:
        _precheck_fail("settings_missing")
    else:
        for code, ok in (
            ("settings_cell_mismatch", settings.cell == CELL_CLEAN),
            ("settings_gain_mismatch", settings.gain == law.written_gain),
            ("settings_ds_mismatch", settings.ds == law.ds),
            ("settings_definition_mismatch", settings.definition == FIXED_DEFINITION),
            ("settings_amp_volume_mismatch", settings.amp_volume == FIXED_AMP_VOLUME),
            ("settings_rig_volume_mismatch", settings.rig_volume == FIXED_RIG_VOLUME),
            ("settings_c80_digest_mismatch", str(settings.c80_sha256).lower() == C80_SHA256),
            ("settings_fingerprint_mismatch",
             str(settings.neutral_settings_fingerprint).lower() == exp_fp),
        ):
            if not ok:
                _precheck_fail(code)
    if rig_params is not None:
        rig_validation = validate_operating_settings(
            rig_params, rig_banks, route=route,
            effective_gain=int(effective_gain),
            expected_invariant_fingerprint=pinned_fp,
            expected_cab_bank_digests=pinned_cabs,
            expected_gate=SHIPPED_GATE_PLAYBACK,
            c80_sha256=getattr(settings, "c80_sha256", None),
            expected_c80_sha256=C80_SHA256,
            enforce_pinned_route_identity=True)
        settings_validation["rig_validation"] = _jsonable(rig_validation)
        for code in rig_validation.reasons:
            _precheck_fail(code)
    settings_validation["reasons"] = list(precheck)
    settings_validation["ok"] = not precheck
    path_info["settings_validation"] = settings_validation
    if precheck:
        unique = tuple(dict.fromkeys(precheck))
        primary = unique[0]
        for stage in ("neutral_knees", "neutral_base", "drive",
                      "predicted_delta", "final_record"):
            path_info[f"{stage}_stage"] = {"status": "unsupported", "reason": primary}
        path_info["stage_order"] = ["neutral_knees", "neutral_base", "drive",
                                    "predicted_delta", "final_record"]
        path_info["missing_support"] = [{"stage": "precheck", "reason": r} for r in unique]
        return ExperimentalPrediction(
            status="unsupported", reason=primary, reasons=unique,
            route=route, effective_gain=int(effective_gain), law=law,
            neutral_knees_status="unsupported", neutral_knees_reason=primary,
            neutral_base_status="unsupported", neutral_base_reason=primary,
            drive_status="unsupported", drive_reason=primary,
            delta_status="unsupported", delta_reason=primary,
            record_status="unsupported", record_reason=primary,
            final_record_status="unsupported", support=path_info,
            production_fallback=True,
        )
    if not law.within_validated_domain:
        reasons.append("law_domain_unvalidated")

    # ---- stage 1: neutral knees (separately)
    if override_neutral_knees is not None:
        raw = list(override_neutral_knees)
        if len(raw) != KNEE_COUNT:
            raise ExperimentalIntegrityError("override_neutral_knees must have 40 entries")
        knees_vals = tuple(_finite_float(v, f"override_neutral_knees[{i}]")
                           for i, v in enumerate(raw))
        nk_status, nk_reason = "supported", None
        nk_bracket = None
    else:
        nk = predict_path_component(path, effective_gain, "knees")
        nk_status = "supported" if nk.status == "supported" else "unsupported"
        nk_reason = nk.reason
        knees_vals = nk.values
        nk_bracket = (nk.bracket_low_E, nk.bracket_high_E, nk.bracket_weight) \
            if nk.bracket_low_E is not None else None
        if nk.status != "supported":
            reasons.append(nk_reason or "neutral_knees_unsupported")
    path_info["neutral_knees_stage"] = {
        "status": nk_status, "reason": nk_reason,
        "bracket_low_E": nk_bracket[0] if nk_bracket else None,
        "bracket_high_E": nk_bracket[1] if nk_bracket else None,
        "bracket_weight": nk_bracket[2] if nk_bracket else None,
        "used_override": override_neutral_knees is not None,
    }

    # ---- stage 2: neutral base (separately; independent of knees)
    if override_neutral_base is not None:
        base_vals = _vector256(override_neutral_base, "override_neutral_base")
        base_status, base_reason = "supported", None
        base_bracket = None
    else:
        b = predict_path_component(path, effective_gain, "base")
        base_status = "supported" if b.status == "supported" else "unsupported"
        base_reason = b.reason
        base_vals = b.values
        base_bracket = (b.bracket_low_E, b.bracket_high_E, b.bracket_weight) \
            if b.bracket_low_E is not None else None
        if b.status != "supported":
            reasons.append(b.reason or "neutral_base_unsupported")
    path_info["neutral_base_stage"] = {
        "status": base_status, "reason": base_reason,
        "bracket_low_E": base_bracket[0] if base_bracket else None,
        "bracket_high_E": base_bracket[1] if base_bracket else None,
        "bracket_weight": base_bracket[2] if base_bracket else None,
        "used_override": override_neutral_base is not None,
    }

    # ---- stage 3: drive (needs neutral knees + NAM; or validated override decoded drive)
    requested_drive = None
    decoded_drive = None
    drive_status, drive_reason = "unsupported", None
    drive_bracket = None
    drive_quant = None
    if override_decoded_drive is not None:
        decoded = _vector256(override_decoded_drive, "override_decoded_drive")
        assert decoded is not None
        decoded_drive = tuple(float(v) for v in decoded)  # type: ignore[arg-type]
        drive_status, drive_reason = "supported", None
        path_info["drive_stage"] = {"status": "supported", "override": True}
    elif knees_vals is not None:
        neutral_pred = _make_neutral_prediction(route, int(effective_gain),
                                                calibration, knees_vals)
        try:
            drive_build = dp.build_drive(nam_points, neutral_pred)
        except DenseIntegrityError as exc:
            raise ExperimentalIntegrityError(f"malformed NAM points: {exc}") from exc
        if drive_build.status != "supported" or drive_build.requested_drive_db is None:
            drive_reason = drive_build.reason or "drive_build_unsupported"
            reasons.append(drive_reason)
            path_info["drive_stage"] = {
                "status": "unsupported", "reason": drive_reason,
                "reasons": list(drive_build.reasons),
                "first_failing_k": drive_build.first_failing_k,
            }
        else:
            requested_drive = tuple(float(v) for v in drive_build.requested_drive_db)
            enc = dc.encode_requested_drive(list(requested_drive))
            if enc is None:
                drive_status = "unsupported"
                drive_reason = "drive_encoding_error"
                reasons.append(drive_reason)
                path_info["drive_stage"] = {
                    "status": "unsupported", "reason": drive_reason}
            else:
                decoded_drive = tuple(float(v) for v in enc["decoded_db"])
                drive_status = "supported"
                drive_reason = None
                drive_quant = {
                    "rms_db_vs_request": enc["check"]["bins"]["rms_db_vs_request"],
                    "max_request_decode_error_db": enc["max_request_decode_error_db"],
                    "stock_bins_zero": True,
                    "codec": "shipping dense_correction.encode_requested_drive",
                }
                path_info["drive_stage"] = {
                    "status": "supported", "reason": None,
                    "taper": _jsonable(drive_build.taper_provenance),
                    "quantization": drive_quant,
                }
    else:
        drive_reason = "neutral_knees_unsupported"
        path_info["drive_stage"] = {"status": "unsupported", "reason": drive_reason}

    # ---- stage 4: predicted 256-bin delta (needs decoded drive + settings)
    predicted_delta = None
    delta_status, delta_reason = "unsupported", None
    delta_asset_sha = None
    feature_vector = None
    support_checks: tuple[Any, ...] = ()
    v1_pred: DensePrediction | None = None
    if override_delta is not None:
        d = _vector256(override_delta, "override_delta")
        assert d is not None
        predicted_delta = tuple(float(v) for v in d)  # type: ignore[arg-type]
        delta_status, delta_reason = "supported", None
        path_info["delta_stage"] = {"status": "supported", "override": True}
    elif decoded_drive is not None:
        if settings is None:
            delta_reason = "v1_settings_missing"
            reasons.append(delta_reason)
            path_info["delta_stage"] = {"status": "unsupported", "reason": delta_reason}
        else:
            try:
                v1_pred = dp.predict_flat(settings, decoded_drive, calibration)
            except DenseIntegrityError as exc:
                raise ExperimentalIntegrityError(
                    f"invalid v1 settings/drive: {exc}") from exc
            delta_asset_sha = calibration.asset_sha256
            support_checks = tuple(v1_pred.support_checks)
            feature_vector = v1_pred.feature_vector
            path_info["delta_stage"] = {
                "status": "supported" if v1_pred.usable else "unsupported",
                "reason": v1_pred.reason,
                "reasons": list(v1_pred.reasons),
                "bracket": _jsonable(v1_pred.bracket),
                "support_checks": _jsonable(v1_pred.support_checks),
                "first_failing_coordinate": v1_pred.first_failing_coordinate,
                "asset_sha256": calibration.asset_sha256,
            }
            if v1_pred.usable and v1_pred.flat_change_db is not None:
                predicted_delta = tuple(float(v) for v in v1_pred.flat_change_db)
                delta_status, delta_reason = "supported", None
            else:
                delta_reason = v1_pred.reason or "delta_prediction_unsupported"
                reasons.append(delta_reason)
    else:
        delta_reason = "decoded_drive_unsupported"
        path_info["delta_stage"] = {"status": "unsupported", "reason": delta_reason}

    # ---- stage 5: final record (needs base, delta, clean table/target)
    record_status, record_reason = "unsupported", None
    record_comp = None
    final_record = None
    used_record = None
    decoded_record = None
    block_sha = None
    if base_vals is not None and predicted_delta is not None:
        record_comp = compose_experimental_record(
            target_vector, base_vals, predicted_delta, composition_table,
            cell="clean", allow_lab_upper_band_cap=allow_lab_upper_band_cap)
        if record_comp.status == "supported":
            record_status, record_reason = "supported", None
            final_record = record_comp.requested_curve_db
            used_record = record_comp.used_curve_db
            decoded_record = record_comp.decoded_record_db
            block_sha = record_comp.block_sha256
        else:
            record_reason = record_comp.reason
            reasons.append(record_reason or "record_composition_unsupported")
    else:
        if base_vals is None:
            record_reason = "neutral_base_unsupported"
        elif predicted_delta is None:
            record_reason = "predicted_delta_unsupported"
        else:
            record_reason = "record_inputs_unsupported"
        reasons.append(record_reason)
    path_info["record_stage"] = {
        "status": record_status, "reason": record_reason,
        "composition": _jsonable(record_comp) if record_comp is not None else None,
    }

    all_supported = (nk_status == "supported" and base_status == "supported"
                     and drive_status == "supported" and delta_status == "supported"
                     and record_status == "supported" and not reasons)
    status = "supported" if all_supported else "unsupported"
    primary_reason = reasons[0] if reasons else None
    path_info["stage_order"] = ["neutral_knees", "neutral_base", "drive",
                                "predicted_delta", "final_record"]
    missing_support: list[dict[str, Any]] = []
    if not law.within_validated_domain:
        missing_support.append({"stage": "law", "reason": "law_domain_unvalidated"})
    if nk_status != "supported":
        missing_support.append({"stage": "neutral_knees", "reason": nk_reason})
    if base_status != "supported":
        missing_support.append({"stage": "neutral_base", "reason": base_reason})
    if drive_status != "supported":
        missing_support.append({"stage": "drive", "reason": drive_reason})
    if delta_status != "supported":
        missing_support.append({"stage": "predicted_delta", "reason": delta_reason})
    if record_status != "supported":
        missing_support.append({"stage": "final_record", "reason": record_reason})
    path_info["missing_support"] = missing_support
    return ExperimentalPrediction(
        status=status, reason=primary_reason,
        reasons=tuple(dict.fromkeys(reasons)), route=route,
        effective_gain=int(effective_gain), law=law,
        neutral_knees_status=nk_status, neutral_knees_reason=nk_reason,
        neutral_knees_dbfs=knees_vals, neutral_knees_bracket=nk_bracket,
        neutral_base_status=base_status, neutral_base_reason=base_reason,
        neutral_base_db=base_vals, neutral_base_bracket=base_bracket,
        drive_status=drive_status, drive_reason=drive_reason,
        requested_drive_db=requested_drive, decoded_drive_db=decoded_drive,
        drive_bracket=drive_bracket, drive_quantization=drive_quant,
        delta_status=delta_status, delta_reason=delta_reason,
        predicted_delta_db=predicted_delta, delta_asset_sha256=delta_asset_sha,
        delta_feature_vector=feature_vector, support_checks=support_checks,
        record_status=record_status, record_reason=record_reason,
        final_record_status=record_status, final_record_db=final_record,
        final_record_used_db=used_record, final_record_decoded_db=decoded_record,
        final_record_block_sha256=block_sha, record_composition=record_comp,
        support=path_info, production_fallback=not all_supported,
    )


def prediction_to_dict(prediction: ExperimentalPrediction) -> dict[str, Any]:
    return _jsonable(prediction)


__all__ = [
    "EXPERIMENTAL_SCHEMA",
    "EXPERIMENTAL_VERSION",
    "POLICY_ID",
    "OPERATING_PATH_VERSION",
    "SELECTION_GRID_DS",
    "FIXED_DEFINITION",
    "FIXED_AMP_VOLUME",
    "FIXED_RIG_VOLUME",
    "DS_SATURATION_START_E",
    "PILOT_MAX_E",
    "DELIVERY_MAX_E",
    "CELL_CLEAN",
    "UNIT_1408_0_EXPECTED",
    "ROUTE_INVARIANT_FINGERPRINTS",
    "ROUTE_CAB_BANK_DIGESTS",
    "ExperimentalIntegrityError",
    "SettingsValidation",
    "route_identity",
    "validated_asset_max_gain",
    "delivery_max_effective_gain",
    "OperatingPathKnot",
    "OperatingPath",
    "PathComponentPrediction",
    "RecordComposition",
    "ExperimentalPrediction",
    "DiagnosticComponentOverrides",
    "load_v1_calibration",
    "operating_invariant_fingerprint",
    "validate_operating_settings",
    "predict_path_component",
    "mapped_record_base",
    "compose_experimental_record",
    "predict_single_cell",
    "predict_single_cell_diagnostic",
    "prediction_to_dict",
]
