#!/usr/bin/env python3
"""Task 93A — immutable stage contracts for the one frequency-dependent converter.

This module is the frozen interface between Tasks 93B, 93C, 93D and 93E.  It is
deliberately self-contained (stdlib only, Python 3.10+) so each worker can copy
or import it without importing the legacy converter or any research module.

Stages
------
``RouteContract``            route decision + cabinet evidence
``ObservationsContract``     source observations + explicit validity masks
``OperatingPointContract``   effective gain E, linked Gain/DS controls, evidence
``DecodedDriveContract``     requested and decoded 0x11 drive (shipping codec)
``PredictedResponseContract`` neutral base + predicted driven-minus-neutral delta
``ProtectionsContract``      record/volume protection (26 dB policy vs 42 dB ceiling)
``OutcomeContract``          normal / warning / refusal with ordered warnings

Every contract is a frozen dataclass carrying ``stage`` and immutable tuples.
Warnings are a tuple in emission order; each warning has a stable ``code``,
``stage``, observed value or bins, applicable range, action and a plain-language
consequence.  Nothing here performs I/O, renders audio or depends on a stock
selection.

Integrity helpers
-----------------
``sha256_compact_json(values)`` is the canonical array digest used by the 92I
research archive (``json.dumps([float(v)...], separators=(",", ":"))``).
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from fractions import Fraction
from typing import Any

CONTRACT_VERSION = "93a-stage-contracts/1"
STAGES = (
    "route",
    "observations",
    "operating_point",
    "decoded_drive",
    "predicted_response",
    "protections",
    "verification",
    "outcome",
)
OUTCOMES = ("normal", "warning", "refused")

KNEE_BINS = tuple(range(2, 42))          # k2..k41 (40 calibrated frequencies)
KNEE_COUNT = len(KNEE_BINS)
TAPER_BINS = tuple(range(42, 48))
BIN_COUNT = 256
BIN_HZ = 44100.0 / 512.0

#: Fixed single-cell law constants (mirrors conversion.operating_point/asset v2; kept here
#: so contract validation does not import runtime modules).
LAW_VALIDATED_DOMAIN = (2000, 15000)
SHIFT_GAIN_REFERENCE = 12000
DS_BASE = 8192
DS_MAX = 16383
DS_NUMERATOR = 3072
DS_DENOMINATOR = 925
DS_SATURATION_START_E = 14467
FIXED_DEFINITION = 8192
FIXED_AMP_VOLUME = 7160
FIXED_RIG_VOLUME = 8192
SHIPPED_GATE_PLAYBACK = 10100
UNIT_1408_0_EXPECTED = 1
ROUTE_CONTROLS = {"C80": (1, 1, 1), "Direct": (1, 1, 0)}

C80_SHA256 = "99cb45d657e8f19fffb1789f9cd9b6a2efb5e9a4184e57ce54da6c89bd003109"
# Calibration-stimulus provenance, not a runtime pin on converted WAV bytes.
DI_SHA256 = "d263b0cf27f5795aeab99b78db1a458f10c1b252bb725e326caf647959bc1725"
PROBE_SHA256 = "3050f637abd871bfab26ce06bf1eabc73d80bf2838fb1ab1e70f25a3f0c10823"
TABLE_SHA256 = "dcd13a612095cd159262c3334a17e6962da892d0d3735474a9ef139c76551f71"
DENSE_V2_SHA256 = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"
DENSE_MEASUREMENT_PROTOCOL_SHA256 = (
    "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
)
DENSE_V2_PROTOCOL_SHA256 = DENSE_MEASUREMENT_PROTOCOL_SHA256

RECORD_CEILING_DB = 42.0
RUNTIME_VERIFICATION_SCOPE = (
    "structural_parameter_bank_readback_only_not_internal_dsp_clipping"
)
PROTECTION_PEAK_LIMIT_DB = 26.0
SHIPPING_UPPER_CAP_FREQUENCY_HZ = 11000.0
SHIPPING_UPPER_CAP_LIMIT_DB = 26.0
SHIPPING_UPPER_CAP_START_K = 128      # 128 * 44100 / 512 = 11025 Hz >= 11 kHz
LAB_CAP_LIMIT_DB = 25.5
LAB_CAP_FREQUENCY_HZ = 8000.0
AMP_UNITS_PER_DB = 700
RIG_VOLUME_UNITS_PER_12DB = 8192


class ContractError(ValueError):
    """A contract record is malformed or violates a frozen invariant."""


# --------------------------------------------------------------------------- helpers
def sha256_compact_json(values: Sequence[float]) -> str:
    """Canonical 92I-style curve digest: compact JSON array of floats."""
    return hashlib.sha256(
        json.dumps([float(v) for v in values], separators=(",", ":")).encode()
    ).hexdigest()


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return value == value.lower()


def _require_hex64(value: Any, label: str) -> str:
    if not _is_hex64(value):
        raise ContractError(f"{label} must be a lowercase 64-char sha256")
    return value


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ContractError(f"{label} must be finite")
    return out


def _plain_int(value: Any, label: str, *, minimum: int | None = None,
               maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{label} must be an integer")
    if minimum is not None and value < minimum:
        raise ContractError(f"{label} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ContractError(f"{label} must be <= {maximum}")
    return int(value)


def _vector(values: Any, length: int, label: str, *,
            allow_none: bool = False) -> tuple[float | None, ...] | tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ContractError(f"{label} must be a {length}-element sequence")
    if len(values) != length:
        raise ContractError(f"{label} must have exactly {length} entries")
    out: list[float | None] = []
    for index, value in enumerate(values):
        if value is None and allow_none:
            out.append(None)
        else:
            out.append(_finite_float(value, f"{label}[{index}]"))
    return tuple(out)  # type: ignore[return-value]


def _mask(values: Any, length: int, label: str) -> tuple[bool, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ContractError(f"{label} must be a {length}-element sequence")
    if len(values) != length:
        raise ContractError(f"{label} must have exactly {length} booleans")
    out = []
    for index, value in enumerate(values):
        if not isinstance(value, bool):
            raise ContractError(f"{label}[{index}] must be a bool")
        out.append(value)
    return tuple(out)


def _bin_tuple(values: Any, label: str, *, allowable: Iterable[int] = range(BIN_COUNT)
               ) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ContractError(f"{label} must be a sequence of bin indices")
    allowed = set(allowable)
    out: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"{label} entries must be integers")
        if value not in allowed:
            raise ContractError(f"{label} contains out-of-range bin {value}")
        out.append(int(value))
    if out != sorted(out) or len(set(out)) != len(out):
        raise ContractError(f"{label} must be sorted and unique")
    return tuple(out)


def _check_warning(warning: Warning, *, stage: str | None = None) -> None:
    if not isinstance(warning, Warning):
        raise ContractError("warnings must be Warning records")
    warning.validate()
    if stage is not None and warning.stage != stage:
        raise ContractError(
            f"warning {warning.code!r} is for stage {warning.stage!r}, expected {stage!r}"
        )


def _check_warnings(warnings: Any, *, stage: str | None = None) -> tuple[Warning, ...]:
    if isinstance(warnings, (str, bytes)) or not isinstance(warnings, (list, tuple)):
        raise ContractError("warnings must be an ordered sequence")
    out = tuple(warnings)
    for warning in out:
        _check_warning(warning, stage=stage)
    return out


def _require_nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{label} must be a non-empty string")
    return value


def _expected_law(effective_gain: int) -> tuple[int, int, bool, bool]:
    """Exact Task 85C C1 law: (ds, written_gain, ds_saturated, within_domain)."""
    E = int(effective_gain)
    shift_target = max(0, E - SHIFT_GAIN_REFERENCE)
    raw_ds = Fraction(shift_target * DS_NUMERATOR, DS_DENOMINATOR)
    half_up = int((raw_ds + Fraction(1, 2)) // 1)
    ds = min(DS_MAX, DS_BASE + half_up)
    actual = Fraction((ds - DS_BASE) * DS_DENOMINATOR, DS_NUMERATOR)
    residual = Fraction(E) - actual
    written = int((residual + Fraction(1, 2)) // 1)
    saturated = ds == DS_MAX
    within = LAW_VALIDATED_DOMAIN[0] <= E <= LAW_VALIDATED_DOMAIN[1]
    return ds, written, saturated, within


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
    return str(value)


def to_dict(record: Any) -> dict[str, Any]:
    """Canonical JSON-ready dict for any contract record."""
    if not is_dataclass(record):
        raise ContractError("to_dict expects a contract dataclass")
    out = _jsonable(record)
    assert isinstance(out, dict)
    return out


def to_json(record: Any, *, indent: int = 2) -> str:
    return json.dumps(to_dict(record), indent=indent, allow_nan=False) + "\n"


# --------------------------------------------------------------------------- warning
@dataclass(frozen=True, kw_only=True)
class ApplicableRange:
    """The validated/applicable range the warning is relative to."""

    description: str
    low: float | None = None
    high: float | None = None
    unit: str | None = None
    inclusive: bool = True

    def validate(self) -> None:
        _require_nonempty(self.description, "applicable_range.description")
        if self.low is not None:
            _finite_float(self.low, "applicable_range.low")
        if self.high is not None:
            _finite_float(self.high, "applicable_range.high")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ContractError("applicable_range.low must be <= high")
        if not isinstance(self.inclusive, bool):
            raise ContractError("applicable_range.inclusive must be a bool")


@dataclass(frozen=True, kw_only=True)
class Warning:
    """One ordered, structured warning (never a bare matching error string).

    * ``code``           stable identifier (snake_case)
    * ``stage``          one of STAGES
    * ``observed_value`` scalar observation, with unit when applicable
    * ``observed_bins``  bin indices the warning refers to; ``measured_bins`` and
                         ``inferred_bins`` are kept separate
    * ``applicable_range`` the calibrated/supported range used
    * ``action``         what the pipeline did (e.g. continue_with_estimate)
    * ``consequence``    plain-language effect on the delivered rig
    """

    code: str
    stage: str
    applicable_range: ApplicableRange
    action: str
    consequence: str
    observed_value: float | None = None
    observed_unit: str | None = None
    observed_bins: tuple[int, ...] = ()
    observed_bin_values: tuple[float | None, ...] = ()
    measured_bins: tuple[int, ...] = ()
    inferred_bins: tuple[int, ...] = ()
    details: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        _require_nonempty(self.code, "warning.code")
        if not all(c.islower() or c.isdigit() or c == "_" for c in self.code):
            raise ContractError(f"warning.code {self.code!r} must be snake_case")
        if self.stage not in STAGES:
            raise ContractError(f"warning.stage {self.stage!r} is not one of {STAGES}")
        if not isinstance(self.applicable_range, ApplicableRange):
            raise ContractError("warning.applicable_range must be an ApplicableRange")
        self.applicable_range.validate()
        _require_nonempty(self.action, "warning.action")
        _require_nonempty(self.consequence, "warning.consequence")
        if self.observed_value is not None:
            _finite_float(self.observed_value, "warning.observed_value")
        if self.observed_unit is not None and not isinstance(self.observed_unit, str):
            raise ContractError("warning.observed_unit must be a string or None")
        bins = _bin_tuple(self.observed_bins, "warning.observed_bins")
        if self.observed_bin_values:
            if len(self.observed_bin_values) != len(bins):
                raise ContractError(
                    "warning.observed_bin_values must align with observed_bins"
                )
            for index, value in enumerate(self.observed_bin_values):
                if value is not None:
                    _finite_float(value, f"warning.observed_bin_values[{index}]")
        measured = _bin_tuple(self.measured_bins, "warning.measured_bins")
        inferred = _bin_tuple(self.inferred_bins, "warning.inferred_bins")
        overlap = set(measured) & set(inferred)
        if overlap:
            raise ContractError(
                f"warning {self.code!r} measured_bins and inferred_bins overlap: "
                f"{sorted(overlap)}"
            )
        for pair in self.details:
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or not all(isinstance(x, str) for x in pair)):
                raise ContractError("warning.details must be (str, str) pairs")


# --------------------------------------------------------------------------- route
@dataclass(frozen=True, kw_only=True)
class RouteContract:
    """Resolved physical route and the evidence/precedence that produced it."""

    requested: str                       # auto | on | off | flat
    route: str                           # C80 | Direct
    effective_cab_mode: str              # on | off
    metadata_gear_type: str | None
    metadata_gain: float | None
    measured_class: str | None
    hf_ratio_db: float | None
    residual_db: float | None
    threshold_db: float | None
    override: str | None
    evidence_codes: tuple[str, ...]
    asset_name: str | None
    asset_sha256: str | None
    route_controls: tuple[int, int, int]
    cabinet_banks: tuple[str, str]
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="route", init=False)

    def validate(self) -> None:
        if self.stage != "route":
            raise ContractError("route contract stage must be 'route'")
        if self.route not in ROUTE_CONTROLS:
            raise ContractError("route must be 'C80' or 'Direct'")
        if self.requested not in ("auto", "on", "off", "flat"):
            raise ContractError("requested must be auto/on/off/flat")
        if self.effective_cab_mode not in ("on", "off"):
            raise ContractError("effective_cab_mode must be on/off")
        if tuple(self.route_controls) != ROUTE_CONTROLS[self.route]:
            raise ContractError("route_controls disagree with route")
        if not isinstance(self.evidence_codes, tuple) or not all(
                isinstance(c, str) and c for c in self.evidence_codes):
            raise ContractError("evidence_codes must be a tuple of non-empty strings")
        if not isinstance(self.cabinet_banks, tuple) or len(self.cabinet_banks) != 2:
            raise ContractError("cabinet_banks must be a 2-tuple")
        if self.route == "C80":
            if self.effective_cab_mode != "on":
                raise ContractError("C80 route requires effective_cab_mode 'on'")
            _require_hex64(self.asset_sha256, "route.asset_sha256")
            if self.asset_sha256 != C80_SHA256:
                raise ContractError("C80 route must carry the shipped C80 asset digest")
            _require_nonempty(self.asset_name, "route.asset_name")
        else:
            if self.effective_cab_mode != "off":
                raise ContractError("Direct route requires effective_cab_mode 'off'")
            if self.asset_name is not None or self.asset_sha256 is not None:
                raise ContractError("Direct route must not carry a cabinet asset")
        for label, value in (("metadata_gain", self.metadata_gain),
                             ("hf_ratio_db", self.hf_ratio_db),
                             ("residual_db", self.residual_db),
                             ("threshold_db", self.threshold_db)):
            if value is not None:
                _finite_float(value, f"route.{label}")
        _check_warnings(self.warnings, stage="route")


# --------------------------------------------------------------------------- observations
@dataclass(frozen=True, kw_only=True)
class RailObservation:
    railed: bool
    delta_db: float
    slope_db_per_db: float | None
    drop_db: float
    level_db: float | None
    threshold_db: float
    status: str                          # ok | warning | refused | skipped
    warning: str | None = None

    def validate(self) -> None:
        if not isinstance(self.railed, bool):
            raise ContractError("rail.railed must be a bool")
        _finite_float(self.delta_db, "rail.delta_db")
        if self.slope_db_per_db is not None:
            _finite_float(self.slope_db_per_db, "rail.slope_db_per_db")
        _finite_float(self.drop_db, "rail.drop_db")
        if self.level_db is not None:
            _finite_float(self.level_db, "rail.level_db")
        _finite_float(self.threshold_db, "rail.threshold_db")
        if self.status not in ("ok", "warning", "refused", "skipped"):
            raise ContractError("rail.status must be ok/warning/refused/skipped")


@dataclass(frozen=True, kw_only=True)
class ObservationsContract:
    """Source observations with explicit per-bin validity masks.

    States are preserved separately: a valid knee may be exactly ``0.0`` (status
    ``ok``/``valid``, valid_mask True); ``unavailable``/``invalid``/``error``/
    ``unsupported`` carry ``None`` and valid_mask False; absent/skipped points stay
    visible in ``knee_statuses``/``knee_reasons`` (never converted to zero).
    ``knee_measured_mask`` records attempt evidence, not validity: attempted but
    invalid probes are measured, while an explicitly skipped probe is not.
    """

    nam_sha256: str
    di_sha256: str
    probe_sha256: str
    nam_native_rate_hz: int
    kemper_rate_hz: int
    bin_hz: float
    protocol_digest: str
    retry_protocol_digests: tuple[str, ...]
    knee_bins: tuple[int, ...]
    knee_values_dbfs: tuple[float | None, ...]
    knee_statuses: tuple[str, ...]
    knee_reasons: tuple[str | None, ...]
    knee_valid_mask: tuple[bool, ...]
    knee_measured_mask: tuple[bool, ...]
    source_power_256_db: tuple[float, ...] | None = None
    h_nam_256_db: tuple[float | None, ...] | None = None
    rail: RailObservation | None = None
    swell_knee_dbfs: float | None = None
    clean_useful: bool | None = None
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="observations", init=False)

    def validate(self) -> None:
        if self.stage != "observations":
            raise ContractError("observations contract stage must be 'observations'")
        _require_hex64(self.nam_sha256, "observations.nam_sha256")
        _require_hex64(self.di_sha256, "observations.di_sha256")
        _require_hex64(self.probe_sha256, "observations.probe_sha256")
        # This is the digest of the actual input for provenance/cache identity.
        # A converted reference WAV need not have the calibration container's bytes.
        if self.probe_sha256 != PROBE_SHA256:
            raise ContractError("observations.probe_sha256 is not the shipped probe digest")
        _plain_int(self.nam_native_rate_hz, "nam_native_rate_hz", minimum=1)
        _plain_int(self.kemper_rate_hz, "kemper_rate_hz", minimum=1)
        _finite_float(self.bin_hz, "bin_hz")
        if abs(float(self.bin_hz) - BIN_HZ) > 1e-9:
            raise ContractError("bin_hz must be k*44100/512 grid (44100/512 Hz)")
        _require_hex64(self.protocol_digest, "protocol_digest")
        for digest in self.retry_protocol_digests:
            _require_hex64(digest, "retry_protocol_digest")
        if tuple(self.knee_bins) != KNEE_BINS:
            raise ContractError("knee_bins must be exactly k2..k41")
        values = self.knee_values_dbfs
        statuses = self.knee_statuses
        reasons = self.knee_reasons
        valid = _mask(self.knee_valid_mask, KNEE_COUNT, "knee_valid_mask")
        measured = _mask(self.knee_measured_mask, KNEE_COUNT, "knee_measured_mask")
        if len(values) != KNEE_COUNT:
            raise ContractError("knee_values_dbfs must have 40 entries")
        if len(statuses) != KNEE_COUNT or not all(isinstance(s, str) for s in statuses):
            raise ContractError("knee_statuses must be 40 strings")
        if len(reasons) != KNEE_COUNT or not all(r is None or isinstance(r, str) for r in reasons):
            raise ContractError("knee_reasons must be 40 strings or None")
        for i in range(KNEE_COUNT):
            value = values[i]
            ok_status = statuses[i] in ("ok", "valid")
            if statuses[i] == "skipped":
                if measured[i] or valid[i] or value is not None:
                    raise ContractError(
                        f"skipped probe {KNEE_BINS[i]} must be unmeasured, invalid and valueless")
            elif not measured[i]:
                raise ContractError(
                    f"unattempted probe {KNEE_BINS[i]} must use status='skipped'")
            if value is None:
                if valid[i]:
                    raise ContractError(f"valid_mask[{i}] true with no knee value")
            else:
                _finite_float(value, f"knee_values_dbfs[{i}]")
                if valid[i] != (ok_status and measured[i]):
                    raise ContractError(
                        f"valid_mask[{i}] inconsistent with status/measured mask"
                    )
            if valid[i] and not measured[i]:
                raise ContractError(f"valid_mask[{i}] true but measured_mask false")
        if self.source_power_256_db is not None:
            _vector(self.source_power_256_db, BIN_COUNT, "source_power_256_db")
        if self.h_nam_256_db is not None:
            _vector(self.h_nam_256_db, BIN_COUNT, "h_nam_256_db", allow_none=True)
        if self.rail is not None:
            if not isinstance(self.rail, RailObservation):
                raise ContractError("rail must be a RailObservation")
            self.rail.validate()
        if self.swell_knee_dbfs is not None:
            _finite_float(self.swell_knee_dbfs, "swell_knee_dbfs")
        if self.clean_useful is not None and not isinstance(self.clean_useful, bool):
            raise ContractError("clean_useful must be a bool or None")
        _check_warnings(self.warnings, stage="observations")

    @property
    def valid_bins(self) -> tuple[int, ...]:
        return tuple(k for k, ok in zip(KNEE_BINS, self.knee_valid_mask) if ok)

    @property
    def invalid_bins(self) -> tuple[int, ...]:
        return tuple(
            k for k, ok, status in zip(KNEE_BINS, self.knee_valid_mask, self.knee_statuses)
            if not ok and status not in ("skipped",)
        )

    @property
    def skipped_bins(self) -> tuple[int, ...]:
        return tuple(
            k for k, status in zip(KNEE_BINS, self.knee_statuses) if status == "skipped"
        )


# --------------------------------------------------------------------------- operating point
@dataclass(frozen=True, kw_only=True)
class OperatingPointContract:
    """Selected effective Gain E and the linked physical controls."""

    route: str
    effective_gain_E: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int
    route_controls: tuple[int, int, int]
    law_version: str
    evidence_tier: str                    # "complete" | "partial" | diagnostic label
    evidence_mask: tuple[bool, ...]      # 40 source-coordinate validity used for selection
    valid_bins: tuple[int, ...]
    inferred_bins: tuple[int, ...] = ()
    knots_used: tuple[int, ...] = ()
    bracket: tuple[int, int, float] | None = None
    rms_db: float | None = None
    max_abs_db: float | None = None
    tie_break: str = "round(RMS,12) asc, round(max_abs,12) asc, lower Gain asc"
    support_status: str = "supported"
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="operating_point", init=False)

    def validate(self) -> None:
        if self.stage != "operating_point":
            raise ContractError("operating_point contract stage mismatch")
        if self.route not in ROUTE_CONTROLS:
            raise ContractError("operating_point.route must be C80 or Direct")
        if tuple(self.route_controls) != ROUTE_CONTROLS[self.route]:
            raise ContractError("operating_point.route_controls disagree with route")
        E = _plain_int(self.effective_gain_E, "effective_gain_E", minimum=0)
        expected_ds, expected_gain, saturated, within = _expected_law(E)
        if not within:
            raise ContractError(f"effective_gain_E {E} outside validated law domain")
        if saturated or E >= DS_SATURATION_START_E:
            raise ContractError("effective_gain_E reaches DS saturation (delivery stop)")
        if _plain_int(self.ds, "ds", minimum=0, maximum=16383) != expected_ds:
            raise ContractError("ds disagrees with the frozen law for effective_gain_E")
        if _plain_int(self.written_gain, "written_gain", minimum=0, maximum=16383) != expected_gain:
            raise ContractError("written_gain disagrees with the frozen law")
        if self.definition != FIXED_DEFINITION:
            raise ContractError("definition must be 8192")
        if self.amp_volume != FIXED_AMP_VOLUME:
            raise ContractError("amp_volume must be 7160 (clean parent)")
        if self.rig_volume != FIXED_RIG_VOLUME:
            raise ContractError("rig_volume must be 8192 (clean parent)")
        if self.gate != SHIPPED_GATE_PLAYBACK:
            raise ContractError("gate must be 10100 (shipped playback gate)")
        if self.unit_1408_0 != UNIT_1408_0_EXPECTED:
            raise ContractError("unit_1408_0 must be 1")
        _require_nonempty(self.law_version, "law_version")
        _require_nonempty(self.evidence_tier, "evidence_tier")
        mask = _mask(self.evidence_mask, KNEE_COUNT, "evidence_mask")
        valid = _bin_tuple(self.valid_bins, "valid_bins", allowable=KNEE_BINS)
        inferred = _bin_tuple(self.inferred_bins, "inferred_bins", allowable=KNEE_BINS)
        if any(mask[k - KNEE_BINS[0]] != (k in valid) for k in KNEE_BINS):
            raise ContractError("evidence_mask disagrees with valid_bins")
        if set(valid) & set(inferred):
            raise ContractError("valid_bins and inferred_bins must be disjoint")
        knots = tuple(_plain_int(k, "knots_used entry", minimum=0) for k in self.knots_used)
        if knots != tuple(sorted(set(knots))) or not knots:
            raise ContractError("knots_used must be non-empty, sorted and unique")
        if self.bracket is not None:
            if len(self.bracket) != 3:
                raise ContractError("bracket must be (low, high, weight)")
            low, high, weight = self.bracket
            _plain_int(low, "bracket.low", minimum=0)
            _plain_int(high, "bracket.high", minimum=0)
            if low > high:
                raise ContractError("bracket low > high")
            _finite_float(weight, "bracket.weight")
            if not 0.0 <= float(weight) <= 1.0:
                raise ContractError("bracket.weight must be in [0, 1]")
        for label, value in (("rms_db", self.rms_db), ("max_abs_db", self.max_abs_db)):
            if value is not None:
                _finite_float(value, label)
        _require_nonempty(self.tie_break, "tie_break")
        _require_nonempty(self.support_status, "support_status")
        _check_warnings(self.warnings, stage="operating_point")


# --------------------------------------------------------------------------- decoded drive
@dataclass(frozen=True, kw_only=True)
class DecodedDriveContract:
    """Requested and shipping-codec-decoded 0x11 drive for one operating point.

    ``requested_256_db`` is always the physical requested drive (or the preserved
    desired breakup curve).  A broad-drive projection/mixture is never written back
    as the requested drive; ``projection_written_back_as_requested`` must be False.
    """

    route: str
    effective_gain_E: int
    requested_256_db: tuple[float, ...]
    decoded_256_db: tuple[float, ...]
    requested_sha256: str
    decoded_sha256: str
    block_sha256: str
    valid_mask: tuple[bool, ...]          # 40 knee-bin evidence mask
    measured_bins: tuple[int, ...]
    inferred_bins: tuple[int, ...]
    quant_rms_db_vs_request: float | None
    max_request_decode_error_db: float | None
    knee_bins: tuple[int, ...] = KNEE_BINS
    taper_bins: tuple[int, ...] = TAPER_BINS
    codec: str = "shipping_0x11_codec"
    projection_written_back_as_requested: bool = False
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="decoded_drive", init=False)

    def validate(self) -> None:
        if self.stage != "decoded_drive":
            raise ContractError("decoded_drive contract stage mismatch")
        if self.route not in ROUTE_CONTROLS:
            raise ContractError("decoded_drive.route must be C80 or Direct")
        E = _plain_int(self.effective_gain_E, "effective_gain_E", minimum=0)
        _expected_law(E)
        requested = _vector(self.requested_256_db, BIN_COUNT, "requested_256_db")
        decoded = _vector(self.decoded_256_db, BIN_COUNT, "decoded_256_db")
        assert requested is not None and decoded is not None
        for k in (0, 1) + tuple(range(48, BIN_COUNT)):
            if abs(float(requested[k])) > 1e-12:
                raise ContractError(f"requested_256_db[{k}] must be stock zero")
            if abs(float(decoded[k])) > 1e-9:
                raise ContractError(f"decoded_256_db[{k}] must be stock zero")
        _require_hex64(self.requested_sha256, "requested_sha256")
        _require_hex64(self.decoded_sha256, "decoded_sha256")
        _require_hex64(self.block_sha256, "block_sha256")
        if self.requested_sha256 != sha256_compact_json(requested):
            raise ContractError("requested_sha256 does not match requested_256_db")
        if self.decoded_sha256 != sha256_compact_json(decoded):
            raise ContractError("decoded_sha256 does not match decoded_256_db")
        if tuple(self.knee_bins) != KNEE_BINS or tuple(self.taper_bins) != TAPER_BINS:
            raise ContractError("knee_bins/taper_bins must be the frozen grid ranges")
        _mask(self.valid_mask, KNEE_COUNT, "valid_mask")
        measured = _bin_tuple(self.measured_bins, "measured_bins", allowable=KNEE_BINS)
        inferred = _bin_tuple(self.inferred_bins, "inferred_bins", allowable=KNEE_BINS)
        if set(measured) & set(inferred):
            raise ContractError("measured_bins and inferred_bins must be disjoint")
        if self.quant_rms_db_vs_request is not None:
            _finite_float(self.quant_rms_db_vs_request, "quant_rms_db_vs_request")
        if self.max_request_decode_error_db is not None:
            _finite_float(self.max_request_decode_error_db, "max_request_decode_error_db")
        if not isinstance(self.projection_written_back_as_requested, bool):
            raise ContractError("projection_written_back_as_requested must be a bool")
        if self.projection_written_back_as_requested:
            raise ContractError(
                "a projection mixture may never be written back as the requested drive"
            )
        _require_nonempty(self.codec, "codec")
        _check_warnings(self.warnings, stage="decoded_drive")


# --------------------------------------------------------------------------- predicted response
@dataclass(frozen=True, kw_only=True)
class MixWeight:
    """One nonnegative mixture weight over broad-drive calibration examples."""

    example_id: str
    weight: float

    def validate(self) -> None:
        _require_nonempty(self.example_id, "example_id")
        _finite_float(self.weight, "weight")
        if self.weight < 0.0:
            raise ContractError("mixture weights must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class PredictedResponseContract:
    """Neutral base + predicted driven-minus-neutral delta (same physical route).

    Requested and evaluated coordinates are kept separately: an out-of-domain
    request evaluated at the nearest valid same-route calibration boundary keeps
    the requested route/E intact and sets ``out_of_domain=True``.  A missing
    calibration asset/file is distinct from an out-of-domain request.
    """

    status: str                           # supported | out_of_domain_boundary_evaluation |
                                          # missing_calibration | unsupported
    requested_route: str
    requested_effective_gain_E: int
    evaluated_route: str
    evaluated_effective_gain_E: int
    out_of_domain: bool
    missing_calibration: bool
    neutral_base_256_db: tuple[float, ...] | None
    predicted_delta_256_db: tuple[float, ...] | None
    predicted_response_256_db: tuple[float, ...] | None
    base_sha256: str | None
    delta_sha256: str | None
    response_sha256: str | None
    asset_sha256: str | None
    protocol_sha256: str
    asset_version: str
    knots_used: tuple[int, ...]
    bracket: tuple[int, int, float] | None
    mixture_weights: tuple[MixWeight, ...]
    mixture_weight_sum: float | None
    residual_peak_db: float | None
    residual_rms_db: float | None
    central_slopes_applied: bool
    support_ok: bool
    support_reason: str | None
    first_failing_coordinate: int | None
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="predicted_response", init=False)

    def validate(self) -> None:
        if self.stage != "predicted_response":
            raise ContractError("predicted_response contract stage mismatch")
        if self.status not in (
            "supported", "out_of_domain_boundary_evaluation",
            "missing_calibration", "unsupported",
        ):
            raise ContractError(f"unsupported predicted_response status {self.status!r}")
        for label, value in (("requested_route", self.requested_route),
                             ("evaluated_route", self.evaluated_route)):
            if value not in ROUTE_CONTROLS:
                raise ContractError(f"{label} must be C80 or Direct")
        _plain_int(self.requested_effective_gain_E,
                   "requested_effective_gain_E", minimum=0)
        _plain_int(self.evaluated_effective_gain_E,
                   "evaluated_effective_gain_E", minimum=0)
        if not isinstance(self.out_of_domain, bool) or not isinstance(self.missing_calibration, bool):
            raise ContractError("out_of_domain/missing_calibration must be bool")
        if self.status == "missing_calibration":
            if not self.missing_calibration:
                raise ContractError("missing_calibration status requires missing_calibration=True")
            if self.asset_sha256 is not None:
                raise ContractError("missing calibration must not carry an asset digest")
        if self.missing_calibration and self.asset_sha256 is not None:
            raise ContractError("missing calibration must not carry an asset digest")
        if self.status == "supported" and (self.out_of_domain or self.missing_calibration):
            raise ContractError("supported status cannot be out_of_domain/missing_calibration")
        if self.status == "out_of_domain_boundary_evaluation" and (
                not self.out_of_domain or self.missing_calibration):
            raise ContractError("boundary evaluation status requires out_of_domain=True")
        if self.requested_route != self.evaluated_route:
            raise ContractError("evaluation must stay on the requested physical route")
        _require_hex64(self.protocol_sha256, "protocol_sha256")
        _require_nonempty(self.asset_version, "asset_version")
        if self.asset_sha256 is not None:
            _require_hex64(self.asset_sha256, "asset_sha256")
        vectors_present = (
            self.neutral_base_256_db is not None
            and self.predicted_delta_256_db is not None
            and self.predicted_response_256_db is not None
        )
        if (self.status in ("supported", "out_of_domain_boundary_evaluation")
                and not vectors_present):
            raise ContractError("supported prediction requires all three 256-bin arrays")
        if vectors_present:
            base = _vector(self.neutral_base_256_db, BIN_COUNT, "neutral_base_256_db")
            delta = _vector(self.predicted_delta_256_db, BIN_COUNT, "predicted_delta_256_db")
            resp = _vector(self.predicted_response_256_db, BIN_COUNT, "predicted_response_256_db")
            assert base is not None and delta is not None and resp is not None
            if abs(float(base[0])) > 1e-12 or abs(float(delta[0])) > 1e-12 \
                    or abs(float(resp[0])) > 1e-12:
                raise ContractError("prediction bin 0 must be 0 dB")
            for k in range(BIN_COUNT):
                if abs(float(base[k]) + float(delta[k]) - float(resp[k])) > 1e-7:
                    raise ContractError(
                        f"predicted_response_256_db[{k}] != neutral_base + predicted_delta"
                    )
            for label, digest, values in (
                ("base_sha256", self.base_sha256, base),
                ("delta_sha256", self.delta_sha256, delta),
                ("response_sha256", self.response_sha256, resp),
            ):
                _require_hex64(digest, label)
                if digest != sha256_compact_json(values):
                    raise ContractError(f"{label} does not match its array")
        else:
            if any(d is not None for d in (self.base_sha256, self.delta_sha256,
                                           self.response_sha256)):
                raise ContractError("absent prediction arrays must not carry curve hashes")
        knots = tuple(_plain_int(k, "knots_used entry", minimum=0) for k in self.knots_used)
        if knots != tuple(sorted(set(knots))):
            raise ContractError("knots_used must be sorted and unique")
        if self.bracket is not None:
            if len(self.bracket) != 3:
                raise ContractError("bracket must be (low, high, weight)")
            low, high, weight = self.bracket
            _plain_int(low, "bracket.low", minimum=0)
            _plain_int(high, "bracket.high", minimum=0)
            _finite_float(weight, "bracket.weight")
            if low > high or not 0.0 <= float(weight) <= 1.0:
                raise ContractError("bracket is invalid")
        weights = tuple(self.mixture_weights)
        for weight in weights:
            if not isinstance(weight, MixWeight):
                raise ContractError("mixture_weights must contain MixWeight records")
            weight.validate()
        declared = self.mixture_weight_sum
        if weights:
            if declared is None:
                raise ContractError("mixture_weight_sum is required when weights exist")
            _finite_float(declared, "mixture_weight_sum")
            if abs(sum(w.weight for w in weights) - declared) > 1e-9:
                raise ContractError("mixture_weight_sum disagrees with mixture_weights")
            if abs(declared - 1.0) > 1e-6:
                raise ContractError("mixture weights must sum to one")
        elif declared is not None:
            _finite_float(declared, "mixture_weight_sum")
        for label, value in (("residual_peak_db", self.residual_peak_db),
                             ("residual_rms_db", self.residual_rms_db)):
            if value is not None:
                _finite_float(value, label)
        if not isinstance(self.central_slopes_applied, bool):
            raise ContractError("central_slopes_applied must be a bool")
        if not isinstance(self.support_ok, bool):
            raise ContractError("support_ok must be a bool")
        if self.first_failing_coordinate is not None:
            _plain_int(self.first_failing_coordinate, "first_failing_coordinate",
                       minimum=0, maximum=BIN_COUNT - 1)
        if not self.support_ok and self.status == "supported":
            raise ContractError("supported prediction cannot have support_ok=False")
        _check_warnings(self.warnings, stage="predicted_response")


# --------------------------------------------------------------------------- protections
@dataclass(frozen=True, kw_only=True)
class ProtectionEdit:
    k: int
    hz: float
    before: float
    after: float
    rule: str

    def validate(self) -> None:
        _plain_int(self.k, "edit.k", minimum=1, maximum=BIN_COUNT - 1)
        _finite_float(self.hz, "edit.hz")
        if abs(float(self.hz) - self.k * BIN_HZ) > 1e-6:
            raise ContractError("edit.hz must equal k*44100/512")
        _finite_float(self.before, "edit.before")
        _finite_float(self.after, "edit.after")
        _require_nonempty(self.rule, "edit.rule")


@dataclass(frozen=True, kw_only=True)
class VolumeEdit:
    unit: int
    index: int
    before: int
    requested: int
    after: int
    rule: str
    saturated: bool = False

    def validate(self) -> None:
        _plain_int(self.unit, "volume.unit", minimum=0)
        _plain_int(self.index, "volume.index", minimum=0)
        for label, value in (("before", self.before), ("requested", self.requested),
                             ("after", self.after)):
            _plain_int(value, f"volume.{label}", minimum=0, maximum=16383)
        _require_nonempty(self.rule, "volume.rule")
        if not isinstance(self.saturated, bool):
            raise ContractError("volume.saturated must be a bool")
        if self.saturated != (self.after != self.requested):
            raise ContractError("volume.saturated disagrees with requested/after")


@dataclass(frozen=True, kw_only=True)
class ProtectionsContract:
    """Record/volume protections: 26 dB candidate policy, 42 dB ceiling, caps.

    The 26 dB protection limit (candidate peak) and the 42 dB representation
    ceiling are separate policies and reported separately.  The standard shipped
    upper-band cap applies from k128 (>=11 kHz) to 26 dB; the lab >8 kHz 25.5 dB
    cap is never shipping protection.
    """

    status: str                           # supported | refused
    route: str
    record_ceiling_db: float
    protection_peak_limit_db: float
    requested_curve_256_db: tuple[float, ...] | None
    used_curve_256_db: tuple[float, ...] | None
    decoded_curve_256_db: tuple[float, ...] | None
    requested_sha256: str | None
    used_sha256: str | None
    decoded_sha256: str | None
    requested_peak_db: float | None
    requested_max_non_dc_db: float | None
    requested_safe: bool
    used_safe: bool | None
    decoded_safe: bool | None
    shipping_protection_compliant: bool | None
    shipping_upper_cap_applied: bool
    lab_only_upper_cap: bool
    edits: tuple[ProtectionEdit, ...]
    volume_edits: tuple[VolumeEdit, ...]
    range_fit_applied: bool = False
    warnings: tuple[Warning, ...] = ()
    reason: str | None = None
    stage: str = field(default="protections", init=False)

    def validate(self) -> None:
        if self.stage != "protections":
            raise ContractError("protections contract stage mismatch")
        if self.status not in ("supported", "refused"):
            raise ContractError("protections.status must be supported/refused")
        if self.route not in ROUTE_CONTROLS:
            raise ContractError("protections.route must be C80 or Direct")
        if float(self.record_ceiling_db) != RECORD_CEILING_DB:
            raise ContractError("record_ceiling_db must be 42.0")
        if float(self.protection_peak_limit_db) != PROTECTION_PEAK_LIMIT_DB:
            raise ContractError("protection_peak_limit_db must be 26.0")
        for label, value in (("requested_peak_db", self.requested_peak_db),
                             ("requested_max_non_dc_db", self.requested_max_non_dc_db)):
            if value is not None:
                _finite_float(value, label)
        for label, flag in (("requested_safe", self.requested_safe),
                            ("shipping_upper_cap_applied", self.shipping_upper_cap_applied),
                            ("lab_only_upper_cap", self.lab_only_upper_cap),
                            ("range_fit_applied", self.range_fit_applied)):
            if not isinstance(flag, bool):
                raise ContractError(f"{label} must be a bool")
        for label, flag in (("used_safe", self.used_safe),
                            ("decoded_safe", self.decoded_safe),
                            ("shipping_protection_compliant",
                             self.shipping_protection_compliant)):
            if flag is not None and not isinstance(flag, bool):
                raise ContractError(f"{label} must be a bool or None")
        curves = {
            "requested": (self.requested_curve_256_db, self.requested_sha256),
            "used": (self.used_curve_256_db, self.used_sha256),
            "decoded": (self.decoded_curve_256_db, self.decoded_sha256),
        }
        for label, (curve, digest) in curves.items():
            if curve is None:
                if digest is not None:
                    raise ContractError(f"{label}_sha256 present without curve")
                continue
            values = _vector(curve, BIN_COUNT, f"{label}_curve_256_db")
            assert values is not None
            _require_hex64(digest, f"{label}_sha256")
            if digest != sha256_compact_json(values):
                raise ContractError(f"{label}_sha256 does not match its curve")
        edits = tuple(self.edits)
        for edit in edits:
            if not isinstance(edit, ProtectionEdit):
                raise ContractError("edits must contain ProtectionEdit records")
            edit.validate()
            if edit.after > edit.before:
                raise ContractError("protection edits may only attenuate")
        if self.shipping_upper_cap_applied and not self.edits:
            raise ContractError("shipping cap applied but no edit recorded")
        for edit in edits:
            if edit.rule.startswith("shipping_upper_band_cap"):
                if edit.k < SHIPPING_UPPER_CAP_START_K:
                    raise ContractError("shipping upper cap edit below k128 (11 kHz)")
                if edit.after > SHIPPING_UPPER_CAP_LIMIT_DB + 1e-9:
                    raise ContractError("shipping upper cap edit exceeds 26 dB")
        if self.lab_only_upper_cap and self.shipping_protection_compliant:
            raise ContractError("lab cap is never shipping-protection compliant")
        if self.shipping_protection_compliant and self.decoded_safe is not True:
            raise ContractError("shipping compliance requires decoded_safe=True")
        if self.requested_max_non_dc_db is not None \
                and self.requested_max_non_dc_db > RECORD_CEILING_DB + 1e-9 \
                and self.status == "supported":
            raise ContractError("supported record exceeds the 42 dB representation ceiling")
        for edit in self.volume_edits:
            if not isinstance(edit, VolumeEdit):
                raise ContractError("volume_edits must contain VolumeEdit records")
            edit.validate()
        _check_warnings(self.warnings, stage="protections")


# --------------------------------------------------------------------------- outcome
@dataclass(frozen=True, kw_only=True)
class RefusalReason:
    code: str
    stage: str
    reason: str                            # plain-language specific cause
    observed_value: float | None = None
    observed_unit: str | None = None
    observed_bins: tuple[int, ...] = ()
    applicable_range: ApplicableRange | None = None

    def validate(self) -> None:
        _require_nonempty(self.code, "refusal.code")
        if not all(c.islower() or c.isdigit() or c == "_" for c in self.code):
            raise ContractError("refusal.code must be snake_case")
        if self.stage not in STAGES:
            raise ContractError(f"refusal.stage {self.stage!r} is not one of STAGES")
        _require_nonempty(self.reason, "refusal.reason")
        if self.observed_value is not None:
            _finite_float(self.observed_value, "refusal.observed_value")
        _bin_tuple(self.observed_bins, "refusal.observed_bins")
        if self.applicable_range is not None:
            if not isinstance(self.applicable_range, ApplicableRange):
                raise ContractError("refusal.applicable_range must be ApplicableRange")
            self.applicable_range.validate()


@dataclass(frozen=True, kw_only=True)
class OutcomeContract:
    """Terminal outcome: normal, warning (success + warnings) or refusal."""

    status: str                           # normal | warning | refused
    warnings: tuple[Warning, ...]
    refusal: RefusalReason | None = None
    route: str | None = None
    output_path: str | None = None
    output_sha256: str | None = None
    verification_ok: bool | None = None
    report_schema: str = "nam2krig.outcome/1"
    contract_version: str = CONTRACT_VERSION
    reason: str | None = None
    stage: str = field(default="outcome", init=False)

    def validate(self) -> None:
        if self.stage != "outcome":
            raise ContractError("outcome contract stage mismatch")
        if self.status not in OUTCOMES:
            raise ContractError(f"outcome.status must be one of {OUTCOMES}")
        warnings = _check_warnings(self.warnings)
        if self.status == "normal":
            if warnings:
                raise ContractError("normal outcome must not carry warnings")
            if self.refusal is not None:
                raise ContractError("normal outcome must not carry a refusal")
        elif self.status == "warning":
            if not warnings:
                raise ContractError("warning outcome requires at least one warning")
            if self.refusal is not None:
                raise ContractError("warning outcome must not carry a refusal")
        else:
            if self.refusal is None:
                raise ContractError("refused outcome requires a refusal reason")
            if not isinstance(self.refusal, RefusalReason):
                raise ContractError("outcome.refusal must be a RefusalReason")
            self.refusal.validate()
            if self.output_path is not None or self.output_sha256 is not None:
                raise ContractError("refused outcome must not publish a new rig")
        if self.route is not None and self.route not in ROUTE_CONTROLS:
            raise ContractError("outcome.route must be C80/Direct or None")
        if self.output_sha256 is not None:
            _require_hex64(self.output_sha256, "outcome.output_sha256")
        if self.verification_ok is not None and not isinstance(self.verification_ok, bool):
            raise ContractError("outcome.verification_ok must be a bool or None")
        _require_nonempty(self.report_schema, "report_schema")
        if self.contract_version != CONTRACT_VERSION:
            raise ContractError("unexpected contract_version")


CONTRACT_TYPES = (
    RouteContract,
    ObservationsContract,
    OperatingPointContract,
    DecodedDriveContract,
    PredictedResponseContract,
    ProtectionsContract,
    OutcomeContract,
)


def _range_from_dict(data: Mapping[str, Any]) -> ApplicableRange:
    return ApplicableRange(**dict(data))


def _warning_from_dict(data: Mapping[str, Any]) -> Warning:
    d = dict(data)
    d["applicable_range"] = _range_from_dict(d["applicable_range"])
    for name in ("observed_bins", "observed_bin_values", "measured_bins", "inferred_bins"):
        d[name] = tuple(d.get(name, ()))
    d["details"] = tuple(tuple(x) for x in d.get("details", ()))
    return Warning(**d)


def contract_from_dict(data: Mapping[str, Any]) -> Any:
    """Build a typed contract record from canonical JSON (to_dict output)."""
    if not isinstance(data, Mapping):
        raise ContractError("contract_from_dict expects a mapping")
    stage = data.get("stage")
    d = dict(data)
    d.pop("stage", None)
    if stage == "route":
        d["evidence_codes"] = tuple(d.get("evidence_codes", ()))
        d["route_controls"] = tuple(d.get("route_controls", ()))
        d["cabinet_banks"] = tuple(d.get("cabinet_banks", ()))
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = RouteContract(**d)
    elif stage == "observations":
        for name in ("retry_protocol_digests", "knee_bins", "knee_values_dbfs",
                     "knee_statuses", "knee_reasons", "knee_valid_mask",
                     "knee_measured_mask", "source_power_256_db", "h_nam_256_db"):
            if d.get(name) is not None:
                d[name] = tuple(d[name])
        if d.get("rail") is not None:
            d["rail"] = RailObservation(**dict(d["rail"]))
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = ObservationsContract(**d)
    elif stage == "operating_point":
        for name in ("route_controls", "evidence_mask", "valid_bins",
                     "inferred_bins", "knots_used"):
            d[name] = tuple(d.get(name, ()))
        if d.get("bracket") is not None:
            d["bracket"] = tuple(d["bracket"])
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = OperatingPointContract(**d)
    elif stage == "decoded_drive":
        for name in ("requested_256_db", "decoded_256_db", "valid_mask",
                     "measured_bins", "inferred_bins", "knee_bins", "taper_bins"):
            d[name] = tuple(d[name])
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = DecodedDriveContract(**d)
    elif stage == "predicted_response":
        for name in ("neutral_base_256_db", "predicted_delta_256_db",
                     "predicted_response_256_db"):
            if d.get(name) is not None:
                d[name] = tuple(d[name])
        d["knots_used"] = tuple(d.get("knots_used", ()))
        if d.get("bracket") is not None:
            d["bracket"] = tuple(d["bracket"])
        d["mixture_weights"] = tuple(MixWeight(**dict(w))
                                     for w in d.get("mixture_weights", ()))
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = PredictedResponseContract(**d)
    elif stage == "protections":
        for name in ("requested_curve_256_db", "used_curve_256_db",
                     "decoded_curve_256_db"):
            if d.get(name) is not None:
                d[name] = tuple(d[name])
        d["edits"] = tuple(ProtectionEdit(**dict(e)) for e in d.get("edits", ()))
        d["volume_edits"] = tuple(VolumeEdit(**dict(e))
                                  for e in d.get("volume_edits", ()))
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        out = ProtectionsContract(**d)
    elif stage == "outcome":
        d["warnings"] = tuple(_warning_from_dict(w) for w in d.get("warnings", ()))
        if d.get("refusal") is not None:
            r = dict(d["refusal"])
            r["observed_bins"] = tuple(r.get("observed_bins", ()))
            if r.get("applicable_range") is not None:
                r["applicable_range"] = _range_from_dict(r["applicable_range"])
            d["refusal"] = RefusalReason(**r)
        out = OutcomeContract(**d)
    else:
        raise ContractError(f"unknown contract stage {stage!r}")
    out.validate()
    return out


def validate_contract(record: Any) -> Any:
    """Validate any concrete stage contract and return it unchanged."""
    if not isinstance(record, CONTRACT_TYPES) and not isinstance(record, Warning):
        raise ContractError(f"not a stage contract: {type(record).__name__}")
    record.validate()
    return record


def validate_warnings_in_order(warnings: Sequence[Warning]) -> tuple[Warning, ...]:
    out = tuple(warnings)
    for warning in out:
        if not isinstance(warning, Warning):
            raise ContractError("warnings must be Warning records")
        warning.validate()
    return out


__all__ = [
    "CONTRACT_VERSION", "STAGES", "OUTCOMES", "KNEE_BINS", "KNEE_COUNT",
    "TAPER_BINS", "BIN_COUNT", "BIN_HZ", "LAW_VALIDATED_DOMAIN",
    "SHIFT_GAIN_REFERENCE", "DS_BASE", "DS_MAX", "DS_SATURATION_START_E",
    "FIXED_DEFINITION", "FIXED_AMP_VOLUME", "FIXED_RIG_VOLUME",
    "SHIPPED_GATE_PLAYBACK", "UNIT_1408_0_EXPECTED", "ROUTE_CONTROLS",
    "RUNTIME_VERIFICATION_SCOPE",
    "C80_SHA256", "DI_SHA256", "PROBE_SHA256", "TABLE_SHA256",
    "DENSE_V2_SHA256", "DENSE_MEASUREMENT_PROTOCOL_SHA256",
    "DENSE_V2_PROTOCOL_SHA256", "RECORD_CEILING_DB", "PROTECTION_PEAK_LIMIT_DB",
    "SHIPPING_UPPER_CAP_FREQUENCY_HZ", "SHIPPING_UPPER_CAP_LIMIT_DB",
    "SHIPPING_UPPER_CAP_START_K", "LAB_CAP_LIMIT_DB", "LAB_CAP_FREQUENCY_HZ",
    "AMP_UNITS_PER_DB", "RIG_VOLUME_UNITS_PER_12DB", "ContractError",
    "sha256_compact_json", "to_dict", "to_json", "ApplicableRange", "Warning",
    "RouteContract", "RailObservation", "ObservationsContract",
    "OperatingPointContract", "DecodedDriveContract", "MixWeight",
    "PredictedResponseContract", "ProtectionEdit", "VolumeEdit",
    "ProtectionsContract", "RefusalReason", "OutcomeContract",
    "CONTRACT_TYPES", "contract_from_dict", "validate_contract",
    "validate_warnings_in_order",
]
