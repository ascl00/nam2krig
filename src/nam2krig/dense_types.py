#!/usr/bin/env python3
"""Shared frozen records and constants for the automatic dense-drive path (task 72).

This module is the single ownership point for the task-72 numeric contracts.  It
contains no I/O and performs no work on import.  The pure predictor/loader lives
in :mod:`nam2krig.dense_prediction`; the private research tree and native
renderer are never imported here.

Conventions
-----------
* KRIG frequency-bin grid: ``k * 44100 / 512`` Hz (exactly), ``k = 0..255``.
* The dense drive law uses the 40 measured knee bins ``k = 2..41`` inclusive
  and a deterministic half-cosine continuation on bins ``42..47``.
* All arrays are in ascending bin order.  Numeric contracts use immutable
  tuples; array-valued fields are never mutable lists.
* dB values are unrounded floats until the existing encoder consumes them.

Integrity failures and ordinary unsupported outcomes are deliberately
different types: malformed/corrupt assets or invalid internal shapes raise a
:class:`DenseIntegrityError` (or its :class:`DenseCalibrationError` subclass),
while incompatible settings, unsupported gain brackets and out-of-support
drives are returned as typed records with ``status="unsupported"``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------- frozen constants
SCHEMA = "nam2krig.dense.v1"
ASSET_VERSION = "dense-drive-v1"

BINARY_RATE_HZ = 44100
NAM_RATE_HZ = 48000
BIN_COUNT = 256
BIN_HZ = BINARY_RATE_HZ / 512.0

KNEE_BINS = tuple(range(2, 42))
KNEE_COUNT = len(KNEE_BINS)  # 40
TAPER_BINS = tuple(range(42, 48))
TAPER_SPAN = 7
FEATURE_SCALE_DB = 12.0
FEATURE_COUNT = 119
SUPPORT_TOLERANCE_DB = 1e-9

# Exact shipped-asset digest pins.  The C80 digest is the shipped generated
# first-party preset file (the same digest the calibration table records in
# ``asset.sha256``).  They are validated by the loader; unknown digests are an
# integrity failure rather than a silent fallback.
TABLE_SHA256 = "dcd13a612095cd159262c3334a17e6962da892d0d3735474a9ef139c76551f71"
C80_SHA256 = "99cb45d657e8f19fffb1789f9cd9b6a2efb5e9a4184e57ce54da6c89bd003109"
DI_SHA256 = "d263b0cf27f5795aeab99b78db1a458f10c1b252bb725e326caf647959bc1725"

#: A valid measured knee status.  ``"ok"`` is the frozen 69A/72B vocabulary;
#: ``"valid"`` is accepted as an equivalent explicit spelling.
VALID_KNEE_STATUSES = frozenset({"ok", "valid"})

#: The only calibrated cell names the schema accepts.  The two cells have
#: distinct invariant settings fingerprints even at the shared Gain 8000.
ALLOWED_CELLS = ("clean", "high")


class DenseIntegrityError(ValueError):
    """An internal shape, type, finiteness or calibration-integrity failure.

    These are errors ("invalid internal shapes" in the design), never ordinary
    fallback outcomes.  Callers must not catch this as ``unsupported``.
    """


class DenseCalibrationError(DenseIntegrityError):
    """The dense calibration asset is missing, malformed, non-canonical or corrupt."""


# --------------------------------------------------------------------------- feature grid
def dense_feature_order() -> tuple[str, ...]:
    """Return the exact ordered 119 dense-regression feature labels.

    For decoded bins ``d[2..41]`` and ``u = d / 12`` the three ordered groups
    are ``u[2..41]`` (40), ``u[2..41]^2`` (40), and the 39 adjacent products
    ``u[k] * u[k + 1]`` for ``k = 2..40``.  There is no intercept.
    """
    linear = tuple(f"u[{k}]" for k in KNEE_BINS)
    squared = tuple(f"u[{k}]^2" for k in KNEE_BINS)
    adjacent = tuple(f"u[{k}]*u[{k + 1}]" for k in KNEE_BINS[:-1])
    return linear + squared + adjacent


FEATURE_ORDER = dense_feature_order()


# --------------------------------------------------------------------------- records
@dataclass(frozen=True, kw_only=True)
class DenseSettings:
    """Invariant effective settings for one cell and linked integer Gain.

    ``neutral_settings_fingerprint`` is a digest of the DSP-relevant invariant
    parameters and the two cab banks (``0x31``/``0x41``); it excludes mutable
    metadata, the record bank, the drive bank, Gain and the amp/rig volumes.
    Gain and nominal volumes are carried explicitly and checked separately.
    """

    cell: str
    gain: int
    ds: int
    definition: int
    c80_sha256: str
    neutral_settings_fingerprint: str
    amp_volume: int
    rig_volume: int

    @property
    def c80_digest(self) -> str:
        """Alias matching the design table's "C80 digest" wording."""
        return self.c80_sha256


@dataclass(frozen=True, kw_only=True)
class KneePoint:
    """One measured knee point (40 per dense measurement, bins 2..41).

    ``status`` is ``"ok"`` (or ``"valid"``) ONLY when a reliable numeric knee
    exists.  A measured ``0.0`` is valid; a missing/invalid point carries no
    numeric value (``knee_dbfs is None``).  ``quality_flags`` is a tuple of
    deterministic warning/flag strings; ``stimulus_digest`` pins the generated
    stimulus bytes when available.
    """

    k: int
    hz: float
    status: str
    knee_dbfs: float | None
    reason: str | None = None
    quality_flags: tuple[str, ...] = ()
    stimulus_digest: str | None = None


@dataclass(frozen=True, kw_only=True)
class DenseMeasurement:
    """Immutable result of measuring the NAM at all 40 dense bins.

    ``points`` is the ordered 40-point tuple for k=2..41.  ``source_digest`` is
    the NAM model content digest; ``core_digest`` is the renderer/core content
    digest; ``cache_provenance`` records content-keyed cache identity/hits and
    is kept separate from semantic equality.
    """

    points: tuple[KneePoint, ...]
    protocol_digest: str
    source_digest: str
    core_digest: str
    cache_provenance: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class DenseSupportLimits:
    """Inclusive per-knot training-support bounds (C2).

    * ``min_db``/``max_db``: per decoded input coordinate for bins 2..41.
    * ``max_abs_first_difference_db``: maximum absolute consecutive difference
      of the decoded 256-bin drive vector, including the stock boundaries and
      the tapered bins 42..47.
    * ``max_l2_norm_db``: maximum L2 norm of the 40 decoded input values.
    """

    min_db: tuple[float, ...]
    max_db: tuple[float, ...]
    max_abs_first_difference_db: float
    max_l2_norm_db: float
    tolerance_db: float = SUPPORT_TOLERANCE_DB


@dataclass(frozen=True, kw_only=True)
class DenseKnot:
    """One calibrated Gain knot for one cell.

    ``knees_dbfs`` holds the 40 stock/neutral knee estimates for bins 2..41;
    ``valid_mask`` marks which coordinates are scientifically valid.  A
    ``False`` mask entry has ``knees_dbfs[j] is None`` or a recorded-but-invalid
    number, and any required invalid coordinate makes the whole rig fall back.
    ``weights`` has shape 119x256 (feature-major: ``weights[j][bin]``).
    """

    gain: int
    knees_dbfs: tuple[float | None, ...]
    valid_mask: tuple[bool, ...]
    weights: tuple[tuple[float, ...], ...]
    support: DenseSupportLimits


@dataclass(frozen=True, kw_only=True)
class DenseCell:
    """One calibrated cell: invariant settings plus ascending Gain knots."""

    name: str
    settings_fingerprint: str
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    knots: tuple[DenseKnot, ...]

    def knot(self, gain: int) -> DenseKnot | None:
        return next((k for k in self.knots if k.gain == gain), None)


@dataclass(frozen=True, kw_only=True)
class DenseCalibration:
    """Validated immutable dense calibration asset.

    ``asset_sha256`` is the SHA-256 of the exact canonical asset bytes and is
    deliberately not stored inside the asset itself.
    """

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
    cells: Mapping[str, DenseCell]
    asset_sha256: str


@dataclass(frozen=True, kw_only=True)
class GainBracket:
    """Gain bracket and interpolation weight actually used.

    At an exact knot ``low_gain == high_gain == gain``, ``weight == 0.0`` and
    ``exact_gain is True``.  Otherwise ``weight = (gain - low) / (high - low)``.
    """

    low_gain: int
    high_gain: int
    weight: float
    exact_gain: bool

    @property
    def t(self) -> float:
        return self.weight


@dataclass(frozen=True, kw_only=True)
class SupportCheck:
    """Result of checking one used knot's support limits against decoded drive."""

    knot_gain: int
    passed: bool
    reason: str | None
    first_failing_coordinate: int | None
    actual_value: float | None
    limit_value: float | None
    actual_max_abs_first_difference_db: float
    actual_l2_norm_db: float


@dataclass(frozen=True, kw_only=True)
class NeutralPrediction:
    """Result of :func:`nam2krig.dense_prediction.predict_neutral`.

    ``status`` is ``"supported"`` or ``"unsupported"``.  ``neutral_knees_dbfs``
    is always a 40-tuple (bins 2..41) with ``None`` for unavailable values;
    only a supported result has all 40 finite values.  No filling or zero
    substitution is ever performed.
    """

    status: str
    reason: str | None
    reasons: tuple[str, ...]
    usable: bool
    cell: str | None
    gain: int | None
    bracket: GainBracket | None
    neutral_knees_dbfs: tuple[float | None, ...]
    first_failing_coordinate: int | None
    used_knot_gains: tuple[int, ...]
    settings_fingerprint: str | None
    asset_sha256: str
    asset_version: str
    schema: str

    @property
    def supported(self) -> bool:
        return self.usable

    @property
    def neutral_knees(self) -> tuple[float | None, ...]:
        return self.neutral_knees_dbfs


@dataclass(frozen=True, kw_only=True)
class DriveBuild:
    """Result of :func:`nam2krig.dense_prediction.build_drive`.

    ``requested_drive_db`` is the 256-bin requested vector before the shipping
    0x11 codec: stock zero on bins 0, 1 and 48..255, the 40 measured drive
    values on bins 2..41, and the deterministic half-cosine continuation on
    bins 42..47.  The evaluator's flat prediction consumes the *decoded* drive,
    never this requested vector.
    """

    status: str
    reason: str | None
    reasons: tuple[str, ...]
    usable: bool
    requested_drive_db: tuple[float, ...] | None
    drive_bins_db: tuple[float, ...] | None
    taper_db: tuple[float, ...] | None
    neutral_knees_dbfs: tuple[float | None, ...]
    nam_knees_dbfs: tuple[float | None, ...]
    first_failing_k: int | None
    taper_provenance: Mapping[str, Any]

    @property
    def supported(self) -> bool:
        return self.usable

    @property
    def requested_drive(self) -> tuple[float, ...] | None:
        return self.requested_drive_db


@dataclass(frozen=True, kw_only=True)
class DensePrediction:
    """Result of :func:`nam2krig.dense_prediction.predict_flat`.

    ``status`` is ``"supported"`` or ``"unsupported"``.  Unavailable fields are
    explicit ``None`` (never NaN): ``predict_flat`` does not receive the
    requested drive or neutral knees, so those context fields remain ``None``.
    ``flat_change_db`` is the predicted 256-bin change to add to the stock flat
    baseline, with exact zero identity at zero decoded drive.
    """

    status: str
    reason: str | None
    reasons: tuple[str, ...]
    usable: bool
    settings: DenseSettings | None
    cell: str | None
    gain: int | None
    bracket: GainBracket | None
    neutral_knees_dbfs: tuple[float | None, ...] | None
    requested_drive_db: tuple[float, ...] | None
    decoded_drive_db: tuple[float, ...] | None
    support_checks: tuple[SupportCheck, ...]
    first_failing_coordinate: int | None
    flat_change_db: tuple[float, ...] | None
    feature_vector: tuple[float, ...] | None
    asset_sha256: str
    asset_version: str
    schema: str

    @property
    def supported(self) -> bool:
        return self.usable

    @property
    def flat_changes(self) -> tuple[float, ...] | None:
        return self.flat_change_db

    @property
    def flat_changes_db(self) -> tuple[float, ...] | None:
        return self.flat_change_db

    @property
    def predicted_flat_change_db(self) -> tuple[float, ...] | None:
        return self.flat_change_db

    @property
    def decoded_drive(self) -> tuple[float, ...] | None:
        return self.decoded_drive_db


@dataclass(frozen=True, kw_only=True)
class DenseDecision:
    """Original or replacement Selected plus serialisable trace/readback.

    No DSP work or report formatting is performed here.  ``original`` and
    ``replacement`` are the unmodified/replaced ``Selected`` objects (or test
    doubles); ``replacement is original`` marks an unchanged outcome.
    """

    original: Any
    replacement: Any
    trace: Mapping[str, Any]
    expected_readback: Mapping[str, Any]

    @property
    def applied(self) -> bool:
        return self.replacement is not self.original


# --------------------------------------------------------------------------- settings fingerprint
def _sha256_json(payload: Any) -> str:
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_param_block(unit: int, values: Sequence[Any]) -> list[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise DenseIntegrityError(f"param unit {unit} must be a sequence of integers")
    out: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int):
            raise DenseIntegrityError(f"param unit {unit}[{index}] must be an integer")
        if not 0 <= value <= 0xFFFFFF:
            raise DenseIntegrityError(f"param unit {unit}[{index}] out of range")
        out.append(int(value))
    return out


def neutral_settings_fingerprint(
    params: Mapping[Any, Sequence[Any]],
    banks: Mapping[Any, bytes | bytearray | memoryview | str],
) -> str:
    """Compute the canonical neutral-settings fingerprint for one cell.

    Included: every parameter unit except the excluded mutable positions, plus
    the two C80 cab banks ``0x31`` and ``0x41`` (content SHA-256 of each block).

    Excluded (carried explicitly or checked separately):
    * unit ``1280`` indices ``3`` (amp volume), ``4`` and ``13`` (linked Gain);
    * unit ``513`` index ``0`` (rig volume);
    * profile banks ``0x11`` (drive) and ``0x21`` (record);
    * metadata/strings, which are not part of the parameter mapping.

    ``banks`` values may be raw block bytes or an already-computed 64-hex SHA-256
    string.  Both keys ``0x31`` and ``0x41`` are required.  Returned digest is
    lowercase hex SHA-256 of UTF-8 canonical JSON (sorted keys, compact
    separators, no trailing newline).
    """
    if not isinstance(params, Mapping):
        raise DenseIntegrityError("params must be a mapping")
    normalized_params: dict[str, list[int | None]] = {}
    for raw_unit, raw_values in params.items():
        if isinstance(raw_unit, bool) or not isinstance(raw_unit, int):
            raise DenseIntegrityError(f"param unit id {raw_unit!r} must be an integer")
        unit = int(raw_unit)
        values: list[int | None] = list(_validate_param_block(unit, raw_values))
        if unit == 1280:
            for fixed_index in (3, 4, 13):
                if fixed_index < len(values):
                    values[fixed_index] = None
        elif unit == 513 and values:
            values[0] = None
        normalized_params[str(unit)] = values

    if not isinstance(banks, Mapping):
        raise DenseIntegrityError("banks must be a mapping")
    normalized_banks: dict[str, str] = {}
    for raw_bank in banks:
        if isinstance(raw_bank, bool) or not isinstance(raw_bank, int):
            raise DenseIntegrityError(f"bank id {raw_bank!r} must be an integer")
    for bank_id, label in ((0x31, "0x31"), (0x41, "0x41")):
        if bank_id not in banks:
            raise DenseIntegrityError(f"missing cab bank {label}")
        value = banks[bank_id]
        if isinstance(value, str):
            if len(value) != 64:
                raise DenseIntegrityError(f"bank {label} digest must be 64 hex characters")
            try:
                int(value, 16)
            except ValueError as exc:
                raise DenseIntegrityError(f"bank {label} digest must be hexadecimal") from exc
            digest = value.lower()
        elif isinstance(value, (bytes, bytearray, memoryview)):
            digest = hashlib.sha256(bytes(value)).hexdigest()
        else:
            raise DenseIntegrityError(f"bank {label} must be block bytes or a sha256 digest")
        normalized_banks[label] = digest
    return _sha256_json({"params": normalized_params, "banks": normalized_banks})


__all__ = [
    "SCHEMA",
    "ASSET_VERSION",
    "BINARY_RATE_HZ",
    "NAM_RATE_HZ",
    "BIN_COUNT",
    "BIN_HZ",
    "KNEE_BINS",
    "KNEE_COUNT",
    "TAPER_BINS",
    "TAPER_SPAN",
    "FEATURE_SCALE_DB",
    "FEATURE_COUNT",
    "FEATURE_ORDER",
    "SUPPORT_TOLERANCE_DB",
    "TABLE_SHA256",
    "C80_SHA256",
    "DI_SHA256",
    "VALID_KNEE_STATUSES",
    "ALLOWED_CELLS",
    "DenseIntegrityError",
    "DenseCalibrationError",
    "DenseSettings",
    "KneePoint",
    "DenseMeasurement",
    "DenseSupportLimits",
    "DenseKnot",
    "DenseCell",
    "DenseCalibration",
    "GainBracket",
    "SupportCheck",
    "NeutralPrediction",
    "DriveBuild",
    "DensePrediction",
    "DenseDecision",
    "dense_feature_order",
    "neutral_settings_fingerprint",
]
