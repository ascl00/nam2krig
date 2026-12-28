#!/usr/bin/env python3
"""Shared frozen records and constants for the automatic dense-drive path (task 72).

This module is the single ownership point for the task-72 numeric contracts.  It
contains no I/O and performs no work on import.  The calibration loader lives in
:mod:`nam2krig.calibration.loader`; the private research tree and native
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
# ``asset.sha256``).  ``DI_SHA256`` records the calibration stimulus provenance;
# it is not a pin on a locally converted WAV container. Asset pins are validated
# by the loader; unknown asset digests are integrity failures, not silent fallback.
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
    "SUPPORT_TOLERANCE_DB",
    "TABLE_SHA256",
    "C80_SHA256",
    "DI_SHA256",
    "VALID_KNEE_STATUSES",
    "DenseIntegrityError",
    "DenseCalibrationError",
    "KneePoint",
    "DenseMeasurement",
    "dense_feature_order",
    "neutral_settings_fingerprint",
]
