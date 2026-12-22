#!/usr/bin/env python3
"""Deterministic small synthetic dense-calibration fixture (task 72A).

This is a TEST fixture only: it is deliberately synthetic, is not installed as
``char/dense_drive_v1.json`` and is never a runtime asset.  C's exporter and
integration tests may import :func:`fixture_data`, :func:`fixture_bytes` and
:func:`write_fixture` to obtain the exact same canonical JSON without copying
the large matrix by hand.

Fixture shape
-------------
* Two distinct cells (``clean`` and ``high``), each with two Gain knots:
  clean 6000/8000 and high 8000/10000.  The shared Gain 8000 therefore exists
  in both cells with different settings fingerprints, knees and weights.
* Every knot has a 40-value knee vector (one measured zero in clean/6000),
  an all-true valid mask, a 119x256 sparse weight matrix and generous support
  limits.  Each feature row has one non-zero coefficient so rounding, sign,
  quadratic and adjacent-interaction behaviour are analytically checkable.
* The shipped table/C80/DI digest pins are used so the loader's asset pins can
  be exercised; the protocol digest is the frozen 69A pilot protocol SHA-256
  (the loader requires a well-formed digest and leaves the measurement digest
  to 72B).  The asset itself contains no family/name/path/model identifier.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .dense_prediction import serialize_dense_calibration
from .dense_types import (
    ASSET_VERSION,
    BINARY_RATE_HZ,
    BIN_COUNT,
    C80_SHA256,
    DI_SHA256,
    FEATURE_ORDER,
    FEATURE_SCALE_DB,
    KNEE_BINS,
    KNEE_COUNT,
    NAM_RATE_HZ,
    SCHEMA,
    SUPPORT_TOLERANCE_DB,
    TABLE_SHA256,
    TAPER_BINS,
    DenseSettings,
    KneePoint,
)
from .dense_prediction import KNEE_HZ

#: Frozen 69A pilot protocol file SHA-256 (used as a deterministic fixture
#: protocol id; the runtime loader requires a valid 64-hex digest, not this
#: specific value, so 72B can supply its own measured protocol digest).
FIXTURE_PROTOCOL_SHA256 = (
    "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
)

FIXTURE_CELLS: dict[str, dict[str, Any]] = {
    "clean": {
        "settings_fingerprint": hashlib.sha256(
            b"nam2krig dense synthetic fixture clean neutral settings v1").hexdigest(),
        "ds": 8192,
        "definition": 8192,
        "amp_volume": 7160,
        "rig_volume": 8192,
        "gains": (6000, 8000),
    },
    "high": {
        "settings_fingerprint": hashlib.sha256(
            b"nam2krig dense synthetic fixture high neutral settings v1").hexdigest(),
        "ds": 14336,
        "definition": 12288,
        "amp_volume": 9567,
        "rig_volume": 8192,
        "gains": (8000, 10000),
    },
}

#: (linear coefficient for u, quadratic coefficient for u^2, adjacent product
#: coefficient for u[k]*u[k+1]) for each (cell, gain) knot.  Every knot has a
#: distinct response; the shared Gain 8000 differs between clean and high.
_KNOT_SCALES: dict[tuple[str, int], tuple[float, float, float]] = {
    ("clean", 6000): (12.0, -2.0, 3.0),
    ("clean", 8000): (18.0, -3.0, 5.0),
    ("high", 8000): (-6.0, 1.5, -2.0),
    ("high", 10000): (24.0, -4.0, 6.0),
}


def _fixture_knees(cell: str, gain: int) -> list[float]:
    if (cell, gain) == ("clean", 6000):
        knees = [-30.0 - 0.25 * index for index in range(KNEE_COUNT)]
        knees[10] = 0.0  # a measured zero is a valid knee, distinct from missing
        return knees
    if (cell, gain) == ("clean", 8000):
        return [-32.0 - 0.25 * index for index in range(KNEE_COUNT)]
    if (cell, gain) == ("high", 8000):
        return [-40.0 - 0.5 * index for index in range(KNEE_COUNT)]
    if (cell, gain) == ("high", 10000):
        return [-45.0 - 0.5 * index for index in range(KNEE_COUNT)]
    raise KeyError((cell, gain))


def _fixture_weights(cell: str, gain: int) -> list[list[float | int]]:
    linear, quadratic, adjacent = _KNOT_SCALES[(cell, gain)]
    rows: list[list[float | int]] = [[0] * BIN_COUNT for _ in range(119)]
    for index in range(KNEE_COUNT):  # rows 0..39: u[k] -> output bin 2+k
        rows[index][2 + index] = linear
    for index in range(KNEE_COUNT):  # rows 40..79: u[k]^2 -> output bin 2+k
        rows[40 + index][2 + index] = quadratic
    for index in range(KNEE_COUNT - 1):  # rows 80..118: u[k]*u[k+1] -> bin 2+k
        rows[80 + index][2 + index] = adjacent
    return rows


def _fixture_knot(cell: str, gain: int) -> dict[str, Any]:
    return {
        "gain": gain,
        "knees_dbfs": _fixture_knees(cell, gain),
        "valid_mask": [True] * KNEE_COUNT,
        "weights": _fixture_weights(cell, gain),
        "support": {
            "min_db": [-30.0] * KNEE_COUNT,
            "max_db": [25.0] * KNEE_COUNT,
            "max_abs_first_difference_db": 30.0,
            "max_l2_norm_db": 80.0,
        },
    }


def fixture_data() -> dict[str, Any]:
    """Return a fresh raw mapping of the synthetic ``nam2krig.dense.v1`` fixture."""
    cells: dict[str, Any] = {}
    for cell_name, info in FIXTURE_CELLS.items():
        cells[cell_name] = {
            "cell": cell_name,
            "settings_fingerprint": info["settings_fingerprint"],
            "ds": info["ds"],
            "definition": info["definition"],
            "amp_volume": info["amp_volume"],
            "rig_volume": info["rig_volume"],
            "knots": [_fixture_knot(cell_name, gain) for gain in info["gains"]],
        }
    return {
        "schema": SCHEMA,
        "asset_version": ASSET_VERSION,
        "binary_rate_hz": BINARY_RATE_HZ,
        "nam_rate_hz": NAM_RATE_HZ,
        "bins": BIN_COUNT,
        "knee_bins": list(KNEE_BINS),
        "taper_bins": list(TAPER_BINS),
        "feature_scale_db": FEATURE_SCALE_DB,
        "feature_order": list(FEATURE_ORDER),
        "support_tolerance_db": SUPPORT_TOLERANCE_DB,
        "protocol_sha256": FIXTURE_PROTOCOL_SHA256,
        "table_sha256": TABLE_SHA256,
        "c80_sha256": C80_SHA256,
        "di_sha256": DI_SHA256,
        "cells": cells,
    }


def fixture_bytes() -> bytes:
    """Return the validated canonical UTF-8 JSON bytes (with one trailing LF)."""
    return serialize_dense_calibration(fixture_data())


def fixture_sha256() -> str:
    """Return the exact SHA-256 digest of :func:`fixture_bytes`."""
    return hashlib.sha256(fixture_bytes()).hexdigest()


def write_fixture(path: str | Path) -> str:
    """Write the canonical fixture bytes to ``path`` atomically; return digest."""
    target = Path(path)
    payload = fixture_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(target)
    return hashlib.sha256(payload).hexdigest()


def fixture_settings(cell: str, gain: int, **overrides: Any) -> DenseSettings:
    """Return a :class:`DenseSettings` matching one fixture cell/cell metadata."""
    info = FIXTURE_CELLS[cell]
    values: dict[str, Any] = {
        "cell": cell,
        "gain": gain,
        "ds": info["ds"],
        "definition": info["definition"],
        "c80_sha256": C80_SHA256,
        "neutral_settings_fingerprint": info["settings_fingerprint"],
        "amp_volume": info["amp_volume"],
        "rig_volume": info["rig_volume"],
    }
    values.update(overrides)
    return DenseSettings(**values)


def fixture_knee_point(k: int, knee_dbfs: float | None, *,
                       status: str | None = None, reason: str | None = None,
                       quality_flags: tuple[str, ...] = (),
                       stimulus_digest: str | None = None) -> KneePoint:
    """Build one exact-frequency :class:`KneePoint` for fixture-based tests."""
    if k not in KNEE_HZ:
        raise ValueError(f"k must be one of 2..41, got {k!r}")
    if status is None:
        status = "ok" if knee_dbfs is not None else "unavailable"
    if stimulus_digest is None:
        stimulus_digest = hashlib.sha256(f"fixture-stimulus-{k}".encode()).hexdigest()
    return KneePoint(
        k=k, hz=KNEE_HZ[k], status=status, knee_dbfs=knee_dbfs,
        reason=reason, quality_flags=tuple(quality_flags),
        stimulus_digest=stimulus_digest,
    )


def fixture_measurement(neutral_knees: Mapping[int, float],
                        drive_by_bin: Mapping[int, float] | None = None):
    """Build a valid DenseMeasurement with ``d[k] = neutral - NAM``.

    ``drive_by_bin`` maps bin k (2..41) to desired drive dB; omitted bins use
    zero drive.  Convenience for API examples and tests; returns
    :class:`~nam2krig.dense_types.DenseMeasurement`.
    """
    from .dense_types import DenseMeasurement

    drive_by_bin = {} if drive_by_bin is None else drive_by_bin
    points = []
    for k in KNEE_BINS:
        neutral = float(neutral_knees[k])
        drive = float(drive_by_bin.get(k, 0.0))
        points.append(fixture_knee_point(k, neutral - drive))
    return DenseMeasurement(
        points=tuple(points),
        protocol_digest=FIXTURE_PROTOCOL_SHA256,
        source_digest="0" * 64,
        core_digest="0" * 64,
        cache_provenance={"fixture": True},
    )


__all__ = [
    "FIXTURE_PROTOCOL_SHA256",
    "FIXTURE_CELLS",
    "fixture_data",
    "fixture_bytes",
    "fixture_sha256",
    "write_fixture",
    "fixture_settings",
    "fixture_knee_point",
    "fixture_measurement",
]
