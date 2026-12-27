"""Pure record composition arithmetic for the single-cell converter.

Extracted from the legacy :mod:`nam2krig.record` arithmetic with the same bin
conventions: bin 0 is the 0 dB DC placeholder, bins 1-255 are rounded to six
decimals, and the calibrated neutral response plus predicted drive change is
subtracted from the calibrated NAM target exactly once:

``R[k] = target[k] - (neutral_base[k] + predicted_delta[k]) + offset + shelf[k]``

No file access, rendering, eligibility or policy decision lives here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .errors import CompositionRefusal

BIN_COUNT = 256
BIN_HZ = 44100.0 / 512.0
CLEAN_OFFSETS = (0.0, 0.0)


def _validate_curve(values: Sequence[float], label: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} must be a 256-bin sequence")
    if len(values) != BIN_COUNT:
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} has {len(values)} bins, expected 256")
    out: list[float] = []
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
    return out


def validate_spectrum(values: Sequence[float], label: str) -> tuple[float, ...]:
    """Validate a finite 256-bin spectrum and return it as an immutable tuple."""
    return tuple(_validate_curve(values, label))


def _shelf_curve(shelf_db: float) -> list[float]:
    """The legacy shelf curve, reproduced locally (0 below 2 kHz, cut above 4 kHz)."""
    if shelf_db == 0.0:
        return [0.0] * BIN_COUNT
    out: list[float] = []
    for k in range(BIN_COUNT):
        f = k * BIN_HZ
        if k == 0 or f <= 2000.0:
            out.append(0.0)
        elif f >= 4000.0:
            out.append(float(shelf_db))
        else:
            t = ((math.log(f) - math.log(2000.0))
                 / (math.log(4000.0) - math.log(2000.0)))
            out.append(float(shelf_db) * 0.5 * (1.0 - math.cos(math.pi * t)))
    return out


def compose_record_curve(target_db: Sequence[float],
                         neutral_base_db: Sequence[float],
                         predicted_delta_db: Sequence[float], *,
                         level_offset_db: float = 0.0,
                         shelf_db: float = 0.0) -> list[float]:
    """Compose the 256-bin record request in the frozen order and rounding.

    The target is the calibrated NAM spectrum (Direct has already had K1
    applied by the caller when applicable).  ``neutral_base_db`` already
    contains the physical cabinet contribution exactly once; ``predicted_delta_db``
    is the predicted driven-minus-neutral change.
    """
    target = _validate_curve(target_db, "target")
    base = _validate_curve(neutral_base_db, "neutral_base")
    delta = _validate_curve(predicted_delta_db, "predicted_delta")
    offset = float(level_offset_db)
    shelf_value = float(shelf_db)
    if not (math.isfinite(offset) and math.isfinite(shelf_value)):
        raise CompositionRefusal("invalid_record_offsets", stage="record",
                                 detail="clean offsets must be finite")
    shelf = _shelf_curve(shelf_value)
    flat = [0.0] + [base[k] + delta[k] for k in range(1, BIN_COUNT)]
    out = [0.0]
    for k in range(1, BIN_COUNT):
        value = target[k] - flat[k] + offset + shelf[k]
        out.append(round(value, 6))
    out[0] = 0.0
    return out


__all__ = [
    "BIN_COUNT",
    "BIN_HZ",
    "CLEAN_OFFSETS",
    "compose_record_curve",
    "validate_spectrum",
]
