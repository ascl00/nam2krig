"""Portable numeric canonicalization for the golden replay harnesses.

The conversion pipeline uses NumPy/LAPACK for the small simplex fit.  Accelerate
(on macOS) and OpenBLAS (on Ubuntu) can legitimately differ in the last bits of
those calculations.  Golden reports are decision records, not bitwise floating
point interchange formats, so the replay tests canonicalize finite floats before
hashing them.  Exact asset, input, encoded-block, and published-rig digests are
still compared unchanged.

This module is test-only.  Production audio validation and conversion arithmetic
are deliberately not changed.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

# Nine decimal places is far below the meaningful dB/weight precision and well
# above the observed last-bit LAPACK variation.  It also avoids making golden
# hashes depend on the platform's floating-point summation order.
FLOAT_DECIMALS = 9


def canonical_float(value: float) -> float:
    """Return a stable, finite float representation for replay comparisons."""
    number = float(value)
    if not math.isfinite(number):
        # Keep non-finite values visible to the existing JSON validation rather
        # than silently turning them into zero or a valid-looking number.
        return number
    rounded = round(number, FLOAT_DECIMALS)
    # Do not let a platform produce different JSON for negative zero.
    return 0.0 if rounded == 0.0 else rounded


def canonicalize(value: Any) -> Any:
    """Recursively canonicalize floats in JSON-like replay data."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return canonical_float(value)
    if isinstance(value, dict):
        return {str(key): canonicalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    return value


def canonical_curve(values) -> list[float]:
    return [canonical_float(value) for value in values]


def canonical_curve_sha(values) -> str:
    """Hash a curve after the same numeric canonicalization as replay traces."""
    payload = json.dumps(
        canonical_curve(values), separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _refresh_array_hash(node: dict, hash_key: str, array_key: str) -> None:
    if hash_key in node and array_key in node:
        node[hash_key] = canonical_curve_sha(node[array_key])


def _refresh_trace_digests(trace: dict) -> dict:
    """Refresh only digests derived from platform-sensitive float arrays.

    Asset identities and encoded byte/block/rig hashes are left untouched.  The
    array-backed digests below are recomputed from the canonical arrays so the
    normalized trace remains internally consistent.
    """
    def visit(node: Any) -> None:
        if isinstance(node, dict):
            # Predicted-response contracts occur in both the stage contract and
            # the prediction section of the report.
            _refresh_array_hash(node, "delta_sha256", "predicted_delta_256_db")
            _refresh_array_hash(node, "response_sha256", "predicted_response_256_db")
            # Protection and record contracts carry decoded curves.
            _refresh_array_hash(node, "decoded_sha256", "decoded_curve_256_db")
            _refresh_array_hash(node, "decoded_curve_sha256", "decoded_curve_db")
            # The final decoded drive is derived from the predicted response.
            _refresh_array_hash(node, "final_decoded_sha256", "final_decoded_drive_db")
            for item in node.values():
                visit(item)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(trace)
    composition = trace.get("composition")
    if isinstance(composition, dict):
        verification = composition.get("verification")
        drive = composition.get("drive")
        record = composition.get("record")
        if isinstance(verification, dict) and isinstance(drive, dict) \
                and "decoded_drive_sha256" in verification \
                and "final_decoded_sha256" in drive:
            verification["decoded_drive_sha256"] = drive["final_decoded_sha256"]
        if isinstance(verification, dict) and isinstance(record, dict) \
                and "decoded_record_sha256" in verification \
                and "decoded_curve_sha256" in record:
            verification["decoded_record_sha256"] = record["decoded_curve_sha256"]
    return trace


def canonical_trace(trace: dict) -> dict:
    """Canonicalize a normalized report/trace for stable golden hashing."""
    return _refresh_trace_digests(canonicalize(trace))
