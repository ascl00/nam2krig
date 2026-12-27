"""Validated Direct-route transforms (Task 89K K1 and Task 89O O1).

Both transforms are pure functions of validated numeric assets packaged in
``drive_data/direct_rig_assets_v1.json``.  Neither is applied to C80: the
composition stage only calls these for the Direct route, exactly once each.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import CompositionRefusal
from .record import BIN_COUNT, validate_spectrum

DIRECT_ASSET_SCHEMA = "nam2krig.direct-rig-assets/1"
O1_M_SHA256 = "22e5f359d8d13930a47d4063ff2ef3a8ab12a33d62ee9dff8fa6834128ac2708"
K1_KNEE_BIN = 128
K1_GAMMA = 1.0
K1_MARGIN_DB = 3.0
K1_SMOOTH_WIDTH_BINS = 0
K1_FLOOR_DB = -120.0


@dataclass(frozen=True, kw_only=True)
class DirectAssets:
    asset_sha256: str
    k1_params: dict[str, Any]
    o1_m_db: tuple[float, ...]
    provenance: dict[str, Any]


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"Direct calibration asset is unreadable: {path}",
                                 cause=str(exc)) from exc


def load_direct_assets(path: str | Path, expected_sha256: str) -> DirectAssets:
    asset_path = Path(path)
    if not asset_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"Direct calibration asset not found: {asset_path}")
    digest = _sha256_file(asset_path)
    if digest != expected_sha256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset digest mismatch",
                                 details={"expected": expected_sha256, "actual": digest})
    try:
        raw = json.loads(asset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset is not valid JSON",
                                 cause=str(exc)) from exc
    if not isinstance(raw, dict) or raw.get("schema") != DIRECT_ASSET_SCHEMA:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset schema mismatch")
    if raw.get("applies_only_to_route") != "Direct":
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset applies to another route")
    k1 = raw.get("k1")
    o1 = raw.get("o1")
    if not isinstance(k1, dict) or not isinstance(o1, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset lacks k1/o1 blocks")
    params = {
        "mechanism": k1.get("mechanism"),
        "knee_bin": k1.get("knee_bin"),
        "gamma": k1.get("gamma"),
        "smooth_width_bins": k1.get("smooth_width_bins"),
        "margin_db": k1.get("margin_db"),
    }
    if params != {
        "mechanism": "K1",
        "knee_bin": K1_KNEE_BIN,
        "gamma": K1_GAMMA,
        "smooth_width_bins": K1_SMOOTH_WIDTH_BINS,
        "margin_db": K1_MARGIN_DB,
    }:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct K1 parameters differ from the validated K1 asset")
    m_raw = o1.get("m_db")
    if not isinstance(m_raw, list) or len(m_raw) != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct O1 library curve must contain 255 values")
    m_values: list[float] = []
    for index, value in enumerate(m_raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"Direct O1 curve value {index} is not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"Direct O1 curve value {index} is non-finite")
        m_values.append(number)
    if o1.get("m_sha256") != O1_M_SHA256 or o1.get("bin_k_start") != 1 \
            or o1.get("bin_k_end") != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct O1 asset identity metadata mismatch")
    provenance = raw.get("provenance")
    if not isinstance(provenance, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset lacks provenance")
    return DirectAssets(
        asset_sha256=digest,
        k1_params=params,
        o1_m_db=tuple(m_values),
        provenance=dict(provenance),
    )


def apply_k1(target_db: Sequence[float], neutral_base_db: Sequence[float],
             predicted_delta_db: Sequence[float], effective_gain: int,
             route: str) -> list[float]:
    """Apply the frozen 89K K1 p_nam-rolloff shelf once for the Direct route.

    Below the knee and for every non-Direct route the target is returned
    bit-identically unchanged.  For Direct the shelf is a non-positive
    attenuation above ``knee_bin`` with the frozen dead-band margin and hard
    no-boost ceiling ``p_nam + margin``.
    """
    p = list(validate_spectrum(target_db, "target_spectrum_db"))
    if str(route or "").lower() != "direct":
        return list(p)
    # The base/delta arguments are part of the frozen K1 call signature; K1
    # itself depends only on p_nam and the validated parameters.
    validate_spectrum(neutral_base_db, "neutral_base_db")
    validate_spectrum(predicted_delta_db, "predicted_delta_db")
    knee = K1_KNEE_BIN
    margin = K1_MARGIN_DB
    floor = K1_FLOOR_DB
    ref = p[knee]
    out = list(p)
    for k in range(knee, BIN_COUNT):
        raw = K1_GAMMA * max(0.0, ref - p[k])
        raw = max(0.0, raw - margin)
        if raw <= 0.0:
            continue
        shelf = raw
        cand = max(floor, p[k] - shelf)
        cand = min(cand, p[k] + margin)
        out[k] = min(p[k], cand)
    out[0] = p[0]
    return out


def o1_requested_drive(k1_requested_db: Sequence[float],
                       o1_m_db: Sequence[float]) -> list[float]:
    """Apply the frozen 89O O1 upper-drive edit to the pre-O1 requested vector.

    Requires the K1 input's upper drive k93..255 to be zero (a non-zero input
    would mean a double O1 or non-K1 source and is refused).  The library curve
    is non-positive-capped; k93..104 is cosine-eased from the start.
    """
    k1_req = _validate_length(k1_requested_db)
    if len(o1_m_db) != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="o1_edit",
                                 detail="O1 library curve must have 255 values")
    m = [float(v) for v in o1_m_db]
    if any(not math.isfinite(v) for v in m):
        raise CompositionRefusal("corrupt_required_asset", stage="o1_edit",
                                 detail="O1 library curve contains non-finite values")
    if max(abs(k1_req[k]) for k in range(93, BIN_COUNT)) > 1.0e-9:
        raise CompositionRefusal("direct_o1_invalid", stage="o1_edit",
                                 detail="K1 requested drive k93..255 is not zero (double O1 or "
                                        "non-K1 input); refusing the O1 edit")
    weights = [1.0] * 255
    for k in range(1, 256):
        if 93 <= k <= 104:
            weights[k - 1] = 0.5 - 0.5 * math.cos(math.pi * (k - 92) / 12.0)
        elif k < 93:
            weights[k - 1] = 0.0
    out = list(k1_req)
    for k in range(93, BIN_COUNT):
        out[k] = min(0.0, m[k - 1]) * weights[k - 1]
    if out[:93] != k1_req[:93]:
        raise CompositionRefusal("unresolved_unsafe_result", stage="o1_edit",
                                 detail="O1 edit changed bins below k93")
    return out


def _validate_length(values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                 detail="drive vector must be a 256-bin sequence")
    if len(values) != BIN_COUNT:
        raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                 detail=f"drive vector has {len(values)} bins, expected 256")
    out: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or value is None:
            raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                     detail=f"drive bin {index} is not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                     detail=f"drive bin {index} is non-finite")
        out.append(number)
    return out


__all__ = [
    "DIRECT_ASSET_SCHEMA",
    "DirectAssets",
    "O1_M_SHA256",
    "apply_k1",
    "load_direct_assets",
    "o1_requested_drive",
]
