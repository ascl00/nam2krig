"""Validated generated container and clean-parent defaults (Task 93D).

The container is always generated from the shipped ``char/rig_defaults.json``
skeleton (never a donor rig or session bytes), and the clean-parent controls
come from the validated shipped characterisation table.  Every file is
digest-pinned before use; corruption is an explicit refusal.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import gen_container
from ..dense_asset_v2 import DenseAssetV2Error, load_dense_v2, validate_dense_v2
from ..dense_types import C80_SHA256, TABLE_SHA256
from ..conversion.errors import CompositionRefusal


def sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"required asset is unreadable: {path}",
                                 cause=str(exc)) from exc


def load_v2_asset(path: Path, expected_sha256: str) -> Any:
    asset_path = Path(path)
    if not asset_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"calibration asset not found: {asset_path}")
    try:
        digest = sha256_file(asset_path)
    except CompositionRefusal:
        raise
    if digest != expected_sha256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="calibration asset digest mismatch",
                                 details={"path": str(asset_path),
                                          "expected": expected_sha256, "actual": digest})
    try:
        return load_dense_v2(asset_path, expected_sha256)
    except (DenseAssetV2Error, OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="calibration asset failed validation",
                                 cause=str(exc)) from exc


def load_defaults(path: Path, expected_sha256: str) -> dict[str, Any]:
    defaults_path = Path(path)
    if not defaults_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"rig defaults not found: {defaults_path}")
    digest = sha256_file(defaults_path)
    if digest != expected_sha256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="rig defaults digest mismatch",
                                 details={"path": str(defaults_path),
                                          "expected": expected_sha256, "actual": digest})
    try:
        data = gen_container.load_defaults(defaults_path)
    except (gen_container.GenError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="rig defaults failed validation",
                                 cause=str(exc)) from exc
    return data


def generate_container_bytes(defaults_data: Mapping[str, Any]) -> bytes:
    try:
        generated = gen_container.generate(dict(defaults_data))
    except (gen_container.GenError, ValueError, TypeError, KeyError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="could not generate the container from validated defaults",
                                 cause=str(exc)) from exc
    if not generated.startswith(b"KThd") or generated.find(b"KTrk") < 0:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="generated container lacks a valid KThd/KTrk skeleton")
    return generated


@dataclass(frozen=True, kw_only=True)
class CleanParentDefaults:
    table_sha256: str
    param_units: dict[str, list[int]]
    cabinet: dict[str, int]
    level_offset_db: float
    shelf_db: float


def load_clean_parent_defaults(table_path: Path, expected_sha256: str) -> CleanParentDefaults:
    path = Path(table_path)
    if not path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"characterisation table not found: {path}")
    digest = sha256_file(path)
    if digest != expected_sha256 or expected_sha256 != TABLE_SHA256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="characterisation table digest mismatch",
                                 details={"expected": expected_sha256, "actual": digest})
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="characterisation table is not valid JSON",
                                 cause=str(exc)) from exc
    if not isinstance(raw, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="characterisation table is not an object")
    clean = raw.get("clean_cell")
    if not isinstance(clean, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="characterisation table has no clean_cell block")
    raw_units = clean.get("param_units")
    if not isinstance(raw_units, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell has no param_units")
    units: dict[str, list[int]] = {}
    for unit, values in raw_units.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"clean_cell unit {unit} is not a sequence")
        row: list[int] = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, int) \
                    or not 0 <= value <= 16383:
                raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                         detail=f"clean_cell {unit}:{index} is not a 14-bit integer")
            row.append(int(value))
        units[str(unit)] = row
    if "1280" not in units or len(units["1280"]) <= 14:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell lacks linked Gain/Definition controls")
    if "1152" not in units or len(units["1152"]) <= 5:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell lacks gate/DS controls")
    if "1408" not in units or len(units["1408"]) < 1:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell lacks unit 1408")
    raw_cab = clean.get("cabinet") or {}
    if not isinstance(raw_cab, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell cabinet is not a mapping")
    cabinet: dict[str, int] = {}
    for key, value in raw_cab.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"clean_cell cabinet {key} is not an integer")
        cabinet[str(key)] = int(value)
    try:
        offset = float(clean.get("level_offset_db", 0.0))
        shelf = float(clean.get("shelf_db", 0.0))
    except (TypeError, ValueError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="clean_cell offsets are not numeric",
                                 cause=str(exc)) from exc
    return CleanParentDefaults(
        table_sha256=digest, param_units=units, cabinet=cabinet,
        level_offset_db=offset, shelf_db=shelf,
    )


def validate_v2_asset_identity(calibration: Any) -> dict[str, str]:
    """Return the pinned route cabinet digests and a validated asset snapshot."""
    try:
        validated = validate_dense_v2(calibration)
    except (DenseAssetV2Error, ValueError, TypeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="calibration asset failed validation",
                                 cause=str(exc)) from exc
    if validated.c80_sha256 != C80_SHA256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="calibration asset C80 digest pin mismatch")
    return {
        "asset_sha256": validated.asset_sha256,
        "c80_sha256": validated.c80_sha256,
        "table_sha256": validated.table_sha256,
    }


__all__ = [
    "CleanParentDefaults",
    "generate_container_bytes",
    "load_clean_parent_defaults",
    "load_defaults",
    "load_v2_asset",
    "sha256_file",
    "validate_v2_asset_identity",
]
