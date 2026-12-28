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

import argparse
import sys
from ..calibration.loader import DenseAssetV2Error, load_dense_v2, validate_dense_v2
from ..build_published_krig import blob_checksum, encode14, write_varlen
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
        data = load_defaults_skeleton(defaults_path)
    except (GenError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="rig defaults failed validation",
                                 cause=str(exc)) from exc
    return data


def generate_container_bytes(defaults_data: Mapping[str, Any]) -> bytes:
    try:
        generated = generate(dict(defaults_data))
    except (GenError, ValueError, TypeError, KeyError) as exc:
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


# --------------------------------------------------------------------------- defaults skeleton generation
ROOT = Path(__file__).resolve().parents[2]


DEFAULTS_PATH = Path(__file__).resolve().parents[1] / "calibration" / "assets" / "rig_defaults.json"


SCHEMA = "nam2krig-rig-defaults/1"


MANUFACTURER = b"\x00\x20\x33"


_KNOWN_KINDS = ("param", "string", "extended", "blob")


_PLACEHOLDER_RECORD = b"\x00" * 8


class GenError(ValueError):
    """The defaults file is missing, malformed, or contradicts its schema."""


def _placeholder_block() -> bytes:
    body = b"\x03" + _PLACEHOLDER_RECORD
    return body + bytes([blob_checksum(body)])


def load_defaults_skeleton(path: Path | str | None = None) -> dict:
    """Load and validate ``char/rig_defaults.json``."""
    path = Path(path or DEFAULTS_PATH)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise GenError(f"defaults file not found: {path}")
    except json.JSONDecodeError as exc:
        raise GenError(f"defaults file is not valid JSON: {exc}")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise GenError(f"defaults schema must be {SCHEMA!r}, got {data.get('schema')!r}"
                       if isinstance(data, dict) else "defaults file is not an object")
    events = data.get("events")
    if not isinstance(events, list) or not events:
        raise GenError("defaults carry no event skeleton")
    for n, ev in enumerate(events):
        kind = ev.get("kind") if isinstance(ev, dict) else None
        if kind not in _KNOWN_KINDS:
            raise GenError(f"event {n}: unknown kind {kind!r}")
        if kind == "param":
            unit, vals = ev.get("unit"), ev.get("values")
            if not isinstance(unit, int) or not (0 <= unit < 1 << 15):
                raise GenError(f"event {n}: bad parameter unit {unit!r}")
            if not isinstance(vals, list):
                raise GenError(f"event {n}: parameter values must be a list")
            for v in vals:
                if not isinstance(v, int) or not (0 <= v < 1 << 14):
                    raise GenError(f"event {n}: value {v!r} outside the 14-bit range")
        elif kind == "string":
            slot, policy = ev.get("slot"), ev.get("policy")
            if not isinstance(slot, int) or not (0 <= slot < 1 << 24):
                raise GenError(f"event {n}: bad string slot {slot!r}")
            if policy not in ("runtime", "literal"):
                raise GenError(f"event {n}: bad string policy {policy!r}")
            if policy == "literal":
                try:
                    bytes.fromhex(ev.get("value_hex", ""))
                except ValueError:
                    raise GenError(f"event {n}: literal string has invalid value_hex")
        elif kind == "extended":
            raw = _hex_or_raise(ev, n, "payload_hex")
            if len(raw) < 7 or not raw.startswith(MANUFACTURER):
                raise GenError(f"event {n}: extended block is not a Kemper message")
        else:  # blob
            bank = ev.get("bank")
            if not isinstance(bank, int) or not (0 <= bank < 256):
                raise GenError(f"event {n}: bad blob bank {bank!r}")
    consts = data.get("constants") or {}
    try:
        head = bytes.fromhex(consts.get("kthd_hex", ""))
    except ValueError:
        raise GenError("constants.kthd_hex is missing or not valid hex")
    if not head.startswith(b"KThd"):
        raise GenError("constants.kthd_hex is not a KThd header")
    return data


def _hex_or_raise(ev: dict, n, key: str) -> bytes:
    try:
        return bytes.fromhex(ev.get(key, ""))
    except (ValueError, AttributeError):
        raise GenError(f"event {n}: missing or invalid {key}")


def generate(defaults: dict | None = None) -> bytes:
    """Return the complete container bytes assembled from the defaults skeleton."""
    data = defaults if isinstance(defaults, dict) else load_defaults_skeleton(defaults)
    head = bytes.fromhex(data["constants"]["kthd_hex"])
    placeholder = _placeholder_block()
    body = bytearray()
    for ev in data["events"]:
        kind = ev["kind"]
        if kind == "param":
            unit, vals = ev["unit"], ev["values"]
            payload = (MANUFACTURER + b"\x00\x00\x02" + b"\x00"
                       + bytes((unit >> 7, unit & 0x7F))
                       + b"".join(bytes((v >> 7, v & 0x7F)) for v in vals)
                       + b"\xF7")
        elif kind == "string":
            content = (bytes.fromhex(ev["value_hex"])
                       if ev["policy"] == "literal" else b"")
            payload = (MANUFACTURER + b"\x00\x00\x03"
                       + ev["slot"].to_bytes(3, "big") + content + b"\x00\xF7")
        elif kind == "extended":
            payload = bytes.fromhex(ev["payload_hex"])   # verbatim
        else:
            rest = (b"\x00\x00" + bytes((ev["bank"],)) + b"\x00\x00"
                    + encode14(len(placeholder)) + placeholder)
            payload = MANUFACTURER + b"\x00\x00\x04" + rest + b"\xF7"
        body += write_varlen(0) + b"\xF0" + write_varlen(len(payload)) + payload
    return head + b"KTrk" + len(body).to_bytes(4, "big") + bytes(body)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True,
                        help="write the generated container here")
    parser.add_argument("--defaults", type=Path, default=None,
                        help=f"defaults JSON (default: {DEFAULTS_PATH})")
    args = parser.parse_args(argv)
    try:
        data = load_defaults_skeleton(args.defaults)
        blob = generate(data)
    except GenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"wrote {args.out}  ({len(blob)} B, sha256 "
          f"{hashlib.sha256(blob).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
