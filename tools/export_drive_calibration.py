#!/usr/bin/env python3
"""Export the tracked runtime drive-correction calibration asset.

The exporter takes an explicit local source root (the ignored
``out/research/67-frequency-aware-gain`` directory), validates the frozen Q2/R
pins and source asset hashes, strips research IDs/paths/raw curves, and emits
deterministic bytes containing only the finite numerical constants and
algorithm provenance required by :mod:`nam2krig.drive_prediction`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nam2krig import drive_prediction as dp  # noqa: E402

Q2_FREEZE_SHA256 = "ab4381a12aa48b229fb3ad0897f7f30186d14621be12f8d7a3c029584c119eda"
R_BUILD_FREEZE_SHA256 = "fee81bdb0228fd597d131e6e0e9554b35725328321c210b888b1c24727aff834"
SOURCE_COEFFICIENTS = (
    ("clean_3500", "clean", 3500, "clean_3500.json"),
    ("clean_6000", "clean", 6000, "clean_6000.json"),
    ("clean_8000", "clean", 8000, "clean_8000.json"),
    ("high_8000", "high", 8000, "high_8000.json"),
    ("high_10000", "high", 10000, "high_10000.json"),
    ("high_12000", "high", 12000, "high_12000.json"),
    ("high_13500", "high", 13500, "high_13500.json"),
)


class ExportError(RuntimeError):
    """The source tree failed a frozen pin or shape validation."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    try:
        return sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise ExportError(f"cannot read source file {path.name}: {exc}") from exc


def canonical_asset_json(asset: dict[str, Any]) -> str:
    return json.dumps(asset, sort_keys=True, separators=(",", ":"), allow_nan=False)


def serialize_asset(asset: dict[str, Any]) -> bytes:
    """Deterministic tracked asset bytes."""
    return (json.dumps(asset, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def asset_content_sha256(asset: dict[str, Any]) -> str:
    return sha256_bytes(canonical_asset_json(asset).encode("utf-8"))


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          parse_constant=lambda value: (_ for _ in ()).throw(
                              ValueError(f"nonfinite JSON constant {value!r}")))
    except (OSError, ValueError, TypeError) as exc:
        raise ExportError(f"cannot parse source file {path.name}: {exc}") from exc


def _check_finite(value: Any, name: str) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ExportError(f"{name} is not finite")
        return
    if isinstance(value, str):
        if "out/research" in value or value.startswith("/") or "subject_id" in value:
            raise ExportError(f"{name} leaks a research path or identifier")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _check_finite(item, f"{name}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ExportError(f"{name} contains a non-string key")
            if key in {"subject_id", "model_path", "source_file", "curve_id",
                       "classification_file", "rig_path", "source_path"}:
                raise ExportError(f"{name} contains forbidden research field {key!r}")
            _check_finite(item, f"{name}.{key}")
        return
    raise ExportError(f"{name} has unsupported value type {type(value).__name__}")


def _extract_knots(cell_raw: dict[str, Any], cell_name: str) -> tuple[dict[str, list[dict[str, Any]]],
                                                                      int]:
    source_knots = cell_raw.get("knots")
    if not isinstance(source_knots, dict):
        raise ExportError(f"{cell_name}: source knots missing")
    knots_out: dict[str, list[dict[str, Any]]] = {}
    parent_gains = set()
    for hz in dp.ANCHORS_HZ:
        entries = source_knots.get(str(hz))
        if not isinstance(entries, list) or not entries:
            raise ExportError(f"{cell_name}: missing source knots for {hz} Hz")
        prepared = []
        for item in entries:
            gain = item.get("gain")
            knee = item.get("knee_dbfs")
            status = item.get("status")
            if isinstance(gain, bool) or not isinstance(gain, int) or gain < 0:
                raise ExportError(f"{cell_name}/{hz}: invalid gain")
            if isinstance(knee, bool) or not isinstance(knee, (int, float)) \
                    or not math.isfinite(float(knee)):
                raise ExportError(f"{cell_name}/{hz}: invalid knee_dbfs")
            if status not in ("unique", "valid", "ok"):
                raise ExportError(f"{cell_name}/{hz}: non-valid knot status {status!r}")
            is_parent = item.get("role") == "parent"
            if is_parent:
                parent_gains.add(gain)
            prepared.append({
                "gain": gain,
                "knee_dbfs": float(knee),
                "status": str(status),
                "is_parent": bool(is_parent),
            })
        prepared.sort(key=lambda row: row["gain"])
        if any(prepared[i]["gain"] >= prepared[i + 1]["gain"]
               for i in range(len(prepared) - 1)):
            raise ExportError(f"{cell_name}/{hz}: duplicate knot gains")
        if not any(row["is_parent"] for row in prepared):
            raise ExportError(f"{cell_name}/{hz}: missing parent knot")
        knots_out[str(hz)] = prepared
    if len(parent_gains) != 1:
        raise ExportError(f"{cell_name}: parent gain not consistent across anchors")
    return knots_out, next(iter(parent_gains))


def _extract_coefficients(source_root: Path, cell_name: str) -> list[dict[str, Any]]:
    entries = []
    for _sid, cell, gain, filename in SOURCE_COEFFICIENTS:
        if cell != cell_name:
            continue
        path = source_root / "r" / "assets" / filename
        raw = _read_json(path)
        if raw.get("schema") != "67q-coefficients/1":
            raise ExportError(f"{filename}: wrong coefficient schema")
        if raw.get("cell") != cell_name or raw.get("gain") != gain:
            raise ExportError(f"{filename}: cell/gain mismatch")
        if raw.get("status") != "ok" or raw.get("reasons") != []:
            raise ExportError(f"{filename}: coefficient status is not ok")
        h = raw.get("h")
        if isinstance(h, bool) or not isinstance(h, (int, float)) or float(h) != dp.DESIGN_H:
            raise ExportError(f"{filename}: incompatible h {h!r}")
        if float(raw.get("coordinate_limit_db", -1)) != dp.COORDINATE_LIMIT_DB:
            raise ExportError(f"{filename}: coordinate limit mismatch")
        if float(raw.get("combination_l1_limit_db", -1)) != dp.COMBINATION_L1_LIMIT_DB:
            raise ExportError(f"{filename}: combination L1 limit mismatch")
        if raw.get("linear_terms") != list(dp.LINEAR_TERMS):
            raise ExportError(f"{filename}: linear term order mismatch")
        if raw.get("quadratic_terms") != list(dp.QUADRATIC_TERMS):
            raise ExportError(f"{filename}: quadratic term order mismatch")
        if raw.get("n_design_points") != 19 or raw.get("frozen_before_scoring") is not True:
            raise ExportError(f"{filename}: incomplete or unfrozen coefficient design")
        linear = raw.get("linear")
        quadratic = raw.get("quadratic")
        if not isinstance(linear, list) or len(linear) != dp.BIN_COUNT:
            raise ExportError(f"{filename}: linear dimensions invalid")
        if not isinstance(quadratic, list) or len(quadratic) != dp.BIN_COUNT:
            raise ExportError(f"{filename}: quadratic dimensions invalid")
        for k, row in enumerate(linear):
            if not isinstance(row, list) or len(row) != 3 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(float(v)) for v in row):
                raise ExportError(f"{filename}: invalid linear row {k}")
        for k, row in enumerate(quadratic):
            if not isinstance(row, list) or len(row) != 9 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(float(v)) for v in row):
                raise ExportError(f"{filename}: invalid quadratic row {k}")
        entries.append({
            "gain": gain,
            "h": float(h),
            "coordinate_limit_db": dp.COORDINATE_LIMIT_DB,
            "combination_l1_limit_db": dp.COMBINATION_L1_LIMIT_DB,
            "linear": linear,
            "quadratic": quadratic,
        })
    entries.sort(key=lambda row: row["gain"])
    return entries


def build_asset(source_root: str | Path) -> dict[str, Any]:
    """Validate frozen source pins and return the deterministic asset mapping."""
    source_root = Path(source_root)
    if not source_root.is_dir():
        raise ExportError(f"source root not found: {source_root}")
    q2_dir = source_root / "q2"
    r_dir = source_root / "r"
    q2_manifest_path = q2_dir / "freeze_manifest.json"
    r_freeze_path = r_dir / "build_freeze.json"
    q2_manifest_sha = sha256_file(q2_manifest_path)
    r_freeze_sha = sha256_file(r_freeze_path)
    if q2_manifest_sha != Q2_FREEZE_SHA256:
        raise ExportError(f"Q2 freeze pin mismatch: {q2_manifest_sha}")
    if r_freeze_sha != R_BUILD_FREEZE_SHA256:
        raise ExportError(f"R build freeze pin mismatch: {r_freeze_sha}")
    q2_manifest = _read_json(q2_manifest_path)
    r_freeze = _read_json(r_freeze_path)
    if q2_manifest.get("h") != dp.DESIGN_H or r_freeze.get("h") != dp.DESIGN_H:
        raise ExportError("frozen design h is not 13 dB")
    if float(q2_manifest.get("coordinate_limit_db", -1)) != dp.COORDINATE_LIMIT_DB:
        raise ExportError("Q2 coordinate limit mismatch")
    if float(q2_manifest.get("combination_l1_limit_db", -1)) != dp.COMBINATION_L1_LIMIT_DB:
        raise ExportError("Q2 combination L1 limit mismatch")

    r_asset_files = {
        "calibration_candidate.json": r_dir / "assets" / "calibration_candidate.json",
        "predict_knees.py": r_dir / "assets" / "predict_knees.py",
        "predict_driven.py": r_dir / "assets" / "predict_driven.py",
        "protocol.json": r_dir / "assets" / "protocol.json",
    }
    for _sid, _cell, _gain, filename in SOURCE_COEFFICIENTS:
        r_asset_files[filename] = r_dir / "assets" / filename
    source_hashes: dict[str, str] = {}
    for filename, path in r_asset_files.items():
        got = sha256_file(path)
        want = r_freeze.get("files", {}).get(f"assets/{filename}")
        if want is None or got != want:
            raise ExportError(f"R build freeze asset pin mismatch for {filename}")
        source_hashes[filename] = got
    q2_files = q2_manifest.get("original_files_sha256", {})
    for filename in ("calibration_candidate.json", "clean_3500.json", "clean_6000.json",
                     "clean_8000.json", "high_12000.json", "high_13500.json",
                     "predict_driven.py", "predict_knees.py", "protocol.json"):
        if source_hashes[filename] != q2_files.get(f"assets/{filename}"):
            raise ExportError(f"Q2 original pin mismatch for {filename}")
    for sid in ("high_8000", "high_10000"):
        entry = q2_manifest.get("new_settings", {}).get(sid, {})
        filename = f"{sid}.json"
        if source_hashes[filename] != entry.get("coefficient_sha256"):
            raise ExportError(f"Q2 new-setting pin mismatch for {sid}")

    calibration_path = r_asset_files["calibration_candidate.json"]
    calibration = _read_json(calibration_path)
    if calibration.get("schema") != "67n-portable-calibration-candidate/1":
        raise ExportError("source calibration schema mismatch")
    if calibration.get("binary_rate_hz") != dp.RATE_HZ or calibration.get("bins") != dp.BIN_COUNT:
        raise ExportError("source calibration binary rate/bin count mismatch")
    if calibration.get("drive_interpolation_hz") != list(dp.DRIVE_HZ):
        raise ExportError("source drive interpolation frequencies mismatch")
    if calibration.get("headline_drive_anchor_hz") != [float(hz) for hz in dp.ANCHORS_HZ]:
        raise ExportError("source headline anchors mismatch")
    cells_raw = calibration.get("cells")
    if not isinstance(cells_raw, dict) or set(cells_raw) != set(dp.EXPECTED_CELL_SETTINGS):
        raise ExportError("source cells must be exactly clean and high")

    cells_out: dict[str, Any] = {}
    coefficient_hashes: dict[str, str] = {}
    for cell_name in sorted(dp.EXPECTED_CELL_SETTINGS):
        cell_raw = cells_raw[cell_name]
        support = dp.EXPECTED_CELL_SETTINGS[cell_name]
        if cell_raw.get("cell") != cell_name:
            raise ExportError(f"{cell_name}: source cell name mismatch")
        if (cell_raw.get("ds"), cell_raw.get("definition")) != (support["ds"], support["definition"]):
            raise ExportError(f"{cell_name}: source DS/Definition mismatch")
        if tuple(cell_raw.get("accepted_playback_gate", [])) != support["accepted_playback_gate"]:
            raise ExportError(f"{cell_name}: source gate policy mismatch")
        if cell_raw.get("cab_enable") != support["cab_enable"]:
            raise ExportError(f"{cell_name}: source cab routing mismatch")
        if tuple(cell_raw.get("unit_1536", [])) != support["unit_1536"]:
            raise ExportError(f"{cell_name}: source unit_1536 mismatch")
        if cell_raw.get("flat_drive_sha256") != support["flat_drive_sha256"]:
            raise ExportError(f"{cell_name}: source flat drive digest mismatch")
        if cell_raw.get("parent_record_sha256") != support["parent_record_sha256"]:
            raise ExportError(f"{cell_name}: source parent record digest mismatch")
        if (cell_raw.get("amp_volume"), cell_raw.get("rig_volume")) != (
                support["amp_volume"], support["rig_volume"]):
            raise ExportError(f"{cell_name}: source nominal volumes mismatch")
        knots_out, parent_gain = _extract_knots(cell_raw, cell_name)
        if parent_gain != support["parent_gain"]:
            raise ExportError(f"{cell_name}: parent gain mismatch")
        coefficients = _extract_coefficients(source_root, cell_name)
        if tuple(row["gain"] for row in coefficients) != support["calibrated_gains"]:
            raise ExportError(f"{cell_name}: coefficient gain coverage mismatch")
        cells_out[cell_name] = {
            "cell": cell_name,
            "h": dp.DESIGN_H,
            "settings": {
                "ds": support["ds"],
                "definition": support["definition"],
                "accepted_playback_gate": list(support["accepted_playback_gate"]),
                "cab_enable": support["cab_enable"],
                "unit_1536": list(support["unit_1536"]),
                "flat_drive_sha256": support["flat_drive_sha256"],
                "parent_record_sha256": support["parent_record_sha256"],
                "amp_volume": support["amp_volume"],
                "rig_volume": support["rig_volume"],
            },
            "parent_gain": parent_gain,
            "knots": knots_out,
            "coefficients": coefficients,
        }
        for _sid, c, gain, filename in SOURCE_COEFFICIENTS:
            if c == cell_name:
                coefficient_hashes[f"{c}:{gain}"] = source_hashes[filename]

    ranges_raw = calibration.get("nam_development_ranges_dbfs", {})
    ranges_out = {}
    for hz in dp.ANCHORS_HZ:
        item = ranges_raw.get(str(hz))
        if not isinstance(item, dict):
            raise ExportError(f"source missing NAM development range for {hz} Hz")
        lo = item.get("min_dbfs")
        hi = item.get("max_dbfs")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(float(v)) for v in (lo, hi)) or float(lo) > float(hi):
            raise ExportError(f"source invalid NAM development range for {hz} Hz")
        ranges_out[str(hz)] = {"min_dbfs": float(lo), "max_dbfs": float(hi)}

    first_coeff = _read_json(r_asset_files["clean_3500.json"])
    driven_model_version = first_coeff.get("model_version")
    knee_model_version = calibration.get("module_version")
    if not isinstance(driven_model_version, str) or not isinstance(knee_model_version, str):
        raise ExportError("source model versions missing")

    asset = {
        "schema": dp.CALIBRATION_SCHEMA,
        "asset_version": dp.ASSET_VERSION,
        "binary_rate_hz": dp.RATE_HZ,
        "bins": dp.BIN_COUNT,
        "bin_hz_formula": "i * 44100 / 512",
        "drive_interpolation_hz": list(dp.DRIVE_HZ),
        "required_anchor_hz": list(dp.ANCHORS_HZ),
        "linear_terms": list(dp.LINEAR_TERMS),
        "quadratic_terms": list(dp.QUADRATIC_TERMS),
        "h": dp.DESIGN_H,
        "coordinate_limit_db": dp.COORDINATE_LIMIT_DB,
        "combination_l1_limit_db": dp.COMBINATION_L1_LIMIT_DB,
        "probe_valid_range_dbfs": list(dp.PROBE_VALID_RANGE_DBFS),
        "model_versions": {
            "knee": knee_model_version,
            "driven": driven_model_version,
        },
        "units": dict(dp.UNITS),
        "supported_routes": {
            "direct_amp": {"authorized": True, "reason": None},
            "cab_on": {"authorized": False, "reason": "cab_route_not_validated"},
        },
        "nam_development_ranges_dbfs": ranges_out,
        "provenance": {
            "q2_freeze_sha256": Q2_FREEZE_SHA256,
            "r_build_freeze_sha256": R_BUILD_FREEZE_SHA256,
            "source_protocol_sha256": source_hashes["protocol.json"],
            "source_calibration_sha256": source_hashes["calibration_candidate.json"],
            "source_predict_knees_sha256": source_hashes["predict_knees.py"],
            "source_predict_driven_sha256": source_hashes["predict_driven.py"],
            "source_coefficients_sha256": dict(sorted(coefficient_hashes.items())),
            "algorithm": {
                "bin_centres": "hz[i] = i * 44100 / 512 for i=0..255; DC bin 0 fixed 0",
                "drive_interpolation": "linear in log2(hz) with zero at 220 and 3520 Hz through anchors 440/880/1760",
                "anchor_rule": "drive anchor dB = predicted stock KRIG knee dBFS - measured NAM knee dBFS",
                "knee_interpolation": "linear in Gain between strictly increasing stock-knee knots; no extrapolation",
                "gain_coefficients": (
                    "linear interpolation in Gain inside the same selected cell bracket; "
                    "no extrapolation"
                ),
                "quadratic_change": (
                    "c1*x1+c2*x2+c3*x3+q11*x1^2+q22*x2^2+q33*x3^2+"
                    "q12*x1*x2+q13*x1*x3+q23*x2*x3"
                ),
                "domain_guard": (
                    "pass only if max|x_i| <= 13 dB AND sum|x_i| <= 26 dB; "
                    "else stock fallback; no projection"
                ),
                "flat_change": (
                    "predicted flat-response change only; absolute baseline composition "
                    "is E's responsibility"
                ),
            },
            "redistribution": (
                "derived numerical calibration constants and algorithm provenance only; "
                "no models, audio, raw recordings, subject IDs, or paths"
            ),
        },
        "cells": cells_out,
    }
    _check_finite(asset, "asset")
    # Validate with the runtime loader before returning/publishing.
    validated = dp.validate_calibration(asset)
    asset["_validated_sha256"] = validated.asset_sha256
    asset.pop("_validated_sha256")
    return asset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path,
                        help="explicit local 67-frequency-aware-gain research directory")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "char" / "drive_correction_v1.json",
                        help="output calibration asset path")
    parser.add_argument("--check", action="store_true",
                        help="verify existing output equals deterministic export bytes")
    args = parser.parse_args(argv)
    asset = build_asset(args.source_root)
    payload = serialize_asset(asset)
    if args.check:
        try:
            existing = args.out.read_bytes()
        except OSError as exc:
            raise SystemExit(f"cannot read existing output: {exc}") from exc
        if existing != payload:
            raise SystemExit("existing calibration asset differs from deterministic export")
        print(f"ok {args.out} bytes={len(payload)} sha256={sha256_bytes(payload)}")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    print(f"wrote {args.out} bytes={len(payload)} sha256={sha256_bytes(payload)}")
    print(f"asset_sha256={asset_content_sha256(asset)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
