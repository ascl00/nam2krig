#!/usr/bin/env python3
"""Deterministic exporter for the versioned single-cell calibration asset v2.

The frozen fit/export spec is an explicit input file containing numerical
knots, supports and provenance digests only.  This tool fills the fixed schema
metadata from :mod:`nam2krig.calibration.loader`, validates the result, builds the
asset twice independently from fresh copies of the spec, and refuses unless
both canonical byte streams are identical.  It never embeds private paths,
captured rig banks or renderer dependencies in the asset.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nam2krig.calibration import loader as v2  # noqa: E402


class ExportError(RuntimeError):
    """The export spec failed validation or deterministic build."""


def _read_spec(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read export spec {path.name}: {exc}") from exc
    try:
        data = v2._v2_parse_strict_json(raw)
    except v2.DenseAssetV2Error as exc:
        raise ExportError(f"invalid export spec JSON: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"routes", "deep_cut_corrections"}:
        raise ExportError("export spec must be an object with exactly the 'routes' and 'deep_cut_corrections' keys")
    return data


def export_once(spec_bytes: bytes) -> bytes:
    try:
        spec = v2._v2_parse_strict_json(spec_bytes)
    except v2.DenseAssetV2Error as exc:
        raise ExportError(f"invalid export spec JSON: {exc}") from exc
    if not isinstance(spec, dict) or set(spec) != {"routes", "deep_cut_corrections"}:
        raise ExportError("export spec must be an object with exactly the 'routes' and 'deep_cut_corrections' keys")
    try:
        asset = v2.build_calibration_v2(spec)
        return v2.serialize_dense_v2(asset)
    except v2.DenseAssetV2Error as exc:
        raise ExportError(f"v2 asset validation failed: {exc}") from exc


def build_asset_bytes(spec_path: str | Path) -> tuple[bytes, str]:
    path = Path(spec_path)
    spec_bytes = path.read_bytes()
    first = export_once(spec_bytes)
    second = export_once(spec_bytes)
    if first != second:
        raise ExportError("deterministic double export produced different bytes")
    digest = hashlib.sha256(first).hexdigest()
    if digest != hashlib.sha256(second).hexdigest():
        raise ExportError("double export digest mismatch")
    parsed = v2._v2_parse_strict_json(first)
    if v2._v2_canonical_bytes(parsed) != first:
        raise ExportError("exported bytes are not canonical")
    v2.load_dense_v2_bytes(first, digest) if hasattr(v2, "load_dense_v2_bytes") else None
    return first, digest


def write_asset(spec_path: str | Path, out_path: str | Path) -> str:
    data, digest = build_asset_bytes(spec_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    # load back strictly from disk with the pinned digest
    v2.load_dense_v2(out, digest)
    return digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=None, help="frozen fit/export parts JSON")
    ap.add_argument("--out", default=str(ROOT / "src/nam2krig/calibration/assets" / v2.V2_ASSET_FILENAME))
    ap.add_argument("--check-only", action="store_true",
                    help="verify existing output equals deterministic export without writing")
    args = ap.parse_args(argv)
    if not args.parts:
        ap.error("--parts is required")
    data, digest = build_asset_bytes(args.parts)
    out = Path(args.out)
    if args.check_only:
        if not out.is_file() or out.read_bytes() != data:
            raise ExportError("existing asset does not match deterministic export")
        v2.load_dense_v2(out, digest)
        print(f"ok {digest} {out}")
        return 0
    written = write_asset(args.parts, out)
    if written != digest:
        raise ExportError("written digest mismatch")
    print(f"{written} {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
