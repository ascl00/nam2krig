#!/usr/bin/env python3
"""Deterministic exporter for the packaged dense-response predictor asset.

The input ``--parts`` file contains only generic calibrated numerical data:
``{"routes": {"C80": [{effective_gain, basis_drives, basis_responses,
central_slopes}, ...], "Direct": [...]}}``.  Schema metadata, units, protocol,
operating-law identity, interpolation/solver/warning policies and all internal
digests are filled by :mod:`nam2krig.calibration.loader`; caller text is never
trusted for those fields.  The exporter builds twice and refuses unless both
canonical byte streams are identical.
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

from nam2krig.calibration import loader as pl  # noqa: E402

DEFAULT_OUT = ROOT / "src" / "nam2krig" / "calibration" / "assets" / pl.ASSET_FILENAME


class ExportError(RuntimeError):
    """The parts file failed validation or deterministic build."""


def _read_parts(path: Path) -> Any:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read parts JSON {path.name}: {exc}") from exc
    try:
        return pl._parse_strict_json(raw)
    except pl.PredictorCalibrationError as exc:
        raise ExportError(f"invalid parts JSON: {exc}") from exc


def export_once(parts: Any) -> bytes:
    try:
        return pl.serialize_predictor_asset(pl.build_predictor_asset(parts))
    except pl.PredictorCalibrationError as exc:
        raise ExportError(f"predictor asset validation failed: {exc}") from exc


def build_asset_bytes(parts_path: str | Path) -> tuple[bytes, str]:
    parts = _read_parts(Path(parts_path))
    first = export_once(parts)
    second = export_once(parts)
    if first != second:
        raise ExportError("deterministic double export produced different bytes")
    digest = hashlib.sha256(first).hexdigest()
    if digest != hashlib.sha256(second).hexdigest():
        raise ExportError("double export digest mismatch")
    parsed = pl._parse_strict_json(first)
    if pl._canonical_bytes(parsed) != first:
        raise ExportError("exported bytes are not canonical")
    loaded = pl.load_predictor_asset_bytes(first, digest)
    if loaded.asset_sha256 != digest:
        raise ExportError("loaded digest mismatch")
    return first, digest


def write_asset(parts_path: str | Path, out_path: str | Path) -> str:
    data, digest = build_asset_bytes(parts_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    pl.load_predictor_asset(out, digest)
    return digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="generic predictor parts JSON")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--check-only", action="store_true",
                    help="verify output equals deterministic export without writing")
    args = ap.parse_args(argv)
    data, digest = build_asset_bytes(args.parts)
    out = Path(args.out)
    if args.check_only:
        if not out.is_file() or out.read_bytes() != data:
            raise ExportError("existing predictor asset does not match deterministic export")
        pl.load_predictor_asset(out, digest)
        print(f"ok {digest} {out}")
        return 0
    written = write_asset(args.parts, out)
    if written != digest:
        raise ExportError("written digest mismatch")
    print(f"{written} {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
