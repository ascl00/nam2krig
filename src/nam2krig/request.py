#!/usr/bin/env python3
"""The typed request and the derived run paths.

The immutable request contains only supported conversion inputs.

Path resolution and every collision check live here too, before any write: a
refusal can still write a report, so an output must never alias an input -- and
the checks run before that report exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nam2krig.errors import CompositionRefusal, Refusal
from nam2krig.io_utils import jsonable, txn_path
from nam2krig.audio_validation import source_path_for_output

PACKAGED_ASSET_FILENAME = "dense_predictor_v1.json"

#: The checkout root this package ships in. Every repo-relative default -- the vendor
#: NAM core renderer, the shipped calibration table, the reference fixtures -- resolves
#: against it, so a run works from any working directory. This is the single owner: the
#: CLI and the pipeline import these names instead of recomputing them -- they drifted
#: apart once already when both sides kept their own copy.
ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "calibration" / "assets"
NAM_CORE = ROOT / "vendor" / "NeuralAmpModelerPlugin" / "NeuralAmpModelerCore" / "build" / "tools" / "render"
SHIPPED_TABLE = ASSETS / "table.json"
DEFAULT_DI = ROOT / "fixtures" / "di441.wav"
DEFAULT_PROBE = ASSETS / "probe.wav"


@dataclass(frozen=True, kw_only=True)
class Request:
    nam: Path
    out: Path
    cab: str = "auto"
    instrument: str | None = None
    verbose: bool = False
    report_json: Path | None = None
    di: Path = DEFAULT_DI
    nam_core: Path | None = None
    work: Path | None = None
    strict_rail: bool = False
    no_metadata: bool = False
    probe: Path = DEFAULT_PROBE


def _inputs(request: Request, nam_core: Path | None):
    di_source = source_path_for_output(request.di) if request.di is not None else None
    return (("--nam", request.nam), ("--di", request.di),
            ("the verified DI source", di_source),
            ("--probe", request.probe), ("--nam-core", nam_core))


@dataclass(frozen=True, kw_only=True)
class ResolvedPaths:
    """Every path the run touches, derived once from the request."""

    out: Path
    report_json: Path
    provenance: Path
    work: Path
    build: Path  # sibling temp file; renamed over `out` only after verification


def _same_file(a, b) -> bool:
    """True when two paths resolve to the same file (a missing target still resolves)."""
    try:
        return Path(a).resolve() == Path(b).resolve() or Path(a).samefile(b)
    except OSError:
        return False


def check_input_collision(paths: ResolvedPaths, label: str, value) -> None:
    """Refuse when an output aliases an input. Symlink/hard-link aliases included."""
    for side_label, side in (("--out", paths.out), ("--json", paths.report_json),
                             ("the provenance path", paths.provenance),
                             ("the build path", paths.build)):
        if _same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; the "
                          f"converter would overwrite an input. Choose another path.")


def resolve_paths(req: Request, nam_core: Path | None = None) -> ResolvedPaths:
    """Derive out/report/provenance/work/build once and check every collision.

    Refusals can also write reports, so the collision checks must run before
    any write. Symlink and hard-link aliases are detected (`_same_file`), and
    an output may never alias an input — including the **effective renderer**
    when given. check_conversion_paths also protects packaged assets.
    """
    out = req.out
    paths = ResolvedPaths(
        out=out,
        report_json=req.report_json if req.report_json is not None
        else out.with_suffix(out.suffix + ".json"),
        provenance=out.with_suffix(out.suffix + ".provenance.txt"),
        work=req.work if req.work is not None else out.parent / (out.stem + "_work"),
        build=out.with_name(f".{out.name}.{os.getpid()}.partial"),
    )
    outputs = (("--out", paths.out), ("--json", paths.report_json),
               ("the provenance path", paths.provenance))
    for i, (label, path) in enumerate(outputs):
        for other_label, other in outputs[:i]:
            if _same_file(path, other):
                raise Refusal(f"{label} {path} is the same file as {other_label} {other}. "
                              "Choose separate output paths.")

    for label, value in _inputs(req, nam_core):
        if value is None:
            continue
        check_input_collision(paths, label, value)
    return paths


# --------------------------------------------------------------------------- conversion request validation and paths
def same_file(a: Any, b: Any) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve() or Path(a).samefile(b)
    except OSError:
        return False


def packaged_calibration_file(name: str) -> Path:
    return Path(__file__).resolve().parent / "calibration" / "assets" / name


def resolved_asset_paths(assets: Any) -> dict[str, Path | None]:
    return {
        "v2_asset": Path(assets.v2_asset_path),
        "table": Path(assets.table_path),
        "rig_defaults": Path(assets.defaults_path),
        "direct_rig_assets": Path(assets.direct_asset_path),
        "c80_preset": Path(assets.c80_asset_path),
        "predictor_asset": packaged_calibration_file(PACKAGED_ASSET_FILENAME),
    }


def check_conversion_paths(request: Request, nam_core: Path,
                                assets: Any) -> ResolvedPaths:
    """Resolve all paths and reject output/input/work/asset aliases before writing."""
    paths = resolve_paths(request, nam_core=nam_core)  # raises errors.Refusal
    txn_file = txn_path(Path(paths.out))
    reserved_outputs = (
        ("--out", paths.out),
        ("--json", paths.report_json),
        ("the provenance path", paths.provenance),
        ("the build path", paths.build),
        ("the publication transaction path", txn_file),
    )
    for i, (label, path) in enumerate(reserved_outputs):
        for other_label, other in reserved_outputs[:i]:
            if same_file(path, other):
                raise Refusal(f"{label} {path} is the same file as {other_label} {other}; "
                              "choose separate output paths.")
    for label, value in _inputs(request, nam_core):
        if value is not None:
            resolve_input_collision(paths, label, value)
    asset_paths = resolved_asset_paths(assets)
    for label, path in asset_paths.items():
        if path is not None:
            resolve_input_collision(paths, label, path)
    work = Path(paths.work)
    outputs = reserved_outputs
    if work.exists() and not work.is_dir():
        raise Refusal(f"--work {work} exists and is not a directory; choose a work directory")
    for label, output in outputs:
        if same_file(work, output):
            raise Refusal(f"{label} {output} is the same file as --work {work}. "
                          "Choose separate output and work paths.")
        for name in ("renders.json", "di_48000.wav", "nam_48000.wav", "nam_44100.wav",
                     "probe_m30.wav", "probe_48000.wav", "nam_probe_48000.wav",
                     "dense_knees", "dense_retry_knees", "rail_check"):
            if same_file(output, work / name):
                raise Refusal(f"{label} {output} aliases the work file {work / name}; "
                              "choose another output path.")
    for label, value in _inputs(request, nam_core):
        if value is not None and same_file(work, value):
            raise Refusal(f"--work {work} aliases the input {label} {value}; "
                          "choose another work path.")
    return paths


def resolve_input_collision(paths: ResolvedPaths, label: str, value: Any) -> None:
    for side_label, side in (("--out", paths.out), ("--json", paths.report_json),
                             ("the provenance path", paths.provenance),
                             ("the build path", paths.build),
                             ("the publication transaction path",
                              txn_path(Path(paths.out)))):
        if same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; "
                          "the converter would overwrite an input or asset. Choose another path.")


def request_summary(request: Request, paths: ResolvedPaths, nam_core: Path) -> dict[str, Any]:
    # Preserve version-1 report defaults for consumers of the original schema.
    out = dict(table=str(SHIPPED_TABLE), container=None, cab_preset=None,
               record_json=None, record_eq_json=None, asset_root=None, rate=44100,
               ds=8192, drive="flat", cell="auto", gain="auto", fixed_gain=None,
               h3_offset_db=0.0, volume_db=0.0, gate=None, clean_ds=None,
               hot_clean=True, hot_clean_cut=0.7, record_fit=False, fit_record=False,
               force=False, strict_record=False, strict_envelope=False,
               drive_correction=False, dense_drive=None, single_cell=False)
    out.update({key: jsonable(value) for key, value in vars(request).items()
                if key != "verbose"})
    out["out"] = str(paths.out)
    out["report_json"] = str(paths.report_json)
    out["provenance"] = str(paths.provenance)
    out["work"] = str(paths.work)
    out["nam_core"] = str(nam_core)
    return out


def report_path_is_safe(request: Request, report_path: Path, out_path: Path,
                         nam_core: Path, assets: Any) -> bool:
    """True when a refusal report would not overwrite any input or the existing rig."""
    candidates: list[tuple[str, Any]] = [
        *_inputs(request, nam_core),
        ("existing --out", out_path),
        ("the publication transaction path", txn_path(out_path)),
    ]
    for label, path in resolved_asset_paths(assets).items():
        candidates.append((label, path))
    return all(not (path is not None and same_file(report_path, path))
               for _label, path in candidates)


def validate_request_options(request: Request) -> None:
    if request.instrument not in (None, "guitar", "bass", "acoustic"):
        raise CompositionRefusal(
            "invalid_instrument", stage="outcome",
            detail=f"unsupported instrument {request.instrument!r}")
    if request.cab not in ("auto", "off", "on"):
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="route",
            detail=f"unsupported cabinet mode {request.cab!r}")


def extract_paths(request: Request, nam_core: Path) -> ResolvedPaths:
    """Best-effort path summary used only for a pre-write collision refusal."""
    out = Path(request.out)
    return ResolvedPaths(
        out=out,
        report_json=(Path(request.report_json) if request.report_json is not None
                     else out.with_suffix(out.suffix + ".json")),
        provenance=out.with_suffix(out.suffix + ".provenance.txt"),
        work=(Path(request.work) if request.work is not None
              else out.parent / (out.stem + "_work")),
        build=out.with_name(f".{out.name}.candidate.partial"),
    )
