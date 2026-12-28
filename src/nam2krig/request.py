#!/usr/bin/env python3
"""The typed request and the derived run paths.

`Request` holds *requested* values only -- omitted options stay None (for example
`instrument`, which a custom container may later supply). Effective settings (the
cabinet `auto` resolves to, the cell a cascade picks, retry chains) are derived
with `dataclasses.replace`; the original request is never mutated. The command
line keeps its own parsing; this module is the contract the converter consumes.

Path resolution and every collision check live here too, before any write: a
refusal can still write a report, so an output must never alias an input -- and
the checks run before that report exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from nam2krig import contracts as a
from nam2krig.errors import CompositionRefusal, Refusal
from nam2krig.io_utils import jsonable, sha256_file, txn_path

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
    """One conversion as requested on the command line."""

    # inputs and assets
    nam: Path
    di: Path
    probe: Path
    table: Path
    container: Path | None
    cab_preset: Path | None
    record_json: Path | None
    record_eq_json: Path | None
    # outputs
    out: Path
    report_json: Path | None
    work: Path | None
    # runtime paths (None = the repository default, resolved once per run)
    nam_core: Path | None
    asset_root: Path | None
    # signal chain and cell/gain policy
    rate: int
    ds: int
    cab: str
    drive: str
    cell: str
    gain: str
    fixed_gain: int | None
    h3_offset_db: float
    volume_db: float
    gate: int | None
    clean_ds: int | None
    hot_clean: bool
    hot_clean_cut: float
    record_fit: bool
    fit_record: bool
    # policy switches and report knobs
    force: bool
    strict_record: bool
    strict_envelope: bool
    strict_rail: bool
    verbose: bool
    instrument: str | None
    no_metadata: bool
    drive_correction: bool = False
    dense_drive: bool | None = None
    #: Compatibility spelling retained from the old opt-in path.  Since 93G the
    #: validated single-cell pipeline is the default for ordinary CLI and Python
    #: conversions regardless of this value; legacy ``convert_legacy`` still
    #: reads it only when that non-default entrypoint is called explicitly.
    single_cell: bool = False

    @property
    def use_dense_drive(self) -> bool:
        """Legacy automatic dense-drive predicate (used by the retained legacy
        pipeline only; the default pipeline always measures dense knees).
        """
        if self.dense_drive is not None:
            return self.dense_drive
        return not self.drive_correction and self.drive == "flat" and self.record_json is None

    @property
    def use_single_cell(self) -> bool:
        """Legacy opt-in predicate; not used for routing by the default pipeline."""
        return bool(self.single_cell)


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
                             ("the provenance path", paths.provenance)):
        if _same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; the "
                          f"converter would overwrite an input. Choose another path.")


def resolve_paths(req: Request, nam_core: Path | None = None) -> ResolvedPaths:
    """Derive out/report/provenance/work/build once and check every collision.

    Refusals can also write reports, so the collision checks must run before
    any write. Symlink and hard-link aliases are detected (`_same_file`), and
    an output may never alias an input — including the **effective renderer**
    when given (cabinet assets are checked where they become effective, in
    the converter's input stage, because only the loaded table can select them).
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

    for label, value in (("--nam", req.nam), ("--di", req.di), ("--probe", req.probe),
                         ("--table", req.table), ("--container", req.container),
                         ("--cab-preset", req.cab_preset), ("--record-json", req.record_json),
                         ("--record-eq-json", req.record_eq_json),
                         ("--nam-core", nam_core)):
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


def resolved_table_path(request: Request, assets: Any) -> Path:
    """Resolve the request table path while allowing the packaged default.

    The legacy default ``nam2krig.request.SHIPPED_TABLE`` is a checkout path;
    in a non-editable install it does not exist.  When the caller left that
    default untouched, resolve the packaged calibration table instead.
    An explicit custom table path is validated by digest and never silently
    replaced.
    """

    requested = Path(request.table)
    if same_file(requested, SHIPPED_TABLE) or str(requested) == str(SHIPPED_TABLE):
        if requested.is_file():
            return requested
        if Path(assets.table_path).is_file():
            return Path(assets.table_path)
    return requested


def resolved_asset_paths(request: Request, assets: Any) -> dict[str, Path | None]:
    return {
        "v2_asset": Path(assets.v2_asset_path),
        "table": resolved_table_path(request, assets),
        "rig_defaults": Path(assets.defaults_path),
        "direct_rig_assets": Path(assets.direct_asset_path),
        "c80_preset": Path(assets.c80_asset_path),
        "predictor_asset": packaged_calibration_file(PACKAGED_ASSET_FILENAME),
    }


def check_conversion_paths(request: Request, nam_core: Path,
                                assets: Any) -> ResolvedPaths:
    """Resolve all paths and reject output/input/work/asset aliases before writing."""
    # Resolve without the legacy dense/single-cell collision branches: the new
    # path does not load those assets, and this keeps it from importing legacy
    # single-cell modules even if an API caller sets ``single_cell=True``.
    path_request = replace(request, drive_correction=False, dense_drive=False,
                           single_cell=False)
    paths = resolve_paths(path_request, nam_core=nam_core)  # raises errors.Refusal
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
    for label, value in (("--nam", request.nam), ("--di", request.di),
                         ("--probe", request.probe), ("--table", request.table),
                         ("--container", request.container),
                         ("--cab-preset", request.cab_preset),
                         ("--record-json", request.record_json),
                         ("--record-eq-json", request.record_eq_json),
                         ("--nam-core", nam_core)):
        if value is not None:
            resolve_input_collision(paths, label, value)
    asset_paths = resolved_asset_paths(request, assets)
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
    for label, value in (("--nam", request.nam), ("--di", request.di),
                         ("--probe", request.probe), ("--table", request.table),
                         ("--cab-preset", request.cab_preset),
                         ("--nam-core", nam_core)):
        if value is not None and same_file(work, value):
            raise Refusal(f"--work {work} aliases the input {label} {value}; "
                          "choose another work path.")
    return paths


def resolve_input_collision(paths: ResolvedPaths, label: str, value: Any) -> None:
    for side_label, side in (("--out", paths.out), ("--json", paths.report_json),
                             ("the provenance path", paths.provenance),
                             ("the publication transaction path",
                              txn_path(Path(paths.out)))):
        if same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; "
                          "the converter would overwrite an input or asset. Choose another path.")


def request_summary(request: Request, paths: ResolvedPaths, nam_core: Path) -> dict[str, Any]:
    out = {}
    for name in ("nam", "di", "probe", "table", "container", "cab_preset",
                 "record_json", "record_eq_json", "out", "report_json", "work",
                 "nam_core", "asset_root", "rate", "ds", "cab", "drive", "cell",
                 "gain", "fixed_gain", "h3_offset_db", "volume_db", "gate",
                 "clean_ds", "hot_clean", "hot_cut", "hot_clean_cut", "record_fit",
                 "fit_record", "force", "strict_record", "strict_envelope",
                 "strict_rail", "instrument", "no_metadata", "drive_correction",
                 "dense_drive", "single_cell"):
        if name == "hot_cut":
            continue
        if hasattr(request, name):
            out[name] = jsonable(getattr(request, name))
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
        ("--nam", request.nam), ("--di", request.di), ("--probe", request.probe),
        ("--table", request.table), ("--container", request.container),
        ("--cab-preset", request.cab_preset), ("--record-json", request.record_json),
        ("--record-eq-json", request.record_eq_json), ("--nam-core", nam_core),
        ("existing --out", out_path),
        ("the publication transaction path", txn_path(out_path)),
    ]
    for label, path in resolved_asset_paths(request, assets).items():
        candidates.append((label, path))
    return all(not (path is not None and same_file(report_path, path))
               for _label, path in candidates)


def validate_request_options(request: Request, assets: Any) -> None:
    """Strict option handling for the private single-cell path.

    Explicit legacy options that would silently change this path are refused
    with a stable code instead of ignored.  Only the options that remain binding
    in the new design are accepted (``--strict-rail``, ``--instrument``,
    ``--no-metadata``, ``--verbose``, ``--json``, ``--work``, ``--cab`` and a
    digest-validated C80 preset; see the handover for unresolved options).
    """
    if request.drive_correction:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--drive-correction is a legacy strategy option and is not available "
                   "in the single-cell conversion path")
    if request.dense_drive is not None:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="explicit --dense-drive/--no-dense-drive is a legacy strategy option and "
                   "is not available in the single-cell conversion path")
    if request.record_json is not None:
        raise CompositionRefusal(
            "unsupported_supplied_record_pending_validation", stage="outcome",
            detail="--record-json supplied records are not supported in the single-cell path; "
                   "a supplied record is a Direct-Amp artifact and requires compatibility review")
    if request.record_eq_json is not None:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--record-eq-json is not supported in the single-cell path")
    if request.record_fit:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--record-fit is not supported in the single-cell path")
    if request.fit_record:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--fit-record is deprecated and is not supported in the single-cell path; "
                   "range fitting is not part of this conversion")
    if (request.fixed_gain is not None or request.gain != "auto"
            or request.cell != "auto" or request.clean_ds is not None
            or int(request.ds) != 8192):
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="manual operating-point options (--fixed-gain/--gain/--cell/--ds/--clean-ds) "
                   "are incompatible with the single-cell operating-point stage; it selects and "
                   "links E, written Gain, DS and Definition from source evidence")

    if request.force:
        raise CompositionRefusal(
            "force_override_not_supported", stage="outcome",
            detail="--force cannot bypass single-cell safety checks or strict options")
    if request.strict_envelope:
        raise CompositionRefusal(
            "strict_envelope_not_supported_in_single_cell", stage="outcome",
            detail="--strict-envelope is a legacy quality-envelope option with no equivalent "
                   "in the single-cell path; confidence issues warn and continue")
    if request.drive != "flat":
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--drive is incompatible with the single-cell path, which writes its own 0x11 drive")
    if request.container is not None:
        raise CompositionRefusal(
            "custom_container_unsupported", stage="outcome",
            detail="--container is incompatible with the single-cell path; the container is "
                   "generated from the validated first-party defaults")
    if request.asset_root is not None:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--asset-root is not supported by the packaged single-cell path")
    if float(request.volume_db or 0.0) != 0.0:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--volume-db is not supported; single-cell controls are selected from source evidence")
    if request.gate is not None:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--gate is not supported; the single-cell clean parent uses the shipped gate 10100")
    if float(request.h3_offset_db or 0.0) != 0.0:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--h3-offset-db is not connected to the single-cell path")
    if (not bool(request.hot_clean)) or float(request.hot_clean_cut) != 0.7:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="outcome",
            detail="--no-hot-clean/--hot-clean-cut are legacy selection knobs and are not "
                   "available in the single-cell path")
    if request.instrument not in (None, "guitar", "bass", "acoustic"):
        raise CompositionRefusal(
            "invalid_instrument", stage="outcome",
            detail=f"unsupported instrument {request.instrument!r}")
    if request.cab not in ("auto", "off", "on", "flat"):
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="route",
            detail=f"unsupported cabinet mode {request.cab!r}")
    if request.cab == "flat":
        raise CompositionRefusal(
            "explicit_flat_cabinet_unsupported_pending_validation", stage="route",
            detail=("explicit --cab flat uses the separate synthetic flat-control cabinet asset; "
                    "its identity and compensation are not validated for the single-cell "
                    "predictor/composition path. The frozen synthetic C80 identity is not "
                    "substituted; pending F/G validation."))
    if request.cab_preset is not None:
        if request.cab in ("off", "flat"):
            raise CompositionRefusal(
                "incompatible_explicit_request", stage="route",
                detail="--cab-preset is only used with --cab on|auto")
        preset = Path(request.cab_preset)
        if not preset.is_file():
            raise CompositionRefusal(
                "explicit_preset_unavailable", stage="route",
                detail=f"explicit cabinet preset not found: {preset}")
        digest = sha256_file(preset)
        if digest != a.C80_SHA256:
            raise CompositionRefusal(
                "explicit_custom_cabinet_unsupported_pending_validation", stage="route",
                detail=("explicit cabinet preset identity does not match the validated shipped "
                        "synthetic C80 asset; custom/flat cabinet compensation is not validated "
                        "in the single-cell path and the C80 identity is never substituted"),
                details={"requested": str(preset), "actual_sha256": digest,
                         "expected_c80_sha256": a.C80_SHA256})
    if request.cab == "on" and request.cab_preset is None:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="route",
            detail=("--cab on needs --cab-preset PATH naming the validated C80 cabinet asset "
                    "(existing public CLI semantics; the default automatic C80 asset is selected "
                    "by --cab auto)"))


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
