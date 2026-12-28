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
from dataclasses import dataclass
from pathlib import Path

from nam2krig.errors import Refusal

#: The checkout root this package ships in. Every repo-relative default -- the vendor
#: NAM core renderer, the shipped calibration table, the reference fixtures -- resolves
#: against it, so a run works from any working directory. This is the single owner: the
#: CLI and the pipeline import these names instead of recomputing them -- they drifted
#: apart once already when both sides kept their own copy.
ROOT = Path(__file__).resolve().parents[2]
NAM_CORE = ROOT / "vendor" / "NeuralAmpModelerPlugin" / "NeuralAmpModelerCore" / "build" / "tools" / "render"
SHIPPED_TABLE = ROOT / "char" / "table.json"
DEFAULT_DI = ROOT / "fixtures" / "di441.wav"
DEFAULT_PROBE = ROOT / "fixtures" / "probe.wav"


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
    if req.drive_correction:
        from nam2krig.drive_prediction import calibration_path
        check_input_collision(paths, "drive calibration", calibration_path())
    if req.use_dense_drive:
        from nam2krig import dense_correction
        for asset_path in dense_correction.protected_asset_paths():
            check_input_collision(paths, "dense calibration", asset_path)
    if req.use_single_cell:
        from nam2krig import dense_single_cell
        for asset_path in dense_single_cell.protected_asset_paths():
            check_input_collision(paths, "single-cell calibration", asset_path)
    return paths
