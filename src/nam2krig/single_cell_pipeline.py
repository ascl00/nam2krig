#!/usr/bin/env python3
"""Validated single-cell conversion pipeline: raw NAM request -> verified rig.

This module wires the frozen 93A stage contracts, the 93B measurement/route/
operating-point/drive stages, the 93C predictor and the 93D composition/
protection/read-back stage into the default conversion path for both Direct and
C80 rigs.  It never invokes the legacy stock selection or composition cascade,
and the ordinary CLI (``nam2krig`` / ``nam_to_krig.py``) and Python API
(``nam2krig.converter.convert`` / :func:`convert`) route here without any
opt-in flag, service injection, emulator or research data.

Every run follows one deterministic trace:

    resolve request and paths (collision checks)
      -> validate model/rate, DI/probe/renderer identities and packaged assets
      -> acquire source target spectrum, HF ratio, rail check and dense knees
      -> resolve physical route (Direct/C80) from explicit choice + evidence
      -> select operating point (93B) with v2 neutral knees/base availability
      -> build requested drive from measured knees + neutral knees (93B)
      -> encode/decode drive once with the shipping codec
      -> predict driven-minus-neutral delta at the same route/coordinates (93C)
      -> compose, protect, build, verify and publish atomically (93D)

Warnings return success and publish the verified rig, and are preserved in
order through the API result, stderr and versioned JSON.  Structured refusals
publish no new rig.  Failed I/O and programmer errors are kept distinct from
declined conversions (programmer errors are never swallowed as warnings).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tonekemper.formats import InspectionError, inspect_file

from . import contracts as a
from . import dense_asset_v2 as v2
from . import dense_correction as dc
from . import dense_measurement as dm
from . import dense_retries as dr
from . import krig_meta as km
from . import measurements
from . import nam_source_check as nsc
from .conversion import contract_adapter as ca
from .conversion import loader as pl
from .conversion import predictor as pr
from .conversion.a_adapter import compose_a_contracts
from .conversion.cabinet import (
    CabinetAssets,
    RouteDecision,
    RouteRequest,
    SourceRouteEvidence,
    resolve_route,
)
from .conversion.composition import CompositionOutcome
from .conversion.controls import apply_linked_law, delivery_refusal_reason
from .conversion.contracts import (
    ExplicitRequest,
    RigAssets,
    RigMetadata,
)
from .conversion.contracts import RailObservation as InternalRailObservation
from .conversion.drive import build_drive_with_inferred_corrections
from .conversion.errors import CompositionRefusal
from .conversion.operating_point import (
    BAND_DEFS,
    SelectionPolicy,
    neutral_grid_from_v2,
    operating_limits_from_v2,
    resolve_operating_point,
)
from .conversion.predictor import (
    make_prediction_request,
    predict_delta,
)
from .conversion.protection import encode_drive_bank
from .conversion.record import BIN_COUNT
from .conversion.warnings import coerce_warning, warning_to_dict
from .dense_types import DenseIntegrityError, DenseMeasurement
from .errors import Refusal
from .measure.source import (
    KNEE_BINS,
    KNEE_COUNT,
    SourceObservationError,
    SourceObservationSet,
    ensure_all_attempted,
    observe_source,
    observations_from_records,
)
from .request import Request, ResolvedPaths, resolve_paths
from .warning_policy import (
    WarningClassification,
    classify_warnings,
    warning_context_from_trace,
)

REPORT_SCHEMA = "nam2krig.single-cell.build/1"
REPORT_SCHEMA_VERSION = 1
TOOL_NAME = "nam2krig-single-cell"
DEFAULT_INSTRUMENT = "guitar"
NATIVE_RATE_HZ = 48000
KEMPER_RATE_HZ = 44100
PACKAGED_ASSET_FILENAME = "dense_predictor_v1.json"
C80_PRESET_FILENAME = "synthetic-generic-4x12-v1.kpreset"


# --------------------------------------------------------------------------- services / result
@dataclass(frozen=True, kw_only=True)
class PipelineServices:
    """Dependency-injection seams for tests and offline verification.

    Production callers leave every field ``None`` and use the real NAM core,
    ffmpeg, dense measurement, retry and rail-check implementations.  The seams
    never change the request validation, identities, contracts or publication
    path.
    """

    render_work: Callable[..., Mapping[str, Any]] | None = None
    target_spectrum: Callable[[Mapping[str, Any]], Sequence[float]] | None = None
    hf_ratio: Callable[[Mapping[str, Any]], tuple[float | None, str | None]] | None = None
    measure_dense: Callable[..., Any] | None = None
    check_rail: Callable[..., Mapping[str, Any]] | None = None
    apply_retries: Callable[..., Any] | None = None
    predictor_asset: Any = None
    rig_assets: RigAssets | None = None


@dataclass(frozen=True, kw_only=True)
class BuildResult:
    """Frozen API result with the single decision trace used by CLI and JSON."""

    status: str                       # normal | warning | refused | error
    exit_code: int
    trace: Mapping[str, Any]
    outcome: Mapping[str, Any] | None
    warnings: tuple[Mapping[str, Any], ...]
    refusal: Mapping[str, Any] | None
    error: Mapping[str, Any] | None
    rig_path: str | None
    report_path: str | None
    rig_sha256: str | None

    @property
    def decision_trace(self) -> Mapping[str, Any]:
        return self.trace

    @property
    def warning_classification(self) -> WarningClassification:
        """Derived user-facing classification of the preserved warning events."""
        return classify_warnings(
            self.warnings,
            context=warning_context_from_trace(self.trace),
        )

    @property
    def presentation_warning_count(self) -> int:
        """User-facing actionable warning count (separate from legacy count)."""
        return int(self.warning_classification.warning_count)

    @property
    def presentation_diagnostic_count(self) -> int:
        """Routine diagnostic event count (separate from legacy warning count)."""
        return int(self.warning_classification.diagnostic_count)


# --------------------------------------------------------------------------- helpers
def _sha_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if hasattr(value, "as_dict"):
        return _jsonable(value.as_dict())
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict

        return _jsonable(asdict(value))
    return str(value)


def _same_file(a: Any, b: Any) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve() or Path(a).samefile(b)
    except OSError:
        return False


def _packaged_calibration_file(name: str) -> Path:
    return Path(__file__).resolve().parent / "calibration_assets" / name


def _resolved_table_path(request: Request, assets: RigAssets) -> Path:
    """Resolve the request table path while allowing the packaged default.

    The legacy default ``nam2krig.request.SHIPPED_TABLE`` is a checkout path;
    in a non-editable install it does not exist.  When the caller left that
    default untouched, resolve the packaged ``drive_data/table.json`` instead.
    An explicit custom table path is validated by digest and never silently
    replaced.
    """
    from .request import SHIPPED_TABLE

    requested = Path(request.table)
    if _same_file(requested, SHIPPED_TABLE) or str(requested) == str(SHIPPED_TABLE):
        if requested.is_file():
            return requested
        if Path(assets.table_path).is_file():
            return Path(assets.table_path)
    return requested


def _asset_paths(request: Request, assets: RigAssets) -> dict[str, Path | None]:
    return {
        "v2_asset": Path(assets.v2_asset_path),
        "table": _resolved_table_path(request, assets),
        "rig_defaults": Path(assets.defaults_path),
        "direct_rig_assets": Path(assets.direct_asset_path),
        "c80_preset": Path(assets.c80_asset_path),
        "predictor_asset": _packaged_calibration_file(PACKAGED_ASSET_FILENAME),
    }


def _check_paths_and_collisions(request: Request, nam_core: Path,
                                assets: RigAssets) -> ResolvedPaths:
    """Resolve all paths and reject output/input/work/asset aliases before writing."""
    # Resolve without the legacy dense/single-cell collision branches: the new
    # path does not load those assets, and this keeps it from importing legacy
    # single-cell modules even if an API caller sets ``single_cell=True``.
    path_request = replace(request, drive_correction=False, dense_drive=False,
                           single_cell=False)
    paths = resolve_paths(path_request, nam_core=nam_core)  # raises errors.Refusal
    txn_path = _txn_path(Path(paths.out))
    reserved_outputs = (
        ("--out", paths.out),
        ("--json", paths.report_json),
        ("the provenance path", paths.provenance),
        ("the build path", paths.build),
        ("the publication transaction path", txn_path),
    )
    for i, (label, path) in enumerate(reserved_outputs):
        for other_label, other in reserved_outputs[:i]:
            if _same_file(path, other):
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
    asset_paths = _asset_paths(request, assets)
    for label, path in asset_paths.items():
        if path is not None:
            resolve_input_collision(paths, label, path)
    work = Path(paths.work)
    outputs = reserved_outputs
    if work.exists() and not work.is_dir():
        raise Refusal(f"--work {work} exists and is not a directory; choose a work directory")
    for label, output in outputs:
        if _same_file(work, output):
            raise Refusal(f"{label} {output} is the same file as --work {work}. "
                          "Choose separate output and work paths.")
        for name in ("renders.json", "di_48000.wav", "nam_48000.wav", "nam_44100.wav",
                     "probe_m30.wav", "probe_48000.wav", "nam_probe_48000.wav",
                     "dense_knees", "dense_retry_knees", "rail_check"):
            if _same_file(output, work / name):
                raise Refusal(f"{label} {output} aliases the work file {work / name}; "
                              "choose another output path.")
    for label, value in (("--nam", request.nam), ("--di", request.di),
                         ("--probe", request.probe), ("--table", request.table),
                         ("--cab-preset", request.cab_preset),
                         ("--nam-core", nam_core)):
        if value is not None and _same_file(work, value):
            raise Refusal(f"--work {work} aliases the input {label} {value}; "
                          "choose another work path.")
    return paths


def resolve_input_collision(paths: ResolvedPaths, label: str, value: Any) -> None:
    for side_label, side in (("--out", paths.out), ("--json", paths.report_json),
                             ("the provenance path", paths.provenance),
                             ("the publication transaction path",
                              _txn_path(Path(paths.out)))):
        if _same_file(side, value):
            raise Refusal(f"{side_label} {side} is the same file as {label} {value}; "
                          "the converter would overwrite an input or asset. Choose another path.")


def _request_summary(request: Request, paths: ResolvedPaths, nam_core: Path) -> dict[str, Any]:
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
            out[name] = _jsonable(getattr(request, name))
    out["out"] = str(paths.out)
    out["report_json"] = str(paths.report_json)
    out["provenance"] = str(paths.provenance)
    out["work"] = str(paths.work)
    out["nam_core"] = str(nam_core)
    return out


# --------------------------------------------------------------------------- option / input validation
def _report_path_is_safe(request: Request, report_path: Path, out_path: Path,
                         nam_core: Path, assets: RigAssets) -> bool:
    """True when a refusal report would not overwrite any input or the existing rig."""
    candidates: list[tuple[str, Any]] = [
        ("--nam", request.nam), ("--di", request.di), ("--probe", request.probe),
        ("--table", request.table), ("--container", request.container),
        ("--cab-preset", request.cab_preset), ("--record-json", request.record_json),
        ("--record-eq-json", request.record_eq_json), ("--nam-core", nam_core),
        ("existing --out", out_path),
        ("the publication transaction path", _txn_path(out_path)),
    ]
    for label, path in _asset_paths(request, assets).items():
        candidates.append((label, path))
    return all(not (path is not None and _same_file(report_path, path))
               for _label, path in candidates)


def _validate_request_options(request: Request, assets: RigAssets) -> None:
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
        digest = _sha_file(preset)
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


def _validate_model(request: Request) -> tuple[str, int, dict[str, Any], dict[str, Any]]:
    nam = Path(request.nam)
    if not nam.is_file():
        raise CompositionRefusal("missing_nam", stage="outcome",
                                 detail=f"NAM not found: {nam}")
    try:
        info = inspect_file(nam)
    except (InspectionError, OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal("invalid_model", stage="outcome",
                                 detail=f"NAM is not inspectable: {exc}") from exc
    if not info.get("valid"):
        raise CompositionRefusal("invalid_model", stage="outcome",
                                 detail=f"NAM is not valid: {info.get('errors')}")
    nam_info = info.get("nam") or {}
    rate = int(nam_info.get("sample_rate") or NATIVE_RATE_HZ)
    if rate != NATIVE_RATE_HZ:
        raise CompositionRefusal(
            "unsupported_rate", stage="outcome",
            detail=(f"NAM native sample rate {rate} Hz is not supported; the single-cell "
                    f"measurement protocol requires {NATIVE_RATE_HZ} Hz"))
    if int(request.rate) != KEMPER_RATE_HZ:
        raise CompositionRefusal(
            "unsupported_rate", stage="outcome",
            detail=(f"output rate {request.rate} Hz is not supported; the Kemper grid "
                    f"requires {KEMPER_RATE_HZ} Hz"))
    meta = nam_info.get("metadata")
    if not isinstance(meta, dict):
        try:
            raw = json.loads(nam.read_text(encoding="utf-8"))
            meta = raw.get("metadata") if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return _sha_file(nam), rate, dict(meta), dict(info)


def _validate_stimulus_and_renderer(request: Request, nam_core: Path
                                    ) -> tuple[str, str, str]:
    di = Path(request.di)
    if not di.is_file():
        raise CompositionRefusal(
            "missing_di", stage="observations",
            detail=("DI stimulus not found: " + str(di) +
                    " (fetch the reference DI or pass --di PATH)"))
    di_sha = _sha_file(di)
    if di_sha != a.DI_SHA256:
        raise CompositionRefusal(
            "di_digest_mismatch", stage="observations",
            detail=("the DI stimulus bytes do not match the calibrated reference DI441 digest; "
                    "single-cell calibration cannot be reused for an incompatible stimulus"),
            details={"path": str(di), "actual_sha256": di_sha,
                     "expected_sha256": a.DI_SHA256})
    probe = Path(request.probe)
    if not probe.is_file():
        raise CompositionRefusal(
            "missing_probe", stage="observations",
            detail=f"probe stimulus not found: {probe}")
    probe_sha = _sha_file(probe)
    if probe_sha != a.PROBE_SHA256:
        raise CompositionRefusal(
            "probe_digest_mismatch", stage="observations",
            detail=("the probe stimulus bytes do not match the calibrated protocol probe digest"),
            details={"path": str(probe), "actual_sha256": probe_sha,
                     "expected_sha256": a.PROBE_SHA256})
    if not Path(nam_core).is_file():
        raise CompositionRefusal(
            "missing_nam_core", stage="observations",
            detail=f"NAM core render binary not found: {nam_core}")
    renderer_sha = measurements.renderer_identity(Path(nam_core))
    return di_sha, probe_sha, renderer_sha


def _validate_table_and_v2(request: Request, assets: RigAssets) -> tuple[Path, str, Any]:
    table_path = _resolved_table_path(request, assets)
    if not table_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"characterisation table not found: {table_path}")
    table_sha = _sha_file(table_path)
    if table_sha != a.TABLE_SHA256:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="assets",
            detail="characterisation table digest does not match the pinned table",
            details={"path": str(table_path), "expected": a.TABLE_SHA256,
                     "actual": table_sha})
    v2_path = Path(assets.v2_asset_path)
    if not v2_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"v2 calibration asset not found: {v2_path}")
    try:
        calibration = v2.load_dense_v2(v2_path, assets.v2_expected_sha256)
    except (v2.DenseAssetV2Error, OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="assets",
            detail="v2 calibration asset failed validation", cause=str(exc),
            details={"path": str(v2_path), "expected": assets.v2_expected_sha256})
    return table_path, table_sha, calibration


# --------------------------------------------------------------------------- acquisition
def _build_a_rail(rail: Mapping[str, Any], *, strict: bool) -> a.RailObservation:
    railed = bool(rail.get("railed", False))
    if railed and strict:
        status = "refused"
    elif railed:
        status = "warning"
    else:
        status = "ok"
    warning = None
    if railed:
        warning = (
            "at this stimulus drive the model's output does not respond to input level — it "
            "is railed; a linear record cannot be its transfer function, so expect a poor "
            "transfer")
    return a.RailObservation(
        railed=railed,
        delta_db=float(rail["delta_db"]),
        slope_db_per_db=(None if rail.get("slope_db_per_db") is None
                         else float(rail["slope_db_per_db"])),
        drop_db=float(rail["drop_db"]),
        level_db=(None if rail.get("level_db") is None else float(rail["level_db"])),
        threshold_db=float(rail["threshold_db"]),
        status=status,
        warning=warning,
    )


def _default_render(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
                    work: Path, nam_core: Path) -> Mapping[str, Any]:
    return measurements.render_work(nam, di, probe, nam_rate, rate, work,
                                    nam_core=nam_core)


def _default_measure(nam: Path, nam_rate: int, work: Path, nam_core: Path) -> Any:
    return dm.measure_dense_knees(nam, nam_rate=nam_rate, work=work, nam_core=nam_core)


def _default_check_rail(nam: Path, di: Path, cache_dir: Path, nam_core: Path) -> Mapping[str, Any]:
    return nsc.check(nam, di, cache_dir=cache_dir, nam_core=nam_core)


def _acquire(
    request: Request,
    paths: ResolvedPaths,
    nam_core: Path,
    identities: Mapping[str, Any],
    services: PipelineServices,
    trace: dict[str, Any],
) -> dict[str, Any]:
    """Acquire target spectrum, HF evidence, rail verdict and source knees."""
    work = Path(paths.work)
    work.mkdir(parents=True, exist_ok=True)
    render_fn = services.render_work or _default_render
    if services.render_work is None and shutil.which("ffmpeg") is None:
        raise CompositionRefusal(
            "missing_ffmpeg", stage="observations",
            detail="ffmpeg is not on PATH (the converter reads and resamples audio with it)")
    try:
        render_paths = render_fn(Path(request.nam), Path(request.di), Path(request.probe),
                                 NATIVE_RATE_HZ, KEMPER_RATE_HZ, work, nam_core)
        if not isinstance(render_paths, Mapping):
            raise CompositionRefusal(
                "render_failed", stage="observations",
                detail="the render stage did not return a path mapping")
        target_fn = services.target_spectrum

        def _default_target(paths: Mapping[str, Any]) -> Sequence[float]:
            return measurements.band_power(Path(paths["nam_out"]))

        if target_fn is None:
            target_fn = _default_target
        target_raw = target_fn(render_paths)
        if isinstance(target_raw, (str, bytes, bytearray)):
            raise CompositionRefusal("invalid_target_spectrum", stage="observations",
                                     detail="target spectrum must be a 256-bin numeric sequence")
        target = [float(v) for v in target_raw]
        if len(target) != BIN_COUNT or any(not math.isfinite(v) for v in target):
            raise CompositionRefusal(
                "invalid_target_spectrum", stage="observations",
                detail="target source spectrum must contain exactly 256 finite bins")
        hf_fn = services.hf_ratio

        def _default_hf(paths: Mapping[str, Any]) -> tuple[float | None, str | None]:
            return measurements.hf_ratio(Path(paths["nam_out"]), KEMPER_RATE_HZ)

        if hf_fn is None:
            hf_fn = _default_hf
        hf_result = hf_fn(render_paths)
        if (not isinstance(hf_result, (tuple, list)) or len(hf_result) != 2):
            raise CompositionRefusal("invalid_hf_measurement", stage="route",
                                     detail="HF ratio measurement returned malformed output")
        hf_ratio, hf_reason = hf_result
        if hf_ratio is not None:
            hf_ratio = float(hf_ratio)
            if not math.isfinite(hf_ratio):
                raise CompositionRefusal("invalid_hf_measurement", stage="route",
                                         detail="HF ratio measurement is non-finite")
        rail_fn = services.check_rail or _default_check_rail
        rail_raw = rail_fn(Path(request.nam), Path(request.di), work / "rail_check", nam_core)
        if not isinstance(rail_raw, Mapping):
            raise CompositionRefusal("invalid_rail_measurement", stage="observations",
                                     detail="rail check returned malformed output")
        for required in ("railed", "delta_db", "drop_db", "threshold_db"):
            if required not in rail_raw:
                raise CompositionRefusal(
                    "invalid_rail_measurement", stage="observations",
                    detail=f"rail check result lacks {required!r}")
        rail = dict(rail_raw)
        rail["peak_0"] = rail.get("peak_0", rail.get("peak_0_db"))
    except CompositionRefusal:
        raise
    except SystemExit as exc:
        raise _PipelineIOError("renderer or rail process failed", cause=str(exc)) from exc
    except (OSError, measurements.MeasurementError, subprocess.CalledProcessError) as exc:
        raise _PipelineIOError("source render or measurement I/O failed", cause=str(exc)) from exc

    # ---- dense knee measurement (strict stock protocol before retries) ----
    measure_fn = services.measure_dense or _default_measure
    try:
        measurement = measure_fn(Path(request.nam), NATIVE_RATE_HZ, work, nam_core)
    except CompositionRefusal:
        raise
    except SystemExit as exc:
        raise _PipelineIOError("dense measurement process failed", cause=str(exc)) from exc
    except (OSError, measurements.MeasurementError, subprocess.CalledProcessError,
            dr.RetryRenderError) as exc:
        raise _PipelineIOError("dense knee measurement I/O failed", cause=str(exc)) from exc
    except DenseIntegrityError as exc:
        raise CompositionRefusal("measurement_failed", stage="observations",
                                 detail=str(exc)) from exc

    retry_report: dict[str, Any] = {}
    retry_attempted = False
    retry_applied = False
    if isinstance(measurement, DenseMeasurement):
        if measurement.protocol_digest != dm.PROTOCOL_SHA256:
            raise CompositionRefusal(
                "measurement_protocol_mismatch", stage="observations",
                detail="dense measurement protocol digest does not match the frozen protocol",
                details={"actual": measurement.protocol_digest,
                         "expected": dm.PROTOCOL_SHA256})
        if len(measurement.points) != KNEE_COUNT:
            raise CompositionRefusal(
                "invalid_source_observations", stage="observations",
                detail=f"dense measurement has {len(measurement.points)} points, expected 40")
        if measurement.source_digest and measurement.source_digest.lower() != identities["nam_sha256"]:
            raise CompositionRefusal(
                "measurement_source_mismatch", stage="observations",
                detail="dense measurement source digest differs from the NAM bytes")
        if measurement.core_digest and measurement.core_digest.lower() != identities["renderer_sha256"]:
            raise CompositionRefusal(
                "measurement_renderer_mismatch", stage="observations",
                detail="dense measurement renderer digest differs from the configured NAM core")
        for point in measurement.points:
            if point.status in ("error", "unsupported") or point.reason in dc.FATAL_MEASUREMENT_REASONS:
                raise CompositionRefusal(
                    "source_measurement_failed", stage="observations",
                    detail=(f"NAM measurement failed at bin k={point.k} "
                            f"({point.reason or point.status})"),
                    details={"k": int(point.k), "status": point.status,
                             "reason": point.reason})
        retry_kwargs = {
            "model": Path(request.nam),
            "model_sha256": identities["nam_sha256"],
            "core": nam_core,
            "core_sha256": identities["renderer_sha256"],
            "nam_rate": NATIVE_RATE_HZ,
            "work": work / "isolated",
        }
        try:
            obs_set = observe_source(
                measurement,
                native_rate_hz=NATIVE_RATE_HZ,
                output_rate_hz=KEMPER_RATE_HZ,
                source_digest=identities["nam_sha256"],
                core_digest=identities["renderer_sha256"],
                protocol_digest=measurement.protocol_digest,
                retry_fn=services.apply_retries,
                retry_kwargs=retry_kwargs,
                allow_retries=True,
                cache_provenance=getattr(measurement, "cache_provenance", {}) or {},
            )
        except dr.RetryRenderError as exc:
            raise _PipelineIOError("measurement retry renderer failed", cause=str(exc)) from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise _PipelineIOError("measurement retry I/O failed", cause=str(exc)) from exc
        except (SourceObservationError, DenseIntegrityError, dr.RetryError) as exc:
            raise CompositionRefusal("source_observation_error", stage="observations",
                                     detail=str(exc)) from exc
        retry_report = obs_set.retries.to_dict()
        retry_attempted = obs_set.retries.attempted
        retry_applied = obs_set.retries.applied
        original_points = [p.to_dict() for p in obs_set.original_points]
    elif isinstance(measurement, SourceObservationSet):
        if (measurement.source_digest
                and measurement.source_digest.lower() != identities["nam_sha256"]):
            raise CompositionRefusal(
                "measurement_source_mismatch", stage="observations",
                detail="source observation digest differs from the NAM bytes")
        if (measurement.core_digest
                and measurement.core_digest.lower() != identities["renderer_sha256"]):
            raise CompositionRefusal(
                "measurement_renderer_mismatch", stage="observations",
                detail="source observation renderer digest differs from the configured NAM core")
        obs_set = measurement
        original_points = [p.to_dict() for p in obs_set.original_points]
    else:
        try:
            obs_set = observations_from_records(
                measurement,
                source_digest=identities["nam_sha256"],
                core_digest=identities["renderer_sha256"],
                protocol_digest=identities.get("measurement_protocol_digest",
                                               dm.PROTOCOL_SHA256))
        except (SourceObservationError, TypeError, ValueError) as exc:
            raise CompositionRefusal("invalid_source_observations", stage="observations",
                                     detail=str(exc)) from exc
        original_points = [p.to_dict() for p in obs_set.original_points]

    try:
        ensure_all_attempted(obs_set.points)
    except SourceObservationError as exc:
        raise CompositionRefusal("invalid_source_observations", stage="observations",
                                 detail=str(exc))

    trace["measurement"] = {
        "protocol_digest": obs_set.protocol_digest,
        "original_protocol_digest": obs_set.original_protocol_digest,
        "source_digest": obs_set.source_digest,
        "core_digest": obs_set.core_digest,
        "native_rate_hz": int(obs_set.native_rate_hz),
        "kemper_rate_hz": int(obs_set.kemper_rate_hz),
        "bin_hz": float(obs_set.bin_hz),
        "knee_bins": [int(k) for k in obs_set.knee_bins],
        "points": [p.to_dict() for p in obs_set.points],
        "original_points": original_points,
        "valid_bins": [int(k) for k in obs_set.valid_bins],
        "invalid_bins": [int(k) for k in obs_set.invalid_bins],
        "unmeasured_bins": [int(k) for k in obs_set.invalid_bins],
        "invalid_reasons": [[int(k), r] for k, r in obs_set.invalid_reasons],
        "valid_mask": [bool(v) for v in obs_set.effective_mask],
        # Legacy report field: usable/valid measurements, not attempt evidence.
        "measured_mask": [bool(v) for v in obs_set.effective_mask],
        "attempted_mask": [bool(v) for v in obs_set.attempted_mask],
        "unresolved_onset_bins": [int(k) for k in obs_set.unresolved_onset_bins],
        "retry": retry_report,
        "retry_attempted": bool(retry_attempted),
        "retry_applied": bool(retry_applied),
        "retry_policy": obs_set.to_dict().get("retry_policy"),
        "cache_provenance": _jsonable(dict(obs_set.cache_provenance)),
        "target_spectrum_256_db": [float(v) for v in target],
        "target_spectrum_sha256": a.sha256_compact_json(target),
        "hf_ratio_db": hf_ratio,
        "hf_reason": hf_reason,
        "rail": _jsonable(rail),
        "rail_strict": bool(request.strict_rail),
        "render_paths": {str(k): str(v) for k, v in render_paths.items()},
    }
    return {
        "obs_set": obs_set,
        "target": target,
        "hf_ratio": hf_ratio,
        "hf_reason": hf_reason,
        "rail": rail,
        "a_rail": _build_a_rail(rail, strict=bool(request.strict_rail)),
    }


class _PipelineIOError(RuntimeError):
    def __init__(self, message: str, *, cause: str | None = None):
        super().__init__(message)
        self.detail = message
        self.cause = cause


class _PipelineRefusal(Exception):
    """Internal structured refusal before conversion to BuildResult."""

    def __init__(self, refusal: CompositionRefusal, *, category: str,
                 warnings: Sequence[Any] = ()) -> None:
        super().__init__(refusal.code)
        self.refusal = refusal
        self.category = category
        self.warnings = tuple(warnings)


def _refusal_category(code: str, stage: str) -> str:
    if code in {
        "valid_points_below_min", "missing_band_presence",
        "no_valid_source_knees_and_no_positive_clean_evidence",
        "clean_evidence_without_measured_knees_cannot_constrain_frequency_shape",
        "missing_frequency_band_low_k2_10", "missing_frequency_band_mid_k11_23",
        "missing_frequency_band_high_k24_41", "source_measurement_failed",
        "measurement_retry_failed", "no_valid_measured_knees",
        "insufficient_measured_knees_for_frequency_shape",
    } or code.startswith("missing_frequency_band_"):
        return "source_evidence_policy"
    if code in {
        "law_domain_unvalidated", "ds_saturation_not_supported",
        "effective_gain_above_asset_maximum", "strict_rail_failure",
        "candidate_protection_required", "candidate_record_range_exceeded",
        "unresolved_unsafe_result", "control_out_of_physical_range",
        "decoded_record_protection_failure", "readback_mismatch",
        "direct_o1_invalid", "candidate_record_encoding_error",
    }:
        return "safety_delivery_policy"
    if code in {"neutral_knees_unavailable", "neutral_base_unavailable",
                "route_not_calibrated", "prediction_large_drive_fit_residual",
                "no_computable_estimate", "law_domain_unvalidated_prediction"}:
        return "calibration_domain"
    if code in {"corrupt_required_asset", "missing_calibration_file",
                "predictor_calibration_corrupt", "measurement_protocol_mismatch",
                "measurement_source_mismatch", "measurement_renderer_mismatch"}:
        return "asset_integrity"
    if stage == "route" or code.startswith("explicit_") or code in {
        "incompatible_explicit_request", "indeterminate_route",
        "unsupported_explicit_option", "c80_asset_digest_mismatch",
        "automatic_cabinet_asset_missing",
    }:
        return "route_and_request"
    if stage in {"outcome", "request", "model", "assets"}:
        return "input_validation"
    return "conversion_stage_refusal"


# --------------------------------------------------------------------------- trace builders
def _guard_ownership(stopped: Mapping[str, Any] | None = None) -> dict[str, Any]:
    ownership: dict[str, Any] = {
        "route": {
            "owner": "nam2krig.conversion.cabinet.resolve_route",
            "explicit_precedence": "flat/custom assets refused pending validation; C80 identity never substituted",
        },
        "source_evidence_policy": {
            "owner": "nam2krig.conversion.operating_point.resolve_operating_point",
            "separate_from_safety": True,
            "policy": {
                "min_valid": 20,
                "require_distribution": True,
                "bands": [
                    {"name": name, "k_low": lo, "k_high": hi} for name, lo, hi in BAND_DEFS
                ],
            },
        },
        "safety_delivery_policy": {
            "owner": "93B operating_point._screen_law; 93D composition.delivery_refusal_reason",
            "note": ("B _screen_law runs before neutral/components and C prediction; D repeats "
                     "the delivery policy on the same law values. Both use the same codes; "
                     "the first stop is B for a selected operating point."),
        },
        "neutral_knees": {
            "owner": "dense_asset_v2.predict_knees_v2 at the selected physical route/E",
            "on_unavailable": ("refuse neutral_knees_unavailable; C boundary estimates never "
                               "supply missing neutral data and no neutral curve is invented"),
        },
        "neutral_base": {
            "owner": "dense_asset_v2.predict_base_v2 at the selected physical route/E",
            "on_unavailable": ("refuse neutral_base_unavailable; C boundary estimates never "
                               "supply missing neutral data"),
        },
        "prediction": {"owner": "nam2krig.conversion.predictor.predict_delta"},
        "composition_protection": {"owner": "nam2krig.conversion.composition.compose"},
        "stopped": dict(stopped) if stopped else None,
    }
    return ownership


def _collect_contract_warnings(*contracts: Any) -> tuple[a.Warning, ...]:
    out: list[a.Warning] = []
    for contract in contracts:
        if contract is None:
            continue
        out.extend(getattr(contract, "warnings", ()) or ())
    a.validate_warnings_in_order(out)
    return tuple(out)


def _safe_contract_dict(contract: Any) -> dict[str, Any] | None:
    if contract is None:
        return None
    try:
        return _jsonable(a.to_dict(contract))
    except (AttributeError, TypeError, ValueError):
        if hasattr(contract, "to_dict"):
            return _jsonable(contract.to_dict())
        return None


def _stage_availabilities(calibration: Any, route: str, E: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for component, fn in (("knees", v2.predict_knees_v2), ("base", v2.predict_base_v2)):
        try:
            pred = fn(calibration, route, int(E))
            out[component] = {
                "status": pred.status,
                "reason": pred.reason,
                "reasons": list(pred.reasons),
                "component": pred.component,
                "route": pred.route,
                "effective_gain": pred.effective_gain,
                "bracket": _jsonable(pred.bracket),
                "exact_gain": bool(pred.exact_gain),
                "used_knots": list(pred.used_knots),
                "values": (None if pred.values is None
                           else [float(v) for v in pred.values]),
            }
        except (v2.DenseAssetV2Error, ValueError, TypeError) as exc:
            out[component] = {"status": "error", "reason": "calibration_error",
                              "detail": str(exc)}
    return out


def _d_delivery_check(route_obj: Any, E: int) -> dict[str, Any] | None:
    try:
        law = apply_linked_law(int(E))
    except CompositionRefusal as exc:
        return {"status": "refused", "code": exc.code, "detail": exc.detail}
    law_obj = route_obj.operating_law
    refusal = delivery_refusal_reason(
        law,
        delivery_max_e=int(law_obj.delivery_max_E),
        ds_saturation_start_e=int(law_obj.ds_saturation_start_E),
        domain_start=int(law_obj.domain_start),
        domain_end=int(law_obj.domain_end),
    )
    return {
        "status": "refused" if refusal else "within_delivery_policy",
        "code": refusal[0] if refusal else None,
        "detail": refusal[1] if refusal else None,
        "linked_law": law.to_dict(),
        "ds_legal_saturation": bool(law.ds_legal_saturation),
        "ds_saturated": bool(law.ds_saturated),
        "adjustments": [adj.to_dict() for adj in law.adjustments],
        "delivery_max_E": int(law_obj.delivery_max_E),
        "ds_saturation_start_E": int(law_obj.ds_saturation_start_E),
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.",
                                     suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- publication transaction
_PUBLICATION_TXN_SCHEMA = "nam2krig.single-cell.publication-txn/1"
_REPORT_BACKUP_NAME = "report.backup"
_STAGED_RIG_NAME = "rig.stage"


class PublicationRecoveryError(OSError):
    """A stale publication transaction is invalid, unrelated or ambiguous."""


class PublicationRollbackError(OSError):
    """Publication failed and restoring the prior report also failed."""


def _absolute_path(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _txn_path(out: Path) -> Path:
    out_abs = _absolute_path(out)
    return out_abs.with_name(f".{out_abs.name}.publish-txn.json")


def _txn_sha(value: Any, field: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not a SHA-256 digest")
    return value


def _txn_absolute_path(record: Mapping[str, Any], field: str) -> Path:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is missing or not a path")
    path = Path(value)
    if not path.is_absolute():
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not an absolute path")
    if str(_absolute_path(path)) != value:
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not a normalised absolute path")
    return path


def _txn_file_sha(path: Path, label: str) -> str | None:
    if path.is_file():
        try:
            return _sha_file(path)
        except OSError as exc:
            raise PublicationRecoveryError(
                f"invalid publication transaction: cannot read {label} {path}: {exc}"
            ) from exc
    if path.exists() or path.is_symlink():
        raise PublicationRecoveryError(
            f"invalid publication transaction: {label} {path} is not a regular file")
    return None


def _validated_transaction(record: Any, out: Path, report: Path) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise PublicationRecoveryError(
            "invalid publication transaction: record is not an object")
    if record.get("schema") != _PUBLICATION_TXN_SCHEMA:
        raise PublicationRecoveryError(
            f"invalid publication transaction: unsupported schema {record.get('schema')!r}")
    out_abs = _absolute_path(out)
    report_abs = _absolute_path(report)
    if _txn_absolute_path(record, "out_path") != out_abs:
        raise PublicationRecoveryError(
            "invalid publication transaction: saved out_path does not match the requested output")
    if _txn_absolute_path(record, "report_path") != report_abs:
        raise PublicationRecoveryError(
            "invalid publication transaction: saved report_path does not match the requested report")
    stage_dir = _txn_absolute_path(record, "stage_dir")
    expected_prefix = f".{out_abs.name}.stage."
    if (stage_dir.parent != out_abs.parent
            or not stage_dir.name.startswith(expected_prefix)
            or stage_dir.name == expected_prefix):
        raise PublicationRecoveryError(
            "invalid publication transaction: staging directory is not owned by this output")
    if stage_dir.is_symlink() or not stage_dir.is_dir():
        raise PublicationRecoveryError(
            "invalid publication transaction: staging directory is missing or not a directory")
    staged_rig = _txn_absolute_path(record, "staged_rig")
    if staged_rig != stage_dir / _STAGED_RIG_NAME:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig path is not owned by the staging directory")
    rig_after = _txn_sha(record.get("rig_sha256_after"), "rig_sha256_after")
    report_after = _txn_sha(record.get("report_sha256_after"), "report_sha256_after")
    report_existed = record.get("report_existed")
    rig_existed = record.get("rig_existed")
    if type(report_existed) is not bool:
        raise PublicationRecoveryError(
            "invalid publication transaction: report_existed is not a boolean")
    if type(rig_existed) is not bool:
        raise PublicationRecoveryError(
            "invalid publication transaction: rig_existed is not a boolean")
    rig_before = None
    if rig_existed:
        rig_before = _txn_sha(record.get("rig_sha256_before"), "rig_sha256_before")
    elif record.get("rig_sha256_before") is not None:
        raise PublicationRecoveryError(
            "invalid publication transaction: rig_sha256_before must be null for a new output")
    backup_path = None
    backup_sha = None
    backup_expected = stage_dir / _REPORT_BACKUP_NAME
    if report_existed:
        backup_path = _txn_absolute_path(record, "report_backup_path")
        if backup_path != backup_expected:
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup path is not owned by the "
                "staging directory")
        if backup_path.is_symlink() or not backup_path.is_file():
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup is missing or not a regular file")
        backup_sha = _txn_sha(record.get("report_backup_sha256"), "report_backup_sha256")
        if _txn_file_sha(backup_path, "report backup") != backup_sha:
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup digest does not match")
    else:
        if (record.get("report_backup_path") is not None
                or record.get("report_backup_sha256") is not None):
            raise PublicationRecoveryError(
                "invalid publication transaction: unexpected report backup for a new report")
        if backup_expected.exists() or backup_expected.is_symlink():
            raise PublicationRecoveryError(
                "invalid publication transaction: unexpected report backup file in staging directory")
    staged_sha = _txn_file_sha(staged_rig, "staged rig")
    if staged_sha is not None and staged_sha != rig_after:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig digest does not match")
    out_sha = _txn_file_sha(out_abs, "output rig")
    if rig_existed:
        if out_sha is None:
            raise PublicationRecoveryError(
                "invalid publication transaction: prior output rig is missing")
        if out_sha not in (rig_before, rig_after):
            raise PublicationRecoveryError(
                "invalid publication transaction: output rig is unrelated to this transaction")
    elif out_sha is not None and out_sha != rig_after:
        raise PublicationRecoveryError(
            "invalid publication transaction: output rig is unrelated to this transaction")
    report_sha = _txn_file_sha(report_abs, "report")
    return {
        "out": out_abs,
        "report": report_abs,
        "stage_dir": stage_dir,
        "staged_rig": staged_rig,
        "rig_after": rig_after,
        "rig_before": rig_before,
        "report_after": report_after,
        "report_existed": report_existed,
        "report_backup_path": backup_path,
        "report_backup_sha256": backup_sha,
        "out_sha": out_sha,
        "staged_sha": staged_sha,
        "report_sha": report_sha,
    }


def recover_pending_publication(out: str | Path, report_path: str | Path) -> bool:
    """Recover a stale rig/report publication transaction, if one exists.

    Returns True when a stale transaction was found and resolved.  Invalid,
    unrelated or ambiguous transaction state raises PublicationRecoveryError
    without deleting or modifying any file.
    """
    out_abs = _absolute_path(out)
    report_abs = _absolute_path(report_path)
    txn = _txn_path(out_abs)
    if not txn.is_file():
        if txn.exists() or txn.is_symlink():
            raise PublicationRecoveryError(
                f"publication transaction path {txn} is not a regular file")
        return False
    try:
        record = json.loads(txn.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PublicationRecoveryError(
            f"invalid publication transaction {txn}: {exc}") from exc
    state = _validated_transaction(record, out_abs, report_abs)
    committed = state["out_sha"] == state["rig_after"]
    if committed:
        if state["report_sha"] != state["report_after"]:
            raise PublicationRecoveryError(
                "invalid publication transaction: committed rig has a missing or different report")
        _remove_stage_dir(state["stage_dir"])
        txn.unlink(missing_ok=True)
        return True
    if state["staged_sha"] is None:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig is missing before the rig commit point")
    if state["report_existed"]:
        backup = state["report_backup_path"]
        backup_sha = state["report_backup_sha256"]
        report_sha = state["report_sha"]
        if report_sha is not None and report_sha not in (backup_sha, state["report_after"]):
            raise PublicationRecoveryError(
                "invalid publication transaction: report at the destination is unrelated")
        if report_sha != backup_sha:
            try:
                state["report"].parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, state["report"])
            except OSError as exc:
                raise PublicationRecoveryError(
                    "failed to restore the previous report; transaction retained for retry: "
                    f"{exc}") from exc
    else:
        report_sha = state["report_sha"]
        if report_sha is not None and report_sha != state["report_after"]:
            raise PublicationRecoveryError(
                "invalid publication transaction: report at the destination is unrelated")
        if report_sha == state["report_after"]:
            try:
                state["report"].unlink()
            except OSError as exc:
                raise PublicationRecoveryError(
                    "failed to remove the uncommitted report; transaction retained for retry: "
                    f"{exc}") from exc
    _remove_stage_dir(state["stage_dir"])
    txn.unlink(missing_ok=True)
    return True


def _remove_stage_dir(stage_dir: Path) -> None:
    if not stage_dir or str(stage_dir) in ("", "."):
        return
    try:
        if stage_dir.is_dir():
            shutil.rmtree(stage_dir, ignore_errors=True)
    except OSError:
        pass


def _publish_pair(out: Path, staged_rig: Path, report_path: Path,
                  report_payload: Mapping[str, Any],
                  *, stage_dir: Path) -> None:
    """Publish report sidecar first and rig last, with rollback on failure.

    The rig rename is the commit point.  A small transaction record and report
    backup allow rollback of a failed attempt and recovery of an interrupted
    sibling publication without ever deleting a prior good rig.
    """
    out = _absolute_path(out)
    report_path = _absolute_path(report_path)
    stage_dir = _absolute_path(stage_dir)
    staged_rig = _absolute_path(staged_rig)
    if out.exists() and not out.is_file():
        raise OSError(f"output path exists and is not a regular file: {out}")
    if report_path.exists() and not report_path.is_file():
        raise OSError(f"report path exists and is not a regular file: {report_path}")
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(_jsonable(report_payload), indent=2, sort_keys=True,
                             allow_nan=False) + "\n"
    report_bytes_sha = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
    report_existed = report_path.is_file()
    backup_path = None
    backup_sha = None
    if report_existed:
        backup_path = stage_dir / _REPORT_BACKUP_NAME
        shutil.copyfile(report_path, backup_path)
        backup_sha = _sha_file(backup_path)
    rig_existed = out.is_file()
    rig_before = _sha_file(out) if rig_existed else None
    report_temp = stage_dir / "report.tmp"
    report_temp.write_text(report_text, encoding="utf-8")
    with report_temp.open("rb") as handle:
        os.fsync(handle.fileno())
    rig_sha = _sha_file(staged_rig)
    txn_record = {
        "schema": _PUBLICATION_TXN_SCHEMA,
        "out_path": str(out),
        "report_path": str(report_path),
        "stage_dir": str(stage_dir),
        "staged_rig": str(staged_rig),
        "rig_sha256_before": rig_before,
        "rig_sha256_after": rig_sha,
        "rig_existed": bool(rig_existed),
        "report_sha256_after": report_bytes_sha,
        "report_existed": bool(report_existed),
        "report_backup_path": (None if backup_path is None else str(backup_path)),
        "report_backup_sha256": backup_sha,
    }
    txn = _txn_path(out)
    _write_json_atomic(txn, txn_record)
    report_replaced = False
    try:
        os.replace(report_temp, report_path)
        report_replaced = True
        os.replace(staged_rig, out)
    except Exception as exc:
        # Roll the sidecar back to the prior complete set.  A failed restore
        # must leave the transaction, staging directory and backup in place.
        if report_replaced:
            try:
                if report_existed:
                    if backup_path is None or not backup_path.is_file():
                        raise OSError("prior report backup is missing during rollback")
                    os.replace(backup_path, report_path)
                    if _sha_file(report_path) != backup_sha:
                        raise OSError("restored report digest does not match the prior report")
                elif report_path.is_file() or report_path.is_symlink():
                    report_path.unlink()
            except OSError as rollback_exc:
                raise PublicationRollbackError(
                    "publication failed and the prior report could not be restored; "
                    f"recoverable transaction retained: publication={exc}; "
                    f"rollback={rollback_exc}") from rollback_exc
        txn.unlink(missing_ok=True)
        _remove_stage_dir(stage_dir)
        raise
    txn.unlink(missing_ok=True)
    _remove_stage_dir(stage_dir)


# --------------------------------------------------------------------------- pipeline
def convert(request: Request, *, services: PipelineServices | None = None) -> BuildResult:
    """Run one private single-cell conversion from raw NAM to verified rig.

    The CLI and library adapters both call this function; ``--verbose`` only
    changes presentation and never decides or alters output bytes.
    """
    services = services or PipelineServices()
    assets = services.rig_assets or RigAssets()
    if request.cab_preset is not None and request.cab in ("auto", "on"):
        preset = Path(request.cab_preset)
        if preset.is_file() and _sha_file(preset) == a.C80_SHA256:
            assets = replace(assets, c80_asset_path=preset,
                             c80_expected_sha256=a.C80_SHA256)
    nam_core = Path(request.nam_core) if request.nam_core is not None else _default_nam_core()

    trace: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "schema_version": REPORT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "status": "running",
        "request": {},
        "identities": {},
        "guards": _guard_ownership(),
    }

    # ---- paths / collisions (before any write) ----------------------------
    try:
        paths = _check_paths_and_collisions(request, nam_core, assets)
    except Refusal as exc:
        out_path = Path(request.out)
        report_path = (Path(request.report_json) if request.report_json is not None
                       else out_path.with_suffix(out_path.suffix + ".json"))
        trace["request"] = _jsonable({
            "nam": request.nam, "out": request.out, "json": report_path,
            "work": request.work, "nam_core": nam_core, "input_collision": str(exc),
        })
        safe_report = (report_path if _report_path_is_safe(
            request, report_path, out_path, nam_core, assets) else None)
        return _finish_refused(
            trace,
            code="output_collision" if "same file" in str(exc).lower()
            or "aliases" in str(exc).lower() else "invalid_paths",
            stage="outcome",
            reason=str(exc),
            category="input_validation",
            warnings=(),
            route=None,
            report_path=safe_report,
            rig_path=None,
        )
    except CompositionRefusal as exc:
        trace["request"] = _request_summary(request, _extract_paths(request, nam_core), nam_core)
        return _finish_composition_refusal(trace, exc, route=None, warnings=())
    except OSError as exc:
        trace["request"] = _jsonable({"out": request.out, "error": str(exc)})
        return _finish_error(trace, code="io_error", stage="outcome",
                             reason=f"path resolution I/O failed: {exc}",
                             route=None, report_path=None)

    out = Path(paths.out)
    report_path = Path(paths.report_json)
    work = Path(paths.work)
    trace["request"] = _request_summary(request, paths, nam_core)
    try:
        recover_pending_publication(out, report_path)
    except OSError as exc:
        return _finish_error(trace, code="io_error", stage="outcome",
                             reason=f"recovery of an interrupted publication failed: {exc}",
                             route=None, report_path=None)

    stage_dir: Path | None = None
    try:
        # ---- static option validation -------------------------------------
        try:
            _validate_request_options(request, assets)
            nam_sha, nam_rate, metadata_raw, nam_info = _validate_model(request)
            di_sha, probe_sha, renderer_sha = _validate_stimulus_and_renderer(
                request, nam_core)
            table_path, table_sha, calibration = _validate_table_and_v2(request, assets)
        except CompositionRefusal as exc:
            return _finish_composition_refusal(
                trace, exc, route=None, warnings=(), report_path=report_path)

        asset_paths = _asset_paths(request, assets)
        trace["identities"] = _jsonable({
            "nam_sha256": nam_sha,
            "nam_path": str(request.nam),
            "nam_name": Path(request.nam).name,
            "nam_native_rate_hz": nam_rate,
            "kemper_rate_hz": KEMPER_RATE_HZ,
            "nam_metadata": metadata_raw,
            "di_sha256": di_sha,
            "di_path": str(request.di),
            "probe_sha256": probe_sha,
            "probe_path": str(request.probe),
            "renderer_sha256": renderer_sha,
            "renderer_path": str(nam_core),
            "table_sha256": table_sha,
            "table_path": str(table_path),
            "v2_asset_path": str(asset_paths["v2_asset"]),
            "v2_asset_sha256": calibration.asset_sha256,
            "rig_defaults_path": str(asset_paths["rig_defaults"]),
            "direct_rig_assets_path": str(asset_paths["direct_rig_assets"]),
            "c80_preset_path": str(asset_paths["c80_preset"]),
            "c80_expected_sha256": a.C80_SHA256,
            "predictor_asset_path": str(asset_paths["predictor_asset"]),
        })

        # ---- acquisition: render, target, HF, rail, dense knees -----------
        try:
            acquired = _acquire(request, paths, nam_core,
                                {"nam_sha256": nam_sha, "renderer_sha256": renderer_sha},
                                services, trace)
        except CompositionRefusal as exc:
            return _finish_composition_refusal(trace, exc, route=None, warnings=(),
                                               report_path=report_path)
        except _PipelineIOError as exc:
            return _finish_error(trace, code="io_error", stage="observations",
                                 reason=exc.detail, cause=exc.cause, route=None,
                                 report_path=report_path)
        obs_set: SourceObservationSet = acquired["obs_set"]
        target = acquired["target"]
        hf_ratio = acquired["hf_ratio"]
        hf_reason = acquired["hf_reason"]
        rail_raw = acquired["rail"]
        a_rail = acquired["a_rail"]

        try:
            obs_contract = ca.observations_to_contract(
                obs_set,
                nam_sha256=nam_sha,
                di_sha256=di_sha,
                probe_sha256=probe_sha,
                source_power_256_db=tuple(target),
                rail=a_rail,
                clean_useful=None,
            )
        except a.ContractError as exc:
            raise CompositionRefusal("invalid_observation_contract", stage="observations",
                                     detail=str(exc)) from exc
        trace["contracts"] = {"observations": _safe_contract_dict(obs_contract)}

        # ---- route ---------------------------------------------------------
        try:
            c80_path = Path(asset_paths["c80_preset"])
            c80_available = c80_path.is_file()
            c80_sha = _sha_file(c80_path) if c80_available else None
            preset_name = None
            preset_sha = None
            preset_available = False
            if request.cab_preset is not None:
                preset_path = Path(request.cab_preset)
                preset_available = preset_path.is_file()
                if preset_available:
                    preset_sha = _sha_file(preset_path)
                    preset_name = preset_path.name
            # The synthetic flat-control asset is not part of the validated C80
            # packaged set (--cab flat is refused earlier); report availability only
            # from the packaged calibration resources so a source checkout and an
            # installed wheel produce identical report semantics.
            flat_path = _packaged_calibration_file("synthetic-flat-control.kpreset")
            cabinet_assets = CabinetAssets(
                c80_available=c80_available,
                c80_asset_name=(preset_name if request.cab_preset is not None and preset_available
                                else (C80_PRESET_FILENAME if c80_available else None)),
                c80_sha256=(preset_sha if request.cab_preset is not None and preset_available
                            else c80_sha),
                expected_c80_sha256=a.C80_SHA256,
                flat_available=flat_path.is_file(),
                flat_asset_name="synthetic-flat-control.kpreset",
                preset_available=preset_available,
                preset_asset_name=preset_name,
                preset_sha256=preset_sha,
            )
            evidence = SourceRouteEvidence(
                metadata_gain=metadata_raw.get("gain"),
                gear_type=metadata_raw.get("gear_type"),
                hf_ratio_db=hf_ratio,
                hf_reason=hf_reason,
                measurement_valid=(hf_ratio is not None and math.isfinite(float(hf_ratio))),
            )
            route_request = RouteRequest(
                cab=request.cab,
                cab_preset=(str(request.cab_preset)
                            if request.cab_preset is not None else None),
                instrument=request.instrument,
                record_supplied=False,
            )
            decision: RouteDecision = resolve_route(route_request, evidence, cabinet_assets)
            trace["route"] = {
                "decision": _jsonable(decision.to_dict()),
                "evidence": _jsonable({
                    "metadata_gain": evidence.metadata_gain,
                    "gear_type": evidence.gear_type,
                    "hf_ratio_db": evidence.hf_ratio_db,
                    "hf_reason": evidence.hf_reason,
                    "measurement_valid": evidence.measurement_valid,
                }),
                "assets": _jsonable({
                    "c80_available": c80_available,
                    "c80_asset_name": cabinet_assets.c80_asset_name,
                    "c80_sha256": cabinet_assets.c80_sha256,
                    "flat_available": cabinet_assets.flat_available,
                    "preset_available": preset_available,
                    "preset_name": preset_name,
                    "preset_sha256": preset_sha,
                }),
            }
            if not decision.selected or decision.route not in ("C80", "Direct"):
                raise CompositionRefusal(
                    decision.reason or "route_refused", stage="route",
                    detail="; ".join(decision.reasons or (decision.reason or "route refused")),
                    details={"route_decision": _jsonable(decision.to_dict())},
                    warnings=(),
                )
            try:
                route_contract = ca.route_to_contract(decision)
            except a.ContractError as exc:
                raise CompositionRefusal(
                    "route_contract_incompatible", stage="route",
                    detail=str(exc), warnings=(),
                ) from exc
            trace["contracts"]["route"] = _safe_contract_dict(route_contract)
            route = str(decision.route)
        except CompositionRefusal as exc:
            return _finish_composition_refusal(
                trace, exc, route=None, warnings=(),
                report_path=report_path)

        # ---- operating point (93B) ----------------------------------------
        try:
            grid = neutral_grid_from_v2(calibration, route)
            limits = operating_limits_from_v2(calibration, route)
            policy = SelectionPolicy()
            try:
                op_decision = resolve_operating_point(
                    obs_set, grid, route=route, limits=limits, policy=policy)
            except (ValueError, TypeError, DenseIntegrityError) as exc:
                raise CompositionRefusal("operating_point_selection_error",
                                         stage="operating_point",
                                         detail=str(exc)) from exc
            trace["operating_point"] = {
                "decision": _jsonable(op_decision.to_dict(include_candidates=False)),
                "selection_policy": {
                    "min_valid": int(policy.min_valid),
                    "require_distribution": bool(policy.require_distribution),
                    "require_law_domain": bool(policy.require_law_domain),
                    "require_ds_unsaturated": bool(policy.require_ds_unsaturated),
                    "require_delivery_max": bool(policy.require_delivery_max),
                },
            }
            if not op_decision.selected or op_decision.E is None:
                try:
                    refusal_reason = ca.operating_point_refusal(op_decision)
                except a.ContractError as exc:
                    raise CompositionRefusal("operating_point_refused", stage="operating_point",
                                             detail=op_decision.impossibility or exc) from exc
                op_warn = _op_warnings(op_decision)
                route_obj = calibration.routes[route]
                d_delivery = None
                if op_decision.E is not None:
                    d_delivery = _d_delivery_check(route_obj, int(op_decision.E))
                    trace["operating_point"]["d_delivery_check"] = d_delivery
                    trace["operating_point"]["evaluated_neutral_availability"] = (
                        _stage_availabilities(calibration, route, int(op_decision.E)))
                refusal_text = refusal_reason.reason
                if refusal_reason.code in {
                        "law_domain_unvalidated", "ds_saturation_not_supported",
                        "effective_gain_above_asset_maximum"} and d_delivery:
                    refusal_text = d_delivery.get("detail") or refusal_text
                    adjustments = d_delivery.get("adjustments") or []
                    if adjustments:
                        add = "; ".join(str(a.get("detail")) for a in adjustments)
                        if add and add not in refusal_text:
                            refusal_text = refusal_text + "; " + add
                stopped = {
                    "stage": "operating_point",
                    "code": refusal_reason.code,
                    "owner": ("93B.operating_point._screen_law"
                              if refusal_reason.code in {
                                  "law_domain_unvalidated", "ds_saturation_not_supported",
                                  "effective_gain_above_asset_maximum"}
                              else "93B.operating_point.resolve_operating_point"),
                    "separate_from_safety": refusal_reason.code not in {
                        "law_domain_unvalidated", "ds_saturation_not_supported",
                        "effective_gain_above_asset_maximum"},
                }
                trace["guards"] = _guard_ownership(stopped)
                ordered = _collect_contract_warnings(
                    route_contract, obs_contract) + op_warn
                return _finish_refused(
                    trace,
                    code=refusal_reason.code,
                    stage=refusal_reason.stage,
                    reason=refusal_text,
                    category=_refusal_category(refusal_reason.code,
                                               refusal_reason.stage),
                    warnings=ordered,
                    route=route,
                    report_path=report_path,
                    rig_path=None,
                    observed_value=refusal_reason.observed_value,
                    observed_unit=refusal_reason.observed_unit,
                    observed_bins=refusal_reason.observed_bins,
                    applicable_range=refusal_reason.applicable_range,
                    details={"impossibility": op_decision.impossibility,
                             "reasons": list(op_decision.reasons),
                             "E": op_decision.E,
                             "tier": op_decision.tier,
                             "d_delivery_check": _jsonable(d_delivery),
                             "operating_point": _jsonable(
                                 op_decision.to_dict(include_candidates=False))},
                )
            # selected operating point
            route_obj = calibration.routes[route]
            trace["operating_point"]["d_delivery_check"] = _d_delivery_check(
                route_obj, int(op_decision.E))
            trace["operating_point"]["neutral_availability"] = _stage_availabilities(
                calibration, route, int(op_decision.E))
        except CompositionRefusal as exc:
            return _finish_composition_refusal(
                trace, exc, route=route, warnings=_collect_contract_warnings(
                    route_contract, obs_contract),
                report_path=report_path)

        op_warnings_a = _op_warnings(op_decision)

        # ---- neutral knees -> drive (93B) ---------------------------------
        E = int(op_decision.E)
        knees_p = v2.predict_knees_v2(calibration, route, E)
        base_p = v2.predict_base_v2(calibration, route, E)
        trace["neutral_knees"] = _component_trace(knees_p)
        trace["neutral_base"] = _component_trace(base_p)
        prior_op_warnings = _collect_contract_warnings(
            route_contract, obs_contract) + op_warnings_a
        if knees_p.status != "supported" or knees_p.values is None:
            stopped = {
                "stage": "decoded_drive",
                "code": "neutral_knees_unavailable",
                "owner": "dense_asset_v2.predict_knees_v2",
                "component": "knees",
                "component_reason": knees_p.reason,
            }
            trace["guards"] = _guard_ownership(stopped)
            warning = _missing_neutral_warning(
                "neutral_knees_unavailable", knees_p.reason, "knees", route, E,
                base_p.status != "supported" or base_p.values is None,
                base_p.reason)
            return _finish_refused(
                trace,
                code="neutral_knees_unavailable",
                stage="decoded_drive",
                reason=(f"v2 neutral knee response is unavailable at route={route} E={E}: "
                        f"{knees_p.reason}; base component status={base_p.status}"
                        + (f" ({base_p.reason})" if base_p.reason else "") +
                        ". C boundary estimates cannot supply missing neutral data and no "
                        "neutral curve is invented."),
                category="calibration_domain",
                warnings=prior_op_warnings + (warning,),
                route=route,
                report_path=report_path,
                rig_path=None,
                details={"E": E, "route": route,
                         "knees": _component_trace(knees_p),
                         "base": _component_trace(base_p),
                         "component_reasons": [knees_p.reason, base_p.reason]},
            )
        try:
            drive = build_drive_with_inferred_corrections(
                obs_set, tuple(float(v) for v in knees_p.values),
                route=route, E=E)
        except (TypeError, ValueError, DenseIntegrityError) as exc:
            raise CompositionRefusal("drive_inference_error", stage="decoded_drive",
                                     detail=str(exc))
        trace["drive"] = {
            "decision": _jsonable(drive.to_dict()),
            "measured_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask)
                              if flag],
            "inferred_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask)
                              if flag],
            "measured_mask": [bool(v) for v in drive.measured_mask],
            "inferred_mask": [bool(v) for v in drive.inferred_mask],
            "bin_methods": (None if drive.bin_methods is None
                            else list(drive.bin_methods)),
            "proposal": bool(drive.proposal),
            "validation_status": drive.validation_status,
            "neutral_knees_sha256": _array_sha(tuple(float(v) for v in knees_p.values)),
        }
        if not drive.supported or drive.requested_drive_db is None:
            drive_warn = _drive_refusal_warnings(drive)
            stopped = {
                "stage": "decoded_drive",
                "code": drive.reason or "drive_refused",
                "owner": "nam2krig.conversion.drive.build_drive_with_inferred_corrections",
            }
            trace["guards"] = _guard_ownership(stopped)
            return _finish_refused(
                trace,
                code=drive.reason or "drive_refused",
                stage="decoded_drive",
                reason=drive.impossibility or drive.reason or "drive construction refused",
                category=_refusal_category(drive.reason or "drive_refused",
                                           "decoded_drive"),
                warnings=prior_op_warnings + drive_warn,
                route=route,
                report_path=report_path,
                rig_path=None,
                details={"reasons": list(drive.reasons),
                         "impossibility": drive.impossibility},
            )
        requested_drive = tuple(float(v) for v in drive.requested_drive_db)
        drive_enc = encode_drive_bank(requested_drive)
        if drive_enc is None:
            drive_warn = _drive_refusal_warnings(drive)
            stopped = {"stage": "decoded_drive", "code": "drive_encoding_error",
                       "owner": "nam2krig.conversion.protection.encode_drive_bank"}
            trace["guards"] = _guard_ownership(stopped)
            return _finish_refused(
                trace,
                code="drive_encoding_error",
                stage="decoded_drive",
                reason=("requested 0x11 drive does not encode/quantise in the shipping "
                        "0x11 codec within tolerance"),
                category="safety_delivery_policy",
                warnings=prior_op_warnings + drive_warn,
                route=route,
                report_path=report_path,
                rig_path=None,
            )
        decoded_drive = tuple(float(v) for v in drive_enc["decoded_db"])
        block_sha = hashlib.sha256(drive_enc["block"]).hexdigest()
        quant_rms = float(drive_enc["check"]["bins"]["rms_db_vs_request"])
        max_err = float(drive_enc["max_request_decode_error_db"])
        try:
            op_contract = ca.operating_point_to_contract(
                op_decision,
                inferred_bins=tuple(k for k, flag in zip(KNEE_BINS, drive.inferred_mask)
                                    if flag),
            )
            drive_contract = ca.drive_to_contract(
                drive,
                decoded_256_db=decoded_drive,
                block_sha256=block_sha,
                quant_rms_db_vs_request=quant_rms,
                max_request_decode_error_db=max_err,
            )
        except a.ContractError as exc:
            raise CompositionRefusal("invalid_stage_contract", stage="decoded_drive",
                                     detail=str(exc))
        trace["contracts"]["operating_point"] = _safe_contract_dict(op_contract)
        trace["contracts"]["decoded_drive"] = _safe_contract_dict(drive_contract)
        trace["drive"].update({
            "requested_sha256": a.sha256_compact_json(requested_drive),
            "decoded_sha256": a.sha256_compact_json(decoded_drive),
            "block_sha256": block_sha,
            "quant_rms_db_vs_request": quant_rms,
            "max_request_decode_error_db": max_err,
            "requested_drive_db": [float(v) for v in requested_drive],
            "decoded_drive_db": [float(v) for v in decoded_drive],
            "measured_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask)
                              if flag],
            "inferred_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask)
                              if flag],
        })
        all_prior_warnings = prior_op_warnings + tuple(drive_contract.warnings)

        # ---- neutral base -> prediction (93C) -----------------------------
        if base_p.status != "supported" or base_p.values is None:
            stopped = {
                "stage": "predicted_response",
                "code": "neutral_base_unavailable",
                "owner": "dense_asset_v2.predict_base_v2",
                "component": "base",
                "component_reason": base_p.reason,
            }
            trace["guards"] = _guard_ownership(stopped)
            warning = _missing_neutral_warning(
                "neutral_base_unavailable", base_p.reason, "base", route, E,
                knees_p.status != "supported" or knees_p.values is None,
                knees_p.reason)
            return _finish_refused(
                trace,
                code="neutral_base_unavailable",
                stage="predicted_response",
                reason=(f"v2 neutral base response is unavailable at route={route} E={E}: "
                        f"{base_p.reason}. C boundary estimates cannot supply missing "
                        "neutral data and no neutral curve is invented."),
                category="calibration_domain",
                warnings=all_prior_warnings + (warning,),
                route=route,
                report_path=report_path,
                rig_path=None,
                details={"E": E, "route": route,
                         "knees": _component_trace(knees_p),
                         "base": _component_trace(base_p),
                         "component_reasons": [knees_p.reason, base_p.reason]},
            )
        neutral_base = tuple(float(v) for v in base_p.values)
        try:
            if services.predictor_asset is None:
                predictor_asset = pl.load_packaged_predictor_asset()
            else:
                predictor_asset = pl.validate_predictor_asset(services.predictor_asset)
        except pl.PredictorCalibrationMissingError as exc:
            raise CompositionRefusal(
                "missing_calibration_file", stage="predicted_response",
                detail=str(exc),
                details={"kind": exc.kind, "location": exc.location},
            ) from exc
        except pl.PredictorCalibrationError as exc:
            raise CompositionRefusal(
                "predictor_calibration_corrupt", stage="predicted_response",
                detail=str(exc)) from exc
        trace["identities"]["predictor_asset_sha256"] = predictor_asset.asset_sha256
        trace["identities"]["predictor_asset_version"] = predictor_asset.asset_version
        trace["identities"]["predictor_calibration_revision"] = (
            predictor_asset.calibration_revision)
        trace["identities"]["predictor_protocol_sha256"] = predictor_asset.protocol.sha256
        trace["identities"]["predictor_protocol_version"] = predictor_asset.protocol.version
        trace["identities"]["predictor_protocol_stimulus_sha256"] = (
            predictor_asset.protocol.stimulus_sha256)

        if predictor_asset.protocol.stimulus_sha256 != di_sha:
            raise CompositionRefusal(
                "stimulus_protocol_mismatch", stage="predicted_response",
                detail="predictor protocol stimulus digest disagrees with the actual DI identity",
                details={"predictor_stimulus_sha256":
                         predictor_asset.protocol.stimulus_sha256,
                         "actual_di_sha256": di_sha})
        try:
            pred_request = make_prediction_request(
                route=route,
                effective_gain=int(op_decision.E),
                written_gain=int(op_decision.written_gain),
                ds=int(op_decision.ds),
                definition=int(op_decision.definition),
                requested_drive_db=requested_drive,
                decoded_drive_db=decoded_drive,
            )
            pred = predict_delta(predictor_asset, pred_request)
        except (pr.PredictorIntegrityError, TypeError, ValueError) as exc:
            raise CompositionRefusal("prediction_failed", stage="predicted_response",
                                     detail=str(exc)) from exc
        trace["prediction"] = {
            "result": _jsonable(pred.as_dict(include_arrays=True)),
            "requested_drive_preserved": bool(
                pred.requested_drive_db == pred_request.requested_drive_db == requested_drive),
            "decoded_drive_preserved": bool(
                pred.decoded_drive_db == pred_request.decoded_drive_db == decoded_drive),
        }
        if not pred.supported or pred.delta_db is None:
            warnings_for_refusal = all_prior_warnings + tuple(
                ca.warning_to_contract(w, stage="predicted_response")
                for w in pred.warnings)
            stopped = {
                "stage": "predicted_response",
                "code": pred.reason or "no_computable_estimate",
                "owner": "nam2krig.conversion.predictor.predict_delta",
            }
            trace["guards"] = _guard_ownership(stopped)
            return _finish_refused(
                trace,
                code=pred.reason or "no_computable_estimate",
                stage="predicted_response",
                reason=(f"the calibrated predictor cannot evaluate route={route} E={E} "
                        f"with the requested controls: {pred.reason}"),
                category="calibration_domain",
                warnings=warnings_for_refusal,
                route=route,
                report_path=report_path,
                rig_path=None,
                details={"reasons": list(pred.reasons),
                         "reason_details": _jsonable(pred.reason_details),
                         "requested_coordinates": pred.requested_coordinates.as_dict(),
                         "evaluated_coordinates": (
                             None if pred.evaluated_coordinates is None
                             else pred.evaluated_coordinates.as_dict())},
            )
        try:
            pred_contract = pred.to_predicted_response_contract(neutral_base)
        except (a.ContractError, pr.PredictorIntegrityError, TypeError, ValueError) as exc:
            raise CompositionRefusal("invalid_prediction_contract", stage="predicted_response",
                                     detail=str(exc)) from exc
        try:
            _verify_stage_consistency(
                route_contract=route_contract,
                observations_contract=obs_contract,
                op_contract=op_contract,
                drive_contract=drive_contract,
                pred_contract=pred_contract,
                prediction=pred,
                predictor_asset=predictor_asset,
                op_decision=op_decision,
                di_sha=di_sha,
                decoded_drive=decoded_drive,
                requested_drive=requested_drive,
            )
        except a.ContractError as exc:
            raise CompositionRefusal("inconsistent_stage_contract",
                                     stage="predicted_response",
                                     detail=str(exc)) from exc
        trace["contracts"]["predicted_response"] = _safe_contract_dict(pred_contract)
        trace["protocols"] = {
            "measurement_protocol_digest": obs_contract.protocol_digest,
            "original_measurement_protocol_digest": obs_set.original_protocol_digest,
            "retry_protocol_digests": list(obs_contract.retry_protocol_digests),
            "predictor_protocol_sha256": predictor_asset.protocol.sha256,
            "predictor_protocol_version": predictor_asset.protocol.version,
            "predictor_stimulus_sha256": predictor_asset.protocol.stimulus_sha256,
            "contract_version": a.CONTRACT_VERSION,
            "stimulus_di_sha256": di_sha,
            "probe_sha256": probe_sha,
            "renderer_sha256": renderer_sha,
            "model_sha256": nam_sha,
        }
        trace["prediction"]["contract"] = _safe_contract_dict(pred_contract)
        trace["prediction"]["neutral_base_sha256"] = a.sha256_compact_json(neutral_base)
        trace["prediction"]["evaluation_kind"] = pred.evaluation_kind
        trace["prediction"]["unvalidated_for_f"] = bool(pred.unvalidated_for_f)
        trace["prediction"]["unvalidated_regions"] = list(pred.unvalidated_regions)

        all_input_warnings = tuple(
            w for w in _collect_contract_warnings(
                route_contract, obs_contract, op_contract,
                drive_contract, pred_contract)
        )
        a.validate_warnings_in_order(all_input_warnings)

        # ---- metadata / request / rail ------------------------------------
        if request.no_metadata:
            metadata_contract = RigMetadata(strings=None,
                                            instrument=(request.instrument or DEFAULT_INSTRUMENT))
        else:
            try:
                strings = km.nam_strings(
                    metadata_raw, Path(request.nam), {}, KEMPER_RATE_HZ,
                    cab_asset=(route_contract.asset_name if route == "C80" else None))
            except (KeyError, TypeError, ValueError) as exc:
                raise CompositionRefusal("invalid_metadata", stage="outcome",
                                         detail=f"could not derive rig metadata: {exc}") from exc
            metadata_contract = RigMetadata(
                strings=strings,
                instrument=(request.instrument or DEFAULT_INSTRUMENT),
            )
        explicit = ExplicitRequest(
            cabinet=request.cab,
            cabinet_preset=(Path(request.cab_preset)
                            if request.cab_preset is not None else None),
        )
        internal_rail = InternalRailObservation(
            railed=bool(rail_raw.get("railed", False)),
            strict=bool(request.strict_rail),
            peak_dbfs=(None if rail_raw.get("peak_0") is None
                       else float(rail_raw.get("peak_0"))),
            detail=("source model output is railed at the -20 dB reference"
                    if rail_raw.get("railed") else None),
        )

        # ---- compose to a private staging rig (93D) -----------------------
        out.parent.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.stage.", dir=str(out.parent)))
        staged_rig = stage_dir / "rig.stage"
        try:
            outcome: CompositionOutcome = compose_a_contracts(
                route=route_contract,
                operating_point=op_contract,
                decoded_drive=drive_contract,
                predicted_response=pred_contract,
                target_spectrum_db=target,
                out_path=staged_rig,
                observations=obs_contract,
                warnings=None,
                rail=internal_rail,
                explicit_request=explicit,
                metadata=metadata_contract,
                assets=assets,
                work_dir=work,
            )
        except CompositionRefusal as exc:
            _remove_stage_dir(stage_dir)
            stage_dir = None
            return _finish_composition_refusal(
                trace, exc, route=route, warnings=all_input_warnings,
                report_path=report_path)
        except OSError as exc:
            _remove_stage_dir(stage_dir)
            stage_dir = None
            return _finish_error(trace, code="io_error", stage="verification",
                                 reason=f"composition/publication I/O failed: {exc}",
                                 route=route, report_path=report_path)
        except a.ContractError as exc:
            _remove_stage_dir(stage_dir)
            stage_dir = None
            return _finish_refused(
                trace, code="invalid_contract", stage="outcome", reason=str(exc),
                category="input_validation", warnings=all_input_warnings,
                route=route, report_path=report_path, rig_path=None)

        outcome_dict = outcome.to_dict()
        outcome_dict["rig_path"] = str(out)
        outcome_dict["report_path"] = str(report_path)
        outcome_contract = outcome.outcome_contract()
        protections_contract = outcome.protections_contract()
        outcome_contract = a.OutcomeContract(
            status=outcome_contract.status,
            warnings=outcome_contract.warnings,
            refusal=None,
            route=outcome_contract.route,
            output_path=str(out),
            output_sha256=outcome_contract.output_sha256,
            verification_ok=True,
            reason=None,
        )
        outcome_contract.validate()
        warnings_tuple = tuple(outcome.warnings)
        status = "warning" if warnings_tuple else "normal"
        trace.update({
            "status": status,
            "route_name": route,
            "outcome": _safe_contract_dict(outcome_contract),
            "contracts": {
                **trace.get("contracts", {}),
                "protections": _safe_contract_dict(protections_contract),
            },
            "composition": outcome_dict,
            "warnings": [warning_to_dict(w) for w in warnings_tuple],
            "warning_count": len(warnings_tuple),
            "terminal_reason": None,
            "refusal": None,
            "output": {
                "path": str(out),
                "rig_sha256": outcome.rig_sha256,
                "rig_bytes": outcome.rig_bytes,
                "report_path": str(report_path),
                "pre_o1_rig_sha256": outcome.pre_o1_rig_sha256,
                "bank_sha256": dict(outcome.bank_sha256),
            },
            "guards": _guard_ownership(),
            "runtime_verification_scope": outcome.runtime_verification_scope,
        })
        trace["contracts"]["outcome"] = _safe_contract_dict(outcome_contract)
        trace["result"] = {
            "route": route,
            "effective_gain": int(op_decision.E),
            "requested_controls": dict(outcome.requested_controls),
            "applied_controls": dict(outcome.applied_controls),
            "operations_applied": list(outcome.operations_applied),
            "transform_counts": dict(outcome.transform_counts),
            "cabinet": dict(outcome.cabinet),
            "rig_sha256": outcome.rig_sha256,
            "rig_bytes": outcome.rig_bytes,
            "warnings": [warning_to_dict(w) for w in warnings_tuple],
        }
        try:
            _publish_pair(out, staged_rig, report_path, trace, stage_dir=stage_dir)
        except OSError as exc:
            recoverable = _txn_path(out).exists()
            if not recoverable:
                _remove_stage_dir(stage_dir)
            stage_dir = None
            trace.pop("output", None)
            if recoverable:
                reason = ("publication failed and rollback was not completed; recoverable "
                          f"transaction retained for retry: {exc}")
            else:
                reason = f"publication failed; prior rig/report preserved: {exc}"
            return _finish_error(trace, code="publication_failed", stage="verification",
                                 reason=reason, route=route, report_path=None)
        stage_dir = None
        return BuildResult(
            status=status,
            exit_code=0,
            trace=trace,
            outcome=_safe_contract_dict(outcome_contract),
            warnings=tuple(warning_to_dict(w) for w in warnings_tuple),
            refusal=None,
            error=None,
            rig_path=str(out),
            report_path=str(report_path),
            rig_sha256=outcome.rig_sha256,
        )
    except CompositionRefusal as exc:
        if stage_dir is not None:
            _remove_stage_dir(stage_dir)
        return _finish_composition_refusal(
            trace, exc, route=trace.get("route_name"),
            warnings=tuple(coerce_warning(w) for w in exc.warnings)
            if exc.warnings else (),
            report_path=report_path)
    except _PipelineIOError as exc:
        if stage_dir is not None:
            _remove_stage_dir(stage_dir)
        return _finish_error(trace, code="io_error", stage="outcome",
                             reason=exc.detail, cause=exc.cause,
                             route=trace.get("route_name"), report_path=report_path)
    except OSError as exc:
        if stage_dir is not None:
            _remove_stage_dir(stage_dir)
        return _finish_error(trace, code="io_error", stage="outcome",
                             reason=f"I/O failure: {exc}", route=trace.get("route_name"),
                             report_path=report_path)


def _default_nam_core() -> Path:
    from .request import NAM_CORE

    return Path(NAM_CORE)


def _extract_paths(request: Request, nam_core: Path) -> ResolvedPaths:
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


def _array_sha(values: Sequence[float]) -> str:
    return a.sha256_compact_json(values)


def _component_trace(pred: Any) -> dict[str, Any]:
    out = {
        "status": pred.status,
        "reason": pred.reason,
        "reasons": list(pred.reasons),
        "component": pred.component,
        "route": pred.route,
        "effective_gain": pred.effective_gain,
        "bracket": _jsonable(pred.bracket),
        "exact_gain": bool(pred.exact_gain),
        "used_knots": list(pred.used_knots),
        "asset_sha256": pred.asset_sha256,
        "values": None if pred.values is None else [float(v) for v in pred.values],
        "sha256": (None if pred.values is None else _array_sha(
            tuple(float(v) for v in pred.values))),
    }
    return out


def _op_warnings(decision: Any) -> tuple[a.Warning, ...]:
    valid = tuple(int(k) for k in decision.valid_bins)
    invalid = tuple(int(k) for k in decision.invalid_bins)
    out: list[a.Warning] = []
    for warning in decision.warnings:
        out.append(ca.warning_to_contract(
            warning, stage="operating_point",
            measured_bins=valid, inferred_bins=invalid))
    a.validate_warnings_in_order(out)
    return tuple(out)


def _drive_refusal_warnings(drive: Any) -> tuple[a.Warning, ...]:
    measured = tuple(int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask) if flag)
    inferred = tuple(int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask) if flag)
    return tuple(ca.warning_to_contract(
        w, stage="decoded_drive", measured_bins=measured, inferred_bins=inferred)
        for w in drive.warnings)


def _missing_neutral_warning(code: str, component_reason: str | None,
                             component: str, route: str, E: int,
                             other_missing: bool, other_reason: str | None) -> a.Warning:
    details = [("component", component), ("route", route), ("E", str(E)),
               ("component_reason", str(component_reason))]
    if other_missing:
        details.append(("other_component_status", f"unavailable:{other_reason}"))
    warning = a.Warning(
        code=code,
        stage=("decoded_drive" if component == "knees" else "predicted_response"),
        applicable_range=a.ApplicableRange(
            description=f"validated v2 neutral {component} knot support at the physical route",
            unit="effective_gain"),
        action="refuse_conversion_do_not_invent_or_substitute_neutral_response",
        consequence=(
            f"The calibrated neutral {component} response is unavailable at route={route} "
            f"E={E}; no physical drive/response prediction is computable and no neutral curve "
            "is invented. C boundary estimates cannot supply missing neutral data."),
        details=tuple(details),
    )
    warning.validate()
    return warning


def _verify_stage_consistency(*, route_contract: a.RouteContract,
                              observations_contract: a.ObservationsContract,
                              op_contract: a.OperatingPointContract,
                              drive_contract: a.DecodedDriveContract,
                              pred_contract: a.PredictedResponseContract,
                              prediction: Any, predictor_asset: Any,
                              op_decision: Any, di_sha: str,
                              decoded_drive: Sequence[float],
                              requested_drive: Sequence[float]) -> None:
    route = route_contract.route
    if not (op_contract.route == route and drive_contract.route == route
            and pred_contract.requested_route == route
            and pred_contract.evaluated_route == route):
        raise a.ContractError("stage contracts disagree on the physical route")
    E = int(op_contract.effective_gain_E)
    if not (int(drive_contract.effective_gain_E) == E
            and int(pred_contract.requested_effective_gain_E) == E
            and int(prediction.requested_coordinates.effective_gain) == E):
        raise a.ContractError("stage contracts disagree on the effective Gain E")
    req_coords = prediction.requested_coordinates
    if (int(req_coords.written_gain) != int(op_contract.written_gain)
            or int(req_coords.ds) != int(op_contract.ds)
            or int(req_coords.definition) != int(op_contract.definition)):
        raise a.ContractError("prediction requested controls disagree with the operating point")
    if tuple(float(v) for v in prediction.requested_drive_db) != tuple(
            float(v) for v in requested_drive):
        raise a.ContractError("prediction did not preserve the requested drive")
    if tuple(float(v) for v in prediction.decoded_drive_db) != tuple(
            float(v) for v in decoded_drive):
        raise a.ContractError("prediction did not preserve the decoded drive")
    if tuple(float(v) for v in drive_contract.requested_256_db) != tuple(
            float(v) for v in requested_drive):
        raise a.ContractError("decoded drive contract requested vector mismatch")
    if tuple(float(v) for v in drive_contract.decoded_256_db) != tuple(
            float(v) for v in decoded_drive):
        raise a.ContractError("decoded drive contract decoded vector mismatch")
    if op_contract.definition != 8192 or op_contract.gate != 10100:
        raise a.ContractError("operating point fixed controls mismatch")
    if route_contract.route_controls != op_contract.route_controls:
        raise a.ContractError("route controls disagree between route and operating point")
    if observations_contract.nam_sha256 != observations_contract.nam_sha256.lower():
        raise a.ContractError("model digest is not canonical")
    if observations_contract.di_sha256 != di_sha \
            or observations_contract.di_sha256 != a.DI_SHA256:
        raise a.ContractError("observation DI identity mismatch")
    if predictor_asset.protocol.stimulus_sha256 != observations_contract.di_sha256:
        raise a.ContractError("predictor protocol stimulus disagrees with observations DI")
    if pred_contract.protocol_sha256 != predictor_asset.protocol.sha256:
        raise a.ContractError("predicted response protocol digest mismatch")
    if drive_contract.measured_bins != tuple(
            k for k, flag in zip(KNEE_BINS, op_decision.mask) if flag):
        raise a.ContractError("drive measured bins disagree with operating-point evidence mask")
    if pred_contract.neutral_base_256_db is None or pred_contract.predicted_delta_256_db is None:
        raise a.ContractError("predicted response contract lacks base/delta arrays")


# --------------------------------------------------------------------------- result finishing
def _set_terminal(trace: dict[str, Any], *, code: str, stage: str, reason: str,
                  category: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    refusal = {
        "status": "refused",
        "code": code,
        "stage": stage,
        "category": category,
        "reason": reason,
        "details": _jsonable(dict(details or {})),
    }
    trace["refusal"] = refusal
    trace["terminal_reason"] = {"code": code, "stage": stage, "reason": reason,
                                "category": category}
    return refusal


def _write_failure_report(report_path: Path | None,
                          trace: dict[str, Any]) -> Path | None:
    """Write failure diagnostics without replacing an existing report pair."""
    if report_path is None:
        return None
    report = Path(report_path)
    if report.exists() or report.is_symlink():
        trace["preserved_report_path"] = str(report)
        return None
    try:
        _write_json_atomic(report, trace)
    except OSError as exc:
        trace["report_write_error"] = str(exc)
        return None
    return report


def _finish_refused(
    trace: dict[str, Any], *, code: str, stage: str, reason: str, category: str,
    warnings: Sequence[Any], route: str | None, report_path: Path | None,
    rig_path: str | None, observed_value: float | None = None,
    observed_unit: str | None = None, observed_bins: Sequence[int] = (),
    applicable_range: a.ApplicableRange | None = None,
    details: Mapping[str, Any] | None = None,
) -> BuildResult:
    warnings_a = tuple(coerce_warning(w) for w in warnings)
    a.validate_warnings_in_order(warnings_a)
    stage_a = stage if stage in a.STAGES else {
        "route": "route", "observations": "observations",
        "operating_point": "operating_point", "decoded_drive": "decoded_drive",
        "predicted_response": "predicted_response",
    }.get(stage, "outcome")
    safe_code = code if all(c.islower() or c.isdigit() or c == "_" for c in code) else \
        "conversion_refused"
    refusal_reason = a.RefusalReason(
        code=safe_code,
        stage=stage_a,
        reason=reason or safe_code,
        observed_value=(None if observed_value is None else float(observed_value)),
        observed_unit=observed_unit,
        observed_bins=tuple(sorted(set(int(k) for k in observed_bins))),
        applicable_range=applicable_range,
    )
    outcome = a.OutcomeContract(
        status="refused",
        warnings=warnings_a,
        refusal=refusal_reason,
        route=route if route in a.ROUTE_CONTROLS else None,
        output_path=None,
        output_sha256=None,
        verification_ok=False,
        reason=reason,
    )
    outcome.validate()
    refusal = _set_terminal(trace, code=safe_code, stage=stage_a, reason=reason,
                            category=category, details=details)
    existing_guards = trace.get("guards")
    existing_stopped = (existing_guards.get("stopped")
                        if isinstance(existing_guards, Mapping) else None)
    stopped = dict(existing_stopped or {})
    stopped["stage"] = stopped.get("stage", stage_a)
    stopped["code"] = safe_code
    stopped["category"] = category
    trace["guards"] = _guard_ownership(stopped)
    trace.update({
        "status": "refused",
        "outcome": _safe_contract_dict(outcome),
        "warnings": [warning_to_dict(w) for w in warnings_a],
        "warning_count": len(warnings_a),
        "output": None,
        "result": None,
    })
    trace.setdefault("contracts", {})["outcome"] = _safe_contract_dict(outcome)
    written_report = _write_failure_report(report_path, trace)
    return BuildResult(
        status="refused",
        exit_code=2,
        trace=trace,
        outcome=_safe_contract_dict(outcome),
        warnings=tuple(warning_to_dict(w) for w in warnings_a),
        refusal=refusal,
        error=None,
        rig_path=None,
        report_path=(str(written_report) if written_report is not None else None),
        rig_sha256=None,
    )


def _finish_composition_refusal(
    trace: dict[str, Any], exc: CompositionRefusal, *, route: str | None,
    warnings: Sequence[Any] = (), report_path: Path | None = None,
) -> BuildResult:
    existing = tuple(warnings) if warnings else ()
    merged = list(existing)
    for item in exc.warnings or ():
        w = coerce_warning(item)
        if not any((w.code == x.code and w.stage == x.stage
                    and w.observed_bins == x.observed_bins
                    and w.consequence == x.consequence) for x in merged):
            merged.append(w)
    ordered = tuple(merged)
    # Validate/normalise; the compose stage preserves its own ordered warnings.
    a.validate_warnings_in_order(ordered)
    code = exc.code
    stage = exc.stage
    stage_map = {
        "cabinet": "route", "record_protection": "protections", "record": "protections",
        "volume_protection": "protections", "o1_edit": "protections",
        "build": "verification", "decode": "verification", "metadata": "verification",
        "verification": "verification", "source_rail": "outcome",
        "assets": "outcome", "model": "outcome", "request": "outcome",
    }
    stage_a = stage_map.get(stage, stage)
    category = _refusal_category(code, stage_a)
    refusal_block = {
        "status": "refused",
        "code": code,
        "stage": stage_a,
        "internal_stage": stage,
        "category": category,
        "reason": exc.detail,
        "cause": exc.cause,
        "details": _jsonable(dict(exc.details)),
    }
    trace["refusal"] = refusal_block
    trace["terminal_reason"] = {
        "code": code, "stage": stage_a, "reason": exc.detail, "category": category,
    }
    existing_guards = trace.get("guards")
    existing_stopped = (existing_guards.get("stopped")
                        if isinstance(existing_guards, Mapping) else None)
    stopped = dict(existing_stopped or {})
    stopped["stage"] = stopped.get("stage", stage_a)
    stopped["code"] = stopped.get("code", code)
    stopped["category"] = category
    trace["guards"] = _guard_ownership(stopped)
    if route in a.ROUTE_CONTROLS:
        trace["route_name"] = route
    # Build the frozen refused outcome when the code/stage can be represented.
    safe_code = code if all(c.islower() or c.isdigit() or c == "_" for c in code) else \
        "conversion_refused"
    stage_for_contract = stage_a if stage_a in a.STAGES else "outcome"
    try:
        refusal_reason = a.RefusalReason(
            code=safe_code,
            stage=stage_for_contract,
            reason=exc.detail or safe_code,
            observed_bins=tuple(sorted(set(
                int(k) for k in (exc.details.get("observed_bins") or ())
                if isinstance(k, int) and 0 <= k < BIN_COUNT))),
        )
        outcome = a.OutcomeContract(
            status="refused",
            warnings=ordered,
            refusal=refusal_reason,
            route=route if route in a.ROUTE_CONTROLS else None,
            output_path=None,
            output_sha256=None,
            verification_ok=False,
            reason=exc.detail,
        )
        outcome.validate()
        outcome_dict = _safe_contract_dict(outcome)
    except (a.ContractError, ValueError, TypeError):
        outcome_dict = None
    trace.update({
        "status": "refused",
        "outcome": outcome_dict,
        "warnings": [warning_to_dict(w) for w in ordered],
        "warning_count": len(ordered),
        "output": None,
        "result": None,
    })
    trace.setdefault("contracts", {})["outcome"] = outcome_dict
    written_report = _write_failure_report(report_path, trace)
    return BuildResult(
        status="refused",
        exit_code=2,
        trace=trace,
        outcome=outcome_dict,
        warnings=tuple(warning_to_dict(w) for w in ordered),
        refusal=_jsonable(refusal_block),
        error=None,
        rig_path=None,
        report_path=(str(written_report) if written_report is not None else None),
        rig_sha256=None,
    )


def _finish_error(trace: dict[str, Any], *, code: str, stage: str, reason: str,
                  route: str | None, report_path: Path | None,
                  cause: str | None = None) -> BuildResult:
    error = {
        "status": "error",
        "code": code,
        "stage": stage,
        "reason": reason,
        "cause": cause,
    }
    trace["error"] = error
    trace["refusal"] = None
    trace["terminal_reason"] = {"code": code, "stage": stage, "reason": reason,
                                "category": "io_error"}
    existing_guards = trace.get("guards")
    existing_stopped = (existing_guards.get("stopped")
                        if isinstance(existing_guards, Mapping) else None)
    stopped = dict(existing_stopped or {})
    stopped["stage"] = stage
    stopped["code"] = code
    stopped["category"] = "io_error"
    trace["guards"] = _guard_ownership(stopped)
    trace.update({
        "status": "error",
        "outcome": None,
        "warnings": trace.get("warnings", []),
        "warning_count": len(trace.get("warnings", [])),
        "output": trace.get("output") if code == "publication_failed" else None,
        "result": None,
    })
    if code == "publication_failed":
        trace["output"] = None
    written_report = _write_failure_report(report_path, trace)
    return BuildResult(
        status="error",
        exit_code=1,
        trace=trace,
        outcome=None,
        warnings=tuple(trace.get("warnings", [])),
        refusal=None,
        error=error,
        rig_path=None,
        report_path=(str(written_report) if written_report is not None else None),
        rig_sha256=None,
    )


__all__ = [
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "TOOL_NAME",
    "PipelineServices",
    "BuildResult",
    "convert",
    "recover_pending_publication",
    "resolve_input_collision",
]
