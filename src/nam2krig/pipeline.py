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
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from . import contracts as a
from .calibration import loader as pl
from .report import (
    BuildResult,
    project_composition_success,
    record_drive_encode_trace,
    record_drive_trace,
    record_prediction_contract_trace,
    record_prediction_trace,
    collect_contract_warnings,
    component_trace,
    drive_refusal_warnings,
    finish_composition_refusal,
    finish_error,
    finish_refused,
    guard_ownership,
    missing_neutral_warning,
    op_warnings,
    refusal_category,
    safe_contract_dict,
)
from .calibration.loader import (
    validate_model as _validate_model,
    validate_stimulus_and_renderer as _validate_stimulus_and_renderer,
    validate_table_and_v2 as _validate_table_and_v2,
)
from .conversion import contract_adapter as ca
from .conversion import predictor as pr
from .kemper import metadata as km
from .measure.source import acquire_source as _acquire_source
from .conversion.contract_adapter import rail_observation_from_check
from .conversion.cabinet import resolve_route_for_request
from .conversion.contracts import RailObservation as InternalRailObservation
from .conversion.drive import build_drive_with_inferred_corrections
from .conversion.errors import CompositionRefusal
from .conversion.operating_point import (
    SelectionPolicy,
    neutral_grid_from_v2,
    operating_limits_from_v2,
    resolve_operating_point,
)
from .conversion.predictor import (
    make_prediction_request,
    predict_delta,
)
from .conversion.warnings import coerce_warning, warning_to_dict
from .dense_types import DenseIntegrityError
from .errors import PipelineIOError as _PipelineIOError, Refusal
from .measure.source import KNEE_BINS, SourceObservationSet
from .request import (
    Request, ResolvedPaths, extract_paths as _extract_paths,
    resolved_asset_paths as _asset_paths,
    check_conversion_paths as _check_paths_and_collisions,
    packaged_calibration_file as _packaged_calibration_file,
    report_path_is_safe as _report_path_is_safe,
    request_summary as _request_summary,
    resolve_input_collision,
    validate_request_options as _validate_request_options,
)
from .conversion.a_adapter import compose_a_contracts
from .conversion.composition import CompositionOutcome
from .conversion.contracts import ExplicitRequest, RigAssets, RigMetadata
from .conversion.protection import encode_drive_bank
from .io_utils import (
    PublicationRecoveryError,
    PublicationRollbackError,
    jsonable as _jsonable,
    publish_pair as _io_publish_pair,
    recover_pending_publication,
    remove_stage_dir as _remove_stage_dir,
    sha256_file as _sha_file,
    txn_path as _txn_path,
    write_json_atomic as _write_json_atomic,
    _PUBLICATION_TXN_SCHEMA,
    _REPORT_BACKUP_NAME,
    _STAGED_RIG_NAME,
    _absolute_path,
    _txn_absolute_path,
    _txn_file_sha,
    _txn_sha,
    _validated_transaction,
)


def _publish_pair(out: Path, staged_rig: Path, report_path: Path,
                  report_payload: Mapping[str, Any],
                  *, stage_dir: Path) -> None:
    """Compatibility wrapper so pipeline-level patches of the writer are honoured."""
    return _io_publish_pair(out, staged_rig, report_path, report_payload,
                            stage_dir=stage_dir, write_json=_write_json_atomic)

from .conversion.predictor import stage_availabilities
from .conversion.operating_point import delivery_check
from .conversion.contract_adapter import verify_stage_consistency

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




# --------------------------------------------------------------------------- helpers














# --------------------------------------------------------------------------- option / input validation










# --------------------------------------------------------------------------- acquisition










class _PipelineRefusal(Exception):
    """Internal structured refusal before conversion to BuildResult."""

    def __init__(self, refusal: CompositionRefusal, *, category: str,
                 warnings: Sequence[Any] = ()) -> None:
        super().__init__(refusal.code)
        self.refusal = refusal
        self.category = category
        self.warnings = tuple(warnings)




# --------------------------------------------------------------------------- trace builders










# --------------------------------------------------------------------------- pipeline
@dataclass(frozen=True, kw_only=True)
class _Prepared:
    assets: RigAssets
    nam_core: Path
    paths: ResolvedPaths
    out: Path
    report_path: Path
    work: Path
    nam_sha: str
    nam_rate: int
    metadata_raw: Mapping[str, Any]
    nam_info: Mapping[str, Any]
    di_sha: str
    probe_sha: str
    renderer_sha: str
    table_path: Path
    table_sha: str
    calibration: Any
    asset_paths: Mapping[str, Path | None]


@dataclass(frozen=True, kw_only=True)
class _Acquired:
    obs_set: SourceObservationSet
    obs_contract: a.ObservationsContract
    target: Sequence[float]
    hf_ratio: float | None
    hf_reason: str | None
    rail_raw: Mapping[str, Any]
    a_rail: a.RailObservation


@dataclass(frozen=True, kw_only=True)
class _RouteStage:
    route: str
    route_contract: a.RouteContract


@dataclass(frozen=True, kw_only=True)
class _OperatingStage:
    op_decision: Any
    warnings_a: tuple[a.Warning, ...]


@dataclass(frozen=True, kw_only=True)
class _DriveStage:
    E: int
    knees_p: Any
    base_p: Any
    drive: Any
    op_contract: a.OperatingPointContract
    drive_contract: a.DecodedDriveContract
    requested_drive: tuple[float, ...]
    decoded_drive: tuple[float, ...]
    prior_op_warnings: tuple[a.Warning, ...]
    all_prior_warnings: tuple[a.Warning, ...]


@dataclass(frozen=True, kw_only=True)
class _PredictionStage:
    prediction: Any
    predictor_asset: Any
    pred_contract: a.PredictedResponseContract
    pred_request: Any
    neutral_base: tuple[float, ...]
    all_input_warnings: tuple[a.Warning, ...]


def _prepare_conversion(request: Request, services: PipelineServices,
                        trace: dict[str, Any]) -> BuildResult | _Prepared:
    services = services or PipelineServices()
    assets = services.rig_assets or RigAssets()
    try:
        if request.cab_preset is not None and request.cab in ("auto", "on"):
            preset = Path(request.cab_preset)
            if preset.is_file() and _sha_file(preset) == a.C80_SHA256:
                assets = replace(assets, c80_asset_path=preset,
                                 c80_expected_sha256=a.C80_SHA256)
    except OSError as exc:
        trace["request"] = _jsonable({
            "out": request.out, "cab_preset": request.cab_preset, "error": str(exc),
        })
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=f"I/O failure: {exc}", route=None, report_path=None)

    nam_core = Path(request.nam_core) if request.nam_core is not None else _default_nam_core()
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
        return finish_refused(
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
        return finish_composition_refusal(trace, exc, route=None, warnings=())
    except OSError as exc:
        trace["request"] = _jsonable({"out": request.out, "error": str(exc)})
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=f"path resolution I/O failed: {exc}",
                             route=None, report_path=None)

    out = Path(paths.out)
    report_path = Path(paths.report_json)
    work = Path(paths.work)
    trace["request"] = _request_summary(request, paths, nam_core)
    try:
        recover_pending_publication(out, report_path)
    except OSError as exc:
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=f"recovery of an interrupted publication failed: {exc}",
                             route=None, report_path=None)
    try:
        # ---- static option validation -------------------------------------
        try:
            _validate_request_options(request, assets)
            nam_sha, nam_rate, metadata_raw, nam_info = _validate_model(request)
            di_sha, probe_sha, renderer_sha = _validate_stimulus_and_renderer(
                request, nam_core)
            table_path, table_sha, calibration = _validate_table_and_v2(request, assets)
        except CompositionRefusal as exc:
            return finish_composition_refusal(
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
        return _Prepared(
            assets=assets, nam_core=nam_core, paths=paths, out=out,
            report_path=report_path, work=work, nam_sha=nam_sha,
            nam_rate=nam_rate, metadata_raw=metadata_raw, nam_info=nam_info,
            di_sha=di_sha, probe_sha=probe_sha, renderer_sha=renderer_sha,
            table_path=table_path, table_sha=table_sha,
            calibration=calibration, asset_paths=asset_paths,
        )
    except CompositionRefusal as exc:
        return finish_composition_refusal(
            trace, exc, route=None, warnings=(), report_path=report_path)
    except OSError as exc:
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=f"I/O failure: {exc}", route=None,
                             report_path=report_path)


def _acquire_stage(request: Request, prepared: _Prepared, services: PipelineServices,
                   trace: dict[str, Any]) -> BuildResult | _Acquired:
    paths = prepared.paths
    nam_core = prepared.nam_core
    nam_sha = prepared.nam_sha
    di_sha = prepared.di_sha
    probe_sha = prepared.probe_sha
    renderer_sha = prepared.renderer_sha
    report_path = prepared.report_path
    # ---- acquisition: render, target, HF, rail, dense knees -----------
    try:
        acquired = _acquire_source(request, paths, nam_core,
                               {"nam_sha256": nam_sha, "renderer_sha256": renderer_sha},
                               services, trace)
        acquired["a_rail"] = rail_observation_from_check(
            acquired["rail"], strict=bool(request.strict_rail))
    except CompositionRefusal as exc:
        return finish_composition_refusal(trace, exc, route=None, warnings=(),
                                           report_path=report_path)
    except _PipelineIOError as exc:
        return finish_error(trace, code="io_error", stage="observations",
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
    trace["contracts"] = {"observations": safe_contract_dict(obs_contract)}
    return _Acquired(
        obs_set=obs_set, obs_contract=obs_contract, target=target,
        hf_ratio=hf_ratio, hf_reason=hf_reason, rail_raw=rail_raw, a_rail=a_rail,
    )


def _route_stage(request: Request, prepared: _Prepared, acquired: _Acquired,
                 trace: dict[str, Any]) -> BuildResult | _RouteStage:
    asset_paths = prepared.asset_paths
    report_path = prepared.report_path
    try:
        c80_path = Path(asset_paths["c80_preset"])
        flat_path = _packaged_calibration_file("synthetic-flat-control.kpreset")
        decision, evidence, cabinet_assets = resolve_route_for_request(
            cab=request.cab, cab_preset=request.cab_preset,
            instrument=request.instrument, metadata=prepared.metadata_raw,
            hf_ratio=acquired.hf_ratio, hf_reason=acquired.hf_reason,
            c80_path=c80_path, flat_path=flat_path, sha256_file=_sha_file,
        )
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
                "c80_available": cabinet_assets.c80_available,
                "c80_asset_name": cabinet_assets.c80_asset_name,
                "c80_sha256": cabinet_assets.c80_sha256,
                "flat_available": cabinet_assets.flat_available,
                "preset_available": cabinet_assets.preset_available,
                "preset_name": cabinet_assets.preset_asset_name,
                "preset_sha256": cabinet_assets.preset_sha256,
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
        trace["contracts"]["route"] = safe_contract_dict(route_contract)
        route = str(decision.route)
    except CompositionRefusal as exc:
        return finish_composition_refusal(
            trace, exc, route=None, warnings=(), report_path=report_path)
    return _RouteStage(route=route, route_contract=route_contract)

def _operating_point_stage(prepared: _Prepared, acquired: _Acquired,
                           route_stage: _RouteStage,
                           trace: dict[str, Any]) -> BuildResult | _OperatingStage:
    calibration = prepared.calibration
    obs_set = acquired.obs_set
    obs_contract = acquired.obs_contract
    route = route_stage.route
    route_contract = route_stage.route_contract
    report_path = prepared.report_path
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
            op_warn = op_warnings(op_decision)
            route_obj = calibration.routes[route]
            d_delivery = None
            if op_decision.E is not None:
                d_delivery = delivery_check(route_obj, int(op_decision.E))
                trace["operating_point"]["d_delivery_check"] = d_delivery
                trace["operating_point"]["evaluated_neutral_availability"] = (
                    stage_availabilities(calibration, route, int(op_decision.E)))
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
            trace["guards"] = guard_ownership(stopped)
            ordered = collect_contract_warnings(
                route_contract, obs_contract) + op_warn
            return finish_refused(
                trace,
                code=refusal_reason.code,
                stage=refusal_reason.stage,
                reason=refusal_text,
                category=refusal_category(refusal_reason.code,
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
        trace["operating_point"]["d_delivery_check"] = delivery_check(
            route_obj, int(op_decision.E))
        trace["operating_point"]["neutral_availability"] = stage_availabilities(
            calibration, route, int(op_decision.E))
    except CompositionRefusal as exc:
        return finish_composition_refusal(
            trace, exc, route=route, warnings=collect_contract_warnings(
                route_contract, obs_contract),
            report_path=report_path)

    op_warnings_a = op_warnings(op_decision)
    return _OperatingStage(op_decision=op_decision, warnings_a=op_warnings_a)


def _drive_stage(prepared: _Prepared, acquired: _Acquired,
                 route_stage: _RouteStage, operating: _OperatingStage,
                 trace: dict[str, Any]) -> BuildResult | _DriveStage:
    calibration = prepared.calibration
    obs_set = acquired.obs_set
    obs_contract = acquired.obs_contract
    route = route_stage.route
    route_contract = route_stage.route_contract
    op_decision = operating.op_decision
    op_warnings_a = operating.warnings_a
    report_path = prepared.report_path
    # ---- neutral knees -> drive (93B) ---------------------------------
    E = int(op_decision.E)
    knees_p = pr.predict_knees_v2(calibration, route, E)
    base_p = pr.predict_base_v2(calibration, route, E)
    trace["neutral_knees"] = component_trace(knees_p)
    trace["neutral_base"] = component_trace(base_p)
    prior_op_warnings = collect_contract_warnings(
        route_contract, obs_contract) + op_warnings_a
    if knees_p.status != "supported" or knees_p.values is None:
        stopped = {
            "stage": "decoded_drive",
            "code": "neutral_knees_unavailable",
            "owner": "dense_asset_v2.predict_knees_v2",
            "component": "knees",
            "component_reason": knees_p.reason,
        }
        trace["guards"] = guard_ownership(stopped)
        warning = missing_neutral_warning(
            "neutral_knees_unavailable", knees_p.reason, "knees", route, E,
            base_p.status != "supported" or base_p.values is None,
            base_p.reason)
        return finish_refused(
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
                     "knees": component_trace(knees_p),
                     "base": component_trace(base_p),
                     "component_reasons": [knees_p.reason, base_p.reason]},
        )
    try:
        drive = build_drive_with_inferred_corrections(
            obs_set, tuple(float(v) for v in knees_p.values),
            route=route, E=E)
    except (TypeError, ValueError, DenseIntegrityError) as exc:
        raise CompositionRefusal("drive_inference_error", stage="decoded_drive",
                                 detail=str(exc))
    record_drive_trace(trace, drive, tuple(float(v) for v in knees_p.values))
    if not drive.supported or drive.requested_drive_db is None:
        drive_warn = drive_refusal_warnings(drive)
        stopped = {
            "stage": "decoded_drive",
            "code": drive.reason or "drive_refused",
            "owner": "nam2krig.conversion.drive.build_drive_with_inferred_corrections",
        }
        trace["guards"] = guard_ownership(stopped)
        return finish_refused(
            trace,
            code=drive.reason or "drive_refused",
            stage="decoded_drive",
            reason=drive.impossibility or drive.reason or "drive construction refused",
            category=refusal_category(drive.reason or "drive_refused",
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
        drive_warn = drive_refusal_warnings(drive)
        stopped = {"stage": "decoded_drive", "code": "drive_encoding_error",
                   "owner": "nam2krig.conversion.protection.encode_drive_bank"}
        trace["guards"] = guard_ownership(stopped)
        return finish_refused(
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
    trace["contracts"]["operating_point"] = safe_contract_dict(op_contract)
    trace["contracts"]["decoded_drive"] = safe_contract_dict(drive_contract)
    record_drive_encode_trace(
        trace, drive, requested_drive=requested_drive,
        decoded_drive=decoded_drive, block_sha=block_sha,
        quant_rms=quant_rms, max_err=max_err)
    all_prior_warnings = prior_op_warnings + tuple(drive_contract.warnings)
    return _DriveStage(
        E=E, knees_p=knees_p, base_p=base_p, drive=drive,
        op_contract=op_contract, drive_contract=drive_contract,
        requested_drive=requested_drive, decoded_drive=decoded_drive,
        prior_op_warnings=prior_op_warnings,
        all_prior_warnings=all_prior_warnings,
    )


def _prediction_stage(prepared: _Prepared, acquired: _Acquired,
                      route_stage: _RouteStage, operating: _OperatingStage,
                      drive_stage: _DriveStage, services: PipelineServices,
                      trace: dict[str, Any]) -> BuildResult | _PredictionStage:
    obs_set = acquired.obs_set
    obs_contract = acquired.obs_contract
    route = route_stage.route
    route_contract = route_stage.route_contract
    op_decision = operating.op_decision
    E = drive_stage.E
    knees_p = drive_stage.knees_p
    base_p = drive_stage.base_p
    op_contract = drive_stage.op_contract
    drive_contract = drive_stage.drive_contract
    requested_drive = drive_stage.requested_drive
    decoded_drive = drive_stage.decoded_drive
    all_prior_warnings = drive_stage.all_prior_warnings
    di_sha = prepared.di_sha
    nam_sha = prepared.nam_sha
    probe_sha = prepared.probe_sha
    renderer_sha = prepared.renderer_sha
    report_path = prepared.report_path
    # ---- neutral base -> prediction (93C) -----------------------------
    if base_p.status != "supported" or base_p.values is None:
        stopped = {
            "stage": "predicted_response",
            "code": "neutral_base_unavailable",
            "owner": "dense_asset_v2.predict_base_v2",
            "component": "base",
            "component_reason": base_p.reason,
        }
        trace["guards"] = guard_ownership(stopped)
        warning = missing_neutral_warning(
            "neutral_base_unavailable", base_p.reason, "base", route, E,
            knees_p.status != "supported" or knees_p.values is None,
            knees_p.reason)
        return finish_refused(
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
                     "knees": component_trace(knees_p),
                     "base": component_trace(base_p),
                     "component_reasons": [knees_p.reason, base_p.reason]},
        )
    neutral_base = tuple(float(v) for v in base_p.values)
    predictor_asset = pl.load_predictor_for_conversion(
        services.predictor_asset, di_sha)
    trace["identities"]["predictor_asset_sha256"] = predictor_asset.asset_sha256
    trace["identities"]["predictor_asset_version"] = predictor_asset.asset_version
    trace["identities"]["predictor_calibration_revision"] = (
        predictor_asset.calibration_revision)
    trace["identities"]["predictor_protocol_sha256"] = predictor_asset.protocol.sha256
    trace["identities"]["predictor_protocol_version"] = predictor_asset.protocol.version
    trace["identities"]["predictor_protocol_stimulus_sha256"] = (
        predictor_asset.protocol.stimulus_sha256)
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
    record_prediction_trace(
        trace, pred, pred_request, requested_drive=requested_drive,
        decoded_drive=decoded_drive)
    if not pred.supported or pred.delta_db is None:
        warnings_for_refusal = all_prior_warnings + tuple(
            ca.warning_to_contract(w, stage="predicted_response")
            for w in pred.warnings)
        stopped = {
            "stage": "predicted_response",
            "code": pred.reason or "no_computable_estimate",
            "owner": "nam2krig.conversion.predictor.predict_delta",
        }
        trace["guards"] = guard_ownership(stopped)
        return finish_refused(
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
        verify_stage_consistency(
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
    record_prediction_contract_trace(
        trace, pred=pred, pred_contract=pred_contract, neutral_base=neutral_base,
        obs_set=obs_set, obs_contract=obs_contract, predictor_asset=predictor_asset,
        di_sha=di_sha, probe_sha=probe_sha, renderer_sha=renderer_sha,
        nam_sha=nam_sha)

    all_input_warnings = tuple(
        w for w in collect_contract_warnings(
            route_contract, obs_contract, op_contract,
            drive_contract, pred_contract)
    )
    a.validate_warnings_in_order(all_input_warnings)
    return _PredictionStage(
        prediction=pred, predictor_asset=predictor_asset,
        pred_contract=pred_contract, pred_request=pred_request,
        neutral_base=neutral_base, all_input_warnings=all_input_warnings,
    )


def _compose_and_publish_stage(
    request: Request, prepared: _Prepared, acquired: _Acquired,
    route_stage: _RouteStage, operating: _OperatingStage,
    drive_stage: _DriveStage, prediction: _PredictionStage,
    trace: dict[str, Any],
) -> BuildResult:
    assets = prepared.assets
    out = prepared.out
    report_path = prepared.report_path
    work = prepared.work
    metadata_raw = prepared.metadata_raw
    target = acquired.target
    obs_contract = acquired.obs_contract
    rail_raw = acquired.rail_raw
    route = route_stage.route
    route_contract = route_stage.route_contract
    op_decision = operating.op_decision
    op_contract = drive_stage.op_contract
    drive_contract = drive_stage.drive_contract
    pred_contract = prediction.pred_contract
    all_input_warnings = prediction.all_input_warnings
    stage_dir: Path | None = None
    try:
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
            return finish_composition_refusal(
                trace, exc, route=route, warnings=all_input_warnings,
                report_path=report_path)
        except OSError as exc:
            _remove_stage_dir(stage_dir)
            stage_dir = None
            return finish_error(trace, code="io_error", stage="verification",
                                 reason=f"composition/publication I/O failed: {exc}",
                                 route=route, report_path=report_path)
        except a.ContractError as exc:
            _remove_stage_dir(stage_dir)
            stage_dir = None
            return finish_refused(
                trace, code="invalid_contract", stage="outcome", reason=str(exc),
                category="input_validation", warnings=all_input_warnings,
                route=route, report_path=report_path, rig_path=None)

        outcome_contract, status, warnings_tuple = project_composition_success(
            trace, outcome, out=out, report_path=report_path, route=route,
            effective_gain=int(op_decision.E))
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
            return finish_error(trace, code="publication_failed", stage="verification",
                                 reason=reason, route=route, report_path=None)
        stage_dir = None
        return BuildResult(
            status=status,
            exit_code=0,
            trace=trace,
            outcome=safe_contract_dict(outcome_contract),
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
        return finish_composition_refusal(
            trace, exc, route=trace.get("route_name"),
            warnings=tuple(coerce_warning(w) for w in exc.warnings)
            if exc.warnings else (),
            report_path=report_path)
    except _PipelineIOError as exc:
        if stage_dir is not None:
            _remove_stage_dir(stage_dir)
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=exc.detail, cause=exc.cause,
                             route=trace.get("route_name"), report_path=report_path)
    except OSError as exc:
        if stage_dir is not None:
            _remove_stage_dir(stage_dir)
        return finish_error(trace, code="io_error", stage="outcome",
                             reason=f"I/O failure: {exc}", route=trace.get("route_name"),
                             report_path=report_path)


def convert(request: Request, *, services: PipelineServices | None = None) -> BuildResult:
    """Run one single-cell conversion from raw NAM to verified rig.

    The normal sequence is explicit here: request preparation and identity
    validation, source observation acquisition, cabinet route, operating point,
    drive EQ, driven-response prediction, record/composition/protection and
    atomic publication.  Numerical and filesystem work is delegated to the
    owning stage modules; this function only orders stages and collects
    outcomes/warnings.
    """
    services = services or PipelineServices()
    trace: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "schema_version": REPORT_SCHEMA_VERSION,
        "tool": TOOL_NAME,
        "status": "running",
        "request": {},
        "identities": {},
        "guards": guard_ownership(),
    }
    prepared = _prepare_conversion(request, services, trace)
    if isinstance(prepared, BuildResult):
        return prepared
    try:
        acquired = _acquire_stage(request, prepared, services, trace)
        if isinstance(acquired, BuildResult):
            return acquired
        route_stage = _route_stage(request, prepared, acquired, trace)
        if isinstance(route_stage, BuildResult):
            return route_stage
        operating = _operating_point_stage(prepared, acquired, route_stage, trace)
        if isinstance(operating, BuildResult):
            return operating
        drive_stage = _drive_stage(prepared, acquired, route_stage, operating, trace)
        if isinstance(drive_stage, BuildResult):
            return drive_stage
        prediction = _prediction_stage(
            prepared, acquired, route_stage, operating, drive_stage, services, trace)
        if isinstance(prediction, BuildResult):
            return prediction
        return _compose_and_publish_stage(
            request, prepared, acquired, route_stage, operating, drive_stage,
            prediction, trace)
    except CompositionRefusal as exc:
        return finish_composition_refusal(
            trace, exc, route=trace.get("route_name"),
            warnings=tuple(coerce_warning(w) for w in exc.warnings)
            if exc.warnings else (),
            report_path=prepared.report_path)
    except _PipelineIOError as exc:
        return finish_error(
            trace, code="io_error", stage="outcome",
            reason=exc.detail, cause=exc.cause,
            route=trace.get("route_name"), report_path=prepared.report_path)
    except OSError as exc:
        return finish_error(
            trace, code="io_error", stage="outcome",
            reason=f"I/O failure: {exc}", route=trace.get("route_name"),
            report_path=prepared.report_path)



def _default_nam_core() -> Path:
    from .request import NAM_CORE

    return Path(NAM_CORE)
















# --------------------------------------------------------------------------- result finishing










# --------------------------------------------------------------------------- terminal outcome construction









_stage_availabilities = stage_availabilities
_d_delivery_check = delivery_check


__all__ = [
    "REPORT_SCHEMA",
    "REPORT_SCHEMA_VERSION",
    "TOOL_NAME",
    "PipelineServices",
    "BuildResult",
    "convert",
    "recover_pending_publication",
    "resolve_input_collision",
    "PublicationRecoveryError",
    "PublicationRollbackError",
    "_PUBLICATION_TXN_SCHEMA",
    "_REPORT_BACKUP_NAME",
    "_STAGED_RIG_NAME",
    "_absolute_path",
    "_txn_absolute_path",
    "_txn_file_sha",
    "_txn_sha",
    "_validated_transaction",
]
