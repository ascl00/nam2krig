#!/usr/bin/env python3
"""Stock-independent Direct / C80 route decision (Task 93B).

Preserves the 90B policy-B cabinet decision and explicit precedence without
depending on a legacy stock ``Selected`` object:

1. Explicit ``--cab`` modes (``off``, ``on``, ``flat``) and valid explicit
   presets take precedence.  Incompatible combinations (for example
   ``--cab off`` with a preset) and unavailable explicit assets are refused.
2. ``--cab auto`` with a valid normal automatic measurement honours
   ``gear_type == "amp"`` as Direct and ``gear_type == "amp_cab"`` as
   cabinet-in (C80 policy B), even when the measured HF residual says
   ``cab_out``.  Missing/unknown labels fall back to the measured HF ratio
   relative to the metadata gain trend.
3. Unavailable measurements, malformed metadata and pedals keep the existing
   handling (never reclassified by the ``amp_cab`` metadata override).  A
   missing optional C80 asset reports the existing Direct route with a
   warning when valid for the source; a digest mismatch is a refusal
   (corruption).  Never guesses from filenames or model identities.

``flat`` is the explicit flat-cabinet asset on the cabinet-enabled route; in
this two-route contract it is routed to C80 with the cabinet mode recorded so
the composition stage can swap the cabinet block without changing the route
family.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..dense_types import C80_SHA256
from ..stage_contracts import StageWarning

CABINET_POLICY_VERSION = "90b-policy-B/93b-stage/1"

ROUTE_DIRECT = "Direct"
ROUTE_C80 = "C80"

#: Same measured cabinet rule constants as the validated 90B / legacy rule.
CAB_RULE_INTERCEPT_DB = -24.5015
CAB_RULE_SLOPE_DB_PER_GAIN = 23.817
CAB_RULE_RESIDUAL_THRESHOLD_DB = -6.0

DEFAULT_C80_ASSET = "synthetic-generic-4x12-v1.kpreset"
DEFAULT_FLAT_ASSET = "synthetic-flat-control.kpreset"


class RouteContractError(ValueError):
    """Malformed route request/evidence shape."""


@dataclass(frozen=True, kw_only=True)
class RouteRequest:
    cab: str = "auto"                  # auto / off / on / flat
    cab_preset: str | None = None      # explicit preset path/name
    instrument: str | None = None      # guitar / bass / acoustic / None
    record_supplied: bool = False      # supplied record is a Direct-Amp artifact

    def __post_init__(self) -> None:
        if not isinstance(self.cab, str) or self.cab not in ("auto", "off", "on", "flat"):
            raise RouteContractError(f"unsupported cabinet mode {self.cab!r}")
        if self.cab_preset is not None and (
                not isinstance(self.cab_preset, str) or not self.cab_preset):
            raise RouteContractError("cab_preset must be a non-empty string or None")
        if self.instrument is not None and not isinstance(self.instrument, str):
            raise RouteContractError("instrument must be a string or None")
        if not isinstance(self.record_supplied, bool):
            raise RouteContractError("record_supplied must be a boolean")


@dataclass(frozen=True, kw_only=True)
class SourceRouteEvidence:
    """Validated source evidence consumed by the automatic route decision."""

    metadata_gain: float | None = None
    gear_type: str | None = None
    hf_ratio_db: float | None = None
    hf_reason: str | None = None
    measurement_valid: bool = True

    @property
    def metadata_valid(self) -> bool:
        gain = self.metadata_gain
        gain_ok = (gain is None or (
            not isinstance(gain, bool) and isinstance(gain, (int, float))
            and math.isfinite(float(gain))))
        gear_ok = self.gear_type is None or isinstance(self.gear_type, str)
        hf_ok = self.hf_ratio_db is None or (
            not isinstance(self.hf_ratio_db, bool)
            and isinstance(self.hf_ratio_db, (int, float))
            and math.isfinite(float(self.hf_ratio_db)))
        reason_ok = self.hf_reason is None or isinstance(self.hf_reason, str)
        return gain_ok and gear_ok and hf_ok and reason_ok


@dataclass(frozen=True, kw_only=True)
class CabinetAssets:
    """Availability/digest facts for validated assets, supplied by the loader."""

    c80_available: bool = True
    c80_asset_name: str | None = DEFAULT_C80_ASSET
    c80_sha256: str | None = C80_SHA256
    expected_c80_sha256: str | None = C80_SHA256
    flat_available: bool = True
    flat_asset_name: str | None = DEFAULT_FLAT_ASSET
    preset_available: bool = True
    preset_asset_name: str | None = None
    preset_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("c80_available", "flat_available", "preset_available"):
            if not isinstance(getattr(self, name), bool):
                raise RouteContractError(f"{name} must be a boolean")


@dataclass(frozen=True, kw_only=True)
class RouteDecision:
    status: str                       # "selected" | "refused"
    reason: str | None
    reasons: tuple[str, ...]
    route: str | None                 # "Direct" | "C80"
    requested: str
    effective_cab: str | None         # "off" | "on" | "flat"
    explicit: bool
    metadata_override: bool
    measured: bool
    measured_class: str | None
    effective_class: str | None
    hf_ratio_db: float | None
    residual_db: float | None
    threshold_db: float | None
    model_gain: float | None
    gear_type: str | None
    readout_gear_type: str | None
    codes: tuple[str, ...]
    asset_name: str | None
    asset_sha256: str | None
    asset_mode: str | None
    instrument: str | None
    warnings: tuple[StageWarning, ...] = ()

    @property
    def selected(self) -> bool:
        return self.status == "selected"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "nam2krig.single-cell.route/1",
            "policy_version": CABINET_POLICY_VERSION,
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "route": self.route,
            "requested": self.requested,
            "effective_cab": self.effective_cab,
            "explicit": bool(self.explicit),
            "metadata_override": bool(self.metadata_override),
            "measured": bool(self.measured),
            "measured_class": self.measured_class,
            "effective_class": self.effective_class,
            "hf_ratio_db": self.hf_ratio_db,
            "residual_db": self.residual_db,
            "threshold_db": self.threshold_db,
            "model_gain": self.model_gain,
            "gear_type": self.gear_type,
            "readout_gear_type": self.readout_gear_type,
            "codes": list(self.codes),
            "asset_name": self.asset_name,
            "asset_sha256": self.asset_sha256,
            "asset_mode": self.asset_mode,
            "instrument": self.instrument,
            "warnings": [w.to_dict() for w in self.warnings],
        }


def _cabinet_class(hf_ratio_db: float, gain: float) -> dict[str, Any]:
    residual = float(hf_ratio_db) - (
        CAB_RULE_INTERCEPT_DB + CAB_RULE_SLOPE_DB_PER_GAIN * float(gain))
    return {
        "class": "cab_in" if residual <= CAB_RULE_RESIDUAL_THRESHOLD_DB else "cab_out",
        "hf_ratio_db": round(float(hf_ratio_db), 3),
        "residual_db": round(residual, 3),
        "threshold_db": CAB_RULE_RESIDUAL_THRESHOLD_DB,
        "gain": float(gain),
    }


def _refused(requested: str, reason: str, *extra: str,
             evidence: SourceRouteEvidence | None = None,
             assets: CabinetAssets | None = None,
             instrument: str | None = None,
             codes: tuple[str, ...] = ()) -> RouteDecision:
    reasons = tuple(dict.fromkeys((reason,) + tuple(extra)))
    ev = evidence or SourceRouteEvidence()
    return RouteDecision(
        status="refused", reason=reason, reasons=reasons, route=None,
        requested=requested, effective_cab=None, explicit=requested != "auto",
        metadata_override=False, measured=False, measured_class=None,
        effective_class=None, hf_ratio_db=ev.hf_ratio_db, residual_db=None,
        threshold_db=None, model_gain=ev.metadata_gain, gear_type=ev.gear_type,
        readout_gear_type=ev.gear_type, codes=codes,
        asset_name=(assets.preset_asset_name if assets and requested in ("on", "auto")
                    and assets.preset_asset_name else None),
        asset_sha256=assets.preset_sha256 if assets and requested != "auto" else None,
        asset_mode=None, instrument=instrument, warnings=())


def _asset_digest_ok(assets: CabinetAssets) -> bool:
    if assets.expected_c80_sha256 is None or assets.c80_sha256 is None:
        return True
    return str(assets.c80_sha256).lower() == str(assets.expected_c80_sha256).lower()


def _scope_warnings(request: RouteRequest, evidence: SourceRouteEvidence) -> list[StageWarning]:
    warnings: list[StageWarning] = []
    gear = evidence.gear_type.lower() if isinstance(evidence.gear_type, str) else ""
    instrument = request.instrument.lower() if isinstance(request.instrument, str) else ""
    if instrument and instrument not in ("guitar",):
        warnings.append(StageWarning(
            code="calibration_scope_not_guitar",
            stage="route",
            observed=f"instrument={request.instrument}; gear_type={evidence.gear_type!r}",
            applicable_range="instrument metadata",
            action="keep the requested/measured route; do not infer calibration validity",
            consequence=(
                "Guitar validation does not establish bass or acoustic calibration; "
                "keep this scope visible through downstream validation."),
        ))
    if gear == "pedal":
        warnings.append(StageWarning(
            code="pedal_calibration_unvalidated",
            stage="route",
            observed=f"gear_type=pedal; measured_class={evidence.hf_ratio_db!r}",
            applicable_range="metadata.gear_type == pedal",
            action="do not apply the amp_cab metadata override; preserve existing handling",
            consequence=(
                "Pedal calibration is not validated for the single-cell guitar path; "
                "the route is not reclassified from metadata."),
        ))
    return warnings


def _classification_unavailable(request: RouteRequest, evidence: SourceRouteEvidence,
                                assets: CabinetAssets, *,
                                detail: str, scope: list[StageWarning]) -> RouteDecision:
    warning = StageWarning(
        code="cabinet_classification_unavailable",
        stage="route",
        observed=detail,
        applicable_range="--cab auto without an explicit preset",
        action="use the existing Direct route with the classification-unavailable code",
        consequence=(
            "The cabinet route could not be classified from validated source evidence; "
            "the source is routed Direct as the existing fallback handling. "
            "A cabinet-in capture may sound different until the measurement is repaired."),
    )
    return RouteDecision(
        status="selected", reason=None, reasons=(),
        route=ROUTE_DIRECT, requested="auto", effective_cab="off",
        explicit=False, metadata_override=False, measured=True,
        measured_class=None, effective_class=None,
        hf_ratio_db=evidence.hf_ratio_db,
        residual_db=None, threshold_db=None, model_gain=(
            float(evidence.metadata_gain)
            if isinstance(evidence.metadata_gain, (int, float))
            and not isinstance(evidence.metadata_gain, bool)
            and math.isfinite(float(evidence.metadata_gain)) else None),
        gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
        codes=("classification-unavailable",), asset_name=None, asset_sha256=None,
        asset_mode="none", instrument=request.instrument,
        warnings=tuple(scope) + (warning,))


def resolve_route(request: RouteRequest, evidence: SourceRouteEvidence | None = None,
                  assets: CabinetAssets | None = None) -> RouteDecision:
    """Resolve Direct/C80 from explicit choices and validated source evidence."""
    if not isinstance(request, RouteRequest):
        raise RouteContractError("request must be a RouteRequest")
    if evidence is None:
        evidence = SourceRouteEvidence()
    if not isinstance(evidence, SourceRouteEvidence):
        raise RouteContractError("evidence must be a SourceRouteEvidence")
    if assets is None:
        assets = CabinetAssets()
    if not isinstance(assets, CabinetAssets):
        raise RouteContractError("assets must be a CabinetAssets")
    scope = _scope_warnings(request, evidence)
    requested = request.cab

    # ---- explicit choices / supplied record take precedence -----------------
    if request.cab_preset is not None and requested in ("off", "flat"):
        return _refused(requested, "incompatible_explicit_request",
                        "cab_preset_only_with_on_or_auto", evidence=evidence,
                        assets=assets, instrument=request.instrument)
    if requested == "off":
        return RouteDecision(
            status="selected", reason=None, reasons=(), route=ROUTE_DIRECT,
            requested=requested, effective_cab="off", explicit=True,
            metadata_override=False, measured=False, measured_class=None,
            effective_class="cab_out", hf_ratio_db=evidence.hf_ratio_db,
            residual_db=None, threshold_db=None, model_gain=evidence.metadata_gain,
            gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
            codes=("explicit-mode",), asset_name=None, asset_sha256=None,
            asset_mode="none", instrument=request.instrument, warnings=tuple(scope))
    if requested == "flat":
        # Cabinet-enabled route family with a swappable flat cabinet asset.
        if not assets.flat_available or assets.flat_asset_name is None:
            return _refused(requested, "explicit_cabinet_asset_unavailable",
                            evidence=evidence, assets=assets,
                            instrument=request.instrument)
        return RouteDecision(
            status="selected", reason=None, reasons=(), route=ROUTE_C80,
            requested=requested, effective_cab="flat", explicit=True,
            metadata_override=False, measured=False, measured_class=None,
            effective_class="cab_in", hf_ratio_db=evidence.hf_ratio_db,
            residual_db=None, threshold_db=None, model_gain=evidence.metadata_gain,
            gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
            codes=("explicit-mode", "explicit-flat-cabinet"),
            asset_name=assets.flat_asset_name if assets.flat_available else None,
            asset_sha256=None, asset_mode="flat" if assets.flat_available else None,
            instrument=request.instrument, warnings=tuple(scope))
    if requested == "on":
        if request.cab_preset is not None and not assets.preset_available:
            return _refused(requested, "explicit_preset_unavailable", evidence=evidence,
                            assets=assets, instrument=request.instrument)
        if request.cab_preset is None and (
                not assets.c80_available or assets.c80_asset_name is None):
            return _refused(requested, "explicit_cabinet_asset_unavailable", evidence=evidence,
                            assets=assets, instrument=request.instrument)
        if request.cab_preset is None and not _asset_digest_ok(assets):
            return _refused(requested, "c80_asset_digest_mismatch", evidence=evidence,
                            assets=assets, instrument=request.instrument)
        return RouteDecision(
            status="selected", reason=None, reasons=(), route=ROUTE_C80,
            requested=requested, effective_cab="on", explicit=True,
            metadata_override=False, measured=False, measured_class=None,
            effective_class="cab_in", hf_ratio_db=evidence.hf_ratio_db,
            residual_db=None, threshold_db=None, model_gain=evidence.metadata_gain,
            gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
            codes=("explicit-mode", "explicit-preset" if request.cab_preset else "auto-preset"),
            asset_name=request.cab_preset or assets.c80_asset_name,
            asset_sha256=assets.preset_sha256 if request.cab_preset else assets.c80_sha256,
            asset_mode="preset" if request.cab_preset else "synthetic_c80",
            instrument=request.instrument, warnings=tuple(scope))

    # ---- automatic ----------------------------------------------------------
    if request.cab_preset is not None:
        if not assets.preset_available:
            return _refused(requested, "explicit_preset_unavailable", evidence=evidence,
                            assets=assets, instrument=request.instrument)
        return RouteDecision(
            status="selected", reason=None, reasons=(), route=ROUTE_C80,
            requested=requested, effective_cab="on", explicit=True,
            metadata_override=False, measured=False, measured_class=None,
            effective_class="cab_in", hf_ratio_db=evidence.hf_ratio_db,
            residual_db=None, threshold_db=None, model_gain=evidence.metadata_gain,
            gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
            codes=("explicit-preset",),
            asset_name=assets.preset_asset_name or request.cab_preset,
            asset_sha256=assets.preset_sha256, asset_mode="preset",
            instrument=request.instrument, warnings=tuple(scope))
    if request.record_supplied:
        return RouteDecision(
            status="selected", reason=None, reasons=(), route=ROUTE_DIRECT,
            requested="auto", effective_cab="off", explicit=False,
            metadata_override=False, measured=False, measured_class=None,
            effective_class="cab_out", hf_ratio_db=evidence.hf_ratio_db,
            residual_db=None, threshold_db=None, model_gain=evidence.metadata_gain,
            gear_type=evidence.gear_type, readout_gear_type=evidence.gear_type,
            codes=("supplied-record",), asset_name=None, asset_sha256=None,
            asset_mode="none", instrument=request.instrument, warnings=tuple(scope))

    # ---- automatic measured path -------------------------------------------
    if not evidence.metadata_valid:
        return _classification_unavailable(
            request, evidence, assets, detail="unsupported metadata (malformed gain/gear/HF)",
            scope=scope)
    gain = evidence.metadata_gain
    if gain is None or isinstance(gain, bool) or not isinstance(gain, (int, float)) \
            or not math.isfinite(float(gain)):
        return _classification_unavailable(
            request, evidence, assets,
            detail="metadata.gain is absent or nonfinite; --cab auto cannot classify",
            scope=scope)
    if not evidence.measurement_valid or evidence.hf_ratio_db is None:
        detail = evidence.hf_reason or "the HF ratio was not measured"
        return _classification_unavailable(
            request, evidence, assets, detail=detail, scope=scope)

    cls = _cabinet_class(float(evidence.hf_ratio_db), float(gain))
    measured_class = str(cls["class"])
    hf_values = {
        "hf_ratio_db": float(cls["hf_ratio_db"]),
        "residual_db": float(cls["residual_db"]),
        "threshold_db": float(cls["threshold_db"]),
        "model_gain": float(cls["gain"]),
    }
    gear = evidence.gear_type
    gear_norm = gear.lower() if isinstance(gear, str) else None
    readout_gear = gear if isinstance(gear, str) else "malformed"
    codes: list[str] = ["measured-cab-in" if measured_class == "cab_in" else "measured-cab-out"]
    effective_on = measured_class == "cab_in"
    override = False

    if gear_norm == "pedal":
        codes.append("pedal-excluded")
    elif gear_norm == "amp":
        effective_on = False
        codes.append("gear-type-override")
    elif gear_norm == "amp_cab":
        if measured_class == "cab_out":
            override = True
            codes = ["measured-cab-in", "amp-cab-metadata-override"]
        else:
            codes = ["measured-cab-in"]
        effective_on = True
    # missing / unknown gear labels keep the measured class (no decisive label)

    if effective_on:
        if not assets.c80_available or assets.c80_asset_name is None:
            samples_codes = tuple(codes) + ("no-preset-fallback",)
            warning = StageWarning(
                code="automatic_cabinet_asset_missing",
                stage="route",
                observed="calibrated synthetic C80 cabinet asset/row unavailable",
                applicable_range="--cab auto cabinet-in source",
                action="report the existing Direct route with the no-preset-fallback code",
                consequence=(
                    "The capture classified as cabinet-in but the optional automatic C80 "
                    "cabinet asset is unavailable; Direct route is used and cabinet-in "
                    "tone may differ."),
            )
            return RouteDecision(
                status="selected", reason=None, reasons=(), route=ROUTE_DIRECT,
                requested="auto", effective_cab="off", explicit=False,
                metadata_override=override, measured=True,
                measured_class=measured_class, effective_class="cab_out",
                gear_type=gear, readout_gear_type=readout_gear,
                codes=samples_codes, asset_name=None, asset_sha256=None,
                asset_mode="none", instrument=request.instrument,
                warnings=tuple(scope) + (warning,), **hf_values)
        if not _asset_digest_ok(assets):
            return _refused(requested, "c80_asset_digest_mismatch",
                            evidence=evidence, assets=assets,
                            instrument=request.instrument)
        codes.append("auto-preset")
        reason = None
        return RouteDecision(
            status="selected", reason=reason, reasons=(), route=ROUTE_C80,
            requested="auto", effective_cab="on", explicit=False,
            metadata_override=override, measured=True,
            measured_class=measured_class, effective_class="cab_in",
            gear_type=gear, readout_gear_type=readout_gear,
            codes=tuple(codes), asset_name=assets.c80_asset_name,
            asset_sha256=assets.c80_sha256, asset_mode="synthetic_c80",
            instrument=request.instrument, warnings=tuple(scope), **hf_values)

    return RouteDecision(
        status="selected", reason=None, reasons=(), route=ROUTE_DIRECT,
        requested="auto", effective_cab="off", explicit=False,
        metadata_override=override, measured=True,
        measured_class=measured_class, effective_class="cab_out",
        gear_type=gear, readout_gear_type=readout_gear,
        codes=tuple(codes), asset_name=None, asset_sha256=None,
        asset_mode="none", instrument=request.instrument,
        warnings=tuple(scope), **hf_values)


__all__ = [
    "CABINET_POLICY_VERSION",
    "ROUTE_DIRECT",
    "ROUTE_C80",
    "CAB_RULE_INTERCEPT_DB",
    "CAB_RULE_SLOPE_DB_PER_GAIN",
    "CAB_RULE_RESIDUAL_THRESHOLD_DB",
    "DEFAULT_C80_ASSET",
    "DEFAULT_FLAT_ASSET",
    "RouteContractError",
    "RouteRequest",
    "SourceRouteEvidence",
    "CabinetAssets",
    "RouteDecision",
    "resolve_route",
]

def resolve_route_for_request(*, cab: str, cab_preset: Any, instrument: str | None,
                              metadata: Any, hf_ratio: Any, hf_reason: Any,
                              c80_path: Any, flat_path: Any,
                              sha256_file: Any):
    """Build route evidence/assets and resolve the physical route.

    Returns ``(decision, evidence, cabinet_assets)``.  The caller only shapes
    trace/output and adapts the decision to the frozen contract.
    """
    c80_available = bool(c80_path.is_file())
    c80_sha = sha256_file(c80_path) if c80_available else None
    preset_name = None
    preset_sha = None
    preset_available = False
    if cab_preset is not None:
        preset_path = Path(cab_preset)
        preset_available = preset_path.is_file()
        if preset_available:
            preset_sha = sha256_file(preset_path)
            preset_name = preset_path.name
    cabinet_assets = CabinetAssets(
        c80_available=c80_available,
        c80_asset_name=(preset_name if cab_preset is not None and preset_available
                        else (DEFAULT_C80_ASSET if c80_available else None)),
        c80_sha256=(preset_sha if cab_preset is not None and preset_available
                    else c80_sha),
        expected_c80_sha256=C80_SHA256,
        flat_available=bool(flat_path.is_file()),
        flat_asset_name=DEFAULT_FLAT_ASSET,
        preset_available=preset_available,
        preset_asset_name=preset_name,
        preset_sha256=preset_sha,
    )
    evidence = SourceRouteEvidence(
        metadata_gain=(metadata or {}).get("gain"),
        gear_type=(metadata or {}).get("gear_type"),
        hf_ratio_db=hf_ratio,
        hf_reason=hf_reason,
        measurement_valid=(hf_ratio is not None and math.isfinite(float(hf_ratio))),
    )
    route_request = RouteRequest(
        cab=cab,
        cab_preset=(str(cab_preset) if cab_preset is not None else None),
        instrument=instrument,
        record_supplied=False,
    )
    decision = resolve_route(route_request, evidence, cabinet_assets)
    return decision, evidence, cabinet_assets
