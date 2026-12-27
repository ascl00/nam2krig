"""Pure control-law and protection-edit arithmetic (Task 93D).

The functions here are intentionally renderer-free and side-effect free:

* :func:`apply_linked_law` evaluates the frozen Task 85C integer/rational Gain
  and Distortion Sense link law, including its documented DS field saturation
  and the recomputation of written Gain from the *applied* DS value.
* :func:`delivery_refusal_reason` applies the validated asset delivery policy
  (domain, DS saturation, asset maximum) after the law is evaluated.
* :func:`apply_volume_saturation` mirrors the documented 14-bit Volume field
  saturation from the legacy range-fit arithmetic, recomputing the applied
  compensation from the stored value and rechecking the legal range.
* :func:`redistribute_direct_volumes` is the validated Task 90C Direct pair
  (Amp -8 dB / Rig +8 dB), retaining its refusal of out-of-range or maxed
  controls rather than silently clamping.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from .errors import CompositionRefusal

FIELD_MIN = 0
FIELD_MAX = 16383
LAW_DOMAIN_START = 2000
LAW_DOMAIN_END = 15000
DS_BASE = 8192
DS_MAX = 16383
DS_NUMERATOR = 3072
DS_DENOMINATOR = 925
SHIFT_GAIN_REFERENCE = 12000
SHIFT_GAIN_REFERENCE_GAIN = 12000
DS_SATURATION_START_E = 14467
DELIVERY_MAX_E = 13850
DELIVERY_POLICY = "delivery_stops_at_asset_max_and_before_ds_saturation_at_14467"
LAW_VERSION = "task85c-single-cell-law/v1"
ROUNDING = "nearest_half_up_exact_rational_no_double_rounding"

FIXED_DEFINITION = 8192
FIXED_AMP_VOLUME = 7160
FIXED_RIG_VOLUME = 8192
SHIPPED_GATE_PLAYBACK = 10100
UNIT_1408_0_EXPECTED = 1
DIRECT_AMP_CUT_DB = 8.0
DIRECT_RIG_MAKEUP_DB = 8.0
AMP_UNITS_PER_DB = 700.0
RIG_UNITS_PER_DB = 8192.0 / 12.0


def _half_up(value: Fraction) -> int:
    if value < 0:
        return -int((-value + Fraction(1, 2)) // 1)
    return int((value + Fraction(1, 2)) // 1)


@dataclass(frozen=True, kw_only=True)
class ControlAdjustment:
    """A documented legal adjustment applied to a requested control."""

    code: str
    control: str
    requested: Any
    applied: Any
    legal_basis: str
    recomputed: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        def enc(value: Any) -> Any:
            if isinstance(value, Fraction):
                return f"{value.numerator}/{value.denominator}"
            if isinstance(value, Mapping):
                return {str(k): enc(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [enc(v) for v in value]
            return value
        return {
            "code": self.code,
            "control": self.control,
            "requested": enc(self.requested),
            "applied": enc(self.applied),
            "legal_basis": self.legal_basis,
            "recomputed": enc(dict(self.recomputed)),
            "detail": self.detail,
        }


@dataclass(frozen=True, kw_only=True)
class LawResult:
    E: int
    ds: int
    written_gain: int
    shift_target: int
    actual_shift_fraction: Fraction
    actual_shift_estimate: float
    residual_exact: float
    residual_written_minus_12000: int
    ds_raw: int
    ds_activated: bool
    ds_saturated: bool
    within_validated_domain: bool
    ds_legal_saturation: bool
    adjustments: tuple[ControlAdjustment, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "E": self.E,
            "ds": self.ds,
            "written_gain": self.written_gain,
            "shift_target": self.shift_target,
            "actual_shift_fraction": str(self.actual_shift_fraction),
            "actual_shift_estimate": self.actual_shift_estimate,
            "residual_exact": self.residual_exact,
            "residual_written_minus_12000": self.residual_written_minus_12000,
            "ds_raw": self.ds_raw,
            "ds_activated": self.ds_activated,
            "ds_saturated": self.ds_saturated,
            "within_validated_domain": self.within_validated_domain,
            "ds_legal_saturation": self.ds_legal_saturation,
            "adjustments": [a.to_dict() for a in self.adjustments],
        }


def apply_linked_law(effective_gain: int) -> LawResult:
    """Evaluate the frozen Gain/DS law exactly, with documented legal saturation.

    ``E`` must be a non-negative integer.  The law itself stops at DS 16383 and
    continues to recompute written Gain from the *applied* DS value; that
    documented legal saturation is reported separately from the delivery
    policy check in :func:`delivery_refusal_reason`.
    """
    if isinstance(effective_gain, bool) or not isinstance(effective_gain, int):
        raise CompositionRefusal("invalid_effective_gain", stage="operating_point",
                                 detail="effective Gain E must be an integer")
    E = int(effective_gain)
    if E < 0:
        raise CompositionRefusal("invalid_effective_gain", stage="operating_point",
                                 detail="effective Gain E must be non-negative")
    shift_target = max(0, E - SHIFT_GAIN_REFERENCE)
    raw_ds = Fraction(shift_target * DS_NUMERATOR, DS_DENOMINATOR)
    ds_raw = DS_BASE + _half_up(raw_ds)
    ds = min(DS_MAX, ds_raw)
    actual = Fraction((ds - DS_BASE) * DS_DENOMINATOR, DS_NUMERATOR)
    written = _half_up(Fraction(E) - actual)
    residual_exact = Fraction(E) - actual - Fraction(SHIFT_GAIN_REFERENCE)
    legal_saturation = ds_raw > DS_MAX
    adjustments: tuple[ControlAdjustment, ...] = ()
    if legal_saturation:
        adjustments = (ControlAdjustment(
            code="control_legal_saturation",
            control="ds",
            requested=ds_raw,
            applied=ds,
            legal_basis=("frozen Task 85C law DS = min(16383, 8192 + "
                         "round_half_up(max(0, E-12000)*3072/925))"),
            recomputed={"written_gain": written, "ds": ds},
            detail=(f"requested DS {ds_raw} exceeds the 14-bit field maximum; "
                    f"applied DS {ds} and recomputed written Gain {written}"),
        ),)
    return LawResult(
        E=E,
        ds=int(ds),
        written_gain=int(written),
        shift_target=int(shift_target),
        actual_shift_fraction=actual,
        actual_shift_estimate=float(actual),
        residual_exact=float(residual_exact),
        residual_written_minus_12000=int(written - SHIFT_GAIN_REFERENCE),
        ds_raw=int(ds_raw),
        ds_activated=bool(ds != DS_BASE),
        ds_saturated=bool(ds == DS_MAX),
        within_validated_domain=bool(LAW_DOMAIN_START <= E <= LAW_DOMAIN_END),
        ds_legal_saturation=bool(legal_saturation),
        adjustments=adjustments,
    )


def delivery_refusal_reason(law: LawResult, *,
                            delivery_max_e: int = DELIVERY_MAX_E,
                            ds_saturation_start_e: int = DS_SATURATION_START_E,
                            domain_start: int = LAW_DOMAIN_START,
                            domain_end: int = LAW_DOMAIN_END) -> tuple[str, str] | None:
    """Return ``(code, detail)`` when the validated delivery policy refuses E."""
    E = law.E
    if not (domain_start <= E <= domain_end):
        return ("law_domain_unvalidated",
                f"effective Gain {E} is outside the validated law domain "
                f"{domain_start}..{domain_end}")
    if law.ds_saturated or ds_saturation_start_e <= E:
        return ("ds_saturation_not_supported",
                f"effective Gain {E} reaches DS saturation at {law.ds}; delivery "
                f"stops before E={ds_saturation_start_e}")
    if delivery_max_e < E:
        return ("effective_gain_above_asset_maximum",
                f"effective Gain {E} exceeds the validated asset delivery maximum "
                f"{delivery_max_e}")
    return None


@dataclass(frozen=True, kw_only=True)
class VolumeAdjustment:
    before: int
    requested: int
    stored: int
    requested_delta: int
    applied_delta: int
    saturated: bool
    adjustments: tuple[ControlAdjustment, ...] = ()
    recheck_ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before,
            "requested": self.requested,
            "stored": self.stored,
            "requested_delta": self.requested_delta,
            "applied_delta": self.applied_delta,
            "saturated": self.saturated,
            "recheck_ok": self.recheck_ok,
            "adjustments": [a.to_dict() for a in self.adjustments],
        }


def volume_adjustment_warning(adjustment: VolumeAdjustment) -> Any:
    """Return a validated 93A ``legal_control_adjustment`` warning for a saturation."""
    from .. import contracts as a

    warning = a.Warning(
        code="legal_control_adjustment",
        stage="protections",
        applicable_range=a.ApplicableRange(
            description="14-bit parameter field 0..16383",
            low=float(FIELD_MIN), high=float(FIELD_MAX),
            unit="parameter", inclusive=True),
        action="apply_documented_legal_adjustment_recompute_and_recheck",
        consequence=("Requested Volume was saturated at the legal field rail; the applied "
                     "compensation was recomputed from the stored value and rechecked."),
        observed_value=float(adjustment.requested),
        observed_unit="parameter",
        details=(
            ("stable_code", "legal_volume_saturation"),
            ("before", str(adjustment.before)),
            ("requested", str(adjustment.requested)),
            ("stored", str(adjustment.stored)),
            ("requested_delta", str(adjustment.requested_delta)),
            ("applied_delta", str(adjustment.applied_delta)),
        ),
    )
    warning.validate()
    return warning


def apply_volume_saturation(before: int, requested: int, *,
                            field_min: int = FIELD_MIN,
                            field_max: int = FIELD_MAX) -> VolumeAdjustment:
    """Apply the documented 14-bit Volume field saturation and recheck it.

    Mirrors the legacy record range-fit bookkeeping: the requested target is
    saturated into the legal field range, the applied compensation is computed
    from the *stored* value, and the result is rechecked.  A caller must still
    decide whether the resulting compensation is safe for delivery.
    """
    if isinstance(before, bool) or not isinstance(before, int) \
            or not field_min <= before <= field_max:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail=f"starting Volume {before!r} is outside the legal range")
    if isinstance(requested, bool) or not isinstance(requested, int):
        raise CompositionRefusal("invalid_control", stage="volume_protection",
                                 detail="requested Volume must be an integer")
    stored = int(max(field_min, min(field_max, requested)))
    requested_delta = int(requested - before)
    applied_delta = int(stored - before)
    saturated = stored != requested
    adjustments: tuple[ControlAdjustment, ...] = ()
    if saturated:
        adjustments = (ControlAdjustment(
            code="control_legal_saturation",
            control="volume",
            requested=requested,
            applied=stored,
            legal_basis="14-bit parameter field saturation 0..16383",
            recomputed={"applied_delta": applied_delta},
            detail=(f"requested Volume {requested} clamped to legal field value "
                    f"{stored}; compensation recomputed from applied value"),
        ),)
    recheck_ok = field_min <= stored <= field_max and applied_delta == stored - before
    if not recheck_ok:
        raise CompositionRefusal("unresolved_unsafe_result", stage="volume_protection",
                                 detail="volume saturation recheck failed")
    return VolumeAdjustment(
        before=int(before), requested=int(requested), stored=int(stored),
        requested_delta=requested_delta, applied_delta=applied_delta,
        saturated=bool(saturated), adjustments=adjustments, recheck_ok=True)


@dataclass(frozen=True, kw_only=True)
class DirectVolumeResult:
    amp_volume: int
    rig_volume: int
    amp_before: int
    rig_before: int
    amp_cut_db: float
    rig_makeup_db: float
    label: str
    adjustment: ControlAdjustment

    def to_dict(self) -> dict[str, Any]:
        return {
            "amp_volume": self.amp_volume,
            "rig_volume": self.rig_volume,
            "amp_before": self.amp_before,
            "rig_before": self.rig_before,
            "amp_cut_db": self.amp_cut_db,
            "rig_makeup_db": self.rig_makeup_db,
            "label": self.label,
            "adjustment": self.adjustment.to_dict(),
        }


def _round_half_up_float(x: float) -> int:
    if not math.isfinite(x):
        raise CompositionRefusal("invalid_control", stage="volume_protection",
                                 detail="volume cut/makeup must be finite")
    return int(math.floor(x + 0.5))


def redistribute_direct_volumes(
    *,
    amp_before: int = FIXED_AMP_VOLUME,
    rig_before: int = FIXED_RIG_VOLUME,
    amp_cut_db: float = DIRECT_AMP_CUT_DB,
    rig_makeup_db: float = DIRECT_RIG_MAKEUP_DB,
    gate: int = SHIPPED_GATE_PLAYBACK,
    route: tuple[int, int, int] | list[int] = (1, 1, 0),
    unit_1408_0: int = UNIT_1408_0_EXPECTED,
    cabinet_banks_zero: bool = True,
    gear_type_is_pedal: bool = False,
) -> DirectVolumeResult:
    """The validated 90C Direct pair M (Amp -8 dB / Rig +8 dB), no clamp."""
    if amp_before != FIXED_AMP_VOLUME or rig_before != FIXED_RIG_VOLUME:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires the frozen clean "
                                        "parent volumes 7160/8192")
    if gate != SHIPPED_GATE_PLAYBACK:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires gate 10100")
    if list(route) != [1, 1, 0]:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct volume redistribution never applies to C80")
    if unit_1408_0 != UNIT_1408_0_EXPECTED or not cabinet_banks_zero:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires unit 1408:0=1 and zero "
                                        "cabinet banks")
    if gear_type_is_pedal:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="pedal captures are outside the validated Direct volume pair")
    if amp_cut_db < 0 or rig_makeup_db < 0:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="negative attenuation/makeup is not a supported arm")
    amp = amp_before - _round_half_up_float(AMP_UNITS_PER_DB * amp_cut_db)
    rig = rig_before + _round_half_up_float(RIG_UNITS_PER_DB * rig_makeup_db)
    if amp < FIELD_MIN:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="Amp Volume would fall below 0; no clamp is permitted")
    if not (FIELD_MIN <= rig <= FIELD_MAX):
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="Rig Volume would leave the 14-bit field; no clamp is permitted")
    if rig == FIELD_MAX:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="maxed Rig Volume is refused")
    label = ("M" if (amp_cut_db, rig_makeup_db) == (8.0, 8.0)
             else "P" if (amp_cut_db, rig_makeup_db) == (6.0, 6.0) else "custom")
    adjustment = ControlAdjustment(
        code="volume_redistribution",
        control="amp_volume+rig_volume",
        requested={"amp_volume": amp_before, "rig_volume": rig_before},
        applied={"amp_volume": int(amp), "rig_volume": int(rig)},
        legal_basis=("validated Task 90C Direct pair M: Amp -8 dB at 700 units/dB, "
                     "Rig +8 dB at 8192/12 units/dB, half-up rounding, no clamp"),
        recomputed={
            "amp_cut_db": float(amp_cut_db),
            "rig_makeup_db": float(rig_makeup_db),
            "label": label,
        },
        detail=(f"Direct protective volume redistribution {amp_before}/{rig_before} -> "
                f"{amp}/{rig} (pair {label})"),
    )
    return DirectVolumeResult(
        amp_volume=int(amp), rig_volume=int(rig),
        amp_before=int(amp_before), rig_before=int(rig_before),
        amp_cut_db=float(amp_cut_db), rig_makeup_db=float(rig_makeup_db),
        label=label, adjustment=adjustment,
    )


__all__ = [
    "AMP_UNITS_PER_DB",
    "ControlAdjustment",
    "DELIVERY_MAX_E",
    "DELIVERY_POLICY",
    "DS_BASE",
    "DS_MAX",
    "DS_SATURATION_START_E",
    "DirectVolumeResult",
    "FIELD_MAX",
    "FIELD_MIN",
    "FIXED_AMP_VOLUME",
    "FIXED_DEFINITION",
    "FIXED_RIG_VOLUME",
    "LAW_DOMAIN_END",
    "LAW_DOMAIN_START",
    "LAW_VERSION",
    "LawResult",
    "ROUNDING",
    "SHIPPED_GATE_PLAYBACK",
    "UNIT_1408_0_EXPECTED",
    "VolumeAdjustment",
    "apply_linked_law",
    "apply_volume_saturation",
    "delivery_refusal_reason",
    "redistribute_direct_volumes",
    "volume_adjustment_warning",
]
