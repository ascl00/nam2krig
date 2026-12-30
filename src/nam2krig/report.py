#!/usr/bin/env python3
"""Report trace projection, warning classification and presentation.

Owns the single decision/warning trace used by JSON and verbose output:
warning classification/consolidation, trace projection helpers used by the
pipeline, terminal outcome construction, and the human-readable formatters.
Numeric decisions are never recomputed here.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from dataclasses import dataclass
from typing import Any, TextIO

from . import contracts as contracts_mod
from .errors import CompositionRefusal
from .conversion import contract_adapter as ca
from .conversion.operating_point import BAND_DEFS, DS_BASE
from .dense_types import BIN_COUNT, KNEE_BINS
from .io_utils import (
    jsonable as _io_jsonable,
    write_json_atomic as _io_write_json_atomic,
)
from .conversion.warnings import coerce_warning, warning_to_dict













# --------------------------------------------------------------------------- warning presentation policy
CLASSIFICATION_SCHEMA = "nam2krig.warning-classification/1"
BIN_HZ = 44100.0 / 512.0  # exact Kemper bin spacing used by the frozen contract

# Dispositions / issue categories
DISPOSITION_DIAGNOSTIC = "diagnostic"
DISPOSITION_ACTIONABLE = "actionable"

CATEGORY_WITHIN_DOMAIN_INTERPOLATION = "within_domain_interpolation"
CATEGORY_DS_REGIME_CROSSING = "ds_regime_crossing_legal_controls"
CATEGORY_LARGE_RESIDUAL = "large_drive_fit_residual"
CATEGORY_APPROVED_UPPER_CAP = "approved_automatic_upper_band_cap"

CATEGORY_UNSUPPORTED_BOUNDARY = "unsupported_domain_boundary_estimate"
CATEGORY_INCOMPLETE_EVIDENCE = "incomplete_inferred_drive"
CATEGORY_UNRELIABLE_INPUT_RAIL = "unreliable_input_rail_observation"
CATEGORY_LEGAL_ADJUSTMENT = "consequential_legal_adjustment"
CATEGORY_UNAVAILABLE_CALIBRATION = "unavailable_calibration_evidence"
CATEGORY_UNVERIFIED_DIAGNOSTIC = "unverified_diagnostic"
CATEGORY_UNKNOWN = "unknown_warning"

DIAGNOSTIC_CODE_CATEGORIES: dict[str, str] = {
    "prediction_between_knot_estimate": CATEGORY_WITHIN_DOMAIN_INTERPOLATION,
    "prediction_ds_regime_boundary_crossed": CATEGORY_DS_REGIME_CROSSING,
    "prediction_large_drive_fit_residual": CATEGORY_LARGE_RESIDUAL,
    "shipping_upper_cap_applied": CATEGORY_APPROVED_UPPER_CAP,
}

INCOMPLETE_EVIDENCE_CODES: frozenset[str] = frozenset({
    "partial_knee_evidence_selected",
    "partial_knee_evidence_refused",
    "unresolved_onset_evidence",
    "unresolved_onset_used_for_interpolation",
    "drive_corrections_interpolated",
    "drive_correction_edge_held_bass",
    "drive_correction_edge_held_treble",
    "measurement_retry_failed",
})

UNRELIABLE_INPUT_RAIL_CODES: frozenset[str] = frozenset({
    "source_railed",
    "calibration_scope_not_guitar",
    "pedal_calibration_unvalidated",
    "cabinet_classification_unavailable",
    "automatic_cabinet_asset_missing",
})

LEGAL_ADJUSTMENT_CODES: frozenset[str] = frozenset({"legal_control_adjustment"})
UNAVAILABLE_CALIBRATION_CODES: frozenset[str] = frozenset({
    "neutral_response_unavailable",
    "neutral_knees_unavailable",
    "neutral_base_unavailable",
})
BOUNDARY_CODES: frozenset[str] = frozenset({
    "prediction_out_of_domain_boundary_estimate",
})

# Kept explicit so an unknown code can never accidentally become a diagnostic.
KNOWN_ACTIONABLE_CODES: frozenset[str] = (
    INCOMPLETE_EVIDENCE_CODES | UNRELIABLE_INPUT_RAIL_CODES
    | LEGAL_ADJUSTMENT_CODES | UNAVAILABLE_CALIBRATION_CODES | BOUNDARY_CODES
)


@dataclass(frozen=True, kw_only=True)
class ClassifiedWarningEvent:
    """One original structured warning event with its derived disposition."""

    index: int
    code: str
    stage: str
    disposition: str
    category: str
    issue: str
    reason: str
    event: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class ActionableWarning:
    """One user-facing warning combining all events belonging to one issue."""

    issue: str
    category: str
    codes: tuple[str, ...]
    event_indices: tuple[int, ...]
    message: str
    consequence: str
    affected_bins: tuple[int, ...]
    affected_ranges_hz: tuple[tuple[float, float], ...]
    values: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class DiagnosticEvent:
    """One routine diagnostic event exposed once in verbose/machine output."""

    issue: str
    category: str
    event_index: int
    code: str
    stage: str
    message: str
    consequence: str
    affected_bins: tuple[int, ...]
    affected_ranges_hz: tuple[tuple[float, float], ...]
    values: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class WarningClassification:
    """Complete pure classification result for one warning sequence."""

    schema: str
    events: tuple[ClassifiedWarningEvent, ...]
    actionable: tuple[ActionableWarning, ...]
    diagnostics: tuple[DiagnosticEvent, ...]

    @property
    def warning_count(self) -> int:
        """User-facing actionable warning count (not legacy event count)."""
        return len(self.actionable)

    @property
    def diagnostic_count(self) -> int:
        """Diagnostic event count (each exposed once in verbose output)."""
        return len(self.diagnostics)

    def event_for(self, index: int) -> ClassifiedWarningEvent:
        return self.events[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "warning_count": self.warning_count,
            "diagnostic_count": self.diagnostic_count,
            "events": [
                {
                    "index": event.index,
                    "code": event.code,
                    "stage": event.stage,
                    "disposition": event.disposition,
                    "category": event.category,
                    "issue": event.issue,
                    "reason": event.reason,
                    "event": _jsonable(event.event),
                }
                for event in self.events
            ],
            "actionable": [
                {
                    "issue": item.issue,
                    "category": item.category,
                    "codes": list(item.codes),
                    "event_indices": list(item.event_indices),
                    "message": item.message,
                    "consequence": item.consequence,
                    "affected_bins": list(item.affected_bins),
                    "affected_ranges_hz": [list(r) for r in item.affected_ranges_hz],
                    "values": _jsonable(item.values),
                }
                for item in self.actionable
            ],
            "diagnostics": [
                {
                    "issue": item.issue,
                    "category": item.category,
                    "event_index": item.event_index,
                    "code": item.code,
                    "stage": item.stage,
                    "message": item.message,
                    "consequence": item.consequence,
                    "affected_bins": list(item.affected_bins),
                    "affected_ranges_hz": [list(r) for r in item.affected_ranges_hz],
                    "values": _jsonable(item.values),
                }
                for item in self.diagnostics
            ],
        }


# --------------------------------------------------------------------------- helpers
def _jsonable(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _copy(value: Any) -> Any:
    return _jsonable(value)


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _details(event: Mapping[str, Any]) -> dict[str, Any]:
    raw = event.get("details")
    out: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            out[str(key)] = _jsonable(value)
    elif isinstance(raw, (list, tuple)):
        for pair in raw:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out[str(pair[0])] = _jsonable(pair[1])
    return out


def _int_bins(event: Mapping[str, Any], key: str = "observed_bins") -> tuple[int, ...]:
    raw = event.get(key)
    if not isinstance(raw, (list, tuple)):
        return ()
    found: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        if (isinstance(item, int) and item >= 0) or (
                isinstance(item, float) and item.is_integer() and item >= 0):
            found.append(int(item))
    return tuple(sorted(set(found)))


def _bin_values(event: Mapping[str, Any]) -> tuple[Any, ...]:
    raw = event.get("observed_bin_values")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(_jsonable(v) for v in raw)


def _applicable_range(event: Mapping[str, Any]) -> dict[str, Any]:
    raw = event.get("applicable_range")
    if isinstance(raw, Mapping):
        return {
            "description": _jsonable(raw.get("description")),
            "low": _to_float(raw.get("low")),
            "high": _to_float(raw.get("high")),
            "unit": raw.get("unit"),
            "inclusive": raw.get("inclusive"),
        }
    return {
        "description": (str(raw) if raw is not None else None),
        "low": None, "high": None, "unit": None, "inclusive": True,
    }


def _event_values(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "code": str(event.get("code") or "unknown_warning"),
        "stage": str(event.get("stage") or "outcome"),
        "observed_value": _to_float(event.get("observed_value")),
        "observed_unit": event.get("observed_unit"),
        "observed_bins": list(_int_bins(event)),
        "observed_bin_values": [_jsonable(v) for v in _bin_values(event)],
        "applicable_range": _applicable_range(event),
        "details": _details(event),
        "action": event.get("action"),
        "consequence": event.get("consequence"),
    }


def _event_copy(event: Mapping[str, Any]) -> dict[str, Any]:
    return {str(k): _copy(v) for k, v in event.items()}


def _fmt(value: Any) -> str:
    number = _to_float(value)
    if number is None:
        return str(value) if value is not None else "?"
    if number == int(number) and abs(number) < 1e15:
        return str(int(number))
    return f"{number:.6g}"


def _runs_from_bins(bins: Sequence[int]) -> tuple[tuple[int, int], ...]:
    ordered = sorted(set(int(k) for k in bins))
    if not ordered:
        return ()
    runs: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for k in ordered[1:]:
        if k == prev + 1:
            prev = k
            continue
        runs.append((start, prev))
        start = prev = k
    runs.append((start, prev))
    return tuple(runs)


def _ranges_from_bins(bins: Sequence[int]) -> tuple[tuple[float, float], ...]:
    return tuple((a * BIN_HZ, b * BIN_HZ) for a, b in _runs_from_bins(bins))


def _format_bin_ranges(bins: Sequence[int]) -> str:
    runs = _runs_from_bins(bins)
    if not runs:
        return ""
    parts: list[str] = []
    for start, end in runs:
        hz_a = start * BIN_HZ
        hz_b = end * BIN_HZ
        if start == end:
            parts.append(f"k={start} ({hz_a:.2f} Hz)")
        else:
            parts.append(f"k={start}..{end} ({hz_a:.2f}..{hz_b:.2f} Hz)")
    return ", ".join(parts)


def _format_hz_range(low: float | None, high: float | None,
                     unit: str | None = None) -> str:
    if low is not None and high is not None:
        suffix = f" {unit}" if unit else ""
        if abs(high - low) < 1e-9:
            return f"{_fmt(low)}{suffix}"
        return f"{_fmt(low)}..{_fmt(high)}{suffix}"
    if low is not None or high is not None:
        return f"{_fmt(low if low is not None else high)} {unit or ''}".strip()
    return ""


def _merge_ranges(ranges: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    cleaned = sorted((float(a), float(b)) for a, b in ranges if a is not None and b is not None)
    if not cleaned:
        return ()
    merged: list[list[float]] = [[cleaned[0][0], cleaned[0][1]]]
    for a, b in cleaned[1:]:
        last = merged[-1]
        if a <= last[1] + 1e-9:
            last[1] = max(last[1], b)
        else:
            merged.append([a, b])
    return tuple((a, b) for a, b in merged)


# --------------------------------------------------------------------------- conditions
def _controls_legal(context: Mapping[str, Any]) -> bool:
    """Verify frozen-law controls when structured context is available.

    Missing context keys are not treated as contradictions (events passed in
    isolation remain classifiable); any present field that contradicts the
    frozen legal controls prevents diagnostic suppression.
    """
    law = context.get("law")
    if isinstance(law, Mapping):
        if law.get("within_validated_domain") is False:
            return False
        if law.get("ds_saturated") is True:
            return False
        if law.get("ds_legal_saturation") is True:
            return False
        ds = _to_float(law.get("ds"))
        if ds is not None and not (0.0 <= ds < 16383.0):
            return False
    applied = context.get("applied_controls")
    if isinstance(applied, Mapping) and applied:
        ds = _to_float(applied.get("ds"))
        if ds is not None and not (0.0 <= ds < 16383.0):
            return False
        written = _to_float(applied.get("written_gain"))
        if written is not None and not (0.0 <= written <= 16383.0):
            return False
        definition = _to_float(applied.get("definition"))
        if definition is not None and int(definition) != 8192:
            return False
        gate = _to_float(applied.get("gate"))
        if gate is not None and int(gate) != 10100:
            return False
        e_value = _to_float(applied.get("effective_gain"))
        if e_value is not None and e_value < 0:
            return False
    requested = context.get("requested_controls")
    if isinstance(requested, Mapping) and requested:
        for key in ("effective_gain", "ds", "written_gain"):
            value = _to_float(requested.get(key))
            if value is not None and value < 0:
                return False
    return True


def _check_between_knot(event: Mapping[str, Any], context: Mapping[str, Any]) -> tuple[bool, str]:
    if str(event.get("stage") or "") != "predicted_response":
        return False, "unexpected stage for a between-knot estimate"
    details = _details(event)
    req = _to_float(details.get("requested_effective_gain"))
    ev = _to_float(details.get("evaluated_effective_gain"))
    if req is None or ev is None:
        return False, "requested/evaluated effective gain missing from structured details"
    if abs(req - ev) > 1e-9:
        return False, "evaluated coordinate differs from requested coordinate"
    low = _to_float(details.get("bracket_low_effective_gain"))
    high = _to_float(details.get("bracket_high_effective_gain"))
    if low is None or high is None or not (low < req < high):
        return False, "requested coordinate is not strictly between the bracketing knots"
    eval_kind = context.get("evaluation_kind")
    if eval_kind is not None and str(eval_kind) != "between_knots":
        return False, f"context evaluation_kind={eval_kind!r} is not between_knots"
    if not _controls_legal(context):
        return False, "frozen-law controls are not verified legal"
    law = context.get("law")
    if isinstance(law, Mapping):
        law_e = _to_float(law.get("E"))
        if law_e is not None and abs(law_e - req) > 1e-9:
            return False, "law effective gain disagrees with the event coordinate"
    return True, "within-domain between-knot interpolation with legal controls"


def _check_ds_crossing(event: Mapping[str, Any], context: Mapping[str, Any]) -> tuple[bool, str]:
    if str(event.get("stage") or "") != "predicted_response":
        return False, "unexpected stage for a DS-regime crossing"
    details = _details(event)
    req_ds = _to_float(details.get("requested_ds"))
    req_e = _to_float(details.get("requested_effective_gain"))
    if req_ds is None:
        return False, "requested_ds missing from structured details"
    if req_e is None:
        return False, "requested_effective_gain missing from structured details"
    if abs(req_ds - round(req_ds)) > 1e-6:
        return False, "requested DS is not an integer control value"
    if not (0.0 <= req_ds < 16383.0):
        return False, "requested DS is outside the legal non-saturating 14-bit range"
    if not _controls_legal(context):
        return False, "frozen-law controls are not verified legal"
    law = context.get("law")
    if isinstance(law, Mapping):
        law_ds = _to_float(law.get("ds"))
        if law_ds is not None and abs(law_ds - req_ds) > 1e-6:
            return False, "law DS disagrees with requested DS"
        law_e = _to_float(law.get("E"))
        if law_e is not None and abs(law_e - req_e) > 1e-9:
            return False, "law effective gain disagrees with requested effective gain"
    applied = context.get("applied_controls")
    if isinstance(applied, Mapping) and applied:
        playback_ds = DS_BASE if applied.get("ds_policy") == "neutral_playback" else req_ds
        for key, target, tol in (("ds", playback_ds, 1e-6),
                                 ("effective_gain", req_e, 1e-9)):
            value = _to_float(applied.get(key))
            if value is not None and abs(value - target) > tol:
                return False, f"applied {key} disagrees with the requested control"
    return True, "DS-regime crossing with verified legal controls"


def _check_large_residual(event: Mapping[str, Any], context: Mapping[str, Any]) -> tuple[bool, str]:
    if str(event.get("stage") or "") != "predicted_response":
        return False, "unexpected stage for a large drive-fit residual"
    observed = _to_float(event.get("observed_value"))
    if observed is None or observed <= 0.0:
        return False, "observed residual is missing or non-positive"
    details = _details(event)
    threshold = _to_float(details.get("threshold_db"))
    if threshold is None:
        return False, "residual threshold is missing from structured details"
    if threshold <= 0.0 or observed <= threshold:
        return False, "observed residual does not exceed the declared diagnostic threshold"
    max_abs = _to_float(details.get("max_abs_residual_db"))
    if max_abs is not None and abs(max_abs - observed) > 1e-6:
        return False, "observed_value disagrees with max_abs_residual_db"
    return True, "standalone large drive-fit residual diagnostic"


def _check_upper_cap(event: Mapping[str, Any], context: Mapping[str, Any]) -> tuple[bool, str]:
    if str(event.get("stage") or "") != "protections":
        return False, "unexpected stage for the shipping upper-band cap"
    bins = _int_bins(event)
    if not bins:
        return False, "cap bins are missing from structured fields"
    if any(k < 128 for k in bins):
        return False, "cap includes bins below the >=11 kHz (k>=128) shipping band"
    observed = _to_float(event.get("observed_value"))
    if observed is None or observed <= 26.0:
        return False, "pre-cap observed value is missing or not above the 26 dB limit"
    after = _bin_values(event)
    if after:
        after_values = [_to_float(value) for value in after]
        if any(value is None for value in after_values):
            return False, "post-cap bin values are non-numeric"
        if any(float(value) > 26.0 + 1e-9 for value in after_values if value is not None):
            return False, "post-cap bin value exceeds the 26 dB shipping limit"
    applicable = _applicable_range(event)
    low = _to_float(applicable.get("low"))
    if low is not None and abs(low - 26.0) > 1e-9:
        return False, "applicable protection limit is not 26 dB"

    protections = context.get("protections")
    if isinstance(protections, Mapping):
        if str(protections.get("status") or "") != "supported":
            return False, "protection contract is not supported"
        if protections.get("shipping_upper_cap_applied") is not True:
            return False, "protection contract does not confirm the shipping cap was applied"
        if protections.get("shipping_protection_compliant") is not True:
            return False, "protection contract is not compliant with shipping policy"
        if protections.get("lab_only_upper_cap") is not False:
            return False, "protection contract does not exclude a lab-only cap"
        if protections.get("used_safe") is not True or protections.get("decoded_safe") is not True:
            return False, "used/decoded protection is not verified safe"
        edits = protections.get("edits")
        if isinstance(edits, (list, tuple)):
            for edit in edits:
                if not isinstance(edit, Mapping):
                    return False, "protection edit record is malformed"
                k = _to_float(edit.get("k"))
                after_value = _to_float(edit.get("after"))
                if k is None or k < 128:
                    return False, "protection edit includes a bin below k=128"
                if after_value is None or after_value > 26.0 + 1e-9:
                    return False, "protection edit after-value exceeds 26 dB"
    record = context.get("record")
    if isinstance(record, Mapping):
        provenance = record.get("cap_provenance")
        if isinstance(provenance, Mapping):
            if provenance.get("shipping_upper_band_cap_applied") is not True:
                return False, "record provenance does not confirm the shipping cap"
            if provenance.get("lab_only_upper_band_cap") is not False:
                return False, "record provenance flags a lab-only cap"
            if provenance.get("shipping_protection_compliant") is not True:
                return False, "record provenance is not compliant with shipping policy"
            if provenance.get("gt26_exclusively_at_or_above_11khz") is not True:
                return False, "record provenance shows an above-limit bin below 11 kHz"
            if provenance.get("decoded_safe") is not True:
                return False, "record provenance does not verify the decoded record safe"
    return True, "approved automatic >=11 kHz shipping cap with verified protection recheck"


def _classify_one(event: Mapping[str, Any], context: Mapping[str, Any]
                  ) -> tuple[str, str, str, str]:
    """Return (disposition, category, issue_key, reason) for one event."""
    code = str(event.get("code") or "unknown_warning")
    if code in DIAGNOSTIC_CODE_CATEGORIES:
        checker = {
            "prediction_between_knot_estimate": _check_between_knot,
            "prediction_ds_regime_boundary_crossed": _check_ds_crossing,
            "prediction_large_drive_fit_residual": _check_large_residual,
            "shipping_upper_cap_applied": _check_upper_cap,
        }[code]
        ok, reason = checker(event, context)
        category = DIAGNOSTIC_CODE_CATEGORIES[code]
        if ok:
            return DISPOSITION_DIAGNOSTIC, category, f"diagnostic:{category}", reason
        return (
            DISPOSITION_ACTIONABLE,
            CATEGORY_UNVERIFIED_DIAGNOSTIC,
            f"{CATEGORY_UNVERIFIED_DIAGNOSTIC}:{code}",
            f"{reason}; kept visible rather than suppressing an unverified diagnostic",
        )
    if code in BOUNDARY_CODES:
        return (DISPOSITION_ACTIONABLE, CATEGORY_UNSUPPORTED_BOUNDARY,
                CATEGORY_UNSUPPORTED_BOUNDARY, "unsupported-domain boundary estimate")
    if code in INCOMPLETE_EVIDENCE_CODES or code.startswith("missing_frequency_band_"):
        return (DISPOSITION_ACTIONABLE, CATEGORY_INCOMPLETE_EVIDENCE,
                CATEGORY_INCOMPLETE_EVIDENCE,
                "incomplete source evidence that required inferred drive")
    if code in UNRELIABLE_INPUT_RAIL_CODES:
        return (DISPOSITION_ACTIONABLE, CATEGORY_UNRELIABLE_INPUT_RAIL,
                CATEGORY_UNRELIABLE_INPUT_RAIL,
                "unreliable input or rail observation")
    if code in LEGAL_ADJUSTMENT_CODES:
        return (DISPOSITION_ACTIONABLE, CATEGORY_LEGAL_ADJUSTMENT,
                CATEGORY_LEGAL_ADJUSTMENT,
                "consequential legal control adjustment")
    if code in UNAVAILABLE_CALIBRATION_CODES:
        return (DISPOSITION_ACTIONABLE, CATEGORY_UNAVAILABLE_CALIBRATION,
                CATEGORY_UNAVAILABLE_CALIBRATION,
                "calibration evidence unavailable; refusal remains terminal")
    return (DISPOSITION_ACTIONABLE, CATEGORY_UNKNOWN, f"{CATEGORY_UNKNOWN}:{code}",
            "unknown warning code retained visible by default")


# --------------------------------------------------------------------------- message builders
def _unique_text(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        text = str(item).strip().rstrip(".")
        if text and text not in out:
            out.append(text)
    return out


def _message_boundary(events: Sequence[Mapping[str, Any]], context: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for event in events:
        details = _details(event)
        req = _to_float(details.get("requested_effective_gain"))
        evaluated = _to_float(details.get("evaluated_effective_gain"))
        if req is None:
            req = _to_float(event.get("observed_value"))
        side = details.get("boundary_side")
        range_text = ""
        raw_range = details.get("calibrated_range")
        if isinstance(raw_range, str) and raw_range.strip():
            range_text = raw_range.strip()
        elif isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
            range_text = f"[{_fmt(raw_range[0])}, {_fmt(raw_range[1])}]"
        route = context.get("route")
        route_text = f" {route}" if route else ""
        preserved = details.get("requested_operating_controls_preserved")
        if req is not None and evaluated is not None:
            text = (
                f"Requested effective Gain E={_fmt(req)} is outside the calibrated"
                f"{route_text} domain"
                + (f" {range_text}" if range_text else "")
                + f"; response estimated at the nearest boundary E={_fmt(evaluated)}"
            )
            if side:
                text += f" ({side})"
            if preserved is not None:
                text += " with calibration controls preserved for prediction" if str(preserved).lower() == "true" \
                    else " without a preserved-controls flag"
            parts.append(text)
        else:
            parts.append(str(event.get("consequence") or "unsupported-domain boundary estimate"))
    base = parts[0] if len(parts) == 1 else "; ".join(_unique_text(parts))
    applied = context.get("applied_controls") or {}
    if applied.get("ds_policy") == "neutral_playback":
        base += ". The rig uses neutral Distortion Sense"
    return (
        f"{base}. Treat this as an unvalidated boundary estimate. "
        "Final safety is not established without emulator evidence."
    )

def _message_incomplete(events: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    codes = {str(e.get("code") or "") for e in events}
    causes: list[str] = []
    if codes & {"partial_knee_evidence_selected", "partial_knee_evidence_refused"}:
        for event in events:
            code = str(event.get("code") or "")
            if code not in {"partial_knee_evidence_selected", "partial_knee_evidence_refused"}:
                continue
            measured = _int_bins(event, "measured_bins")
            inferred = _int_bins(event, "inferred_bins")
            details = _details(event)
            observed = str(details.get("observed") or "")
            observed_head = observed.split(";", 1)[0].strip()
            if measured:
                text = f"source knee evidence incomplete ({len(measured)}/40 reliable bins"
                if inferred:
                    text += f", inferred bins {len(inferred)}"
                text += ")"
            elif observed_head:
                text = f"source knee evidence incomplete ({observed_head})"
            else:
                text = "source knee evidence incomplete"
            if code == "partial_knee_evidence_refused":
                text += "; operating point refused rather than assuming missing bands"
            causes.append(text)
    onset_events = [e for e in events if str(e.get("code") or "") in {
        "unresolved_onset_evidence", "unresolved_onset_used_for_interpolation"}]
    if onset_events:
        onset_bins = sorted({int(k) for e in onset_events for k in _int_bins(e)})
        text = "ambiguous breakup onset remains unresolved"
        if onset_bins:
            text += " at " + _format_bin_ranges(onset_bins)
        causes.append(text)
    if "drive_corrections_interpolated" in codes:
        causes.append("drive correction linearly interpolated from neighbouring measured bins")
    if "drive_correction_edge_held_bass" in codes:
        causes.append("drive correction edge-held from the nearest measured band on the bass edge")
    if "drive_correction_edge_held_treble" in codes:
        causes.append("drive correction edge-held from the nearest measured band on the treble edge")
    missing_bands = sorted(
        code[len("missing_frequency_band_"):]
        for code in codes if code.startswith("missing_frequency_band_"))
    if missing_bands:
        causes.append("required bands unmeasured: " + ", ".join(missing_bands))
    if "measurement_retry_failed" in codes:
        causes.append("bounded measurement retry failed; affected bins remain unmeasured")
    consequence = (
        "Missing or ambiguous bands are not assumed clean; no drive shape was invented "
        "for the refused operating point."
        if codes & {"partial_knee_evidence_refused"}
        else "Drive corrections/response in the affected range(s) are inferred from "
             "incomplete source evidence; missing or ambiguous bands are not assumed clean "
             "and tonal accuracy in these ranges may differ."
    )
    message = "; ".join(_unique_text(causes)) or (
        "Source evidence was incomplete and required inferred drive corrections."
    )
    return message, consequence


def _message_unreliable(events: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    causes: list[str] = []
    consequences: list[str] = []
    for event in events:
        code = str(event.get("code") or "")
        consequence = str(event.get("consequence") or "").strip()
        if code == "source_railed":
            observed = _to_float(event.get("observed_value"))
            unit = event.get("observed_unit") or ""
            text = "source model output is railed"
            if observed is not None:
                text += f" (observed peak {_fmt(observed)}{unit})"
            causes.append(text)
        elif code == "calibration_scope_not_guitar":
            causes.append("calibration scope is guitar-only; bass/acoustic scope is not established")
        elif code == "pedal_calibration_unvalidated":
            causes.append("pedal calibration is not validated for this path")
        elif code == "cabinet_classification_unavailable":
            causes.append("cabinet route classification was unavailable; routed Direct as fallback")
        elif code == "automatic_cabinet_asset_missing":
            causes.append("cabinet-in source was routed Direct because the C80 asset is unavailable")
        else:
            causes.append(consequence or code)
        if consequence:
            consequences.append(consequence)
    return "; ".join(_unique_text(causes)), " ".join(_unique_text(consequences))


def _message_legal_adjustment(events: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    parts: list[str] = []
    consequences: list[str] = []
    for event in events:
        details = _details(event)
        requested = details.get("requested_ds")
        applied = details.get("applied_ds")
        written = details.get("written_gain")
        if requested is not None or applied is not None or written is not None:
            parts.append(
                "DS legal saturation adjustment applied: requested DS="
                f"{_fmt(requested)}, applied DS={_fmt(applied)}, written Gain={_fmt(written)}"
            )
        elif event.get("consequence"):
            parts.append(str(event.get("consequence")))
        else:
            parts.append("consequential legal control adjustment")
        if event.get("consequence"):
            consequences.append(str(event.get("consequence")))
    return "; ".join(_unique_text(parts)), " ".join(_unique_text(consequences))


def _message_unavailable(events: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    parts: list[str] = []
    consequences: list[str] = []
    for event in events:
        details = _details(event)
        component = details.get("component")
        route = details.get("route")
        e_value = details.get("E")
        reason = details.get("component_reason")
        pieces = []
        if component:
            pieces.append(f"neutral {component} unavailable")
        if route:
            pieces.append(f"route={route}")
        if e_value:
            pieces.append(f"E={e_value}")
        if reason:
            pieces.append(f"reason={reason}")
        if pieces:
            parts.append("calibrated neutral evidence unavailable (" + ", ".join(pieces) + ")")
        elif event.get("consequence"):
            parts.append(str(event.get("consequence")))
        else:
            parts.append(str(event.get("code") or "calibration evidence unavailable"))
        if event.get("consequence"):
            consequences.append(str(event.get("consequence")))
    return "; ".join(_unique_text(parts)), " ".join(_unique_text(consequences))


def _message_unverified(events: Sequence[Mapping[str, Any]], reasons: Sequence[str]) -> tuple[str, str]:
    codes = sorted({str(e.get("code") or "") for e in events})
    consequences = _unique_text([str(e.get("consequence") or "") for e in events])
    reason_text = "; ".join(_unique_text(list(reasons)))
    message = (
        f"Warning code(s) {', '.join(codes)} could not be verified as routine diagnostics"
        + (f" ({reason_text})" if reason_text else "")
        + "; kept visible as an actionable warning."
    )
    return message, " ".join(consequences)


def _message_unknown(events: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    parts: list[str] = []
    consequences: list[str] = []
    for event in events:
        code = str(event.get("code") or "unknown_warning")
        stage = str(event.get("stage") or "outcome")
        consequence = str(event.get("consequence") or "").strip()
        observed = _to_float(event.get("observed_value"))
        bins = _int_bins(event)
        extras: list[str] = []
        if observed is not None:
            unit = event.get("observed_unit") or ""
            extras.append(f"observed={_fmt(observed)}{unit}")
        if bins:
            extras.append("bins=" + ",".join(str(k) for k in bins))
        suffix = f" ({'; '.join(extras)})" if extras else ""
        parts.append(
            f"Unrecognized warning [{stage}/{code}]"
            + (f": {consequence}" if consequence else "")
            + suffix
        )
        if consequence:
            consequences.append(consequence)
    return "; ".join(_unique_text(parts)), " ".join(_unique_text(consequences))


def _build_actionable(category: str, issue: str,
                      group: Sequence[ClassifiedWarningEvent],
                      warnings: Sequence[Mapping[str, Any]],
                      context: Mapping[str, Any]
                      ) -> ActionableWarning:
    events = [warnings[item.index] for item in group]
    codes = tuple(dict.fromkeys(item.code for item in group))
    bins = sorted({int(k) for event in events
                   for k in (*_int_bins(event), *_int_bins(event, "inferred_bins"))})
    bins_observed = sorted({int(k) for event in events for k in _int_bins(event)})
    # Use event-declared bins for ranges; inferred-only ranges emerge for an
    # event that has no observed bins but carries inferred bins.
    bins_for_ranges = bins_observed or bins
    ranges = _ranges_from_bins(bins_for_ranges)
    if not ranges:
        declared = []
        for event in events:
            applicable = _applicable_range(event)
            low = _to_float(applicable.get("low"))
            high = _to_float(applicable.get("high"))
            if low is not None and high is not None and str(applicable.get("unit")) == "Hz":
                declared.append((low, high))
        ranges = _merge_ranges(declared)

    reasons = [item.reason for item in group]
    if category == CATEGORY_UNSUPPORTED_BOUNDARY:
        consequence = " ".join(_unique_text(
            [str(e.get("consequence") or "") for e in events]
        )) or "Unvalidated boundary estimate; not a final safety claim."
        message = _message_boundary(events, context)
    elif category == CATEGORY_INCOMPLETE_EVIDENCE:
        cause, consequence = _message_incomplete(events)
        if ranges:
            message = (
                f"Incomplete source evidence at {_format_bin_ranges(bins_for_ranges)}: "
                f"{cause}. Likely consequence: {consequence}"
            )
        else:
            message = f"Incomplete source evidence: {cause}. Likely consequence: {consequence}"
    elif category == CATEGORY_UNRELIABLE_INPUT_RAIL:
        cause, consequence = _message_unreliable(events)
        message = f"Unreliable input/rail observation: {cause}." + (
            f" Likely consequence: {consequence}" if consequence else "")
    elif category == CATEGORY_LEGAL_ADJUSTMENT:
        cause, consequence = _message_legal_adjustment(events)
        message = f"{cause}." + (f" Likely consequence: {consequence}" if consequence else "")
    elif category == CATEGORY_UNAVAILABLE_CALIBRATION:
        cause, consequence = _message_unavailable(events)
        message = f"{cause.capitalize()}." + (
            f" Conversion is refused; {consequence}" if consequence else " Conversion is refused.")
        consequence = "Conversion is refused rather than inventing or substituting neutral data."
    elif category == CATEGORY_UNVERIFIED_DIAGNOSTIC:
        cause, consequence = _message_unverified(events, reasons)
        message = cause + (f" Original consequence: {consequence}" if consequence else "")
    else:  # CATEGORY_UNKNOWN
        cause, consequence = _message_unknown(events)
        message = cause

    all_values = [_event_values(event) for event in events]
    values = {
        "category": category,
        "codes": list(codes),
        "events": all_values,
    }
    return ActionableWarning(
        issue=issue,
        category=category,
        codes=codes,
        event_indices=tuple(item.index for item in group),
        message=message,
        consequence=consequence,
        affected_bins=tuple(bins_for_ranges),
        affected_ranges_hz=ranges,
        values=values,
    )


# --------------------------------------------------------------------------- public context / API
def warning_context_from_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only whitelisted structured fields from a report/decision trace.

    Deliberately excludes model name, source/identity hashes, offline G3
    metrics, watch results and listening data.
    """
    if not isinstance(trace, Mapping):
        return {}
    op = trace.get("operating_point")
    decision = op.get("decision") if isinstance(op, Mapping) else None
    decision = decision if isinstance(decision, Mapping) else {}
    composition = trace.get("composition")
    composition = composition if isinstance(composition, Mapping) else {}
    contracts = trace.get("contracts")
    contracts = contracts if isinstance(contracts, Mapping) else {}
    observations = contracts.get("observations")
    observations = observations if isinstance(observations, Mapping) else {}
    prediction = trace.get("prediction")
    prediction = prediction if isinstance(prediction, Mapping) else {}
    result = prediction.get("result")
    result = result if isinstance(result, Mapping) else {}

    law = decision.get("law")
    if isinstance(law, Mapping):
        law = {key: _copy(law.get(key)) for key in (
            "E", "ds", "written_gain", "ds_activated", "ds_saturated",
            "ds_legal_saturation", "within_validated_domain",
        ) if key in law}
    else:
        law = None

    rail = observations.get("rail")
    if isinstance(rail, Mapping):
        rail = {key: _copy(rail.get(key)) for key in (
            "railed", "status", "strict", "delta_db", "slope_db_per_db",
            "drop_db", "level_db", "threshold_db", "peak_0",
        ) if key in rail}
    else:
        rail = None

    protections = contracts.get("protections")
    if isinstance(protections, Mapping):
        protections = {key: _copy(protections.get(key)) for key in (
            "status", "shipping_upper_cap_applied", "shipping_protection_compliant",
            "lab_only_upper_cap", "requested_safe", "used_safe", "decoded_safe",
            "edits", "reason", "protection_peak_limit_db", "record_ceiling_db",
        ) if key in protections}
    else:
        protections = None

    record = composition.get("record")
    if isinstance(record, Mapping):
        provenance = record.get("cap_provenance")
        record = {
            "cap_provenance": _copy(provenance) if isinstance(provenance, Mapping) else None,
            "cap_edits": _copy(record.get("cap_edits")),
        }
    else:
        record = None

    requested_controls = composition.get("requested_controls")
    if isinstance(requested_controls, Mapping):
        requested_controls = {key: _copy(requested_controls.get(key)) for key in (
            "effective_gain", "written_gain", "ds", "definition", "gate",
            "amp_volume", "rig_volume",
        ) if key in requested_controls}
    else:
        requested_controls = None

    applied_controls = composition.get("applied_controls")
    if isinstance(applied_controls, Mapping):
        applied_controls = {key: _copy(applied_controls.get(key)) for key in (
            "effective_gain", "written_gain", "ds", "definition", "gate",
            "amp_volume", "rig_volume", "route_controls", "unit_1408_0", "ds_policy",
        ) if key in applied_controls}
    else:
        applied_controls = None

    requested_coords = result.get("requested_coordinates")
    if isinstance(requested_coords, Mapping):
        requested_coords = {key: _copy(requested_coords.get(key)) for key in (
            "route", "effective_gain", "written_gain", "ds", "definition",
        ) if key in requested_coords}
    else:
        requested_coords = None
    evaluated_coords = result.get("evaluated_coordinates")
    if isinstance(evaluated_coords, Mapping):
        evaluated_coords = {key: _copy(evaluated_coords.get(key)) for key in (
            "route", "effective_gain", "written_gain", "ds", "definition",
            "evaluation_kind", "requested_matches_evaluated",
        ) if key in evaluated_coords}
    else:
        evaluated_coords = None

    route = trace.get("route_name")
    if route is None and isinstance(requested_coords, Mapping):
        route = requested_coords.get("route")
    if route is None:
        route = decision.get("route")
    evaluation_kind = prediction.get("evaluation_kind") or result.get("evaluation_kind")
    return {
        "status": trace.get("status"),
        "route": route,
        "evaluation_kind": evaluation_kind,
        "law": law,
        "rail": rail,
        "protections": protections,
        "record": record,
        "requested_controls": requested_controls,
        "applied_controls": applied_controls,
        "requested_coordinates": requested_coords,
        "evaluated_coordinates": evaluated_coords,
    }


def classify_warnings(
    warnings: Sequence[Mapping[str, Any]],
    *,
    context: Mapping[str, Any] | None = None,
) -> WarningClassification:
    """Single pure classification function over structured warnings and fields.

    Parameters
    ----------
    warnings:
        Ordered structured warning events as emitted by the pipeline (usually
        ``warning_to_dict`` records).  Events are never mutated or dropped from
        the returned ``events`` sequence.
    context:
        Optional whitelisted structured context (see
        :func:`warning_context_from_trace`).  Unknown keys, including names,
        hashes, G3 scores, watches and listening data, are ignored.
    """
    context_map: Mapping[str, Any] = context if isinstance(context, Mapping) else {}
    warning_list = list(warnings or ())
    classified: list[ClassifiedWarningEvent] = []
    diagnostics: list[DiagnosticEvent] = []
    action_groups: dict[str, list[ClassifiedWarningEvent]] = {}
    action_order: list[str] = []
    group_category: dict[str, str] = {}

    for index, raw_event in enumerate(warning_list):
        if isinstance(raw_event, Mapping):
            event = raw_event
        else:
            event = {"code": "unknown_warning", "stage": "outcome",
                     "consequence": str(raw_event)}
            warning_list[index] = event
        code = str(event.get("code") or "unknown_warning")
        stage = str(event.get("stage") or "outcome")
        disposition, category, issue, reason = _classify_one(event, context_map)
        item = ClassifiedWarningEvent(
            index=index,
            code=code,
            stage=stage,
            disposition=disposition,
            category=category,
            issue=issue,
            reason=reason,
            event=_event_copy(event),
        )
        classified.append(item)
        if disposition == DISPOSITION_DIAGNOSTIC:
            bins = _int_bins(event)
            ranges = _ranges_from_bins(bins)
            message = str(event.get("consequence") or code)
            diagnostics.append(DiagnosticEvent(
                issue=issue,
                category=category,
                event_index=index,
                code=code,
                stage=stage,
                message=message,
                consequence=str(event.get("consequence") or ""),
                affected_bins=bins,
                affected_ranges_hz=ranges,
                values=_event_values(event),
            ))
        else:
            if issue not in action_groups:
                action_groups[issue] = []
                action_order.append(issue)
                group_category[issue] = category
            action_groups[issue].append(item)
            # Any later event in the same issue must not change the category.
            assert group_category[issue] == category

    actionable: list[ActionableWarning] = []
    for issue in action_order:
        category = group_category[issue]
        group = action_groups[issue]
        actionable.append(
            _build_actionable(category, issue, group, warning_list, context_map)
        )

    return WarningClassification(
        schema=CLASSIFICATION_SCHEMA,
        events=tuple(classified),
        actionable=tuple(actionable),
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "CLASSIFICATION_SCHEMA",
    "DISPOSITION_DIAGNOSTIC",
    "DISPOSITION_ACTIONABLE",
    "DIAGNOSTIC_CODE_CATEGORIES",
    "INCOMPLETE_EVIDENCE_CODES",
    "UNRELIABLE_INPUT_RAIL_CODES",
    "LEGAL_ADJUSTMENT_CODES",
    "UNAVAILABLE_CALIBRATION_CODES",
    "BOUNDARY_CODES",
    "KNOWN_ACTIONABLE_CODES",
    "ClassifiedWarningEvent",
    "ActionableWarning",
    "DiagnosticEvent",
    "WarningClassification",
    "warning_context_from_trace",
    "classify_warnings",
]


# --------------------------------------------------------------------------- verbose trace and warning formatting
BAND = range(1, 180)   # 86 Hz .. 15.5 kHz, the record's measured band


def guard_values(h_nam, record: list[float], row: dict) -> dict:
    """The characteristic-coverage and composed-record guard numbers (the table's `guards` are limits).

    * `model_d_db`      rms(H_nam - h_ref)               -- how far the source's transfer is
                                                          from the calibrated model's;
    * `record_mean_shift_db` mean(record - reference)     -- the record's level vs the
                                                          calibrated record (drives the compressor);
    * `record_rms_dist_db`  rms(record - reference)       -- the whole composed record vs the
                                                          calibrated one (includes the shelf).
    """
    out = {}
    if h_nam is not None:
        h_ref = row["h_ref_db"]
        pairs = [(h_nam[k], h_ref[k]) for k in BAND
                 if h_nam[k] is not None and h_ref[k] is not None]
        out["model_d_db"] = round(math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs)), 3) \
            if pairs else None
    ref = row["reference_record_db"]
    mean_shift = sum(record[k] - ref[k] for k in BAND) / len(BAND)
    rms_dist = math.sqrt(sum((record[k] - ref[k]) ** 2 for k in BAND) / len(BAND))
    out["record_mean_shift_db"] = round(mean_shift, 3)
    out["record_rms_dist_db"] = round(rms_dist, 3)
    return out


def guard_states(guards: dict | None, thresholds: dict) -> dict:
    """Per-check state of the numeric guard families, owned by this policy module.

    The report renders these states; it never reruns a comparison itself (task
    07 contract). Each value is one of:

    * ``"skipped"``  -- the number was not measured (e.g. no H1 transfer on a
      supplied record: `model_d_db` stays None);
    * ``"within"``   -- measured, inside the table's limit;
    * ``"exceeded"`` -- measured, outside the limit (`check_class` turns this
      into the legacy reason text from the same state).
    """
    g = guards or {}

    def _state(value, limit, absolute=False):
        if value is None:
            return "skipped"
        v = abs(float(value)) if absolute else float(value)
        return "exceeded" if v > float(limit) else "within"

    return {
        "model_d": _state(g.get("model_d_db"),
                          thresholds.get("model_transfer_d_max_db", 6.0)),
        "mean_shift": _state(g.get("record_mean_shift_db"),
                             thresholds.get("record_mean_shift_max_db", 4.0), absolute=True),
        "rms_dist": _state(g.get("record_rms_dist_db"),
                           thresholds.get("record_rms_dist_max_db", 8.0)),
    }


def check_class(metrics: dict, row: dict, guards: dict | None = None) -> list[str]:
    reasons = []
    if guards is not None:
        thresholds = row.get("guards", {})
        states = guard_states(guards, thresholds)
        d = guards.get("model_d_db")
        if states["model_d"] == "exceeded":
            reasons.append(
                f"model transfer is {d:.2f} dB rms from the calibrated model's "
                f"{row.get('model', {}).get('name', '?')} (limit "
                f"{float(thresholds.get('model_transfer_d_max_db', 6.0)):.1f} dB) -- this NAM is "
                f"outside the calibrated characteristic envelope, so the compiled record and "
                f"level will not transfer reliably")
        shift = guards.get("record_mean_shift_db")
        if states["mean_shift"] == "exceeded":
            reasons.append(f"composed record mean shift {shift:+.2f} dB exceeds "
                           f"+-{float(thresholds.get('record_mean_shift_max_db', 4.0)):.1f} dB")
        dist = guards.get("record_rms_dist_db")
        if states["rms_dist"] == "exceeded":
            reasons.append(f"composed record is {dist:.2f} dB rms from the calibrated record "
                           f"(limit {float(thresholds.get('record_rms_dist_max_db', 8.0)):.1f} dB)")
    if metrics is not None:
        # The crest/decay reference is the **source-class** reference, not the delivering
        # cell's own stats: otherwise the `--ds` cell would change which sources are
        # admitted, and the class must not depend on where the tail is dialled.
        cls = dict((guards or {}).get("class") or row.get("guards", {}).get("class") or {})
        crest_ref = float(cls.get("crest", row["crest_flat"]))
        decay_ref = float(cls.get("decay_2_8k_dbs", row["decay_flat_dbs"]))
        if abs(metrics["ss_gain_db"] - float(row["ss_gain_db"])) > 8.0:
            reasons.append(f"small-signal gain {metrics['ss_gain_db']:+.2f} dB is more than 8 dB "
                           f"from the cell's {float(row['ss_gain_db']):+.2f} dB")
        if abs(metrics["crest"] - crest_ref) > 1.0:
            reasons.append(f"crest {metrics['crest']:.3f} is more than 1.0 from the class "
                           f"reference {crest_ref:.3f}")
        if metrics["decay_n"] < 1:
            reasons.append("no qualifying note to measure the 2-8 kHz decay")
        elif abs(metrics["decay_2_8k_dbs"] - decay_ref) > 35.0:
            reasons.append(f"2-8 kHz decay {metrics['decay_2_8k_dbs']:.1f} dB/s is more than "
                           f"35 dB/s from the class reference {decay_ref:.1f} dB/s")
    return reasons


def _exact_text(value: Any) -> str:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_exact_text(v) for v in value) + "]"
    if isinstance(value, Mapping):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _compact_bins(bins: Any) -> str:
    ordered = sorted({int(k) for k in (bins or [])})
    if not ordered:
        return ""
    runs: list[str] = []
    start = prev = ordered[0]
    for k in ordered[1:]:
        if k == prev + 1:
            prev = k
            continue
        runs.append(str(start) if start == prev else f"{start}..{prev}")
        start = prev = k
    runs.append(str(start) if start == prev else f"{start}..{prev}")
    return ",".join(runs)


def _exact_sequence(values: Any) -> str:
    items = list(values or [])
    if len(items) > 8 and all(item == items[0] for item in items):
        return f"[{_exact_text(items[0])} x {len(items)}]"
    return "[" + ", ".join(_exact_text(v) for v in items) + "]"


def _event_extras(warning: Mapping[str, Any]) -> list[str]:
    extras: list[str] = []
    bins = warning.get("observed_bins") or []
    if bins:
        extras.append("bins=" + _compact_bins(bins))
    inferred = warning.get("inferred_bins") or []
    if inferred:
        extras.append("inferred_bins=" + _compact_bins(inferred))
    measured = warning.get("measured_bins") or []
    if measured:
        extras.append("measured_bins=" + _compact_bins(measured))
    value = warning.get("observed_value")
    if value is not None:
        unit = warning.get("observed_unit") or ""
        extras.append(f"observed={_exact_text(value)}{unit}")
    bin_values = warning.get("observed_bin_values") or []
    if bin_values:
        extras.append("observed_bin_values=" + _exact_sequence(bin_values))
    applicable = warning.get("applicable_range")
    if isinstance(applicable, Mapping):
        low = applicable.get("low")
        high = applicable.get("high")
        unit = applicable.get("unit") or ""
        range_bits = []
        if applicable.get("description"):
            range_bits.append(str(applicable.get("description")))
        if low is not None or high is not None:
            range_bits.append(f"low={low!r} high={high!r}")
        if unit:
            range_bits.append(f"unit={unit}")
        if range_bits:
            extras.append("applicable_range=(" + "; ".join(range_bits) + ")")
    details = warning.get("details") or []
    if isinstance(details, Mapping):
        detail_map = {str(k): details[k] for k in sorted(details)}
    else:
        detail_map = {}
        for pair in details:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                detail_map[str(pair[0])] = pair[1]
    if detail_map:
        extras.append("details=" + json.dumps(
            detail_map, sort_keys=True, separators=(",", ":"), default=str))
    return extras


def format_warning(warning: Mapping[str, Any]) -> str:
    """Preserved raw-event formatter (kept for external callers)."""
    stage = warning.get("stage", "outcome")
    code = warning.get("code", "warning")
    consequence = warning.get("consequence") or code
    extras = _event_extras(warning)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return f"WARNING [{stage}/{code}]: {consequence}{suffix}"


def format_actionable_warning(item: Any) -> str:
    """One concise user-facing warning per distinct issue."""
    return f"WARNING [{item.issue}]: {item.message}"


def format_diagnostic_event(diagnostic: Any, warning: Mapping[str, Any]) -> str:
    consequence = warning.get("consequence") or diagnostic.message
    extras = _event_extras(warning)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return (
        f"DIAGNOSTIC [{diagnostic.category}] "
        f"[{diagnostic.stage}/{diagnostic.code}]: {consequence}{suffix}"
    )


def format_cause_event(event: Mapping[str, Any]) -> str:
    code = event.get("code", "warning")
    stage = event.get("stage", "outcome")
    consequence = event.get("consequence") or code
    extras = _event_extras(event)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return f"cause [{stage}/{code}]: {consequence}{suffix}"


def _print_verbose(result: Any, classification: Any, *, stream: TextIO) -> None:
    trace = result.trace
    print("decision trace (--verbose):", file=stream)
    print(f"  schema: {trace.get('schema')} v{trace.get('schema_version')}", file=stream)
    print(
        f"  result: legacy_status={result.status} exit={result.exit_code} "
        f"warnings={classification.warning_count} "
        f"diagnostics={classification.diagnostic_count}",
        file=stream,
    )
    identities = trace.get("identities") or {}
    if identities:
        print(f"  model: {identities.get('nam_name')} sha256={identities.get('nam_sha256')}",
              file=stream)
        print(f"  identities: di={identities.get('di_sha256')} "
              f"probe={identities.get('probe_sha256')} "
              f"renderer={identities.get('renderer_sha256')}", file=stream)
    route = trace.get("route")
    if isinstance(route, dict):
        decision = route.get("decision") or {}
        print(f"  route: {decision.get('route')} requested={decision.get('requested')} "
              f"codes={decision.get('codes')}", file=stream)
    elif isinstance(route, str):
        print(f"  route: {route}", file=stream)
    op = trace.get("operating_point") or {}
    decision = op.get("decision") if isinstance(op, dict) else None
    if isinstance(decision, dict):
        print(f"  operating point: E={decision.get('E')} "
              f"written_gain={decision.get('written_gain')} ds={decision.get('ds')} "
              f"definition={decision.get('definition')} tier={decision.get('tier')}",
              file=stream)
        print(f"  selection support: valid={decision.get('valid_bins')} "
              f"refused/partial={decision.get('invalid_bins')}", file=stream)
    measurement = trace.get("measurement") or {}
    if isinstance(measurement, dict) and measurement:
        print(f"  measurement protocol: {measurement.get('protocol_digest')} "
              f"observed_bins={measurement.get('valid_bins')} "
              f"unmeasured_bins={measurement.get('unmeasured_bins')}", file=stream)
        print(f"  measurement retry: attempted={measurement.get('retry_attempted')} "
              f"applied={measurement.get('retry_applied')}", file=stream)
        print(f"  target spectrum sha256: {measurement.get('target_spectrum_sha256')}",
              file=stream)
        print(f"  hf ratio: {measurement.get('hf_ratio_db')} "
              f"reason={measurement.get('hf_reason')}", file=stream)
    drive = trace.get("drive") or {}
    if isinstance(drive, dict) and drive:
        print(f"  drive measured_bins={drive.get('measured_bins')} "
              f"inferred_bins={drive.get('inferred_bins')} methods={drive.get('bin_methods')}",
              file=stream)
        print(f"  drive requested_sha256={drive.get('requested_sha256')} "
              f"decoded_sha256={drive.get('decoded_sha256')} "
              f"block_sha256={drive.get('block_sha256')}", file=stream)
    prediction = trace.get("prediction") or {}
    if isinstance(prediction, dict) and prediction:
        prediction_result = prediction.get("result") or {}
        residual_max = (prediction_result.get("residual_max_abs_db")
                        if isinstance(prediction_result, dict) else None)
        residual_rms = (prediction_result.get("residual_rms_db")
                        if isinstance(prediction_result, dict) else None)
        residual_worst = (prediction_result.get("residual_worst_bin")
                          if isinstance(prediction_result, dict) else None)
        print(f"  prediction evaluation_kind={prediction.get('evaluation_kind')} "
              f"unvalidated_for_f={prediction.get('unvalidated_for_f')} "
              f"regions={prediction.get('unvalidated_regions')}", file=stream)
        # Keep exact residual evidence in verbose even when no residual warning
        # event was emitted.
        print(f"  prediction residual_max_abs_db={_exact_text(residual_max)} "
              f"residual_rms_db={_exact_text(residual_rms)} "
              f"residual_worst_bin={_exact_text(residual_worst)}", file=stream)
    result_section = trace.get("result") or {}
    if isinstance(result_section, dict) and result_section:
        print(f"  result: route={result_section.get('route')} "
              f"E={result_section.get('effective_gain')} "
              f"rig_sha256={result_section.get('rig_sha256')}", file=stream)
        print(f"  requested_controls={json.dumps(result_section.get('requested_controls'), sort_keys=True)}",
              file=stream)
        print(f"  applied_controls={json.dumps(result_section.get('applied_controls'), sort_keys=True)}",
              file=stream)

    # Every original warning event is exposed exactly once: diagnostics as
    # diagnostics, actionable events as causes of the concise warnings printed
    # once on stderr.  Never repeat the concise warning lines in stdout.
    print(f"  actionable warning causes ({classification.warning_count}):", file=stream)
    if not classification.actionable:
        print("    none", file=stream)
    for item in classification.actionable:
        print(
            f"    warning [{item.issue}] codes={list(item.codes)} "
            f"event_indices={list(item.event_indices)}",
            file=stream,
        )
        for index in item.event_indices:
            event = classification.events[index].event
            print("      " + format_cause_event(event), file=stream)
    print(f"  diagnostics ({classification.diagnostic_count}):", file=stream)
    if not classification.diagnostics:
        print("    none", file=stream)
    for diagnostic in classification.diagnostics:
        event = classification.events[diagnostic.event_index].event
        print("    " + format_diagnostic_event(diagnostic, event), file=stream)
    if trace.get("terminal_reason"):
        print(f"  terminal_reason: {json.dumps(trace['terminal_reason'], sort_keys=True)}",
              file=stream)


# --------------------------------------------------------------------------- conversion trace projection
def refusal_category(code: str, stage: str) -> str:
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


def guard_ownership(stopped: Mapping[str, Any] | None = None) -> dict[str, Any]:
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
            "owner": ("nam2krig.conversion.operating_point._screen_law; "
                      "nam2krig.conversion.operating_point.delivery_refusal_reason"),
            "note": ("B _screen_law runs before neutral/components and C prediction; D repeats "
                     "the delivery policy on the same law values. Both use the same codes; "
                     "the first stop is B for a selected operating point."),
        },
        "neutral_knees": {
            "owner": "nam2krig.conversion.predictor.predict_knees_v2 at the selected physical route/E",
            "on_unavailable": ("refuse neutral_knees_unavailable; C boundary estimates never "
                               "supply missing neutral data and no neutral curve is invented"),
        },
        "neutral_base": {
            "owner": "nam2krig.conversion.predictor.predict_base_v2 at the selected physical route/E",
            "on_unavailable": ("refuse neutral_base_unavailable; C boundary estimates never "
                               "supply missing neutral data"),
        },
        "prediction": {"owner": "nam2krig.conversion.predictor.predict_delta"},
        "composition_protection": {"owner": "nam2krig.conversion.record.compose"},
        "stopped": dict(stopped) if stopped else None,
    }
    return ownership


def collect_contract_warnings(*contracts: Any) -> tuple[contracts_mod.Warning, ...]:
    out: list[contracts_mod.Warning] = []
    for contract in contracts:
        if contract is None:
            continue
        out.extend(getattr(contract, "warnings", ()) or ())
    contracts_mod.validate_warnings_in_order(out)
    return tuple(out)


def safe_contract_dict(contract: Any) -> dict[str, Any] | None:
    if contract is None:
        return None
    try:
        return _jsonable(contracts_mod.to_dict(contract))
    except (AttributeError, TypeError, ValueError):
        if hasattr(contract, "to_dict"):
            return _jsonable(contract.to_dict())
        return None


def array_sha(values: Sequence[float]) -> str:
    return contracts_mod.sha256_compact_json(values)


def component_trace(pred: Any) -> dict[str, Any]:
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
        "sha256": (None if pred.values is None else array_sha(
            tuple(float(v) for v in pred.values))),
    }
    return out


def op_warnings(decision: Any) -> tuple[contracts_mod.Warning, ...]:
    valid = tuple(int(k) for k in decision.valid_bins)
    invalid = tuple(int(k) for k in decision.invalid_bins)
    out: list[contracts_mod.Warning] = []
    for warning in decision.warnings:
        out.append(ca.warning_to_contract(
            warning, stage="operating_point",
            measured_bins=valid, inferred_bins=invalid))
    contracts_mod.validate_warnings_in_order(out)
    return tuple(out)


def drive_refusal_warnings(drive: Any) -> tuple[contracts_mod.Warning, ...]:
    measured = tuple(int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask) if flag)
    inferred = tuple(int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask) if flag)
    return tuple(ca.warning_to_contract(
        w, stage="decoded_drive", measured_bins=measured, inferred_bins=inferred)
        for w in drive.warnings)


def missing_neutral_warning(code: str, component_reason: str | None,
                             component: str, route: str, E: int,
                             other_missing: bool, other_reason: str | None) -> contracts_mod.Warning:
    details = [("component", component), ("route", route), ("E", str(E)),
               ("component_reason", str(component_reason))]
    if other_missing:
        details.append(("other_component_status", f"unavailable:{other_reason}"))
    warning = contracts_mod.Warning(
        code=code,
        stage=("decoded_drive" if component == "knees" else "predicted_response"),
        applicable_range=contracts_mod.ApplicableRange(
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


# --------------------------------------------------------------------------- public result and terminal outcomes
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


def set_terminal(trace: dict[str, Any], *, code: str, stage: str, reason: str,
                  category: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    refusal = {
        "status": "refused",
        "code": code,
        "stage": stage,
        "category": category,
        "reason": reason,
        "details": _io_jsonable(dict(details or {})),
    }
    trace["refusal"] = refusal
    trace["terminal_reason"] = {"code": code, "stage": stage, "reason": reason,
                                "category": category}
    return refusal


def write_failure_report(report_path: Path | None,
                          trace: dict[str, Any]) -> Path | None:
    """Write failure diagnostics without replacing an existing report pair."""
    if report_path is None:
        return None
    report = Path(report_path)
    if report.exists() or report.is_symlink():
        trace["preserved_report_path"] = str(report)
        return None
    try:
        _io_write_json_atomic(report, trace)
    except OSError as exc:
        trace["report_write_error"] = str(exc)
        return None
    return report


def finish_refused(
    trace: dict[str, Any], *, code: str, stage: str, reason: str, category: str,
    warnings: Sequence[Any], route: str | None, report_path: Path | None,
    rig_path: str | None, observed_value: float | None = None,
    observed_unit: str | None = None, observed_bins: Sequence[int] = (),
    applicable_range: contracts_mod.ApplicableRange | None = None,
    details: Mapping[str, Any] | None = None,
) -> Any:
    warnings_a = tuple(coerce_warning(w) for w in warnings)
    contracts_mod.validate_warnings_in_order(warnings_a)
    stage_a = stage if stage in contracts_mod.STAGES else {
        "route": "route", "observations": "observations",
        "operating_point": "operating_point", "decoded_drive": "decoded_drive",
        "predicted_response": "predicted_response",
    }.get(stage, "outcome")
    safe_code = code if all(c.islower() or c.isdigit() or c == "_" for c in code) else \
        "conversion_refused"
    refusal_reason = contracts_mod.RefusalReason(
        code=safe_code,
        stage=stage_a,
        reason=reason or safe_code,
        observed_value=(None if observed_value is None else float(observed_value)),
        observed_unit=observed_unit,
        observed_bins=tuple(sorted(set(int(k) for k in observed_bins))),
        applicable_range=applicable_range,
    )
    outcome = contracts_mod.OutcomeContract(
        status="refused",
        warnings=warnings_a,
        refusal=refusal_reason,
        route=route if route in contracts_mod.ROUTE_CONTROLS else None,
        output_path=None,
        output_sha256=None,
        verification_ok=False,
        reason=reason,
    )
    outcome.validate()
    refusal = set_terminal(trace, code=safe_code, stage=stage_a, reason=reason,
                            category=category, details=details)
    existing_guards = trace.get("guards")
    existing_stopped = (existing_guards.get("stopped")
                        if isinstance(existing_guards, Mapping) else None)
    stopped = dict(existing_stopped or {})
    stopped["stage"] = stopped.get("stage", stage_a)
    stopped["code"] = safe_code
    stopped["category"] = category
    trace["guards"] = guard_ownership(stopped)
    trace.update({
        "status": "refused",
        "outcome": safe_contract_dict(outcome),
        "warnings": [warning_to_dict(w) for w in warnings_a],
        "warning_count": len(warnings_a),
        "output": None,
        "result": None,
    })
    trace.setdefault("contracts", {})["outcome"] = safe_contract_dict(outcome)
    written_report = write_failure_report(report_path, trace)
    return BuildResult(
        status="refused",
        exit_code=2,
        trace=trace,
        outcome=safe_contract_dict(outcome),
        warnings=tuple(warning_to_dict(w) for w in warnings_a),
        refusal=refusal,
        error=None,
        rig_path=None,
        report_path=(str(written_report) if written_report is not None else None),
        rig_sha256=None,
    )


def finish_composition_refusal(
    trace: dict[str, Any], exc: CompositionRefusal, *, route: str | None,
    warnings: Sequence[Any] = (), report_path: Path | None = None,
) -> Any:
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
    contracts_mod.validate_warnings_in_order(ordered)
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
    category = refusal_category(code, stage_a)
    refusal_block = {
        "status": "refused",
        "code": code,
        "stage": stage_a,
        "internal_stage": stage,
        "category": category,
        "reason": exc.detail,
        "cause": exc.cause,
        "details": _io_jsonable(dict(exc.details)),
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
    trace["guards"] = guard_ownership(stopped)
    if route in contracts_mod.ROUTE_CONTROLS:
        trace["route_name"] = route
    # Build the frozen refused outcome when the code/stage can be represented.
    safe_code = code if all(c.islower() or c.isdigit() or c == "_" for c in code) else \
        "conversion_refused"
    stage_for_contract = stage_a if stage_a in contracts_mod.STAGES else "outcome"
    try:
        refusal_reason = contracts_mod.RefusalReason(
            code=safe_code,
            stage=stage_for_contract,
            reason=exc.detail or safe_code,
            observed_bins=tuple(sorted(set(
                int(k) for k in (exc.details.get("observed_bins") or ())
                if isinstance(k, int) and 0 <= k < BIN_COUNT))),
        )
        outcome = contracts_mod.OutcomeContract(
            status="refused",
            warnings=ordered,
            refusal=refusal_reason,
            route=route if route in contracts_mod.ROUTE_CONTROLS else None,
            output_path=None,
            output_sha256=None,
            verification_ok=False,
            reason=exc.detail,
        )
        outcome.validate()
        outcome_dict = safe_contract_dict(outcome)
    except (contracts_mod.ContractError, ValueError, TypeError):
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
    written_report = write_failure_report(report_path, trace)
    return BuildResult(
        status="refused",
        exit_code=2,
        trace=trace,
        outcome=outcome_dict,
        warnings=tuple(warning_to_dict(w) for w in ordered),
        refusal=_io_jsonable(refusal_block),
        error=None,
        rig_path=None,
        report_path=(str(written_report) if written_report is not None else None),
        rig_sha256=None,
    )


def finish_error(trace: dict[str, Any], *, code: str, stage: str, reason: str,
                  route: str | None, report_path: Path | None,
                  cause: str | None = None) -> Any:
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
    trace["guards"] = guard_ownership(stopped)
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
    written_report = write_failure_report(report_path, trace)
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

# --------------------------------------------------------------------------- stage trace projections
def record_drive_trace(trace: dict[str, Any], drive: Any, knees_values: Sequence[float]) -> None:
    trace["drive"] = {
        "decision": _io_jsonable(drive.to_dict()),
        "measured_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask) if flag],
        "inferred_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask) if flag],
        "measured_mask": [bool(v) for v in drive.measured_mask],
        "inferred_mask": [bool(v) for v in drive.inferred_mask],
        "bin_methods": (None if drive.bin_methods is None else list(drive.bin_methods)),
        "proposal": bool(drive.proposal),
        "validation_status": drive.validation_status,
        "neutral_knees_sha256": contracts_mod.sha256_compact_json(
            tuple(float(v) for v in knees_values)),
    }


def record_drive_encode_trace(trace: dict[str, Any], drive: Any, *,
                              requested_drive: Sequence[float],
                              decoded_drive: Sequence[float],
                              block_sha: str, quant_rms: float,
                              max_err: float) -> None:
    trace["drive"].update({
        "requested_sha256": contracts_mod.sha256_compact_json(requested_drive),
        "decoded_sha256": contracts_mod.sha256_compact_json(decoded_drive),
        "block_sha256": block_sha,
        "quant_rms_db_vs_request": quant_rms,
        "max_request_decode_error_db": max_err,
        "requested_drive_db": [float(v) for v in requested_drive],
        "decoded_drive_db": [float(v) for v in decoded_drive],
        "measured_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.measured_mask) if flag],
        "inferred_bins": [int(k) for k, flag in zip(KNEE_BINS, drive.inferred_mask) if flag],
    })


def record_prediction_trace(trace: dict[str, Any], pred: Any, pred_request: Any, *,
                            requested_drive: Sequence[float],
                            decoded_drive: Sequence[float]) -> None:
    trace["prediction"] = {
        "result": _io_jsonable(pred.as_dict(include_arrays=True)),
        "requested_drive_preserved": bool(
            pred.requested_drive_db == pred_request.requested_drive_db == requested_drive),
        "decoded_drive_preserved": bool(
            pred.decoded_drive_db == pred_request.decoded_drive_db == decoded_drive),
    }


def record_prediction_contract_trace(trace: dict[str, Any], *,
                                     pred: Any, pred_contract: Any,
                                     neutral_base: Sequence[float],
                                     obs_set: Any, obs_contract: Any,
                                     predictor_asset: Any, di_sha: str,
                                     probe_sha: str, renderer_sha: str,
                                     nam_sha: str) -> None:
    trace["contracts"]["predicted_response"] = safe_contract_dict(pred_contract)
    trace["protocols"] = {
        "measurement_protocol_digest": obs_contract.protocol_digest,
        "original_measurement_protocol_digest": obs_set.original_protocol_digest,
        "retry_protocol_digests": list(obs_contract.retry_protocol_digests),
        "predictor_protocol_sha256": predictor_asset.protocol.sha256,
        "predictor_protocol_version": predictor_asset.protocol.version,
        "predictor_stimulus_sha256": predictor_asset.protocol.stimulus_sha256,
        "contract_version": contracts_mod.CONTRACT_VERSION,
        "stimulus_di_sha256": di_sha,
        "probe_sha256": probe_sha,
        "renderer_sha256": renderer_sha,
        "model_sha256": nam_sha,
    }
    trace["prediction"]["contract"] = safe_contract_dict(pred_contract)
    trace["prediction"]["neutral_base_sha256"] = contracts_mod.sha256_compact_json(neutral_base)
    trace["prediction"]["evaluation_kind"] = pred.evaluation_kind
    trace["prediction"]["unvalidated_for_f"] = bool(pred.unvalidated_for_f)
    trace["prediction"]["unvalidated_regions"] = list(pred.unvalidated_regions)


def project_composition_success(trace: dict[str, Any], outcome: Any, *,
                                out: Any, report_path: Any, route: str,
                                effective_gain: int) -> tuple[Any, str, tuple[Any, ...]]:
    outcome_dict = outcome.to_dict()
    outcome_dict["rig_path"] = str(out)
    outcome_dict["report_path"] = str(report_path) if report_path is not None else None
    outcome_contract = outcome.outcome_contract()
    protections_contract = outcome.protections_contract()
    outcome_contract = contracts_mod.OutcomeContract(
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
        "outcome": safe_contract_dict(outcome_contract),
        "contracts": {
            **trace.get("contracts", {}),
            "protections": safe_contract_dict(protections_contract),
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
            "report_path": str(report_path) if report_path is not None else None,
            "pre_o1_rig_sha256": outcome.pre_o1_rig_sha256,
            "bank_sha256": dict(outcome.bank_sha256),
        },
        "guards": guard_ownership(),
        "runtime_verification_scope": outcome.runtime_verification_scope,
    })
    trace["contracts"]["outcome"] = safe_contract_dict(outcome_contract)
    trace["result"] = {
        "route": route,
        "effective_gain": int(effective_gain),
        "requested_controls": dict(outcome.requested_controls),
        "applied_controls": dict(outcome.applied_controls),
        "operations_applied": list(outcome.operations_applied),
        "transform_counts": dict(outcome.transform_counts),
        "cabinet": dict(outcome.cabinet),
        "rig_sha256": outcome.rig_sha256,
        "rig_bytes": outcome.rig_bytes,
        "warnings": [warning_to_dict(w) for w in warnings_tuple],
    }
    return outcome_contract, status, warnings_tuple
