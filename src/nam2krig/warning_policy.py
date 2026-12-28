#!/usr/bin/env python3
"""Pure warning-presentation policy for the private single-cell converter.

This module does not change the frozen 93A/93B/93C/93D warning records, result
status, exit code, report schema or publication behavior.  It derives a
separate user-facing presentation from structured warning codes and fields:

* routine diagnostics stay in the machine record and verbose output but do not
  become a default warning banner or count as user-facing warnings;
* actionable issues are retained (one concise warning per distinct issue);
* overlapping partial-knee / unresolved-onset / inferred-drive notices are
  consolidated into one concise message while every original code, value,
  threshold and consequence stays intact in the structured record;
* unknown or unverifiable codes remain visible by default.

The only public classification entry point is :func:`classify_warnings`.  It is
pure and deterministic: it performs no I/O and never reads a model name,
source hash, offline G3 score, watch result or listening data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
        for key, target, tol in (("ds", req_ds, 1e-6),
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
                text += " with requested controls preserved" if str(preserved).lower() == "true" \
                    else " without a preserved-controls flag"
            parts.append(text)
        else:
            parts.append(str(event.get("consequence") or "unsupported-domain boundary estimate"))
    base = parts[0] if len(parts) == 1 else "; ".join(_unique_text(parts))
    return (
        f"{base}. Treat this as an unvalidated boundary estimate to validate; "
        "requested controls are preserved and final safety is not established "
        "without emulator evidence."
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
            "amp_volume", "rig_volume", "route_controls", "unit_1408_0",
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
