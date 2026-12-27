#!/usr/bin/env python3
"""Source observation contract for the single-cell path (Task 93B).

This stage owns the boundary between acquired NAM data and operating-point /
drive decisions.  It:

* keeps the 44.1 kHz Kemper bin grid ``k * 44100 / 512`` Hz and the 48 kHz
  native NAM rate explicit, rejecting inconsistent rates;
* validates and preserves all forty source coordinates ``k = 2..41`` including
  each point's status, validity, reason, quality flags and stimulus digest;
* applies the existing *bounded* reason-specific retries (Task 89M) through an
  injectable seam at most once per source: one frozen retry protocol per
  eligible reason (``window_not_settled -> EXT``, ``floor_limited -> M2A``),
  three independent repeats, frozen gates, no looping, no other reason and no
  substitute measurement.  Originally valid points are never modified;
* returns typed immutable records and stable ordered warnings.  Failed or
  skipped retries leave the original observations and reasons visible.

The module never reads a stock rig/selection, never renders voluntarily (the
default retry callable does the native work only when invoked by a caller that
supplies the retry arguments), and never invents a knee or substitutes 220 Hz.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from collections.abc import Callable

from ..dense_types import (
    BINARY_RATE_HZ,
    BIN_HZ,
    KNEE_BINS as _DT_KNEE_BINS,
    KNEE_COUNT,
    NAM_RATE_HZ,
    VALID_KNEE_STATUSES,
    DenseIntegrityError,
    DenseMeasurement,
    KneePoint,
)
from ..stage_contracts import StageWarning, jsonable

NATIVE_RATE_HZ = int(NAM_RATE_HZ)          # 48000
KEMPER_RATE_HZ = int(BINARY_RATE_HZ)       # 44100
KNEE_BINS: tuple[int, ...] = tuple(_DT_KNEE_BINS)
KNEE_HZ: dict[int, float] = {int(k): float(k * BIN_HZ) for k in KNEE_BINS}

#: The only frozen bounded retry policy (Task 89M).  One pass, one protocol
#: per eligible original invalid reason, three repeats, frozen gates.
BOUNDED_RETRY_POLICY: dict[str, Any] = {
    "schema": "nam2krig.single-cell.bounded-retries/1",
    "max_passes_per_source": 1,
    "protocols_per_bin": 1,
    "repeat_count": 3,
    "eligible_reasons": {
        "floor_limited": "M2A",
        "window_not_settled": "EXT",
    },
    "loop_until_pass": False,
    "cross_bin_interpolation": False,
}

#: Reasons that describe an unresolved/ambiguous breakup onset.  They stay
#: visible as unmeasured evidence; neither the selector nor drive inference
#: reclassifies them as measured knees.
UNRESOLVED_ONSET_REASONS: frozenset[str] = frozenset({
    "multiple_knee_slope_crossings",
    "ambiguous_crossing",
    "unreliable_crossing",
    "non_down_crossing",
})


class SourceObservationError(DenseIntegrityError):
    """Malformed source observations, rate/grid mismatch or contradictory data."""


@dataclass(frozen=True, kw_only=True)
class ObservationRecord:
    """One validated source coordinate (k=2..41) with full provenance."""

    k: int
    hz: float
    status: str
    knee_dbfs: float | None
    valid: bool
    reason: str | None = None
    quality_flags: tuple[str, ...] = ()
    stimulus_digest: str | None = None
    retry_protocol: str | None = None
    retry_selected: bool = False
    origin: str = "measured"
    attempted: bool | None = None

    def __post_init__(self) -> None:
        # Attempt evidence is independent of whether the resulting knee is
        # valid.  A skipped probe is explicitly unattempted; all other records
        # in this path represent an acquisition attempt.
        if self.attempted is None:
            object.__setattr__(self, "attempted", self.status != "skipped")
        if not isinstance(self.attempted, bool):
            raise SourceObservationError("attempted must be a boolean")
        if self.status == "skipped":
            if self.attempted or self.knee_dbfs is not None or self.valid:
                raise SourceObservationError(
                    "skipped probe must be unattempted, invalid and valueless")
        elif not self.attempted:
            raise SourceObservationError(
                "unattempted probe must use status='skipped'")

    @property
    def ok(self) -> bool:
        return (
            bool(self.valid)
            and self.status in VALID_KNEE_STATUSES
            and self.knee_dbfs is not None
            and isinstance(self.knee_dbfs, (int, float))
            and not isinstance(self.knee_dbfs, bool)
            and math.isfinite(float(self.knee_dbfs))
        )

    def to_source_knee(self):
        from ..dense_selector import SourceKnee

        return SourceKnee(
            k=int(self.k),
            hz=float(self.hz),
            status=str(self.status),
            knee_dbfs=None if self.knee_dbfs is None else float(self.knee_dbfs),
            valid=bool(self.ok),
            reason=self.reason,
        )

    def to_knee_point(self) -> KneePoint:
        return KneePoint(
            k=int(self.k),
            hz=float(self.hz),
            status=str(self.status),
            knee_dbfs=None if self.knee_dbfs is None else float(self.knee_dbfs),
            reason=self.reason,
            quality_flags=tuple(self.quality_flags),
            stimulus_digest=self.stimulus_digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": int(self.k),
            "hz": float(self.hz),
            "status": str(self.status),
            "knee_dbfs": None if self.knee_dbfs is None else float(self.knee_dbfs),
            "valid": bool(self.valid),
            "reason": self.reason,
            "quality_flags": list(self.quality_flags),
            "stimulus_digest": self.stimulus_digest,
            "retry_protocol": self.retry_protocol,
            "retry_selected": bool(self.retry_selected),
            "origin": str(self.origin),
            "attempted": bool(self.attempted),
        }


@dataclass(frozen=True, kw_only=True)
class RetrySummary:
    """Bounded retry outcome; always records what happened without hiding it."""

    attempted: bool = False
    applied: bool = False
    skipped_reason: str | None = None
    failure_reason: str | None = None
    attempts: int = 0
    max_attempts: int = 1
    protocols: tuple[str, ...] = ()
    repeat_count: int = 3
    recovered_bins: tuple[int, ...] = ()
    original_invalid_bins: tuple[dict[str, Any], ...] = ()
    rejected_bins: tuple[int, ...] = ()
    report: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": bool(self.attempted),
            "applied": bool(self.applied),
            "skipped_reason": self.skipped_reason,
            "failure_reason": self.failure_reason,
            "attempts": int(self.attempts),
            "max_attempts": int(self.max_attempts),
            "protocols": list(self.protocols),
            "repeat_count": int(self.repeat_count),
            "recovered_bins": [int(k) for k in self.recovered_bins],
            "original_invalid_bins": jsonable(list(self.original_invalid_bins)),
            "rejected_bins": [int(k) for k in self.rejected_bins],
            "report": jsonable(dict(self.report)),
        }


@dataclass(frozen=True, kw_only=True)
class SourceObservationSet:
    """Validated effective 40-point observations plus original evidence."""

    points: tuple[ObservationRecord, ...]
    original_points: tuple[ObservationRecord, ...]
    native_rate_hz: int
    kemper_rate_hz: int
    bin_hz: float
    knee_bins: tuple[int, ...]
    protocol_digest: str
    original_protocol_digest: str
    source_digest: str
    core_digest: str
    retries: RetrySummary
    warnings: tuple[StageWarning, ...] = ()
    cache_provenance: Mapping[str, Any] = field(default_factory=dict)

    @property
    def effective_mask(self) -> tuple[bool, ...]:
        """Usable/valid measurements (the legacy measured-mask meaning)."""
        return tuple(bool(p.ok) for p in self.points)

    @property
    def attempted_mask(self) -> tuple[bool, ...]:
        """Whether each source probe was attempted, independent of validity."""
        return tuple(bool(p.attempted) for p in self.points)

    @property
    def measured_mask(self) -> tuple[bool, ...]:
        """Attempt evidence for the 93A contract, not drive usability."""
        return self.attempted_mask

    @property
    def valid_bins(self) -> tuple[int, ...]:
        return tuple(int(p.k) for p in self.points if p.ok)

    @property
    def invalid_bins(self) -> tuple[int, ...]:
        return tuple(int(p.k) for p in self.points if not p.ok)

    @property
    def invalid_reasons(self) -> tuple[tuple[int, str], ...]:
        out: list[tuple[int, str]] = []
        for point in self.points:
            if not point.ok:
                out.append((int(point.k),
                            str(point.reason or point.status or "invalid_source_knee")))
        return tuple(out)

    @property
    def unresolved_onset_bins(self) -> tuple[int, ...]:
        return tuple(
            int(p.k) for p in self.points
            if not p.ok and str(p.reason or "") in UNRESOLVED_ONSET_REASONS)

    def source_knees(self):
        return tuple(p.to_source_knee() for p in self.points)

    def to_knee_points(self) -> tuple[KneePoint, ...]:
        return tuple(p.to_knee_point() for p in self.points)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "nam2krig.single-cell.source-observations/1",
            "native_rate_hz": int(self.native_rate_hz),
            "kemper_rate_hz": int(self.kemper_rate_hz),
            "bin_hz": float(self.bin_hz),
            "knee_bins": [int(k) for k in self.knee_bins],
            "protocol_digest": self.protocol_digest,
            "original_protocol_digest": self.original_protocol_digest,
            "source_digest": self.source_digest,
            "core_digest": self.core_digest,
            "knee_count": len(self.points),
            "valid_bins": list(self.valid_bins),
            "attempted_mask": list(self.attempted_mask),
            "invalid_bins": list(self.invalid_bins),
            "invalid_reasons": [[int(k), reason] for k, reason in self.invalid_reasons],
            "unresolved_onset_bins": list(self.unresolved_onset_bins),
            "points": [p.to_dict() for p in self.points],
            "original_points": [p.to_dict() for p in self.original_points],
            "retries": self.retries.to_dict(),
            "warnings": [w.to_dict() for w in self.warnings],
            "cache_provenance": jsonable(dict(self.cache_provenance)),
            "retry_policy": jsonable(dict(BOUNDED_RETRY_POLICY)),
        }


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _validate_digest(value: Any, label: str, *, allow_empty: bool = True) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SourceObservationError(f"{label} must be a string")
    if value == "":
        if allow_empty:
            return ""
        raise SourceObservationError(f"{label} is required")
    if len(value) == 64:
        try:
            int(value, 16)
        except ValueError as exc:
            raise SourceObservationError(f"{label} is not hexadecimal") from exc
        return value.lower()
    if allow_empty:
        return value
    raise SourceObservationError(f"{label} must be a 64-hex digest")


def _raw_get(raw: Any, name: str, default: Any = None) -> Any:
    if isinstance(raw, Mapping):
        return raw.get(name, default)
    return getattr(raw, name, default)


def validate_observation_records(
    points: Any,
    *,
    source_digest: str = "",
    core_digest: str = "",
    protocol_digest: str = "",
) -> tuple[ObservationRecord, ...]:
    """Validate one 40-coordinate observation set k=2..41 at the Kemper grid.

    Contradictory records (duplicate coordinates, wrong frequency, nonfinite
    values, an explicit validity flag conflicting with status/value, fewer or
    more than forty coordinates) raise :class:`SourceObservationError`.
    Invalid-but-consistent observations are preserved with their reasons.
    """
    if isinstance(points, (SourceObservationSet, DenseMeasurement)):
        raw_list = list(points.points)
    elif isinstance(points, (str, bytes, bytearray)):
        raise SourceObservationError("observation records must be a sequence")
    else:
        try:
            raw_list = list(points)
        except TypeError as exc:
            raise SourceObservationError("observation records must be a sequence") from exc

    by_k: dict[int, ObservationRecord] = {}
    for index, raw in enumerate(raw_list):
        k = _raw_get(raw, "k")
        if isinstance(k, bool) or not isinstance(k, int):
            raise SourceObservationError(f"record[{index}].k must be an integer")
        if k not in KNEE_HZ:
            raise SourceObservationError(f"record[{index}].k={k} outside 2..41")
        if k in by_k:
            raise SourceObservationError(
                f"contradictory_duplicate_observation: bin k={k} appears more than once")
        hz_raw = _raw_get(raw, "hz")
        if not _finite_number(hz_raw):
            raise SourceObservationError(f"record[{index}].hz must be finite")
        hz = float(hz_raw)
        if hz != KNEE_HZ[k]:
            raise SourceObservationError(
                f"wrong_source_knee_frequency: k={k} expected {KNEE_HZ[k]!r}, got {hz!r}")
        status_raw = _raw_get(raw, "status")
        if not isinstance(status_raw, str) or not status_raw:
            raise SourceObservationError(f"record[{index}].status must be a non-empty string")
        status = str(status_raw)
        knee_raw = _raw_get(raw, "knee_dbfs")
        if knee_raw is not None and not _finite_number(knee_raw):
            raise SourceObservationError(f"record[{index}].knee_dbfs must be finite or None")
        knee = None if knee_raw is None else float(knee_raw)
        reason = _raw_get(raw, "reason")
        if reason is not None and not isinstance(reason, str):
            raise SourceObservationError(f"record[{index}].reason must be a string or None")
        flags_raw = _raw_get(raw, "quality_flags", ()) or ()
        if isinstance(flags_raw, (str, bytes, bytearray)):
            raise SourceObservationError(f"record[{index}].quality_flags must be a sequence")
        try:
            flags = tuple(str(v) for v in flags_raw)
        except TypeError as exc:
            raise SourceObservationError(
                f"record[{index}].quality_flags must be a sequence") from exc
        if any(not isinstance(v, str) for v in flags_raw):
            raise SourceObservationError("quality_flags entries must be strings")
        stimulus = _raw_get(raw, "stimulus_digest")
        if stimulus is not None and not isinstance(stimulus, str):
            raise SourceObservationError("stimulus_digest must be a string or None")
        derived_ok = (
            status in VALID_KNEE_STATUSES
            and knee is not None
            and math.isfinite(knee)
        )
        explicit_valid = _raw_get(raw, "valid", None)
        if explicit_valid is not None and not isinstance(explicit_valid, bool):
            raise SourceObservationError(f"record[{index}].valid must be a boolean")
        if explicit_valid is not None and bool(explicit_valid) != bool(derived_ok):
            raise SourceObservationError(
                "contradictory_observation_validity: "
                f"k={k} explicit valid={explicit_valid} conflicts with status={status!r} "
                f"and knee_dbfs={knee!r}")
        valid = bool(derived_ok)
        if status in VALID_KNEE_STATUSES and knee is None:
            # Consistent shape with an explicit missing numeric value: keep it
            # visible as invalid rather than inventing a value.
            valid = False
            reason = reason or "missing_knee_value"
        origin_raw = _raw_get(raw, "origin", None)
        origin = str(origin_raw) if isinstance(origin_raw, str) and origin_raw else (
            "retry" if bool(_raw_get(raw, "retry_selected", False)) else "measured")
        retry_protocol = _raw_get(raw, "retry_protocol")
        if retry_protocol is not None and not isinstance(retry_protocol, str):
            raise SourceObservationError("retry_protocol must be a string or None")
        attempted = _raw_get(raw, "attempted", None)
        if attempted is None:
            attempted = status != "skipped"
        record = ObservationRecord(
            k=int(k),
            hz=float(KNEE_HZ[k]),
            status=status,
            knee_dbfs=knee,
            valid=valid,
            reason=reason,
            quality_flags=tuple(flags),
            stimulus_digest=stimulus,
            retry_protocol=retry_protocol,
            retry_selected=bool(_raw_get(raw, "retry_selected", False)),
            origin=origin,
            attempted=attempted,
        )
        by_k[int(k)] = record

    missing = [k for k in KNEE_BINS if k not in by_k]
    if missing:
        raise SourceObservationError(
            "incomplete_source_observations: missing k=" + ",".join(str(k) for k in missing))
    ordered = tuple(by_k[k] for k in KNEE_BINS)
    if len(ordered) != KNEE_COUNT:
        raise SourceObservationError("observation set must contain exactly 40 coordinates")
    return ordered


def _validate_rates(native_rate_hz: Any, output_rate_hz: Any) -> tuple[int, int]:
    if isinstance(native_rate_hz, bool) or not isinstance(native_rate_hz, int):
        raise SourceObservationError("native rate must be an integer")
    if isinstance(output_rate_hz, bool) or not isinstance(output_rate_hz, int):
        raise SourceObservationError("output rate must be an integer")
    if native_rate_hz != NATIVE_RATE_HZ:
        raise SourceObservationError(
            f"unsupported native NAM rate {native_rate_hz} Hz; dense knee protocol "
            f"requires {NATIVE_RATE_HZ} Hz")
    if output_rate_hz != KEMPER_RATE_HZ:
        raise SourceObservationError(
            f"unsupported output rate {output_rate_hz} Hz; Kemper grid requires "
            f"{KEMPER_RATE_HZ} Hz")
    return int(native_rate_hz), int(output_rate_hz)


def _measurement_attr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def _retry_failure_warning(failure_reason: str, invalid: Sequence[ObservationRecord],
                           report: Mapping[str, Any]) -> StageWarning:
    bins = tuple(int(p.k) for p in invalid)
    failed_bin = report.get("failed_bin")
    observed = f"{failure_reason}"
    if failed_bin is not None:
        observed += f"; failed bin k={failed_bin}"
    return StageWarning(
        code="measurement_retry_failed",
        stage="measurement",
        observed=observed,
        bins=bins,
        ranges_hz=((KNEE_HZ[bins[0]], KNEE_HZ[bins[-1]]),) if bins else (),
        applicable_range=f"k={bins[0]}..{bins[-1]}" if bins else "40 knee bins",
        action="retain the original invalid observations and do not retry again",
        consequence=(
            "A bounded reason-specific measurement retry did not pass the frozen gates; "
            "the affected breakup bins remain unmeasured and are not assumed clean."),
    )


def ensure_all_attempted(points: Sequence[ObservationRecord]) -> None:
    """Require the production path's 40 attempted source probes.

    Generic record/contract adapters may represent an explicitly skipped
    probe.  The live converter cannot silently relabel that as an attempt;
    reject it here instead of weakening the measurement invariant.
    """
    skipped = tuple(int(p.k) for p in points if not p.attempted)
    if skipped:
        raise SourceObservationError(
            "skipped source probe(s) " + ",".join(map(str, skipped)) +
            "; live conversion requires all 40 probes to be attempted")


def observe_source(
    measurement: Any,
    *,
    native_rate_hz: int = NATIVE_RATE_HZ,
    output_rate_hz: int = KEMPER_RATE_HZ,
    source_digest: str | None = None,
    core_digest: str | None = None,
    protocol_digest: str | None = None,
    retry_fn: Callable[..., Any] | None = None,
    retry_kwargs: Mapping[str, Any] | None = None,
    allow_retries: bool = True,
    cache_provenance: Mapping[str, Any] | None = None,
) -> SourceObservationSet:
    """Validate observations and optionally run the bounded retry stage once.

    ``retry_fn`` is a dependency-injection seam with the signature of
    :func:`nam2krig.dense_retries.apply_retries`; the default lazily imports
    that function and requires ``retry_kwargs``.  The retry callable is invoked
    at most once.  Only eligible original invalid reasons are retried; an
    ineligible reason skips retries for the whole source with zero calls,
    matching Task 89M.
    """
    native, output = _validate_rates(native_rate_hz, output_rate_hz)
    if isinstance(measurement, SourceObservationSet):
        original_protocol = measurement.original_protocol_digest
        src_digest = measurement.source_digest
        core = measurement.core_digest
        points = measurement.points
        provenance = dict(measurement.cache_provenance)
    else:
        original_protocol = protocol_digest or _measurement_attr(measurement, "protocol_digest", "") or ""
        src_digest = source_digest or _measurement_attr(measurement, "source_digest", "") or ""
        core = core_digest or _measurement_attr(measurement, "core_digest", "") or ""
        points = validate_observation_records(
            measurement, source_digest=src_digest, core_digest=core,
            protocol_digest=original_protocol)
        provenance = dict(_measurement_attr(measurement, "cache_provenance", {}) or {})
    if cache_provenance is not None:
        provenance.update(dict(cache_provenance))
    original_protocol = _validate_digest(original_protocol, "protocol_digest")
    src_digest = _validate_digest(src_digest, "source_digest")
    core = _validate_digest(core, "core_digest")

    ensure_all_attempted(points)
    invalid = [p for p in points if not p.ok]
    if not invalid:
        return SourceObservationSet(
            points=points, original_points=points, native_rate_hz=native,
            kemper_rate_hz=output, bin_hz=float(BIN_HZ), knee_bins=KNEE_BINS,
            protocol_digest=original_protocol, original_protocol_digest=original_protocol,
            source_digest=src_digest, core_digest=core,
            retries=RetrySummary(), warnings=(), cache_provenance=provenance)

    invalid_summary = tuple({
        "k": int(p.k), "hz": float(p.hz), "status": p.status,
        "reason": p.reason, "knee_dbfs": None if p.knee_dbfs is None else float(p.knee_dbfs),
    } for p in invalid)

    ineligible = [
        {"k": int(p.k), "status": p.status, "reason": p.reason}
        for p in invalid
        if (p.reason or "") not in BOUNDED_RETRY_POLICY["eligible_reasons"]
    ]
    if not allow_retries:
        retries = RetrySummary(
            attempted=False, applied=False, skipped_reason="retries_disabled",
            original_invalid_bins=invalid_summary,
            report={"ineligible_points": ineligible})
        return SourceObservationSet(
            points=points, original_points=points, native_rate_hz=native,
            kemper_rate_hz=output, bin_hz=float(BIN_HZ), knee_bins=KNEE_BINS,
            protocol_digest=original_protocol, original_protocol_digest=original_protocol,
            source_digest=src_digest, core_digest=core,
            retries=retries, warnings=(), cache_provenance=provenance)
    if ineligible:
        retries = RetrySummary(
            attempted=False, applied=False, skipped_reason="ineligible_reason",
            original_invalid_bins=invalid_summary,
            report={"ineligible_points": ineligible})
        return SourceObservationSet(
            points=points, original_points=points, native_rate_hz=native,
            kemper_rate_hz=output, bin_hz=float(BIN_HZ), knee_bins=KNEE_BINS,
            protocol_digest=original_protocol, original_protocol_digest=original_protocol,
            source_digest=src_digest, core_digest=core,
            retries=retries, warnings=(), cache_provenance=provenance)

    if retry_fn is None:
        if retry_kwargs is None:
            raise SourceObservationError(
                "retry_kwargs are required when the default bounded retry stage is used")
        from .. import dense_retries

        fn: Callable[..., Any] = dense_retries.apply_retries
        kwargs = dict(retry_kwargs)
        if "measurement" not in kwargs:
            kwargs["measurement"] = measurement
    else:
        fn = retry_fn
        kwargs = dict(retry_kwargs or {})

    # Exactly one bounded call.  Renderer/I/O errors propagate and are never
    # converted into a benign observation fallback.
    attempts = 1
    report_obj = fn(**kwargs)
    report = dict(getattr(report_obj, "report", {}) or {})
    attempted = bool(getattr(report_obj, "attempted", report.get("attempted", False)))
    applied = bool(getattr(report_obj, "applied", report.get("applied", False)))
    skipped = getattr(report_obj, "skipped_reason", report.get("skipped_reason"))
    failure = getattr(report_obj, "failure_reason", report.get("failure_reason"))
    effective = getattr(report_obj, "effective_measurement", None)
    report_bins = report.get("bins") if isinstance(report.get("bins"), Mapping) else {}
    recovered = tuple(sorted(int(k) for k in (report.get("recovered_bins") or ())))
    protocols = tuple(sorted({str((report_bins.get(str(k)) or {}).get("protocol_id"))
                              for k in recovered if (report_bins.get(str(k)) or {}).get("protocol_id")}))

    warnings: list[StageWarning] = []
    if applied and effective is None:
        raise SourceObservationError(
            "retry reported applied without an effective measurement")
    if applied and effective is not None:
        effective_points = validate_observation_records(
            effective, source_digest=src_digest, core_digest=core,
            protocol_digest=getattr(effective, "protocol_digest", "") or "")
        by_orig = {p.k: p for p in points}
        by_eff = {p.k: p for p in effective_points}
        if not recovered:
            recovered = tuple(sorted(
                int(k) for k in by_orig
                if not by_orig[k].ok and by_eff[k].ok))
        updated: list[ObservationRecord] = []
        for orig in points:
            eff = by_eff[orig.k]
            if orig.ok:
                if (eff.status != orig.status or eff.knee_dbfs != orig.knee_dbfs
                        or eff.reason != orig.reason):
                    raise SourceObservationError(
                        "retry_modified_previously_valid_observation: "
                        f"bin k={orig.k} changed from {orig.knee_dbfs!r} to {eff.knee_dbfs!r}")
                updated.append(orig)
                continue
            if not eff.ok:
                updated.append(orig)
                continue
            info = report_bins.get(str(orig.k)) or {}
            protocol = info.get("protocol_id") or None
            if protocol not in BOUNDED_RETRY_POLICY["eligible_reasons"].values():
                raise SourceObservationError(
                    f"retry_used_unapproved_protocol: k={orig.k} protocol={protocol!r}")
            updated.append(replace(
                eff, retry_protocol=str(protocol), retry_selected=True, origin="retry"))
        points = tuple(updated)
        eff_digest = _validate_digest(
            getattr(effective, "protocol_digest", "") or report.get("effective_protocol_digest", ""),
            "effective protocol_digest")
        if not eff_digest or eff_digest == original_protocol:
            raise SourceObservationError("retry effective protocol digest must be distinct")
        protocol_out = eff_digest
        retries = RetrySummary(
            attempted=attempted, applied=True, skipped_reason=None, failure_reason=None,
            attempts=attempts, protocols=protocols, repeat_count=3,
            recovered_bins=tuple(int(k) for k in recovered),
            original_invalid_bins=invalid_summary, report=report)
    else:
        protocol_out = original_protocol
        if failure:
            warnings.append(_retry_failure_warning(str(failure), invalid, report))
        retries = RetrySummary(
            attempted=attempted, applied=False, skipped_reason=skipped,
            failure_reason=failure, attempts=attempts,
            protocols=tuple(sorted({str((report_bins.get(str(k)) or {}).get("protocol_id"))
                                    for k in (report_bins or {})})),
            repeat_count=3, original_invalid_bins=invalid_summary,
            rejected_bins=tuple(int(k) for k in (report.get("reported_failed_bins") or ())
                                if isinstance(k, int)),
            report=report)

    return SourceObservationSet(
        points=points, original_points=validate_observation_records(
            measurement, source_digest=src_digest, core_digest=core,
            protocol_digest=original_protocol) if not isinstance(measurement, SourceObservationSet)
        else measurement.original_points,
        native_rate_hz=native, kemper_rate_hz=output, bin_hz=float(BIN_HZ),
        knee_bins=KNEE_BINS, protocol_digest=protocol_out,
        original_protocol_digest=original_protocol, source_digest=src_digest,
        core_digest=core, retries=retries, warnings=tuple(warnings),
        cache_provenance=provenance)


def observations_from_records(
    effective_points: Any,
    *,
    original_points: Any | None = None,
    native_rate_hz: int = NATIVE_RATE_HZ,
    output_rate_hz: int = KEMPER_RATE_HZ,
    source_digest: str = "",
    core_digest: str = "",
    protocol_digest: str = "",
    original_protocol_digest: str | None = None,
    retry_applied: bool = False,
    retry_attempted: bool = False,
    retry_protocols: Sequence[str] = (),
    retry_recovered_bins: Sequence[int] = (),
    retry_skipped_reason: str | None = None,
    retry_failure_reason: str | None = None,
    retry_report: Mapping[str, Any] | None = None,
    warnings: Sequence[StageWarning] = (),
    cache_provenance: Mapping[str, Any] | None = None,
) -> SourceObservationSet:
    """Construct a validated observation set from frozen/replay records.

    Used by the offline reproduction harness and tests that inject a frozen
    effective curve (for example a verified 89M retry recovery) without calling
    a native renderer.  Shape, grid and contradiction checks still run.
    """
    native, output = _validate_rates(native_rate_hz, output_rate_hz)
    effective = validate_observation_records(
        effective_points, source_digest=source_digest, core_digest=core_digest,
        protocol_digest=protocol_digest)
    original = (effective if original_points is None else validate_observation_records(
        original_points, source_digest=source_digest, core_digest=core_digest,
        protocol_digest=original_protocol_digest or protocol_digest))
    if retry_applied:
        by_orig = {p.k: p for p in original}
        for point in effective:
            orig = by_orig[point.k]
            if orig.ok and (point.knee_dbfs != orig.knee_dbfs or point.status != orig.status):
                raise SourceObservationError(
                    f"retry_modified_previously_valid_observation: k={point.k}")
    recovered = tuple(int(k) for k in retry_recovered_bins) if retry_recovered_bins else tuple(
        int(p.k) for p in effective
        if p.ok and not original[KNEE_BINS.index(p.k)].ok)
    protocols = tuple(str(p) for p in retry_protocols)
    if retry_applied and recovered:
        report_bins = (dict(retry_report or {}).get("bins") or {})
        updated_effective: list[ObservationRecord] = []
        for point in effective:
            orig = original[KNEE_BINS.index(point.k)]
            if point.k in recovered and not orig.ok:
                info = report_bins.get(str(point.k)) if isinstance(report_bins, Mapping) else None
                protocol = None
                if isinstance(info, Mapping) and info.get("protocol_id"):
                    protocol = str(info["protocol_id"])
                if protocol is None and len(protocols) == 1:
                    protocol = protocols[0]
                updated_effective.append(replace(
                    point, retry_protocol=protocol or point.retry_protocol,
                    retry_selected=True, origin="retry"))
            else:
                updated_effective.append(point)
        effective = tuple(updated_effective)
    original_invalid = tuple({
        "k": p.k, "hz": p.hz, "status": p.status, "reason": p.reason,
        "knee_dbfs": p.knee_dbfs,
    } for p in original if not p.ok)
    retries = RetrySummary(
        attempted=bool(retry_attempted or retry_applied),
        applied=bool(retry_applied),
        skipped_reason=retry_skipped_reason,
        failure_reason=retry_failure_reason,
        attempts=1 if (retry_attempted or retry_applied) else 0,
        protocols=protocols,
        repeat_count=3,
        recovered_bins=recovered if retry_applied else (),
        original_invalid_bins=original_invalid,
        report=dict(retry_report or {}),
    )
    orig_proto = _validate_digest(original_protocol_digest or protocol_digest,
                                  "original_protocol_digest")
    eff_proto = _validate_digest(protocol_digest, "protocol_digest")
    if retry_applied and eff_proto == orig_proto:
        raise SourceObservationError("applied retries require a distinct effective protocol digest")
    return SourceObservationSet(
        points=effective, original_points=original, native_rate_hz=native,
        kemper_rate_hz=output, bin_hz=float(BIN_HZ), knee_bins=KNEE_BINS,
        protocol_digest=eff_proto, original_protocol_digest=orig_proto,
        source_digest=_validate_digest(source_digest, "source_digest"),
        core_digest=_validate_digest(core_digest, "core_digest"),
        retries=retries, warnings=tuple(warnings),
        cache_provenance=dict(cache_provenance or {}))


__all__ = [
    "UNRESOLVED_ONSET_REASONS",
    "BOUNDED_RETRY_POLICY",
    "NATIVE_RATE_HZ",
    "KEMPER_RATE_HZ",
    "KNEE_BINS",
    "KNEE_COUNT",
    "KNEE_HZ",
    "SourceObservationError",
    "ObservationRecord",
    "RetrySummary",
    "SourceObservationSet",
    "validate_observation_records",
    "observe_source",
    "observations_from_records",
    "ensure_all_attempted",
]
