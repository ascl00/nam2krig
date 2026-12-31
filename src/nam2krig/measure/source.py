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

from nam2krig.executables import FFMPEG

from ..request import DEFAULT_DI, NAM_CORE, ROOT

import argparse
import datetime as dt
import shutil
import hashlib
import json
import math
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from collections.abc import Callable

from .. import contracts as a
from ..dense_types import (
    BINARY_RATE_HZ, BIN_COUNT,
    BIN_HZ,
    KNEE_BINS as _DT_KNEE_BINS,
    KNEE_COUNT,
    NAM_RATE_HZ,
    VALID_KNEE_STATUSES,
    DenseIntegrityError,
    DenseMeasurement,
    KneePoint,
)
from ..errors import CompositionRefusal, PipelineIOError
from ..stage_contracts import StageWarning, jsonable
from . import compression as mc
from . import renderer as _renderer_mod
from . import spectrum as _spectrum
from tonekemper.formats import InspectionError, inspect_file
from . import renderer as _renderer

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
        from ..conversion.operating_point import SourceKnee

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
    :func:`nam2krig.measure.compression.apply_retries`; the default lazily imports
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
        from . import compression as _compression

        fn: Callable[..., Any] = _compression.apply_retries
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


# --------------------------------------------------------------------------- rail check (source evidence)


CACHE_DIR = ROOT / "out" / "nam_check"


DEFAULT_RATE = 48000


REFERENCE_LEVEL_DB = -20.0


ANALYSIS_START_S = 2.0


ANALYSIS_STOP_S = 15.0


SCHEMA = "nam-source-check/1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wav32(path: Path, x: np.ndarray, rate: int) -> None:
    """Mono 32-bit float WAV (the NAM core's input format)."""
    payload = np.asarray(x, dtype="<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                                 b"WAVE", b"fmt ", 16, 3, 1, rate, rate * 4, 4, 32,
                                 b"data", len(payload)) + payload)


def _run(cmd) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def _read_wav(path: Path, rate: int) -> np.ndarray:
    return np.frombuffer(subprocess.check_output(
        [FFMPEG, "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def _nam_rate(nam: Path) -> int:
    try:
        info = inspect_file(nam)
    except (InspectionError, OSError):    # unreadable/uninspectable model: assume the default rate
        return DEFAULT_RATE
    return int((info.get("nam") or {}).get("sample_rate") or DEFAULT_RATE)


def _window(x: np.ndarray, rate: int) -> np.ndarray:
    a = np.asarray(x, float)
    lo = int(round(ANALYSIS_START_S * rate))
    hi = min(len(a), int(round(ANALYSIS_STOP_S * rate)))
    seg = a[lo:hi] if hi > lo else a
    if len(seg) == 0:
        return seg
    return seg - float(seg.mean())          # the NAM carries a constant DC offset


def _stats(x: np.ndarray, rate: int) -> tuple[float, float, float]:
    seg = _window(x, rate)
    if len(seg) == 0:
        return -240.0, 0.0, 0.0
    rms = float(np.sqrt(np.mean(seg ** 2)))
    peak = float(np.max(np.abs(seg)))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    crest = peak / rms if rms > 0 else 0.0
    return rms_db, peak_db, crest


def measure_pair(nam: Path, di: Path, drop_db: float, level_db: float,
                 work: Path | None = None, nam_core: Path | None = None) -> dict:
    """Render twice and return the raw measurements (no decision, no cache).

    `nam_core` is the renderer to use; None keeps this module's default. The
    converter passes its own resolved path so an override reaches every render.
    """
    core = NAM_CORE if nam_core is None else Path(nam_core)
    if not Path(core).is_file():
        raise SystemExit(f"NAM core not found: {core}")
    rate = _nam_rate(nam)
    work = Path(work) if work is not None else (CACHE_DIR / "_tmp")
    work.mkdir(parents=True, exist_ok=True)
    di_x = _read_wav(di, rate)
    out: dict = {"rate": rate}
    for tag, extra in (("0", 0.0), ("drop", -abs(float(drop_db)))):
        gain = 10.0 ** ((float(level_db) + extra) / 20.0)
        src = work / f"in_{tag}.wav"
        dst = work / f"out_{tag}.wav"
        wav32(src, di_x * gain, rate)
        _run([core, nam, src, dst])
        y = _read_wav(dst, rate)
        rms_db, peak_db, crest = _stats(y, rate)
        out[f"rms_{tag}_db"] = round(rms_db, 6)
        out[f"peak_{tag}_db"] = round(peak_db, 6)
        out[f"crest_{tag}"] = round(crest, 6)
    return out


def decide(delta_db: float, drop_db: float, threshold_db: float) -> dict:
    """The pre-registered rule.  `railed` = the output fell by < threshold for the cut."""
    drop = abs(float(drop_db))
    slope = (float(delta_db) / -drop) if drop else None
    return {"railed": bool(float(delta_db) > -abs(float(threshold_db))),
            "slope_db_per_db": None if slope is None else round(slope, 6)}


def _cache_key(nam_sha: str, di_sha: str, drop_db: float, level_db: float,
               renderer: str) -> str:
    # the verdict threshold is deliberately absent: changing only the cut reuses
    # the measured delta and recomputes the verdict (the pre-registered rule).
    # The renderer content digest joins the key so a warm cache can never serve
    # rail measurements produced by a different executable.
    return hashlib.sha256(
        f"{nam_sha}|{di_sha}|{abs(float(drop_db)):.6f}|{float(level_db):.6f}"
        f"|{renderer}".encode()
    ).hexdigest()


def cache_path(nam: Path, di: Path | None = None, drop_db: float = 6.0,
               level_db: float = REFERENCE_LEVEL_DB, cache_dir: Path | None = None,
               renderer: str | None = None) -> Path:
    di = DEFAULT_DI if di is None else Path(di)
    key = _cache_key(sha256_file(nam), sha256_file(di), drop_db, level_db,
                     renderer or _renderer.renderer_identity())
    return Path(cache_dir or CACHE_DIR) / f"{key}.json"


def _result(nam: Path, di: Path, drop_db: float, threshold_db: float, level_db: float,
            raw: dict) -> dict:
    delta = float(raw["rms_drop_db"]) - float(raw["rms_0_db"])
    d = decide(delta, drop_db, threshold_db)
    return {
        "schema": SCHEMA,
        "nam": str(nam),
        "di": str(di),
        "nam_sha256": sha256_file(nam),
        "di_sha256": sha256_file(di),
        "drop_db": abs(float(drop_db)),
        "level_db": float(level_db),
        "threshold_db": float(threshold_db),
        "delta_db": round(delta, 6),
        "slope_db_per_db": d["slope_db_per_db"],
        "railed": d["railed"],
        "rms_0_db": raw["rms_0_db"],
        "rms_drop_db": raw["rms_drop_db"],
        "peak_0": raw["peak_0_db"],
        "peak_drop": raw["peak_drop_db"],
        "crest_0": raw["crest_0"],
        "crest_drop": raw["crest_drop"],
        "rate": raw.get("rate"),
        "analysis_window_s": [ANALYSIS_START_S, ANALYSIS_STOP_S],
    }


def cached(nam: Path, di: Path | None = None, drop_db: float = 6.0,
           threshold_db: float = 1.0, level_db: float = REFERENCE_LEVEL_DB,
           cache_dir: Path | None = None, nam_core: Path | None = None) -> dict | None:
    """Read a cache entry only; `None` when it has not been computed.  Never renders.

    ``nam_core`` selects the renderer whose entry is read, exactly as in ``check``:
    the rail key carries the renderer's content digest."""
    p = cache_path(nam, di, drop_db, level_db, cache_dir,
                   renderer=None if nam_core is None else _renderer.renderer_identity(nam_core))
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    if data.get("schema") != SCHEMA:
        return None
    out = dict(data)
    out.update(decide(data["delta_db"], data["drop_db"], threshold_db))
    out["threshold_db"] = float(threshold_db)
    return out


def check(nam: Path, di: Path | None = None, drop_db: float = 6.0,
          threshold_db: float = 1.0, level_db: float = REFERENCE_LEVEL_DB,
          force: bool = False, cache_dir: Path | None = None,
          nam_core: Path | None = None) -> dict:
    """Render at `level_db` and `level_db - drop_db`; decide whether the source is railed."""
    nam = Path(nam)
    di = DEFAULT_DI if di is None else Path(di)
    if float(drop_db) <= 0:
        raise ValueError("drop_db must be positive")
    if not nam.is_file():
        raise FileNotFoundError(f"NAM not found: {nam}")
    if not di.is_file():
        raise FileNotFoundError(f"DI not found: {di}")
    renderer = _renderer.renderer_identity(nam_core)
    p = cache_path(nam, di, drop_db, level_db, cache_dir, renderer=renderer)
    if p.is_file() and not force and json.loads(p.read_text()).get("schema") == SCHEMA:
        data = json.loads(p.read_text())
        out = _result(nam, di, drop_db, threshold_db, level_db, {
            "rms_0_db": data["rms_0_db"], "rms_drop_db": data["rms_drop_db"],
            "peak_0_db": data["peak_0"], "peak_drop_db": data["peak_drop"],
            "crest_0": data["crest_0"], "crest_drop": data["crest_drop"],
            "rate": data.get("rate")})
        out["created_utc"] = data.get("created_utc")
        out["renderer_sha256"] = renderer
        out["cached"] = True
        return out
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rail_", dir=p.parent) as tmp:
        raw = measure_pair(nam, di, drop_db, level_db, Path(tmp), nam_core=nam_core)
    out = _result(nam, di, drop_db, threshold_db, level_db, raw)
    out["created_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["renderer_sha256"] = renderer
    out["cached"] = False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    return out


def describe(res: dict) -> str:
    state = "RAILED" if res["railed"] else "ok"
    note = (" -- output does not respond to input; a linear record cannot represent it"
            if res["railed"] else "")
    slope = res.get("slope_db_per_db")
    slope_text = "n/a" if slope is None else f"{slope:+.4f}"
    return (f"{state:6s} delta {res['delta_db']:+7.2f} dB  slope "
            f"{slope_text}  (drop {res['drop_db']:.0f} dB at "
            f"{res['level_db']:+.0f} dB reference){note}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", type=Path, required=True)
    ap.add_argument("--di", type=Path, default=DEFAULT_DI)
    ap.add_argument("--drop", type=float, default=6.0, help="input cut in dB (default 6)")
    ap.add_argument("--threshold-db", type=float, default=1.0,
                    help="railed when the output falls by less than this (default 1)")
    ap.add_argument("--level-db", type=float, default=REFERENCE_LEVEL_DB,
                    help=f"reference level for the 0 dB render (default {REFERENCE_LEVEL_DB:+.0f})")
    ap.add_argument("--force", action="store_true", help="recompute (ignore the cache)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    res = check(args.nam, args.di, args.drop, args.threshold_db, args.level_db, args.force)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(describe(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --------------------------------------------------------------------------- source acquisition orchestration
def _default_render(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
                    work: Path, nam_core: Path) -> Mapping[str, Any]:
    return _renderer_mod.render_work(nam, di, probe, nam_rate, rate, work,
                                    nam_core=nam_core)


def _default_measure(nam: Path, nam_rate: int, work: Path, nam_core: Path) -> Any:
    return mc.measure_dense_knees(nam, nam_rate=nam_rate, work=work, nam_core=nam_core)


def _default_check_rail(nam: Path, di: Path, cache_dir: Path, nam_core: Path) -> Mapping[str, Any]:
    return check(nam, di, cache_dir=cache_dir, nam_core=nam_core)


def acquire_source(
    request: Any,
    paths: Any,
    nam_core: Path,
    identities: Mapping[str, Any],
    services: Any,
    trace: dict[str, Any],
) -> dict[str, Any]:
    """Acquire target spectrum, HF evidence, rail verdict and source knees."""
    work = Path(paths.work)
    work.mkdir(parents=True, exist_ok=True)
    render_fn = services.render_work or _default_render
    if services.render_work is None and shutil.which(FFMPEG) is None:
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
            return _spectrum.band_power(Path(paths["nam_out"]))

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
            return _spectrum.hf_ratio(Path(paths["nam_out"]), KEMPER_RATE_HZ)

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
        raise PipelineIOError("renderer or rail process failed", cause=str(exc)) from exc
    except (OSError, _spectrum.MeasurementError, subprocess.CalledProcessError) as exc:
        raise PipelineIOError("source render or measurement I/O failed", cause=str(exc)) from exc

    # ---- dense knee measurement (strict stock protocol before retries) ----
    measure_fn = services.measure_dense or _default_measure
    try:
        measurement = measure_fn(Path(request.nam), NATIVE_RATE_HZ, work, nam_core)
    except CompositionRefusal:
        raise
    except SystemExit as exc:
        raise PipelineIOError("dense measurement process failed", cause=str(exc)) from exc
    except (OSError, _spectrum.MeasurementError, subprocess.CalledProcessError,
            mc.RetryRenderError) as exc:
        raise PipelineIOError("dense knee measurement I/O failed", cause=str(exc)) from exc
    except DenseIntegrityError as exc:
        raise CompositionRefusal("measurement_failed", stage="observations",
                                 detail=str(exc)) from exc

    retry_report: dict[str, Any] = {}
    retry_attempted = False
    retry_applied = False
    if isinstance(measurement, DenseMeasurement):
        if measurement.protocol_digest != mc.PROTOCOL_SHA256:
            raise CompositionRefusal(
                "measurement_protocol_mismatch", stage="observations",
                detail="dense measurement protocol digest does not match the frozen protocol",
                details={"actual": measurement.protocol_digest,
                         "expected": mc.PROTOCOL_SHA256})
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
            if point.status in ("error", "unsupported") or point.reason in mc.FATAL_MEASUREMENT_REASONS:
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
        except mc.RetryRenderError as exc:
            raise PipelineIOError("measurement retry renderer failed", cause=str(exc)) from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise PipelineIOError("measurement retry I/O failed", cause=str(exc)) from exc
        except (SourceObservationError, DenseIntegrityError, mc.RetryError) as exc:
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
                                               mc.PROTOCOL_SHA256))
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
        "cache_provenance": jsonable(dict(obs_set.cache_provenance)),
        "target_spectrum_256_db": [float(v) for v in target],
        "target_spectrum_sha256": a.sha256_compact_json(target),
        "hf_ratio_db": hf_ratio,
        "hf_reason": hf_reason,
        "rail": jsonable(rail),
        "rail_strict": bool(request.strict_rail),
        "render_paths": {str(k): str(v) for k, v in render_paths.items()},
    }
    return {
        "obs_set": obs_set,
        "target": target,
        "hf_ratio": hf_ratio,
        "hf_reason": hf_reason,
        "rail": rail,
    }
