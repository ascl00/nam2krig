#!/usr/bin/env python3
"""Effective Gain, written Gain, DS and Definition selection (Task 93B).

Complete evidence (all forty k=2..41 observations valid) runs the unchanged
Task 77/79C/84C/85C single-cell selector and fixed Gain/DS law.  Partial
evidence runs the *same* deterministic selection objective restricted to the
reliable indices, normalised by the number of available coordinates (equal
weights over reliable bins), using the same legal complete neutral knots and
adjacent-complete-knot 25-Gain interpolants as ``dense_selector``; this is the
Task 92J ``selector92j.select_masked`` objective adopted as the reference for
this step only.

Important properties:

* A missing band is never assumed clean.  The evidence mask, per-frequency
  band support, conditioning summary and missing reasons are returned in the
  typed decision; a partial selection always carries a warning.
* There is no 220 Hz compression-swell substitute, no automatic zero drive
  and no per-model exception.  Absent evidence refuses with the exact missing
  coordinates/bands; a clean source needs positive clean evidence and still
  cannot constrain a frequency-dependent drive shape without measured knees.
* Definition is the fixed DS-8192 selection Definition (8192).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .. import dense_selector as dsel
from ..dense_selector import (
    LawResult,
    NeutralGrid,
    SelectionResult,
    SourceKnee,
)
from ..measure.source import (
    KNEE_BINS,
    KNEE_COUNT,
    KNEE_HZ,
    SourceObservationSet,
    UNRESOLVED_ONSET_REASONS,
)
from ..stage_contracts import StageWarning, jsonable

BANDS: tuple[tuple[str, int, int], ...] = (
    ("low_k2_10", 2, 10),
    ("mid_k11_23", 11, 23),
    ("high_k24_41", 24, 41),
)
BAND_DEFS = BANDS
MIN_VALID = 20
TIE_DECIMALS = dsel.TIE_DECIMALS
SELECTION_DEFINITION = int(dsel.SELECTION_DEFINITION)


@dataclass(frozen=True, kw_only=True)
class OperatingLimits:
    """Validated law/route limits (defaults match the shipped v2 asset)."""

    domain_start: int = 2000
    domain_end: int = 15000
    delivery_max_E: int = 13850
    ds_saturation_start_E: int = 14467
    ds_max: int = 16383

    def __post_init__(self) -> None:
        for name in ("domain_start", "domain_end", "delivery_max_E",
                     "ds_saturation_start_E", "ds_max"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")


@dataclass(frozen=True, kw_only=True)
class SelectionPolicy:
    """Experiment policy for partial evidence (documented in the handoff)."""

    min_valid: int = MIN_VALID
    require_distribution: bool = True
    require_law_domain: bool = True
    require_ds_unsaturated: bool = True
    require_delivery_max: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.min_valid, bool) or not isinstance(self.min_valid, int) \
                or self.min_valid < 1:
            raise ValueError("min_valid must be a positive integer")


@dataclass(frozen=True, kw_only=True)
class CleanEvidence:
    """Explicit positive clean-source evidence (never inferred from absent knees)."""

    positive: bool
    source: str | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.positive, bool):
            raise ValueError("positive must be a boolean")


@dataclass(frozen=True, kw_only=True)
class MaskedError:
    gain: int
    rms_db: float
    max_abs_db: float
    rms_rounded: float
    max_abs_rounded: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain": int(self.gain),
            "rms_db": float(self.rms_db),
            "max_abs_db": float(self.max_abs_db),
            "rms_rounded": float(self.rms_rounded),
            "max_abs_rounded": float(self.max_abs_rounded),
        }


@dataclass(frozen=True, kw_only=True)
class FrequencyBandSupport:
    name: str
    k_low: int
    k_high: int
    hz_low: float
    hz_high: float
    valid_bins: tuple[int, ...]
    missing_bins: tuple[int, ...]
    present: bool

    @property
    def valid_count(self) -> int:
        return len(self.valid_bins)

    @property
    def total_count(self) -> int:
        return self.k_high - self.k_low + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "k_low": int(self.k_low),
            "k_high": int(self.k_high),
            "hz_low": float(self.hz_low),
            "hz_high": float(self.hz_high),
            "valid_bins": [int(k) for k in self.valid_bins],
            "missing_bins": [int(k) for k in self.missing_bins],
            "valid_count": int(self.valid_count),
            "total_count": int(self.total_count),
            "present": bool(self.present),
        }


@dataclass(frozen=True, kw_only=True)
class ConditioningSummary:
    """Measurement conditioning/quality context retained for the decision."""

    valid_count: int
    invalid_count: int
    invalid_reasons: tuple[tuple[str, int], ...]
    quality_flags: tuple[tuple[str, int], ...]
    retry_recovered_bins: tuple[int, ...]
    unresolved_onset_bins: tuple[int, ...]
    protocol_digest: str
    original_protocol_digest: str
    native_rate_hz: int
    kemper_rate_hz: int
    retry_attempted: bool
    retry_applied: bool
    retry_skipped_reason: str | None
    retry_failure_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_count": int(self.valid_count),
            "invalid_count": int(self.invalid_count),
            "invalid_reasons": [[str(r), int(n)] for r, n in self.invalid_reasons],
            "quality_flags": [[str(f), int(n)] for f, n in self.quality_flags],
            "retry_recovered_bins": [int(k) for k in self.retry_recovered_bins],
            "unresolved_onset_bins": [int(k) for k in self.unresolved_onset_bins],
            "protocol_digest": self.protocol_digest,
            "original_protocol_digest": self.original_protocol_digest,
            "native_rate_hz": int(self.native_rate_hz),
            "kemper_rate_hz": int(self.kemper_rate_hz),
            "retry_attempted": bool(self.retry_attempted),
            "retry_applied": bool(self.retry_applied),
            "retry_skipped_reason": self.retry_skipped_reason,
            "retry_failure_reason": self.retry_failure_reason,
        }


@dataclass(frozen=True, kw_only=True)
class MaskedCandidate:
    gain: int
    rms_db: float
    max_abs_db: float
    rms_rounded: float
    max_abs_rounded: float
    bracket_low: int
    bracket_high: int
    bracket_weight: float
    exact_complete_knot: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain": int(self.gain),
            "rms_db": float(self.rms_db),
            "max_abs_db": float(self.max_abs_db),
            "rms_rounded": float(self.rms_rounded),
            "max_abs_rounded": float(self.max_abs_rounded),
            "bracket_low": int(self.bracket_low),
            "bracket_high": int(self.bracket_high),
            "bracket_weight": float(self.bracket_weight),
            "exact_complete_knot": bool(self.exact_complete_knot),
        }


@dataclass(frozen=True, kw_only=True)
class MaskedSelectionResult:
    status: str                     # selected / insufficient_evidence / refused
    reason: str | None
    reasons: tuple[str, ...]
    route: str | None
    grid_version: str | None
    mask: tuple[bool, ...]
    valid_bins: tuple[int, ...]
    invalid_or_missing_bins: tuple[int, ...]
    invalid_reasons: tuple[tuple[int, str], ...]
    evidence_count: int
    min_valid: int
    band_presence: tuple[tuple[str, bool], ...]
    band_support: tuple[FrequencyBandSupport, ...]
    distributed: bool
    E: int | None
    law: LawResult | None
    complete_knots: tuple[int, ...]
    incomplete_knots: tuple[int, ...]
    incomplete_missing_bins: tuple[tuple[int, tuple[int, ...]], ...]
    n_candidates: int
    rms_db: float | None
    max_abs_db: float | None
    rms_rounded: float | None
    max_abs_rounded: float | None
    edge_status: str | None
    bracket_low: int | None
    bracket_high: int | None
    bracket_weight: float | None
    winner_kind: str | None
    best_error: MaskedError | None
    runner_up_error: MaskedError | None
    candidates: tuple[MaskedCandidate, ...] = ()

    @property
    def selected(self) -> bool:
        return self.status == "selected"

    def to_dict(self, *, include_candidates: bool = False) -> dict[str, Any]:
        out = {
            "schema": "nam2krig.single-cell.masked-selection/1",
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "route": self.route,
            "grid_version": self.grid_version,
            "mask": [bool(v) for v in self.mask],
            "valid_bins": [int(k) for k in self.valid_bins],
            "invalid_or_missing_bins": [int(k) for k in self.invalid_or_missing_bins],
            "invalid_reasons": [[int(k), str(r)] for k, r in self.invalid_reasons],
            "evidence_count": int(self.evidence_count),
            "min_valid": int(self.min_valid),
            "band_presence": {name: bool(v) for name, v in self.band_presence},
            "band_support": [b.to_dict() for b in self.band_support],
            "distributed": bool(self.distributed),
            "E": self.E,
            "law": jsonable(self.law),
            "complete_knots": [int(k) for k in self.complete_knots],
            "incomplete_knots": [int(k) for k in self.incomplete_knots],
            "incomplete_missing_bins": [
                [int(g), [int(k) for k in bins]] for g, bins in self.incomplete_missing_bins],
            "n_candidates": int(self.n_candidates),
            "rms_db": self.rms_db,
            "max_abs_db": self.max_abs_db,
            "rms_rounded": self.rms_rounded,
            "max_abs_rounded": self.max_abs_rounded,
            "edge_status": self.edge_status,
            "bracket_low": self.bracket_low,
            "bracket_high": self.bracket_high,
            "bracket_weight": self.bracket_weight,
            "winner_kind": self.winner_kind,
            "best_error": None if self.best_error is None else self.best_error.to_dict(),
            "runner_up_error": (None if self.runner_up_error is None
                                else self.runner_up_error.to_dict()),
            "tie_break": "round(RMS,12) asc, round(max_abs,12) asc, lower Gain asc",
        }
        if include_candidates:
            out["candidates"] = [c.to_dict() for c in self.candidates]
        return out


@dataclass(frozen=True, kw_only=True)
class OperatingPointDecision:
    status: str                     # "selected" | "refused"
    reason: str | None
    reasons: tuple[str, ...]
    tier: str                       # complete / partial / absent
    route: str
    grid_version: str | None
    E: int | None
    written_gain: int | None
    ds: int | None
    definition: int | None
    law: LawResult | None
    mask: tuple[bool, ...]
    valid_bins: tuple[int, ...]
    invalid_bins: tuple[int, ...]
    invalid_reasons: tuple[tuple[int, str], ...]
    evidence_count: int
    min_valid: int
    band_support: tuple[FrequencyBandSupport, ...]
    distributed: bool
    conditioning: ConditioningSummary
    complete_knots: tuple[int, ...]
    incomplete_knots: tuple[int, ...]
    incomplete_missing_bins: tuple[tuple[int, tuple[int, ...]], ...]
    n_candidates: int
    rms_db: float | None
    max_abs_db: float | None
    rms_rounded: float | None
    max_abs_rounded: float | None
    edge_status: str | None
    bracket_low: int | None
    bracket_high: int | None
    bracket_weight: float | None
    winner_kind: str | None
    best_error: MaskedError | None
    runner_up_error: MaskedError | None
    warnings: tuple[StageWarning, ...] = ()
    impossibility: str | None = None
    clean_evidence: CleanEvidence | None = None
    limits: OperatingLimits = OperatingLimits()
    masked_selection: MaskedSelectionResult | None = None
    complete_selection: SelectionResult | None = None

    @property
    def selected(self) -> bool:
        return self.status == "selected"

    def to_dict(self, *, include_candidates: bool = False) -> dict[str, Any]:
        return {
            "schema": "nam2krig.single-cell.operating-point/1",
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "tier": self.tier,
            "route": self.route,
            "grid_version": self.grid_version,
            "E": self.E,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
            "law": jsonable(self.law),
            "mask": [bool(v) for v in self.mask],
            "valid_bins": [int(k) for k in self.valid_bins],
            "invalid_bins": [int(k) for k in self.invalid_bins],
            "invalid_reasons": [[int(k), str(r)] for k, r in self.invalid_reasons],
            "evidence_count": int(self.evidence_count),
            "min_valid": int(self.min_valid),
            "band_support": [b.to_dict() for b in self.band_support],
            "distributed": bool(self.distributed),
            "conditioning": self.conditioning.to_dict(),
            "complete_knots": [int(k) for k in self.complete_knots],
            "incomplete_knots": [int(k) for k in self.incomplete_knots],
            "incomplete_missing_bins": [
                [int(g), [int(k) for k in bins]] for g, bins in self.incomplete_missing_bins],
            "n_candidates": int(self.n_candidates),
            "rms_db": self.rms_db,
            "max_abs_db": self.max_abs_db,
            "rms_rounded": self.rms_rounded,
            "max_abs_rounded": self.max_abs_rounded,
            "edge_status": self.edge_status,
            "bracket_low": self.bracket_low,
            "bracket_high": self.bracket_high,
            "bracket_weight": self.bracket_weight,
            "winner_kind": self.winner_kind,
            "best_error": None if self.best_error is None else self.best_error.to_dict(),
            "runner_up_error": (None if self.runner_up_error is None
                                else self.runner_up_error.to_dict()),
            "warnings": [w.to_dict() for w in self.warnings],
            "impossibility": self.impossibility,
            "clean_evidence": jsonable(self.clean_evidence),
            "limits": jsonable(self.limits),
            "masked_selection": (None if self.masked_selection is None
                                 else self.masked_selection.to_dict(
                                     include_candidates=include_candidates)),
            "complete_selection": jsonable(self.complete_selection),
        }


def neutral_grid_from_v2(calibration: Any, route: str) -> NeutralGrid:
    """Adapt a validated v2 calibration route to the pure selector grid."""
    if route not in calibration.routes:
        raise ValueError(f"route {route!r} not present in v2 calibration")
    grid = calibration.routes[route].selection_grid
    knots: list[dsel.NeutralKnot] = []
    for knot in grid.knots:
        values = tuple(knot.values_dbfs)
        complete = bool(knot.complete and len(values) == KNEE_COUNT
                        and all(v is not None and math.isfinite(float(v)) for v in values))
        reason = None
        if not complete and knot.missing_bins:
            reason = ("missing_neutral_knee_bin_"
                      + "_".join(str(k) for k in knot.missing_bins))
        knots.append(dsel.NeutralKnot(
            gain=int(knot.gain), values=values,
            status="ok" if complete else "incomplete", reason=reason))
    return NeutralGrid(route=route, ds=int(grid.ds), definition=int(grid.definition),
                       grid_version=grid.grid_version, knots=tuple(knots))


def operating_limits_from_v2(calibration: Any, route: str) -> OperatingLimits:
    """Read the validated route operating limits from the v2 calibration."""
    if route not in calibration.routes:
        raise ValueError(f"route {route!r} not present in v2 calibration")
    law = calibration.routes[route].operating_law
    return OperatingLimits(
        domain_start=int(law.domain_start),
        domain_end=int(law.domain_end),
        delivery_max_E=int(law.delivery_max_E),
        ds_saturation_start_E=int(law.ds_saturation_start_E),
        ds_max=16383,
    )


def _band_support(valid_set: set[int]) -> tuple[FrequencyBandSupport, ...]:
    out: list[FrequencyBandSupport] = []
    for name, lo, hi in BANDS:
        bins = tuple(k for k in KNEE_BINS if lo <= k <= hi)
        valid = tuple(k for k in bins if k in valid_set)
        missing = tuple(k for k in bins if k not in valid_set)
        out.append(FrequencyBandSupport(
            name=name, k_low=lo, k_high=hi,
            hz_low=float(KNEE_HZ[lo]), hz_high=float(KNEE_HZ[hi]),
            valid_bins=valid, missing_bins=missing, present=bool(valid)))
    return tuple(out)


def _masked_result_base(route: str | None, grid_version: str | None,
                        by_k: Mapping[int, SourceKnee] | None,
                        policy: SelectionPolicy) -> dict[str, Any]:
    valid_ks: list[int] = []
    invalid_reasons: list[tuple[int, str]] = []
    if by_k is not None:
        for k in KNEE_BINS:
            item = by_k.get(k)
            if item is not None and item.ok:
                valid_ks.append(k)
            elif item is None:
                invalid_reasons.append((k, "missing_source_knee"))
            else:
                invalid_reasons.append((
                    k, str(item.reason or item.status or "invalid_source_knee")))
    valid_set = set(valid_ks)
    bands = _band_support(valid_set)
    return {
        "route": route,
        "grid_version": grid_version,
        "mask": tuple(k in valid_set for k in KNEE_BINS),
        "valid_bins": tuple(valid_ks),
        "invalid_or_missing_bins": tuple(k for k in KNEE_BINS if k not in valid_set),
        "invalid_reasons": tuple(invalid_reasons),
        "evidence_count": len(valid_ks),
        "min_valid": int(policy.min_valid),
        "band_presence": tuple((b.name, bool(b.present)) for b in bands),
        "band_support": bands,
        "distributed": bool(all(b.present for b in bands)),
        "n_candidates": 0,
        "rms_db": None,
        "max_abs_db": None,
        "rms_rounded": None,
        "max_abs_rounded": None,
        "edge_status": None,
        "bracket_low": None,
        "bracket_high": None,
        "bracket_weight": None,
        "winner_kind": None,
        "best_error": None,
        "runner_up_error": None,
        "E": None,
        "law": None,
        "complete_knots": (),
        "incomplete_knots": (),
        "incomplete_missing_bins": (),
        "candidates": (),
    }


def select_effective_gain_masked(
    grid: NeutralGrid,
    source_knees: Sequence[SourceKnee] | Mapping[int, SourceKnee],
    *,
    policy: SelectionPolicy | None = None,
) -> MaskedSelectionResult:
    """Task 92J ``select_masked`` objective as a typed runtime stage."""
    if policy is None:
        policy = SelectionPolicy()
    if not isinstance(policy, SelectionPolicy):
        raise TypeError("policy must be a SelectionPolicy")
    route, grid_reason = dsel._validate_grid(grid)
    by_k, knee_reason = dsel._validate_source_points(source_knees)
    if grid_reason is not None:
        base = _masked_result_base(
            getattr(grid, "route", None), getattr(grid, "grid_version", None),
            None, policy)
        base.update(status="refused", reason=grid_reason, reasons=(grid_reason,))
        return MaskedSelectionResult(**base)
    if knee_reason is not None or by_k is None:
        reason = knee_reason or "malformed_source_knees"
        base = _masked_result_base(route, grid.grid_version, None, policy)
        base.update(status="refused", reason=reason, reasons=(reason,))
        return MaskedSelectionResult(**base)
    base = _masked_result_base(route, grid.grid_version, by_k, policy)
    reasons: list[str] = []

    if policy.require_distribution:
        if base["evidence_count"] < int(policy.min_valid):
            reasons.append("valid_points_below_min")
        if not base["distributed"]:
            reasons.append("missing_band_presence")
            for band in base["band_support"]:
                if not band.present:
                    reasons.append(f"missing_frequency_band_{band.name}")
        if reasons:
            base.update(status="insufficient_evidence", reason=reasons[0],
                        reasons=tuple(reasons))
            return MaskedSelectionResult(**base)
    elif base["evidence_count"] == 0:
        base.update(status="refused", reason="no_valid_source_knees",
                    reasons=("no_valid_source_knees",))
        return MaskedSelectionResult(**base)

    complete: list[int] = []
    incomplete: list[int] = []
    incomplete_missing: list[tuple[int, tuple[int, ...]]] = []
    for knot in sorted(grid.knots, key=lambda k: k.gain):
        if knot.complete:
            complete.append(int(knot.gain))
        else:
            incomplete.append(int(knot.gain))
            incomplete_missing.append((int(knot.gain), knot.missing_bins() or KNEE_BINS))
    if not complete:
        base.update(status="refused", reason="no_complete_neutral_knot",
                    reasons=("no_complete_neutral_knot",), complete_knots=(),
                    incomplete_knots=tuple(incomplete),
                    incomplete_missing_bins=tuple(incomplete_missing))
        return MaskedSelectionResult(**base)

    grid_by_gain = {int(k.gain): k for k in grid.knots}
    valid_set = set(base["valid_bins"])
    idx = [i for i, k in enumerate(KNEE_BINS) if k in valid_set]
    nam_values = {i: float(by_k[KNEE_BINS[i]].knee_dbfs) for i in idx}
    candidates: list[MaskedCandidate] = []
    raw_errors: dict[int, tuple[float, ...]] = {}

    def add_candidate(gain: int, a: int, b: int, weight: float, exact: bool) -> None:
        va = grid_by_gain[a].values
        vb = grid_by_gain[b].values
        d: list[float] = []
        for i in idx:
            na, nb = va[i], vb[i]
            if na is None or nb is None:
                return
            nv = float(na) if exact else float(na) + weight * (float(nb) - float(na))
            d.append(nv - nam_values[i])
        if not d:
            return
        rms = math.sqrt(sum(v * v for v in d) / len(d))
        mx = max(abs(v) for v in d)
        candidates.append(MaskedCandidate(
            gain=int(gain), rms_db=float(rms), max_abs_db=float(mx),
            rms_rounded=round(float(rms), TIE_DECIMALS),
            max_abs_rounded=round(float(mx), TIE_DECIMALS),
            bracket_low=int(a), bracket_high=int(b), bracket_weight=float(weight),
            exact_complete_knot=bool(exact)))
        raw_errors[int(gain)] = tuple(d)

    for gain in complete:
        add_candidate(gain, gain, gain, 0.0, True)
    incomplete_set = set(incomplete)
    for a, b in zip(complete, complete[1:]):
        if any(a < x < b for x in incomplete_set):
            continue
        for gain in range(a + dsel.GAIN_STEP, b, dsel.GAIN_STEP):
            add_candidate(gain, a, b, (gain - a) / float(b - a), False)
    if not candidates:
        base.update(status="refused", reason="no_candidate_gain",
                    reasons=("no_candidate_gain",),
                    complete_knots=tuple(complete), incomplete_knots=tuple(incomplete),
                    incomplete_missing_bins=tuple(incomplete_missing))
        return MaskedSelectionResult(**base)

    candidates.sort(key=lambda c: (c.rms_rounded, c.max_abs_rounded, c.gain))
    win = candidates[0]
    runner = candidates[1] if len(candidates) > 1 else None
    E = int(win.gain)
    law = dsel.effective_law(E)
    gmin, gmax = min(complete), max(complete)
    edge = "lower_edge" if gmin == E else ("upper_edge" if gmax == E else "inside")
    best_error = MaskedError(
        gain=win.gain, rms_db=win.rms_db, max_abs_db=win.max_abs_db,
        rms_rounded=win.rms_rounded, max_abs_rounded=win.max_abs_rounded)
    runner_error = None if runner is None else MaskedError(
        gain=runner.gain, rms_db=runner.rms_db, max_abs_db=runner.max_abs_db,
        rms_rounded=runner.rms_rounded, max_abs_rounded=runner.max_abs_rounded)
    common = {
        **base,
        "status": "selected", "reason": None, "reasons": (),
        "E": E, "law": law, "complete_knots": tuple(complete),
        "incomplete_knots": tuple(incomplete),
        "incomplete_missing_bins": tuple(incomplete_missing),
        "n_candidates": len(candidates),
        "rms_db": win.rms_db, "max_abs_db": win.max_abs_db,
        "rms_rounded": win.rms_rounded, "max_abs_rounded": win.max_abs_rounded,
        "edge_status": edge, "bracket_low": win.bracket_low,
        "bracket_high": win.bracket_high, "bracket_weight": win.bracket_weight,
        "winner_kind": ("exact_complete_knot" if win.exact_complete_knot
                        else "interpolated_between_complete_knots"),
        "best_error": best_error, "runner_up_error": runner_error,
        "candidates": tuple(candidates),
    }
    if not law.within_validated_domain and policy.require_law_domain:
        common.update(status="refused", reason="law_domain_unvalidated",
                      reasons=("law_domain_unvalidated",), E=None)
        return MaskedSelectionResult(**common)
    return MaskedSelectionResult(**common)


def _conditioning_from_observations(
    observations: SourceObservationSet | None,
    knees: Sequence[SourceKnee],
    *,
    native_rate_hz: int = 48000,
    kemper_rate_hz: int = 44100,
) -> ConditioningSummary:
    if observations is not None:
        reason_counts: dict[str, int] = {}
        flag_counts: dict[str, int] = {}
        for point in observations.points:
            if not point.ok:
                reason = str(point.reason or point.status or "invalid_source_knee")
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
            for flag in point.quality_flags:
                flag_counts[str(flag)] = flag_counts.get(str(flag), 0) + 1
        return ConditioningSummary(
            valid_count=len(observations.valid_bins),
            invalid_count=len(observations.invalid_bins),
            invalid_reasons=tuple(sorted(reason_counts.items())),
            quality_flags=tuple(sorted(flag_counts.items())),
            retry_recovered_bins=tuple(
                int(k) for k in observations.retries.recovered_bins),
            unresolved_onset_bins=observations.unresolved_onset_bins,
            protocol_digest=observations.protocol_digest,
            original_protocol_digest=observations.original_protocol_digest,
            native_rate_hz=int(observations.native_rate_hz),
            kemper_rate_hz=int(observations.kemper_rate_hz),
            retry_attempted=bool(observations.retries.attempted),
            retry_applied=bool(observations.retries.applied),
            retry_skipped_reason=observations.retries.skipped_reason,
            retry_failure_reason=observations.retries.failure_reason,
        )
    reason_counts = {}
    unresolved: list[int] = []
    valid_count = 0
    for knee in knees:
        if knee.ok:
            valid_count += 1
        else:
            reason = str(knee.reason or knee.status or "invalid_source_knee")
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if reason in UNRESOLVED_ONSET_REASONS:
                unresolved.append(int(knee.k))
    return ConditioningSummary(
        valid_count=valid_count, invalid_count=KNEE_COUNT - valid_count,
        invalid_reasons=tuple(sorted(reason_counts.items())),
        quality_flags=(), retry_recovered_bins=(), unresolved_onset_bins=tuple(unresolved),
        protocol_digest="", original_protocol_digest="",
        native_rate_hz=int(native_rate_hz), kemper_rate_hz=int(kemper_rate_hz),
        retry_attempted=False, retry_applied=False,
        retry_skipped_reason=None, retry_failure_reason=None)


def _partial_warnings(decision_knees: Sequence[SourceKnee],
                      valid_bins: Sequence[int],
                      invalid_reasons: Sequence[tuple[int, str]],
                      bands: Sequence[FrequencyBandSupport],
                      unresolved: Sequence[int],
                      *,
                      selected: bool = True) -> tuple[StageWarning, ...]:
    warnings: list[StageWarning] = []
    missing = tuple(int(k) for k in KNEE_BINS if int(k) not in set(valid_bins))
    if missing:
        reason_counts: dict[str, int] = {}
        for _, reason in invalid_reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        observed = (
            f"reliable points {len(valid_bins)}/{KNEE_COUNT}; missing bins "
            + ",".join(str(k) for k in missing)
            + "; reasons="
            + ";".join(f"{r}:{n}" for r, n in sorted(reason_counts.items())))
        warnings.append(StageWarning(
            code=("partial_knee_evidence_selected" if selected
                  else "partial_knee_evidence_refused"),
            stage="selection",
            observed=observed,
            bins=missing,
            ranges_hz=((KNEE_HZ[missing[0]], KNEE_HZ[missing[-1]]),),
            applicable_range="k=2..41 (172.27..3530.27 Hz)",
            action=(
                "evaluate the same selection objective only on reliable bins, "
                "normalising RMS by the available coordinate count" if selected else
                "refuse the operating point and report the exact missing evidence; "
                "do not substitute a 220 Hz estimate or automatic zero drive"),
            consequence=(
                f"Effective Gain was selected from {len(valid_bins)}/{KNEE_COUNT} reliable "
                "breakup coordinates. Missing bands were not measured and are not assumed "
                "clean; the selected Gain/DS may differ from a complete-evidence selection."
                if selected else
                f"Only {len(valid_bins)}/{KNEE_COUNT} reliable breakup coordinates are "
                "available and required frequency/conditioning support is incomplete. "
                "Missing bands were not measured and are not assumed clean; no gain or "
                "frequency-dependent shape can be constrained from this evidence alone."),
        ))
        for band in bands:
            if band.missing_bins and not band.present:
                warnings.append(StageWarning(
                    code=f"missing_frequency_band_{band.name}",
                    stage="selection",
                    observed=f"no reliable points in {band.name}",
                    bins=band.missing_bins,
                    ranges_hz=((band.hz_low, band.hz_high),),
                    applicable_range=f"k={band.k_low}..{band.k_high}",
                    action="do not assume the missing band is clean or substitute another measurement",
                    consequence=(
                        f"No reliable breakup evidence exists in {band.hz_low:.0f}.."
                        f"{band.hz_high:.0f} Hz; this band cannot constrain the gain "
                        "shape and must be treated as unmeasured."),
                ))
    if unresolved:
        bins = tuple(sorted(set(int(k) for k in unresolved)))
        warnings.append(StageWarning(
            code="unresolved_onset_evidence",
            stage="measurement",
            observed="ambiguous/unresolved breakup onset retained as unmeasured",
            bins=bins,
            ranges_hz=((KNEE_HZ[bins[0]], KNEE_HZ[bins[-1]]),) if bins else (),
            applicable_range="k=2..41",
            action="retain the original invalid observation; never reclassify as a measured knee",
            consequence=(
                "Ambiguous breakup onset(s) at bin(s) "
                + ",".join(str(k) for k in bins)
                + " remain unresolved; any drive correction there is an explicit estimate."),
        ))
    return tuple(warnings)


def _decision_base(*, route: str, grid: NeutralGrid, tier: str,
                   mask: tuple[bool, ...], invalid_reasons: tuple[tuple[int, str], ...],
                   bands: tuple[FrequencyBandSupport, ...],
                   conditioning: ConditioningSummary,
                   limits: OperatingLimits, policy: SelectionPolicy,
                   clean_evidence: CleanEvidence | None) -> dict[str, Any]:
    valid_bins = tuple(k for k, ok in zip(KNEE_BINS, mask) if ok)
    invalid_bins = tuple(k for k, ok in zip(KNEE_BINS, mask) if not ok)
    return {
        "route": route, "grid_version": grid.grid_version, "tier": tier,
        "mask": mask, "valid_bins": valid_bins, "invalid_bins": invalid_bins,
        "invalid_reasons": invalid_reasons, "evidence_count": len(valid_bins),
        "min_valid": int(policy.min_valid), "band_support": bands,
        "distributed": bool(all(b.present for b in bands)),
        "conditioning": conditioning, "limits": limits,
        "clean_evidence": clean_evidence,
    }


def _screen_law(E: int, law: LawResult, limits: OperatingLimits,
                policy: SelectionPolicy) -> tuple[bool, str | None]:
    if not law.within_validated_domain:
        return False, "law_domain_unvalidated"
    if policy.require_ds_unsaturated and (
            law.ds_saturated or limits.ds_saturation_start_E <= E):
        return False, "ds_saturation_not_supported"
    if policy.require_delivery_max and limits.delivery_max_E < E:
        return False, "effective_gain_above_asset_maximum"
    return True, None


def _apply_screen_to_decision(base: dict[str, Any], *, selection: Any,
                              tier: str, limits: OperatingLimits,
                              policy: SelectionPolicy, warnings: tuple[StageWarning, ...]) -> OperatingPointDecision:
    E = int(selection.E)
    law = selection.law or dsel.effective_law(E)
    ok, reason = _screen_law(E, law, limits, policy)
    common = {
        **base,
        "E": E, "law": law, "warnings": warnings,
        "complete_knots": tuple(selection.complete_knots),
        "incomplete_knots": tuple(selection.incomplete_knots),
        "incomplete_missing_bins": tuple(selection.incomplete_missing_bins),
        "n_candidates": int(selection.n_candidates),
        "rms_db": selection.rms_db, "max_abs_db": selection.max_abs_db,
        "rms_rounded": selection.rms_rounded,
        "max_abs_rounded": selection.max_abs_rounded,
        "edge_status": selection.edge_status,
        "bracket_low": selection.bracket_low, "bracket_high": selection.bracket_high,
        "bracket_weight": selection.bracket_weight,
        "winner_kind": selection.winner_kind,
    }
    if isinstance(selection, MaskedSelectionResult):
        common.update(
            best_error=selection.best_error, runner_up_error=selection.runner_up_error,
            masked_selection=selection, complete_selection=None)
    else:
        # Complete dense_selector result: derive best/runner errors from candidates.
        cands = sorted(selection.candidates, key=lambda c: (
            c.rms_rounded, c.max_abs_rounded, c.gain))
        best = None
        runner = None
        if cands:
            c0 = cands[0]
            best = MaskedError(gain=c0.gain, rms_db=c0.rms_db, max_abs_db=c0.max_abs_db,
                               rms_rounded=c0.rms_rounded, max_abs_rounded=c0.max_abs_rounded)
        if len(cands) > 1:
            c1 = cands[1]
            runner = MaskedError(gain=c1.gain, rms_db=c1.rms_db, max_abs_db=c1.max_abs_db,
                                 rms_rounded=c1.rms_rounded, max_abs_rounded=c1.max_abs_rounded)
        common.update(best_error=best, runner_up_error=runner,
                      masked_selection=None, complete_selection=selection)
    if not ok:
        common.update(status="refused", reason=reason, reasons=(reason,),
                      written_gain=None, ds=None, definition=None)
        return OperatingPointDecision(**common)
    assert law is not None
    common.update(status="selected", reason=None, reasons=(),
                  written_gain=int(law.written_gain), ds=int(law.ds),
                  definition=SELECTION_DEFINITION)
    return OperatingPointDecision(**common)


def resolve_operating_point(
    observations: SourceObservationSet | Sequence[SourceKnee] | Mapping[int, SourceKnee],
    grid: NeutralGrid,
    *,
    route: str | None = None,
    limits: OperatingLimits | None = None,
    policy: SelectionPolicy | None = None,
    clean_evidence: CleanEvidence | None = None,
) -> OperatingPointDecision:
    """Select effective Gain, written Gain, DS and Definition (no stock)."""
    if policy is None:
        policy = SelectionPolicy()
    if limits is None:
        limits = OperatingLimits()
    if not isinstance(grid, NeutralGrid):
        raise TypeError("grid must be a NeutralGrid")
    if route is None:
        route = grid.route
    if route != grid.route:
        raise ValueError(f"route {route!r} does not match grid route {grid.route!r}")

    obs_set: SourceObservationSet | None = None
    if isinstance(observations, SourceObservationSet):
        obs_set = observations
        knees = observations.source_knees()
        by_k = {int(k.k): k for k in knees}
        # Contradictory explicit validity is already rejected by the source stage.
    else:
        by_raw, knee_reason = dsel._validate_source_points(observations)
        if knee_reason is not None or by_raw is None:
            return _refused_operating_point(
                route=route, grid=grid, reason=knee_reason or "malformed_source_knees",
                limits=limits, policy=policy, clean_evidence=clean_evidence)
        by_k = by_raw
        knees = tuple(by_k[k] for k in KNEE_BINS if k in by_k)

    mask = tuple(k in by_k and by_k[k].ok for k in KNEE_BINS)
    valid_bins = tuple(k for k, ok in zip(KNEE_BINS, mask) if ok)
    bands = _band_support(set(valid_bins))
    conditioning = _conditioning_from_observations(obs_set, knees)
    invalid_reasons: tuple[tuple[int, str], ...] = tuple(
        (int(k), str((by_k.get(k).reason if by_k.get(k) is not None else None)
                     or (by_k.get(k).status if by_k.get(k) is not None else None)
                     or ("missing_source_knee" if by_k.get(k) is None else "invalid_source_knee")))
        for k in KNEE_BINS if k not in set(valid_bins))

    complete_evidence = len(valid_bins) == KNEE_COUNT and len(by_k) == KNEE_COUNT
    if complete_evidence:
        selection = dsel.select_and_link(grid, knees)
        if not selection.selected or selection.E is None:
            impossible = (
                f"complete evidence was rejected by the selector: {selection.reason}; "
                f"reasons={list(selection.reasons)}")
            return OperatingPointDecision(
                status="refused", reason=selection.reason or "selection_refused",
                reasons=tuple(selection.reasons) or (
                    selection.reason or "selection_refused",),
                tier="complete", route=route, grid_version=grid.grid_version,
                E=None, written_gain=None, ds=None, definition=None,
                law=None, mask=mask, valid_bins=valid_bins,
                invalid_bins=tuple(k for k in KNEE_BINS if k not in set(valid_bins)),
                invalid_reasons=invalid_reasons, evidence_count=KNEE_COUNT,
                min_valid=int(policy.min_valid), band_support=bands,
                distributed=bool(all(b.present for b in bands)),
                conditioning=conditioning,
                complete_knots=tuple(selection.complete_knots),
                incomplete_knots=tuple(selection.incomplete_knots),
                incomplete_missing_bins=tuple(selection.incomplete_missing_bins),
                n_candidates=int(selection.n_candidates), rms_db=selection.rms_db,
                max_abs_db=selection.max_abs_db, rms_rounded=selection.rms_rounded,
                max_abs_rounded=selection.max_abs_rounded,
                edge_status=selection.edge_status, bracket_low=selection.bracket_low,
                bracket_high=selection.bracket_high,
                bracket_weight=selection.bracket_weight,
                winner_kind=selection.winner_kind, best_error=None,
                runner_up_error=None, warnings=(), impossibility=impossible,
                clean_evidence=clean_evidence, limits=limits,
                complete_selection=selection)
        base = _decision_base(
            route=route, grid=grid, tier="complete", mask=mask,
            invalid_reasons=invalid_reasons, bands=bands,
            conditioning=conditioning, limits=limits, policy=policy,
            clean_evidence=clean_evidence)
        return _apply_screen_to_decision(
            base, selection=selection, tier="complete", limits=limits,
            policy=policy, warnings=())

    # ---- partial / absent evidence: never assume missing bands are clean ----
    if not valid_bins:
        positive_clean = bool(clean_evidence and clean_evidence.positive)
        missing_text = (
            "all 40 coordinates k=2..41 are unmeasured (no valid source knees); "
            "cannot constrain effective Gain or a frequency-dependent drive shape")
        if positive_clean:
            reason = "clean_evidence_without_measured_knees_cannot_constrain_frequency_shape"
            reasons = (
                "no_valid_source_knees", "clean_evidence_positive",
                "cannot_constrain_gain", "cannot_constrain_frequency_dependent_shape",
                "automatic_zero_drive_forbidden", "no_220hz_substitute",
            )
            impossibility = (
                missing_text + "; positive clean evidence is recorded, but no validated "
                "clean-source operating-point rule exists and automatic zero drive is "
                "forbidden")
        else:
            reason = "no_valid_source_knees_and_no_positive_clean_evidence"
            reasons = (
                "no_valid_source_knees", "no_positive_clean_evidence",
                "missing_frequency_support_all_bands", "cannot_constrain_gain",
                "cannot_constrain_frequency_dependent_shape", "no_220hz_substitute",
            )
            impossibility = (
                missing_text + "; a clean source needs positive clean evidence and a "
                "missing knee alone never establishes a clean response")
        warnings = _partial_warnings(
            knees, valid_bins, invalid_reasons, bands,
            conditioning.unresolved_onset_bins, selected=False)
        refusal = OperatingPointDecision(
            status="refused", reason=reason, reasons=reasons, tier="absent",
            route=route, grid_version=grid.grid_version, E=None, written_gain=None,
            ds=None, definition=None, law=None, mask=mask, valid_bins=valid_bins,
            invalid_bins=tuple(k for k in KNEE_BINS if k not in set(valid_bins)),
            invalid_reasons=invalid_reasons, evidence_count=0,
            min_valid=int(policy.min_valid), band_support=bands,
            distributed=bool(all(b.present for b in bands)),
            conditioning=conditioning, complete_knots=(),
            incomplete_knots=tuple(int(k.gain) for k in grid.knots
                                   if not k.complete),
            incomplete_missing_bins=(),
            n_candidates=0, rms_db=None, max_abs_db=None, rms_rounded=None,
            max_abs_rounded=None, edge_status=None, bracket_low=None,
            bracket_high=None, bracket_weight=None, winner_kind=None,
            best_error=None, runner_up_error=None, warnings=warnings,
            impossibility=impossibility, clean_evidence=clean_evidence,
            limits=limits)
        return refusal

    masked = select_effective_gain_masked(grid, knees, policy=policy)
    warnings = _partial_warnings(
        knees, valid_bins, invalid_reasons, bands,
        conditioning.unresolved_onset_bins, selected=masked.status == "selected")
    if masked.status != "selected" or masked.E is None:
        reason = masked.reason or "masked_selection_refused"
        reasons_list = list(masked.reasons or (reason,))
        if masked.status == "insufficient_evidence":
            reasons_list.extend(["cannot_constrain_gain"])
        reason_counts = {r: n for r, n in conditioning.invalid_reasons}
        missing_bands = [b.name for b in bands if not b.present]
        impossibility = (
            f"insufficient reliable evidence: {len(valid_bins)}/{KNEE_COUNT} valid "
            f"coordinates (minimum {policy.min_valid}); missing bands="
            f"{missing_bands or 'none'}; missing bins="
            f"{list(k for k in KNEE_BINS if k not in set(valid_bins))}; "
            f"observed invalid reasons={reason_counts}; "
            "220 Hz swell substitution and automatic zero drive are forbidden")
        return OperatingPointDecision(
            status="refused", reason=reason, reasons=tuple(dict.fromkeys(reasons_list)),
            tier="partial", route=route, grid_version=grid.grid_version,
            E=None, written_gain=None, ds=None, definition=None, law=None,
            mask=mask, valid_bins=valid_bins,
            invalid_bins=tuple(k for k in KNEE_BINS if k not in set(valid_bins)),
            invalid_reasons=invalid_reasons, evidence_count=len(valid_bins),
            min_valid=int(policy.min_valid), band_support=bands,
            distributed=bool(all(b.present for b in bands)),
            conditioning=conditioning, complete_knots=tuple(masked.complete_knots),
            incomplete_knots=tuple(masked.incomplete_knots),
            incomplete_missing_bins=tuple(masked.incomplete_missing_bins),
            n_candidates=int(masked.n_candidates), rms_db=masked.rms_db,
            max_abs_db=masked.max_abs_db, rms_rounded=masked.rms_rounded,
            max_abs_rounded=masked.max_abs_rounded,
            edge_status=masked.edge_status, bracket_low=masked.bracket_low,
            bracket_high=masked.bracket_high, bracket_weight=masked.bracket_weight,
            winner_kind=masked.winner_kind, best_error=masked.best_error,
            runner_up_error=masked.runner_up_error, warnings=warnings,
            impossibility=impossibility, clean_evidence=clean_evidence,
            limits=limits, masked_selection=masked)
    base = _decision_base(
        route=route, grid=grid, tier="partial", mask=mask,
        invalid_reasons=invalid_reasons, bands=bands,
        conditioning=conditioning, limits=limits, policy=policy,
        clean_evidence=clean_evidence)
    decision = _apply_screen_to_decision(
        base, selection=masked, tier="partial", limits=limits,
        policy=policy, warnings=warnings)
    if decision.status != "selected":
        return find_replace_decision(decision, impossibility=(
            f"partial evidence selected E={masked.E} but the operating point was refused: "
            f"{decision.reason}; missing bins="
            f"{list(k for k in KNEE_BINS if k not in set(valid_bins))}"))
    return decision


def find_replace_decision(decision: OperatingPointDecision, **updates: Any) -> OperatingPointDecision:
    from dataclasses import replace

    return replace(decision, **updates)


def _refused_operating_point(*, route: str, grid: NeutralGrid, reason: str,
                             limits: OperatingLimits, policy: SelectionPolicy,
                             clean_evidence: CleanEvidence | None) -> OperatingPointDecision:
    conditioning = ConditioningSummary(
        valid_count=0, invalid_count=KNEE_COUNT, invalid_reasons=(), quality_flags=(),
        retry_recovered_bins=(), unresolved_onset_bins=(), protocol_digest="",
        original_protocol_digest="", native_rate_hz=48000, kemper_rate_hz=44100,
        retry_attempted=False, retry_applied=False, retry_skipped_reason=None,
        retry_failure_reason=None)
    return OperatingPointDecision(
        status="refused", reason=reason, reasons=(reason,), tier="absent",
        route=route, grid_version=getattr(grid, "grid_version", None),
        E=None, written_gain=None, ds=None, definition=None, law=None,
        mask=(False,) * KNEE_COUNT, valid_bins=(),
        invalid_bins=KNEE_BINS, invalid_reasons=(), evidence_count=0,
        min_valid=int(policy.min_valid),
        band_support=_band_support(set()), distributed=False,
        conditioning=conditioning, complete_knots=(), incomplete_knots=(),
        incomplete_missing_bins=(), n_candidates=0, rms_db=None, max_abs_db=None,
        rms_rounded=None, max_abs_rounded=None, edge_status=None, bracket_low=None,
        bracket_high=None, bracket_weight=None, winner_kind=None, best_error=None,
        runner_up_error=None, warnings=(), impossibility=reason,
        clean_evidence=clean_evidence, limits=limits)


__all__ = [
    "BANDS", "BAND_DEFS", "MIN_VALID", "TIE_DECIMALS", "SELECTION_DEFINITION",
    "OperatingLimits", "SelectionPolicy", "CleanEvidence", "MaskedError",
    "FrequencyBandSupport", "ConditioningSummary", "MaskedCandidate",
    "MaskedSelectionResult", "OperatingPointDecision",
    "neutral_grid_from_v2", "operating_limits_from_v2",
    "select_effective_gain_masked", "resolve_operating_point",
]
