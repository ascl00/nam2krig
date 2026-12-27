#!/usr/bin/env python3
"""Drive-correction construction with explicit missing-point inference (93B).

This is a **proposal for validation in Task 93F**, not a promoted behaviour.
Complete evidence uses the existing dense drive law exactly::

    drive[k] = neutral_knee[k] - nam_knee[k]      for k = 2..41
    drive[k] = drive[41] * (1 + cos(pi * (k - 41) / 7)) / 2   for k = 42..47
    drive[0] = drive[1] = drive[48..255] = 0

For missing source coordinates (a measured knee was absent, invalid, ambiguous
or unresolved), the *measured corrections* are estimated as follows:

* interior gaps: linear interpolation of the measured correction between the
  nearest valid left and right neighbours (in bin/frequency order, which is
  linear on the Kemper grid);
* uncovered edges: hold the nearest valid correction (bass edge before the
  first valid bin, treble edge after the last valid bin).

Measured corrections are preserved bit-for-bit.  Missing source knees are never
filled or relabelled as measured; an explicit measured/inferred mask, per-bin
methods, missing reasons and ordered warnings record what happened.  The
normal expansion and half-cosine taper are preserved, including when bin 41
is inferred.  Fewer than two valid measured coordinates cannot constrain a
frequency-dependent correction shape and are refused with a specific reason.
No 220 Hz substitute, automatic zero drive or per-model exception is applied.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..dense_types import BIN_COUNT, BIN_HZ, KNEE_BINS, KNEE_COUNT, TAPER_BINS, TAPER_SPAN
from ..measure.source import (
    SourceObservationSet,
    validate_observation_records,
)
from ..stage_contracts import StageWarning, jsonable

DRIVE_PROPOSAL_STATUS = "pending_validation_93F"


@dataclass(frozen=True, kw_only=True)
class DriveInferenceResult:
    status: str                       # "supported" | "refused"
    reason: str | None
    reasons: tuple[str, ...]
    proposal: bool
    validation_status: str
    route: str | None
    E: int | None
    measured_mask: tuple[bool, ...]
    inferred_mask: tuple[bool, ...]
    source_valid_mask: tuple[bool, ...]
    drive_bins_db: tuple[float, ...] | None
    measured_corrections_db: tuple[float | None, ...]
    requested_drive_db: tuple[float, ...] | None
    taper_db: tuple[float, ...] | None
    bin_methods: tuple[str, ...] | None
    missing_bins: tuple[int, ...]
    missing_reasons: tuple[tuple[int, str], ...]
    unresolved_onset_bins: tuple[int, ...]
    warnings: tuple[StageWarning, ...]
    taper_provenance: dict[str, Any]
    impossibility: str | None = None

    @property
    def supported(self) -> bool:
        return self.status == "supported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "nam2krig.single-cell.drive-inference/1",
            "proposal": bool(self.proposal),
            "validation_status": self.validation_status,
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "route": self.route,
            "E": self.E,
            "measured_mask": [bool(v) for v in self.measured_mask],
            "inferred_mask": [bool(v) for v in self.inferred_mask],
            "source_valid_mask": [bool(v) for v in self.source_valid_mask],
            "drive_bins_db": (None if self.drive_bins_db is None
                              else [float(v) for v in self.drive_bins_db]),
            "measured_corrections_db": [
                None if v is None else float(v) for v in self.measured_corrections_db],
            "requested_drive_db": (None if self.requested_drive_db is None
                                   else [float(v) for v in self.requested_drive_db]),
            "taper_db": (None if self.taper_db is None
                         else [float(v) for v in self.taper_db]),
            "bin_methods": (None if self.bin_methods is None
                            else list(self.bin_methods)),
            "missing_bins": [int(k) for k in self.missing_bins],
            "missing_reasons": [[int(k), str(r)] for k, r in self.missing_reasons],
            "unresolved_onset_bins": [int(k) for k in self.unresolved_onset_bins],
            "warnings": [w.to_dict() for w in self.warnings],
            "taper_provenance": jsonable(self.taper_provenance),
            "impossibility": self.impossibility,
        }


def _validate_neutral(neutral_knees: Any) -> tuple[tuple[float, ...] | None, tuple[int, ...]]:
    if isinstance(neutral_knees, (str, bytes, bytearray)) or neutral_knees is None:
        raise ValueError("neutral_knees must be a 40-element sequence")
    try:
        raw = list(neutral_knees)
    except TypeError as exc:
        raise ValueError("neutral_knees must be a 40-element sequence") from exc
    if len(raw) != KNEE_COUNT:
        raise ValueError("neutral_knees must contain exactly 40 values")
    missing: list[int] = []
    values: list[float] = []
    for index, value in enumerate(raw):
        k = KNEE_BINS[index]
        if value is None:
            missing.append(k)
            values.append(0.0)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"neutral_knees[{index}] must be finite or None")
        number = float(value)
        if not math.isfinite(number):
            missing.append(k)
            values.append(0.0)
            continue
        values.append(number)
    if missing:
        return None, tuple(missing)
    return tuple(values), ()


def _taper_provenance() -> dict[str, Any]:
    return {
        "kind": "half_cosine_continuation",
        "formula": "d[41]*(1+cos(pi*(k-41)/7))/2",
        "anchor_bin": 41,
        "bins": list(TAPER_BINS),
        "measured": False,
        "stock_bins_zero": "0, 1, 48..255",
        "proposal_validation_status": DRIVE_PROPOSAL_STATUS,
    }


def build_drive_with_inferred_corrections(
    observations: SourceObservationSet | Sequence[Any],
    neutral_knees: Sequence[float],
    *,
    route: str | None = None,
    E: int | None = None,
    unresolved_onset_bins: Sequence[int] | None = None,
) -> DriveInferenceResult:
    """Build requested drive with explicit interpolation/hold of corrections."""
    if isinstance(observations, SourceObservationSet):
        records = observations.points
        obs_set: SourceObservationSet | None = observations
    else:
        records = validate_observation_records(observations)
        obs_set = None
    route_out = route if route is not None else (
        getattr(obs_set, "route", None) if obs_set is not None else None)
    E_out = None if E is None else int(E)

    neutral, missing_neutral = _validate_neutral(neutral_knees)
    valid_mask = tuple(bool(p.ok) for p in records)
    valid_bins = tuple(int(p.k) for p in records if p.ok)
    missing_bins = tuple(int(p.k) for p in records if not p.ok)
    missing_reasons = tuple(
        (int(p.k), str(p.reason or p.status or "invalid_source_knee"))
        for p in records if not p.ok)
    if unresolved_onset_bins is None:
        unresolved = tuple(
            int(p.k) for p in records
            if not p.ok and str(p.reason or "") in {
                "multiple_knee_slope_crossings", "ambiguous_crossing",
                "unreliable_crossing", "non_down_crossing"})
    else:
        unresolved = tuple(sorted({int(k) for k in unresolved_onset_bins}))

    def refused(reason: str, *extra: str, impossibility: str,
                warnings: Sequence[StageWarning] = ()) -> DriveInferenceResult:
        reasons = tuple(dict.fromkeys((reason,) + tuple(extra)))
        return DriveInferenceResult(
            status="refused", reason=reason, reasons=reasons, proposal=True,
            validation_status=DRIVE_PROPOSAL_STATUS, route=route_out, E=E_out,
            measured_mask=valid_mask, inferred_mask=tuple(not v for v in valid_mask),
            source_valid_mask=valid_mask, drive_bins_db=None,
            measured_corrections_db=(None,) * KNEE_COUNT,
            requested_drive_db=None, taper_db=None, bin_methods=None,
            missing_bins=missing_bins, missing_reasons=missing_reasons,
            unresolved_onset_bins=unresolved, warnings=tuple(warnings),
            taper_provenance=_taper_provenance(), impossibility=impossibility)

    if neutral is None:
        return refused(
            "neutral_knees_unavailable", "missing_neutral_knee",
            impossibility=(
                "neutral knee prediction is unavailable at bins "
                + ",".join(str(k) for k in missing_neutral)
                + "; drive corrections cannot be computed without the same-route neutral response"),
            warnings=(StageWarning(
                code="neutral_response_unavailable",
                stage="drive",
                observed="missing neutral bins " + ",".join(str(k) for k in missing_neutral),
                bins=missing_neutral,
                applicable_range="k=2..41",
                action="refuse drive construction; do not substitute another route",
                consequence=(
                    "The calibrated neutral response is unavailable; physical drive "
                    "corrections cannot be formed for this route."),),))
    if len(valid_bins) == 0:
        missing_text = (
            "no valid measured source knees at any of k=2..41; cannot constrain "
            "effective gain or a frequency-dependent drive correction shape")
        return refused(
            "no_valid_measured_knees", "cannot_constrain_frequency_dependent_shape",
            impossibility=missing_text + (
                "; a clean source needs positive clean evidence and automatic zero drive "
                "is forbidden"))
    if len(valid_bins) == 1:
        only = valid_bins[0]
        return refused(
            "insufficient_measured_knees_for_frequency_shape", "single_valid_bin",
            impossibility=(
                f"only one valid measured knee (k={only}) is available; a single correction "
                "cannot constrain a frequency-dependent drive shape across k=2..41 "
                "(missing bins=" + ",".join(str(k) for k in missing_bins) + ")"))

    neutral_map = {k: neutral[index] for index, k in enumerate(KNEE_BINS)}
    measured_corrections: list[float | None] = [None] * KNEE_COUNT
    drive_bins: list[float] = [0.0] * KNEE_COUNT
    methods: list[str] = ["missing"] * KNEE_COUNT
    for index, point in enumerate(records):
        if point.ok:
            correction = float(neutral_map[int(point.k)]) - float(point.knee_dbfs)
            measured_corrections[index] = correction
            drive_bins[index] = correction
            methods[index] = "measured"

    valid_index = {k: index for index, k in enumerate(KNEE_BINS) if records[index].ok}
    sorted_valid = sorted(valid_index)
    warnings: list[StageWarning] = []
    missing_reason = {k: r for k, r in missing_reasons}

    # Group contiguous missing runs in ascending k order.
    runs: list[tuple[int, int]] = []
    start = None
    prev = None
    for k in missing_bins:
        if start is None:
            start = prev = k
        elif k == prev + 1:
            prev = k
        else:
            runs.append((start, prev))
            start = prev = k
    if start is not None and prev is not None:
        runs.append((start, prev))

    for run_start, run_end in runs:
        run_bins = tuple(range(run_start, run_end + 1))
        left = max((k for k in sorted_valid if k < run_start), default=None)
        right = min((k for k in sorted_valid if k > run_end), default=None)
        reason_summary = ";".join(
            f"k={k}:{missing_reason.get(k, 'invalid_source_knee')}" for k in run_bins)
        hz_start, hz_end = run_bins[0] * BIN_HZ, run_bins[-1] * BIN_HZ
        if left is not None and right is not None:
            c_left = drive_bins[valid_index[left]]
            c_right = drive_bins[valid_index[right]]
            for k in run_bins:
                weight = (k - left) / float(right - left)
                value = c_left + weight * (c_right - c_left)
                drive_bins[KNEE_BINS.index(k)] = value
                methods[KNEE_BINS.index(k)] = "linear_interpolation"
            warnings.append(StageWarning(
                code="drive_corrections_interpolated",
                stage="drive",
                observed=(
                    f"{len(run_bins)} missing bin(s) {list(run_bins)}; {reason_summary}"),
                bins=run_bins,
                ranges_hz=((hz_start, hz_end),),
                applicable_range=f"k={run_start}..{run_end} ({hz_start:.2f}..{hz_end:.2f} Hz)",
                action=(
                    f"linearly interpolate measured drive corrections between valid "
                    f"neighbours k={left} and k={right}; preserve measured bins and taper"),
                consequence=(
                    f"Breakup at {run_start}..{run_end} ({hz_start:.0f}..{hz_end:.0f} Hz) "
                    "was not measured; the drive correction is estimated from neighbouring "
                    "bands and response in this band may differ. Missing bands are not "
                    "assumed clean."),
            ))
        elif right is not None:
            nearest = drive_bins[valid_index[right]]
            for k in run_bins:
                drive_bins[KNEE_BINS.index(k)] = nearest
                methods[KNEE_BINS.index(k)] = "edge_hold_nearest"
            warnings.append(StageWarning(
                code="drive_correction_edge_held_bass",
                stage="drive",
                observed=(
                    f"{len(run_bins)} missing low bin(s) {list(run_bins)}; {reason_summary}"),
                bins=run_bins,
                ranges_hz=((hz_start, hz_end),),
                applicable_range=f"k={run_start}..{run_end} ({hz_start:.2f}..{hz_end:.2f} Hz)",
                action=(
                    f"hold the nearest measured drive correction from k={right} across "
                    "the uncovered bass edge; preserve measured bins and taper"),
                consequence=(
                    f"Low-frequency breakup below {hz_end:.0f} Hz was not measured; "
                    "the drive correction is held from the nearest measured band. "
                    "Bass response may differ."),
            ))
        else:
            assert left is not None
            nearest = drive_bins[valid_index[left]]
            for k in run_bins:
                drive_bins[KNEE_BINS.index(k)] = nearest
                methods[KNEE_BINS.index(k)] = "edge_hold_nearest"
            warnings.append(StageWarning(
                code="drive_correction_edge_held_treble",
                stage="drive",
                observed=(
                    f"{len(run_bins)} missing high bin(s) {list(run_bins)}; {reason_summary}"),
                bins=run_bins,
                ranges_hz=((hz_start, hz_end),),
                applicable_range=f"k={run_start}..{run_end} ({hz_start:.2f}..{hz_end:.2f} Hz)",
                action=(
                    f"hold the nearest measured drive correction from k={left} across "
                    "the uncovered treble edge; preserve measured bins and taper"),
                consequence=(
                    f"High-frequency breakup above {hz_start:.0f} Hz was not measured; "
                    "the drive correction is held from the nearest measured band. "
                    "Treble response may differ."),
            ))

    if unresolved:
        bins = tuple(sorted(set(int(k) for k in unresolved)))
        warnings.append(StageWarning(
            code="unresolved_onset_used_for_interpolation",
            stage="drive",
            observed="ambiguous onset bins " + ",".join(str(k) for k in bins),
            bins=bins,
            ranges_hz=((bins[0] * BIN_HZ, bins[-1] * BIN_HZ),) if bins else (),
            applicable_range="k=2..41",
            action=(
                "retain the unresolved onset as unmeasured and include it in the "
                "explicit interpolation/edge-hold mask"),
            consequence=(
                "Ambiguous breakup onset evidence at "
                + ",".join(str(k) for k in bins)
                + " remains unresolved; the correction there is an explicit proposal, not a "
                "measured knee."),
        ))

    top = drive_bins[-1]
    taper = tuple(
        float(top * (1.0 + math.cos(math.pi * (k - 41) / TAPER_SPAN)) / 2.0)
        for k in TAPER_BINS
    )
    requested = [0.0] * BIN_COUNT
    for index, coordinate in enumerate(KNEE_BINS):
        requested[coordinate] = float(drive_bins[index])
    for coordinate, value in zip(TAPER_BINS, taper, strict=True):
        requested[coordinate] = float(value)
    requested[0] = requested[1] = 0.0
    # Bins 48..255 remain exact 0.0.
    inferred_mask = tuple(not v for v in valid_mask)
    return DriveInferenceResult(
        status="supported", reason=None, reasons=(), proposal=True,
        validation_status=DRIVE_PROPOSAL_STATUS, route=route_out, E=E_out,
        measured_mask=valid_mask, inferred_mask=inferred_mask,
        source_valid_mask=valid_mask, drive_bins_db=tuple(drive_bins),
        measured_corrections_db=tuple(measured_corrections),
        requested_drive_db=tuple(requested), taper_db=tuple(taper),
        bin_methods=tuple(methods), missing_bins=missing_bins,
        missing_reasons=missing_reasons, unresolved_onset_bins=unresolved,
        warnings=tuple(warnings), taper_provenance=_taper_provenance(),
        impossibility=None)


__all__ = [
    "DRIVE_PROPOSAL_STATUS", "DriveInferenceResult",
    "build_drive_with_inferred_corrections",
]
