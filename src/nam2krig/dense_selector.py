#!/usr/bin/env python3
"""Pure deterministic single-cell Gain selector and fixed Gain/DS law.

This module is additive and side-effect free.  It does not import the research
tree, touch the filesystem, render audio or change any production default.
It exists beside the v1 dense path so that the Task 87/88 selection and law can
be replayed from archived neutral-grid and NAM observations without invoking
archived writer scripts.

Two independent pure concerns live here:

* :func:`select_effective_gain` implements the frozen Task 77/79C/84C strict
  selection rule on a route-specific DS 8192 neutral grid.  Complete 40-bin
  knots are retained exactly; interpolation is restricted to 25-Gain steps
  between adjacent complete knots with no incomplete grid knot between.  No
  knee is invented or substituted and missing/invalid support returns an
  explicit refusal with ``production_fallback=True``.
* :func:`effective_law` implements the frozen Task 85C C1 integer/rational
  redistribution law from effective Gain ``E`` to Definition Sense ``DS`` and
  linked written Gain.  All rounding is exact rational nearest-half-up with no
  double rounding.  ``E`` outside the measured 2000..15000 domain is flagged and
  refused by :func:`select_and_link` rather than silently extrapolated.

The 85A measured piecewise shift model is exposed only as an explicitly
labelled sensitivity helper (:func:`measured_alternative_shift_db`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

BINARY_RATE_HZ = 44100
BIN_HZ = BINARY_RATE_HZ / 512.0
KNEE_BINS: tuple[int, ...] = tuple(range(2, 42))
KNEE_COUNT = len(KNEE_BINS)
GAIN_STEP = 25
SELECTION_DS = 8192
SELECTION_DEFINITION = 8192
DS_BASE = 8192
DS_MAX = 16383
SHIFT_GAIN_REFERENCE = 12000
DS_NUMERATOR = 3072
DS_DENOMINATOR = 925
LAW_VALIDATED_DOMAIN = (2000, 15000)
LAW_DOMAIN_TEXT = "2000..15000 inclusive (Task 87 law_table.csv domain)"
TIE_DECIMALS = 12

#: Route-specific Task 87 selection grids.  These pin the expected grid
#: *version* and known measured grid gains; ``select_effective_gain`` verifies
#: that a supplied grid is labelled for the same route/grid version and that
#: no gain is interpolated through a hole.
ROUTE_GRID_SPECS: dict[str, dict[str, Any]] = {
    "C80": {
        "route": "C80",
        "grid_version": "task87-base-ds8192-c80/v1",
        "ds": SELECTION_DS,
        "definition": SELECTION_DEFINITION,
        "known_grid_gains": (4000, 5000, 6000, 8000, 10000, 12000, 13500),
        "complete_measured_knots": (6000, 8000, 10000, 12000, 13500),
        "lower_incomplete_knots": (4000, 5000),
    },
    "Direct": {
        "route": "Direct",
        "grid_version": "task87-base-ds8192-direct/v1",
        "ds": SELECTION_DS,
        "definition": SELECTION_DEFINITION,
        "known_grid_gains": (4000, 5000, 6000, 8000, 10000, 12000, 13500, 15000),
        "complete_measured_knots": (6000, 8000, 10000, 12000, 13500, 15000),
        "lower_incomplete_knots": (4000, 5000),
    },
}

#: Task 85A measured piecewise DS shift nodes (sensitivity check only, never a
#: production law or a source of selector inputs).
MEASURED_ALTERNATIVE_DS_NODES: tuple[tuple[int, Fraction], ...] = (
    (8192, Fraction(0)),
    (11264, Fraction(922)),
    (14336, Fraction(1842)),
    (16383, Fraction(4911, 2)),
)


class DenseSelectorError(ValueError):
    """Malformed internal shape passed to a pure selector helper."""


@dataclass(frozen=True, kw_only=True)
class SourceKnee:
    """One frozen/measured NAM source knee at exact KRIG bin frequency."""

    k: int
    hz: float
    status: str
    knee_dbfs: float | None
    valid: bool
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return (
            self.valid
            and self.status in ("ok", "valid")
            and self.knee_dbfs is not None
            and isinstance(self.knee_dbfs, (int, float))
            and not isinstance(self.knee_dbfs, bool)
            and math.isfinite(float(self.knee_dbfs))
        )


@dataclass(frozen=True, kw_only=True)
class NeutralKnot:
    """One neutral-grid knot at DS 8192.

    ``values`` has exactly 40 entries in bin order k=2..41.  A ``None`` entry
    explicitly marks an unavailable/invalid knee (never zero).  ``status`` and
    ``reason`` may carry the archived measurement status; any ``None`` or a
    non-ok status makes the knot incomplete and it can never be interpolated
    across or used as an interpolation endpoint.
    """

    gain: int
    values: tuple[float | None, ...]
    status: str = "ok"
    reason: str | None = None

    @property
    def complete(self) -> bool:
        return (
            self.status in ("ok", "valid")
            and len(self.values) == KNEE_COUNT
            and all(
                v is not None
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                for v in self.values
            )
        )

    def missing_bins(self) -> tuple[int, ...]:
        bad: list[int] = []
        for index, k in enumerate(KNEE_BINS):
            value = self.values[index] if index < len(self.values) else None
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
                bad.append(k)
            elif not math.isfinite(float(value)):
                bad.append(k)
        return tuple(bad)


@dataclass(frozen=True, kw_only=True)
class NeutralGrid:
    """Route-specific neutral grid measured at Definition Sense 8192."""

    route: str
    ds: int
    definition: int
    grid_version: str
    knots: tuple[NeutralKnot, ...]

    def knot(self, gain: int) -> NeutralKnot | None:
        return next((k for k in self.knots if k.gain == int(gain)), None)


@dataclass(frozen=True, kw_only=True)
class GainCandidate:
    gain: int
    rms_db: float
    max_abs_db: float
    rms_rounded: float
    max_abs_rounded: float
    bracket_low: int
    bracket_high: int
    bracket_weight: float
    exact_complete_knot: bool


@dataclass(frozen=True, kw_only=True)
class LawResult:
    E: int
    ds: int
    written_gain: int
    shift_target: int
    actual_shift_estimate: float
    actual_shift_fraction: Fraction
    residual_exact: float
    residual_written_minus_12000: int
    ds_activated: bool
    ds_saturated: bool
    within_validated_domain: bool


@dataclass(frozen=True, kw_only=True)
class SelectionResult:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    route: str | None
    grid_version: str | None
    selection_ds: int
    selection_definition: int
    E: int | None
    law: LawResult | None
    complete_knots: tuple[int, ...]
    incomplete_knots: tuple[int, ...]
    incomplete_missing_bins: tuple[tuple[int, tuple[int, ...]], ...]
    source_missing_bins: tuple[int, ...]
    source_invalid_bins: tuple[int, ...]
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
    candidates: tuple[GainCandidate, ...]
    production_fallback: bool
    tie_break: str = (
        "round(RMS,12) asc, round(max_abs,12) asc, lower Gain asc"
    )

    @property
    def selected(self) -> bool:
        return self.status == "selected"


def _reject_reason(status: str, reason: str, *extra: str, **kwargs: Any) -> SelectionResult:
    reasons = tuple(dict.fromkeys((reason,) + extra))
    base = dict(
        status=status, reason=reason, reasons=reasons, route=None,
        grid_version=None, selection_ds=SELECTION_DS,
        selection_definition=SELECTION_DEFINITION, E=None, law=None,
        complete_knots=(), incomplete_knots=(),
        incomplete_missing_bins=(), source_missing_bins=(),
        source_invalid_bins=(), n_candidates=0, rms_db=None, max_abs_db=None,
        rms_rounded=None, max_abs_rounded=None, edge_status=None,
        bracket_low=None, bracket_high=None, bracket_weight=None,
        winner_kind=None, candidates=(), production_fallback=True,
    )
    base.update(kwargs)
    return SelectionResult(**base)


def _validate_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DenseSelectorError(f"{label} must be an integer")
    return int(value)


def _validate_grid(grid: Any) -> tuple[str | None, str | None]:
    if not isinstance(grid, NeutralGrid):
        return None, "malformed_grid"
    if grid.route not in ROUTE_GRID_SPECS:
        return None, "unsupported_route"
    spec = ROUTE_GRID_SPECS[grid.route]
    if grid.grid_version != spec["grid_version"]:
        return None, "grid_version_mismatch"
    if grid.ds != SELECTION_DS:
        return None, "unsupported_selection_ds"
    if grid.definition != SELECTION_DEFINITION:
        return None, "unsupported_selection_definition"
    seen: set[int] = set()
    for knot in grid.knots:
        if not isinstance(knot, NeutralKnot):
            return None, "malformed_grid"
        if isinstance(knot.gain, bool) or not isinstance(knot.gain, int):
            return None, "malformed_grid"
        if knot.gain in seen:
            return None, "duplicate_grid_gain"
        seen.add(knot.gain)
        if len(knot.values) != KNEE_COUNT:
            return None, "malformed_grid_knot_width"
    if not grid.knots:
        return None, "empty_neutral_grid"
    return grid.route, None


def _validate_source_points(points: Any) -> tuple[dict[int, SourceKnee] | None, str | None]:
    if isinstance(points, Mapping):
        raw = list(points.values())
    elif isinstance(points, (str, bytes, bytearray)):
        return None, "malformed_source_knees"
    else:
        try:
            raw = list(points)
        except TypeError:
            return None, "malformed_source_knees"
    by_k: dict[int, SourceKnee] = {}
    for item in raw:
        if not isinstance(item, SourceKnee):
            return None, "malformed_source_knees"
        if isinstance(item.k, bool) or not isinstance(item.k, int):
            return None, "malformed_source_knees"
        if item.k not in KNEE_BINS:
            return None, "unexpected_source_knee_bin"
        if item.k in by_k:
            return None, "duplicate_source_knee_bin"
        if isinstance(item.hz, bool) or not isinstance(item.hz, (int, float)):
            return None, "malformed_source_knee_hz"
        if float(item.hz) != float(item.k * BIN_HZ):
            return None, "wrong_source_knee_frequency"
        if not isinstance(item.status, str):
            return None, "malformed_source_knees"
        if item.knee_dbfs is not None:
            if isinstance(item.knee_dbfs, bool) or not isinstance(item.knee_dbfs, (int, float)):
                return None, "malformed_source_knee_value"
            if not math.isfinite(float(item.knee_dbfs)):
                return None, "nonfinite_source_knee_value"
        by_k[item.k] = item
    return by_k, None


def _knee_refusal_details(by_k: Mapping[int, SourceKnee]
                          ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    missing: list[int] = []
    invalid: list[int] = []
    reasons: list[str] = []
    for k in KNEE_BINS:
        item = by_k.get(k)
        if item is None:
            missing.append(k)
            continue
        if not item.ok:
            invalid.append(k)
            reasons.append(item.reason or item.status or "invalid_source_knee")
    if missing:
        reasons.append("missing_source_knee")
    if invalid:
        reasons.append("invalid_source_knee")
    return tuple(missing), tuple(invalid), tuple(dict.fromkeys(reasons))


def _round_half_up(x: Fraction) -> int:
    if not isinstance(x, Fraction):
        raise DenseSelectorError("half-up rounding requires an exact Fraction")
    if x < 0:
        # Symmetric nearest-half-up (ties away from zero) for completeness; the frozen law inputs
        # are non-negative in its validated domain.
        return -int((-x + Fraction(1, 2)) // 1)
    return int((x + Fraction(1, 2)) // 1)


def round_half_up_fraction(value: Fraction) -> int:
    """Exact rational nearest integer, ties away from zero (half-up for >=0)."""
    return _round_half_up(value)


def effective_law(effective_gain: int) -> LawResult:
    """Apply the frozen Task 85C C1 Gain/DS redistribution law exactly.

    ``E`` must be a non-negative integer.  The formula is evaluated exactly in
    rational arithmetic with nearest-half-up at each integer rounding step and
    no double rounding.  Values outside 2000..15000 are marked
    ``within_validated_domain=False``; callers choosing operating points must
    refuse them rather than extrapolate.
    """
    if isinstance(effective_gain, bool) or not isinstance(effective_gain, int):
        raise DenseSelectorError("effective Gain E must be an integer")
    E = int(effective_gain)
    if E < 0:
        raise DenseSelectorError("effective Gain E must be non-negative")
    shift_target = max(0, E - SHIFT_GAIN_REFERENCE)
    raw_ds = Fraction(shift_target * DS_NUMERATOR, DS_DENOMINATOR)
    ds_raw = DS_BASE + _round_half_up(raw_ds)
    ds = min(DS_MAX, ds_raw)
    actual = Fraction((ds - DS_BASE) * DS_DENOMINATOR, DS_NUMERATOR)
    written = _round_half_up(Fraction(E) - actual)
    residual_exact = Fraction(E) - actual - SHIFT_GAIN_REFERENCE
    return LawResult(
        E=E,
        ds=int(ds),
        written_gain=int(written),
        shift_target=int(shift_target),
        actual_shift_estimate=float(actual),
        actual_shift_fraction=actual,
        residual_exact=float(residual_exact),
        residual_written_minus_12000=int(written - SHIFT_GAIN_REFERENCE),
        ds_activated=bool(ds != DS_BASE),
        ds_saturated=bool(ds == DS_MAX),
        within_validated_domain=bool(
            LAW_VALIDATED_DOMAIN[0] <= E <= LAW_VALIDATED_DOMAIN[1]),
    )


def measured_alternative_shift_db(ds: int) -> Fraction:
    """Task 85A measured piecewise DS shift, sensitivity check ONLY.

    Not a production law and never used by :func:`effective_law` or selection.
    Linear interpolation over the frozen 85A piecewise nodes, with explicit
    refusal outside 8192..16383.
    """
    ds_i = _validate_int(ds, "ds")
    if not (DS_BASE <= ds_i <= DS_MAX):
        raise DenseSelectorError("DS outside validated 85A piecewise node range 8192..16383")
    nodes = MEASURED_ALTERNATIVE_DS_NODES
    for (x0, y0), (x1, y1) in zip(nodes, nodes[1:]):
        if x0 <= ds_i <= x1:
            if ds_i == x0:
                return y0
            if ds_i == x1:
                return y1
            return y0 + Fraction(ds_i - x0, x1 - x0) * (y1 - y0)
    raise DenseSelectorError("unreachable DS node bracket")


def select_effective_gain(grid: NeutralGrid, source_knees: Sequence[SourceKnee] | Mapping[int, SourceKnee]
                          ) -> SelectionResult:
    """Deterministically select effective Gain E from frozen observations.

    The selector consumes only the supplied DS 8192 neutral grid and exactly 40
    valid source knees at k=2..41 (exact k*44100/512 Hz).  It never reads an
    archived selected Gain.  Missing/invalid NAM support or an incomplete grid
    yields an explicit refusal with ``production_fallback=True``.
    """
    route, grid_reason = _validate_grid(grid)
    if grid_reason is not None:
        return _reject_reason("refused", grid_reason,
                              route=getattr(grid, "route", None),
                              grid_version=getattr(grid, "grid_version", None))
    assert route is not None
    by_k, knee_reason = _validate_source_points(source_knees)
    if knee_reason is not None or by_k is None:
        return _reject_reason("refused", knee_reason or "malformed_source_knees",
                              route=route, grid_version=grid.grid_version)
    missing_bins, invalid_bins, detail_reasons = _knee_refusal_details(by_k)
    if missing_bins or invalid_bins:
        return _reject_reason(
            "refused", "incomplete_or_invalid_source_knees", *detail_reasons,
            route=route, grid_version=grid.grid_version,
            source_missing_bins=missing_bins, source_invalid_bins=invalid_bins,
        )

    complete: list[int] = []
    incomplete: list[int] = []
    incomplete_missing: list[tuple[int, tuple[int, ...]]] = []
    for knot in sorted(grid.knots, key=lambda k: k.gain):
        if knot.complete:
            complete.append(int(knot.gain))
        else:
            incomplete.append(int(knot.gain))
            incomplete_missing.append((int(knot.gain), knot.missing_bins() or KNEE_BINS))
    per_source_incomplete: tuple[tuple[int, tuple[int, ...]], ...] = tuple(incomplete_missing)
    if not complete:
        return _reject_reason(
            "refused", "no_complete_neutral_knot",
            route=route, grid_version=grid.grid_version,
            complete_knots=(), incomplete_knots=tuple(incomplete),
            incomplete_missing_bins=per_source_incomplete,
            source_missing_bins=(), source_invalid_bins=(),
        )

    complete_set = set(complete)
    incomplete_set = set(incomplete)
    grid_by_gain = {int(k.gain): k for k in grid.knots}
    nam_values = [float(by_k[k].knee_dbfs) for k in KNEE_BINS]  # validated finite

    candidates: list[tuple[GainCandidate, tuple[float, ...]]] = []

    def add_candidate(gain: int, a: int, b: int, weight: float,
                      exact: bool) -> None:
        va = grid_by_gain[a].values
        vb = grid_by_gain[b].values
        d: list[float] = []
        for index in range(KNEE_COUNT):
            na = va[index]
            nb = vb[index]
            if na is None or nb is None:
                return
            if exact:
                nv = float(na)
            else:
                nv = float(na) + weight * (float(nb) - float(na))
            d.append(nv - nam_values[index])
        rms = math.sqrt(sum(v * v for v in d) / KNEE_COUNT)
        mx = max(abs(v) for v in d)
        candidates.append((GainCandidate(
            gain=int(gain), rms_db=float(rms), max_abs_db=float(mx),
            rms_rounded=round(float(rms), TIE_DECIMALS),
            max_abs_rounded=round(float(mx), TIE_DECIMALS),
            bracket_low=int(a), bracket_high=int(b),
            bracket_weight=float(weight), exact_complete_knot=bool(exact),
        ), tuple(d)))

    for g in complete:
        add_candidate(g, g, g, 0.0, True)

    # Interpolate only inside adjacent complete pairs that contain no
    # incomplete grid knot strictly between them.  Exact complete knots are
    # already retained above and never duplicated by an interpolation.
    for a, b in zip(complete, complete[1:]):
        if any(a < x < b for x in incomplete_set):
            continue
        for g in range(a + GAIN_STEP, b, GAIN_STEP):
            weight = (g - a) / float(b - a)
            add_candidate(g, a, b, weight, False)

    if not candidates:
        return _reject_reason(
            "refused", "no_candidate_gain", route=route,
            grid_version=grid.grid_version, complete_knots=tuple(complete),
            incomplete_knots=tuple(incomplete),
            incomplete_missing_bins=per_source_incomplete,
        )

    candidates.sort(key=lambda item: (
        item[0].rms_rounded, item[0].max_abs_rounded, item[0].gain))
    win, _win_d = candidates[0]
    E = int(win.gain)
    law = effective_law(E)
    if not law.within_validated_domain:
        return _reject_reason(
            "refused", "law_domain_unvalidated", route=route,
            grid_version=grid.grid_version, complete_knots=tuple(complete),
            incomplete_knots=tuple(incomplete),
            incomplete_missing_bins=per_source_incomplete,
            n_candidates=len(candidates),
            candidates=tuple(c for c, _ in candidates),
        )
    gmin, gmax = min(complete), max(complete)
    if E == gmin:
        edge = "lower_edge"
    elif E == gmax:
        edge = "upper_edge"
    else:
        edge = "inside"
    return SelectionResult(
        status="selected", reason=None, reasons=(), route=route,
        grid_version=grid.grid_version, selection_ds=SELECTION_DS,
        selection_definition=SELECTION_DEFINITION, E=E, law=law,
        complete_knots=tuple(complete), incomplete_knots=tuple(incomplete),
        incomplete_missing_bins=per_source_incomplete,
        source_missing_bins=(), source_invalid_bins=(),
        n_candidates=len(candidates), rms_db=win.rms_db,
        max_abs_db=win.max_abs_db, rms_rounded=win.rms_rounded,
        max_abs_rounded=win.max_abs_rounded, edge_status=edge,
        bracket_low=win.bracket_low, bracket_high=win.bracket_high,
        bracket_weight=win.bracket_weight,
        winner_kind="exact_complete_knot" if win.exact_complete_knot
        else "interpolated_between_complete_knots",
        candidates=tuple(c for c, _ in candidates),
        production_fallback=False,
    )


def select_and_link(grid: NeutralGrid, source_knees: Sequence[SourceKnee] | Mapping[int, SourceKnee]
                    ) -> SelectionResult:
    """Selector that always attaches the frozen law result to a winner.

    Kept as a separate named entry point so callers cannot accidentally treat
    selection as permission to extrapolate the law: a selected E outside the
    validated 2000..15000 domain yields an explicit refusal.
    """
    return select_effective_gain(grid, source_knees)


__all__ = [
    "BINARY_RATE_HZ",
    "BIN_HZ",
    "KNEE_BINS",
    "KNEE_COUNT",
    "GAIN_STEP",
    "SELECTION_DS",
    "SELECTION_DEFINITION",
    "DS_BASE",
    "DS_MAX",
    "SHIFT_GAIN_REFERENCE",
    "LAW_VALIDATED_DOMAIN",
    "ROUTE_GRID_SPECS",
    "MEASURED_ALTERNATIVE_DS_NODES",
    "DenseSelectorError",
    "SourceKnee",
    "NeutralKnot",
    "NeutralGrid",
    "GainCandidate",
    "LawResult",
    "SelectionResult",
    "round_half_up_fraction",
    "effective_law",
    "measured_alternative_shift_db",
    "select_effective_gain",
    "select_and_link",
]
