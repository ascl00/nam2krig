#!/usr/bin/env python3
"""Effective Gain, written Gain, DS and Definition selection (Task 93B).

Owns the complete and partial-evidence single-cell selector, the fixed
Gain/DS redistribution law, tie-breaking, rounding, legal saturation and
linked controls.  No file access, rendering, CLI or report formatting lives
here.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..measure.source import (
    KNEE_BINS,
    KNEE_COUNT,
    KNEE_HZ,
    SourceObservationSet,
    UNRESOLVED_ONSET_REASONS,
)
from ..stage_contracts import StageWarning, jsonable
from .contracts import ControlAdjustment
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



@dataclass(frozen=True, kw_only=True)
class SelectorLawResult:
    """The selector's frozen law projection (original dense_selector shape)."""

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




BINARY_RATE_HZ = 44100


BIN_HZ = BINARY_RATE_HZ / 512.0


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
            if (value is None or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))):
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
            nv = float(na) if exact else float(na) + weight * (float(nb) - float(na))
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
    if gmin == E:
        edge = "lower_edge"
    elif gmax == E:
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




def effective_law(effective_gain: int) -> SelectorLawResult:
    """Selector law projection computed from the canonical linked law."""
    try:
        law = apply_linked_law(effective_gain)
    except CompositionRefusal as exc:
        raise DenseSelectorError(str(exc)) from exc
    return SelectorLawResult(
        E=law.E, ds=law.ds, written_gain=law.written_gain,
        shift_target=law.shift_target,
        actual_shift_estimate=law.actual_shift_estimate,
        actual_shift_fraction=law.actual_shift_fraction,
        residual_exact=law.residual_exact,
        residual_written_minus_12000=law.residual_written_minus_12000,
        ds_activated=law.ds_activated, ds_saturated=law.ds_saturated,
        within_validated_domain=law.within_validated_domain,
    )


BANDS: tuple[tuple[str, int, int], ...] = (
    ("low_k2_10", 2, 10),
    ("mid_k11_23", 11, 23),
    ("high_k24_41", 24, 41),
)


BAND_DEFS = BANDS


MIN_VALID = 20


TIE_DECIMALS = TIE_DECIMALS


SELECTION_DEFINITION = int(SELECTION_DEFINITION)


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
    knots: list[NeutralKnot] = []
    for knot in grid.knots:
        values = tuple(knot.values_dbfs)
        complete = bool(knot.complete and len(values) == KNEE_COUNT
                        and all(v is not None and math.isfinite(float(v)) for v in values))
        reason = None
        if not complete and knot.missing_bins:
            reason = ("missing_neutral_knee_bin_"
                      + "_".join(str(k) for k in knot.missing_bins))
        knots.append(NeutralKnot(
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
    route, grid_reason = _validate_grid(grid)
    by_k, knee_reason = _validate_source_points(source_knees)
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
        for gain in range(a + GAIN_STEP, b, GAIN_STEP):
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
    law = effective_law(E)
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
    law = selection.law or effective_law(E)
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
        by_raw, knee_reason = _validate_source_points(observations)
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
        selection = select_and_link(grid, knees)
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
    "AMP_UNITS_PER_DB",
    "BANDS",
    "BAND_DEFS",
    "BINARY_RATE_HZ",
    "BIN_HZ",
    "CleanEvidence",
    "ConditioningSummary",
    "ControlAdjustment",
    "DELIVERY_MAX_E",
    "DELIVERY_POLICY",
    "DS_BASE",
    "DS_MAX",
    "DS_SATURATION_START_E",
    "DenseSelectorError",
    "FIELD_MAX",
    "FIELD_MIN",
    "FIXED_AMP_VOLUME",
    "FIXED_DEFINITION",
    "FIXED_RIG_VOLUME",
    "FrequencyBandSupport",
    "GAIN_STEP",
    "GainCandidate",
    "KNEE_BINS",
    "KNEE_COUNT",
    "LAW_DOMAIN_END",
    "LAW_DOMAIN_START",
    "LAW_VALIDATED_DOMAIN",
    "LAW_VERSION",
    "LawResult",
    "MEASURED_ALTERNATIVE_DS_NODES",
    "MIN_VALID",
    "MaskedCandidate",
    "MaskedError",
    "MaskedSelectionResult",
    "NeutralGrid",
    "NeutralKnot",
    "OperatingLimits",
    "OperatingPointDecision",
    "ROUNDING",
    "ROUTE_GRID_SPECS",
    "SELECTION_DEFINITION",
    "SELECTION_DS",
    "SHIFT_GAIN_REFERENCE",
    "SHIPPED_GATE_PLAYBACK",
    "SelectionPolicy",
    "SelectionResult",
    "SelectorLawResult",
    "SourceKnee",
    "TIE_DECIMALS",
    "UNIT_1408_0_EXPECTED",
    "apply_linked_law",
    "delivery_refusal_reason",
    "effective_law",
    "measured_alternative_shift_db",
    "neutral_grid_from_v2",
    "operating_limits_from_v2",
    "resolve_operating_point",
    "round_half_up_fraction",
    "select_and_link",
    "select_effective_gain",
    "select_effective_gain_masked",
]


# --------------------------------------------------------------------------- delivery policy trace helper
def delivery_check(route_obj: Any, E: int) -> dict[str, Any] | None:
    try:
        law = apply_linked_law(int(E))
    except CompositionRefusal as exc:
        return {"status": "refused", "code": exc.code, "detail": exc.detail}
    law_obj = route_obj.operating_law
    refusal = delivery_refusal_reason(
        law,
        delivery_max_e=int(law_obj.delivery_max_E),
        ds_saturation_start_e=int(law_obj.ds_saturation_start_E),
        domain_start=int(law_obj.domain_start),
        domain_end=int(law_obj.domain_end),
    )
    return {
        "status": "refused" if refusal else "within_delivery_policy",
        "code": refusal[0] if refusal else None,
        "detail": refusal[1] if refusal else None,
        "linked_law": law.to_dict(),
        "ds_legal_saturation": bool(law.ds_legal_saturation),
        "ds_saturated": bool(law.ds_saturated),
        "adjustments": [adj.to_dict() for adj in law.adjustments],
        "delivery_max_E": int(law_obj.delivery_max_E),
        "ds_saturation_start_E": int(law_obj.ds_saturation_start_E),
    }
