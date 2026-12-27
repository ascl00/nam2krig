"""Adoption/coercion helpers for the frozen Task 93A ``Warning`` contract.

The composition stage emits and preserves only validated 93A ``Warning``
records.  This helper accepts the frozen record directly, a mapping in its
canonical form, or a compatible pre-freeze stage warning (93B's internal
``StageWarning`` shape) so B/C outputs can be passed without message matching.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .. import contracts as a


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _range(description: Any, *, low: Any = None, high: Any = None,
           unit: Any = None, inclusive: bool = True) -> a.ApplicableRange:
    low_n = _numeric(low)
    high_n = _numeric(high)
    if low_n is not None and high_n is not None and low_n > high_n:
        low_n, high_n = high_n, low_n
    return a.ApplicableRange(
        description=str(description or "applicable range"),
        low=low_n, high=high_n,
        unit=(str(unit) if unit is not None else None),
        inclusive=bool(inclusive),
    )


def coerce_warning(item: Any, *, default_stage: str = "outcome") -> a.Warning:
    """Return a validated 93A Warning from a supported warning-like record."""
    if isinstance(item, a.Warning):
        item.validate()
        return item
    if isinstance(item, Mapping):
        data = dict(item)
        stage = data.get("stage", default_stage)
        if stage not in a.STAGES:
            stage = default_stage if default_stage in a.STAGES else "outcome"
        if "applicable_range" in data and isinstance(data["applicable_range"], Mapping):
            rng = dict(data["applicable_range"])
            applicable = _range(
                rng.get("description", data.get("applicable_range")),
                low=rng.get("low"), high=rng.get("high"),
                unit=rng.get("unit"), inclusive=rng.get("inclusive", True))
        else:
            applicable = _range(
                data.get("applicable_range", "applicable range"),
                low=data.get("range_low"), high=data.get("range_high"),
                unit=data.get("range_unit"))
        observed_value = _numeric(data.get("observed_value"))
        observed_unit = data.get("observed_unit")
        if observed_value is None and "observed" in data:
            observed_value = _numeric(data.get("observed"))
            if observed_unit is None and observed_value is not None:
                observed_unit = None
        details = data.get("details", ())
        detail_pairs: list[tuple[str, str]] = []
        if isinstance(details, Mapping):
            detail_pairs = [(str(k), str(v)) for k, v in details.items()]
        elif isinstance(details, (list, tuple)):
            for pair in details:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    detail_pairs.append((str(pair[0]), str(pair[1])))
        if "observed" in data and not isinstance(data.get("observed"), (int, float, bool, type(None))):
            detail_pairs.append(("observed", str(data.get("observed"))))
        bins = data.get("observed_bins", data.get("bins", ()))
        bins_t = tuple(int(k) for k in bins or ())
        bin_values = data.get("observed_bin_values", ())
        bin_values_t: list[float | None] = []
        for value in bin_values or ():
            bin_values_t.append(None if value is None else _numeric(value))
        if bin_values_t and len(bin_values_t) != len(bins_t):
            bin_values_t = []
        warning = a.Warning(
            code=str(data.get("code", "unknown_warning")),
            stage=str(stage),
            applicable_range=applicable,
            action=str(data.get("action") or "warn_and_continue"),
            consequence=str(data.get("consequence") or data.get("code") or "warning"),
            observed_value=observed_value,
            observed_unit=(str(observed_unit) if observed_unit is not None else None),
            observed_bins=bins_t,
            observed_bin_values=tuple(bin_values_t),
            measured_bins=tuple(int(k) for k in (data.get("measured_bins") or ())),
            inferred_bins=tuple(int(k) for k in (data.get("inferred_bins") or ())),
            details=tuple(detail_pairs),
        )
        warning.validate()
        return warning
    # Any pre-freeze StageWarning-like object.
    attrs = {name: getattr(item, name) for name in
             ("code", "stage", "bins", "ranges_hz", "applicable_range", "action",
              "consequence", "observed")
             if hasattr(item, name)}
    if "code" not in attrs or "stage" not in attrs:
        raise TypeError("warning must be a validated 93A Warning or compatible warning record")
    rng = attrs.get("applicable_range", "applicable range")
    ranges = attrs.get("ranges_hz") or ()
    low = high = None
    unit = None
    if ranges:
        low = min(float(a0) for a0, _ in ranges)
        high = max(float(b0) for _, b0 in ranges)
        unit = "Hz"
    stage = str(attrs.get("stage"))
    if stage in {"measurement", "selection", "drive"}:
        stage = {"measurement": "observations", "selection": "operating_point",
                 "drive": "decoded_drive"}.get(stage, default_stage)
    if stage not in a.STAGES:
        stage = default_stage if default_stage in a.STAGES else "outcome"
    observed = attrs.get("observed", "")
    observed_num = _numeric(observed)
    details: list[tuple[str, str]] = []
    if observed not in (None, "") and observed_num is None:
        details.append(("observed", str(observed)))
    bins = tuple(int(k) for k in (attrs.get("bins") or ()))
    warning = a.Warning(
        code=str(attrs["code"]),
        stage=stage,
        applicable_range=_range(rng, low=low, high=high, unit=unit),
        action=str(attrs.get("action") or "warn_and_continue"),
        consequence=str(attrs.get("consequence") or attrs["code"]),
        observed_value=observed_num,
        observed_bins=bins,
        measured_bins=(),
        inferred_bins=tuple(bins),
        details=tuple(details),
    )
    warning.validate()
    return warning


def warning_to_dict(warning: a.Warning) -> dict[str, Any]:
    return a.to_dict(warning)


__all__ = ["coerce_warning", "warning_to_dict"]
