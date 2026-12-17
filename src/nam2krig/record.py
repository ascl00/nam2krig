#!/usr/bin/env python3
"""Record arithmetic: composition, per-Gain rows, static EQ and the range fit.

Task 05 of the refactor handover moved record *composition* here so that it is
separate from calibrated-data access (`nam2krig.calibration`) and from policy
(the root CLI: which cell, which Gain, what to print). Every function here is
pure arithmetic over its inputs — no table loading, no rendering, no console
output — and interpolation/arithmetic order, bin-zero handling, held values
and rounding are exactly the compiled calibration's.

The two fit operations are deliberately named distinctly:

* **Range fitting** (`fit_record_range`) lowers a record whose maximum is
  above the bank's encoding ceiling (+42 dB) and compensates the level with
  the amp `Volume` parameter, so the delivered peak does not silently drop.
  It is part of the default path (`--strict-record` refuses instead).
* **Fine spectral refinement** — the optional `--record-fit` experiment — fits
  the 256-bin record against the fine (band-power) target through the player's
  response; it lives in `nam2krig.record_fit.refine_record` and is *not*
  touched by this module. The CLI's `--fit-record` spelling is accepted for
  compatibility and does nothing; retiring it is a separate decision.

Errors are `RecordError` carrying the exact legacy refusal text; the root CLI
maps them onto its own refusal type at the adapter boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

RECORD_CEILING_DB = 42.0        # measured: a record whose max is <= +42 dB encodes (45.0 does not)
VOLUME_UNITS_PER_DB = 700        # amp/Volume: 8 192->16 383 is +11.7 dB (~700 units/dB)


def record_peak_db(record) -> float:
    """The report's record peak: DC bin excluded, dB rounded to four decimals.

    Kept in one place so the report and volume policy cannot round independently
    across an integer cut boundary.
    """
    return round(max(record[1:]), 4)


class RecordError(RuntimeError):
    """Record composition could not proceed. The text is the user-facing refusal
    message; the root CLI maps it onto its own refusal type."""


# --------------------------------------------------------------------- composition
def compose_record(p_nam, row: dict) -> list[float]:
    """`R[k] = p_nam[k] - p_flat[k] + level_offset + shelf`; bin 0 flat. Band-power target.

    Bins 1-255 keep the compiled order and rounding exactly; bin 0 is always
    0.0 (the record's DC placeholder) and a `None` bin in `p_nam` composes as
    0.0, matching the estimator's unavailable marker.
    """
    p_flat = row["p_flat_db"]
    level_offset = float(row["level_offset_db"])
    sh = _shelf(row.get("shelf_db", 0.0))
    out = [0.0]
    for k in range(1, 256):
        value = (0.0 if p_nam[k] is None else p_nam[k]) - p_flat[k] + level_offset + sh[k]
        out.append(round(value, 6))
    out[0] = 0.0
    return out


def _shelf(shelf_db) -> list[float]:
    """The shelf curve (kept local so composition has no DSP-module dependency)."""
    from .dsp_utils import shelf
    return shelf(float(shelf_db))


def lerp_curve(xs: list[float], ys: list[float], x: float) -> float:
    """Piecewise-linear interpolation, flat outside the range (no numpy here)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0.0
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def p_flat_at(gain_flat: dict, gain: float) -> tuple[list[float], dict]:
    """`p_flat(Gain)` in dB, linearly interpolated between the compiled rows.

    Returns the curve and the selection metadata (`between`, `t`) so callers can
    report which rows were chosen and with what weight. Clamped at both ends.
    """
    rows = sorted(gain_flat["rows"], key=lambda r: r["gain"])
    lo, hi = rows[0]["gain"], rows[-1]["gain"]
    if gain <= lo:
        return list(rows[0]["p_flat_db"]), {"between": [lo, lo], "t": 0.0}
    if gain >= hi:
        return list(rows[-1]["p_flat_db"]), {"between": [hi, hi], "t": 0.0}
    for a, b in zip(rows, rows[1:]):
        if a["gain"] <= gain <= b["gain"]:
            t = (gain - a["gain"]) / (b["gain"] - a["gain"])
            return ([round(a["p_flat_db"][k] + t * (b["p_flat_db"][k] - a["p_flat_db"][k]), 6)
                     for k in range(256)],
                    {"between": [a["gain"], b["gain"]], "t": round(t, 4)})
    raise AssertionError("p_flat_at: unreachable")


def fine_at_rows(rows: list[dict], gain: float) -> list[float] | None:
    """Linearly interpolate `p_flat_fine_db` between compiled rows at `gain` (None if absent)."""
    rows = sorted(rows, key=lambda r: r["gain"])
    if not rows or any(not isinstance(r.get("p_flat_fine_db"), list) for r in rows):
        return None
    n = len(rows[0]["p_flat_fine_db"])
    if n == 0 or any(len(r["p_flat_fine_db"]) != n for r in rows):
        return None
    if gain <= rows[0]["gain"]:
        return list(rows[0]["p_flat_fine_db"])
    if gain >= rows[-1]["gain"]:
        return list(rows[-1]["p_flat_fine_db"])
    for a, b in zip(rows, rows[1:]):
        if a["gain"] <= gain <= b["gain"]:
            t = (gain - a["gain"]) / float(b["gain"] - a["gain"])
            return [round(float(x) + t * (float(y) - float(x)), 6)
                    for x, y in zip(a["p_flat_fine_db"], b["p_flat_fine_db"])]
    return None


def _select_flat(table: dict, what: str) -> dict:
    """The per-rung `p_flat(Gain)` block for this run, with the legacy fallback rules."""
    flat = table.get("gain_flat_for_ds")
    if flat is None:
        # synthetic/hand-built tables carry only the base block (no per-rung block) — accept it
        # when it does not name another rung; a real table row that says a *different* DS is the
        # wrong realisation and is refused, not silently used.
        gf = table.get("gain_flat")
        ds = table.get("ds")
        if gf is not None and (gf.get("ds") is None or str(gf.get("ds")) == str(ds)):
            flat = gf
    if flat is None:
        rungs = sorted(table.get("gain_flat_rungs") or [])
        if what == "sweep":
            raise RecordError(
                f"a per-Gain record needs the `p_flat(Gain)` rows compiled at --ds {table.get('ds')}; "
                f"the table has them at {rungs}")
        raise RecordError(
            f"--gain compression needs per-Gain `p_flat(Gain)` rows at --ds {table.get('ds')} "
            f"for the high cell; the table has them at {rungs}")
    return flat


def compose_fixed_gain(p_nam, table: dict, gain: int,
                       cab_add: list[float] | None = None,
                       want_fine: bool = True) -> dict:
    """Re-compose the record at a **pinned** fixed Gain (a sweep of the fallback).

    The fixed path normally ships the cell's record at its compiled base Gain (12000), but the
    record is per-Gain — `R(G) = p_nam - p_flat(G)` — and the far class is exactly the fixed-Gain
    fallback. This moves `p_flat` to the compiled row for `gain` (the cab contribution composes on
    as usual, `p_flat(cab, G) = p_flat(G) + C`) and shifts the guard's reference record the same
    way, so the class envelope does not flag a level change that is the point of the sweep.

    The table row is never mutated: the written curve goes into a fresh dict. The fine-grid
    interpolation (`p_flat_fine_db`) runs only when `want_fine` — spectral refinement is an
    opt-in experiment and the default path must not pay for (or report) calibration it will
    not consume.
    """
    flat = _select_flat(table, "sweep")
    base_gain = int(table["params"]["1280:4"])
    curve, prow = p_flat_at(flat, gain)
    add = cab_add or [0.0] * 256
    written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
    rec = compose_record(p_nam, {**table, "p_flat_db": written})
    base_curve, _ = p_flat_at(flat, base_gain)
    ref = [round(table["reference_record_db"][k] + base_curve[k] - curve[k], 6)
           for k in range(256)]
    rows = sorted(flat["rows"], key=lambda r: r["gain"])
    clamped = ("min" if gain <= int(rows[0]["gain"])
               else "max" if gain >= int(rows[-1]["gain"]) else None)
    return {"record": rec, "p_flat_db": written, "p_flat_row": prow,
            "p_flat_fine_db": fine_at_rows(rows, gain) if want_fine else None,
            "reference_record_db": ref, "base_gain": base_gain, "clamped_at": clamped}


def compose_cell_gain(p_nam, table: dict, cell: str, cc: dict | None, gain: int,
                      cab_add: list[float] | None = None,
                      want_fine: bool = True) -> dict:
    """Compose the per-Gain record at `gain` in the selected physical cell (compression rule).

    High cell uses the compiled per-rung `p_flat(Gain)` rows via `compose_fixed_gain`; clean cell
    uses the clean block's own rows.  The gain is clamped to the cell's usable range and the clamp
    is reported (never silently borrowed from another cell/rung). `want_fine` gates the optional
    fine-grid interpolation exactly as in `compose_fixed_gain`.
    """
    add = cab_add or [0.0] * 256
    gain = int(round(gain))
    if cell == "clean":
        if cc is None:
            raise RecordError("--gain compression selected the clean cell but no clean block is compiled")
        rows = sorted(cc["rows"], key=lambda r: r["gain"])
        lo, hi = int(cc["gain_min"]), int(cc["gain_max"])
        g = max(lo, min(hi, gain))
        curve, prow = p_flat_at({"rows": rows}, g)
        written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
        record = compose_record(p_nam, {
            "p_flat_db": written,
            "level_offset_db": float(cc.get("level_offset_db", 0.0)),
            "shelf_db": float(cc.get("shelf_db", 0.0))})
        return {"cell": "clean", "gain": g, "record": record, "p_flat_db": written,
                "p_flat_fine_db": fine_at_rows(rows, g) if want_fine else None,
                "p_flat_row": prow, "reference_record_db": None,
                "clamped_at": ("min" if g <= lo else "max" if g >= hi else None),
                "requested_gain": int(round(gain))}
    flat = _select_flat(table, "compress")
    rows = sorted(flat["rows"], key=lambda r: r["gain"])
    lo = max(4000, int(rows[0]["gain"]))
    hi = min(16000, int(rows[-1]["gain"]))
    g = max(lo, min(hi, gain))
    sweep = compose_fixed_gain(p_nam, table, g, add, want_fine=want_fine)
    sweep.update({"cell": "high", "gain": g, "requested_gain": int(round(gain)),
                  "clamped_at": ("min" if g <= lo else "max" if g >= hi else None)})
    return sweep


# ------------------------------------------------------------------------ static EQ
def apply_record_eq(record: list[float], spec: dict, rate: int) -> tuple[list[float], dict]:
    """**Add** a fixed correction curve to the composed record (bins at `rate/512` Hz), mean-centred.

    `db` is what to add to the delivered magnitude response: a positive value makes that band louder. (The first
    version *subtracted* it — a sign error that shipped an inverted test pack on 2026-12-10: the delivered change
    was -2 dB at 94 Hz where +2 was intended, and the ear heard the bass as light. The sign is pinned by test.)

    The record is a 256-bin magnitude curve, so a static correction is exactly something it can carry: the curve
    is interpolated at the bin centres, shifted so its mean over bins 1-185 (86 Hz-8 kHz) is zero — the record's
    **absolute level is a compressor drive control**, so a level change would silently move the operating point —
    and added. Outside the curve's range the correction is flat.
    """
    hz = [float(x) for x in (spec.get("hz") or [])]
    db = [float(x) for x in (spec.get("db") or [])]
    if len(hz) != len(db) or len(hz) < 2:
        raise RecordError("--record-eq-json needs parallel `hz` and `db` lists (>= 2 points)")
    bin_hz = rate / 512.0
    n = len(record) - 1
    centres = [k * bin_hz for k in range(1, n + 1)]
    gain = [lerp_curve(hz, db, f) for f in centres]
    band = [g for k, g in zip(range(1, n + 1), gain) if 86.0 <= k * bin_hz <= 8000.0]
    offset = sum(band) / len(band) if band else 0.0
    gain = [g - offset for g in gain]
    out = [record[0]] + [round(record[k] + gain[k - 1], 6) for k in range(1, n + 1)]
    return out, {"points": len(hz), "mean_removed_db": round(offset, 3),
                 "min_db": round(min(gain), 3), "max_db": round(max(gain), 3),
                 "curve_hz": [hz[0], hz[-1]]}


# ------------------------------------------------------------------------- range fit
@dataclass(frozen=True, kw_only=True)
class RangeFitResult:
    """What the range fit did (or why it did nothing).

    `bins` is the shifted record, or `None` when the record is unchanged;
    `param_units` is the edited copy of the table's parameter lists (the caller
    applies it to its own table — shared source rows are never mutated).

    Volume bookkeeping: `volume_units` is the requested compensation in
    encoder units (legacy field); `volume_before`, `volume_requested`
    (pre-clamp target), `volume_applied` (the delta actually stored) and
    `volume_saturated` expose the 14-bit rail explicitly. `as_dict()` keeps the
    legacy report shape unchanged.
    """

    bins: list[float] | None
    applied: bool
    shift_db: float
    volume_units: int
    before_max_db: float | None
    before_mean_db: float | None
    before_min_db: float | None
    stats_measured: bool
    param_units: dict | None
    volume_value: int | None
    skip_reason: str | None
    volume_before: int | None = None
    volume_requested: int | None = None
    volume_applied: int | None = None
    volume_saturated: bool = False

    def as_dict(self) -> dict:
        """The legacy `record_fit` report field, key order included.

        Purely the legacy shape (task-05 contract, pinned by its tests); the
        task-07 Volume bookkeeping (`volume_applied`/`volume_saturated`) is
        added by the caller at provenance assembly, not here."""
        out = {"applied": self.applied, "shift_db": self.shift_db,
               "volume_units": self.volume_units, "before_max_db": self.before_max_db}
        if self.stats_measured:
            out["before_mean_db"] = self.before_mean_db
            out["before_min_db"] = self.before_min_db
        return out


def fit_record_range(record: list[float] | None, *, ceiling_db: float = RECORD_CEILING_DB,
                     param_units: dict | None = None,
                     units_per_db: int = VOLUME_UNITS_PER_DB,
                     strict: bool = False) -> RangeFitResult:
    """**Range fitting**: lower a record above the encoding ceiling and compensate with Volume.

    Distinct from fine spectral refinement (the `--record-fit` experiment,
    `nam2krig.record_fit.refine_record`). A record whose maximum exceeds
    `ceiling_db` cannot be encoded into the 7-bit bank; this shifts it down by
    the excess and adds the same dB back to the amp `Volume` so the delivered
    level is held. With `strict`, nothing is shifted (the build refuses later).

    The parameter lists are copied, never mutated in place; Volume saturates at
    the 14-bit field's 0..16383 range. A missing writable Volume field (the
    table cell carries no `1280` index 3) is an error, never an approximation:
    shifting without compensating would silently deliver a quieter rig.
    """
    if not record:
        return RangeFitResult(bins=None, applied=False, shift_db=0.0, volume_units=0,
                              before_max_db=None, before_mean_db=None, before_min_db=None,
                              stats_measured=False, param_units=None, volume_value=None,
                              skip_reason="no-record")
    rmax = max(record[1:])
    before_max = round(rmax, 3)
    before_mean = round(sum(record[1:]) / len(record[1:]), 3)
    before_min = round(min(record[1:]), 3)
    if rmax <= ceiling_db:
        return RangeFitResult(bins=None, applied=False, shift_db=0.0, volume_units=0,
                              before_max_db=before_max, before_mean_db=before_mean,
                              before_min_db=before_min, stats_measured=True,
                              param_units=None, volume_value=None, skip_reason="within-window")
    shift = rmax - ceiling_db
    if strict:
        return RangeFitResult(bins=None, applied=False, shift_db=round(shift, 3), volume_units=0,
                              before_max_db=before_max, before_mean_db=before_mean,
                              before_min_db=before_min, stats_measured=True,
                              param_units=None, volume_value=None, skip_reason="strict-record")
    units = int(round(shift * units_per_db))
    pu = {k: list(v) for k, v in (param_units or {}).items()}
    key = next((k for k in pu if str(k) == "1280"), None)   # the table keys are strings
    if key is None or len(pu[key]) <= 3:
        # shifting the record down without adding the same dB back to Volume would
        # silently deliver a quieter rig than the source — refuse, never approximate.
        raise RecordError("the composed record needs a level shift but this table cell "
                          "carries no writable Volume field (1280, index 3); refusing to "
                          "shift the level without compensating it — recompile the table")
    before = int(pu[key][3])
    requested = before + units
    pu[key][3] = int(max(0, min(16383, requested)))
    stored = pu[key][3]
    return RangeFitResult(bins=[record[0]] + [round(v - shift, 6) for v in record[1:]],
                          applied=True, shift_db=round(shift, 3), volume_units=units,
                          before_max_db=before_max, before_mean_db=before_mean,
                          before_min_db=before_min, stats_measured=True,
                          param_units=pu, volume_value=stored, skip_reason=None,
                          volume_before=before, volume_requested=requested,
                          volume_applied=stored - before,
                          volume_saturated=stored != requested)