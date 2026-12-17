#!/usr/bin/env python3
"""The cabinet, cell and Gain decisions as pure functions.

Everything here is arithmetic over observations, table rows and request
values: no file reads, no rendering, no environment, no CLI objects. The
CLI root keeps its flow and prints; it calls the decisions in this module
and maps :class:`DecisionsError` onto its ``Refusal`` type (byte-identical
wording -- refusals are part of the accepted surface).

The reference flow this module expresses, one decision at a time:

1. **Cabinet** (:func:`decide_cabinet`) -- measured HF ratio vs the gain
   trend; amp-metadata override, explicit-preset precedence, supplied-record
   behaviour and the missing-preset fallback are all preserved. The measured
   classification, the effective path and the reason come back separately
   (:class:`CabinetDecision`), and ``as_dict()`` reproduces the legacy
   ``cab_auto`` provenance block key-for-key.
2. **Gain modes** (:func:`decide_gain_mode`) -- requested vs effective mode
   with the applicability blockers as coded :class:`Blocker` tuples (legacy
   wording rides along for the prints/reports). Automatic resolution is
   compression unless a record is supplied, a fixed Gain is pinned or the
   drive is not flat; the legacy chain then prefers the H3 law, then the
   source's own Gain map, then flat. Explicit options never change meaning:
   ``--gain map`` that does not apply is still refused with the same text.
3. **Cell selection** (:func:`decide_cell_compression_auto`,
   :func:`decide_cell_h3_auto`) -- candidate order from the playing-level H3
   gate, feasibility run through the *original* H3 solvers (moved here
   unchanged), every attempt recorded with a stable reason code. The legacy
   H3 path has different refusal behaviour (a clamping max disqualifies, the
   high cell's clamped floor is unresolved, and both-fail raises); the
   distinctions are kept.
4. **Raw Gain** (:func:`compression_knee_gain`) -- ``round(179.55 * -knee +
   736)``; an absent knee yields the intercept (736) before any clamping, and
   the result records whether the knee was actually available. This is *not*
   the feasibility solver's Gain.
5. **Post-check** (:func:`compression_cell_switch`) -- a clean cell whose max
   Gain sits below the raw compression gain switches to the high cell, except
   for the extreme-knee family (knee < -80 dBFS with low H3 growth). An
   explicit cell is never switched.
6. The H3 feasibility solver, the 220 Hz growth map (:func:`gain_from_slope`)
   and the knee formula stay named helpers; their mathematics is unchanged.

:func:`plan_automatic` composes the default (auto/auto/auto) chain in one
short function over a :class:`~nam2krig.measurements.SourceMeasurements` and
a :class:`~nam2krig.calibration.Calibration`; it is the readable reference
for what the CLI root wires step by step.

Results are frozen dataclasses carrying **stable reason codes** so tests do
not depend on wording; where legacy text is user-facing (refusals, report
fields) it is stored verbatim next to the code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from . import record as record_ops
from .calibration import DEFAULT_DS, DRIVE_FLAT
from .measurements import GAIN_REF_HZ, HFRatio, SourceMeasurements

# ---------------------------------------------------------------------------
# policy constants (moved from the CLI root; the root re-exports what it uses)
# ---------------------------------------------------------------------------

# The corpus' measured cabinet rule (n = 272): a source is `cab_in` when its
# rendered 5-10 k / 1-3 k ratio is more than 6 dB below the gain trend.
# `residual = ratio - (intercept + slope * metadata.gain)`; cab_in at
# residual <= threshold. The rule was fitted on 272 labelled models
# (93.4 % agreement); `gear_type` is *not* used by the rule itself (it
# disagrees on 6/228 `amp` and 12/43 `amp_cab`), but a `gear_type: amp` label
# is a hard cab-off override in :func:`decide_cabinet`.
CAB_RULE_INTERCEPT_DB = -24.5015
CAB_RULE_SLOPE_DB_PER_GAIN = 23.817
CAB_RULE_RESIDUAL_THRESHOLD_DB = -6.0

#: The single **Gain map** (2026-12-15): `Gain = f(source H3 growth slope)`. `slope` is how fast
#: the source's 3rd harmonic (re the fundamental, dB) grows between -40 and -12 dBFS peak at 220 Hz.
#: Measured over the 215 fixed-Gain sources (44 far at the metric's per-source best Gain, 171 near
#: from the measured 12000-vs-8000 preference) and ear-confirmed on far and shoulder pairs: one
#: continuous, non-increasing function — no "if far" or "if fallback" branch.
#: The plateau to 0.11 is deliberate: in slope 0.06-0.11 the measured preference is genuinely mixed
#: (both 8000-better and 12000-better sources), and the isotonic compromise there damaged 9 of 171
#: near builds; above 0.11 every measured near source prefers the lower Gain (and 8/8 far pairs
#: preferred the mapped Gain by ear).
GAIN_MAP_NODES = (
    (-0.30, 12000.0), (0.11, 12000.0), (0.13, 8000.0), (0.49, 8000.0), (0.647, 6906.0),
    (0.7925, 6800.0), (0.861, 6667.0), (1.054, 6571.0), (1.551, 6000.0), (2.0, 6000.0),
)

#: The compression-Gain curve (`--gain compression`): one straight line through the krig-side
#: calibration targets of the source's stepped-swell 220 Hz **compression knee** (input dBFS where
#: dL_fund/dL_in falls to 0.5). The stepped swell is -100..-6 dBFS, 2 dB steps, 300 ms/step (last
#: 200 ms measured); a source that never reaches slope 0.5 by -6 dBFS gets knee=0 (cleanest end).
#: Refit 2026-12-15 to the six krig Gain-sweep targets (the Gain whose rendered 220 Hz compression
#: knee matches the source knee; I08 is clamped to the clean cell max 8000):
#:   y = -knee, Gain = 179.55 * y + 736.0  (clamped by the selected cell: clean 2000-8000, high 4000-16000).
COMPRESSION_GAIN_SLOPE = 179.55
COMPRESSION_GAIN_INTERCEPT = 736.0

#: A clean-cell compression build whose Gain would clamp at the clean maximum normally switches to
#: the high cell (full-corpus check: the clamped-clean builds were 60 worse / 42 far left clean, and
#: every switched cohort improved; high was better or equal on 6/8 spot checks). The exception is the
#: extreme-knee snapshot family (knee below this value AND compression at -30 dBFS at or below
#: `COMPRESSION_CLEAN_KEEP_COMP30_DB`): their linear target gain is far above 16 000 and the clean
#: cell at its clamped 8000 measured much closer to the source.
COMPRESSION_CLEAN_KEEP_KNEE_DB = -80.0
COMPRESSION_CLEAN_KEEP_COMP30_DB = 25.0

#: `--hot-clean` needs a source hot enough to under-drive; the hot row is a fixed ~-10 dBc point.
HOT_CLEAN_MIN_H3_DBC = -27.0


class DecisionsError(RuntimeError):
    """Raised when a decision cannot be made for the given inputs.

    The message is the user-facing refusal text (kept byte-identical to the
    legacy ``Refusal`` wording); the CLI root maps it onto its own refusal
    type at the call boundary. Internal control flow within this module
    catches it where the legacy code caught ``Refusal``.
    """


# ---------------------------------------------------------------------------
# 3/6. The original H3 feasibility solvers (moved from the CLI root unchanged;
# `Refusal` became `DecisionsError` with the same wording)
# ---------------------------------------------------------------------------

def _record_at(record: list[float], hz: float, rate: int) -> float:
    """The record's value at `hz`, linearly interpolated between bin centres (bins are linear)."""
    bin_hz = rate / 512.0
    k = hz / bin_hz
    k0 = int(math.floor(k))
    if k0 < 1:
        return float(record[1])
    if k0 >= 255:
        return float(record[255])
    t = k - k0
    return float(record[k0]) * (1.0 - t) + float(record[k0 + 1]) * t


def record_offset(record: list[float], rate: int) -> float:
    """`R(3·f0) − R(f0)`: what the composed record does to H3 relative to the fundamental."""
    return _record_at(record, 3.0 * GAIN_REF_HZ, rate) - _record_at(record, GAIN_REF_HZ, rate)


def gain_from_h3(law: dict, h3_target: float, offset: float,
                 check_segment: bool = True, clamp_out_of_range: bool = False) -> dict:
    """`Gain = A⁻¹(H3_target − offset)` on the compiled table.

    Out of range it refuses by default. With `clamp_out_of_range` it clamps to the **shipped**
    boundary (the validated segment's floor or rail), recording `clamped_at` and the shortfall: a
    source cleaner than the whole grid has no Gain that is "too clean", so the floor is the
    closest available answer. Measured 2026-12-12 on a clean bass NAM: the clean cell's floor sits
    **0.18 dB** from the source's playing-level H3 where the old fallback (the fixed base
    `Gain` 12000) is **71 dB** too hot (`docs/CONVERTER.md`, “Gain and cell selection”).
    """
    rows = law["rows"]
    target = h3_target - offset
    lo, hi = rows[0]["A_mean_db"], rows[-1]["A_mean_db"]
    if target < lo and clamp_out_of_range:
        # Floor only. The rail side keeps its validated fallback: 212 of the 760 characterised
        # sources sit above the grid and the fixed base cell already builds them (0 of them
        # metric-far), so a rail clamp would move ~1 dB of drive for no measured benefit.
        shipped = law.get("shipped") or {}
        want = float(shipped.get("gain_min", rows[0]["gain"]))
        row = min(rows, key=lambda r: abs(float(r["gain"]) - want))
        return {"gain": int(row["gain"]), "gain_exact": float(row["gain"]),
                "A_db": round(float(row["A_mean_db"]), 3), "spread_db": float(row["spread_db"]),
                "between": [row["gain"], row["gain"]], "t": 0.0,
                "fr_cost_db": dict(row.get("fr_cost_db") or {}),
                "predicted_residual_dbc": round(float(row["A_mean_db"]) - target, 3),
                "clamped_at": "min",
                "shortfall_dbc": round(target - float(row["A_mean_db"]), 3),
                "range_dbc": [lo, hi]}
    if target < lo or target > hi:
        side = "below the krig's floor (the source is cleaner than any Gain)" if target < lo \
            else "above the krig's rail (the source is dirtier than any Gain)"
        raise DecisionsError(f"H3 target − offset = {target:+.2f} dBc is outside the compiled "
                      f"A(Gain) range [{lo:+.2f}, {hi:+.2f}] — {side}; refusing to extrapolate"
                      " (an explicit --gain h3 refuses; the default --gain auto clamps to the "
                      "cell's floor and says so)")
    band = law.get("ambiguous_a_band")
    if band and band[0] <= target <= band[1]:
        raise DecisionsError(
            f"H3 target − offset = {target:+.2f} dBc lies in the ambiguous band "
            f"[{band[0]:+.2f}, {band[1]:+.2f}] of A(Gain): the axis is non-monotone there, so two "
            f"Gains give that A (a 4.7 dB drop at 7000→7100). Refusing rather than picking one")
    segs = law.get("monotone_segments") or [[r["gain"] for r in rows]]
    for seg in segs:
        sub = [r for r in rows if seg[0] <= r["gain"] <= seg[-1]]
        hit = _invert_segment(sub, target)
        if hit is not None:
            a, b, t = hit
            ya, yb = a["A_mean_db"], b["A_mean_db"]
            gain = a["gain"] + t * (b["gain"] - a["gain"])
            spread = a["spread_db"] + t * (b["spread_db"] - a["spread_db"])
            cost = {k: round(a["fr_cost_db"][k]
                             + t * (b["fr_cost_db"][k] - a["fr_cost_db"][k]), 3)
                    for k in a["fr_cost_db"]}
            shipped = law.get("shipped") or {}
            if check_segment and (gain < float(shipped.get("gain_min", rows[0]["gain"])) or
                                  gain > float(shipped.get("gain_max", rows[-1]["gain"]))):
                raise DecisionsError(
                    f"Gain {gain:.0f} is outside the shipped segment "
                    f"[{shipped.get('gain_min')}, {shipped.get('gain_max')}]: {shipped.get('why')} "
                    f"(for reference, a *fixed* base-cell record would cost "
                    f"{cost['fr18']:+.2f} dB on 18-log / {cost['fr24']:+.2f} on 1/24 there)")
            return {"gain": int(round(gain)), "gain_exact": round(gain, 2),
                    "A_db": round(target, 3), "spread_db": round(spread, 3),
                    "between": [a["gain"], b["gain"]], "t": round(t, 4),
                    "fr_cost_db": cost,
                    "predicted_residual_dbc": round(spread, 3)}
    raise DecisionsError(f"A(Gain) is not monotone at {target:+.2f} dBc; the law is not invertible there")


def _invert_segment(rows: list[dict], target: float):
    """`(a, b, t)` for the bracket containing `target` inside one monotone segment, else None."""
    for a, b in zip(rows, rows[1:]):
        ya, yb = a["A_mean_db"], b["A_mean_db"]
        if ya <= target <= yb and yb > ya:
            return a, b, (target - ya) / (yb - ya)
    return None

def _clean_pred_at(cc: dict, p_nam: list[float], gain: float, rate: int) -> tuple[float, float, float, dict]:
    """The clean cell's predicted delivered H3 at a *continuous* Gain.

    `A_30` and `p_flat` are interpolated linearly between the compiled rows, and the record offset
    is recomputed at that interpolated p_flat (`delivered = A_30(G) + offset`). This is the same
    model `choose_gain` solves for the high cell; the clean cell previously picked the nearest
    compiled row, which quantised Gain (33 distinct values over 285 corpus sources) and left H3
    residuals up to 3.3 dB.
    """
    rows = sorted(cc["rows"], key=lambda r: r["gain"])
    curve, prow = record_ops.p_flat_at({"rows": rows}, gain)
    probe = [p_nam[k] - curve[k] for k in range(256)]
    off = record_offset(probe, rate)
    if gain <= rows[0]["gain"]:
        a = float(rows[0]["A_30_dbc"])
    elif gain >= rows[-1]["gain"]:
        a = float(rows[-1]["A_30_dbc"])
    else:
        a = None
        for lo, hi in zip(rows, rows[1:]):
            if lo["gain"] <= gain <= hi["gain"]:
                t = (gain - lo["gain"]) / (hi["gain"] - lo["gain"])
                a = lo["A_30_dbc"] + t * (hi["A_30_dbc"] - lo["A_30_dbc"])
                break
        if a is None:  # unreachable for sorted rows covering the clamped range
            a = float(rows[-1]["A_30_dbc"])
    return a + off, a, off, prow


def choose_gain_play(cc: dict, p_nam: list[float], h3_play: float, rate: int,
                     cab_add: list[float] | None = None) -> dict:
    """The **clean cell**'s Gain: match the source's H3 at the playing level, not at −64 dBFS.

    The clean cell's −64 dB curve is non-monotone and it is *too clean* there; its −30 dB curve is
    monotone over `gain_min..gain_max`. The model is the same (`delivered = A + offset`), with `A`
    the cell's own playing-level curve. Gain is solved **continuously** between rows (the same
    rule shape as the high cell's fixed-point solve), not snapped to the nearest compiled row.
    """
    if h3_play is None:
        raise DecisionsError("the playing-level H3 is unmeasurable; --cell clean needs it")
    floor = float(cc["h3_playing_floor_dbc"])
    below_floor = h3_play < floor
    rows = sorted(cc["rows"], key=lambda r: r["gain"])
    preds = [_clean_pred_at(cc, p_nam, r["gain"], rate) for r in rows]
    best_i = min(range(len(rows)), key=lambda i: abs(preds[i][0] - h3_play))
    # Find the root in a bracketing interval beside the nearest row. The curve is monotone over
    # the shipped range; if it is not around the best row, keep the nearest row and report it.
    brackets = []
    for i in range(len(rows) - 1):
        d0 = preds[i][0] - h3_play
        d1 = preds[i + 1][0] - h3_play
        if d0 == 0.0:
            brackets.append((rows[i]["gain"], 0.0))
        elif d0 * d1 < 0:
            lo, hi = float(rows[i]["gain"]), float(rows[i + 1]["gain"])
            for _ in range(48):
                mid = (lo + hi) / 2.0
                dm = _clean_pred_at(cc, p_nam, mid, rate)[0] - h3_play
                dlo = _clean_pred_at(cc, p_nam, lo, rate)[0] - h3_play
                if dlo * dm <= 0:
                    hi = mid
                else:
                    lo = mid
            g = (lo + hi) / 2.0
            brackets.append((g, abs(_clean_pred_at(cc, p_nam, g, rate)[0] - h3_play)))
    if brackets:
        g_float = min(brackets, key=lambda t: abs(t[0] - rows[best_i]["gain"]))[0]
    else:
        g_float = float(rows[best_i]["gain"])
    g_float = max(float(cc["gain_min"]), min(float(cc["gain_max"]), g_float))
    gain = int(round(g_float))
    pred, a30, off, prow = _clean_pred_at(cc, p_nam, gain, rate)
    curve, _ = record_ops.p_flat_at({"rows": rows}, gain)
    add = cab_add or [0.0] * 256
    written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
    record = record_ops.compose_record(p_nam, {"p_flat_db": written,
                                    "level_offset_db": float(cc.get("level_offset_db", 0.0)),
                                    "shelf_db": float(cc.get("shelf_db", 0.0))})
    clamped = ("max" if gain >= int(cc["gain_max"])
               else "min" if gain <= int(cc["gain_min"]) else None)
    out = {"gain": gain, "record": record, "p_flat_db": written,
           "p_flat_row": prow,
           "offset_db": round(off, 3), "A_30_db": round(a30, 3),
           "predicted_delivered_dbc": round(pred, 2),
           "residual_dbc": round(pred - h3_play, 2),
           "clamped_at": clamped}
    if below_floor:
        # The source is cleaner than the cell's floor. The floor is the closest the cell reaches,
        # so record *how far* outside it is instead of pretending the match is exact.
        out["clamped_at"] = "min"
        out["below_floor_dbc"] = round(h3_play - floor, 3)
    return out


def choose_gain(law: dict, gain_flat: dict, h3_target: float, p_nam: list[float],
                table: dict, rate: int, cab_add: list[float] | None = None,
                clamp_out_of_range: bool = False) -> dict:
    """Pick `Gain`, then compose the record **at that Gain**.

    `Gain = A⁻¹(H3_target − offset)` and `offset = R(3f0) − R(f0)` with `R = p_nam − p_flat(G)`,
    so the two are coupled: the record depends on the Gain it was chosen for. The map is a
    contraction over the compiled grid (|d offset/d Gain| is well under |dA/d Gain| at every
    point), so it is solved by a fixed point on the **integer** Gain; an oscillation or a
    non-convergence is a refusal, never a silent pick.
    """
    add = cab_add or [0.0] * 256

    def compose_at(gain):
        # `curve` is the **cab-off** per-Gain flat row: the law's `A(G) + offset` predicts the
        # *delivered* H3, and in the cab-on path the delivered response is `amp_record + C` =
        # `p_nam - p_flat(G)`, i.e. C cancels — so the offset must come from the cab-off curve.
        # The *written* record is `p_nam - p_flat(G) - C`, which the cabinet bank multiplies back.
        curve, prow = record_ops.p_flat_at(gain_flat, gain)
        written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
        rec = record_ops.compose_record(p_nam, {**table, "p_flat_db": written})
        delivered = record_ops.compose_record(p_nam, {**table, "p_flat_db": curve})
        return written, curve, prow, rec, record_offset(delivered, rate)

    base_gain = int(table["params"]["1280:4"])
    written, curve, prow, rec, offset = compose_at(base_gain)
    gain = None
    path = []
    seen: set[int] = set()
    for i in range(8):
        row = gain_from_h3(law, h3_target, offset, check_segment=False,
                           clamp_out_of_range=clamp_out_of_range)
        g = row["gain"]
        written, curve, prow, rec, offset = compose_at(g)
        path.append({"i": i, "from_gain": gain, "gain": g,
                     "offset_db": round(offset, 3)})
        if gain == g:
            break
        if g in seen:
            raise DecisionsError(f"the per-Gain record iteration oscillates at Gain {g} "
                          f"(path {[p['gain'] for p in path]}); refusing")
        seen.add(g)
        gain = g
    else:
        raise DecisionsError(f"the per-Gain record iteration did not converge in 8 steps "
                      f"({[p['gain'] for p in path]})")
    row = gain_from_h3(law, h3_target, offset,       # segment check happens here
                       clamp_out_of_range=clamp_out_of_range)
    if row["gain"] != gain:
        written, curve, prow, rec, offset = compose_at(row["gain"])
    # the guard's reference record must be taken at the same Gain: ref(G) = ref(base) +
    # p_flat(base) - p_flat(G), because only the p_flat term moves.
    base_curve, _ = record_ops.p_flat_at(gain_flat, base_gain)
    ref = [round(table["reference_record_db"][k] + base_curve[k] - curve[k], 6)
           for k in range(256)]
    return {"row": row, "record": rec, "p_flat_db": written, "p_flat_row": prow,
            "reference_record_db": ref, "offset_db": offset, "iteration": path,
            "record_gain": row["gain"], "steps": len(path)}


# ---------------------------------------------------------------------------
# 6. The 220 Hz growth map and the knee formula (named helpers, unchanged math)
# ---------------------------------------------------------------------------

def gain_from_slope(slope: float) -> int:
    """`Gain = f(slope)` on the Gain map nodes: piecewise linear, clamped at both ends."""
    xs = [n[0] for n in GAIN_MAP_NODES]
    ys = [n[1] for n in GAIN_MAP_NODES]
    if slope <= xs[0]:
        return int(round(ys[0]))
    if slope >= xs[-1]:
        return int(round(ys[-1]))
    for k in range(len(xs) - 1):
        if xs[k] <= slope <= xs[k + 1]:
            t = (slope - xs[k]) / (xs[k + 1] - xs[k])
            return int(round(ys[k] + t * (ys[k + 1] - ys[k])))
    return int(round(ys[-1]))


def map_gain(slope: float | None) -> int:
    """The Gain-map decision as a named helper: an unmeasurable slope is a refusal, never a
    silent default (the message is the legacy one)."""
    if slope is None:
        raise DecisionsError("the H3 growth slope is unmeasurable (no fundamental in the "
                      "220 Hz tone render); --gain flat uses the fixed base Gain")
    return gain_from_slope(float(slope))


def gain_from_compression(knee_dbfs: float | None) -> int:
    """`Gain = f(knee)` — one straight-line rule over the source's 220 Hz compression knee."""
    y = 0.0 if knee_dbfs is None else -float(knee_dbfs)
    g = COMPRESSION_GAIN_SLOPE * y + COMPRESSION_GAIN_INTERCEPT
    return int(round(g))


@dataclass(frozen=True, kw_only=True)
class KneeGain:
    """The raw compression Gain from a swell knee (flow item 4).

    ``raw_gain`` is what the measurement asked for *before* any cell clamp;
    ``knee_available`` distinguishes a measured knee of 0 dBFS (real, gain =
    intercept) from a completed measurement that found no knee (`None` -- the
    gain is then the intercept by legacy fallback, not by measurement). A
    *skipped* swell stage never reaches this object: :func:`plan_automatic`
    refuses instead of fabricating one."""

    knee_dbfs: float | None
    raw_gain: int
    knee_available: bool
    slope: float = COMPRESSION_GAIN_SLOPE
    intercept: float = COMPRESSION_GAIN_INTERCEPT


def compression_knee_gain(knee_dbfs: float | None) -> KneeGain:
    """``round(179.55 * -knee + 736)``; an absent knee yields the intercept (before clamping)."""
    return KneeGain(knee_dbfs=knee_dbfs, raw_gain=gain_from_compression(knee_dbfs),
                    knee_available=knee_dbfs is not None)


# ---------------------------------------------------------------------------
# 5. The post-check switch (flow item 5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class CellSwitch:
    """Outcome of the clean-cell max-Gain post-check.

    ``reason`` is a stable code (``None`` when no switch applies,
    ``"clean-clamps-at-max"`` when the cell switches, ``"extreme-knee-family"``
    when the exception keeps a clamping clean cell); ``why`` is the legacy note
    text shown when the switch fires."""

    applies: bool
    new_cell: str
    reason: str | None = None
    why: str | None = None


def compression_cell_switch(cell: str, cell_mode: str, raw_gain: int, cc: dict | None,
                            knee_dbfs: float | None, comp30: float | None) -> CellSwitch:
    """Compression-mode `--cell auto` post-check: a clean build that would clamp at the clean max
    switches to the high cell, except for the extreme-knee snapshot family (knee below
    `COMPRESSION_CLEAN_KEEP_KNEE_DB` and compression at -30 dBFS at or below
    `COMPRESSION_CLEAN_KEEP_COMP30_DB`), which stays in the clean cell at its clamped 8000 Gain.
    An explicit cell mode is never switched."""
    if cell_mode != "auto" or cell != "clean" or cc is None:
        return CellSwitch(applies=False, new_cell=cell)
    if int(raw_gain) <= int(cc["gain_max"]):
        return CellSwitch(applies=False, new_cell=cell)
    if (knee_dbfs is not None and float(knee_dbfs) < COMPRESSION_CLEAN_KEEP_KNEE_DB
            and comp30 is not None and float(comp30) <= COMPRESSION_CLEAN_KEEP_COMP30_DB):
        return CellSwitch(applies=False, new_cell=cell, reason="extreme-knee-family")
    return CellSwitch(applies=True, new_cell="high", reason="clean-clamps-at-max",
                      why="clean cell would clamp at max")


# ---------------------------------------------------------------------------
# 1. Cabinet classification (flow item 1)
# ---------------------------------------------------------------------------

def cabinet_class_from(hf_ratio_db: float, gain: float) -> dict:
    """The corpus rule on a measured `5-10 k / 1-3 k` ratio (split out so it is unit-testable)."""
    residual = float(hf_ratio_db) - (CAB_RULE_INTERCEPT_DB + CAB_RULE_SLOPE_DB_PER_GAIN * float(gain))
    return {"class": "cab_in" if residual <= CAB_RULE_RESIDUAL_THRESHOLD_DB else "cab_out",
            "hf_ratio_db": round(float(hf_ratio_db), 3), "residual_db": round(residual, 3),
            "threshold_db": CAB_RULE_RESIDUAL_THRESHOLD_DB, "gain": float(gain)}


@dataclass(frozen=True, kw_only=True)
class CabinetDecision:
    """What the cabinet decision concluded: measured classification, effective
    path and reason, kept separate.

    ``as_dict()`` reproduces the legacy ``cab_auto`` provenance block exactly
    (key order included); it is only defined for the auto path -- explicit
    modes never build one."""

    requested: str                  # what was asked ("auto"/"on"/"off"/"flat")
    effective: str                  # "on"/"off" — the path the build takes
    chosen: str                     # legacy `chosen` provenance text
    legacy_class: str | None        # legacy `class` provenance field
    explicit: bool = False          # an explicit --cab-preset forced cab-on
    measured: bool = False          # True when the measured rule ran (auto, no preset/record)
    measured_class: str | None = None   # "cab_in"/"cab_out" (typed; None = unavailable)
    hf_ratio_db: float | None = None
    residual_db: float | None = None
    threshold_db: float | None = None
    model_gain: float | None = None      # metadata.gain the rule used
    gear_type: str | None = None
    reason: str | None = None      # legacy `reason` (classification unavailable)
    why: str | None = None         # override / no-preset note (legacy `why`)
    asset: Path | None = None      # effective cabinet asset (auto path)
    codes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """The legacy ``cab_auto`` provenance block (key order included)."""
        out = {"chosen": self.chosen, "class": self.legacy_class}
        if self.measured:
            if self.reason is not None:
                out["reason"] = self.reason
            else:
                out["hf_ratio_db"] = self.hf_ratio_db
                out["residual_db"] = self.residual_db
                out["threshold_db"] = self.threshold_db
                out["gain"] = self.model_gain
            out["gear_type"] = self.gear_type
            if self.why is not None:
                out["why"] = self.why
            if self.asset is not None:
                out["asset"] = self.asset.name
        elif self.explicit:
            out["explicit"] = True
        return out


#: Legacy texts kept verbatim (they surface in reports and prints).
CAB_CLASS_SUPPLIED_RECORD = "n/a (a supplied record is Direct-Amp)"
CAB_CLASS_EXPLICIT_PRESET = "explicit (--cab-preset)"
CAB_WHY_GEAR_OVERRIDE = "gear_type: amp (a DI model) overrides the measured class"
CAB_CHOSEN_NO_PRESET = "off (no compiled cab asset)"
CAB_WHY_NO_PRESET = ("cabinet detected, but the calibrated preset is not "
                     "available; building a Direct-Amp rig with the cabinet "
                     "baked into the record")
CAB_REASON_NO_GAIN = "metadata.gain is absent; --cab auto cannot classify"


def decide_cabinet(requested: str, *, record_supplied: bool = False,
                   explicit_preset: Path | None = None, metadata_gain: object = None,
                   gear_type: str | None = None, hf: HFRatio | None = None,
                   default_preset: Path | None = None) -> CabinetDecision:
    """Resolve `--cab auto` from the source's *measured* class (flow item 1).

    Precedence, unchanged from the legacy block: a supplied record is a
    Direct-Amp artifact and stays off; an explicit ``--cab-preset`` forces
    cab-on with that asset (its compatibility is still validated by the
    calibration layer); otherwise the measured HF ratio against the gain
    trend decides, with ``gear_type: amp`` as a hard cab-off override and the
    compiled default preset as the asset a cab-in source gets -- falling back
    to a Direct-Amp build (with a note) when the table has none.

    ``hf`` is the typed :class:`~nam2krig.measurements.HFRatio` observation
    (``ratio_db=None`` = unavailable, with its reason); acquisition stays in
    the root. Explicit (non-auto) requests pass through untouched.
    """
    if requested != "auto":
        return CabinetDecision(requested=requested, effective=requested,
                               chosen="", legacy_class=None, codes=("explicit-mode",))
    if record_supplied:
        # a supplied record is a Direct-Amp artifact: there is no source to split and no
        # reason to render one, so `auto` stays off (and the no-process guarantees hold)
        return CabinetDecision(requested="auto", effective="off", chosen="off",
                               legacy_class=CAB_CLASS_SUPPLIED_RECORD,
                               codes=("supplied-record",))
    if explicit_preset is not None:
        return CabinetDecision(requested="auto", effective="on", chosen="on",
                               legacy_class=CAB_CLASS_EXPLICIT_PRESET, explicit=True,
                               asset=Path(explicit_preset), codes=("explicit-preset",))

    # Measured path. The measured rule alone misclassifies ~7 % (it calls a clean DI amp
    # "cab_in": the owner's `Clean 19 DI` reads -8.3 dB). `gear_type: amp` is a *hard* cab-off:
    # a DI model built cab-on needs a +48 dB record (the boost sub-class). Both signals must
    # agree on cab-in, and a missing label falls back to the measured class.
    gear = str(gear_type or "")
    try:
        gain = float(metadata_gain)
    except (TypeError, ValueError):
        return CabinetDecision(requested="auto", effective="off", chosen="off",
                               legacy_class=None, measured=True, gear_type=gear or None,
                               reason=CAB_REASON_NO_GAIN, codes=("classification-unavailable",))
    if hf is None:
        # Defensive: the root always acquires on this path; a missing stage is unavailable.
        return CabinetDecision(requested="auto", effective="off", chosen="off",
                               legacy_class=None, measured=True, gear_type=gear or None,
                               reason="the HF ratio was not measured",
                               codes=("classification-unavailable",))
    if hf.ratio_db is None:
        return CabinetDecision(requested="auto", effective="off", chosen="off",
                               legacy_class=None, measured=True, gear_type=gear or None,
                               reason=hf.reason, codes=("classification-unavailable",))

    cls = cabinet_class_from(hf.ratio_db, gain)
    cab_in = cls["class"] == "cab_in"
    codes = ["measured-cab-in"] if cab_in else ["measured-cab-out"]
    why = None
    if gear == "amp":
        cab_in = False
        why = CAB_WHY_GEAR_OVERRIDE
        codes.append("gear-type-override")
    common = {"requested": "auto", "legacy_class": cls["class"], "measured": True,
              "measured_class": cls["class"], "hf_ratio_db": cls["hf_ratio_db"],
              "residual_db": cls["residual_db"], "threshold_db": cls["threshold_db"],
              "model_gain": cls["gain"], "gear_type": gear or None}
    if cab_in:
        if default_preset is None:
            return CabinetDecision(**common, effective="off", chosen=CAB_CHOSEN_NO_PRESET,
                                   why=CAB_WHY_NO_PRESET, codes=tuple(codes) + ("no-preset-fallback",))
        return CabinetDecision(**common, effective="on", chosen="on", asset=Path(default_preset),
                               codes=tuple(codes) + ("auto-preset",))
    return CabinetDecision(**common, effective="off", chosen="off", why=why, codes=tuple(codes))


# ---------------------------------------------------------------------------
# 2. Gain modes (flow item 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class Blocker:
    """One reason an applicability list blocks a mode. ``code`` is the stable
    test interface; ``text`` is the exact legacy wording (prints and reports
    join these with "; ")."""

    code: str
    text: str


@dataclass(frozen=True, kw_only=True)
class GainDecision:
    """Requested vs effective Gain mode with the applicability facts.

    ``note`` carries the auto-chain fallback marker (``"use-map"`` /
    ``"use-flat"``); the root renders the legacy note text from
    ``law_blockers`` at the same point it used to print it."""

    requested: str
    effective: str                  # "h3"/"map"/"compression"/"flat"
    law_blockers: tuple[Blocker, ...] = ()
    map_blockers: tuple[Blocker, ...] = ()
    note: str | None = None
    chosen_by: str = "explicit"     # "auto-compression"/"auto-legacy-chain" for auto results


def decide_gain_mode(requested: str, *, drive: str, record_supplied: bool,
                     fixed_gain: int | None, law_present: bool, flat_rows_present: bool,
                     table_ds: object, law_ds: object, flat_for_ds_present: bool,
                     legacy_auto_fallback: bool = False) -> GainDecision:
    """Resolve requested vs effective Gain mode (flow item 2).

    The applicability blockers are computed for *both* lists regardless of
    the outcome (they feed the reports' ``fallback_reason``), and explicit
    options keep their exact legacy meaning: ``--gain map`` that does not
    apply is refused with the same wording. Automatic resolution is the
    compression rule where it can compose (flat drive, no fixed record, no
    pinned Gain); otherwise the legacy chain prefers the H3 law, then the
    source's own Gain map, then flat -- ``legacy_auto_fallback`` models the
    root's retry hook and skips compression.
    """
    law_block: list[Blocker] = []
    if not law_present:
        law_block.append(Blocker(code="no_compiled_law", text="no compiled gain law"))
    if not flat_rows_present:
        law_block.append(Blocker(code="no_per_gain_rows", text="no per-Gain record rows"))
    if drive != DRIVE_FLAT:
        law_block.append(Blocker(code="drive_not_flat", text=f"--drive {drive} (the law is flat)"))
    law_ds_eff = DEFAULT_DS if law_ds is None else int(law_ds)
    if law_present and int(table_ds) != law_ds_eff:
        law_block.append(Blocker(code="law_ds_mismatch",
                                 text=f"--ds {table_ds} (the law is compiled at {law_ds})"))
    if record_supplied:
        law_block.append(Blocker(code="record_supplied", text="--record-json fixes the record"))

    # The Gain map needs the per-Gain record rows AT THIS RUNG (a record composed at another rung
    # is a different realisation), a flat drive (where it was measured) and a composed record.
    map_block: list[Blocker] = []
    if not flat_for_ds_present:
        map_block.append(Blocker(code="no_flat_at_ds", text=f"no p_flat(Gain) rows at --ds {table_ds}"))
    if drive != DRIVE_FLAT:
        map_block.append(Blocker(code="drive_not_flat", text=f"--drive {drive}"))
    if record_supplied:
        map_block.append(Blocker(code="record_supplied", text="--record-json fixes the record"))

    blockers = (tuple(law_block), tuple(map_block))
    if requested in ("h3", "flat", "compression"):
        return GainDecision(requested=requested, effective=requested,
                            law_blockers=blockers[0], map_blockers=blockers[1])
    if requested == "map":
        if map_block:
            raise DecisionsError(f"--gain map is not applicable here "
                                 f"({'; '.join(b.text for b in map_block)})")
        return GainDecision(requested=requested, effective="map",
                            law_blockers=blockers[0], map_blockers=blockers[1])

    # Default `--gain auto` is the compression rule where it can compose (flat drive, no
    # fixed record, no --fixed-gain). Elsewhere — or if a compression build is refused — it
    # falls back to the legacy H3 law / Gain map / fixed-base chain in main().
    if (not legacy_auto_fallback and drive == DRIVE_FLAT and not record_supplied
            and fixed_gain is None):
        return GainDecision(requested="auto", effective="compression",
                            law_blockers=blockers[0], map_blockers=blockers[1],
                            chosen_by="auto-compression")
    if not law_block:
        return GainDecision(requested="auto", effective="h3", law_blockers=blockers[0],
                            map_blockers=blockers[1], chosen_by="auto-legacy-chain")
    if not map_block:
        return GainDecision(requested="auto", effective="map", law_blockers=blockers[0],
                            map_blockers=blockers[1], note="use-map",
                            chosen_by="auto-legacy-chain")
    return GainDecision(requested="auto", effective="flat", law_blockers=blockers[0],
                        map_blockers=blockers[1], note="use-flat", chosen_by="auto-legacy-chain")


def resolve_cell_mode(requested_cell: str, gain_mode: str, requested_gain: str) -> tuple[str, str | None]:
    """Resolve `--cell auto` against the effective Gain mode (flow item 3's entry).

    Returns ``(effective cell, note code)`` -- the note code ``"clean-needs-law"``
    marks the legacy print point; an explicit clean cell without the law is a
    refusal with the exact legacy text."""
    if requested_cell == "auto" and gain_mode not in ("h3", "compression"):
        return "high", "clean-needs-law"
    if requested_cell == "clean" and gain_mode not in ("h3", "compression"):
        raise DecisionsError(f"--cell clean needs the per-NAM Gain law (got --gain {requested_gain}); the "
                      f"clean cell has no calibrated fixed Gain")
    return requested_cell, None


def validate_fixed_gain(fixed_gain: int | None, gain_mode: str, record_supplied: bool) -> None:
    """Refuse a pinned `--fixed-gain` where something else picks the Gain (legacy wording).
    No pinned Gain, nothing to refuse."""
    if fixed_gain is None:
        return
    if gain_mode in ("h3", "map", "compression"):
        raise DecisionsError("--fixed-gain pins the *fixed* Gain; the per-NAM law / the Gain map / "
                      "the compression rule chooses it. Pass --gain flat to sweep the fallback")
    if record_supplied:
        raise DecisionsError("--fixed-gain composes its own record at that Gain; --record-json fixes "
                      "one and is incompatible")


def validate_h3_mode(*, table_label: object, drive: str, record_supplied: bool,
                     law_present: bool, flat_rows_present: bool, table_ds: object,
                     law_ds: object, law_rungs: object) -> None:
    """The law's `A(Gain)` was compiled with the fixed cab-off cell, the flat drive bank and
    the base `--ds`; anything else is a different operating point and is not validated."""
    if not law_present:
        raise DecisionsError(f"--gain h3 needs a compiled gain law in {table_label}; the table must be "
                      f"recompiled offline with a gain table")
    if not flat_rows_present:
        raise DecisionsError(f"--gain h3 needs the per-Gain record rows (p_flat(Gain)) in "
                      f"{table_label}; the table must be recompiled offline with per-Gain rows")
    if record_supplied:
        raise DecisionsError("--gain h3 composes its own record at the chosen Gain; "
                      "--record-json fixes one and is incompatible")
    if drive != DRIVE_FLAT:
        raise DecisionsError(f"--gain h3 is compiled with --drive {DRIVE_FLAT} (got {drive})")
    law_ds_eff = DEFAULT_DS if law_ds is None else int(law_ds)
    if int(table_ds) != law_ds_eff:
        have = list(law_rungs or [law_ds])
        raise DecisionsError(f"--gain h3 is compiled at --ds {', '.join(map(str, have))} "
                      f"(got --ds {table_ds}); other rungs use the Gain map or the fixed "
                      f"base Gain (--gain auto, map or flat)")


def validate_compression_mode(*, drive: str, record_supplied: bool) -> None:
    """The compression rule composes its own per-Gain record on the flat-drive path."""
    if drive != DRIVE_FLAT:
        raise DecisionsError(f"--gain compression is composed with --drive {DRIVE_FLAT} "
                      f"(got {drive})")
    if record_supplied:
        raise DecisionsError("--gain compression composes its own per-Gain record; "
                      "--record-json fixes one and is incompatible")


def require_clean_block(cc: dict | None, *, for_compression: bool = False) -> dict:
    """The clean cell's compiled block is required where a clean build was resolved."""
    if cc is None:
        raise DecisionsError("--gain compression --cell clean needs a compiled clean cell"
              if for_compression else
              "--cell clean needs a compiled clean cell in the table; "
              "the table must be recompiled offline with one")
    return cc


# ---------------------------------------------------------------------------
# 3. Cell selection cascades (flow item 3)
# ---------------------------------------------------------------------------

class _AttemptFail(Exception):
    """Internal: one cascade candidate failed; carries the attempt's recorded fields."""

    def __init__(self, code: str, detail: str | None = None, gain: int | None = None,
                 clamped_at: str | None = None, shortfall_dbc: float | None = None):
        self.code = code
        self.detail = detail
        self.gain = gain
        self.clamped_at = clamped_at
        self.shortfall_dbc = shortfall_dbc
        super().__init__(detail or code)


@dataclass(frozen=True, kw_only=True)
class CellAttempt:
    """One cascade candidate and its outcome. ``reason`` is a stable code;
    ``detail`` carries the legacy message where one exists (the H3 cascade's
    `why` text / a solver refusal); ``result`` is the solver's plan when ok."""

    candidate: str                  # "high" / "clean"
    ok: bool
    reason: str | None = None
    detail: str | None = None
    gain: int | None = None
    clamped_at: str | None = None
    shortfall_dbc: float | None = None
    result: dict | None = None


@dataclass(frozen=True, kw_only=True)
class CellDecision:
    """The cell cascade's outcome: candidate order tried, every attempt with
    its code, the chosen cell and (compression) whether neither candidate was
    viable and the default high cell took over."""

    mode: str                        # "compression" / "h3"
    order: tuple[str, ...]           # candidate order tried
    chosen: str                      # effective cell
    attempts: tuple[CellAttempt, ...] = ()
    plan: dict | None = None         # the chosen attempt's solver result
    fallback: bool = False           # compression: neither viable -> default high
    reason: str | None = None        # stable code for the final state
    gate_threshold_dbc: float | None = None
    gate_level_dbfs: float | None = None
    h3_play_dbc: float | None = None   # observation (None = unavailable)


def _cell_order(class_gate: dict | None, h3_play: float | None) -> tuple[str, ...]:
    """The playing-level H3 gate sets the candidate order: hot enough sources
    try the high cell first, everything else (and every source whose playing
    level is unmeasurable) tries the clean cell first."""
    if class_gate and h3_play is not None and h3_play >= float(class_gate["threshold_dbc"]):
        return ("high", "clean")
    return ("clean", "high")


def _gate_fields(class_gate: dict | None, h3_play: float | None) -> dict:
    return {"gate_threshold_dbc": (float(class_gate["threshold_dbc"]) if class_gate else None),
            "gate_level_dbfs": (float(class_gate["level_dbfs"]) if class_gate else None),
            "h3_play_dbc": h3_play}


def decide_cell_compression_auto(*, class_gate: dict | None, clean_block: dict | None,
                                 law: dict | None, flat_rows: dict | None,
                                 h3_target_dbc: float | None, h3_play_dbc: float | None,
                                 p_nam: list[float], table: dict, rate: int,
                                 cab_add: list[float] | None = None) -> CellDecision:
    """The compression cascade: pick the cell by the physical rule (H3 gate /
    cascade), *not* by the knee -- the Gain comes later from the swell knee.

    Feasibility runs through the original solvers; a candidate fails when its
    law cannot resolve the source (clean clamps at max, the high law clamps,
    inputs are missing or a solver refuses). Unlike the H3 cascade these
    failures are swallowed -- every attempt is recorded with a code, and if
    neither candidate is viable the default high cell takes over (the
    compression Gain clamps into it later)."""
    order = _cell_order(class_gate, h3_play_dbc)
    attempts: list[CellAttempt] = []
    chosen = None
    plan = None
    for cand in order:
        try:
            if cand == "clean":
                if clean_block is None or h3_play_dbc is None:
                    raise _AttemptFail("no-clean-cell-or-playing-h3")
                p0 = choose_gain_play(clean_block, p_nam, h3_play_dbc, rate, cab_add=cab_add)
                if p0.get("clamped_at") == "max":
                    raise _AttemptFail("clean-clamps-at-max", gain=p0["gain"], clamped_at="max")
            else:
                if law is None or flat_rows is None:
                    raise _AttemptFail("no-high-cell-law")
                if h3_target_dbc is None:
                    raise _AttemptFail("no-h3-target")
                p0 = choose_gain(law, flat_rows, h3_target_dbc, p_nam, table, rate,
                                 cab_add=cab_add, clamp_out_of_range=True)
                if p0["row"].get("clamped_at"):
                    raise _AttemptFail("high-law-clamps", gain=p0["row"]["gain"],
                                       clamped_at=p0["row"].get("clamped_at"),
                                       shortfall_dbc=p0["row"].get("shortfall_dbc"))
            chosen = cand
            plan = p0
            attempt_gain = p0["gain"] if cand == "clean" else p0["row"]["gain"]
            attempt_clamped = (p0.get("clamped_at") if cand == "clean"
                               else p0["row"].get("clamped_at"))
            attempts.append(CellAttempt(candidate=cand, ok=True, result=p0,
                                        gain=attempt_gain, clamped_at=attempt_clamped))
            break
        except _AttemptFail as fail:
            attempts.append(CellAttempt(candidate=cand, ok=False, reason=fail.code, detail=fail.detail,
                                        gain=fail.gain, clamped_at=fail.clamped_at,
                                        shortfall_dbc=fail.shortfall_dbc))
        except DecisionsError as exc:
            attempts.append(CellAttempt(candidate=cand, ok=False, reason="solver-refused", detail=str(exc)))
    if chosen is None:
        return CellDecision(mode="compression", order=order, chosen="high",
                            attempts=tuple(attempts), fallback=True, reason="neither-viable",
                            **_gate_fields(class_gate, h3_play_dbc))
    return CellDecision(mode="compression", order=order, chosen=chosen,
                        attempts=tuple(attempts), plan=plan,
                        **_gate_fields(class_gate, h3_play_dbc))


def decide_cell_h3_auto(*, class_gate: dict | None, clean_block: dict | None,
                        law: dict, flat_rows: dict, h3_target_dbc: float | None,
                        h3_play_dbc: float | None, p_nam: list[float], table: dict,
                        rate: int, cab_add: list[float] | None = None,
                        clamp_out_of_range: bool = False) -> CellDecision:
    """The legacy H3 cascade: try the natural cell for the source's playing-level
    H3 first and fall through only when that cell's law **cannot resolve** the
    source. Refusal behaviour differs from the compression cascade on purpose:

    * a clean-cell clamp at **max** disqualifies the candidate (measured: both
      clamped sources were preferred in the fixed build); a clamp at the **min**
      floor is an allowed solution;
    * a high-cell clamp is *unresolved* (the source is outside the compiled A
      range), so it falls through rather than answering;
    * solver refusals become attempt codes; if no candidate resolves, the
      combined legacy refusal is raised (``--cell auto: neither cell's Gain law
      resolves this source (...)``)."""
    order = _cell_order(class_gate, h3_play_dbc)
    attempts: list[CellAttempt] = []
    why = None
    chosen = None
    plan = None
    for cand in order:
        try:
            if cand == "clean":
                if clean_block is None:
                    raise _AttemptFail("no-clean-cell", detail="no clean cell compiled")
                p0 = choose_gain_play(clean_block, p_nam, h3_play_dbc, rate, cab_add=cab_add)
                if p0.get("clamped_at") == "max":
                    # A clamp is not a solution: the source is beyond what this cell
                    # reaches at the playing level.
                    why = (f"clean cell: clamps at its max Gain ({p0['gain']}) — the "
                           f"source is out of its reach")
                    attempts.append(CellAttempt(candidate=cand, ok=False,
                                                reason="clean-clamps-at-max",
                                                detail=why, gain=p0["gain"], clamped_at="max"))
                    continue
            else:
                p0 = choose_gain(law, flat_rows, h3_target_dbc, p_nam, table, rate,
                                 cab_add=cab_add, clamp_out_of_range=clamp_out_of_range)
                if p0["row"].get("clamped_at"):
                    # A high-cell clamp is *unresolved*, not an answer: fall through to the clean
                    # cell, which has the playing-level law and can resolve it.
                    why = (f"high cell: its law clamps at the floor ({p0['row']['gain']}), "
                           f"{abs(p0['row'].get('shortfall_dbc') or 0):.1f} dB short — "
                           f"the source is outside the compiled A range")
                    attempts.append(CellAttempt(candidate=cand, ok=False,
                                                reason="high-law-clamps",
                                                detail=why, gain=p0["row"]["gain"],
                                                clamped_at=p0["row"].get("clamped_at"),
                                                shortfall_dbc=p0["row"].get("shortfall_dbc")))
                    continue
            chosen = cand
            plan = p0
            attempt_gain = p0["gain"] if cand == "clean" else p0["row"]["gain"]
            attempt_clamped = (p0.get("clamped_at") if cand == "clean"
                               else p0["row"].get("clamped_at"))
            attempts.append(CellAttempt(candidate=cand, ok=True, result=p0,
                                        gain=attempt_gain, clamped_at=attempt_clamped))
            break
        except _AttemptFail as fail:
            why = f"{cand} cell: {fail.detail}"
            attempts.append(CellAttempt(candidate=cand, ok=False, reason=fail.code, detail=why,
                                        gain=fail.gain, clamped_at=fail.clamped_at))
        except DecisionsError as exc:
            why = f"{cand} cell: {exc}"
            attempts.append(CellAttempt(candidate=cand, ok=False, reason="solver-refused", detail=why))
    if chosen is None or plan is None:
        raise DecisionsError(f"--cell auto: neither cell's Gain law resolves this source "
                      f"({why})")
    return CellDecision(mode="h3", order=order, chosen=chosen, attempts=tuple(attempts),
                        plan=plan, **_gate_fields(class_gate, h3_play_dbc))


@dataclass(frozen=True, kw_only=True)
class ClassGateDecision:
    """The clean-source (class) gate on the playing level (high cell only).

    ``margin_dbc`` is the legacy ``rail_margin`` observation (playing level
    minus the rail-flat H3); ``reason`` is the exact legacy refusal text when
    the gate rejects."""

    applies: bool
    ok: bool
    h3_play_dbc: float | None = None
    threshold_dbc: float | None = None
    level_dbfs: float | None = None
    margin_dbc: float | None = None
    reason: str | None = None


def decide_class_gate(h3_play_dbc: float | None, class_gate: dict | None) -> ClassGateDecision:
    """A table without a compiled gate, or a source whose fundamental is
    unmeasurable at that level, still resolves a cell -- the gate simply does
    not apply. Otherwise a playing level below the threshold means the high
    cell is railed there and its law only matches the small signal."""
    if not class_gate or h3_play_dbc is None:
        return ClassGateDecision(applies=False, ok=True)
    threshold = float(class_gate["threshold_dbc"])
    level = float(class_gate["level_dbfs"])
    margin = h3_play_dbc - float(class_gate["rail_flat_dbc"])
    if h3_play_dbc < threshold:
        reason = (
            f"this source is too clean for --gain h3 in the high-gain cell: its H3 at "
            f"{level:+.0f} dBFS is {h3_play_dbc:+.2f} dBc, i.e. "
            f"{h3_play_dbc - threshold:+.2f} dB below the class threshold "
            f"{threshold:+.1f} dBc — the high cell is railed there, so "
            f"the law only matches the small signal. "
            f"`--cell clean` or `--cell auto` uses the clean cell instead")
        return ClassGateDecision(applies=True, ok=False, h3_play_dbc=h3_play_dbc,
                                 threshold_dbc=threshold, level_dbfs=level,
                                 margin_dbc=margin, reason=reason)
    return ClassGateDecision(applies=True, ok=True, h3_play_dbc=h3_play_dbc,
                             threshold_dbc=threshold, level_dbfs=level, margin_dbc=margin)


# ---------------------------------------------------------------------------
# Hot-clean eligibility (the gate itself; the retry mechanics stay in the root)
# ---------------------------------------------------------------------------

@dataclass(frozen=True, kw_only=True)
class HotCleanDecision:
    """Whether `--hot-clean` would rebuild this build. ``reason`` is a stable
    code (``None`` when it applies). Score *availability* is kept distinct
    from advice quality: a missing score is ``"no-score"``, never ``"below-cut"``."""

    applies: bool
    reason: str | None = None


def hot_clean_eligible(*, mode: str, cell: str, requested_cell: str,
                       h3_play_dbc: float | None, ds: int, score: float | None,
                       cut: float, enabled: bool, default_ds: int = DEFAULT_DS,
                       min_h3_dbc: float = HOT_CLEAN_MIN_H3_DBC) -> HotCleanDecision:
    """The `--hot-clean` gate as a pure predicate. The gate is the **far score**
    (fitted on cab-off conversions; reported but not advised on cab-on), and it
    also requires a hot enough source (`HOT_CLEAN_MIN_H3_DBC`) because the hot
    row is a fixed ~-10 dBc operating point. Legacy hot-clean eligibility is
    H3-only and clean-cell-only, and an explicit `--cell` never switches. The
    environment kill switch is decoded by the caller into ``enabled``."""
    if h3_play_dbc is None:
        return HotCleanDecision(applies=False, reason="no-playing-h3")
    if float(h3_play_dbc) < min_h3_dbc:
        return HotCleanDecision(applies=False, reason="source-too-clean")
    if not enabled:
        return HotCleanDecision(applies=False, reason="disabled")
    if requested_cell != "auto":
        return HotCleanDecision(applies=False, reason="explicit-cell")
    if cell != "clean":
        return HotCleanDecision(applies=False, reason="not-clean-cell")
    if mode != "h3":
        return HotCleanDecision(applies=False, reason="not-h3-mode")
    if int(ds) != int(default_ds):
        return HotCleanDecision(applies=False, reason="wrong-ds")
    if score is None:
        return HotCleanDecision(applies=False, reason="no-score")
    if float(score) < float(cut):
        return HotCleanDecision(applies=False, reason="below-cut")
    return HotCleanDecision(applies=True)


# ---------------------------------------------------------------------------
# The conversion-level bundle and the readable default chain
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Direct-amp headroom correction (ordinary automatic path only)
# ---------------------------------------------------------------------------

DIRECT_HEADROOM_THRESHOLD_DB = 26.0
DIRECT_HEADROOM_MAKEUP_CAP_DB = 6
DIRECT_HEADROOM_AMP_BASE = 9567
DIRECT_HEADROOM_RIG_BASE = 8192
DIRECT_HEADROOM_AMP_UNITS_PER_DB = record_ops.VOLUME_UNITS_PER_DB
DIRECT_HEADROOM_RIG_UNITS_PER_12DB = 8192


@dataclass(frozen=True, kw_only=True)
class DirectHeadroomEvidence:
    """Eligibility facts for the direct-amp headroom correction.

    The converter derives these from the *original request* and the *final
    resolved settings* before calling :func:`direct_headroom_decision`. All
    conditions are deliberately conservative: any unsupported, forced, manual,
    fallback, custom or refined path skips the correction.
    """

    automatic_gain: bool = True
    automatic_cell: bool = True
    automatic_cab: bool = True
    builtin_container: bool = True
    shipped_calibration: bool = True
    effective_compression: bool = True
    high_cell: bool = True
    measured_direct_cab_off: bool = True
    forced: bool = False
    fallback_or_retry: bool = False
    supplied_record: bool = False
    fixed_or_manual_mode: bool = False
    custom_record_eq: bool = False
    fine_fit: bool = False
    range_fit_applied: bool = False


@dataclass(frozen=True, kw_only=True)
class DirectHeadroomDecision:
    """Immutable result of the direct-amp headroom decision.

    ``reason`` is a stable machine-readable code and ``skip_reason`` is the
    human-readable explanation (None only when applied). The before/after
    values are actual stored values; requested arithmetic targets are retained
    separately so an out-of-range skip is explicit and never clamped.
    """

    eligible: bool
    applied: bool
    reason: str
    skip_reason: str | None
    peak_db: float | None
    requested_cut_db: int | None
    applied_cut_db: int
    makeup_db: int
    requested_makeup_db: int | None
    amp_before: int | None
    amp_requested_after: int | None
    amp_after: int | None
    rig_before: int | None
    rig_requested_after: int | None
    rig_after: int | None
    threshold_db: float = DIRECT_HEADROOM_THRESHOLD_DB
    makeup_cap_db: int = DIRECT_HEADROOM_MAKEUP_CAP_DB
    amp_units_per_db: int = DIRECT_HEADROOM_AMP_UNITS_PER_DB
    rig_units_per_12db: int = DIRECT_HEADROOM_RIG_UNITS_PER_12DB

    def as_dict(self) -> dict:
        """Additive JSON-report object with explicit units and skip reason."""
        def _delta(before, after):
            return (after - before) if isinstance(before, int) and isinstance(after, int) else None
        return {
            "policy": "direct_amp_headroom/1",
            "eligible": self.eligible,
            "applied": self.applied,
            "reason": self.reason,
            "skip_reason": self.skip_reason,
            "peak_db": self.peak_db,
            "threshold_db": self.threshold_db,
            "requested_cut_db": self.requested_cut_db,
            "applied_cut_db": self.applied_cut_db,
            "makeup_db": self.makeup_db,
            "requested_makeup_db": self.requested_makeup_db,
            "makeup_cap_db": self.makeup_cap_db,
            "amp_before": self.amp_before,
            "amp_requested_after": self.amp_requested_after,
            "amp_after": self.amp_after,
            "rig_before": self.rig_before,
            "rig_requested_after": self.rig_requested_after,
            "rig_after": self.rig_after,
            "amp_units_per_db": self.amp_units_per_db,
            "rig_units_per_12db": self.rig_units_per_12db,
            "units": {
                "peak": "dB",
                "threshold": "dB",
                "cut": "dB",
                "makeup": "dB",
                "volume_parameters": "14-bit integer parameter units",
                "amp_volume_units_per_db": self.amp_units_per_db,
                "rig_volume_units_per_12db": self.rig_units_per_12db,
            },
            "amp_volume": {
                "unit": 1280, "index": 3,
                "before": self.amp_before, "requested_after": self.amp_requested_after,
                "after": self.amp_after, "delta_units": _delta(self.amp_before, self.amp_after),
                "units_per_db": self.amp_units_per_db,
            },
            "rig_volume": {
                "unit": 513, "index": 0,
                "before": self.rig_before, "requested_after": self.rig_requested_after,
                "after": self.rig_after, "delta_units": _delta(self.rig_before, self.rig_after),
                "units_per_12db": self.rig_units_per_12db,
            },
        }


def _is_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_record(record) -> tuple[bool, str | None]:
    """Validate the arithmetic inputs (DC bin excluded) before any arithmetic."""
    if record is None:
        return False, "record is missing"
    try:
        values = list(record)[1:]
    except TypeError:
        return False, "record is not a sequence"
    if not values:
        return False, "record has no non-DC bins"
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, "record contains a non-numeric bin"
        if not math.isfinite(float(value)):
            return False, "record contains a non-finite bin"
    return True, None


def direct_headroom_decision(record, *, amp_before, rig_before,
                             requested_ds, resolved_ds,
                             evidence: DirectHeadroomEvidence | None = None,
                             volume_trim_db: object = 0.0) -> DirectHeadroomDecision:
    """Pure direct-amp headroom policy decision.

    Applies only to the ordinary automatic high-cell compression path with a
    measured direct source, built-in container, shipped table, DS 14336,
    Amp Volume 9567 and Rig Volume 8192.  The fixed rule is::

        peak_db = round(max(record[1:]), 4)
        cut_db = max(0, ceil(peak_db - 26.0))
        amp_after = amp_before - cut_db * 700
        makeup_db = min(cut_db, 6)
        rig_after = rig_before + round(8192 * makeup_db / 12)

    No exception is raised for unsupported/missing/invalid evidence: the
    correction is skipped, both writes are withheld, and an explicit reason
    is returned.  If either computed value is outside 0..16383 both writes
    are skipped (never wrapped or clamped).
    """
    ev_ok = evidence is not None
    a_ok = _is_plain_int(amp_before) and 0 <= amp_before <= 16383
    r_ok = _is_plain_int(rig_before) and 0 <= rig_before <= 16383
    rec_ok, rec_problem = _valid_record(record)
    trim_ok = (not isinstance(volume_trim_db, bool)
               and isinstance(volume_trim_db, (int, float))
               and math.isfinite(float(volume_trim_db)))
    ds_ok = _is_plain_int(requested_ds) and _is_plain_int(resolved_ds)

    if not ev_ok or not rec_ok or not a_ok or not r_ok or not trim_ok or not ds_ok:
        problems = []
        if not ev_ok:
            problems.append("eligibility evidence is missing")
        if not rec_ok:
            problems.append(rec_problem)
        if not a_ok:
            problems.append("Amp Volume 1280:3 before value is missing or invalid")
        if not r_ok:
            problems.append("Rig Volume 513:0 before value is missing or invalid")
        if not trim_ok:
            problems.append("volume trim value is missing or non-finite")
        if not ds_ok:
            problems.append("DS requested/resolved evidence is missing or invalid")
        return DirectHeadroomDecision(
            eligible=False, applied=False,
            reason="missing_evidence" if not ev_ok else "invalid_evidence",
            skip_reason="; ".join(problems),
            peak_db=None, requested_cut_db=None, applied_cut_db=0, makeup_db=0,
            requested_makeup_db=None,
            amp_before=amp_before if a_ok else None, amp_requested_after=None,
            amp_after=amp_before if a_ok else None,
            rig_before=rig_before if r_ok else None, rig_requested_after=None,
            rig_after=rig_before if r_ok else None,
        )

    ev = evidence
    peak_db = record_ops.record_peak_db(record)
    requested_cut = max(0, math.ceil(peak_db - DIRECT_HEADROOM_THRESHOLD_DB))
    requested_makeup = min(requested_cut, DIRECT_HEADROOM_MAKEUP_CAP_DB)

    failures: list[tuple[str, str]] = []
    if not ev.automatic_gain:
        failures.append(("manual_gain", "original Gain selection was not automatic"))
    if not ev.automatic_cell:
        failures.append(("manual_cell", "original cell selection was not automatic"))
    if not ev.automatic_cab:
        failures.append(("manual_cab", "original cabinet selection was not automatic"))
    if not ev.builtin_container:
        failures.append(("custom_container", "custom container is excluded"))
    if not ev.shipped_calibration:
        failures.append(("custom_calibration", "custom calibration table is excluded"))
    if ev.forced:
        failures.append(("forced", "forced conversion is excluded"))
    if ev.fallback_or_retry:
        failures.append(("fallback_or_retry", "fallback/retry path is excluded"))
    if ev.supplied_record:
        failures.append(("supplied_record", "supplied record path is excluded"))
    if ev.fixed_or_manual_mode:
        failures.append(("fixed_or_manual_mode", "fixed/manual mode is excluded"))
    if ev.custom_record_eq:
        failures.append(("custom_record_eq", "custom record EQ is excluded"))
    if ev.fine_fit:
        failures.append(("fine_fit", "fine fit is excluded"))
    if ev.range_fit_applied:
        failures.append(("range_fit_applied", "applied automatic range fit is excluded"))
    if float(volume_trim_db) != 0.0:
        failures.append(("nonzero_volume_trim", "nonzero explicit volume trim is excluded"))
    if not ev.effective_compression:
        failures.append(("not_compression_mode", "effective Gain mode is not compression"))
    if not ev.high_cell:
        failures.append(("not_high_cell", "final cell is not the high cell"))
    if resolved_ds != 14336 or requested_ds != 14336:
        failures.append(("ds_not_14336",
                         f"requested/resolved DS is not 14336 ({requested_ds}/{resolved_ds})"))
    if not ev.measured_direct_cab_off:
        failures.append(("cab_not_measured_direct",
                         "source was not measured direct with cabinet off; a cab asset "
                         "fallback or forced cab off is not evidence"))
    if amp_before != DIRECT_HEADROOM_AMP_BASE:
        failures.append(("amp_volume_not_9567",
                         f"Amp Volume 1280:3 is {amp_before}, not {DIRECT_HEADROOM_AMP_BASE}"))
    if rig_before != DIRECT_HEADROOM_RIG_BASE:
        failures.append(("rig_volume_not_8192",
                         f"Rig Volume 513:0 is {rig_before}, not {DIRECT_HEADROOM_RIG_BASE}"))

    if failures:
        return DirectHeadroomDecision(
            eligible=False, applied=False, reason=failures[0][0],
            skip_reason="; ".join(text for _, text in failures),
            peak_db=peak_db, requested_cut_db=requested_cut, applied_cut_db=0,
            makeup_db=0, requested_makeup_db=requested_makeup,
            amp_before=amp_before, amp_requested_after=None, amp_after=amp_before,
            rig_before=rig_before, rig_requested_after=None, rig_after=rig_before,
        )

    if requested_cut == 0:
        return DirectHeadroomDecision(
            eligible=True, applied=False, reason="below-threshold",
            skip_reason=(f"peak {peak_db:.4f} dB is at or below the "
                         f"{DIRECT_HEADROOM_THRESHOLD_DB:.4f} dB threshold; zero cut, no edits"),
            peak_db=peak_db, requested_cut_db=0, applied_cut_db=0, makeup_db=0,
            requested_makeup_db=0,
            amp_before=amp_before, amp_requested_after=amp_before, amp_after=amp_before,
            rig_before=rig_before, rig_requested_after=rig_before, rig_after=rig_before,
        )

    amp_proposed = amp_before - requested_cut * DIRECT_HEADROOM_AMP_UNITS_PER_DB
    rig_proposed = rig_before + int(round(
        DIRECT_HEADROOM_RIG_UNITS_PER_12DB * requested_makeup / 12.0))
    out_of_range = []
    if not (0 <= amp_proposed <= 16383):
        out_of_range.append(f"Amp Volume 1280:3 {amp_proposed} outside 0..16383")
    if not (0 <= rig_proposed <= 16383):
        out_of_range.append(f"Rig Volume 513:0 {rig_proposed} outside 0..16383")
    if out_of_range:
        return DirectHeadroomDecision(
            eligible=True, applied=False, reason="out_of_range",
            skip_reason="out of range; both writes skipped: " + "; ".join(out_of_range),
            peak_db=peak_db, requested_cut_db=requested_cut, applied_cut_db=0,
            makeup_db=0, requested_makeup_db=requested_makeup,
            amp_before=amp_before, amp_requested_after=amp_proposed, amp_after=amp_before,
            rig_before=rig_before, rig_requested_after=rig_proposed, rig_after=rig_before,
        )

    return DirectHeadroomDecision(
        eligible=True, applied=True, reason="applied", skip_reason=None,
        peak_db=peak_db, requested_cut_db=requested_cut, applied_cut_db=requested_cut,
        makeup_db=requested_makeup, requested_makeup_db=requested_makeup,
        amp_before=amp_before, amp_requested_after=amp_proposed, amp_after=amp_proposed,
        rig_before=rig_before, rig_requested_after=rig_proposed, rig_after=rig_proposed,
    )


@dataclass(frozen=True, kw_only=True)
class OperatingPoint:
    """What one conversion decided, captured at the decision points.

    The sub-results carry the observations and reason codes; this bundle is the
    conversion-level summary. Semantics of
    the Gain fields: ``raw_gain`` is what the source's measurement asked for
    before any clamp (the compression knee rule); ``applied_gain`` is what the
    composed record actually uses; ``clamped_at`` is the clamp detail at
    application. For the H3 path the solver's Gain *is* the operating point
    (a clamping min/max is recorded in ``CellAttempt``/the plan), so
    ``raw_gain == applied_gain`` there."""

    cab: CabinetDecision | None = None
    gain_mode: GainDecision | None = None
    cell: CellDecision | None = None        # None when the cell was explicit
    cell_switch: CellSwitch | None = None   # compression post-check outcome
    knee: KneeGain | None = None            # compression only
    raw_gain: int | None = None
    applied_gain: int | None = None
    clamped_at: str | None = None
    # Why the cell selection is what it is -- captured at the point of
    # selection so the report layer never infers it from a missing object:
    # "cascade" (decide_cell_* ran), resolve_cell_mode's note code
    # ("clean-needs-law"), "explicit" (--cell named a cell under the law),
    # or "none" (the path selects no cell at all, e.g. a supplied record).
    cell_requested: str | None = None
    cell_reason: str | None = None


class PlanError(DecisionsError):
    """A `plan_automatic` failure carrying the stable code the CLI keys on.

    The bounded retry sequence classifies recoverable failures by *code*, never by
    message text; sites whose old behaviour was a terminal refusal raise plain
    :class:`DecisionsError` and stay terminal.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, kw_only=True)
class AutomaticRequest:
    """The request-side inputs the automatic chain needs (no CLI objects, no env)."""

    record_supplied: bool = False
    explicit_preset: Path | None = None
    metadata_gain: object = None
    gear_type: str | None = None
    drive: str = DRIVE_FLAT
    fixed_gain: int | None = None
    requested_cell: str = "auto"
    clean_ds: int | None = None
    legacy_auto_fallback: bool = False   # the bounded retry sequence sets this; planning stays pure


def plan_automatic(request: AutomaticRequest, cal, obs: SourceMeasurements, *,
                   default_preset: Path | None = None,
                   cab_decision=None,
                   cab_add: list[float] | None = None,
                   want_record: bool = True) -> OperatingPoint:
    """The default conversion's decision chain in one short function (reference
    flow items 1-6): cabinet -> gain mode -> cell cascade -> raw Gain ->
    post-check switch -> clamp-and-compose at the applied Gain.

    Pure: observations come from ``obs`` (typed measurements -- the caller
    applies development knobs like ``--h3-offset-db`` to them beforehand),
    table facts from ``cal``, and ``table``/``cab_add`` are whatever effective
    rows the caller resolved (cab-on shifts both). The CLI root wires the same
    primitives step by step around its renders and prints; the pipeline now runs
    through this function instead."""
    law = cal.row.get("gain_law")
    flat_rows = cal.row.get("gain_flat")

    # 1. cabinet: the caller that already resolved the decision (the pipeline's
    # stage 1) passes it in so one conversion classifies exactly once and the
    # planner, composition and report agree; the standalone convenience entry
    # point without a decision still classifies from `obs`/`default_preset`.
    cab = cab_decision if cab_decision is not None else decide_cabinet(
        "auto", record_supplied=request.record_supplied,
        explicit_preset=request.explicit_preset,
        metadata_gain=request.metadata_gain, gear_type=request.gear_type,
        hf=obs.hf, default_preset=default_preset)

    # 2. gain mode: compression where it can compose, else the legacy chain
    mode = decide_gain_mode("auto", drive=request.drive, record_supplied=request.record_supplied,
                            fixed_gain=request.fixed_gain, law_present=law is not None,
                            flat_rows_present=flat_rows is not None,
                            table_ds=cal.row["ds"], law_ds=(law or {}).get("ds"),
                            flat_for_ds_present=cal.row.get("gain_flat_for_ds") is not None,
                            legacy_auto_fallback=request.legacy_auto_fallback)
    cell_mode, _ = resolve_cell_mode(request.requested_cell, mode.effective, "auto")
    validate_fixed_gain(request.fixed_gain, mode.effective, request.record_supplied)

    # Only the composed branches need the S1 band powers: a supplied record
    # resolves to flat (Direct-Amp) with no measurements at all, and the map
    # branch works off the growth slope alone.
    p_nam = obs.p_nam
    if mode.effective in ("compression", "h3") and p_nam is None:
        raise DecisionsError("the source's band powers are unmeasured; a composed Gain needs the S1 measurement")

    if mode.effective == "compression":
        # 3. cell by the physical rule; 4. raw Gain from the knee; 5. post-check switch,
        # then clamp to the selected cell's limits and compose at the applied Gain.
        cg = (law or {}).get("class_gate") or {}
        cc = cal.capabilities.clean_block(cal.row, request.clean_ds)
        if cc is None and request.clean_ds is not None:
            raise DecisionsError(f"no clean cell compiled at --clean-ds {request.clean_ds}")
        cell_dec = None
        chosen_cell = cell_mode
        if cell_mode == "auto":
            try:
                cell_dec = decide_cell_compression_auto(
                    class_gate=cg, clean_block=cc, law=law, flat_rows=flat_rows,
                    h3_target_dbc=(obs.harmonics_ref.h3_dbc if obs.harmonics_ref else None),
                    h3_play_dbc=(obs.harmonics_play.h3_dbc if obs.harmonics_play else None),
                    p_nam=p_nam, table=cal.row, rate=cal.rate, cab_add=cab_add)
            except DecisionsError as exc:
                raise PlanError("cascade-unresolved", str(exc)) from exc
            chosen_cell = cell_dec.chosen
        if obs.swell is None:
            # A *skipped* swell stage (never requested or not applicable) is
            # not a measurement that found no knee: refusing is honest, while
            # fabricating the intercept and letting a cell clamp it into a
            # floor would silently build at an unrelated Gain.
            raise PlanError("swell-unavailable",
                            "the compression swell stage was not measured; "
                            "--gain compression needs the 220 Hz stepped-swell knee")
        # A *completed* stage whose slope never crossed 0.5 has knee_dbfs
        # None: the legacy fallback is the intercept, recorded as unavailable
        # (KneeGain.knee_available False) so reports can tell the two apart.
        knee = compression_knee_gain(obs.swell.knee_dbfs)
        sw = compression_cell_switch(chosen_cell, cell_mode, knee.raw_gain, cc,
                                     knee.knee_dbfs,
                                     obs.swell.compression_at_30_db if obs.swell else None)
        eff_cell = sw.new_cell
        if eff_cell == "clean":
            require_clean_block(cc, for_compression=True)
        if not want_record:
            # The caller composes the record; the plan supplies the decisions only
            #.
            return OperatingPoint(cab=cab, gain_mode=mode, cell=cell_dec, cell_switch=sw,
                                  knee=knee, raw_gain=knee.raw_gain)
        try:
            comp = record_ops.compose_cell_gain(p_nam, cal.row, eff_cell,
                                                cc if eff_cell == "clean" else None,
                                                knee.raw_gain, cab_add, want_fine=False)
        except record_ops.RecordError as exc:
            raise DecisionsError(str(exc)) from exc
        return OperatingPoint(cab=cab, gain_mode=mode, cell=cell_dec, cell_switch=sw,
                              knee=knee, raw_gain=knee.raw_gain, applied_gain=comp["gain"],
                              clamped_at=comp.get("clamped_at"))

    if mode.effective == "h3":
        # The auto chain only lands here when the law applies (no blockers), so
        # the applicability validations already hold.
        cg = (law or {}).get("class_gate") or {}
        cc = cal.capabilities.clean_block(cal.row, request.clean_ds)
        if cc is None and request.clean_ds is not None:
            raise DecisionsError(
                f"no clean cell compiled at --clean-ds {request.clean_ds}; the table has "
                f"{sorted((cal.row.get('clean_ds') or {}), reverse=True)}")
        h3_target_dbc = obs.harmonics_ref.h3_dbc if obs.harmonics_ref else None
        if h3_target_dbc is None:
            # a completed reference whose fundamental was unmeasurable is
            # *unavailable*, not a zero and not terminal: the bounded sequence
            # falls through to the Gain map. Explicit --gain h3 never
            # reaches this planner, so it still refuses on its own site.
            raise PlanError("h3-target-unavailable",
                            "the H3 target is unmeasurable (no fundamental in the tone render)")
        h3_play = obs.harmonics_play.h3_dbc if obs.harmonics_play else None
        cell_dec = None
        chosen_cell = cell_mode
        if cell_mode == "auto":
            try:
                cell_dec = decide_cell_h3_auto(class_gate=cg, clean_block=cc, law=law,
                                               flat_rows=flat_rows, h3_target_dbc=h3_target_dbc,
                                               h3_play_dbc=h3_play, p_nam=p_nam, table=cal.row,
                                               rate=cal.rate, cab_add=cab_add,
                                               clamp_out_of_range=True)
            except DecisionsError as exc:
                raise PlanError("law-unresolved", str(exc)) from exc
            chosen_cell = cell_dec.chosen
            plan = cell_dec.plan
        elif cell_mode == "clean":
            require_clean_block(cc)
            plan = choose_gain_play(cc, p_nam, h3_play, cal.rate, cab_add=cab_add)
        else:
            plan = choose_gain(law, flat_rows, h3_target_dbc, p_nam, cal.row, cal.rate,
                               cab_add=cab_add, clamp_out_of_range=True)
        if chosen_cell == "clean":
            applied, clamped = plan["gain"], plan.get("clamped_at")
        else:
            gate = decide_class_gate(h3_play, cg)
            if not gate.ok:
                raise PlanError("class-gate-rejected",
                                f"the high cell's class gate rejects this source ({gate.reason})")
            applied, clamped = plan["row"]["gain"], plan["row"].get("clamped_at")
        return OperatingPoint(cab=cab, gain_mode=mode, cell=cell_dec, raw_gain=applied,
                              applied_gain=applied, clamped_at=clamped)

    if mode.effective == "map":
        # 6. the source's own measured H3 growth slope on the Gain map nodes.
        applied = map_gain(obs.growth.slope_db_per_db if obs.growth else None)
        return OperatingPoint(cab=cab, gain_mode=mode, raw_gain=applied, applied_gain=applied)

    # flat: the fixed base Gain (or a pinned --fixed-gain, validated above).
    applied = int(request.fixed_gain) if request.fixed_gain is not None \
        else int(cal.row["params"]["1280:4"])
    return OperatingPoint(cab=cab, gain_mode=mode, raw_gain=applied, applied_gain=applied)
