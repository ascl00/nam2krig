#!/usr/bin/env python3
"""The validation policy: characteristic-coverage guards and the class envelope (task 07).

Pure policy over measured values and table rows -- no file reads, no CLI
objects, no rendering. The guard *numbers* (how far a source is from the
calibrated model/record) and the guard *verdicts* (which composed-record or
class-envelope limits it crosses, with the exact legacy reason wording) are
one decision; the report layer only formats what comes back here.

Moved verbatim from the CLI root in task 07; the root re-exports the names
(`guard_values`, `check_class`, `BAND`) so every caller and test keeps its
symbol.
"""
from __future__ import annotations

import math

BAND = range(1, 180)   # 86 Hz .. 15.5 kHz, the record's measured band


def guard_values(h_nam, record: list[float], row: dict) -> dict:
    """The characteristic-coverage and composed-record guard numbers (the table's `guards` are limits).

    * `model_d_db`      rms(H_nam - h_ref)               -- how far the source's transfer is
                                                          from the calibrated model's;
    * `record_mean_shift_db` mean(record - reference)     -- the record's level vs the
                                                          calibrated record (drives the compressor);
    * `record_rms_dist_db`  rms(record - reference)       -- the whole composed record vs the
                                                          calibrated one (includes the shelf).
    """
    out = {}
    if h_nam is not None:
        h_ref = row["h_ref_db"]
        pairs = [(h_nam[k], h_ref[k]) for k in BAND
                 if h_nam[k] is not None and h_ref[k] is not None]
        out["model_d_db"] = round(math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs)), 3) \
            if pairs else None
    ref = row["reference_record_db"]
    mean_shift = sum(record[k] - ref[k] for k in BAND) / len(BAND)
    rms_dist = math.sqrt(sum((record[k] - ref[k]) ** 2 for k in BAND) / len(BAND))
    out["record_mean_shift_db"] = round(mean_shift, 3)
    out["record_rms_dist_db"] = round(rms_dist, 3)
    return out


def guard_states(guards: dict | None, thresholds: dict) -> dict:
    """Per-check state of the numeric guard families, owned by this policy module.

    The report renders these states; it never reruns a comparison itself (task
    07 contract). Each value is one of:

    * ``"skipped"``  -- the number was not measured (e.g. no H1 transfer on a
      supplied record: `model_d_db` stays None);
    * ``"within"``   -- measured, inside the table's limit;
    * ``"exceeded"`` -- measured, outside the limit (`check_class` turns this
      into the legacy reason text from the same state).
    """
    g = guards or {}

    def _state(value, limit, absolute=False):
        if value is None:
            return "skipped"
        v = abs(float(value)) if absolute else float(value)
        return "exceeded" if v > float(limit) else "within"

    return {
        "model_d": _state(g.get("model_d_db"),
                          thresholds.get("model_transfer_d_max_db", 6.0)),
        "mean_shift": _state(g.get("record_mean_shift_db"),
                             thresholds.get("record_mean_shift_max_db", 4.0), absolute=True),
        "rms_dist": _state(g.get("record_rms_dist_db"),
                           thresholds.get("record_rms_dist_max_db", 8.0)),
    }


def check_class(metrics: dict, row: dict, guards: dict | None = None) -> list[str]:
    reasons = []
    if guards is not None:
        thresholds = row.get("guards", {})
        states = guard_states(guards, thresholds)
        d = guards.get("model_d_db")
        if states["model_d"] == "exceeded":
            reasons.append(
                f"model transfer is {d:.2f} dB rms from the calibrated model's "
                f"{row.get('model', {}).get('name', '?')} (limit "
                f"{float(thresholds.get('model_transfer_d_max_db', 6.0)):.1f} dB) -- this NAM is "
                f"outside the calibrated characteristic envelope, so the compiled record and "
                f"level will not transfer reliably")
        shift = guards.get("record_mean_shift_db")
        if states["mean_shift"] == "exceeded":
            reasons.append(f"composed record mean shift {shift:+.2f} dB exceeds "
                           f"+-{float(thresholds.get('record_mean_shift_max_db', 4.0)):.1f} dB")
        dist = guards.get("record_rms_dist_db")
        if states["rms_dist"] == "exceeded":
            reasons.append(f"composed record is {dist:.2f} dB rms from the calibrated record "
                           f"(limit {float(thresholds.get('record_rms_dist_max_db', 8.0)):.1f} dB)")
    if metrics is not None:
        # The crest/decay reference is the **source-class** reference, not the delivering
        # cell's own stats: otherwise the `--ds` cell would change which sources are
        # admitted, and the class must not depend on where the tail is dialled.
        cls = dict((guards or {}).get("class") or row.get("guards", {}).get("class") or {})
        crest_ref = float(cls.get("crest", row["crest_flat"]))
        decay_ref = float(cls.get("decay_2_8k_dbs", row["decay_flat_dbs"]))
        if abs(metrics["ss_gain_db"] - float(row["ss_gain_db"])) > 8.0:
            reasons.append(f"small-signal gain {metrics['ss_gain_db']:+.2f} dB is more than 8 dB "
                           f"from the cell's {float(row['ss_gain_db']):+.2f} dB")
        if abs(metrics["crest"] - crest_ref) > 1.0:
            reasons.append(f"crest {metrics['crest']:.3f} is more than 1.0 from the class "
                           f"reference {crest_ref:.3f}")
        if metrics["decay_n"] < 1:
            reasons.append("no qualifying note to measure the 2-8 kHz decay")
        elif abs(metrics["decay_2_8k_dbs"] - decay_ref) > 35.0:
            reasons.append(f"2-8 kHz decay {metrics['decay_2_8k_dbs']:.1f} dB/s is more than "
                           f"35 dB/s from the class reference {decay_ref:.1f} dB/s")
    return reasons
