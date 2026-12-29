#!/usr/bin/env python3
"""Dense knee sweeps, compression analysis, validity and bounded retries.

Owns the 40-point 48 kHz NAM knee acquisition protocol, exact-frequency sweep
analysis, knee validity/reasons, cache identity and the bounded reason-specific
retry protocols (EXT/M2A).  Native rendering and audio I/O are delegated to
:mod:`nam2krig.measure.renderer`.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..dense_types import (
    BINARY_RATE_HZ, KNEE_BINS, NAM_RATE_HZ, DenseIntegrityError,
    DenseMeasurement, KneePoint,
)
from . import renderer as _measurements
from .renderer import (
    _WavError, _read_native_wav, _run_render_process,
)

FATAL_MEASUREMENT_REASONS = frozenset({
    "renderer_failed", "render_failed", "model_unreadable", "work_io_failed",
    "analysis_failed", "output_missing", "output_unreadable", "nonfinite_output",
    "rate_mismatch", "frame_count_mismatch", "wav_invalid", "wav_format_invalid",
    "channel_count_not_mono", "wav_header_invalid", "wav_data_invalid",
    "unsupported_native_rate", "peak_at_or_over_fullscale",
    "nonfinite_samples", "incomplete_sweep", "aligned_window_out_of_range",
    "alignment_invalid", "nonfinite_crossing",
})


def _require_number(value: Any, name: str, *, positive: bool = False,
                    nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if positive and out <= 0:
        raise ValueError(f"{name} must be > 0")
    if nonnegative and out < 0:
        raise ValueError(f"{name} must be >= 0")
    return out


def _samples(seconds: float, rate: int) -> int:
    return int(round(float(seconds) * rate))


def _step_timing(rate: int, p: Mapping[str, Any], frequency_hz: float) -> dict[str, Any]:
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    t = p["timing"]
    settle_cycles = float(t["settle_cycles"])
    measure_cycles = float(t["measure_cycles"])
    settle_n = max(int(math.ceil(float(t["min_settle_s"]) * rate - 1e-12)),
                   int(math.ceil(settle_cycles * rate / f - 1e-12)))
    measure_n = max(int(math.ceil(float(t["min_measure_s"]) * rate - 1e-12)),
                    int(math.ceil(measure_cycles * rate / f - 1e-12)))
    if settle_n < 2 or measure_n < 2:
        raise ValueError("timing window too short")
    return {
        "settle_samples": int(settle_n),
        "measure_samples": int(measure_n),
        "step_samples": int(settle_n + measure_n),
        "settle_s": settle_n / rate,
        "measure_s": measure_n / rate,
        "settle_cycles": settle_n * f / rate,
        "measure_cycles": measure_n * f / rate,
        "ramp_samples": int(min(_samples(t["ramp_s"], rate), settle_n)),
    }


def _conditioning_samples(rate: int, p: Mapping[str, Any], f: float) -> int:
    c = p["conditioning"]
    if not c["enabled"]:
        return 0
    n = max(int(math.ceil(float(c["min_s"]) * rate - 1e-12)),
            int(math.ceil(float(c["cycles"]) * rate / f - 1e-12)))
    return int(max(n, 2))


def _marker_template(rate: int, p: Mapping[str, Any]) -> np.ndarray:
    m = p["markers"]
    n = max(_samples(m["duration_s"], rate), 4)
    fade = max(1, min(_samples(m["fade_s"], rate), n // 2))
    w = np.ones(n)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        w[:fade] = ramp
        w[-fade:] = ramp[::-1]
    t = np.arange(n) / rate
    return 10.0 ** (float(m["level_dbfs"]) / 20.0) * w * np.sin(
        2 * math.pi * float(m["frequency_hz"]) * t)


def _ordered_levels(levels: Sequence[float], direction: str) -> list[float]:
    vals = [float(x) for x in levels]
    if not vals:
        raise ValueError("levels must not be empty")
    if len(set(vals)) != len(vals):
        raise ValueError("levels must be unique within a chunk")
    if direction == "asc":
        return sorted(vals)
    if direction == "desc":
        return sorted(vals, reverse=True)
    raise ValueError(f"direction must be 'asc' or 'desc', got {direction!r}")


def _marker_match(output: np.ndarray, template: np.ndarray,
                  lo_pos: int, hi_pos: int) -> dict[str, Any] | None:
    n_out = len(output)
    m = len(template)
    lo = max(0, int(lo_pos))
    hi = min(n_out - m, int(hi_pos))
    if hi < lo:
        return None
    y = np.asarray(output[lo:hi + m], dtype=np.float64)
    t = np.asarray(template, dtype=np.float64)
    seg_len = len(y)
    nfft = 1
    need = seg_len + m - 1
    while nfft < need:
        nfft <<= 1
    yf = np.fft.rfft(y, nfft)
    tf = np.fft.rfft(t[::-1], nfft)
    conv = np.fft.irfft(yf * tf, nfft)
    corr = conv[m - 1:m - 1 + (hi - lo + 1)]
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    energy = cs[m:m + (hi - lo + 1)] - cs[:hi - lo + 1]
    t_energy = float(np.sum(t * t))
    denom = np.sqrt(np.maximum(energy, 0.0) * max(t_energy, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.where(denom > 0, corr / denom, 0.0)
    norm = np.clip(norm, -1.0, 1.0)
    idx = int(np.argmax(np.abs(norm)))
    val = float(norm[idx])
    return {
        "start_sample": int(lo + idx),
        "correlation": val,
        "abs_correlation": abs(val),
        "polarity": 1 if val >= 0 else -1,
        "output_energy": float(max(energy[idx], 0.0)),
        "template_energy": t_energy,
    }


def _validate_alignment(rate: int, p: Mapping[str, Any], clip: Mapping[str, Any],
                        output: Sequence[float]) -> dict[str, Any]:
    try:
        y = np.asarray(output, dtype=np.float64)
    except (TypeError, ValueError):
        y = np.array([], dtype=np.float64)
    if y.ndim != 1:
        y = y.reshape(-1)
        ndim_bad = True
    else:
        ndim_bad = False
    n_in = len(np.asarray(clip["samples"]))
    n_out = len(y)
    al = p["alignment"]
    max_lag = int(round(float(al["max_lag_s"]) * rate))
    min_corr = float(al["min_marker_correlation"])
    max_drift = int(round(float(al["max_marker_drift_s"]) * rate))
    markers = clip["markers"]
    tmpl = clip.get("marker_template")
    if tmpl is None:
        tmpl = _marker_template(rate, p)
    tmpl = np.asarray(tmpl, dtype=np.float64)
    m_n = len(tmpl)
    start_expected = int(markers["start"]["start_sample"])
    end_expected = int(markers["end"]["start_sample"])

    rec: dict[str, Any] = {
        "valid": False, "status": None, "reason": None,
        "rate_hz": rate,
        "input_length_samples": int(n_in),
        "output_length_samples": int(n_out),
        "expected_start_marker_sample": start_expected,
        "expected_end_marker_sample": end_expected,
        "max_lag_samples": max_lag,
        "max_marker_drift_samples": max_drift,
        "min_marker_correlation": min_corr,
        "lag_samples": None, "lag_s": None,
        "start_marker": None, "end_marker": None,
        "marker_drift_samples": None,
        "truncated": False, "stationary_tail": False, "stationary": None,
    }
    if ndim_bad or not np.all(np.isfinite(y)):
        rec["status"] = "invalid_output"
        rec["reason"] = "nonfinite_or_nonscalar_output"
        return rec
    if n_out == 0:
        rec["status"] = "truncated_output"
        rec["reason"] = "empty_output"
        rec["truncated"] = True
        return rec

    sm = _marker_match(y, tmpl, start_expected - max_lag, start_expected + max_lag)
    if sm is not None:
        sm["expected_sample"] = start_expected
        sm["found"] = True
        sm["lag_samples"] = sm["start_sample"] - start_expected
        sm["above_threshold"] = sm["abs_correlation"] >= min_corr
    rec["start_marker"] = sm
    if sm is None or not sm["above_threshold"]:
        rec["status"] = "missing_start_marker"
        rec["reason"] = ("start_marker_absent_or_output_too_short" if sm is None
                         else "start_marker_correlation_below_threshold")
        return rec
    lag_start = int(sm["lag_samples"])
    rec["lag_samples"] = lag_start
    rec["lag_s"] = lag_start / rate

    em = _marker_match(y, tmpl, end_expected - max_lag, end_expected + max_lag)
    if em is not None:
        em["expected_sample"] = end_expected
        em["found"] = True
        em["lag_samples"] = em["start_sample"] - end_expected
        em["above_threshold"] = em["abs_correlation"] >= min_corr
    rec["end_marker"] = em
    if n_out < start_expected + m_n:
        rec["truncated"] = True
    if em is None or not em["above_threshold"]:
        if n_out < end_expected + m_n:
            rec["truncated"] = True
            rec["status"] = "truncated_output"
            rec["reason"] = "output_shorter_than_expected_end_marker"
        else:
            rec["status"] = "missing_end_marker"
            rec["reason"] = ("end_marker_absent" if em is None
                             else "end_marker_correlation_below_threshold")
        return rec
    lag_end = int(em["lag_samples"])
    drift = lag_end - lag_start
    rec["marker_drift_samples"] = drift
    if abs(drift) > max_drift:
        rec["status"] = "marker_drift_exceeded"
        rec["reason"] = f"|end_lag-start_lag|={abs(drift)} > {max_drift} samples"
        return rec

    steps = [s for s in clip["segments"] if s.get("kind") == "sweep"
             and s.get("measure_start_sample") is not None]
    val = p["validation"]
    abs_floor = float(val["stationary_abs_floor"])
    rel_thresh = 10.0 ** (float(val["stationary_relative_db"]) / 20.0)
    min_pairs = int(val["stationary_min_adjacent_pairs"])
    windows = []
    for s in steps:
        a = int(s["measure_start_sample"]) + lag_start
        b = int(s["measure_end_sample"]) + lag_start
        if a < 0 or b > n_out or b - a < 2:
            windows.append(None)
        else:
            windows.append(np.asarray(y[a:b], dtype=np.float64))
    valid_idx = [i for i, w in enumerate(windows) if w is not None]
    adjacent_identical: list[dict[str, Any]] = []
    repeated_pairs: list[dict[str, Any]] = []
    if len(valid_idx) >= 2:
        for j_pos in range(1, len(valid_idx)):
            i0 = valid_idx[j_pos - 1]
            i1 = valid_idx[j_pos]
            lvl0 = float(steps[i0]["input_peak_dbfs"])
            lvl1 = float(steps[i1]["input_peak_dbfs"])
            w0, w1 = windows[i0], windows[i1]
            if len(w0) != len(w1):
                continue
            rms_scale = max(float(np.sqrt(np.mean(w0 * w0))),
                            float(np.sqrt(np.mean(w1 * w1))), 0.0)
            tol = max(abs_floor, rms_scale * rel_thresh)
            diff = float(np.max(np.abs(w1 - w0))) if len(w0) else 0.0
            rel_db = 20.0 * math.log10(max(diff, abs_floor) / max(rms_scale, abs_floor))
            entry = {
                "step_index_prev": i0, "step_index_next": i1,
                "input_prev_dbfs": lvl0, "input_next_dbfs": lvl1,
                "max_abs_diff": diff, "relative_db": rel_db,
                "identical": bool(diff <= tol and abs(lvl1 - lvl0) > 1e-12),
            }
            if entry["identical"]:
                adjacent_identical.append(entry)
        if val["stationary_repeat_scan"] and len(valid_idx) >= 3:
            late = valid_idx[-min(3, len(valid_idx)):]
            for i1 in late:
                w1 = windows[i1]
                lvl1 = float(steps[i1]["input_peak_dbfs"])
                for i0 in valid_idx:
                    if i0 >= i1:
                        continue
                    lvl0 = float(steps[i0]["input_peak_dbfs"])
                    if abs(lvl1 - lvl0) <= 1e-12:
                        continue
                    w0 = windows[i0]
                    if len(w0) != len(w1):
                        continue
                    rms_scale = max(float(np.sqrt(np.mean(w0 * w0))),
                                    float(np.sqrt(np.mean(w1 * w1))), 0.0)
                    tol = max(abs_floor, rms_scale * rel_thresh)
                    diff = float(np.max(np.abs(w1 - w0)))
                    if diff <= tol:
                        repeated_pairs.append({
                            "late_step_index": i1, "earlier_step_index": i0,
                            "late_input_dbfs": lvl1, "earlier_input_dbfs": lvl0,
                            "max_abs_diff": diff,
                        })
    tail_adj = adjacent_identical[-min_pairs:] if len(adjacent_identical) >= min_pairs else []
    stationary = False
    reason = None
    if len(tail_adj) >= min_pairs:
        stationary = True
        reason = "late_step_windows_identical_across_distinct_inputs"
    elif len(repeated_pairs) > 0:
        stationary = True
        reason = "late_step_window_repeats_earlier_step"
    if not stationary and len(valid_idx) >= 2:
        w_last = windows[valid_idx[-1]]
        w_prev = windows[valid_idx[-2]]
        if w_last is not None and w_prev is not None and len(w_last) == len(w_prev):
            rms_prev = float(np.sqrt(np.mean(w_prev * w_prev)))
            ptp_last = float(np.max(w_last) - np.min(w_last))
            if rms_prev > abs_floor and ptp_last <= max(abs_floor, rms_prev * rel_thresh):
                stationary = True
                reason = "late_measured_window_is_constant_while_input_active"
    rec["stationary"] = {
        "adjacent_pairs": adjacent_identical,
        "repeated_pairs": repeated_pairs,
        "n_sweep_steps": len(steps),
        "n_compared_windows": len(valid_idx),
        "min_adjacent_pairs": min_pairs,
    }
    rec["stationary_tail"] = bool(stationary)
    if stationary:
        rec["status"] = "stationary_tail"
        rec["reason"] = reason
        return rec
    rec["valid"] = True
    rec["status"] = "ok"
    rec["reason"] = None
    return rec


def _db(amp: float) -> float | None:
    if not math.isfinite(amp) or amp <= 0.0:
        return None
    return 20.0 * math.log10(amp)


def _r(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _classify_sign(value: float, threshold: float, tol: float) -> str:
    if value > threshold + tol:
        return "above"
    if value < threshold - tol:
        return "below"
    return "at"


def _crossing_record_common(bracket_low_x: float, bracket_high_x: float,
                            bracket_low_y: float, bracket_high_y: float,
                            threshold: float) -> dict[str, Any]:
    return {
        "bracket_low_level_dbfs": bracket_low_x,
        "bracket_high_level_dbfs": bracket_high_x,
        "bracket_low_value": bracket_low_y,
        "bracket_high_value": bracket_high_y,
        "bracket_width_db": (bracket_high_x - bracket_low_x) if bracket_high_x is not None
        and bracket_low_x is not None else None,
        "value_change": (bracket_high_y - bracket_low_y) if bracket_high_y is not None
        and bracket_low_y is not None else None,
        "plateau": False,
        "plateau_low_level_dbfs": None,
        "plateau_high_level_dbfs": None,
        "ambiguous": False,
        "reliable": True,
        "status": "ok",
        "reason": None,
        "threshold": threshold,
        "crossing_level_dbfs": None,
        "direction": None,
        "slope_change": None,
    }


def _find_crossings(p: Mapping[str, Any], levels: Sequence[float],
                    values: Sequence[float | None], threshold: float, *,
                    metric: str = "value", threshold_unit: str = "",
                    direction: str = "both",
                    equality_tolerance: float | None = None) -> list[dict[str, Any]]:
    if direction not in ("down", "up", "both"):
        raise ValueError("direction must be 'down', 'up' or 'both'")
    if len(levels) != len(values):
        raise ValueError("levels and values must have the same length")
    T = _require_number(threshold, "threshold")
    tol = (float(p["analysis"]["crossing_equality_tolerance"])
           if equality_tolerance is None else float(equality_tolerance))
    pairs = []
    for x, y in zip(levels, values):
        if y is None:
            continue
        try:
            yv = float(y)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(yv):
            continue
        xv = _require_number(x, "input level")
        pairs.append((xv, yv))
    if len(pairs) < 2:
        return []
    pairs.sort(key=lambda z: z[0])
    for i in range(len(pairs) - 1):
        if abs(pairs[i + 1][0] - pairs[i][0]) <= 1e-12:
            raise ValueError("duplicate input levels in crossing scan")
    signs = [_classify_sign(y, T, tol) for _, y in pairs]
    non_at = [i for i, s in enumerate(signs) if s != "at"]
    out: list[dict[str, Any]] = []
    if len(non_at) < 2:
        return []
    for j in range(len(non_at) - 1):
        i0 = non_at[j]
        i1 = non_at[j + 1]
        s0, s1 = signs[i0], signs[i1]
        if s0 == s1:
            continue
        x0, y0 = pairs[i0]
        x1, y1 = pairs[i1]
        cross_dir = "down" if (s0 == "above" and s1 == "below") else "up"
        if direction != "both" and cross_dir != direction:
            continue
        if i1 == i0 + 1:
            if abs(y1 - y0) <= 0.0:
                continue
            xc = x0 + (T - y0) * (x1 - x0) / (y1 - y0)
            rec = _crossing_record_common(x0, x1, y0, y1, T)
            rec.update({
                "metric": metric, "threshold_unit": threshold_unit,
                "crossing_level_dbfs": float(xc),
                "direction": cross_dir,
                "slope_change": float((y1 - y0) / (x1 - x0)),
            })
            out.append(rec)
        else:
            plateau_indices = list(range(i0 + 1, i1))
            pl, ph = pairs[plateau_indices[0]][0], pairs[plateau_indices[-1]][0]
            rec = _crossing_record_common(x0, x1, y0, y1, T)
            rec.update({
                "metric": metric, "threshold_unit": threshold_unit,
                "crossing_level_dbfs": None,
                "direction": cross_dir,
                "plateau": True,
                "plateau_low_level_dbfs": float(pl),
                "plateau_high_level_dbfs": float(ph),
                "ambiguous": True,
                "reliable": False,
                "status": "ambiguous",
                "reason": "threshold_plateau",
            })
            out.append(rec)
    out.sort(key=lambda r: (r["bracket_low_level_dbfs"], r["bracket_high_level_dbfs"]))
    return out


def _slope_crossings(p: Mapping[str, Any], levels_dbfs: Sequence[float],
                     out_dbfs: Sequence[float | None], threshold: float | None = None,
                     direction: str = "both") -> list[dict[str, Any]]:
    T = float(p["analysis"]["slope_threshold"]) if threshold is None else float(threshold)
    if len(levels_dbfs) != len(out_dbfs):
        raise ValueError("levels and outputs must have the same length")
    pts = [(float(x), float(y)) for x, y in zip(levels_dbfs, out_dbfs)
           if y is not None and math.isfinite(float(y))]
    if len(pts) < 2:
        return []
    pts.sort(key=lambda z: z[0])
    if any(abs(pts[i + 1][0] - pts[i][0]) <= 1e-12 for i in range(len(pts) - 1)):
        raise ValueError("duplicate input levels in slope crossing scan")
    mids = []
    slopes = []
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = x1 - x0
        if dx <= 0:
            continue
        mids.append((x0 + x1) / 2.0)
        slopes.append((y1 - y0) / dx)
    if len(mids) < 2:
        return []
    out = _find_crossings(p, mids, slopes, T, metric="slope_db_per_db",
                          threshold_unit="db_per_db", direction=direction)
    for r in out:
        r["slope_change"] = (r["bracket_high_value"] - r["bracket_low_value"]) / (
            r["bracket_high_level_dbfs"] - r["bracket_low_level_dbfs"]
        ) if r["bracket_high_level_dbfs"] != r["bracket_low_level_dbfs"] else None
    return out


def _wav32_bytes(samples: np.ndarray, rate: int) -> bytes:
    """Archived 69A float32 mono WAV bytes (scipy's fmt+fact+data layout)."""
    payload = np.asarray(samples, dtype="<f4").tobytes()
    frames = len(payload) // 4
    fmt = struct.pack("<HHIIHHH", 3, 1, int(rate), int(rate) * 4, 4, 32, 0)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", 4) + struct.pack("<I", frames)
        + b"data" + struct.pack("<I", len(payload)) + payload
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


NATIVE_RATE_HZ = NAM_RATE_HZ


KNEE_HZ: dict[int, float] = {
    k: float(k * BINARY_RATE_HZ / 512.0) for k in KNEE_BINS
}


MODULE_VERSION = "72b-dense-measurement/1.0"


PROTOCOL_VERSION = "69a-probe-protocol/1"


CACHE_SCHEMA = "nam2krig-dense-knee-cache/1"


CACHE_DIRNAME = "dense_knees"


EXPECTED_SWEEP_LEVELS = 48
























PROTOCOL: dict[str, Any] = {
    "schema": PROTOCOL_VERSION,
    "name": "task69a-frequency-aware-gain-measurement-v1",
    "description": (
        "Peak-referenced sine steps with settled windows, restart probes, overlap chunks, "
        "guarded start/end markers and exact-frequency least-squares analysis."
    ),
    "conventions": {
        "input_level": "peak_dbfs_of_sinusoid_amplitude",
        "fundamental": "peak_equivalent_amplitude_dbfs_at_exact_frequency",
        "harmonic": "dbc_peak_amplitude_ratio_to_fundamental_at_integer_multiple",
        "floor": "residual_rms_dbfs_after_dc_and_fitted_harmonics",
        "compression": "linear_reference_gain_minus_local_gain_db_positive_means_reduction",
        "frequency": "exact_hz_not_fft_bin",
        "fit": "least_squares_dc_plus_sin_cos_at_exact_frequency_and_harmonics",
        "crossing": "ordered_by_input_level_preserve_all_plateaus_as_ambiguous",
    },
    "rates_hz": [44100, 48000],
    "frequencies_hz": [
        27.5, 30.87, 41.2, 55.0, 73.42, 82.41, 110.0, 220.0, 440.0, 880.0,
        1760.0, 3520.0,
    ],
    "levels_dbfs": [
        -100.0, -98.0, -96.0, -94.0, -92.0, -90.0, -88.0, -86.0, -84.0, -82.0,
        -80.0, -78.0, -76.0, -74.0, -72.0, -70.0, -68.0, -66.0, -64.0, -62.0,
        -60.0, -58.0, -56.0, -54.0, -52.0, -50.0, -48.0, -46.0, -44.0, -42.0,
        -40.0, -38.0, -36.0, -34.0, -32.0, -30.0, -28.0, -26.0, -24.0, -22.0,
        -20.0, -18.0, -16.0, -14.0, -12.0, -10.0, -8.0, -6.0,
    ],
    "directions": ["asc", "desc"],
    "repeats": 1,
    "legacy_control": {
        "frequency_hz": 220.0,
        "levels_start_dbfs": -100.0,
        "levels_stop_dbfs": -6.0,
        "step_db": 2.0,
        "step_s": 0.3,
        "ramp_s": 0.02,
        "discard_s": 0.1,
        "measure_s": 0.2,
    },
    "timing": {
        "settle_cycles": 10,
        "measure_cycles": 20,
        "min_settle_s": 0.1,
        "min_measure_s": 0.2,
        "ramp_s": 0.02,
    },
    "conditioning": {
        "enabled": True,
        "level_dbfs": -20.0,
        "cycles": 20,
        "min_s": 0.1,
        "fade_s": 0.01,
    },
    "chunking": {
        "max_clip_s": 16.0,
        "overlap_steps": 3,
        "restart_probe_levels_dbfs": [-90.0],
    },
    "markers": {
        "frequency_hz": 1000.0,
        "level_dbfs": -20.0,
        "duration_s": 0.04,
        "fade_s": 0.005,
        "leading_guard_s": 0.05,
        "guard_after_start_s": 0.05,
        "guard_before_end_s": 0.05,
        "trailing_guard_s": 0.05,
    },
    "analysis": {
        "max_harmonic_order": 5,
        "include_dc": True,
        "min_fundamental_snr_db": 30.0,
        "min_harmonic_snr_db": 30.0,
        "minimum_harmonic_dbc": -160.0,
        "absolute_floor_dbfs": -140.0,
        "window_check": {"enabled": True, "tolerance_db": 1.0},
        "reference": {
            "low_level_ceiling_dbfs": -90.0,
            "min_points": 3,
            "fallback_range_db": 12.0,
        },
        "slope_threshold": 0.5,
        "crossing_equality_tolerance": 1e-9,
        "overlap_tolerance_db": 0.25,
        "history_tolerance_db": 0.25,
        "thd_targets_dbc": [],
    },
    "alignment": {
        "max_lag_s": 0.25,
        "min_marker_correlation": 0.25,
        "max_marker_drift_s": 0.005,
    },
    "validation": {
        "stationary_relative_db": -120.0,
        "stationary_abs_floor": 1e-12,
        "stationary_min_adjacent_pairs": 2,
        "stationary_repeat_scan": True,
    },
    "extension": {
        "name": "69a-probe-extension",
        "version": "69a-probe/1.1",
        "base_schema": "67b-probe-protocol/1",
        "phase_radians": 0.0,
        "harmonic_aliasing": {
            "enabled": True,
            "max_order": 5,
            "coincidence_tolerance_hz": 0.5,
            "detect_aliased_energy": True,
            "reject_alias_coincident_fundamental": True,
            "min_alias_energy_snr_db": 30.0,
        },
        "conditioning": {
            "enabled": True,
            "max_condition_number": 1.0e4,
            "min_singular_ratio": 1.0e-8,
        },
        "validated_bandwidth_hz": {"44100": None, "48000": None},
        "validated_bandwidth_basis": None,
    },
}


def _protocol_digest(protocol: Mapping[str, Any]) -> str:
    # The frozen 69A pilot protocol file is canonical indent=1 JSON + one LF;
    # its exact file SHA-256 is the digest recorded in the archive.
    payload = (json.dumps(dict(protocol), indent=1, allow_nan=False) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


PROTOCOL_SHA256 = _protocol_digest(PROTOCOL)


EXTENSION_DEFAULTS: dict[str, Any] = {
    "name": "69a-probe-extension",
    "version": "69a-probe/1.1",
    "base_schema": "67b-probe-protocol/1",
    "phase_radians": 0.0,
    "harmonic_aliasing": {
        "enabled": True,
        "max_order": 5,
        "coincidence_tolerance_hz": 0.5,
        "detect_aliased_energy": True,
        "reject_alias_coincident_fundamental": True,
        "min_alias_energy_snr_db": 30.0,
    },
    "conditioning": {
        "enabled": True,
        "max_condition_number": 1.0e4,
        "min_singular_ratio": 1.0e-8,
    },
    "validated_bandwidth_hz": {"44100": None, "48000": None},
    "validated_bandwidth_basis": None,
}


DENSE_PROTOCOL = PROTOCOL


DENSE_PROTOCOL_SHA256 = PROTOCOL_SHA256


@dataclass(frozen=True, kw_only=True)
class _DenseObservation:
    k: int
    hz: float
    knee_dbfs: float | None
    status: str
    reason: str | None
    crossing_count: int
    valid: bool
    quality_flags: tuple[str, ...]
    cache_hit: bool
    cache_key: str | None
    stimulus_sha256: str | None


def _validate_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(protocol, Mapping):
        raise ValueError("protocol must be a mapping")
    p = copy.deepcopy(dict(protocol))
    if p.get("schema") != PROTOCOL_VERSION:
        raise ValueError(f"protocol schema must be {PROTOCOL_VERSION!r}")
    for section in ("rates_hz", "frequencies_hz", "levels_dbfs", "directions",
                    "repeats", "legacy_control", "timing", "conditioning",
                    "chunking", "markers", "analysis", "alignment", "validation"):
        if section not in p:
            raise ValueError(f"protocol missing section {section!r}")
    if NATIVE_RATE_HZ not in p["rates_hz"] or not p["levels_dbfs"]:
        raise ValueError("protocol does not describe the native 48 kHz sweep")
    for i, value in enumerate(p["levels_dbfs"]):
        _require_number(value, f"levels_dbfs[{i}]")
    for key in ("settle_cycles", "measure_cycles", "min_settle_s", "min_measure_s", "ramp_s"):
        _require_number(p["timing"][key], f"timing.{key}")
    for key in ("frequency_hz", "level_dbfs", "duration_s", "fade_s",
                "leading_guard_s", "guard_after_start_s", "guard_before_end_s",
                "trailing_guard_s"):
        _require_number(p["markers"][key], f"markers.{key}")
    for key in ("slope_threshold", "crossing_equality_tolerance"):
        _require_number(p["analysis"][key], f"analysis.{key}")
    for key in ("max_lag_s", "min_marker_correlation", "max_marker_drift_s"):
        _require_number(p["alignment"][key], f"alignment.{key}")
    if "window_check" not in p["analysis"] or "stationary_relative_db" not in p["validation"]:
        raise ValueError("protocol is missing analysis/validation settings")
    p["extension"] = _protocol_extension(p)
    ext = p["extension"]
    _require_number(ext.get("phase_radians"), "extension.phase_radians")
    return p


def _protocol_extension(protocol: Mapping[str, Any]) -> dict[str, Any]:
    ext = copy.deepcopy(EXTENSION_DEFAULTS)
    got = protocol.get("extension")
    if isinstance(got, Mapping):
        for key, value in got.items():
            if key in ("harmonic_aliasing", "conditioning", "validated_bandwidth_hz") \
                    and isinstance(value, Mapping):
                merged = dict(ext.get(key) or {})
                merged.update(dict(value))
                ext[key] = merged
            else:
                ext[key] = copy.deepcopy(value)
    return ext




def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return _sha256_bytes(Path(path).read_bytes())
    except OSError:
        return None


def _generate_clip(rate: int, p: Mapping[str, Any], frequency_hz: float) -> dict[str, Any]:
    """Generate the single ascending 69A nominal clip (float64 phase carrier)."""
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    ordered = _ordered_levels(p["levels_dbfs"], "asc")
    m = p["markers"]
    tmpl = _marker_template(rate, p)
    marker_n = len(tmpl)
    leading_n = _samples(m["leading_guard_s"], rate)
    after_start_n = _samples(m["guard_after_start_s"], rate)
    before_end_n = _samples(m["guard_before_end_s"], rate)
    trailing_n = _samples(m["trailing_guard_s"], rate)
    timing = _step_timing(rate, p, f)
    settle_n = timing["settle_samples"]
    measure_n = timing["measure_samples"]
    step_n = timing["step_samples"]
    ramp_n = timing["ramp_samples"]
    fade_n = min(ramp_n, _samples(p["timing"]["ramp_s"], rate))
    cond_n = _conditioning_samples(rate, p, f)
    probe_levels = [float(x) for x in p["chunking"]["restart_probe_levels_dbfs"]]
    ext = _protocol_extension(p)
    phase = float(ext.get("phase_radians", 0.0))
    if not math.isfinite(phase):
        raise ValueError("phase_radians must be finite")

    active_n = cond_n + (len(probe_levels) + len(ordered)) * step_n + fade_n
    total_n = (leading_n + marker_n + after_start_n + active_n + before_end_n
               + marker_n + trailing_n)
    samples = np.zeros(total_n, dtype=np.float64)
    segments: list[dict[str, Any]] = []
    cur = 0
    segments.append({"kind": "guard", "role": "guard", "segment_start_sample": cur,
                     "segment_end_sample": cur + leading_n,
                     "input_peak_dbfs": None, "step_index": None})
    cur += leading_n
    start_marker = {"start_sample": cur, "end_sample": cur + marker_n}
    samples[cur:cur + marker_n] = tmpl
    segments.append({"kind": "marker", "role": "start_marker",
                     "segment_start_sample": cur, "segment_end_sample": cur + marker_n,
                     "input_peak_dbfs": float(m["level_dbfs"]), "step_index": None})
    cur += marker_n
    segments.append({"kind": "guard", "role": "guard", "segment_start_sample": cur,
                     "segment_end_sample": cur + after_start_n,
                     "input_peak_dbfs": None, "step_index": None})
    cur += after_start_n
    active_start = cur

    t = np.arange(active_n, dtype=np.float64) / rate
    carrier = np.sin(2 * math.pi * f * t + phase)
    env = np.zeros(active_n, dtype=np.float64)
    prev = 0.0

    def _fill(start: int, n: int, target: float, ramp: int) -> None:
        nonlocal prev
        m_ = max(1, min(int(ramp), int(n)))
        w = (0.5 - 0.5 * np.cos(np.pi * np.arange(m_) / (m_ - 1))
             if m_ > 1 else np.ones(m_))
        env[start:start + m_] = prev + (target - prev) * w
        if n > m_:
            env[start + m_:start + n] = target
        prev = target

    off = 0
    if cond_n > 0:
        c = p["conditioning"]
        cond_fade = max(1, min(_samples(c["fade_s"], rate), cond_n)) if c["fade_s"] > 0 else 1
        _fill(off, cond_n, 10.0 ** (float(c["level_dbfs"]) / 20.0), cond_fade)
        segments.append({
            "kind": "conditioning", "role": "conditioning",
            "segment_start_sample": active_start + off,
            "segment_end_sample": active_start + off + cond_n,
            "settle_start_sample": active_start + off,
            "settle_end_sample": active_start + off + cond_n,
            "measure_start_sample": None, "measure_end_sample": None,
            "input_peak_dbfs": float(c["level_dbfs"]), "step_index": None,
        })
        off += cond_n

    for role, role_levels in (("restart_probe", probe_levels), ("sweep", ordered)):
        for k, lvl in enumerate(role_levels):
            s0 = active_start + off
            target = 10.0 ** (float(lvl) / 20.0)
            _fill(off, step_n, target, ramp_n)
            ssettle_end = s0 + settle_n
            smeasure_end = s0 + step_n
            segments.append({
                "kind": role, "role": role,
                "input_peak_dbfs": float(lvl), "level_linear": target,
                "step_index": k,
                "segment_start_sample": s0, "segment_end_sample": smeasure_end,
                "settle_start_sample": s0, "settle_end_sample": ssettle_end,
                "measure_start_sample": ssettle_end,
                "measure_end_sample": smeasure_end,
                "measure_start_s": ssettle_end / rate,
                "measure_end_s": smeasure_end / rate,
                "settle_s": settle_n / rate, "measure_s": measure_n / rate,
                "settle_cycles": settle_n * f / rate,
                "measure_cycles": measure_n * f / rate,
            })
            off += step_n

    if fade_n > 0:
        fade_start = off
        w = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade_n) / max(fade_n - 1, 1))
        env[fade_start:fade_start + fade_n] = prev * w
        prev = 0.0
        segments.append({
            "kind": "fade_out", "role": "fade_out",
            "segment_start_sample": active_start + fade_start,
            "segment_end_sample": active_start + fade_start + fade_n,
            "input_peak_dbfs": None, "step_index": None,
        })
        off += fade_n

    samples[active_start:active_start + active_n] = carrier * env
    cur = active_start + active_n
    segments.append({"kind": "guard", "role": "guard", "segment_start_sample": cur,
                     "segment_end_sample": cur + before_end_n,
                     "input_peak_dbfs": None, "step_index": None})
    cur += before_end_n
    end_marker = {"start_sample": cur, "end_sample": cur + marker_n}
    samples[cur:cur + marker_n] = tmpl
    segments.append({"kind": "marker", "role": "end_marker",
                     "segment_start_sample": cur, "segment_end_sample": cur + marker_n,
                     "input_peak_dbfs": float(m["level_dbfs"]), "step_index": None})
    cur += marker_n
    segments.append({"kind": "guard", "role": "guard", "segment_start_sample": cur,
                     "segment_end_sample": cur + trailing_n,
                     "input_peak_dbfs": None, "step_index": None})
    cur += trailing_n

    return {
        "schema": "69a-probe-clip/1",
        "module_version": "69a-probe/1.2.0",
        "protocol_schema": p["schema"],
        "rate_hz": rate,
        "frequency_hz": f,
        "direction": "asc",
        "repeat": 0,
        "chunk": 0,
        "phase_radians": phase,
        "levels_dbfs": ordered,
        "samples": samples,
        "samples_sha256": _sha256_bytes(_wav32_bytes(samples, rate)),
        "duration_s": total_n / rate,
        "segments": segments,
        "markers": {
            "start": start_marker,
            "end": end_marker,
            "template_samples": marker_n,
            "frequency_hz": float(m["frequency_hz"]),
            "level_dbfs": float(m["level_dbfs"]),
        },
        "marker_template": tmpl,
        "timing": timing,
        "layout": {
            "leading_guard_samples": int(leading_n),
            "active_start_sample": int(active_start),
            "active_end_sample": int(active_start + active_n),
            "trailing_guard_samples": int(trailing_n),
            "total_samples": int(total_n),
        },
    }


def _plan_chunk_count(rate: int, p: Mapping[str, Any], frequency_hz: float) -> int:
    """Number of 69A chunks for one frequency (all dense bins are one chunk)."""
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    m = p["markers"]
    timing = _step_timing(rate, p, f)
    marker_n = len(_marker_template(rate, p))
    fixed = (
        _samples(m["leading_guard_s"], rate) + marker_n
        + _samples(m["guard_after_start_s"], rate)
        + _conditioning_samples(rate, p, f)
        + len(p["chunking"]["restart_probe_levels_dbfs"]) * timing["step_samples"]
        + min(timing["ramp_samples"], _samples(p["timing"]["ramp_s"], rate))
        + _samples(m["guard_before_end_s"], rate) + marker_n
        + _samples(m["trailing_guard_s"], rate)
    )
    max_n = int(math.floor(float(p["chunking"]["max_clip_s"]) * rate + 1e-9))
    capacity = (max_n - fixed) // timing["step_samples"] if max_n > fixed else 0
    if capacity < 1:
        raise ValueError("protocol max_clip_s leaves no room for one sweep step")
    n = len(_ordered_levels(p["levels_dbfs"], "asc"))
    if n <= capacity:
        return 1
    overlap = int(p["chunking"]["overlap_steps"])
    if overlap >= capacity:
        raise ValueError("overlap_steps must be less than chunk capacity")
    stride = capacity - overlap
    chunks = 0
    start = 0
    while start < n:
        end = min(start + capacity, n)
        chunks += 1
        if end >= n:
            break
        start += stride
    return chunks


def _fold_frequency_hz(value: float, rate: int) -> float:
    r = float(value) % float(rate)
    if r > 0.5 * rate:
        r = rate - r
    return r


def harmonic_diagnostics(rate_hz: int, frequency_hz: float, max_order: int = 5,
                         coincidence_tolerance_hz: float | None = None) -> dict[str, Any]:
    rate = int(rate_hz)
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    k_max = int(max_order)
    if k_max < 1:
        raise ValueError("max_order must be >= 1")
    tol = 0.5 if coincidence_tolerance_hz is None else max(0.0, float(coincidence_tolerance_hz))
    nyq = 0.5 * rate
    retained: list[int] = []
    excluded: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    for k in range(1, k_max + 1):
        fk = k * f
        if fk < nyq - 1e-9:
            retained.append(k)
            components.append({"order": k, "true_hz": fk, "alias_hz": fk, "kind": "retained"})
        else:
            exact_nyq = abs(fk - nyq) <= 1e-9
            alias = nyq if exact_nyq else _fold_frequency_hz(fk, rate)
            kind = "at_nyquist" if exact_nyq else "above_nyquist_aliased"
            rec = {"order": k, "true_hz": fk, "alias_hz": alias, "kind": kind}
            excluded.append(rec)
            components.append(dict(rec))
    collisions: list[dict[str, Any]] = []
    contaminated: dict[int, list[int]] = {}
    for ex in excluded:
        for r in retained:
            fr = r * f
            diff = abs(ex["alias_hz"] - fr)
            if diff <= tol:
                collisions.append({
                    "excluded_order": ex["order"], "excluded_true_hz": ex["true_hz"],
                    "excluded_alias_hz": ex["alias_hz"], "included_order": r,
                    "included_hz": fr, "abs_diff_hz": diff,
                    "kind": "excluded_alias_vs_retained",
                })
                contaminated.setdefault(r, []).append(ex["order"])
        for ex2 in excluded:
            if ex2["order"] <= ex["order"]:
                continue
            diff = abs(ex["alias_hz"] - ex2["alias_hz"])
            if diff <= tol:
                collisions.append({
                    "excluded_order": ex["order"], "excluded_true_hz": ex["true_hz"],
                    "excluded_alias_hz": ex["alias_hz"], "included_order": ex2["order"],
                    "included_hz": ex2["true_hz"], "abs_diff_hz": diff,
                    "kind": "excluded_alias_vs_excluded_alias",
                })
    supported = [k for k in retained if k not in contaminated]
    return {
        "rate_hz": rate, "frequency_hz": f, "nyquist_hz": nyq, "max_order": k_max,
        "coincidence_tolerance_hz": tol, "retained_orders": retained,
        "supported_orders": supported, "excluded_orders": excluded,
        "collisions": collisions,
        "contaminated_orders": {str(k): sorted(set(v)) for k, v in sorted(contaminated.items())},
        "fundamental_contaminated": 1 in contaminated,
        "components": components,
    }


def _basis_fit(seg: np.ndarray, rate: int, freq: float, max_order: int,
               include_dc: bool) -> dict[str, Any]:
    seg = np.asarray(seg, dtype=np.float64).reshape(-1)
    n = len(seg)
    if n < 4:
        raise ValueError("segment too short for tone fit")
    t = np.arange(n, dtype=np.float64) / rate
    cols: list[np.ndarray] = []
    names: list[tuple[str, int]] = []
    if include_dc:
        cols.append(np.ones(n, dtype=np.float64))
        names.append(("dc", 0))
    orders: list[int] = []
    for k in range(1, max_order + 1):
        fk = k * freq
        if fk >= 0.5 * rate - 1e-9:
            continue
        orders.append(k)
        angle = 2 * math.pi * fk * t
        cols.append(np.cos(angle))
        names.append(("cos", k))
        cols.append(np.sin(angle))
        names.append(("sin", k))
    X = np.column_stack(cols)
    xtx = X.T @ X
    try:
        evals = np.maximum(np.linalg.eigvalsh(xtx), 0.0)
        sv = np.sqrt(evals)
        smax = float(np.max(sv)) if len(sv) else 0.0
        smin = float(np.min(sv)) if len(sv) else 0.0
        cond = float(smax / smin) if smin > 0.0 else float("inf")
    except np.linalg.LinAlgError:
        smax = smin = 0.0
        cond = float("inf")
    try:
        coef, _, _, _ = np.linalg.lstsq(X, seg, rcond=None)
    except np.linalg.LinAlgError:
        coef = np.linalg.pinv(X) @ seg
    residual = seg - X @ coef
    floor_rms = float(np.sqrt(np.mean(residual * residual)))
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    diag_cov = np.maximum(np.diag(xtx_inv), 0.0)
    idx = {(kind, k): i for i, (kind, k) in enumerate(names)}
    amps: dict[int, float] = {}
    noise_amps: dict[int, float] = {}
    for k in orders:
        ic = idx[("cos", k)]
        is_ = idx[("sin", k)]
        amps[k] = math.hypot(float(coef[ic]), float(coef[is_]))
        vc = floor_rms * math.sqrt(float(diag_cov[ic]))
        vs = floor_rms * math.sqrt(float(diag_cov[is_]))
        noise_amps[k] = math.sqrt(0.5 * (vc * vc + vs * vs))
    return {
        "dc": float(coef[idx[("dc", 0)]]) if include_dc else 0.0,
        "orders": orders, "amplitudes": amps, "noise_amplitudes": noise_amps,
        "residual_rms": floor_rms, "n": n,
        "condition_number": cond, "max_singular_value": smax,
        "min_singular_value": smin,
    }


def _analyse_fit(rate: int, p: Mapping[str, Any], seg: np.ndarray,
                 freq: float) -> dict[str, Any]:
    a = p["analysis"]
    ext = _protocol_extension(p)
    ha = ext.get("harmonic_aliasing") or {}
    cd = ext.get("conditioning") or {}
    max_order = int(a["max_harmonic_order"])
    diag = harmonic_diagnostics(
        rate, freq, max_order=max_order,
        coincidence_tolerance_hz=ha.get("coincidence_tolerance_hz", 0.5))
    try:
        fit = _basis_fit(seg, rate, freq, max_order, bool(a["include_dc"]))
    except (ValueError, FloatingPointError):
        return {
            "meta": {"status": "invalid_window", "reason": "segment_too_short_or_singular",
                     "orders": [], "residual_rms": None, "dc": None},
            "fund_amp": None, "floor_rms": None, "amps": {}, "noise": {},
            "condition_number": None, "min_singular_value": None,
            "max_singular_value": None, "diagnostics": diag,
        }
    floor_rms = fit["residual_rms"]
    amps = fit["amplitudes"]
    noise = fit["noise_amplitudes"]
    orders = fit["orders"]
    fund_amp = amps.get(1, 0.0)
    fund_db = _db(fund_amp)
    noise1 = noise.get(1, 0.0)
    cond = float(fit["condition_number"])
    smin = float(fit["min_singular_value"])
    smax = float(fit["max_singular_value"])
    singular_ratio = (smin / smax) if smax > 0.0 else 0.0
    status, reason = "ok", None
    if 1 not in orders:
        status, reason = "missing_fundamental", "fundamental_above_fit_nyquist_limit"
    elif bool(cd.get("enabled", True)) and (
            not math.isfinite(cond)
            or cond > float(cd.get("max_condition_number", 1.0e4))
            or singular_ratio < float(cd.get("min_singular_ratio", 1.0e-8))):
        status = "ill_conditioned_fit"
        reason = (f"basis_condition_number_{cond:.6g}_gt_{cd.get('max_condition_number', 1.0e4):g}"
                  if math.isfinite(cond) else "basis_singular_or_rank_deficient")
    elif (bool(ha.get("enabled", True))
          and bool(ha.get("reject_alias_coincident_fundamental", True))
          and diag.get("fundamental_contaminated")):
        sources = diag.get("contaminated_orders", {}).get("1", [])
        status = "alias_coincident_with_fundamental"
        reason = ("harmonic_order_" + "_".join(str(x) for x in sources)
                  + "_aliases_to_fundamental_at_" + str(int(rate)) + "hz")
    elif fund_amp <= 0.0 or fund_db is None:
        status, reason = "missing_fundamental", "zero_fundamental"
    elif fund_db < float(a["absolute_floor_dbfs"]):
        status, reason = "missing_fundamental", "fundamental_below_absolute_floor"
    elif (floor_rms > 0.0 and noise1 > 0.0
          and fund_amp / noise1 < 10.0 ** (float(a["min_fundamental_snr_db"]) / 20.0)):
        status, reason = "floor_limited", "fundamental_not_distinguishable_from_residual"
    return {
        "meta": {"status": status, "reason": reason, "orders": orders,
                 "residual_rms": floor_rms, "dc": fit["dc"]},
        "fund_amp": fund_amp, "floor_rms": floor_rms,
        "floor_db": _db(floor_rms) if floor_rms > 0.0 else None,
        "fund_db": fund_db, "fund_noise_amp": noise1,
        "fund_snr_db": (20.0 * math.log10(fund_amp / noise1)
                        if fund_amp > 0.0 and noise1 > 0.0 else None),
        "amps": amps, "noise": noise,
        "condition_number": cond, "min_singular_value": smin,
        "max_singular_value": smax, "diagnostics": diag,
    }


def _step_failure(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status, "reason": reason,
        "fundamental_dbfs": None, "fundamental_amplitude": None,
        "fundamental_noise_amplitude": None, "fundamental_snr_db": None,
        "floor_dbfs": None, "floor_rms": None, "dc": None,
        "half1_fundamental_dbfs": None, "half2_fundamental_dbfs": None,
        "window_half_delta_db": None, "window_valid": False,
    }


def _analyse_step(rate: int, p: Mapping[str, Any], samples: Sequence[float],
                  frequency_hz: float) -> dict[str, Any]:
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    try:
        seg = np.asarray(samples, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return _step_failure("invalid_window", "samples_not_numeric")
    if seg.ndim != 1 or len(seg) < 8:
        return _step_failure("invalid_window", "segment_too_short")
    if not np.all(np.isfinite(seg)):
        return _step_failure("invalid_window", "nonfinite_samples")
    fit = _analyse_fit(rate, p, seg, f)
    meta = fit["meta"]
    wc = p["analysis"]["window_check"]
    half_delta = None
    window_valid = None
    half1_db = half2_db = None
    if wc["enabled"]:
        n = len(seg)
        h = n // 2
        if h < 4:
            window_valid = False
        else:
            f1 = _analyse_fit(rate, p, seg[:h], f)
            f2 = _analyse_fit(rate, p, seg[h:2 * h], f)
            if (f1["meta"]["status"] == "ok" and f2["meta"]["status"] == "ok"
                    and f1["fund_db"] is not None and f2["fund_db"] is not None):
                half1_db = _r(f1["fund_db"], 6)
                half2_db = _r(f2["fund_db"], 6)
                half_delta = _r(abs(f1["fund_db"] - f2["fund_db"]), 6)
                window_valid = bool(half_delta <= float(wc["tolerance_db"]))
            else:
                window_valid = False
    return {
        "status": meta["status"], "reason": meta["reason"],
        "fundamental_dbfs": (_r(fit["fund_db"], 6) if meta["status"] == "ok" else None),
        "fundamental_amplitude": _r(fit["fund_amp"], 12),
        "fundamental_noise_amplitude": _r(fit["fund_noise_amp"], 12),
        "fundamental_snr_db": _r(fit["fund_snr_db"], 6),
        "floor_dbfs": _r(fit["floor_db"], 6),
        "floor_rms": _r(fit["floor_rms"], 12),
        "dc": _r(meta["dc"], 12),
        "half1_fundamental_dbfs": half1_db,
        "half2_fundamental_dbfs": half2_db,
        "window_half_delta_db": half_delta,
        "window_valid": window_valid,
    }


def _pick_reference(ok_gains: list[tuple[float, float]], p: Mapping[str, Any]) -> dict[str, Any]:
    ref_cfg = p["analysis"]["reference"]
    ceiling = float(ref_cfg["low_level_ceiling_dbfs"])
    min_pts = int(ref_cfg["min_points"])
    fallback_range = float(ref_cfg["fallback_range_db"])
    if not ok_gains:
        return {"reference_gain_db": None, "reference_source": "none",
                "reference_reliable": False, "reference_reason": "no_valid_linear_level"}
    low = [g for lev, g in ok_gains if lev <= ceiling]
    if len(low) >= min_pts:
        return {"reference_gain_db": float(np.median(low)),
                "reference_source": "low_level_median", "reference_reliable": True,
                "reference_reason": None}
    ordered = sorted(ok_gains, key=lambda z: z[0])
    lowest = ordered[0][0]
    fallback = [g for lev, g in ordered if lev <= lowest + fallback_range + 1e-12]
    if len(fallback) >= min_pts:
        return {"reference_gain_db": float(np.median(fallback)),
                "reference_source": "fallback_lowest_measurable",
                "reference_reliable": True, "reference_reason": None}
    if fallback:
        return {"reference_gain_db": float(np.median(fallback)),
                "reference_source": "sparse_lowest_measurable",
                "reference_reliable": False,
                "reference_reason": f"fewer_than_{min_pts}_linear_reference_levels"}
    return {"reference_gain_db": None, "reference_source": "none",
            "reference_reliable": False, "reference_reason": "no_valid_linear_level"}


def _nominal_basis_condition(rate: int, p: Mapping[str, Any], freq: float,
                             max_order: int) -> dict[str, Any]:
    timing = _step_timing(rate, p, freq)
    n = max(int(timing["measure_samples"]), 8)
    t = np.arange(n, dtype=np.float64) / rate
    cols = [np.ones(n, dtype=np.float64)]
    orders = []
    for k in range(1, max_order + 1):
        fk = k * freq
        if fk >= 0.5 * rate - 1e-9:
            continue
        orders.append(k)
        ang = 2 * math.pi * fk * t
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    X = np.column_stack(cols)
    try:
        ev = np.maximum(np.linalg.eigvalsh(X.T @ X), 0.0)
        sv = np.sqrt(ev)
        smax = float(np.max(sv))
        smin = float(np.min(sv))
        cond = float(smax / smin) if smin > 0 else float("inf")
    except np.linalg.LinAlgError:
        smax = smin = 0.0
        cond = float("inf")
    return {
        "measure_samples": n, "orders": orders, "condition_number": cond,
        "min_singular_value": smin, "max_singular_value": smax,
        "singular_ratio": (smin / smax) if smax > 0 else 0.0,
    }


def frequency_support(rate_hz: int, frequency_hz: float,
                      protocol: Mapping[str, Any] | None = None,
                      max_order: int | None = None) -> dict[str, Any]:
    p = _validate_protocol(PROTOCOL if protocol is None else protocol)
    rate = int(rate_hz)
    if rate not in p["rates_hz"]:
        raise ValueError(f"unverified rate {rate} Hz; protocol allows {p['rates_hz']}")
    f = _require_number(frequency_hz, "frequency_hz", positive=True)
    ext = _protocol_extension(p)
    ha = ext.get("harmonic_aliasing") or {}
    cd = ext.get("conditioning") or {}
    mo = int(p["analysis"]["max_harmonic_order"]) if max_order is None else int(max_order)
    diag = harmonic_diagnostics(
        rate, f, max_order=mo,
        coincidence_tolerance_hz=ha.get("coincidence_tolerance_hz", 0.5))
    cond = _nominal_basis_condition(rate, p, f, mo)
    reasons: list[str] = []
    if (bool(ha.get("enabled", True)) and diag["fundamental_contaminated"]
            and bool(ha.get("reject_alias_coincident_fundamental", True))):
        srcs = diag["contaminated_orders"].get("1", [])
        reasons.append(
            "alias_coincident_with_fundamental: harmonic order(s) "
            + ",".join(str(x) for x in srcs)
            + f" alias onto {f:g} Hz at {rate} Hz")
    if bool(cd.get("enabled", True)):
        max_cond = float(cd.get("max_condition_number", 1.0e4))
        min_ratio = float(cd.get("min_singular_ratio", 1.0e-8))
        if (not math.isfinite(cond["condition_number"])
                or cond["condition_number"] > max_cond
                or cond["singular_ratio"] < min_ratio):
            reasons.append(
                f"ill_conditioned_basis: condition_number={cond['condition_number']:.6g}")
    bwmap = ext.get("validated_bandwidth_hz") or {}
    bw = bwmap.get(str(rate))
    if bw is not None and f > float(bw) + 1e-9:
        reasons.append(
            f"frequency_above_validated_bandwidth: {f:g} Hz > {float(bw):g} Hz "
            f"validated maximum at {rate} Hz")
    return {
        "rate_hz": rate, "frequency_hz": f, "supported": len(reasons) == 0,
        "reasons": reasons, "validated_bandwidth_hz": None if bw is None else float(bw),
        "validated_bandwidth_basis": ext.get("validated_bandwidth_basis"),
        "harmonic_diagnostics": diag, "nominal_basis": cond,
    }


def _blank_row(clip: Mapping[str, Any], seg: Mapping[str, Any], rate: int,
               status: str, reason: str | None) -> dict[str, Any]:
    return {
        "frequency_hz": float(clip["frequency_hz"]),
        "input_peak_dbfs": float(seg["input_peak_dbfs"]),
        "direction": str(clip.get("direction", "asc")),
        "repeat": int(clip.get("repeat", 0)),
        "chunk": int(clip.get("chunk", 0)),
        "rate_hz": int(rate),
        "status": status, "reason": reason,
        "measurement_status": status, "measurement_reason": reason,
        "role": seg.get("role", "sweep"),
        "step_index": seg.get("step_index"),
        "fundamental_dbfs": None, "window_valid": None,
        "window_half_delta_db": None,
    }


def _analyse_clip(rate: int, p: Mapping[str, Any], clip: Mapping[str, Any],
                  output: Sequence[float], *,
                  peak: float | None = None,
                  frequency_diagnostics: Mapping[str, Any] | None = None
                  ) -> dict[str, Any]:
    alignment = _validate_alignment(rate, p, clip, output)
    step_segments = [s for s in clip["segments"]
                     if s.get("kind") in ("restart_probe", "sweep")]
    rows: list[dict[str, Any]] = []
    if not alignment["valid"]:
        reason = str(alignment["status"])
        for seg in step_segments:
            rows.append(_blank_row(clip, seg, rate, "invalid_run", reason))
        return {
            "valid": False, "status": alignment["status"],
            "reason": alignment["reason"], "alignment": alignment,
            "rows": rows, "anomalies": [], "sweep_rows": 0,
            "crossings": [], "curve": {}, "overlap_agrees": True,
            "history_agrees": True,
        }
    lag = int(alignment["lag_samples"])
    y = np.asarray(output, dtype=np.float64).reshape(-1)
    n_out = len(y)
    any_segment_invalid = False
    for seg in step_segments:
        a = int(seg["measure_start_sample"]) + lag
        b = int(seg["measure_end_sample"]) + lag
        if a < 0 or b > n_out or b - a < 8:
            rows.append(_blank_row(clip, seg, rate, "invalid_window",
                                   "aligned_window_out_of_range"))
            any_segment_invalid = True
            continue
        step = _analyse_step(rate, p, y[a:b], float(clip["frequency_hz"]))
        rows.append({
            "frequency_hz": float(clip["frequency_hz"]),
            "input_peak_dbfs": float(seg["input_peak_dbfs"]),
            "direction": str(clip.get("direction", "asc")),
            "repeat": int(clip.get("repeat", 0)),
            "chunk": int(clip.get("chunk", 0)),
            "rate_hz": int(rate),
            "status": step["status"], "reason": step["reason"],
            "measurement_status": step["status"],
            "measurement_reason": step["reason"],
            "role": seg.get("role", "sweep"),
            "step_index": seg.get("step_index"),
            "fundamental_dbfs": step["fundamental_dbfs"],
            "fundamental_snr_db": step["fundamental_snr_db"],
            "window_valid": step["window_valid"],
            "window_half_delta_db": step["window_half_delta_db"],
        })
    sweep = [r for r in rows if r.get("role") == "sweep"]
    ok_sweep = [r for r in sweep
                if r["status"] == "ok" and r["fundamental_dbfs"] is not None]
    xs = [float(r["input_peak_dbfs"]) for r in ok_sweep]
    ys = [float(r["fundamental_dbfs"]) for r in ok_sweep]
    crossings: list[dict[str, Any]] = []
    if len(xs) >= 2:
        candidates = _slope_crossings(p, xs, ys)
        for c in candidates:
            rec = dict(c)
            rec["curve_type"] = "knee_slope"
            rec["frequency_hz"] = float(clip["frequency_hz"])
            rec["crossing_level_dbfs"] = _r(c.get("crossing_level_dbfs"), 6)
            rec["bracket_low_level_dbfs"] = _r(c.get("bracket_low_level_dbfs"), 6)
            rec["bracket_high_level_dbfs"] = _r(c.get("bracket_high_level_dbfs"), 6)
            rec["bracket_low_value"] = _r(c.get("bracket_low_value"), 9)
            rec["bracket_high_value"] = _r(c.get("bracket_high_value"), 9)
            rec["bracket_width_db"] = _r(c.get("bracket_width_db"), 6)
            rec["value_change"] = _r(c.get("value_change"), 9)
            rec["slope_change"] = _r(c.get("slope_change"), 9)
            rec["plateau"] = bool(c.get("plateau", False))
            rec["ambiguous"] = bool(c.get("ambiguous", False))
            rec["reliable"] = bool(c.get("reliable", False))
            rec["status"] = c.get("status", "ok")
            rec["reason"] = c.get("reason")
            crossings.append(rec)
    gains = [(float(r["input_peak_dbfs"]),
              float(r["fundamental_dbfs"]) - float(r["input_peak_dbfs"]))
             for r in ok_sweep]
    ref = _pick_reference(gains, p)
    anomalies = [r for r in rows
                 if (r.get("status") != "ok"
                     or r.get("measurement_status") not in (None, "ok")
                     or r.get("window_valid") is False)]
    # One chunk has no overlap; restart probes are compared within this group.
    probe_rows = [r for r in rows if r.get("role") == "restart_probe"]
    history_agrees = True
    tol = float(p["analysis"]["history_tolerance_db"])
    for lvl in sorted({round(float(r["input_peak_dbfs"]), 9) for r in probe_rows}):
        obs = [r for r in probe_rows
               if round(float(r["input_peak_dbfs"]), 9) == lvl]
        oks = [r for r in obs
               if r.get("measurement_status") == "ok" and r.get("fundamental_dbfs") is not None]
        if oks:
            gains_p = [float(r["fundamental_dbfs"]) - float(r["input_peak_dbfs"]) for r in oks]
            if len(oks) != len(obs) or (len(gains_p) > 1 and max(gains_p) - min(gains_p) > tol):
                history_agrees = False
        elif len({r.get("measurement_status") for r in obs}) > 1:
            history_agrees = False
    if peak is None:
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if frequency_diagnostics is None:
        frequency_diagnostics = frequency_support(rate, float(clip["frequency_hz"]), p)
    return {
        "valid": bool(alignment["valid"] and not any_segment_invalid),
        "status": "ok" if not any_segment_invalid else "invalid_window",
        "reason": None if not any_segment_invalid else "aligned_window_out_of_range",
        "alignment": alignment, "rows": rows, "anomalies": anomalies,
        "sweep_rows": len(sweep), "crossings": crossings,
        "curve": {"reference_gain_db": _r(ref["reference_gain_db"], 6),
                  "reference_source": ref["reference_source"],
                  "reference_reliable": ref["reference_reliable"],
                  "reference_reason": ref["reference_reason"]},
        "overlap_agrees": True, "history_agrees": bool(history_agrees),
        "peak": peak, "frequency_diagnostics": dict(frequency_diagnostics),
    }


def _decide_observation(k: int, analysis: Mapping[str, Any], stimulus_sha256: str,
                        cache_key: str | None, *, cache_hit: bool = False
                        ) -> _DenseObservation:
    freq = KNEE_HZ.get(k, float(k * BINARY_RATE_HZ / 512.0))
    crossings = [c for c in (analysis.get("crossings") or [])
                 if c.get("curve_type", "knee_slope") == "knee_slope"]
    count = len(crossings)
    rows = list(analysis.get("rows") or [])
    anomalies = list(analysis.get("anomalies") or [])
    sweep_rows = int(analysis.get("sweep_rows", 0))
    if sweep_rows == 0:
        sweep_rows = sum(1 for r in rows
                         if r.get("role", "sweep") == "sweep"
                         and r.get("input_peak_dbfs") is not None)
    quality: list[str] = []
    valid = True
    reason: str | None = None
    if not analysis.get("valid"):
        valid = False
        reason = str(analysis.get("reason") or analysis.get("status") or "invalid")
    al = analysis.get("alignment") or {}
    if not al.get("valid", True):
        valid = False
        reason = str(al.get("status") or "alignment_invalid")
    if sweep_rows != EXPECTED_SWEEP_LEVELS:
        valid = False
        reason = "incomplete_sweep"
    restart_window_warnings = [
        r for r in anomalies
        if r.get("role") == "restart_probe" and r.get("status") == "ok"
        and r.get("measurement_status") in (None, "ok")
        and r.get("window_valid") is False]
    effective_anomalies = [
        r for r in anomalies
        if not (r.get("role") == "restart_probe" and r.get("status") == "ok"
                and r.get("measurement_status") in (None, "ok")
                and r.get("window_valid") is False)]
    if restart_window_warnings:
        quality.append(
            "restart_probe_window_not_settled:" + ";".join(
                sorted({f"{r.get('input_peak_dbfs')}:{r.get('window_half_delta_db')}"
                        for r in restart_window_warnings})))
    if effective_anomalies:
        valid = False
        statuses = [str(r.get("status")) for r in effective_anomalies]
        if "floor_limited" in statuses:
            reason = "floor_limited"
        elif "missing_fundamental" in statuses:
            reason = "missing_fundamental"
        elif "invalid_window" in statuses:
            reason = "invalid_window"
        elif "ill_conditioned_fit" in statuses:
            reason = "ill_conditioned_fit"
        elif "alias_coincident_with_fundamental" in statuses or any(
                s.startswith("alias_coincident") for s in statuses):
            reason = "alias_coincident_with_fundamental"
        elif any(r.get("window_valid") is False for r in effective_anomalies):
            reason = "window_not_settled"
        else:
            reason = "analysis_invalid_or_incomplete"
    peak = analysis.get("peak")
    if peak is not None and (not math.isfinite(float(peak)) or float(peak) >= 0.99999):
        valid = False
        reason = "peak_at_or_over_fullscale"
    fdiag = analysis.get("frequency_diagnostics")
    if fdiag is not None and not fdiag.get("supported", True):
        valid = False
        reason = "unsupported_frequency"
    curve = analysis.get("curve") or {}
    if curve.get("reference_reliable") is False:
        quality.append("reference_not_reliable")
    if analysis.get("overlap_agrees") is False:
        quality.append("overlap_disagreement")
        valid = False
        reason = "overlap_disagreement"
    if analysis.get("history_agrees") is False:
        quality.append("restart_history_disagreement")
        valid = False
        reason = "restart_history_disagreement"
    knee: float | None = None
    if valid:
        if count == 0:
            status, reason = "unavailable", "no_knee_slope_crossing"
        elif count > 1:
            status, reason = "unavailable", "multiple_knee_slope_crossings"
        else:
            c = crossings[0]
            if c.get("ambiguous") is True:
                status, reason = "unavailable", "ambiguous_crossing"
            elif c.get("reliable") is not True:
                status, reason = "unavailable", "unreliable_crossing"
            elif c.get("direction") != "down":
                status, reason = "unavailable", "non_down_crossing"
            else:
                kv = c.get("crossing_level_dbfs")
                if kv is None or not math.isfinite(float(kv)):
                    valid, status, reason = False, "invalid", "nonfinite_crossing"
                else:
                    # A genuine 0.0 is preserved as a valid measured knee.
                    knee = float(kv)
                    status, reason = "ok", None
    else:
        status = "invalid"
    return _DenseObservation(
        k=int(k), hz=freq, knee_dbfs=knee, status=status, reason=reason,
        crossing_count=count, valid=bool(valid), quality_flags=tuple(quality),
        cache_hit=bool(cache_hit), cache_key=cache_key,
        stimulus_sha256=stimulus_sha256)


def _cache_key(identity: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(identity), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_identity(*, protocol: Mapping[str, Any], protocol_sha256: str,
                    model_sha256: str, renderer_sha256: str,
                    stimulus_sha256: str, k: int, frequency_hz: float,
                    direction: str, repeat: int, chunk: int, n_chunks: int,
                    phase_radians: float, nam_rate: int) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA,
        "measurement_version": MODULE_VERSION,
        "protocol_version": str(protocol["schema"]),
        "protocol_digest": protocol_sha256,
        "model_sha256": model_sha256,
        "renderer_sha256": renderer_sha256,
        "stimulus_sha256": stimulus_sha256,
        "k": int(k),
        # Exact float64 frequency; never a rounded integer Hz key.
        "frequency_hz": float(frequency_hz),
        "direction": str(direction),
        "repeat": int(repeat),
        "chunk": int(chunk),
        "n_chunks": int(n_chunks),
        "phase_radians": float(phase_radians),
        "nam_rate": int(nam_rate),
    }


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"nonfinite JSON constant {value!r}")


def _validate_cache_entry(entry: Mapping[str, Any], key: str,
                          identity: Mapping[str, Any], k: int,
                          stimulus_sha256: str) -> _DenseObservation | None:
    if entry.get("schema") != CACHE_SCHEMA or entry.get("cache_key") != key:
        return None
    if entry.get("identity") != dict(identity):
        return None
    obs = entry.get("observation")
    if not isinstance(obs, Mapping):
        return None
    freq = KNEE_HZ[k]
    if isinstance(obs.get("k"), bool) or obs.get("k") != int(k):
        return None
    hz = obs.get("hz")
    if isinstance(hz, bool) or not isinstance(hz, (int, float)) \
            or float(hz) != float(freq):
        return None
    status = obs.get("status")
    reason = obs.get("reason")
    knee = obs.get("knee_dbfs")
    crossing_count = obs.get("crossing_count")
    valid = obs.get("valid")
    flags = obs.get("quality_flags")
    stim = obs.get("stimulus_sha256")
    if status not in ("ok", "unavailable") or valid is not True:
        return None
    if isinstance(crossing_count, bool) or not isinstance(crossing_count, int) \
            or crossing_count < 0:
        return None
    if reason is not None and not isinstance(reason, str):
        return None
    if not isinstance(flags, list) or any(not isinstance(f, str) for f in flags):
        return None
    if stim != stimulus_sha256 or identity.get("stimulus_sha256") != stimulus_sha256:
        return None
    if status == "ok":
        if (isinstance(knee, bool) or not isinstance(knee, (int, float))
                or not math.isfinite(float(knee)) or crossing_count != 1
                or reason is not None):
            return None
        knee_value: float | None = float(knee)
    else:
        if knee is not None or not reason:
            return None
        knee_value = None
    return _DenseObservation(
        k=int(k), hz=freq, knee_dbfs=knee_value, status=status, reason=reason,
        crossing_count=crossing_count, valid=True, quality_flags=tuple(flags),
        cache_hit=True, cache_key=key, stimulus_sha256=stimulus_sha256)


def _load_cache(path: Path, key: str, identity: Mapping[str, Any], k: int,
                stimulus_sha256: str) -> _DenseObservation | None:
    try:
        raw = path.read_text(encoding="utf-8")
        entry = json.loads(raw, parse_constant=_reject_json_constant)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(entry, dict):
        return None
    return _validate_cache_entry(entry, key, identity, k, stimulus_sha256)


def _publish_cache(cache_root: Path, key: str, identity: Mapping[str, Any],
                   obs: _DenseObservation) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    entry = {
        "schema": CACHE_SCHEMA,
        "cache_key": key,
        "identity": dict(identity),
        "observation": {
            "k": int(obs.k),
            "hz": float(obs.hz),
            "knee_dbfs": obs.knee_dbfs,
            "status": obs.status,
            "reason": obs.reason,
            "crossing_count": int(obs.crossing_count),
            "valid": bool(obs.valid),
            "quality_flags": list(obs.quality_flags),
            "stimulus_sha256": obs.stimulus_sha256,
        },
    }
    payload = json.dumps(entry, indent=1, sort_keys=True, allow_nan=False) + "\n"
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cache_root,
                                         prefix=f".{key}.", suffix=".tmp",
                                         delete=False) as handle:
            tmp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Verify the complete entry before it is atomically published.
        tmp_path = Path(tmp_name)
        try:
            parsed = json.loads(tmp_path.read_text(encoding="utf-8"),
                                parse_constant=_reject_json_constant)
        except (OSError, ValueError, TypeError):
            parsed = None
        verified = (None if not isinstance(parsed, dict)
                    else _validate_cache_entry(parsed, key, identity, obs.k,
                                               str(identity["stimulus_sha256"])))
        if verified is None or verified.status != obs.status \
                or verified.reason != obs.reason \
                or verified.knee_dbfs != obs.knee_dbfs \
                or verified.quality_flags != obs.quality_flags:
            return
        os.replace(tmp_name, cache_root / f"{key}.json")
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)




def _error_observation(k: int, reason: str, stimulus_sha256: str | None,
                       cache_key: str | None, *, status: str = "error"
                       ) -> _DenseObservation:
    return _DenseObservation(
        k=int(k), hz=KNEE_HZ[k], knee_dbfs=None, status=status, reason=reason,
        crossing_count=0, valid=False, quality_flags=(), cache_hit=False,
        cache_key=cache_key, stimulus_sha256=stimulus_sha256)


def _measure_frequency(*, model: Path, core: Path, protocol: Mapping[str, Any],
                       clip: Mapping[str, Any], k: int, identity: Mapping[str, Any],
                       cache_key: str, cache_root: Path) -> _DenseObservation:
    stimulus_sha = str(identity["stimulus_sha256"])
    wav_bytes = _wav32_bytes(clip["samples"], NATIVE_RATE_HZ)
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_root, prefix="tmp-") as td:
            tmp = Path(td)
            src = tmp / "input.wav"
            out = tmp / "output.wav"
            src.write_bytes(wav_bytes)
            try:
                proc = _run_render_process(core, model, src, out)
            except OSError:
                return _error_observation(k, "renderer_failed", stimulus_sha, cache_key)
            if proc.returncode != 0:
                return _error_observation(k, "render_failed", stimulus_sha, cache_key)
            if not out.is_file():
                return _error_observation(k, "output_missing", stimulus_sha, cache_key,
                                          status="invalid")
            try:
                y = _read_native_wav(out, expected_rate=NATIVE_RATE_HZ,
                                         expected_frames=len(clip["samples"]))
            except _WavError as exc:
                return _error_observation(k, exc.reason, stimulus_sha, cache_key,
                                          status="invalid")
    except OSError:
        return _error_observation(k, "work_io_failed", stimulus_sha, cache_key)
    try:
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        analysis = _analyse_clip(NATIVE_RATE_HZ, protocol, clip, y, peak=peak)
        return _decide_observation(k, analysis, stimulus_sha, cache_key)
    except Exception:
        return _error_observation(k, "analysis_failed", stimulus_sha, cache_key)


def _unsupported_result(protocol_digest: str) -> DenseMeasurement:
    points = tuple(
        KneePoint(k=k, hz=KNEE_HZ[k], status="unsupported", knee_dbfs=None,
                  reason="unsupported_native_rate", quality_flags=(),
                  stimulus_digest=None)
        for k in KNEE_BINS)
    return DenseMeasurement(
        points=points, protocol_digest=protocol_digest, source_digest="",
        core_digest="", cache_provenance={})


def _worker_count(tasks: int) -> int:
    # Bound concurrent NAM processes even on large hosts.
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return max(1, min(tasks, available, 6))


def measure_dense_knees(nam, *, nam_rate: int, work, nam_core=None) -> DenseMeasurement:
    """Measure the NAM at all forty dense KRIG bin frequencies.

    Returns 72A's frozen :class:`~nam2krig.dense_types.DenseMeasurement`.
    Unsupported native rates return forty explicit ``status="unsupported"``
    points before any digesting, rendering or cache writes.  Every valid
    measurement (including a genuine zero knee) is stored and reused by a
    private digest-keyed cache entry; failed/invalid acquisitions are never
    cached and never overwrite a verified entry.
    """
    protocol = _validate_protocol(PROTOCOL)
    protocol_digest = _protocol_digest(protocol)
    if isinstance(nam_rate, bool) or not isinstance(nam_rate, int) \
            or nam_rate != NATIVE_RATE_HZ:
        return _unsupported_result(protocol_digest)

    model = Path(nam)
    model_sha = _file_sha256(model)
    core = Path(_measurements.DEFAULT_NAM_CORE if nam_core is None else nam_core)
    core_sha = _measurements.renderer_identity(core)

    if model_sha is None:
        points = tuple(
            KneePoint(k=k, hz=KNEE_HZ[k], status="error", knee_dbfs=None,
                      reason="model_unreadable", quality_flags=(),
                      stimulus_digest=None)
            for k in KNEE_BINS)
        return DenseMeasurement(
            points=points, protocol_digest=protocol_digest, source_digest="",
            core_digest=core_sha, cache_provenance={})

    work_path = Path(work)
    cache_root = work_path / CACHE_DIRNAME
    observations: list[_DenseObservation] = []
    entries: dict[str, dict[str, Any]] = {}
    cache_hits: dict[str, bool] = {}
    cache_keys: dict[str, str] = {}

    def measure_bin(k: int):
        hz = KNEE_HZ[k]
        clip = _generate_clip(NATIVE_RATE_HZ, protocol, hz)
        stimulus_sha = _sha256_bytes(_wav32_bytes(clip["samples"], NATIVE_RATE_HZ))
        n_chunks = _plan_chunk_count(NATIVE_RATE_HZ, protocol, hz)
        identity = _cache_identity(
            protocol=protocol, protocol_sha256=protocol_digest,
            model_sha256=model_sha, renderer_sha256=core_sha,
            stimulus_sha256=stimulus_sha, k=k, frequency_hz=hz,
            direction=str(clip["direction"]), repeat=int(clip["repeat"]),
            chunk=int(clip["chunk"]), n_chunks=n_chunks,
            phase_radians=float(clip["phase_radians"]), nam_rate=nam_rate)
        key = _cache_key(identity)
        cache_path = cache_root / f"{key}.json"
        cached = None
        if cache_root.is_dir() and cache_path.exists():
            cached = _load_cache(cache_path, key, identity, k, stimulus_sha)
        if cached is not None:
            return replace(cached, cache_hit=True), identity, key
        # Invalid/partial entries are invalidated before any repair attempt.
        if cache_path.exists():
            with contextlib.suppress(OSError):
                cache_path.unlink()
        obs = _measure_frequency(
            model=model, core=core, protocol=protocol, clip=clip, k=k,
            identity=identity, cache_key=key, cache_root=cache_root)
        if obs.valid and obs.status in ("ok", "unavailable"):
            with contextlib.suppress(OSError):
                _publish_cache(cache_root, key, identity, obs)

        return obs, identity, key

    # Each frequency uses its own native process and scratch directory. Only
    # the caller assembles the trace, in protocol order regardless of timing.
    with ThreadPoolExecutor(max_workers=_worker_count(len(KNEE_BINS))) as pool:
        for obs, identity, key in pool.map(measure_bin, KNEE_BINS):
            observations.append(obs)
            index = str(obs.k)
            cache_keys[index] = key
            cache_hits[index] = obs.cache_hit
            entries[index] = {
                "k": obs.k, "frequency_hz": KNEE_HZ[obs.k], "cache_key": key,
                "identity": identity, "cache_hit": obs.cache_hit,
            }

    points = tuple(
        KneePoint(
            k=obs.k, hz=obs.hz, status=obs.status, knee_dbfs=obs.knee_dbfs,
            reason=obs.reason, quality_flags=tuple(obs.quality_flags),
            stimulus_digest=obs.stimulus_sha256)
        for obs in observations)
    cold_count = sum(1 for hit in cache_hits.values() if not hit)
    warm_count = sum(1 for hit in cache_hits.values() if hit)
    provenance = {
        "schema": CACHE_SCHEMA,
        "cache_dirname": CACHE_DIRNAME,
        "protocol_digest": protocol_digest,
        "model_sha256": model_sha,
        "renderer_sha256": core_sha,
        "entries": entries,
        "cache_keys": cache_keys,
        "cache_hits": cache_hits,
        "cold_count": cold_count,
        "warm_count": warm_count,
        "cache_hit": bool(cache_hits) and all(cache_hits.values()),
    }
    return DenseMeasurement(
        points=points, protocol_digest=protocol_digest, source_digest=model_sha,
        core_digest=core_sha, cache_provenance=provenance)


__all__ = [
    "NATIVE_RATE_HZ", "BINARY_RATE_HZ", "KNEE_BINS", "KNEE_HZ",
    "MODULE_VERSION", "PROTOCOL_VERSION", "PROTOCOL", "PROTOCOL_SHA256",
    "DENSE_PROTOCOL", "DENSE_PROTOCOL_SHA256", "CACHE_SCHEMA",
    "CACHE_DIRNAME", "EXPECTED_SWEEP_LEVELS", "measure_dense_knees",
]


RETRY_MODULE_VERSION = "89m-measurement-retries/1.1"  # recomputed observation/group digests


ANALYSIS_GATE_VERSION = "89jp1-frozen-gates/1"


RETRY_CACHE_SCHEMA = "nam2krig-dense-retry-knee-cache/1"


RETRY_CACHE_DIRNAME = "dense_retry_knees"


REPEAT_COUNT = 3


REPEAT_SUFFIX = f"r{REPEAT_COUNT}"


GATES: dict[str, float | int] = {
    "sweep_levels": 48,
    "convergence_ratio_db_max": 0.25,
    "repeat_spread_db_max": 0.10,
    "alignment_drift_samples_max_abs": 240,
    "fundamental_snr_db_min": 30.0,
    "output_peak_lt": 0.99999,
    "output_rails": 0,
    "repeat_count_min": 3,
}


ELIGIBLE_REASONS: dict[str, str] = {
    "window_not_settled": "EXT",
    "floor_limited": "M2A",
}


FROZEN_PROTOCOL_DIGESTS: dict[str, str] = {
    "EXT": "4b4b4a460c5022b65c099d069c64bebdfc85d81363f4f1cbfcd42f4b054ffbe2",
    "M2A": "3a992b95f6dda7dc0eee8586bb03028931c5391cdb0e496657eee08c16242852",
}


class RetryError(DenseIntegrityError):
    """Fatal acquisition or integrity failure during a retry measurement."""


class RetryRenderError(RetryError):
    """Native renderer or I/O failure (never a benign fallback)."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_OBSERVATION_DIGEST_FIELDS = (
    "k", "hz", "protocol_id", "protocol_digest", "repeat", "knee_dbfs",
    "status", "reason", "crossing_count", "valid", "gates", "passed",
    "convergence_db", "min_snr_db", "marker_drift_samples",
    "alignment_status", "peak", "rails", "stimulus_sha256",
    "input_sha256", "output_sha256", "input_frames", "output_frames",
    "analysis_digest",
)


def observation_digest(obs: Mapping[str, Any]) -> str:
    """Recompute the integrity digest over a stored retry observation.

    Loaded cache entries are accepted only when this recomputation matches the
    stored digest; equality of stored digests alone is never sufficient.
    """
    payload = {name: obs[name] for name in _OBSERVATION_DIGEST_FIELDS if name in obs}
    if len(payload) != len(_OBSERVATION_DIGEST_FIELDS):
        raise RetryError("incomplete retry observation for digest recomputation")
    return _sha256_bytes(_canonical_json(_jsonable(payload)).encode("utf-8"))


def group_digest_from_outcomes(outcomes: Sequence[RepeatOutcome]) -> str:
    """Recompute the repeat-group digest from the outcomes' analysis digests."""
    return _sha256_bytes(_canonical_json(
        [str(o.analysis_digest) for o in outcomes]).encode("utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _ext_protocol() -> dict[str, Any]:
    """Exact 89H C1 extended settling protocol (89J-P1 ``EXT``)."""
    p = copy.deepcopy(PROTOCOL)
    p["name"] = "task89jp1-extended-settled-probe-v1"
    p["timing"] = {
        "settle_cycles": 40, "measure_cycles": 30,
        "min_settle_s": 0.35, "min_measure_s": 0.35, "ramp_s": 0.02,
    }
    p["conditioning"] = {
        "enabled": True, "level_dbfs": -20.0,
        "cycles": 30, "min_s": 0.30, "fade_s": 0.01,
    }
    p["chunking"] = dict(p["chunking"])
    p["chunking"]["max_clip_s"] = 60.0
    p["extension"] = copy.deepcopy(p["extension"])
    p["extension"]["name"] = "89jp1-extended-settled-probe"
    p["extension"]["version"] = "89h-c1/1.0"
    return _validate_protocol(p)


def _m2a_protocol() -> dict[str, Any]:
    """Exact 89J-P1 ``M2A`` protocol (conditioning -14 dBFS, 0.70 s measure)."""
    p = _ext_protocol()
    p["name"] = "task89jp1-m2a-cond14-measure070"
    p["timing"]["measure_cycles"] = 60
    p["timing"]["min_measure_s"] = 0.70
    p["conditioning"]["level_dbfs"] = -14.0
    p["chunking"]["max_clip_s"] = 90.0
    p["extension"]["version"] = "89jp1-m2a/1.0"
    return _validate_protocol(p)


PROTOCOLS: dict[str, dict[str, Any]] = {
    "EXT": _ext_protocol(),
    "M2A": _m2a_protocol(),
}


PROTOCOL_DIGESTS: dict[str, str] = {
    pid: _protocol_digest(proto) for pid, proto in PROTOCOLS.items()
}


for _pid, _digest in FROZEN_PROTOCOL_DIGESTS.items():
    if PROTOCOL_DIGESTS[_pid] != _digest:
        raise RetryError(f"frozen {_pid} protocol digest mismatch: "
                         f"{PROTOCOL_DIGESTS[_pid]} != {_digest}")


def protocol_for(protocol_id: str) -> dict[str, Any]:
    """Return a validated copy of a frozen retry protocol."""
    if protocol_id not in PROTOCOLS:
        raise KeyError(f"unknown retry protocol {protocol_id!r}")
    return copy.deepcopy(PROTOCOLS[protocol_id])


def protocol_digest(protocol_id: str) -> str:
    return PROTOCOL_DIGESTS[protocol_id]


def protocol_identity(protocol_id: str) -> dict[str, Any]:
    proto = protocol_for(protocol_id)
    return {
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "protocol_sha256": _sha256_bytes(_canonical_json(proto).encode("utf-8")),
        "name": proto["name"],
        "timing": copy.deepcopy(proto["timing"]),
        "conditioning": copy.deepcopy(proto["conditioning"]),
        "levels_dbfs": list(proto["levels_dbfs"]),
        "markers": copy.deepcopy(proto["markers"]),
        "analysis": copy.deepcopy(proto["analysis"]),
        "alignment": copy.deepcopy(proto["alignment"]),
        "extension": copy.deepcopy(proto["extension"]),
        "phase_radians": float(proto["extension"]["phase_radians"]),
        "repeats": REPEAT_COUNT,
        "repeat_identity": REPEAT_SUFFIX,
    }


def retry_protocol_for_reason(reason: str | None) -> str | None:
    return ELIGIBLE_REASONS.get(reason)


def effective_protocol_digest(stock_digest: str, protocol_ids: tuple[str, ...]) -> str:
    """Distinct digest for an effective (stock + retries) observation set."""
    payload = {
        "schema": RETRY_CACHE_SCHEMA,
        "effective_observation": True,
        "stock_protocol_digest": str(stock_digest),
        "retry_protocols": [
            {"protocol_id": pid, "protocol_digest": PROTOCOL_DIGESTS[pid]}
            for pid in protocol_ids],
        "repeats": REPEAT_COUNT,
        "repeat_identity": REPEAT_SUFFIX,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "module_version": RETRY_MODULE_VERSION,
    }
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


def convergence_metrics(clip: Mapping[str, Any], y: np.ndarray,
                        rows_out: list[Mapping[str, Any]]) -> dict[str, Any]:
    """89H C1 / 89J-P1 convergence: max abs dB rms(last quarter)/rms(preceding
    quarter) over sweep measure rows with status ok and fundamental_snr_db >= 30."""
    ratios = []
    for row, seg in zip(rows_out,
                        [s for s in clip["segments"] if s["kind"] == "sweep"]):
        if row.get("status") != "ok":
            continue
        snr = row.get("fundamental_snr_db")
        if snr is None or float(snr) < GATES["fundamental_snr_db_min"]:
            continue
        a, b = int(seg["measure_start_sample"]), int(seg["measure_end_sample"])
        seg_y = y[a:b]
        n = len(seg_y) // 4
        if n < 8:
            continue
        quarters = [seg_y[i * n:(i + 1) * n] for i in range(4)]
        rms = [float(np.sqrt(np.mean(q * q))) for q in quarters]
        if min(rms[:3]) <= 1e-15 or rms[3] <= 1e-15:
            continue
        ratios.append(abs(float(20.0 * math.log10(rms[3] / rms[2]))))
    return {"max_abs_last_vs_prev_quarter_db": max(ratios) if ratios else None,
            "n_qualified_steps": len(ratios)}


def gate_values(obs: Any, analysis: Mapping[str, Any],
                conv: Mapping[str, Any], peak: float, rails: int,
                crossings: list[Mapping[str, Any]],
                min_snr_db: float | None) -> dict[str, Any]:
    """Frozen 89J-P1 per-bin acceptance gates (no relaxation)."""
    al = analysis.get("alignment") or {}
    drift = al.get("marker_drift_samples")
    snr = min_snr_db
    crossing_ok = (int(getattr(obs, "crossing_count", 0)) == 1
                   and getattr(obs, "knee_dbfs", None) is not None)
    if crossing_ok and len(crossings) == 1:
        c = crossings[0]
        crossing_ok = (c.get("direction") == "down"
                       and c.get("reliable") is True
                       and c.get("ambiguous") is not True)
    elif crossing_ok:
        crossing_ok = False
    return {
        "status_ok": getattr(obs, "status", None) == "ok",
        "valid": bool(getattr(obs, "valid", False)),
        "sweep_rows_48": int(analysis.get("sweep_rows") or 0) == int(GATES["sweep_levels"]),
        "convergence_le_0_25": (
            conv.get("max_abs_last_vs_prev_quarter_db") is not None
            and float(conv["max_abs_last_vs_prev_quarter_db"])
            <= float(GATES["convergence_ratio_db_max"])),
        "alignment_ok": al.get("status") == "ok",
        "drift_le_240": (drift is not None
                         and abs(int(drift)) <= int(GATES["alignment_drift_samples_max_abs"])),
        "snr_ge_30": (snr is not None
                      and float(snr) >= float(GATES["fundamental_snr_db_min"])),
        "single_down_crossing": bool(crossing_ok),
        "peak_ok": float(peak) < float(GATES["output_peak_lt"]),
        "rails_ok": int(rails) == int(GATES["output_rails"]),
    }


@dataclass(frozen=True, kw_only=True)
class RepeatOutcome:
    """One independent retry render plus its frozen gate verdicts."""

    k: int
    hz: float
    protocol_id: str
    protocol_digest: str
    repeat: int
    knee_dbfs: float | None
    status: str
    reason: str | None
    crossing_count: int
    valid: bool
    gates: dict[str, Any]
    passed: bool
    convergence_db: float | None
    min_snr_db: float | None
    marker_drift_samples: int | None
    alignment_status: str | None
    peak: float
    rails: int
    stimulus_sha256: str
    input_sha256: str
    output_sha256: str | None
    input_frames: int
    output_frames: int
    render_s: float
    analysis_digest: str
    observation_digest: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    checkpoint: dict[str, Any] | None = None

    def to_report(self) -> dict[str, Any]:
        return _jsonable(self)


def _crossing_details(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in (analysis.get("crossings") or []):
        if c.get("curve_type", "knee_slope") != "knee_slope":
            continue
        out.append({
            "curve_type": c.get("curve_type"),
            "crossing_level_dbfs": c.get("crossing_level_dbfs"),
            "direction": c.get("direction"),
            "reliable": c.get("reliable"),
            "ambiguous": c.get("ambiguous"),
            "slope_before": c.get("slope_before"),
            "slope_after": c.get("slope_after"),
            "index_before": c.get("index_before"),
            "index_after": c.get("index_after"),
        })
    return out


def evaluate_repeat(*, k: int, hz: float, protocol_id: str, protocol: Mapping[str, Any],
                    clip: Mapping[str, Any], y: np.ndarray, repeat: int,
                    stimulus_sha256: str, input_sha256: str, output_sha256: str | None,
                    render_s: float, cache_key: str | None = None,
                    cache_hit: bool = False, checkpoint: dict[str, Any] | None = None
                    ) -> RepeatOutcome:
    """Analyse one native output and apply the frozen per-bin gates."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) != len(clip["samples"]) or not np.isfinite(y).all():
        raise RetryRenderError(f"retry render k={k} r={repeat}: frame/finite check failed")
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rails = int(np.sum(np.abs(y) >= float(GATES["output_peak_lt"])))
    analysis = _analyse_clip(NATIVE_RATE_HZ, protocol, clip, y, peak=peak)
    obs = _decide_observation(k, analysis, stimulus_sha256, cache_key)
    rows_out = list(analysis.get("rows") or [])
    conv = convergence_metrics(clip, y, rows_out)
    snr_values = [float(r["fundamental_snr_db"]) for r in rows_out
                  if r.get("fundamental_snr_db") is not None]
    crossings = _crossing_details(analysis)
    al = analysis.get("alignment") or {}
    gates = gate_values(obs, analysis, conv, peak, rails, crossings,
                        min(snr_values) if snr_values else None)
    digest_payload = {
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "repeat": int(repeat),
        "k": int(k), "hz": float(hz),
        "stimulus_sha256": stimulus_sha256,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "sweep_rows": int(analysis.get("sweep_rows") or 0),
        "rows": rows_out,
        "crossings": crossings,
        "alignment": al,
        "anomalies": _jsonable(analysis.get("anomalies") or []),
        "convergence": conv,
        "knee_dbfs": None if obs.knee_dbfs is None else float(obs.knee_dbfs),
        "status": str(obs.status), "reason": obs.reason,
        "crossing_count": int(obs.crossing_count), "valid": bool(obs.valid),
        "gates": gates, "passed": all(gates.values()),
        "peak": peak, "rails": rails,
        "input_frames": len(clip["samples"]), "output_frames": len(y),
    }
    fields: dict[str, Any] = dict(
        k=int(k), hz=float(hz), protocol_id=protocol_id,
        protocol_digest=PROTOCOL_DIGESTS[protocol_id], repeat=int(repeat),
        knee_dbfs=(None if obs.knee_dbfs is None else float(obs.knee_dbfs)),
        status=str(obs.status), reason=obs.reason,
        crossing_count=int(obs.crossing_count), valid=bool(obs.valid),
        gates=gates, passed=all(gates.values()),
        convergence_db=conv["max_abs_last_vs_prev_quarter_db"],
        min_snr_db=min(snr_values) if snr_values else None,
        marker_drift_samples=(None if al.get("marker_drift_samples") is None
                              else int(al["marker_drift_samples"])),
        alignment_status=al.get("status"),
        peak=peak, rails=rails,
        stimulus_sha256=stimulus_sha256, input_sha256=input_sha256,
        output_sha256=output_sha256,
        input_frames=len(clip["samples"]), output_frames=len(y),
        render_s=float(render_s),
        analysis_digest=_sha256_bytes(_canonical_json(_jsonable(digest_payload)).encode("utf-8")),
        cache_key=cache_key, cache_hit=cache_hit, checkpoint=checkpoint,
    )
    fields["observation_digest"] = observation_digest(fields)
    return RepeatOutcome(**fields)


def native_render_repeat(*, model: Path, core: Path, protocol: Mapping[str, Any],
                         clip: Mapping[str, Any], cache_root: Path,
                         render_process: Callable | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """One independent native NAM render (48 kHz float32 WAV, no input scaling)."""
    wav_bytes = _wav32_bytes(clip["samples"], NATIVE_RATE_HZ)
    run = _run_render_process if render_process is None else render_process
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache_root, prefix="retry-") as td:
            tmp = Path(td)
            src = tmp / "input.wav"
            out = tmp / "output.wav"
            src.write_bytes(wav_bytes)
            input_sha = _sha256_bytes(src.read_bytes())
            try:
                t0 = time.perf_counter()
                proc = run(core, model, src, out)
                render_s = time.perf_counter() - t0
            except OSError as exc:
                raise RetryRenderError(f"retry native renderer launch failed: {exc}") from exc
            if proc.returncode != 0:
                raise RetryRenderError(f"retry native renderer failed: returncode={proc.returncode}")
            if not out.is_file():
                raise RetryRenderError("retry native renderer produced no output")
            output_sha = _sha256_bytes(out.read_bytes())
            try:
                y = _read_native_wav(out, expected_rate=NATIVE_RATE_HZ,
                                            expected_frames=len(clip["samples"]))
            except _WavError as exc:
                raise RetryRenderError(f"retry native output invalid: {exc.reason}") from exc
    except OSError as exc:
        raise RetryRenderError(f"retry work I/O failed: {exc}") from exc
    return y, {"input_sha256": input_sha, "output_sha256": output_sha,
               "render_s": render_s}


def _repeat_identity(protocol_id: str, repeat: int) -> str:
    return f"{RETRY_MODULE_VERSION}:{protocol_id}:{REPEAT_SUFFIX}:repeat={repeat}"


def cache_identity(*, protocol_id: str, protocol: Mapping[str, Any],
                   model_sha256: str, renderer_sha256: str,
                   stimulus_sha256: str, k: int, frequency_hz: float,
                   phase_radians: float, nam_rate: int, repeat: int) -> dict[str, Any]:
    return {
        "schema": RETRY_CACHE_SCHEMA,
        "module_version": RETRY_MODULE_VERSION,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "protocol_sha256": _sha256_bytes(_canonical_json(protocol).encode("utf-8")),
        "model_sha256": model_sha256,
        "renderer_sha256": renderer_sha256,
        "stimulus_sha256": stimulus_sha256,
        "k": int(k),
        "frequency_hz": float(frequency_hz),
        "phase_radians": float(phase_radians),
        "nam_rate": int(nam_rate),
        "repeat": int(repeat),
        "repeat_identity": _repeat_identity(protocol_id, repeat),
    }


def _cache_payload(outcome: RepeatOutcome, identity: Mapping[str, Any],
                   group_digest: str) -> dict[str, Any]:
    return {
        "schema": RETRY_CACHE_SCHEMA,
        "cache_key": _cache_key(identity),
        "group_digest": group_digest,
        "identity": dict(identity),
        "observation_digest": outcome.observation_digest,
        "observation": outcome.to_report(),
    }


def _validate_retry_cache_entry(entry: Any, key: str, identity: Mapping[str, Any],
                          k: int, stimulus_sha256: str) -> RepeatOutcome | None:
    if not isinstance(entry, dict):
        return None
    if (entry.get("schema") != RETRY_CACHE_SCHEMA
            or entry.get("identity") != dict(identity)):
        return None
    # Recompute the cache key from the stored identity rather than trusting the
    # stored cache_key string.
    if entry.get("cache_key") != key or _cache_key(entry["identity"]) != key:
        return None
    group_digest = entry.get("group_digest")
    if not isinstance(group_digest, str) or len(group_digest) != 64:
        return None
    obs = entry.get("observation")
    if not isinstance(obs, dict):
        return None
    expected = ("k", "hz", "protocol_id", "protocol_digest", "repeat", "knee_dbfs",
                "status", "reason", "crossing_count", "valid", "gates", "passed",
                "convergence_db", "min_snr_db", "marker_drift_samples",
                "alignment_status", "peak", "rails", "stimulus_sha256",
                "input_sha256", "output_sha256", "input_frames", "output_frames",
                "render_s", "analysis_digest", "observation_digest",
                "cache_key", "cache_hit")
    if any(name not in obs for name in expected):
        return None
    # Recompute the observation digest from the stored content; equality of
    # stored digests alone cannot detect a corrupted knee or gate verdict.
    try:
        recomputed = observation_digest(obs)
    except (KeyError, TypeError, ValueError):
        return None
    if (recomputed != obs.get("observation_digest")
            or recomputed != entry.get("observation_digest")):
        return None
    if obs.get("k") != int(k) or obs.get("stimulus_sha256") != stimulus_sha256:
        return None
    if identity.get("stimulus_sha256") != stimulus_sha256:
        return None
    if obs.get("protocol_id") != identity.get("protocol_id") \
            or obs.get("protocol_digest") != identity.get("protocol_digest") \
            or obs.get("repeat") != identity.get("repeat"):
        return None
    if obs.get("status") != "ok" or obs.get("valid") is not True \
            or obs.get("passed") is not True or obs.get("reason") is not None:
        return None
    knee = obs.get("knee_dbfs")
    if isinstance(knee, bool) or not isinstance(knee, (int, float)) or not math.isfinite(knee):
        return None
    gates = obs.get("gates")
    if not isinstance(gates, dict) or gates != {g: True for g in GATE_NAMES}:
        return None
    if not isinstance(obs.get("analysis_digest"), str) or len(obs["analysis_digest"]) != 64:
        return None
    if not isinstance(obs.get("input_sha256"), str) or len(obs["input_sha256"]) != 64:
        return None
    if not isinstance(obs.get("output_sha256"), str) or len(obs["output_sha256"]) != 64:
        return None
    try:
        return RepeatOutcome(**obs)
    except TypeError:
        return None


GATE_NAMES = (
    "status_ok", "valid", "sweep_rows_48", "convergence_le_0_25",
    "alignment_ok", "drift_le_240", "snr_ge_30", "single_down_crossing",
    "peak_ok", "rails_ok",
)


def _load_group(cache_root: Path, identities: list[dict[str, Any]],
                stimulus_sha256: str, k: int) -> tuple[list[RepeatOutcome], str | None]:
    """Return all validated repeats and their shared group digest, or ([], None)."""
    entries = []
    for identity in identities:
        key = _cache_key(identity)
        path = cache_root / f"{key}.json"
        if not path.is_file():
            return [], None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"),
                               parse_constant=_reject_json_constant)
        except (OSError, ValueError, TypeError):
            return [], None
        outcome = _validate_retry_cache_entry(entry, key, identity, k, stimulus_sha256)
        if outcome is None:
            return [], None
        entries.append((entry, outcome))
    # Recompute the group digest from the loaded outcomes; never accept a group
    # merely because every entry carries the same stored string.
    recomputed_group = group_digest_from_outcomes([o for _, o in entries])
    if any(e["group_digest"] != recomputed_group for e, _ in entries):
        return [], None
    return [outcome for _, outcome in entries], recomputed_group


def _publish_group(cache_root: Path, identities: list[dict[str, Any]],
                   outcomes: list[RepeatOutcome], group_digest: str) -> None:
    """Publish only a fully validated repeat group, atomically per entry."""
    if group_digest != group_digest_from_outcomes(outcomes):
        raise RetryError("refusing to publish group with mismatched group digest")
    cache_root.mkdir(parents=True, exist_ok=True)
    payloads = []
    for identity, outcome in zip(identities, outcomes, strict=True):
        key = _cache_key(identity)
        if outcome.observation_digest != observation_digest(outcome.to_report()):
            raise RetryError(f"refusing to publish invalid observation digest k={outcome.k}")
        payload = _cache_payload(outcome, identity, group_digest)
        text = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
        check = json.loads(text, parse_constant=_reject_json_constant)
        if _validate_retry_cache_entry(check, key, identity, outcome.k,
                                 str(identity["stimulus_sha256"])) is None:
            raise RetryError(f"refusing to publish invalid retry cache entry k={outcome.k}")
        payloads.append((key, text))
    for key, text in payloads:
        tmp_name = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cache_root,
                                             prefix=f".{key}.", suffix=".tmp",
                                             delete=False) as handle:
                tmp_name = handle.name
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, cache_root / f"{key}.json")
            tmp_name = None
        finally:
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)


def _is_invalid_point(point: KneePoint) -> bool:
    return not (point.status in ("ok", "valid") and point.knee_dbfs is not None
                and isinstance(point.knee_dbfs, (int, float))
                and not isinstance(point.knee_dbfs, bool)
                and math.isfinite(float(point.knee_dbfs)))


def _validate_stock_measurement(measurement: Any, expected_source_sha: str | None) -> None:
    if not isinstance(measurement, DenseMeasurement):
        raise RetryError("measurement must be a DenseMeasurement record")
    if measurement.protocol_digest != PROTOCOL_SHA256:
        raise RetryError("stock measurement protocol digest does not match the frozen protocol")
    if len(measurement.points) != 40:
        raise RetryError("stock measurement must contain exactly 40 points")
    if expected_source_sha and measurement.source_digest \
            and measurement.source_digest.lower() != expected_source_sha.lower():
        raise RetryError("stock measurement source digest does not match the NAM model bytes")
    for point in measurement.points:
        if not isinstance(point, KneePoint):
            raise RetryError("measurement points must be KneePoint records")
        if point.status in ("error", "unsupported") or point.reason in FATAL_MEASUREMENT_REASONS:
            raise RetryError(f"fatal stock measurement at k={point.k}: "
                             f"{point.reason or point.status}")


@dataclass(frozen=True, kw_only=True)
class RetryReport:
    """Outcome of the opt-in retry stage for one source."""

    attempted: bool
    applied: bool
    skipped_reason: str | None
    failure_reason: str | None
    original_measurement: DenseMeasurement
    effective_measurement: DenseMeasurement | None
    report: dict[str, Any] = field(default_factory=dict)


def apply_retries(measurement: DenseMeasurement, *, model: str | Path,
                  model_sha256: str, core: str | Path, core_sha256: str,
                  nam_rate: int, work: str | Path,
                  renderer: Callable | None = None,
                  cache_root: str | Path | None = None) -> RetryReport:
    """Run reason-specific retries for originally invalid eligible bins only.

    ``renderer`` is an optional dependency-injection seam with the signature of
    :func:`native_render_repeat` returning ``(samples, hashes)``.  The default
    uses the 48 kHz NAM native renderer only (never a KRIG renderer).
    """
    _validate_stock_measurement(measurement, model_sha256)
    invalid = [p for p in measurement.points if _is_invalid_point(p)]
    base_report: dict[str, Any] = {
        "schema": "nam2krig.single-cell.measurement-retries/1",
        "method": "reason_specific_retry_after_stock_40_point",
        "version": RETRY_MODULE_VERSION,
        "module_version": RETRY_MODULE_VERSION,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "cache_dirname": RETRY_CACHE_DIRNAME,
        "gates": dict(GATES),
        "repeat_count": REPEAT_COUNT,
        "eligible_reasons": dict(ELIGIBLE_REASONS),
        "protocol_identities": {pid: protocol_identity(pid) for pid in PROTOCOLS},
        "stock_protocol_digest": measurement.protocol_digest,
        "source_digest": model_sha256,
        "renderer_digest": core_sha256,
        "nam_rate": int(nam_rate),
        "original_invalid_points": [
            {"k": int(p.k), "hz": float(p.hz), "status": p.status,
             "reason": p.reason, "knee_dbfs": None if p.knee_dbfs is None else float(p.knee_dbfs)}
            for p in invalid],
        "attempted": False, "applied": False,
        "skipped_reason": None, "failure_reason": None,
        "bins": {}, "repeats_total": 0, "native_calls": 0,
        "cache_hits": 0, "cache_misses": 0, "elapsed_s": 0.0,
    }
    if not invalid:
        return RetryReport(attempted=False, applied=False, skipped_reason=None,
                           failure_reason=None, original_measurement=measurement,
                           effective_measurement=None, report=base_report)

    ineligible = [{"k": int(p.k), "status": p.status, "reason": p.reason}
                  for p in invalid if retry_protocol_for_reason(p.reason) is None]
    if ineligible:
        base_report["attempted"] = False
        base_report["skipped_reason"] = "ineligible_reason"
        base_report["ineligible_points"] = ineligible
        return RetryReport(attempted=False, applied=False,
                           skipped_reason="ineligible_reason", failure_reason=None,
                           original_measurement=measurement, effective_measurement=None,
                           report=base_report)

    if nam_rate != NATIVE_RATE_HZ:
        raise RetryError(f"retry requires {NATIVE_RATE_HZ} Hz NAM, got {nam_rate}")
    if not model_sha256 or not core_sha256:
        raise RetryError("retry requires model and renderer byte digests")
    root = Path(work) if cache_root is None else Path(cache_root)
    retry_cache = root / RETRY_CACHE_DIRNAME
    render = native_render_repeat if renderer is None else renderer
    base_report["attempted"] = True
    t0 = time.perf_counter()
    recovered: dict[int, RepeatOutcome] = {}
    by_k: dict[int, list[RepeatOutcome]] = {}
    cache_misses = cache_hits = native_calls = 0

    def run_group(k, hz, pid, proto, clip, stimulus_sha, identities):
        def run_repeat(r: int):
            y, hashes = render(model=Path(model), core=Path(core), protocol=proto,
                               clip=clip, cache_root=retry_cache)
            return evaluate_repeat(
                k=k, hz=hz, protocol_id=pid, protocol=protocol_for(pid),
                clip=clip, y=y, repeat=r, stimulus_sha256=stimulus_sha,
                input_sha256=hashes["input_sha256"],
                output_sha256=hashes["output_sha256"],
                render_s=float(hashes.get("render_s", 0.0)),
                cache_key=_cache_key(identities[r]), cache_hit=False)

        # Injected renderers may be stateful. Only the native renderer
        # guarantees isolated files and independent calls.
        if renderer is None:
            with ThreadPoolExecutor(max_workers=_worker_count(REPEAT_COUNT)) as pool:
                outcomes = list(pool.map(run_repeat, range(REPEAT_COUNT)))
        else:
            outcomes = [run_repeat(r) for r in range(REPEAT_COUNT)]
        return outcomes

    for point in sorted(invalid, key=lambda p: p.k):
        k = int(point.k)
        hz = KNEE_HZ[k]
        pid = retry_protocol_for_reason(point.reason)
        assert pid is not None
        proto = protocol_for(pid)
        clip = _generate_clip(NATIVE_RATE_HZ, proto, hz)
        stimulus_sha = _sha256_bytes(_wav32_bytes(clip["samples"], NATIVE_RATE_HZ))
        phase = float(clip["phase_radians"])
        identities = [
            cache_identity(protocol_id=pid, protocol=proto, model_sha256=model_sha256,
                           renderer_sha256=core_sha256, stimulus_sha256=stimulus_sha,
                           k=k, frequency_hz=hz, phase_radians=phase,
                           nam_rate=nam_rate, repeat=r)
            for r in range(REPEAT_COUNT)]
        warm, group_digest = _load_group(retry_cache, identities, stimulus_sha, k)
        if warm:
            outcomes = [replace_outcome(o, cache_hit=True, cache_key=_cache_key(ident))
                        for o, ident in zip(warm, identities, strict=True)]
            cache_hits += REPEAT_COUNT
        else:
            cache_misses += REPEAT_COUNT

            outcomes = run_group(k, hz, pid, proto, clip, stimulus_sha, identities)
            native_calls += len(outcomes)
            knees = [o.knee_dbfs for o in outcomes]
            spread = None if any(v is None for v in knees) else max(knees) - min(knees)
            spread_ok = (spread is not None
                         and spread <= float(GATES["repeat_spread_db_max"]))
            all_pass = all(o.passed for o in outcomes) and spread_ok
            if all_pass:
                group_digest = group_digest_from_outcomes(outcomes)
                _publish_group(retry_cache, identities, outcomes, group_digest)
        knees = [o.knee_dbfs for o in outcomes]
        spread = None if any(v is None for v in knees) else max(knees) - min(knees)
        spread_ok = (spread is not None
                     and spread <= float(GATES["repeat_spread_db_max"]))
        bin_pass = all(o.passed for o in outcomes) and spread_ok and group_digest is not None
        by_k[k] = outcomes
        base_report["bins"][str(k)] = {
            "original_reason": point.reason,
            "protocol_id": pid,
            "protocol_digest": PROTOCOL_DIGESTS[pid],
            "frequency_hz": float(hz),
            "stimulus_sha256": stimulus_sha,
            "phase_radians": phase,
            "cache_hit": bool(warm),
            "group_digest": group_digest,
            "repeat_spread_db": spread,
            "spread_pass": bool(spread_ok),
            "accepted": bool(bin_pass),
            "selected_knee_dbfs": (float(sum(v for v in knees if v is not None) / len(knees))
                                   if bin_pass else None),
            "repeats": [o.to_report() for o in outcomes],
        }
        if not bin_pass:
            base_report["attempted"] = True
            base_report["applied"] = False
            base_report["failure_reason"] = "retry_gates_failed"
            base_report["failed_bin"] = k
            base_report["native_calls"] = native_calls
            base_report["cache_hits"] = cache_hits
            base_report["cache_misses"] = cache_misses
            base_report["elapsed_s"] = round(time.perf_counter() - t0, 4)
            return RetryReport(attempted=True, applied=False, skipped_reason=None,
                               failure_reason="retry_gates_failed",
                               original_measurement=measurement,
                               effective_measurement=None, report=base_report)
        recovered[k] = outcomes[0]

    stock_prov = dict(measurement.cache_provenance or {})
    protocol_ids = tuple(sorted({base_report["bins"][str(k)]["protocol_id"] for k in recovered}))
    digest = effective_protocol_digest(measurement.protocol_digest, protocol_ids)
    points = []
    unchanged = 0
    for point in measurement.points:
        if int(point.k) in recovered:
            k = int(point.k)
            info = base_report["bins"][str(k)]
            points.append(KneePoint(
                k=k, hz=float(info["frequency_hz"]), status="ok",
                knee_dbfs=float(info["selected_knee_dbfs"]), reason=None,
                quality_flags=(), stimulus_digest=info["stimulus_sha256"]))
        else:
            unchanged += 1
            points.append(point)
    retry_prov = {
        "schema": RETRY_CACHE_SCHEMA,
        "cache_dirname": RETRY_CACHE_DIRNAME,
        "cache_root": str(retry_cache),
        "effective_protocol_digest": digest,
        "repeats": [o.to_report() for outcomes in by_k.values() for o in outcomes],
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "native_calls": native_calls,
    }
    effective = DenseMeasurement(
        points=tuple(points), protocol_digest=digest,
        source_digest=measurement.source_digest,
        core_digest=measurement.core_digest,
        cache_provenance={**stock_prov, "retry": retry_prov})
    base_report.update({
        "applied": True,
        "effective_protocol_digest": digest,
        "distinct_from_stock_protocol": digest != PROTOCOL_SHA256,
        "unchanged_valid_bins": unchanged,
        "recovered_bins": sorted(recovered),
        "received_protocols": list(protocol_ids),
        "native_calls": native_calls,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    })
    return RetryReport(attempted=True, applied=True, skipped_reason=None,
                       failure_reason=None, original_measurement=measurement,
                       effective_measurement=effective, report=base_report)


def replace_outcome(outcome: RepeatOutcome, **changes: Any) -> RepeatOutcome:
    data = outcome.to_report()
    data.update(changes)
    return RepeatOutcome(**data)


__all__ = [
    "RETRY_MODULE_VERSION", "ANALYSIS_GATE_VERSION", "RETRY_CACHE_SCHEMA",
    "RETRY_CACHE_DIRNAME", "REPEAT_COUNT", "GATES", "ELIGIBLE_REASONS",
    "FROZEN_PROTOCOL_DIGESTS", "PROTOCOLS", "PROTOCOL_DIGESTS",
    "RetryError", "RetryRenderError", "RepeatOutcome", "RetryReport",
    "protocol_for", "protocol_digest", "protocol_identity",
    "retry_protocol_for_reason", "effective_protocol_digest",
    "convergence_metrics", "gate_values", "evaluate_repeat",
    "native_render_repeat", "cache_identity", "apply_retries", "replace_outcome",
]

__all__ = [name for name in globals() if not name.startswith("__")]
