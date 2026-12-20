#!/usr/bin/env python3
"""Portable 48 kHz native NAM source-knee measurements for drive correction.

This module is the acquisition side of the opt-in drive-correction feature. It
is intentionally self-contained (standard library + NumPy plus the existing NAM
renderer identity helper from :mod:`nam2krig.measurements`), performs no work on
import, and makes no Gain/EQ policy decisions.

The frozen protocol and analysis are the 67B/67R source protocol restricted to
the three reliable source anchors, 440/880/1760 Hz:

* one ascending sweep over the 48 peak-referenced levels -100..-6 dBFS in 2 dB
  steps per frequency, one conditioning segment, one -90 dBFS restart probe,
  guarded 1 kHz start/end markers, and exact settled windows (at least 10
  cycles / 0.1 s settle and 20 cycles / 0.2 s measure);
* exact-frequency least-squares fitting at the requested frequency (never an
  FFT bin), integer harmonics up to order 5, residual floor and SNR reliability
  checks, half-window steadiness checks, and guarded-marker alignment with
  drift/truncation/stationary-tail rejection;
* all ordered 0.5 dB/dB slope crossings of the joined sweep (linear
  interpolation between adjacent input-level interval midpoints). Only one
  unique, reliable, non-ambiguous downward crossing is usable. Missing,
  multiple, ambiguous, upward and floor-limited measurements remain explicit
  refusals (``knee_dbfs is None`` with a reason), never a guessed zero or a
  220 Hz substitute.

The four unfitted evaluation probe frequencies stay offline; this module only
measures the three anchors. Results are cached under ``work/drive_knees`` keyed
by model bytes, renderer content digest, protocol digest, generated input bytes,
frequency and native rate. Complete cache entries are published atomically;
failed or partial renders are never cached.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import measurements as _measurements

ANCHOR_FREQUENCIES_HZ = (440, 880, 1760)
NATIVE_RATE_HZ = 48000
PROTOCOL_VERSION = "67b-probe-protocol/1"
CACHE_SCHEMA = "nam2krig-drive-knee-cache/1"
CACHE_DIRNAME = "drive_knees"
EXPECTED_SWEEP_LEVELS = 48

# Exact frozen 67B protocol (serialized order matches the frozen protocol.json,
# whose SHA-256 is ca273f56ebfdcbecea8cffd5a90acfe719360521a513cab875bb36e7c0324c7f).
PROTOCOL: dict[str, Any] = {
    "schema": PROTOCOL_VERSION,
    "name": "task67-frequency-aware-gain-measurement-v1",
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
        27.5, 30.87, 41.2, 55.0, 73.42, 82.41, 110.0, 220.0, 311.13, 440.0,
        622.25, 880.0, 1244.51, 1760.0, 2489.02, 3520.0,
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
}


def _protocol_digest(protocol: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(protocol), separators=(", ", ": ")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


PROTOCOL_SHA256 = _protocol_digest(PROTOCOL)


@dataclass(frozen=True, kw_only=True)
class DriveObservation:
    """One frequency's source-knee observation (no policy decisions).

    ``status`` is one of:
    * ``"ok"``: valid measurement with one unique, reliable, downward knee.
    * ``"unavailable"``: valid measurement with no usable unique downward knee;
      ``reason`` names why (no/multiple/ambiguous/upward crossing).
    * ``"invalid"``: output/alignment/window/reliability validation failed
      (corrupt or mismatched WAV, nonfinite data, markers, truncation,
      stationary tail, floor-limited or missing fundamental, unsettled window).
    * ``"error"``: model/renderer/IO failure; no valid measurement was acquired.
    * ``"unsupported"``: native rate is not 48000; returned before rendering.

    ``valid`` is true only for complete, reliable acquisitions (``ok`` or
    ``unavailable``). ``knee_dbfs`` is a finite float only for ``ok`` and is
    ``None`` for every other status; a measured zero is kept as ``0.0``.
    """

    frequency_hz: int
    knee_dbfs: float | None
    status: str
    reason: str | None
    crossing_count: int
    valid: bool
    cache_hit: bool
    cache_key: str | None
    stimulus_sha256: str | None


@dataclass(frozen=True, kw_only=True)
class DriveMeasurements:
    """Frozen result of one anchor acquisition; observations are ordered 440/880/1760.

    ``knees_dbfs`` is the plain integer-keyed mapping consumed by prediction:
    every anchor is present, with a finite float or ``None``. ``statuses``,
    ``reasons`` and ``crossing_counts`` mirror the ordered observations.
    ``valid`` is true only when every observation is a valid complete
    measurement. Cache identity/hit fields identify the content-keyed entries.
    """

    nam_rate: int
    observations: tuple[DriveObservation, ...]
    knees_dbfs: dict[int, float | None]
    valid: bool
    status: str
    reason: str | None
    protocol_version: str
    protocol_sha256: str
    model_sha256: str | None
    renderer_sha256: str | None
    cache_identities: dict[int, dict[str, Any]]
    cache_keys: dict[int, str]
    cache_hits: dict[int, bool]
    cache_hit: bool

    @property
    def statuses(self) -> dict[int, str]:
        return {o.frequency_hz: o.status for o in self.observations}

    @property
    def reasons(self) -> dict[int, str | None]:
        return {o.frequency_hz: o.reason for o in self.observations}

    @property
    def crossing_counts(self) -> dict[int, int]:
        return {o.frequency_hz: o.crossing_count for o in self.observations}


# --------------------------------------------------------------------------- protocol / geometry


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
        raise ValueError("protocol does not describe the native 48 kHz anchor sweep")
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
    return p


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


def _samples_sha256(samples: np.ndarray, rate: int) -> str:
    # Hash the float32 WAV bytes actually rendered, not the float64 samples:
    # libm sin/cos differ by an ULP across platforms, which changes a
    # float64 hash while leaving the float32 stimulus bit-identical.
    return hashlib.sha256(_wav32_bytes(samples, rate)).hexdigest()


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


def _generate_clip(rate: int, p: Mapping[str, Any], frequency_hz: float) -> dict[str, Any]:
    """Generate the deterministic ascending anchor clip (samples only, no I/O)."""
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
    step_n = timing["step_samples"]
    ramp_n = timing["ramp_samples"]
    fade_n = min(ramp_n, _samples(p["timing"]["ramp_s"], rate))
    cond_n = _conditioning_samples(rate, p, f)
    probe_levels = [float(x) for x in p["chunking"]["restart_probe_levels_dbfs"]]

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
    carrier = np.sin(2 * math.pi * f * t)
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
            rec = {
                "kind": role, "role": role,
                "input_peak_dbfs": float(lvl), "level_linear": target,
                "step_index": k,
                "segment_start_sample": s0, "segment_end_sample": smeasure_end,
                "settle_start_sample": s0, "settle_end_sample": ssettle_end,
                "measure_start_sample": ssettle_end,
                "measure_end_sample": smeasure_end,
                "measure_start_s": ssettle_end / rate,
                "measure_end_s": smeasure_end / rate,
                "settle_s": settle_n / rate, "measure_s": timing["measure_samples"] / rate,
                "settle_cycles": settle_n * f / rate,
                "measure_cycles": timing["measure_samples"] * f / rate,
            }
            segments.append(rec)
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
        "protocol_schema": p["schema"],
        "rate_hz": rate,
        "frequency_hz": f,
        "direction": "asc",
        "repeat": 0,
        "chunk": 0,
        "levels_dbfs": ordered,
        "samples": samples,
        "samples_sha256": _samples_sha256(samples, rate),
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


def _wav32_bytes(samples: np.ndarray, rate: int) -> bytes:
    payload = np.asarray(samples, dtype="<f4").tobytes()
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                       b"WAVE", b"fmt ", 16, 3, 1, int(rate), int(rate) * 4, 4, 32,
                       b"data", len(payload)) + payload


# --------------------------------------------------------------------------- marker alignment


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


# --------------------------------------------------------------------------- per-step analysis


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
    try:
        coef, _, _, _ = np.linalg.lstsq(X, seg, rcond=None)
    except np.linalg.LinAlgError:
        coef = np.linalg.pinv(X) @ seg
    pred = X @ coef
    residual = seg - pred
    floor_rms = float(np.sqrt(np.mean(residual * residual)))
    try:
        xtx_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(X.T @ X)
    diag = np.maximum(np.diag(xtx_inv), 0.0)
    idx = {(kind, k): i for i, (kind, k) in enumerate(names)}
    amps: dict[int, float] = {}
    noise_amps: dict[int, float] = {}
    for k in orders:
        ic = idx[("cos", k)]
        is_ = idx[("sin", k)]
        a = math.hypot(float(coef[ic]), float(coef[is_]))
        amps[k] = a
        vc = floor_rms * math.sqrt(float(diag[ic]))
        vs = floor_rms * math.sqrt(float(diag[is_]))
        noise_amps[k] = math.sqrt(0.5 * (vc * vc + vs * vs))
    return {
        "dc": float(coef[idx[("dc", 0)]]) if include_dc else 0.0,
        "orders": orders,
        "amplitudes": amps,
        "noise_amplitudes": noise_amps,
        "residual_rms": floor_rms,
        "n": n,
    }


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


def _analyse_fit(rate: int, p: Mapping[str, Any], seg: np.ndarray, freq: float) -> dict[str, Any]:
    a = p["analysis"]
    try:
        fit = _basis_fit(seg, rate, freq, int(a["max_harmonic_order"]), bool(a["include_dc"]))
    except (ValueError, FloatingPointError):
        return {
            "meta": {"status": "invalid_window", "reason": "segment_too_short_or_singular",
                     "orders": [], "residual_rms": None, "dc": None},
            "fund_amp": None, "floor_rms": None, "floor_db": None, "fund_db": None,
            "fund_noise_amp": 0.0, "fund_snr_db": None, "amps": {}, "noise": {},
        }
    floor_rms = fit["residual_rms"]
    amps = fit["amplitudes"]
    noise = fit["noise_amplitudes"]
    orders = fit["orders"]
    fund_amp = amps.get(1, 0.0)
    fund_db = _db(fund_amp)
    floor_db = _db(floor_rms) if floor_rms > 0.0 else None
    min_f_snr = float(a["min_fundamental_snr_db"])
    abs_floor = float(a["absolute_floor_dbfs"])
    noise1 = noise.get(1, 0.0)
    status = "ok"
    reason = None
    if 1 not in orders:
        status = "missing_fundamental"
        reason = "fundamental_above_fit_nyquist_limit"
    elif fund_amp <= 0.0 or fund_db is None:
        status = "missing_fundamental"
        reason = "zero_fundamental"
    elif fund_db < abs_floor:
        status = "missing_fundamental"
        reason = "fundamental_below_absolute_floor"
    elif floor_rms > 0.0 and noise1 > 0.0 and fund_amp <= noise1 * 10.0 ** (min_f_snr / 20.0):
        status = "floor_limited"
        reason = "fundamental_not_distinguishable_from_residual"
    snr_db = None
    if fund_amp > 0.0 and noise1 > 0.0:
        snr_db = 20.0 * math.log10(fund_amp / noise1)
    return {
        "meta": {"status": status, "reason": reason, "orders": orders,
                 "residual_rms": floor_rms, "dc": fit["dc"]},
        "fund_amp": fund_amp, "floor_rms": floor_rms,
        "floor_db": floor_db, "fund_db": fund_db,
        "fund_noise_amp": noise1, "fund_snr_db": snr_db,
        "amps": amps, "noise": noise,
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
    status = meta["status"]
    reason = meta["reason"]
    a = p["analysis"]
    wc = a["window_check"]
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
            if f1["meta"]["status"] == "ok" and f2["meta"]["status"] == "ok" \
                    and f1["fund_db"] is not None and f2["fund_db"] is not None:
                half1_db = _r(f1["fund_db"], 6)
                half2_db = _r(f2["fund_db"], 6)
                half_delta = _r(abs(f1["fund_db"] - f2["fund_db"]), 6)
                window_valid = bool(half_delta <= float(wc["tolerance_db"]))
            else:
                window_valid = False
    return {
        "status": status, "reason": reason,
        "fundamental_dbfs": (_r(fit["fund_db"], 6) if status == "ok" else None),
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


# --------------------------------------------------------------------------- crossings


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


# --------------------------------------------------------------------------- clip analysis


def _analyse_clip(rate: int, p: Mapping[str, Any], clip: Mapping[str, Any],
                  output: Sequence[float]) -> dict[str, Any]:
    alignment = _validate_alignment(rate, p, clip, output)
    step_segments = [s for s in clip["segments"]
                     if s.get("kind") in ("restart_probe", "sweep")]
    if not alignment["valid"]:
        status = alignment["status"]
        reason = "nonfinite_output" if status == "invalid_output" else status
        return {
            "valid": False, "status": status, "reason": reason,
            "alignment": alignment, "rows": [], "crossings": [],
            "sweep_rows": 0,
        }
    lag = int(alignment["lag_samples"])
    y = np.asarray(output, dtype=np.float64).reshape(-1)
    n_out = len(y)
    rows = []
    any_segment_invalid = False
    for seg in step_segments:
        a = int(seg["measure_start_sample"]) + lag
        b = int(seg["measure_end_sample"]) + lag
        if a < 0 or b > n_out or b - a < 8:
            rows.append({
                "role": seg.get("role", "sweep"),
                "input_peak_dbfs": float(seg["input_peak_dbfs"]),
                "status": "invalid_window", "reason": "aligned_window_out_of_range",
                "measurement_status": "invalid_window",
                "measurement_reason": "aligned_window_out_of_range",
                "fundamental_dbfs": None, "window_valid": False,
            })
            any_segment_invalid = True
            continue
        step = _analyse_step(rate, p, y[a:b], float(clip["frequency_hz"]))
        rows.append({
            "role": seg.get("role", "sweep"),
            "input_peak_dbfs": float(seg["input_peak_dbfs"]),
            "status": step["status"], "reason": step["reason"],
            "measurement_status": step["status"],
            "measurement_reason": step["reason"],
            "fundamental_dbfs": step["fundamental_dbfs"],
            "window_valid": step["window_valid"],
        })
    sweep = [r for r in rows if r["role"] == "sweep"]
    ok_sweep = [r for r in sweep
                if r["status"] == "ok" and r["fundamental_dbfs"] is not None]
    xs = [float(r["input_peak_dbfs"]) for r in ok_sweep]
    ys = [float(r["fundamental_dbfs"]) for r in ok_sweep]
    crossings = _slope_crossings(p, xs, ys) if len(xs) >= 2 else []
    anomalies = [r for r in rows
                 if (r["status"] != "ok"
                     or r["measurement_status"] not in (None, "ok")
                     or r["window_valid"] is False)]
    return {
        "valid": bool(alignment["valid"] and not any_segment_invalid),
        "status": "ok" if not any_segment_invalid else "invalid_window",
        "reason": None if not any_segment_invalid else "aligned_window_out_of_range",
        "alignment": alignment,
        "rows": rows,
        "crossings": crossings,
        "sweep_rows": len(sweep),
        "anomalies": anomalies,
        "ok_sweep_levels": xs,
        "ok_sweep_outputs": ys,
    }


def _decide_observation(freq: int, analysis: Mapping[str, Any],
                        stimulus_sha256: str, cache_key: str | None) -> DriveObservation:
    crossings = list(analysis.get("crossings") or [])
    count = len(crossings)
    if not analysis.get("valid"):
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="invalid",
            reason=str(analysis.get("reason") or analysis.get("status") or "invalid"),
            crossing_count=count, valid=False, cache_hit=False,
            cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    anomalies = list(analysis.get("anomalies") or [])
    sweep_rows = int(analysis.get("sweep_rows", 0))
    if sweep_rows != EXPECTED_SWEEP_LEVELS:
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="invalid",
            reason="incomplete_sweep", crossing_count=count, valid=False,
            cache_hit=False, cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    if anomalies:
        statuses = [r.get("status") for r in anomalies]
        if "floor_limited" in statuses:
            reason = "floor_limited"
        elif "missing_fundamental" in statuses:
            reason = "missing_fundamental"
        elif "invalid_window" in statuses:
            reason = "invalid_window"
        elif any(r.get("window_valid") is False for r in anomalies):
            reason = "window_not_settled"
        else:
            reason = "analysis_invalid_or_incomplete"
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="invalid", reason=reason,
            crossing_count=count, valid=False, cache_hit=False,
            cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    if count == 0:
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="unavailable",
            reason="no_knee_slope_crossing", crossing_count=0, valid=True,
            cache_hit=False, cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    if count > 1:
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="unavailable",
            reason="multiple_knee_slope_crossings", crossing_count=count, valid=True,
            cache_hit=False, cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    crossing = crossings[0]
    reason = None
    if crossing.get("ambiguous") is True:
        reason = "ambiguous_crossing"
    elif crossing.get("reliable") is not True:
        reason = "unreliable_crossing"
    elif crossing.get("direction") != "down":
        reason = "non_down_crossing"
    if reason is not None:
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="unavailable",
            reason=reason, crossing_count=count, valid=True,
            cache_hit=False, cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    knee = _r(crossing.get("crossing_level_dbfs"), 6)
    if knee is None or not math.isfinite(knee):
        return DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="invalid",
            reason="nonfinite_crossing", crossing_count=count, valid=False,
            cache_hit=False, cache_key=cache_key, stimulus_sha256=stimulus_sha256)
    return DriveObservation(
        frequency_hz=freq, knee_dbfs=float(knee), status="ok", reason=None,
        crossing_count=count, valid=True, cache_hit=False,
        cache_key=cache_key, stimulus_sha256=stimulus_sha256)


# --------------------------------------------------------------------------- native WAV reader


class _WavError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _read_native_wav(path: Path, *, expected_rate: int,
                     expected_frames: int | None = None) -> np.ndarray:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise _WavError("output_unreadable") from exc
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise _WavError("wav_invalid")
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(raw):
        chunk_id = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        start = pos + 8
        end = start + size
        if end > len(raw):
            raise _WavError("wav_invalid")
        if chunk_id == b"fmt ":
            if fmt is not None or size < 16:
                raise _WavError("wav_invalid")
            fmt = raw[start:end]
        elif chunk_id == b"data":
            if data is not None:
                raise _WavError("wav_invalid")
            data = raw[start:end]
        pos = end + (size & 1)
    if fmt is None or data is None:
        raise _WavError("wav_invalid")
    format_tag, channels, rate, byte_rate, block_align, bits = struct.unpack(
        "<HHIIHH", fmt[:16])
    if format_tag != 3 or bits != 32:
        raise _WavError("wav_format_invalid")
    if channels != 1:
        raise _WavError("channel_count_not_mono")
    if rate != int(expected_rate):
        raise _WavError("rate_mismatch")
    if block_align != 4 or byte_rate != int(expected_rate) * 4:
        raise _WavError("wav_header_invalid")
    if len(data) % block_align != 0:
        raise _WavError("wav_data_invalid")
    frames = len(data) // block_align
    if expected_frames is not None and frames != int(expected_frames):
        raise _WavError("frame_count_mismatch")
    y = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.all(np.isfinite(y)):
        raise _WavError("nonfinite_output")
    return y


# --------------------------------------------------------------------------- cache


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str | None:
    try:
        return _sha256_bytes(Path(path).read_bytes())
    except OSError:
        return None


def _cache_key(identity: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(identity), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_identity(*, protocol: Mapping[str, Any], protocol_sha256: str,
                    model_sha256: str, renderer_sha256: str, stimulus_sha256: str,
                    frequency_hz: int, nam_rate: int) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA,
        "protocol_version": str(protocol["schema"]),
        "protocol_sha256": protocol_sha256,
        "model_sha256": model_sha256,
        "renderer_sha256": renderer_sha256,
        "stimulus_sha256": stimulus_sha256,
        "frequency_hz": int(frequency_hz),
        "nam_rate": int(nam_rate),
    }


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"nonfinite JSON constant {value!r}")


def _load_cache(path: Path, key: str, identity: Mapping[str, Any],
                frequency_hz: int, stimulus_sha256: str) -> DriveObservation | None:
    try:
        raw = path.read_text(encoding="utf-8")
        entry = json.loads(raw, parse_constant=_reject_json_constant)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(entry, dict):
        return None
    if entry.get("schema") != CACHE_SCHEMA or entry.get("cache_key") != key:
        return None
    if entry.get("identity") != dict(identity):
        return None
    obs = entry.get("observation")
    if not isinstance(obs, dict):
        return None
    freq = obs.get("frequency_hz")
    status = obs.get("status")
    reason = obs.get("reason")
    knee = obs.get("knee_dbfs")
    crossing_count = obs.get("crossing_count")
    valid = obs.get("valid")
    if isinstance(freq, bool) or not isinstance(freq, int) or freq != int(frequency_hz):
        return None
    if status not in ("ok", "unavailable") or valid is not True:
        return None
    if isinstance(crossing_count, bool) or not isinstance(crossing_count, int) or crossing_count < 0:
        return None
    if reason is not None and not isinstance(reason, str):
        return None
    if status == "ok":
        if (isinstance(knee, bool) or not isinstance(knee, (int, float))
                or not math.isfinite(float(knee)) or crossing_count != 1 or reason is not None):
            return None
    else:
        if knee is not None or not reason:
            return None
    return DriveObservation(
        frequency_hz=freq, knee_dbfs=None if knee is None else float(knee),
        status=status, reason=reason, crossing_count=crossing_count, valid=True,
        cache_hit=True, cache_key=key, stimulus_sha256=stimulus_sha256)


def _publish_cache(cache_root: Path, key: str, identity: Mapping[str, Any],
                   obs: DriveObservation) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    entry = {
        "schema": CACHE_SCHEMA,
        "cache_key": key,
        "identity": dict(identity),
        "observation": {
            "frequency_hz": int(obs.frequency_hz),
            "knee_dbfs": obs.knee_dbfs,
            "status": obs.status,
            "reason": obs.reason,
            "crossing_count": int(obs.crossing_count),
            "valid": bool(obs.valid),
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
        os.replace(tmp_name, cache_root / f"{key}.json")
        tmp_name = None
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)


# --------------------------------------------------------------------------- acquisition


def _unsupported_result(protocol: Mapping[str, Any], protocol_sha256: str,
                        nam_rate: Any) -> DriveMeasurements:
    obs = tuple(DriveObservation(
        frequency_hz=freq, knee_dbfs=None, status="unsupported",
        reason="unsupported_native_rate", crossing_count=0, valid=False,
        cache_hit=False, cache_key=None, stimulus_sha256=None)
        for freq in ANCHOR_FREQUENCIES_HZ)
    return DriveMeasurements(
        nam_rate=nam_rate, observations=obs,
        knees_dbfs={o.frequency_hz: None for o in obs},
        valid=False, status="unsupported", reason="unsupported_native_rate",
        protocol_version=str(protocol["schema"]), protocol_sha256=protocol_sha256,
        model_sha256=None, renderer_sha256=None,
        cache_identities={}, cache_keys={}, cache_hits={}, cache_hit=False)


def _error_observation(freq: int, reason: str, stimulus_sha256: str,
                       cache_key: str | None, *, status: str = "error") -> DriveObservation:
    return DriveObservation(
        frequency_hz=freq, knee_dbfs=None, status=status, reason=reason,
        crossing_count=0, valid=False, cache_hit=False,
        cache_key=cache_key, stimulus_sha256=stimulus_sha256)


def _measure_frequency(*, model: Path, core: Path, protocol: Mapping[str, Any],
                       clip: Mapping[str, Any], freq: int,
                       identity: Mapping[str, Any], cache_key: str,
                       cache_root: Path) -> DriveObservation:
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
                proc = subprocess.run(
                    [str(core), str(model), str(src), str(out)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            except OSError:
                return _error_observation(freq, "renderer_failed", stimulus_sha, cache_key)
            if proc.returncode != 0:
                return _error_observation(freq, "render_failed", stimulus_sha, cache_key)
            if not out.is_file():
                return _error_observation(freq, "output_missing", stimulus_sha, cache_key,
                                          status="invalid")
            try:
                y = _read_native_wav(out, expected_rate=NATIVE_RATE_HZ,
                                     expected_frames=len(clip["samples"]))
            except _WavError as exc:
                return _error_observation(freq, exc.reason, stimulus_sha, cache_key,
                                          status="invalid")
    except OSError:
        return _error_observation(freq, "work_io_failed", stimulus_sha, cache_key)

    try:
        analysis = _analyse_clip(NATIVE_RATE_HZ, protocol, clip, y)
        return _decide_observation(freq, analysis, stimulus_sha, cache_key)
    except Exception:
        return _error_observation(freq, "analysis_failed", stimulus_sha, cache_key)


def measure_drive_knees(nam, *, nam_rate: int, work, nam_core=None) -> DriveMeasurements:
    """Measure the three 48 kHz NAM source knees at 440/880/1760 Hz.

    The function returns a frozen :class:`DriveMeasurements` record. Unsupported
    native rates return an explicit ``status="unsupported"`` result before any
    rendering, digesting or cache writes. Cache entries live only under
    ``work/drive_knees`` and are reused only when the complete identity matches.
    """
    protocol = _validate_protocol(PROTOCOL)
    protocol_sha256 = _protocol_digest(protocol)
    if isinstance(nam_rate, bool) or not isinstance(nam_rate, int) or nam_rate != NATIVE_RATE_HZ:
        return _unsupported_result(protocol, protocol_sha256, nam_rate)

    model = Path(nam)
    model_sha = _file_sha256(model)
    renderer = Path(_measurements.DEFAULT_NAM_CORE if nam_core is None else nam_core)
    renderer_sha = _measurements.renderer_identity(renderer)

    if model_sha is None:
        obs = tuple(DriveObservation(
            frequency_hz=freq, knee_dbfs=None, status="error", reason="model_unreadable",
            crossing_count=0, valid=False, cache_hit=False, cache_key=None,
            stimulus_sha256=None) for freq in ANCHOR_FREQUENCIES_HZ)
        return DriveMeasurements(
            nam_rate=nam_rate, observations=obs,
            knees_dbfs={o.frequency_hz: None for o in obs},
            valid=False, status="error", reason="model_unreadable",
            protocol_version=str(protocol["schema"]), protocol_sha256=protocol_sha256,
            model_sha256=None, renderer_sha256=renderer_sha,
            cache_identities={}, cache_keys={}, cache_hits={}, cache_hit=False)

    work_path = Path(work)
    cache_root = work_path / CACHE_DIRNAME
    observations: list[DriveObservation] = []
    cache_identities: dict[int, dict[str, Any]] = {}
    cache_keys: dict[int, str] = {}
    cache_hits: dict[int, bool] = {}

    for freq in ANCHOR_FREQUENCIES_HZ:
        clip = _generate_clip(NATIVE_RATE_HZ, protocol, float(freq))
        stimulus_sha = _sha256_bytes(_wav32_bytes(clip["samples"], NATIVE_RATE_HZ))
        identity = _cache_identity(
            protocol=protocol, protocol_sha256=protocol_sha256,
            model_sha256=model_sha, renderer_sha256=renderer_sha,
            stimulus_sha256=stimulus_sha, frequency_hz=freq, nam_rate=nam_rate)
        key = _cache_key(identity)
        cache_identities[freq] = identity
        cache_keys[freq] = key
        cache_path = cache_root / f"{key}.json"
        cached = None
        if cache_root.is_dir():
            cached = _load_cache(cache_path, key, identity, freq, stimulus_sha)
        if cached is not None:
            observations.append(cached)
            cache_hits[freq] = True
            continue
        cache_hits[freq] = False
        obs = _measure_frequency(
            model=model, core=renderer, protocol=protocol, clip=clip,
            freq=freq, identity=identity, cache_key=key, cache_root=cache_root)
        observations.append(obs)
        if obs.valid and obs.status in ("ok", "unavailable"):
            with contextlib.suppress(OSError):
                _publish_cache(cache_root, key, identity, obs)

    observations_tuple = tuple(observations)
    knees = {o.frequency_hz: o.knee_dbfs for o in observations_tuple}
    valid = all(o.valid for o in observations_tuple)
    if valid:
        if all(o.status == "ok" for o in observations_tuple):
            status, reason = "ok", None
        else:
            status = "unavailable"
            reason = next((o.reason for o in observations_tuple if o.status != "ok"), None)
    elif all(o.status == "unsupported" for o in observations_tuple):
        status, reason = "unsupported", "unsupported_native_rate"
    elif any(o.status == "error" for o in observations_tuple):
        status = "error"
        reason = next((o.reason for o in observations_tuple if o.status == "error"), None)
    else:
        status = "invalid"
        reason = next((o.reason for o in observations_tuple if not o.valid), None)
    return DriveMeasurements(
        nam_rate=nam_rate, observations=observations_tuple, knees_dbfs=knees,
        valid=valid, status=status, reason=reason,
        protocol_version=str(protocol["schema"]), protocol_sha256=protocol_sha256,
        model_sha256=model_sha, renderer_sha256=renderer_sha,
        cache_identities=cache_identities, cache_keys=cache_keys,
        cache_hits=cache_hits, cache_hit=all(cache_hits.values()) if cache_hits else False)


__all__ = [
    "ANCHOR_FREQUENCIES_HZ", "NATIVE_RATE_HZ", "PROTOCOL_VERSION", "PROTOCOL",
    "PROTOCOL_SHA256", "CACHE_SCHEMA", "CACHE_DIRNAME", "DriveObservation",
    "DriveMeasurements", "measure_drive_knees",
]
