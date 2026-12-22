#!/usr/bin/env python3
"""Measure the 48 kHz NAM at the forty dense KRIG bin frequencies (task 72B).

This module is the acquisition side of the dense-drive path.  It is
self-contained apart from the public :mod:`nam2krig.dense_types` contract, the
renderer identity helper in :mod:`nam2krig.measurements` and bit-compatible
helpers reused from :mod:`nam2krig.drive_measurement` (the legacy v1 module is
not modified).  It performs no work on import and makes no Gain/EQ policy
decisions.  It never renders KRIG and never imports the private research tree.

The frozen protocol is the 69A pilot protocol (``69a-probe-protocol/1``,
extension ``69a-probe/1.1``, SHA-256
``e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507``):
exact-frequency 48-step ascending sweeps at the exact KRIG grid frequencies
``f[k] = k * 44100 / 512`` Hz (k=2..41), conditioning, one -90 dBFS restart
probe, guarded 1 kHz markers, exact-Hz DC+harmonic least squares, conditioning
and alias diagnostics, half-window steadiness, and ordered slope crossings.

Each bin is one independent acquisition (phase 0, direction asc, repeat 0,
single chunk) and is cached under ``work/dense_knees`` keyed by a digest over
model content, renderer binary, protocol, rate, exact stimulus WAV bytes and
acquisition identity.  Complete entries are verified and published atomically;
corrupt/partial entries are misses and are invalidated before repair.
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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import measurements as _measurements
from . import drive_measurement as _v1
from .dense_types import (
    BINARY_RATE_HZ,
    KNEE_BINS,
    NAM_RATE_HZ,
    DenseMeasurement,
    KneePoint,
)

NATIVE_RATE_HZ = NAM_RATE_HZ
KNEE_HZ: dict[int, float] = {
    k: float(k * BINARY_RATE_HZ / 512.0) for k in KNEE_BINS
}
MODULE_VERSION = "72b-dense-measurement/1.0"
PROTOCOL_VERSION = "69a-probe-protocol/1"
CACHE_SCHEMA = "nam2krig-dense-knee-cache/1"
CACHE_DIRNAME = "dense_knees"
EXPECTED_SWEEP_LEVELS = 48

# Bit-compatible helpers reused from the legacy v1 module (never modified).
_require_number = _v1._require_number
_samples = _v1._samples
_step_timing = _v1._step_timing
_conditioning_samples = _v1._conditioning_samples
_marker_template = _v1._marker_template
_ordered_levels = _v1._ordered_levels
_db = _v1._db
_r = _v1._r
_validate_alignment = _v1._validate_alignment
_find_crossings = _v1._find_crossings
_slope_crossings = _v1._slope_crossings

# Exact frozen 69A pilot protocol mapping (same key order as probe.py).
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

# Compatibility aliases for callers that name the dense protocol specifically.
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


# --------------------------------------------------------------------------- protocol / geometry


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


# --------------------------------------------------------------------------- analysis helpers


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


# --------------------------------------------------------------------------- cache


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


# --------------------------------------------------------------------------- acquisition


def _run_render_process(core: Path, model: Path, src: Path, out: Path):
    return subprocess.run(
        [str(core), str(model), str(src), str(out)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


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
                y = _v1._read_native_wav(out, expected_rate=NATIVE_RATE_HZ,
                                         expected_frames=len(clip["samples"]))
            except _v1._WavError as exc:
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

    for k in KNEE_BINS:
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
        cache_keys[str(k)] = key
        entries[str(k)] = {
            "k": int(k), "frequency_hz": hz, "cache_key": key,
            "identity": identity, "cache_hit": False,
        }
        cache_path = cache_root / f"{key}.json"
        cached = None
        if cache_root.is_dir() and cache_path.exists():
            cached = _load_cache(cache_path, key, identity, k, stimulus_sha)
        if cached is not None:
            obs = replace(cached, cache_hit=True)
            observations.append(obs)
            cache_hits[str(k)] = True
            entries[str(k)]["cache_hit"] = True
            continue
        # Invalid/partial entries are invalidated before any repair attempt.
        if cache_path.exists():
            with contextlib.suppress(OSError):
                cache_path.unlink()
        cache_hits[str(k)] = False
        obs = _measure_frequency(
            model=model, core=core, protocol=protocol, clip=clip, k=k,
            identity=identity, cache_key=key, cache_root=cache_root)
        observations.append(obs)
        if obs.valid and obs.status in ("ok", "unavailable"):
            with contextlib.suppress(OSError):
                _publish_cache(cache_root, key, identity, obs)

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
