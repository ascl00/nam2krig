"""Fixture-free tests for `src/nam2krig/measure/compression.py` (task 72B).

Uses synthetic clips, a temporary fake renderer and temporary cache dirs only.
No fixture models, ignored research files or real NAM renders are required.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
import sys
import tempfile
import unittest
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from nam2krig.measure import compression as dm
from nam2krig.dense_types import DenseMeasurement, KneePoint

FAKE_RENDERER = r'''#!__PYTHON__
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np


def read_wav(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE"
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    return np.frombuffer(data, dtype="<f4").astype(np.float64)


def write_wav(path, y, rate=48000, channels=1):
    arr = np.asarray(y, dtype="<f4")
    if channels > 1:
        arr = np.repeat(arr[:, None], channels, axis=1).reshape(-1)
    payload = arr.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(payload), b"WAVE", b"fmt ", 16, 3, channels,
        rate, rate * 4 * channels, 4 * channels, 32, b"data", len(payload),
    )
    Path(path).write_bytes(header + payload)


model_text = Path(sys.argv[1]).read_text().strip()
try:
    cfg = json.loads(model_text)
    if not isinstance(cfg, dict):
        cfg = {"mode": str(cfg)}
except Exception:
    cfg = {"mode": model_text}
mode = cfg.get("mode", "linear")

log = os.environ.get("FAKE_RENDERER_LOG")
if log:
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(mode + "\n")

delay = float(cfg.get("delay", 0.0))
if delay > 0:
    time.sleep(delay)

if mode == "fail":
    sys.stderr.write("fake renderer failure\n")
    sys.exit(3)
if mode == "missing":
    sys.exit(0)

x = read_wav(sys.argv[2])
if mode == "linear":
    y = x.copy()
elif mode == "sat3":
    y = np.tanh(3.0 * x) / 3.0
elif mode == "zero":
    y = np.zeros_like(x)
elif mode == "nan":
    y = x.copy()
    y[100:110] = np.nan
elif mode == "stereo":
    write_wav(sys.argv[3], x, channels=2)
    sys.exit(0)
elif mode == "rate44100":
    write_wav(sys.argv[3], x, rate=44100)
    sys.exit(0)
elif mode == "short":
    write_wav(sys.argv[3], x[:-1000])
    sys.exit(0)
elif mode == "corrupt":
    Path(sys.argv[3]).write_bytes(b"not a wav file")
    sys.exit(0)
elif mode == "tailzero":
    y = x.copy()
    y[-4320:] = 0.0
elif mode == "shift":
    y = np.concatenate([np.zeros(37), x[:-37]])
elif mode == "drift":
    y = x.copy()
    m = 1920
    start = 2400
    template = x[start:start + m].copy()
    y[start:start + m] = 0.0
    y[start + 300:start + 300 + m] = template
else:
    raise SystemExit("unknown fake mode " + str(mode))

write_wav(sys.argv[3], y)
'''


def _write_fake_renderer(path: Path, body: str | None = None) -> Path:
    text = FAKE_RENDERER.replace("__PYTHON__", sys.executable) if body is None else body
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _model(path: Path, mode: str, **extra) -> Path:
    path.write_text(json.dumps({"mode": mode, **extra}), encoding="utf-8")
    return path


def _log_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _known_curve_output(clip: dict, out_db_fn) -> np.ndarray:
    y = np.asarray(clip["samples"], dtype=np.float64).copy()
    for seg in clip["segments"]:
        if seg.get("kind") not in ("restart_probe", "sweep"):
            continue
        lvl = float(seg["input_peak_dbfs"])
        out_db = float(out_db_fn(lvl))
        scale = 10.0 ** ((out_db - lvl) / 20.0)
        a = int(seg["segment_start_sample"])
        b = int(seg["segment_end_sample"])
        y[a:b] *= scale
    return y


def _known_out(level: float) -> float:
    if level <= -46.0:
        return level + 10.0
    return -36.0 + 0.25 * (level + 46.0)


def _subset_bins(*bins: int):
    return mock.patch.object(dm, "KNEE_BINS", tuple(bins))


class ProtocolAndClipTest(unittest.TestCase):
    def test_frozen_protocol_constants_and_digest(self):
        self.assertEqual(dm.PROTOCOL_VERSION, "69a-probe-protocol/1")
        self.assertEqual(dm.PROTOCOL_SHA256,
                         "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507")
        p = dm._validate_protocol(dm.PROTOCOL)
        self.assertEqual(p["levels_dbfs"], [float(v) for v in range(-100, -4, 2)])
        self.assertEqual(len(p["levels_dbfs"]), 48)
        self.assertEqual(p["timing"]["settle_cycles"], 10)
        self.assertEqual(p["timing"]["measure_cycles"], 20)
        self.assertEqual(p["conditioning"]["level_dbfs"], -20.0)
        self.assertEqual(p["conditioning"]["cycles"], 20)
        self.assertEqual(p["chunking"]["restart_probe_levels_dbfs"], [-90.0])
        self.assertEqual(p["analysis"]["slope_threshold"], 0.5)
        self.assertEqual(p["analysis"]["crossing_equality_tolerance"], 1e-9)
        self.assertEqual(p["analysis"]["window_check"],
                         {"enabled": True, "tolerance_db": 1.0})
        self.assertEqual(p["extension"]["phase_radians"], 0.0)
        self.assertEqual(p["extension"]["validated_bandwidth_hz"],
                         {"44100": None, "48000": None})
        self.assertEqual(len(dm.KNEE_BINS), 40)
        self.assertEqual(dm.KNEE_BINS, tuple(range(2, 42)))
        self.assertEqual(dm.KNEE_HZ[2], 2 * 44100 / 512.0)
        self.assertEqual(dm.KNEE_HZ[2], 172.265625)
        self.assertEqual(dm.KNEE_HZ[41], 41 * 44100 / 512.0)
        self.assertEqual(dm.KNEE_HZ[41], 3531.4453125)

    def test_clip_geometry_phase_and_wav_bytes_are_deterministic(self):
        p = dm._validate_protocol(dm.PROTOCOL)
        hz = dm.KNEE_HZ[2]
        clip = dm._generate_clip(dm.NATIVE_RATE_HZ, p, hz)
        self.assertEqual(clip["rate_hz"], 48000)
        self.assertEqual(clip["frequency_hz"], hz)
        self.assertEqual(clip["direction"], "asc")
        self.assertEqual(clip["repeat"], 0)
        self.assertEqual(clip["chunk"], 0)
        self.assertEqual(clip["phase_radians"], 0.0)
        self.assertEqual(clip["levels_dbfs"], p["levels_dbfs"])
        steps = [s for s in clip["segments"] if s["role"] in ("restart_probe", "sweep")]
        self.assertEqual(len(steps), 49)
        self.assertEqual(sum(1 for s in steps if s["role"] == "sweep"), 48)
        self.assertEqual(steps[0]["input_peak_dbfs"], -90.0)
        self.assertEqual(clip["markers"]["start"]["start_sample"], 2400)
        self.assertEqual(len(clip["marker_template"]), 1920)
        # Float64 phase-continuous exact-frequency carrier (spot-check one window).
        seg = [s for s in clip["segments"] if s["kind"] == "sweep"][0]
        a = int(seg["measure_start_sample"])
        b = int(seg["measure_end_sample"])
        active_start = int(clip["layout"]["active_start_sample"])
        t = (np.arange(a, b, dtype=np.float64) - active_start) / 48000.0
        expected_tail = 10.0 ** (float(seg["input_peak_dbfs"]) / 20.0) * np.abs(
            np.sin(2 * np.pi * hz * t))
        self.assertTrue(np.allclose(np.abs(clip["samples"][a:b]), expected_tail,
                                    rtol=0.0, atol=2e-9))
        # Archived 69A float32 WAV layout: fmt size 18 + cbSize 0, fact frames, data.
        raw = dm._wav32_bytes(clip["samples"], 48000)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), clip["samples_sha256"])
        self.assertEqual(raw[:4], b"RIFF")
        fmt_size = struct.unpack("<I", raw[16:20])[0]
        self.assertEqual(fmt_size, 18)
        tag, channels, rate, byte_rate, align, bits, cb = struct.unpack(
            "<HHIIHHH", raw[20:38])
        self.assertEqual((tag, channels, rate, byte_rate, align, bits, cb),
                         (3, 1, 48000, 192000, 4, 32, 0))
        self.assertEqual(raw[38:42], b"fact")
        self.assertEqual(struct.unpack("<I", raw[42:46])[0], 4)
        frames = struct.unpack("<I", raw[46:50])[0]
        self.assertEqual(frames, len(clip["samples"]))
        self.assertEqual(raw[50:54], b"data")
        self.assertEqual(struct.unpack("<I", raw[54:58])[0], frames * 4)

    def test_all_dense_bins_are_single_chunk_and_frequencies_are_not_rounded(self):
        p = dm._validate_protocol(dm.PROTOCOL)
        for k in dm.KNEE_BINS:
            hz = dm.KNEE_HZ[k]
            self.assertEqual(hz, k * 44100 / 512.0)
            self.assertEqual(dm._plan_chunk_count(48000, p, hz), 1)
        # Distinct bins never collapse to one rounded integer frequency.
        self.assertNotEqual(dm.KNEE_HZ[2], dm.KNEE_HZ[3])
        self.assertNotEqual(int(round(dm.KNEE_HZ[2])), dm.KNEE_HZ[2])


class SyntheticAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = dm._validate_protocol(dm.PROTOCOL)
        cls.k = 2
        cls.clip = dm._generate_clip(48000, cls.p, dm.KNEE_HZ[cls.k])

    def _decide(self, y, clip=None, k=None):
        clip = self.clip if clip is None else clip
        k = self.k if k is None else k
        analysis = dm._analyse_clip(48000, self.p, clip, y)
        return analysis, dm._decide_observation(
            k, analysis, clip["samples_sha256"], "key")

    def test_known_knee_exact_interpolation_and_decision(self):
        y = _known_curve_output(self.clip, _known_out)
        analysis, obs = self._decide(y)
        self.assertTrue(analysis["valid"])
        self.assertTrue(analysis["alignment"]["valid"])
        self.assertEqual(len(analysis["rows"]), 49)
        self.assertEqual(analysis["sweep_rows"], 48)
        self.assertEqual(analysis["anomalies"], [])
        self.assertEqual(obs.status, "ok")
        self.assertIsNone(obs.reason)
        self.assertTrue(obs.valid)
        self.assertEqual(obs.crossing_count, 1)
        self.assertEqual(obs.knee_dbfs, -45.666667)
        self.assertEqual(obs.hz, dm.KNEE_HZ[2])
        self.assertEqual(obs.quality_flags, ())

    def test_saturating_renderer_produces_one_ok_knee(self):
        x = self.clip["samples"]
        y = np.tanh(3.0 * x) / 3.0
        _analysis, obs = self._decide(y)
        self.assertEqual(obs.status, "ok")
        self.assertTrue(obs.valid)
        self.assertIsNotNone(obs.knee_dbfs)
        self.assertEqual(obs.crossing_count, 1)

    def test_multiple_crossings_are_preserved_not_collapsed(self):
        levels = self.p["levels_dbfs"]
        out = [levels[0] + 10.0]
        for i in range(len(levels) - 1):
            lvl = levels[i]
            if lvl < -60.0:
                slope = 1.0
            elif lvl < -40.0:
                slope = 0.2
            elif lvl < -20.0:
                slope = 0.8
            else:
                slope = 0.2
            out.append(out[-1] + slope * (levels[i + 1] - levels[i]))

        def lookup(lvl):
            return out[levels.index(lvl)]

        y = _known_curve_output(self.clip, lookup)
        analysis, obs = self._decide(y)
        self.assertEqual(obs.status, "unavailable")
        self.assertEqual(obs.reason, "multiple_knee_slope_crossings")
        self.assertTrue(obs.valid)
        self.assertIsNone(obs.knee_dbfs)
        self.assertEqual(obs.crossing_count, 3)
        directions = [c["direction"] for c in analysis["crossings"]]
        self.assertEqual(directions, ["down", "up", "down"])

    def test_missing_crossing_is_none_not_zero(self):
        y = _known_curve_output(self.clip, lambda lvl: lvl)
        _analysis, obs = self._decide(y)
        self.assertEqual(obs.status, "unavailable")
        self.assertEqual(obs.reason, "no_knee_slope_crossing")
        self.assertTrue(obs.valid)
        self.assertIsNone(obs.knee_dbfs)
        self.assertEqual(obs.crossing_count, 0)

    def test_valid_zero_is_separate_from_skipped_or_missing(self):
        crossings = dm._find_crossings(
            self.p, [-2.0, 2.0], [1.0, 0.0], 0.5,
            metric="slope_db_per_db", threshold_unit="db_per_db")
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0]["crossing_level_dbfs"], 0.0)
        self.assertEqual(crossings[0]["direction"], "down")
        obs = dm._decide_observation(
            self.k, {"valid": True, "crossings": crossings, "anomalies": [],
                     "sweep_rows": 48, "alignment": {"valid": True}},
            "stim", "key")
        self.assertEqual(obs.status, "ok")
        self.assertTrue(obs.valid)
        self.assertEqual(obs.knee_dbfs, 0.0)
        self.assertIsNotNone(obs.knee_dbfs)
        point = KneePoint(k=obs.k, hz=obs.hz, status=obs.status,
                          knee_dbfs=obs.knee_dbfs, reason=obs.reason,
                          quality_flags=obs.quality_flags,
                          stimulus_digest=obs.stimulus_sha256)
        self.assertEqual(point.knee_dbfs, 0.0)
        self.assertEqual(point.status, "ok")
        missing = dm._decide_observation(
            self.k, {"valid": True, "crossings": [], "anomalies": [],
                     "sweep_rows": 48, "alignment": {"valid": True}},
            "stim", "key")
        self.assertIsNone(missing.knee_dbfs)
        self.assertEqual(missing.status, "unavailable")
        self.assertEqual(missing.reason, "no_knee_slope_crossing")

    def test_plateau_ambiguous_upward_and_unreliable_handling(self):
        crossings = dm._find_crossings(self.p, [-10, -8, -6, -4],
                                       [1.0, 0.5, 0.5, 0.25], 0.5)
        self.assertEqual(len(crossings), 1)
        c = crossings[0]
        self.assertTrue(c["plateau"])
        self.assertTrue(c["ambiguous"])
        self.assertFalse(c["reliable"])
        self.assertIsNone(c["crossing_level_dbfs"])
        obs = dm._decide_observation(
            self.k, {"valid": True, "crossings": crossings, "anomalies": [],
                     "sweep_rows": 48, "alignment": {"valid": True}}, "stim", "key")
        self.assertEqual(obs.status, "unavailable")
        self.assertEqual(obs.reason, "ambiguous_crossing")
        self.assertIsNone(obs.knee_dbfs)
        upward = dm._slope_crossings(
            self.p, [-10.0, -8.0, -6.0, -4.0], [-10.0, -9.5, -7.5, -5.5])
        self.assertEqual(len(upward), 1)
        self.assertEqual(upward[0]["direction"], "up")
        obs_up = dm._decide_observation(
            self.k, {"valid": True, "crossings": upward, "anomalies": [],
                     "sweep_rows": 48, "alignment": {"valid": True}}, "stim", "key")
        self.assertEqual(obs_up.status, "unavailable")
        self.assertEqual(obs_up.reason, "non_down_crossing")
        unreliable = [{"crossing_level_dbfs": -12.0, "direction": "down",
                       "reliable": False, "ambiguous": False}]
        obs_bad = dm._decide_observation(
            self.k, {"valid": True, "crossings": unreliable, "anomalies": [],
                     "sweep_rows": 48, "alignment": {"valid": True}}, "stim", "key")
        self.assertEqual(obs_bad.reason, "unreliable_crossing")
        self.assertIsNone(obs_bad.knee_dbfs)

    def test_silence_floor_limited_unsettled_and_fullscale(self):
        full_silence = np.zeros_like(self.clip["samples"])
        _a, obs = self._decide(full_silence)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "missing_start_marker")
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.knee_dbfs)

        active_silence = np.asarray(self.clip["samples"], dtype=float).copy()
        a0 = self.clip["layout"]["active_start_sample"]
        a1 = self.clip["layout"]["active_end_sample"]
        active_silence[a0:a1] = self.clip["samples"][a0:a1] * 1e-5
        _a, obs = self._decide(active_silence)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "missing_fundamental")
        self.assertIsNone(obs.knee_dbfs)

        rng = np.random.default_rng(1234)
        floor = np.asarray(self.clip["samples"], dtype=float).copy()
        floor[a0:a1] = rng.normal(0.0, 1e-4, a1 - a0)
        _a, obs = self._decide(floor)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "floor_limited")
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.knee_dbfs)

        unsettled = _known_curve_output(self.clip, _known_out)
        sweep = [s for s in self.clip["segments"] if s["kind"] == "sweep"]
        seg = sweep[10]
        ma = int(seg["measure_start_sample"])
        mb = int(seg["measure_end_sample"])
        half = (mb - ma) // 2
        unsettled[ma + half:mb] = 0.0
        _a, obs = self._decide(unsettled)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "window_not_settled")
        self.assertIsNone(obs.knee_dbfs)

        loud = _known_curve_output(self.clip, _known_out)
        loud *= 100.0
        _a, obs = self._decide(loud)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "peak_at_or_over_fullscale")

    def test_restart_probe_half_window_warning_does_not_invalidate_knee(self):
        y = _known_curve_output(self.clip, _known_out)
        probe = next(s for s in self.clip["segments"]
                     if s["kind"] == "restart_probe")
        ma = int(probe["measure_start_sample"])
        mb = int(probe["measure_end_sample"])
        half = (mb - ma) // 2
        y[ma + half:mb] = 0.0
        _analysis, obs = self._decide(y)
        self.assertEqual(obs.status, "ok")
        self.assertTrue(obs.valid)
        self.assertEqual(obs.knee_dbfs, -45.666667)
        self.assertTrue(any(flag.startswith("restart_probe_window_not_settled:")
                            for flag in obs.quality_flags))

    def test_marker_offset_truncation_drift_nonfinite_stationary(self):
        y = _known_curve_output(self.clip, _known_out)
        offset = 37
        y_shift = np.concatenate([np.zeros(offset), y[:-offset]])
        analysis, obs = self._decide(y_shift)
        self.assertTrue(analysis["alignment"]["valid"])
        self.assertEqual(analysis["alignment"]["lag_samples"], offset)
        self.assertEqual(obs.status, "ok")
        self.assertEqual(obs.knee_dbfs, -45.666667)

        truncated = y[:-4000]
        analysis, obs = self._decide(truncated)
        self.assertFalse(analysis["alignment"]["valid"])
        self.assertEqual(analysis["alignment"]["status"], "truncated_output")
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "truncated_output")

        nan_y = y.copy()
        nan_y[5000] = np.nan
        _analysis, obs = self._decide(nan_y)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "invalid_output")

        drift_y = y.copy()
        start = self.clip["markers"]["start"]["start_sample"]
        m_n = len(self.clip["marker_template"])
        drift_y[start:start + m_n] = 0.0
        drift_y[start + 300:start + 300 + m_n] = self.clip["marker_template"]
        analysis, obs = self._decide(drift_y)
        self.assertEqual(analysis["alignment"]["status"], "marker_drift_exceeded")
        self.assertEqual(obs.reason, "marker_drift_exceeded")

        stationary_y = y.copy()
        sweep = [s for s in self.clip["segments"] if s["kind"] == "sweep"]
        source = sweep[-3]
        a = int(source["measure_start_sample"])
        b = int(source["measure_end_sample"])
        frozen = stationary_y[a:b].copy()
        for seg in sweep[-2:]:
            stationary_y[int(seg["measure_start_sample"]):
                         int(seg["measure_end_sample"])] = frozen
        analysis, obs = self._decide(stationary_y)
        self.assertEqual(analysis["alignment"]["status"], "stationary_tail")
        self.assertEqual(obs.reason, "stationary_tail")

    def test_conditioning_alias_and_frequency_support_refusals(self):
        p2 = dm._validate_protocol(dm.PROTOCOL)
        p2 = json.loads(json.dumps(p2))
        p2["extension"]["conditioning"]["max_condition_number"] = 1.0
        timing = dm._step_timing(48000, p2, 440.0)
        n = int(timing["measure_samples"])
        t = np.arange(n, dtype=np.float64) / 48000.0
        step = 0.1 * np.sin(2 * math.pi * 440.0 * t)
        s = dm._analyse_step(48000, p2, step, 440.0)
        self.assertEqual(s["status"], "ill_conditioned_fit")

        p3 = json.loads(json.dumps(dm._validate_protocol(dm.PROTOCOL)))
        p3["extension"]["validated_bandwidth_hz"]["48000"] = 1000.0
        sup = dm.frequency_support(48000, 2000.0, p3)
        self.assertFalse(sup["supported"])
        self.assertTrue(any("frequency_above_validated_bandwidth" in r
                            for r in sup["reasons"]))
        self.assertTrue(dm.frequency_support(48000, dm.KNEE_HZ[41], dm.PROTOCOL)["supported"])

        # 11025 Hz at 44.1 kHz has its 3rd harmonic alias onto the fundamental.
        s_bad = dm._analyse_step(44100, dm.PROTOCOL, _synthetic_tone(44100, 11025.0),
                                 11025.0)
        self.assertEqual(s_bad["status"], "alias_coincident_with_fundamental")
        self.assertTrue(all(
            dm.frequency_support(48000, dm.KNEE_HZ[k], dm.PROTOCOL)["supported"]
            for k in dm.KNEE_BINS))

    def test_zero_knee_cache_roundtrip_is_valid_not_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            protocol = dm._validate_protocol(dm.PROTOCOL)
            stim = "a" * 64
            ident = dm._cache_identity(
                protocol=protocol, protocol_sha256=dm.PROTOCOL_SHA256,
                model_sha256="b" * 64, renderer_sha256="c" * 64,
                stimulus_sha256=stim, k=2, frequency_hz=dm.KNEE_HZ[2],
                direction="asc", repeat=0, chunk=0, n_chunks=1,
                phase_radians=0.0, nam_rate=48000)
            key = dm._cache_key(ident)
            obs = dm._DenseObservation(
                k=2, hz=dm.KNEE_HZ[2], knee_dbfs=0.0, status="ok", reason=None,
                crossing_count=1, valid=True, quality_flags=(), cache_hit=False,
                cache_key=key, stimulus_sha256=stim)
            dm._publish_cache(root, key, ident, obs)
            loaded = dm._load_cache(root / f"{key}.json", key, ident, 2, stim)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.status, "ok")
            self.assertEqual(loaded.knee_dbfs, 0.0)
            self.assertIsNotNone(loaded.knee_dbfs)


def _synthetic_tone(rate: int, freq: float, amp: float = 0.1) -> np.ndarray:
    timing = dm._step_timing(rate, dm.PROTOCOL, freq)
    n = int(timing["measure_samples"])
    t = np.arange(n, dtype=np.float64) / rate
    return amp * np.sin(2 * math.pi * freq * t + 0.3)


class CacheAndRendererTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.renderer = _write_fake_renderer(self.root / "fake_render")
        self.model = _model(self.root / "test.nam", "linear")
        self.work = self.root / "work"
        self.log = self.root / "calls.log"

    def tearDown(self):
        self.td.cleanup()

    def _measure(self, *, core=None, work=None, model=None, **kwargs):
        env = {"FAKE_RENDERER_LOG": str(self.log)}
        with mock.patch.dict(os.environ, env):
            return dm.measure_dense_knees(
                model or self.model, nam_rate=kwargs.pop("nam_rate", 48000),
                work=work or self.work, nam_core=core or self.renderer)

    def test_native_rate_rejection_before_render_or_work(self):
        with mock.patch.object(dm._measurements, "renderer_identity") as ident, \
                mock.patch.object(dm, "_run_render_process") as run:
            res = self._measure(nam_rate=44100)
        self.assertIsInstance(res, DenseMeasurement)
        self.assertEqual(res.protocol_digest, dm.PROTOCOL_SHA256)
        self.assertEqual(len(res.points), 40)
        self.assertEqual([p.k for p in res.points], list(range(2, 42)))
        self.assertEqual([p.hz for p in res.points],
                         [dm.KNEE_HZ[k] for k in range(2, 42)])
        for p in res.points:
            self.assertEqual(p.status, "unsupported")
            self.assertEqual(p.reason, "unsupported_native_rate")
            self.assertIsNone(p.knee_dbfs)
            self.assertIsNone(p.stimulus_digest)
        self.assertEqual(res.cache_provenance, {})
        self.assertFalse(self.work.exists())
        ident.assert_not_called()
        run.assert_not_called()
        self.assertEqual(_log_lines(self.log), [])

    def test_missing_model_returns_errors_without_render_or_work(self):
        with mock.patch.object(dm, "_run_render_process") as run:
            res = self._measure(model=self.root / "missing.nam")
        self.assertEqual(len(res.points), 40)
        for p in res.points:
            self.assertEqual(p.status, "error")
            self.assertEqual(p.reason, "model_unreadable")
            self.assertIsNone(p.knee_dbfs)
        self.assertEqual(res.source_digest, "")
        self.assertEqual(_log_lines(self.log), [])
        self.assertFalse(self.work.exists())
        run.assert_not_called()

    def test_parallel_bins_keep_protocol_order_and_cache_identity(self):
        second_done = Event()
        measure = dm._measure_frequency

        def reversed_completion(**kwargs):
            if kwargs["k"] == 2:
                self.assertTrue(second_done.wait(15))
            result = measure(**kwargs)
            if kwargs["k"] == 3:
                second_done.set()
            return result

        with _subset_bins(2, 3):
            with mock.patch.object(dm, "_worker_count", return_value=2), \
                    mock.patch.object(dm, "_measure_frequency", side_effect=reversed_completion):
                parallel = self._measure()
            with mock.patch.object(dm, "_worker_count", return_value=1):
                serial = self._measure(work=self.root / "serial")
            self.assertEqual([p.k for p in parallel.points], [2, 3])
            self.assertEqual(parallel.points, serial.points)
            self.assertEqual(parallel.cache_provenance["cache_keys"], serial.cache_provenance["cache_keys"])

    def test_cold_warm_replay_and_unrelated_cache_untouched(self):
        unrelated = self.work / "renders.json"
        self.work.mkdir(parents=True)
        unrelated.write_bytes(b'{"unrelated": true}\n')
        cache_root = self.work / dm.CACHE_DIRNAME
        cache_root.mkdir()
        sibling = cache_root / "unrelated.txt"
        sibling.write_bytes(b"keep me\n")
        with _subset_bins(2, 3):
            with mock.patch.object(dm._measurements, "renderer_identity",
                                   wraps=dm._measurements.renderer_identity) as ident:
                cold = self._measure()
                self.assertEqual(ident.call_count, 1)
                ident.reset_mock()
                warm = self._measure()
                self.assertEqual(ident.call_count, 1)
            self.assertEqual([p.k for p in cold.points], [2, 3])
            self.assertEqual(len(cold.points), 2)
            for p in cold.points:
                self.assertEqual(p.status, "unavailable")
                self.assertEqual(p.reason, "no_knee_slope_crossing")
                self.assertIsNone(p.knee_dbfs)
                self.assertIsNotNone(p.stimulus_digest)
            self.assertEqual(cold.cache_provenance["cold_count"], 2)
            self.assertEqual(cold.cache_provenance["warm_count"], 0)
            self.assertFalse(cold.cache_provenance["cache_hit"])
            self.assertEqual(_log_lines(self.log), ["linear", "linear"])
            self.assertEqual(warm.cache_provenance["cold_count"], 0)
            self.assertEqual(warm.cache_provenance["warm_count"], 2)
            self.assertTrue(warm.cache_provenance["cache_hit"])
            self.assertEqual(_log_lines(self.log), ["linear", "linear"])
            self.assertEqual([p.status for p in warm.points],
                             [p.status for p in cold.points])
            self.assertEqual([p.knee_dbfs for p in warm.points],
                             [p.knee_dbfs for p in cold.points])
            self.assertEqual([p.stimulus_digest for p in warm.points],
                             [p.stimulus_digest for p in cold.points])
            self.assertEqual(unrelated.read_bytes(), b'{"unrelated": true}\n')
            self.assertEqual(sibling.read_bytes(), b"keep me\n")
            self.assertEqual(sorted(p.name for p in cache_root.glob("*.json")),
                             sorted(f"{key}.json" for key in
                                    cold.cache_provenance["cache_keys"].values()))
            for key, entry in cold.cache_provenance["entries"].items():
                self.assertEqual(entry["identity"]["k"], int(key))
                self.assertEqual(entry["identity"]["frequency_hz"],
                                 dm.KNEE_HZ[int(key)])

    def test_known_knee_ok_is_cached_and_replayed(self):
        self.model = _model(self.root / "sat.nam", "sat3")
        with _subset_bins(2, 3):
            cold = self._measure()
            self.assertEqual(_log_lines(self.log), ["sat3", "sat3"])
            for p in cold.points:
                self.assertEqual(p.status, "ok")
                self.assertIsNotNone(p.knee_dbfs)
                self.assertEqual(p.reason, None)
            warm = self._measure()
            self.assertEqual(_log_lines(self.log), ["sat3", "sat3"])
            self.assertTrue(warm.cache_provenance["cache_hit"])
            self.assertEqual([p.knee_dbfs for p in warm.points],
                             [p.knee_dbfs for p in cold.points])

    def test_failed_b_does_not_overwrite_a_and_restoring_a_hits(self):
        self.model = _model(self.root / "test.nam", "sat3")
        with _subset_bins(2, 3):
            first = self._measure()
            self.assertEqual(len(_log_lines(self.log)), 2)
            cache_root = self.work / dm.CACHE_DIRNAME
            a_files = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}
            self.assertEqual(len(a_files), 2)
            self.assertTrue(all(p.status == "ok" for p in first.points))

            self.model = _model(self.root / "test.nam", "fail")
            failed = self._measure()
            self.assertEqual(_log_lines(self.log), ["sat3", "sat3", "fail", "fail"])
            for p in failed.points:
                self.assertEqual(p.status, "error")
                self.assertEqual(p.reason, "render_failed")
                self.assertIsNone(p.knee_dbfs)
            self.assertEqual({p.name: p.read_bytes()
                              for p in cache_root.glob("*.json")}, a_files)

            self.model = _model(self.root / "test.nam", "sat3")
            again = self._measure()
            self.assertEqual(len(_log_lines(self.log)), 4)
            self.assertTrue(again.cache_provenance["cache_hit"])
            self.assertEqual(again.cache_provenance["warm_count"], 2)
            self.assertEqual([p.knee_dbfs for p in again.points],
                             [p.knee_dbfs for p in first.points])
            self.assertEqual({p.name: p.read_bytes()
                              for p in cache_root.glob("*.json")}, a_files)

    def test_renderer_replacement_invalidates_and_restores(self):
        with _subset_bins(2):
            first = self._measure()
            self.assertEqual(len(_log_lines(self.log)), 1)
            cache_root = self.work / dm.CACHE_DIRNAME
            original = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}
            failing_body = f"#!{sys.executable}\nimport sys\nsys.exit(4)\n"
            _write_fake_renderer(self.renderer, failing_body)
            failed = self._measure()
            self.assertEqual(failed.points[0].status, "error")
            self.assertEqual(failed.points[0].reason, "render_failed")
            self.assertNotEqual(first.core_digest, failed.core_digest)
            self.assertEqual(len(_log_lines(self.log)), 1)
            self.assertEqual({p.name: p.read_bytes()
                              for p in cache_root.glob("*.json")}, original)

            _write_fake_renderer(self.renderer)
            restored = self._measure()
            self.assertEqual(len(_log_lines(self.log)), 1)
            self.assertTrue(restored.cache_provenance["cache_hit"])
            self.assertEqual(restored.core_digest, first.core_digest)
            self.assertEqual(restored.points[0].status, first.points[0].status)

            # Different renderer content at the same path is a new digest/key.
            _write_fake_renderer(self.renderer, FAKE_RENDERER.replace(
                "__PYTHON__", sys.executable) + "\n# replacement\n")
            replaced = self._measure()
            self.assertNotEqual(replaced.core_digest, first.core_digest)
            self.assertEqual(replaced.cache_provenance["cold_count"], 1)
            self.assertEqual(len(_log_lines(self.log)), 2)
            self.assertEqual(original, {p.name: p.read_bytes()
                                        for p in cache_root.glob("*.json")
                                        if p.name in original})

    def test_protocol_change_invalidates_and_restores_exact_frequency_keys(self):
        with _subset_bins(2, 3):
            first = self._measure()
            self.assertEqual(len(_log_lines(self.log)), 2)
            cache_root = self.work / dm.CACHE_DIRNAME
            original = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}
            for key, entry in first.cache_provenance["entries"].items():
                self.assertEqual(entry["identity"]["frequency_hz"],
                                 dm.KNEE_HZ[int(key)])
                self.assertNotEqual(entry["identity"]["frequency_hz"],
                                    float(int(entry["identity"]["frequency_hz"])))
            changed = json.loads(json.dumps(dm.PROTOCOL))
            changed["name"] = changed["name"] + "-changed"
            with mock.patch.object(dm, "PROTOCOL", changed):
                second = self._measure()
            self.assertNotEqual(second.protocol_digest, first.protocol_digest)
            self.assertEqual(second.cache_provenance["cold_count"], 2)
            self.assertEqual(len(_log_lines(self.log)), 4)
            for name, payload in original.items():
                self.assertEqual((cache_root / name).read_bytes(), payload)
            restored = self._measure()
            self.assertTrue(restored.cache_provenance["cache_hit"])
            self.assertEqual(restored.protocol_digest, first.protocol_digest)
            self.assertEqual(len(_log_lines(self.log)), 4)

    def test_corrupt_partial_and_missing_observation_cache_repaired(self):
        with _subset_bins(2, 3):
            first = self._measure()
            cache_root = self.work / dm.CACHE_DIRNAME
            keys = first.cache_provenance["cache_keys"]
            bad = cache_root / f"{keys['2']}.json"
            bad.write_text('{"schema": "nam2krig-dense-knee-cache/1", '
                           '"cache_key": ', encoding="utf-8")
            incomplete = cache_root / f"{keys['3']}.json"
            entry = json.loads(incomplete.read_text(encoding="utf-8"))
            entry["observation"].pop("valid")
            incomplete.write_text(json.dumps(entry), encoding="utf-8")
            leave = cache_root / "stale.tmp"
            leave.write_bytes(b"partial")

            repaired = self._measure()
            self.assertEqual(_log_lines(self.log),
                             ["linear", "linear", "linear", "linear"])
            self.assertEqual(repaired.cache_provenance["cold_count"], 2)
            self.assertEqual(repaired.cache_provenance["warm_count"], 0)
            self.assertEqual(leave.read_bytes(), b"partial")
            self.assertEqual(
                json.loads(bad.read_text(encoding="utf-8"))["observation"]["valid"], True)
            self.assertEqual(
                json.loads(incomplete.read_text(encoding="utf-8"))["observation"]["valid"],
                True)

            warm = self._measure()
            self.assertTrue(warm.cache_provenance["cache_hit"])
            self.assertEqual(len(_log_lines(self.log)), 4)

            # A valid entry missing the whole observation is also a miss.
            entry = json.loads(bad.read_text(encoding="utf-8"))
            entry.pop("observation")
            bad.write_text(json.dumps(entry), encoding="utf-8")
            repaired2 = self._measure()
            self.assertEqual(repaired2.cache_provenance["cold_count"], 1)
            self.assertEqual(len(_log_lines(self.log)), 5)

    def test_bad_streams_failures_truncation_rate_mismatch_not_cached(self):
        cases = {
            "stereo": ("invalid", "channel_count_not_mono"),
            "rate44100": ("invalid", "rate_mismatch"),
            "short": ("invalid", "frame_count_mismatch"),
            "corrupt": ("invalid", "wav_invalid"),
            "nan": ("invalid", "nonfinite_output"),
            "tailzero": ("invalid", "missing_end_marker"),
            "missing": ("invalid", "output_missing"),
            "zero": ("invalid", "missing_start_marker"),
            "fail": ("error", "render_failed"),
        }
        with _subset_bins(2):
            for mode, (want_status, want_reason) in cases.items():
                with self.subTest(mode=mode):
                    model = _model(self.root / f"{mode}.nam", mode)
                    work = self.root / f"work_{mode}"
                    res = self._measure(model=model, work=work)
                    self.assertEqual(len(res.points), 1)
                    p = res.points[0]
                    self.assertFalse(p.status == "ok")
                    self.assertEqual(p.status, want_status)
                    self.assertEqual(p.reason, want_reason)
                    self.assertIsNone(p.knee_dbfs)
                    self.assertIsNotNone(p.stimulus_digest)
                    cache_root = work / dm.CACHE_DIRNAME
                    self.assertEqual(
                        list(cache_root.glob("*.json")) if cache_root.exists() else [], [])
                    self.assertEqual(
                        list(cache_root.iterdir()) if cache_root.exists() else [], [])

    def test_alignment_offset_accepted_and_marker_drift_refused(self):
        with _subset_bins(2):
            model = _model(self.root / "shift.nam", "shift")
            shifted = self._measure(model=model, work=self.root / "work_shift")
            self.assertEqual(shifted.points[0].status, "unavailable")
            self.assertEqual(shifted.points[0].reason, "no_knee_slope_crossing")
            drift = _model(self.root / "drift.nam", "drift")
            drifted = self._measure(model=drift, work=self.root / "work_drift")
            self.assertEqual(drifted.points[0].status, "invalid")
            self.assertEqual(drifted.points[0].reason, "marker_drift_exceeded")

    def test_missing_renderer_is_error_not_valid(self):
        with _subset_bins(2):
            res = self._measure(core=self.root / "missing_renderer")
            self.assertEqual(res.points[0].status, "error")
            self.assertEqual(res.points[0].reason, "renderer_failed")
            self.assertEqual(res.cache_provenance["cold_count"], 1)
            self.assertFalse(res.cache_provenance["cache_hit"])

    def test_concurrent_calls_use_unique_temporaries_and_publish_atomically(self):
        with _subset_bins(2):
            model = _model(self.root / "slow.nam", "linear", delay=0.05)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(self._measure, model=model) for _ in range(2)]
                results = [f.result() for f in futures]
            for res in results:
                self.assertEqual(res.points[0].status, "unavailable")
                self.assertEqual(res.points[0].reason, "no_knee_slope_crossing")
            paths = list((self.work / dm.CACHE_DIRNAME).iterdir())
            self.assertTrue(all(p.is_file() and p.suffix == ".json" for p in paths))
            self.assertEqual(len(paths), 1)
            self.assertGreaterEqual(len(_log_lines(self.log)), 1)
            warm = self._measure(model=model)
            self.assertTrue(warm.cache_provenance["cache_hit"])
            self.assertEqual(warm.points[0].status, "unavailable")


if __name__ == "__main__":
    unittest.main()
