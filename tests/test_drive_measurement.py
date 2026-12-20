"""Fixtureless tests for `src/nam2krig/drive_measurement.py` (task 68B).

Uses synthetic clips and a temporary fake renderer only. No fixture models,
ignored research corpus, or real NAM renders are required.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from nam2krig import drive_measurement as dm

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

x = read_wav(sys.argv[2])
if mode == "linear":
    y = x.copy()
elif mode == "invert":
    y = -x
elif mode == "sat":
    y = 0.5 * np.tanh(3.0 * x)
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


class ProtocolAndClipTest(unittest.TestCase):
    def test_frozen_protocol_constants_match_source(self):
        self.assertEqual(dm.PROTOCOL_VERSION, "67b-probe-protocol/1")
        self.assertEqual(dm.PROTOCOL_SHA256,
                         "ca273f56ebfdcbecea8cffd5a90acfe719360521a513cab875bb36e7c0324c7f")
        p = dm._validate_protocol(dm.PROTOCOL)
        self.assertEqual(p["levels_dbfs"], [float(v) for v in range(-100, -4, 2)])
        self.assertEqual(len(p["levels_dbfs"]), 48)
        self.assertEqual(p["analysis"]["slope_threshold"], 0.5)
        self.assertEqual(p["analysis"]["crossing_equality_tolerance"], 1e-9)
        self.assertEqual(p["analysis"]["window_check"], {"enabled": True, "tolerance_db": 1.0})
        self.assertEqual(p["alignment"]["max_lag_s"], 0.25)
        self.assertEqual(p["alignment"]["min_marker_correlation"], 0.25)
        self.assertEqual(p["alignment"]["max_marker_drift_s"], 0.005)
        self.assertEqual(p["timing"], {
            "settle_cycles": 10, "measure_cycles": 20, "min_settle_s": 0.1,
            "min_measure_s": 0.2, "ramp_s": 0.02,
        })
        self.assertEqual(p["markers"]["frequency_hz"], 1000.0)
        self.assertEqual(p["markers"]["duration_s"], 0.04)
        self.assertEqual(p["chunking"]["restart_probe_levels_dbfs"], [-90.0])

    def test_anchor_clip_geometry_and_hashes_are_deterministic(self):
        p = dm._validate_protocol(dm.PROTOCOL)
        # samples_sha256 hashes the float32 WAV bytes actually rendered:
        # float64 sin/cos differ by an ULP across platforms, the float32
        # stimulus does not.
        expected = {
            440: "b7e3f4010f371f127a662ee7c66c86711b8bd16be7d0f58a3ba3c0052f3551ad",
            880: "0a8d9e03565c5c257e0d5b4d0be7d60dd2042ffb5852ae2dbbef8f27c5b533cb",
            1760: "fc4df98896c02b5b3bc401c0b3206e798192130ae67ce1c9c53d94d6068404c2",
        }
        for freq, want in expected.items():
            clip = dm._generate_clip(dm.NATIVE_RATE_HZ, p, float(freq))
            self.assertEqual(clip["samples_sha256"], want)
            self.assertEqual(clip["rate_hz"], 48000)
            self.assertEqual(clip["direction"], "asc")
            self.assertEqual(clip["repeat"], 0)
            self.assertEqual(clip["chunk"], 0)
            self.assertEqual(clip["levels_dbfs"], p["levels_dbfs"])
            timing = clip["timing"]
            self.assertGreaterEqual(timing["settle_s"], 0.1)
            self.assertGreaterEqual(timing["measure_s"], 0.2)
            self.assertGreaterEqual(timing["settle_cycles"], 10.0 - 1e-9)
            self.assertGreaterEqual(timing["measure_cycles"], 20.0 - 1e-9)
            steps = [s for s in clip["segments"] if s["role"] in ("restart_probe", "sweep")]
            self.assertEqual(len(steps), 49)
            self.assertEqual(sum(1 for s in steps if s["role"] == "sweep"), 48)
            self.assertEqual(sum(1 for s in steps if s["role"] == "restart_probe"), 1)
            self.assertEqual(steps[0]["input_peak_dbfs"], -90.0)
            self.assertEqual(clip["markers"]["start"]["start_sample"], 2400)
            self.assertEqual(len(clip["marker_template"]), 1920)


class SyntheticAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = dm._validate_protocol(dm.PROTOCOL)
        cls.clip = dm._generate_clip(48000, cls.p, 440.0)

    def _decide(self, y, clip=None):
        clip = self.clip if clip is None else clip
        analysis = dm._analyse_clip(48000, self.p, clip, y)
        return analysis, dm._decide_observation(440, analysis, "stim", "key")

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
        # Interval slopes 1.0 at midpoint -47 dBFS and 0.25 at midpoint -45 dBFS:
        # -47 + (0.5 - 1.0) * (-45 - -47) / (0.25 - 1.0) = -45.666666...
        self.assertEqual(obs.knee_dbfs, -45.666667)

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
            idx = levels.index(lvl)
            return out[idx]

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
        y = _known_curve_output(self.clip, lambda lvl: lvl + 10.0)
        _analysis, obs = self._decide(y)
        self.assertEqual(obs.status, "unavailable")
        self.assertEqual(obs.reason, "no_knee_slope_crossing")
        self.assertTrue(obs.valid)
        self.assertIsNone(obs.knee_dbfs)
        self.assertEqual(obs.crossing_count, 0)

    def test_valid_zero_crossing_is_kept_as_zero(self):
        crossings = dm._find_crossings(self.p, [-2.0, 2.0], [1.0, 0.0], 0.5,
                                       metric="slope_db_per_db", threshold_unit="db_per_db")
        self.assertEqual(len(crossings), 1)
        self.assertEqual(crossings[0]["crossing_level_dbfs"], 0.0)
        self.assertEqual(crossings[0]["direction"], "down")
        obs = dm._decide_observation(
            440, {"valid": True, "crossings": crossings, "anomalies": [],
                  "sweep_rows": 48}, "stim", "key")
        self.assertEqual(obs.status, "ok")
        self.assertEqual(obs.knee_dbfs, 0.0)
        self.assertIsNotNone(obs.knee_dbfs)

    def test_plateau_ambiguous_and_upward_handling(self):
        crossings = dm._find_crossings(self.p, [-10, -8, -6, -4], [1.0, 0.5, 0.5, 0.25], 0.5)
        self.assertEqual(len(crossings), 1)
        c = crossings[0]
        self.assertTrue(c["plateau"])
        self.assertTrue(c["ambiguous"])
        self.assertFalse(c["reliable"])
        self.assertIsNone(c["crossing_level_dbfs"])
        self.assertEqual(c["plateau_low_level_dbfs"], -8.0)
        self.assertEqual(c["plateau_high_level_dbfs"], -6.0)
        obs = dm._decide_observation(
            440, {"valid": True, "crossings": crossings, "anomalies": [],
                  "sweep_rows": 48}, "stim", "key")
        self.assertEqual(obs.status, "unavailable")
        self.assertEqual(obs.reason, "ambiguous_crossing")
        self.assertIsNone(obs.knee_dbfs)

        upward = dm._slope_crossings(self.p, [-10.0, -8.0, -6.0, -4.0],
                                     [-10.0, -9.5, -7.5, -5.5])
        self.assertEqual(len(upward), 1)
        self.assertEqual(upward[0]["direction"], "up")
        obs_up = dm._decide_observation(
            440, {"valid": True, "crossings": upward, "anomalies": [],
                  "sweep_rows": 48}, "stim", "key")
        self.assertEqual(obs_up.status, "unavailable")
        self.assertEqual(obs_up.reason, "non_down_crossing")
        self.assertIsNone(obs_up.knee_dbfs)

        unreliable = [{"crossing_level_dbfs": -12.0, "direction": "down",
                       "reliable": False, "ambiguous": False}]
        obs_bad = dm._decide_observation(
            440, {"valid": True, "crossings": unreliable, "anomalies": [],
                  "sweep_rows": 48}, "stim", "key")
        self.assertEqual(obs_bad.reason, "unreliable_crossing")
        self.assertIsNone(obs_bad.knee_dbfs)

    def test_silence_floor_limited_unsettled_and_missing_rows(self):
        # Whole clip silent: markers absent, no fabricated knee.
        full_silence = np.zeros_like(self.clip["samples"])
        _a, obs = self._decide(full_silence)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "missing_start_marker")
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.knee_dbfs)

        # Markers intact, active region below the absolute floor: fundamental missing.
        active_silence = np.asarray(self.clip["samples"], dtype=float).copy()
        a0 = self.clip["layout"]["active_start_sample"]
        a1 = self.clip["layout"]["active_end_sample"]
        active_silence[a0:a1] = self.clip["samples"][a0:a1] * 1e-5
        _a, obs = self._decide(active_silence)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "missing_fundamental")
        self.assertIsNone(obs.knee_dbfs)

        # Noise-only active region: floor-limited rows are explicit.
        rng = np.random.default_rng(1234)
        floor = np.asarray(self.clip["samples"], dtype=float).copy()
        floor[a0:a1] = rng.normal(0.0, 1e-4, a1 - a0)
        _a, obs = self._decide(floor)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "floor_limited")
        self.assertFalse(obs.valid)
        self.assertIsNone(obs.knee_dbfs)

        # A single half-window transient makes a step unsettled.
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

    def test_marker_offset_truncation_drift_nonfinite_and_stationary(self):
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
        self.assertFalse(obs.valid)

        nan_y = y.copy()
        nan_y[5000] = np.nan
        _analysis, obs = self._decide(nan_y)
        self.assertEqual(obs.status, "invalid")
        self.assertEqual(obs.reason, "nonfinite_output")
        self.assertFalse(obs.valid)

        drift_y = y.copy()
        start = self.clip["markers"]["start"]["start_sample"]
        m_n = len(self.clip["marker_template"])
        drift_y[start:start + m_n] = 0.0
        drift_y[start + 300:start + 300 + m_n] = self.clip["marker_template"]
        analysis, obs = self._decide(drift_y)
        self.assertEqual(analysis["alignment"]["status"], "marker_drift_exceeded")
        self.assertEqual(obs.reason, "marker_drift_exceeded")
        self.assertFalse(obs.valid)

        stationary_y = y.copy()
        sweep = [s for s in self.clip["segments"] if s["kind"] == "sweep"]
        source = sweep[-3]
        a = int(source["measure_start_sample"])
        b = int(source["measure_end_sample"])
        frozen = stationary_y[a:b].copy()
        for seg in sweep[-2:]:
            stationary_y[int(seg["measure_start_sample"]):int(seg["measure_end_sample"])] = frozen
        analysis, obs = self._decide(stationary_y)
        self.assertEqual(analysis["alignment"]["status"], "stationary_tail")
        self.assertEqual(obs.reason, "stationary_tail")
        self.assertFalse(obs.valid)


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
            return dm.measure_drive_knees(
                model or self.model, nam_rate=kwargs.pop("nam_rate", 48000),
                work=work or self.work, nam_core=core or self.renderer)

    def test_native_rate_rejection_before_render_or_work(self):
        with mock.patch.object(dm._measurements, "renderer_identity") as ident, \
                mock.patch.object(dm.subprocess, "run") as run:
            res = self._measure(nam_rate=44100)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "unsupported")
        self.assertEqual(res.reason, "unsupported_native_rate")
        self.assertEqual([o.frequency_hz for o in res.observations], [440, 880, 1760])
        for o in res.observations:
            self.assertEqual(o.status, "unsupported")
            self.assertEqual(o.reason, "unsupported_native_rate")
            self.assertFalse(o.valid)
            self.assertIsNone(o.knee_dbfs)
            self.assertEqual(o.crossing_count, 0)
        self.assertEqual(res.knees_dbfs, {440: None, 880: None, 1760: None})
        self.assertEqual(res.cache_identities, {})
        self.assertEqual(res.cache_hits, {})
        self.assertFalse(res.cache_hit)
        self.assertFalse(self.work.exists())
        ident.assert_not_called()
        run.assert_not_called()
        self.assertEqual(_log_lines(self.log), [])

    def test_cold_warm_renderer_digest_once_and_unrelated_cache_untouched(self):
        unrelated = self.work / "renders.json"
        self.work.mkdir(parents=True)
        unrelated.write_bytes(b'{"unrelated": true}\n')
        cache_root = self.work / dm.CACHE_DIRNAME
        cache_root.mkdir()
        sibling = cache_root / "unrelated.txt"
        sibling.write_bytes(b"keep me\n")

        with mock.patch.object(dm._measurements, "renderer_identity",
                               wraps=dm._measurements.renderer_identity) as ident:
            cold = self._measure()
            self.assertEqual(ident.call_count, 1)
            ident.reset_mock()
            warm = self._measure()
            self.assertEqual(ident.call_count, 1)
        self.assertTrue(cold.valid)
        self.assertEqual(cold.status, "unavailable")
        self.assertEqual(cold.knees_dbfs, {440: None, 880: None, 1760: None})
        self.assertEqual(cold.reasons, {440: "no_knee_slope_crossing",
                                        880: "no_knee_slope_crossing",
                                        1760: "no_knee_slope_crossing"})
        self.assertFalse(cold.cache_hit)
        self.assertEqual(cold.cache_hits, {440: False, 880: False, 1760: False})
        self.assertEqual(_log_lines(self.log), ["linear", "linear", "linear"])
        self.assertTrue(warm.valid)
        self.assertTrue(warm.cache_hit)
        self.assertEqual(warm.cache_hits, {440: True, 880: True, 1760: True})
        self.assertEqual(warm.knees_dbfs, cold.knees_dbfs)
        self.assertEqual(_log_lines(self.log), ["linear", "linear", "linear"])
        self.assertEqual(unrelated.read_bytes(), b'{"unrelated": true}\n')
        self.assertEqual(sibling.read_bytes(), b"keep me\n")
        self.assertEqual(sorted(p.name for p in cache_root.glob("*.json")),
                         sorted(f"{k}.json" for k in cold.cache_keys.values()))

    def test_changed_model_and_interrupted_a_b_a_restore(self):
        a_files = None
        first = self._measure()
        self.assertTrue(first.valid)
        self.assertEqual(len(_log_lines(self.log)), 3)
        cache_root = self.work / dm.CACHE_DIRNAME
        a_files = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}

        # B is a failing model at the same path; failure must not overwrite A.
        self.model = _model(self.root / "test.nam", "fail")
        failed = self._measure()
        self.assertFalse(failed.valid)
        self.assertEqual(failed.status, "error")
        self.assertEqual(failed.reason, "render_failed")
        self.assertEqual(failed.knees_dbfs, {440: None, 880: None, 1760: None})
        self.assertEqual(len(_log_lines(self.log)), 6)
        self.assertEqual({p.name: p.read_bytes() for p in cache_root.glob("*.json")}, a_files)

        # Restoring A content hits A's original complete cache entries.
        self.model = _model(self.root / "test.nam", "linear")
        again = self._measure()
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.cache_hits, {440: True, 880: True, 1760: True})
        self.assertTrue(again.valid)
        self.assertEqual(len(_log_lines(self.log)), 6)
        self.assertEqual({p.name: p.read_bytes() for p in cache_root.glob("*.json")}, a_files)

    def test_changed_renderer_invalidates_and_restores(self):
        first = self._measure()
        self.assertTrue(first.valid)
        self.assertEqual(len(_log_lines(self.log)), 3)
        cache_root = self.work / dm.CACHE_DIRNAME
        original = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}

        failing_body = f"#!{sys.executable}\nimport sys\nsys.exit(4)\n"
        _write_fake_renderer(self.renderer, failing_body)
        failed = self._measure()
        self.assertFalse(failed.valid)
        self.assertEqual(failed.status, "error")
        self.assertEqual(failed.reason, "render_failed")
        self.assertEqual(len(_log_lines(self.log)), 3)
        self.assertEqual({p.name: p.read_bytes() for p in cache_root.glob("*.json")}, original)

        _write_fake_renderer(self.renderer)
        restored = self._measure()
        self.assertTrue(restored.cache_hit)
        self.assertEqual(restored.cache_hits, {440: True, 880: True, 1760: True})
        self.assertEqual(len(_log_lines(self.log)), 3)
        self.assertNotEqual(first.renderer_sha256, failed.renderer_sha256)
        self.assertEqual(first.renderer_sha256, restored.renderer_sha256)

    def test_changed_protocol_invalidates_and_restores(self):
        first = self._measure()
        self.assertTrue(first.valid)
        self.assertEqual(len(_log_lines(self.log)), 3)
        cache_root = self.work / dm.CACHE_DIRNAME
        original = {p.name: p.read_bytes() for p in cache_root.glob("*.json")}

        changed = json.loads(json.dumps(dm.PROTOCOL))
        changed["name"] = changed["name"] + "-changed"
        with mock.patch.object(dm, "PROTOCOL", changed):
            second = self._measure()
        self.assertTrue(second.valid)
        self.assertNotEqual(second.protocol_sha256, first.protocol_sha256)
        self.assertFalse(second.cache_hit)
        self.assertEqual(second.cache_hits, {440: False, 880: False, 1760: False})
        self.assertEqual(len(_log_lines(self.log)), 6)
        for name, payload in original.items():
            self.assertEqual((cache_root / name).read_bytes(), payload)

        restored = self._measure()
        self.assertTrue(restored.cache_hit)
        self.assertEqual(len(_log_lines(self.log)), 6)
        self.assertEqual(restored.protocol_sha256, first.protocol_sha256)

    def test_corrupt_or_partial_cache_is_never_reused_and_is_repaired(self):
        first = self._measure()
        self.assertTrue(first.valid)
        cache_root = self.work / dm.CACHE_DIRNAME
        keys = first.cache_keys
        bad = cache_root / f"{keys[440]}.json"
        bad.write_text('{"schema": "nam2krig-drive-knee-cache/1", "cache_key": ',
                       encoding="utf-8")
        incomplete = cache_root / f"{keys[880]}.json"
        entry = json.loads(incomplete.read_text(encoding="utf-8"))
        entry["observation"].pop("valid")
        incomplete.write_text(json.dumps(entry), encoding="utf-8")
        leave = cache_root / "stale.tmp"
        leave.write_bytes(b"partial")

        repaired = self._measure()
        self.assertTrue(repaired.valid)
        self.assertEqual(repaired.cache_hits, {440: False, 880: False, 1760: True})
        self.assertEqual(len(_log_lines(self.log)), 5)
        self.assertEqual(leave.read_bytes(), b"partial")
        self.assertTrue(json.loads(bad.read_text(encoding="utf-8"))["observation"]["valid"])
        self.assertTrue(json.loads(incomplete.read_text(encoding="utf-8"))["observation"]["valid"])
        warm = self._measure()
        self.assertTrue(warm.cache_hit)
        self.assertEqual(len(_log_lines(self.log)), 5)

    def test_bad_streams_and_failures_are_invalid_and_not_cached(self):
        cases = {
            "stereo": ("invalid", "channel_count_not_mono"),
            "rate44100": ("invalid", "rate_mismatch"),
            "short": ("invalid", "frame_count_mismatch"),
            "corrupt": ("invalid", "wav_invalid"),
            "nan": ("invalid", "nonfinite_output"),
            "tailzero": ("invalid", "missing_end_marker"),
            "fail": ("error", "render_failed"),
        }
        for mode, (want_status, want_reason) in cases.items():
            with self.subTest(mode=mode):
                model = _model(self.root / f"{mode}.nam", mode)
                work = self.root / f"work_{mode}"
                res = self._measure(model=model, work=work)
                self.assertFalse(res.valid)
                self.assertEqual(res.status, want_status)
                self.assertEqual(res.reason, want_reason)
                self.assertEqual(res.knees_dbfs, {440: None, 880: None, 1760: None})
                for obs in res.observations:
                    self.assertEqual(obs.status, want_status)
                    self.assertEqual(obs.reason, want_reason)
                    self.assertFalse(obs.valid)
                    self.assertIsNone(obs.knee_dbfs)
                cache_root = work / dm.CACHE_DIRNAME
                self.assertEqual(list(cache_root.glob("*.json")) if cache_root.exists() else [], [])
                # No temporary outputs are left behind.
                self.assertEqual(list(cache_root.iterdir()) if cache_root.exists() else [], [])

    def test_missing_model_or_renderer_is_error_not_valid(self):
        missing_model = self.root / "missing.nam"
        res = self._measure(model=missing_model)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "error")
        self.assertEqual(res.reason, "model_unreadable")
        self.assertEqual(_log_lines(self.log), [])

        missing_core = self.root / "missing_renderer"
        res = self._measure(core=missing_core)
        self.assertFalse(res.valid)
        self.assertEqual(res.status, "error")
        self.assertEqual(res.reason, "renderer_failed")
        self.assertFalse(res.cache_hit)
        self.assertEqual(res.knees_dbfs, {440: None, 880: None, 1760: None})

    def test_concurrent_calls_use_unique_temporaries_and_publish_atomically(self):
        model = _model(self.root / "slow.nam", "linear", delay=0.05)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self._measure, model=model) for _ in range(2)]
            results = [f.result() for f in futures]
        for res in results:
            self.assertTrue(res.valid)
            self.assertTrue(res.knees_dbfs == {440: None, 880: None, 1760: None})
        paths = list((self.work / dm.CACHE_DIRNAME).iterdir())
        self.assertTrue(all(p.is_file() and p.suffix == ".json" for p in paths))
        self.assertGreaterEqual(len(paths), 3)
        self.assertGreaterEqual(len(_log_lines(self.log)), 3)
        warm = self._measure(model=model)
        self.assertTrue(warm.cache_hit)
        self.assertEqual(warm.knees_dbfs, {440: None, 880: None, 1760: None})


if __name__ == "__main__":
    unittest.main()
