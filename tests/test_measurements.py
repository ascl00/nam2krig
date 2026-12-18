"""Tests for `src/nam2krig/measurements.py` — task 04 (explicit source measurements).

Covers the handover's done-when list: a synthetic knee at a known crossing, no
crossing, an unavailable H3, a truncated render, optional-stage call counts,
44.1/48 kHz handling, and cold-versus-warm acquisition. Measurement values are
compared against the task-01 baselines by rig bytes in the verification steps
recorded in the handover note.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from nam2krig import converter
from nam2krig import attempts
from nam2krig import measurements
from nam2krig import n1_measure as m
from nam2krig import nam_source_check as nsc


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


nk = _load("nam_to_krig", "nam_to_krig.py")
ms = measurements

NAM = ROOT / "fixtures/Mesa 1.nam"
DI = ROOT / "fixtures/di441.wav"
PROBE = ROOT / "fixtures/probe.wav"
TABLE = ROOT / "char/table.json"

OK_RAIL = {"railed": False, "delta_db": -1.42, "slope_db_per_db": 0.236,
           "drop_db": 6.0, "level_db": -20.0, "rms_0_db": -30.5, "crest_0": 5.4}


def _swell_levels(rate: int):
    return [round(ms.SWELL_START_DBFS + ms.SWELL_STEP_DB * k, 3)
            for k in range(int(round((ms.SWELL_STOP_DBFS - ms.SWELL_START_DBFS)
                                     / ms.SWELL_STEP_DB)) + 1)]


class KneeCalculationTest(unittest.TestCase):
    """The pure calculation over level pairs — no rendering, no policy."""

    def test_synthetic_knee_at_a_known_crossing(self):
        # Piecewise response: slope 1.0 below -39 dBFS, 0.25 above (breakpoint at a
        # sample midpoint). Hand-computed with the shipped rule: the interval
        # (-40,-38) has slope (−28.75+30)/2 = 0.625 >= 0.5 and (-38,-36) has 0.25,
        # so the crossing interpolates between midpoints -39 and -37:
        #   knee = -39 + (0.625-0.5)/(0.625-0.25) * 2 = -38.333...
        levels = _swell_levels(44100)
        out_db = [lvl + 10.0 if lvl <= -39.0 else (-29.0 + 0.25 * (lvl + 39.0))
                  for lvl in levels]
        gss, knee, comp30 = ms.knee_from_levels(levels, out_db)
        self.assertAlmostEqual(gss, 10.0, places=2)
        self.assertAlmostEqual(knee, -38.333, places=2)
        # compression at -30 is the small-signal gain minus the gain measured there
        g30 = [o - lvl for o, lvl in zip(out_db, levels) if abs(lvl + 30.0) < 1e-6][0]
        self.assertAlmostEqual(comp30, round(10.0 - g30, 3), places=3)

    def test_no_crossing_leaves_the_knee_unavailable(self):
        levels = _swell_levels(44100)
        out_db = [lvl + 10.0 for lvl in levels]          # slope 1.0 everywhere
        gss, knee, comp30 = ms.knee_from_levels(levels, out_db)
        self.assertAlmostEqual(gss, 10.0, places=6)
        self.assertIsNone(knee, "a slope that never falls through 0.5 has no knee")
        self.assertAlmostEqual(comp30, 0.0, places=6)

    def test_unavailable_small_signal_is_not_zero(self):
        # No levels at or below -90 dBFS: the small-signal reference is unavailable
        # (None), while a knee crossing still exists. -88..-70 dBFS, slope 1.0 up to
        # -78 then 0.25: the crossing interpolates between midpoints -79 and -77:
        #   knee = -79 + (1.0-0.5)/(1.0-0.25) * 2 = -77.666...
        levels = [-88.0 + 2.0 * k for k in range(10)]
        out_db = [lvl + 12.0 if lvl <= -78.0 else (-66.0 + 0.25 * (lvl + 78.0))
                  for lvl in levels]
        gss, knee, comp30 = ms.knee_from_levels(levels, out_db)
        self.assertIsNone(gss, "no levels at <= -90 dBFS: reference unavailable, not zero")
        self.assertAlmostEqual(knee, -77.667, places=2)

    def test_unavailable_small_signal_makes_compression_at_30_unavailable(self):
        # A -30 dBFS level is measured but the small-signal reference (<= -90) is not:
        # compression-at--30 must be unavailable (None), never a fabricated zero.
        levels = [-60.0 + 2.0 * k for k in range(16)]      # -60..-30, includes -30
        out_db = [lvl + 10.0 for lvl in levels]            # constant gain: slope 1, no knee
        gss, knee, comp30 = ms.knee_from_levels(levels, out_db)
        self.assertIsNone(gss)
        self.assertIsNone(knee)
        self.assertIsNone(comp30,
                          "unavailable reference must not fabricate a zero compression figure")

    def test_mismatched_pairs_are_an_error(self):
        with self.assertRaises(ms.MeasurementError):
            ms.knee_from_levels([-100.0, -98.0], [0.0])


class HarmonicsAvailabilityTest(unittest.TestCase):
    """Unavailable (None), skipped and zero stay distinct through the record."""

    def _acquire(self, d, y):
        nam = Path(d) / "x.nam"
        nam.write_bytes(b"dummy")
        work = Path(d) / "w"
        work.mkdir()
        # pre-create the content- and renderer-keyed output so the renderer is
        # not invoked (the cache key namespace carries the renderer digest)
        tag = f"{abs(int(round(ms.GAIN_REF_LEVEL_DBFS)))}"
        (work / f"h3_tone_out_{tag}_44100_{ms.sha256_file(nam)[:12]}"
                f"_{ms.renderer_identity()[:12]}.wav").write_bytes(b"0" * 2048)
        with mock.patch.object(ms, "read_wav", return_value=y), \
                mock.patch.object(ms, "run", side_effect=_fake_run) as run:
            rec = ms.harmonics(nam, 44100, work)
        run.assert_not_called()
        return rec

    def test_unavailable_h3_is_none_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            rec = self._acquire(d, np.zeros(44100 * 2))     # no signal at all
        self.assertIsNone(rec.h3_dbc)
        self.assertIsNone(rec.fundamental_dbfs)
        self.assertIsNone(rec.as_dict()["h3_dbc"], "the adapter dict keeps None")

    def test_a_real_zero_is_kept_as_zero(self):
        with tempfile.TemporaryDirectory() as d:
            # a strong fundamental and an equally strong H3: h3_dbc ~ 0.0
            rate = 44100
            t = np.arange(rate) / rate
            seg = (np.sin(2 * np.pi * ms.GAIN_REF_HZ * t)
                   + np.sin(2 * np.pi * 3 * ms.GAIN_REF_HZ * t))
            y = np.zeros(int(1.0 * rate))
            y[:len(seg)] = seg
            rec = self._acquire(d, y)
        self.assertIsNotNone(rec.h3_dbc)
        self.assertAlmostEqual(rec.h3_dbc, 0.0, delta=1.5)   # ~equal amplitudes

    def test_adapter_dict_matches_the_legacy_shape(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            work = Path(d) / "w"
            work.mkdir()
            tag = f"{abs(int(round(ms.GAIN_REF_LEVEL_DBFS)))}"
            (work / f"h3_tone_out_{tag}_44100_{ms.sha256_file(nam)[:12]}.wav").write_bytes(b"0" * 2048)
            with mock.patch.object(ms, "read_wav", return_value=np.zeros(44100 * 2)), \
                    mock.patch.object(ms, "run", side_effect=_fake_run):
                rec = ms.harmonics(nam, 44100, work)
                legacy = converter.measure_h3_target(nam, 44100, work)
        self.assertEqual(rec.as_dict(), legacy)
        self.assertEqual(sorted(legacy), ["fundamental_dbfs", "h3_dbc", "hz",
                                          "level_dbfs", "nam_rate", "tone_s", "window_s"])


class TruncatedRenderTest(unittest.TestCase):
    def test_truncated_swell_raises_and_the_adapter_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            work = Path(d) / "w"
            work.mkdir()
            tag = f"{abs(int(round(ms.SWELL_START_DBFS)))}-{abs(int(round(ms.SWELL_STOP_DBFS)))}"
            (work / f"swell_out_{tag}_{ms.SWELL_HZ:g}_44100_"
                    f"{ms.sha256_file(nam)[:12]}.wav").write_bytes(b"0" * 2048)
            with mock.patch.object(ms, "read_wav", return_value=np.zeros(16)), \
                    mock.patch.object(ms, "run", side_effect=_fake_run):
                with self.assertRaises(ms.MeasurementError):
                    ms.acquire_swell(nam, 44100, work)
                with self.assertRaises(nk.Refusal) as ctx:
                    converter.measure_swell_knee(nam, 44100, work)
            self.assertIn("the stepped-swell output is shorter than expected", str(ctx.exception))


class RateHandlingTest(unittest.TestCase):
    """44.1/48 kHz: the same physical response measures the same at both rates."""

    def _synthetic_swell(self, rate: int) -> np.ndarray:
        levels = _swell_levels(rate)
        n_total = int(round(ms.SWELL_STEP_S * rate)) * len(levels)
        t = np.arange(n_total) / rate
        x = np.zeros_like(t)
        for k, lvl in enumerate(levels):
            out_db = lvl + 10.0 if lvl <= -40.0 else -30.0 + 0.2 * (lvl + 40.0)
            a = 10.0 ** (out_db / 20.0)
            i0 = int(round(k * ms.SWELL_STEP_S * rate))
            i1 = i0 + int(round(ms.SWELL_STEP_S * rate))
            x[i0:i1] = a * np.sin(2 * np.pi * ms.SWELL_HZ * t[i0:i1])
        return x

    def _pairs(self, d, rate):
        nam = Path(d) / "x.nam"
        nam.write_bytes(b"dummy")
        work = Path(d) / f"w{rate}"
        tag = f"{abs(int(round(ms.SWELL_START_DBFS)))}-{abs(int(round(ms.SWELL_STOP_DBFS)))}"
        work.mkdir(parents=True, exist_ok=True)
        (work / f"swell_out_{tag}_{ms.SWELL_HZ:g}_{rate}_"
                f"{ms.sha256_file(nam)[:12]}.wav").write_bytes(b"0" * 2048)
        with mock.patch.object(ms, "read_wav", return_value=self._synthetic_swell(rate)), \
                mock.patch.object(ms, "run", side_effect=_fake_run):
            return ms.swell_pairs(nam, rate, work)

    def test_measurements_match_across_rates(self):
        with tempfile.TemporaryDirectory() as d:
            p44 = self._pairs(d, 44100)
            p48 = self._pairs(d, 48000)
        self.assertEqual([v for v, _ in p44], [v for v, _ in p48])
        for (_, o44), (_, o48) in zip(p44, p48):
            self.assertAlmostEqual(o44, o48, delta=0.5)   # window rounding at most

    def test_harmonics_record_carries_its_rate(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            work = Path(d) / "w"
            work.mkdir()
            tag = f"{abs(int(round(ms.GAIN_REF_LEVEL_DBFS)))}"
            (work / f"h3_tone_out_{tag}_48000_{ms.sha256_file(nam)[:12]}.wav").write_bytes(b"x" * 2048)
            with mock.patch.object(ms, "read_wav", return_value=np.zeros(48000)), \
                    mock.patch.object(ms, "run", side_effect=_fake_run):
                rec = ms.harmonics(nam, 48000, work)
        self.assertEqual(rec.nam_rate, 48000)


class OptionalStageCallCountTest(unittest.TestCase):
    """A default build must not acquire the optional stages; --record-fit acquires fine power."""

    @unittest.skipUnless(NAM.is_file() and TABLE.is_file(), "fixtures absent")
    def _mocked_main(self, d, extra=(), spies=None):
        out = Path(d) / "x.krig"
        buf = io.StringIO()
        swell = {"hz": ms.SWELL_HZ, "levels_dbfs": [-100.0, -6.0], "step_db": 2.0,
                 "small_signal_gain_db": 17.0, "knee_dbfs": -50.0,
                 "compression_at_30_db": 13.0}
        patchers = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={
                "nam_out": Path(d) / "n.wav", "nam_native": Path(d) / "n2.wav",
                "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] + [30.0] * 255),
            mock.patch.object(nsc, "check", return_value=dict(OK_RAIL)),
            mock.patch.object(attempts, "nam_metrics", return_value={
                "ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5,
                "decay_n": 5, "frames": 1}),
            # both the acquire stage and the composition strategies call this
            mock.patch.object(converter, "measure_h3_target", return_value={"h3_dbc": -25.0}),
            mock.patch.object(attempts, "measure_h3_target", return_value={"h3_dbc": -25.0}),
        ]
        # one lifecycle for every patch: enter and exit together (an earlier hand
        # rolled enter/stop mix leaked the swell stub into later tests)
        with contextlib.ExitStack() as stack:
            for pt in patchers:
                stack.enter_context(pt)
            spies_here = {}
            # spy where each wrapper is looked up: fine power and the acquire-stage
            # swell live on the converter; the gain-map growth stage lives in attempts.
            spy_sites = {"measure_nam_fine_power": converter,
                         "measure_swell_knee": converter,
                         "measure_h3_growth": attempts}
            for name, mod in spy_sites.items():
                spy = stack.enter_context(mock.patch.object(mod, name))
                if spies is not None:
                    # inert downstream; the test counts calls. The swell stub doubles as
                    # the positive control that the compression stage really ran.
                    spy.return_value = swell if name == "measure_swell_knee" else None
                    spies_here[name] = spy
            if spies is not None:
                spies.update(spies_here)
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(out), "--cab", "off", *extra])
        return rc, buf.getvalue()
        return rc, buf.getvalue()

    def test_default_build_skips_the_optional_stages(self):
        with tempfile.TemporaryDirectory() as d:
            spies = {}
            self._mocked_main(d, spies=spies)
            # positive control: the compression stage ran, so "not called" below is real
            spies["measure_swell_knee"].assert_called_once()
            spies["measure_nam_fine_power"].assert_not_called()
            spies["measure_h3_growth"].assert_not_called()

    def test_record_fit_acquires_fine_power_but_never_the_growth(self):
        with tempfile.TemporaryDirectory() as d:
            spies = {}
            # the spied fine stage returns None (inert downstream); we count calls only
            rc, _ = self._mocked_main(d, ["--record-fit"], spies=spies)
            spies["measure_swell_knee"].assert_called_once()   # positive control
            spies["measure_nam_fine_power"].assert_called_once()
            spies["measure_h3_growth"].assert_not_called()



def _fake_run(argv):
    """Stand-in for the renderer/ffmpeg seam: publish a deterministic file at the
    destination the command was given (the last argv element), so atomic-publish
    staging names behave like the real binaries."""
    Path(argv[-1]).write_bytes(b"0" * 2048)

class ColdWarmEqualityTest(unittest.TestCase):
    """Cold and warm acquisition agree; the work cache proves identity, not trust."""

    def test_render_cache_cold_then_warm(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = (Path(d) / n for n in ("m.nam", "d.wav", "p.wav"))
            for f in (nam, di, probe):
                f.write_bytes(b"input" * 512)
            work = Path(d) / "w"
            with mock.patch.object(ms, "run", side_effect=_fake_run), \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                cold = ms.render_work(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", cold)
            # seed the warm files; the manifest written by the cold run must match
            for name in ("di_44100.wav", "nam_44100.wav", "probe_m30.wav",
                         "probe_44100.wav", "nam_probe_44100.wav"):
                (work / name).write_bytes(b"0" * 2048)
            with mock.patch.object(ms, "run", side_effect=_fake_run) as run, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                warm = ms.render_work(nam, di, probe, 44100, 44100, work)
            self.assertTrue(warm.get("cached"))
            run.assert_not_called()
            self.assertEqual(cold["nam_out"], warm["nam_out"])

    def test_repeated_swell_acquisition_is_equal(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            work = Path(d) / "w"
            work.mkdir()
            tag = f"{abs(int(round(ms.SWELL_START_DBFS)))}-{abs(int(round(ms.SWELL_STOP_DBFS)))}"
            (work / f"swell_out_{tag}_{ms.SWELL_HZ:g}_44100_"
                    f"{ms.sha256_file(nam)[:12]}.wav").write_bytes(b"0" * 2048)
            levels = _swell_levels(44100)
            y = np.zeros(int((len(levels) * ms.SWELL_STEP_S + 1.0) * 44100))
            for k, lvl in enumerate(levels):     # constant 10 dB gain response
                a = 10.0 ** ((lvl + 10.0) / 20.0)
                i0 = int(round((k * ms.SWELL_STEP_S + ms.SWELL_DISCARD_S) * 44100))
                n = int(round(ms.SWELL_MEASURE_S * 44100))
                t = np.arange(n) / 44100
                y[i0:i0 + n] = a * np.sin(2 * np.pi * ms.SWELL_HZ * t)
            with mock.patch.object(ms, "read_wav", return_value=y), \
                    mock.patch.object(ms, "run", side_effect=_fake_run):
                first = ms.acquire_swell(nam, 44100, work)
                second = ms.acquire_swell(nam, 44100, work)
        self.assertEqual(first, second)          # frozen records: equality is exact
        self.assertAlmostEqual(first.small_signal_gain_db, 10.0, delta=0.5)


class RailMeasurementTest(unittest.TestCase):
    def test_from_result_maps_observations_without_the_verdict(self):
        res = dict(OK_RAIL)
        rec = ms.RailMeasurement.from_result(res)
        self.assertEqual(rec.drop_db, 6.0)
        self.assertEqual(rec.level_db, -20.0)
        self.assertAlmostEqual(rec.delta_db, -1.42)
        self.assertFalse(hasattr(rec, "railed"),
                         "the verdict is policy; the record carries observations only")


class SourceMeasurementsOptionalStagesTest(unittest.TestCase):
    """Rail and HF observations join the bundle; optional stages stay lazy."""

    def _collect(self, **flags):
        with mock.patch.object(ms.m, "rd", return_value=np.zeros(44100 * 2)):
            return ms.SourceMeasurements.collect(
                Path("x.nam"), Path("d.wav"), Path("p.wav"), 44100, 44100, Path("w"),
                render={"nam_out": Path("n.wav"), "probe_out": Path("p.wav")}, **flags)

    def test_rail_and_hf_are_skipped_until_requested(self):
        sm = self._collect()
        self.assertIsNone(sm.rail, "skipped stages are None, not zero/unavailable")
        self.assertIsNone(sm.hf)

    def test_hf_unavailable_is_reported_with_a_reason(self):
        short = np.zeros(100)          # far below the 2 s minimum
        with mock.patch.object(ms.m, "rd", return_value=short):
            sm = ms.SourceMeasurements.collect(
                Path("x.nam"), Path("d.wav"), Path("p.wav"), 44100, 44100, Path("w"),
                render={"nam_out": Path("n.wav"), "probe_out": Path("p.wav")}, want_hf=True)
        self.assertIsNotNone(sm.hf, "requested stage is present")
        self.assertIsNone(sm.hf.ratio_db)      # unavailable ...
        self.assertIn("shorter", sm.hf.reason)  # ... with a reason

    def test_rail_observations_come_from_the_rail_module(self):
        result = dict(OK_RAIL)
        with mock.patch("nam2krig.nam_source_check.check", return_value=result) as spy:
            sm = self._collect(want_rail=True)
        spy.assert_called_once()
        self.assertIsNotNone(sm.rail)
        self.assertAlmostEqual(sm.rail.delta_db, result["delta_db"])
        self.assertFalse(hasattr(sm.rail, "railed"),
                         "the record carries observations; the verdict stays policy")

    def test_fine_power_is_collected_only_with_spec_and_flag(self):
        fine = {"bands": [[100.0, 200.0]], "centres_hz": [150.0], "rate": 44100}
        with mock.patch.object(ms.m, "rd", return_value=np.zeros(44100 * 3)):
            sm = ms.SourceMeasurements.collect(
                Path("x.nam"), Path("d.wav"), Path("p.wav"), 44100, 44100, Path("w"),
                render={"nam_out": Path("n.wav"), "probe_out": Path("p.wav")},
                want_fine=True, fine_spec=fine)
            skipped = ms.SourceMeasurements.collect(
                Path("x.nam"), Path("d.wav"), Path("p.wav"), 44100, 44100, Path("w"),
                render={"nam_out": Path("n.wav"), "probe_out": Path("p.wav")})
            no_spec = ms.SourceMeasurements.collect(
                Path("x.nam"), Path("d.wav"), Path("p.wav"), 44100, 44100, Path("w"),
                render={"nam_out": Path("n.wav"), "probe_out": Path("p.wav")}, want_fine=True)
        self.assertIsNotNone(sm.p_nam_fine, "requested with its spec: acquired")
        self.assertIsNone(skipped.p_nam_fine, "not requested: skipped")
        self.assertIsNone(no_spec.p_nam_fine, "requested without a spec: unavailable")

    def test_acquire_harmonics_adds_one_observation_incrementally(self):
        sentinel = ms.Harmonics(hz=1102.5, level_dbfs=-30.0, nam_rate=44100,
                                fundamental_dbfs=-10.0, h3_dbc=-20.0,
                                window_s=(0.35, 0.95), tone_s=1.2)
        base = self._collect()
        with mock.patch.object(ms, "harmonics", return_value=sentinel) as spy:
            updated = base.acquire_harmonics(Path("x.nam"), 44100, Path("w"), -30.0,
                                             slot="play")
        spy.assert_called_once()
        self.assertIs(updated.harmonics_play, sentinel)
        self.assertIsNone(base.harmonics_play, "the original bundle is untouched")
        self.assertIsNone(updated.harmonics_ref)
        with self.assertRaises(ValueError):
            base.acquire_harmonics(Path("x.nam"), 44100, Path("w"), -30.0, slot="nope")


if __name__ == "__main__":
    unittest.main()

class RendererCacheIdentityTest(unittest.TestCase):
    """Task 13 section B: every work-dir cache family carries the renderer's
    content identity, and a failed render never poisons a later warm build.

    Fake renderers are temporary shell scripts copying deterministic wav files;
    no private fixture is needed for any of these."""

    def _setup(self, d):
        nam = Path(d) / "x.nam"
        nam.write_bytes(b"dummy-model")
        wav_a = Path(d) / "a.wav"
        wav_b = Path(d) / "b.wav"
        ms.wav32(wav_a, ms.tone(44100, 950.0, -30.0), 44100)
        ms.wav32(wav_b, ms.tone(44100, 1300.0, -30.0), 44100)
        return nam, wav_a, wav_b

    def _core(self, d, tag, wav):
        p = Path(d) / f"core_{tag}.sh"
        counter = Path(d) / f"calls_{tag}"
        p.write_text(f'#!/bin/sh\necho x >> "{counter}"\ncp "{wav}" "$3"\n')
        p.chmod(0o755)
        return p, counter

    def _calls(self, counter):
        return len(counter.read_text().splitlines()) if counter.is_file() else 0

    def test_cold_then_warm_same_renderer_reuses_without_re_running(self):
        with tempfile.TemporaryDirectory() as d:
            nam, wav_a, _ = self._setup(d)
            core, counter = self._core(d, "a", wav_a)
            work = Path(d) / "w"
            first = ms.harmonics(nam, 44100, work, nam_core=core)
            second = ms.harmonics(nam, 44100, work, nam_core=core)
            self.assertEqual(self._calls(counter), 1)
            self.assertEqual(first.h3_dbc, second.h3_dbc)
            self.assertEqual(first.fundamental_dbfs, second.fundamental_dbfs)

    def test_a_different_renderer_in_the_same_work_dir_runs_and_matches_cold(self):
        with tempfile.TemporaryDirectory() as d:
            nam, wav_a, wav_b = self._setup(d)
            core_a, cnt_a = self._core(d, "a", wav_a)
            core_b, cnt_b = self._core(d, "b", wav_b)
            core_b2, cnt_b2 = self._core(d, "b2", wav_b)
            work = Path(d) / "w"
            ms.harmonics(nam, 44100, work, nam_core=core_a)
            warm_b = ms.harmonics(nam, 44100, work, nam_core=core_b)
            cold_work = Path(d) / "cold"
            cold_b = ms.harmonics(nam, 44100, cold_work, nam_core=core_b2)
            self.assertEqual(self._calls(cnt_b), 1, "B must run in A's work dir")
            self.assertEqual(self._calls(cnt_b2), 1)
            self.assertEqual(warm_b.h3_dbc, cold_b.h3_dbc)
            self.assertNotEqual(warm_b.h3_dbc, ms.harmonics(
                nam, 44100, Path(d) / "colda", nam_core=core_a).h3_dbc)

    def test_in_place_renderer_replacement_invalidates_the_warm_entry(self):
        with tempfile.TemporaryDirectory() as d:
            nam, wav_a, wav_b = self._setup(d)
            core, _ = self._core(d, "x", wav_a)
            size = core.stat().st_size
            work = Path(d) / "w"
            first = ms.harmonics(nam, 44100, work, nam_core=core)
            # same path, same file size, different bytes: the digest changed
            body = f'#!/bin/sh\ncp "{wav_b}" "$3"\n'
            core.write_text(body + "#" * max(0, size - len(body)))
            self.assertEqual(core.stat().st_size, size)
            second = ms.harmonics(nam, 44100, work, nam_core=core)
            cold_b = ms.harmonics(nam, 44100, Path(d) / "cold", nam_core=core)
            self.assertNotEqual(first.h3_dbc, second.h3_dbc)
            self.assertEqual(second.h3_dbc, cold_b.h3_dbc)

    def test_legacy_manifest_and_legacy_cache_filenames_miss(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = (Path(d) / n for n in ("m.nam", "d.wav", "p.wav"))
            for f in (nam, di, probe):
                f.write_bytes(b"input" * 512)
            work = Path(d) / "w"
            work.mkdir()
            for name in ("di_44100.wav", "nam_44100.wav", "probe_m30.wav",
                         "probe_44100.wav", "nam_probe_44100.wav"):
                (work / name).write_bytes(b"0" * 2048)
            legacy = {"schema": "nam2krig-work/1", "nam": ms.sha256_file(nam),
                      "di": ms.sha256_file(di), "probe": ms.sha256_file(probe),
                      "rate": 44100, "nam_rate": 44100}
            (work / "renders.json").write_text(json.dumps(legacy))
            # legacy-named H3 output must not be served either
            tag = f"{abs(int(round(ms.GAIN_REF_LEVEL_DBFS)))}"
            (work / f"h3_tone_out_{tag}_44100_{ms.sha256_file(nam)[:12]}.wav"
                     ).write_bytes(b"garbage")
            with mock.patch.object(ms, "run", side_effect=_fake_run), \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                ms.render_work(nam, di, probe, 44100, 44100, work)
            manifest = json.loads((work / "renders.json").read_text())
            self.assertEqual(manifest["schema"], "nam2krig-work/2")
            self.assertIn("renderer", manifest)
            core = Path(d) / "core_any.sh"
            core.write_text('#!/bin/sh\nexit 0\n')
            core.chmod(0o755)
            with mock.patch.object(ms, "run", side_effect=_fake_run) as run, \
                    mock.patch.object(ms, "read_wav", return_value=np.zeros(44100)):
                ms.harmonics(nam, 44100, work, nam_core=core)
            run.assert_called_once()

    def test_a_partial_renderer_failure_cannot_mix_cached_audio(self):
        # reviewer's sequence: A populates the cache; B replaces the DI output and
        # then fails on the probe; A must rebuild cold rather than hit a manifest
        # that describes audio the directory no longer holds.
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy-model")
            di = Path(d) / "di.wav"
            probe = Path(d) / "probe.wav"
            ms.wav32(di, ms.tone(44100, 440.0, -20.0), 44100)
            ms.wav32(probe, ms.tone(44100, 1000.0, -30.0), 44100)
            wav_a = Path(d) / "a.wav"
            wav_b = Path(d) / "b.wav"
            ms.wav32(wav_a, ms.tone(44100, 950.0, -30.0), 44100)
            ms.wav32(wav_b, ms.tone(44100, 1300.0, -30.0), 44100)
            core_a, _ = self._core(d, "a", wav_a)
            core_b = Path(d) / "core_b.sh"
            core_b.write_text(f'#!/bin/sh\n'
                              f'case "$2" in *probe*) exit 7;; esac\n'
                              f'cp "{wav_b}" "$3"\n')
            core_b.chmod(0o755)
            work = Path(d) / "w"
            first = ms.render_work(nam, di, probe, 48000, 44100, work, nam_core=core_a)
            self.assertNotIn("cached", first)
            with self.assertRaises(SystemExit):
                ms.render_work(nam, di, probe, 48000, 44100, work, nam_core=core_b)
            again = ms.render_work(nam, di, probe, 48000, 44100, work, nam_core=core_a)
            self.assertNotIn("cached", again,
                             "a partially failed renderer must not leave a warm hit")
            cold = Path(d) / "cold"
            ms.render_work(nam, di, probe, 48000, 44100, cold, nam_core=core_a)
            compared = 0
            for f in sorted(work.glob("*.wav")):
                twin = cold / f.name
                if twin.is_file():
                    self.assertEqual(f.read_bytes(), twin.read_bytes(),
                                     f"{f.name} differs from an independent cold build")
                    compared += 1
            self.assertGreater(compared, 0)

    def test_a_failing_renderer_leaves_no_stale_success(self):
        with tempfile.TemporaryDirectory() as d:
            nam, wav_a, wav_b = self._setup(d)
            core_a, _ = self._core(d, "a", wav_a)
            core_b, cnt_b = self._core(d, "b", wav_b)
            core_b2, _ = self._core(d, "b2", wav_b)
            work = Path(d) / "w"
            ms.harmonics(nam, 44100, work, nam_core=core_a)
            failing = Path(d) / "core_fail.sh"
            failing.write_text('#!/bin/sh\nprintf partial > "$3"\nexit 3\n')
            failing.chmod(0o755)
            with self.assertRaises(SystemExit):
                ms.harmonics(nam, 44100, work, nam_core=failing)
            self.assertEqual(sorted(p.name for p in work.glob("*.part")), [],
                             "staging files must not be left behind")
            recovered = ms.harmonics(nam, 44100, work, nam_core=core_b)
            cold_b = ms.harmonics(nam, 44100, Path(d) / "cold", nam_core=core_b2)
            self.assertEqual(recovered.h3_dbc, cold_b.h3_dbc)
            self.assertEqual(self._calls(cnt_b), 1)


class FineBandPowerFailureModesTest(unittest.TestCase):
    """`fine_band_power` failure modes: unusable spec or a failed render is None, bugs propagate.

    The except was narrowed from bare `Exception` to the spec/read/failure set, so a
    programming error must surface instead of silently disabling the fine stage.
    """

    SPEC = {"bands": [[100.0, 200.0]], "centres_hz": [150.0], "rate": 44100}

    def test_an_empty_or_mismatched_spec_is_none(self):
        self.assertIsNone(measurements.fine_band_power(Path("x.wav"), {"bands": []}))
        self.assertIsNone(measurements.fine_band_power(
            Path("x.wav"), {"bands": [[100.0, 200.0]], "centres_hz": [], "rate": 44100}))

    def test_a_non_default_rate_spec_is_none(self):
        spec = dict(self.SPEC, rate=48000)
        self.assertIsNone(measurements.fine_band_power(Path("x.wav"), spec))

    def test_a_non_dict_spec_is_none(self):
        self.assertIsNone(measurements.fine_band_power(Path("x.wav"), ["not", "a", "spec"]))

    def test_an_unparseable_rate_field_is_none(self):
        spec = dict(self.SPEC, rate="abc")       # int("abc") raises ValueError inside the try
        self.assertIsNone(measurements.fine_band_power(Path("x.wav"), spec))

    def test_a_failed_render_is_none(self):
        with mock.patch.object(m, "rd", side_effect=FileNotFoundError("no render")):
            self.assertIsNone(measurements.fine_band_power(Path("x.wav"), self.SPEC))

    def test_an_unexpected_error_propagates(self):
        with mock.patch.object(m, "rd", side_effect=RuntimeError("bug")), \
                self.assertRaises(RuntimeError):
            measurements.fine_band_power(Path("x.wav"), self.SPEC)
