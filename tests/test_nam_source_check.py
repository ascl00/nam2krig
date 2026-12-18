"""Fast tests for `src/nam2krig/nam_source_check.py` -- no renders by default.

The decision is a pure function; the render is monkeypatched so the cache, the
force path and the threshold re-evaluation are all exercised without the NAM core.
A real-render validation is opt-in with ``NAM_RAIL_RENDER=1``.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
FORTIN = ROOT / "fixtures/01__fortin-cali-di-10.nam"
MESA = ROOT / "fixtures/Mesa 1.nam"
DI = ROOT / "fixtures/di441.wav"


def _load():
    from nam2krig import nam_source_check
    return nam_source_check


nsc = _load()


def fake_raw(rms_0: float, rms_drop: float) -> dict:
    return {"rms_0_db": rms_0, "rms_drop_db": rms_drop,
            "peak_0_db": rms_0 + 4.0, "peak_drop_db": rms_drop + 4.0,
            "crest_0": 4.0, "crest_drop": 4.1, "rate": 48000}


class DecideTest(unittest.TestCase):
    def test_a_linear_source_is_not_railed(self):
        d = nsc.decide(-6.0, 6.0, 1.0)
        self.assertFalse(d["railed"])
        self.assertAlmostEqual(d["slope_db_per_db"], 1.0, places=9)

    def test_a_pinned_source_is_railed(self):
        d = nsc.decide(-0.8, 6.0, 1.0)
        self.assertTrue(d["railed"])
        self.assertAlmostEqual(d["slope_db_per_db"], 0.8 / 6.0, places=6)

    def test_the_threshold_is_the_input_cut_shortfall(self):
        self.assertFalse(nsc.decide(-1.01, 6.0, 1.0)["railed"])
        self.assertTrue(nsc.decide(-0.99, 6.0, 1.0)["railed"])
        self.assertFalse(nsc.decide(-0.8, 6.0, 0.5)["railed"])   # fell 0.8 > 0.5
        self.assertTrue(nsc.decide(-0.8, 6.0, 0.9)["railed"])    # fell 0.8 < 0.9

    def test_a_larger_drop_does_not_change_the_rule(self):
        d = nsc.decide(-0.6, 12.0, 1.0)
        self.assertTrue(d["railed"])
        self.assertAlmostEqual(d["slope_db_per_db"], 0.05, places=9)


class CacheTest(unittest.TestCase):
    def _paths(self, d: Path) -> tuple[Path, Path]:
        nam = d / "m.nam"
        di = d / "di.wav"
        nam.write_bytes(b"not a real nam (measure_pair is mocked)")
        di.write_bytes(b"not a real wav (measure_pair is mocked)")
        return nam, di

    def test_cache_reuse_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            nam, di = self._paths(d)
            cache = d / "cache"
            calls = []

            def fake(*args, **kwargs):
                calls.append(1)
                return fake_raw(-20.0, -25.5)

            with mock.patch.object(nsc, "measure_pair", side_effect=fake):
                a = nsc.check(nam, di, cache_dir=cache)
                b = nsc.check(nam, di, cache_dir=cache)
                c = nsc.check(nam, di, cache_dir=cache, force=True)

            self.assertEqual(len(calls), 2, "one render for the first call, one for --force")
            self.assertAlmostEqual(a["delta_db"], -5.5, places=6)
            self.assertFalse(a["railed"])
            self.assertFalse(a["cached"])
            self.assertTrue(b["cached"])
            self.assertFalse(c["cached"])
            self.assertTrue(any(cache.glob("*.json")))

    def test_threshold_is_re_evaluated_from_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            nam, di = self._paths(d)
            with mock.patch.object(nsc, "measure_pair",
                                   return_value=fake_raw(-20.0, -25.5)):
                strict = nsc.check(nam, di, threshold_db=1.0, cache_dir=d / "cache")
                loose = nsc.check(nam, di, threshold_db=6.0, cache_dir=d / "cache")
            self.assertFalse(strict["railed"])          # fell 5.5 dB for a 6 dB cut
            self.assertTrue(loose["railed"])            # fell < 6 dB
            self.assertTrue(loose["cached"])

    def test_cached_only_never_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            nam, di = self._paths(d)
            with mock.patch.object(nsc, "measure_pair",
                                   return_value=fake_raw(-20.0, -25.5)):
                self.assertIsNone(nsc.cached(nam, di, cache_dir=d / "cache"))
                nsc.check(nam, di, cache_dir=d / "cache")    # writes the cache
            with mock.patch.object(nsc, "measure_pair",
                                   side_effect=AssertionError("render called")):
                got = nsc.cached(nam, di, cache_dir=d / "cache")
            self.assertTrue(got is not None)
            self.assertFalse(got["railed"])

    def test_describe_names_the_rail(self):
        text = nsc.describe({"railed": True, "delta_db": -0.8, "slope_db_per_db": 0.133,
                             "drop_db": 6.0, "level_db": -20.0})
        self.assertIn("RAILED", text)
        self.assertIn("does not respond", text)
        ok = nsc.describe({"railed": False, "delta_db": -5.4, "slope_db_per_db": 0.9,
                           "drop_db": 6.0, "level_db": -20.0})
        self.assertIn("ok", ok)
        self.assertNotIn("RAILED", ok)


@unittest.skipUnless(os.environ.get("NAM_RAIL_RENDER") == "1"
                     and NAM_CORE.is_file() and FORTIN.is_file()
                     and MESA.is_file() and DI.is_file(),
                     "set NAM_RAIL_RENDER=1 with the NAM core and fixtures present")
class RealRenderTest(unittest.TestCase):
    def test_fortin_is_railed_and_mesa_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            fort = nsc.check(FORTIN, DI, cache_dir=Path(tmp) / "c")
            mesa = nsc.check(MESA, DI, cache_dir=Path(tmp) / "c")
        self.assertTrue(fort["railed"], fort)
        self.assertFalse(mesa["railed"], mesa)
        self.assertLess(fort["slope_db_per_db"], 0.3)
        self.assertGreater(mesa["slope_db_per_db"], fort["slope_db_per_db"])


if __name__ == "__main__":
    unittest.main()


class RailCacheRendererIdentityTest(unittest.TestCase):
    """Task 13 section B: the rail cache carries the renderer content identity,
    and changing only the verdict threshold still reuses the measured delta."""

    def test_threshold_only_change_reuses_the_measurement(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "m.nam"
            nam.write_bytes(b"nam")
            di = Path(d) / "d.wav"
            di.write_bytes(b"di")
            calls = []

            def counted(*a, **k):
                calls.append(1)
                return fake_raw(0.0, -1.5)

            with mock.patch.object(nsc, "measure_pair", side_effect=counted), \
                    contextlib.redirect_stdout(io.StringIO()):
                first = nsc.check(nam, di, cache_dir=Path(d) / "cache", threshold_db=1.0)
                second = nsc.check(nam, di, cache_dir=Path(d) / "cache", threshold_db=5.0)
            self.assertFalse(first["cached"])
            self.assertTrue(second["cached"], "the delta is reused across thresholds")
            self.assertEqual(len(calls), 1, "only one measurement for both verdicts")
            self.assertNotEqual(first["railed"], second["railed"],
                                "the verdict still follows the threshold")

    def test_renderer_identity_is_part_of_the_rail_key(self):
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "m.nam"
            nam.write_bytes(b"nam")
            di = Path(d) / "d.wav"
            di.write_bytes(b"di")
            cache = Path(d) / "cache"
            pa = nsc.cache_path(nam, di, cache_dir=cache, renderer="a" * 64)
            pb = nsc.cache_path(nam, di, cache_dir=cache, renderer="b" * 64)
            self.assertNotEqual(pa, pb, "renderer identity is part of the rail key")
            default = nsc.cache_path(nam, di, cache_dir=cache)
            self.assertEqual(default.parent, cache)
            self.assertNotIn(default.name, (pa.name, pb.name))


class NamRateFallbackTest(unittest.TestCase):
    """The rate fallback is narrow: only an unreadable/uninspectable model assumes the default.

    A programming error inside the inspection must surface, not silently become a
    wrong sample rate (the except was narrowed from bare `Exception`).
    """

    def test_a_missing_file_assumes_the_default_rate(self):
        self.assertEqual(nsc._nam_rate(Path("/nonexistent/no-such-model.nam")), nsc.DEFAULT_RATE)

    def test_a_directory_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(nsc._nam_rate(Path(d)), nsc.DEFAULT_RATE)

    def test_an_unexpected_error_propagates(self):
        with mock.patch.object(nsc, "inspect_file", side_effect=RuntimeError("bug")), \
                self.assertRaises(RuntimeError):
            nsc._nam_rate(Path("x.nam"))
