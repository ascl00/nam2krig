"""Unit coverage for the measure renderer/spectrum owners.

Covers render cache identity, warm reuse, invalidation before a failed partial
render, and spectral grid/held-above-support/availability distinctions without
requiring the private NAM renderer binary.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nam2krig.measure import renderer, spectrum


def _write_audio(path: Path, size: int = 4096) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


class RendererCacheTests(unittest.TestCase):
    def _fake_run(self, cmd):
        # ffmpeg destination is the final argument.
        _write_audio(Path(cmd[-1]))

    def _fake_render(self, core, nam, src, out):
        _write_audio(out)

    def test_cold_then_warm_cache_and_renderer_identity(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            nam = d / "m.nam"
            di = d / "di.wav"
            probe = d / "probe.wav"
            core = d / "render"
            for p, data in ((nam, b"nam"), (di, b"di"), (probe, b"probe"),
                            (core, b"core")):
                p.write_bytes(data)
            work = d / "work"
            with mock.patch.object(renderer, "run", side_effect=self._fake_run) as run, \
                    mock.patch.object(renderer, "_render_with_core",
                                      side_effect=self._fake_render), \
                    mock.patch.object(renderer, "rd", return_value=np.ones(1000)):
                renderer.render_work(nam, di, probe, 48000, 44100, work,
                                     nam_core=core)
                self.assertEqual(run.call_count, 3)
                manifest = json.loads((work / "renders.json").read_text())
                self.assertEqual(manifest["schema"], "nam2krig-work/2")
                self.assertEqual(manifest["renderer"],
                                 renderer.renderer_identity(core))
                warm = renderer.render_work(nam, di, probe, 48000, 44100, work,
                                            nam_core=core)
                self.assertTrue(warm.get("cached"))
                self.assertEqual(run.call_count, 3)

                # A different renderer identity must miss the cache.
                core.write_bytes(b"different-core")
                renderer.render_work(nam, di, probe, 48000, 44100, work,
                                     nam_core=core)
                self.assertEqual(run.call_count, 6)

    def test_partial_failure_invalidates_manifest_and_recovers(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            nam, di, probe, core = (d / "m.nam", d / "di.wav", d / "probe.wav",
                                    d / "render")
            for p, data in ((nam, b"nam"), (di, b"di"), (probe, b"probe"),
                            (core, b"core")):
                p.write_bytes(data)
            work = d / "work"
            calls = {"n": 0}

            def failing_run(cmd):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise SystemExit("render failed midway")
                _write_audio(Path(cmd[-1]))

            with mock.patch.object(renderer, "run", side_effect=failing_run), \
                    mock.patch.object(renderer, "_render_with_core",
                                      side_effect=self._fake_render), \
                    mock.patch.object(renderer, "rd", return_value=np.ones(1000)), \
                    self.assertRaises(SystemExit):
                renderer.render_work(nam, di, probe, 48000, 44100, work,
                                     nam_core=core)
            # No warm manifest can survive a partial render.
            self.assertFalse((work / "renders.json").exists())

            with mock.patch.object(renderer, "run", side_effect=self._fake_run), \
                    mock.patch.object(renderer, "_render_with_core",
                                      side_effect=self._fake_render), \
                    mock.patch.object(renderer, "rd", return_value=np.ones(1000)):
                out = renderer.render_work(nam, di, probe, 48000, 44100, work,
                                           nam_core=core)
            self.assertFalse(out.get("cached", False))
            self.assertTrue((work / "renders.json").is_file())

    def test_renderer_identity_distinguishes_content_not_path(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            a, b = d / "a", d / "b"
            a.write_bytes(b"same")
            b.write_bytes(b"same")
            self.assertEqual(renderer.renderer_identity(a),
                             renderer.renderer_identity(b))
            b.write_bytes(b"changed")
            self.assertNotEqual(renderer.renderer_identity(a),
                                renderer.renderer_identity(b))


class SpectrumTests(unittest.TestCase):
    def test_frequency_grid_and_held_curve(self):
        self.assertAlmostEqual(spectrum.BIN_HZ, 44100.0 / 512.0, places=12)
        from nam2krig.measure.source import KNEE_HZ
        self.assertAlmostEqual(KNEE_HZ[41], 41 * 44100.0 / 512.0)
        curve = [None] + [10.0] * 179 + [0.0] * 76
        held = spectrum._held(curve)
        self.assertEqual(len(held), 256)
        self.assertEqual(held[0], 0.0)
        for k in range(1, 180):
            self.assertAlmostEqual(held[k], 10.0, places=6)
        for k in range(180, 256):
            self.assertAlmostEqual(held[k], 10.0, places=6)

    def test_hf_ratio_short_render_is_unavailable_with_reason(self):
        with mock.patch.object(spectrum, "rd", return_value=np.zeros(100)):
            ratio, reason = spectrum.hf_ratio(Path("unused.wav"), 44100)
        self.assertIsNone(ratio)
        self.assertIn("shorter", reason)

    def test_fine_band_power_rejects_unusable_spec(self):
        self.assertIsNone(spectrum.fine_band_power(Path("unused.wav"), {}))
        self.assertIsNone(spectrum.fine_band_power(
            Path("unused.wav"), {"bands": [[1, 2]], "centres_hz": [1],
                                 "rate": 48000}))

    def test_knee_from_levels_is_unavailable_not_zero(self):
        gss, knee, comp30 = spectrum.knee_from_levels([-60.0, -58.0], [0.0, 0.0])
        self.assertIsNone(gss)
        self.assertIsNone(knee)
        self.assertIsNone(comp30)


if __name__ == "__main__":
    unittest.main()
