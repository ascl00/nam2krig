from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import numpy as np
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from unittest import mock

from nam2krig import calibration
from nam2krig import converter
from nam2krig import n1_measure as m
from nam2krig import nam_source_check as nsc

from support import DI, NAM, nk, PROBE, ROOT, TABLE


class PreflightTest(unittest.TestCase):
    """A missing tool or input file must be a clean refusal (exit 2), never a subprocess traceback."""

    def _main(self, d, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(Path(d) / "x.nam"), "--out", str(Path(d) / "x.krig"),
                          *extra])
        return rc, buf.getvalue()

    def test_missing_ffmpeg_is_a_clean_refusal(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("shutil.which", return_value=None):
            rc, text = self._main(d)
        self.assertEqual(rc, 2)
        self.assertIn("ffmpeg is not on PATH", text)

    def test_missing_probe_is_a_clean_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"
            con.write_bytes(b"x" * 16)
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(Path(d) / "nope.wav"))
        self.assertEqual(rc, 2)
        self.assertIn("--probe not found", text)

    def test_missing_nam_core_is_a_clean_refusal(self):
        # The override is a requested value, so the CLI option is the injection
        # point: no module global is touched (task 03: no sticky overrides).
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"
            con.write_bytes(b"x" * 16)
            probe = Path(d) / "p.wav"
            probe.write_bytes(b"x" * 16)
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(probe),
                                      "--nam-core", str(Path(d) / "no_render"))
        self.assertEqual(rc, 2)
        self.assertIn("NAM core render binary not found", text)

    def test_record_json_skips_render_preflight(self):
        # a supplied record never renders: the probe and the NAM core are not required,
        # so the run proceeds to S0 and stops at the (dummy) NAM instead. The missing
        # --nam-core proves the render preflight really was skipped.
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"
            con.write_bytes(b"x" * 16)
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps({"record_db": [0.0] * 256}))
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(Path(d) / "nope.wav"),
                                      "--record-json", str(rec),
                                      "--nam-core", str(Path(d) / "no_render"))
        self.assertEqual(rc, 2)
        self.assertIn("NAM not found", text)


class RequestStateTest(unittest.TestCase):
    """Task 03: parsing is separated from per-run state.

    `parse_request` yields a frozen typed request; `_run` derives effective
    settings without mutating it; consecutive `main()` calls in one process
    each see their own defaults (no sticky module-global overrides).
    """

    def test_parse_request_is_frozen_and_keeps_omitted_values(self):
        with tempfile.TemporaryDirectory() as d:
            req = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                    "--out", str(Path(d) / "a.krig")])
        self.assertIsNone(req.instrument)      # a custom container may supply it later
        self.assertIsNone(req.container)
        self.assertIsNone(req.nam_core)        # None means: the repository default
        self.assertIsNone(req.report_json)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            req.cab = "off"                    # frozen: effective settings are never
                                                # written back onto the request

    def test_equals_style_and_spaced_forms_parse_identically(self):
        base = ["--nam", "a.nam", "--out", "a.krig", "--gain", "flat", "--ds", "12288"]
        spaced = nk.parse_request(base)
        equals = nk.parse_request(["--nam=a.nam", "--out=a.krig", "--gain=flat",
                                   "--ds=12288"])
        self.assertEqual(spaced, equals)

    def test_resolve_paths_derives_once_and_honours_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            req = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                    "--out", str(Path(d) / "a.krig")])
            paths = nk.resolve_paths(req)
            self.assertEqual(paths.out, Path(d) / "a.krig")
            self.assertEqual(paths.report_json, Path(d) / "a.krig.json")
            self.assertEqual(paths.provenance, Path(d) / "a.krig.provenance.txt")
            self.assertEqual(paths.work, Path(d) / "a_work")
            self.assertTrue(paths.build.name.startswith(".a.krig."))

            req2 = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                     "--out", str(Path(d) / "a.krig"),
                                     "--json", str(Path(d) / "report.json"),
                                     "--work", str(Path(d) / "w")])
            paths2 = nk.resolve_paths(req2)
            self.assertEqual(paths2.report_json, Path(d) / "report.json")
            self.assertEqual(paths2.work, Path(d) / "w")

    @unittest.skipUnless(nk.NAM_CORE.is_file(), "the NAM core renderer is absent")
    def test_consecutive_calls_do_not_leak_an_override(self):
        # Call 1 overrides the renderer with a missing path and fails cleanly.
        # Call 2 (same process, no override) must see its own defaults: the
        # render preflight passes and the run stops at the dummy NAM instead.
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"
            con.write_bytes(b"x" * 16)
            probe = Path(d) / "p.wav"
            probe.write_bytes(b"x" * 16)

            def run(*extra):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), mock.patch("shutil.which",
                                                                 return_value="/fake/ffmpeg"):
                    rc = nk.main_legacy(["--nam", str(Path(d) / "x.nam"),
                                  "--out", str(Path(d) / "x.krig"),
                                  "--di", str(di), "--container", str(con),
                                  "--probe", str(probe), *extra])
                return rc, buf.getvalue()

            rc1, text1 = run("--nam-core", str(Path(d) / "missing_render"))
            self.assertEqual(rc1, 2)
            self.assertIn("NAM core render binary not found", text1)

            rc2, text2 = run()
            self.assertEqual(rc2, 2)
            self.assertIn("NAM not found", text2)
            self.assertNotIn("render binary not found", text2)

    @unittest.skipUnless(NAM.is_file() and TABLE.is_file(), "fixtures absent")
    def test_custom_report_path_lands_where_asked(self):
        if not (DI.is_file() and PROBE.is_file()):
            self.skipTest("DI/probe absent")
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps(
                {"record_db": calibration.load_table(TABLE, 44100)["reference_record_db"]}))
            out = Path(d) / "rig.krig"
            custom = Path(d) / "nested" / "report.json"
            custom.parent.mkdir()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out),
                              "--di", str(DI), "--record-json", str(rec),
                              "--json", str(custom)])
            self.assertEqual(rc, 0, buf.getvalue()[-500:])
            self.assertTrue(custom.is_file())
            report = json.loads(custom.read_text())
            self.assertEqual(report["output"]["path"], str(out))
            self.assertTrue(out.is_file())
            # the default sibling name was not used
            self.assertFalse((Path(d) / "rig.krig.json").exists())


class OutputPathTest(unittest.TestCase):
    """Output paths must be distinct from each other and from inputs."""

    def test_report_cannot_overwrite_rig_or_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "amp.krig"
            prov = Path(d) / "amp.krig.provenance.txt"
            prov.write_text("keep")
            link = Path(d) / "alias.json"
            link.symlink_to(out)  # Also check aliases before the target exists.
            hard = Path(d) / "hard.json"
            hard.hardlink_to(prov)
            for report in (out, prov, link, hard):
                with self.subTest(report=report):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out),
                                      "--json", str(report)])
                    self.assertEqual(rc, 2, buf.getvalue())
                    self.assertIn("Choose separate output paths", buf.getvalue())
                    self.assertFalse(out.exists())
                    self.assertEqual(prov.read_text(), "keep")

    def test_refusal_leaves_an_existing_output_alone(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "keep.krig"
            out.write_text("sentinel")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(Path(d) / "x.nam"), "--out", str(out),
                              "--di", str(Path(d) / "nope.wav"), "--gain", "flat",
                              "--cell", "high"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertEqual(out.read_text(), "sentinel")

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_out_must_not_be_the_nam(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--out", str(NAM), "--cab", "off"])
        self.assertEqual(rc, 2, buf.getvalue())
        self.assertIn("would overwrite an input", buf.getvalue())
        self.assertIn("--nam", buf.getvalue())

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_out_must_not_be_the_di(self):
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"not really a wav")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(di), "--di", str(di),
                              "--cab", "off"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertIn("--di", buf.getvalue())
            self.assertEqual(di.read_bytes(), b"not really a wav")

    def test_out_must_not_be_the_table(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--out", str(TABLE), "--cab", "off"])
        self.assertEqual(rc, 2, buf.getvalue())
        self.assertIn("--table", buf.getvalue())


class RendererOverrideTest(unittest.TestCase):
    """`--nam-core` is a requested value that reaches every render explicitly.

    Task 03 replaced the sticky module-global override with an explicit
    parameter: `_run` resolves the renderer once and passes it to the render
    helpers, the rail check (`nam_source_check`) and the preflight. Nothing is
    written back to a global, so consecutive runs in one process each see their
    own defaults.
    """

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_nam_core_override_is_honoured_and_never_sticks(self):
        saved = (nk.NAM_CORE, nsc.NAM_CORE)
        try:
            with tempfile.TemporaryDirectory() as d:
                core = Path(d) / "render"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc = nk.main_legacy(["--nam", str(NAM), "--gain", "flat", "--cell", "high",
                                  "--out", str(Path(d) / "x.krig"), "--nam-core", str(core)])
                # `main` turns a Refusal into status 2 (it is the CLI wrapper)
                self.assertEqual(rc, 2, buf.getvalue())
                self.assertIn("NAM core render binary not found", buf.getvalue())
                # the refusal names the *requested* renderer, not the default one
                self.assertIn(str(core), buf.getvalue())
            # neither module global was touched: a second run in this process
            # sees its own (repository) default
            self.assertEqual(nk.NAM_CORE, saved[0])
            self.assertEqual(nsc.NAM_CORE, saved[1])
        finally:
            nk.NAM_CORE, nsc.NAM_CORE = saved

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_override_reaches_the_rail_check_as_a_parameter(self):
        """The rail check receives the resolved renderer as an argument."""
        sentinel = RuntimeError("stop-here")
        with tempfile.TemporaryDirectory() as d:
            core = Path(d) / "render"
            core.write_bytes(b"#!/bin/sh\nexit 0\n")  # preflight only checks existence
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                    mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav"}), \
                    mock.patch.object(nsc, "check", side_effect=sentinel) as spy, self.assertRaises(RuntimeError):
                nk.main_legacy(["--nam", str(NAM), "--cab", "off", "--gain", "flat",
                         "--cell", "high", "--out", str(Path(d) / "x.krig"),
                         "--nam-core", str(core)])
        self.assertTrue(spy.called)
        self.assertEqual(spy.call_args.kwargs.get("nam_core"), core)


class StandaloneGuardTest(unittest.TestCase):
    """Structural guards: the shipped tree depends on nothing external.

    These tests pin the dependency surface itself instead of scanning for
    particular third-party names: every import in the entry script, src/nam2krig/
    and src/tonekemper/ must resolve to the Python stdlib, numpy, or code inside
    this repository, and the render stage may execute only the NAM core `render`
    and `ffmpeg`.
    """

    def test_shipped_modules_import_only_stdlib_numpy_and_local_code(self):
        import ast
        allowed = set(sys.stdlib_module_names) | {"numpy"}
        local = {p.stem for p in (ROOT / "src" / "nam2krig").glob("*.py")}
        local |= {p.stem for p in (ROOT / "src" / "tonekemper").glob("*.py")}
        local |= {"tonekemper", "nam2krig"}
        offenders = []
        paths = [ROOT / "nam_to_krig.py"] \
            + sorted((ROOT / "src" / "nam2krig").glob("*.py")) \
            + sorted((ROOT / "src" / "tonekemper").glob("*.py"))
        for path in paths:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module.split(".")[0]]
                else:
                    continue
                for mod in mods:
                    if mod not in allowed and mod not in local:
                        offenders.append(f"{path.name}: {mod}")
        self.assertEqual(
            offenders, [],
            "shipped modules import non-stdlib, non-numpy, non-local code: "
            + "; ".join(sorted(set(offenders))))

    def test_render_stage_only_calls_the_nam_core_and_ffmpeg(self):
        recorded = []

        def fake(cmd, **kwargs):
            recorded.append([str(c) for c in cmd])
            Path(str(cmd[-1])).write_bytes(b"0" * 64)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(m, "rd", return_value=np.full(8 * 44100, 0.1)), \
                mock.patch.object(subprocess, "run", side_effect=fake):
            converter.render_nam(NAM, DI, PROBE, 48000, 44100, Path(d))
        heads = {cmd[0] for cmd in recorded}
        self.assertEqual(heads, {"ffmpeg", str(nk.NAM_CORE)})
        self.assertTrue(any(cmd[0] == str(nk.NAM_CORE) for cmd in recorded))


if __name__ == "__main__":
    unittest.main()
