"""Task 93G default-switch and compatibility tests.

These tests pin the public default path: ordinary CLI/API conversions route to
the validated single-cell pipeline for both Direct and C80, legacy strategies
are refused clearly instead of falling back, and the old converter entry points
are trapped so accidental execution fails immediately.  Fixture-backed cases
use the redistributable synthetic harness and skip cleanly when the private
reference DI/probe fixtures are absent.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from nam2krig import attempts
from nam2krig import converter
from nam2krig import dense_single_cell
from nam2krig import decisions
from nam2krig import dense_asset_v2 as v2
from nam2krig import single_cell_cli as cli
from nam2krig import single_cell_pipeline as pipe
from nam2krig.dense_types import KNEE_BINS
from nam2krig.errors import Refusal

from support import nk
from test_single_cell_integration import SyntheticHarness, _Base, _calibration


def _fake_result(status="normal", *, refusal=None, error=None):
    trace = {
        "schema": pipe.REPORT_SCHEMA,
        "schema_version": pipe.REPORT_SCHEMA_VERSION,
        "status": status,
        "warnings": [],
        "refusal": refusal,
        "error": error,
        "terminal_reason": None,
        "result": ({"route": "C80", "effective_gain": 6000,
                    "rig_sha256": "0" * 64} if status in ("normal", "warning") else None),
        "output": ({"rig_sha256": "0" * 64} if status in ("normal", "warning") else None),
    }
    return pipe.BuildResult(
        status=status, exit_code={"normal": 0, "warning": 0, "refused": 2, "error": 1}[status],
        trace=trace, outcome=None, warnings=(), refusal=refusal, error=error,
        rig_path=("/tmp/fake.krig" if status in ("normal", "warning") else None),
        report_path="/tmp/fake.krig.json",
        rig_sha256=("0" * 64 if status in ("normal", "warning") else None),
    )


def _legacy_traps():
    """Patch every legacy entry point/selection seam so accidental use fails."""
    return [
        mock.patch.object(converter, "convert_legacy",
                          side_effect=AssertionError("legacy convert_legacy invoked")),
        mock.patch.object(converter, "load_inputs",
                          side_effect=AssertionError("legacy load_inputs invoked")),
        mock.patch.object(converter, "select_and_compose",
                          side_effect=AssertionError("legacy selection invoked")),
        mock.patch.object(converter, "apply_single_cell",
                          side_effect=AssertionError("legacy 89D single-cell invoked")),
        mock.patch.object(attempts, "compose_attempt",
                          side_effect=AssertionError("legacy compose invoked")),
        mock.patch.object(decisions, "decide_cabinet",
                          side_effect=AssertionError("legacy cabinet decision invoked")),
        mock.patch.object(dense_single_cell, "apply",
                          side_effect=AssertionError("legacy 89D apply invoked")),
    ]


@contextlib.contextmanager
def _no_legacy():
    patchers = _legacy_traps()
    for p in patchers:
        p.start()
    try:
        yield
    finally:
        for p in reversed(patchers):
            p.stop()


class ParserAndRoutingCleanTests(unittest.TestCase):
    """Fixture-free routing, packaging and compatibility checks."""

    def test_root_and_installed_cli_share_one_parser_and_request_constructor(self):
        self.assertIs(nk.build_parser, cli.build_parser)
        self.assertIs(nk.parse_request, cli.parse_request)
        args = ["--nam", "a.nam", "--out", "a.krig"]
        req = nk.parse_request(args)
        self.assertEqual(req, cli.parse_request(args))
        self.assertEqual(req.ds, 8192)             # validated N default rung
        self.assertEqual(req.cab, "auto")
        self.assertIsNone(req.dense_drive)
        self.assertFalse(req.single_cell)
        self.assertTrue(nk.parse_request([*args, "--single-cell"]).single_cell)
        self.assertEqual(nk.parse_request([*args, "--single-cell"]).ds, 8192)
        # explicit legacy flags still parse (so the pipeline can refuse them)
        self.assertIs(nk.parse_request([*args, "--no-dense-drive"]).dense_drive, False)
        # parser description documents the default single-cell pipeline
        text = nk.build_parser().format_help()
        self.assertIn("validated single-cell pipeline", text)
        self.assertIn("no runtime fallback", text)
        # packaging wiring exposes the installed public command
        pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        self.assertIn("[project.scripts]", pyproject)
        self.assertIn('nam2krig = "nam2krig.single_cell_cli:main"', pyproject)

    def test_root_and_module_cli_route_defaults_to_single_cell_pipeline(self):
        out, err = io.StringIO(), io.StringIO()
        with _no_legacy(), \
                mock.patch.object(cli, "convert", return_value=_fake_result()) as spy:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc_root = nk.main(["--nam", "a.nam", "--out", "a.krig"])
            rc_mod = cli.main(["--nam", "a.nam", "--out", "a.krig"],
                              stdout=out, stderr=err)
        self.assertEqual((rc_root, rc_mod), (0, 0))
        self.assertEqual(spy.call_count, 2)
        self.assertIn("warnings=0 diagnostics=0", out.getvalue())
        self.assertEqual(err.getvalue(), "")

    def test_root_and_module_cli_present_refusal_and_error_exit_behavior(self):
        refusal = {"stage": "outcome", "code": "incompatible_explicit_request",
                   "reason": "clear refusal", "status": "refused"}
        err = io.StringIO()
        with _no_legacy(), \
                mock.patch.object(cli, "convert", return_value=_fake_result(
                    "refused", refusal=refusal)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = nk.main(["--nam", "a.nam", "--out", "a.krig"])
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED [outcome/incompatible_explicit_request]: clear refusal",
                      out.getvalue())
        self.assertIn("REFUSED [outcome/incompatible_explicit_request]: clear refusal",
                      err.getvalue())
        self.assertNotIn("built ", out.getvalue())
        error = {"stage": "verification", "code": "io_error", "reason": "disk full"}
        with _no_legacy(), \
                mock.patch.object(cli, "convert", return_value=_fake_result(
                    "error", error=error)):
            out2, err2 = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
                rc2 = nk.main(["--nam", "a.nam", "--out", "a.krig"])
        self.assertEqual(rc2, 1)
        self.assertIn("ERROR [verification/io_error]: disk full", out2.getvalue())
        self.assertIn("ERROR [verification/io_error]: disk full", err2.getvalue())

    def test_converter_convert_routes_ordinary_default_and_preserves_contract(self):
        with tempfile.TemporaryDirectory() as td:
            req = nk.parse_request(["--nam", str(Path(td) / "x.nam"),
                                    "--out", str(Path(td) / "x.krig")])
            for flag in (False, True):
                request = replace(req, single_cell=flag)
                with self.subTest(single_cell=flag), _no_legacy(), \
                        mock.patch.object(pipe, "convert",
                                          return_value=_fake_result()) as spy:
                    self.assertEqual(converter.convert(request), 0)
                    spy.assert_called_once_with(request)
            refusal = {"stage": "outcome", "code": "x", "reason": "refused reason",
                       "status": "refused"}
            with _no_legacy(), \
                    mock.patch.object(pipe, "convert",
                                      return_value=_fake_result("refused",
                                                                refusal=refusal)), \
                    self.assertRaisesRegex(Refusal, "refused reason"):
                converter.convert(req)
            with _no_legacy(), \
                    mock.patch.object(pipe, "convert",
                                      return_value=_fake_result(
                                          "error", error={"reason": "io failure"})), \
                    self.assertRaisesRegex(Refusal, "io failure"):
                converter.convert(req)

    def test_incompatible_legacy_options_refused_clearly_no_rig_no_legacy(self):
        expected = {
            ("--dense-drive",): "incompatible_explicit_request",
            ("--no-dense-drive",): "incompatible_explicit_request",
            ("--drive-correction",): "incompatible_explicit_request",
            ("--gain", "flat"): "incompatible_explicit_request",
            ("--cell", "clean"): "incompatible_explicit_request",
            ("--ds", "14336"): "incompatible_explicit_request",
            ("--fixed-gain", "6000"): "incompatible_explicit_request",
            ("--force",): "force_override_not_supported",
            ("--strict-envelope",): "strict_envelope_not_supported_in_single_cell",
            ("--drive", "cool"): "incompatible_explicit_request",
            ("--volume-db", "1"): "incompatible_explicit_request",
            ("--gate", "0"): "incompatible_explicit_request",
            ("--h3-offset-db", "1"): "incompatible_explicit_request",
            ("--no-hot-clean",): "incompatible_explicit_request",
            ("--clean-ds", "12288"): "incompatible_explicit_request",
            ("--record-fit",): "incompatible_explicit_request",
            ("--fit-record",): "incompatible_explicit_request",
            ("--cab", "flat"): "explicit_flat_cabinet_unsupported_pending_validation",
        }
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rec = d / "rec.json"
            rec.write_text("{}")
            container = d / "c.krig"
            container.write_bytes(b"x")
            extra_paths = [
                (("--record-json", str(rec)), "unsupported_supplied_record_pending_validation"),
                (("--record-eq-json", str(rec)), "incompatible_explicit_request"),
                (("--container", str(container)), "custom_container_unsupported"),
                (("--asset-root", str(d)), "incompatible_explicit_request"),
            ]
            cases = [(opts, code) for opts, code in expected.items()] + extra_paths
            for index, (opts, code) in enumerate(cases):
                with self.subTest(opts=opts):
                    out = d / f"out{index}.krig"
                    sout, serr = io.StringIO(), io.StringIO()
                    with _no_legacy(), contextlib.redirect_stdout(sout), \
                            contextlib.redirect_stderr(serr):
                        rc = nk.main(["--nam", str(d / "missing.nam"),
                                      "--out", str(out), *opts])
                    self.assertEqual(rc, 2, (sout.getvalue(), serr.getvalue()))
                    self.assertIn("REFUSED [", sout.getvalue())
                    self.assertIn(f"/{code}]", sout.getvalue())
                    self.assertIn(f"/{code}]", serr.getvalue())
                    self.assertFalse(out.exists())
                    report = json.loads((d / f"out{index}.krig.json").read_text())
                    self.assertEqual(report["status"], "refused")
                    self.assertEqual(report["refusal"]["code"], code)
                    self.assertIsNone(report["output"])

    def test_single_cell_and_strict_record_are_compatible_and_supported_options_pass(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # --single-cell is a redundant spelling: the same refusal path (missing NAM)
            # is reached without any incompatible-option refusal.
            for index, extra in enumerate(([], ["--single-cell"],
                                            ["--strict-record"],
                                            ["--strict-rail"],
                                            ["--no-metadata"],
                                            ["--instrument", "guitar"],
                                            ["--cab", "off"])):
                with self.subTest(extra=extra):
                    out = d / f"s{index}.krig"
                    sout, serr = io.StringIO(), io.StringIO()
                    with _no_legacy(), contextlib.redirect_stdout(sout), \
                            contextlib.redirect_stderr(serr):
                        rc = nk.main(["--nam", str(d / "missing.nam"),
                                      "--out", str(out), *extra])
                    self.assertEqual(rc, 2)
                    self.assertIn("REFUSED [outcome/missing_nam]", sout.getvalue())
                    self.assertNotIn("incompatible_explicit_request", sout.getvalue())
                    self.assertFalse(out.exists())

    def test_explicit_validated_c80_preset_is_accepted_as_supported_option(self):
        if not (Path(__file__).resolve().parents[1] / "fixtures" / "cabs" /
                "synthetic-generic-4x12-v1.kpreset").is_file():
            self.skipTest("C80 preset fixture absent")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            c80 = (Path(__file__).resolve().parents[1] / "fixtures" / "cabs" /
                   "synthetic-generic-4x12-v1.kpreset")
            sout, serr = io.StringIO(), io.StringIO()
            with _no_legacy(), contextlib.redirect_stdout(sout), \
                    contextlib.redirect_stderr(serr):
                rc = nk.main(["--nam", str(d / "missing.nam"),
                              "--out", str(d / "x.krig"), "--cab", "on",
                              "--cab-preset", str(c80)])
            self.assertEqual(rc, 2)
            self.assertIn("REFUSED [outcome/missing_nam]", sout.getvalue())


class FixtureBackedDefaultTests(_Base):
    """End-to-end CLI/API defaults through the validated pipeline (fixture-gated)."""

    def _argv(self, req):
        args = [
            "--nam", str(req.nam), "--out", str(req.out),
            "--di", str(req.di), "--probe", str(req.probe),
            "--table", str(req.table), "--nam-core", str(req.nam_core),
            "--work", str(req.work), "--cab", req.cab,
        ]
        if req.report_json is not None:
            args += ["--json", str(req.report_json)]
        if req.verbose:
            args.append("--verbose")
        if req.strict_rail:
            args.append("--strict-rail")
        if req.instrument is not None:
            args += ["--instrument", req.instrument]
        return args

    def _root_cli(self, argv, services):
        out, err = io.StringIO(), io.StringIO()
        with _no_legacy(), \
                mock.patch.object(cli, "convert",
                                  side_effect=lambda request, **kwargs: orig_convert(
                                      request, services=services)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = nk.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _module_cli(self, argv, services):
        out, err = io.StringIO(), io.StringIO()
        with _no_legacy(), \
                mock.patch.object(cli, "convert",
                                  side_effect=lambda request, **kwargs: orig_convert(
                                      request, services=services)):
            rc = cli.main(argv, stdout=out, stderr=err)
        return rc, out.getvalue(), err.getvalue()

    def _api_convert(self, req, services):
        with _no_legacy(), \
                mock.patch.object(pipe, "convert",
                                  side_effect=lambda request: orig_convert(
                                      request, services=services)):
            return converter.convert(req)

    def _route_harness(self, route):
        sub = self.tmp / route
        sub.mkdir()
        meta = {"gear_type": "amp"} if route == "Direct" else None
        h = SyntheticHarness(sub, metadata=meta)
        hf = 2.0 if route == "Direct" else -12.0
        return h, hf

    def test_default_cli_and_api_success_both_routes(self):
        for route in ("C80", "Direct"):
            with self.subTest(route=route):
                h, hf = self._route_harness(route)
                svc = h.services(route, hf=hf)
                req = h.request(out_name=f"{route}.krig")
                rc, out, err = self._root_cli(self._argv(req), svc)
                self.assertEqual(rc, 0, (out, err))
                self.assertEqual(err, "")
                self.assertIn("warnings=0 diagnostics=0", out)
                self.assertTrue(req.out.is_file())
                report = json.loads(Path(str(req.out) + ".json").read_text())
                self.assertEqual(report["schema"], pipe.REPORT_SCHEMA)
                self.assertEqual(report["status"], "normal")
                self.assertEqual(report["result"]["route"], route)
                root_bytes = req.out.read_bytes()
                # module CLI produces matching presentation and bytes
                req2 = h.request(out_name=f"{route}_mod.krig")
                rc2, out2, err2 = self._module_cli(self._argv(req2), svc)
                self.assertEqual((rc2, err2), (0, ""))
                self.assertIn("warnings=0 diagnostics=0", out2)
                self.assertEqual(req2.out.read_bytes(), root_bytes)
                # Python default API: converter.convert returns 0 and builds same bytes
                req3 = h.request(out_name=f"{route}_api.krig")
                self.assertEqual(self._api_convert(req3, svc), 0)
                self.assertEqual(req3.out.read_bytes(), root_bytes)

    def test_default_diagnostics_only_both_routes_cli_verbose_and_api_parity(self):
        for route in ("C80", "Direct"):
            with self.subTest(route=route):
                h, hf = self._route_harness(route)
                base = v2.predict_base_v2(_calibration(), route, 6000)
                target = [0.0] * 256
                for k in range(1, 256):
                    target[k] = float(base.values[k]) + (30.0 if k >= 128 else 0.0)
                svc = h.services(route, hf=hf, target=target)
                quiet = h.request(out_name=f"{route}_quiet.krig")
                rc, out, err = self._root_cli(self._argv(quiet), svc)
                self.assertEqual(rc, 0, (out, err))
                self.assertEqual(err, "")
                self.assertIn("warnings=0 diagnostics=1", out)
                verbose = h.request(out_name=f"{route}_verbose.krig", verbose=True)
                rc_v, out_v, err_v = self._root_cli(self._argv(verbose), svc)
                self.assertEqual((rc_v, err_v), (0, ""))
                self.assertIn("DIAGNOSTIC [approved_automatic_upper_band_cap]", out_v)
                self.assertEqual(
                    out_v.count("DIAGNOSTIC [approved_automatic_upper_band_cap]"), 1)
                self.assertIn("warnings=0 diagnostics=1", out_v)
                self.assertNotIn("WARNING [", out_v)
                self.assertEqual(quiet.out.read_bytes(), verbose.out.read_bytes())
                api = orig_convert(h.request(out_name=f"{route}_api.krig"), services=svc)
                self.assertEqual(api.status, "warning")
                self.assertEqual(api.presentation_warning_count, 0)
                self.assertEqual(api.presentation_diagnostic_count, 1)

    def test_default_actionable_warning_both_routes_cli_and_api(self):
        missing = {40: ("unavailable", "multiple_knee_slope_crossings"),
                   41: ("unavailable", "multiple_knee_slope_crossings")}
        for route in ("C80", "Direct"):
            with self.subTest(route=route):
                h, hf = self._route_harness(route)
                svc = h.services(route, hf=hf, missing=missing)
                req = h.request(out_name=f"{route}_warn.krig")
                rc, out, err = self._root_cli(self._argv(req), svc)
                self.assertEqual(rc, 0, (out, err))
                self.assertIn("warnings=1 diagnostics=0", out)
                self.assertIn("WARNING [incomplete_inferred_drive]:", err)
                self.assertIn("k=40..41", err)
                verbose = h.request(out_name=f"{route}_warn_v.krig", verbose=True)
                rc_v, out_v, err_v = self._root_cli(self._argv(verbose), svc)
                self.assertEqual(rc_v, 0)
                self.assertEqual(err_v, err)
                self.assertNotIn("WARNING [", out_v)
                self.assertIn("actionable warning causes (1):", out_v)
                self.assertEqual(
                    sum(line.strip().startswith("cause [")
                        for line in out_v.splitlines()), 4)
                self.assertEqual(req.out.read_bytes(), verbose.out.read_bytes())
                api = orig_convert(h.request(out_name=f"{route}_warn_a.krig"),
                                   services=svc)
                self.assertEqual(api.status, "warning")
                self.assertEqual(api.presentation_warning_count, 1)
                self.assertEqual(api.presentation_diagnostic_count, 0)

    def test_default_refusal_both_routes_preserves_outputs_and_publishes_no_rig(self):
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        for route in ("C80", "Direct"):
            with self.subTest(route=route):
                h, hf = self._route_harness(route)
                svc = h.services(route, hf=hf, missing=all_missing)
                # fresh refusal: no rig published, refusal report written
                fresh = h.request(out_name=f"{route}_fresh.krig")
                rc, out, err = self._root_cli(self._argv(fresh), svc)
                self.assertEqual(rc, 2, (out, err))
                self.assertIn("REFUSED [operating_point/no_valid_source_knees",
                              out)
                self.assertIn("REFUSED [operating_point/no_valid_source_knees",
                              err)
                self.assertNotIn("built ", out)
                self.assertFalse(fresh.out.exists())
                report = json.loads(Path(str(fresh.out) + ".json").read_text())
                self.assertEqual(report["status"], "refused")
                # existing user files stay intact on refusal
                kept = h.request(out_name=f"{route}_kept.krig")
                rig_sentinel = b"PRIOR-GOOD-RIG"
                report_path = Path(str(kept.out) + ".json")
                report_sentinel = '{"keep": true}\n'
                kept.out.write_bytes(rig_sentinel)
                report_path.write_text(report_sentinel)
                rc2, out2, err2 = self._root_cli(self._argv(kept), svc)
                self.assertEqual(rc2, 2, (out2, err2))
                self.assertEqual(kept.out.read_bytes(), rig_sentinel)
                self.assertEqual(report_path.read_text(), report_sentinel)
                # Python API: refusal raises Refusal, no new rig
                api_req = h.request(out_name=f"{route}_api_ref.krig")
                with self.assertRaises(Refusal) as ctx:
                    self._api_convert(api_req, svc)
                self.assertIn("no valid source knees", str(ctx.exception))
                self.assertFalse(api_req.out.exists())

    def test_root_and_module_cli_outputs_match_for_normal_and_refusal(self):
        h, hf = self._route_harness("C80")
        svc = h.services("C80", hf=hf)
        req = h.request(out_name="match.krig")
        rc_a, out_a, err_a = self._root_cli(self._argv(req), svc)
        rc_b, out_b, err_b = self._module_cli(self._argv(req), svc)
        self.assertEqual((rc_a, rc_b), (0, 0))
        self.assertEqual(out_a, out_b)
        self.assertEqual(err_a, err_b)
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        svc_ref = h.services("C80", hf=hf, missing=all_missing)
        req_ref = h.request(out_name="match_ref.krig")
        rc_c, out_c, err_c = self._root_cli(self._argv(req_ref), svc_ref)
        req_ref2 = h.request(out_name="match_ref2.krig")
        rc_d, out_d, err_d = self._module_cli(self._argv(req_ref2), svc_ref)
        self.assertEqual((rc_c, rc_d), (2, 2))
        self.assertEqual(out_c.replace("match_ref.krig", "X"),
                         out_d.replace("match_ref2.krig", "X"))
        self.assertEqual(err_c.replace("match_ref.krig", "X"),
                         err_d.replace("match_ref2.krig", "X"))


orig_convert = pipe.convert


if __name__ == "__main__":
    unittest.main()
