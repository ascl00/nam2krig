from __future__ import annotations

import contextlib
import hashlib
import io
import json
import numpy as np
import subprocess
import tempfile
import threading
import unittest

from pathlib import Path
from unittest import mock

from nam2krig import attempts
from nam2krig import build_rig as br
from nam2krig import calibration
from nam2krig import converter
from nam2krig import krig_events as ke
from nam2krig import measurements
from nam2krig import n1_measure as m
from nam2krig import nam_source_check as nsc
from nam2krig import record as record_ops
from nam2krig import validation
from tonekemper.formats import inspect_file

from support import (
    CAB_PRESET, CONTAINER, DI, md5, NAM, nk, OK_RAIL, RAILED, rep_source, TABLE,
    _fake_run_writes_dest,
)


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file() and TABLE.is_file(),
                     "the NAM, container or characterisation table is absent")
class BuildPathTest(unittest.TestCase):
    def test_build_writes_four_computed_neutral_banks(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            rig = Path(d) / "x.krig"
            report = converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, rig)
            origins = {b: v["provenance"] for b, v in report["banks"].items()}
            self.assertEqual(set(origins), {"0x11", "0x21", "0x31", "0x41"})
            self.assertEqual(set(origins.values()), {"computed"})
            for bank in ("0x11", "0x21", "0x31", "0x41"):
                self.assertEqual(report["banks"][bank]["header"], [1.0, -1.0, -1.0, -1.0])
            self.assertTrue(report["params"]["equal_requested"]["1280"])
            self.assertTrue(report["params"]["equal_requested"]["1152"])
            info = inspect_file(rig)
            self.assertTrue(info["valid"])
            self.assertEqual(info["warnings"], [])

    def test_two_builds_from_one_record_are_byte_identical(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.krig", Path(d) / "b.krig"
            converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, a)
            converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, b)
            self.assertEqual(md5(a), md5(b))

    def test_build_path_spawns_no_process(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            rec_json = Path(d) / "rec.json"
            rec_json.write_text(json.dumps({"record_db": rowd["reference_record_db"]}))
            out = Path(d) / "x.krig"
            fake_di = np.zeros(10 * 44100 + 1)
            with mock.patch.object(m, "rd", return_value=fake_di), \
                    mock.patch.object(subprocess, "run",
                                      side_effect=AssertionError("subprocess called")):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out),
                              "--record-json", str(rec_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())

    def test_a_rig_is_not_an_asset(self):
        if not CONTAINER.is_file():
            self.skipTest("container absent")
        # a rig carries amp profile banks: the asset path must refuse it
        with self.assertRaises(br.BuildError) as ctx:
            br.asset_banks(CONTAINER)
        self.assertIn("amp profile banks", str(ctx.exception))

    def test_cab_build_is_asset_banks_plus_computed_amp(self):
        if not (CAB_PRESET.is_file() and TABLE.is_file()):
            self.skipTest("cab preset or table absent")
        table = json.loads(TABLE.read_text())
        if not table.get("cabs"):
            self.skipTest("no compiled cab rows")
        rowd = calibration.load_cab_row(TABLE, 44100, 16383, "on", CAB_PRESET)
        with tempfile.TemporaryDirectory() as d:
            rig = Path(d) / "cab.krig"
            report = converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, rig,
                                  cab_row=rowd)
            prov = {b: v["provenance"] for b, v in report["banks"].items()}
            self.assertEqual(prov, {"0x11": "computed", "0x21": "computed",
                                    "0x31": "asset", "0x41": "asset"})
            for bank, key in (("0x31", "0x31"), ("0x41", "0x41")):
                self.assertEqual(report["banks"][bank]["block"]["md5"],
                                 rowd["asset"]["blocks"][key]["md5"])
            # 0x41 is the cabinet's companion here, NOT 0x11
            self.assertNotEqual(report["banks"]["0x41"]["block"]["md5"],
                                report["banks"]["0x11"]["block"]["md5"])
            self.assertLessEqual(report["banks"]["0x21"]["bins"]["rms_db_vs_request"], 0.05)
            params = report["params"]["equal_requested"]
            self.assertTrue(all(params.values()), params)
            from nam2krig.krig_events import parse_krig_events
            units, _ = parse_krig_events(rig)
            self.assertEqual(units[1536][0], 1)     # Type
            self.assertEqual(units[1536][2], 1)     # EnableParam (the live switch)
            info = inspect_file(rig)
            self.assertTrue(info["valid"])
            self.assertEqual(info["warnings"], [])

    def _mock_render(self, d):
        return [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] * 256),
        ]

    def test_force_records_the_override(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.krig"
            fake_metrics = {"ss_gain_db": 99.0, "crest": 1.0,
                            "decay_2_8k_dbs": 0.0, "decay_n": 1, "frames": 1}
            patches = self._mock_render(d) + [
                mock.patch.object(attempts, "nam_metrics", return_value=fake_metrics),
                mock.patch.object(nsc, "check", return_value=dict(OK_RAIL))]
            for p in patches:
                p.start()
            try:
                # pin the high cell: the guard is the high cell's (the clean cell deliberately
                # bypasses it), and `--cell auto` is a cascade since 2026-12-09
                # `--gain flat` keeps the per-NAM law out of this test: it is about the guard, and
                # the envelope is a warning by default, so the refusal needs `--strict-envelope`.
                flat = ["--gain", "flat", "--cell", "high", "--strict-envelope"]
                self.assertEqual(nk.main_legacy(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
                                          *flat]), 2)
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out), "--force", "--gain", "flat",
                              "--cell", "high"])
            finally:
                for p in reversed(patches):
                    p.stop()
            self.assertEqual(rc, 0)
            report = json.loads((Path(str(out) + ".json")).read_text())
            self.assertTrue(report["forced"])
            self.assertTrue(report["guards"]["overridden"])
            self.assertGreaterEqual(len(report["guards"]["reasons"]), 1)
            self.assertIn("values", report["guards"])
            self.assertFalse(report["rail"]["overridden"])


class RepresentabilityTest(unittest.TestCase):
    """A composed curve that cannot fit the 7-bit bank is a **known** refusal (not an envelope guess)."""

    def test_a_record_that_does_not_fit_is_refused(self):
        report = {"banks": {b: {"bins": {"rms_db_vs_request": 0.0, "max_db_vs_request": 0.0}}
                            for b in ("0x11", "0x21", "0x31", "0x41")}}
        report["banks"]["0x21"]["bins"]["rms_db_vs_request"] = 0.597
        with self.assertRaises(nk.Refusal) as ctx:
            converter.verify(Path("x.krig"), [0.0] * 256, {}, report)
        self.assertIn("cannot be represented", str(ctx.exception))
        self.assertIn("0.597", str(ctx.exception))

    def test_a_record_that_fits_passes_the_check(self):
        report = {"banks": {b: {"bins": {"rms_db_vs_request": 0.02, "max_db_vs_request": 0.03}}
                            for b in ("0x11", "0x21", "0x31", "0x41")}}
        # `verify` goes on to structural checks beyond the bins; the read-back gate itself must pass.
        with self.assertRaises(Exception) as ctx:
            converter.verify(Path("x.krig"), [0.0] * 256, {}, report)
        self.assertNotIn("cannot be represented", str(ctx.exception))


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file(),
                     "fixtures/ absent (this class drives the real container path)")
class FitRecordTest(unittest.TestCase):
    """`--fit-record`: a record above the bank's window is shifted and Volume-compensated."""

    def _run(self, d, *extra):
        out = Path(d) / "x.krig"
        buf = io.StringIO()
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            # a band power 30 dB above the flat cell -> a record whose max is well over +42 dB
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] + [30.0] * 255),
            mock.patch.object(nsc, "check", return_value=dict(OK_RAIL)),
            mock.patch.object(attempts, "nam_metrics",
                              return_value={"ss_gain_db": -9.2, "crest": 5.83,
                                            "decay_2_8k_dbs": -87.5, "decay_n": 5, "frames": 1}),
        ]
        for pt in patches:
            pt.start()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out), "--gain", "flat",
                              "--cell", "high", *extra])
        finally:
            for pt in reversed(patches):
                pt.stop()
        return rc, buf.getvalue(), out

    def test_fitting_is_the_default(self):
        """A record above the window is fitted automatically (shift + Volume), so it builds."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("automatic record fit", text)
            self.assertTrue(out.is_file())

    def test_strict_record_refuses_instead_of_fitting(self):
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d, "--strict-record")
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 2, text)
            self.assertIn("--strict-record", text)
            self.assertFalse(out.is_file())

    def test_a_fitted_record_is_shifted_and_volume_raised(self):
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("shifted it by", text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            fit = rep["record_fit"]
            self.assertTrue(fit["applied"])
            self.assertGreater(fit["shift_db"], 0)
            self.assertGreater(fit["volume_units"], 0)
            self.assertLessEqual(fit["before_max_db"] - fit["shift_db"], record_ops.RECORD_CEILING_DB + 0.01)
            # the requested record now sits inside the window
            rec = json.loads(Path(str(out) + ".json").read_text())["record"]
            self.assertLessEqual(rec["max_db"], record_ops.RECORD_CEILING_DB + 0.01)


    def test_the_report_carries_the_record_level_stats(self):
        """The corpus studies read the record's *pre-fit* level from the report (`record_fit.before_*`)."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            fit = rep["record_fit"]
            self.assertGreater(fit["before_max_db"], record_ops.RECORD_CEILING_DB)
            self.assertGreater(fit["before_mean_db"], 10.0)
            self.assertLessEqual(fit["before_min_db"], fit["before_mean_db"])
            self.assertLessEqual(fit["before_mean_db"], fit["before_max_db"])
            self.assertIn("mean_db", rep["record"])
            self.assertIn("span_db", rep["record"])
            # the shift is exactly what the window needs, and the mean follows it
            self.assertAlmostEqual(rep["record"]["mean_db"] + fit["shift_db"],
                                   fit["before_mean_db"], places=2)

    def test_the_fit_warning_names_a_sub_class_not_the_far_class(self):
        """Held out, the rule marks the clean-cell boost cohort only — the warning must say so."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("boost sub-class", text)
            self.assertNotIn("is the **far-build** class", text)


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file(),
                     "fixtures/ absent (this class drives the real container path)")
class RailPolicyTest(unittest.TestCase):
    METRICS = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5,
               "decay_n": 5, "frames": 1}

    def _run(self, d, rail, *extra):
        out = Path(d) / "x.krig"
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] * 256),
            mock.patch.object(attempts, "nam_metrics", return_value=dict(self.METRICS)),
            mock.patch.object(validation, "check_class", return_value=[]),
            mock.patch.object(nsc, "check", return_value=dict(rail)),
        ]
        for p in patches:
            p.start()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out)] + list(extra))
        finally:
            for p in reversed(patches):
                p.stop()
        return rc, buf.getvalue(), out

    def test_default_warns_and_converts(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED)
            self.assertEqual(rc, 0, text)
            self.assertIn("WARNING", text)
            self.assertIn("does not respond to input level", text)
            self.assertIn("continuing", text)
            self.assertNotIn("REFUSED", text)
            self.assertTrue(out.is_file(), "a railed source is converted by default")
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertFalse(report["forced"])
            self.assertTrue(report["rail_railed"])
            self.assertEqual(report["rail"]["status"], "warning")
            self.assertTrue(report["rail"]["warning"])
            self.assertFalse(report["rail"]["overridden"])
            self.assertEqual(report["rail"]["values"]["delta_db"], -0.85)
            self.assertEqual(report["rail"]["values"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("rail=warning", prov)
            self.assertIn("rail_railed=true", prov)
            self.assertIn("delta=-0.85", prov)
            self.assertIn("slope=+0.142", prov)

    def test_strict_rail_refuses_and_records(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED, "--strict-rail")
            self.assertEqual(rc, 2, text)
            self.assertIn("REFUSED", text)
            self.assertIn("does not respond to input level", text)
            self.assertFalse(out.is_file(), "a strict refusal must not write a rig")
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(report["status"], "refused")
            self.assertEqual(report["reason"], "railed source")
            self.assertTrue(report["rail_railed"])
            self.assertEqual(report["rail"]["delta_db"], -0.85)
            self.assertEqual(report["rail"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("REFUSED", prov)
            self.assertIn("rail=refused", prov)
            self.assertIn("rail_railed=true", prov)
            self.assertIn("slope=0.142", prov)

    def test_force_converts_past_strict_rail_and_records_the_measured_slope(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED, "--strict-rail", "--force")
            self.assertEqual(rc, 0, text)
            self.assertIn("forced past", text)
            self.assertTrue(out.is_file())
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertTrue(report["forced"])
            self.assertTrue(report["rail"]["overridden"])
            self.assertEqual(report["rail"]["values"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("rail=warning", prov)
            self.assertIn("slope=+0.142", prov)
            self.assertIn("overridden=", prov)


@unittest.skipUnless(NAM.is_file() and DI.is_file() and CONTAINER.is_file()
                     and TABLE.is_file(), "Mesa NAM/DI fixtures absent")
class SuppliedRecordValidationTest(unittest.TestCase):
    """Task 11 item 4: the supplied record is validated as *data* before any
    coercion or arithmetic, so malformed payloads refuse normally instead of
    crashing downstream, and never render or touch an existing output."""

    def _run(self, d, payload_text=None, payload_obj=None, preexist=None):
        rec = Path(d) / "rec.json"
        rec.write_text(payload_text if payload_text is not None else json.dumps(payload_obj))
        out = Path(d) / "rig.krig"
        if preexist is not None:
            out.write_bytes(preexist)
        work = Path(d) / "work"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", str(work), "--record-json", str(rec)])
        return rc, buf.getvalue(), out, work

    def test_null_entries_refuse_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": [None] * 256})
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertIn("REFUSED", text)
            self.assertFalse(out.exists())
            self.assertFalse(work.exists() and list(work.iterdir()))

    def test_a_length_256_string_is_not_a_record(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": "a" * 256})
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_one_invalid_entry_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            payload = {"record_db": [0.0] * 255 + [None]}
            rc, text, out, work = self._run(d, payload_obj=payload)
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_a_boolean_entry_is_not_a_number(self):
        with tempfile.TemporaryDirectory() as d:
            payload = {"record_db": [True] + [0.0] * 255}
            rc, text, out, work = self._run(d, payload_obj=payload)
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_missing_key_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"other": 1})
            self.assertEqual(rc, 2)
            self.assertIn('--record-json needs a "record_db" array of 256 entries', text)

    def test_invalid_json_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_text="{not json")
            self.assertEqual(rc, 2)
            self.assertIn("not readable JSON", text)

    def test_wrong_length_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": [0.0] * 255})
            self.assertEqual(rc, 2)
            self.assertIn("record-json needs 256 entries", text)

    def test_mixed_int_float_zero_and_negatives_are_accepted(self):
        base = calibration.load_table(TABLE, 44100)["reference_record_db"]
        self.assertTrue(any(v < 0 for v in base), "reference already carries negatives")
        mixed = [float(v) for v in base]
        for i in range(0, 256, 16):          # JSON integers, value-preserving
            mixed[i] = int(round(mixed[i]))
        zi = min(range(256), key=lambda i: abs(mixed[i]))
        mixed[zi] = 0.0                      # an explicit zero stays valid
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": mixed})
            self.assertEqual(rc, 0, text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(rep["record"]["source"], "supplied")

    def test_a_supplied_record_needs_no_renderer_at_all(self):
        # task 13 section B: the supplied path performs no acquisition, so a
        # missing --nam-core must not matter and no renderer hashing happens
        base = calibration.load_table(TABLE, 44100)["reference_record_db"]
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps({"record_db": list(base)}))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI),
                              "--out", str(Path(d) / "rig.krig"),
                              "--work", str(Path(d) / "work"),
                              "--record-json", str(rec),
                              "--nam-core", str(Path(d) / "no_such_render")])
            text = buf.getvalue()
            out = Path(d) / "rig.krig"
            self.assertEqual(rc, 0, text)
            self.assertEqual(rep_source(out), "supplied")

    def test_a_refusal_leaves_a_pre_existing_output_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = b"SENTINEL-RIG-BYTES"
            rc, text, out, work = self._run(d, payload_obj={"record_db": [None] * 256},
                                            preexist=sentinel)
            self.assertEqual(rc, 2)
            self.assertEqual(out.read_bytes(), sentinel)


class WorkCacheManifestTest(unittest.TestCase):
    """The render work-dir cache is keyed by file name, so it must prove it was warmed for
    **these** inputs: `renders.json` carries the digests, and a missing or stale manifest
    re-renders instead of trusting whatever files are sitting in the directory."""

    CACHE_FILES = ("di_44100.wav", "nam_44100.wav", "probe_m30.wav",
                   "probe_44100.wav", "nam_probe_44100.wav")

    def _inputs(self, d):
        nam, di, probe = (Path(d) / n for n in ("m.nam", "d.wav", "p.wav"))
        for f in (nam, di, probe):
            f.write_bytes(b"input" * 512)
        return nam, di, probe

    def _seed(self, work):
        work.mkdir(parents=True, exist_ok=True)
        for name in self.CACHE_FILES:
            (work / name).write_bytes(b"0" * 2048)

    def test_manifest_written_and_warm_hit_requires_matching_digests(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = self._inputs(d)
            work = Path(d) / "w"
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest), \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                cold = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", cold)
            man = json.loads((work / "renders.json").read_text())
            self.assertEqual(man["schema"], "nam2krig-work/2")
            self.assertIn("renderer", man,
                          "the manifest carries the renderer content digest")
            self.assertEqual(man["di"], hashlib.sha256(di.read_bytes()).hexdigest())
            self._seed(work)
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                warm = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertTrue(warm.get("cached"))
            run.assert_not_called()

    def test_missing_or_stale_manifest_re_renders(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = self._inputs(d)
            work = Path(d) / "w"
            self._seed(work)
            # no manifest at all (the old behaviour trusted the files): must re-render
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                r = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", r)
            run.assert_called()
            # a manifest for a *different* DI: must re-render even with the files present
            man = {"schema": "nam2krig-work/1",
                   "nam": hashlib.sha256(nam.read_bytes()).hexdigest(),
                   "di": "f" * 64,
                   "probe": hashlib.sha256(probe.read_bytes()).hexdigest(),
                   "rate": 44100, "nam_rate": 44100}
            (work / "renders.json").write_text(json.dumps(man))
            self._seed(work)
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run2, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                r2 = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", r2)
            run2.assert_called()


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file() and TABLE.is_file(),
                     "the NAM, container or characterisation table is absent")
class EdgeCaseRobustnessTest(unittest.TestCase):
    """Optional measurement data must degrade to a printed 'n/a', never a crash — and a
    level shift must never ship uncompensated."""

    def _mocked_main(self, d, table, extra=(), h3_side_effect=None):
        out = Path(d) / "x.krig"
        buf = io.StringIO()
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] + [30.0] * 255),
            mock.patch.object(nsc, "check", return_value=dict(OK_RAIL)),
            mock.patch.object(attempts, "nam_metrics",
                              return_value={"ss_gain_db": -9.2, "crest": 5.83,
                                            "decay_2_8k_dbs": -87.5, "decay_n": 5, "frames": 1}),
        ]
        # both the acquire stage and the composition strategies call this
        h3_kwargs = ({"side_effect": h3_side_effect} if h3_side_effect
                     else {"return_value": {"h3_dbc": -25.0}})
        patches.append(mock.patch.object(converter, "measure_h3_target", **h3_kwargs))
        patches.append(mock.patch.object(attempts, "measure_h3_target", **h3_kwargs))
        for pt in patches:
            pt.start()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out), "--table", str(table),
                              "--cab", "off", *extra])
        finally:
            for pt in reversed(patches):
                pt.stop()
        return rc, buf.getvalue(), out

    def test_table_without_class_gate_still_converts(self):
        table = json.loads(TABLE.read_text())
        # `load_table` resolves the law per `--ds` (`gain_law_ds`), so the gate has to be removed
        # from the block this run will actually select -- stripping the base block alone leaves the
        # default rung's gate in place and the test stops testing what it says.
        for block in [table.get("gain_law") or {}] + list((table.get("gain_law_ds") or {}).values()):
            block.pop("class_gate", None)
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "t.json"
            tp.write_text(json.dumps(table))
            rc, text, out = self._mocked_main(d, tp, ["--gain", "h3"])
            self.assertEqual(rc, 0, text)
            self.assertIn("playing-level H3 unavailable", text)
            self.assertTrue(out.is_file())

    def test_unmeasurable_playing_h3_does_not_crash_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._mocked_main(
                d, TABLE, ["--gain", "h3"],
                h3_side_effect=[{"h3_dbc": -25.0}, {"h3_dbc": None}])
            self.assertEqual(rc, 0, text)
            self.assertIn("playing-level H3 unavailable", text)
            prov = Path(d, "x.krig.provenance.txt").read_text()
            seg = prov[prov.index("gain=h3"):][:400] if "gain=h3" in prov else ""
            self.assertNotIn("h3_playing=", seg)     # the guarded notes omit what is None
            self.assertNotIn("rail_margin=", seg)
            self.assertTrue(out.is_file())

    def test_record_fit_refuses_without_a_volume_field(self):
        table = json.loads(TABLE.read_text())
        for cell in table["cells"]:
            cell["param_units"] = {}
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "t.json"
            tp.write_text(json.dumps(table))
            rc, text, out = self._mocked_main(d, tp, ["--gain", "flat", "--cell", "high"])
            self.assertEqual(rc, 2, text)
            self.assertIn("no writable Volume field", text)
            self.assertFalse(out.is_file())


class ContainerParamEvidenceTest(unittest.TestCase):
    """`_container_param_value` is evidence-only: a missing/corrupt container reads as None.

    The except was narrowed from bare `Exception` to (KrigParseError, OSError), so an
    unexpected error must surface instead of masquerading as missing evidence.
    """

    def test_a_missing_container_is_no_evidence(self):
        self.assertIsNone(converter._container_param_value(Path("/nonexistent/x.krig"), 1280, 4))

    def test_a_non_rig_file_is_no_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            junk = Path(d) / "junk.krig"
            junk.write_bytes(b"not a kemper rig")
            self.assertIsNone(converter._container_param_value(junk, 1280, 4))

    def test_value_shape_guards(self):
        vals = {1280: [True, 1.5, "x", 7]}
        with mock.patch.object(ke, "parse_krig_events", return_value=(vals, {})):
            for i in (0, 1, 2):                 # bool, float and str are not parameter values
                self.assertIsNone(converter._container_param_value(Path("x.krig"), 1280, i))
            self.assertEqual(converter._container_param_value(Path("x.krig"), 1280, 3), 7)
            self.assertIsNone(converter._container_param_value(Path("x.krig"), 9999, 0))

    def test_an_unexpected_error_propagates(self):
        with mock.patch.object(ke, "parse_krig_events", side_effect=RuntimeError("bug")), \
                self.assertRaises(RuntimeError):
            converter._container_param_value(Path("x.krig"), 1280, 4)


class OpenCaseRegisterTest(unittest.TestCase):
    """The open-case register is best-effort telemetry: locked, atomic, never fatal.

    It guards the hardening added to `register_open_case`: concurrent writers are
    serialised by the advisory lock (no lost entries), the replacement is atomic (a
    reader never sees a torn document), and any failure -- corrupt file, unwritable
    path -- leaves the refused build alone.

    Portability note: the serialisation is POSIX `fcntl.flock`; the code deliberately
    falls back to no lock where fcntl is missing, so this test only proves the lock's
    behaviour on platforms that have it (the CI target). In-process threads also share
    a PID, so the register's PID-named temp file would collide there without the lock.
    """

    @staticmethod
    def _req(d, name="m.nam"):
        from types import SimpleNamespace
        nam = Path(d) / name
        nam.write_bytes(name.encode())       # distinct bytes: distinct model digests
        return SimpleNamespace(nam=nam)

    def test_entries_merge_by_model_digest(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Path(d) / "open" / "refused.json"
            req = self._req(d)
            with mock.patch.object(converter, "OPEN_REGISTER", reg):
                converter.register_open_case(req, {}, [0.0, 1.0, 2.0], {"cell": "high"}, "r1")
                converter.register_open_case(
                    req, {"nam": {"sample_rate": 48000}}, [0.0, 5.0], {"cell": "clean"}, "r2")
            doc = json.loads(reg.read_text())
            self.assertEqual(doc["schema"], "open-case/1")
            cases = doc["cases"]
            self.assertEqual(len(cases), 1)              # keyed by model digest: later wins
            entry = next(iter(cases.values()))
            self.assertEqual(entry["reason"], "r2")
            self.assertEqual(entry["nam"]["rate"], 48000)
            self.assertTrue(reg.with_name(reg.name + ".lock").is_file())   # the lock file exists
            self.assertEqual(list(Path(d).rglob("*.tmp")), [])             # no temp debris

    def test_a_corrupt_register_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Path(d) / "refused.json"
            reg.write_text("{corrupt")
            with mock.patch.object(converter, "OPEN_REGISTER", reg):
                converter.register_open_case(self._req(d), {}, [0.0, 1.0], {}, "r")
            doc = json.loads(reg.read_text())            # rebuilt, parseable, entry present
            self.assertEqual(doc["schema"], "open-case/1")
            self.assertEqual(len(doc["cases"]), 1)

    def test_an_unwritable_register_never_breaks_the_build(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = Path(d) / "blocker"                # a regular file where the parent must be
            blocker.write_text("x")
            reg = blocker / "open" / "refused.json"      # mkdir raises NotADirectoryError
            with mock.patch.object(converter, "OPEN_REGISTER", reg):
                converter.register_open_case(self._req(d), {}, [0.0, 1.0], {}, "r")
            # no exception: the refused build continues past the register failure

    def test_concurrent_writers_all_land(self):
        with tempfile.TemporaryDirectory() as d:
            reg = Path(d) / "refused.json"
            reqs = [self._req(d, f"m{i}.nam") for i in range(8)]

            def worker(subset):
                for r in subset:
                    converter.register_open_case(r, {}, [0.0, 1.0], {}, "r")

            threads = [threading.Thread(target=worker, args=(reqs[i::2],)) for i in range(2)]
            with mock.patch.object(converter, "OPEN_REGISTER", reg):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            doc = json.loads(reg.read_text())            # parseable: no torn write ...
            self.assertEqual(len(doc["cases"]), 8)      # ... and no lost update (the lock holds)


if __name__ == "__main__":
    unittest.main()
