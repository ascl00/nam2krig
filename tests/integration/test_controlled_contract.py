"""Controlled-identity integration tests for public contract behaviour.

These use the same synthetic identity seam as the golden replay so they run
without the private reference DI, while exercising the real pipeline,
publication transaction and refusal paths.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import replay
from nam2krig import pipeline as pipe
from nam2krig import io_utils


class ControlledContractTests(unittest.TestCase):
    def test_report_and_persistent_work_are_independent(self):
        with tempfile.TemporaryDirectory() as td, replay.ReplayHarness(Path(td)) as rh:
            h = rh.harness(route="C80")
            svc = rh.services(h, "C80", hf=-12.0)
            digests = set()
            for report, cache in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(report=report, cache=cache):
                    dest = Path(td) / f"output-{report}-{cache}"
                    req = h.request(out=dest / "amp.krig",
                                    work=dest / "cache" if cache else None,
                                    report_json=dest / "trace.json" if report else None)
                    result = pipe.convert(req, services=svc)
                    self.assertEqual(result.exit_code, 0, result.error)
                    digests.add(result.rig_sha256)
                    expected = {"amp.krig"}
                    if report:
                        expected.add("trace.json")
                        self.assertEqual(json.loads(req.report_json.read_text())["status"], result.status)
                    if cache:
                        expected.add("cache")
                    self.assertEqual({p.name for p in dest.iterdir()}, expected)
                    self.assertEqual(result.report_path, str(req.report_json) if report else None)
                    self.assertEqual(result.trace["output"]["report_path"], result.report_path)
                    self.assertEqual(Path(result.trace["request"]["work"]).exists(), cache)
            self.assertEqual(len(digests), 1)

    def test_rig_only_preserves_existing_files_and_cleans_up_on_failure(self):
        with tempfile.TemporaryDirectory() as td, replay.ReplayHarness(Path(td)) as rh:
            h = rh.harness(route="C80")
            req = h.request(out_name="amp.krig", work=None, report_json=None)
            report = req.out.with_suffix(".krig.json")
            cache = req.out.parent / "amp_work"
            cache.mkdir()
            report.write_bytes(b"previous report")
            req.out.write_bytes(b"previous rig")
            before = set(req.out.parent.iterdir())
            with mock.patch.object(io_utils.os, "replace", side_effect=OSError("disk full")):
                result = pipe.convert(req, services=rh.services(h, "C80", hf=-12.0))
            self.assertEqual(result.exit_code, 1)
            self.assertEqual(req.out.read_bytes(), b"previous rig")
            self.assertEqual(report.read_bytes(), b"previous report")
            self.assertFalse(Path(result.trace["request"]["work"]).exists())
            self.assertEqual(set(req.out.parent.iterdir()), before)
            self.assertEqual(list(cache.iterdir()), [])

    def test_rig_only_does_not_bypass_pending_pair_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "amp.krig"
            out.write_bytes(b"existing")
            txn = io_utils.txn_path(out)
            txn.write_bytes(b"pending")
            with self.assertRaisesRegex(io_utils.PublicationRecoveryError, "--json"):
                io_utils.recover_pending_publication(out, None)
            self.assertEqual(txn.read_bytes(), b"pending")
            self.assertEqual(out.read_bytes(), b"existing")

    def test_controlled_di_fails_strict_validation_without_test_patch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Deliberately do not enter the identity patch context. The tiny
            # controlled WAV does not satisfy the production audio contract.
            rh = replay.ReplayHarness(root)
            h = rh.harness(route="C80")
            req = h.request(out_name="bad_di.krig")
            res = pipe.convert(req, services=h.services("C80", hf=-12.0))
            self.assertEqual(res.status, "refused")
            self.assertEqual(res.exit_code, 2)
            self.assertEqual(res.refusal["code"], "invalid_di")
            self.assertFalse(req.out.exists())

    def test_output_collision_refuses_without_touching_input(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with replay.ReplayHarness(root) as rh:
                h = rh.harness(route="C80")
                svc = rh.services(h, "C80", hf=-12.0)
                nam_before = h.nam.read_bytes()
                req = replace(h.request(out_name="collide.krig"), out=h.nam)
                res = pipe.convert(req, services=svc)
                self.assertEqual(res.status, "refused")
                self.assertEqual(res.refusal["code"], "output_collision")
                self.assertEqual(h.nam.read_bytes(), nam_before)

    def test_publication_failure_rolls_back_prior_pair_and_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with replay.ReplayHarness(root) as rh:
                h = rh.harness(route="C80")
                svc = rh.services(h, "C80", hf=-12.0)
                first = h.request(out_name="rig.krig")
                res = pipe.convert(first, services=svc)
                self.assertEqual(res.status, "normal")
                out = Path(res.rig_path)
                report_path = Path(res.report_path)
                old_rig = out.read_bytes()
                old_report = report_path.read_bytes()

                second = h.request(out_name="rig.krig")
                real_replace = os.replace
                failed = {"once": False}

                def flaky_replace(src, dst, *args, **kwargs):
                    if Path(dst) == out and not failed["once"]:
                        failed["once"] = True
                        raise OSError("simulated rig commit failure")
                    return real_replace(src, dst, *args, **kwargs)

                with mock.patch.object(io_utils.os, "replace",
                                       side_effect=flaky_replace):
                    failed_res = pipe.convert(second, services=svc)
                self.assertEqual(failed_res.status, "error")
                self.assertEqual(failed_res.exit_code, 1)
                self.assertEqual(failed_res.error["code"], "publication_failed")
                self.assertEqual(out.read_bytes(), old_rig)
                self.assertEqual(report_path.read_bytes(), old_report)
                self.assertFalse(io_utils.txn_path(out).exists())

                retry = h.request(out_name="rig.krig")
                retried = pipe.convert(retry, services=svc)
                self.assertEqual(retried.status, "normal")
                self.assertTrue(out.is_file())
                self.assertTrue(report_path.is_file())

    def test_strict_rail_refusal_preserves_existing_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with replay.ReplayHarness(root) as rh:
                h = rh.harness(route="C80")
                svc = rh.services(h, "C80", hf=-12.0, railed=True)
                req = h.request(out_name="rail.krig", strict_rail=True)
                req.out.write_bytes(b"PRIOR-RIG")
                res = pipe.convert(req, services=svc)
                self.assertEqual(res.status, "refused")
                self.assertEqual(res.refusal["code"], "strict_rail_failure")
                self.assertEqual(req.out.read_bytes(), b"PRIOR-RIG")
                report = json.loads(Path(res.report_path).read_text())
                self.assertEqual(report["refusal"]["code"], "strict_rail_failure")
                self.assertTrue(report["measurement"]["rail"]["railed"])


if __name__ == "__main__":
    unittest.main()
