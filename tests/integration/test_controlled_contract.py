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
    def test_real_identity_rejection_is_explicit_and_publishes_no_rig(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build the controlled request tree but do NOT enter the identity
            # patch context: the production digest check must refuse.
            rh = replay.ReplayHarness(root)
            h = rh.harness(route="C80")
            req = h.request(out_name="bad.krig")
            res = pipe.convert(req, services=h.services("C80", hf=-12.0))
            self.assertEqual(res.status, "refused")
            self.assertEqual(res.exit_code, 2)
            self.assertEqual(res.refusal["code"], "di_digest_mismatch")
            self.assertFalse(req.out.exists())
            report = json.loads(Path(res.report_path).read_text())
            self.assertEqual(report["status"], "refused")
            self.assertIsNone(report["output"])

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
