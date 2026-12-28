#!/usr/bin/env python3
"""Tests for `fetch_reference_di.py` — the download, its verification, and the converter's refusal.

No network: the fetch's opener is injectable, so the tests feed bytes directly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load():
    spec = importlib.util.spec_from_file_location(
        "fetch_reference_di", ROOT / "fetch_reference_di.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = _load()


class VerifyTest(unittest.TestCase):
    def test_verify_accepts_the_exact_bytes_and_rejects_anything_else(self):
        d = pathlib.Path(tempfile.mkdtemp())
        f = d / "x.wav"
        f.write_bytes(b"reference bytes")
        good = hashlib.sha256(b"reference bytes").hexdigest()
        ok, why = F.verify(f, expected=good)
        self.assertTrue(ok, why)
        ok, why = F.verify(f, expected="0" * 64)
        self.assertFalse(ok)
        self.assertIn("does not match", why)

    def test_verify_reports_a_missing_file(self):
        ok, why = F.verify(pathlib.Path(tempfile.mkdtemp()) / "nope.wav")
        self.assertFalse(ok)
        self.assertIn("missing", why)

    def test_the_reference_landing_spot_is_the_table_s_default(self):
        """`char/table.json` records `fixtures/di441.wav`; the fetch must write exactly there."""
        self.assertEqual(F.DEFAULT_OUT, ROOT / "fixtures" / "di441.wav")


class FetchTest(unittest.TestCase):
    def test_download_writes_and_verifies_a_good_payload(self):
        payload = b"RIFF....WAVEfmt " + b"\x00" * 64

        class Resp:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        self.assertEqual(F.fetch("https://example.invalid/x.wav",
                                 opener=lambda url, timeout=0: Resp(payload)), payload)

    def test_a_bad_download_is_refused_and_deleted(self):
        import unittest.mock as mock
        d = pathlib.Path(tempfile.mkdtemp())
        out = d / "di.wav"
        with mock.patch.object(F, "SHA256", "0" * 64), \
                mock.patch.object(F, "fetch", return_value=b"not the reference"), \
                mock.patch.object(sys, "stderr"):
            code = F.main(["--out", str(out), "--rate", "48000"])
        self.assertEqual(code, 2)
        self.assertFalse(out.exists(), "a file that fails verification must not be left behind")

    def test_a_bad_download_preserves_an_existing_recording(self):
        d = pathlib.Path(tempfile.mkdtemp())
        out = d / "di.wav"
        out.write_bytes(b"previous recording")
        with mock.patch.object(F, "SHA256", hashlib.sha256(b"good").hexdigest()), \
                mock.patch.object(F, "fetch", return_value=b"bad"), \
                mock.patch.object(sys, "stderr"):
            code = F.main(["--out", str(out), "--rate", "48000", "--force"])
        self.assertEqual(code, 2)
        self.assertEqual(out.read_bytes(), b"previous recording")
        self.assertEqual(list(d.glob(".di.wav.*.wav")), [])

    def test_a_good_download_lands_at_the_requested_path(self):
        import unittest.mock as mock
        d = pathlib.Path(tempfile.mkdtemp())
        out = d / "di.wav"
        payload = b"reference bytes"
        with mock.patch.object(F, "SHA256", hashlib.sha256(payload).hexdigest()), \
                mock.patch.object(F, "fetch", return_value=payload):
            code = F.main(["--out", str(out), "--rate", "48000"])
        self.assertEqual(code, 0)
        self.assertEqual(out.read_bytes(), payload)

    def test_verify_targets_the_48k_download_not_the_derivative(self):
        out = pathlib.Path("/tmp/x/di441.wav")
        self.assertEqual(F.cache_path(out, 44100).name, "di441_source.wav")
        self.assertEqual(F.cache_path(out, 48000), out)

    @unittest.skipUnless((ROOT / "fixtures" / "di441.wav").is_file(),
                         "approved DI fixture is absent")
    def test_verify_accepts_approved_di_without_source(self):
        approved = ROOT / "fixtures" / "di441.wav"
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(F, "cache_path",
                                  return_value=pathlib.Path(d) / "missing_source.wav"), \
                mock.patch.object(F, "APPROVED_DI_SHA256",
                                  hashlib.sha256(approved.read_bytes()).hexdigest()), \
                mock.patch.object(sys, "stdout"):
            code = F.main(["--out", str(approved), "--verify"])
        self.assertEqual(code, 0)

    @unittest.skipUnless((ROOT / "fixtures" / "di441.wav").is_file(),
                         "approved DI fixture is absent")
    def test_verify_rejects_nonapproved_di_without_source(self):
        approved = ROOT / "fixtures" / "di441.wav"
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(F, "cache_path",
                                  return_value=pathlib.Path(d) / "missing_source.wav"), \
                mock.patch.object(F, "APPROVED_DI_SHA256", "0" * 64), \
                mock.patch.object(sys, "stderr"):
            code = F.main(["--out", str(approved), "--verify"])
        self.assertEqual(code, 2)

    def test_derivative_validation_delegates_to_shared_validator(self):
        source = pathlib.Path("source.wav")
        output = pathlib.Path("output.wav")
        expected = {"frames": 782742}
        with mock.patch.object(F.av, "validate_converted_wav", return_value=expected) as validate:
            self.assertEqual(F.validate_derivative(source, output, 44100), expected)
        validate.assert_called_once_with(
            output, source, expected_source_sha256=F.SHA256,
            approved_sha256=F.APPROVED_DI_SHA256)

    def test_derivative_validation_requires_44100_hz(self):
        with self.assertRaisesRegex(ValueError, "44100"):
            F.validate_derivative(pathlib.Path("source.wav"),
                                  pathlib.Path("output.wav"), 48000)

    def test_resample_preserves_existing_recording_when_validation_fails(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            source = d / "source.wav"
            source.write_bytes(b"source")
            output = d / "di441.wav"
            output.write_bytes(b"previous recording")

            def fake_ffmpeg(command, **kwargs):
                pathlib.Path(command[-1]).write_bytes(b"invalid temporary audio")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(F.subprocess, "run", side_effect=fake_ffmpeg), \
                    mock.patch.object(F, "validate_derivative",
                                      side_effect=ValueError("bad audio")), \
                    self.assertRaisesRegex(ValueError, "bad audio"):
                F.resample(source, output, 44100)
            self.assertEqual(output.read_bytes(), b"previous recording")
            self.assertEqual(list(d.glob(".di441.wav.*.wav")), [])

    def test_resample_publishes_valid_temporary_file(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            source = d / "source.wav"
            source.write_bytes(b"source")
            output = d / "di441.wav"
            output.write_bytes(b"previous recording")

            def fake_ffmpeg(command, **kwargs):
                self.assertTrue(command[-1].endswith(".wav"))
                pathlib.Path(command[-1]).write_bytes(b"new recording")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(F.subprocess, "run", side_effect=fake_ffmpeg), \
                    mock.patch.object(F, "validate_derivative", return_value={}):
                F.resample(source, output, 44100)
            self.assertEqual(output.read_bytes(), b"new recording")
            self.assertEqual(list(d.glob(".di441.wav.*.wav")), [])


class ConverterHintTest(unittest.TestCase):
    def test_the_converter_names_the_fetch_script_when_the_di_is_missing(self):
        """A missing stimulus must be a clean refusal that says how to get one (and renders nothing)."""
        import contextlib
        import io

        spec = importlib.util.spec_from_file_location("nam_to_krig", ROOT / "nam_to_krig.py")
        nk = importlib.util.module_from_spec(spec)
        # Register before exec: the converter's frozen dataclasses resolve
        # annotations through sys.modules[cls.__module__].
        sys.modules.setdefault("nam_to_krig", nk)
        spec.loader.exec_module(nk)

        d = pathlib.Path(tempfile.mkdtemp())
        # A valid minimal NAM keeps the clean fixture-free run focused on the missing DI.
        nam = d / "synthetic.nam"
        nam.write_text(json.dumps({
            "version": "0.7.0", "architecture": "SyntheticTest", "sample_rate": 48000,
            "config": {}, "weights": [0.0], "metadata": {},
        }), encoding="utf-8")
        argv = ["--nam", str(nam), "--out", str(d / "x.krig"),
                "--di", str(d / "nope.wav")]
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = nk.main(argv)
        self.assertEqual(code, 2)
        self.assertIn("fetch the reference DI", out.getvalue())
        self.assertIn("REFUSED [observations/missing_di]", err.getvalue())
        self.assertFalse((d / "x.krig").exists(), "nothing should be built without a stimulus")


if __name__ == "__main__":
    unittest.main()
