from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from nam2krig import audio_validation as av
from nam2krig.calibration import loader as pl
from nam2krig.errors import CompositionRefusal


def write_wav(path: Path, samples, *, rate=44100, channels=1, format_tag=3,
              bits=32, metadata=False) -> None:
    """Write a small RIFF/WAVE file with controlled format and samples."""
    payload = np.asarray(samples, dtype="<f4").tobytes()
    block_align = channels * ((bits + 7) // 8)
    fmt = struct.pack("<HHIIHH", format_tag, channels, rate,
                      rate * block_align, block_align, bits)
    chunks = [b"fmt " + struct.pack("<I", len(fmt)) + fmt]
    if metadata:
        chunks.append(b"LIST" + struct.pack("<I", 4) + b"INFO")
    chunks.append(b"data" + struct.pack("<I", len(payload)) + payload)
    body = b"WAVE" + b"".join(chunks)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


class AudioValidationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)

    def test_strict_format_accepts_metadata_and_compares_samples(self):
        samples = np.array([0.0, 0.1, -0.1, 0.2], dtype=np.float32)
        candidate = self.d / "candidate.wav"
        reference = self.d / "reference.wav"
        write_wav(candidate, samples, metadata=True)
        write_wav(reference, samples)
        result = av.validate_converted_wav(candidate, reference, expected_frames=4)
        self.assertEqual(result["frames"], 4)
        self.assertEqual(result["sample_format"], "float32")
        self.assertEqual(result["max_abs_error"], 0.0)

    def test_wrong_rate_channels_format_and_frame_count_are_rejected(self):
        samples = np.zeros(4, dtype=np.float32)
        cases = [
            ("rate", {"rate": 48000}, 4, "44100"),
            ("channels", {"channels": 2}, 4, "mono"),
            ("format", {"format_tag": 1, "bits": 16}, 4, "float32"),
            ("frames", {}, 5, "expected 5 frames"),
        ]
        for name, kwargs, expected_frames, message in cases:
            with self.subTest(name=name):
                path = self.d / f"{name}.wav"
                write_wav(path, samples, **kwargs)
                with self.assertRaisesRegex(av.AudioValidationError, message):
                    av.read_converted_wav(path, expected_frames=expected_frames)

    def test_default_frame_count_is_exact(self):
        path = self.d / "short.wav"
        write_wav(path, np.zeros(4, dtype=np.float32))
        with self.assertRaisesRegex(av.AudioValidationError, "782742"):
            av.read_converted_wav(path)

    def test_nonfinite_samples_are_rejected(self):
        path = self.d / "nonfinite.wav"
        write_wav(path, np.array([0.0, np.nan, np.inf, -np.inf], dtype=np.float32))
        with self.assertRaisesRegex(av.AudioValidationError, "NaN or infinite"):
            av.read_converted_wav(path, expected_frames=4)

    def test_equivalence_uses_numerical_tolerances(self):
        reference_samples = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
        reference = self.d / "reference.wav"
        candidate = self.d / "candidate.wav"
        write_wav(reference, reference_samples)
        # Small isolated differences are within both numerical tolerances.
        candidate_samples = reference_samples.copy()
        candidate_samples[::100] += 0.0005
        write_wav(candidate, candidate_samples)
        result = av.validate_converted_wav(candidate, reference, expected_frames=1000)
        self.assertLess(result["rms_error"], av.RMS_TOLERANCE)

        # A systematic offset has a small maximum error but excessive RMS error.
        write_wav(candidate, reference_samples + 0.0005)
        with self.assertRaisesRegex(av.AudioValidationError, "equivalence failed"):
            av.validate_converted_wav(candidate, reference, expected_frames=1000)

        # A materially changed sample is rejected as well.
        changed = reference_samples.copy()
        changed[100] += 0.1
        write_wav(candidate, changed)
        with self.assertRaisesRegex(av.AudioValidationError, "equivalence failed"):
            av.validate_converted_wav(candidate, reference, expected_frames=1000)

    def test_reference_is_required_and_source_hash_is_checked(self):
        candidate = self.d / "candidate.wav"
        write_wav(candidate, np.zeros(4, dtype=np.float32))
        with self.assertRaises(av.MissingReferenceError):
            av.validate_converted_wav(candidate, None, expected_frames=4)
        with self.assertRaisesRegex(av.AudioValidationError, "atol"):
            av.validate_converted_wav(candidate, None, expected_frames=4, atol=-1.0)
        reference = self.d / "untrusted.wav"
        reference.write_bytes(b"not the trusted source")
        with self.assertRaisesRegex(av.AudioValidationError, "untrusted reference"):
            av.validate_converted_wav(
                candidate, reference, expected_frames=4,
                expected_source_sha256="0" * 64)

    def test_approved_hash_is_an_exact_match_fast_path(self):
        candidate = self.d / "candidate.wav"
        write_wav(candidate, np.zeros(4, dtype=np.float32))
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        result = av.validate_converted_wav(
            candidate, None, expected_frames=4, approved_sha256=digest)
        self.assertTrue(result["exact_match"])

    def test_converter_delegates_to_shared_validator(self):
        candidate = self.d / "candidate.wav"
        source = self.d / "candidate_source.wav"
        candidate.write_bytes(b"candidate")
        source.write_bytes(b"source")
        with mock.patch.object(pl.av, "validate_converted_wav", return_value={}) as validate:
            pl._validate_di_audio(candidate)
        validate.assert_called_once_with(
            candidate, source,
            expected_source_sha256=av.TRUSTED_SOURCE_SHA256,
            approved_sha256=pl.a.DI_SHA256)

    def test_custom_silent_recordings_require_verified_reference(self):
        for name in ("silent-a.wav", "silent-b.wav"):
            candidate = self.d / name
            write_wav(candidate, np.zeros(av.REFERENCE_FRAMES, dtype=np.float32))
            with self.subTest(name=name), self.assertRaises(CompositionRefusal) as ctx:
                pl._validate_di_audio(candidate)
            self.assertEqual(ctx.exception.code, "missing_di_reference")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
    def test_trusted_48k_reference_is_resampled_for_equivalence(self):
        rate = 48000
        t = np.arange(4800, dtype=np.float64) / rate
        source_samples = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        source = self.d / "source.wav"
        write_wav(source, source_samples, rate=rate)
        candidate = self.d / "candidate.wav"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", str(source), "-af", av.RESAMPLER,
            "-ar", "44100", "-ac", "1", "-c:a", "pcm_f32le", str(candidate),
        ], check=True, capture_output=True)
        result = av.validate_converted_wav(
            candidate, source, expected_frames=4410,
            expected_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual(result["frames"], 4410)
        self.assertEqual(result["max_abs_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
