"""Shared validation for the calibrated 44.1 kHz reference DI.

The downloader and converter use this module so both enforce the same audio
contract.  Container bytes are deliberately not used as an equivalence check:
metadata and resampler implementation details may differ.  The original
48 kHz download is the trusted reference when it is available; only the known
approved 44.1 kHz DI hash is an exact-match offline exception.
"""
from __future__ import annotations

from nam2krig.executables import FFMPEG

import hashlib
import math
import struct
import subprocess
from pathlib import Path

import numpy as np

REFERENCE_RATE_HZ = 44100
REFERENCE_CHANNELS = 1
REFERENCE_FORMAT_TAG = 3  # WAVE_FORMAT_IEEE_FLOAT
REFERENCE_BITS_PER_SAMPLE = 32
REFERENCE_BLOCK_ALIGN = 4
REFERENCE_FRAMES = 782742
REFERENCE_FRAME_TOLERANCE = 4
RESAMPLER = "aresample=resampler=soxr:precision=28"
TRUSTED_SOURCE_SHA256 = "778488c3fd7b969338558994724a398220fd5d4db493752c0059f590bb041171"

# Float32 quantization is much smaller than these limits.  They allow small
# resampler/rounding differences while rejecting a different performance or a
# materially altered recording.
ABS_TOLERANCE = 1e-3
REL_TOLERANCE = 1e-3
RMS_TOLERANCE = 1e-4


class AudioValidationError(ValueError):
    """The candidate or its trusted reference failed audio validation."""


class MissingReferenceError(AudioValidationError):
    """No trusted reference was supplied for equivalence validation."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_source(path: Path, expected: str | None = None) -> tuple[bool, str]:
    """Verify the exact upstream 48 kHz download bytes."""
    expected = expected or TRUSTED_SOURCE_SHA256
    path = Path(path)
    if not path.is_file():
        return False, f"missing: {path}"
    got = sha256_of(path)
    if got != expected:
        return False, f"sha256 {got} does not match {expected}"
    return True, f"sha256 {got} ok"


def source_path_for_output(out: Path) -> Path:
    """Return the conventional verified-source sidecar for a 44.1 kHz output."""
    out = Path(out)
    return out.with_name(out.stem + "_source.wav")


def _read_riff(path: Path) -> tuple[bytes, bytes]:
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise AudioValidationError("not a RIFF/WAVE file")
    if struct.unpack("<I", raw[4:8])[0] != len(raw) - 8:
        raise AudioValidationError("RIFF size does not match the file length")
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(raw):
        chunk_id = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        start = pos + 8
        end = start + size
        if end > len(raw):
            raise AudioValidationError("truncated WAV chunk")
        if chunk_id == b"fmt ":
            if fmt is not None or size < 16:
                raise AudioValidationError("invalid or duplicate fmt chunk")
            fmt = raw[start:end]
        elif chunk_id == b"data":
            if data is not None:
                raise AudioValidationError("duplicate data chunk")
            data = raw[start:end]
        pos = end + (size & 1)
    if pos != len(raw) or fmt is None or data is None:
        raise AudioValidationError("missing or trailing WAV data")
    return fmt, data


def read_converted_wav(path: Path, *, expected_frames: int = REFERENCE_FRAMES) -> np.ndarray:
    """Read and strictly validate a 44.1 kHz mono float32 reference WAV.

    The returned array is float64 solely to make numerical comparison accurate;
    the on-disk representation is required to be IEEE float32.
    """
    if isinstance(expected_frames, bool) or not isinstance(expected_frames, int) or expected_frames <= 0:
        raise AudioValidationError("expected_frames must be a positive integer")
    path = Path(path)
    try:
        fmt, data = _read_riff(path)
        tag, channels, rate, byte_rate, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
        if (tag, channels, rate, bits) != (
                REFERENCE_FORMAT_TAG, REFERENCE_CHANNELS, REFERENCE_RATE_HZ,
                REFERENCE_BITS_PER_SAMPLE):
            raise AudioValidationError(
                "expected 44100 Hz mono IEEE float32 audio; "
                f"got format={tag}, channels={channels}, rate={rate}, bits={bits}")
        if block_align != REFERENCE_BLOCK_ALIGN or byte_rate != REFERENCE_RATE_HZ * REFERENCE_BLOCK_ALIGN:
            raise AudioValidationError("invalid float32 WAV block alignment or byte rate")
        expected_bytes = expected_frames * REFERENCE_BLOCK_ALIGN
        if len(data) != expected_bytes:
            raise AudioValidationError(
                f"expected {expected_frames} frames ({expected_bytes} data bytes), "
                f"got {len(data) // REFERENCE_BLOCK_ALIGN} frames ({len(data)} data bytes)")
        samples = np.frombuffer(data, dtype="<f4").astype(np.float64)
    except (OSError, struct.error) as exc:
        raise AudioValidationError(f"could not read WAV {path}: {exc}") from exc
    if not np.all(np.isfinite(samples)):
        raise AudioValidationError("WAV contains NaN or infinite samples")
    return samples


def _decode_reference(path: Path, expected_frames: int) -> np.ndarray:
    """Decode a trusted reference to 44.1 kHz mono float64 samples.

    A strict 44.1 kHz float32 reference is read directly.  Other trusted
    references, notably the original 48 kHz download, are decoded/resampled by
    ffmpeg without writing another recording.
    """
    path = Path(path)
    try:
        return read_converted_wav(path, expected_frames=expected_frames)
    except AudioValidationError:
        pass
    command = [
        FFMPEG, "-v", "error", "-i", str(path), "-af", RESAMPLER,
        "-ar", str(REFERENCE_RATE_HZ), "-ac", "1", "-f", "f64le", "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True)
    except OSError as exc:
        raise AudioValidationError(f"could not run ffmpeg for reference {path}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-500:]
        raise AudioValidationError(f"could not decode reference {path}: {detail}")
    if not result.stdout or len(result.stdout) % 8:
        raise AudioValidationError(f"reference {path} did not decode to complete float64 samples")
    samples = np.frombuffer(result.stdout, dtype="<f8")
    if not np.all(np.isfinite(samples)):
        raise AudioValidationError("reference contains NaN or infinite samples")
    return samples


def validate_converted_wav(
        candidate: Path,
        reference: Path | None,
        *,
        expected_frames: int = REFERENCE_FRAMES,
        expected_source_sha256: str | None = None,
        approved_sha256: str | None = None,
        atol: float = ABS_TOLERANCE,
        rtol: float = REL_TOLERANCE,
        rms_atol: float = RMS_TOLERANCE,
) -> dict:
    """Validate candidate format/samples and numerical equivalence to reference.

    Strict candidate validation always happens first.  ``approved_sha256``
    permits only the known approved DI bytes to bypass reference lookup for
    offline use; every other candidate still needs a trusted reference.
    ``reference=None`` is otherwise never a bypass.  If
    ``expected_source_sha256`` is supplied, the reference itself must be the
    exact trusted upstream download before it is decoded.
    """
    for name, value in (("atol", atol), ("rtol", rtol), ("rms_atol", rms_atol)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise AudioValidationError(f"{name} must be a finite non-negative number")
    candidate = Path(candidate)
    candidate_samples = read_converted_wav(candidate, expected_frames=expected_frames)
    if approved_sha256 is not None and sha256_of(candidate) == approved_sha256:
        return {
            "sample_rate": REFERENCE_RATE_HZ,
            "channels": REFERENCE_CHANNELS,
            "sample_format": "float32",
            "frames": len(candidate_samples),
            "duration": len(candidate_samples) / REFERENCE_RATE_HZ,
            "max_abs_error": 0.0,
            "rms_error": 0.0,
            "atol": atol,
            "rtol": rtol,
            "rms_atol": rms_atol,
            "exact_match": True,
        }
    if reference is None:
        raise MissingReferenceError("a trusted reference DI is required")
    reference = Path(reference)
    if expected_source_sha256 is not None:
        ok, why = verify_source(reference, expected_source_sha256)
        if not ok:
            raise AudioValidationError(f"untrusted reference: {why}")
    reference_samples = _decode_reference(reference, expected_frames)
    difference = len(reference_samples) - len(candidate_samples)
    if abs(difference) > REFERENCE_FRAME_TOLERANCE:
        raise AudioValidationError(
            f"reference has {len(reference_samples)} frames after resampling; "
            f"candidate has {len(candidate_samples)}")
    if difference > 0:
        reference_samples = reference_samples[:len(candidate_samples)]
    elif difference < 0:
        reference_samples = np.pad(reference_samples, (0, -difference))
    if not np.all(np.isfinite(reference_samples)):
        raise AudioValidationError("reference contains NaN or infinite samples")
    delta = candidate_samples - reference_samples
    max_abs_error = float(np.max(np.abs(delta)))
    rms_error = float(np.sqrt(np.mean(delta * delta)))
    if (not np.allclose(candidate_samples, reference_samples, atol=atol, rtol=rtol)
            or rms_error > rms_atol):
        raise AudioValidationError(
            "audio equivalence failed: "
            f"max_abs_error={max_abs_error:.9g}, rms_error={rms_error:.9g}, "
            f"atol={atol:g}, rtol={rtol:g}, rms_atol={rms_atol:g}")
    return {
        "sample_rate": REFERENCE_RATE_HZ,
        "channels": REFERENCE_CHANNELS,
        "sample_format": "float32",
        "frames": len(candidate_samples),
        "duration": len(candidate_samples) / REFERENCE_RATE_HZ,
        "max_abs_error": max_abs_error,
        "rms_error": rms_error,
        "atol": atol,
        "rtol": rtol,
        "rms_atol": rms_atol,
        "exact_match": False,
    }


__all__ = [
    "ABS_TOLERANCE", "REL_TOLERANCE", "RMS_TOLERANCE", "REFERENCE_RATE_HZ", "REFERENCE_CHANNELS",
    "REFERENCE_FORMAT_TAG", "REFERENCE_BITS_PER_SAMPLE", "REFERENCE_BLOCK_ALIGN",
    "REFERENCE_FRAMES", "REFERENCE_FRAME_TOLERANCE", "RESAMPLER",
    "TRUSTED_SOURCE_SHA256", "AudioValidationError", "MissingReferenceError",
    "sha256_of", "verify_source", "source_path_for_output", "read_converted_wav",
    "validate_converted_wav",
]
