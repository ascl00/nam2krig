#!/usr/bin/env python3
"""Native NAM rendering, resampling, stimulus generation and render cache.

Owns every subprocess call to the NAM core/ffmpeg and the work-directory
manifest identity (input digests, rates and renderer content digest).  The
spectrum and compression stages consume these observations without spawning
processes themselves.
"""
from __future__ import annotations

from nam2krig.executables import FFMPEG

from ..request import NAM_CORE as DEFAULT_NAM_CORE, ROOT

import hashlib
import json
import math
import os
import struct
import subprocess
from pathlib import Path

import numpy as np

RATE = 44100


def rd(path: Path, rate: int = RATE) -> np.ndarray:
    """Read an audio file as mono float64 at `rate` through ffmpeg."""
    import subprocess as sp
    return np.frombuffer(sp.check_output(
        [FFMPEG, "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")




GAIN_REF_HZ = 44100.0 / 40.0          # 1102.5 Hz — the rate-locked 1 kHz, and the table's f0


GAIN_REF_LEVEL_DBFS = -64.0


GAIN_TONE_S = 1.2


GAIN_TONE_WINDOW = (0.35, 0.95)


GAIN_MAP_HZ = 220.0


GAIN_MAP_LEVELS = (-40.0, -30.0, -20.0, -12.0)


SWELL_HZ = 220.0


SWELL_START_DBFS = -100.0


SWELL_STOP_DBFS = -6.0


SWELL_STEP_DB = 2.0


SWELL_STEP_S = 0.3


SWELL_RAMP_S = 0.02


SWELL_DISCARD_S = 0.1


SWELL_MEASURE_S = 0.2


class MeasurementError(RuntimeError):
    """A measurement could not be acquired (truncated render, unreadable audio).

    The root CLI maps this onto its own refusal type at the adapter boundary;
    the runtime package must not import the CLI.
    """


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def wav32(path: Path, x: np.ndarray, rate: int) -> None:
    """Mono 32-bit float WAV (the NAM core's input format)."""
    payload = np.asarray(x, dtype="<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                                 b"WAVE", b"fmt ", 16, 3, 1, rate, rate * 4, 4, 32,
                                 b"data", len(payload)) + payload)


def read_wav(path: Path, rate: int) -> np.ndarray:
    return np.frombuffer(subprocess.check_output(
        [FFMPEG, "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def tone(rate: int, hz: float, level_dbfs: float, seconds: float = GAIN_TONE_S,
         fade_ms: float = 40.0) -> np.ndarray:
    n = int(round(seconds * rate))
    t = np.arange(n) / rate
    fade = max(int(fade_ms * rate / 1000.0), 1)
    env = np.ones(n)
    env[:fade] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    env[-fade:] = env[:fade][::-1]
    return 10.0 ** (level_dbfs / 20.0) * env * np.sin(2 * math.pi * hz * t)


def tone_amp(x: np.ndarray, rate: int, hz: float) -> float:
    """Amplitude at `hz` of a Hann-windowed segment."""
    n = len(x)
    if n < 256:
        return 0.0
    w = np.hanning(n)
    k = np.exp(-2j * math.pi * hz * np.arange(n) / rate) * w
    return float(abs(2.0 * np.sum(np.asarray(x, float) * k) / w.sum()))


def swell_wave(levels: list[float], rate: int) -> np.ndarray:
    """Phase-continuous 220 Hz sine with a stepped amplitude staircase and smooth transitions."""
    step_n = int(round(SWELL_STEP_S * rate))
    ramp_n = max(2, int(round(SWELL_RAMP_S * rate)))
    n = step_n * len(levels)
    t = np.arange(n) / rate
    x = np.sin(2 * math.pi * SWELL_HZ * t)
    env = np.zeros(n)
    prev = 0.0
    for k, lvl in enumerate(levels):
        i0 = k * step_n
        i1 = i0 + step_n
        target = 10.0 ** (lvl / 20.0)
        m_ = min(ramp_n, step_n)
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(m_) / max(m_ - 1, 1))
        env[i0:i0 + m_] = prev + (target - prev) * w
        env[i0 + m_:i1] = target
        prev = target
    return x * env


def swell_amp(seg: np.ndarray, rate: int, hz: float) -> float:
    n = len(seg)
    k = np.arange(n)
    c = np.sum(seg * np.exp(-2j * math.pi * hz * k / rate))
    return float(2.0 * abs(c) / max(n, 1))


def renderer_identity(nam_core: Path | None = None) -> str:
    """Content sha256 of the render executable this acquisition will use.

    Path or mtime alone misses an in-place replacement, so every work-dir cache
    key carries this digest: a warm build can never serve audio that a different
    renderer produced than the one being asked for now."""
    core = DEFAULT_NAM_CORE if nam_core is None else Path(nam_core)
    try:
        return hashlib.sha256(Path(core).read_bytes()).hexdigest()
    except OSError:
        # no executable to digest (clean checkout, renamed core): acquisition
        # will refuse later; the key still has to be stable, filesystem-safe
        # and unable to collide with a real renderer's digest
        return "absent-" + hashlib.sha256(str(core).encode()).hexdigest()[:12]


def _render_with_core(core: Path, nam: Path, src: Path, out: Path) -> None:
    """Render through the NAM core and publish only completed output.

    The core writes to a staging name and the finished file is published by
    rename, so a failed or partial render cannot poison a later warm build."""
    stage = out.with_name(f"{out.name}.{os.getpid()}.part")
    try:
        run([str(core), str(nam), str(src), str(stage)])
        os.replace(stage, out)
    finally:
        if stage.exists():
            stage.unlink()


def render_work(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
                work: Path, nam_core: Path | None = None) -> dict:
    """Render the DI and the probe through the model; reuse a verified warm cache.

    Returns the legacy path dict (keys `nam_out`, `nam_native`, `probe_out`; a
    warm hit adds `di_nam`, `probe44`, `probe_nam` and `cached: True`). The
    work-dir manifest (`renders.json`) carries the input digests, both rates and
    the renderer content digest (`renderer_identity`); an older manifest without
    one is a miss. Core renders publish through a staging path, so a failed
    render cannot poison a later warm build. See the module docstring for what
    the cache key does *not* cover.
    """
    core = DEFAULT_NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    di_nam = work / f"di_{nam_rate}.wav"
    nam_48 = work / f"nam_{nam_rate}.wav"
    nam_out = work / f"nam_{rate}.wav"
    probe44 = work / "probe_m30.wav"
    probe_nam = work / f"probe_{nam_rate}.wav"
    probe_out = work / f"nam_probe_{nam_rate}.wav"
    # The cache is keyed by file *name*, so a shared work dir must prove it was warmed for
    # **these** inputs: `renders.json` carries the digests of everything the renders depend on.
    # A missing or mismatched manifest re-renders rather than trusting stale files.
    def _digest(p) -> str | None:
        try:
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()
        except OSError:
            return None
    # schema 2 adds the renderer content digest: a work dir warmed by another
    # executable (or by an older manifest without one) is a miss, never stale audio
    identity = {"schema": "nam2krig-work/2", "nam": _digest(nam), "di": _digest(di),
                "probe": _digest(probe), "rate": rate, "nam_rate": nam_rate,
                "renderer": renderer_identity(core)}
    if all(f.is_file() and f.stat().st_size > 1000 for f in (di_nam, nam_48, nam_out,
                                                             probe44, probe_nam, probe_out)):
        try:
            cached = json.loads((work / "renders.json").read_text())
        except (OSError, ValueError):
            cached = None
        if isinstance(cached, dict) and all(cached.get(k) == v for k, v in identity.items()):
            # a shared work dir re-uses the source render instead of re-running the core
            return {"di_nam": di_nam, "nam_native": nam_48, "nam_out": nam_out,
                    "probe44": probe44, "probe_nam": probe_nam, "probe_out": probe_out,
                    "cached": True}
    # Invalidate any earlier manifest before touching cached work files: if the
    # sequence below fails partway, the directory must not look warm for the
    # *previous* renderer (audio from two cores in one directory). The fresh
    # manifest is published only after every render succeeds.
    (work / "renders.json").unlink(missing_ok=True)
    run([FFMPEG, "-v", "error", "-y", "-i", str(di),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(nam_rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(di_nam)])
    _render_with_core(core, nam, di_nam, nam_48)
    run([FFMPEG, "-v", "error", "-y", "-i", str(nam_48),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(nam_out)])
    # the probe: a -30 dBFS sweep, rendered at the model rate (small-signal gain class check)
    probe44 = work / "probe_m30.wav"
    probe_nam = work / f"probe_{nam_rate}.wav"
    probe_out = work / f"nam_probe_{nam_rate}.wav"
    x = rd(probe)
    rms = math.sqrt(float(np.mean(x ** 2)))
    wav32(probe44, x * 10 ** ((-30.0 - 20 * math.log10(rms)) / 20.0), rate)
    run([FFMPEG, "-v", "error", "-y", "-i", str(probe44),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(nam_rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(probe_nam)])
    _render_with_core(core, nam, probe_nam, probe_out)
    if all(identity[k] is not None for k in ("nam", "di", "probe")):
        (work / "renders.json").write_text(json.dumps(identity, indent=1, sort_keys=True) + "\n")
    return {"nam_out": nam_out, "nam_native": nam_48, "probe_out": probe_out}


def _wav32_bytes(samples: np.ndarray, rate: int) -> bytes:
    payload = np.asarray(samples, dtype="<f4").tobytes()
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                       b"WAVE", b"fmt ", 16, 3, 1, int(rate), int(rate) * 4, 4, 32,
                       b"data", len(payload)) + payload


class _WavError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _read_native_wav(path: Path, *, expected_rate: int,
                     expected_frames: int | None = None) -> np.ndarray:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise _WavError("output_unreadable") from exc
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise _WavError("wav_invalid")
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(raw):
        chunk_id = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        start = pos + 8
        end = start + size
        if end > len(raw):
            raise _WavError("wav_invalid")
        if chunk_id == b"fmt ":
            if fmt is not None or size < 16:
                raise _WavError("wav_invalid")
            fmt = raw[start:end]
        elif chunk_id == b"data":
            if data is not None:
                raise _WavError("wav_invalid")
            data = raw[start:end]
        pos = end + (size & 1)
    if fmt is None or data is None:
        raise _WavError("wav_invalid")
    format_tag, channels, rate, byte_rate, block_align, bits = struct.unpack(
        "<HHIIHH", fmt[:16])
    if format_tag != 3 or bits != 32:
        raise _WavError("wav_format_invalid")
    if channels != 1:
        raise _WavError("channel_count_not_mono")
    if rate != int(expected_rate):
        raise _WavError("rate_mismatch")
    if block_align != 4 or byte_rate != int(expected_rate) * 4:
        raise _WavError("wav_header_invalid")
    if len(data) % block_align != 0:
        raise _WavError("wav_data_invalid")
    frames = len(data) // block_align
    if expected_frames is not None and frames != int(expected_frames):
        raise _WavError("frame_count_mismatch")
    y = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.all(np.isfinite(y)):
        raise _WavError("nonfinite_output")
    return y


def _run_render_process(core: Path, model: Path, src: Path, out: Path):
    return subprocess.run(
        [str(core), str(model), str(src), str(out)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


__all__ = [
    "ROOT", "DEFAULT_NAM_CORE", "MeasurementError", "sha256_file", "run",
    "wav32", "read_wav", "tone", "tone_amp", "swell_wave", "swell_amp",
    "renderer_identity", "render_work", "rd", "_WavError", "_read_native_wav",
    "_wav32_bytes", "_run_render_process",
]
