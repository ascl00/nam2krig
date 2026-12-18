#!/usr/bin/env python3
"""Shared linear-measurement toolkit for the converter pipeline.

The primitives here are runtime code -- `measurements.py` and `converter.py` read and
compare renders through them -- so they live in the package. The Mesa-1 research CLI
that once shared this module (target/map/eval subcommands over dump words) is
development tooling and lives at ``tools/n1_measure.py``; it imports these helpers
from here.

Target: **H_nam(f) = NAM render (48 k, resampled to 44.1) / DI (44.1)**. The NAM has a
built-in cabinet, so the cabinet is part of the target and no IR is added.

The record is a 256-point curve the DSP interpolates through; bin k sits at
**k * 86.1328 Hz** (44.1 kHz / 512; the bin-scale notch test on this rig measured
bin k at k x 86.13 Hz, not the band centre). A is therefore sampled at kB on a narrow
(+-21.5 Hz) power average, not averaged over the whole [kB,(k+1)B) band.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .dsp_utils import cross_spectrum_ir

RATE = 44100
BIN_HZ = RATE / 512.0            # 86.1328125 Hz
WELCH = 16384
HALF_HZ = BIN_HZ / 4.0           # narrow averaging half-width around each bin frequency


def rd(path: Path, rate: int = RATE) -> np.ndarray:
    """Read an audio file as mono float64 at `rate` through ffmpeg."""
    import subprocess as sp
    return np.frombuffer(sp.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def h_power(di: np.ndarray, out: np.ndarray):
    """Hann-Welch |H|^2 on the scorers' 2-15 s window (mag only; alignment is phase)."""
    lo, hi = 2 * RATE, 15 * RATE
    a = np.asarray(di[lo:hi], dtype=float)
    b = np.asarray(out[lo:hi], dtype=float)
    n = min(len(a), len(b))
    h, _ir, _frames = cross_spectrum_ir(a[:n], b[:n])
    return np.fft.rfftfreq(WELCH, 1.0 / RATE), np.abs(h) ** 2


def at(freqs, power, f, half=HALF_HZ):
    picked = (freqs >= f - half) & (freqs <= f + half)
    return 10 * math.log10(max(float(power[picked].mean()), 1e-30)) if picked.any() else None


def sample_curve(freqs, power) -> list[float | None]:
    """The 256-bin record curve: `at()` sampled at every bin frequency k * BIN_HZ."""
    return [at(freqs, power, k * BIN_HZ) for k in range(256)]
