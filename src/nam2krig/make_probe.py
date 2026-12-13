#!/usr/bin/env python3
"""Regenerate `fixtures/probe.wav` — the fixed synthetic stimulus used for the small-signal check.

The probe is an **exponential log sweep** (25 Hz → 18 kHz, 8 s, equal energy per octave, cosine
fades) at a fixed **−30 dBFS peak**. It is rendered through the NAM core and used only to measure
`ss_gain` (the small-signal class gain) against the table's compiled response; it never reaches the
rig. Being synthetic, it is **shipped** (unlike the DI, which is a recording).

The output is deterministic **in shape**; the last bits of the samples depend on the platform's
`np.sin`/`np.cos` kernels, so `tests/test_make_probe.py` pins the shipped file's MD5 and compares a
regenerated copy sample-wise to one 24-bit step. (`ss_gain` is a ratio, so this is immaterial.)

The shipped file is pinned by `tests/test_make_probe.py`:

    python3 src/nam2krig/make_probe.py                 # -> fixtures/probe.wav
    python3 src/nam2krig/make_probe.py --out /tmp/p.wav

`ss_gain` is a **ratio** of the NAM's output at two levels, so the probe's absolute level does not
matter (a scaled copy gives the same value); the shape and the frequency range are what matter.
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np

RATE = 44100
ROOT = Path(__file__).resolve().parents[2]


def sweep(seconds: float, f1: float, f2: float, peak: float, fade: float) -> np.ndarray:
    n = int(round(seconds * RATE))
    t = np.arange(n) / RATE
    ratio = f2 / f1
    phase = 2.0 * math.pi * f1 * seconds / math.log(ratio) * (ratio ** (t / seconds) - 1.0)
    x = peak * np.sin(phase)
    m = int(round(fade * RATE))
    if m > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, m))
        x[:m] *= ramp
        x[-m:] *= ramp[::-1]
    return x


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    """32-bit float mono WAV (the readers accept it)."""
    payload = samples.astype("<f4").tobytes()
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload), b"WAVE",
                       b"fmt ", 16, 3, 1, rate, rate * 4, 4, 32,
                       b"data", len(payload)) + payload


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "fixtures" / "probe.wav")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--low", type=float, default=25.0)
    p.add_argument("--high", type=float, default=18000.0)
    p.add_argument("--peak-dbfs", type=float, default=-30.0)
    p.add_argument("--fade", type=float, default=0.25)
    args = p.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    x = sweep(args.seconds, args.low, args.high, 10.0 ** (args.peak_dbfs / 20.0), args.fade)
    args.out.write_bytes(wav_bytes(x, RATE))
    print(f"written {args.out}: {len(x)} frames @ {RATE} Hz, {args.low:.0f}-{args.high:.0f} Hz, "
          f"peak {20 * math.log10(float(np.max(np.abs(x)))):+.2f} dBFS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
