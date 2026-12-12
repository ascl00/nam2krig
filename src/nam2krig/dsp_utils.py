#!/usr/bin/env python3
"""The converter's DSP helpers, self-contained.

The functions live here **verbatim** from the development helpers so the shipped path has no
external dependencies beyond numpy; numerical equality was verified at extraction time.

Nothing here shells out or reads a file: pure numpy/math.
"""
from __future__ import annotations

import math

import numpy as np

RATE = 44100
WELCH = 16384                    # the estimator's Welch frame (common.WELCH)
BIN_HZ = RATE / 512.0            # 86.1328125 Hz, the record's bin spacing
BIN_HZ_HALF = BIN_HZ / 4.0


def psd(x: np.ndarray):
    """Hann-Welch power spectral density on the estimator's 2-15 s window."""
    a = np.asarray(x[2 * RATE:15 * RATE], float)
    n = WELCH
    w = np.hanning(n)
    acc = np.zeros(n // 2 + 1)
    frames = max((len(a) - n) // n, 1)
    for i in range(frames):
        seg = a[i * n:i * n + n]
        if len(seg) < n:
            break
        acc += np.abs(np.fft.rfft(seg * w)) ** 2
    return np.fft.rfftfreq(n, 1.0 / RATE), acc / frames


def sample_psd(f, p, k, half=BIN_HZ_HALF):
    """The Welch PSD sampled at the record's bin `k*86.13 Hz` (mean over a quarter bin)."""
    m = (f >= k * BIN_HZ - half) & (f <= k * BIN_HZ + half)
    return 10 * math.log10(max(float(p[m].mean()), 1e-30)) if m.any() else None


def band(x, lo, hi):
    """Brick-wall band-pass by FFT (0 outside [lo, hi])."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / RATE)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n)


def decay_rate(x, band_lo=2000.0, band_hi=8000.0, hop=441, win=882, tail=6615):
    """Median HF-envelope decay slope (dB/s) after envelope peaks."""
    hf = band(x, band_lo, band_hi)
    env = np.array([math.sqrt(max(np.mean(hf[i:i + win] ** 2), 1e-30))
                    for i in range(0, len(hf) - win, hop)])
    db = 20 * np.log10(np.maximum(env, 1e-9))
    peak = max(db) if len(db) else 0
    slopes = []
    for i in range(2, len(db) - 3):
        if not (db[i] > db[i - 1] and db[i] >= db[i + 1] and db[i] > peak - 35):
            continue
        m = min(len(db), i + tail // hop)
        seg = db[i:m]
        if len(seg) < 8 or seg[0] - seg[-1] < 12:      # need a real fall
            continue
        t = np.arange(len(seg)) * hop / RATE
        slopes.append(np.polyfit(t, seg, 1)[0])
    return float(np.median(slopes)) if slopes else float("nan"), len(slopes)


def shelf(cut_db: float, f_lo: float = 2000.0, f_hi: float = 4000.0) -> list[float]:
    """dB gain per bin: 0 below f_lo, cut_db above f_hi, cos-tapered between."""
    out = []
    for k in range(256):
        f = k * BIN_HZ
        if k == 0 or f <= f_lo:
            out.append(0.0)
        elif f >= f_hi:
            out.append(cut_db)
        else:
            t = (math.log(f) - math.log(f_lo)) / (math.log(f_hi) - math.log(f_lo))
            out.append(cut_db * 0.5 * (1 - math.cos(math.pi * t)))
    return out

def band_power_np(signal: np.ndarray, edges) -> tuple[list[float], list[int]]:
    """Mean power per band on an exact 1/24-octave grid (Hann, `WELCH`-point frames)."""
    n = WELCH
    window = np.hanning(n)
    out = np.zeros(len(edges) - 1)
    counts = [0] * (len(edges) - 1)
    freqs = np.fft.rfftfreq(n, 1.0 / RATE)
    power = np.zeros(len(freqs))
    start = 0
    while start + n <= len(signal):
        frame = np.asarray(signal[start:start + n], dtype=float) * window
        power += np.abs(np.fft.rfft(frame)) ** 2
        start += n
    power /= max(start // n, 1)
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        m = (freqs >= lo) & (freqs < hi)
        counts[i] = int(m.sum())
        if m.any():
            out[i] = float(power[m].mean())
    return list(out), counts


def cross_spectrum_ir(di: np.ndarray, ref: np.ndarray):
    """Hann-Welch H1 estimate H = mean(conj(X)Y)/mean(|X|^2), then irfft to an IR."""
    n = WELCH
    window = np.hanning(n)
    sxy = np.zeros(n // 2 + 1, dtype=complex)
    sxx = np.zeros(n // 2 + 1)
    count = 0
    for start in range(0, len(di) - n + 1, n):
        x = np.asarray(di[start:start + n], dtype=float) * window
        y = np.asarray(ref[start:start + n], dtype=float) * window
        X = np.fft.rfft(x)
        Y = np.fft.rfft(y)
        sxy += np.conj(X) * Y
        sxx += np.abs(X) ** 2
        count += 1
    h = sxy / np.maximum(sxx, 1e-30)
    ir = np.fft.irfft(h, n)
    return h, ir, count
