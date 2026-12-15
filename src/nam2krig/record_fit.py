#!/usr/bin/env python3
"""Fit the 256-bin record against the fine (band-power) target through the player's response.

The player does not interpolate the 256 dB bins linearly: it synthesises a minimum-phase FIR
(512 taps, real cepstrum of the log-magnitude curve) from them. That was measured on this
emulator: single-bin bumps at bins 2..255 and composites made only of those bins match the
synthesis model to 0.02-0.1 dB rms. The lowest bin (86 Hz) is handled by the player by a
separate low-frequency path; its measured per-dB response is supplied by the table
(`fine.bin1_response_db`) and added linearly here.

`refine_record` chooses the 256 record values (bin 0 fixed flat, 1..255 free) that minimise the
energy-weighted squared error between that modelled response and the measured fine target
`p_nam - p_flat` over 60-8000 Hz (the caller adds extra weight below 90 Hz so the fit does not
trade the sub-first-bin band away), with a small ridge towards the point-sampled record so bins
the fit bands barely constrain (above 8 kHz) stay near their calibrated values.
"""
from __future__ import annotations

import math

import numpy as np

N_FIR = 512
N_BINS = 256
_DB_TRANSFORM = 20.0 / math.log(10.0)   # 20/log(10) for ln amplitude -> dB
_LN_PER_DB = math.log(10.0) / 20.0
_CACHE: dict = {}


def _db_to_ln(db):
    return np.asarray(db, float) * _LN_PER_DB


def _linear_map() -> np.ndarray:
    """M[bin, k]: complex log-spectrum at FFT bin `bin` for 1 dB in record bin k.

    The real log-magnitude spectrum has 257 bins (0..256); bin 256 (Nyquist) is held flat, and
    bins 257..511 mirror 255..1. Folding the real cepstrum gives the causal log spectrum whose
    inverse FFT is the minimum-phase impulse response.
    """
    if "M" in _CACHE:
        return _CACHE["M"]
    n = N_FIR
    # spectra: one unit of log-magnitude (in dB) in each record bin, shape (n//2+1, 256)
    lm = np.zeros((n // 2 + 1, N_BINS))
    for k in range(N_BINS):
        lm[k, k] = 1.0
    c = np.fft.irfft(lm, n=n, axis=0)                  # real cepstrum
    cp = np.zeros((n, N_BINS))
    cp[0] = c[0]
    cp[1:n // 2] = 2.0 * c[1:n // 2]
    cp[n // 2] = c[n // 2]
    log_h = np.fft.fft(cp, axis=0)                     # (n, 256) complex
    M = _db_to_ln(1.0) * log_h                         # dB -> ln amplitude
    _CACHE["M"] = M
    return M


def _kernel(freqs: np.ndarray, rate: int) -> np.ndarray:
    """K[i, n] = exp(-j 2 pi f_i n / rate) composed with the inverse FFT, i.e. the DTFT
    response of an n-sample impulse at band centre frequencies."""
    key = ("K", tuple(np.round(freqs, 4)), int(rate))
    if key in _CACHE:
        return _CACHE[key]
    n = N_FIR
    idx = np.arange(n)
    e = np.exp(-2j * np.pi * np.outer(np.asarray(freqs, float) / rate, idx))
    f_inv = np.fft.ifft(np.eye(n), axis=0)             # inverse DFT matrix: h = f_inv @ H
    K = e @ f_inv
    _CACHE[key] = K
    return K


def _response(record_db: np.ndarray, freqs: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(magnitude response dB, complex response, complex H spectrum) for the record curve."""
    M = _linear_map()
    K = _kernel(freqs, rate)
    log_h = M @ np.asarray(record_db, float)
    H = np.exp(log_h)
    R = K @ H
    D = _DB_TRANSFORM * np.log(np.maximum(np.abs(R), 1e-30))
    return D, R, H


def predict_response(record_db, freqs, rate: int, bin1_response_db=None) -> np.ndarray:
    """Predicted delivered dB response of `record_db` at `freqs` (Hz)."""
    r = np.asarray(record_db, float).copy()
    b1 = float(r[1])
    if bin1_response_db is not None:
        r[1] = 0.0
    D, _, _ = _response(r, freqs, rate)
    if bin1_response_db is not None:
        D = D + b1 * np.asarray(bin1_response_db, float)
    return D


def refine_record(record_db, target_fine_db, weights_db, freqs, rate: int,
                  bin1_response_db=None, lam: float = 0.002, max_iter: int = 8,
                  bounds: tuple[float, float] = (-60.0, 40.0),
                  fit_band: tuple[float, float] = (60.0, 8000.0),
                  free_bin1: bool = True,
                  bin1_max_delta: float | None = None) -> tuple[list[float], dict]:
    """Fit the 256-bin record to a fine target through the player's response model.

    `record_db`      the current point-sampled record (256 dB values, bin 0 flat)
    `target_fine_db` target delivered response (dB) at `freqs` (band centres)
    `weights_db`     band levels (dB, e.g. the NAM output band powers) used as energy weights
    `bin1_response_db` per-dB delivered response of record bin 1 at `freqs` (optional)
    Returns (new_record_db, diagnostics). If anything is missing/invalid the input is returned
    unchanged with `applied: False`.
    """
    r0 = np.asarray(record_db, float).copy()
    T_all = np.asarray(target_fine_db, float)
    W_all = np.asarray(weights_db, float)
    f_all = np.asarray(freqs, float)
    if len(r0) != N_BINS or len(T_all) != len(f_all) or len(W_all) != len(f_all):
        return list(map(float, r0)), {"applied": False, "why": "shape mismatch"}
    fit = (f_all >= fit_band[0]) & (f_all <= fit_band[1])
    if int(fit.sum()) < 4:
        return list(map(float, r0)), {"applied": False, "why": "too few fit bands"}
    T = T_all[fit]
    w = 10.0 ** (W_all[fit] / 10.0)
    if not np.isfinite(w).all() or float(w.sum()) <= 0:
        return list(map(float, r0)), {"applied": False, "why": "bad weights"}
    w = w / w.sum()
    sw = np.sqrt(w)
    freqs = f_all[fit]
    drates = _kernel(freqs, rate)

    g1 = None
    if bin1_response_db is not None:
        g1 = np.asarray(bin1_response_db, float)[fit]

    def eval_state(r):
        rr = r.copy()
        b1 = float(rr[1])
        if g1 is not None:
            rr[1] = 0.0
        M = _linear_map()
        log_h = M @ rr
        H = np.exp(log_h)
        R = drates @ H
        D = _DB_TRANSFORM * np.log(np.maximum(np.abs(R), 1e-30))
        if g1 is not None:
            D = D + b1 * g1
        return D, R, H

    r = r0.copy()
    r[0] = 0.0
    D, R, H = eval_state(r)
    e = sw * (D - T)
    ridge = r[1:] - r0[1:]
    fit_ss0 = float(np.sum(e * e))
    obj = float(fit_ss0 + lam * np.sum(ridge * ridge))
    obj0 = obj

    def jacobian(H, R):
        # variables are r[1..255] (255 columns)
        J = np.empty((len(freqs), N_BINS - 1))
        if g1 is not None:
            J[:, 0] = sw * g1
        else:
            # if no separate bin-1 model, bin1 is part of the minphase map; use M column
            pass
        M = _linear_map()
        cols = np.arange(2, N_BINS)
        if g1 is None:
            cols = np.arange(1, N_BINS)
            col_slice = slice(0, N_BINS - 1)
        else:
            col_slice = slice(1, N_BINS - 1)
        # derivative of the complex response wrt each record bin
        dR = drates @ (H[:, None] * M[:, cols])            # (nf, ncols)
        dD = _DB_TRANSFORM * np.real(dR / R[:, None])
        J[:, col_slice] = sw[:, None] * dD
        return J

    iters = 0
    for it in range(max_iter):
        J = jacobian(H, R)
        if not free_bin1:
            J[:, 0] = 0.0
        Jw = J.T @ J
        Jw[np.diag_indices_from(Jw)] += lam
        grad = J.T @ e + lam * ridge
        if not free_bin1:
            grad[0] = 0.0
        try:
            step = np.linalg.solve(Jw, -grad)
        except np.linalg.LinAlgError:
            break
        # modest damping / line search
        accepted = False
        alpha = 1.0
        for _ in range(6):
            r_new = r.copy()
            r_new[1:] = np.clip(r[1:] + alpha * step, bounds[0], bounds[1])
            if not free_bin1:
                r_new[1] = r0[1]
            elif bin1_max_delta is not None:
                r_new[1] = float(np.clip(r_new[1], r0[1] - bin1_max_delta,
                                         r0[1] + bin1_max_delta))
            r_new[0] = 0.0
            Dn, Rn, Hn = eval_state(r_new)
            en = sw * (Dn - T)
            rn = r_new[1:] - r0[1:]
            objn = float(np.sum(en * en) + lam * np.sum(rn * rn))
            if objn < obj - 1e-12:
                r, D, R, H, e, ridge, obj = r_new, Dn, Rn, Hn, en, rn, objn
                accepted = True
                break
            alpha *= 0.5
        iters = it + 1
        if not accepted or float(np.linalg.norm(alpha * step)) < 1e-4:
            break
    fit_ss1 = float(np.sum(e * e))
    info = {
        "applied": True,
        "iterations": iters,
        "n_bands": int(fit.sum()),
        "fit_rms_before_db": round(math.sqrt(fit_ss0), 3),
        "fit_rms_after_db": round(math.sqrt(fit_ss1), 3),
        "rms_change_db": round(float(np.std(r[1:] - r0[1:])), 3),
        "max_change_db": round(float(np.max(np.abs(r[1:] - r0[1:]))), 3),
        "ridge": lam,
        "bands_hz": [round(float(freqs[0]), 1), round(float(freqs[-1]), 1)],
    }
    return [0.0] + [round(float(v), 5) for v in r[1:]], info
