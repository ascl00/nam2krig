#!/usr/bin/env python3
"""Mesa 1.nam direct record: measure the NAM target, the flat baseline, and the map.

Target: **H_nam(f) = NAM render (48 k, resampled to 44.1) / DI (44.1)**. The NAM has a
built-in cabinet, so the cabinet is part of the target and no IR is added.

The record is the difference the krig must add on top of its own flat-record build:

    A(f) = H_nam(f) - H_flat_krig(f)          (dB, per record bin)

Both are measured on **the same DI**: this is the NAM's *linearised* response at the DI's
own operating point — the only object a linear 256-bin record can hold. The same pair is
also measured on the broadband sweep as a **level / stimulus cross-check**; where the two
disagree, that is the NAM's nonlinearity, not an encoder error.

The record is a 256-point curve the DSP interpolates through; bin k sits at
**k * 86.1328 Hz** (44.1 kHz / 512; the bin-scale notch test on this rig measured
bin k at k x 86.13 Hz, not the band centre). A is therefore sampled at kB on a narrow
(+-21.5 Hz) power average, not averaged over the whole [kB,(k+1)B) band.

Usage::

    PYTHONPATH=src python3 -m nam2krig.n1_measure target
    PYTHONPATH=src python3 -m nam2krig.n1_measure map --cell map_c6
    PYTHONPATH=src python3 -m nam2krig.n1_measure eval --cell A
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from . import decode_cab_record as dcr  # noqa: E402
from .decode_amp_blob import decode_blob_payload  # noqa: E402
from .dsp_utils import band_power_np, cross_spectrum_ir  # noqa: E402

RATE = 44100
BIN_HZ = RATE / 512.0            # 86.1328125 Hz
WELCH = 16384
HALF_HZ = BIN_HZ / 4.0           # narrow averaging half-width around each bin frequency
DI_TRUST_HZ = 3000.0
HOLD_HZ = 15500.0
FLAT_UNIT = 1.0 / 128.0
BASE = ROOT / "out" / "n1_measure"
DI_WAV = ROOT / "fixtures/di441.wav"
PROBE_WAV = ROOT / "fixtures/probe.wav"
NAM_DI = BASE / "nam44.wav"
NAM_PROBE = BASE / "nam_probe44.wav"

DUMP_BASES = {"0x11": 0x4FA3F, "0x21": 0x4FB3F, "0x31": 0x4FC3F,
              "0x4FD3F": 0x4FD3F, "0x4FE3F": 0x4FE3F, "0x4FF3F": 0x4FF3F}
DUMP_BASE = 0x4FA3F
EDGES = [k * BIN_HZ for k in range(257)]


def rd(path: Path, rate: int = RATE) -> np.ndarray:
    import subprocess as sp
    return np.frombuffer(sp.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def rd_p24(path: Path, rate: int = RATE) -> np.ndarray:
    import subprocess as sp
    return np.frombuffer(sp.check_output(
        ["ffmpeg", "-v", "error", "-f", "s24be", "-ar", str(rate), "-ac", "1",
         "-i", str(path), "-f", "f64le", "-"]), "<f8")


def h_power(di: np.ndarray, out: np.ndarray):
    """Hann-Welch |H|^2 on the scorers' 2-15 s window (mag only; alignment is phase)."""
    lo, hi = 2 * RATE, 15 * RATE
    a = np.asarray(di[lo:hi], dtype=float)
    b = np.asarray(out[lo:hi], dtype=float)
    n = min(len(a), len(b))
    h, _ir, _frames = cross_spectrum_ir(a[:n], b[:n])
    return np.fft.rfftfreq(WELCH, 1.0 / RATE), np.abs(h) ** 2


def probe_power(x: np.ndarray, y: np.ndarray):
    n = min(len(x), len(y))
    w = np.hanning(n)
    X = np.abs(np.fft.rfft(np.asarray(x[:n], float) * w)) ** 2
    Y = np.abs(np.fft.rfft(np.asarray(y[:n], float) * w)) ** 2
    return np.fft.rfftfreq(n, 1.0 / RATE), X, Y


def at(freqs, power, f, half=HALF_HZ):
    picked = (freqs >= f - half) & (freqs <= f + half)
    return 10 * math.log10(max(float(power[picked].mean()), 1e-30)) if picked.any() else None


def at_ratio(freqs, X, Y, f, half=HALF_HZ):
    picked = (freqs >= f - half) & (freqs <= f + half)
    if not picked.any():
        return None
    return 10 * math.log10(max(float(Y[picked].sum()), 1e-30) /
                           max(float(X[picked].sum()), 1e-30))


def sample_curve(freqs, power) -> list[float | None]:
    return [at(freqs, power, k * BIN_HZ) for k in range(256)]


def di_band_levels(di: np.ndarray) -> list[float]:
    a = np.asarray(di[2 * RATE:15 * RATE], float)
    pa, _counts = band_power_np(a, EDGES)
    peak = max(pa) if pa else 1.0
    return [10 * math.log10(max(v, 1e-30) / peak) for v in pa]


def diff(a, b):
    return [None if (x is None or y is None) else x - y for x, y in zip(a, b)]


def read_dump(path: Path, base: int = DUMP_BASE) -> dict[str, list[int] | None]:
    raw = path.read_bytes()
    words = [int.from_bytes(raw[i:i + 3], "big") for i in range(0, len(raw), 3)]
    out = {}
    for name, address in DUMP_BASES.items():
        start = address - base
        chunk = words[start:start + 256] if start >= 0 else []
        out[name] = ([(v - (1 << 24)) if v & 0x800000 else v for v in chunk]
                     if len(chunk) == 256 else None)
    return out


def record_words(rig: Path, bank: int) -> list[int]:
    block = dcr.cab_block(rig, bank)
    return decode_blob_payload(block, bank=bank)["signed_words"][4:260]


def words_db(words: list[int]) -> list[float | None]:
    return [None if not v else round(20 * math.log10(abs(v) / (FLAT_UNIT * 2 ** 23)), 3)
            for v in words]


def map_stats(dump, rig: Path) -> dict:
    amp, cab = dump["0x21"], dump["0x31"]
    d3, e3, ff = dump["0x4FD3F"], dump["0x4FE3F"], dump["0x4FF3F"]
    rec_amp, rec_cab = record_words(rig, 0x21), record_words(rig, 0x31)

    def ratio_db(a, b):
        vals = []
        for x, y, r in zip(a or [], b or [], rec_amp):
            if abs(r) > 20000 and x and y:
                vals.append(20 * math.log10(abs(x) / abs(y)))
        return vals

    gain, net = ratio_db(d3, amp), ratio_db(ff, amp)
    identity = []
    if d3 and e3 and ff:
        for a, b, c in zip(d3, e3, ff):
            if a and b:
                identity.append(c / (a * b / 65536.0))
    identity = [v for v in identity if math.isfinite(v)]
    return {
        "amp_region_eq_record": sum(1 for a, b in zip(amp or [], rec_amp) if a == b),
        "cab_region_eq_record": sum(1 for a, b in zip(cab or [], rec_cab) if a == b),
        "region_bins": len(amp or []),
        "0x4FD3F_over_0x4FB3F": {
            "bins": len(gain), "mean_db": round(float(np.mean(gain)), 4) if gain else None,
            "spread_db": round(float(np.max(gain) - np.min(gain)), 4) if gain else None},
        "0x4FF3F_over_0x4FB3F": {
            "bins": len(net), "mean_db": round(float(np.mean(net)), 4) if net else None,
            "spread_db": round(float(np.max(net) - np.min(net)), 4) if net else None},
        "ratio_identity_0x4FF3F": {
            "bins": len(identity), "mean": round(float(np.mean(identity)), 5) if identity else None,
            "min": round(float(np.min(identity)), 5) if identity else None,
            "max": round(float(np.max(identity)), 5) if identity else None},
        "0x4FB3F_db": words_db(amp or []),
        "0x4FF3F_db": words_db(ff or []),
        "0x4FE3F_ratio_db": [round(20 * math.log10(abs(v) / 65536.0), 3) if v else None
                             for v in (e3 or [])],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("target", "map", "eval"))
    p.add_argument("--cell", type=Path, help="cell dir with rig.krig, di/, probe/")
    p.add_argument("--flat", type=Path, default=BASE / "flat")
    p.add_argument("--a", type=Path, default=BASE / "target_A.json")
    p.add_argument("--out", type=Path, default=BASE)
    args = p.parse_args(argv)

    di = rd(DI_WAV)
    probe = rd(PROBE_WAV)
    fd, pf_di = h_power(di, rd_p24(args.flat / "di" / "slot02.p24"))
    fp, Xp, Yp_flat = probe_power(probe, rd_p24(args.flat / "probe" / "slot02.p24"))
    hf_di = sample_curve(fd, pf_di)
    hf_pr = [at_ratio(fp, Xp, Yp_flat, k * BIN_HZ) for k in range(256)]

    if args.mode == "target":
        _, pn_di = h_power(di, rd(NAM_DI))
        _, Xn, Yn_nam = probe_power(probe, rd(NAM_PROBE))
        hn_di = sample_curve(fd, pn_di)
        hn_pr = [at_ratio(fp, Xn, Yn_nam, k * BIN_HZ) for k in range(256)]
        a_di, a_pr = diff(hn_di, hf_di), diff(hn_pr, hf_pr)
        levels = di_band_levels(di)
        rows = []
        last = None
        for k in range(256):
            f = k * BIN_HZ
            a = a_di[k] if k > 0 else 0.0
            if f > HOLD_HZ:
                a = last
            elif a is not None:
                last = a
            rows.append({
                "bin": k, "hz": round(f, 2),
                "a_di": None if a_di[k] is None else round(a_di[k], 3),
                "a_probe": None if a_pr[k] is None else round(a_pr[k], 3),
                "di_rel_db": round(levels[k], 2),
                "di_trusted": bool(f <= DI_TRUST_HZ and levels[k] > -30.0),
                "a": None if a is None else round(a, 3),
            })
        ov = [(r["a_di"] - r["a_probe"]) for r in rows
              if 1000 <= r["hz"] <= 3000 and r["a_di"] is not None and r["a_probe"] is not None]
        report = {
            "rate": RATE, "bin_hz": BIN_HZ, "di_trust_hz": DI_TRUST_HZ, "hold_hz": HOLD_HZ,
            "nam_di": str(NAM_DI), "nam_probe": str(NAM_PROBE),
            "target": "A_di, sampled at k*bin_hz (k*86.1328 Hz)",
            "di_vs_probe_1_3k": {
                "bins": len(ov), "mean_db": round(float(np.mean(ov)), 3) if ov else None,
                "rms_db": round(float(np.sqrt(np.mean(np.square(ov)))), 3) if ov else None,
                "worst_db": round(float(max(ov, key=abs)), 3) if ov else None},
            "rows": rows,
        }
        (args.out / "target_A.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"target A at k x {BIN_HZ:.4f} Hz (DI-level linearised response)")
        print(f"DI-vs-probe A over 1-3 kHz (level/stimulus cross-check): {report['di_vs_probe_1_3k']}")
        print(f"{'k':>3} {'Hz':>8} {'A_di':>8} {'A_pr':>8} {'DIrel':>7} {'trust':>6} {'A':>8}")
        for r in rows:
            if r["bin"] % 8 == 0 and 40 <= r["hz"] <= HOLD_HZ:
                def f2(v):
                    return f"{v:+8.2f}" if v is not None else "     ---"
                print(f"{r['bin']:3d} {r['hz']:8.0f} {f2(r['a_di'])} {f2(r['a_probe'])} "
                      f"{r['di_rel_db']:+7.1f} {str(r['di_trusted']):>6} {f2(r['a'])}")
        print(f"written {args.out/'target_A.json'}")
        return 0

    if args.mode == "map":
        rig = args.cell / "rig.krig"
        dump = read_dump(args.cell / "di" / "dump.p24")
        st = map_stats(dump, rig)
        _, pc_di = h_power(di, rd_p24(args.cell / "di" / "slot02.p24"))
        hc_di = sample_curve(fd, pc_di)
        e_di = diff(hc_di, hf_di)
        rec_db = words_db(record_words(rig, 0x21))
        pairs = [(e, r) for e, r in zip(e_di, rec_db)
                 if e is not None and r is not None and abs(r) > 0.1]
        e_arr = np.array([e for e, _ in pairs])
        r_arr = np.array([r for _, r in pairs])
        slope = float(np.dot(e_arr, r_arr) / np.dot(r_arr, r_arr)) if pairs else None
        report = {"cell": str(args.cell), "map": st, "audio_effect_di_db": e_di,
                  "record_db": rec_db, "slope_dE_dR": None if slope is None else round(slope, 4)}
        (args.out / f"map_{args.cell.name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"map {args.cell.name}:")
        print(f"  amp region == record: {st['amp_region_eq_record']}/{st['region_bins']}; "
              f"cab region == record: {st['cab_region_eq_record']}/{st['region_bins']}")
        print(f"  0x4FD3F / 0x4FB3F: {st['0x4FD3F_over_0x4FB3F']}")
        print(f"  0x4FF3F / 0x4FB3F: {st['0x4FF3F_over_0x4FB3F']}")
        print(f"  identity 0x4FF3F = 0x4FD3F*0x4FE3F/65536: {st['ratio_identity_0x4FF3F']}")
        cab = [v for v in st["0x4FE3F_ratio_db"] if v is not None]
        print(f"  cab ratio 0x4FE3F/65536: mean {np.mean(cab):+.4f} dB, "
              f"spread {max(cab)-min(cab):.4f} dB")
        print(f"  audio dE/dR: {report['slope_dE_dR']}")
        print(f"written {args.out/f'map_{args.cell.name}.json'}")
        return 0

    # eval
    a_map = {}
    if args.a.exists():
        a_map = {r["bin"]: r["a"] for r in json.loads(args.a.read_text())["rows"]}
    _, pc_di = h_power(di, rd_p24(args.cell / "di" / "slot02.p24"))
    _, Xc, Yc = probe_power(probe, rd_p24(args.cell / "probe" / "slot02.p24"))
    hc_di = sample_curve(fd, pc_di)
    hc_pr = [at_ratio(fp, Xc, Yc, k * BIN_HZ) for k in range(256)]
    e_di, e_pr = diff(hc_di, hf_di), diff(hc_pr, hf_pr)
    rec_db = words_db(record_words(args.cell / "rig.krig", 0x21))
    rows, err_di, err_pr = [], [], []
    for k in range(256):
        a = a_map.get(k)
        rows.append({"bin": k, "hz": round(k * BIN_HZ, 2), "a": a,
                     "e_di": None if e_di[k] is None else round(e_di[k], 3),
                     "e_probe": None if e_pr[k] is None else round(e_pr[k], 3),
                     "r": None if rec_db[k] is None else round(rec_db[k], 3)})
        if a is not None and e_di[k] is not None and k * BIN_HZ <= DI_TRUST_HZ:
            err_di.append(e_di[k] - a)
        if a is not None and e_pr[k] is not None and k * BIN_HZ <= HOLD_HZ:
            err_pr.append(e_pr[k] - a)

    def stats(vals):
        return {"bins": len(vals),
                "rms_db": round(float(np.sqrt(np.mean(np.square(vals)))), 3) if vals else None,
                "mean_db": round(float(np.mean(vals)), 3) if vals else None,
                "max_abs_db": round(float(max(vals, key=abs)), 3) if vals else None}

    report = {"cell": str(args.cell), "error_vs_A_di": stats(err_di),
              "error_vs_A_di_on_probe": stats(err_pr), "rows": rows}
    (args.out / f"eval_{args.cell.name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"eval {args.cell.name}: E - A  DI {stats(err_di)}  probe {stats(err_pr)}")
    print(f"{'k':>3} {'Hz':>8} {'A':>8} {'E_di':>8} {'E_probe':>8} {'R':>8} {'E_di-A':>8}")
    for r in rows:
        if r["bin"] % 8 == 0 and 40 <= r["hz"] <= HOLD_HZ:
            def f2(v):
                return f"{v:+8.2f}" if v is not None else "     ---"
            d = None if (r["e_di"] is None or r["a"] is None) else r["e_di"] - r["a"]
            print(f"{r['bin']:3d} {r['hz']:8.0f} {f2(r['a'])} {f2(r['e_di'])} {f2(r['e_probe'])} "
                  f"{f2(r['r'])} {f2(d)}")
    print(f"written {args.out/f'eval_{args.cell.name}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
