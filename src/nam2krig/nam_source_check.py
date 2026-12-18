#!/usr/bin/env python3
"""Is a NAM's output still a function of its input?  The **railed-source** check.

Some models leave their internal ceiling and never come back: the Fortin Cali DI, for
example, outputs **-3.5 dBFS peak for a -40 dBFS sine and -3.8 dBFS for a -20 dBFS sine**,
and its DI render peaks at 0.708 / 0.725 / 0.790 for input 0 / -6 / -12 dB.  The output
does not respond to the input level, so a **linear** record derived from one render cannot
be its transfer function — the conversion will be poor, which is what the check reports.

The test is the smallest one that measures that property:

  * render the model on the DI twice, at a reference level and ``drop_db`` below it;
  * ``delta_db = rms(-drop) - rms(0)``;
  * ``railed = delta_db > -threshold_db``  (the output fell by **less than 1 dB** for a
    6 dB input cut);
  * ``slope_db_per_db = delta_db / -drop_db``  (1.0 = fully responsive, 0.0 = pinned).

Reference level (important)
---------------------------
``level_db`` defaults to **-20 dB**, applied equally to both renders.  The reason is
measured: at the raw calibration DI (peak -8 dBFS) *every* high-gain NAM is already at its
ceiling, so a rail test there cannot separate a pathological source from an ordinary
saturated one — on this DI at 0 dB, **Mesa 1** itself reads ``delta -0.10 dB`` (railed) and
the Fortin ``-0.05``.  At -20 dB the same 1 dB rule returns Fortin **railed** (``-0.85``)
and Mesa 1 **ok** (``-1.42``); the 8-item listening pack, rebuilt with this check, flagged
5 of 8 (all pinned at that level).  The reference
level is a property of the *test*, not of the source; it is stored in the cache key and in
every result.

The check uses **only** the NAM core ``render`` and ``ffmpeg``, so it is safe inside
the standalone converter.

Policy
------
Railing is a **warning**, not an exclusion: "railed at playback level" is the ordinary state
of a hot high-gain NAM.  The listening pack keeps a railed item votable with a badge, and
the converter warns and continues (``--strict-rail`` refuses).  Clipping, by contrast, is a
hard exclusion, because attenuation cannot undo samples already at full scale.

Cache
-----
Results are cached by ``(nam sha256, di sha256, drop_db, level_db, renderer content
digest)`` in ``out/nam_check/<sha>.json`` so a pack rebuild or a converter run is a file
read.  The verdict threshold is deliberately not part of the key: the decision is
re-evaluated from the stored measurements when ``threshold_db`` changes, so a cached
result is not tied to one threshold while a different renderer always misses.
``--force`` recomputes.

CLI::

    python3 -m nam2krig.nam_source_check --nam "path/to/Amp.nam"
    python3 -m nam2krig.nam_source_check --nam … --json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tonekemper.formats import InspectionError, inspect_file  # noqa: E402

NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
DEFAULT_DI = ROOT / "fixtures/di441.wav"
CACHE_DIR = ROOT / "out" / "nam_check"
DEFAULT_RATE = 48000
REFERENCE_LEVEL_DB = -20.0
ANALYSIS_START_S = 2.0
ANALYSIS_STOP_S = 15.0
SCHEMA = "nam-source-check/1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wav32(path: Path, x: np.ndarray, rate: int) -> None:
    """Mono 32-bit float WAV (the NAM core's input format)."""
    payload = np.asarray(x, dtype="<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                                 b"WAVE", b"fmt ", 16, 3, 1, rate, rate * 4, 4, 32,
                                 b"data", len(payload)) + payload)


def _run(cmd) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def _read_wav(path: Path, rate: int) -> np.ndarray:
    return np.frombuffer(subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def _nam_rate(nam: Path) -> int:
    try:
        info = inspect_file(nam)
    except (InspectionError, OSError):    # unreadable/uninspectable model: assume the default rate
        return DEFAULT_RATE
    return int((info.get("nam") or {}).get("sample_rate") or DEFAULT_RATE)


def _window(x: np.ndarray, rate: int) -> np.ndarray:
    a = np.asarray(x, float)
    lo = int(round(ANALYSIS_START_S * rate))
    hi = min(len(a), int(round(ANALYSIS_STOP_S * rate)))
    seg = a[lo:hi] if hi > lo else a
    if len(seg) == 0:
        return seg
    return seg - float(seg.mean())          # the NAM carries a constant DC offset


def _stats(x: np.ndarray, rate: int) -> tuple[float, float, float]:
    seg = _window(x, rate)
    if len(seg) == 0:
        return -240.0, 0.0, 0.0
    rms = float(np.sqrt(np.mean(seg ** 2)))
    peak = float(np.max(np.abs(seg)))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    crest = peak / rms if rms > 0 else 0.0
    return rms_db, peak_db, crest


def measure_pair(nam: Path, di: Path, drop_db: float, level_db: float,
                 work: Path | None = None, nam_core: Path | None = None) -> dict:
    """Render twice and return the raw measurements (no decision, no cache).

    `nam_core` is the renderer to use; None keeps this module's default. The
    converter passes its own resolved path so an override reaches every render.
    """
    core = NAM_CORE if nam_core is None else Path(nam_core)
    if not Path(core).is_file():
        raise SystemExit(f"NAM core not found: {core}")
    rate = _nam_rate(nam)
    work = Path(work) if work is not None else (CACHE_DIR / "_tmp")
    work.mkdir(parents=True, exist_ok=True)
    di_x = _read_wav(di, rate)
    out: dict = {"rate": rate}
    for tag, extra in (("0", 0.0), ("drop", -abs(float(drop_db)))):
        gain = 10.0 ** ((float(level_db) + extra) / 20.0)
        src = work / f"in_{tag}.wav"
        dst = work / f"out_{tag}.wav"
        wav32(src, di_x * gain, rate)
        _run([core, nam, src, dst])
        y = _read_wav(dst, rate)
        rms_db, peak_db, crest = _stats(y, rate)
        out[f"rms_{tag}_db"] = round(rms_db, 6)
        out[f"peak_{tag}_db"] = round(peak_db, 6)
        out[f"crest_{tag}"] = round(crest, 6)
    return out


def decide(delta_db: float, drop_db: float, threshold_db: float) -> dict:
    """The pre-registered rule.  `railed` = the output fell by < threshold for the cut."""
    drop = abs(float(drop_db))
    slope = (float(delta_db) / -drop) if drop else None
    return {"railed": bool(float(delta_db) > -abs(float(threshold_db))),
            "slope_db_per_db": None if slope is None else round(slope, 6)}


def _cache_key(nam_sha: str, di_sha: str, drop_db: float, level_db: float,
               renderer: str) -> str:
    # the verdict threshold is deliberately absent: changing only the cut reuses
    # the measured delta and recomputes the verdict (the pre-registered rule).
    # The renderer content digest joins the key so a warm cache can never serve
    # rail measurements produced by a different executable.
    return hashlib.sha256(
        f"{nam_sha}|{di_sha}|{abs(float(drop_db)):.6f}|{float(level_db):.6f}"
        f"|{renderer}".encode()
    ).hexdigest()


def cache_path(nam: Path, di: Path | None = None, drop_db: float = 6.0,
               level_db: float = REFERENCE_LEVEL_DB, cache_dir: Path | None = None,
               renderer: str | None = None) -> Path:
    from nam2krig import measurements as ms
    di = DEFAULT_DI if di is None else Path(di)
    key = _cache_key(sha256_file(nam), sha256_file(di), drop_db, level_db,
                     renderer or ms.renderer_identity())
    return Path(cache_dir or CACHE_DIR) / f"{key}.json"


def _result(nam: Path, di: Path, drop_db: float, threshold_db: float, level_db: float,
            raw: dict) -> dict:
    delta = float(raw["rms_drop_db"]) - float(raw["rms_0_db"])
    d = decide(delta, drop_db, threshold_db)
    return {
        "schema": SCHEMA,
        "nam": str(nam),
        "di": str(di),
        "nam_sha256": sha256_file(nam),
        "di_sha256": sha256_file(di),
        "drop_db": abs(float(drop_db)),
        "level_db": float(level_db),
        "threshold_db": float(threshold_db),
        "delta_db": round(delta, 6),
        "slope_db_per_db": d["slope_db_per_db"],
        "railed": d["railed"],
        "rms_0_db": raw["rms_0_db"],
        "rms_drop_db": raw["rms_drop_db"],
        "peak_0": raw["peak_0_db"],
        "peak_drop": raw["peak_drop_db"],
        "crest_0": raw["crest_0"],
        "crest_drop": raw["crest_drop"],
        "rate": raw.get("rate"),
        "analysis_window_s": [ANALYSIS_START_S, ANALYSIS_STOP_S],
    }


def cached(nam: Path, di: Path | None = None, drop_db: float = 6.0,
           threshold_db: float = 1.0, level_db: float = REFERENCE_LEVEL_DB,
           cache_dir: Path | None = None, nam_core: Path | None = None) -> dict | None:
    """Read a cache entry only; `None` when it has not been computed.  Never renders.

    ``nam_core`` selects the renderer whose entry is read, exactly as in ``check``:
    the rail key carries the renderer's content digest."""
    from nam2krig import measurements as ms
    p = cache_path(nam, di, drop_db, level_db, cache_dir,
                   renderer=None if nam_core is None else ms.renderer_identity(nam_core))
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    if data.get("schema") != SCHEMA:
        return None
    out = dict(data)
    out.update(decide(data["delta_db"], data["drop_db"], threshold_db))
    out["threshold_db"] = float(threshold_db)
    return out


def check(nam: Path, di: Path | None = None, drop_db: float = 6.0,
          threshold_db: float = 1.0, level_db: float = REFERENCE_LEVEL_DB,
          force: bool = False, cache_dir: Path | None = None,
          nam_core: Path | None = None) -> dict:
    """Render at `level_db` and `level_db - drop_db`; decide whether the source is railed."""
    nam = Path(nam)
    di = DEFAULT_DI if di is None else Path(di)
    if float(drop_db) <= 0:
        raise ValueError("drop_db must be positive")
    if not nam.is_file():
        raise FileNotFoundError(f"NAM not found: {nam}")
    if not di.is_file():
        raise FileNotFoundError(f"DI not found: {di}")
    from nam2krig import measurements as ms
    renderer = ms.renderer_identity(nam_core)
    p = cache_path(nam, di, drop_db, level_db, cache_dir, renderer=renderer)
    if p.is_file() and not force and json.loads(p.read_text()).get("schema") == SCHEMA:
        data = json.loads(p.read_text())
        out = _result(nam, di, drop_db, threshold_db, level_db, {
            "rms_0_db": data["rms_0_db"], "rms_drop_db": data["rms_drop_db"],
            "peak_0_db": data["peak_0"], "peak_drop_db": data["peak_drop"],
            "crest_0": data["crest_0"], "crest_drop": data["crest_drop"],
            "rate": data.get("rate")})
        out["created_utc"] = data.get("created_utc")
        out["renderer_sha256"] = renderer
        out["cached"] = True
        return out
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rail_", dir=p.parent) as tmp:
        raw = measure_pair(nam, di, drop_db, level_db, Path(tmp), nam_core=nam_core)
    out = _result(nam, di, drop_db, threshold_db, level_db, raw)
    out["created_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out["renderer_sha256"] = renderer
    out["cached"] = False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    return out


def describe(res: dict) -> str:
    state = "RAILED" if res["railed"] else "ok"
    note = (" -- output does not respond to input; a linear record cannot represent it"
            if res["railed"] else "")
    slope = res.get("slope_db_per_db")
    slope_text = "n/a" if slope is None else f"{slope:+.4f}"
    return (f"{state:6s} delta {res['delta_db']:+7.2f} dB  slope "
            f"{slope_text}  (drop {res['drop_db']:.0f} dB at "
            f"{res['level_db']:+.0f} dB reference){note}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", type=Path, required=True)
    ap.add_argument("--di", type=Path, default=DEFAULT_DI)
    ap.add_argument("--drop", type=float, default=6.0, help="input cut in dB (default 6)")
    ap.add_argument("--threshold-db", type=float, default=1.0,
                    help="railed when the output falls by less than this (default 1)")
    ap.add_argument("--level-db", type=float, default=REFERENCE_LEVEL_DB,
                    help=f"reference level for the 0 dB render (default {REFERENCE_LEVEL_DB:+.0f})")
    ap.add_argument("--force", action="store_true", help="recompute (ignore the cache)")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args(argv)
    res = check(args.nam, args.di, args.drop, args.threshold_db, args.level_db, args.force)
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(describe(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
