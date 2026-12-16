#!/usr/bin/env python3
"""Convert a NAM model into a Kemper `.krig`, fully offline.

Requires the NAM core render binary and ffmpeg. See README.md for setup
and docs/CONVERTER.md for the conversion pipeline, options and limitations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# The builder and its support modules live in the src/nam2krig package.
from nam2krig import build_rig as br  # noqa: E402
from nam2krig import n1_measure as m  # noqa: E402
from nam2krig import dsp_utils as G  # noqa: E402  (self-contained psd / sample_psd / shelf / decay_rate)
from nam2krig.dsp_utils import shelf  # noqa: E402
from nam2krig.dsp_utils import decay_rate  # noqa: E402
from tonekemper.formats import inspect_file  # noqa: E402
from nam2krig import far_score as fs
from nam2krig import record_fit as rf
from nam2krig import krig_meta as km
from nam2krig import nam_source_check as nsc  # noqa: E402
from nam2krig import gen_container  # noqa: E402

SCHEMA = "nam-krig-char/7"
LEGACY_SCHEMAS = ("nam-krig-char/1", "nam-krig-char/2", "nam-krig-char/3",
                  "nam-krig-char/4", "nam-krig-char/5", "nam-krig-char/6")  # /1 one cell; /2 five;
#                                                         /3 cab rows; /4 drive rows;
#                                                         /5 the gain law; /6 p_flat(Gain)
DEFAULT_DS = 14336   # 4 dB less DistortionSense than the rail: the owner's hardware noise floor
DS_LADDER = (16383, 14336, 12288, 10240, 8192)
CAB_MODES = ("off", "on", "flat")
# The cabinet stage's two live switches: `1536:0` Type
# selects the stage state and `1536:2` EnableParam is the record switch; a cab-enabled rig sets
# both. The cabinet identity is the `0x31` record, not the Type number.
CAB_ON_PARAMS = {"1536:0": 1, "1536:2": 1}
CAB_SPLIT = "R_amp = p_nam - p_flat(cab)"
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
DEFAULT_DI = ROOT / "fixtures/di441.wav"
DEFAULT_TABLE = ROOT / "char/table.json"
DEFAULT_PROBE = ROOT / "fixtures/probe.wav"
FLAT = tuple([br.FLAT_UNIT] * 256)
# The per-NAM `--gain h3` law's reference stimulus (compiled offline into the table).
# The corpus' measured cabinet rule (n = 272): a
# source is `cab_in` when its rendered 5-10 k / 1-3 k ratio is more than 6 dB below the gain trend.
# It is the *measured* class, not `gear_type` (which disagrees on 6/228 `amp` and 12/43 `amp_cab`).
CAB_RULE_INTERCEPT_DB = -24.5015
CAB_RULE_SLOPE_DB_PER_GAIN = 23.817
CAB_RULE_RESIDUAL_THRESHOLD_DB = -6.0
# The asset a cab-in source gets when none is named. A NAM's cabinet is not separable (there is no
# IR in the file), so this is a **chosen** asset; it is named in the report and in the rig metadata.
# **The legacy 524 B Mesa Boogie 4x12 beats the modern MesaOversizedSM57VR2 on every tested source**
# (2026-12-12, 5 sources incl. a bass amp): 18-log 2.48 vs 3.43 on `Mesa 1`, and -0.3..-0.6 dB on the
# pack's sources, with the ear distance better on 3 of 4.
DEFAULT_CAB_ASSET = "Mesa Boogie 4x12 - 2026-11-26 16-18-00.kpreset"
#: The input noise gate written into a rig (`input/NoiseGate`, 1152:3). **10100 is the owner's own
#: rig's value** — the re-save of `RZ_92MesaDR_S01` carries it and the device UI reads 0.0, i.e. it
#: is the neutral setting — so it is the shipped default. Measured:
#: the gate is **inert on every metric we have** (FR <=0.03 dB,
#: p99.9 crest 2.803 at 0/4096/8192/10100, ear distance 6.42 -> 6.47 dB) and only attenuates inputs
#: below ~-85 dBFS (gate 4096 ~-98, 8192 ~-92, 10100 ~-85), which is the analogue noise range.
#: `--gate 0` restores the neutral-cell build.
DEFAULT_GATE = 10100
#: Fine-record fit: the reference DI has little energy in the 60-86 Hz band, so the fit uses
#: a +10 dB weight floor below 90 Hz to avoid trading that band away for the 100-160 Hz region.
RECORD_FIT_LOW_HZ = 90.0
RECORD_FIT_LOW_BOOST_DB = 10.0

#: `--hot-clean` needs a source hot enough to under-drive; the hot row is a fixed ~-10 dBc point.
HOT_CLEAN_MIN_H3_DBC = -27.0
#: `--hot-clean`'s fixed row (`Gain` 12000 at `DS` 12288) delivers ~-9.1 dBc; when that is this far
#: from the source's playing-level H3 (either way) the row is the wrong operating point and the
#: **fitted** clean cell is used instead. 8 dB is the smallest round value that covers the six
#: ear-rated cases (8.7-14.9 dB) and leaves the 186 nearest builds on the validated hot row.
HOT_DRIVE_ERR_DB = 8.0
RECORD_CEILING_DB = 42.0        # measured: a record whose max is <= +42 dB encodes (45.0 does not)
VOLUME_UNITS_PER_DB = 700        # amp/Volume: 8 192->16 383 is +11.7 dB (~700 units/dB)
GAIN_REF_HZ = 44100.0 / 40.0          # 1102.5 Hz — the rate-locked 1 kHz, and the table's f0
GAIN_REF_LEVEL_DBFS = -64.0
GAIN_TONE_S = 1.2
GAIN_TONE_WINDOW = (0.35, 0.95)
#: The single **Gain map** (2026-12-15): `Gain = f(source H3 growth slope)`. `slope` is how fast
#: the source's 3rd harmonic (re the fundamental, dB) grows between -40 and -12 dBFS peak at 220 Hz.
#: Measured over the 215 fixed-Gain sources (44 far at the metric's per-source best Gain, 171 near
#: from the measured 12000-vs-8000 preference) and ear-confirmed on far and shoulder pairs: one
#: continuous, non-increasing function — no "if far" or "if fallback" branch.
#: The plateau to 0.11 is deliberate: in slope 0.06-0.11 the measured preference is genuinely mixed
#: (both 8000-better and 12000-better sources), and the isotonic compromise there damaged 9 of 171
#: near builds; above 0.11 every measured near source prefers the lower Gain (and 8/8 far pairs
#: preferred the mapped Gain by ear).
GAIN_MAP_HZ = 220.0
GAIN_MAP_LEVELS = (-40.0, -30.0, -20.0, -12.0)
GAIN_MAP_NODES = (
    (-0.30, 12000.0), (0.11, 12000.0), (0.13, 8000.0), (0.49, 8000.0), (0.647, 6906.0),
    (0.7925, 6800.0), (0.861, 6667.0), (1.054, 6571.0), (1.551, 6000.0), (2.0, 6000.0),
)
#: The compression-Gain curve (`--gain compression`): one straight line through the krig-side
#: calibration targets of the source's stepped-swell 220 Hz **compression knee** (input dBFS where
#: dL_fund/dL_in falls to 0.5). The stepped swell is -100..-6 dBFS, 2 dB steps, 300 ms/step (last
#: 200 ms measured); a source that never reaches slope 0.5 by -6 dBFS gets knee=0 (cleanest end).
#: Refit 2026-12-15 to the six krig Gain-sweep targets (the Gain whose rendered 220 Hz compression
#: knee matches the source knee; I08 is clamped to the clean cell max 8000):
#:   y = -knee, Gain = 179.55 * y + 736.0  (clamped by the selected cell: clean 2000-8000, high 4000-16000).
COMPRESSION_GAIN_SLOPE = 179.55
COMPRESSION_GAIN_INTERCEPT = 736.0
#: A clean-cell compression build whose Gain would clamp at the clean maximum normally switches to
#: the high cell (full-corpus check: the clamped-clean builds were 60 worse / 42 far left clean, and
#: every switched cohort improved; high was better or equal on 6/8 spot checks). The exception is the
#: extreme-knee snapshot family (knee below this value AND compression at -30 dBFS at or below
#: `COMPRESSION_CLEAN_KEEP_COMP30_DB`): their linear target gain is far above 16 000 and the clean
#: cell at its clamped 8000 measured much closer to the source.
COMPRESSION_CLEAN_KEEP_KNEE_DB = -80.0
COMPRESSION_CLEAN_KEEP_COMP30_DB = 25.0
SWELL_HZ = 220.0
SWELL_START_DBFS = -100.0
SWELL_STOP_DBFS = -6.0
SWELL_STEP_DB = 2.0
SWELL_STEP_S = 0.3
SWELL_RAMP_S = 0.02
SWELL_DISCARD_S = 0.1
SWELL_MEASURE_S = 0.2


class HotCleanSwitch(Exception):
    """Internal: the clean-cell pass wants to rebuild (`--hot-clean`).

    Two rebuilds are possible: the **hot knee row** (the high cell at `DS` 12288 with its fixed
    `Gain` 12000) or, when that row's fixed operating point is far from the source, the **fitted
    clean cell** (`--cell clean --clean-ds 12288`), whose law picks the Gain per source.
    """

    def __init__(self, score: float, cut: float, mode: str = "hot",
                 drive_error_db: float | None = None):
        self.score = float(score)
        self.cut = float(cut)
        self.mode = mode
        self.drive_error_db = drive_error_db
        super().__init__(f"hot-clean switch at score {score:.3f} (cut {cut:.2f}, {mode})")


class Refusal(RuntimeError):
    """Raised when the source is outside the calibrated class (exit status 2)."""


# Set while the per-NAM Gain law is being applied, so `main()` can tell a *law* refusal (which
# `--gain auto` turns into a fallback to the fixed Gain) from a guard/input refusal (which stands).
_LAW_ACTIVE = {"active": False}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd) -> None:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"failed {' '.join(map(str, cmd))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def wav32(path: Path, x: np.ndarray, rate: int) -> None:
    import struct
    payload = np.asarray(x, dtype="<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(payload),
                                 b"WAVE", b"fmt ", 16, 3, 1, rate, rate * 4, 4, 32,
                                 b"data", len(payload)) + payload)


# --------------------------------------------------------------------------- S0 table
DEFAULT_GUARDS = {"model_transfer_d_max_db": 6.0,
                  "record_mean_shift_max_db": 4.0,
                  "record_rms_dist_max_db": 8.0}


def load_table(path: Path, rate: int, ds: int = DEFAULT_DS) -> dict:
    if not path.is_file():
        raise Refusal(f"characterisation table not found: {path}")
    table = json.loads(path.read_text())
    schema = table.get("schema")
    if schema not in (SCHEMA, *LEGACY_SCHEMAS):
        raise Refusal(f"table schema is {schema!r}, expected {SCHEMA!r}")
    if int(table.get("rate", -1)) != rate:
        raise Refusal(f"table rate is {table.get('rate')}, this run is {rate}; "
                      f"only {table.get('rate')} is calibrated (pass --rate or --force)")
    cells = table.get("cells") or []
    if not cells:
        raise Refusal("table has no cells")
    by_ds: dict[int, dict] = {}
    for cell in cells:
        cell_ds = int(cell.get("ds", DEFAULT_DS))
        if cell_ds in by_ds:
            raise Refusal(f"table has two cells for --ds {cell_ds}")
        by_ds[cell_ds] = cell
    if schema == "nam-krig-char/1" and len(cells) != 1:
        raise Refusal(f"a {schema} table carries exactly one cell, this one has {len(cells)}")
    if ds not in by_ds:
        available = ", ".join(str(k) for k in sorted(by_ds, reverse=True))
        raise Refusal(f"no compiled cell for --ds {ds}; the table has {available}")
    row = dict(by_ds[ds])
    row["ds"] = ds
    for key in ("p_flat_db", "h_ref_db", "reference_record_db", "param_units", "model",
                "cabinet", "level_offset_db", "hf_excess_db", "shelf_db", "ss_gain_db",
                "flat_probe_rms_dbfs", "crest_flat", "decay_flat_dbs"):
        if key not in row:
            raise Refusal(f"table cell is missing {key!r}")
    if row.get("record_kind") != "band_power":
        raise Refusal(f"table record_kind is {row.get('record_kind')!r}, expected 'band_power'")
    for key in ("p_flat_db", "h_ref_db", "reference_record_db"):
        if len(row[key]) != 256:
            raise Refusal(f"table cell {key} has {len(row[key])} entries, expected 256")
    row["guards"] = dict(DEFAULT_GUARDS)
    row["guards"].update(table.get("guards") or {})
    row["guards"]["class"] = dict(table.get("class") or {})
    row["table_schema"] = schema
    # the law is compiled per `--ds` rung; fall back to the base block when this rung has none
    law = table.get("gain_law")
    per_law = (table.get("gain_law_ds") or {}).get(str(ds))
    if per_law is not None:
        law = per_law
    flat = table.get("gain_flat")
    per_flat = (table.get("gain_flat_ds") or {}).get(str(ds))
    if per_flat is not None:
        flat = per_flat
    row["gain_law"] = law
    row["gain_flat"] = flat
    # `gain_flat` falls back to the table's base block when this rung has none; `gain_flat_for_ds`
    # is the rows measured **at this rung** (None when there are none) — a per-Gain record composed
    # at another rung is a different realisation (the DS-12288 `--fixed-gain` defect, 2026-12-14).
    row["gain_flat_for_ds"] = per_flat
    row["gain_flat_rungs"] = sorted((int(k) for k in (table.get("gain_flat_ds") or {})),
                                    reverse=True)
    # the rungs the law actually has rows for, so a refusal can name them instead of guessing
    row["gain_law_rungs"] = sorted(
        {int(k) for k in (table.get("gain_law_ds") or {})}
        | {int((law or {}).get("ds", DEFAULT_DS))}, reverse=True)
    row["clean_cell"] = table.get("clean_cell")
    row["clean_ds"] = table.get("clean_ds")
    row["hot_row"] = table.get("hot_row")
    row["fine"] = table.get("fine")
    row["cab_response_fine_db"] = table.get("cab_response_fine_db")
    return row


# ------------------------------------------------------------------- `--gain h3`: the law
def _record_at(record: list[float], hz: float, rate: int) -> float:
    """The record's value at `hz`, linearly interpolated between bin centres (bins are linear)."""
    bin_hz = rate / 512.0
    k = hz / bin_hz
    k0 = int(math.floor(k))
    if k0 < 1:
        return float(record[1])
    if k0 >= 255:
        return float(record[255])
    t = k - k0
    return float(record[k0]) * (1.0 - t) + float(record[k0 + 1]) * t


def record_offset(record: list[float], rate: int) -> float:
    """`R(3·f0) − R(f0)`: what the composed record does to H3 relative to the fundamental."""
    return _record_at(record, 3.0 * GAIN_REF_HZ, rate) - _record_at(record, GAIN_REF_HZ, rate)


def _tone(rate: int, hz: float, level_dbfs: float, seconds: float = GAIN_TONE_S,
          fade_ms: float = 40.0) -> np.ndarray:
    n = int(round(seconds * rate))
    t = np.arange(n) / rate
    fade = max(int(fade_ms * rate / 1000.0), 1)
    env = np.ones(n)
    env[:fade] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    env[-fade:] = env[:fade][::-1]
    return 10.0 ** (level_dbfs / 20.0) * env * np.sin(2 * math.pi * hz * t)


def _tone_amp(x: np.ndarray, rate: int, hz: float) -> float:
    """Amplitude at `hz` of a Hann-windowed segment."""
    n = len(x)
    if n < 256:
        return 0.0
    w = np.hanning(n)
    k = np.exp(-2j * math.pi * hz * np.arange(n) / rate) * w
    return float(abs(2.0 * np.sum(np.asarray(x, float) * k) / w.sum()))


def _read_wav(path: Path, rate: int) -> np.ndarray:
    return np.frombuffer(subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")


def measure_h3_target(nam: Path, nam_rate: int, work: Path,
                      level_dbfs: float = GAIN_REF_LEVEL_DBFS,
                      nam_core: Path | None = None) -> dict:
    """The source's own H3 at a stated tone level — NAM core and ffmpeg only."""
    core = NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{abs(int(round(level_dbfs)))}"
    src = work / f"h3_tone_in_{tag}.wav"
    # keyed by the model's content: two converts sharing one work dir must not reuse an H3
    out = work / f"h3_tone_out_{tag}_{nam_rate}_{sha256_file(nam)[:12]}.wav"
    wav32(src, _tone(nam_rate, GAIN_REF_HZ, level_dbfs), nam_rate)
    if not out.is_file():
        run([str(core), str(nam), str(src), str(out)])
    y = _read_wav(out, nam_rate)
    a, b = GAIN_TONE_WINDOW
    seg = np.asarray(y[int(a * nam_rate):int(b * nam_rate)], float)
    seg = seg - float(seg.mean())
    f0 = _tone_amp(seg, nam_rate, GAIN_REF_HZ)
    h3 = _tone_amp(seg, nam_rate, 3.0 * GAIN_REF_HZ)
    return {"hz": GAIN_REF_HZ, "level_dbfs": level_dbfs, "nam_rate": nam_rate,
            "fundamental_dbfs": round(20 * math.log10(max(f0, 1e-15)), 3),
            "h3_dbc": (None if f0 <= 0
                       else round(20 * math.log10(max(h3, 1e-15))
                                  - 20 * math.log10(f0), 3)),
            "window_s": list(GAIN_TONE_WINDOW), "tone_s": GAIN_TONE_S}


def measure_h3_growth(nam: Path, nam_rate: int, work: Path,
                      nam_core: Path | None = None) -> dict:
    """The source's own H3 growth slope (dB/dB) at 220 Hz over -40..-12 dBFS — NAM core only.

    Four short tone renders, the same coordinate the Gain map was fitted on (`GAIN_MAP_NODES`):
    steep = the source stays clean until it breaks; flat = its H3 is already compressed at this DI.
    Cached per model and level (the same content-keyed convention as `measure_h3_target`).
    """
    core = NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(nam)[:12]
    h3: dict[str, float | None] = {}
    for lvl in GAIN_MAP_LEVELS:
        tag = f"{GAIN_MAP_HZ:g}_{abs(int(round(lvl)))}"
        src = work / f"grow_tone_in_{tag}.wav"
        out = work / f"grow_tone_out_{tag}_{nam_rate}_{sha}.wav"
        if not out.is_file():
            wav32(src, _tone(nam_rate, GAIN_MAP_HZ, lvl), nam_rate)
            run([str(core), str(nam), str(src), str(out)])
        y = _read_wav(out, nam_rate)
        a, b = GAIN_TONE_WINDOW
        seg = np.asarray(y[int(a * nam_rate):int(b * nam_rate)], float)
        seg = seg - float(seg.mean())
        f0 = _tone_amp(seg, nam_rate, GAIN_MAP_HZ)
        h3a = _tone_amp(seg, nam_rate, 3.0 * GAIN_MAP_HZ)
        h3[f"{lvl:g}"] = (None if f0 <= 0
                          else round(20 * math.log10(max(h3a, 1e-15))
                                     - 20 * math.log10(f0), 3))
    lo, hi = f"{min(GAIN_MAP_LEVELS):g}", f"{max(GAIN_MAP_LEVELS):g}"
    a_val, b_val = h3.get(lo), h3.get(hi)
    slope = (None if a_val is None or b_val is None
             else round((b_val - a_val) / (max(GAIN_MAP_LEVELS) - min(GAIN_MAP_LEVELS)), 4))
    return {"hz": GAIN_MAP_HZ, "levels_dbfs": list(GAIN_MAP_LEVELS),
            "h3_dbc": h3, "slope_db_per_db": slope}


def gain_from_slope(slope: float) -> int:
    """`Gain = f(slope)` on the Gain map nodes: piecewise linear, clamped at both ends."""
    xs = [n[0] for n in GAIN_MAP_NODES]
    ys = [n[1] for n in GAIN_MAP_NODES]
    if slope <= xs[0]:
        return int(round(ys[0]))
    if slope >= xs[-1]:
        return int(round(ys[-1]))
    for k in range(len(xs) - 1):
        if xs[k] <= slope <= xs[k + 1]:
            t = (slope - xs[k]) / (xs[k + 1] - xs[k])
            return int(round(ys[k] + t * (ys[k + 1] - ys[k])))
    return int(round(ys[-1]))


def gain_from_compression(knee_dbfs: float | None) -> int:
    """`Gain = f(knee)` — one straight-line rule over the source's 220 Hz compression knee."""
    y = 0.0 if knee_dbfs is None else -float(knee_dbfs)
    g = COMPRESSION_GAIN_SLOPE * y + COMPRESSION_GAIN_INTERCEPT
    return int(round(g))


def compression_cell_for_auto(cell: str, cell_mode: str, raw_gain: int, cc: dict | None,
                              knee_dbfs: float | None, comp30: float | None,
                              table: dict | None = None) -> tuple[str, str | None]:
    """Compression-mode `--cell auto` post-check: a clean build that would clamp at the clean max
    switches to the high cell, except for the extreme-knee snapshot family (knee below
    `COMPRESSION_CLEAN_KEEP_KNEE_DB` and compression at -30 dBFS at or below
    `COMPRESSION_CLEAN_KEEP_COMP30_DB`), which stays in the clean cell at its clamped 8000 Gain.
    Returns (cell, why)."""
    if cell_mode != "auto" or cell != "clean" or cc is None:
        return cell, None
    if int(raw_gain) <= int(cc["gain_max"]):
        return cell, None
    if (knee_dbfs is not None and float(knee_dbfs) < COMPRESSION_CLEAN_KEEP_KNEE_DB
            and comp30 is not None and float(comp30) <= COMPRESSION_CLEAN_KEEP_COMP30_DB):
        return cell, None
    return "high", "clean cell would clamp at max"



def _swell_wave(levels: list[float], rate: int) -> np.ndarray:
    """Phase-continuous 220 Hz sine with a stepped amplitude staircase and smooth transitions."""
    step_n = int(round(SWELL_STEP_S * rate))
    ramp_n = max(2, int(round(SWELL_RAMP_S * rate)))
    n = step_n * len(levels)
    t = np.arange(n) / rate
    x = np.sin(2 * np.pi * SWELL_HZ * t)
    env = np.zeros(n)
    prev = 0.0
    for k, lvl in enumerate(levels):
        i0 = k * step_n
        i1 = i0 + step_n
        target = 10.0 ** (lvl / 20.0)
        m = min(ramp_n, step_n)
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / max(m - 1, 1))
        env[i0:i0 + m] = prev + (target - prev) * w
        env[i0 + m:i1] = target
        prev = target
    return x * env


def _swell_amp(seg: np.ndarray, rate: int, hz: float) -> float:
    n = len(seg)
    k = np.arange(n)
    c = np.sum(seg * np.exp(-2j * np.pi * hz * k / rate))
    return float(2.0 * abs(c) / max(n, 1))


def measure_swell_knee(nam: Path, nam_rate: int, work: Path,
                       nam_core: Path | None = None) -> dict:
    """Measure the source's 220 Hz compression knee from a stepped rising swell (NAM core only).

    Levels -100..-6 dBFS, 2 dB steps, 300 ms/step. The last 200 ms of each step is measured:
    fundamental output amplitude vs input level -> small-signal gain (median at <= -90 dBFS) and
    local slope dL_fund/dL_in; the knee is the interpolated input level where that slope first
    falls through 0.5 (None if it never does by -6 dBFS).
    """
    core = NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    levels = [round(SWELL_START_DBFS + SWELL_STEP_DB * k, 3)
              for k in range(int(round((SWELL_STOP_DBFS - SWELL_START_DBFS)
                                       / SWELL_STEP_DB)) + 1)]
    tag = f"{abs(int(round(SWELL_START_DBFS)))}-{abs(int(round(SWELL_STOP_DBFS)))}"
    src = work / f"swell_in_{tag}_{SWELL_HZ:g}.wav"
    out = work / f"swell_out_{tag}_{SWELL_HZ:g}_{nam_rate}_{sha256_file(nam)[:12]}.wav"
    wav32(src, _swell_wave(levels, nam_rate), nam_rate)
    if not out.is_file():
        run([str(core), str(nam), str(src), str(out)])
    y = _read_wav(out, nam_rate)
    out_db, in_levs = [], []
    for k, lvl in enumerate(levels):
        a = int(round((k * SWELL_STEP_S + SWELL_DISCARD_S) * nam_rate))
        b = a + int(round(SWELL_MEASURE_S * nam_rate))
        seg = np.asarray(y[a:b], float)
        if len(seg) < 256:
            raise Refusal("the stepped-swell output is shorter than expected")
        seg = seg - float(seg.mean())
        fund = max(_swell_amp(seg, nam_rate, SWELL_HZ), 1e-30)
        out_db.append(20 * math.log10(fund))
        in_levs.append(lvl)
    gains = [o - l for o, l in zip(out_db, in_levs)]
    low = [g for l, g in zip(in_levs, gains) if l <= -90.0]
    gss = round(float(np.median(low)), 3) if low else None
    slopes = [(out_db[i + 1] - out_db[i]) / (in_levs[i + 1] - in_levs[i])
              for i in range(len(levels) - 1)]
    mids = [(in_levs[i] + in_levs[i + 1]) / 2.0 for i in range(len(levels) - 1)]
    knee = None
    for i in range(len(slopes) - 1):
        s0, s1 = slopes[i], slopes[i + 1]
        if s0 >= 0.5 >= s1 and s0 != s1:
            knee = round(mids[i] + (s0 - 0.5) / (s0 - s1) * (mids[i + 1] - mids[i]), 3)
            break
    comp30 = None
    for lvl, g in zip(in_levs, gains):
        if abs(lvl + 30.0) < 1e-6:
            comp30 = round((gss if gss is not None else 0.0) - g, 3)
            break
    return {"hz": SWELL_HZ, "levels_dbfs": [levels[0], levels[-1]], "step_db": SWELL_STEP_DB,
            "small_signal_gain_db": gss, "knee_dbfs": knee,
            "compression_at_30_db": comp30,
            "formula": {"slope": COMPRESSION_GAIN_SLOPE, "intercept": COMPRESSION_GAIN_INTERCEPT}}


def gain_from_h3(law: dict, h3_target: float, offset: float,
                 check_segment: bool = True, clamp_out_of_range: bool = False) -> dict:
    """`Gain = A⁻¹(H3_target − offset)` on the compiled table.

    Out of range it refuses by default. With `clamp_out_of_range` it clamps to the **shipped**
    boundary (the validated segment's floor or rail), recording `clamped_at` and the shortfall: a
    source cleaner than the whole grid has no Gain that is "too clean", so the floor is the
    closest available answer. Measured 2026-12-12 on a clean bass NAM: the clean cell's floor sits
    **0.18 dB** from the source's playing-level H3 where the old fallback (the fixed base
    `Gain` 12000) is **71 dB** too hot (`docs/CONVERTER.md`, “Gain and cell selection”).
    """
    rows = law["rows"]
    target = h3_target - offset
    lo, hi = rows[0]["A_mean_db"], rows[-1]["A_mean_db"]
    if target < lo and clamp_out_of_range:
        # Floor only. The rail side keeps its validated fallback: 212 of the 760 characterised
        # sources sit above the grid and the fixed base cell already builds them (0 of them
        # metric-far), so a rail clamp would move ~1 dB of drive for no measured benefit.
        shipped = law.get("shipped") or {}
        want = float(shipped.get("gain_min", rows[0]["gain"]))
        row = min(rows, key=lambda r: abs(float(r["gain"]) - want))
        return {"gain": int(row["gain"]), "gain_exact": float(row["gain"]),
                "A_db": round(float(row["A_mean_db"]), 3), "spread_db": float(row["spread_db"]),
                "between": [row["gain"], row["gain"]], "t": 0.0,
                "fr_cost_db": dict(row.get("fr_cost_db") or {}),
                "predicted_residual_dbc": round(float(row["A_mean_db"]) - target, 3),
                "clamped_at": "min",
                "shortfall_dbc": round(target - float(row["A_mean_db"]), 3),
                "range_dbc": [lo, hi]}
    if target < lo or target > hi:
        side = "below the krig's floor (the source is cleaner than any Gain)" if target < lo \
            else "above the krig's rail (the source is dirtier than any Gain)"
        raise Refusal(f"H3 target − offset = {target:+.2f} dBc is outside the compiled "
                      f"A(Gain) range [{lo:+.2f}, {hi:+.2f}] — {side}; refusing to extrapolate"
                      " (an explicit --gain h3 refuses; the default --gain auto clamps to the "
                      "cell's floor and says so)")
    band = law.get("ambiguous_a_band")
    if band and band[0] <= target <= band[1]:
        raise Refusal(
            f"H3 target − offset = {target:+.2f} dBc lies in the ambiguous band "
            f"[{band[0]:+.2f}, {band[1]:+.2f}] of A(Gain): the axis is non-monotone there, so two "
            f"Gains give that A (a 4.7 dB drop at 7000→7100). Refusing rather than picking one")
    segs = law.get("monotone_segments") or [[r["gain"] for r in rows]]
    for seg in segs:
        sub = [r for r in rows if seg[0] <= r["gain"] <= seg[-1]]
        hit = _invert_segment(sub, target)
        if hit is not None:
            a, b, t = hit
            ya, yb = a["A_mean_db"], b["A_mean_db"]
            gain = a["gain"] + t * (b["gain"] - a["gain"])
            spread = a["spread_db"] + t * (b["spread_db"] - a["spread_db"])
            cost = {k: round(a["fr_cost_db"][k]
                             + t * (b["fr_cost_db"][k] - a["fr_cost_db"][k]), 3)
                    for k in a["fr_cost_db"]}
            shipped = law.get("shipped") or {}
            if check_segment and (gain < float(shipped.get("gain_min", rows[0]["gain"])) or
                                  gain > float(shipped.get("gain_max", rows[-1]["gain"]))):
                raise Refusal(
                    f"Gain {gain:.0f} is outside the shipped segment "
                    f"[{shipped.get('gain_min')}, {shipped.get('gain_max')}]: {shipped.get('why')} "
                    f"(for reference, a *fixed* base-cell record would cost "
                    f"{cost['fr18']:+.2f} dB on 18-log / {cost['fr24']:+.2f} on 1/24 there)")
            return {"gain": int(round(gain)), "gain_exact": round(gain, 2),
                    "A_db": round(target, 3), "spread_db": round(spread, 3),
                    "between": [a["gain"], b["gain"]], "t": round(t, 4),
                    "fr_cost_db": cost,
                    "predicted_residual_dbc": round(spread, 3)}
    raise Refusal(f"A(Gain) is not monotone at {target:+.2f} dBc; the law is not invertible there")


def _invert_segment(rows: list[dict], target: float):
    """`(a, b, t)` for the bracket containing `target` inside one monotone segment, else None."""
    for a, b in zip(rows, rows[1:]):
        ya, yb = a["A_mean_db"], b["A_mean_db"]
        if ya <= target <= yb and yb > ya:
            return a, b, (target - ya) / (yb - ya)
    return None


#: Where relative paths **stored in the table** (cabinet assets) are resolved. Defaults to this
#: repository; `--asset-root` overrides it so another tree's table can be used verbatim (the
#: research harness does this: its `char/table.json` names assets under `rig packs/`).
ASSET_ROOT = ROOT


def _resolve(path, asset_root: Path | None = None) -> Path:
    """Resolve a table-relative path against the explicit asset root (None: the repo)."""
    p = Path(path)
    return p if p.is_absolute() else (ASSET_ROOT if asset_root is None else Path(asset_root)) / p


def _compose_cab_row(table: dict, candidates: list[dict], ds: int) -> dict | None:
    """Rebuild a cab row for `ds` from the asset's reference row + the per-DS path offset.

    `p_flat(cab, ds) = p_flat(cab off, ds) + C(asset) + offset(ds)`, and
    `reference_record(ds) = reference_record(ref) + p_flat(ref) - p_flat(ds)`.
    Returns None when the asset has never been compiled or the DS cell has no offset.
    """
    path = table.get("cab_path") or {}
    ref_ds = int(path.get("reference_ds", DEFAULT_DS))
    offset = (path.get("offset_db") or {}).get(str(ds))
    ref = next((r for r in candidates if int(r.get("ds", DEFAULT_DS)) == ref_ds), None)
    cell = next((c for c in (table.get("cells") or [])
                 if int(c.get("ds", DEFAULT_DS)) == ds), None)
    if offset is None or ref is None or cell is None:
        return None
    resp = ref.get("cab_response_db")
    if not resp or len(resp) != 256:
        return None
    p_flat = [0.0] + [round(cell["p_flat_db"][k] + resp[k] + offset[k], 6)
                      for k in range(1, 256)]
    ref_rec = ref["reference_record_db"]
    record = [0.0] + [round(ref_rec[k] + (ref["p_flat_db"][k] - p_flat[k]), 6)
                      for k in range(1, 256)]
    row = dict(ref)
    row.update({"id": f"{ref['id']}@composed{ds}", "ds": ds, "p_flat_db": p_flat,
                "reference_record_db": record, "composed": True,
                "measured_ds": ref_ds, "delivered": None,
                # the ordinary parameters must be the **target** cell's, not the reference
                # row's: the reference was compiled at `ref_ds`, and its `param_units` would
                # write the wrong `DistortionSense` into the rig.
                "param_units": cell.get("param_units") or ref.get("param_units")})
    return row


def load_cab_row(path: Path, rate: int, ds: int, cab: str,
                 preset: Path | None = None,
                 asset_root: Path | None = None) -> dict | None:
    """The compiled cab row for this (`--cab`, asset, `--ds`) triple.

    A cab row is keyed by the **asset's sha256** and the `--ds` cell, because a cab-enabled
    build is a different realisation of the record and needs its own `p_flat` (E2). Nothing is
    measured here: a missing row, a missing `--cab-preset`, or a preset whose blocks differ
    from the compiled ones is a refusal, never a silent fallback.
    """
    if cab == "off":
        return None
    table = json.loads(Path(path).read_text())
    schema = table.get("schema")
    if schema not in (SCHEMA, *LEGACY_SCHEMAS):
        raise Refusal(f"table schema is {schema!r}, expected {SCHEMA!r}")
    if int(table.get("rate", -1)) != rate:
        raise Refusal(f"table rate is {table.get('rate')}, this run is {rate}")
    cabs = table.get("cabs") or []
    if not cabs:
        raise Refusal(
            "the table has no compiled cab rows; the table must be recompiled offline for "
            f"--cab-preset PATH at --ds {ds} (the compiler is a development activity, not "
            "part of this repository)")

    if cab == "flat":
        candidates = [r for r in cabs if r.get("kind") == "flat"]
        wanted = f"a flat-cab row (--cab flat) at --ds {ds}"
    else:
        if preset is None:
            raise Refusal("--cab on needs --cab-preset PATH (the cabinet asset to ship)")
        preset = Path(preset)
        if not preset.is_file():
            raise Refusal(f"cab preset not found: {preset}")
        sha = sha256_file(preset)
        candidates = [r for r in cabs if (r.get("asset") or {}).get("sha256") == sha]
        wanted = (f"a cab row for {preset.name} (sha256 {sha[:16]}) at --ds {ds}")

    at_ds = [r for r in candidates if int(r.get("ds", DEFAULT_DS)) == ds]
    composed = False
    if not at_ds:
        # Composition, not a refusal: the cab contribution C = p_flat(cab) - p_flat(cab off) is
        # asset-independent in its `--ds` drift (<= 0.009 dB rms), so a row compiled at the
        # table's reference DS plus the device's per-DS path offset reconstructs any other cell.
        composed = _compose_cab_row(table, candidates, ds)
        if composed is None:
            have = ", ".join(f"{(r.get('asset') or {}).get('name', '?')}@ds{r.get('ds')}"
                             for r in candidates) or "none"
            supported = sorted({(r.get("asset") or {}).get("name", "?")
                                for r in cabs if r.get("kind") == "preset"})
            raise Refusal(
                f"{wanted}: no row and no composable path offset (the table has {have}, "
                f"cab_path offsets {(table.get('cab_path') or {}).get('offset_db', {}).keys()}).\n"
                f"  Only a cabinet whose response was *measured* can be written into a rig; "
                f"this table has {', '.join(supported) or 'none'}.\n"
                f"  For any other cabinet, build with `--cab off` (the model's own cabinet, if it "
                f"has one, is baked into the record) and assign the cabinet on the device or in "
                f"Rig Manager -- see fixtures/README.md.")
        at_ds = [composed]
        composed = True
    row = dict(at_ds[0])
    for key in ("p_flat_db", "reference_record_db"):
        if key not in row or len(row[key]) != 256:
            raise Refusal(f"cab row {row.get('id')} is missing a 256-entry {key}")
    row["composed"] = composed
    row["measured_ds"] = int(row.get("measured_ds", row.get("ds", DEFAULT_DS)))
    row["level_offset_db"] = float(row.get("level_offset_db", 0.0))
    row["shelf_db"] = float(row.get("shelf_db", 0.0))
    row.setdefault("cabinet", dict(CAB_ON_PARAMS))
    asset = dict(row.get("asset") or {})
    if not asset.get("sha256") or not asset.get("path"):
        raise Refusal(f"cab row {row.get('id')} does not name its asset")
    row["preset_path"] = str(preset) if cab == "on" else (
        str(_resolve(asset["path"], asset_root)) if cab == "flat" else None)
    # the asset file must be the one the row was compiled from, block for block
    if row["preset_path"] is not None and not Path(row["preset_path"]).is_file():
        raise Refusal(f"the cab row's asset is missing: {row['preset_path']}")
    if row["preset_path"] is not None:
        try:
            blocks = br.asset_banks(row["preset_path"])
        except br.BuildError as exc:
            raise Refusal(f"the cab row's asset is not usable: {exc}") from exc
        for bank in (0x31, 0x41):
            want = (asset.get("blocks") or {}).get(f"0x{bank:02x}", {}).get("md5")
            got = hashlib.md5(blocks[bank]).hexdigest() if bank in blocks else None
            if want != got:
                raise Refusal(
                    f"{Path(row['preset_path']).name} 0x{bank:02x} md5 {got} differs from the "
                    f"compiled row's {want}; the asset changed after the row was compiled -- "
                    f"recompile that row offline (--cab-preset PATH, --ds {ds})")
    return row


# --------------------------------------------------------------------------- S0b drive row
DRIVE_FLAT = "flat"


def load_drive_row(table_path: Path, rate: int, ds: int, drive: str,
                   cab_row: dict | None) -> tuple[dict, dict] | tuple[None, None]:
    """The compiled row for one pre-shaper drive shape (`0x11`), or (None, None) for `flat`.

    A drive row is a 256-bin dB curve applied **before** the amp shaper, so it has its own
    `p_flat(D)` and its own reference record: the record target must be measured in the path it
    will be played in (per `--ds` cell and per cab asset), exactly like `p_flat` itself. A
    missing row is a refusal — never a silent fallback to flat, which would ship a different
    operating point than the one the record was derived for.
    """
    if drive == DRIVE_FLAT:
        return None, None
    table = json.loads(Path(table_path).read_text())
    entries = [d for d in (table.get("drives") or []) if d.get("id") == drive]
    if not entries:
        have = ", ".join(sorted(d.get("id", "?") for d in (table.get("drives") or []))) or "none"
        raise Refusal(f"drive {drive!r} is not in {Path(table_path).name} (compiled: {have}); "
                      f"`{DRIVE_FLAT}` is the default and needs no row")
    entry = entries[0]
    bins = entry.get("bins_db") or []
    if len(bins) != 256:
        raise Refusal(f"drive row {drive!r} does not carry 256 bins_db")
    want_asset = (cab_row or {}).get("asset", {}).get("sha256")
    want_kind = "caboff" if cab_row is None else cab_row.get("kind")
    rows = [r for r in (entry.get("rows") or [])
            if int(r.get("ds", DEFAULT_DS)) == ds
            and r.get("kind") == want_kind
            and (want_asset is None or r.get("asset_sha256") == want_asset)]
    if not rows:
        raise Refusal(
            f"drive {drive!r} has no compiled row for --ds {ds} on the "
            f"{'cab-off' if cab_row is None else (cab_row.get('kind') + ' cab')} path; the table "
            f"must be recompiled offline for --drive {drive} --ds {ds}"
            + ("" if cab_row is None else " --cab-preset PATH"))
    row = dict(rows[0])
    for key in ("p_flat_db", "reference_record_db"):
        if key not in row or len(row[key]) != 256:
            raise Refusal(f"drive row {row.get('id')} is missing a 256-entry {key}")
    if float(row.get("level_offset_db", 0.0)) != 0.0 or float(row.get("shelf_db", 0.0)) != 0.0:
        raise Refusal(f"drive row {row.get('id')} carries an offset/shelf; the drive rows are "
                      f"compiled at the fixed 0 dB rule")
    return entry, row


# --------------------------------------------------------------------------- S1 render
def render_nam(nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
               work: Path, nam_core: Path | None = None) -> dict:
    core = NAM_CORE if nam_core is None else Path(nam_core)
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
    identity = {"schema": "nam2krig-work/1", "nam": _digest(nam), "di": _digest(di),
                "probe": _digest(probe), "rate": rate, "nam_rate": nam_rate}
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
    run(["ffmpeg", "-v", "error", "-y", "-i", str(di),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(nam_rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(di_nam)])
    run([str(core), str(nam), str(di_nam), str(nam_48)])
    run(["ffmpeg", "-v", "error", "-y", "-i", str(nam_48),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(nam_out)])
    # the probe: a -30 dBFS sweep, rendered at the model rate (small-signal gain class check)
    probe44 = work / "probe_m30.wav"
    probe_nam = work / f"probe_{nam_rate}.wav"
    probe_out = work / f"nam_probe_{nam_rate}.wav"
    x = m.rd(probe)
    rms = math.sqrt(float(np.mean(x ** 2)))
    wav32(probe44, x * 10 ** ((-30.0 - 20 * math.log10(rms)) / 20.0), rate)
    run(["ffmpeg", "-v", "error", "-y", "-i", str(probe44),
         "-af", "aresample=resampler=soxr:precision=28", "-ar", str(nam_rate),
         "-ac", "1", "-c:a", "pcm_f32le", str(probe_nam)])
    run([str(core), str(nam), str(probe_nam), str(probe_out)])
    if all(identity[k] is not None for k in ("nam", "di", "probe")):
        (work / "renders.json").write_text(json.dumps(identity, indent=1, sort_keys=True) + "\n")
    return {"nam_out": nam_out, "nam_native": nam_48, "probe_out": probe_out}


# --------------------------------------------------------------------------- S2/S3
def measure_nam(nam_out: Path, di: Path) -> list[float | None]:
    """The H1 transfer `H_nam` (only the coverage guard uses it; not the record target)."""
    di_x = m.rd(di)
    freqs, power = m.h_power(di_x, m.rd(nam_out))
    h = list(m.sample_curve(freqs, power))
    h[0] = 0.0
    return h


def _held(curve, hold_hz: float = 15500.0) -> list[float]:
    out = [0.0]
    last = None
    for k in range(1, 256):
        v = None if k * G.BIN_HZ > hold_hz else curve[k]
        if v is None:
            out.append(round(last, 6) if last is not None else 0.0)
        else:
            last = v
            out.append(round(v, 6))
    out[0] = 0.0
    return out


def measure_nam_power(nam_out: Path) -> list[float]:
    """The NAM's output band power `10log10(P_nam)` (the record target), same estimator."""
    f, p = G.psd(m.rd(nam_out))
    curve = [None] + [G.sample_psd(f, p, k) for k in range(1, 256)]
    return _held(curve)


def measure_nam_fine_power(nam_out: Path, fine: dict) -> list[float] | None:
    """The NAM output's fine band powers at the table's fine band centres (same estimator as
    the compiler: Hann-windowed 2-15 s periodogram band powers). Returns None if the fine
    specification is absent or unusable."""
    try:
        bands = fine.get("bands") or []
        centres = fine.get("centres_hz") or []
        rate = int(fine.get("rate", 44100))
        if not bands or len(bands) != len(centres) or rate != 44100:
            return None
        x = m.rd(nam_out, rate)
    except Exception:
        return None
    a = np.asarray(x, float)
    lo, hi = int(2.0 * rate), min(int(15.0 * rate), len(a))
    a = a[lo:hi]
    if len(a) < 64:
        return None
    S = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    f = np.fft.rfftfreq(len(a), 1.0 / rate)
    out = []
    for pair in bands:
        b0, b1 = float(pair[0]), float(pair[1])
        mo = (f >= b0) & (f < b1)
        out.append(round(10 * math.log10(max(float(S[mo].sum()), 1e-30)), 4))
    return out


def fine_at_rows(rows: list[dict], gain: float) -> list[float] | None:
    """Linearly interpolate `p_flat_fine_db` between compiled rows at `gain` (None if absent)."""
    rows = sorted(rows, key=lambda r: r["gain"])
    if not rows or any(not isinstance(r.get("p_flat_fine_db"), list) for r in rows):
        return None
    n = len(rows[0]["p_flat_fine_db"])
    if n == 0 or any(len(r["p_flat_fine_db"]) != n for r in rows):
        return None
    if gain <= rows[0]["gain"]:
        return list(rows[0]["p_flat_fine_db"])
    if gain >= rows[-1]["gain"]:
        return list(rows[-1]["p_flat_fine_db"])
    for a, b in zip(rows, rows[1:]):
        if a["gain"] <= gain <= b["gain"]:
            t = (gain - a["gain"]) / float(b["gain"] - a["gain"])
            return [round(float(x) + t * (float(y) - float(x)), 6)
                    for x, y in zip(a["p_flat_fine_db"], b["p_flat_fine_db"])]
    return None


def compose_record(p_nam, row: dict) -> list[float]:
    """R[k] = p_nam[k] - p_flat[k] + level_offset + shelf; bin 0 flat. Band-power target."""
    p_flat = row["p_flat_db"]
    level_offset = float(row["level_offset_db"])
    sh = shelf(float(row.get("shelf_db", 0.0)))
    out = [0.0]
    for k in range(1, 256):
        value = (0.0 if p_nam[k] is None else p_nam[k]) - p_flat[k] + level_offset + sh[k]
        out.append(round(value, 6))
    out[0] = 0.0
    return out


# --------------------------------------------------------------------------- class check
def nam_metrics(nam_out: Path, probe_out: Path, nam_rate: int, row: dict) -> dict:
    nam = m.rd(nam_out)
    crest = float(np.max(np.abs(nam))) / math.sqrt(float(np.mean(nam ** 2)))
    dec, n = decay_rate(nam)
    probe = np.frombuffer(subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(probe_out), "-ar", str(nam_rate), "-ac", "1",
         "-f", "f64le", "-"]), "<f8")
    probe_rms = 20 * math.log10(max(float(np.sqrt(np.mean(probe ** 2))), 1e-12))
    return {"crest": round(crest, 3), "decay_2_8k_dbs": round(dec, 2), "decay_n": n,
            "ss_gain_db": round(probe_rms - float(row["flat_probe_rms_dbfs"]), 3),
            "frames": len(nam)}


BAND = range(1, 180)   # 86 Hz .. 15.5 kHz, the record's measured band


def guard_values(h_nam, record: list[float], row: dict) -> dict:
    """The characteristic-coverage and composed-record guard numbers (the table's `guards` are limits).

    * `model_d_db`      rms(H_nam - h_ref)               -- how far the source's transfer is
                                                          from the calibrated model's;
    * `record_mean_shift_db` mean(record - reference)     -- the record's level vs the
                                                          calibrated record (drives the compressor);
    * `record_rms_dist_db`  rms(record - reference)       -- the whole composed record vs the
                                                          calibrated one (includes the shelf).
    """
    out = {}
    if h_nam is not None:
        h_ref = row["h_ref_db"]
        pairs = [(h_nam[k], h_ref[k]) for k in BAND
                 if h_nam[k] is not None and h_ref[k] is not None]
        out["model_d_db"] = round(math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs)), 3) \
            if pairs else None
    ref = row["reference_record_db"]
    mean_shift = sum(record[k] - ref[k] for k in BAND) / len(BAND)
    rms_dist = math.sqrt(sum((record[k] - ref[k]) ** 2 for k in BAND) / len(BAND))
    out["record_mean_shift_db"] = round(mean_shift, 3)
    out["record_rms_dist_db"] = round(rms_dist, 3)
    return out


def check_class(metrics: dict, row: dict, guards: dict | None = None) -> list[str]:
    reasons = []
    if guards is not None:
        thresholds = row.get("guards", {})
        d = guards.get("model_d_db")
        if d is not None and d > float(thresholds.get("model_transfer_d_max_db", 6.0)):
            reasons.append(
                f"model transfer is {d:.2f} dB rms from the calibrated model's "
                f"{row.get('model', {}).get('name', '?')} (limit "
                f"{float(thresholds.get('model_transfer_d_max_db', 6.0)):.1f} dB) -- this NAM is "
                f"outside the calibrated characteristic envelope, so the compiled record and "
                f"level will not transfer reliably")
        shift = guards.get("record_mean_shift_db")
        if shift is not None and abs(shift) > float(thresholds.get("record_mean_shift_max_db", 4.0)):
            reasons.append(f"composed record mean shift {shift:+.2f} dB exceeds "
                           f"+-{float(thresholds.get('record_mean_shift_max_db', 4.0)):.1f} dB")
        dist = guards.get("record_rms_dist_db")
        if dist is not None and dist > float(thresholds.get("record_rms_dist_max_db", 8.0)):
            reasons.append(f"composed record is {dist:.2f} dB rms from the calibrated record "
                           f"(limit {float(thresholds.get('record_rms_dist_max_db', 8.0)):.1f} dB)")
    if metrics is not None:
        # The crest/decay reference is the **source-class** reference, not the delivering
        # cell's own stats: otherwise the `--ds` cell would change which sources are
        # admitted, and the class must not depend on where the tail is dialled.
        cls = dict((guards or {}).get("class") or row.get("guards", {}).get("class") or {})
        crest_ref = float(cls.get("crest", row["crest_flat"]))
        decay_ref = float(cls.get("decay_2_8k_dbs", row["decay_flat_dbs"]))
        if abs(metrics["ss_gain_db"] - float(row["ss_gain_db"])) > 8.0:
            reasons.append(f"small-signal gain {metrics['ss_gain_db']:+.2f} dB is more than 8 dB "
                           f"from the cell's {float(row['ss_gain_db']):+.2f} dB")
        if abs(metrics["crest"] - crest_ref) > 1.0:
            reasons.append(f"crest {metrics['crest']:.3f} is more than 1.0 from the class "
                           f"reference {crest_ref:.3f}")
        if metrics["decay_n"] < 1:
            reasons.append("no qualifying note to measure the 2-8 kHz decay")
        elif abs(metrics["decay_2_8k_dbs"] - decay_ref) > 35.0:
            reasons.append(f"2-8 kHz decay {metrics['decay_2_8k_dbs']:.1f} dB/s is more than "
                           f"35 dB/s from the class reference {decay_ref:.1f} dB/s")
    return reasons


# --------------------------------------------------------------------------- S4/S5
def p_flat_at(gain_flat: dict, gain: float) -> tuple[list[float], dict]:
    """`p_flat(Gain)` in dB, linearly interpolated between the compiled rows."""
    rows = sorted(gain_flat["rows"], key=lambda r: r["gain"])
    lo, hi = rows[0]["gain"], rows[-1]["gain"]
    if gain <= lo:
        return list(rows[0]["p_flat_db"]), {"between": [lo, lo], "t": 0.0}
    if gain >= hi:
        return list(rows[-1]["p_flat_db"]), {"between": [hi, hi], "t": 0.0}
    for a, b in zip(rows, rows[1:]):
        if a["gain"] <= gain <= b["gain"]:
            t = (gain - a["gain"]) / (b["gain"] - a["gain"])
            return ([round(a["p_flat_db"][k] + t * (b["p_flat_db"][k] - a["p_flat_db"][k]), 6)
                     for k in range(256)],
                    {"between": [a["gain"], b["gain"]], "t": round(t, 4)})
    raise AssertionError("p_flat_at: unreachable")


def _clean_pred_at(cc: dict, p_nam: list[float], gain: float, rate: int) -> tuple[float, float, float, dict]:
    """The clean cell's predicted delivered H3 at a *continuous* Gain.

    `A_30` and `p_flat` are interpolated linearly between the compiled rows, and the record offset
    is recomputed at that interpolated p_flat (`delivered = A_30(G) + offset`). This is the same
    model `choose_gain` solves for the high cell; the clean cell previously picked the nearest
    compiled row, which quantised Gain (33 distinct values over 285 corpus sources) and left H3
    residuals up to 3.3 dB.
    """
    rows = sorted(cc["rows"], key=lambda r: r["gain"])
    curve, prow = p_flat_at({"rows": rows}, gain)
    probe = [p_nam[k] - curve[k] for k in range(256)]
    off = record_offset(probe, rate)
    if gain <= rows[0]["gain"]:
        a = float(rows[0]["A_30_dbc"])
    elif gain >= rows[-1]["gain"]:
        a = float(rows[-1]["A_30_dbc"])
    else:
        a = None
        for lo, hi in zip(rows, rows[1:]):
            if lo["gain"] <= gain <= hi["gain"]:
                t = (gain - lo["gain"]) / (hi["gain"] - lo["gain"])
                a = lo["A_30_dbc"] + t * (hi["A_30_dbc"] - lo["A_30_dbc"])
                break
        if a is None:  # unreachable for sorted rows covering the clamped range
            a = float(rows[-1]["A_30_dbc"])
    return a + off, a, off, prow


def choose_gain_play(cc: dict, p_nam: list[float], h3_play: float, rate: int,
                     cab_add: list[float] | None = None) -> dict:
    """The **clean cell**'s Gain: match the source's H3 at the playing level, not at −64 dBFS.

    The clean cell's −64 dB curve is non-monotone and it is *too clean* there; its −30 dB curve is
    monotone over `gain_min..gain_max`. The model is the same (`delivered = A + offset`), with `A`
    the cell's own playing-level curve. Gain is solved **continuously** between rows (the same
    rule shape as the high cell's fixed-point solve), not snapped to the nearest compiled row.
    """
    if h3_play is None:
        raise Refusal("the playing-level H3 is unmeasurable; --cell clean needs it")
    floor = float(cc["h3_playing_floor_dbc"])
    below_floor = h3_play < floor
    rows = sorted(cc["rows"], key=lambda r: r["gain"])
    preds = [_clean_pred_at(cc, p_nam, r["gain"], rate) for r in rows]
    best_i = min(range(len(rows)), key=lambda i: abs(preds[i][0] - h3_play))
    # Find the root in a bracketing interval beside the nearest row. The curve is monotone over
    # the shipped range; if it is not around the best row, keep the nearest row and report it.
    brackets = []
    for i in range(len(rows) - 1):
        d0 = preds[i][0] - h3_play
        d1 = preds[i + 1][0] - h3_play
        if d0 == 0.0:
            brackets.append((rows[i]["gain"], 0.0))
        elif d0 * d1 < 0:
            lo, hi = float(rows[i]["gain"]), float(rows[i + 1]["gain"])
            for _ in range(48):
                mid = (lo + hi) / 2.0
                dm = _clean_pred_at(cc, p_nam, mid, rate)[0] - h3_play
                dlo = _clean_pred_at(cc, p_nam, lo, rate)[0] - h3_play
                if dlo * dm <= 0:
                    hi = mid
                else:
                    lo = mid
            g = (lo + hi) / 2.0
            brackets.append((g, abs(_clean_pred_at(cc, p_nam, g, rate)[0] - h3_play)))
    if brackets:
        g_float = min(brackets, key=lambda t: abs(t[0] - rows[best_i]["gain"]))[0]
    else:
        g_float = float(rows[best_i]["gain"])
    g_float = max(float(cc["gain_min"]), min(float(cc["gain_max"]), g_float))
    gain = int(round(g_float))
    pred, a30, off, prow = _clean_pred_at(cc, p_nam, gain, rate)
    curve, _ = p_flat_at({"rows": rows}, gain)
    add = cab_add or [0.0] * 256
    written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
    record = compose_record(p_nam, {"p_flat_db": written,
                                    "level_offset_db": float(cc.get("level_offset_db", 0.0)),
                                    "shelf_db": float(cc.get("shelf_db", 0.0))})
    clamped = ("max" if gain >= int(cc["gain_max"])
               else "min" if gain <= int(cc["gain_min"]) else None)
    out = {"gain": gain, "record": record, "p_flat_db": written,
           "p_flat_row": prow,
           "offset_db": round(off, 3), "A_30_db": round(a30, 3),
           "predicted_delivered_dbc": round(pred, 2),
           "residual_dbc": round(pred - h3_play, 2),
           "clamped_at": clamped}
    if below_floor:
        # The source is cleaner than the cell's floor. The floor is the closest the cell reaches,
        # so record *how far* outside it is instead of pretending the match is exact.
        out["clamped_at"] = "min"
        out["below_floor_dbc"] = round(h3_play - floor, 3)
    return out


def choose_gain(law: dict, gain_flat: dict, h3_target: float, p_nam: list[float],
                table: dict, rate: int, cab_add: list[float] | None = None,
                clamp_out_of_range: bool = False) -> dict:
    """Pick `Gain`, then compose the record **at that Gain**.

    `Gain = A⁻¹(H3_target − offset)` and `offset = R(3f0) − R(f0)` with `R = p_nam − p_flat(G)`,
    so the two are coupled: the record depends on the Gain it was chosen for. The map is a
    contraction over the compiled grid (|d offset/d Gain| is well under |dA/d Gain| at every
    point), so it is solved by a fixed point on the **integer** Gain; an oscillation or a
    non-convergence is a refusal, never a silent pick.
    """
    add = cab_add or [0.0] * 256

    def compose_at(gain):
        # `curve` is the **cab-off** per-Gain flat row: the law's `A(G) + offset` predicts the
        # *delivered* H3, and in the cab-on path the delivered response is `amp_record + C` =
        # `p_nam - p_flat(G)`, i.e. C cancels — so the offset must come from the cab-off curve.
        # The *written* record is `p_nam - p_flat(G) - C`, which the cabinet bank multiplies back.
        curve, prow = p_flat_at(gain_flat, gain)
        written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
        rec = compose_record(p_nam, {**table, "p_flat_db": written})
        delivered = compose_record(p_nam, {**table, "p_flat_db": curve})
        return written, curve, prow, rec, record_offset(delivered, rate)

    base_gain = int(table["params"]["1280:4"])
    written, curve, prow, rec, offset = compose_at(base_gain)
    gain = None
    path = []
    seen: set[int] = set()
    for i in range(8):
        row = gain_from_h3(law, h3_target, offset, check_segment=False,
                           clamp_out_of_range=clamp_out_of_range)
        g = row["gain"]
        written, curve, prow, rec, offset = compose_at(g)
        path.append({"i": i, "from_gain": gain, "gain": g,
                     "offset_db": round(offset, 3)})
        if gain == g:
            break
        if g in seen:
            raise Refusal(f"the per-Gain record iteration oscillates at Gain {g} "
                          f"(path {[p['gain'] for p in path]}); refusing")
        seen.add(g)
        gain = g
    else:
        raise Refusal(f"the per-Gain record iteration did not converge in 8 steps "
                      f"({[p['gain'] for p in path]})")
    row = gain_from_h3(law, h3_target, offset,       # segment check happens here
                       clamp_out_of_range=clamp_out_of_range)
    if row["gain"] != gain:
        written, curve, prow, rec, offset = compose_at(row["gain"])
    # the guard's reference record must be taken at the same Gain: ref(G) = ref(base) +
    # p_flat(base) - p_flat(G), because only the p_flat term moves.
    base_curve, _ = p_flat_at(gain_flat, base_gain)
    ref = [round(table["reference_record_db"][k] + base_curve[k] - curve[k], 6)
           for k in range(256)]
    return {"row": row, "record": rec, "p_flat_db": written, "p_flat_row": prow,
            "reference_record_db": ref, "offset_db": offset, "iteration": path,
            "record_gain": row["gain"], "steps": len(path)}


def compose_fixed_gain(p_nam, table: dict, gain: int,
                       cab_add: list[float] | None = None) -> dict:
    """Re-compose the record at a **pinned** fixed Gain (a sweep of the fallback).

    The fixed path normally ships the cell's record at its compiled base Gain (12000), but the
    record is per-Gain — `R(G) = p_nam - p_flat(G)` — and the far class is exactly the fixed-Gain
    fallback. This moves `p_flat` to the compiled row for `gain` (the cab contribution composes on
    as usual, `p_flat(cab, G) = p_flat(G) + C`) and shifts the guard's reference record the same
    way, so the class envelope does not flag a level change that is the point of the sweep.
    """
    flat = table.get("gain_flat_for_ds")
    if flat is None:
        # synthetic/hand-built tables carry only the base block (no per-rung block) — accept it
        # when it does not name another rung; a real table row that says a *different* DS is the
        # wrong realisation and is refused, not silently used.
        gf = table.get("gain_flat")
        ds = table.get("ds")
        if gf is not None and (gf.get("ds") is None or str(gf.get("ds")) == str(ds)):
            flat = gf
    if flat is None:
        raise Refusal(
            f"a per-Gain record needs the `p_flat(Gain)` rows compiled at --ds {table.get('ds')}; "
            f"the table has them at {sorted(table.get('gain_flat_rungs') or [])}")
    base_gain = int(table["params"]["1280:4"])
    curve, prow = p_flat_at(flat, gain)
    add = cab_add or [0.0] * 256
    written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
    rec = compose_record(p_nam, {**table, "p_flat_db": written})
    base_curve, _ = p_flat_at(flat, base_gain)
    ref = [round(table["reference_record_db"][k] + base_curve[k] - curve[k], 6)
           for k in range(256)]
    rows = sorted(flat["rows"], key=lambda r: r["gain"])
    clamped = ("min" if gain <= int(rows[0]["gain"])
               else "max" if gain >= int(rows[-1]["gain"]) else None)
    return {"record": rec, "p_flat_db": written, "p_flat_row": prow,
            "p_flat_fine_db": fine_at_rows(rows, gain),
            "reference_record_db": ref, "base_gain": base_gain, "clamped_at": clamped}


def compose_cell_gain(p_nam, table: dict, cell: str, cc: dict | None, gain: int,
                      cab_add: list[float] | None = None) -> dict:
    """Compose the per-Gain record at `gain` in the selected physical cell (compression rule).

    High cell uses the compiled per-rung `p_flat(Gain)` rows via `compose_fixed_gain`; clean cell
    uses the clean block's own rows.  The gain is clamped to the cell's usable range and the clamp
    is reported (never silently borrowed from another cell/rung).
    """
    add = cab_add or [0.0] * 256
    gain = int(round(gain))
    if cell == "clean":
        if cc is None:
            raise Refusal("--gain compression selected the clean cell but no clean block is compiled")
        rows = sorted(cc["rows"], key=lambda r: r["gain"])
        lo, hi = int(cc["gain_min"]), int(cc["gain_max"])
        g = max(lo, min(hi, gain))
        curve, prow = p_flat_at({"rows": rows}, g)
        written = [0.0] + [round(curve[k] + add[k], 6) for k in range(1, 256)]
        record = compose_record(p_nam, {
            "p_flat_db": written,
            "level_offset_db": float(cc.get("level_offset_db", 0.0)),
            "shelf_db": float(cc.get("shelf_db", 0.0))})
        return {"cell": "clean", "gain": g, "record": record, "p_flat_db": written,
                "p_flat_fine_db": fine_at_rows(rows, g),
                "p_flat_row": prow, "reference_record_db": None,
                "clamped_at": ("min" if g <= lo else "max" if g >= hi else None),
                "requested_gain": int(round(gain))}
    flat = table.get("gain_flat_for_ds")
    if flat is None:
        gf = table.get("gain_flat")
        if gf is not None and (gf.get("ds") is None or str(gf.get("ds")) == str(table.get("ds"))):
            flat = gf
    if flat is None:
        raise Refusal(
            f"--gain compression needs per-Gain `p_flat(Gain)` rows at --ds {table.get('ds')} "
            f"for the high cell; the table has them at {sorted(table.get('gain_flat_rungs') or [])}")
    rows = sorted(flat["rows"], key=lambda r: r["gain"])
    lo = max(4000, int(rows[0]["gain"]))
    hi = min(16000, int(rows[-1]["gain"]))
    g = max(lo, min(hi, gain))
    sweep = compose_fixed_gain(p_nam, table, g, add)
    sweep.update({"cell": "high", "gain": g, "requested_gain": int(round(gain)),
                  "clamped_at": ("min" if g <= lo else "max" if g >= hi else None)})
    sweep["p_flat_row"] = sweep.get("p_flat_row")
    return sweep


def build_rig(record: list[float], row: dict, container: Path, out: Path,
              cab_row: dict | None = None, drive: dict | None = None,
              gain_override: int | None = None, gate: int | None = None) -> dict:
    """Assemble the rig. `cab_row` selects the cab-enabled path (asset banks, cabinet on).

    Banks: `0x21` is always the computed record; `0x11` is the computed **flat** drive bank
    unless a `drive` row is given (`{"bins_db": [...256]}`), in which case its curve is written
    there. With `cab_row` the two cabinet banks are the **asset**'s own records (verbatim,
    provenance `asset`) and `0x41` is the cabinet's companion, *not* `0x11`; without it they are
    computed (the v2 cab-off build, with `0x41 := 0x11`, which is inert but kept by convention).
    """
    bins = tuple(br.FLAT_UNIT * 10.0 ** (v / 20.0) for v in record)
    drive_bins = (FLAT if drive is None
                  else tuple(br.FLAT_UNIT * 10.0 ** (v / 20.0) for v in drive["bins_db"]))
    plans = {
        0x21: br.BankPlan("derive", bins),
        0x31: br.BankPlan("derive", FLAT),
        0x11: br.BankPlan("derive", drive_bins),
        0x41: br.BankPlan("derive", drive_bins, reason="0x41 := 0x11 (computed convention)"),
    }
    explicit = {}
    for unit, values in row["param_units"].items():
        for index, value in enumerate(values):
            explicit[(int(unit), index)] = int(value)
    for key, value in (row.get("cabinet") or {}).items():
        unit, index = key.split(":")
        explicit[(int(unit), int(index))] = int(value)
    if gain_override is not None:
        # `--gain h3`: the law's Gain replaces the table's fixed 12000 in both amp Gain fields
        # (`1280:4` and its `*Original` twin `1280:13`). Nothing else in the cell moves.
        explicit[(1280, 4)] = int(gain_override)
        explicit[(1280, 13)] = int(gain_override)
    if gate is not None:
        # the input noise gate (`input/NoiseGate`, 1152:3); the neutral cell ships 0
        explicit[(1152, 3)] = int(gate)
    note = "nam_to_krig (band-power record, cabinet off, all banks computed)"
    if drive is not None:
        note = (f"nam_to_krig (band-power record, cabinet "
                f"{'on' if cab_row else 'off'}, drive {drive.get('id', 'drive')} in 0x11)")
    if cab_row is not None:
        preset = Path(cab_row["preset_path"])
        plans[0x31] = br.BankPlan("asset", source=preset,
                                  reason="cabinet asset, verbatim (IR-like input)")
        plans[0x41] = br.BankPlan("asset", source=preset,
                                  reason="cabinet asset companion, verbatim")
        for key, value in CAB_ON_PARAMS.items():
            unit, index = key.split(":")
            explicit[(int(unit), int(index))] = int(value)
        note = (f"nam_to_krig (band-power record, cabinet on = 1/1, asset "
                f"{cab_row['asset']['name']}, split {CAB_SPLIT})")
    result = br.build_rig(container, out, plans=plans, explicit_params=explicit,
                          note=note, write_report=False)
    return result.report


def verify(rig: Path, record: list[float], row: dict, report: dict,
           cab_row: dict | None = None, drive: dict | None = None) -> dict:
    # bins: re-read every bank; the requested curve must be within 0.05 dB rms
    worst = 0.0
    for bank in ("0x11", "0x21", "0x31", "0x41"):
        info = report["banks"][bank]
        if info["bins"] is None:          # an asset bank carries no requested curve
            continue
        worst = max(worst, info["bins"]["rms_db_vs_request"], info["bins"]["max_db_vs_request"])
    if report["banks"]["0x21"]["bins"]["rms_db_vs_request"] > 0.05:
        # A **known** refusal: the composed curve needs more range than the 7-bit bank carries. It
        # is arithmetic, not an envelope guess.
        raise Refusal(
            f"the composed record cannot be represented in the 7-bit profile bank: read-back 0x21 "
            f"rms {report['banks']['0x21']['bins']['rms_db_vs_request']:.4f} dB against the requested "
            f"curve (limit 0.05). The source needs more dynamic range than the format carries")
    if drive is not None and report["banks"]["0x11"]["bins"]["rms_db_vs_request"] > 0.05:
        raise Refusal(f"drive row {drive.get('id', 'drive')}: read-back 0x11 rms "
                      f"{report['banks']['0x11']['bins']['rms_db_vs_request']} dB exceeds 0.05")
    cab_blocks = {}
    if cab_row is not None:
        for bank in (0x31, 0x41):
            label = f"0x{bank:02x}"
            info = report["banks"][label]
            if info["provenance"] != "asset" or info["mode"] != "asset":
                raise Refusal(f"{label}: provenance {info['provenance']} / mode "
                              f"{info['mode']}, expected asset")
            want = cab_row["asset"]["blocks"][label]["md5"]
            if info["block"]["md5"] != want:
                raise Refusal(f"{label}: md5 {info['block']['md5']} != the preset's {want}")
            cab_blocks[label] = want
    info = inspect_file(rig)
    if not info.get("valid"):
        raise Refusal(f"structural validation failed: {info.get('errors')}")
    if info.get("warnings"):
        raise Refusal(f"structural warnings: {info['warnings']}")
    return {"worst_bin_rms_db": round(worst, 5), "structure_valid": True,
            "structure_warnings": [], "structure_errors": [],
            "cab_blocks_md5": cab_blocks}


RAIL_REFUSAL = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot represent it, and this will not translate")
RAIL_WARNING = ("at this stimulus drive the model's output does not respond to input level — it is "
                "railed; a linear record cannot be its transfer function, so expect a poor transfer")


def write_refusal(out: Path, json_path: Path, prov_path: Path, req, rail, reasons,
                  guards=None, measured=None, reason=None, cab=None, drive=None,
                  extra=None) -> None:
    """Record a refusal so the reason survives the exit status (rail and/or guards)."""
    rail_railed = bool(rail and rail.get("railed"))
    payload = {
        "tool": "nam_to_krig",
        "schema": "nam-krig-build/2",
        "status": "refused",
        "reason": reason or ("railed source" if rail_railed else "guards"),
        "reasons": list(reasons),
        "rail": rail,
        "rail_railed": rail_railed,
        "guards": guards,
        "measured": measured,
        "cab": cab,
        "drive": drive,
        "nam": ({"path": str(req.nam), "sha256": sha256_file(req.nam)}
                if Path(req.nam).is_file() else None),
        "di": ({"path": str(req.di), "sha256": sha256_file(req.di)}
               if Path(req.di).is_file() else None),
        "rate": req.rate,
        "output": str(out),
    }
    if extra:
        payload.update(extra)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    if not rail:
        rail_line = "rail=skipped"
    else:
        rail_line = (f"rail=refused rail_railed={'true' if rail_railed else 'false'} "
                     f"delta={rail.get('delta_db')} slope={rail.get('slope_db_per_db')}")
    cab_line = f" cab={cab.get('mode')} row={cab.get('row', {}).get('id')} " if cab else ""
    prov_path.write_text(
        f"nam_to_krig: REFUSED nam={payload['nam']['sha256'] if payload['nam'] else '?'} "
        f"rate={req.rate} {rail_line}{cab_line}reasons={' | '.join(reasons)} "
        f"out={Path(out).name}\n")


def apply_record_eq(record: list[float], spec: dict, rate: int) -> tuple[list[float], dict]:
    """**Add** a fixed correction curve to the composed record (bins at `rate/512` Hz), mean-centred.

    `db` is what to add to the delivered magnitude response: a positive value makes that band louder. (The first
    version *subtracted* it — a sign error that shipped an inverted test pack on 2026-12-10: the delivered change
    was -2 dB at 94 Hz where +2 was intended, and the ear heard the bass as light. The sign is pinned by test.)

    The record is a 256-bin magnitude curve, so a static correction is exactly something it can carry: the curve
    is interpolated at the bin centres, shifted so its mean over bins 1-185 (86 Hz-8 kHz) is zero — the record's
    **absolute level is a compressor drive control**, so a level change would silently move the operating point —
    and added. Outside the curve's range the correction is flat.
    """
    hz = [float(x) for x in (spec.get("hz") or [])]
    db = [float(x) for x in (spec.get("db") or [])]
    if len(hz) != len(db) or len(hz) < 2:
        raise Refusal("--record-eq-json needs parallel `hz` and `db` lists (>= 2 points)")
    bin_hz = rate / 512.0
    n = len(record) - 1
    centres = [k * bin_hz for k in range(1, n + 1)]
    gain = [math_lerp(hz, db, f) for f in centres]
    band = [g for k, g in zip(range(1, n + 1), gain) if 86.0 <= k * bin_hz <= 8000.0]
    offset = sum(band) / len(band) if band else 0.0
    gain = [g - offset for g in gain]
    out = [record[0]] + [round(record[k] + gain[k - 1], 6) for k in range(1, n + 1)]
    return out, {"points": len(hz), "mean_removed_db": round(offset, 3),
                 "min_db": round(min(gain), 3), "max_db": round(max(gain), 3),
                 "curve_hz": [hz[0], hz[-1]]}


def math_lerp(xs: list[float], ys: list[float], x: float) -> float:
    """Piecewise-linear interpolation, flat outside the range (kept local: no numpy here)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0.0
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def build_trace(report: dict) -> list[dict]:
    """Every metric the build decided on, and what it did with it — printed by `--verbose`."""
    rows: list[dict] = []

    def add(group: str, metric: str, value: str, rule: str, decision: str) -> None:
        rows.append({"group": group, "metric": metric, "value": value, "rule": rule,
                     "decision": decision})

    rail = (report.get("rail") or {}).get("values") or {}
    rail_status = (report.get("rail") or {}).get("status") or "ok"
    if rail:
        add("rail", "slope", f"{rail.get('slope_db_per_db', float('nan')):+.3f} dB/dB",
            "railed if slope < 0.7", "warning" if rail_status == "warning" else "ok")
        add("rail", "delta", f"{rail.get('delta_db', float('nan')):+.2f} dB for a "
            f"{rail.get('drop_db', 6):.0f} dB input cut", "|delta| > 1 dB = railed",
            "railed" if rail.get("railed") else "linear")
    g = report.get("gain") or {}
    gate = g.get("class_gate")
    gate = gate if isinstance(gate, dict) else {}
    if g:
        h3 = g.get("h3_playing_level")
        if h3 is not None:
            thr = gate.get("threshold_dbc")
            add("class", "H3@playing", f"{float(h3):+.2f} dBc",
                f"gate {float(thr):+.1f} dBc" if thr is not None else "no gate",
                "high first" if (thr is not None and float(h3) >= float(thr)) else "clean first")
        add("cell", "cell", f"{g.get('cell')} ({g.get('mode')})",
            "auto: clean/high cascade, clamp = unresolved",
            f"clamped at {g.get('clamped_at')}" if g.get("clamped_at") else "resolved")
        add("gain", "Gain", str(g.get("value")),
            ("law A^-1(target) + fixed point" if g.get("mode") == "h3"
             else "H3 growth slope map" if g.get("mode") == "map"
             else "220 Hz compression knee straight line" if g.get("mode") == "compression"
             else "fixed base Gain"),
            g.get("mode", "?"))
        if g.get("h3_slope_db_per_db") is not None:
            add("gain", "H3 growth slope", f"{float(g['h3_slope_db_per_db']):+.3f} dB/dB",
                "Gain map node", f"Gain {g.get('value')}")
        if g.get("predicted_residual_dbc") is not None:
            add("gain", "law residual", f"{float(g['predicted_residual_dbc']):+.2f} dBc",
                "predicted delivered H3 vs target", "kept")
        if g.get("offset_db") is not None:
            add("gain", "record-Gain offset", f"{float(g['offset_db']):+.2f} dB",
                "per-Gain flat level", "kept")
    rec = report.get("record") or {}
    if rec:
        add("record", "range", f"{rec.get('min_db', 0):+.2f} .. {rec.get('max_db', 0):+.2f} dB "
            f"(mean {rec.get('mean_db', 0):+.2f})", "band power p_nam - p_flat",
            "composed")
        if (report.get("record_eq") or {}).get("points"):
            eq = report["record_eq"]
            add("record", "static EQ", f"{eq['min_db']:+.2f} .. {eq['max_db']:+.2f} dB "
                f"(mean removed {eq['mean_removed_db']:+.2f})", "--record-eq-json", "applied")
    fit = report.get("record_fit") or {}
    if fit.get("shift_db"):
        add("fit", "record max", f"{fit.get('before_max_db', float('nan')):+.2f} dB",
            "window +42 dB", f"shifted {fit['shift_db']:+.2f} dB, Volume {fit['volume_units']:+d}")
    guards = (report.get("guards") or {}).get("values") or {}
    if guards:
        lim = (report.get("guards") or {}).get("thresholds") or {}
        add("guards", "model d", f"{guards.get('model_d_db', float('nan')):+.2f} dB",
            f"limit {lim.get('model_transfer_d_max_db', 6):.1f}", "warning only")
        add("guards", "record mean/rms",
            f"{guards.get('record_mean_shift_db', float('nan')):+.2f} / "
            f"{guards.get('record_rms_dist_db', float('nan')):.2f} dB",
            f"limits {lim.get('record_mean_shift_max_db', 4):.1f} / "
            f"{lim.get('record_rms_dist_max_db', 8):.1f}", "warning only")
        if (report.get("guards") or {}).get("envelope_warning"):
            add("guards", "envelope", "outside the Mesa-1 envelope", "warning by default", "warned")
    far = report.get("far_score") or {}
    if far.get("score") is not None:
        add("score", "far-build", f"{float(far['score']):.3f}",
            f"cut {float(far['cut']):.2f} (AUC {float(far['auc']):.2f} LOO)",
            "far score above cut" if far.get("far_advised") else "ok")
    hot = report.get("hot_clean") or {}
    if hot.get("applied"):
        add("switch", "hot row", f"score {float(hot['score']):.2f} >= {float(hot['cut']):.2f}",
            "clean cell -> hot knee row", f"applied (ds {hot.get('row_ds')})")
    ver = report.get("verify") or {}
    if ver.get("worst_bin_rms_db") is not None:
        add("verify", "read-back", f"worst bin {float(ver['worst_bin_rms_db']):.4f} dB",
            "refusal if 0x21 rms > 0.05", "encoded")
    return rows


def print_trace(rows: list[dict]) -> None:
    """`--verbose`: the metrics table."""
    print("\nmetrics (--verbose) — what the build decided on and what it did")
    print(f"  {'group':7s} {'metric':18s} {'value':44s} {'rule':40s} decision")
    for r in rows:
        print(f"  {r['group']:7s} {r['metric']:18s} {r['value']:44s} {r['rule']:40s} "
              f"{r['decision']}")


def cab_class_of(nam_out: Path, rate: int, meta: dict) -> dict:
    """The corpus' measured cabinet class from the model's own render.

    `residual = (5-10 k)/(1-3 k) - (intercept + slope * metadata.gain)`; `cab_in` when the residual is
    more than 6 dB below the gain trend. The rule was fitted on 272 labelled models
    (93.4 % agreement); `gear_type` is *not* used.
    """
    try:
        gain = float(meta.get("gain"))
    except (TypeError, ValueError):
        return {"class": None, "reason": "metadata.gain is absent; --cab auto cannot classify"}
    x = np.asarray(m.rd(nam_out), float)
    a = x[2 * rate:min(15 * rate, len(x))]
    if len(a) < 2 * 8192:
        return {"class": None, "reason": "the source render is shorter than 2 s"}
    a = a - float(a.mean())
    p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    f = np.fft.rfftfreq(len(a), 1.0 / rate)

    def band(lo, hi):
        return float(p[(f >= lo) & (f < hi)].sum())

    ratio = 10 * math.log10(max(band(5000, 10000), 1e-30) / max(band(1000, 3000), 1e-30))
    return cab_class_from(ratio, gain)


def cab_class_from(hf_ratio_db: float, gain: float) -> dict:
    """The corpus rule on a measured `5-10 k / 1-3 k` ratio (split out so it is unit-testable)."""
    residual = float(hf_ratio_db) - (CAB_RULE_INTERCEPT_DB + CAB_RULE_SLOPE_DB_PER_GAIN * float(gain))
    return {"class": "cab_in" if residual <= CAB_RULE_RESIDUAL_THRESHOLD_DB else "cab_out",
            "hf_ratio_db": round(float(hf_ratio_db), 3), "residual_db": round(residual, 3),
            "threshold_db": CAB_RULE_RESIDUAL_THRESHOLD_DB, "gain": float(gain)}


def _same_file(a, b) -> bool:
    """True when two paths resolve to the same file (a missing target still resolves)."""
    try:
        return Path(a).resolve() == Path(b).resolve() or Path(a).samefile(b)
    except OSError:
        return False


def suppress_far_advice(far: dict) -> dict:
    """No advice from a cab-on build: the far score was fitted on cab-off conversions.

    The output gate reads `far_advised` (`if far.get("far_advised")`), so that is the flag that
    has to go quiet; `refine_advised` is kept in the report for anyone reading the JSON.
    """
    return dict(far, far_advised=False, refine_advised=False, cab_on_uncalibrated=True)


def default_cab_preset(table_path: Path, ds: int,
                       asset_root: Path | None = None) -> Path | None:
    """The compiled cab asset `--cab auto` ships: `DEFAULT_CAB_ASSET`, else the first preset row.

    Returns None when the asset file is **not on disk** (a public checkout does not carry the
    cabinet presets: they are user-supplied assets, like the reference DI). `auto` then builds a
    Direct-Amp rig with the model's own cabinet baked into the record, which is the valid path for
    a cabinet-in NAM; an explicit `--cab on --cab-preset` still refuses a missing asset.
    """
    t = json.loads(Path(table_path).read_text())
    rows = [r for r in (t.get("cabs") or []) if r.get("kind") == "preset"]
    if not rows:
        return None
    rows.sort(key=lambda r: int(r.get("ds", DEFAULT_DS)) != int(ds))
    named = [r for r in rows if (r.get("asset") or {}).get("name") == DEFAULT_CAB_ASSET]
    pick = (named or rows)[0]
    path = (pick.get("asset") or {}).get("path")
    resolved = _resolve(path, asset_root) if path else None
    return resolved if resolved is not None and resolved.is_file() else None


def nam_strings(meta: dict, nam: Path, table: dict, rate: int,
                cab_asset: str | None = None) -> dict[int, str]:
    """The container's string slots, filled from the NAM's metadata (slot addresses follow the container format).

    The date is the **model's own** (`metadata.date`), not "now": a build must stay byte-deterministic, and two
    runs of the same NAM are the same rig. Missing dates are left blank.
    """
    name = str(meta.get("name") or nam.stem)[:40]
    author = str(meta.get("modeled_by") or "")[:40]
    amp = str(meta.get("gear_model") or meta.get("gear_make") or name)[:40]
    gear = str(meta.get("gear_type") or "")
    if cab_asset:
        short = str(cab_asset).split(" - ")[0][:34]
        cab = f"cab on: {short} (chosen; swap it)"
    else:
        cab = ("cab baked, cab module off" if gear == "amp_cab" else "DI, no cab")
    comment = f"NAM {nam.stem} / {author or 'unknown'} / {amp} / {cab} / {rate // 1000} k"
    return {
        0x000001: name,                       # Rig Name
        0x000002: author,                     # Rig Author
        0x000003: _nam_date(meta),              # Rig Date (the model's own, for determinism)
        0x000004: comment[:120],              # Rig Comment
        # No source for the template's extra attribution and cabinet timestamps.
        0x000006: "", 0x000021: "", 0x000022: "", 0x000023: "",
        0x000010: amp,                        # Amp Name
        0x000011: author,                     # Amp Author
        0x000020: ((str(cab_asset).split(" - ")[0][:40] if cab_asset else "")
                   or ("NAM cabinet (baked)" if gear == "amp_cab" else "")),  # Cabinet Name
    }


def _nam_date(meta: dict) -> str:
    d = meta.get("date") or {}
    try:
        return (f"{int(d['year']):04d}-{int(d['month']):02d}-{int(d['day']):02d} "
                f"{int(d.get('hour', 0)):02d}:{int(d.get('minute', 0)):02d}:{int(d.get('second', 0)):02d}")
    except (KeyError, TypeError, ValueError):
        return ""


def hot_row_drive_error(table: dict, h3_play: float | None) -> float | None:
    """The hot row's fixed operating point minus the source's playing-level H3 (positive = too dirty)."""
    hr = table.get("hot_row") or {}
    rows = hr.get("rows") or []
    if not rows or h3_play is None:
        return None
    g = int(hr.get("fixed_gain", 12000))
    row = min(rows, key=lambda r: abs(int(r["gain"]) - g))
    return round(float(row["A_30_dbc"]) - float(h3_play), 2)


def hot_clean_applies(args, gain_prov: dict | None, table: dict, far: dict) -> bool:
    """`--hot-clean` (default on): a clean-cell source the far score puts above the cut goes to the hot knee row.

    Measured: on 366 clean-cell sources the gated hot row lifts the
    <=6 dB rate from 30 % to 52 % (89 far repaired, 7 near broken) — but the **ungated** hot row breaks 171 of
    172 near sources, so it must be gated, and the gate is the far score (not the cell's own H3). The ear test
    was unanimous on the gated population: **10/10 pairs preferred the hot row**
    (clean rated 4 "severely lacking gain", hot 8-9; usable 0/10 -> 10/10), so the switch is the default.

    The gate is the **far score**, which was fitted on **cab-off** conversions (2026-12-10, 758 of
    them). In the cab-on path its record features shift by the asset's contribution and the score
    **saturates** — measured 2026-12-13, **158 of 220** applications were cab-on at 0.70-1.00 — so it
    is reported but not advised on there (`far_score.cab_on_uncalibrated`). It is deliberately **not**
    gated off: over those 158, removing the switch made **126 worse** (median +6.3 dB) and 22 better,
    so the hot row is the right default in cab-on too and the 22 are the exceptions.

    **The gate also requires a hot enough source** (`HOT_CLEAN_MIN_H3_DBC`): the hot row is a fixed
    ~-10 dBc operating point, so a source cleaner than that can never need it. Measured 2026-12-13:
    excluding sources below **-27 dBc** keeps the clean build on **8 of the 22** damaged cab-on ones
    and loses **0 of 114** hot-labelled wins there; on the cab-off side the same rule repaired the one
    the ear rated **1** ("way off"). So it applies to both paths.
    """
    h3 = (gain_prov or {}).get("h3_playing_level")
    if h3 is None or float(h3) < HOT_CLEAN_MIN_H3_DBC:
        return False
    return bool(getattr(args, "hot_clean", False)
                and getattr(args, "cell", "auto") == "auto"
                and (gain_prov or {}).get("cell") == "clean"
                and (gain_prov or {}).get("mode") == "h3"
                and int(table.get("ds", DEFAULT_DS)) == DEFAULT_DS
                and (far or {}).get("score") is not None
                and float(far["score"]) >= float(getattr(args, "hot_clean_cut", 0.7))
                and not os.environ.get("NAM_HOT_CLEAN_OFF"))


# ---------------------------------------------------------------------------
# The request: what the CLI asked for, typed and frozen.
#
# `Request` holds *requested* values only -- omitted options stay None (for
# example `instrument`, which a custom container may later supply). Effective
# settings (the cabinet `auto` resolves to, the cell a cascade picks, retry
# chains) are derived locals or `dataclasses.replace` results; the original
# request is never mutated. Field defaults would duplicate the parser's, so
# every field is keyword-required and `parse_request` fills it from the
# namespace in one place.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Request:
    """One conversion as requested on the command line."""

    # inputs and assets
    nam: Path
    di: Path
    probe: Path
    table: Path
    container: Path | None
    cab_preset: Path | None
    record_json: Path | None
    record_eq_json: Path | None
    # outputs
    out: Path
    report_json: Path | None
    work: Path | None
    # runtime paths (None = the repository default, resolved once per run)
    nam_core: Path | None
    asset_root: Path | None
    # signal chain and cell/gain policy
    rate: int
    ds: int
    cab: str
    drive: str
    cell: str
    gain: str
    fixed_gain: int | None
    h3_offset_db: float
    volume_db: float
    gate: int | None
    clean_ds: int | None
    hot_clean: bool
    hot_clean_cut: float
    record_fit: bool
    fit_record: bool
    # policy switches and report knobs
    force: bool
    strict_record: bool
    strict_envelope: bool
    strict_rail: bool
    verbose: bool
    instrument: str | None
    no_metadata: bool


@dataclass(frozen=True, kw_only=True)
class ResolvedPaths:
    """Every path the run touches, derived once from the request."""

    out: Path
    report_json: Path
    provenance: Path
    work: Path
    build: Path  # sibling temp file; renamed over `out` only after verification


def parse_request(argv=None) -> Request:
    """Parse the command line into a frozen `Request`.

    Spaced and equals-style arguments are both argparse-native. Omitted values
    stay None here; they are resolved to effective settings by `_run` (or by
    `dataclasses.replace` when an automatic switch applies), never by mutating
    this object.
    """
    ns = build_parser().parse_args(argv)
    return Request(
        nam=ns.nam, di=ns.di, probe=ns.probe, table=ns.table,
        container=ns.container, cab_preset=ns.cab_preset,
        record_json=ns.record_json, record_eq_json=ns.record_eq_json,
        out=ns.out, report_json=ns.json, work=ns.work,
        nam_core=ns.nam_core, asset_root=ns.asset_root,
        rate=ns.rate, ds=ns.ds, cab=ns.cab, drive=ns.drive, cell=ns.cell,
        gain=ns.gain, fixed_gain=ns.fixed_gain, h3_offset_db=ns.h3_offset_db,
        volume_db=ns.volume_db, gate=ns.gate, clean_ds=ns.clean_ds,
        hot_clean=ns.hot_clean, hot_clean_cut=ns.hot_clean_cut,
        record_fit=ns.record_fit, fit_record=ns.fit_record,
        force=ns.force, strict_record=ns.strict_record,
        strict_envelope=ns.strict_envelope, strict_rail=ns.strict_rail,
        verbose=ns.verbose, instrument=ns.instrument, no_metadata=ns.no_metadata,
    )


def resolve_paths(req: Request) -> ResolvedPaths:
    """Derive out/report/provenance/work/build once and check every collision.

    Refusals can also write reports, so the collision checks must run before
    any write. Symlink and hard-link aliases are detected (`_same_file`), and
    an output may never alias an input.
    """
    out = req.out
    paths = ResolvedPaths(
        out=out,
        report_json=req.report_json if req.report_json is not None
        else out.with_suffix(out.suffix + ".json"),
        provenance=out.with_suffix(out.suffix + ".provenance.txt"),
        work=req.work if req.work is not None else out.parent / (out.stem + "_work"),
        build=out.with_name(f".{out.name}.{os.getpid()}.partial"),
    )
    outputs = (("--out", paths.out), ("--json", paths.report_json),
               ("the provenance path", paths.provenance))
    for i, (label, path) in enumerate(outputs):
        for other_label, other in outputs[:i]:
            if _same_file(path, other):
                raise Refusal(f"{label} {path} is the same file as {other_label} {other}. "
                              "Choose separate output paths.")

    for label, value in (("--nam", req.nam), ("--di", req.di), ("--probe", req.probe),
                         ("--table", req.table), ("--container", req.container),
                         ("--cab-preset", req.cab_preset), ("--record-json", req.record_json),
                         ("--record-eq-json", req.record_eq_json)):
        if value is None:
            continue
        for side_label, side in outputs:
            if _same_file(side, value):
                raise Refusal(f"{side_label} {side} is the same file as {label} {value}; the "
                              f"converter would overwrite an input. Choose another path.")
    return paths
def build_parser() -> argparse.ArgumentParser:
    """The CLI surface: every accepted command, option and default is preserved here.

    Parsing is separated from per-run state: `parse_request` turns the namespace into a
    frozen `Request`, and `_run` derives effective settings from it without mutating it.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nam", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--di", type=Path, default=DEFAULT_DI)
    ap.add_argument("--container", type=Path, default=None,
                    help="use this existing rig as the container template instead of "
                         "generating one from char/rig_defaults.json "
                         "(reference cross-check / legacy workflow)")
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--nam-core", type=Path, default=None,
                    help="the NAM core `render` binary (default: this repo's "
                         "vendor/…/build/tools/render). Point it elsewhere to use a core built "
                         "outside the tree.")
    ap.add_argument("--asset-root", type=Path, default=None,
                    help="resolve relative paths **stored in the table** (cabinet assets) against "
                         "this root instead of this repository. Use it to run a table written for "
                         "another tree; CLI paths are unaffected.")
    ap.add_argument("--rate", type=int, default=44100)
    ap.add_argument("--ds", type=int, default=DEFAULT_DS,
                    help=f"high cell / record DistortionSense rung (default {DEFAULT_DS}; ladder "
                         f"{', '.join(map(str, DS_LADDER))}). The high cell's Gain law is compiled "
                         f"at 16383 and 14336; other rungs build with the fixed base Gain. This is "
                         f"not the clean cell's rung -- see --clean-ds")
    ap.add_argument("--json", type=Path, default=None, help="build report (default <out>.json)")
    ap.add_argument("--record-json", type=Path, default=None,
                    help="use this 256-entry record verbatim, skipping S1-S3 (tests/offline)")
    ap.add_argument("--force", action="store_true",
                    help="convert even outside the class, silently (now the default is a warning)")
    ap.add_argument("--fit-record", action="store_true",
                    help="accepted for compatibility: fitting is now the **default** (a record above the "
                         "bank's window is shifted down by the minimum, with the same amount added to amp "
                         "Volume, so the level is held); use --strict-record to refuse instead")
    ap.add_argument("--verbose", action="store_true",
                    help="print every metric the build decided on and what it did with it (rail, class "
                         "gate, cell, Gain law, composed record, fit, guards, far score, hot-row switch, "
                         "read-back); the same list is written to the report as `decisions`")
    ap.add_argument("--instrument", choices=tuple(km.INSTRUMENTS),
                    help="instrument classification (default guitar for generated rigs, "
                         "preserve the original for --container). Independent of --no-metadata.")
    ap.add_argument("--no-metadata", action="store_true",
                    help="keep the container template's own strings; the "
                         "default fills them from the NAM's metadata, which changes the file bytes")
    ap.add_argument("--record-eq-json", type=Path, default=None,
                    help="add a fixed correction to the composed record: a JSON `{\"hz\": [...], "
                         "\"db\": [...]}` curve, interpolated onto the record's 86.13 Hz bins and "
                         "mean-centred so the level does not move (the static-EQ experiment's knob)")
    ap.add_argument("--strict-record", action="store_true",
                    help="refuse when the composed record does not fit the bank's window (~+42 dB) instead "
                         "of fitting it")
    ap.add_argument("--strict-envelope", action="store_true",
                    help="refuse a source outside the calibrated characteristic envelope (the "
                         "default is a warning: the ear rated most of them 7-9)")
    ap.add_argument("--strict-rail", action="store_true",
                    help="refuse a railed source instead of warning (default: warn and convert)")
    ap.add_argument("--cab", choices=("auto",) + CAB_MODES, default="auto",
                    help="cabinet path. `auto` (default) measures the source's own render: a "
                         "**cab-in** source becomes a cab-on rig (a real cabinet asset in "
                         "0x31/0x41, the amp record derived subtractively, the cab swappable — the "
                         "legacy krig shape), a cab-out (DI) source stays Direct-Amp. `off` = "
                         "Direct-Amp (the old default, the cab magnitude baked into the record); "
                         "`on` = cab-on with --cab-preset; `flat` = cab-on with a flat cabinet "
                         "record. An amp label keeps auto in Direct Amp mode unless a preset is specified.")
    ap.add_argument("--drive", default=DRIVE_FLAT,
                    help=f"pre-shaper drive bank (`0x11`) row: `{DRIVE_FLAT}` (default) or a "
                         f"compiled shape from the table (a missing row is a refusal)")
    ap.add_argument("--cab-preset", type=Path, default=None,
                    help="cabinet .kpreset asset: used by --cab on, and an explicit override of "
                         "the default asset under --cab auto (its sha256 must match a compiled cab "
                         "row at --ds). The default is " + DEFAULT_CAB_ASSET)
    ap.add_argument("--work", type=Path, default=None,
                    help="work directory for the source render/measurements (default `<out>_work`); "
                         "giving several builds the same one shares the NAM render, the tone renders "
                         "and the rail check")
    ap.add_argument("--h3-offset-db", type=float, default=0.0,
                    help="development knob: shift the per-NAM law's H3 target by this many dB (negative = "
                         "less drive). Recorded in the provenance; not for production")
    ap.add_argument("--volume-db", type=float, default=0.0,
                    help="output level trim: offset the amp's `Volume` (1280:3) by this many dB "
                         "(700 units/dB). A level-only control — it does not change the record or "
                         "the tone. Use it to match another rig's loudness instead of cranking the "
                         "device's output (which adds analogue noise).")
    ap.add_argument("--gate", type=int, default=None,
                    help="input noise gate (`input/NoiseGate`, 1152:3) written into the rig; "
                         "the neutral cell's value is 0 (the `--gate` default is the shipped "
                         "policy, see the docstring). The gate is a downward expander: it is "
                         "inert on a clean digital signal but lifts crest in the engine")
    ap.add_argument("--hot-clean", action="store_true", default=True,
                    help="with --cell auto, retry clean builds at or above the score threshold "
                         "using --ds 12288 (enabled by default)")
    ap.add_argument("--no-hot-clean", dest="hot_clean", action="store_false",
                    help="keep the selected clean cell regardless of score")
    ap.add_argument("--hot-clean-cut", type=float, default=0.7,
                    help="far-build score at which --hot-clean switches the cell (default 0.70)")
    ap.add_argument("--clean-ds", type=int, default=None,
                    help="with `--cell clean`: use the clean cell compiled at this DistortionSense "
                         "rung (16383/14336/12288/10240/8192; every rung has a clean-cell law and "
                         "its own parameters). Default: the shipped clean cell (DS 8192, the "
                         "ear-validated one). This selects the *clean* cell's rung; `--ds` still "
                         "selects the record/high-cell rung.")
    ap.add_argument("--cell", choices=("high", "clean", "auto"), default="auto",
                    help="amp cell: `auto` (default — pick from the source's playing-level H3: the "
                         "high cell for a driven source, the clean cell for a clean one), `high` "
                         "(the calibrated high-gain cell), or `clean` (the owner's clean rig's "
                         "ordinary parameters). The clean cell bypasses the high-cell class gate.")
    ap.add_argument("--gain", choices=("auto", "h3", "map", "compression", "flat"), default="auto",
                    help="amp Gain: `auto` (default — the **compression rule**: one source-only "
                         "straight line `Gain = 179.55*(-knee) + 736` from the 220 Hz stepped-swell "
                         "compression knee; falls back to the legacy H3 law / Gain map / fixed "
                         "base on paths or rungs where compression cannot compose), `compression` "
                         "(force the compression rule), `h3` (force the legacy per-NAM H3 law; "
                         "refuses where it cannot resolve), `map` (the legacy Gain map `Gain = "
                         "f(source H3 growth slope)`, per-Gain record at the mapped Gain), or "
                         "`flat` (the fixed base Gain, the archival reproducible build). The "
                         "law/map require --drive flat; compression needs the per-Gain rows in "
                         "the selected cell and --ds where they exist")
    ap.add_argument("--record-fit", action="store_true",
                    help="opt-in experiment: fit the 256-bin record to the fine band target "
                         "through the player's minimum-phase response model (default: the "
                         "point-sampled 86 Hz-bin record)")
    ap.add_argument("--fixed-gain", type=int, default=None, metavar="N",
                    help="pin the **fixed** Gain to N and recompose the record at it (the band "
                         "power target is per-Gain, `R(G) = p_nam - p_flat(G)`). This is the sweep "
                         "knob for the far class: a fixed-Gain build sits on the shaper's plateau, "
                         "so the 'too much gain' notes need a sweep of the constant "
                         "(12000/10000/8000/6000), not a +-2 dB trim. Refused with --gain h3/map "
                         "and with --record-json")
    return ap

def _run(argv=None) -> int:
    _LAW_ACTIVE["active"] = False
    os.environ.pop("NAM_COMPRESSION_SWITCHED", None)
    os.environ.pop("NAM_GAIN_AUTO_COMPRESSION", None)
    req = parse_request(argv)

    # Static option validation (no measurement, no writes): an explicit preset is only
    # meaningful for --cab on|auto, and --cab on must name the asset to ship.
    if req.cab in ("off", "flat") and req.cab_preset is not None:
        raise Refusal(f"--cab-preset is only used with --cab on|auto (got --cab {req.cab})")
    if req.cab == "on" and req.cab_preset is None:
        raise Refusal("--cab on needs --cab-preset PATH (the cabinet asset to ship)")

    # Output, JSON, provenance and work paths are derived once here; the collision
    # checks inside run before any write, including a refusal report.
    resolved = resolve_paths(req)
    out = resolved.out
    json_path = resolved.report_json
    prov_path = resolved.provenance
    work = resolved.work
    # The rig is written to a sibling temp file and renamed only after verification, so a
    # failed build never truncates a rig that is already at `out` (atomic replace).
    build_path = resolved.build
    # Effective runtime paths: an explicit request wins; nothing is written back to a
    # module global, so consecutive runs in one process each see their own defaults.
    nam_core = NAM_CORE if req.nam_core is None else Path(req.nam_core)
    asset_root = ROOT if req.asset_root is None else Path(req.asset_root)
    record_eq = None          # set by `--record-eq-json`; None on every other path
    record_fine = {"applied": False}

    if req.cab in ("off", "flat") and req.cab_preset is not None:
        raise Refusal(f"--cab-preset is only used with --cab on|auto (got --cab {req.cab})")
    if req.cab == "on" and req.cab_preset is None:
        raise Refusal("--cab on needs --cab-preset PATH (the cabinet asset to ship)")

    # Refusals can also write reports. Check every destination before any writes.
    outputs = (("--out", out), ("--json", json_path), ("the provenance path", prov_path))
    for i, (label, path) in enumerate(outputs):
        for other_label, other in outputs[:i]:
            if _same_file(path, other):
                raise Refusal(f"{label} {path} is the same file as {other_label} {other}. "
                              "Choose separate output paths.")

    for label, value in (("--nam", req.nam), ("--di", req.di), ("--probe", req.probe),
                         ("--table", req.table), ("--container", req.container),
                         ("--cab-preset", req.cab_preset), ("--record-json", req.record_json),
                         ("--record-eq-json", req.record_eq_json)):
        if value is None:
            continue
        for side_label, side in outputs:
            if _same_file(side, value):
                raise Refusal(f"{side_label} {side} is the same file as {label} {value}; the "
                              f"converter would overwrite an input. Choose another path.")

    # ---- S0 preflight: every external dependency, before anything runs --------------
    # A missing tool or input file must be a clean refusal, never a subprocess traceback.
    if shutil.which("ffmpeg") is None:
        raise Refusal("ffmpeg is not on PATH (the converter reads and resamples audio with it; "
                      "install ffmpeg with soxr support)")
    # ---- container: generated from first-party defaults unless one is given -------
    _container_tmp = None
    container_sha_generated = None
    if req.container is not None:
        container_path = Path(req.container)
    else:
        try:
            generated = gen_container.generate()
        except gen_container.GenError as exc:
            raise Refusal(f"cannot generate the container from char/rig_defaults.json: {exc}")
        _container_tmp = tempfile.TemporaryDirectory(prefix="nam2krig-container-")
        container_path = Path(_container_tmp.name) / "generated_container.krig"
        container_path.write_bytes(generated)
        container_sha_generated = hashlib.sha256(generated).hexdigest()
    container_generated = container_sha_generated is not None

    for p, label in ([(req.di, "--di")] + ([(req.container, "--container")]
                                             if not container_generated else [])):
        if not Path(p).is_file():
            hint = ""
            if label == "--di":
                hint = ("\n  a stimulus is required (the record is measured on it). Fetch the "
                        "reference with\n    python3 fetch_reference_di.py\n"
                        "  or pass --di with any DI you have. It is not bundled: see "
                        "README.md (Get the reference recording).")
            raise Refusal(f"{label} not found: {p}{hint}")
    if req.record_json is None:
        # the probe and the NAM core are only needed by a real render pass
        if not Path(req.probe).is_file():
            raise Refusal(f"--probe not found: {req.probe}")
        if not Path(nam_core).is_file():
            raise Refusal(f"NAM core render binary not found: {nam_core} — build it from the "
                          f"vendor/NeuralAmpModelerPlugin submodule (see README)")

    # ---- S0: validate -------------------------------------------------------------
    if not req.nam.is_file():
        raise Refusal(f"NAM not found: {req.nam}")
    nam_info = inspect_file(req.nam)
    if not nam_info.get("valid"):
        raise Refusal(f"NAM is not valid: {nam_info.get('errors')}")
    nam_rate = int(nam_info["nam"]["sample_rate"] or 48000)
    if nam_rate not in (44100, 48000):
        raise Refusal(f"NAM sample rate {nam_rate} is not supported (44.1/48 k only)")
    # a NAM of a different rate is out of the calibrated class unless forced
    table = load_table(req.table, req.rate, req.ds)
    gain_law = table.get("gain_law")

    # ---- resolve --cab auto from the source's *measured* class ---------------------
    # `amp_cab` NAMs become cab-on rigs (the legacy krig shape: a real, swappable cabinet in
    # 0x31/0x41 and the amp record derived subtractively). The class comes from the model's own
    # render (5-10 k / 1-3 k against the gain trend), which is the corpus rule — `gear_type` is
    # only 93 % right. An explicit --cab-preset with auto forces cab-on with that asset.
    cab_auto = None
    if req.cab == "auto":
        cab_auto = {"chosen": None, "class": None}
        if req.record_json is not None:
            # a supplied record is a Direct-Amp artifact: there is no source to split and no
            # reason to render one, so `auto` stays off (and the no-process guarantees hold)
            req = replace(req, cab="off")
            cab_auto.update({"chosen": "off", "class": "n/a (a supplied record is Direct-Amp)"})
        elif req.cab_preset is not None:
            req = replace(req, cab="on")
            cab_auto.update({"chosen": "on", "class": "explicit (--cab-preset)", "explicit": True})
        else:
            paths = render_nam(req.nam, req.di, req.probe, nam_rate, req.rate, work,
               nam_core=nam_core)
            meta = (nam_info.get("nam") or {}).get("metadata") or {}
            cls = cab_class_of(paths["nam_out"], req.rate, meta)
            cab_auto.update(cls)
            # The measured rule alone misclassifies ~7 % (it calls a clean DI amp "cab_in": the
            # owner's `Clean 19 DI` reads -8.3 dB). `gear_type: amp` is a *hard* cab-off: a DI
            # model built cab-on needs a +48 dB record (the boost sub-class). Both signals must
            # agree on cab-in, and a missing label falls back to the measured class.
            gear = str(meta.get("gear_type") or "")
            cab_auto["gear_type"] = gear or None
            if gear == "amp":
                cab_in = False
                cab_auto["why"] = "gear_type: amp (a DI model) overrides the measured class"
            else:
                cab_in = cls.get("class") == "cab_in"
            if cab_in:
                preset = default_cab_preset(req.table, req.ds, asset_root=asset_root)
                if preset is None:
                    req = replace(req, cab="off")
                    cab_auto["chosen"] = "off (no compiled cab asset)"
                    cab_auto["why"] = ("cabinet detected, but the calibrated preset is not "
                                       "available; building a Direct-Amp rig with the cabinet "
                                       "baked into the record")
                else:
                    req = replace(req, cab="on", cab_preset=preset)
                    cab_auto["chosen"] = "on"
                    cab_auto["asset"] = preset.name
            else:
                req = replace(req, cab="off")
                cab_auto["chosen"] = "off"
        print(f"   cab     auto -> {req.cab}  (class {cab_auto.get('class')}"
              + (f", residual {cab_auto.get('residual_db'):+.2f} dB" if cab_auto.get("residual_db") is not None else "")
              + (f"; asset {cab_auto.get('asset')}" if cab_auto.get("asset") else "") + ")")
        if cab_auto.get("why"):
            print(f"note: {cab_auto['why']}")

    # ---- resolve the two defaults: --cell auto / --gain auto -----------------------
    # A good result must not need a manual choice. The clean cell has no calibrated fixed Gain, so
    # it exists only together with the law; the law is compiled on the cab-off / flat-drive /
    # base-`--ds` path only. So `auto` resolves to the law where it applies and to the fixed base
    # Gain where it does not, and the cell follows (clean only under the law).
    law_block = []
    if gain_law is None:
        law_block.append("no compiled gain law")
    if table.get("gain_flat") is None:
        law_block.append("no per-Gain record rows")
    if req.drive != DRIVE_FLAT:
        law_block.append(f"--drive {req.drive} (the law is flat)")
    if gain_law is not None and int(table["ds"]) != int(gain_law.get("ds", DEFAULT_DS)):
        law_block.append(f"--ds {table['ds']} (the law is compiled at {gain_law.get('ds')})")
    if req.record_json is not None:
        law_block.append("--record-json fixes the record")

    # The Gain map needs the per-Gain record rows AT THIS RUNG (a record composed at another rung
    # is a different realisation), a flat drive (where it was measured) and a composed record.
    map_block = []
    if table.get("gain_flat_for_ds") is None:
        map_block.append(f"no p_flat(Gain) rows at --ds {table['ds']}")
    if req.drive != DRIVE_FLAT:
        map_block.append(f"--drive {req.drive}")
    if req.record_json is not None:
        map_block.append("--record-json fixes the record")

    if req.gain == "h3":
        gain_mode = "h3"
    elif req.gain == "flat":
        gain_mode = "flat"
    elif req.gain == "map":
        if map_block:
            raise Refusal(f"--gain map is not applicable here ({'; '.join(map_block)})")
        gain_mode = "map"
    elif req.gain == "compression":
        gain_mode = "compression"
    else:
        # Default `--gain auto` is the compression rule where it can compose (flat drive, no
        # fixed record, no --fixed-gain). Elsewhere — or if a compression build is refused — it
        # falls back to the legacy H3 law / Gain map / fixed-base chain in main().
        legacy_auto = os.environ.get("NAM_GAIN_LEGACY_AUTO") == "1"
        if (not legacy_auto and req.drive == DRIVE_FLAT and req.record_json is None
                and req.fixed_gain is None):
            gain_mode = "compression"
            os.environ["NAM_GAIN_AUTO_COMPRESSION"] = "1"
        elif not law_block:
            gain_mode = "h3"
        elif not map_block:
            gain_mode = "map"
            print(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
                  f"source's Gain map (H3 growth slope -> Gain)")
        else:
            gain_mode = "flat"
            print(f"note: per-NAM Gain law not applicable ({'; '.join(law_block)}); using the "
                  f"fixed base Gain")

    cell_mode = req.cell
    if cell_mode == "auto" and gain_mode not in ("h3", "compression"):
        cell_mode = "high"
        print("note: the clean cell needs the per-NAM Gain law; auto resolves to the high cell")
    if cell_mode == "clean" and gain_mode not in ("h3", "compression"):
        raise Refusal(f"--cell clean needs the per-NAM Gain law (got --gain {req.gain}); the "
                      f"clean cell has no calibrated fixed Gain")

    if req.fixed_gain is not None:
        # The sweep is only meaningful where the fixed Gain is what ships: the law (or the map)
        # picks its own Gain. Refuse rather than silently ignore it.
        if gain_mode in ("h3", "map", "compression"):
            raise Refusal("--fixed-gain pins the *fixed* Gain; the per-NAM law / the Gain map / "
                          "the compression rule chooses it. Pass --gain flat to sweep the fallback")
        if req.record_json is not None:
            raise Refusal("--fixed-gain composes its own record at that Gain; --record-json fixes "
                          "one and is incompatible")

    if gain_mode == "h3":
        # The law's `A(Gain)` was compiled with the fixed cab-off cell, the flat drive bank and
        # the base `--ds`; anything else is a different operating point and is not validated.
        if gain_law is None:
            raise Refusal(f"--gain h3 needs a compiled gain law in {req.table}; the table must be "
                          f"recompiled offline with a gain table")
        if table.get("gain_flat") is None:
            raise Refusal(f"--gain h3 needs the per-Gain record rows (p_flat(Gain)) in "
                          f"{req.table}; the table must be recompiled offline with per-Gain rows")
        if req.record_json is not None:
            raise Refusal("--gain h3 composes its own record at the chosen Gain; "
                          "--record-json fixes one and is incompatible")
        if req.drive != DRIVE_FLAT:
            raise Refusal(f"--gain h3 is compiled with --drive {DRIVE_FLAT} (got {req.drive})")
        if int(table["ds"]) != int(gain_law.get("ds", DEFAULT_DS)):
            have = list(table.get("gain_law_rungs") or [gain_law.get("ds", DEFAULT_DS)])
            raise Refusal(f"--gain h3 is compiled at --ds {', '.join(map(str, have))} "
                          f"(got --ds {table['ds']}); other rungs use the Gain map or the fixed "
                          f"base Gain (--gain auto, map or flat)")
    if gain_mode == "compression":
        if req.drive != DRIVE_FLAT:
            raise Refusal(f"--gain compression is composed with --drive {DRIVE_FLAT} "
                          f"(got {req.drive})")
        if req.record_json is not None:
            raise Refusal("--gain compression composes its own per-Gain record; "
                          "--record-json fixes one and is incompatible")
    off_p_flat = list(table["p_flat_db"])
    cab_row = load_cab_row(req.table, req.rate, req.ds, req.cab, req.cab_preset,
                           asset_root=asset_root)
    # `C = p_flat(cab) - p_flat(cab off)`: the asset's contribution, which composes onto the
    # per-Gain curve (`p_flat(cab, G) = p_flat(G) + C`). Measured to be Gain-independent to
    # 0.5 dB over 0.34-8.6 kHz (four Gains) and `--ds`-independent to
    # 0.009 dB rms (the table's own cab_path offset). None for the Direct-Amp path.
    cab_add = None
    if cab_row is not None:
        cab_add = [round(cab_row["p_flat_db"][k] - off_p_flat[k], 6) for k in range(256)]
    cab_add_fine = None
    if cab_row is not None and isinstance(table.get("cab_response_fine_db"), dict):
        by_asset = table["cab_response_fine_db"].get(
            (cab_row.get("asset") or {}).get("sha256"))
        if isinstance(by_asset, dict):
            resp = by_asset.get(str(req.ds))
            if isinstance(resp, list) and resp:
                cab_add_fine = resp
    if cab_row is not None:
        # The cab-on path is a different realisation with its own flat measurement: the record
        # target, the level rule (fixed 0 dB) and the cabinet switches come from the cab row,
        # while the characteristic/class envelope stays the table's.
        table = dict(table)
        table.update({"p_flat_db": cab_row["p_flat_db"],
                      "reference_record_db": cab_row["reference_record_db"],
                      "level_offset_db": cab_row["level_offset_db"],
                      "shelf_db": cab_row["shelf_db"],
                      "hf_excess_db": cab_row.get("hf_excess_db", table.get("hf_excess_db")),
                      "cabinet": cab_row["cabinet"],
                      "param_units": cab_row.get("param_units") or table["param_units"]})
    drive_entry, drive_row = load_drive_row(req.table, req.rate, req.ds, req.drive,
                                            cab_row)
    if drive_row is not None:
        # `0x11` is a **pre-shaper** stage: its flat measurement has its own record target and
        # its own reference record, taken in the path it will be played in. The class envelope
        # and the cabinet policy stay exactly as they were.
        table = dict(table)
        table.update({"p_flat_db": drive_row["p_flat_db"],
                      "reference_record_db": drive_row["reference_record_db"],
                      "level_offset_db": drive_row["level_offset_db"],
                      "shelf_db": drive_row["shelf_db"],
                      "hf_excess_db": drive_row.get("hf_excess_db", table.get("hf_excess_db"))})
    drive_prov = None
    if drive_entry is not None:
        drive_prov = {
            "id": drive_entry["id"],
            "description": drive_entry.get("description"),
            "recipe": drive_entry.get("recipe"),
            "bins_db_min_max": [round(min(drive_entry["bins_db"][1:]), 3),
                                round(max(drive_entry["bins_db"][1:]), 3)],
            "row": {"id": drive_row["id"], "ds": int(drive_row["ds"]),
                    "kind": drive_row.get("kind"),
                    "asset_sha256": drive_row.get("asset_sha256"),
                    "level_offset_db": float(drive_row["level_offset_db"]),
                    "delivered": drive_row.get("delivered")},
            "stage": "pre-shaper `0x11` (a separate stage from the record)",
            "convention": ("bins encoded with the computed neutral header and the flat DC unit; "
                           "cab-off also writes 0x41 := 0x11 (measured inert)"),
        }
    cab_prov = None
    if cab_row is not None:
        cab_prov = {
            "mode": req.cab,
            "cabinet": cab_row["cabinet"],
            "asset": {"name": cab_row["asset"]["name"],
                      "sha256": cab_row["asset"]["sha256"],
                      "path": cab_row["asset"]["path"],
                      "blocks": cab_row["asset"]["blocks"]},
            "row": {"id": cab_row["id"], "ds": int(cab_row["ds"]),
                    "kind": cab_row.get("kind"),
                    "composed": bool(cab_row.get("composed")),
                    "measured_ds": int(cab_row.get("measured_ds", cab_row["ds"])),
                    "p_flat_row": (cab_row.get("cache") or {}).get("flat_cell"),
                    "split": CAB_SPLIT,
                    "level_offset_db": cab_row["level_offset_db"],
                    "delivered": cab_row.get("delivered"),
                    "hf_excess_db": cab_row.get("hf_excess_db")},
            "banks": {"0x11": "computed", "0x21": "computed",
                      "0x31": "asset", "0x41": "asset"},
            "note": ("0x31/0x41 are the cabinet asset carried verbatim (an IR-like input, "
                     "not a profile bank); 0x41 is the cabinet's companion here, not 0x11"),
        }
    # (existence was checked in the S0 preflight, before anything rendered)
    di_x = m.rd(req.di)
    if len(di_x) < 10 * req.rate:
        raise Refusal(f"DI is {len(di_x) / req.rate:.1f} s; need at least 10 s")
    cinfo = inspect_file(container_path)
    if not cinfo.get("valid"):
        raise Refusal(f"container is not a valid rig: {cinfo.get('errors')}")

    forced = False
    measured: dict = {}
    fixed_sweep: dict | None = None
    guard_reasons: list[str] = []
    guards: dict = {}
    guards_enforced = False          # the record-json path never runs the class envelope
    rail = None
    rail_status = "skipped"
    rail_warning = None
    rail_reasons: list[str] = []
    if req.record_json is not None:
        record = list(json.loads(req.record_json.read_text())["record_db"])
        if len(record) != 256:
            raise Refusal("record-json needs 256 entries")
        guards = guard_values(None, record, table)
        guard_reasons = check_class(None, table, guards)
        print(f"S0 ok  (record from {req.record_json}; S1-S3 skipped)")
        print(f"   record mean shift {guards['record_mean_shift_db']:+.2f} dB  rms distance "
              f"{guards['record_rms_dist_db']:.2f} dB")
        if guard_reasons:
            if not req.force:
                for reason in guard_reasons:
                    print(f"REFUSED: {reason}")
                print("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, guard_reasons, guards,
                              reason="guards", cab=cab_prov, drive=drive_prov)
                return 2
            forced = True
            for reason in guard_reasons:
                print(f"forced past: {reason}")
    else:
        print(f"S0 ok  nam={req.nam.name} rate={req.rate} table={table['cell']} "
              f"ds={table['ds']}"
              + (f" cab={req.cab} asset={cab_row['asset']['name']}" if cab_row else ""))
        # ---- S1: render ----------------------------------------------------------
        paths = render_nam(req.nam, req.di, req.probe, nam_rate, req.rate, work,
               nam_core=nam_core)
        print(f"S1 rendered  NAM {nam_rate}->{req.rate} Hz (soxr 28) -> {paths['nam_out'].name}")
        # ---- rail: does the model's output still respond to its input? -------------
        rail = nsc.check(req.nam, req.di, nam_core=nam_core)
        rail_status = "warning" if rail["railed"] else "ok"
        print(f"   rail    {'RAILED' if rail['railed'] else 'ok'}  delta "
              f"{rail['delta_db']:+.2f} dB  slope {rail['slope_db_per_db']:+.4f} "
              f"(drop {rail['drop_db']:.0f} dB at {rail['level_db']:+.0f} dB reference)")
        if rail["railed"]:
            rail_warning = RAIL_WARNING
            print(f"WARNING: {RAIL_WARNING}")
            print(f"measured: output fell {abs(rail['delta_db']):.2f} dB for a "
                  f"{rail['drop_db']:.0f} dB input cut (slope "
                  f"{rail['slope_db_per_db']:+.3f}); a linear record is not a transfer "
                  f"function of this source.")
            _lo, _hi = int(2 * m.RATE), int(15 * m.RATE)
            _seg = di_x[_lo:_hi] if len(di_x) >= _hi else di_x
            _seg = _seg - _seg.mean()
            _rms = float(np.sqrt(float(np.mean(_seg ** 2)))) or 1e-12
            print(f"          the flag is a threshold on a **drive** axis, not a property of the "
                  f"model: your DI is {20 * math.log10(_rms):+.1f} dBFS rms (2-15 s) with crest "
                  f"{float(np.percentile(np.abs(_seg), 99.9)) / _rms:.2f}, tested at the "
                  f"{rail['level_db']:+.0f} dB reference (the model's output there: rms "
                  f"{rail.get('rms_0_db', float('nan')):+.1f} dBFS, crest "
                  f"{rail.get('crest_0', float('nan')):.2f}). A denser or hotter DI reports "
                  f"railed where a quieter one does not, on the same model (measured: the slope "
                  f"is monotone in the stimulus crest at fixed level, 0.155 -> 0.275 over crest "
                  f"5.82 -> 7.22). Quote the DI with this flag.")
            if req.strict_rail and not req.force:
                print(f"REFUSED (--strict-rail): {RAIL_REFUSAL}")
                print("pass --force to convert anyway (the result will not be trustworthy).")
                write_refusal(out, json_path, prov_path, req, rail, [RAIL_REFUSAL],
                              reason="railed source", cab=cab_prov, drive=drive_prov)
                return 2
            if req.strict_rail:
                rail_reasons.append(RAIL_REFUSAL)
                forced = True
                print(f"forced past: {RAIL_REFUSAL}")
            else:
                print("continuing: railing is a warning (pass --strict-rail to refuse)")
        # ---- S2: measure ---------------------------------------------------------
        h_nam = measure_nam(paths["nam_out"], req.di)
        p_nam = measure_nam_power(paths["nam_out"])
        fine_spec = table.get("fine")
        p_nam_fine = (measure_nam_fine_power(paths["nam_out"], fine_spec)
                      if isinstance(fine_spec, dict) else None)
        print(f"S2 measured  {sum(1 for v in h_nam if v is not None)} H1 bins; band power "
              f"(record target) {min(p_nam[1:]):+.1f}..{max(p_nam[1:]):+.1f} dB")
        # ---- S3: compose (band power, no per-model correction) -------------------
        guards_enforced = True
        _LAW_ACTIVE["active"] = gain_mode == "h3"
        p_flat_fine_target = None
        if gain_mode == "compression":
            # One source-only Gain curve: Gain = f(220 Hz stepped-swell compression knee).
            # The cell is still chosen by the physical cell rule (existing H3 gate/cascade), then
            # the record is composed at the compression Gain in that cell.
            cg_gate = (gain_law or {}).get("class_gate") or {}
            cc = (table.get("clean_ds") or {}).get(str(req.clean_ds)) \
                if getattr(req, "clean_ds", None) is not None else table.get("clean_cell")
            if cc is None and getattr(req, "clean_ds", None) is not None:
                raise Refusal(f"no clean cell compiled at --clean-ds {req.clean_ds}")
            cell = cell_mode
            h3_play = h3_target = None
            if cell == "auto":
                try:
                    h3_target = measure_h3_target(req.nam, nam_rate, work, nam_core=nam_core)
                    play = (measure_h3_target(req.nam, nam_rate, work, float(cg_gate["level_dbfs"]),
                          nam_core=nam_core)
                            if cg_gate else {"h3_dbc": None})
                    h3_play = play["h3_dbc"]
                except Refusal:
                    pass
                if cg_gate and h3_play is not None and h3_play >= float(cg_gate["threshold_dbc"]):
                    order = ["high", "clean"]
                else:
                    order = ["clean", "high"]
                chosen = None
                for cand in order:
                    try:
                        if cand == "clean":
                            if cc is None or h3_play is None:
                                raise Refusal("no clean cell / playing H3")
                            p0 = choose_gain_play(cc, p_nam, h3_play, req.rate, cab_add=cab_add)
                            if p0.get("clamped_at") == "max":
                                raise Refusal("clean clamps at max")
                        else:
                            if gain_law is None or table.get("gain_flat") is None:
                                raise Refusal("no high-cell law for cell selection")
                            if h3_target is None or h3_target.get("h3_dbc") is None:
                                raise Refusal("no H3 target")
                            p0 = choose_gain(gain_law, table["gain_flat"], h3_target["h3_dbc"],
                                             p_nam, table, req.rate, cab_add=cab_add,
                                             clamp_out_of_range=True)
                            if p0["row"].get("clamped_at"):
                                raise Refusal("high law clamps")
                        chosen = cand
                        break
                    except Refusal:
                        continue
                cell = chosen or "high"
                print(f"   cell    auto -> {cell}  (compression Gain; H3"
                      + (f"@{float(cg_gate['level_dbfs']):+.0f} {h3_play:+.2f} dBc)" if cg_gate and h3_play is not None else " unavailable)"))
            swell = measure_swell_knee(req.nam, nam_rate, work, nam_core=nam_core)
            raw_gain = gain_from_compression(swell["knee_dbfs"])
            new_cell, switch_why = compression_cell_for_auto(
                cell, cell_mode, raw_gain, cc, swell.get("knee_dbfs"),
                swell.get("compression_at_30_db"), table)
            if new_cell != cell:
                print(f"   cell    clean Gain {raw_gain} clamps at {int(cc['gain_max'])} "
                      f"(H3@-30 {h3_play if h3_play is None else round(h3_play, 2)} dBc, "
                      f"comp@-30 {swell.get('compression_at_30_db')} dB; {switch_why}) "
                      f"-> switching to high cell")
                os.environ["NAM_COMPRESSION_SWITCHED"] = "1"
                cell = new_cell
            if cell == "clean":
                if cc is None:
                    raise Refusal("--gain compression --cell clean needs a compiled clean cell")
                comp = compose_cell_gain(p_nam, table, "clean", cc, raw_gain, cab_add)
                record = comp["record"]
                p_flat_fine_target = comp.get("p_flat_fine_db")
                table = dict(table)
                table["param_units"] = cc["param_units"]
                table["cabinet"] = cc["cabinet"]
                table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
                table["shelf_db"] = float(cc.get("shelf_db", 0.0))
                table["p_flat_db"] = comp["p_flat_db"]
                guards_enforced = False
            else:
                comp = compose_cell_gain(p_nam, table, "high", None, raw_gain, cab_add)
                record = comp["record"]
                p_flat_fine_target = comp.get("p_flat_fine_db")
                table = dict(table)
                table["p_flat_db"] = comp["p_flat_db"]
                table["reference_record_db"] = comp["reference_record_db"]
            gain_prov = {
                "mode": "compression", "cell": comp["cell"],
                "value": comp["gain"], "raw_gain": raw_gain,
                "record_gain": comp["gain"], "record_policy": "per_gain_compression",
                "requested_gain": comp.get("requested_gain", raw_gain),
                "clamped_at": comp.get("clamped_at"),
                "clean_ds": getattr(req, "clean_ds", None),
                "h3_playing_level": h3_play,
                "compression": {
                    "metric": "220 Hz stepped-swell compression knee (input where dL_fund/dL_in = 0.5)",
                    "knee_dbfs": swell["knee_dbfs"],
                    "small_signal_gain_db": swell["small_signal_gain_db"],
                    "compression_at_30_db": swell.get("compression_at_30_db"),
                    "levels_dbfs": swell["levels_dbfs"], "step_db": swell["step_db"],
                    "formula": {"slope": COMPRESSION_GAIN_SLOPE, "intercept": COMPRESSION_GAIN_INTERCEPT,
                                "y": 0.0 if swell["knee_dbfs"] is None else -swell["knee_dbfs"]}},
                "p_flat_row": comp.get("p_flat_row"),
                "why": ("single source-only rule: Gain = f(220 Hz stepped-swell compression knee); "
                        "one straight-line curve over the whole clean/high Gain range"),
            }
            print(f"S3 compression gain  knee {swell['knee_dbfs']} dBFS  ->  Gain {raw_gain}"
                  + ("  (clamped to %d)" % comp["gain"] if comp.get("clamped_at") else "")
                  + f"  cell {comp['cell']}  (small-signal gain {swell['small_signal_gain_db']} dB)")
        elif gain_mode == "h3":
            # The record is per-Gain: it is derived **at the Gain the law picks**
            # (`R(G) = p_nam - p_flat(G)`), which is what removes the fixed record's FR cost.
            cg = gain_law.get("class_gate") or {}
            cc = (table.get("clean_ds") or {}).get(str(req.clean_ds)) \
                if getattr(req, "clean_ds", None) is not None else table.get("clean_cell")
            if cc is None and getattr(req, "clean_ds", None) is not None:
                raise Refusal(f"no clean cell compiled at --clean-ds {req.clean_ds}; the table has "
                              f"{sorted((table.get('clean_ds') or {}), reverse=True)}")
            h3_target = measure_h3_target(req.nam, nam_rate, work, nam_core=nam_core)
            if h3_target["h3_dbc"] is None:
                raise Refusal("the H3 target is unmeasurable (no fundamental in the tone render)")
            play = (measure_h3_target(req.nam, nam_rate, work, float(cg["level_dbfs"]),
                      nam_core=nam_core)
                    if cg else {"h3_dbc": None})
            h3_play = play["h3_dbc"]
            if req.h3_offset_db:
                # a development shift of the drive target: negative = less drive in the same cell
                h3_target = dict(h3_target)
                h3_target["h3_dbc"] = round(float(h3_target["h3_dbc"]) + req.h3_offset_db, 3)
                if h3_play is not None and cell_mode != "high":
                    h3_play = round(float(h3_play) + req.h3_offset_db, 3)
            cell = cell_mode
            plan = None
            if cell == "auto":
                # The cell is a **cascade, not a threshold**: try the natural cell for the source's
                # playing-level H3 first, and fall through to the other only when that cell's law
                # **cannot resolve** the source (its target is outside the compiled A range). A
                # threshold alone sent a source whose small-signal H3 is below the high cell's floor
                # (but whose playing-level H3 is hot) to the high cell's *fallback* — measured
                # as "too much gain".
                if cg and h3_play is not None and h3_play >= float(cg["threshold_dbc"]):
                    order = ["high", "clean"]
                else:
                    order = ["clean", "high"]
                why = None
                for cand in order:
                    try:
                        if cand == "clean":
                            if cc is None:
                                raise Refusal("no clean cell compiled")
                            plan = choose_gain_play(cc, p_nam, h3_play, req.rate,
                                                    cab_add=cab_add)
                            if plan.get("clamped_at") == "max":
                                # A clamp is not a solution: the source is beyond what this cell
                                # reaches at the playing level. Measured: both clamped
                                # sources were preferred in the **fixed** build.
                                why = (f"clean cell: clamps at its max Gain ({plan['gain']}) — the "
                                       f"source is out of its reach")
                                plan = None
                                continue
                        else:
                            plan = choose_gain(gain_law, table["gain_flat"],
                                               h3_target["h3_dbc"], p_nam, table, req.rate,
                                               cab_add=cab_add,
                                               clamp_out_of_range=(req.gain == "auto"))
                            if plan["row"].get("clamped_at"):
                                # A high-cell clamp is *unresolved*, not an answer: the source is
                                # outside the compiled A range, so this cell's floor is arbitrarily
                                # far from it (the VOX AC30 case: 71 dB). Fall through to the clean
                                # cell, which has the playing-level law and can resolve it. A clamp
                                # is only a *solution* when the clean cell is the one at its floor,
                                # where the shortfall is the source being cleaner than the cell.
                                why = (f"high cell: its law clamps at the floor ({plan['row']['gain']}), "
                                       f"{abs(plan['row'].get('shortfall_dbc') or 0):.1f} dB short — "
                                       f"the source is outside the compiled A range")
                                plan = None
                                continue
                        cell = cand
                        break
                    except Refusal as exc:
                        why = f"{cand} cell: {exc}"
                if plan is None:
                    raise Refusal(f"--cell auto: neither cell's Gain law resolves this source "
                                  f"({why})")
                # the playing-level H3 and the class gate are both optional: a table without a
                # compiled gate, or a source whose fundamental is unmeasurable at that level,
                # still resolves a cell — say so instead of crashing on None.
                if cg and h3_play is not None:
                    print(f"   cell    auto -> {cell}  (H3@"
                          f"{float(cg['level_dbfs']):+.0f} {h3_play:+.2f} dBc"
                          + ("; the other cell's law refuses)" if cell != order[0] else ")"))
                else:
                    print(f"   cell    auto -> {cell}  (playing-level H3 unavailable"
                          + ("; the other cell's law refuses)" if cell != order[0] else ")"))
            if cell == "clean":
                if cc is None:
                    raise Refusal("--cell clean needs a compiled clean cell in the table; "
                                  "the table must be recompiled offline with one")
                if plan is None:
                    plan = choose_gain_play(cc, p_nam, h3_play, req.rate,
                                            cab_add=cab_add)
                record = plan["record"]
                table = dict(table)
                table["param_units"] = cc["param_units"]
                table["cabinet"] = cc["cabinet"]
                table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
                table["shelf_db"] = float(cc.get("shelf_db", 0.0))
                table["p_flat_db"] = plan["p_flat_db"]
                guards_enforced = False          # the clean cell is uncalibrated for the envelope
                gain_prov = {
                    "mode": "h3", "cell": "clean",
                    "clean_ds": getattr(req, "clean_ds", None),
                    "value": plan["gain"], "record_gain": plan["gain"],
                    "record_policy": "per_gain",
                    "law": {"kind": "playing-level", "variable": "A_30_dbc",
                            "level_dbfs": float(cc["level_dbfs"]),
                            "interpolation": ("continuous: A_30 and p_flat interpolated linearly "
                                              "between compiled rows, target solved and Gain "
                                              "rounded to the stored integer"),
                            "gain_range": [cc["gain_min"], cc["gain_max"]],
                            "floor_dbc": float(cc["h3_playing_floor_dbc"])},
                    "p_flat_row": plan["p_flat_row"],
                    "h3_playing_level": h3_play,
                    "offset_db": plan["offset_db"],
                    "A_30_db": plan["A_30_db"],
                    "predicted_delivered_dbc": plan["predicted_delivered_dbc"],
                    "predicted_residual_dbc": plan["residual_dbc"],
                    "clamped_at": plan.get("clamped_at"),
                    "below_floor_dbc": plan.get("below_floor_dbc"),
                    "class_ok": None, "class_gate": "bypassed (clean cell)",
                }
                if plan.get("clamped_at"):
                    how = ("cleaner than the cell's floor" if plan["clamped_at"] == "min"
                           else "beyond what this cell reaches at the playing level")
                    extra = (f", {plan['below_floor_dbc']:+.2f} dB below the floor"
                             if plan.get("below_floor_dbc") is not None else "")
                    print(f"note: the clean cell clamps at its {plan['clamped_at']} Gain "
                          f"({plan['gain']}) — the source is {how}{extra}; the build is the "
                          f"closest this cell can do")
                print(f"S3b clean cell  Gain {plan['gain']}  (H3@"
                      f"{float(cc['level_dbfs']):+.0f} {h3_play:+.2f} dBc, A_30 "
                      f"{plan['A_30_db']:+.2f}, predicted {plan['predicted_delivered_dbc']:+.2f}, "
                      f"law residual {plan['residual_dbc']:+.2f} dB)")
            else:
                # ---- the high cell: the clean-source (class) gate on the playing level --------
                h3_play_gate, class_margin = h3_play, None
                if cg and h3_play is not None:
                    rail_h3 = float(cg["rail_flat_dbc"])
                    class_margin = h3_play - rail_h3
                if plan is None:
                    plan = choose_gain(gain_law, table["gain_flat"], h3_target["h3_dbc"], p_nam,
                                       table, req.rate, cab_add=cab_add,
                                       clamp_out_of_range=(req.gain == "auto"))
                if cg and h3_play is not None and h3_play < float(cg["threshold_dbc"]):
                    reason = (
                        f"this source is too clean for --gain h3 in the high-gain cell: its H3 at "
                        f"{float(cg['level_dbfs']):+.0f} dBFS is {h3_play:+.2f} dBc, i.e. "
                        f"{h3_play - float(cg['threshold_dbc']):+.2f} dB below the class threshold "
                        f"{float(cg['threshold_dbc']):+.1f} dBc — the high cell is railed there, so "
                        f"the law only matches the small signal. "
                        f"`--cell clean` or `--cell auto` uses the clean cell instead")
                    gp = {"mode": "h3", "cell": "high", "value": plan["row"]["gain"],
                          "record_gain": plan["record_gain"],
                          "h3_playing_level": h3_play,
                          "rail_margin_db": round(class_margin, 3),
                          "class_gate": {k: cg.get(k) for k in
                                         ("variable", "hz", "level_dbfs", "threshold_dbc")},
                          "refused_reason": reason}
                    if req.gain == "auto":
                        # a *default* must not refuse: let main() retry with the fixed Gain
                        raise Refusal(f"the high cell's class gate rejects this source ({reason})")
                    print(f"REFUSED (--gain h3, class gate): {reason}")
                    write_refusal(out, json_path, prov_path, req, rail, [reason],
                                  measured=measured, reason="class gate (--gain h3)",
                                  cab=cab_prov, drive=drive_prov, extra={"gain": gp})
                    return 2
                record = plan["record"]
                table = dict(table)
                table["p_flat_db"] = plan["p_flat_db"]
                table["reference_record_db"] = plan["reference_record_db"]
                gain_prov = {
                    "mode": "h3", "cell": "high",
                    "value": plan["row"]["gain"],
                    "record_gain": plan["record_gain"],
                    "record_policy": "per_gain",
                    "law": {"schema": gain_law.get("schema"), "source": gain_law.get("source"),
                            "reference": gain_law.get("reference"),
                            "shipped": gain_law.get("shipped"),
                            "interpolation": gain_law.get("interpolation"),
                            "extrapolation": gain_law.get("extrapolation"),
                            "gate_knee_pass": (gain_law.get("gate") or {}).get("knee_pass"),
                            "gate_low_gain_pass": (gain_law.get("gate") or {}).get("low_gain_pass"),
                            "scatter_dbc": gain_law.get("scatter_dbc")},
                    "row": plan["row"],
                    "p_flat_row": plan["p_flat_row"],
                    "iteration": {"steps": plan["steps"], "path": plan["iteration"]},
                    "h3_target_dbc": h3_target["h3_dbc"],
                    "h3_target": h3_target,
                    "offset_db": round(plan["offset_db"], 3),
                    "target_minus_offset_db": round(h3_target["h3_dbc"] - plan["offset_db"], 3),
                    "predicted_residual_dbc": plan["row"]["predicted_residual_dbc"],
                    "reference_level": {"hz": GAIN_REF_HZ, "level_dbfs": GAIN_REF_LEVEL_DBFS},
                    "default_value": int(table["params"]["1280:4"]),
                    "h3_playing_level": h3_play,
                    "clamped_at": plan["row"].get("clamped_at"),
                    "shortfall_dbc": plan["row"].get("shortfall_dbc"),
                    "rail_margin_db": (None if class_margin is None else round(class_margin, 3)),
                    "class_gate": ({k: cg.get(k) for k in ("variable", "hz", "level_dbfs",
                                                           "threshold_dbc")}
                                   if cg else None),
                    "class_ok": True,
                }
                gate_note = (f", H3@{float(cg['level_dbfs']):+.0f} {h3_play:+.2f} vs "
                             f"{float(cg['threshold_dbc']):+.1f} gate"
                             if cg and h3_play is not None else "")
                if plan["row"].get("clamped_at"):
                    print(f"note: the high cell's law clamps at its {plan['row']['clamped_at']} "
                          f"Gain ({plan['row']['gain']}) — the source's H3 target is "
                          f"{abs(plan['row'].get('shortfall_dbc') or 0):.1f} dB outside the "
                          f"compiled A range; the build is the closest this cell can do")
                print(f"S3b gain law  H3 target {h3_target['h3_dbc']:+.2f} dBc "
                      f"({GAIN_REF_HZ:.1f} Hz @ {GAIN_REF_LEVEL_DBFS:+.0f} dBFS)  record at Gain "
                      f"{plan['record_gain']}  offset {plan['offset_db']:+.2f} dB  -> Gain "
                      f"{plan['row']['gain']} ({plan['steps']} fixed-point steps; A "
                      f"{plan['row']['A_db']:+.2f}, spread {plan['row']['spread_db']:.2f} dBc"
                      + gate_note + ")")
        else:
            if req.fixed_gain is not None:
                sweep = compose_fixed_gain(p_nam, table, int(req.fixed_gain), cab_add)
                table = dict(table)
                table["p_flat_db"] = sweep["p_flat_db"]
                table["reference_record_db"] = sweep["reference_record_db"]
                record = sweep["record"]
                fixed_sweep = {k: v for k, v in sweep.items()
                               if k not in ("record", "p_flat_db", "reference_record_db")}
                fixed_sweep["gain"] = int(req.fixed_gain)
                print(f"S3 fixed Gain {sweep['base_gain']} -> {int(req.fixed_gain)}  (per-Gain "
                      f"record, p_flat row {sweep['p_flat_row']['between']}"
                      + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
            elif gain_mode == "map":
                # The single Gain rule: one continuous map from the source's own H3 growth slope.
                slope_measure = measure_h3_growth(req.nam, nam_rate, work, nam_core=nam_core)
                map_slope = slope_measure["slope_db_per_db"]
                if map_slope is None:
                    raise Refusal("the H3 growth slope is unmeasurable (no fundamental in the "
                                  "220 Hz tone render); --gain flat uses the fixed base Gain")
                map_gain = gain_from_slope(map_slope)
                sweep = compose_fixed_gain(p_nam, table, map_gain, cab_add)
                table = dict(table)
                table["p_flat_db"] = sweep["p_flat_db"]
                table["reference_record_db"] = sweep["reference_record_db"]
                record = sweep["record"]
                fixed_sweep = {k: v for k, v in sweep.items()
                               if k not in ("record", "p_flat_db", "reference_record_db")}
                fixed_sweep["gain"] = map_gain
                fixed_sweep["gain_map"] = {"slope_db_per_db": map_slope,
                                           "h3_dbc": slope_measure["h3_dbc"],
                                           "hz": slope_measure["hz"],
                                           "levels_dbfs": slope_measure["levels_dbfs"]}
                print(f"S3 gain map  H3 slope {map_slope:+.3f} dB/dB (-40..-12 dBFS @ "
                      f"{GAIN_MAP_HZ:g} Hz)  ->  Gain {map_gain}  (per-Gain record, p_flat row "
                      f"{sweep['p_flat_row']['between']}"
                      + (f"; clamped at {sweep['clamped_at']}" if sweep["clamped_at"] else "") + ")")
            else:
                record = compose_record(p_nam, table)
        _LAW_ACTIVE["active"] = False
        if (gain_mode == "compression" and req.record_fit
                and isinstance(fine_spec, dict)
                and p_nam_fine is not None and p_flat_fine_target is not None
                and req.record_eq_json is None
                and req.record_json is None):
            centres = fine_spec.get("centres_hz") or []
            pf = list(p_flat_fine_target)
            if cab_row is not None:
                if (cab_add_fine is not None and len(cab_add_fine) == len(pf)):
                    pf = [a + b for a, b in zip(pf, cab_add_fine)]
                else:
                    pf = None
            if (pf is not None and len(centres) == len(pf) == len(p_nam_fine)
                    and abs(float(table.get("shelf_db", 0.0))) <= 1e-9):
                level = float(table.get("level_offset_db", 0.0))
                target_fine = [p_nam_fine[i] - pf[i] + level for i in range(len(centres))]
                # The reference DI carries little energy below ~86 Hz, so pure power weighting
                # lets the fit trade the sub-first-bin band (60-86 Hz) away to fit 100-160 Hz.
                # A +10 dB weight floor for bands below 90 Hz keeps that band's residual near
                # the old point-sampled record's while retaining most of the 86-8000 gain.
                fit_weights = [v + RECORD_FIT_LOW_BOOST_DB if c < RECORD_FIT_LOW_HZ else v
                               for v, c in zip(p_nam_fine, centres)]
                rec2, info = rf.refine_record(
                    record, target_fine, fit_weights, centres,
                    int(fine_spec.get("rate", req.rate)),
                    fine_spec.get("bin1_response_db"))
                record_fine = info
                if info.get("applied"):
                    record = rec2
                    print(f"   record fine  {info['n_bands']} bands 86-8000 Hz: predicted residual "
                          f"{info['fit_rms_before_db']:.2f} -> {info['fit_rms_after_db']:.2f} dB; "
                          f"record change rms {info['rms_change_db']:.2f} dB "
                          f"(max {info['max_change_db']:.2f})")
        if req.record_eq_json is not None:
            try:
                spec = json.loads(Path(req.record_eq_json).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise Refusal(f"--record-eq-json: cannot read {req.record_eq_json} ({exc})")
            record, record_eq = apply_record_eq(record, spec, req.rate)
            record_eq["path"] = str(req.record_eq_json)
            print(f"note: --record-eq-json applied ({record_eq['points']} points, "
                  f"{record_eq['min_db']:+.2f}..{record_eq['max_db']:+.2f} dB, mean removed "
                  f"{record_eq['mean_removed_db']:+.2f})")
        print(f"S3 composed  bin0=0  min {min(record[1:]):+.2f}  max {max(record[1:]):+.2f} dB "
              f"(band power, offset {float(table['level_offset_db']):+.1f}, shelf "
              f"{float(table.get('shelf_db', 0.0)):+.2f}, "
              + (f"cabinet {req.cab}: {CAB_SPLIT}" if cab_row else "cabinet off") + ")")
        # ---- guards: characteristic coverage + composed record + class ------------
        measured = nam_metrics(paths["nam_out"], paths["probe_out"], nam_rate, table)
        guards = guard_values(h_nam, record, table)
        guard_reasons = check_class(measured, table, guards) if guards_enforced else []
        if not guards_enforced:
            guards["enforced"] = False
            guards["note"] = ("reported only: the clean cell is not calibrated for the high cell's "
                              "characteristic/composed-record envelope")
        lim = table["guards"]
        print(f"   guards  d {guards['model_d_db']:+.2f} dB (limit "
              f"{float(lim['model_transfer_d_max_db']):.1f})  mean "
              f"{guards['record_mean_shift_db']:+.2f} dB (limit "
              f"+-{float(lim['record_mean_shift_max_db']):.1f})  rms "
              f"{guards['record_rms_dist_db']:.2f} dB (limit "
              f"{float(lim['record_rms_dist_max_db']):.1f})")
        print(f"   class   ss_gain {measured['ss_gain_db']:+.2f} dB  crest {measured['crest']:.3f}  "
              f"decay {measured['decay_2_8k_dbs']:.1f} dB/s (n={measured['decay_n']})")
        # The characteristic envelope is a **warning by default**: it measures the
        # distance from the Mesa-1 calibration, and the listening test found 7 of 10 refused sources
        # rated 7-9 with 0 false accepts. Refusal is opt-in.
        if guard_reasons:
            if req.strict_envelope and not req.force:
                for reason in guard_reasons:
                    print(f"REFUSED: {reason}")
                print("this source is outside the calibrated characteristic envelope/class; "
                      "pass --force to convert anyway, or drop --strict-envelope for a warning.")
                write_refusal(out, json_path, prov_path, req, rail, guard_reasons, guards,
                              measured, reason="guards", cab=cab_prov, drive=drive_prov)
                return 2
            guards["policy"] = "force" if req.force else "warn"
            guards["envelope_warning"] = not req.force
            if req.force:
                forced = True
                for reason in guard_reasons:
                    print(f"forced past: {reason}")
            else:
                for reason in guard_reasons:
                    print(f"WARNING: {reason}")
                print("continuing: this source is outside the calibrated characteristic envelope "
                      "(a warning, not a refusal) — pass --strict-envelope to refuse, --force to "
                      "silence")
        else:
            guards["policy"] = "ok" if not guard_reasons else guards.get("policy")
        print("   guards satisfied" + ("  [FORCED: values above were overridden]" if forced else ""))

    # ---- the per-NAM Gain law (opt-in; `--gain h3`) / the Gain map --------------------
    if gain_mode == "h3":
        gain_override = gain_prov["value"]
    elif gain_mode == "compression":
        gain_override = gain_prov["value"]
    elif gain_mode == "map":
        gain_override = map_gain
        gain_prov = {"mode": "map", "value": map_gain, "cell": "high",
                     "record_policy": "per_gain_map", "requested": req.gain,
                     "h3_slope_db_per_db": map_slope,
                     "h3_growth_dbc": slope_measure["h3_dbc"],
                     "hz": GAIN_MAP_HZ, "levels_dbfs": list(GAIN_MAP_LEVELS),
                     "fallback_reason": (os.environ.get("NAM_GAIN_FALLBACK_REASON")
                                         or (("; ".join(law_block) or None)
                                             if req.gain == "auto" else None)),
                     "why": ("the single Gain map: Gain = f(the source's H3 growth slope), a "
                             "continuous source-only rule ear-confirmed on far and shoulder pairs")}
    else:
        fixed_value = (int(req.fixed_gain) if req.fixed_gain is not None
                       else int(table["params"]["1280:4"]))
        gain_override = fixed_value if req.fixed_gain is not None else None
        gain_prov = {"mode": "fixed", "value": fixed_value,
                     "cell": "high",
                     "record_policy": ("per_gain_fixed" if req.fixed_gain is not None
                                       else "base_cell"),
                     "requested": req.gain,
                     "fallback_reason": (os.environ.get("NAM_GAIN_FALLBACK_REASON")
                                         or ("; ".join(law_block) if law_block else None)),
                     "why": ("the compiled base cell's Gain; `--gain h3` forces the per-NAM law, "
                             "`--gain auto` (default) uses it where it applies")}

    # ---- record fit: shift a record that is outside the bank's window -------------------
    record_offset = {"applied": False, "shift_db": 0.0, "volume_units": 0, "before_max_db": None}
    if record:
        rmax = max(record[1:])
        record_offset["before_max_db"] = round(rmax, 3)
        record_offset["before_mean_db"] = round(sum(record[1:]) / len(record[1:]), 3)
        record_offset["before_min_db"] = round(min(record[1:]), 3)
        if rmax > RECORD_CEILING_DB:
            shift = rmax - RECORD_CEILING_DB
            record_offset["shift_db"] = round(shift, 3)
            if not req.strict_record:
                record = [record[0]] + [round(v - shift, 6) for v in record[1:]]
                units = int(round(shift * VOLUME_UNITS_PER_DB))
                pu = {k: list(v) for k, v in table["param_units"].items()}
                key = next((k for k in pu if str(k) == "1280"), None)   # the table keys are strings
                if key is None or len(pu[key]) <= 3:
                    # shifting the record down without adding the same dB back to Volume would
                    # silently deliver a quieter rig than the source — refuse, never approximate.
                    raise Refusal("the composed record needs a level shift but this table cell "
                                  "carries no writable Volume field (1280, index 3); refusing to "
                                  "shift the level without compensating it — recompile the table")
                pu[key][3] = int(max(0, min(16383, pu[key][3] + units)))
                table = dict(table)
                table["param_units"] = pu
                record_offset.update({"applied": True, "volume_units": units})
                print(f"note: the composed record maxes at {rmax:+.1f} dB (window {RECORD_CEILING_DB:+.0f}); "
                      f"shifted it by {shift:.1f} dB and added {units} units to Volume "
                      f"({pu[key][3]}) — automatic record fit. If the source is "
                      f"hot the delivered peak can reach full scale; check the render")
                print("warning: a record this far above the window is the **boost sub-class** — on the "
                      "99-source corpus it held 14 of its 17 far builds (82 % recall, 9 % false flags there), "
                      "but it does not fire on railed high-cell sources, which are far the other way. "
                      "The fit recovers buildability, not the drive")
            else:
                print(f"note: the composed record maxes at {rmax:+.1f} dB (window "
                      f"{RECORD_CEILING_DB:+.0f}); --strict-record given, so it will not be fitted "
                      f"(the build will refuse)")

    # The far-build score: fitted on 758 conversions, leave-one-out AUC 0.929. Advice only (the label is
    # the listening distance, which over-calls ~24 % of the sources the ear finds usable).
    far = fs.advice({"fit": record_offset.get("shift_db") or 0.0,
                     "r_mean": record_offset.get("before_mean_db"),
                     "rail_slope": (rail or {}).get("slope_db_per_db"),
                     "residual": (gain_prov or {}).get("predicted_residual_dbc"),
                     "crest": measured.get("crest"),
                     "model_d": guards.get("model_d_db")})
    if cab_row is not None and far.get("score") is not None:
        # The score was fitted on **cab-off** conversions (2026-12-10). In the cab-on path its
        # record features shift by the asset's own contribution and it saturates (2026-12-13: 158
        # of 220 applications scored 0.70-1.00), so report the number but do not advise on it.
        far = suppress_far_advice(far)

    # ---- S3d: `--hot-clean` — the clean cell's far fix, gated on the score ---------------------
    if hot_clean_applies(req, gain_prov, table, far):
        err = hot_row_drive_error(table, (gain_prov or {}).get("h3_playing_level"))
        mode = ("fitted" if err is not None and abs(err) > HOT_DRIVE_ERR_DB else "hot")
        raise HotCleanSwitch(far["score"], req.hot_clean_cut, mode=mode, drive_error_db=err)

    if req.volume_db:
        # a level-only trim on the *cell's* Volume, after the cell (and any clean block) is resolved
        pu = dict(table["param_units"])
        amp = list(pu["1280"])
        amp[3] = max(0, min(16383, int(round(amp[3] + VOLUME_UNITS_PER_DB * req.volume_db))))
        pu["1280"] = amp
        table = dict(table, param_units=pu)

    # ---- S4: build -----------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    report = build_rig(record, table, container_path, build_path, cab_row=cab_row,
                       gate=(req.gate if req.gate is not None else DEFAULT_GATE),
                       drive=drive_entry, gain_override=gain_override)
    print(f"S4 built   {out}  ({report['output']['bytes']} B, "
          f"{report['params']['edits']} parameter writes)")
    # ---- S5: verify ----------------------------------------------------------------
    try:
        checks = verify(build_path, record, table, report, cab_row=cab_row, drive=drive_entry)
    except Refusal as exc:
        build_path.unlink(missing_ok=True)       # a refused build must not leave a stale rig behind
        write_refusal(out, json_path, prov_path, req, rail, [str(exc)], guards or None,
                      measured or None, reason="verification", cab=cab_prov, drive=drive_prov)
        if "cannot be represented" in str(exc):
            register_open_case(req, nam_info, record, gain_prov, str(exc))
            print(f"open case: registered {req.nam.name} in {OPEN_REGISTER.name} "
                  f"(a source the bank cannot represent is a task, not a lost item)")
        raise
    # ---- metadata: fill the template's string slots from the NAM -------------------------------
    source_meta, meta_written = {}, {}
    if not req.no_metadata:
        try:
            source_meta = (json.loads(req.nam.read_text()).get("metadata") or {})
        except (OSError, json.JSONDecodeError):
            source_meta = {}
        meta_written = nam_strings(
            source_meta, req.nam, table, req.rate,
            cab_asset=(cab_prov["asset"]["name"] if cab_prov else None))
    instrument = req.instrument or ("guitar" if container_generated else None)
    if meta_written or instrument:
        try:
            km.set_strings(build_path, meta_written, instrument=instrument)
            checks = verify(build_path, record, table, report, cab_row=cab_row, drive=drive_entry)
            report["output"]["sha256"] = sha256_file(build_path)
            report["output"]["bytes"] = build_path.stat().st_size
            print(f"   metadata {len(meta_written)} strings (instrument={instrument or 'preserved'}; "
                  f"file bytes now {report['output']['bytes']})")
        except (ValueError, OSError) as exc:
            build_path.unlink(missing_ok=True)
            raise Refusal(f"could not write the rig metadata: {exc}") from exc
        except Refusal as exc:
            build_path.unlink(missing_ok=True)   # a post-metadata structural failure must not leave a rig
            write_refusal(out, json_path, prov_path, req, rail, [str(exc)], guards or None,
                          measured or None, reason="verification", cab=cab_prov, drive=drive_prov)
            raise
    print(f"S5 verified  read-back worst {checks['worst_bin_rms_db']:.4f} dB rms; "
          f"structure valid, warnings empty")
    try:
        os.replace(build_path, out)       # atomic: the destination changes only once it verifies
    except OSError as exc:
        build_path.unlink(missing_ok=True)
        raise Refusal(f"could not move the verified rig into place ({out}): {exc}") from exc
    if far.get("far_advised"):
        print(f"note: far-build score {far['score']:.2f} (cut {far['cut']:.2f}) — this conversion is "
              f"likely to land further from the source than the default build. The score is fitted on "
              f"758 conversions (AUC {far['auc']:.2f} leave-one-out), not ear-validated, and it is "
              f"advice, not a refusal")
    elif far.get("score") is None and guards_enforced and any(
            "record mean shift" in r for r in guard_reasons):
        # the far score needs the Gain law's residual; a fixed-Gain build of an extreme record gets
        # no score. Say the class out loud — the ear rated one of these (a bass amp, record mean
        # -20 dB) **1/10** while the report only carried the generic envelope warnings.
        print(f"warning: this is the **far class** — the record is "
              f"{float(guards['record_mean_shift_db']):+.1f} dB from the flat response, outside the "
              f"±4 dB the conversion is calibrated on. On the corpus the class is caught by the far "
              f"score (84 %) and the ear rates it much lower (the one ear-rated fixed-Gain case: "
              f"1/10)")

    provenance = {
        "tool": "nam_to_krig",
        "schema": "nam-krig-build/2",
        "table": {"path": str(req.table), "cell": table["cell"],
                  "ds": int(table["ds"]), "sha256": sha256_file(req.table)},
        "nam": ({"path": str(req.nam), "sha256": sha256_file(req.nam)} if req.nam.is_file() else None),
        "di": {"path": str(req.di), "sha256": sha256_file(req.di)},
        "container": ({"source": "generated",
                       "defaults_sha256": sha256_file(gen_container.DEFAULTS_PATH),
                       "sha256": container_sha_generated} if container_generated else
                      {"path": str(req.container), "sha256": sha256_file(req.container)}),
        "rate": req.rate,
        "ds": int(table["ds"]),
        "cab": cab_prov,
        "cab_auto": cab_auto,
        "drive": drive_prov,
        "gain": {**gain_prov, "h3_offset_db": req.h3_offset_db},
        "forced": forced,
        "rail_railed": bool(rail and rail.get("railed")),
        "rail": {"values": rail,
                 "status": rail_status,
                 "warning": rail_warning,
                 "reasons": rail_reasons,
                 "strict": bool(req.strict_rail),
                 "overridden": bool(rail_status == "warning" and req.strict_rail and forced),
                 "skipped": "record-json" if req.record_json is not None else None},
        "measured": measured,
        "guards": {
            "values": guards,
            "thresholds": {k: table["guards"][k] for k in
                           ("model_transfer_d_max_db", "record_mean_shift_max_db",
                            "record_rms_dist_max_db")},
            "reasons": guard_reasons,
            "policy": guards.get("policy"),
            "envelope_warning": bool(guards.get("envelope_warning")),
            "overridden": bool(guard_reasons) and req.force,
            "calibration_model": table.get("model"),
        },
        "record_fit": record_offset,
        "record_fine": record_fine,
        "fixed_gain_sweep": fixed_sweep,
        "record_eq": record_eq,
        "source_metadata": source_meta,
        "instrument": instrument,
        "metadata_written": {f"{k:#08x}": v for k, v in meta_written.items()},
        "far_score": far,
        "hot_clean": ({"applied": True, "score": float(os.environ["NAM_HOT_CLEAN_SCORE"]),
                       "cut": float(os.environ.get("NAM_HOT_CLEAN_CUT", 0.7)),
                       "mode": os.environ.get("NAM_HOT_CLEAN_MODE", "hot"),
                       "drive_error_db": (float(os.environ["NAM_HOT_CLEAN_ERR"])
                                          if os.environ.get("NAM_HOT_CLEAN_ERR") else None),
                       "from_cell": "clean", "row_ds": int(table["ds"])}
                      if os.environ.get("NAM_HOT_CLEAN_SCORE") else {"applied": False}),
        "record": {"kind": "band_power",
                   "cabinet": table.get("cabinet"),
                   "cabinet_policy": (f"on (1536:0 = 1, 1536:2 = 1; asset "
                                      f"{cab_row['asset']['name']})" if cab_row
                                      else "off (1536:2 = 0)"),
                   "level_offset_db": table["level_offset_db"],
                   "level_solved": table.get("level_solved"),
                   "hf_excess_db": table.get("hf_excess_db"),
                   "shelf_db": float(table.get("shelf_db", 0.0)),
                   "min_db": round(min(record[1:]), 4), "max_db": round(max(record[1:]), 4),
                   "mean_db": round(sum(record[1:]) / len(record[1:]), 4),
                   "span_db": round(max(record[1:]) - min(record[1:]), 4)},
        "record_policy": {"kind": "band_power",
                          "target": ("10log10(P_nam/P_flat(cab))" if cab_row
                                     else "10log10(P_nam/P_flat)") + ", 86 Hz-15.5 kHz, bin 0 flat",
                          "ds": int(table["ds"]),
                          "offset": float(table["level_offset_db"]),
                          "shelf_db": float(table.get("shelf_db", 0.0)),
                          "cabinet_off": cab_row is None,
                          "split": CAB_SPLIT if cab_row else None,
                          "per_source_correction": False},
        "banks": {b: {"provenance": v["provenance"], "origin": v["origin"],
                      "header": v["header"],
                      "bins_rms_db": (v["bins"] or {}).get("rms_db_vs_request"),
                      "block_md5": v["block"]["md5"]}
                  for b, v in report["banks"].items()},
        "params": report["params"],
        "verify": checks,
        "output": {"path": str(out), "sha256": report["output"]["sha256"],
                   "bytes": report["output"]["bytes"],
                   "bytes_changed_vs_container": report["output"]["bytes_changed_vs_container"]},
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    decisions = build_trace(provenance)
    provenance["decisions"] = decisions
    if req.verbose:
        print_trace(decisions)
    json_path.write_text(json.dumps(provenance, indent=2) + "\n")
    origins = "; ".join(f"{b}={v['provenance']}" for b, v in report["banks"].items())
    guard_line = (f"record=band_power cabinet={'on' if cab_row else 'off'} "
                  f"ds={int(table['ds'])} "
                  f"offset={float(table['level_offset_db']):+.1f} "
                  f"shelf={float(table.get('shelf_db', 0.0)):+.2f} "
                  f"d={guards.get('model_d_db')} mean={guards.get('record_mean_shift_db')} "
                  f"rms={guards.get('record_rms_dist_db')} forced={forced}")
    cab_line = (f" cab={req.cab} asset={cab_row['asset']['name']} "
                f"sha256={cab_row['asset']['sha256'][:16]} row={cab_row['id']} "
                f"p_flat={cab_prov['row']['p_flat_row']} split={CAB_SPLIT}" if cab_row else "")
    drive_line = (f" drive={drive_prov['id']} drive_row={drive_prov['row']['id']} "
                  f"drive_stage=preshaper-0x11" if drive_prov else " drive=flat")
    if gain_prov["mode"] == "h3" and gain_prov.get("cell") == "clean":
        gain_line = (f" gain=h3 cell=clean gain_row={gain_prov['value']} "
                     f"record_gain={gain_prov['record_gain']} "
                     f"h3_playing={gain_prov['h3_playing_level']:+.2f} "
                     f"A_30={gain_prov['A_30_db']:+.2f} "
                     f"predicted={gain_prov['predicted_delivered_dbc']:+.2f} "
                     f"law_residual={gain_prov['predicted_residual_dbc']:+.2f} "
                     f"reference={gain_prov['law']['level_dbfs']:+.0f}dBFS "
                     f"class_ok=bypassed")
    elif gain_prov["mode"] == "h3":
        rows = gain_prov["p_flat_row"]["between"]
        # the playing-level H3 and its rail margin are optional (a table without a compiled
        # class gate, or an unmeasurable fundamental, leaves them None) — format what exists.
        play_note = (f" h3_playing={gain_prov['h3_playing_level']:+.2f}"
                     if gain_prov.get("h3_playing_level") is not None else "")
        margin_note = (f" rail_margin={gain_prov['rail_margin_db']:+.2f}"
                       if gain_prov.get("rail_margin_db") is not None else "")
        gain_line = (f" gain=h3 gain_row={gain_prov['value']} "
                     f"record_gain={gain_prov['record_gain']} "
                     f"p_flat_row={rows[0]}-{rows[1]}@{gain_prov['p_flat_row']['t']:g} "
                     f"h3_target={gain_prov['h3_target_dbc']:+.2f} "
                     f"offset={gain_prov['offset_db']:+.2f} "
                     f"reference={gain_prov['reference_level']['hz']:.1f}Hz@"
                     f"{gain_prov['reference_level']['level_dbfs']:+.0f}dBFS "
                     f"predicted_residual={gain_prov['predicted_residual_dbc']:.2f}"
                     f"{play_note}{margin_note} "
                     f"class_ok={gain_prov['class_ok']}")
    elif gain_prov["mode"] == "map":
        gain_line = (f" gain=map gain_row={gain_prov['value']} "
                     f"slope={gain_prov['h3_slope_db_per_db']:+.3f}")
    elif gain_prov["mode"] == "compression":
        comp = gain_prov.get("compression") or {}
        gain_line = (f" gain=compression gain_row={gain_prov['value']} cell={gain_prov['cell']} "
                     f"knee={comp.get('knee_dbfs')} raw={gain_prov.get('raw_gain')}")
    else:
        gain_line = f" gain=fixed gain_row={gain_prov['value']}"
    overridden = (" overridden=" + " | ".join(rail_reasons + guard_reasons)) if forced else ""
    if rail is None:
        rail_line = "rail=skipped rail_railed=false"
    elif rail.get("railed"):
        rail_line = (f"rail={rail_status} rail_railed=true delta={rail['delta_db']:+.2f} "
                     f"slope={rail['slope_db_per_db']:+.3f}")
    else:
        rail_line = f"rail=ok rail_railed=false delta={rail['delta_db']:+.2f}"
    prov_path.write_text(
        f"nam_to_krig: nam={provenance['nam']['sha256'] if provenance['nam'] else 'record-json'} "
        f"di={provenance['di']['sha256'][:16]} container={provenance['container']['sha256'][:16]} "
        f"table={provenance['table']['cell']} ds={int(table['ds'])} rate={req.rate} "
        f"{rail_line} {guard_line}{cab_line}{drive_line}{gain_line}{overridden} "
        f"instrument={instrument or 'preserved'} {origins} out={out.name} sha256={report['output']['sha256']}\n")
    print(f"done  {out}  sha256 {report['output']['sha256'][:16]}  report {json_path.name}")
    return 0


OPEN_REGISTER = ROOT / "out" / "open" / "refused.json"


def register_open_case(req, nam_info: dict, record: list[float], gain_prov: dict,
                       reason: str) -> None:
    """Keep a source the 7-bit bank cannot represent as an **open conversion task**, not a lost item.

    A refusal is the *encoding* hitting its range on this record, not a judgement that the amp cannot
    be represented: all cases measured so far have a record that is almost entirely positive and +43…+54
    dB (a level offset, not a shape), so a record offset with a `Volume` compensation — or a quieter
    `p_flat` cell — is the first thing to try.
    """
    try:
        doc = json.loads(OPEN_REGISTER.read_text()) if OPEN_REGISTER.is_file() else {}
    except Exception:                                    # a corrupt register must not break a build
        doc = {}
    doc.setdefault("schema", "open-case/1")
    cases = doc.setdefault("cases", {})
    sha = sha256_file(req.nam)
    vals = [float(v) for v in record[1:]]
    import datetime as dt
    entry = cases.get(sha, {})
    entry.update({
        "nam": {"path": str(req.nam), "sha256": sha,
                "name": getattr(req.nam, "name", str(req.nam)),
                "rate": nam_info.get("nam", {}).get("sample_rate")},
        "reason": reason,
        "record_db": {"min": round(min(vals), 3), "max": round(max(vals), 3),
                      "span": round(max(vals) - min(vals), 3),
                      "mean": round(sum(vals) / len(vals), 3)},
        "cell": gain_prov.get("cell"), "gain_mode": gain_prov.get("mode"),
        "gain": gain_prov.get("value"),
        "next": ("measured: the record is a positive offset; shifting it down so its max is "
                 "<= +42 dB encodes at 0.015 dB (minimal shift = max - 42), the rest is a Volume "
                 "compensation"),
        "last_seen": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    cases[sha] = entry
    OPEN_REGISTER.parent.mkdir(parents=True, exist_ok=True)
    OPEN_REGISTER.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")


def _argv_value(argv: list[str], flag: str) -> str | None:
    """The value the caller gave for `flag` (`--flag V` or `--flag=V`), or None if absent."""
    out = None
    for i, a in enumerate(argv):
        if a == flag:
            out = argv[i + 1] if i + 1 < len(argv) else None
        elif a.startswith(flag + "="):
            out = a.split("=", 1)[1]
    return out


def _argv_without_switch(argv: list[str], flag: str) -> list[str]:
    """Drop a **value-less** flag (e.g. `--hot-clean`); `_argv_without` would eat the next token."""
    return [a for a in argv if a != flag and not a.startswith(flag + "=")]


def _argv_without(argv: list[str], flag: str) -> list[str]:
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == flag:
            skip = True
            continue
        if a.startswith(flag + "="):
            continue
        out.append(a)
    return out


def main(argv=None) -> int:
    """CLI wrapper: turn a S0 `Refusal` into a reason and exit status 2.

    `--gain auto` (the default) is a *default*, not a request: when the per-NAM law cannot resolve
    the source (outside the compiled segment, the ambiguous band, or a cell it has no row for) the
    build falls back to the fixed base Gain in the high cell instead of refusing. An explicit
    `--gain h3` still refuses, and a guard/input refusal is never retried.
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args_list)
    except HotCleanSwitch as sw:
        if sw.mode == "fitted":
            why = (f"the hot row's fixed `Gain` 12000 is {sw.drive_error_db:+.1f} dB from the source's "
                   f"playing-level H3, so it is rebuilt on the **fitted clean cell** (`--cell clean "
                   f"--clean-ds 12288`, per-source Gain) instead")
        else:
            why = ("it is rebuilt on the **hot knee row** (`--ds 12288`: `Gain` 12000, `DS` 12288, "
                   "`Comp` 16383)")
        print(f"note: hot-clean — the clean-cell build scores {sw.score:.2f} on the far-build scale "
              f"(cut {sw.cut:.2f}), so {why}; `--no-hot-clean` keeps the clean cell")
        child = _argv_without(_argv_without(_argv_without_switch(args_list, "--hot-clean"), "--ds"),
                              "--hot-clean-cut")
        child = _argv_without_switch(child, "--no-hot-clean")
        if sw.mode == "fitted":
            # the clean block carries its own parameters (DS 12288 inside), so the *record* cell must
            # stay at the law's DS — passing --ds 12288 here would drop the clean law and refuse
            child += ["--cell", "clean", "--clean-ds", "12288"]
        else:
            child += ["--ds", "12288"]
        os.environ["NAM_HOT_CLEAN_MODE"] = sw.mode
        os.environ["NAM_HOT_CLEAN_ERR"] = "" if sw.drive_error_db is None else f"{sw.drive_error_db:.2f}"
        os.environ["NAM_HOT_CLEAN_SCORE"] = f"{sw.score:.4f}"
        os.environ["NAM_HOT_CLEAN_CUT"] = f"{sw.cut:.2f}"
        try:
            return _run(child)
        except Refusal as exc2:
            print(f"note: the hot knee row cannot build this source ({exc2}); keeping the clean-cell build")
            os.environ["NAM_HOT_CLEAN_OFF"] = "1"
            del os.environ["NAM_HOT_CLEAN_SCORE"]
            try:
                return _run(args_list)
            finally:
                os.environ.pop("NAM_HOT_CLEAN_OFF", None)
        finally:
            os.environ.pop("NAM_HOT_CLEAN_SCORE", None)
            os.environ.pop("NAM_HOT_CLEAN_CUT", None)
            os.environ.pop("NAM_HOT_CLEAN_MODE", None)
            os.environ.pop("NAM_HOT_CLEAN_ERR", None)
    except Refusal as exc:
        gain = _argv_value(args_list, "--gain")
        cell = _argv_value(args_list, "--cell")
        if (gain in (None, "auto", "compression") and cell in (None, "auto")
                and os.environ.get("NAM_COMPRESSION_SWITCHED") == "1"):
            os.environ.pop("NAM_COMPRESSION_SWITCHED", None)
            print(f"note: the switched high-cell compression build refused ({exc}); "
                  f"retrying the clean cell at its clamped Gain")
            child = _argv_without(args_list, "--cell") + ["--cell", "clean"]
            return _run(child)
        auto_gain = gain is None or gain == "auto"
        if auto_gain and os.environ.get("NAM_GAIN_AUTO_COMPRESSION") == "1":
            os.environ.pop("NAM_GAIN_AUTO_COMPRESSION", None)
            print(f"note: compression Gain cannot build this source ({exc}); falling back to the "
                  f"legacy Gain law / map / fixed-base chain")
            os.environ["NAM_GAIN_LEGACY_AUTO"] = "1"
            try:
                return main(args_list)
            finally:
                os.environ.pop("NAM_GAIN_LEGACY_AUTO", None)
        if auto_gain and _LAW_ACTIVE["active"] and cell in (None, "auto"):
            print(f"note: the per-NAM Gain law cannot resolve this source ({exc}); falling back "
                  f"to the source's Gain map (H3 growth slope -> Gain) in the high cell")
            fallback = _argv_without(_argv_without(args_list, "--gain"), "--cell")
            fallback += ["--gain", "map", "--cell", "high"]
            # the child's report must say *why* the law refused, not just that it fell back
            os.environ["NAM_GAIN_FALLBACK_REASON"] = str(exc)[:400]
            try:
                return _run(fallback)
            except Refusal as exc2:
                # the fixed build can still fail on a *known* reason (e.g. the record does not fit)
                print(f"REFUSED: {exc2}")
                return 2
            finally:
                os.environ.pop("NAM_GAIN_FALLBACK_REASON", None)
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
