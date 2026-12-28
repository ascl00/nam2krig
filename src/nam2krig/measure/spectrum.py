#!/usr/bin/env python3
"""Band power, frequency grid, spectral evidence and legacy measurement analysis.

Bin k represents ``k * 44100 / 512`` Hz.  This module contains pure spectral
and analysis calculations; rendering and file acquisition live in
:mod:`nam2krig.measure.renderer`.
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .renderer import (
    DEFAULT_NAM_CORE, GAIN_MAP_HZ, GAIN_MAP_LEVELS, GAIN_REF_HZ,
    GAIN_REF_LEVEL_DBFS, GAIN_TONE_S, GAIN_TONE_WINDOW, SWELL_DISCARD_S,
    SWELL_HZ, SWELL_MEASURE_S, SWELL_START_DBFS, SWELL_STEP_DB,
    SWELL_STEP_S, SWELL_STOP_DBFS, MeasurementError, _render_with_core, rd,
    read_wav, render_work, renderer_identity, sha256_file, swell_amp, swell_wave,
    tone, tone_amp, wav32,
)


RATE = 44100


WELCH = 16384                    # the estimator's Welch frame (common.WELCH)


BIN_HZ = RATE / 512.0            # 86.1328125 Hz, the record's bin spacing


BIN_HZ_HALF = BIN_HZ / 4.0
HALF_HZ = BIN_HZ / 4.0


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


@dataclass(frozen=True, kw_only=True)
class Harmonics:
    """H3 of a model at one stimulus level.

    Stimulus: `GAIN_TONE_S`-second tone at `level_dbfs` [dBFS] and
    `hz` [Hz]; analysis window `GAIN_TONE_WINDOW` [s] of the render at
    `nam_rate` [Hz]. `h3_dbc` is H3 relative to the fundamental [dBc];
    `None` means unavailable (no measurable fundamental) — not zero.
    """

    hz: float
    level_dbfs: float
    nam_rate: int
    fundamental_dbfs: float | None   # measured fundamental amplitude [dBFS]
    h3_dbc: float | None             # H3 relative to the fundamental [dBc]; None = unavailable
    window_s: tuple[float, ...]      # analysis window [s]
    tone_s: float                    # stimulus duration [s]

    def as_dict(self) -> dict:
        """The legacy consumer shape (key set and order unchanged)."""
        return {"hz": self.hz, "level_dbfs": self.level_dbfs, "nam_rate": self.nam_rate,
                "fundamental_dbfs": self.fundamental_dbfs, "h3_dbc": self.h3_dbc,
                "window_s": list(self.window_s), "tone_s": self.tone_s}


@dataclass(frozen=True, kw_only=True)
class H3Growth:
    """H3 [dBc] per stimulus level and the endpoint slope (legacy Gain map only).

    Stimulus: `GAIN_MAP_HZ` tone at each of `GAIN_MAP_LEVELS` [dBFS]. A level's
    value is `None` when no fundamental was measurable there; the slope is
    `None` when either endpoint is unavailable.
    """

    hz: float
    levels_dbfs: tuple[float, ...]
    h3_dbc: dict[str, float | None]     # per-level H3 [dBc], keyed by level
    slope_db_per_db: float | None       # (h3(hi) - h3(lo)) / (hi - lo); None = unmeasurable

    def as_dict(self) -> dict:
        return {"hz": self.hz, "levels_dbfs": list(self.levels_dbfs),
                "h3_dbc": dict(self.h3_dbc), "slope_db_per_db": self.slope_db_per_db}


@dataclass(frozen=True, kw_only=True)
class SwellMeasurement:
    """220 Hz stepped-swell observations and the quantities derived from them.

    Stimulus: levels `SWELL_START_DBFS`..`SWELL_STOP_DBFS` in `step_db` steps,
    `SWELL_STEP_S` seconds each, last `SWELL_MEASURE_S` measured. `pairs` holds
    `(input level dBFS, output fundamental dBFS)`. `small_signal_gain_db` is the
    median gain at levels <= -90 dBFS (`None` when none were measured);
    `knee_dbfs` the first downward 0.5-slope crossing interpolated between
    interval midpoints (`None` when the slope never falls through 0.5 by the
    top level); `compression_at_30_db` the small-signal gain minus the gain at
    -30 dBFS (`None` when either is unavailable). Gain-formula constants are
    policy and deliberately **not** part of this record.
    """

    hz: float
    levels_dbfs: tuple[float, ...]          # stimulus range [start, stop]
    step_db: float
    pairs: tuple[tuple[float, float], ...]  # (input level, output fundamental) per step
    small_signal_gain_db: float | None
    knee_dbfs: float | None
    compression_at_30_db: float | None

    def as_dict(self) -> dict:
        """The legacy consumer shape (without the Gain-formula block: policy)."""
        levels = list(self.levels_dbfs)
        return {"hz": self.hz, "levels_dbfs": [levels[0], levels[-1]],
                "step_db": self.step_db,
                "small_signal_gain_db": self.small_signal_gain_db,
                "knee_dbfs": self.knee_dbfs,
                "compression_at_30_db": self.compression_at_30_db}


@dataclass(frozen=True, kw_only=True)
class RailMeasurement:
    """Raw railed-source observations. The *verdict* (railed or not) is policy
    and lives with the rail module / caller; this record carries measurements
    only. Field meaning matches `nam2krig.measure.source`'s result schema.
    """

    drop_db: float                  # input cut applied between renders [dB]
    level_db: float                 # reference level of the un-cut render [dBFS]
    rms_0_db: float | None          # rms at the reference level [dBFS]
    rms_drop_db: float | None       # rms `drop_db` below it [dBFS]
    delta_db: float | None          # rms_drop - rms_0 [dB]
    slope_db_per_db: float | None   # delta / -drop (1.0 responsive, 0.0 pinned)

    @classmethod
    def from_result(cls, result: dict) -> RailMeasurement:
        return cls(drop_db=float(result["drop_db"]), level_db=float(result["level_db"]),
                   rms_0_db=result.get("rms_0_db"), rms_drop_db=result.get("rms_drop_db"),
                   delta_db=result.get("delta_db"),
                   slope_db_per_db=result.get("slope_db_per_db"))


@dataclass(frozen=True, kw_only=True)
class Dynamics:
    """Crest and decay of the model's DI render, and probe-referenced gain.

    `crest` is peak/rms of the DI render (dimensionless); `decay_2_8k_dbs`
    [dB/s] and `decay_n` come from `measure.spectrum.decay_rate`; `ss_gain_db` is the
    probe rms minus the table's flat-probe reference [dB] (`None` when the
    reference is absent — not zero).
    """

    crest: float
    decay_2_8k_dbs: float
    decay_n: int
    ss_gain_db: float | None
    frames: int

    def as_dict(self) -> dict:
        return {"crest": self.crest, "decay_2_8k_dbs": self.decay_2_8k_dbs,
                "decay_n": self.decay_n, "ss_gain_db": self.ss_gain_db,
                "frames": self.frames}


@dataclass(frozen=True, kw_only=True)
class HFRatio:
    """The measured 5-10 kHz / 1-3 kHz band-power ratio [dB] for cabinet classification.

    `ratio_db` is `None` when the render was too short to measure (unavailable);
    `reason` says why. An absent `HFRatio` stage means *skipped*, not zero.
    """

    ratio_db: float | None
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class SourceMeasurements:
    """What one acquisition pass produced. `None` = the stage was **skipped**
    (never requested or not applicable); within a stage, `None` fields mean
    *unavailable*. Consumers distinguish skipped from unavailable from zero.
    """

    h_nam: list[float | None] | None = None        # H1 transfer [dB]; bin 0 flat
    p_nam: list[float] | None = None               # output band power [dB], 256 bins
    p_nam_fine: list[float] | None = None          # fine-grid band powers [dB]
    dynamics: Dynamics | None = None
    harmonics_ref: Harmonics | None = None         # reference-level H3
    harmonics_play: Harmonics | None = None        # playing-level H3
    swell: SwellMeasurement | None = None          # compression knee stage
    growth: H3Growth | None = None                 # legacy map stage only
    rail: RailMeasurement | None = None            # railed-source observations (no verdict)
    hf: HFRatio | None = None                      # cabinet-classification HF ratio

    @classmethod
    def collect(cls, nam: Path, di: Path, probe: Path, nam_rate: int, rate: int,
                work: Path, nam_core: Path | None = None,
                render: dict | None = None,
                want_dynamics: bool = False, flat_probe_rms_dbfs: float | None = None,
                want_swell: bool = False, want_growth: bool = False,
                want_rail: bool = False, want_hf: bool = False,
                want_fine: bool = False, fine_spec: dict | None = None) -> SourceMeasurements:
        """Acquire the core stages, plus optional ones **only when asked**.

        Incremental acquisition contract:

        * the core stages (`h_nam`, `p_nam`) always run;
        * each `want_*` flag gates exactly one optional stage — unrequested stages
          stay `None` (*skipped*), never zero or a fabricated value;
        * `render` reuses an existing work-dir render (cabinet classification and
          measurement share one); otherwise the stage renders it;
        * the fine-power stage needs its table spec: pass both `want_fine=True`
          and `fine_spec` (a missing/unusable spec leaves the field *unavailable*,
          i.e. `None`);
        * harmonics are per-level measurements with a **policy input** (which level
          is "playing"), so they are not a collect flag: add them incrementally
          with :meth:`acquire_harmonics` (or compose the result with
          `dataclasses.replace` and :func:`harmonics`).

        Optional stages are never acquired just to fill a report.
        """
        paths = render if render is not None else render_work(
            nam, di, probe, nam_rate, rate, work, nam_core=nam_core)
        out = cls(h_nam=h1_transfer(paths["nam_out"], di),
                  p_nam=band_power(paths["nam_out"]),
                  p_nam_fine=(fine_band_power(paths["nam_out"], fine_spec)
                              if want_fine and isinstance(fine_spec, dict) else None))
        if want_dynamics:
            out = replace(out, dynamics=dynamics(
                paths["nam_out"], paths.get("probe_out"), nam_rate, flat_probe_rms_dbfs))
        if want_swell:
            out = replace(out, swell=acquire_swell(nam, nam_rate, work, nam_core=nam_core))
        if want_growth:
            out = replace(out, growth=h3_growth(nam, nam_rate, work, nam_core=nam_core))
        if want_rail:
            from . import source as _source  # local: rail check lives in the source stage
            out = replace(out, rail=RailMeasurement.from_result(
                _source.check(nam, di, nam_core=nam_core)))
        if want_hf:
            ratio, reason = hf_ratio(paths["nam_out"], rate)
            out = replace(out, hf=HFRatio(ratio_db=ratio, reason=reason))
        return out

    def acquire_harmonics(self, nam: Path, nam_rate: int, work: Path, level_dbfs: float,
                          slot: str = "play",
                          nam_core: Path | None = None) -> SourceMeasurements:
        """Incremental acquisition: add one H3 observation at `level_dbfs`.

        `slot` picks the field — `"ref"` fills `harmonics_ref` (the convention
        level, :data:`GAIN_REF_LEVEL_DBFS`), `"play"` fills `harmonics_play`. The
        playing level itself is a policy input and stays with the caller: this
        method acquires, it never decides. Returns a new bundle; `self` is unchanged.
        """
        if slot not in ("ref", "play"):
            raise ValueError(f"unknown harmonics slot {slot!r} (want 'ref' or 'play')")
        rec = harmonics(nam, nam_rate, work, level_dbfs=level_dbfs, nam_core=nam_core)
        return replace(self, **{"harmonics_ref" if slot == "ref" else "harmonics_play": rec})


def h1_transfer(nam_out: Path, di: Path) -> list[float | None]:
    """The H1 transfer `H_nam` [dB] (only the coverage guard uses it; not the record target)."""
    di_x = rd(di)
    freqs, power = h_power(di_x, rd(nam_out))
    h = list(sample_curve(freqs, power))
    h[0] = 0.0
    return h


def _held(curve, hold_hz: float = 15500.0) -> list[float]:
    out = [0.0]
    last = None
    for k in range(1, 256):
        v = None if k * BIN_HZ > hold_hz else curve[k]
        if v is None:
            out.append(round(last, 6) if last is not None else 0.0)
        else:
            last = v
            out.append(round(v, 6))
    out[0] = 0.0
    return out


def band_power(nam_out: Path) -> list[float]:
    """The NAM's output band power `10log10(P_nam)` [dB] (the record target), same estimator."""
    f, p = psd(rd(nam_out))
    curve = [None] + [sample_psd(f, p, k) for k in range(1, 256)]
    return _held(curve)


def fine_band_power(nam_out: Path, fine: dict) -> list[float] | None:
    """The NAM output's fine band powers [dB] at the table's fine band centres (same
    estimator as the compiler: Hann-windowed 2-15 s periodogram band powers).
    Returns None if the fine specification is absent or unusable."""
    try:
        bands = fine.get("bands") or []
        centres = fine.get("centres_hz") or []
        rate = int(fine.get("rate", 44100))
        if not bands or len(bands) != len(centres) or rate != 44100:
            return None
        x = rd(nam_out, rate)
    except (AttributeError, TypeError, ValueError,   # unusable fine spec (non-dict, bad fields,
            OSError, subprocess.CalledProcessError):  # unwritable render) or ffmpeg failure/corrupt data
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


def harmonics(nam: Path, nam_rate: int, work: Path,
              level_dbfs: float = GAIN_REF_LEVEL_DBFS,
              nam_core: Path | None = None) -> Harmonics:
    """The source's H3 [dBc] at one stimulus tone level — NAM core and ffmpeg only."""
    core = DEFAULT_NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{abs(int(round(level_dbfs)))}"
    src = work / f"h3_tone_in_{tag}.wav"
    # keyed by the model's content: two converts sharing one work dir must not reuse an H3
    out = work / f"h3_tone_out_{tag}_{nam_rate}_{sha256_file(nam)[:12]}" \
                 f"_{renderer_identity(core)[:12]}.wav"
    wav32(src, tone(nam_rate, GAIN_REF_HZ, level_dbfs), nam_rate)
    if not out.is_file():
        _render_with_core(core, nam, src, out)
    y = read_wav(out, nam_rate)
    a, b = GAIN_TONE_WINDOW
    seg = np.asarray(y[int(a * nam_rate):int(b * nam_rate)], float)
    seg = seg - float(seg.mean())
    f0 = tone_amp(seg, nam_rate, GAIN_REF_HZ)
    h3 = tone_amp(seg, nam_rate, 3.0 * GAIN_REF_HZ)
    return Harmonics(hz=GAIN_REF_HZ, level_dbfs=level_dbfs, nam_rate=nam_rate,
                     fundamental_dbfs=(None if f0 <= 0
                                       else round(20 * math.log10(max(f0, 1e-15)), 3)),
                     h3_dbc=(None if f0 <= 0
                             else round(20 * math.log10(max(h3, 1e-15))
                                        - 20 * math.log10(f0), 3)),
                     window_s=tuple(GAIN_TONE_WINDOW), tone_s=GAIN_TONE_S)


def h3_growth(nam: Path, nam_rate: int, work: Path,
              nam_core: Path | None = None) -> H3Growth:
    """The source's H3 growth slope (dB/dB) at 220 Hz over -40..-12 dBFS — NAM core only.

    Four short tone renders, the same coordinate the Gain map was fitted on:
    steep = the source stays clean until it breaks; flat = its H3 is already
    compressed at this DI. Cached per model and level (the same content-keyed
    convention as `harmonics`). Legacy Gain map only — never acquire this just
    to populate a default report.
    """
    core = DEFAULT_NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(nam)[:12]
    rid = renderer_identity(core)[:12]     # one digest per acquisition, not per level
    h3: dict[str, float | None] = {}
    for lvl in GAIN_MAP_LEVELS:
        tag = f"{GAIN_MAP_HZ:g}_{abs(int(round(lvl)))}"
        src = work / f"grow_tone_in_{tag}.wav"
        out = work / f"grow_tone_out_{tag}_{nam_rate}_{sha}_{rid}.wav"
        if not out.is_file():
            wav32(src, tone(nam_rate, GAIN_MAP_HZ, lvl), nam_rate)
            _render_with_core(core, nam, src, out)
        y = read_wav(out, nam_rate)
        a, b = GAIN_TONE_WINDOW
        seg = np.asarray(y[int(a * nam_rate):int(b * nam_rate)], float)
        seg = seg - float(seg.mean())
        f0 = tone_amp(seg, nam_rate, GAIN_MAP_HZ)
        h3a = tone_amp(seg, nam_rate, 3.0 * GAIN_MAP_HZ)
        h3[f"{lvl:g}"] = (None if f0 <= 0
                          else round(20 * math.log10(max(h3a, 1e-15))
                                     - 20 * math.log10(f0), 3))
    lo, hi = f"{min(GAIN_MAP_LEVELS):g}", f"{max(GAIN_MAP_LEVELS):g}"
    a_val, b_val = h3.get(lo), h3.get(hi)
    slope = (None if a_val is None or b_val is None
             else round((b_val - a_val) / (max(GAIN_MAP_LEVELS) - min(GAIN_MAP_LEVELS)), 4))
    return H3Growth(hz=GAIN_MAP_HZ, levels_dbfs=tuple(GAIN_MAP_LEVELS),
                    h3_dbc=h3, slope_db_per_db=slope)


def swell_pairs(nam: Path, nam_rate: int, work: Path,
                nam_core: Path | None = None) -> list[tuple[float, float]]:
    """Acquire the stepped-swell observation: `(input level dBFS, output fundamental dBFS)`
    per step. Pure measurement — no knee, no Gain formula."""
    core = DEFAULT_NAM_CORE if nam_core is None else Path(nam_core)
    work.mkdir(parents=True, exist_ok=True)
    levels = [round(SWELL_START_DBFS + SWELL_STEP_DB * k, 3)
              for k in range(int(round((SWELL_STOP_DBFS - SWELL_START_DBFS)
                                       / SWELL_STEP_DB)) + 1)]
    tag = f"{abs(int(round(SWELL_START_DBFS)))}-{abs(int(round(SWELL_STOP_DBFS)))}"
    src = work / f"swell_in_{tag}_{SWELL_HZ:g}.wav"
    out = work / f"swell_out_{tag}_{SWELL_HZ:g}_{nam_rate}_{sha256_file(nam)[:12]}" \
                 f"_{renderer_identity(core)[:12]}.wav"
    wav32(src, swell_wave(levels, nam_rate), nam_rate)
    if not out.is_file():
        _render_with_core(core, nam, src, out)
    y = read_wav(out, nam_rate)
    pairs: list[tuple[float, float]] = []
    for k, lvl in enumerate(levels):
        a = int(round((k * SWELL_STEP_S + SWELL_DISCARD_S) * nam_rate))
        b = a + int(round(SWELL_MEASURE_S * nam_rate))
        seg = np.asarray(y[a:b], float)
        if len(seg) < 256:
            raise MeasurementError("the stepped-swell output is shorter than expected")
        seg = seg - float(seg.mean())
        fund = max(swell_amp(seg, nam_rate, SWELL_HZ), 1e-30)
        pairs.append((lvl, 20 * math.log10(fund)))
    return pairs


def knee_from_levels(levels_dbfs: list[float], out_dbfs: list[float]
                     ) -> tuple[float | None, float | None, float | None]:
    """Pure calculation over the swell's level pairs — no rendering, no policy.

    Returns `(small_signal_gain_db, knee_dbfs, compression_at_30_db)`, each
    rounded to 3 decimals or `None` when unavailable:

    * small-signal gain: median of `out - in` at input levels <= -90 dBFS;
    * knee: the input level where the adjacent-step slope first falls through
      0.5, linearly interpolated between interval midpoints (`None` when it
      never does);
    * compression at -30: small-signal gain minus the gain measured at -30 dBFS
      (`None` when the small-signal reference is unavailable — never a
      fabricated zero — or when -30 was not measured).

    The Gain formula that consumes the knee is policy and stays with the caller.
    """
    if len(levels_dbfs) != len(out_dbfs) or not levels_dbfs:
        raise MeasurementError("swell level/output pairs are missing or mismatched")
    gains = [o - lvl for o, lvl in zip(out_dbfs, levels_dbfs)]
    low = [g for lvl, g in zip(levels_dbfs, gains) if lvl <= -90.0]
    gss = round(float(np.median(low)), 3) if low else None
    slopes = [(out_dbfs[i + 1] - out_dbfs[i]) / (levels_dbfs[i + 1] - levels_dbfs[i])
              for i in range(len(levels_dbfs) - 1)]
    mids = [(levels_dbfs[i] + levels_dbfs[i + 1]) / 2.0
            for i in range(len(levels_dbfs) - 1)]
    knee = None
    for i in range(len(slopes) - 1):
        s0, s1 = slopes[i], slopes[i + 1]
        if s0 >= 0.5 >= s1 and s0 != s1:
            knee = round(mids[i] + (s0 - 0.5) / (s0 - s1) * (mids[i + 1] - mids[i]), 3)
            break
    comp30 = None
    for lvl, g in zip(levels_dbfs, gains):
        if abs(lvl + 30.0) < 1e-6:
            # an unavailable small-signal reference makes compression-at--30 unavailable too;
            # never fabricate a zero from it
            comp30 = None if gss is None else round(gss - g, 3)
            break
    return gss, knee, comp30


def acquire_swell(nam: Path, nam_rate: int, work: Path,
                  nam_core: Path | None = None) -> SwellMeasurement:
    """Acquire the swell and derive its measurement quantities (acquisition + pure calc)."""
    pairs = swell_pairs(nam, nam_rate, work, nam_core=nam_core)
    levels = [p[0] for p in pairs]
    out_db = [p[1] for p in pairs]
    gss, knee, comp30 = knee_from_levels(levels, out_db)
    return SwellMeasurement(hz=SWELL_HZ,
                            levels_dbfs=(levels[0], levels[-1]),
                            step_db=SWELL_STEP_DB,
                            pairs=tuple(pairs),
                            small_signal_gain_db=gss, knee_dbfs=knee,
                            compression_at_30_db=comp30)


def dynamics(nam_out: Path, probe_out: Path | None, nam_rate: int,
             flat_probe_rms_dbfs: float | None) -> Dynamics:
    """Crest/decay of the model's DI render and probe-referenced small-signal gain [dB].

    `flat_probe_rms_dbfs` is calibration data supplied by the caller (the
    table's reference); `None` yields `ss_gain_db = None` (unavailable).
    """
    nam = rd(nam_out)
    crest = float(np.max(np.abs(nam))) / math.sqrt(float(np.mean(nam ** 2)))
    dec, n = decay_rate(nam)
    ss_gain = None
    if probe_out is not None and flat_probe_rms_dbfs is not None:
        probe = read_wav(Path(probe_out), nam_rate)
        probe_rms = 20 * math.log10(max(float(np.sqrt(np.mean(probe ** 2))), 1e-12))
        ss_gain = round(probe_rms - float(flat_probe_rms_dbfs), 3)
    return Dynamics(crest=round(crest, 3), decay_2_8k_dbs=round(dec, 2), decay_n=n,
                    ss_gain_db=ss_gain, frames=len(nam))


def hf_ratio(nam_out: Path, rate: int) -> tuple[float | None, str | None]:
    """The measured `5-10 kHz / 1-3 kHz` band-power ratio [dB], or `(None, reason)`.

    Measurement only: the gain-trend rule and the cab-in/cab-out threshold are
    policy applied by the caller.
    """
    x = np.asarray(rd(nam_out), float)
    a = x[2 * rate:min(15 * rate, len(x))]
    if len(a) < 2 * 8192:
        return None, "the source render is shorter than 2 s"
    a = a - float(a.mean())
    p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    f = np.fft.rfftfreq(len(a), 1.0 / rate)

    def band(lo, hi):
        return float(p[(f >= lo) & (f < hi)].sum())

    ratio = 10 * math.log10(max(band(5000, 10000), 1e-30) / max(band(1000, 3000), 1e-30))
    return ratio, None


__all__ = [
    "RATE", "WELCH", "BIN_HZ", "BIN_HZ_HALF", "psd", "sample_psd", "band",
    "decay_rate", "shelf", "band_power_np", "cross_spectrum_ir", "rd",
    "h_power", "at", "sample_curve", "Harmonics", "H3Growth", "SwellMeasurement",
    "RailMeasurement", "Dynamics", "HFRatio", "SourceMeasurements",
    "h1_transfer", "band_power", "fine_band_power", "harmonics", "h3_growth",
    "swell_pairs", "knee_from_levels", "acquire_swell", "dynamics", "hf_ratio",
]
