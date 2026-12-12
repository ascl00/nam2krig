# `nam_to_krig`: a standalone, **per-source-model** NAM → `.krig` converter (band-power record)

Status: **v3 (band-power record, `--ds` ladder, `--cab auto|off|on|flat`).** Builds a usable high-gain
`.krig` from a NAM with only the NAM core `render`, `ffmpeg` and the audited four-bank builder —
fully offline, with **no profiling session and no Kemper hardware**. The record target is the
**output band-power ratio** `10log10(P_nam / P_flat)` (not a coherent-transfer difference), cabinet
follows the measured class (`--cab auto`, §3b), and the level offset is a **fixed 0 dB** (no scan).
`--ds` selects one of five compiled `DistortionSense` cells. Validated on `Mesa 1` (18-log **3.76 → 2.162**, 1/24 **1.29 →
0.771**, crest **5.711 → 5.964**, at the default `--ds 16383`).

**New in v3: `--cab on|flat` puts a real cabinet asset in `0x31`/`0x41` and derives *only* the amp
bank.** The cab-on path is a different realisation of the record, so it has its own compiled
`p_flat` per (asset, `--ds`); see §3b. The `--cab off` build was **byte-identical** to the original
direct-amp artifact at release (historical md5 pin `fe47428d34852ba8cde7fe6477018304`, `Mesa 1` at
`--ds 16383`); pipeline defaults have since moved the bytes — today's `--cab off` on `Mesa 1` is sha256 `b37df656…`.

> **Regenerated 2026-12-09 (`report.json` / `table.json`).** The earlier table carried a *solved*
> +1.0 dB offset, contradicting the adopted rule (`level_offset_db = 0`, always). Regenerating at
> 0 dB keeps every bar
> and moves the reference build to 18-log **2.162** / 1/12 **2.719** / 1/24 **0.771** / 200–800
> **4.176** / crest **5.964** / HF **−9.04** / peak **−13.21** / level **−0.79**. The earlier
> 2.207 / 2.699 / 0.781 / 4.10 / 5.856 / −8.95 / −12.40 numbers were the +1.0 dB build.

> **The acceptance is a reproduction of the calibration source, not a general converter.** The
> record is derived per source (no per-model correction), but the **level offset** is a compiled
> per-source value and only transfers within the calibrated model family, which the guard
> enforces. Extending the calibrated family requires recompiling the table offline — a development
> activity outside this repository (see §6).

### Defaults (changed 2026-12-09): `--cell auto` and `--gain auto`

**No manual choice is needed to get a good result.** `--cell auto` (default) picks the **high cell** for a
driven source and the **clean cell** for a clean one, from the source's own H3 at the playing level.
`--gain auto` (default) applies the per-NAM `A(Gain)` law where it is compiled (flat drive,
`--ds 16383`, **either cab path** since 2026-12-12), and **falls back to the fixed base `Gain`** where it
is not (another `--ds`, `--record-json`) or where the law cannot resolve the target (above the rail, the
ambiguous band, or the high cell's class gate). A source **cleaner than the whole grid** is the exception:
it **clamps to the shipped floor** (`gain.clamped_at = "min"`, `gain.shortfall_dbc`) because no `Gain` is
"too clean" — measured 2026-12-12 on a clean bass, where the old fallback was 71 dB hotter. A fallback
prints a `note:` line and is recorded in the provenance (`gain.mode = "fixed"`, `gain.requested = "auto"`);
an **explicit** `--gain h3` still refuses. The
**archival, byte-reproducible** build is `--gain flat --cell high --cab off` (`Mesa 1` → sha256 `1dfe3d47…`).

```
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/mesa1.krig
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/archival.krig \
    --gain flat --cell high --cab off                    # the archival byte-for-byte build
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/mesa1_cab.krig \
    --cab on --cab-preset "fixtures/cabs/MesaOversizedSM57VR2 - 2026-11-26 16-14-52.kpreset"
```

With the defaults the `Mesa 1` build moves to `Gain` 11495 (the law) and sha256
`aad58162…`; the archival configuration (`--gain flat --cell high --cab off`) gives `1dfe3d47…`.

## 0. The change, and why

The original design composed `R = H_nam − h_flat` from the **H1 coherent** transfer.
`|H1|² = |Sxy|²/Sxx² = coh·Syy/Sxx`, so the H1 target is the output **band-power** target *plus
the coherence ratio*; on `Modern HiGain` the two differ by up to **+23 dB** and the H1 record
leaves the format (+42.14 dB ceiling) and rails the output. The record that actually shapes the
output is `10log10(P_nam/P_flat)` sampled at the same `k·86.13 Hz` bins, and it needs **no
per-model correction**. It strictly improves the shipped tool on `Mesa 1`.

Deleted: `record_correction_db` (the per-model Newton step). Added: `p_flat_db`, the band-power
record, `1536:2 = 0` (cabinet off), the compiled `level_offset_db`, and a measured `shelf_db`
(0 here). Kept: `h_ref_db` / `model` / the family guard.

## 1. Stages

| stage | what | external dependency |
|---|---|---|
| S0 | validate the NAM/DI/container/table; **guards** (characteristic coverage + composed record + class) | none |
| S1 | render the NAM at its native rate, resample (`ffmpeg soxr precision 28`); render a −30 dBFS probe; **rail check** (two renders at a −20 dB reference and −6 dB) | NAM core + ffmpeg |
| S2 | measure the NAM two ways: **band power** `10log10(P_nam)` (the record) and H1 `H_nam` (the guard), same 2–15 s window, bin 0 flat, hold >15.5 kHz | numpy |
| S3 | compose `R = p_nam − p_flat + level_offset (+ shelf)`, bin 0 flat | numpy |
| S4 | build (`four-bank-build/3`): all four banks `computed`, neutral header, cabinet **off**, amp/input units. With `--cab` on/flat the cab banks are the **asset**'s records (`0x31`/`0x41`, provenance `asset`), `1536:0 = 1536:2 = 1`, and only `0x21`/`0x11` are computed | pure Python |
| S5 | re-read every bank/parameter, `tonekemper.formats.inspect_file`, write `<out>.json` + `<out>.provenance.txt` | pure Python |

The estimator lives in `src/nam2krig/dsp_utils.py` (`psd` / `sample_psd`) and is self-contained; the
characterisation's record matches it to **0.0000 dB**.

## 2. The characterisation table

The characterisation table (`char/table.json`, schema `nam-krig-char/7`; the loader also accepts
`/1`–`/6`) was compiled offline from the calibration rig — a development activity; the compiler is
not part of this repository. It holds one cell per `--ds` (five cells `16383, 14336, 12288,
10240, 8192`, plus a `cabs` list (§3b) and a `drives` list (§3c)). Each row records:

1. build the **flat-record** rig at the cell (`Gain` 12000 / `Definition` 12288 / `Volume` 9567 /
   amp `Compressor` 16383 / **`DistortionSense` = `--ds`** / gate 0, **cabinet off
   `1536:2 = 0`**) and measure its output band power `p_flat_db` — **per DS**, because the flat
   build's own output moves with `DS` (−5.78 dBFS peak at 16383 → −5.11 at 8192);
2. render it on a −30 dBFS probe and the NAM on the same probe (class gain);
3. measure the NAM's band power `p_nam_db`; the target is `p_nam_db − p_flat_db`;
4. apply the **adopted fixed 0 dB level offset** (no scan; `--solve-offset` keeps the refuted
   13-offset scan reproducible);
5. measure `hf_excess = delivered HF − NAM HF` (−0.12…−0.16 dB, all cells) and set the shelf:
   **0 dB** when |hf_excess| ≤ 0.2 dB, else `−hf_excess` (kept as code, not needed at any cell);
6. build the final cell, render, record its stats and the final record.

The crest/decay **class reference** is derived once from the `ds=16383` row and written to
`table["class"]`; every cell carries it, so the source-class guard cannot depend on which `--ds`
cell is compiled.

Row fields: `cell`, **`ds`**, `p_flat_db` (the flat build's own output band power), `h_ref_db`
(the calibration NAM's H1 transfer — **guard only**), `model` (name+sha256),
`reference_record_db` (the final record), `record_kind: "band_power"`, `cabinet: {"1536:2": 0}`,
`level_offset_db` (**0**), `level_solved` (false), `hf_excess_db`, `shelf_db`,
`crest_flat`/`decay_flat_dbs`/`hf_flat_db`/`peak_flat_dbfs`/`out_dyn_flat` (the delivered cell at
that DS: crest **5.964 / 5.922 / 6.292 / 6.476 / 6.639** and decay **−94.3 / −97.4 / −101.7 /
−107.7 / −125.5 dB/s** from 16383 down to 8192), `ss_gain_db` (−0.602…−0.595),
`flat_probe_rms_dbfs` (−21.26), `params`/`param_units`, `guards`.

**The ladder does what `DS` does.** `p_flat` and the delivered stats move with the cell while
the delivered FR stays ~2.14–2.16 dB and the level ~−0.8 dB, because the record is always
recomposed against the `p_flat` measured *at that cell*: 18-log **2.162 → 2.139**, 1/24
**0.771 → 0.823**, crest **5.964 → 6.639**, decay **−94.3 → −125.5 dB/s** (16383 → 8192).
`--ds` is therefore a **tail/dynamics** control, not a tone control: each cell is checked against
its own compiled row by building Mesa 1 and rendering it (the delivered metrics match the row to
0.001 dB), and a DS-pack source can be built at the cell the owner chose.

**Cab rows (`table["cabs"]`).** One row per (asset, `--ds`), written offline per asset and
`--ds`: `id`, `kind` (`preset`|`flat`),
`ds`, `asset{name, path, sha256, blocks{0x31,0x41}{bytes, md5, schema}}`, `cabinet
{"1536:0":1,"1536:2":1}`, `split: "R_amp = p_nam - p_flat(cab)"`, `p_flat_db` (**cab-on** flat
build), `reference_record_db` (`p_nam − p_flat(cab)`), `level_offset_db` (0), `shelf_db` (0),
`hf_excess_db`, `param_units` (the cell's own amp/input units), `delivered` (18-log, 1/12, 1/24,
200–800, crest, level, peak, clip, HF), `cache` (flat/split cell tags, slot md5s, the `0x21`
read-back, bank provenance). The **five cab-off cells are untouched** by a cab compile (values
identical) and a cab-off recompile with `--append` keeps the `cabs` list. **No fallback:** a
requested `--ds` with no cab row is refused.

### 2a. Metadata: the rig carries the NAM's own identity (2026-12-12)

The string slots a template rig carries are exactly what the Profiler displays.
The converter now writes the **string slots** from the NAM's metadata (`src/nam2krig/krig_meta.py`; the events are
`F0 <len> 00 20 33 00 00 03 <addr> <text> 00 F7`, so the writer re-serialises the track and fixes the length):

| slot | value |
|---|---|
| Rig Name | `metadata.name` |
| Rig Author | `metadata.modeled_by` |
| Rig Date | **the model's own date** (not "now" — a build must stay byte-deterministic) |
| Rig Comment | `NAM <file> / <author> / <gear_model> / cab baked, cab module off` (or `DI, no cab`) / rate |
| Amp Name, Amp Author | `gear_model` / `modeled_by` |
| Cabinet Name | `NAM cabinet (baked)` for an `amp_cab` model, empty for a DI |

**`--no-metadata`** leaves the template's own string slots untouched. Consequences, stated:
`Mesa 1` shipped default (cab auto) is **sha256 `aad58162…`** with metadata, **`3cdb5f5e…`** with
`--no-metadata`; the **archival** build (`--gain flat --cell high --cab off`) → **`1dfe3d47…`**. The audio is identical either way.

**Why the cab is off even when the model has one:** a NAM's cabinet is not separable (there is no IR in the file),
so its **magnitude is baked into the record** and the cabinet module stays off (Direct Amp). The comment says so,
so the rig is self-describing. A DI model (`gear_type: amp`) gets a cab-off build — that is the
correct build for it, not a bug.

### 2b. Seeing the metrics, and the static-EQ knob

**`--verbose`** prints the table of every quantity the build decided on — rail slope, the class gate's playing-level
H3, the cell and clamp, the Gain law's value/residual/offset, the composed record's range, the automatic fit, the
guard `d`/mean/rms, the far-build score, the hot-row switch, the encoder read-back — with the **rule** and the
**decision** on each line. The same list is written to the report as `decisions` (machine-readable), so a batch
log can be audited without the console.

```
$ nam_to_krig --nam "Amp.nam" --out amp.krig --verbose
metrics (--verbose) — what the build decided on and what it did
  group   metric    value                             rule                          decision
  rail    slope     +0.211 dB/dB                      railed if slope < 0.7         ok
  class   H3@play   -41.77 dBc                        gate -6.5 dBc                 clean first
  cell    cell      clean (h3)                        auto cascade, clamp = unresolved resolved
  gain    Gain      6750                              law A^-1(target) + fixed point h3
  ...
  switch  hot row   score 1.00 >= 0.70                clean cell -> hot knee row     applied (ds 12288)
```

**`--record-eq-json PATH`** adds a fixed correction to the composed record: `{"hz": [...], "db": [...]}`,
interpolated at the record's 86.13 Hz bins, **mean-centred over 86 Hz–8 kHz** (the record's absolute level is a
compressor-drive control, so the level must not move), flat outside the points. It exists because the record *is* a
magnitude curve, so a static EQ is something it can carry. Provenance: `record_eq` (points, range, mean removed).

## 3. Acceptance (measured, not tuned)

Converted `fixtures/Mesa 1.nam`, rendered the produced rig at 44.1 kHz and scored it against the
NAM's own render on the same grid. **Bar = the pre-registered upgrade
table** (not moved):

| metric | bar | **old H1 design** | **band power** | pass |
|---|---|---:|---:|---|
| 18-log 60–8 k | ≤ 2.40 | 3.76 | **2.162** | ✅ |
| 1/12 100–8 k | ≤ 2.90 | 3.61 | **2.719** | ✅ |
| 1/24 3.5–8 k | ≤ 0.90 | 1.27 | **0.771** | ✅ |
| 200–800 | ≤ 4.30 | 4.36 | **4.176** | ✅ |
| crest | 5.964 ± 0.06 | 5.711 | **5.964** | ✅ |
| HF balance | −9.04 ± 0.20 | −8.92 | **−9.04** | ✅ |
| peak | ≤ −12.0 dBFS | −12.40 | **−13.21** | ✅ |
| clipping | 0.000 % | 0 | **0.000 %** | ✅ |
| determinism | identical md5 | — | `fe47428d…` ×2 | ✅ |

Four banks **`computed`**; read-back `0x21` ≤ 0.016 dB rms; `inspect_file` valid, no warnings.
`record_correction_db` is gone; the shelf is 0 (measured `hf_excess` −0.15 dB); the delivered
decay is −94.3 dB/s (not a bar this round). A level-matched listening A/B (NAM, 0.3 s gap)
was produced during development.

### 3a. Owner's ear on v2, and where the residual actually is

Verdict (2026-12-08): **"still a bit bright, and the decay difference is noticeable, but still fairly
reasonable."** The brightness is **not** in any bar this test measures — per 1/6-octave, v2 minus the
NAM (normalised on 200–800):

| band | Δ dB | band | Δ dB |
|---|---:|---|---:|
| 1.0–6.0 k | **−0.2 … +0.7** | 8.0–10.1 k | −0.5 |
| 6.0–8.0 k | +0.1 … +0.5 | 10.1–12.7 k | **+1.1 … +2.4** |
| — | — | 12.7–16 k | **+7.3 … +7.5** |

So the mix is close to the NAM through the mids and the 1/24 band, and **bright only above ~10 kHz**,
peaking at **+7.5 dB at 12.7–16 kHz** — outside both the 4–8 kHz balance and the 3.5–8 kHz fine grid.
The cause is the target's validity, not its arithmetic: the calibration DI carries almost no energy above
~7 kHz (−39 dB at 6.8 k, no HF content at all by 10 k), so `p_nam/p_flat` there is **distortion and
noise, not a transfer**, and the record chases it. The existing "hold the last measured value above
15.5 kHz" looked like the fix, but **it was tested and failed**: the record
above 5 kHz is already a *falling cut*, so holding re-brightens by **+31.76 dB** worst. And the record
**cannot reach the floor**: a −20 dB cut at ≥10 kHz delivers 20 dB at 10–12 k but **0.4 dB at 14.1 k**,
and a second −20 dB delivers **0.00**. **But a post-record EQ can** — `Treble` 8192 → 4096 moves
10–16 kHz from **+4.58/+7.50** to **−2.17/+0.92 dB**, at 18-log **3.11** / 1/24 **4.11**; the tonestack
is too broad, so the targeted lever is a **high-cut after the amp**, not the record. The **decay**
(−94.2 vs −72.4) is not reachable from the record: a clamp test moved HF and 1/24 but not
crest/decay.


### 3b. The cabinet-enabled path (`--cab auto|on|flat`), and what it costs

**`--cab auto` is the default since 2026-12-12** (reproducing the legacy krig shape). A
**cab-in** source becomes a cab-on rig — a real, swappable cabinet asset in `0x31`/`0x41`, the amp
record derived subtractively — and a cab-out (DI) source stays Direct-Amp. The class is the
corpus' **measured** rule (the rendered 5–10 k / 1–3 k ratio against the gain trend; the constants
live in `nam_to_krig.py`): `cab_in` when the residual is ≤ −6 dB. `gear_type: amp` is a
**hard cab-off**, because the rule alone calls a clean DI amp "cab_in" (the owner's `Clean 19 DI`
reads −8.3 dB, and a DI built cab-on needs a +48 dB record); both signals must agree on cab-in.
An explicit `--cab-preset` with `auto` forces cab-on with that asset. The class, the residual and
the chosen path are printed and recorded (`cab_auto` in the report).

`--cab off` is §3: the cabinet stage is off and one computed record in `0x21` carries the whole
response — the direct-amp realisation, the right build for a DI, and the cab-off stage of the archival
configuration (`--gain flat --cell high --cab off`).
`--cab on --cab-preset PATH` ships a **real cabinet asset** instead: `0x31`/`0x41` are the
preset's own records, verbatim, and only `0x21` is derived.

**The `Gain` law works in this path** (2026-12-12). The asset's contribution
`C = p_flat(cab) − p_flat(cab off)` is Gain-independent (measured to 0.5 dB over 0.34–8.6 kHz at
four Gains) and `--ds`-independent (0.009 dB rms, the table's `cab_path` offset), so the per-`Gain`
flat row composes: `p_flat(cab, G) = p_flat(G) + C`.
The law's H3 offset is taken on the **cab-off** curve (the delivered response is `p_nam − p_flat(G)`,
so `C` cancels in the product) and the *written* record carries `−C`, which the cabinet bank
multiplies back. Before this the law was refused cab-on and every cab-on build fell back to the
fixed `Gain` 12000 — so the clean cell, `--hot-clean` and the per-source drive were all lost on
the cab path.

**What it costs, measured on `Mesa 1`** (44.1, the project's scorer):

| metric | cab-off (Direct-Amp) | cab-on (default asset) |
|---|---|---|
| 18-log 60–8k | **2.16** | 3.43 |
| 1/12 100–8k | 2.72 | 3.22 |
| 1/24 3.5–8k | 0.77 | **0.58** |
| 200–800 Hz | 4.18 | **3.93** |
| 300 Hz–1 kHz | 1.48 | **1.00** |
| 443 Hz tooth | +1.24 | **+0.18** |
| crest (whole-file) | **5.90** | 6.69 |
| ear distance (time-varying metric) | 6.36 | **6.26** |
| peak | −13.3 dBFS | −11.7 dBFS (0 % clip) |

**The 18-log penalty is entirely below ~200 Hz**: the cab-on path applies the 256-bin pair
(86.13 Hz bins) where the cab-off path has a 128-tap FIR. Above 250 Hz the cab-on build is better
on every grid. The ear's time-varying distance — the metric that tracks the ratings — is a wash.

On a **six-source sample** (all six build):
18-log **+0.2…+0.5 dB** worse (one bass amp +1.9), 200–800 mixed, ear distance **better on 3,
worse on 3** (all within ±0.3 dB except the bass amp, −1.26). The record's span *shrinks* on 12/12
sampled sources (the asset removes a cab-shaped term): e.g. 77.5 → 51.6 dB, 38.7 → 10.4 — so the
cab-on build is **more** representable, not less.

**Why it needs its own measurement.** The two paths realise the record differently (cab off
applies an FIR branch; cab on applies a 256-bin magnitude curve). A record measured cab-off
replayed cab-on is **9.7 / 18.4 dB** off (duplicate banks) and **6.3 / 8.3 dB** (sentinel-DC
duplicate), so each cab row carries its **own** flat measurement:

```
R_amp = p_nam - p_flat(cab)          fixed 0 dB level offset, no shelf
```

`p_flat(cab)` is the band power of a **flat amp record with the cab asset already in
`0x31`/`0x41` and the cabinet stage on** (`1536:0 = 1536:2 = 1`). It is compiled offline once per
(asset, `--ds`) by the development compiler.

Conversion measures nothing beyond the NAM and the DI: the preset's **sha256** selects the row, and a missing
row, an uncompiled preset, or a preset whose `0x31`/`0x41` md5s differ from the compiled ones is
**refused** (exit 2) rather than measured. `--cab flat` needs no preset: it selects the row with
`kind: "flat"` (compiled from the flat-unity IR preset), i.e. the cabinet stage on with a neutral
cabinet record.

**Bank provenance.** `0x21` and `0x11` are `computed`. `0x31` and `0x41` are **`asset`** — a
cabinet preset is an **IR-like input we choose to ship**, recorded by name and sha256, not a
source profile: the builder refuses any asset file that also carries amp banks (`0x11`/`0x21`),
so a rig cannot be laundered through this path, and the no-source-copy policy is untouched.
**In this mode `0x41` is the cabinet's companion record, not `:= 0x11`** (the cab-off convention).

**Delivered, `Mesa 1`, 44.1 kHz, `--ds 16383`, cabinet on** (same grids as §3):

| build | 18-log | 1/12 | 1/24 | 200–800 | crest | level | peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `--cab off` (v2 reference) | **2.162** | 2.719 | 0.771 | 4.176 | 5.964 | −0.79 | −13.21 |
| `--cab on`, `MesaOversizedSM57VR2` | 3.426 | 3.224 | **0.578** | 3.929 | 6.650 / **2.790** | −0.43 | −11.74 |
| `--cab on`, `MesaOversizedSM57VR2`, `--drive cool` (§3c) | 3.459 | 3.241 | 0.512 | 4.089 | **5.798** | −0.40 | −12.95 |
| `--cab flat`, flat-unity asset | 3.125 | 2.760 | 0.637 | 3.801 | 6.759 | −0.50 | −11.76 |

Every build is **clipless** (`|x| ≥ 0.9999`: 0.000 %) and the `0x21` read-back is ≤ 0.016 dB rms;
the cab blocks are md5-equal to the preset's. Cab-on beats cab-off on the two **fine** grids
(1/24, 200–800) and loses on 18-log/1/12.

**Format facts that matter on this path** (measured during development; a source profile's `0x11`
may never be copied — that is exactly the donor-dependence the policy forbids): the `0x21`
**header** is inert in this method (0.5 vs 1.0 identical to 3 decimals, because `p_flat` and the
split share it); the **DC field** must stay the flat unit `1/128` — it selects how the two record
banks fold (**weights 1.0/1.0** at the flat unit, measured to 0.003 dB on two assets; a sentinel
convention folds 0.6/0.4 and misapplies the amp record: 1/24 **3.88**, level **+5.5 dB**); and
`0x11` is a real **FR** lever here (see §3c).

**A missing `(asset, --ds)` row is composed, not refused.** The asset's contribution
`C = p_flat(cab) − p_flat(cab off)` and the device's per-`DS` path offset are separable (the drift is
asset-independent to **0.009 dB rms**), so `p_flat(cab, ds) = p_flat(cab off, ds) + C(asset) +
offset(ds)`; the composed record reproduces the compiled `ds 8192` row to **0.0082 dB rms**. Only an
asset that has never been compiled is refused.

Provenance records all of it: `<out>.json` `cab` = `{mode, cabinet, asset{name,path,sha256,blocks},
row{id,ds,kind,composed,measured_ds,p_flat_row,split,level_offset_db,delivered,hf_excess_db},
  banks{0x11:computed,
0x21:computed, 0x31:asset, 0x41:asset}}`, and `<out>.provenance.txt` carries
`cab=on asset=… sha256=… row=… p_flat=… split=R_amp = p_nam - p_flat(cab)`. The refusal report
(`nam-krig-build/2`) carries the same `cab` block, so a refused run still says which asset and row
were in play.

### 3c. The pre-shaper drive bank `--drive flat|<id>`

`0x11` is the **pre-shaper drive filter**: a frequency-dependent gain applied *before* the amp
shaper, i.e. a stage of its own (a constant ±6 dB moves the whole H3-vs-output curve 6 dB along
the input axis with the rail unchanged). The record cannot change the harmonic distribution; this
bank can. The shipped default is **`flat`** (a computed neutral bank) and needs no row.

**A drive row is a second flat measurement.** Because the bank sits *before* the shaper, its
`p_flat` is different from the flat bank's (the shaper is nonlinear), so a drive row carries its
own 256-bin `p_flat_db` and `reference_record_db`, compiled in the path it will be played in —
per `--ds` cell and per cab asset, exactly like `p_flat` itself:

```
R = p_nam - p_flat(D)                fixed 0 dB level offset, no shelf
```

`p_flat(D)` is **source-independent** (a property of the cell, the path and the bank), so one
compiled row serves every NAM; conversion measures nothing beyond the NAM and DI. Rows are compiled
offline per (`--ds`, cab path) by the development compiler.

The table carries a top-level `drives` list of
`{id, description, recipe, bins_db[256], rows[{id, ds, kind, asset_sha256, p_flat_db,
reference_record_db, level_offset_db(0), shelf_db(0), hf_excess_db, param_units, delivered,
cache}]}`. The five cells and the cab rows are untouched by a drive compile, and a `--drive`
build keeps them intact. **No fallback:** an unknown id, or an id with no row for the selected
`--ds`/cab, is a refusal (exit 2) that names the compile command.

**Convention:** the bins are encoded with the computed neutral header and the flat DC unit; the
`0x11` header is **measured inert** (four header variants give bit-identical audio) and so is the
`0x11` DC field (≤0.001 on every metric). Cab-off also writes `0x41 := 0x11` (measured
bit-identical to a flat `0x41`, kept by convention); cab-on keeps `0x41` as the cabinet companion.

**The shipped row is `cool`**: a global **−6 dB** pre-shaper pad plus **−6 dB at 1 kHz** (raised
cosine, half-width 1 octave). It is **opt-in, not the default**, and the table row carries the
for/against:

| build (`Mesa 1`, 44.1 kHz, `--ds 16383`, cabinet off) | 18-log | 1/24 | crest | level | peak |
|---|---:|---:|---:|---:|---:|
| `--drive flat` (default, v2) | 2.162 | 0.771 | 5.964 | −0.79 | −13.21 |
| `--drive cool` | **2.138** | **0.721** | 6.008 | −0.78 | −13.16 |

Cab-on (`MesaOversizedSM57VR2`, §3b's table): 3.459 / 0.512 / **5.798** / −0.40 / −12.95.

**The evidence, honestly.** On the pre-registered test set it meets B1 on **2 of 3** sources
by crest error (Mesa 1 cab-on **−0.78**, Peavey 5150 **−1.13**, JCM800 **+0.02**), with every
18-log/1/24 change inside ±0.05 dB and no clipping. It is **not a population improvement**: on 30
unseen held-out captures (cab off) the crest error moves **−0.21 units on average** (15 better /
10 worse; worst +0.91), 18-log **−0.003**, 1/24 **−0.07**, with 0 bar violations; on the owner's
independent extra batch the mean is **≈0** (18-log worst +0.42, 2 bar violations) because those
flat builds are already better crest-matched. The change tracks the **delivered** crest error
(r −0.5…−0.7): it helps a build that is > ~1.5 units over-crested and hurts one already within
~0.5. That characteristic needs a render, so no conversion-time rule can select on it (and the
NAM's own crest is anti-correlated: a `crest`-keyed row would be a fitted artefact). It **moves
the shaper onset −6 dB**, which conflicts with the cell's knee alignment, so it is exposed as a
user override and must not be made the default. Bounds: the bank cannot act below 86 Hz; the crest
sign is source-specific.

### 3d. Per-NAM `Gain` from H3 (`--gain h3`, opt-in)

`Gain` is the one non-record knob whose response is invertible: `A(Gain)` (delivered H3 at **−64 dBFS,
1.1 kHz**) is a **single curve** on the test sources (additive interaction 0.006 dB), **29 points over
`Gain` 0…16000**, **−67.40 … −9.26 dBc**, per-source level spread **1.9 dB**. It is **not monotone at
7000→7100**: `A` **drops 4.75 dB**, so targets in `A ∈ [−55.08, −50.33]` have **two** Gains and are
**refused**; elsewhere it is two monotone segments (`[0…7000]`, `[7100…16000]`). The law is

```
Gain = A^-1(H3_target - offset(G))            offset(G) = record(3 kHz) - record(1 kHz)
R(G) = p_nam - p_flat(G)                      (per-Gain flat record)
```

with `H3_target` from a **1.2 s 1.1 kHz NAM-core tone at −64 dBFS** (source-only). `R(G)` is a **fixed
point** (4–5 iterations; oscillation is a refusal) and makes the delivered band power `p_flat(G) + R(G) =
p_nam` **by construction**; the law's FR cost is **≤0.14 dB** (it was up to +1.17 with a fixed record).
The shipped segment is **`Gain` 4000–16000 minus the ambiguous band**; outside it, or for a two-Gain
target, or for `--cab` ≠ off / `--drive` ≠ flat / `--ds` ≠ 16383, the tool **refuses**. Only
`1280:4/13` move; the four banks are bit-identical to the fixed build and the default build
(`fe47428d…`) is unchanged. Provenance: `gain_row`, `record_gain`, `p_flat_row`, `iteration`,
`h3_target`, `offset`, `reference_level`, `predicted_residual`, `predicted_fr_cost_db`.

**Reachability is the bound.** The five reachable test sources land within **±0.91 dBc**; the three
hottest want 0.6–3.4 dB more H3 than `A(16000)` (the rail). **The clean class is a playing-level drive
bound:** at −30 dBFS the krig is railed (delivered H3 **+2.8…+4.9 dBc**, `Gain`/`DS` move it ≤1.8 dB)
while the clean sources sit **27.9 / 50.1 / 75.7 dB** below it; the −64 reference **understates**, not
overstates, the gap. `DS` is a real pre-shaper drive at −64 (15.97 dB, ≤0.11 dB FR) but is **not
additive with `Gain`** (18.4 dB spread) and cannot unrail — a 2-D `(Gain, DS)` trade within the reachable
class, **not shipped**.

## 4. The guard (per-source-model; the envelope **warns**, `--strict-envelope` refuses)

> **Policy change 2026-12-09.** The characteristic envelope below is now a **warning by default**. The
> scale listening test rated **19 of 23** conversions 7–9 (median 8) and **7 of the 10** guard-refused
> sources 7–9 with **0** false accepts, so a
> distance from the Mesa-1 calibration is not "we know it will be bad". The tool prints `WARNING:` for
> every envelope test, records `guards.policy = "warn"` / `guards.envelope_warning = true`, and converts;
> `--strict-envelope` restores the old refusal, `--force` converts silently and marks the record
> `overridden`. Re-run on the same 23 sources: **23/23 build, 7 envelope warnings, 1 rail warning, 0
> refusals**. What still refuses is only what is **known**: a record that cannot fit the 7-bit bank
> (`Refusal`, and the stale rig is deleted), input/format failures, and `--strict-*`.


A new NAM is converted with `R = p_nam_new − p_flat(cell) + 0 dB`. There is **no per-source level scan**:
a fixed 0 dB offset beats every fit on 30 unseen captures (100 % within 1 dB, max 0.82 dB).
`p_nam` is measured on the DI you pass (`--di`), so the record depends on the stimulus it is derived on. The
calibration was done on TONE3000's `Power Thrash - Guitar.wav`, which is **fetched, not bundled**
(`python3 fetch_reference_di.py`, MIT, © 2026 TONE3000); any other DI is legitimate but is a different
measurement. The **operating point** is
fixed, so the tool **measures** the calibrated **characteristic envelope** (a warning by default,
see the policy box above):

| guard | definition (86 Hz–15.5 kHz) | limit |
|---|---|---:|
| `model_d_db` | `rms(H_nam − h_ref)` | **6.0 dB** |
| `record_mean_shift_db` | `mean(record − reference_record)` | **±4.0 dB** |
| `record_rms_dist_db` | `rms(record − reference_record)` | **8.0 dB** |

plus the class envelope (small-signal gain ±8 dB, crest ±1.0 of **5.964**, decay ±35 dB/s of
**−94.26**). The crest/decay reference is `table["class"]`, derived from the `ds=16383` row and
**cell-invariant**, so `--ds` does not change which sources are admitted. `--strict-envelope` refuses on any of them; `--force` prints every overridden guard and records
values/thresholds/reasons in `<out>.json` and `<out>.provenance.txt` (which also records the record
kind, cabinet policy, level offset and shelf).

### 4b. Railed sources warn; `--strict-rail` refuses

After the NAM render the tool runs `src/nam2krig/nam_source_check.py`: the same NAM rendered twice
on the DI, at a −20 dB reference and 6 dB below it. If the output falls by **less than 1 dB**
for the 6 dB cut the source is **railed** — its output does not respond to its input, so a
linear record cannot be its transfer function.

**By default railing is a warning, not a refusal.** This is the same policy as the
listening pack: a hot high-gain NAM is railed at playback level, which is the normal state
of most such models (at the raw DI even `Mesa 1` is railed; it reads "ok" only at −20 dB).
The converter prints

```
WARNING: this model's output does not respond to input level — it is railed;
a linear record cannot be its transfer function, so expect a poor transfer
measured: output fell 0.85 dB for a 6 dB input cut (slope +0.142); …
continuing: railing is a warning (pass --strict-rail to refuse)
```

and **continues**. The measurement is recorded as `rail_railed` plus the `rail` block
(`status: "warning"`, `values.delta_db`, `values.slope_db_per_db`, the reference level and
threshold) in `<out>.json`, and as `rail=warning rail_railed=true delta=… slope=…` in
`<out>.provenance.txt`.

`--strict-rail` turns it back into a refusal (exit 2):

```
REFUSED (--strict-rail): this model's output does not respond to input level — it is railed;
a linear record cannot represent it, and this will not translate
```

The refusal is written to `<out>.json` (`status: "refused"`, `reason: "railed source"`, the
`rail` measurement) and to `<out>.provenance.txt` (`rail=refused rail_railed=true …`), so the
reason survives the exit status. `--force` still overrides — with `--strict-rail` it
converts and records `overridden=` plus the measured slope; with the default policy it
changes nothing about the rail. The check uses only the NAM core and `ffmpeg`, and a
`--record-json` run (offline/tests) skips it. Measured examples: Fortin Cali DI **−0.85 dB**
(warning by default, refused under `--strict-rail`), `Mesa 1` **−1.42 dB** (ok). The `--force`
guards are unrelated to this policy.

### 4c. Coverage history: why the envelope warns instead of refusing

Measured on **179 real NAMs** (cab off, `--ds 16383`, bars unchanged):

* under the original **strict** policy the guard accepted **0 of 179** — every refusal was the
  coverage/class block (no input or format failures), and 177/179 were >6 dB from the calibration
  model's H1 transfer. In effect the strict guard asked "is this Mesa 1?";
* a **forced** build of the same sources met every FR/loudness/peak/clip bar in **81/179 (45 %)** —
  so the record method generalises better than the guard;
* **the guard rule cannot be re-derived from results**: no single threshold reaches ≥5 WITHIN at
  ≤5 % OUTSIDE on held-out families (AUC 0.65–0.70; 0 false accepts, **81 false refusals**), and a
  fresh-30 validation accepted 1 (which was outside) while refusing 20 WITHIN;
* the ear confirmed the guard over-calls: of 10 guard-refused sources, **7 rated 7–9**, with **0**
  false accepts among the converted ones — which is why the envelope is now a **warning** (the
  policy box in §4), not a refusal.

**What this means for a user:** the tool is a **per-source-model** converter — a source far from
the calibration is warned about, and its result should be judged by the warning, not assumed good.
The 1/24-octave failures are the capability lever, not the guard.

## 5. Files

| file | purpose |
|---|---|
| `nam_to_krig.py` (repo root) | the converter (band-power record, `--cab auto/off/on/flat`, guards, far-build score) |
| `src/nam2krig/build_rig.py` | the audited four-bank builder (`four-bank-build/3`; computed / asset) |
| `src/nam2krig/krig_events.py` | this repository's own `.krig` reader (parameter + blob read-back) |
| `src/nam2krig/dsp_utils.py` | self-contained DSP helpers (band power, shelf, decay) |
| `src/nam2krig/far_score.py` | the far-build warning score |
| `src/nam2krig/krig_meta.py` | rig metadata string slots from the NAM's identity |
| `src/nam2krig/nam_source_check.py` | the rail check (NAM core + ffmpeg only) |
| `src/nam2krig/n1_measure.py` | NAM measurement helpers |
| `src/nam2krig/build_published_krig.py`, `decode_amp_blob.py`, `decode_amp_record.py`, `decode_cab_record.py`, `normalize_amp_record.py`, `cab_encode.py`, `write_krig_parameters.py` | the krig writer and record/blob codecs |
| `src/tonekemper/` | the read-only format inspector (structural validation) used at S0 and S5 |
| `char/table.json` | the compiled characterisation table (§2) |
| `tests/` | unit + fixture tests; fixture-dependent tests skip when inputs are absent |

The converter is asserted standalone by `tests/test_nam_to_krig.py::StandaloneGuardTest`: every
import in a shipped module must be stdlib, numpy, or local code, and the render stage may execute
only the NAM core and `ffmpeg`.

## 6. Architecture

Rows are **per source model** at **one device cell per `--ds`**. The shipped table holds the five
`--ds` rows; rebuilding any of them (that cell's `p_flat_db`, the band-power target, the shelf and
its delivered stats) is an offline development activity — conversion itself is standalone. Extending
to a new *calibration* model is the same offline compile with a different NAM. A **general**
converter would still need an **operating-point grid** and a per-cell record derivation, and its
`ss_gain` selection rule does not validate — so neither is shipped.

## 7. Out of scope (stated, not hidden)

- **Operating-point grid / `ss_gain` rule.** Not shipped (does not validate).
- **Sources far from the calibrated family** are warned about, not refused (§4); judge them by the
  warning — `--force` converts silently and is not a quality claim.
- **The clean cell has a reach.** A very hot source on the clean cell can still be too clean;
  `--hot-clean` (default) rebuilds far-scored clean sources on the hot knee row.
- **Non-44.1 kHz.** Only a 44.1 row exists.
- **Multi-level records.** One DI/operating level.
- **`0x11`.** Flat by default; one compiled **opt-in** row (`--drive cool`, §3c) exists. The bank
  is worth up to **0.46 dB** of 18-log on the cab-on path, and its crest effect is **source-
  specific** (a −6 dB HF shelf helps Peavey/MesaDR and hurts JCM800/Mesa cab-off), so no default
  is set and no per-source selection rule is fitted.
- **A per-family cabinet map.** `--cab on` takes the preset the caller names; there is no
  measured source→cabinet selection, and a NAM's cabinet is not separable (say so, every time).
- **`CabHighCut` / any cabinet post-EQ.** Not applied.

## 8. What would change the conclusion

- The **Phase-B grid** with a usable onset coordinate (not `ss_gain`), plus a per-cell record
  derivation, would let a source's own dynamics select its cell.
- A **`0x11` selector** keyed on a measurable characteristic that predicts the crest sign (the HF
  shelf helps the 5–8 kHz-hot sources and hurts the rest, but JCM800 breaks the monotone rule), or
  a corpus-scale fit — measured during development; no such characteristic exists at this grid.
- A **hardware profile of this amp** — the only same-instance discriminator.