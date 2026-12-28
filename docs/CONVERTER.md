# NAM to Kemper converter reference

For installation and a first conversion, see the [README](../README.md).
This guide explains the default validated conversion path and carries the
legacy pipeline reference for task 94 and its focused tests.

## Default conversion path (93G)

Ordinary CLI and Python conversions route to the validated single-cell pipeline
for both Direct and C80 rigs, with no strategy flag, service injection, emulator
or research data required:

- CLI: the installed `nam2krig` console command and the repository
  `python3 nam_to_krig.py` share one parser and presenter. `python -m
  nam2krig.single_cell_cli` remains a supported module invocation.
- Python: `nam2krig.converter.convert(request)` keeps its historical `int`
  calling convention (returns 0 for normal/warning, raises `Refusal` for a
  refused/error outcome) and routes to `nam2krig.single_cell_pipeline.convert`,
  which returns the full `BuildResult`, warnings and trace. `--single-cell` /
  `Request(single_cell=True)` is a compatible redundant spelling; the default
  `Request(single_cell=False)` also routes to the validated pipeline. Nothing
  falls back to the legacy converter.

The pipeline validates the model, stimulus identities, table and packaged
calibration assets; renders the NAM at 48 kHz and resamples to the 44.1 kHz
Kemper grid with ffmpeg/soxr; measures dense compression knees and retries;
resolves the Direct/C80 route; selects and links effective Gain, written Gain,
DS and Definition from source evidence; builds and encodes the drive correction,
predicts the shared driven-minus-neutral response at the selected coordinates,
composes and protects the record, writes the rig from first-party defaults,
verifies readback/metadata/checksum and publishes the rig and versioned JSON
report atomically.

### Requirements and compatibility decisions

- Supported inputs/options: 48 kHz NAM, output rate 44100, the pinned reference
  DI441 (`fixtures/di441.wav`) and probe (`fixtures/probe.wav`), the pinned
  packaged table/calibrated assets, `--cab auto|off|on` (with the validated C80
  preset bytes for `on`/explicit preset), `--instrument`,
  `--strict-rail`, `--no-metadata`, `--verbose`, `--json`, `--work`,
  `--nam-core`, `--single-cell` (redundant) and `--strict-record` (already
  enforced by the pipeline's 42 dB ceiling refusal). `--rate` must be 44100 and
  `--ds` must be the validated 8192 default rung. The default `--table` resolves
  to the packaged table when installed and to `char/table.json` in a checkout.
- Incompatible legacy options are parsed and refused clearly with a structured
  JSON refusal report, exit status 2 and no new rig: `--dense-drive`,
  `--no-dense-drive`, `--drive-correction`, `--gain` other than `auto`,
  `--cell` other than `auto`, `--fixed-gain`, `--clean-ds`, non-default
  `--hot-clean`/`--hot-clean-cut`, `--h3-offset-db`, `--drive` other than
  `flat`, non-zero `--volume-db`, `--gate`, `--record-json`, `--record-eq-json`,
  `--record-fit`, `--fit-record`, `--strict-envelope`, `--force`, `--container`,
  `--asset-root`, `--cab flat` and custom/flat cabinet presets. This is a
  deliberate compatibility change from the old automatic converter: options
  that only existed to select/alter legacy strategies have no equivalent in the
  validated pipeline and are never silently ignored or used to trigger a
  fallback. Custom DI/probe paths and non-48 kHz NAMs are refused by identity or
  rate validation instead of being silently recalibrated.
- Exit behavior: 0 for normal/warning builds (warnings still publish the
  verified rig), 2 for refusals (reason printed once, no new rig, existing
  outputs preserved), 1 for I/O errors. Programmer errors propagate.
- Presentation: default stderr shows grouped actionable warnings, one concise
  line per distinct issue; routine diagnostics are recorded in the JSON report
  and printed with exact values only with `--verbose`. The raw report schema is
  `nam2krig.single-cell.build/1`; `status` and `warning_count` preserve all raw
  warning events even when the derived presentation classifies them as
  diagnostics only.
- The legacy converter code remains in the package for task 94 and its focused
  tests only. It is not reachable from the ordinary CLI/API defaults.

## How conversion works (legacy pipeline reference)

> The legacy automatic converter below is retained for task 94 and focused
> tests. Ordinary conversions use the validated single-cell path above; legacy
> strategy options are refused as listed above.

The converter matches two properties of a NAM model: the distribution of output
power across frequencies and the amount of distortion at selected input levels.
A **cell** is a set of amp parameters with a measured response. A **record** is
the frequency correction written into a profile bank for that cell.

1. Validate the model, input recording, rig template and calibration data.
2. Play the dry recording (DI) through the NAM at its native 44.1 or 48 kHz.
   Resample to 44.1 kHz with ffmpeg and soxr. Separate probe and tone renders
   measure small-signal gain, level sensitivity and harmonic distortion.
3. Choose a cabinet path, cell and Gain. Compute the record relative to
   the measured response for that combination.
4. Check calibration limits and fit the record into the available range.
5. Apply frequency-dependent drive on eligible automatic amp-and-cab rigs.
6. Write the rig, read back the banks, check the structure and add metadata.

A mixed track or isolated wet stem cannot substitute for the NAM. The converter
needs to vary the input level and compare outputs on the same dry performance.
It has no input mode for dry/wet pairs.

### Characterisation table

[The table](../char/table.json) contains measurements made offline. Each row
describes the device’s output with a flat record, including the effects of
the selected controls. Additional rows describe cabinet presets, drive
filters and how output changes with Gain. Conversion reads these measurements
without running the device or searching for settings.

The shipped cabinet rows cover the generated first-party
`synthetic-generic-4x12-v1.kpreset` preset and the generated
`synthetic-flat-control.kpreset` control at every DS rung. `tools/synthetic_cabinet.py`
reproduces those preset files byte-for-byte from the sanitized
`tools/synthetic_cabinet_manifest.json`; it does not measure calibration. The
cabinet contribution rows and fine responses in the table were measured offline
and are frozen separately. Legacy third-party cabinet presets and their rows are
not bundled.

`--table` selects another compiled table. Its sample rate must match `--rate`.
The table compiler and the tools used to render rigs for evaluation are
outside this repository.

### Computing the record

For each frequency bin, the target correction in dB is

```text
R[k] = 10 log10(P_nam[k] / P_flat[k])
```

Here `P_nam` is the model’s output power on the DI and `P_flat` is the
flat-record output power from the selected row. The shipped rows use zero
level offset and zero shelf. Output power includes energy from distortion
that a linear transfer estimate can miss. The converter uses the linear
estimate (H1) separately to check similarity to the calibration model.

The estimator uses seconds 2–15 of available audio. The 256 bins are spaced
44,100 / 512 ≈ 86.13 Hz apart. Bin zero stays at 0 dB. Above 15.5 kHz the
estimator holds the last measured value.

The player does not interpolate those 256 bins linearly: it synthesises a
minimum-phase FIR from the log-magnitude curve. The default record is still the
point-sampled target above. An opt-in experiment, `--record-fit`, fits the 256
record values against a finer target (1/12 octave, 60 Hz–15 kHz) through that
response model, using the per-Gain fine flat response (`p_flat_fine_db`), the
cabinet asset's measured fine response (`cab_response_fine_db`, added when the
cabinet is on) and the measured lowest-bin response. If a requested cabinet
asset has no fine response at the selected DS rung, `--record-fit` refuses
visibly instead of silently skipping the refinement. In a 12-item blind
listening pack the ear found the difference small and did not prefer it
(resolved old 5 / new 3 / no preference 4), so it is not the default.

Changing `--di` changes the numerator while the table’s reference stays fixed.
In a comparison of three performances across three models, the record changed
by 0.5–1.1 dB for driven sources and 1.6–2.8 dB for a clean source.
Use the reference DI when comparing settings.

## Choosing settings

### Frequency-dependent drive

> Default-path note (93G): the validated single-cell pipeline always measures
> 40 knee bins, builds the drive correction and predicts its effect for both
> Direct and C80. `--dense-drive` and `--no-dense-drive` are legacy options and
> are refused by the default path; the legacy description below is retained for
> task 94.

```sh
python3 nam_to_krig.py --nam "path/to/Amp.nam" --out out/dense.krig --work out/dense-work
python3 nam_to_krig.py --nam "path/to/Amp.nam" --out out/stock.krig --no-dense-drive --work out/dense-work
```

Frequency-dependent drive runs by default after automatic Gain selection. It targets 48 kHz NAM
captures where the converter detects a cabinet and selects the supplied
synthetic 4×12 (C80). Keep the default settings, including automatic cabinet
selection. The calibrated Gain ranges are 6000–8000 for the clean cell and
8000–13500 for the high cell. Each cell has its own calibration at 8000.

The converter measures compression knees at 40 frequencies from 172 Hz to
3.53 kHz. At each frequency it subtracts the NAM knee from the predicted
neutral rig knee. A positive difference boosts that frequency before
distortion. It tapers the correction above the measured range, encodes the
drive bank (`0x11`), then uses the decoded values to estimate the resulting
tonal change and compensate in the record bank (`0x21`). Gain, volume,
cabinet banks and metadata stay unchanged.

The first conversion took about 24 seconds on the test machine. Reusing
the same `--work` directory reduced that to about 1–2 seconds. The offline
calibration is approximate. Some stress tests showed errors over 4 dB in
individual bands. Use the second command to compare with the original
conversion at the same Gain.

The JSON report records `dense_drive.status` and `dense_drive.reason`.
Direct Amp rigs, manual cabinet choices, unsupported measurements or
out-of-range corrections keep the original rig. For example,
`gain_below_calibrated_range` means the chosen Gain was too low and
`candidate_protection_required` means the new record would need a headroom
cut. Missing or corrupt required calibration data causes a refusal.
Choosing Direct Amp `--drive-correction`, a non-flat `--drive` or
`--record-json` disables automatic dense drive. Explicitly combining
`--dense-drive` with any of these options is an error.

### Gain and cell selection (legacy reference)

> Default-path note (93G): the validated single-cell pipeline selects and links
> effective Gain, written Gain, DS and Definition from measured source evidence.
> `--gain` other than `auto`, `--cell` other than `auto`, `--fixed-gain`,
> `--clean-ds`, `--ds` other than 8192, `--hot-clean` overrides and
> `--h3-offset-db` are refused by the default path; the legacy strategy details
> below are retained for task 94.

H3 is the level of the third harmonic relative to the fundamental, expressed
in dBc. The converter probes the model with a 1,102.5 Hz tone at two levels.

- At −30 dBFS, `--cell auto` tries the high cell first for H3 ≥ −6.5 dBc
  and the clean cell first for lower values.
- At −64 dBFS, the high cell uses H3 to solve for Gain. The clean cell uses
  the playing-level measurement instead.

**Default `--gain auto` is the compression rule** (below): one source-only straight line
`Gain = 179.55 * (-knee) + 736.0` measured from the source's own 220 Hz stepped-swell
compression knee. It has no per-cell law branch: the physical cell is still chosen by the
`--cell auto` H3 cascade above, and the record is composed at the compression Gain in that cell.
On paths where compression cannot compose (a non-flat `--drive`, `--record-json`, `--fixed-gain`),
or if a compression build is refused, `--gain auto` falls back to the legacy chain: the per-NAM
H3 law where available, else the Gain map, else the fixed base Gain. `--gain compression`
forces the compression rule (refuses where it cannot compose); `--gain h3` forces the legacy law.

The legacy H3 solver uses the table’s relationship between Gain and H3. The record
itself changes the harmonic balance by `R[3f] − R[f]`. The solver accounts
for that difference, interpolates the flat response at the chosen Gain and
recomputes the record until the settings agree. Both cells solve Gain
continuously between the compiled rows (the clean cell interpolates its
`A_30` curve and `p_flat(Gain)`, solves the target, and rounds Gain only at
the stored integer field) — Gain is not snapped to discrete steps.

With automatic legacy selection, an unresolved first choice leads to a trial of the
other cell. A high-cell boundary clamp or a clean-cell maximum clamp counts
as unresolved. A clean target below the available range keeps the minimum
Gain. Look for `clamped_at: min` and `shortfall_dbc` in the Gain details.
On one quiet bass model, the fixed setting overshot the H3 target by 71 dB.
Keeping the minimum reduced the measured listening distance from 16.6 to 4.9 dB.

| Option | Effect |
|---|---|
| `--gain auto` | **Default: compression rule** where it can compose, with fallback to the legacy H3 law / Gain map / fixed base Gain. |
| `--gain compression` | Force the single rule over the whole range: Gain from the source's 220 Hz stepped-swell compression knee (one straight-line curve, see below). |
| `--gain h3` | Legacy per-NAM H3 solver. An unavailable or unresolved solution causes a refusal. |
| `--gain map` | Legacy Gain from the source's H3 growth slope (one continuous map, see below). |
| `--gain flat` | Use the base Gain. This bypasses per-model Gain selection. |
| `--fixed-gain N` | Pin the fixed Gain to N and recompose the record at it. A sweep knob for the far class; refused with `--gain h3` / `map`. |
| `--record-fit` | Opt-in experiment: fit the record to the fine band target through the player's minimum-phase response model. Default is the point-sampled 86 Hz-bin record. |
| `--cell high` | Select the calibrated high-gain settings explicitly. |
| `--cell clean` | Require the clean cell and its Gain solver. Skip the high-cell calibration envelope. |
| `--h3-offset-db` | Shift the target for experiments. Negative values request less drive. |

The solver supports both cabinet paths with `--drive flat` and the law's compiled `--ds` rungs.
A different drive filter, another DistortionSense value or a supplied record
makes automatic Gain use the fixed setting.

Where the legacy H3 solver cannot apply (a DS rung with no law, or neither cell resolves the
source), the fallback chain uses the **Gain map**: one continuous function of the
source's own H3 growth slope, measured over 220 Hz tones from -40 to -12 dBFS.

| H3 growth slope (dB/dB) | <=0.11 | 0.13-0.49 | 0.56-0.74 | 0.76-0.88 | 0.92-1.18 | >=1.55 |
|---|---|---|---|---|---|---|
| Gain | 12000 | 8000 | 7000 | 6700 | 6600 | 6000 |

A steep slope means the source stays clean until it breaks; the map gives it less Gain.
The plateau up to slope 0.11 is deliberate: that band has mixed measured preference, so
the map leaves it at the base Gain 12000 (150 of the 215 fallback sources stay there).
A linear interpolation between the nodes is used, clamped at the ends. The map needs the per-Gain record rows at the selected DS rung (compiled for
16383, 14336, 12288); on a rung without them the converter falls back to the fixed
base Gain and says so. `--fixed-gain N` remains the explicit override and composes the
record at N.

**The compression rule (`--gain auto` default / `--gain compression`).** Measures the source's
220 Hz compression knee from a stepped rising swell (−100…−6 dBFS, 2 dB steps, 300 ms/step; the
input level where the output fundamental slope `dL_fund/dL_in` falls through 0.5; a source that
never compresses by −6 dBFS is placed at the clean end). One monotone straight line maps it to
Gain (`y = -knee`):

```
Gain = 179.55 * y + 736.0
```

The line was refitted to the six krig-side Gain-sweep targets (the Gain whose rendered 220 Hz
compression knee matches the source's; I08 is clamped to the clean maximum 8000). The physical
cell comes from the usual `--cell auto` cascade, and the record is composed at the compression
Gain in that cell (clamped to clean 2000–8000 / high 4000–16000). A clean-cell build whose Gain
would clamp at the clean maximum switches to the high cell, except for the extreme-knee snapshot
family (knee below −80 dBFS **and** compression at −30 dBFS at or below 25 dB), which stays in the
clean cell at its clamped 8000. If a switched high-cell build is refused (e.g. the record does not
fit the bank), the converter retries the clean cell. `--gain compression` does not trigger
`--hot-clean`; it composes the per-Gain record in the selected cell and requires per-Gain rows at
the selected `--ds` (high rows exist at 16383, 14336 and 12288; clean rows at every rung). It
requires `--drive flat` and is incompatible with `--record-json` / `--fixed-gain`.

The map came from the metric's own per-source choice on the 215 fallback builds (44
far at the best of a 12000/10000/8000/6000 sweep, 171 near from 12000-vs-8000), and was
then ear-checked: 8 of 8 far pairs preferred the mapped lower Gain, 3 of 3 shoulder
pairs preferred 8000 over 12000, and 8000 vs 6000 was a near tie (2:1 for 8000).
`--fixed-gain` also fixes an earlier defect: at DS 12288 it composed the record from
the 16383 rows — the missing rung's rows are now measured (`gain_flat_ds[12288]`).

### Cabinet selection

| Mode | Result |
|---|---|
| `--cab auto` | Detect whether the model includes a cabinet. Use the shipped generated swappable preset for cabinet models and Direct Amp otherwise. |
| `--cab off` | Put the full response in the amp record and disable the cabinet module. |
| `--cab on --cab-preset PATH` | Enable the specified compiled cabinet preset (missing, changed or uncompiled assets are refused). |
| `--cab flat` | Legacy option; refused by the validated default path (the synthetic C80 identity is not substituted). |

Default-path note (93G): `--cab auto`, `--cab off` and `--cab on` with the
validated C80 preset bytes are supported; custom or flat presets are refused
with explicit refusal codes. Automatic detection compares power at 5–10 kHz with power at 1–3 kHz,
adjusted for the model’s gain. A residual at or below −6 dB indicates a
cabinet. A `gear_type` of `amp` overrides that result and keeps the cabinet
off. Supplying `--cab-preset` with automatic detection forces the preset
for a normal NAM conversion.

A swappable cabinet is an approximation. The converter subtracts the chosen
preset’s contribution when deriving the amp record. It cannot recover the
original cabinet IR from a combined capture. If the result sounds too bright
or dark, compare it with `--cab off` on the same model.

The [preset inventory](../fixtures/README.md) lists compatible files and the
preset regeneration command. The converter checks the preset SHA-256 and
cabinet blocks. A missing local preset or changed file causes a refusal, and an
explicitly requested legacy or unknown preset is refused rather than replaced
with the synthetic default. Where a matching DistortionSense row is absent, the
converter can combine a reference row with the table’s measured cabinet path
offset. If neither is available, it refuses the build.

### Dynamics, drive and EQ

- **Amp Compressor** is **0** on every cell. Measured on the Mesa rig against 16383: **0.19 dB** 18-log,
  0.17 1/12, 0.21 1/24, level -0.45 dB, crest +0.02 at the delivered level -- and the owner's hardware found
  16383 to be the main source of analogue hiss with no audible tone change. The compressor is *not* neutral
  in the law's low-gain region, though: at -64 dBFS the flat cell's H3 moves up to ~19 dB between Gain 4000
  and 8000 (it is a downward compressor with makeup), so the compiled `A(Gain)` keeps its 16383 calibration.
  That is exact where builds actually live: of the 247 high-cell law builds in the corpus, 226 have
  `Gain` >= 11000 (where the compressor moves `A` by <= 0.12 dB), 14 are 9-11k, and 7 (2.8 %) are 6-9k and
  therefore slightly under-driven.
- **`--volume-db N`** offsets the cell's `Volume` by N dB (700 units/dB). A level-only trim: it does not
  change the record or the tone, and it exists so a rig can be matched to another rig's loudness instead of
  cranking the device's output (which adds noise). The default stays matched to the NAM (the design
  invariant) because the corpus already peaks close to full scale: over 760 conversions the delivered peak
  is a median -5.3 dBFS, p90 -2.5, max -0.9 -- a hotter *default* would clip the top decile. Use
  `--volume-db 2..3` to sit at a hot Kemper profile's loudness instead.
- **DistortionSense** (`--ds`) selects **14336** by default (4 dB below the rail, where the owner's
device's analogue hiss is acceptable; the law is compiled at each rung, so the per-source `Gain` is kept).
  The other measured
  rungs are 16383, 12288, 10240 and 8192. Each has its own flat response, so the
  record is always measured at the cell it plays in.

  The high cell's `A(Gain)` law is compiled at **16383 and 14336 only** — the archival rung
  and the shipped default. `--gain auto` and `--gain h3` resolve at those two; on the other
  rungs `--gain auto` uses the **Gain map** (per-Gain records exist at 16383, 14336 and 12288),
  and an explicit `--gain h3` refuses rather than extrapolating. On 10240 and 8192 the map has
  no rows, so the fixed base Gain is used and reported. `--clean-ds` is a *different* axis: it picks the **clean** cell's rung,
  and the clean cell has its own law at every rung (16383/14336/12288/10240/8192). `--ds`
  still selects the record and the high cell; `--clean-ds` selects the clean cell used when
  the automatic switch picks it.
  Use this to explore note tails and crest together. Changing it also
  changes which Gain settings are available.
- **Drive** (`--drive`) shapes the signal before distortion. The default is
  `flat`. The `cool` filter applies a 6 dB pad and a further 6 dB cut centred
  on 1 kHz. Because the following stage is nonlinear, each filter needs a
  measured row for the selected settings.
- **Noise gate** (`--gate`) writes the raw input gate value, default 10100.
  Use 0 for the neutral setting. This control is independent of the automatic
  cell switch described below.
- **Static EQ** (`--record-eq-json PATH`) accepts a curve such as
  `{"hz": [100, 1000, 5000], "db": [0, -2, 0]}`. The converter interpolates
  between points, holds the endpoints outside the range and removes the mean
  correction to keep the record’s average level stable.

### Automatic direct-amp headroom correction (legacy reference)

> Default-path note (93G): the validated single-cell pipeline applies its frozen
> Direct K1/volume-redistribution/O1 composition and record protections instead
> of this legacy headroom pass.

Ordinary automatic Direct-Amp high-cell builds are corrected for a later internal
stage's headroom after the final record has been composed. The policy is
deliberately narrow: original `--gain auto`, `--cell auto` and `--cab auto`,
measured direct (`cab_out`) with cabinet off, effective compression mode in the
high cell, actual DistortionSense 14336, built-in generated container, shipped
`char/table.json`, Amp Volume `1280:3 = 9567` and Rig Volume `513:0 = 8192`.

The scope excludes forced conversions, fallback or retry paths, supplied records
(`--record-json`), fixed/manual modes (`--gain` other than auto, `--cell` non-auto,
`--fixed-gain`, non-flat `--drive`, `--clean-ds`), custom tables or containers,
nonzero `--volume-db`, `--record-eq-json`, fine fit (`--record-fit` or an applied
fine fit), and an applied automatic range fit. A cab asset fallback or forced
cab off is not evidence of a direct source. A source rail *warning* alone is not
an exclusion; strict rail/envelope refusals keep their normal behavior. Anything
unsupported, missing or invalid skips the correction without bypassing validation
and records a clear skip reason.

The rule uses the report's peak definition exactly: DC bin excluded and dB
rounded to four decimals. With `peak_db = round(max(record[1:]), 4)`:

```text
cut_db  = max(0, ceil(peak_db - 26.0))
amp_after = 9567 - cut_db * 700          # nominal 700 Amp units per dB
makeup_db = min(cut_db, 6)               # nominal cap of +6 dB Rig makeup
rig_after = 8192 + round(8192 * makeup_db / 12)  # nominal 8192 Rig units per 12 dB
```

A zero cut makes no edits. If either result falls outside `0..16383`, both writes
are skipped and the report gives the explicit out-of-range reason (never wrapped,
clamped or partly applied). Upper and lower rails are not silently traded for one
another.

The scales are nominal calibration units, not a claim of exact dB linearity.
The cap restores at most 6 dB of downstream Rig Volume so the user keeps upward
adjustment room, while very loud sources deliberately play quieter than the NAM;
this is a source-level tradeoff, not a loudness-normalisation feature. It changes
only Amp Volume `1280:3` and Rig Volume `513:0` (other `513` entries stay from the
container) and leaves both Gain fields, DS, cabinet, gate and all profile banks
unchanged. It protects the targeted later stage only: it does **not** guarantee
the absence of earlier-filter saturation or clipping.

The JSON report carries an additive `headroom` object with `eligible`, `applied`,
`reason`, `skip_reason`, `peak_db`, thresholds/cuts/makeup, units, and explicit
before/requested/after values for both parameters. For example, a corrected
Rev Blue build reports `peak_db = 36.6841`, `requested_cut_db = 11`,
`amp_before = 9567 -> amp_after = 1867`, `makeup_db = 6` and
`rig_before = 8192 -> rig_after = 12288`.

### Automatic correction for under-driven clean builds (legacy reference)

> Default-path note (93G): `--hot-clean` and `--hot-clean-cut` are legacy
> options and are refused by the validated default path.

The report’s `far_score` estimates the risk of a large difference from the
source. It combines record shift and mean, level sensitivity, predicted H3
error, crest and transfer distance. Missing measurements can leave it
unavailable. A high score alone never causes a refusal.

With `--cell auto` and `--hot-clean` (enabled by default), a clean-cell build
whose `far_score` is at least 0.70 is retried on the hot row (`--ds 12288`,
`Gain` 12000, `Compressor` 0). Which operating point it uses is measured, not
assumed: the hot row is a **fixed** gain, so its own `A(Gain)` at 12000
(`-9.12 dBc`) is compared with the source's playing-level H3, and the fitted
clean cell at `--clean-ds 12288` replaces it only when that error exceeds
**8 dB** (the report records `hot_clean.mode` and `hot_clean.drive_error_db`).
`--clean-ds` is independent of `--ds`: the latter sets the record/high-cell rung, the
former the clean cell's rung inside that switch.
If the retry is refused, the converter keeps the clean build. Use
`--no-hot-clean` to hear the original choice or `--hot-clean-cut` to adjust the
threshold.

A monolithic switch to the fitted cell is *not* a replacement: rebuilding the
whole 264-source high-cell class on it is median +7.66 dB, 236 worse and 20
better. The drive-error gate is what selects it.

The score was fitted to identify distances above 8 dB. At 0.70 it flagged
182 of 217 distant builds and 19 of 483 closer ones in the scored sample.
All 182 true positives were clean-cell builds. A low score gives little
assurance about harmonic differences on the high cell.

In the **cabinet-on** path the score is reported but not advised on. It was
fitted on cabinet-off conversions, and the cabinet asset's contribution shifts
its record features far enough that it saturates: in a 760-source run, 158 of
220 applications were cabinet-on at 0.70-1.00. The report marks this
`far_score.cab_on_uncalibrated: true` and the "expect a refine pass" note is
suppressed — a number that is 0.95 for nearly everything is not advice.
`--hot-clean` itself still applies there: removing it made 126 of those 158
builds worse (median +6.3 dB) and 22 better, so the hot row remains the right
default and the 22 are the exceptions.

### Choosing a level

The delivered level is matched to the NAM by design (a fixed 0 dB record offset),
which is the right comparator but quieter than a hot commercial profile. Across
760 conversions the delivered peak is a median -5.3 dBFS (p90 -2.5, max -0.9),
so raising the *default* would clip the top decile. `--volume-db N` offsets the
cell's `Volume` (700 units/dB) and changes nothing else; `2..3` is the usual
amount for matching a hot rig. Raising the device's output instead adds
analogue noise.

### Running against another tree

Two options exist for using this converter where the fixtures live elsewhere:

- `--nam-core PATH` — the NAM core `render` binary. Default is
  `vendor/NeuralAmpModelerPlugin/.../build/tools/render` inside this repository.
- `--asset-root PATH` — the root used to resolve **relative paths stored in the table**
  (cabinet assets). The table shipped here stores `fixtures/cabs/...`; a table written for
  another tree stores its own paths, and this option makes them resolve there. Paths passed
  on the command line are unaffected.

They exist so a research tree can run this converter verbatim, with its own table, fixtures
and NAM core, instead of keeping a second copy of the code.


## Rig and report

Default path (93G): the single-cell pipeline generates the container from
[rig defaults](../char/rig_defaults.json) (a custom `--container` is refused)
and writes `<out>` plus `<out>.json` (`--json PATH` relocates the report). The
JSON report schema is `nam2krig.single-cell.build/1`: it carries the request,
identities, contracts, measurement points and retry evidence, route decision,
operating point, drive, prediction, composition/protections, raw ordered
warnings, `warning_count`, runtime verification scope, output digests and (on
refusal) `refusal`/`terminal_reason`. The raw report status/event semantics are
preserved even when grouped presentation shows only actionable warnings. The
legacy converter's separate `.provenance.txt` sidecar and `--record-json`
supplied-record mode are not part of the default path.

The legacy builder below is retained for task 94 reference. It writes four
profile banks from a generated or supplied container.

| Bank | Contents |
|---|---|
| `0x11` | Computed pre-distortion drive filter |
| `0x21` | Computed amp record |
| `0x31` and `0x41` | Computed banks in Direct Amp mode, or the preset’s original cabinet blocks when enabled |

The converter fills rig, amp and cabinet names, author, model date and
comment from the model and cabinet selection. `--no-metadata` keeps the
template strings. Otherwise the converter clears slot `0x06`, cabinet author
(`0x21`) and cabinet creation tags (`0x22` and `0x23`) to avoid inheriting
unrelated credits or dates. Generated templates start with these slots empty.

`--instrument guitar|bass|acoustic` sets the instrument independently of
`--no-metadata`. Generated rigs default to guitar. With `--container`, omitting
the option preserves the template’s classification. An explicit selection
requires one recognised instrument event. In the JSON report, `instrument`
is the selection or `null` when the template setting was preserved.

For `--out out/amp.krig`, read `out/amp.krig.json` for measurements, settings,
bank checks and the `decisions` trace. `--verbose` prints that trace.
`--json PATH` relocates the report. The text provenance file stays alongside
the rig. `--work PATH` overrides `out/amp_work` and lets repeated builds
share cached renders and measurements. Every cache family carries the content
digest of the NAM core executable that produced the audio (work-dir manifests,
per-measurement cache filenames and the rail key), so a warm build can never
serve audio a different renderer produced; a failed render leaves only staging
files behind and publishes completed output by rename.

For testing, `--record-json PATH` takes a 256-entry record and skips source
rendering and measurement. The NAM and DI are still validated. Automatic
cabinet selection stays off and automatic Gain uses the fixed setting.

### Hardware observations

The defaults file records the corpus audit and SHA-256 hashes of four
Profiler 14.2.2 exports. Two manually cleared rigs from different authors
agreed on all 110 values in each of eight effect slots. The first seven
slots share a single layout of values. Reverb (unit 7808) has its own.
Selecting Legacy reverb changed only indices 0 and 3 of that block, from
zero to 177 and 1. The builder uses the cleared values. The comparison
does not establish factory defaults.

The extended event at address `0x0200` stores the instrument at zero-based
offset 15 after the six-byte SysEx header. The guitar export contained 1.
Changing the same bass rig to acoustic changed 2 to 3, with only the rig
name and timestamp also changing. The converter leaves the rest of the
event intact. Whether classification affects playback is unverified.

Of the eight extended events in the generated container, `0x0A00` and
`0x0C00` matched the cleared exports exactly. The remaining events retain
their reference data except for instrument selection. The exports also
contain a trailing `0x701E` event whose purpose is unknown. The generator
omits it pending a playback comparison.

## What the measurements do

Three roles, and a build's sound depends on which side of them a measurement sits:

| Role | Measurements | Effect on the rig |
|---|---|---|
| **Drive the sound** | band-power record target (NAM render against the DI, 86 Hz-15.5 kHz); compression knee (220 Hz stepped swell) for the automatic Gain rule; both H3 measurements - the reference-level target and the playing-level H3 - feed the default cell-feasibility cascade (class gate, H3 order); cabinet and drive rows; fixed/base Gain on legacy paths | these decide what is written into the rig |
| **Only warn** | rail check; characteristic envelope / class guard; far-build score on the default path | none unless `--strict-rail` / `--strict-envelope` / `--force` changes policy; they annotate the report and the console |
| **Legacy or isolated** | `--gain h3` / `map` / `flat` strategies; `--record-fit` spectral refinement; `--record-eq-json`; supplied records (`--record-json`); the hot-clean retry; the fine grid it refines against | not part of the default composition, but the automatic fallback chain can invoke the legacy strategies after a compression failure; a default build performs no extra render or measurement for them |

The far-build score is warn-only on the default path, but with the isolated
hot-clean retry enabled it can switch the cell - it is not strictly warning.

Automatic range compensation is level policy, not sound shaping: above ~+42 dB
the record is shifted down by the minimum and an equal amount added to amp
Volume. The compensation is capped by the available Volume range, so on extreme
curves the level is not guaranteed to be preserved. `--record-fit` is different - it refines the record's spectral shape
against the fine band-power grid through the player's minimum-phase response
model, an opt-in experiment isolated behind `apply_record_refinements`.

Options are grouped in `--help` (everyday / advanced / compatibility and
research). Every accepted spelling still parses, equals-style included;
`--fit-record` remains a compatibility no-op. The research group lists the
isolated experiments above: none is removed or changed by default here, and a
removal needs corpus evidence plus a separate decision.

## Warnings and refusals

Default path (93G): warnings publish the verified rig and exit 0; refusals
print `REFUSED [stage/code]: reason`, publish no new rig, preserve existing
outputs and exit 2; I/O errors exit 1. Default stderr shows grouped actionable
warnings (`WARNING [issue]: ...`); routine diagnostics (between-knot
interpolation, legal DS crossings, large drive-fit residuals, approved upper
band caps) are in the JSON report and shown with exact values by `--verbose`.
Original ordered warning events and `warning_count` remain intact in the
report. Known baseline limitations recorded for owner sign-off: the PRS
`cd2e5a63` hot-output margin exception (0.354 dB against the 1 dB policy, zero
rails), missing paired-knee comparisons for `1a6fe0d1` and `4a680c4c`, and the
remaining tonal limitations (including `3ceabb23` and the C80 endpoint cases).
No universal safety claim is made.

The table below describes the legacy converter's warnings, retained for task
94 reference.

| Signal | Meaning | Response |
|---|---|---|
| Rail | Reducing the input by 6 dB reduced the output by less than 1 dB. | Check playing dynamics. Use `--strict-rail` to refuse. |
| Envelope | A high-cell measurement is outside calibration limits. | Listen for differences in tone and decay. Use `--strict-envelope` to refuse. |
| Gain fallback or clamp | The requested distortion is outside the available solution. | Check the selected cell and compare drive by ear. |
| Record fit | The requested curve exceeds the bank ceiling. | Check peak level and distortion. Use `--strict-record` to disable fitting. |

The high-cell envelope compares the source with the Mesa 1 calibration.
Limits are 6 dB RMS for transfer distance, ±4 dB for record mean shift
and 8 dB RMS for record distance. It also checks small-signal gain (±8 dB),
crest (±1) and 2–8 kHz decay (±35 dB/s). A missing qualifying note also
triggers a warning. In listening tests, 15 of 20 warned examples scored
at least 7 out of 9, so the default allows conversion.

Above roughly +42 dB, automatic fitting lowers the record just enough to
fit and increases amp Volume to compensate within its available range.
This can change drive and peak level. Moving the curve cannot reduce its
span. A curve wider than the bank can encode may still fail verification.

The converter checks the amp record and any selected drive filter against
the requested curves to within 0.05 dB RMS. It also checks preset blocks
and rejects structural errors or warnings. A failed verification removes
the output rig. Unrepresentable amp records are logged in
`out/open/refused.json`. A refused conversion exits with status 2.

## Accuracy and limits

### Listening and measurement

In two blind listening runs, one listener rated 35 of 48 conversions usable
(8 or 9 on a nine-point scale), including 16 rated indistinguishable.
The high-gain-heavy sample had 16 usable results out of 23, and the
DI-heavy sample had 19 out of 25. These are sample results from development.
Hardware checks covered a smaller selection.

Static frequency-response errors correlated poorly with listening ratings.
A more informative test compares level-matched NAM and rig renders of the
same performance. It averages absolute log-spectrum differences across
frames from 90 Hz to 8 kHz (2,048-sample Hann window, 512-sample hop).
On the 48 ratings, Spearman correlation was −0.64. Provisional bands are
≤6 dB usable, 6–7.5 dB worth reviewing and >7.5 dB likely unsuitable.
This test requires a rig render and is separate from `far_score`.

Across 758 offline comparisons with the automatic clean-cell switch,
496 were within 6 dB and 638 within 7.5 dB. Of 201 switched builds,
90 moved within 6 dB and 19 moved above 8 dB. In a separate listening
comparison the listener preferred the hotter setting in all ten selected
pairs. Compare both versions if the result sounds overdriven.

### What to listen for

- **Distortion character.** Matching H3 leaves other harmonics unconstrained.
  A compressed capture can sound harder even with a close spectral match.
- **Attack and decay.** Peak-to-average ratio and loudness cannot be set
  independently. Measured 2–8 kHz decay was 36–46 dB/s faster than the
  source in the development sample.
- **Frequency extremes.** The first bin covers the low bass as a group.
  Effective control also weakens above about 13.4 kHz. A mismatched cabinet
  can dominate the error in the top octave.

## Reproducing the calibration build

With the reference DI and the public Mesa 1 test model, run the validated
default path from the repository root:

```sh
python3 fetch_reference_di.py
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/mesa.krig --cab off
```

For a repeatability check, rerun with a different output filename and compare
the rig bytes while keeping the renderer, input files, table and packaged
assets identical. Legacy fixed-cell overrides (`--cell high --gain flat` etc.)
are refused by the default path.

The following acceptance measurements are from offline renders of the
fixed calibration build. The converter’s read-back check verifies encoding
and cannot establish these audio results on its own.

| Measurement | Acceptance criterion | Measured |
|---|---:|---:|
| 18 logarithmic bands, 60 Hz–8 kHz | ≤2.40 dB | 2.162 dB |
| 1/12 octave, 100 Hz–8 kHz | ≤2.90 dB | 2.719 dB |
| 1/24 octave, 3.5–8 kHz | ≤0.90 dB | 0.771 dB |
| 200–800 Hz | ≤4.30 dB | 4.176 dB |
| Whole-file crest factor | 5.964 ± 0.06 | 5.964 |
| High-frequency balance | −9.04 ± 0.20 dB | −9.04 dB |
| Peak | ≤−12 dBFS | −13.21 dBFS |
| Clipping | 0% | 0% |
