# `nam_to_krig` — converter specification (2026-12-10)

The one page a stranger needs: **what goes in, what comes out, what it will sound like, what it will not
do, and when it refuses.** Everything here is measured; the tool's internals are
`NAM_TO_KRIG_TOOL.md`.

```sh
python3 nam_to_krig.py --nam "My Amp.nam" --out "My Amp.krig"
```

Needs: Python + numpy, the NAM core `render`, `ffmpeg` (with `soxr`), and the compiled device table
`char/table.json`. **Fully offline: no Kemper hardware, no profiling session.** A conversion takes a
few seconds per source on a laptop.

## 1. Scope

- **Target:** the **amp stage** of a Kemper `.krig`, from a NAM (`.nam`) model. Not a complete Rig
  Exchange-ready rig (no effects, no performance, no metadata authorship).
- **Claim:** a **per-source-model** conversion. The record is derived from *your* NAM; the device response
  is compiled from *one* calibration rig. It is not "any NAM converts to its amp".
- **Cabinet:** `--cab auto` is the default (2026-12-12): a **cab-in** source becomes a cab-on rig with a
  **real, swappable cabinet asset** in `0x31`/`0x41` (the legacy krig shape; the amp record is derived
  subtractively, `R_amp = p_nam − p_flat(cab)`), and a cab-out (DI) source stays Direct-Amp. The class is
  the **measured** rule (rendered 5–10 k / 1–3 k against the gain trend), and `gear_type: amp` is a hard
  cab-off. The asset is written verbatim, never re-encoded; there is no IR→cabinet-record encoder. The
  per-NAM `Gain` law works in this path too (the asset's contribution composes onto the per-`Gain` curve).
  Measured on `Mesa 1`: 18-log **3.43** vs **2.16** cab-off (all below ~200 Hz), 1/24 **0.58 vs 0.77**,
  200–800 **3.93 vs 4.18**, 300 Hz–1 kHz **1.00 vs 1.48**, ear distance **6.26 vs 6.36**; on a six-source
  sample the ear distance is a wash (3/3) and 18-log is 0.2–0.5 dB worse (1.9 on a bass amp).

## 2. Inputs

| input | required | notes |
|---|---|---|
| `--nam PATH` | yes | a `.nam` (A2 `SlimmableContainer`, 44.1 or 48 kHz). Any sample rate outside 44.1/48 is refused. |
| `--di PATH` | user-supplied | the **stimulus** the NAM is measured on; the record depends on it. Not shipped (a recording) — see the README and §8. |
| `--container PATH` | optional | use this existing rig as the container template instead of generating one from `char/rig_defaults.json` (reference cross-check / legacy); profile banks are never copied from it. |
| `--probe PATH` | internal default | the fixed synthetic stimulus for the small-signal `ss_gain` check. **Shipped** as `fixtures/probe.wav` (8 s log sweep, −30 dBFS); regenerate with `src/nam2krig/make_probe.py`. It never reaches the rig, and `ss_gain` is a ratio so its level is not critical. |
| `--cab-preset PATH` | with `--cab on` (or to override `auto`) | a `.kpreset` cabinet **asset**, content-hashed; an uncompiled asset is refused. |

## 3. Outputs

- `*.krig` — the rig, four profile banks `0x11/0x21/0x31/0x41`, all **`computed`** (or `asset` for the cab
  banks in cab-on mode). Never copied from a source rig.
- `*.krig.json` — the build report (banks, parameters, gains, guards, warnings, refusals).
- `*.krig.provenance.txt` — one line: NAM/DI/container/table hashes, `ds`, `cab`, `drive`, `cell`,
  `gain_row`, `h3_*`, `rail`, `offset`, `shelf`, guards, bank origins, output sha256.

## 4. What is written — and the defaults

**The record (`0x21`) is the point.** The tool measures the NAM's **output band power**
`10log10(P_nam)` on the DI and composes `R = p_nam − p_flat(cell) + 0 dB`, sampled at the device's
**86.1328125 Hz** bins. The cabinet stage is off (`1536:2 = 0`).

Three defaults mean **nothing has to be chosen**:

| choice | default | what it does |
|---|---|---|
| `--cell auto` | **on** | the **high cell** for a driven source, the **clean cell** for a clean one, from the source's own H3 at the playing level (−30 dBFS). A **cascade**: if the chosen cell's `Gain` law cannot resolve the source, the *other* cell's law is tried; a clean-cell plan clamped at its **maximum** is treated as unresolved (measured: those builds under-drive), and a **high-cell** clamp is unresolved too; the fixed `Gain` is used only when neither law can. |
| `--gain auto` | **on** | `Gain = A⁻¹(H3_target − offset)` on the compiled `A(Gain)` curve, polished by a fixed point on the per-`Gain` record `R(G) = p_nam − p_flat(G)`, so the delivered band power is `p_nam` by construction. Works in the cab-on path too (`p_flat(cab,G) = p_flat(G) + C`, the asset's contribution; its offset is taken cab-off because `C` cancels in the product). Falls back to the fixed base `Gain` (with a printed `note:`) where the law is not compiled (another `--ds`, `--record-json`) or cannot resolve. A source **cleaner than the whole `A(Gain)` grid** is the one exception: it is clamped to the shipped floor (`gain_min`) with `clamped_at="min"` and the shortfall recorded, because no `Gain` is "too clean" (measured 2026-12-12 on a clean bass: 16.6 → 4.9 on the metric where the old fallback was 71 dB hotter). Above the rail the fixed fallback stands. An explicit `--gain h3` refuses instead. |
| `--ds 16383` | **on** | the `DistortionSense` cell; four more are compiled (`14336/12288/10240/8192`) and each has its own `p_flat`. It is a tail/dynamics control at constant tone. (Per-source DS selection is still open; the law is compiled at 16383, so another `--ds` uses the fixed `Gain`.) |
| `--gate 10100` | **on** | the input noise gate (`input/NoiseGate`, 1152:3), the owner's own rig's value (the device UI reads 0.0). Measured inert on every adopted metric (p99.9 crest 2.803 at 0…10100, FR ≤0.03 dB) and it gates only below ≈−85 dBFS — the analogue noise range. `--gate 0` restores the neutral cell. |
| `--cab auto` | **on** | the measured class picks cab-on (cab-in) or Direct-Amp (cab-out); the default asset is the **legacy** `Mesa Boogie 4x12` (better than the modern `MesaOversizedSM57VR2` on all six tested sources: 18-log 3.43 → 2.48 on `Mesa 1`), named in the report and the rig metadata. `--cab off` pins the old Direct-Amp build byte-for-byte. |
| `--hot-clean` | **on** | `--cell auto` only: a **clean-cell** source whose **far score ≥ 0.70** is rebuilt on the **hot knee row** (`Gain` 12000, `DS` 12288, `Comp` 16383 instead of the clean cell's own parameters). Measured on 366 clean-cell sources: the gated row lifts the ≤ 6 dB rate **30 % → 52 %** (89 far repaired; the ≤ 6 dB crossing on the near ones is **8** in the 758-source run, 7 in the 366-source simulation); the **ungated** row breaks 171/172, so the gate is the whole point. **Ear-validated**: 10/10 gated pairs preferred the hot row — clean builds rated **4** (*"severely lacking gain"*), hot **8–9**, usable **0/10 → 10/10** — so it is the default; `--no-hot-clean` restores the clean cell. |

The **level offset is fixed 0 dB** — 100 % of 30 unseen captures land within 1 dB of the source (max 0.82,
rms 0.37), so there is no level scan. The **archival, byte-reproducible** build is `--gain flat --cell high --cab off`
(`Mesa 1` → sha256 `1dfe3d47…`); pinning Direct-Amp with `--cab off` gives (`Mesa 1` → sha256 `b37df656…` with metadata,
`46bbd338…` with `--no-metadata` — **on the DI the table was compiled on**, `d263b0cf…`; the fetched
`fixtures/di441.wav` is the same performance, correlation 1.000 and 7×10⁻⁷ rms apart, and moves that build by
two bytes, `79ea11d8…` / `760b7da3…`, because the law's record is what absorbs the difference); the **shipped default** (`--cab auto`) builds `Mesa 1` cab-on with the
law's `Gain` 11495 → sha256 `aad58162…`. (Hashes are sha256 prefixes of the current pipeline; pins in
validation-round records elsewhere in these docs may predate it.)

## 4b. The shipped pipeline

| stage | tool | notes |
|---|---|---|
| **convert** | `nam_to_krig.py` (repo root) | NAM core + ffmpeg + the offline table; this is the converter |
| **far-build score** | built in (report field `far_score`) | advice only; never refuses |

The default operating points above were found and validated during development by blind listening
against the source models; that instrumentation is not part of this repository. The shipped path is
convert → the rig, with the far-build score as the one piece of advice.

### The gate — a far-build score

The converter prints a **far-build score** (`src/nam2krig/far_score.py`, written into the report as `far_score`).
It is a class-balanced logistic on **six quantities the conversion already computes** — the record fit's shift,
the composed record's mean, the source's rail slope, the `Gain` law's predicted residual, the source's crest,
and the model-transfer distance `d` — fitted on **758 conversions**, label = the listening distance above
8 dB, **leave-one-out AUC 0.929**.

At the shipped cut 0.70 it flags **84 % of the far builds at 4 % of the near ones** (182/217 and 19/483;
precision 91 % against a 31 % base). `Mesa 1` scores 0.22. **It is an operating-point detector**: by cell it
catches **87 % of the clean-cell far builds (182/210)** and **0 of the high-cell ones** (7 scorable, 0 flagged;
16 more are fixed-`Gain` and unscorable). That is 90 % of the corpus's far class — the class the hot-row
default repairs — while the high-cell harmonic class (10 % of corpus far) needs a render to detect.
It never refuses, because the label is the metric's far band and the metric over-calls ~24 % of the
sources the ear finds usable.

**No single one of the six works** — three are inverted on their own, and the record fit alone is the *worst*
(AUC 0.06 at scale). The earlier claims that a single free flag marked the far class were **withdrawn**.

## 5. How close does it sound? (perceptual first)

**n = 48 blind 1–9 closeness ratings** (recorded on the **old 1–9 scale**; the instrument is **1–10** since
2026-12-11 with 10 = cannot tell, 9 = very good, 8 = good but an obvious difference, so **old 9 → new 10, old
8 → new 9**). The pack plays reference + conversion, RMS-matched, 12 s; scale on the old instrument:
9 = indistinguishable, 7–8 = same amp small difference, 5–6 = same family different settings, 3–4 = different
amp, 1–2 = unusable. Two runs: 22 families high-gain-heavy, then 25 captures weighted to DI/no-cab.

The scale has a **usable bar of 8** (the owner's meaning: 9 = indistinguishable, 8 = slight difference
but still good, **7 = a definite difference / same ballpark, "probably not something I'd actually use"**,
≤6 = not acceptable):

| | n | **≥ 8 (usable)** | 9 | 7 (not usable) | ≤ 6 |
|---|---:|---:|---:|---:|---:|
| high-gain-heavy sample | 23 | **16 (70 %)** | 9 | 3 | 4 |
| DI/no-cab-weighted sample | 25 | **19 (76 %)** | 7 | 3 | 3 |
| **combined** | **48** | **35 (73 %)** | **16 (33 %)** | **6** | **7** |

On the **current 1–10 instrument** the same 35 items are "≥ 9", and the 16 nines are "10s"; the bar's *meaning* is
what changed (new 8 = "good, but an obvious difference"). Later rounds are reported on the 1–10 scale directly.

**At scale — every NAM in the development corpus (760 unique):** **758 of 760 build**
with the shipped defaults (both refusals are records whose *span*, not offset, exceeds the bank). Delivered
distance with the *pre-switch* defaults: median **5.80 dB**, p10 4.97, p90 13.70 — **55 % ≤ 6.0 dB** and
**67 % ≤ 7.5 dB**. **With the `--hot-clean` default (measured): 496 / 758 (65 %) ≤ 6.0 and 638 (84 %) ≤ 7.5**,
far 92 (12 %), median 5.68, p90 8.31; **201 sources switch** and far falls 182 → 41 on them; 90 move into ≤ 6 dB. The switch's cost on
them: **19 cross into the far band (> 8 dB)**, **8 of those past the usable cut**. What remains far is a different population — 57 fixed-`Gain`
builds, 28 clean builds below the gate's cut, 7 high-cell law builds. The metric reads ~20 points below the ear (round 3: 64 % vs 84 %),
so the ear's rate is higher; these are the honest metric figures and they supersede every earlier coverage number.

**Before the switch, the far class was a *cell* problem** (this is why the switch exists): far rate (**> 8 dB**)
was **8 % on the high cell** (23/305) and **46 % on the clean cell** (210/453) — **97 % of the far builds were
clean-cell**. When alternatives were explored during development, the winners split by
class: clean-cell far → **`ds12288` row** 148, `drive+2` 40, `drive-2` 16, `default` 6 (median improvement
**+7.71 dB**); high-cell far → **other cell 20** of 23. So: the clean cell's fixed operating point (the owner
rig's `DS` 8192) is wrong for almost half its sources, and the high cell's far builds want the *other* cell.

**No free flag detects the far class at scale.** On 758 builds: record fit 6 % of far / 1 % of near, railed
7 %/7 %, fit-or-railed 11 %/9 %, envelope warning 10 %/**54 %**, fixed Gain 7 %/8 %. The record-fit rule's
"82 % recall" was a property of the 99-source corpus, whose far class was entirely clean-cell — **withdrawn**.
The fit warning now names itself a **boost sub-class**.

**Recovering buildability does not recover the tone:** the record fit fires on 20 of 758 and those builds are
the far ones (median distance 9.4 against 5.6 for the unfitted), so a fitted open case has recovered
*buildability*, not the tone.

By **measured** class at ≥8: no-cab (DI) **20/29 (69 %)**, cab-in **14/18 (78 %)** — but the rater reports
being **less sensitive on clean-to-mid-gain tones**, so the class difference is **weak evidence about the
converter** and must not be read as "the clean class is better served".

**Engineering numbers (do not read them as perceptual claims).** On the calibration source `Mesa 1` the
default build is 18-log **2.17 dB**, 1/24 **0.79**, 200–800 **4.2**, level **−0.80**, peak −13.2 dBFS,
0 % clip, with a `p99.9` crest of **4.01** against the NAM's 5.86 (the known crest gap; the **archival**
`--gain flat --cell high` build measures 18-log 2.16 / 1/24 0.77 / whole-file crest 5.96 on the older
metric). Across 22 families the builds sit at 18-log **0.40–2.33 dB**, 1/24 0.26–1.77, level
−0.87…+0.27 dB. **But the rank correlation between those metrics and the ratings is ≈ 0** (+0.03 / +0.02 /
+0.09 in run 1; −0.18 / −0.15 / −0.16 in run 2). The metrics are an *engineering* check, not a predictor
of the ear; in run 2 the two worst-18-log items were exactly its two 6s (3.16 and 2.17 dB).

### 5b. A measurement that *does* track the ear (provisional)

The static FR/loudness numbers above do not predict the ear. A **time-varying** one does: the mean absolute
frame-to-frame difference of the log spectrum, 90 Hz–8 kHz, Hann 2048/hop 512, level-matched (a
development-side instrument; not part of this repository). On the same 48 ratings: **Spearman −0.64, AUC 0.95** for usable (≥8) vs not
usable (≤7), and **0.95** for the hard failures (≤6); a leave-one-out threshold classifies **41/48 (85 %)**.
Provisional cuts: **≤ 6.0 dB usable, 6.0–7.5 dB review, > 7.5 dB not usable**. It needs a render of the krig
*and* of the NAM, so it is a **validation-stage** tool, not part of the conversion. It misses one known case
by construction: a compressed snapshot can score low and still sound wrong (that is the harmonic-character
term, not this one). Status: **in-sample, one rater — validate on unseen items before relying on it**.

## 6. What it refuses — and what it warns about

**Refusals are only what is *known*:**

1. **The record cannot be represented.** After the build, the tool re-reads every bank; if the composed
   curve is not reproduced within **0.05 dB rms**, the rig is deleted and the conversion refuses. This is
   arithmetic: the record's *offset* is outside the bank's window (it encodes while its max is ≤ ~+42 dB).
   Observed on **5 of 48** in a balanced sample, and **1 of 99** corpus sources after the automatic fit
   (that one is a *span* beyond the window; the fit corrects offsets, not spans). **A refusal is registered as an open task, not lost**:
   `out/open/refused.json` (written on every such refusal, with the record's min/max/span, cell and `Gain`);
   the measured fix is a **minimal record offset + `Volume` compensation**.
2. **Input/format**: not a NAM, unsupported rate, missing container/table, an uncompiled `(asset, --ds)` row.
3. **`--strict-envelope` / `--strict-rail`** — the opt-in forms of the warnings below.

**Warnings (converted, badged, recorded):**

| warning | meaning | evidence |
|---|---|---|
| `envelope` | the source is outside the calibrated characteristic envelope (distance from the `Mesa 1` calibration) | the ear rated **15 of 20** warned items ≥7 and **0** accepted item ≤4, so this is not "known bad" |
| `rail` | the model's output does not respond to input level (a 6 dB cut moves it < 1 dB) | most hot high-gain DI models are railed at the raw DI; a poor transfer is expected |
| `clamp` | the clean cell's plan landed at its range edge (`clamped_at`) | a **max** clamp under-drives (ear: "not enough gain"); a **min** clamp is "as clean as the cell goes" and is kept |
| `gain=auto` fallback | the per-NAM law could not resolve the source | it is printed and recorded (`gain.mode="fixed"`); a source **cleaner than the grid** clamps at the floor instead (`gain.clamped_at="min"`, `shortfall_dbc`), which is a *closer* answer, not a refusal |

## 7. What will be wrong (the honest bounds)

- **A compressed snapshot does not transfer its character.** If the source is distorted *at small signal*
  (H3 at −64 dBFS within a few dB of its H3 at −30, i.e. H3 range ≲ 3 dB), it is a saturated snapshot, not a
  transfer curve. Its even-harmonic content cannot be produced: at matched H3 the delivered build tends to
  be odd-dominant, which reads as harder/"too overdriven". *Warning signature under consideration, not
  shipped (n = 1).*
- **The clean cell has a reach.** A very hot source routed to the clean cell can sit at its top row and
  still be too clean (one observation, "not enough gain"); the cascade's clamp rule mitigates the
  clamped case.
- **Crest is not settable.** No amp knob moves `p99.9(|x|)/rms` by more than ~0.4 units; a compressed source
  cannot have its crest matched at the same time as its loudness.
- **Decay is bounded.** 2–8 kHz decay is systematically 36–46 dB/s faster than the source on the corpus; `DS`
  moves decay and crest together and is a tail control, not a match.
- **Top octave.** The record's 256-bin grid stops controlling above ≈13.4 kHz; expect an HF floor
  there. A downstream high-cut is the only lever if it matters.
- **LF below 86.13 Hz.** Only bin 1 (whole band) and the record header shelf act; 60–86 Hz is a
  level-dependent target, not a realisation.
- **Cabinet asset mismatch.** A real cabinet is carried verbatim; a wrong asset is the largest tonal error
  available (+14.5 dB median top-octave error with the one compiled asset used on the wrong source).
- **Hardware validation is limited.** Corpus-scale distances are measured offline against NAM renders;
  converted rigs have been spot-checked on physical Profiler hardware in small A/B packs, and a corpus-scale
  hardware sweep remains open.

### The quiet/clean source (measured 2026-12-12)

A source whose harmonic content is **below the whole compiled `A(Gain)` grid** (a clean bass, a very quiet
clean amp) has no `Gain` that is "too clean", so the law's floor is its closest answer. The build **clamps
to the shipped floor** and records `gain.clamped_at = "min"` plus `gain.shortfall_dbc` (how far outside the
grid it is), and prints a note; it does **not** fall back to the hot base cell (which is 71 dB hotter on the
measured case). Measured across five bass models of one family: the clamped builds rate the metric **4.4–5.2**
and the **owner's ear 9–10**, against **14.5–16.6** (and one refusal) for the fixed fallback. The residual
is one-sided by construction: a source 0.7 dB below the floor gets a build ~0.7 dB hotter than its playing
level, which the ear reads as *"a slight gain problem"* at worst. The lever, if that class ever needs more,
is a **second probe frequency** with its own compiled `A(G)` — not a different fallback.

## 8. The stimulus — fetched, not bundled

`p_nam` is measured on the DI you pass (`--di`), so a conversion always needs a stimulus and depends on it. This
package does **not** redistribute one:

```sh
python3 fetch_reference_di.py        # -> fixtures/di441.wav (44.1 kHz, sha256-verified)
```

The reference is `library/inputs/Power Thrash - Guitar.wav` from TONE3000's public input library — the same base
URL their website uses for its in-browser NAM player — in
[`tone-3000/neural-amp-modeler-wasm`](https://github.com/tone-3000/neural-amp-modeler-wasm), which is
**MIT-licensed** (*MIT, Copyright (c) 2026 TONE3000*). Using and redistributing it is therefore **very likely
permitted** with attribution. **We are not lawyers, so we do not redistribute it**: the fetch takes the file from
the copyright holder's repository and verifies it against the sha256 `char/table.json` was compiled with,
refusing any other bytes.

That reference is not arbitrary: it is the **exact audio the shipped table was compiled on**, so a conversion
measured on it reproduces the shipped numbers. A different DI is legitimate — the rig then matches the NAM on
*your* playing — but it is a different measurement, and it is outside the validated envelope unless the guards
pass.

**How much a different DI moves the record (measured, three real performances × three sources):** **0.5–1.1 dB**
(bins 1–185) on driven sources and **1.6–2.8 dB** on a clean one; the delivered metric differs by **0.17 dB** on
the driven pair. The record is **level-invariant** (0.21–0.34 dB over a 12 dB ladder) and **crest-invariant**
(0.03 dB over a 1.4-unit sweep), so the difference is the *character* of the performance, not its level. The
`rail` flag is a threshold on that same **drive** axis (the slope is monotone in the DI's crest, 0.155 → 0.275 over
crest 5.82 → 7.22), so quote the DI's level and crest with it.

A different *reference* for the shipped table is a development activity outside this repository (the table
compiler is not part of this package): it changes every row of `char/table.json`.

## 9. Reproduce anything

```sh
# the shipped default
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/mesa.krig
# the archival byte-for-byte build (fixed Gain, high cell)
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/arch.krig --gain flat --cell high
# the same at another DS cell, and with a cabinet asset
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/ds.krig --ds 12288
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/cab.krig --cab on \
    --cab-preset "fixtures/cabs/MesaOversizedSM57VR2 - 2026-11-26 16-14-52.kpreset"
```

The compiled table ships with this repository; rebuilding it is an offline development activity. Test
suite: `python3 -m pytest -q tests` (fixture-dependent tests skip when inputs are absent).

## 9b. Audio stems are not a source (2026-12-12)

*"Could I use an isolated guitar track from a song?"* Not with this converter, for structural reasons. Three
things the record and the drive depend on are all measurements of a **model rendered on the converter's DI**:

| what | how it is obtained | a stem has |
|---|---|---|
| the record target `p_nam` | the source's **output band power on the converter's DI** (2–15 s, 86 Hz bins) | the *performance's* spectrum, not a transfer: there is no dry input to divide by |
| the drive (`--gain auto`) | the source's **H3 at −64 dBFS and at the playing level**, measured by rendering it on a 1.1 kHz tone | nothing to render — a finished recording cannot be driven |
| rail check / class gate / envelope | the source's **input→output pairs** (a ×6 dB cut, a tone ladder) | none |

So an already-amped, already-mixed guitar is not a smaller NAM; it is audio, and the converter's inputs are
models.

**What *could* be done, and is not built.** A **reference-EQ match**: substitute the stem's band power for
`p_nam` (`R = p_stem − p_flat`) and keep a *chosen* cell's character and a fixed `Gain`. The delivered rig's
*average spectrum* then matches the stem's. Its honest limits:

- **EQ only.** The dynamics, crest, decay and H3 are the chosen cell's; the stem's are the performance's and
  cannot be separated from it (a note's decay in a mix is not the amp's decay).
- **The stem must be un-mixed.** Reverb, bus compression, EQ, mastering, a doubled/room mic or a stereo
  print all change the spectrum; a stem from a released song usually has several.
- **The level is ambiguous.** The stem's absolute level is the mix's; the record's absolute level is the
  compressor-drive control, so the match needs a stated level rule or it silently changes the drive.
- **It cannot be validated with our instrument.** The time-varying ear metric needs a render of both the
  rig and the NAM on the same DI; with a stem there is no reference signal, so the metric that replicates
  the ear cannot be computed.

Those are why it remains a development-side idea, and why the shipped tool refuses a non-`.nam`
input rather than quietly doing an EQ match.

**The routes that do work.** (1) If the **dry DI of that same performance** exists (some isolated-track
releases ship it, and a session may have it), train a NAM on the pair and convert that — this is the only
route that yields a converter source with a measured transfer. (2) Use the stem to **choose** a NAM: match
it by ear or by spectral similarity against candidate models, then convert the model — this keeps the
full pipeline. (3) Profile the
**amp** on hardware (the profiler's own route); a recording cannot be profiled.

**Why a pair is enough, and a stem is not (the dry/wet point).** Everything the converter takes from a NAM is
a **band-power transfer** on a known input: `p_nam − p_di` per 86 Hz bin, plus the H3 growth. A `.nam` is one
packaging of that information (a renderer), but a **dry/wet pair of the same take** carries the same thing:
`H = p_wet − p_dry` (per bin) applied to our DI's band power gives the wet band power on our DI —
`p_nam(our DI) ≈ p_di(our DI) + H` — which is exactly what the NAM render supplies. The tool does not read a
pair today (it reads `.nam` and has no other source adapter), but the *information* is equivalent. The stem
alone is missing the denominator, which is the dry. This is also why "we are not really using the NAM file,
just its render" is true and harmless: the render *is* the measurement; the file is only how the source's
transfer is carried.

## 10. Not claimed

- Not "any TONE3000 tone" — a NAM model only, amp stage only.
- Not a TONE3000/NAM→Kemper *profile* in the proprietary sense: the banks are computed from a linear record
  and one compiled device response, not learned in a profiling session.
- No cabinet IR encoding, no effects, no metadata authorship, no bulk/API workflow.
- **No render-time setting search in the deliverable.** Setting search was development instrumentation,
  outside this repository; a user gets the deterministic converter, and at most the far-build score's advice.
- No claim of sample-identity with the source: the reference is the NAM, the output is a `.krig`, and the
  measured distances are §5/§7.