# Releasing nam2krig: what ships, what is excluded, what the user must bring

**The rule (owner): this repository is first-party only.** Every module in this repository (`nam_to_krig.py` and `src/`)
was written for this project; the only external code anywhere in the tree is the NAM submodule.
`tests/test_nam_to_krig.py::StandaloneGuardTest` pins the dependency surface itself: every import in
a shipped module must resolve to the Python stdlib, numpy, or code inside this repository, and the
render stage may execute only the NAM core and `ffmpeg`.

The converter runs **fully offline**: no profiling session, no Kemper hardware, no external DSP
tooling. Everything about the Kemper side that cannot be measured from a NAM alone (the device's
flat-build response per operating-point cell, cabinet assets, the `Gain`→H3 law) was compiled once,
offline, into `char/table.json`, which ships with the repository.

## What ships

| file | why |
|---|---|
| `nam_to_krig.py` (repo root) | the converter — the single entry point |
| `src/nam2krig/krig_events.py` | this repo's own `.krig`/`.kipr` reader (parameter + blob read-back) |
| `src/nam2krig/dsp_utils.py` | self-contained DSP helpers (band power, shelf, decay) |
| `src/nam2krig/far_score.py`, `krig_meta.py`, `nam_source_check.py` | far-build warning score, metadata string slots, rail check |
| `src/nam2krig/build_rig.py`, `cab_encode.py`, `n1_measure.py` | the audited four-bank builder and its measurement companions |
| `src/nam2krig/build_published_krig.py`, `decode_amp_blob.py`, `decode_amp_record.py`, `decode_cab_record.py`, `normalize_amp_record.py`, `write_krig_parameters.py` | the krig writer and record/blob codecs |
| `src/tonekemper/` | the read-only structural inspector (`inspect_file`) used at S0/S5 |
| `char/table.json` | the compiled characterisation table (our measured data, schema `nam-krig-char/7`) |
| `fixtures/probe.wav` + `src/nam2krig/make_probe.py` | the **synthetic** probe stimulus (8 s log sweep, −30 dBFS) and the generator that reproduces it byte-for-byte; used only for the small-signal `ss_gain` check |
| `char/rig_defaults.json` | container skeleton + default values with per-field provenance marks (schema `nam2krig-rig-defaults/1`) |
| `src/nam2krig/gen_container.py` | container assembly from the shipped defaults — no fixture seed needed |
| `tests/**` | unit + fixture tests; fixture-dependent tests skip when fixtures are absent |
| `docs/NAM_TO_KRIG_TOOL.md`, `docs/CONVERTER_SPEC.md` | the tool contract and the one-page spec |
| `vendor/NeuralAmpModelerPlugin` | **git submodule** (pinned) — source only; the user builds `render` |

## What is excluded

- **Development instrumentation.** The offline table compiler, listening/validation instruments and
  corpus tooling live outside this repository; rebuilding `char/table.json` is a development
  activity, and the shipped table is consumed read-only.
- **Any third-party rig-parser or external DSP code.** None is bundled, imported, or referenced in
  code — the import-pinning guard test above enforces it.

## What the user must supply (runtime inputs)

| input | default in-tree | release status |
|---|---|---|
| **container** | generated at build time | assembled from the shipped first-party defaults (`char/rig_defaults.json`); no fixture needed. Any local rig file can serve as an optional `--container` cross-check template instead. |
| **DI** (stimulus) | `fixtures/di441.wav` | **fetched, not redistributed** — `python3 fetch_reference_di.py` downloads TONE3000's MIT-licensed reference (© 2026 TONE3000) from their repository and sha256-verifies it; any other DI works via `--di` |
| **probe** | `fixtures/probe.wav` | **ships** — it is synthetic (an 8 s log sweep), so there is nothing to license. `src/nam2krig/make_probe.py` regenerates it byte-for-byte and `tests/test_make_probe.py` pins it. Used only for the rail / class-gain check; never part of the rig |
| **cab assets** | `fixtures/cabs/*.kpreset` | cabinet preset assets referenced by `char/table.json` rows (sha256-keyed); supply them, and an uncompiled or changed asset is refused at conversion time |
| **NAM core** | `vendor/…/build/tools/render` | built by the user from the submodule (see README) |
| **ffmpeg** | system | required (soxr resampling) |
| **characterisation table** | `char/table.json` | **ships** (our measured data) |

## Attribution (the fetched stimulus)

The reference DI is not part of this repository and is not covered by this project's licence. It comes from
`tone-3000/neural-amp-modeler-wasm` (MIT, Copyright (c) 2026 TONE3000); `fetch_reference_di.py` prints the notice
and the link. If you redistribute the fetched file, carry that notice with it. The NAM core is a git submodule
under its own licence (MIT, Steven Atkinson).

## Why this is more than bookkeeping

The record is derived as `10log10(P_nam/P_flat)` **on the DI given**, so the DI is part of the
measurement, not a fixture detail. A release that ships the calibration DI would be shipping someone's
performance; this repository asks for one and states that the result depends on it. The rig
container itself is assembled at runtime from shipped first-party defaults (`char/rig_defaults.json`,
with per-field provenance marks); no container fixture is needed — any local rig file can serve
as an optional `--container` cross-check template.
