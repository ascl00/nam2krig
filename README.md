# nam2krig

Standalone converter: **TONE3000 NAM model → Kemper `.krig` rig**, running fully offline —
no profiling session and no Kemper hardware needed. The only external programs it runs are the
[NAM core](https://github.com/sdatkinson/NeuralAmpModelerPlugin)
`render` binary and `ffmpeg`.

The tool converts one NAM at a time. Everything about the Kemper side that cannot be
measured from the NAM alone (the device's flat-build response per operating-point cell,
cabinet assets, the `Gain`→H3 law) was compiled **once, offline**, into
[`char/table.json`](char/table.json); conversion then reads only that table. The record
target is the output band-power ratio `10log10(P_nam / P_flat)` at 86.13 Hz bins
(44.1 kHz / 512), composed as `R = p_nam − p_flat + 0 dB level offset`.

Full contract, acceptance bars and stated bounds: [`docs/NAM_TO_KRIG_TOOL.md`](docs/NAM_TO_KRIG_TOOL.md)
and the one-page spec [`docs/CONVERTER_SPEC.md`](docs/CONVERTER_SPEC.md).

This project is **MIT-licensed** ([`LICENSE`](LICENSE)). The reference stimulus is a third-party MIT file and is
fetched, not redistributed; the NAM core is a git submodule under its own MIT licence. See
[`docs/RELEASE.md`](docs/RELEASE.md) for the full shipping and attribution policy.

## Layout

```
nam_to_krig.py   the converter — the single entry point (everything else is internal)
fetch_reference_di.py   downloads the reference stimulus (not redistributed; see below)
src/nam2krig/    its support modules (imported only by the entry script)
  build_rig.py          audited four-bank builder (four-bank-build/3)
  krig_events.py        this repo's own .krig/.kipr reader (params + blobs read-back)
  gen_container.py      container assembly from char/rig_defaults.json (no fixture seed)
  dsp_utils.py          band-power estimator, shelf, decay helpers
  far_score.py          far-build warning score
  krig_meta.py          rig metadata string slots
  nam_source_check.py   railed-source check (NAM core + ffmpeg only)
  n1_measure.py         NAM measurement helpers
  build_published_krig.py, decode_amp_blob.py, decode_amp_record.py,
  decode_cab_record.py, normalize_amp_record.py, cab_encode.py,
  write_krig_parameters.py    krig writer + record/blob codecs
src/tonekemper/   read-only format inspector (structural validation of rigs/NAMs)
char/             table.json — compiled characterisation (schema nam-krig-char/7)
                  rig_defaults.json — container skeleton + defaults with per-field
                  provenance marks (schema nam2krig-rig-defaults/1)
tests/            unit + fixture tests (fixture-dependent ones skip when absent)
docs/             tool contract, public spec, release manifest
fixtures/         PRIVATE, gitignored — see "What you must provide"
vendor/NeuralAmpModelerPlugin/   git submodule (NAM core source; you build `render`)
out/              runtime scratch (renders, reports, caches), gitignored
```

## Setup

Requires Python ≥ 3.10 with `numpy`, and `ffmpeg` on `PATH`.

```sh
git clone --recurse-submodules <this repo>
cd nam2krig
git submodule update --init --recursive     # if not cloned with --recurse-submodules

# Build the NAM core render binary in-tree, so it lands at the default path
# vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render:
cmake -S vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore \
      -B vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build \
      -DCMAKE_BUILD_TYPE=Release
cmake --build vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build -j --target render
```

If your CMake places `render` somewhere else inside the build tree, move or symlink it to
`vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render` — that is the path
both `nam_to_krig.py` and `nam_source_check.py` look for.

## What you must provide (gitignored, under `fixtures/`)

| file | why it is not shipped |
|---|---|
| `fixtures/di441.wav` | the reference **stimulus** the characterisation table was compiled on. **Not redistributed** — fetch it from TONE3000's own repository with `python3 fetch_reference_di.py` (see below). Any other DI works via `--di`, and changes the result. |
| `fixtures/probe.wav` | fixed synthetic stimulus (8 s); rendered through the NAM core at −30 dBFS to measure small-signal gain (`ss_gain`) against the table's compiled response — a class-guard input, never part of the rig. Supply or generate your own; note `ss_gain` comparisons only mean something if the stimulus matches what the table was compiled against. |
| `fixtures/cabs/*.kpreset` | cabinet preset assets referenced by `char/table.json` (the default cab-on asset is `Mesa Boogie 4x12`). Owner-derived; bring your own. |
| `fixtures/Mesa 1.nam`, `fixtures/01__fortin-cali-di-10.nam` | test fixtures only. |

The rig **container** is assembled at runtime from `char/rig_defaults.json`
(schema `nam2krig-rig-defaults/1`) by `src/nam2krig/gen_container.py` — no fixture needed.
`--container PATH` can point at any existing rig file to use as the template instead
(cross-check workflow).

### Get the reference stimulus

Every conversion measures the record on one input signal, so it needs a stimulus. This repository does
**not** redistribute one. The reference is `library/inputs/Power Thrash - Guitar.wav` from TONE3000's public
input library — the same library their website's in-browser NAM player uses — in
[`tone-3000/neural-amp-modeler-wasm`](https://github.com/tone-3000/neural-amp-modeler-wasm), which is
**MIT-licensed** (*MIT, Copyright (c) 2026 TONE3000*). Redistributing it is therefore very likely permitted with
attribution, **but we are not lawyers, so we do not**: fetch it from the copyright holder's repository —

```sh
python3 fetch_reference_di.py        # -> fixtures/di441.wav (44.1 kHz), sha256-verified
```

The script verifies the download against the sha256 `char/table.json` was compiled with and refuses anything
else. That file is the exact audio the shipped table was compiled on, so the numbers reproduce.

## Usage

```sh
python3 nam_to_krig.py --nam "path/to/Amp.nam" --out out/amp.krig
```

Defaults (all validated; see the spec): `--cell auto` (high cell for driven sources,
clean cell for clean ones), `--gain auto` (per-NAM H3 law where it compiles, fixed-Gain
fallback otherwise; a source cleaner than the grid clamps at the law's floor), `--ds 16383`, `--cab auto` (cab-on rig with a swappable asset for
cab-in sources; Direct-Amp for DI sources), `--gate 10100`. The build writes
`<out>.json` (report, including every decision under `--verbose`) and
`<out>.provenance.txt` next to the rig.

The **archival, byte-reproducible** build of the calibration source is:

```sh
python3 nam_to_krig.py --nam "fixtures/Mesa 1.nam" --out out/mesa1_archival.krig \
    --gain flat --cell high --no-metadata        # the archival byte-reproducible build
```

## Tests

```sh
python3 -m pytest tests/ -q        # fast pass; fixture-dependent tests skip when absent
```

The converter is standalone: `tests/test_nam_to_krig.py::StandaloneGuardTest` pins the dependency
surface — every import in a shipped module must be stdlib, numpy, or local code, and the render
stage may execute only the NAM core and `ffmpeg`; `tests/test_krig_events.py` pins the behaviour of
this repo's own rig reader.

## Provenance note

This repository contains **first-party code only**, plus the NAM submodule. The `.krig` reader
(`src/nam2krig/krig_events.py`) is first-party, and an enforcement test pins every import in a
shipped module to the stdlib, numpy, or local code.
See [`docs/RELEASE.md`](docs/RELEASE.md).
