# nam2krig

Convert a Neural Amp Modeler (`.nam`) model into a Kemper `.krig` rig.
Once set up, conversion runs offline without a profiling session or Kemper hardware.

The converter plays a dry guitar recording through the model and uses the result
to choose amp settings and shape the rig’s frequency response. Expect an
approximation. Listen for differences in gain, pick attack and note decay.

## Setup

Install Git, Python 3.10 or later, CMake, a C++ compiler and an `ffmpeg` build
with soxr support. Make sure `ffmpeg` is on your `PATH`.

### Clone and install

```sh
git clone --recurse-submodules https://github.com/ascl00/nam2krig.git
cd nam2krig
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

The editable install puts `nam2krig` and `tonekemper` (with NumPy) on the
interpreter's path; re-run it after pulling changes to the package layout.

For an existing checkout, run `git submodule update --init --recursive`
from the repository root to fetch the NAM sources.

### Build the NAM renderer

```sh
core=vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore
cmake -S "$core" -B "$core/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$core/build" --target render -j
```

The converter expects `$core/build/tools/render`. If CMake puts the binary
elsewhere, move or symlink it to that location.

### Get the reference recording

```sh
python3 fetch_reference_di.py
```

This downloads TONE3000’s *Power Thrash - Guitar* and verifies its SHA-256
against the recording used for calibration. You can skip the download and pass
`--di path/to/dry.wav` with at least 10 seconds of dry playing. The recording
affects the result.

## Usage

Run from the repository root with a 44.1 or 48 kHz NAM model.
Automatic cabinet selection is the default for a cabinet-in source and uses the
shipped generated C80 cabinet asset.

A complete example with a public cabinet-in model (the
[Mesa Dual](https://www.tone3000.com/tones/mesa-dual--74661) tone by gotzonxxl,
model **Mesa 1**) — download the `.nam` from that page, then:

```sh
python3 fetch_reference_di.py
python3 nam_to_krig.py --nam "Mesa 1.nam" --out out/mesa1.krig
```

That is the whole distance from a fresh checkout to a playable rig with a
swappable cabinet, with no private or third-party preset assets.

For a Direct Amp rig instead, pass `--cab off`:

```sh
python3 nam_to_krig.py --nam "path/to/Amp.nam" --out out/amp.krig --cab off
```

This keeps the model’s entire tone in the amp section. If the model already
includes a cabinet, its sound stays baked in.

For automatic cabinet selection, omit `--cab off`. If the converter detects a
cabinet it uses the generated first-party `synthetic-generic-4x12-v1.kpreset`
asset to create a swappable cabinet. `--cab flat` uses the generated
`synthetic-flat-control.kpreset` control asset. Both are reproduced
byte-for-byte by `tools/synthetic_cabinet.py` from the sanitized
`tools/synthetic_cabinet_manifest.json` (see the [fixture guide](fixtures/README.md#cabinets));
the generator creates the preset files, while the cabinet calibration rows in
`char/table.json` are measured offline and frozen separately. No third-party
preset is needed. When a compiled asset or row is absent, automatic mode falls
back to a Direct Amp rig with the model's cabinet baked into the record and
prints why. An explicit `--cab on --cab-preset PATH` still refuses a missing,
changed or uncompiled asset instead of substituting another one.

If you want a cabinet of your own, an impulse response downloaded from TONE3000
can be imported into Kemper Rig Manager, saved as a cabinet preset and loaded
onto the converted rig. See [Cabinets](fixtures/README.md#cabinets) for the
detail, including why the converter can only *write* a cabinet it has measured.

```sh
python3 nam_to_krig.py --nam "path/to/Amp.nam" --out out/amp.krig --verbose
```

The converter selects the amp settings automatically. Generated rigs are
classified as guitar by default. Use `--instrument bass` or
`--instrument acoustic` to change the classification. On ordinary automatic
Direct-Amp high-cell builds whose composed record peaks above 26 dB, the
converter lowers Amp Volume and restores up to 6 dB via Rig Volume; very loud
sources play quieter, while earlier-stage clipping is not guaranteed to be
removed. See the [converter reference](docs/CONVERTER.md#automatic-direct-amp-headroom-correction)
for the exact scope, units and exclusions.

For eligible automatic amp-and-cab builds, the converter measures breakup
at 40 frequencies and adjusts [drive EQ](docs/CONVERTER.md#frequency-dependent-drive)
without changing Gain or volume. This adds about 23 seconds on the test
machine on a first run. Reuse a `--work` directory to cache the measurements.
Use `--no-dense-drive` to compare against the original conversion.
The JSON report’s `dense_drive.status` shows whether the correction applied.

`--help` groups the options: everyday conversions need only the first group;
the advanced and compatibility/research groups cover renderers, caches,
strict policies and the isolated experiments (legacy Gain strategies,
spectral refinement, static EQ), none of which a normal build touches.

Alongside `out/amp.krig`
it writes `amp.krig.json` with measurements and `amp.krig.provenance.txt`
with build details. Use `--verbose` to trace decisions and `--help` to list options.

See the [converter reference](docs/CONVERTER.md) for tuning options,
warning explanations and listening results.

## Limits

- This is an experimental, independent interoperability tool, not a product.
- Accuracy varies between models. The converter measures a frequency response and
  an operating point; it does not reproduce a model's nonlinear behaviour exactly.
- Hardware validation is limited to a small number of rigs on one Profiler.
- Generated rigs can be loud or harsh. Audition them at a low listening level first.
- You are responsible for respecting the licences of the source models and of any
  cabinet presets you use with `--cab on`.

## Tests

```sh
python3 -m pip install -e . pytest
python3 -m pytest tests/ -q
```

Tests that need unavailable fixtures are skipped.

## Provenance

The rig container is assembled from `char/rig_defaults.json`, which records how
each default was obtained (`provenance` in that file): values come from publicly
distributed rig files parsed with this repository's own reader, or from the
project's own hardware exports. No Kemper firmware, factory rig, third-party
cabinet preset or third-party model is bundled; the default synthetic cabinet
and flat-control assets are generated first-party by this project from a
sanitized manifest (`tools/synthetic_cabinet.py`), which regenerates the preset
bytes but does not measure calibration. The characterisation table
(`char/table.json`) holds measurements made by this project; its cabinet rows
cover the two shipped generated assets by hash. Legacy third-party presets and
their rows are not shipped.

## Disclaimer

This is an independent interoperability project. It is not affiliated with,
endorsed by, or supported by Kemper GmbH, Neural Amp Modeler or TONE3000.
All trademarks belong to their respective owners.

## Licence and attribution

nam2krig uses the [MIT licence](LICENSE). The [NAM submodule](https://github.com/sdatkinson/NeuralAmpModelerPlugin)
has its own MIT licence (Steven Atkinson). The reference recording comes from
[TONE3000’s input library](https://github.com/tone-3000/neural-amp-modeler-wasm)
(MIT, © 2026 TONE3000). It is downloaded separately. Keep the upstream
licence and copyright notice with any redistributed copy.
