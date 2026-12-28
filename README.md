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
interpreter's path and installs the `nam2krig` console command; re-run it
after pulling changes to the package layout. The repository-root script
`python3 nam_to_krig.py` exposes the same parser and pipeline.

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

This downloads TONE3000’s *Power Thrash - Guitar*, verifies the 48 kHz
source and converts it to 44.1 kHz. The converter also checks the exact
bytes of the converted WAV. Some FFmpeg builds produce a different file
even when the source hash matches, causing `di_digest_mismatch`.

## Usage

For example, download **Mesa 1** from the
[Mesa Dual](https://www.tone3000.com/tones/mesa-dual--74661) capture by
gotzonxxl and run the following command.

```sh
nam2krig --nam "Mesa 1.nam" --out out/mesa1.krig
```

For a Direct Amp rig instead, pass `--cab off`:

```sh
nam2krig --nam "path/to/Amp.nam" --out out/amp.krig --cab off
```

This keeps the model’s entire tone in the amp section. If the model already
includes a cabinet, its sound stays baked in.

For automatic cabinet selection, omit `--cab off`. If the converter detects a
cabinet it uses the generated first-party `synthetic-generic-4x12-v1.kpreset`
asset to create a swappable cabinet. The validated single-cell path accepts
only that C80 asset (by content digest); `--cab flat` and custom cabinet
presets are refused with a clear reason rather than substituted. The asset is
reproduced byte-for-byte by `tools/synthetic_cabinet.py` from the sanitized
`tools/synthetic_cabinet_manifest.json` (see the [fixture guide](fixtures/README.md#cabinets)).
If you want a cabinet of your own, play the Direct Amp rig through an external
cabinet/IR as usual.

```sh
nam2krig --nam "path/to/Amp.nam" --out out/amp.krig --verbose
```

The converter selects and links the amp controls (effective Gain, written
Gain, DistortionSense and Definition), measures drive corrections at 40
frequencies, predicts and compensates the frequency response, applies the
validated record protection and publishes a verified rig. It defaults to
guitar instrumentation; use `--instrument bass` or `--instrument acoustic` to
change the classification. `--single-cell` is accepted as a compatible redundant
spelling of the default. `--strict-rail` refuses a railed source instead of
warning.

The converter refuses incompatible manual controls and legacy strategy
options. Run `nam2krig --help` for details.

Default stderr shows grouped, actionable warnings (one concise line per issue);
routine diagnostics remain in the JSON report and are shown with exact values
by `--verbose`. A warning still publishes the verified rig and exits 0; a
refusal prints `REFUSED [stage/code]: reason`, publishes no new rig and exits 2;
an I/O error exits 1. Existing output rig and report files are preserved on
refusal, and output collision checks and atomic publication are retained.

`--help` groups the options: everyday conversions need only the first group;
the advanced and compatibility/legacy groups cover renderers, caches, strict
policies and options that are refused by the default path.

Alongside `out/amp.krig` the default path writes `amp.krig.json` (schema
`nam2krig.single-cell.build/1`) with the complete decision trace, structured
warnings, controls, bank digests and runtime verification scope. Use
`--verbose` to print the same trace and causes, and `--json PATH` to relocate
the report. A `--work` directory caches source renders and measurements.

See the [converter reference](docs/CONVERTER.md) for the default-path details,
measurements, control selection and verification.

## Limits

- This is an experimental, independent interoperability tool, not a product.
- Accuracy varies between models. The converter measures a frequency response and
  an operating point; it does not reproduce a model's nonlinear behaviour exactly.
- Hardware validation is limited to a small number of rigs on one Profiler.
- Generated rigs can be loud or harsh. Audition them at a low listening level first.
- The validated default path is constrained to its calibrated domain: 48 kHz NAMs,
  44.1 kHz rigs, the pinned reference DI/probe, the shipped C80 cabinet asset for
  cab-on rigs and `--instrument guitar` calibration. Other inputs are refused or
  warned; no universal safety claim is made.
- Known limitations carried into this baseline include the PRS `cd2e5a63` hot-output
  margin exception (0.354 dB against the 1 dB policy, zero rails), missing paired-knee
  comparisons for `1a6fe0d1` and `4a680c4c`, and remaining tonal limitations (for
  example `3ceabb23` and the C80 endpoint cases). Listen before relying on a rig.
- You are responsible for respecting the licences of the source models and of any
  cabinet presets you use.

## Tests

```sh
python3 -m pip install -e . pytest
python3 -m pytest tests/ -q
```

Tests that need unavailable fixtures are skipped. Pure unit checks live under
`tests/unit`, deterministic replay under `tests/golden` and controlled
integration checks under `tests/integration`.

## Provenance

The rig container is assembled from `src/nam2krig/calibration/assets/rig_defaults.json`, which records how
each default was obtained (`provenance` in that file): values come from publicly
distributed rig files parsed with this repository's own reader, or from the
project's own hardware exports. No Kemper firmware, factory rig, third-party
cabinet preset or third-party model is bundled; the default synthetic cabinet
and flat-control assets are generated first-party by this project from a
sanitized manifest (`tools/synthetic_cabinet.py`), which regenerates the preset
bytes but does not measure calibration. The characterisation table
(`src/nam2krig/calibration/assets/table.json`) holds measurements made by this project; its cabinet rows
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
