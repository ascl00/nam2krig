# nam2krig

Convert a Neural Amp Modeler (`.nam`) model into a Kemper `.krig` rig.
Once set up, conversion runs offline without a profiling session or Kemper hardware.

The converter plays a dry guitar recording through the model and uses the result
to choose amp settings and shape the rig’s frequency response. Expect an
approximation. Listen for differences in gain, pick attack and note decay.
Rigs leave Distortion Sense at zero to avoid boosting pickup noise. High-gain
rigs may clean up sooner than the NAM when you turn down the guitar volume.

## Download a portable build

Check [GitHub Releases](https://github.com/ascl00/nam2krig/releases) for
prebuilt packages. They include Python, the NAM renderer and FFmpeg.
If no package is available for your platform, use the source setup below.

### Windows (64-bit Intel or AMD)

The Windows build is unsigned. When you first open `nam2krig.exe`, Windows
may ask you to confirm that you want to run a downloaded file. You may also
see a separate prompt for a cloud security scan. If the scan is unavailable
and you're unsure about the file, wait and try again later.

1. Download `nam2krig-windows-x64.zip` and choose **Extract all**.
2. Open the extracted `nam2krig` folder. Keep `_internal` beside the executable.
3. Double-click `nam2krig.exe` and choose a `.nam` file, or drag one model onto
   the executable. Wait for the conversion to finish.
4. Import the new `.krig` beside your model into Rig Manager. If a rig with
   that name already exists, move or rename it first.

### Apple Silicon and Linux x64

Extract `nam2krig-macos-arm64.tar.gz` or `nam2krig-linux-x64.tar.gz`.
Open a terminal in the extracted `nam2krig` folder and run
`./nam2krig "/path/to/My Amp.nam"`.

### First run

The first conversion downloads and verifies TONE3000’s reference recording.
Your model stays on your computer. Later conversions use the cached recording
and work offline. Portable builds are unsigned, so your operating system may
show a warning or block execution.

The portable executable also accepts all the [command-line options](#usage)
below. In PowerShell, use `.\nam2krig.exe` in place of `nam2krig`.

## Setup from source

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

This downloads TONE3000’s *Power Thrash - Guitar*, verifies the SHA-256 of the
original 48 kHz source and converts it to 44.1 kHz. The converted WAV must be
mono float32 with exactly 782,742 frames and finite samples, and must match the
trusted source numerically within explicit tolerances. Its container bytes are
not pinned: FFmpeg metadata and small resampler differences are allowed. The
known approved DI hash is accepted as an exact offline match; other derivatives
require the verified source sidecar.

## Usage

Convert a model to a Kemper rig with just the input and output paths.

```sh
nam2krig --nam "path/to/Model.nam" --out out/model.krig
```

By default, the only file saved is `out/model.krig`. The converter measures
40 frequencies in parallel batches and may repeat uncertain measurements.
A conversion can take tens of seconds, depending on your model and CPU.
Temporary renders are removed when the command finishes.

The Mesa 1 and Fortin models listed in [fixtures/README.md](fixtures/README.md)
are optional test fixtures, not execution requirements.

For a Direct Amp rig instead, pass `--cab off`:

```sh
nam2krig --nam "path/to/Amp.nam" --out out/amp.krig --cab off
```

This keeps the model’s entire tone in the amp section. If the model already
includes a cabinet, its sound stays baked in.

By default, the converter detects whether the capture includes a cabinet.
Use `--cab on` to force the bundled, swappable C80 cabinet
(`synthetic-generic-4x12-v1.kpreset`). The asset is
reproduced byte-for-byte by `tools/synthetic_cabinet.py` from the sanitized
`tools/synthetic_cabinet_manifest.json` (see the [bundled asset guide](src/nam2krig/calibration/assets/README.md#cabinet-assets)).
If you want a cabinet of your own, play the Direct Amp rig through an external
cabinet/IR as usual.

The converter selects and links the amp controls (effective Gain, written
Gain, DistortionSense and Definition), measures drive corrections at 40
frequencies, predicts and compensates the frequency response, applies the
validated record protection and publishes a verified rig. It defaults to
guitar instrumentation; use `--instrument bass` or `--instrument acoustic` to
change the classification. Use `--strict-rail` to refuse a railed source.
Run `nam2krig --help` for all supported options. Unknown options exit with
status 2 before conversion and produce no JSON report.

### Diagnostics and repeat conversions

Use any of these options independently.

- `--verbose` prints measurement and decision details.
- `--json PATH` saves the full conversion report, including warnings, controls
  and verification results.
- `--work DIR` keeps renders and measurements for reuse. Give each model
  its own directory. You can delete it when you no longer need the cache.

```sh
nam2krig --nam "path/to/Amp.nam" --out out/amp.krig \
  --json out/amp.krig.json --work out/amp_work
```

Warnings go to stderr. A successful build exits 0 even with warnings.
A refusal exits 2 and preserves any existing rig and report. An I/O error
exits 1. Existing reports are left untouched when you omit `--json`.

See the [converter reference](docs/CONVERTER.md) for the default-path details,
measurements, control selection and verification.

## Limits

- This is an experimental, independent interoperability tool, not a product.
- Accuracy varies between models. The converter measures a frequency response and
  an operating point; it does not reproduce a model's nonlinear behaviour exactly.
- Hardware validation is limited to a small number of rigs on one Profiler.
- Generated rigs can be loud or harsh. Audition them at a low listening level first.
- The validated default path is constrained to its calibrated domain: 48 kHz NAMs,
  44.1 kHz rigs, the verified reference DI download/probe, the shipped C80 cabinet asset for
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
