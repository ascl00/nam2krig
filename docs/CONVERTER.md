# NAM to Kemper converter reference

Both Direct and cabinet-enabled rigs use the same conversion pipeline.
The [README](../README.md) covers setup and command-line examples.

## Entry points and outcomes

| Entry point | Result |
|---|---|
| `nam2krig` or `python3 nam_to_krig.py` | Process exit status |
| `python3 -m nam2krig.cli` | Same CLI and exit status |
| `nam2krig.convert(request)` | A `BuildResult` with the full trace |
| `nam2krig.converter.convert(request)` | Zero on success, raises `Refusal` otherwise |

The CLI returns 0 for a successful build, including one with warnings.
A refusal returns 2. An I/O error returns 1. A failed conversion preserves
any existing rig and report.

The optional report (`--json PATH`) uses schema `nam2krig.single-cell.build/1`. It records
the input identities, measurements, decisions, warnings, bank digests and
output hashes. Start with the warning reasons and the differences between
requested, applied and decoded values. Use `--verbose` for diagnostics.

## How the converter chooses the sound

### Measure the source

The NAM renderer operates at 48 kHz. The rig uses the Kemper's 44.1 kHz
frequency grid. The converter and downloader share strict DI validation:
44.1 kHz mono float32, exactly 782,742 frames, finite samples, and numerical
equivalence to a trusted reference within explicit tolerances. The original
48 kHz download is SHA-256 verified; the converted WAV's container bytes are
not pinned. The known approved DI hash is an exact-match offline exception.
Every other DI requires a verified 48 kHz source sidecar for numerical
equivalence; an arbitrary local DI is never a trusted fallback. If that source
is unavailable, conversion is refused. The DI digest is retained for provenance
and cache identity. The probe and calibration assets retain their exact asset
pins.

The DI provides the target spectrum. The probe measures small-signal gain.
Level sweeps run in parallel with up to six workers. They measure where
compression begins at 40 frequencies, from
roughly 172 Hz to 3.53 kHz. Each knee retains its validity and any retry
history. A missing knee alone cannot establish that an amp is clean.

By default, each conversion uses a temporary directory. Pass `--work DIR` to
retain renders and measurements across runs. The renderer cache includes the model, input, renderer and measurement
protocol. A failed acquisition invalidates the incomplete set of renders.

### Choose the cabinet and controls

With `--cab auto`, the converter uses model metadata and measured evidence
to choose a route. A capture that includes a cabinet can use the bundled
C80 preset. Its contribution is accounted for once when computing the amp
record, leaving a swappable cabinet in the rig. Direct uses empty cabinet
banks. Forcing `--cab off` on a full capture leaves its cabinet tone in the
amp record. Use `--cab on` to force C80.
See the [bundled cabinet asset guide](../src/nam2krig/calibration/assets/README.md#cabinet-assets).

The predictor uses the calibrated Gain and Distortion Sense pair for the
selected effective gain. The rig keeps the calculated Gain and writes neutral
Distortion Sense (raw 8192) to reduce pickup noise. Raising Gain to compensate
would reduce internal headroom. The gate, Definition and EQ calculations
stay the same. The instrument tag is independent of the cabinet route.

In the JSON report, `requested_controls.ds` is the calibration value and
`applied_controls.ds` is the value written to the rig. When they differ,
`applied_controls.ds_policy` is `neutral_playback`. Effective gain remains
the calibration coordinate, so it can overstate breakup at low input levels.

### Match breakup and tone

The drive stage compares measured knees with calibrated neutral knees.
It adjusts pre-amp EQ to match breakup across frequencies. The report
distinguishes measured and inferred corrections and shows how the curve
tapers beyond the measured region.

The predictor starts with a neutral response for the selected route.
Both routes share the calibration for the change caused by drive, sampled
at effective gains of 6000, 10000 and 13500. The record stage uses that
prediction to compute the post-amp EQ needed to match the target spectrum.

### Protect and verify the rig

The converter checks the 26 dB protection threshold before quantization.
The record format has a separate 42 dB ceiling. Upper-band protection
starts at bin 128, about 11 kHz. Direct also applies the K1 adjustment,
volume redistribution and O1 adjustment in that order.

The builder generates a container from the bundled defaults and writes
the drive (`0x11`), record (`0x21`) and cabinet (`0x31`, `0x41`) banks.
It reparses the rig and verifies the controls, banks and metadata before
atomically replacing the rig. When you request a report, the converter
publishes the pair with rollback and recovery. This checks the encoded data.
Internal DSP headroom requires a separate playback or render test.

## Following a conversion in code

Start at `pipeline.convert`. Each stage returns a named result for the
next stage or a terminal outcome. The table uses paths under `src/nam2krig`.

| Responsibility | Module |
|---|---|
| Arguments, validation and paths | `cli.py`, `request.py` |
| Source measurements and retries | `measure/` |
| Calibration data and integrity checks | `calibration/loader.py` |
| Route and controls | `conversion/cabinet.py`, `conversion/operating_point.py` |
| Drive and response | `conversion/drive.py`, `conversion/predictor.py` |
| Record and limits | `conversion/record.py`, `conversion/protection.py` |
| Rig assembly and independent readback | `kemper/` |
| Diagnostics and publication | `report.py`, `io_utils.py` |

## Verification

Run `python -m pytest tests -q -rs` for the full suite. The offline replay
tests use a synthetic stimulus with controlled identities and exercise the
real downstream algorithms, encoding, verification and publication. A different
valid WAV container is accepted; malformed audio is refused before measurement.

For the optional renderer checks, install the [fixtures](../fixtures/README.md)
and set `NAM_RAIL_RENDER=1`. Check the skip reasons to see which tests ran.
