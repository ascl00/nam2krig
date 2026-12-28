# Conversion inputs and test fixtures

See [setup](../README.md#setup) for installation and the reference download.
Paths below are relative to this directory. This directory contains only
externally sourced inputs; bundled calibration assets live under
`src/nam2krig/calibration/assets/`.

## Required for conversion

| File | Purpose |
|---|---|
| `di441.wav` | Reference DI downloaded by `fetch_reference_di.py` and required by the default converter |

Run `python3 fetch_reference_di.py` from the repository root to download and
convert this file. The script retains `di441_source.wav` as the verified 48 kHz
reference for later conversions. It downloads **only** the reference DI; it
does not download the NAM models below.

## Optional test-only fixtures

The following externally sourced NAM models are used only by unit, integration,
or research tests. **They are not required to execute the converter.** They are
not downloaded by `fetch_reference_di.py`; download them manually only if you
want to run the corresponding tests.

| File | Test purpose and source |
|---|---|
| `Mesa 1.nam` | **Optional test fixture:** calibration test using [Mesa Dual](https://www.tone3000.com/tones/mesa-dual--74661) by gotzonxxl, model **Mesa 1** |
| `01__fortin-cali-di-10.nam` | **Optional test fixture:** railed-source test using [Fortin Cali 50 Tight Metal](https://www.tone3000.com/tones/fortin-cali-50-tight-metal--91627) by ultimatemetalguitartones, model **Fortin Cali DI 10** |

To obtain an optional test model, select **Download Tone** on its TONE3000 page
and save the indicated A2 model in this directory using the exact filename
shown above.
