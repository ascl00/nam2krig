# Conversion and test fixtures

See [setup](../README.md#setup) for installation and the reference download.
Paths below are relative to this directory. Only the synthetic probe is bundled.

| File | Purpose |
|---|---|
| `probe.wav` | Small-signal gain measurement |
| `di441.wav` | Reference DI downloaded by the setup script |
| `cabs/Mesa Boogie 4x12 - 2026-11-26 16-18-00.kpreset` | default cab-on asset (`--cab auto`) |
| `cabs/FlatUnityIR48kHz24bi - 2026-11-26 16-13-01.kpreset` | `--cab flat` asset |
| `cabs/MesaOversizedSM57VR2 - 2026-11-26 16-14-52.kpreset` | alternate compiled cab row |
| `Mesa 1.nam` | Calibration test — [Mesa Dual](https://www.tone3000.com/tones/mesa-dual--74661) by gotzonxxl, model **Mesa 1** |
| `01__fortin-cali-di-10.nam` | Railed-source test — [Fortin Cali 50 Tight Metal](https://www.tone3000.com/tones/fortin-cali-50-tight-metal--91627) by ultimatemetalguitartones, model **Fortin Cali DI 10** |

On each TONE3000 page, select **Download Tone**. Save the indicated A2 model
in this directory using the exact filename shown above.

Cabinet presets must match the SHA-256 hashes in the characterisation table.
Renaming a different preset won’t work. Use `--cab off` without presets.

To regenerate the probe, run `python3 src/nam2krig/make_probe.py` from the
repository root. The probe test checks its exact contents.
