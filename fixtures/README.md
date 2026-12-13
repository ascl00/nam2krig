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

## Cabinets

The converter can only **write** a cabinet whose response it has *measured*. A
cabinet-on rig is built subtractively (`amp = total − cabinet`), so the asset's
own recorded response is part of the amp record; substituting an unmeasured
cabinet would be a guess. That is why `--cab on` requires a preset whose SHA-256
matches a row in the characterisation table, and why the shipped table has just
the two presets listed above.

They are not distributed with this repository. If you own the matching presets,
drop them in this directory under the exact names above. Otherwise `--cab auto`
falls back to a Direct-Amp rig and says so.

### Using your own cabinet

You can still put a cabinet of your choosing in the signal path:

1. Get an impulse response. [TONE3000](https://www.tone3000.com/) hosts IRs
   alongside NAM models; a 44.1 or 48 kHz mono or stereo IR is fine.
2. Import it into Kemper Rig Manager, which turns an IR into a cabinet, and
   save/export it as a cabinet preset (`.kpreset`).
3. Load that cabinet onto the converted rig in Rig Manager, or import it on the
   Profiler itself. With `--cab off` the converter produces a Direct-Amp rig, so
   the cabinet is yours to choose there.

A NAM that already includes a cabinet does not need any of this: `--cab off`
keeps that cabinet baked into the record.

Note that replacing the cabinet of a **cabinet-on** build changes the tone — the
amp record was derived against the cabinet that was compiled in, so a 1:1 swap is
only exact for that asset. That is a property of the subtractive split, not a bug.
