# Conversion and test fixtures

See [setup](../README.md#setup) for installation and the reference download.
Paths below are relative to this directory. The synthetic probe and the two
generated first-party cabinet presets are bundled.

| File | Purpose |
|---|---|
| `probe.wav` | Small-signal gain measurement |
| `di441.wav` | Reference DI downloaded by the setup script |
| `cabs/synthetic-generic-4x12-v1.kpreset` | generated first-party default cab-on asset (`--cab auto`) |
| `cabs/synthetic-flat-control.kpreset` | generated first-party flat control asset (`--cab flat`) |
| `Mesa 1.nam` | Calibration test — [Mesa Dual](https://www.tone3000.com/tones/mesa-dual--74661) by gotzonxxl, model **Mesa 1** |
| `01__fortin-cali-di-10.nam` | Railed-source test — [Fortin Cali 50 Tight Metal](https://www.tone3000.com/tones/fortin-cali-50-tight-metal--91627) by ultimatemetalguitartones, model **Fortin Cali DI 10** |

On each TONE3000 page, select **Download Tone**. Save the indicated A2 model
in this directory using the exact filename shown above.

Cabinet presets used by `--cab on` must match the SHA-256 hashes in the
characterisation table. Renaming a different preset won’t work. Use `--cab off`
without presets.

To regenerate the probe, run `python3 src/nam2krig/make_probe.py` from the
repository root. The probe test checks its exact contents.

## Cabinets

The converter can only **write** a cabinet whose response it has *measured*. A
cabinet-on rig is built subtractively (`amp = total − cabinet`), so the asset's
own recorded response is part of the amp record; substituting an unmeasured
cabinet would be a guess. That is why `--cab on` requires a preset whose SHA-256
matches a row in the characterisation table. The shipped default asset is the
generated first-party synthetic cabinet (`synthetic-generic-4x12-v1.kpreset`);
`--cab flat` uses its generated neutral flat control
(`synthetic-flat-control.kpreset`). Both are shipped here and can be regenerated
byte-for-byte from the stable generator and sanitized manifest at the repository
root:

```sh
python3 tools/synthetic_cabinet.py generate-preset \
  --manifest tools/synthetic_cabinet_manifest.json --out-dir /tmp/nam2krig-cabs
```

The generator reproduces the preset files only; it does not measure calibration.
The cabinet rows in `char/table.json` (including the flat-control contribution at
every DS rung) are measured offline and frozen separately. Legacy third-party
presets are not bundled; use `--cab off` or supply a table compiled for your own
asset. An explicit request for a missing, changed or uncompiled preset is
refused rather than substituted; when the default asset or row is absent,
`--cab auto` falls back to a Direct-Amp rig and says so.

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
