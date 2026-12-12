# TODO

Working list for this repository. Provenance detail lives with the data it
annotates (`char/rig_defaults.json`); this file tracks what is done and what
is pending.

## Rig container and hardware verification

- [x] Generate the rig container from `char/rig_defaults.json` without a seed.
      Keep `--container` for template comparisons.
- [x] Audit the reference against 506 distributed rigs and record field provenance.
- [x] Compare two manually cleared Profiler exports from different authors
      and the Acoustic and Legacy reverb variants (2026-12-13). Record the
      export hashes and observations in the defaults file.
- [x] Verify that provenance edits alone preserve the original Mesa 1 bytes.
- [x] Adopt the eight cleared effect blocks, clear slots 0x06 and 0x21–0x23,
      and add instrument selection. Pin the new default Mesa 1 SHA-256 in
      `tests/test_gen_container.py` and check all four profile banks against
      the previous build.
- [x] Verify Mesa 1 in Rig Manager 4.3.13. The import shows Guitar, the expected
      amp, cabinet and author, a blank cabinet author and eight empty effect slots.
- [ ] Compare the new Mesa 1 rig with the previous build by ear on the Profiler.
- [ ] Investigate the audio impact of the opaque extended fields before
      changing their values or adding the trailing 0x701E event.

See the [hardware observations](docs/CONVERTER.md#hardware-observations)
for the scope of the comparison.

## Per-source EQ residual (the 9-vs-10 axis; deferred deliberately)

Every listening round ends with the same note: *"a definite small EQ difference, consistently across
all of the rigs — the reason for 9 rather than 10."* Measured, it is the **1.0 dB mid residual** (the
audible-band 300 Hz–1 kHz error is **1.02 dB** against **1.55 dB** over 86 Hz–8 kHz), and it is the
largest remaining *systematic* error on a good match.

- [ ] Fit the residual **per source**: render the build, compare 1/6-octave band power to the NAM's,
      Newton-step the record (mean-centred, level-neutral). The lab instrument exists
      (`tools/lab/refine_record.py`: 11/12 sources refine, static residual **1.61 → 0.85 dB**).
- [ ] Ship it only if a per-source arm beats the current build by ear on fresh sources; the **shared**
      mean curve was already rejected (7/11 preferred the un-corrected build, even though it lowered
      the static residual on 9/11) — the residual is per-source, so a fixed curve cannot fix it.
- [ ] Note the bound: the static residual is **not a preference proxy** (three metrics have now
      disagreed with the ear), so this needs a listening test, not a metric.

**Why deferred:** it is small and hard to hear while the obvious classes (the gain fallback and the
hot row) are still wrong on a minority of sources. Revisit once those are closed; the owner asked for
this to be tracked rather than fixed now.

## Later / optional

- [ ] One-line doc check: S4 stage description mentions cabinet-off as a
      parameter write; empirically unit 1536 passes through and cabinet-off
      lives in the bank blob contents — verify and correct the wording
