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

## Later / optional

- [ ] One-line doc check: S4 stage description mentions cabinet-off as a
      parameter write; empirically unit 1536 passes through and cabinet-off
      lives in the bank blob contents — verify and correct the wording
