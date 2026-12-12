# TODO

Working list for this repository. Provenance detail lives with the data it
annotates (`char/rig_defaults.json`); this file tracks what is done and what
is pending.

## Container generator (first pass complete; hardware session pending)

Goal: `nam_to_krig.py` assembles the full rig container from scratch — no
fixture seed required at runtime — while output stays **byte-identical** to
the seeded pipeline (oracle `sha256 aad58162…` for the default Mesa 1 build).

- [x] Coverage audit of inherited container values against a 506-rig corpus of
      publicly distributed rig files; per-field provenance classes assigned
      (universal / modal / widespread-minority / pending-hardware)
- [x] `char/rig_defaults.json` — event skeleton + default values + per-field
      provenance marks (round-trip verified against the reference container)
- [x] `src/nam2krig/gen_container.py` — emitter mirroring the `krig_events`
      encoding (f02 7-bit value pairs, f04 framing constants, varlen track)
- [x] Wire into `nam_to_krig.py`; keep `--container` as an override so the
      fixture can still be used for cross-checks
- [x] Gates: structural equivalence vs the reference container; byte oracle;
      emitter↔parser round-trip on every event class

## Hardware verification / export (owner session)

Clears the `pending_hardware_confirmation` marks in `char/rig_defaults.json`.
The values themselves do not change — output byte-identity is the invariant —
this step establishes device-side provenance for the marked fields.

- [ ] Create a neutral rig on the Profiler (all components removed, signal
      path set neutral) or factory-reset, then export its `.krig` through the
      public workflow (Profiler UI / Rig Manager)
- [ ] Compare the export against the marked items:
  - stomp block indices 8, 9, 10, 22, 52 (weak corpus support: exact block
    seen in ~11 distributed rigs)
  - extended (func `0x06`) events ×8 — semantics still undecoded anywhere;
    the export also enables an inertness test (do these tables affect sound?)
  - string slots 0x06 (zero corpus occurrences) and 0x21 (cabinet
    author — one corpus occurrence). Slots 0x22/0x23 turned out to be a common
    rig-tooling convention (45 corpus rigs) and are classified
    `observed_in_corpus`, not pending
- [ ] Update the data file's provenance marks to reflect the outcome

## Metadata coverage gap (separate change; own baseline)

`krig_meta` writes 9 string slots from build/NAM metadata. Slots 0x06, 0x21
(cabinet author) and 0x22/0x23 (cabinet creation tags) currently pass through
from the reference container instead. Extending coverage would stop shipping
donor-rig residue in generated rigs:

- [ ] Decide first-party values for those slots (empty vs build-derived)
- [ ] Extend `krig_meta` slot coverage + tests
- [ ] Re-baseline the byte oracle (expected: display strings only — confirm on
      a hardware spot-check of one changed rig)
- [ ] Drop the now-unneeded pass-through literals from `char/rig_defaults.json`

## Later / optional

- [ ] One-line doc check: S4 stage description mentions cabinet-off as a
      parameter write; empirically unit 1536 passes through and cabinet-off
      lives in the bank blob contents — verify and correct the wording
- [ ] Consider a short `docs/RIG_DEFAULTS.md` explaining the provenance
      categories and the audit method for future contributors