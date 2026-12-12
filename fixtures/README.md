# fixtures/ — private, gitignored inputs

Nothing in this directory is committed. Place the following here (see the root
README "What you must provide" for why each is not shipped):

| file | used by |
|---|---|
| `di441.wav` | default `--di` (the reference stimulus the table was compiled on). **Fetch it** with `../fetch_reference_di.py` — it is not distributed with this repository |
| `probe.wav` | default `--probe` (fixed synthetic stimulus; small-signal class-gain measurement only) |
| `cabs/Mesa Boogie 4x12 - 2026-11-26 16-18-00.kpreset` | default cab-on asset (`--cab auto`) |
| `cabs/FlatUnityIR48kHz24bi - 2026-11-26 16-13-01.kpreset` | `--cab flat` asset |
| `cabs/MesaOversizedSM57VR2 - 2026-11-26 16-14-52.kpreset` | alternate compiled cab row |
| `Mesa 1.nam` | test fixture (calibration source) |
| `01__fortin-cali-di-10.nam` | test fixture (railed-source check) |

The cab preset files are sha256-keyed by rows in `char/table.json`; replacing one with a
different file makes the matching `--cab on` build refuse (by design — an uncompiled or
changed asset is never silently measured).
