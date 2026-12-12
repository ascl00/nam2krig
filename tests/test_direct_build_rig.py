"""Tests for the four-bank direct-record builder (src/nam2krig/build_rig.py).

Two contracts are pinned here:

1. **The new one (default): no source bytes.** A bank is either `computed` (encoded here into
   a fresh block with the computed neutral header and a fixed seed pair) or `session` (a
   supplied published block). Any plan that would take a block, a header or a seed from a
   source rig is refused with an error naming the bank. `legacy_source_copy=True` reproduces
   the archived transplant behaviour and marks every such bank `transplant-legacy`.
2. **The old transplant behaviour is still exactly reproducible** under that flag, so no
   archived build has to be re-derived by hand.

Everything here is synthetic: no owner rig or capture fixture is needed.
"""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig import build_published_krig as bpk  # noqa: E402

from nam2krig import build_rig as br  # noqa: E402


# --------------------------------------------------------------------------- fixtures
def varlen(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def blob_payload(bank: int, block: bytes) -> bytes:
    return (b"\x00\x20\x33" + b"\x00\x00\x04" + bytes((0, 0, bank, 0, 0))
            + bpk.encode14(len(block)) + block + b"\xF7")


def container_bytes(blocks: dict[int, bytes]) -> bytes:
    body = b""
    for bank, block in blocks.items():
        payload = blob_payload(bank, block)
        body += varlen(0) + b"\xF0" + varlen(len(payload)) + payload
    track = b"KTrk" + len(body).to_bytes(4, "big") + body
    return b"KThd" + b"\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0" + track


def raw_legacy(seed: int = 7) -> bytes:
    rng = random.Random(seed)
    record = bytes(rng.randrange(0x00, 0x80) for _ in range(522))
    body = bytes((3,)) + record
    return body + bytes((bpk.blob_checksum(body),))


def make_bank(header, seeds, bins, seed: int = 1) -> bytes:
    return br.encode_record(raw_legacy(seed), bins, header=header, seeds=seeds)


HEADER_SOURCE = (0.25, 0.5, -1.0, -1.0)
HEADER_CONTAINER = (0.5, -1.0, -1.0, -1.0)
FLAT = tuple([1.0 / 128.0] * 256)


def make_rigs(tmp: Path, *, container_header=HEADER_CONTAINER,
              source_header=HEADER_SOURCE) -> tuple[Path, Path]:
    container_blocks = {
        0x11: make_bank(HEADER_CONTAINER, (11, 12), FLAT, seed=11),
        0x21: make_bank(container_header, (30, 63), FLAT, seed=21),
        0x31: make_bank(container_header, (56, 114), FLAT, seed=31),
        0x41: make_bank(HEADER_CONTAINER, (98, 125), FLAT, seed=41),
    }
    source_blocks = {
        0x11: make_bank(HEADER_SOURCE, (1, 2), FLAT, seed=51),
        0x21: make_bank(source_header, (3, 4), FLAT, seed=61),
        0x31: make_bank(source_header, (5, 6), FLAT, seed=71),
        0x41: make_bank(HEADER_SOURCE, (7, 8), FLAT, seed=81),
    }
    container = tmp / "container.kipr"
    container.write_bytes(container_bytes(container_blocks))
    source = tmp / "source.krig"
    source.write_bytes(container_bytes(source_blocks))
    return container, source


def plans_all_computed(bins=FLAT) -> dict:
    return {bank: br.BankPlan("derive", tuple(bins)) for bank in br.BANKS}


class ComputedContractTest(unittest.TestCase):
    def test_default_banks_are_computed_and_carry_no_source_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            out = tmp / "built/rig.krig"
            result = br.build_rig(container, out, plans=plans_all_computed(),
                                  reference=source)
            report = result.report
            for bank in br.BANKS:
                label = f"0x{bank:02x}"
                self.assertEqual(report["banks"][label]["provenance"], "computed")
                self.assertEqual(report["banks"][label]["template"], "computed")
                self.assertEqual(report["banks"][label]["seeds"], list(br.NEUTRAL_SEEDS))
                self.assertEqual(report["banks"][label]["header"],
                                 [round(v, 6) for v in br.NEUTRAL_HEADER])
                # and the written block is NOT the source's own block for that bank
                self.assertNotEqual(bpk.krig_blocks(out)[bank][1],
                                    bpk.krig_blocks(source)[bank][1])
            self.assertFalse(report["legacy_source_copy"])
            self.assertTrue((out.parent / "build.json").exists())
            self.assertTrue((out.parent / "provenance.txt").exists())
            text = (out.parent / "provenance.txt").read_text()
            self.assertIn("0x21=computed:", text)

    def test_0x41_equals_0x11_as_a_computed_convention(self):
        """`0x41 := 0x11` is the DSP's own convention, recorded as computed, not a copy."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            bins = tuple([1.0 / 128.0 * 10 ** (2.0 / 20)] * 256)
            plans = plans_all_computed(bins)
            plans[0x41] = br.BankPlan("derive", bins, reason="0x41 := 0x11 convention")
            result = br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                                  reference=source)
            for bank in (0x11, 0x41):
                self.assertEqual(result.report["banks"][f"0x{bank:02x}"]["provenance"],
                                 "computed")
            self.assertEqual(bpk.krig_blocks(tmp / "built/rig.krig")[0x11][1],
                             bpk.krig_blocks(tmp / "built/rig.krig")[0x41][1])

    def test_source_copy_is_refused_by_default_and_names_the_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            plans = plans_all_computed()
            plans[0x31] = br.BankPlan("copy")
            with self.assertRaises(br.BuildError) as caught:
                br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                             reference=source)
            self.assertIn("0x31", str(caught.exception))
            self.assertIn("legacy_source_copy", str(caught.exception))

            # a source *template* for a derived bank is the same refusal
            plans = plans_all_computed()
            plans[0x21] = br.BankPlan("derive", FLAT, template=br.TABLE_SOURCE)
            with self.assertRaises(br.BuildError) as caught:
                br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                             reference=source)
            self.assertIn("0x21", str(caught.exception))

    def test_legacy_source_copy_reproduces_the_old_transplant(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            plans = plans_all_computed()
            plans[0x11] = br.BankPlan("copy")
            plans[0x21] = br.BankPlan("derive", FLAT, template=br.TABLE_SOURCE)
            plans[0x31] = br.BankPlan("derive", FLAT, template=br.TABLE_SOURCE)
            plans[0x41] = br.BankPlan("copy")
            out = tmp / "built/rig.krig"
            with self.assertWarns(RuntimeWarning):
                result = br.build_rig(container, out, plans=plans, reference=source,
                                      legacy_source_copy=True)
            self.assertTrue(result.report["legacy_source_copy"])
            for bank in br.BANKS:
                self.assertEqual(result.report["banks"][f"0x{bank:02x}"]["provenance"],
                                 "transplant-legacy")
            # the copied banks are byte-identical to the source's own
            for bank in (0x11, 0x41):
                self.assertEqual(bpk.krig_blocks(out)[bank][1],
                                 bpk.krig_blocks(source)[bank][1])
            # and a source-template derived bank keeps the source's header/seeds
            self.assertEqual(result.report["banks"]["0x21"]["header"],
                             [round(v, 6) for v in HEADER_SOURCE])
            self.assertEqual(result.report["banks"]["0x21"]["seeds"], [3, 4])

    def test_session_block_is_carried_verbatim_and_provenanced(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            published = bpk.krig_blocks(source)[0x21][1]
            plans = plans_all_computed()
            plans[0x21] = br.BankPlan("session", block=published,
                                      reason="DSP-published 0x21")
            result = br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                                  reference=source)
            self.assertEqual(result.report["banks"]["0x21"]["provenance"], "session")
            self.assertEqual(bpk.krig_blocks(tmp / "built/rig.krig")[0x21][1], published)

    def test_invalid_session_block_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            plans = plans_all_computed()
            plans[0x21] = br.BankPlan("session", block=b"\x03" + bytes(100))
            with self.assertRaises(br.BuildError) as caught:
                br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                             reference=source)
            self.assertIn("0x21", str(caught.exception))

    def test_all_four_banks_are_mandatory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            plans = plans_all_computed()
            del plans[0x41]
            with self.assertRaises(br.BuildError):
                br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                             reference=source)

    def test_bad_bins_fail_loudly_with_the_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            container, source = make_rigs(tmp)
            plans = plans_all_computed()
            plans[0x21] = br.BankPlan("derive", tuple([FLAT[0]] * 255))
            with self.assertRaises(br.BuildError) as caught:
                br.build_rig(container, tmp / "built/rig.krig", plans=plans,
                             reference=source)
            self.assertIn("0x21", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
