"""Tests for `src/nam2krig/gen_container.py` — assembling a container from first-party defaults.

Three gates:
  * emitter <-> parser round-trips (params, strings through the real `krig_meta`
    consumer, blob placeholder validity, function sequence);
  * T0: with the reference fixture present, the generated skeleton is identical
    to it except in the regions the pipeline always replaces;
  * T1: a full default conversion from the generated container reproduces the
    byte-identity oracle.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig import gen_container, krig_meta
from nam2krig.build_published_krig import blob_checksum, split_events
from nam2krig.krig_events import parse_events, parse_krig_events

SEED = ROOT / "fixtures/reference.rig"
NAM = ROOT / "fixtures/Mesa 1.nam"
DI = ROOT / "fixtures/di441.wav"
PROBE = ROOT / "fixtures/probe.wav"
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
ORACLE_SHA = "aad581622a21fbbe2638fcad3ed1b748fe1dad1efcfa6fdec70a4eba86dc0dc3"

FN_OF_KIND = {"param": 2, "string": 3, "extended": 6, "blob": 4}


def _track(data: bytes):
    ts = data.find(b"KTrk")
    return split_events(data[ts:])


def _decode_strings(data: bytes) -> dict[int, bytes]:
    """Func-3 events carry a three-byte address field; decode them raw."""
    _, evs = _track(data)
    out = {}
    for e in evs:
        p = e["payload"]
        if len(p) > 5 and p[5] == 3:
            rest = p[6:-1] if p.endswith(b"\xF7") else p[6:]
            slot = int.from_bytes(rest[:3], "big")
            content = rest[3:]
            if content.endswith(b"\x00"):
                content = content[:-1]
            out[slot] = content
    return out


class DefaultsDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = gen_container.load_defaults()

    def test_schema_and_event_census(self):
        self.assertEqual(self.data["schema"], gen_container.SCHEMA)
        kinds = [e["kind"] for e in self.data["events"]]
        self.assertEqual((kinds.count("param"), kinds.count("string"),
                          kinds.count("extended"), kinds.count("blob")),
                         (23, 35, 8, 4))

    def test_pending_hardware_marks_are_where_the_audit_put_them(self):
        stomp = next(e for e in self.data["events"] if e.get("unit") == 6400)
        for idx in (8, 9, 10, 22, 52):
            self.assertEqual(stomp["provenance"][idx]["category"],
                             "pending_hardware_confirmation", f"stomp idx {idx}")
        ext = [e for e in self.data["events"] if e["kind"] == "extended"]
        self.assertTrue(all(e["category"] == "pending_hardware_confirmation"
                            for e in ext))

    def test_malformed_defaults_are_rejected(self):
        base = json.loads(json.dumps(self.data))
        cases = []
        bad = json.loads(json.dumps(base)); bad["schema"] = "wrong/1"
        cases.append(bad)
        bad = json.loads(json.dumps(base)); bad["events"][0]["kind"] = "nope"
        cases.append(bad)
        bad = json.loads(json.dumps(base))
        param_ev = next(e for e in bad["events"] if e["kind"] == "param")
        param_ev["values"][0] = 99999
        cases.append(bad)
        bad = json.loads(json.dumps(base)); bad["constants"]["kthd_hex"] = "zz"
        cases.append(bad)
        with tempfile.TemporaryDirectory() as d:
            for n, bad in enumerate(cases):
                p = Path(d) / f"bad{n}.json"
                p.write_text(json.dumps(bad))
                with self.assertRaises(gen_container.GenError):
                    gen_container.load_defaults(p)
        with self.assertRaises(gen_container.GenError):
            gen_container.load_defaults(Path(d := tempfile.gettempdir()) / "no_such_file.json")


class EmitterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = gen_container.generate()

    def test_deterministic_with_valid_header(self):
        self.assertEqual(gen_container.generate(), self.blob)
        head = bytes.fromhex(gen_container.load_defaults()["constants"]["kthd_hex"])
        self.assertTrue(self.blob.startswith(head))

    def test_param_round_trip_matches_the_data_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(self.blob)
            params, blobs = parse_krig_events(str(p))
        want = {e["unit"]: e["values"] for e in gen_container.load_defaults()["events"]
                if e["kind"] == "param"}
        self.assertEqual(params, want)
        self.assertEqual(sorted(blobs), [0x11, 0x21, 0x31, 0x41])

    def test_blob_placeholders_are_valid_legacy_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(self.blob)
            _, blobs = parse_krig_events(str(p))
        for bank, blk in sorted(blobs.items()):
            self.assertGreaterEqual(len(blk), 4, f"bank {bank:#x}")
            self.assertEqual(blk[0], 3, f"bank {bank:#x} discriminator")
            self.assertEqual(blk[-1], blob_checksum(blk[:-1]),
                             f"bank {bank:#x} checksum")

    def test_string_slots_round_trip_exactly(self):
        decoded = _decode_strings(self.blob)
        data = gen_container.load_defaults()
        for e in data["events"]:
            if e["kind"] != "string":
                continue
            want = (bytes.fromhex(e["value_hex"]) if e["policy"] == "literal"
                    else b"")
            self.assertEqual(decoded.get(e["slot"]), want,
                             f"slot {e['slot']:#x}")

    def test_krig_meta_can_rewrite_the_generated_skeleton(self):
        """The real string consumer must work on generated placeholders."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(self.blob)
            krig_meta.set_strings(p, {1: "Test Rig", 2: "Tester"})
            strings = krig_meta.read_strings(p)
        self.assertEqual(strings.get(1), "Test Rig")
        self.assertEqual(strings.get(2), "Tester")

    def test_function_sequence_matches_the_skeleton(self):
        evs = parse_events(self.blob)
        kinds = [e["kind"] for e in gen_container.load_defaults()["events"]]
        self.assertEqual([f for f, _ in evs], [FN_OF_KIND[k] for k in kinds])


@unittest.skipUnless(SEED.is_file(), "reference container fixture absent")
class ReferenceEquivalenceTest(unittest.TestCase):
    """T0 — generated skeleton vs the reference container."""

    def test_parameters_are_identical(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(gen_container.generate())
            gp, gb = parse_krig_events(str(p))
        sp, sb = parse_krig_events(SEED)
        self.assertEqual(gp, sp)
        self.assertEqual(sorted(gb), sorted(sb))

    def test_event_diffs_are_confined_to_replaced_regions(self):
        data = SEED.read_bytes()
        _, seed_evs = _track(data)
        blob = gen_container.generate()
        _, gen_evs = _track(blob)
        self.assertEqual(len(seed_evs), len(gen_evs))
        runtime_slots = {e["slot"] for e in gen_container.load_defaults()["events"]
                         if e["kind"] == "string" and e["policy"] == "runtime"}
        diffs = [i for i, (a, b) in enumerate(zip(seed_evs, gen_evs)) if a != b]
        self.assertTrue(diffs, "expected the replaced regions to differ")
        for i in diffs:
            p = gen_evs[i]["payload"]
            fn = p[5]
            self.assertIn(fn, (3, 4), f"unexpected diff at event {i} (func {fn:#x})")
            if fn == 3:
                rest = p[6:-1] if p.endswith(b"\xF7") else p[6:]
                slot = int.from_bytes(rest[:3], "big")
                self.assertIn(slot, runtime_slots, f"string diff at non-runtime slot {slot:#x}")


@unittest.skipUnless(NAM.is_file() and DI.is_file() and PROBE.is_file()
                     and NAM_CORE.is_file() and shutil.which("ffmpeg"),
                     "full-render fixtures or tools absent")
class PipelineOracleTest(unittest.TestCase):
    """T1 — the byte-identity oracle, now through the generated container."""

    def test_default_mesa_build_reproduces_the_oracle(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mesa.krig"
            r = subprocess.run([sys.executable, str(ROOT / "nam_to_krig.py"),
                                "--nam", str(NAM), "--out", str(out)],
                               capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
        self.assertEqual(digest, ORACLE_SHA)


if __name__ == "__main__":
    unittest.main()