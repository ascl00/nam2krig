"""Tests for `src/nam2krig/kemper/container.py` — assembling a container from first-party defaults.

Three gates:
  * emitter <-> parser round-trips (params, strings through the real `krig_meta`
    consumer, blob placeholder validity, function sequence);
  * T0: with the reference fixture present, the generated skeleton is identical
    to it except for the cleared effects and regions replaced at build time;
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

ROOT = Path(__file__).resolve().parents[2]

from nam2krig.request import DEFAULT_PROBE as PROBE
from nam2krig.kemper import container as gen_container, metadata as krig_meta
from nam2krig.kemper.codec import (
    blob_checksum, parse_events, parse_krig_events, split_events,
)

SEED = ROOT / "fixtures/reference.rig"
NAM = ROOT / "fixtures/Mesa 1.nam"
DI = ROOT / "fixtures/di441.wav"
NAM_CORE = ROOT / "vendor/NeuralAmpModelerPlugin/NeuralAmpModelerCore/build/tools/render"
# Task 93G: the default root command now runs the validated single-cell pipeline.
# This byte-identity oracle was refreshed for that default (Mesa 1, C80 auto,
# 44.1 kHz, packaged table/assets).  The pre-switch legacy default oracle
# (1cc9351e...) is covered by the retained legacy converter tests.
ORACLE_SHA = "0d99003cb5628b890859aa945ed9b5db50513b78d02c1addd7479e22aaa4a2cf"

EFFECT_UNITS = {6400, 6528, 6656, 6784, 7168, 7424, 7680, 7808}
DEFAULT_CAB = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"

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
        cls.data = gen_container.load_defaults_skeleton()

    def test_schema_and_event_census(self):
        self.assertEqual(self.data["schema"], gen_container.SCHEMA)
        kinds = [e["kind"] for e in self.data["events"]]
        self.assertEqual((kinds.count("param"), kinds.count("string"),
                          kinds.count("extended"), kinds.count("blob")),
                         (23, 35, 8, 4))

    def test_hardware_audit(self):
        events = self.data["events"]
        self.assertNotIn("pending_hardware_confirmation", json.dumps(events))
        ext = [e for e in events if e["kind"] == "extended"]
        self.assertEqual({e["payload_hex"][20:24] for e in ext
                          if e["category"] == "hardware_observed"}, {"0a00", "0c00"})
        for e in events:
            if e.get("unit") in EFFECT_UNITS:
                for idx in (8, 9, 10, 22, 52):
                    self.assertEqual(e["provenance"][idx]["category"], "hardware_observed")

    def test_malformed_defaults_are_rejected(self):
        base = json.loads(json.dumps(self.data))
        cases = []
        bad = json.loads(json.dumps(base))
        bad["schema"] = "wrong/1"
        cases.append(bad)
        bad = json.loads(json.dumps(base))
        bad["events"][0]["kind"] = "nope"
        cases.append(bad)
        bad = json.loads(json.dumps(base))
        param_ev = next(e for e in bad["events"] if e["kind"] == "param")
        param_ev["values"][0] = 99999
        cases.append(bad)
        bad = json.loads(json.dumps(base))
        bad["constants"]["kthd_hex"] = "zz"
        cases.append(bad)
        with tempfile.TemporaryDirectory() as d:
            for n, bad in enumerate(cases):
                p = Path(d) / f"bad{n}.json"
                p.write_text(json.dumps(bad))
                with self.assertRaises(gen_container.GenError):
                    gen_container.load_defaults_skeleton(p)
        with self.assertRaises(gen_container.GenError):
            gen_container.load_defaults_skeleton(Path(d := tempfile.gettempdir()) / "no_such_file.json")


class EmitterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blob = gen_container.generate()

    def test_deterministic_with_valid_header(self):
        self.assertEqual(gen_container.generate(), self.blob)
        head = bytes.fromhex(gen_container.load_defaults_skeleton()["constants"]["kthd_hex"])
        self.assertTrue(self.blob.startswith(head))

    def test_param_round_trip_matches_the_data_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(self.blob)
            params, blobs = parse_krig_events(str(p))
        want = {e["unit"]: e["values"] for e in gen_container.load_defaults_skeleton()["events"]
                if e["kind"] == "param"}
        self.assertEqual(params, want)
        self.assertEqual(sorted(blobs), [0x11, 0x21, 0x31, 0x41])

    def test_cleared_effects_match_both_hardware_exports(self):
        # Hash the 110 raw 7-bit pairs per slot, excluding address and framing.
        blocks = {x[1] * 128 + x[2]: x[3:] for f, x in parse_events(self.blob) if f == 2}
        for unit in EFFECT_UNITS:
            expected = ("acd25580806086f5f2af85f1982d860c56f717d6262648ffcf80858475ecb43a"
                        if unit == 7808 else
                        "334d8d3e1423a2d8fef86687c27edc22822ecc8d7c28d5e4f4b203c6b3447bab")
            self.assertEqual(hashlib.sha256(blocks[unit]).hexdigest(), expected)

    def test_instrument_only_changes_the_classification_byte(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rig.krig"
            p.write_bytes(self.blob)
            for name, value in (("bass", 2), ("acoustic", 3), ("guitar", 1)):
                krig_meta.set_strings(p, {}, instrument=name)
                raw = p.read_bytes()
                fields = [x[15] for f, x in parse_events(raw)
                          if f == 6 and x.startswith(bytes.fromhex("000000010200"))]
                self.assertEqual(fields, [value])
                self.assertEqual(len(raw), len(self.blob))
                self.assertEqual(sum(a != b for a, b in zip(raw, self.blob)), int(value != 1))

    def test_unknown_instrument_layout_is_not_patched(self):
        data = gen_container.load_defaults_skeleton()
        event = next(e for e in data["events"] if e["kind"] == "extended")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rig.krig"
            for layout in ("missing", "duplicate", "short"):
                other = [e for e in data["events"] if e is not event]
                if layout == "duplicate":
                    other.extend([event, event])
                elif layout == "short":
                    other.append(dict(event, payload_hex=event["payload_hex"][:-4] + "f7"))
                before = gen_container.generate(dict(data, events=other))
                p.write_bytes(before)
                with self.assertRaisesRegex(ValueError, "instrument event"):
                    krig_meta.set_strings(p, {}, instrument="bass")
                self.assertEqual(p.read_bytes(), before)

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
        for slot in (6, 0x21, 0x22, 0x23):
            self.assertEqual(decoded[slot], b"")
        data = gen_container.load_defaults_skeleton()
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
        kinds = [e["kind"] for e in gen_container.load_defaults_skeleton()["events"]]
        self.assertEqual([f for f, _ in evs], [FN_OF_KIND[k] for k in kinds])


@unittest.skipUnless(SEED.is_file(), "reference container fixture absent")
class ReferenceEquivalenceTest(unittest.TestCase):
    """T0 — generated skeleton vs the reference container."""

    def test_only_cleared_effect_parameters_differ(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.krig"
            p.write_bytes(gen_container.generate())
            gp, gb = parse_krig_events(str(p))
        sp, sb = parse_krig_events(SEED)
        self.assertEqual(gp.keys(), sp.keys())
        self.assertEqual({unit for unit in gp if gp[unit] != sp[unit]}, EFFECT_UNITS)
        self.assertEqual(sorted(gb), sorted(sb))

    def test_event_diffs_are_confined_to_replaced_regions(self):
        data = SEED.read_bytes()
        _, seed_evs = _track(data)
        blob = gen_container.generate()
        _, gen_evs = _track(blob)
        self.assertEqual(len(seed_evs), len(gen_evs))
        runtime_slots = {e["slot"] for e in gen_container.load_defaults_skeleton()["events"]
                         if e["kind"] == "string" and e["policy"] == "runtime"}
        diffs = [i for i, (a, b) in enumerate(zip(seed_evs, gen_evs)) if a != b]
        self.assertTrue(diffs, "expected the replaced regions to differ")
        for i in diffs:
            p = gen_evs[i]["payload"]
            fn = p[5]
            if fn == 2:
                self.assertEqual(p[:9], seed_evs[i]["payload"][:9])
                self.assertIn(p[7] * 128 + p[8], EFFECT_UNITS)
                continue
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

    def test_instrument_selection_is_independent_of_string_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            base = [sys.executable, str(ROOT / "nam_to_krig.py"), "--nam", str(NAM),
                    "--work", str(Path(d) / "work"), "--cab", "off", "--no-metadata"]
            outputs = {}
            string_metadata = {}
            for name in ("guitar", "bass", "acoustic"):
                out = Path(d) / f"{name}.krig"
                subprocess.run(base + ["--instrument", name, "--out", str(out),
                                       "--json", str(out.with_suffix(".krig.json"))],
                               check=True, capture_output=True, cwd=ROOT)
                report = json.loads(out.with_suffix(".krig.json").read_text())
                self.assertEqual(report["schema"], "nam2krig.single-cell.build/1")
                self.assertIs(report["request"]["no_metadata"], True)
                self.assertEqual(report["composition"]["metadata"]["instrument"], name)
                string_metadata[name] = report["composition"]["metadata"]["strings"]
                outputs[name] = out.read_bytes()
                self.assertEqual(hashlib.sha256(outputs[name]).hexdigest(),
                                 report["output"]["rig_sha256"])
            # --no-metadata must keep the template strings independent of instrument.
            self.assertEqual(string_metadata["guitar"], string_metadata["bass"])
            self.assertEqual(string_metadata["guitar"], string_metadata["acoustic"])
            for name in ("bass", "acoustic"):
                self.assertEqual(len(outputs[name]), len(outputs["guitar"]))
                self.assertEqual([(a, b) for a, b in zip(outputs["guitar"], outputs[name]) if a != b],
                                 [(1, 2 if name == "bass" else 3)])

    @unittest.skipUnless(DEFAULT_CAB.is_file(), "default cabinet preset absent")
    def test_default_mesa_build_reproduces_the_oracle(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mesa.krig"
            r = subprocess.run([sys.executable, str(ROOT / "nam_to_krig.py"),
                                "--nam", str(NAM), "--out", str(out),
                                "--json", str(out.with_suffix(".krig.json"))],
                               capture_output=True, text=True, cwd=str(ROOT))
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
            report = json.loads(out.with_suffix(".krig.json").read_text())
            self.assertEqual(report["schema"], "nam2krig.single-cell.build/1")
            self.assertEqual(report["output"]["rig_sha256"], digest)
        self.assertEqual(digest, ORACLE_SHA)


if __name__ == "__main__":
    unittest.main()
