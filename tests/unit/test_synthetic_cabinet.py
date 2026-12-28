"""Tests for the shipped synthetic cabinet assets and their deterministic generator."""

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

from nam2krig.kemper import banks as br  # noqa: E402
from nam2krig import calibration  # noqa: E402

TABLE = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "table.json"
GENERATOR = ROOT / "tools" / "synthetic_cabinet.py"
MANIFEST = ROOT / "tools" / "synthetic_cabinet_manifest.json"
DEFAULTS = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "rig_defaults.json"
PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"
FLAT = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-flat-control.kpreset"
PRESET_SHA = "99cb45d657e8f19fffb1789f9cd9b6a2efb5e9a4184e57ce54da6c89bd003109"
FLAT_SHA = "551fa96ea2158b376b670971c399af11a0fefb1d7c91098f4fd1bbbb24737496"
RUNG_LADDER = (16383, 14336, 12288, 10240, 8192)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SyntheticCabinetGeneratorTest(unittest.TestCase):
    def test_generator_reproduces_shipped_assets_from_sanitized_inputs(self):
        for p in (GENERATOR, MANIFEST, DEFAULTS, PRESET, FLAT):
            self.assertTrue(p.is_file(), p)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "tools").mkdir()
            (d / "char").mkdir()
            shutil.copy2(GENERATOR, d / "tools" / "synthetic_cabinet.py")
            shutil.copy2(MANIFEST, d / "tools" / "synthetic_cabinet_manifest.json")
            shutil.copy2(DEFAULTS, d / "char" / "rig_defaults.json")
            cmd = [sys.executable, "-B", "tools/synthetic_cabinet.py", "generate-preset",
                   "--manifest", "tools/synthetic_cabinet_manifest.json",
                   "--out-dir", "out", "--defaults", "char/rig_defaults.json"]
            for out_name in ("out1", "out2"):
                c = list(cmd)
                c[c.index("out")] = out_name
                p = subprocess.run(c, cwd=d, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            for name, want in (("synthetic-generic-4x12-v1.kpreset", PRESET_SHA),
                               ("synthetic-flat-control.kpreset", FLAT_SHA)):
                a = (d / "out1" / name).read_bytes()
                b = (d / "out2" / name).read_bytes()
                self.assertEqual(a, b, f"{name} generation is deterministic")
                self.assertEqual(hashlib.sha256(a).hexdigest(), want)
                self.assertEqual(a, (PRESET if name == PRESET.name else FLAT).read_bytes())
            manifest = json.loads((d / "out1" / "generated_preset_manifest.json").read_text())
            self.assertTrue(all(manifest["checks"].values()))
            self.assertEqual(manifest["readback"]["neutral_0x41_max_abs_error"], 0.0)
            self.assertTrue(manifest["readback"]["header_0x31_matches"])
            self.assertTrue(manifest["readback"]["header_0x41_matches"])
            self.assertIn("not produced by this tool", manifest["scope"])
            # The sanitized manifest itself has no private paths or donor identifiers.
            text = MANIFEST.read_text()
            self.assertNotIn("/Users/", text)
            self.assertNotIn("out/research", text)
            for marker in ("Mesa Boogie 4x12", "FlatUnityIR48kHz24bi",
                           "MesaOversizedSM57VR2"):
                self.assertNotIn(marker, text)


class ShippedSyntheticCabinetTableTest(unittest.TestCase):
    def test_table_has_measured_rows_and_fine_responses_for_both_generated_assets(self):
        if not TABLE.is_file():
            self.skipTest("table absent")
        table = json.loads(TABLE.read_text())
        cabs = table.get("cabs") or []
        preset_rows = [r for r in cabs if r.get("kind") == "preset"]
        flat_rows = [r for r in cabs if r.get("kind") == "flat"]
        self.assertEqual(sorted(int(r["ds"]) for r in preset_rows), sorted(RUNG_LADDER))
        self.assertEqual(sorted(int(r["ds"]) for r in flat_rows), sorted(RUNG_LADDER))
        self.assertTrue(PRESET.is_file() and FLAT.is_file())
        self.assertEqual(sha256(PRESET), PRESET_SHA)
        self.assertEqual(sha256(FLAT), FLAT_SHA)
        preset_blocks = br.asset_banks(PRESET)
        flat_blocks = br.asset_banks(FLAT)
        self.assertEqual(flat_blocks[0x31], flat_blocks[0x41])
        for r in preset_rows + flat_rows:
            asset = r["asset"]
            expected_path = PRESET if r["kind"] == "preset" else FLAT
            # The pinned table retains its historical paths; the loader resolves
            # them to the canonical files in calibration/assets after the move.
            self.assertEqual(asset["path"], f"fixtures/cabs/{expected_path.name}")
            self.assertEqual(asset["sha256"], sha256(expected_path))
            blocks = preset_blocks if r["kind"] == "preset" else flat_blocks
            for bank in (0x31, 0x41):
                self.assertEqual(asset["blocks"][f"0x{bank:02x}"]["md5"],
                                 hashlib.md5(blocks[bank]).hexdigest())
                self.assertEqual(asset["blocks"][f"0x{bank:02x}"]["bytes"],
                                 len(blocks[bank]))
            self.assertEqual(r["cabinet"], {"1536:0": 1, "1536:2": 1})
            self.assertEqual(len(r["p_flat_db"]), 256)
            self.assertEqual(len(r["reference_record_db"]), 256)
            self.assertEqual(r["p_flat_db"][0], 0.0)
            self.assertEqual(r["reference_record_db"][0], 0.0)
        # The shipped table loads both assets by identity and bank readback at every rung.
        for ds in RUNG_LADDER:
            got = calibration.load_cab_row(TABLE, 44100, ds, "on", PRESET)
            self.assertEqual(got["kind"], "preset")
            self.assertEqual(got["preset_path"], str(PRESET))
            flat = calibration.load_cab_row(TABLE, 44100, ds, "flat")
            self.assertEqual(flat["kind"], "flat")
            self.assertEqual(flat["preset_path"], str(FLAT))
        # The flat control was measured, not assumed to be a zero contribution.
        cell = next(c for c in table["cells"] if int(c["ds"]) == 14336)
        flat = next(r for r in flat_rows if int(r["ds"]) == 14336)
        self.assertAlmostEqual(flat["p_flat_db"][1] - cell["p_flat_db"][1],
                               -2.725089, places=5)
        self.assertNotEqual(flat["p_flat_db"][1], cell["p_flat_db"][1])
        fine = table.get("cab_response_fine_db") or {}
        for key in (PRESET_SHA, FLAT_SHA):
            self.assertIn(key, fine)
            self.assertEqual(sorted(int(ds) for ds in fine[key]), sorted(RUNG_LADDER))
            for ds, values in fine[key].items():
                self.assertEqual(len(values), 95, f"fine response ds{ds}")
        rows_text = json.dumps(cabs)
        for marker in ("Mesa Boogie 4x12", "MesaOversizedSM57VR2",
                       "FlatUnityIR48kHz24bi"):
            self.assertNotIn(marker, rows_text)


if __name__ == "__main__":
    unittest.main()
