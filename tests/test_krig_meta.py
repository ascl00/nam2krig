#!/usr/bin/env python3
"""Tests for `src/nam2krig/krig_meta.py` — the container's string metadata, rewritten in place."""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig import krig_meta as km  # noqa: E402

CONTAINER = ROOT / "fixtures/reference.rig"


@unittest.skipUnless(CONTAINER.is_file(), "the reference container is absent")
class MetaTest(unittest.TestCase):
    def test_a_no_op_rewrite_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "x.kipr"
            shutil.copyfile(CONTAINER, p)
            before = p.read_bytes()
            km.set_strings(p, {})
            self.assertEqual(p.read_bytes(), before)

    def test_strings_are_set_and_the_file_still_inspects(self):
        from tonekemper.formats import inspect_file
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "x.kipr"
            shutil.copyfile(CONTAINER, p)
            km.set_strings(p, {1: "Mesa 1", 2: "gotzonxxl", 4: "test comment"})
            got = km.read_strings(p)
            self.assertEqual(got[1], "Mesa 1")
            self.assertEqual(got[2], "gotzonxxl")
            self.assertEqual(got[4], "test comment")
            info = inspect_file(p)
            self.assertTrue(info["valid"], info["errors"])
            self.assertEqual(info["warnings"], [])

    def test_the_track_length_is_updated(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "x.kipr"
            shutil.copyfile(CONTAINER, p)
            before = p.stat().st_size
            km.set_strings(p, {1: "a much longer rig name than the original"})
            data = p.read_bytes()
            self.assertGreater(len(data), before)
            self.assertEqual(int.from_bytes(data[18:22], "big"), len(data) - 22)


class NamStringsTest(unittest.TestCase):
    def test_the_metadata_is_filled_deterministically(self):
        import nam_to_krig as nk
        meta = {"name": "Mesa 1", "modeled_by": "gotzonxxl", "gear_type": "amp_cab",
                "gear_model": "Mesa Boogie Dual Rectifier",
                "date": {"year": 2026, "month": 7, "day": 6, "hour": 18, "minute": 46, "second": 28}}
        a = km.nam_strings(meta, pathlib.Path("Mesa 1.nam"), {}, 44100)
        b = km.nam_strings(meta, pathlib.Path("Mesa 1.nam"), {}, 44100)
        self.assertEqual(a, b)                        # no "now" anywhere: builds stay byte-deterministic
        for slot in (6, 0x21, 0x22, 0x23):
            self.assertEqual(a[slot], "")
        self.assertEqual(a[0x000001], "Mesa 1")
        self.assertEqual(a[0x000002], "gotzonxxl")
        self.assertEqual(a[0x000003], "2026-07-06 18:46:28")
        self.assertIn("cab baked", a[0x000004])
        self.assertEqual(a[0x000020], "NAM cabinet (baked)")

    def test_a_di_model_says_no_cab(self):
        import nam_to_krig as nk
        a = km.nam_strings({"name": "DI", "gear_type": "amp"}, pathlib.Path("d.nam"), {}, 44100)
        self.assertIn("DI, no cab", a[0x000004])
        self.assertEqual(a[0x000020], "")


if __name__ == "__main__":
    unittest.main()
