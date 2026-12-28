from __future__ import annotations

import hashlib
import json
import tempfile
import unittest

from pathlib import Path

from nam2krig import calibration

from support import CAB_PRESET, cab_row, nk, real_cab_row, row, TABLE


class LoadTableTest(unittest.TestCase):
    def _write(self, d, payload):
        p = Path(d) / "t.json"
        p.write_text(json.dumps(payload))
        return p

    def test_rejects_wrong_schema(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(calibration.CalibrationError):
            calibration.load_table(self._write(d, {"schema": "x", "rate": 44100, "cells": [row()]}), 44100)

    def test_rejects_wrong_rate(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(calibration.CalibrationError):
            calibration.load_table(self._write(d, {"schema": "nam-krig-char/1", "rate": 48000,
                                          "cells": [row()]}), 44100)

    def test_rejects_empty_and_duplicate_cells(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(calibration.CalibrationError):
                calibration.load_table(self._write(d, {"schema": "nam-krig-char/2", "rate": 44100,
                                              "cells": []}), 44100)
            dup = [row(ds=16383), row(ds=16383)]
            with self.assertRaises(calibration.CalibrationError):
                calibration.load_table(self._write(d, {"schema": "nam-krig-char/2", "rate": 44100,
                                              "cells": dup}), 44100)

    def test_selects_a_cell_by_ds(self):
        cells = [dict(row(ds=16383), cell="hi"), dict(row(ds=8192), cell="lo")]
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/2", "rate": 44100, "cells": cells})
            self.assertEqual(calibration.load_table(p, 44100, 16383)["cell"], "hi")
            self.assertEqual(calibration.load_table(p, 44100, 8192)["cell"], "lo")
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_table(p, 44100, 12288)
            self.assertIn("8192", str(ctx.exception))
            self.assertIn("16383", str(ctx.exception))

    def test_legacy_single_cell_table_is_implicit_ds_16383(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/1", "rate": 44100,
                                "cells": [row()]})
            self.assertEqual(calibration.load_table(p, 44100, 16383)["ds"], 16383)
            with self.assertRaises(calibration.CalibrationError):
                calibration.load_table(p, 44100, 8192)

    def test_rejects_a_short_curve(self):
        bad = row()
        bad["h_ref_db"] = [0.0] * 10
        with tempfile.TemporaryDirectory() as d, self.assertRaises(calibration.CalibrationError):
            calibration.load_table(self._write(d, {"schema": "nam-krig-char/1", "rate": 44100,
                                          "cells": [bad]}), 44100)

    def test_accepts_the_committed_table(self):
        if not TABLE.is_file():
            self.skipTest("characterisation table absent")
        loaded = calibration.load_table(TABLE, 44100, nk.DEFAULT_DS)
        self.assertEqual(len(loaded["p_flat_db"]), 256)
        self.assertEqual(loaded["record_kind"], "band_power")
        self.assertEqual(loaded["cabinet"], {"1536:2": 0})
        self.assertEqual(loaded["ds"], nk.DEFAULT_DS)
        for ds in nk.DS_LADDER:
            cell = calibration.load_table(TABLE, 44100, ds)
            self.assertEqual(cell["ds"], ds)
            self.assertEqual(len(cell["p_flat_db"]), 256)


class CabTableTest(unittest.TestCase):
    def _write(self, d, payload):
        p = Path(d) / "t.json"
        p.write_text(json.dumps(payload))
        return p

    def test_schema_3_loads_cells_and_cabs(self):
        payload = {"schema": "nam-krig-char/3", "rate": 44100,
                   "cells": [row(ds=16383)], "cabs": [real_cab_row("flat")]}
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, payload)
            self.assertEqual(calibration.load_table(p, 44100, 16383)["ds"], 16383)
            got = calibration.load_cab_row(p, 44100, 16383, "flat")
            self.assertEqual(got["id"], "ds16383_cab_deadbeef")

    def test_schema_2_still_loads_but_has_no_cab_rows(self):
        payload = {"schema": "nam-krig-char/2", "rate": 44100, "cells": [row(ds=16383)]}
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, payload)
            self.assertEqual(calibration.load_table(p, 44100, 16383)["ds"], 16383)
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 16383, "flat")
            self.assertIn("no compiled cab rows", str(ctx.exception))

    def test_schema_1_still_loads(self):
        payload = {"schema": "nam-krig-char/1", "rate": 44100, "cells": [row()]}
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(calibration.load_table(self._write(d, payload), 44100, 16383)["ds"], 16383)

    def test_off_returns_no_row(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row()], "cabs": [cab_row()]})
            self.assertIsNone(calibration.load_cab_row(p, 44100, 16383, "off"))

    def test_missing_ds_row_refuses_without_a_path_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row()], "cabs": [cab_row(kind="flat")]})
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 8192, "flat")
            self.assertIn("8192", str(ctx.exception))

    def test_missing_ds_row_composes_from_the_asset_and_the_path_offset(self):
        base = real_cab_row("flat")
        base.update(ds=16383, p_flat_db=[10.0] * 256, reference_record_db=[3.0] * 256)
        base["cab_response_db"] = [0.0] + [1.0] * 255
        cells = [row(ds=16383, p_flat_db=[5.0] * 256),
                 row(ds=8192, p_flat_db=[7.0] * 256,
                     param_units={"1152": [1, 1, 1, 0, 8192, 8192]})]
        payload = {"schema": "nam-krig-char/3", "rate": 44100, "cells": cells,
                   "cabs": [base],
                   "cab_path": {"reference_ds": 16383,
                                "offset_db": {"8192": [0.0] + [0.5] * 255}}}
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, payload)
            got = calibration.load_cab_row(p, 44100, 8192, "flat")
            self.assertTrue(got["composed"])
            self.assertEqual(got["measured_ds"], 16383)
            # p_flat = cab-off(8192) + C + offset = 7.0 + 1.0 + 0.5
            self.assertAlmostEqual(got["p_flat_db"][100], 8.5, places=5)
            # ref record shifts by the p_flat difference: 3 + (10 - 8.5)
            self.assertAlmostEqual(got["reference_record_db"][100], 4.5, places=5)
            self.assertEqual(got["param_units"]["1152"][5], 8192)


    def test_cab_on_without_a_preset_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row()], "cabs": [cab_row()]})
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 16383, "on", None)
            self.assertIn("--cab-preset", str(ctx.exception))

    def test_uncompiled_preset_refuses_and_names_the_asset(self):
        if not CAB_PRESET.is_file():
            self.skipTest("preset absent")
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row()], "cabs": [cab_row()]})
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 16383, "on", CAB_PRESET)
            self.assertIn(CAB_PRESET.name, str(ctx.exception))

    def test_committed_cab_rows_load(self):
        if not TABLE.is_file() or not CAB_PRESET.is_file():
            self.skipTest("table or preset absent")
        table = json.loads(TABLE.read_text())
        if not table.get("cabs"):
            self.skipTest("no compiled cab rows")
        rowd = calibration.load_cab_row(TABLE, 44100, 16383, "on", CAB_PRESET)
        self.assertEqual(rowd["kind"], "preset")
        self.assertEqual(rowd["cabinet"], {"1536:0": 1, "1536:2": 1})
        self.assertEqual(len(rowd["p_flat_db"]), 256)
        self.assertEqual(len(rowd["reference_record_db"]), 256)
        self.assertTrue(rowd["preset_path"].endswith(CAB_PRESET.name))
        flat = calibration.load_cab_row(TABLE, 44100, 16383, "flat")
        self.assertEqual(flat["kind"], "flat")

    def test_a_changed_preset_refuses(self):
        if not TABLE.is_file() or not CAB_PRESET.is_file():
            self.skipTest("table or preset absent")
        table = json.loads(TABLE.read_text())
        if not table.get("cabs"):
            self.skipTest("no compiled cab rows")
        data = bytearray(CAB_PRESET.read_bytes())
        data[-3] ^= 0x01          # one byte inside the trailing bank payload
        with tempfile.TemporaryDirectory() as d:
            changed = Path(d) / CAB_PRESET.name
            changed.write_bytes(bytes(data))
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(TABLE, 44100, 16383, "on", changed)
            # a changed file has a different sha256 -> no compiled row, refused by name
            self.assertIn(CAB_PRESET.name, str(ctx.exception))

    def test_a_missing_asset_refuses(self):
        rowd = real_cab_row("flat")
        rowd["asset"]["path"] = "fixtures/cabs/does-not-exist.kpreset"
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row(ds=16383)], "cabs": [rowd]})
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 16383, "flat")
            self.assertIn("asset is missing", str(ctx.exception))

    def test_a_row_whose_block_md5_differs_refuses(self):
        if not TABLE.is_file() or not CAB_PRESET.is_file():
            self.skipTest("table or preset absent")
        table = json.loads(TABLE.read_text())
        if not table.get("cabs"):
            self.skipTest("no compiled cab rows")
        sha = hashlib.sha256(CAB_PRESET.read_bytes()).hexdigest()
        rowd = next(r for r in table["cabs"]
                    if (r.get("asset") or {}).get("sha256") == sha)
        rowd = json.loads(json.dumps(rowd))
        rowd["asset"]["blocks"]["0x31"]["md5"] = "0" * 32   # right sha, wrong block
        with tempfile.TemporaryDirectory() as d:
            p = self._write(d, {"schema": "nam-krig-char/3", "rate": 44100,
                                "cells": [row(ds=16383)], "cabs": [rowd]})
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_cab_row(p, 44100, 16383, "on", CAB_PRESET)
            self.assertIn("differs from the compiled row", str(ctx.exception))


class DriveRowTest(unittest.TestCase):
    """The pre-shaper drive bank (`0x11`) rows: lookup, refusals, and the written banks.

    The drive is a separate stage from the record, so a row carries its **own** `p_flat(D)` and
    reference record. A missing row is a refusal (never a silent fallback to flat), because the
    record would then have been derived for a different operating point.
    """

    def _table(self, d, drives, cabs=None):
        cells = [dict(row(ds=16383), cell="hi"), dict(row(ds=8192), cell="lo")]
        payload = {"schema": "nam-krig-char/4", "rate": 44100, "cells": cells,
                   "drives": drives}
        if cabs:
            payload["cabs"] = cabs
        p = Path(d) / "t.json"
        p.write_text(json.dumps(payload))
        return p

    @staticmethod
    def _drive(id="cool", ds=16383, kind="caboff", asset=None):
        return {"id": id, "description": "test", "recipe": {"pad_db": -6.0},
                "bins_db": [-6.0] * 256,
                "rows": [{"id": f"{id}_row", "ds": ds, "kind": kind,
                          "asset_sha256": asset, "p_flat_db": [1.0] * 256,
                          "reference_record_db": [2.0] * 256,
                          "level_offset_db": 0.0, "shelf_db": 0.0}]}

    def test_flat_needs_no_row(self):
        with tempfile.TemporaryDirectory() as d:
            entry, r = calibration.load_drive_row(self._table(d, []), 44100, 16383, "flat", None)
        self.assertIsNone(entry)
        self.assertIsNone(r)

    def test_unknown_drive_is_refused_and_names_the_compile_command(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._table(d, [self._drive()])
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_drive_row(p, 44100, 16383, "hot", None)
        self.assertIn("not in", str(ctx.exception))
        self.assertIn("compiled: cool", str(ctx.exception))

    def test_a_missing_cell_row_is_refused_not_fallen_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._table(d, [self._drive(ds=16383)])
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_drive_row(p, 44100, 8192, "cool", None)
        self.assertIn("no compiled row for --ds 8192", str(ctx.exception))
        self.assertIn("--drive cool", str(ctx.exception))

    def test_a_cab_row_needs_its_own_asset(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._table(d, [self._drive(kind="preset", asset="a" * 64)])
            cab = {"kind": "preset", "asset": {"sha256": "a" * 64}}
            entry, r = calibration.load_drive_row(p, 44100, 16383, "cool", cab)
            self.assertEqual(r["id"], "cool_row")
            cab2 = {"kind": "preset", "asset": {"sha256": "b" * 64}}
            with self.assertRaises(calibration.CalibrationError):
                calibration.load_drive_row(p, 44100, 16383, "cool", cab2)

    def test_offset_or_shelf_in_a_row_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            bad = self._drive()
            bad["rows"][0]["shelf_db"] = -1.25
            p = self._table(d, [bad])
            with self.assertRaises(calibration.CalibrationError) as ctx:
                calibration.load_drive_row(p, 44100, 16383, "cool", None)
        self.assertIn("offset/shelf", str(ctx.exception))




if __name__ == "__main__":
    unittest.main()
