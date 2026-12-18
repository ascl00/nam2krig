"""Fast unit tests for `nam_to_krig.py` (repo root) -- no renders, no ffmpeg.

The important guard is that the converter is standalone: its only external programs are the
NAM core `render` and `ffmpeg`. Nothing else may be spawned or imported.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from nam2krig import converter
from nam2krig import calibration
from nam2krig import record as record_ops
from nam2krig import decisions
from nam2krig import validation
from nam2krig import build_rig as br
import subprocess
from nam2krig import krig_meta as km
from nam2krig import measurements
from nam2krig import n1_measure as m
from nam2krig import nam_source_check as nsc
from tonekemper.formats import inspect_file


def _load():
    spec = importlib.util.spec_from_file_location(
        "nam_to_krig", ROOT / "nam_to_krig.py")
    module = importlib.util.module_from_spec(spec)
    # Register before exec: `from __future__ import annotations` + frozen/kw_only
    # dataclasses resolve their annotations through sys.modules[cls.__module__].
    sys.modules.setdefault("nam_to_krig", module)
    spec.loader.exec_module(module)
    return module


nk = _load()
BIN_HZ = 86.1328125
NAM = ROOT / "fixtures/Mesa 1.nam"
DI = ROOT / "fixtures/di441.wav"
PROBE = ROOT / "fixtures/probe.wav"
CONTAINER = ROOT / "fixtures/reference.rig"
TABLE = ROOT / "char/table.json"


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def row(**overrides) -> dict:
    base = {
        "ds": 16383,          # explicit: the synthetic tables below are about a *named* cell,
                              #          not about whatever --ds currently defaults to
        "p_flat_db": [0.0] * 256,
        "h_ref_db": [0.0] * 256,
        "model": {"name": "synthetic.nam", "sha256": "0" * 64},
        "reference_record_db": [0.0] * 256,
        "record_kind": "band_power",
        "cabinet": {"1536:2": 0},
        "level_offset_db": 0.0,
        "shelf_db": 0.0,
        "hf_excess_db": 0.0,
        "ss_gain_db": -9.2,
        "flat_probe_rms_dbfs": -12.0,
        "crest_flat": 5.856,
        "decay_flat_dbs": -94.24,
        "param_units": {},
        "guards": {"model_transfer_d_max_db": 6.0, "record_mean_shift_max_db": 4.0,
                   "record_rms_dist_max_db": 8.0},
    }
    base.update(overrides)
    return base


class ComposeRecordTest(unittest.TestCase):
    def test_bin_zero_is_flat_and_length_is_256(self):
        p_nam = [99.0] + [10.0] * 255
        rec = record_ops.compose_record(p_nam, row())
        self.assertEqual(len(rec), 256)
        self.assertEqual(rec[0], 0.0)

    def test_band_power_minus_flat(self):
        p_nam = [0.0] + [10.0] * 255
        p_flat = [0.0] + [2.0] * 255
        rec = record_ops.compose_record(p_nam, row(p_flat_db=p_flat))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 8.0, places=9)

    def test_held_curve_holds_above_15_5_khz(self):
        curve = [None] + [10.0] * 179 + [0.0] * 76   # 0 above the support
        held = measurements._held(curve)
        k_hold = int(15500.0 // BIN_HZ)              # 179
        self.assertLessEqual(k_hold * BIN_HZ, 15500.0)
        self.assertGreater((k_hold + 1) * BIN_HZ, 15500.0)
        for k in range(1, 180):
            self.assertAlmostEqual(held[k], 10.0, places=6)
        for k in range(180, 256):                    # held at the last measured value
            self.assertAlmostEqual(held[k], 10.0, places=6)

    def test_level_offset_shifts_every_bin(self):
        rec = record_ops.compose_record([0.0] * 256, row(level_offset_db=3.0))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 3.0, places=9)

    def test_shelf_is_a_cosine_taper_from_2k_to_4k(self):
        rec = record_ops.compose_record([0.0] * 256, row(shelf_db=-2.0))
        at = lambda hz: rec[int(round(hz / BIN_HZ))]
        self.assertAlmostEqual(at(1000.0), 0.0, places=9)      # below the taper
        self.assertAlmostEqual(at(1900.0), 0.0, places=9)
        first_full = next(k for k in range(1, 256) if k * BIN_HZ >= 4000.0)
        self.assertAlmostEqual(rec[first_full], -2.0, places=9)   # full cut at/above 4 kHz
        self.assertGreater(rec[first_full - 1], -2.0)            # still tapering just below
        self.assertAlmostEqual(at(8000.0), -2.0, places=9)
        taper = [rec[k] for k in range(256) if 2000.0 <= k * BIN_HZ <= 4000.0]
        diffs = [b - a for a, b in zip(taper, taper[1:])]
        self.assertTrue(all(d <= 1e-12 for d in diffs), "shelf taper must be monotone")

    def test_zero_shelf_is_identity(self):
        rec = record_ops.compose_record([0.0] + [7.0] * 255, row(shelf_db=0.0))
        for k in range(1, 256):
            self.assertAlmostEqual(rec[k], 7.0, places=9)


class GainMapTest(unittest.TestCase):
    """`Gain = f(source H3 growth slope)`: one continuous, non-increasing map.

    Measured over the 215 fixed-Gain sources (44 far at the metric's per-source best Gain, 171
    near from the measured 12000-vs-8000 preference) and ear-confirmed: 8/8 far preferred the
    mapped lower Gain, 3/3 shoulder preferred 8000 over 12000.
    """

    def test_endpoints_and_clamps(self):
        self.assertEqual(decisions.gain_from_slope(-0.5), 12000)
        self.assertEqual(decisions.gain_from_slope(0.0), 12000)
        self.assertEqual(decisions.gain_from_slope(0.05), 12000)
        self.assertEqual(decisions.gain_from_slope(1.054), 6571)
        self.assertEqual(decisions.gain_from_slope(1.551), 6000)
        self.assertEqual(decisions.gain_from_slope(5.0), 6000)

    def test_monotone_non_increasing(self):
        prev = None
        for i in range(-50, 300):
            g = decisions.gain_from_slope(i / 100.0)
            if prev is not None:
                self.assertLessEqual(g, prev)
            prev = g

    def test_shoulder_is_the_ear_confirmed_8000(self):
        # round 2: 12000 vs 8000 was 3/3 for 8000 at slope 0.17-0.185; round 3: 8000 vs 6000 2:1
        for s in (0.13, 0.17, 0.185, 0.30, 0.49):
            self.assertLessEqual(decisions.gain_from_slope(s), 8000)
        self.assertEqual(decisions.gain_from_slope(0.13), 8000)
        self.assertEqual(decisions.gain_from_slope(0.49), 8000)

    def test_steep_sources_get_lower_values(self):
        self.assertLess(decisions.gain_from_slope(0.85), decisions.gain_from_slope(0.35))
        self.assertLess(decisions.gain_from_slope(0.35), decisions.gain_from_slope(0.10))

    def test_map_needs_per_gain_rows_at_the_rung(self):
        # compose_fixed_gain must use the p_flat rows measured at THIS ds, never another rung's
        t = {"ds": 12288, "gain_flat": {"ds": 16383, "rows": []},
             "gain_flat_for_ds": None, "gain_flat_rungs": [12288, 14336, 16383],
             "params": {"1280:4": 12000}, "reference_record_db": [0.0] * 256}
        with self.assertRaises(nk.Refusal) as cm:
            converter.compose_fixed_gain([None] + [30.0] * 255, t, 8000)
        self.assertIn("12288", str(cm.exception))

    def test_map_records_exist_at_the_three_rungs(self):
        # the shipped table carries p_flat(Gain) rows at 16383 / 14336 / 12288 — the hot row is
        # where 159 of the 215 fixed-Gain sources are built, and it had no rows (the 12288 defect)
        for ds in (16383, 14336, 12288):
            t = calibration.load_table(TABLE, 44100, ds)
            self.assertIsNotNone(t.get("gain_flat_for_ds"), f"no p_flat rows at --ds {ds}")
            self.assertEqual(len(t["gain_flat_for_ds"]["rows"]), 29)
        t = calibration.load_table(TABLE, 44100, 10240)
        self.assertIsNone(t.get("gain_flat_for_ds"))
        self.assertEqual(t.get("gain_flat_rungs"), [16383, 14336, 12288])


class FixedGainSweepTest(unittest.TestCase):
    """`--fixed-gain`: the fixed path's record is per-Gain, so a sweep of the constant moves both.

    The far class's largest group is the fixed-`Gain` fallback (12000), and its "too much gain"
    notes need a sweep of that *constant* — a fixed-Gain build sits on the shaper's plateau, so a
    +-2 dB trim of `A` is inaudible (measured 2026-12-14: -31..-47 dB, corr 1.000).
    """

    def _table(self, base_gain: int = 12000) -> dict:
        rows = [{"gain": g, "p_flat_db": [0.0] + [g / 1000.0] * 255}
                for g in (0, 6000, 8000, 12000, 16000)]
        p_flat = next(r["p_flat_db"] for r in rows if r["gain"] == base_gain)
        p_nam = [None] + [30.0] * 255
        # a calibrated reference record at the base Gain: ref = p_ref - p_flat(base), p_ref == p_nam
        ref = [0.0] + [round(p_nam[k] - p_flat[k], 6) for k in range(1, 256)]
        return row(p_flat_db=p_flat, reference_record_db=ref, gain_flat={"rows": rows},
                   params={"1280:4": base_gain})

    def test_record_moves_by_the_flat_term(self):
        t = self._table()
        p_nam = [None] + [30.0] * 255
        base = record_ops.compose_record(p_nam, t)
        sw = converter.compose_fixed_gain(p_nam, t, 8000)
        # R(G) = p_nam - p_flat(G): p_flat falls 4 dB from 12000 to 8000, so the record rises 4
        for k in range(1, 256):
            self.assertAlmostEqual(sw["record"][k] - base[k], 4.0, places=6)

    def test_guard_reference_moves_with_it_so_the_class_check_is_a_no_op(self):
        t = self._table()
        p_nam = [None] + [30.0] * 255
        base_shift = validation.guard_values(None, record_ops.compose_record(p_nam, t), t)["record_mean_shift_db"]
        sw = converter.compose_fixed_gain(p_nam, t, 8000)
        swept_shift = validation.guard_values(None, sw["record"], {**t, "reference_record_db":
                                                          sw["reference_record_db"]})
        self.assertAlmostEqual(base_shift, 0.0, places=6)
        self.assertAlmostEqual(swept_shift["record_mean_shift_db"], 0.0, places=6)

    def test_out_of_grid_is_flagged_not_silent(self):
        t = self._table()
        sw = converter.compose_fixed_gain([None] + [30.0] * 255, t, 20000)
        self.assertEqual(sw["clamped_at"], "max")
        self.assertEqual(sw["p_flat_row"]["between"], [16000, 16000])

    def test_needs_the_per_gain_rows(self):
        t = self._table()
        del t["gain_flat"]
        with self.assertRaises(nk.Refusal):
            converter.compose_fixed_gain([None] + [30.0] * 255, t, 8000)


class LoadTableTest(unittest.TestCase):
    def _write(self, d, payload):
        p = Path(d) / "t.json"
        p.write_text(json.dumps(payload))
        return p

    def test_rejects_wrong_schema(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(calibration.CalibrationError):
                calibration.load_table(self._write(d, {"schema": "x", "rate": 44100, "cells": [row()]}), 44100)

    def test_rejects_wrong_rate(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(calibration.CalibrationError):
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
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(calibration.CalibrationError):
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


CAB_PRESET = ROOT / "fixtures/cabs/synthetic-generic-4x12-v1.kpreset"
FLAT_PRESET = ROOT / "fixtures/cabs/synthetic-flat-control.kpreset"


def cab_row(**overrides) -> dict:
    """A synthetic schema-3 cab row (the shape the offline compiler writes)."""
    base = {
        "id": "ds16383_cab_deadbeef",
        "kind": "preset",
        "ds": 16383,
        "asset": {"name": "x.kpreset", "path": "fixtures/cabs/x.kpreset",
                  "sha256": "0" * 64,
                  "blocks": {"0x31": {"bytes": 524, "md5": "1" * 32, "schema": "legacy"},
                             "0x41": {"bytes": 524, "md5": "2" * 32, "schema": "legacy"}}},
        "cabinet": {"1536:0": 1, "1536:2": 1},
        "split": "R_amp = p_nam - p_flat(cab)",
        "p_flat_db": [0.0] * 256,
        "reference_record_db": [0.0] * 256,
        "level_offset_db": 0.0,
        "shelf_db": 0.0,
        "hf_excess_db": 0.0,
        "param_units": {"1280": [8192] * 17, "1152": [1, 1, 1, 0, 8192, 16383]},
        "delivered": {},
    }
    base.update(overrides)
    return base


def real_cab_row(kind: str = "preset") -> dict:
    """A cab row whose asset is a real preset (so its blocks can be verified)."""
    preset = CAB_PRESET if kind == "preset" else FLAT_PRESET
    if not preset.is_file():
        raise unittest.SkipTest("cab preset absent")
    blocks = br.asset_banks(preset)
    return cab_row(kind=kind, asset={
        "name": preset.name, "path": str(preset), "sha256": hashlib.sha256(
            preset.read_bytes()).hexdigest(),
        "blocks": {f"0x{b:02x}": {"bytes": len(blocks[b]),
                                  "md5": hashlib.md5(blocks[b]).hexdigest(),
                                  "schema": "legacy" if len(blocks[b]) == 524 else "prof20"}
                   for b in (0x31, 0x41)}})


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

    def test_committed_table_composes_a_dropped_ds_row(self):
        if not TABLE.is_file() or not CAB_PRESET.is_file():
            self.skipTest("table or preset absent")
        table = json.loads(TABLE.read_text())
        wanted = [r for r in table.get("cabs", []) if r.get("kind") == "preset"
                  and int(r.get("ds", 0)) == 8192]
        if not wanted or not (table.get("cab_path") or {}).get("offset_db"):
            self.skipTest("no legacy cab_path offsets to compose from")
        measured = wanted[0]
        table["cabs"] = [r for r in table["cabs"] if r is not measured]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            p.write_text(json.dumps(table))
            got = calibration.load_cab_row(p, 44100, 8192, "on", CAB_PRESET)
            self.assertTrue(got["composed"])
            diff = [abs(got["p_flat_db"][k] - measured["p_flat_db"][k]) for k in range(1, 180)]
            self.assertLess(max(diff), 0.05, f"composition differs by {max(diff):.3f} dB")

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


class CabFlagTest(unittest.TestCase):
    def test_on_without_preset_is_refused_before_any_work(self):
        with tempfile.TemporaryDirectory() as d:
            rc = nk.main(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"), "--cab", "on"])
            self.assertEqual(rc, 2)

    def test_preset_with_off_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rc = nk.main(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
                          "--cab", "off", "--cab-preset", str(CAB_PRESET)])
            self.assertEqual(rc, 2)

    def test_the_measured_cab_rule(self):
        # Mesa 1 is cab_in: its 5-10k/1-3k sits far below the gain trend (the corpus measurement)
        self.assertEqual(decisions.cabinet_class_from(-25.0, 0.797)["class"], "cab_in")
        self.assertEqual(decisions.cabinet_class_from(-2.0, 0.797)["class"], "cab_out")
        self.assertEqual(decisions.cabinet_class_from(-25.0, 0.797)["threshold_db"], -6.0)
        self.assertEqual(decisions.cabinet_class_from(-25.0, 0.797)["residual_db"], -19.481)

    def test_auto_with_a_supplied_record_stays_off(self):
        """`--cab auto` is the default; a supplied record is a Direct-Amp artifact and no render
        is made for a class it cannot use."""
        if not (NAM.is_file() and TABLE.is_file() and CONTAINER.is_file()):
            self.skipTest("NAM/table/container absent")
        seen = []
        real = calibration.Calibration.cab_row

        def spy(self, cab, preset=None, asset_root=None):
            seen.append(cab)
            return real(self, cab, preset, asset_root)

        with tempfile.TemporaryDirectory() as d:
            rec_json = Path(d) / "rec.json"
            rec_json.write_text(json.dumps(
                {"record_db": calibration.load_table(TABLE, 44100)["reference_record_db"]}))
            # _run shares one parse per conversion (task 05), so the double patches
            # the method on the call site rather than the standalone loader
            with mock.patch.object(calibration.Calibration, "cab_row", spy):
                rc = nk.main(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
                              "--record-json", str(rec_json)])
            self.assertEqual(rc, 0)
        self.assertEqual(seen, ["off"])


class GateTest(unittest.TestCase):
    def test_the_default_gate_is_the_owners_value(self):
        self.assertEqual(converter.DEFAULT_GATE, 10100)

    def test_the_default_asset_is_the_generated_synthetic_cab(self):
        self.assertEqual(nk.DEFAULT_CAB_ASSET, "synthetic-generic-4x12-v1.kpreset")
        self.assertEqual(calibration.DEFAULT_CAB_ASSET, nk.DEFAULT_CAB_ASSET)
        asset = ROOT / "fixtures" / "cabs" / nk.DEFAULT_CAB_ASSET
        self.assertTrue(asset.is_file(), asset)
        self.assertEqual(
            hashlib.sha256(asset.read_bytes()).hexdigest(),
            "99cb45d657e8f19fffb1789f9cd9b6a2efb5e9a4184e57ce54da6c89bd003109")
        table = json.loads(TABLE.read_text())
        rows = [r for r in table.get("cabs", []) if r.get("kind") == "preset"
                and (r.get("asset") or {}).get("name") == nk.DEFAULT_CAB_ASSET]
        self.assertEqual(sorted(int(r["ds"]) for r in rows), sorted(nk.DS_LADDER))
        blocks = br.asset_banks(asset)
        for r in rows:
            self.assertEqual(r["asset"]["sha256"],
                             hashlib.sha256(asset.read_bytes()).hexdigest())
            for bank in (0x31, 0x41):
                self.assertEqual(
                    r["asset"]["blocks"][f"0x{bank:02x}"]["md5"],
                    hashlib.md5(blocks[bank]).hexdigest(),
                    f"ds {r['ds']} bank 0x{bank:02x} readback")
        self.assertEqual(calibration.default_cab_preset(TABLE, nk.DEFAULT_DS), asset)
        loaded = calibration.load_cab_row(TABLE, 44100, nk.DEFAULT_DS, "on", asset)
        self.assertEqual(loaded["asset"]["name"], nk.DEFAULT_CAB_ASSET)
        self.assertEqual(loaded["asset"]["sha256"],
                         hashlib.sha256(asset.read_bytes()).hexdigest())

    def test_gate_is_the_only_parameter_it_moves(self):
        """`--gate` must write `input/NoiseGate` (1152:3) and nothing else."""
        if not (NAM.is_file() and TABLE.is_file() and CONTAINER.is_file()):
            self.skipTest("NAM/table/container absent")
        from nam2krig.krig_events import parse_krig_events
        with tempfile.TemporaryDirectory() as d:
            rec_json = Path(d) / "rec.json"
            rec_json.write_text(json.dumps(
                {"record_db": calibration.load_table(TABLE, 44100)["reference_record_db"]}))
            params = {}
            for gate in (0, 10100):
                out = Path(d) / f"g{gate}.krig"
                rc = nk.main(["--nam", str(NAM), "--out", str(out), "--cab", "off",
                              "--gate", str(gate), "--record-json", str(rec_json)])
                self.assertEqual(rc, 0)
                units, _ = parse_krig_events(out)
                params[gate] = {k: list(v) for k, v in units.items()}
            self.assertEqual(params[0][1152][3], 0)
            self.assertEqual(params[10100][1152][3], 10100)
            for unit, values in params[0].items():
                for i, v in enumerate(values):
                    if (unit, i) == (1152, 3):
                        continue
                    self.assertEqual(v, params[10100][unit][i], f"unit {unit} index {i} moved")


class CheckClassTest(unittest.TestCase):
    def test_reference_like_metrics_pass(self):
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 5}
        self.assertEqual(validation.check_class(metrics, row()), [])

    def test_class_reference_overrides_the_cell_stats(self):
        # A fast-decay source that would fail against a low-DS cell's delivered decay must
        # still be admitted when the cell-invariant class reference says it is in class.
        cell = row(decay_flat_dbs=-125.5, crest_flat=6.639)
        cell["guards"] = {"class": {"crest": 5.964, "decay_2_8k_dbs": -94.26}}
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -72.4, "decay_n": 1}
        self.assertEqual(validation.check_class(metrics, cell), [])
        # ... and the same cell's own stats alone would have refused it
        without = dict(cell, guards={})
        self.assertTrue(any("decay" in r for r in validation.check_class(metrics, without)))

    def test_out_of_class_metrics_produce_reasons(self):
        metrics = {"ss_gain_db": 0.0, "crest": 4.0, "decay_2_8k_dbs": -40.0, "decay_n": 3}
        reasons = validation.check_class(metrics, row())
        self.assertGreaterEqual(len(reasons), 3)

    def test_missing_note_is_a_reason(self):
        metrics = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 0}
        self.assertTrue(any("note" in r for r in validation.check_class(metrics, row())))


class GuardValuesTest(unittest.TestCase):
    def test_identity_gives_zero(self):
        g = validation.guard_values([0.0] * 256, [0.0] * 256, row())
        self.assertAlmostEqual(g["model_d_db"], 0.0, places=6)
        self.assertAlmostEqual(g["record_mean_shift_db"], 0.0, places=6)
        self.assertAlmostEqual(g["record_rms_dist_db"], 0.0, places=6)

    def test_mode_is_none_without_h_nam(self):
        g = validation.guard_values(None, [0.0] * 256, row())
        self.assertNotIn("model_d_db", g)

    def test_a_transfer_offset_raises_d(self):
        h_nam = [0.0] + [20.0] * 255
        g = validation.guard_values(h_nam, [0.0] * 256, row())
        self.assertAlmostEqual(g["model_d_db"], 20.0, places=6)

    def test_record_shift_and_distance(self):
        record = [0.0] + [5.0] * 255
        g = validation.guard_values([0.0] * 256, record, row())
        self.assertAlmostEqual(g["record_mean_shift_db"], 5.0, places=6)
        self.assertAlmostEqual(g["record_rms_dist_db"], 5.0, places=6)


class GuardRefusalTest(unittest.TestCase):
    METRICS_OK = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5, "decay_n": 5}

    def test_within_limits_passes(self):
        g = {"model_d_db": 1.0, "record_mean_shift_db": 0.5, "record_rms_dist_db": 2.0}
        self.assertEqual(validation.check_class(self.METRICS_OK, row(), g), [])

    def test_characteristic_distance_refused(self):
        g = {"model_d_db": 20.0, "record_mean_shift_db": 0.0, "record_rms_dist_db": 0.0}
        reasons = validation.check_class(self.METRICS_OK, row(), g)
        self.assertTrue(any("characteristic envelope" in r for r in reasons), reasons)

    def test_record_guards_refused(self):
        g = {"model_d_db": 0.0, "record_mean_shift_db": 9.0, "record_rms_dist_db": 20.0}
        reasons = validation.check_class(self.METRICS_OK, row(), g)
        self.assertTrue(any("mean shift" in r for r in reasons), reasons)
        self.assertTrue(any("rms from the calibrated record" in r for r in reasons), reasons)


OK_RAIL = {"railed": False, "delta_db": -1.42, "slope_db_per_db": 0.236,
           "drop_db": 6.0, "level_db": -20.0, "threshold_db": 1.0}
RAILED = {"railed": True, "delta_db": -0.85, "slope_db_per_db": 0.142,
          "drop_db": 6.0, "level_db": -20.0, "threshold_db": 1.0}


def _fake_run_writes_dest(cmd):
    """Seam fake that behaves like a real binary: publish a file at the
    destination the command was given (the last argv element)."""
    Path(str(cmd[-1])).write_bytes(b"0" * 2048)


class StandaloneGuardTest(unittest.TestCase):
    """Structural guards: the shipped tree depends on nothing external.

    These tests pin the dependency surface itself instead of scanning for
    particular third-party names: every import in the entry script, src/nam2krig/
    and src/tonekemper/ must resolve to the Python stdlib, numpy, or code inside
    this repository, and the render stage may execute only the NAM core `render`
    and `ffmpeg`.
    """

    def test_shipped_modules_import_only_stdlib_numpy_and_local_code(self):
        import ast
        allowed = set(sys.stdlib_module_names) | {"numpy"}
        local = {p.stem for p in (ROOT / "src" / "nam2krig").glob("*.py")}
        local |= {p.stem for p in (ROOT / "src" / "tonekemper").glob("*.py")}
        local |= {"tonekemper", "nam2krig"}
        offenders = []
        paths = [ROOT / "nam_to_krig.py"] \
            + sorted((ROOT / "src" / "nam2krig").glob("*.py")) \
            + sorted((ROOT / "src" / "tonekemper").glob("*.py"))
        for path in paths:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    mods = [node.module.split(".")[0]]
                else:
                    continue
                for m in mods:
                    if m not in allowed and m not in local:
                        offenders.append(f"{path.name}: {m}")
        self.assertEqual(
            offenders, [],
            "shipped modules import non-stdlib, non-numpy, non-local code: "
            + "; ".join(sorted(set(offenders))))

    def test_render_stage_only_calls_the_nam_core_and_ffmpeg(self):
        recorded = []

        def fake(cmd, **kwargs):
            recorded.append([str(c) for c in cmd])
            Path(str(cmd[-1])).write_bytes(b"0" * 64)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(m, "rd", return_value=np.full(8 * 44100, 0.1)), \
                mock.patch.object(subprocess, "run", side_effect=fake):
            converter.render_nam(NAM, DI, PROBE, 48000, 44100, Path(d))
        heads = {cmd[0] for cmd in recorded}
        self.assertEqual(heads, {"ffmpeg", str(nk.NAM_CORE)})
        self.assertTrue(any(cmd[0] == str(nk.NAM_CORE) for cmd in recorded))


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file() and TABLE.is_file(),
                     "the NAM, container or characterisation table is absent")
class BuildPathTest(unittest.TestCase):
    def test_build_writes_four_computed_neutral_banks(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            rig = Path(d) / "x.krig"
            report = converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, rig)
            origins = {b: v["provenance"] for b, v in report["banks"].items()}
            self.assertEqual(set(origins), {"0x11", "0x21", "0x31", "0x41"})
            self.assertEqual(set(origins.values()), {"computed"})
            for bank in ("0x11", "0x21", "0x31", "0x41"):
                self.assertEqual(report["banks"][bank]["header"], [1.0, -1.0, -1.0, -1.0])
            self.assertTrue(report["params"]["equal_requested"]["1280"])
            self.assertTrue(report["params"]["equal_requested"]["1152"])
            info = inspect_file(rig)
            self.assertTrue(info["valid"])
            self.assertEqual(info["warnings"], [])

    def test_two_builds_from_one_record_are_byte_identical(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.krig", Path(d) / "b.krig"
            converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, a)
            converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, b)
            self.assertEqual(md5(a), md5(b))

    def test_build_path_spawns_no_process(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            rec_json = Path(d) / "rec.json"
            rec_json.write_text(json.dumps({"record_db": rowd["reference_record_db"]}))
            out = Path(d) / "x.krig"
            fake_di = np.zeros(10 * 44100 + 1)
            with mock.patch.object(m, "rd", return_value=fake_di), \
                    mock.patch.object(subprocess, "run",
                                      side_effect=AssertionError("subprocess called")):
                rc = nk.main(["--nam", str(NAM), "--out", str(out),
                              "--record-json", str(rec_json)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.is_file())

    def test_a_rig_is_not_an_asset(self):
        if not CONTAINER.is_file():
            self.skipTest("container absent")
        # a rig carries amp profile banks: the asset path must refuse it
        with self.assertRaises(br.BuildError) as ctx:
            br.asset_banks(CONTAINER)
        self.assertIn("amp profile banks", str(ctx.exception))

    def test_cab_build_is_asset_banks_plus_computed_amp(self):
        if not (CAB_PRESET.is_file() and TABLE.is_file()):
            self.skipTest("cab preset or table absent")
        table = json.loads(TABLE.read_text())
        if not table.get("cabs"):
            self.skipTest("no compiled cab rows")
        rowd = calibration.load_cab_row(TABLE, 44100, 16383, "on", CAB_PRESET)
        with tempfile.TemporaryDirectory() as d:
            rig = Path(d) / "cab.krig"
            report = converter.build_rig(rowd["reference_record_db"], rowd, CONTAINER, rig,
                                  cab_row=rowd)
            prov = {b: v["provenance"] for b, v in report["banks"].items()}
            self.assertEqual(prov, {"0x11": "computed", "0x21": "computed",
                                    "0x31": "asset", "0x41": "asset"})
            for bank, key in (("0x31", "0x31"), ("0x41", "0x41")):
                self.assertEqual(report["banks"][bank]["block"]["md5"],
                                 rowd["asset"]["blocks"][key]["md5"])
            # 0x41 is the cabinet's companion here, NOT 0x11
            self.assertNotEqual(report["banks"]["0x41"]["block"]["md5"],
                                report["banks"]["0x11"]["block"]["md5"])
            self.assertLessEqual(report["banks"]["0x21"]["bins"]["rms_db_vs_request"], 0.05)
            params = report["params"]["equal_requested"]
            self.assertTrue(all(params.values()), params)
            from nam2krig.krig_events import parse_krig_events
            units, _ = parse_krig_events(rig)
            self.assertEqual(units[1536][0], 1)     # Type
            self.assertEqual(units[1536][2], 1)     # EnableParam (the live switch)
            info = inspect_file(rig)
            self.assertTrue(info["valid"])
            self.assertEqual(info["warnings"], [])

    def _mock_render(self, d):
        return [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] * 256),
        ]

    def test_force_records_the_override(self):
        rowd = calibration.load_table(TABLE, 44100)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.krig"
            fake_metrics = {"ss_gain_db": 99.0, "crest": 1.0,
                            "decay_2_8k_dbs": 0.0, "decay_n": 1, "frames": 1}
            patches = self._mock_render(d) + [
                mock.patch.object(converter, "nam_metrics", return_value=fake_metrics),
                mock.patch.object(nsc, "check", return_value=dict(OK_RAIL))]
            for p in patches:
                p.start()
            try:
                # pin the high cell: the guard is the high cell's (the clean cell deliberately
                # bypasses it), and `--cell auto` is a cascade since 2026-12-09
                # `--gain flat` keeps the per-NAM law out of this test: it is about the guard, and
                # the envelope is a warning by default, so the refusal needs `--strict-envelope`.
                flat = ["--gain", "flat", "--cell", "high", "--strict-envelope"]
                self.assertEqual(nk.main(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
                                          *flat]), 2)
                rc = nk.main(["--nam", str(NAM), "--out", str(out), "--force", "--gain", "flat",
                              "--cell", "high"])
            finally:
                for p in reversed(patches):
                    p.stop()
            self.assertEqual(rc, 0)
            report = json.loads((Path(str(out) + ".json")).read_text())
            self.assertTrue(report["forced"])
            self.assertTrue(report["guards"]["overridden"])
            self.assertGreaterEqual(len(report["guards"]["reasons"]), 1)
            self.assertIn("values", report["guards"])
            self.assertFalse(report["rail"]["overridden"])


class RepresentabilityTest(unittest.TestCase):
    """A composed curve that cannot fit the 7-bit bank is a **known** refusal (not an envelope guess)."""

    def test_a_record_that_does_not_fit_is_refused(self):
        report = {"banks": {b: {"bins": {"rms_db_vs_request": 0.0, "max_db_vs_request": 0.0}}
                            for b in ("0x11", "0x21", "0x31", "0x41")}}
        report["banks"]["0x21"]["bins"]["rms_db_vs_request"] = 0.597
        with self.assertRaises(nk.Refusal) as ctx:
            converter.verify(Path("x.krig"), [0.0] * 256, {}, report)
        self.assertIn("cannot be represented", str(ctx.exception))
        self.assertIn("0.597", str(ctx.exception))

    def test_a_record_that_fits_passes_the_check(self):
        report = {"banks": {b: {"bins": {"rms_db_vs_request": 0.02, "max_db_vs_request": 0.03}}
                            for b in ("0x11", "0x21", "0x31", "0x41")}}
        # `verify` goes on to structural checks beyond the bins; the read-back gate itself must pass.
        with self.assertRaises(Exception) as ctx:
            converter.verify(Path("x.krig"), [0.0] * 256, {}, report)
        self.assertNotIn("cannot be represented", str(ctx.exception))


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file(),
                     "fixtures/ absent (this class drives the real container path)")
class FitRecordTest(unittest.TestCase):
    """`--fit-record`: a record above the bank's window is shifted and Volume-compensated."""

    def _run(self, d, *extra):
        out = Path(d) / "x.krig"
        buf = io.StringIO()
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            # a band power 30 dB above the flat cell -> a record whose max is well over +42 dB
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] + [30.0] * 255),
            mock.patch.object(nsc, "check", return_value=dict(OK_RAIL)),
            mock.patch.object(converter, "nam_metrics",
                              return_value={"ss_gain_db": -9.2, "crest": 5.83,
                                            "decay_2_8k_dbs": -87.5, "decay_n": 5, "frames": 1}),
        ]
        for pt in patches:
            pt.start()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(out), "--gain", "flat",
                              "--cell", "high", *extra])
        finally:
            for pt in reversed(patches):
                pt.stop()
        return rc, buf.getvalue(), out

    def test_fitting_is_the_default(self):
        """A record above the window is fitted automatically (shift + Volume), so it builds."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("automatic record fit", text)
            self.assertTrue(out.is_file())

    def test_strict_record_refuses_instead_of_fitting(self):
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d, "--strict-record")
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 2, text)
            self.assertIn("--strict-record", text)
            self.assertFalse(out.is_file())

    def test_a_fitted_record_is_shifted_and_volume_raised(self):
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("shifted it by", text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            fit = rep["record_fit"]
            self.assertTrue(fit["applied"])
            self.assertGreater(fit["shift_db"], 0)
            self.assertGreater(fit["volume_units"], 0)
            self.assertLessEqual(fit["before_max_db"] - fit["shift_db"], record_ops.RECORD_CEILING_DB + 0.01)
            # the requested record now sits inside the window
            rec = json.loads(Path(str(out) + ".json").read_text())["record"]
            self.assertLessEqual(rec["max_db"], record_ops.RECORD_CEILING_DB + 0.01)


    def test_the_report_carries_the_record_level_stats(self):
        """The corpus studies read the record's *pre-fit* level from the report (`record_fit.before_*`)."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            fit = rep["record_fit"]
            self.assertGreater(fit["before_max_db"], record_ops.RECORD_CEILING_DB)
            self.assertGreater(fit["before_mean_db"], 10.0)
            self.assertLessEqual(fit["before_min_db"], fit["before_mean_db"])
            self.assertLessEqual(fit["before_mean_db"], fit["before_max_db"])
            self.assertIn("mean_db", rep["record"])
            self.assertIn("span_db", rep["record"])
            # the shift is exactly what the window needs, and the mean follows it
            self.assertAlmostEqual(rep["record"]["mean_db"] + fit["shift_db"],
                                   fit["before_mean_db"], places=2)

    def test_the_fit_warning_names_a_sub_class_not_the_far_class(self):
        """Held out, the rule marks the clean-cell boost cohort only — the warning must say so."""
        with tempfile.TemporaryDirectory() as d:
            self._register = converter.OPEN_REGISTER
            converter.OPEN_REGISTER = Path(d) / "refused.json"
            try:
                rc, text, out = self._run(d)
            finally:
                converter.OPEN_REGISTER = self._register
            self.assertEqual(rc, 0, text)
            self.assertIn("boost sub-class", text)
            self.assertNotIn("is the **far-build** class", text)


class HotCleanTest(unittest.TestCase):
    """`--hot-clean`: a gated clean-cell source is rebuilt on the hot knee row."""

    def args(self, **over):
        import types
        base = dict(hot_clean=True, cell="auto", hot_clean_cut=0.7)
        base.update(over)
        return types.SimpleNamespace(**base)

    def test_it_fires_only_for_a_gated_clean_law_build(self):
        gain = {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}
        table = {"ds": nk.DEFAULT_DS}
        self.assertTrue(converter.hot_clean_applies(self.args(), gain, table, {"score": 0.9}))
        self.assertFalse(converter.hot_clean_applies(self.args(), gain, table, {"score": 0.69}))
        self.assertFalse(converter.hot_clean_applies(self.args(), gain, table, {"score": None}))

    def test_it_never_fires_for_an_explicit_cell_a_high_cell_or_a_fixed_gain(self):
        table = {"ds": nk.DEFAULT_DS}
        self.assertFalse(converter.hot_clean_applies(self.args(cell="clean"), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0},
                                             table, {"score": 0.99}))
        self.assertFalse(converter.hot_clean_applies(self.args(), {"cell": "high", "mode": "h3", "h3_playing_level": -5.0},
                                             table, {"score": 0.99}))
        self.assertFalse(converter.hot_clean_applies(self.args(), {"cell": "clean", "mode": "fixed", "h3_playing_level": -5.0},
                                             table, {"score": 0.99}))
        self.assertFalse(converter.hot_clean_applies(self.args(), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0},
                                             {"ds": 12288}, {"score": 0.99}))
        self.assertFalse(converter.hot_clean_applies(self.args(hot_clean=False), {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0},
                                             table, {"score": 0.99}))

    def test_retry_does_not_rewrite_argv(self):
        """Task 08: the old hot-clean re-entry rewrote argv with helper functions that
        could eat a value-taking switch's token. Retries are now `SelectionSpec` attempts
        inside one run, so there is no argv to rewrite -- and no rewriting helpers left."""
        for gone in ("_argv_without_switch", "_argv_without", "_argv_value"):
            self.assertFalse(hasattr(nk, gone),
                             f"{gone} rewrote argv for retries and must be gone")

    def test_the_switch_is_on_by_default_and_can_be_disabled(self):
        src = (ROOT / "nam_to_krig.py").read_text()
        self.assertIn('"--hot-clean", action="store_true", default=True', src)
        self.assertIn('"--no-hot-clean"', src)

    def test_the_fallback_env_kill_switch(self):
        import os
        gain = {"cell": "clean", "mode": "h3", "h3_playing_level": -5.0}
        os.environ["NAM_HOT_CLEAN_OFF"] = "1"
        try:
            self.assertFalse(converter.hot_clean_applies(self.args(), gain, {"ds": nk.DEFAULT_DS},
                                                 {"score": 0.99}))
        finally:
            os.environ.pop("NAM_HOT_CLEAN_OFF", None)


class RecordEqTest(unittest.TestCase):
    """`--record-eq-json`: a static correction curve on the composed record, mean-centred."""

    def test_the_curve_is_interpolated_and_mean_centred(self):
        rec = [0.0] + [0.0] * 255
        spec = {"hz": [86.0, 172.0, 1000.0], "db": [2.0, 0.0, 0.0]}
        out, meta = converter.apply_record_eq(rec, spec, 44100)
        self.assertEqual(len(out), 256)
        self.assertEqual(out[0], 0.0)                 # bin 0 stays flat
        # `db` is what to add: a +2 dB request raises the record in that band
        self.assertGreater(out[1], out[2])
        self.assertAlmostEqual(meta["mean_removed_db"],
                               sum(-g for g in
                                   [(2.0 - 2.0 / 3) if i == 0 else (-2.0 / 3) for i in range(3)]) / 3,
                               delta=0.2)

    def test_the_mean_is_removed_over_the_audible_band(self):
        rec = [0.0] + [10.0] * 255
        out, meta = converter.apply_record_eq(rec, {"hz": [100.0, 8000.0], "db": [3.0, 3.0]}, 44100)
        # a flat request is entirely a level change -> removed, so the record is unchanged
        self.assertAlmostEqual(sum(out[1:]) / 255, 10.0, places=3)
        self.assertAlmostEqual(meta["mean_removed_db"], 3.0, places=3)

    def test_a_malformed_spec_is_refused(self):
        with self.assertRaises(nk.Refusal):
            converter.apply_record_eq([0.0] + [0.0] * 255, {"hz": [100.0], "db": []}, 44100)


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file(),
                     "fixtures/ absent (this class drives the real container path)")
class RailPolicyTest(unittest.TestCase):
    METRICS = {"ss_gain_db": -9.2, "crest": 5.83, "decay_2_8k_dbs": -87.5,
               "decay_n": 5, "frames": 1}

    def _run(self, d, rail, *extra):
        out = Path(d) / "x.krig"
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] * 256),
            mock.patch.object(converter, "nam_metrics", return_value=dict(self.METRICS)),
            mock.patch.object(validation, "check_class", return_value=[]),
            mock.patch.object(nsc, "check", return_value=dict(rail)),
        ]
        for p in patches:
            p.start()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(out)] + list(extra))
        finally:
            for p in reversed(patches):
                p.stop()
        return rc, buf.getvalue(), out

    def test_default_warns_and_converts(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED)
            self.assertEqual(rc, 0, text)
            self.assertIn("WARNING", text)
            self.assertIn("does not respond to input level", text)
            self.assertIn("continuing", text)
            self.assertNotIn("REFUSED", text)
            self.assertTrue(out.is_file(), "a railed source is converted by default")
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertFalse(report["forced"])
            self.assertTrue(report["rail_railed"])
            self.assertEqual(report["rail"]["status"], "warning")
            self.assertTrue(report["rail"]["warning"])
            self.assertFalse(report["rail"]["overridden"])
            self.assertEqual(report["rail"]["values"]["delta_db"], -0.85)
            self.assertEqual(report["rail"]["values"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("rail=warning", prov)
            self.assertIn("rail_railed=true", prov)
            self.assertIn("delta=-0.85", prov)
            self.assertIn("slope=+0.142", prov)

    def test_strict_rail_refuses_and_records(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED, "--strict-rail")
            self.assertEqual(rc, 2, text)
            self.assertIn("REFUSED", text)
            self.assertIn("does not respond to input level", text)
            self.assertFalse(out.is_file(), "a strict refusal must not write a rig")
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(report["status"], "refused")
            self.assertEqual(report["reason"], "railed source")
            self.assertTrue(report["rail_railed"])
            self.assertEqual(report["rail"]["delta_db"], -0.85)
            self.assertEqual(report["rail"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("REFUSED", prov)
            self.assertIn("rail=refused", prov)
            self.assertIn("rail_railed=true", prov)
            self.assertIn("slope=0.142", prov)

    def test_force_converts_past_strict_rail_and_records_the_measured_slope(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._run(d, RAILED, "--strict-rail", "--force")
            self.assertEqual(rc, 0, text)
            self.assertIn("forced past", text)
            self.assertTrue(out.is_file())
            report = json.loads(Path(str(out) + ".json").read_text())
            self.assertTrue(report["forced"])
            self.assertTrue(report["rail"]["overridden"])
            self.assertEqual(report["rail"]["values"]["slope_db_per_db"], 0.142)
            prov = Path(str(out) + ".provenance.txt").read_text()
            self.assertIn("rail=warning", prov)
            self.assertIn("slope=+0.142", prov)
            self.assertIn("overridden=", prov)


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

    def test_the_table_bins_are_the_recipe(self):
        """The shipped `cool` bins must be reproducible from its recipe (no hand-edited values)."""
        if not TABLE.is_file():
            self.skipTest("characterisation table absent")
        table = json.loads(TABLE.read_text())
        drives = {d["id"]: d for d in table.get("drives") or []}
        if "cool" not in drives:
            self.skipTest("`cool` not compiled")
        bc = ROOT / "src" / "nam2krig" / "build_characterisation.py"
        if not bc.is_file():
            self.skipTest("build_characterisation.py is not bundled (the offline compiler "
                          "is a development activity)")
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "build_characterisation", bc)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        want = mod.drive_bins_db(mod.DRIVE_SHAPES["cool"])
        got = drives["cool"]["bins_db"]
        self.assertEqual(len(got), 256)
        self.assertLess(max(abs(a - b) for a, b in zip(want, got)), 1e-6)
        self.assertAlmostEqual(min(got), -11.9664, places=3)
        self.assertAlmostEqual(max(got), -6.0, places=6)

    def test_the_drive_bins_are_written_into_0x11_and_mirrored_to_0x41(self):
        if not CONTAINER.is_file():
            self.skipTest("container absent")
        drive = {"bins_db": [-6.0] * 256}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r.krig"
            rep = converter.build_rig([0.0] * 256, row(), CONTAINER, out, drive=drive)
            self.assertLess(rep["banks"]["0x11"]["bins"]["rms_db_vs_request"], 0.01)
            self.assertEqual(rep["banks"]["0x11"]["block"]["md5"],
                             rep["banks"]["0x41"]["block"]["md5"])
            flat = Path(d) / "f.krig"
            repf = converter.build_rig([0.0] * 256, row(), CONTAINER, flat)
            self.assertNotEqual(repf["banks"]["0x11"]["block"]["md5"],
                                rep["banks"]["0x11"]["block"]["md5"])


class PreflightTest(unittest.TestCase):
    """A missing tool or input file must be a clean refusal (exit 2), never a subprocess traceback."""

    def _main(self, d, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main(["--nam", str(Path(d) / "x.nam"), "--out", str(Path(d) / "x.krig"),
                          *extra])
        return rc, buf.getvalue()

    def test_missing_ffmpeg_is_a_clean_refusal(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch("shutil.which", return_value=None):
            rc, text = self._main(d)
        self.assertEqual(rc, 2)
        self.assertIn("ffmpeg is not on PATH", text)

    def test_missing_probe_is_a_clean_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"; di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"; con.write_bytes(b"x" * 16)
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(Path(d) / "nope.wav"))
        self.assertEqual(rc, 2)
        self.assertIn("--probe not found", text)

    def test_missing_nam_core_is_a_clean_refusal(self):
        # The override is a requested value, so the CLI option is the injection
        # point: no module global is touched (task 03: no sticky overrides).
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"; di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"; con.write_bytes(b"x" * 16)
            probe = Path(d) / "p.wav"; probe.write_bytes(b"x" * 16)
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(probe),
                                      "--nam-core", str(Path(d) / "no_render"))
        self.assertEqual(rc, 2)
        self.assertIn("NAM core render binary not found", text)

    def test_record_json_skips_render_preflight(self):
        # a supplied record never renders: the probe and the NAM core are not required,
        # so the run proceeds to S0 and stops at the (dummy) NAM instead. The missing
        # --nam-core proves the render preflight really was skipped.
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"; di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"; con.write_bytes(b"x" * 16)
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps({"record_db": [0.0] * 256}))
            with mock.patch("shutil.which", return_value="/fake/ffmpeg"):
                rc, text = self._main(d, "--di", str(di), "--container", str(con),
                                      "--probe", str(Path(d) / "nope.wav"),
                                      "--record-json", str(rec),
                                      "--nam-core", str(Path(d) / "no_render"))
        self.assertEqual(rc, 2)
        self.assertIn("NAM not found", text)


def rep_source(out: Path) -> str:
    return json.loads(Path(str(out) + ".json").read_text())["record"]["source"]


@unittest.skipUnless(NAM.is_file() and DI.is_file() and CONTAINER.is_file()
                     and TABLE.is_file(), "Mesa NAM/DI fixtures absent")
class SuppliedRecordValidationTest(unittest.TestCase):
    """Task 11 item 4: the supplied record is validated as *data* before any
    coercion or arithmetic, so malformed payloads refuse normally instead of
    crashing downstream, and never render or touch an existing output."""

    def _run(self, d, payload_text=None, payload_obj=None, preexist=None):
        rec = Path(d) / "rec.json"
        rec.write_text(payload_text if payload_text is not None else json.dumps(payload_obj))
        out = Path(d) / "rig.krig"
        if preexist is not None:
            out.write_bytes(preexist)
        work = Path(d) / "work"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", str(work), "--record-json", str(rec)])
        return rc, buf.getvalue(), out, work

    def test_null_entries_refuse_without_a_traceback(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": [None] * 256})
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertIn("REFUSED", text)
            self.assertFalse(out.exists())
            self.assertFalse(work.exists() and list(work.iterdir()))

    def test_a_length_256_string_is_not_a_record(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": "a" * 256})
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_one_invalid_entry_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            payload = {"record_db": [0.0] * 255 + [None]}
            rc, text, out, work = self._run(d, payload_obj=payload)
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_a_boolean_entry_is_not_a_number(self):
        with tempfile.TemporaryDirectory() as d:
            payload = {"record_db": [True] + [0.0] * 255}
            rc, text, out, work = self._run(d, payload_obj=payload)
            self.assertEqual(rc, 2)
            self.assertNotIn("Traceback", text)
            self.assertFalse(out.exists())

    def test_missing_key_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"other": 1})
            self.assertEqual(rc, 2)
            self.assertIn('--record-json needs a "record_db" array of 256 entries', text)

    def test_invalid_json_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_text="{not json")
            self.assertEqual(rc, 2)
            self.assertIn("not readable JSON", text)

    def test_wrong_length_keeps_its_wording(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": [0.0] * 255})
            self.assertEqual(rc, 2)
            self.assertIn("record-json needs 256 entries", text)

    def test_mixed_int_float_zero_and_negatives_are_accepted(self):
        base = calibration.load_table(TABLE, 44100)["reference_record_db"]
        self.assertTrue(any(v < 0 for v in base), "reference already carries negatives")
        mixed = [float(v) for v in base]
        for i in range(0, 256, 16):          # JSON integers, value-preserving
            mixed[i] = int(round(mixed[i]))
        zi = min(range(256), key=lambda i: abs(mixed[i]))
        mixed[zi] = 0.0                      # an explicit zero stays valid
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, work = self._run(d, payload_obj={"record_db": mixed})
            self.assertEqual(rc, 0, text)
            rep = json.loads(Path(str(out) + ".json").read_text())
            self.assertEqual(rep["record"]["source"], "supplied")

    def test_a_supplied_record_needs_no_renderer_at_all(self):
        # task 13 section B: the supplied path performs no acquisition, so a
        # missing --nam-core must not matter and no renderer hashing happens
        base = calibration.load_table(TABLE, 44100)["reference_record_db"]
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps({"record_db": list(base)}))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--di", str(DI),
                              "--out", str(Path(d) / "rig.krig"),
                              "--work", str(Path(d) / "work"),
                              "--record-json", str(rec),
                              "--nam-core", str(Path(d) / "no_such_render")])
            text = buf.getvalue()
            out = Path(d) / "rig.krig"
            self.assertEqual(rc, 0, text)
            self.assertEqual(rep_source(out), "supplied")

    def test_a_refusal_leaves_a_pre_existing_output_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = b"SENTINEL-RIG-BYTES"
            rc, text, out, work = self._run(d, payload_obj={"record_db": [None] * 256},
                                            preexist=sentinel)
            self.assertEqual(rc, 2)
            self.assertEqual(out.read_bytes(), sentinel)


@unittest.skipUnless(NAM.is_file() and DI.is_file() and CONTAINER.is_file()
                     and TABLE.is_file(), "Mesa NAM/DI fixtures absent")
class CabDecisionAgreementTest(unittest.TestCase):
    """Task 11 item 2: one resolved cabinet decision per conversion, shared by
    the planner, the composition and the report -- no second classification."""

    def _run(self, d, extra=(), payload_obj=None, nam=None):
        argv = ["--nam", str(nam or NAM), "--di", str(DI),
                "--out", str(Path(d) / "rig.krig"), "--work", str(Path(d) / "work")]
        if payload_obj is not None:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps(payload_obj))
            argv += ["--record-json", str(rec)]
        argv += list(extra)
        buf = io.StringIO()
        seen: list[tuple] = []
        real = decisions.decide_cabinet

        def spy(*a, **k):
            seen.append((a, k))
            return real(*a, **k)

        with mock.patch.object(decisions, "decide_cabinet", side_effect=spy), \
             contextlib.redirect_stdout(buf):
            rc = nk.main(argv)
        rep = json.loads(Path(str(Path(d) / "rig.krig") + ".json").read_text()) \
            if Path(str(Path(d) / "rig.krig") + ".json").is_file() else None
        return rc, buf.getvalue(), rep, seen

    def test_auto_classifies_once_and_planner_report_agree(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, rep, seen = self._run(d)
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(seen), 1, "one classification per conversion")
            op_cab = rep["operating_point"]["cab"]
            self.assertEqual(op_cab["chosen"], rep["cab"]["mode"])
            self.assertIsNotNone(op_cab["measured_class"],
                                 "the planner must use the actual HF observation")

    def test_a_di_source_agrees_between_planner_and_report(self):
        fortin = Path(__file__).resolve().parents[1] / "fixtures" \
            / "01__fortin-cali-di-10.nam"
        if not fortin.is_file():
            self.skipTest("fortin fixture absent")
        with tempfile.TemporaryDirectory() as d:
            rc, text, rep, seen = self._run(d, nam=fortin)
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(seen), 1)
            # a cab-out source resolves off and the report shows the same path
            op_cab = rep["operating_point"]["cab"]
            self.assertEqual(op_cab["effective"], "off")
            self.assertIsNone(rep.get("cab"), "a Direct-Amp rig carries no cab block")

    def test_forced_off_and_flat_agree(self):
        for mode in ("off", "flat"):
            with tempfile.TemporaryDirectory() as d:
                rc, text, rep, seen = self._run(d, extra=["--cab", mode])
                self.assertEqual(rc, 0, text)
                self.assertEqual(len(seen), 1)
                op_cab = rep["operating_point"]["cab"]
                self.assertEqual(op_cab["effective"], mode)
                cab_block = rep.get("cab")
                if mode == "off":
                    self.assertIsNone(cab_block,
                                      "a Direct-Amp rig carries no cab block")
                else:
                    self.assertEqual((cab_block or {}).get("mode"), mode)

    def test_an_explicit_preset_agrees_with_the_report(self):
        asset = Path(__file__).resolve().parents[1] / "fixtures" / "cabs" \
            / calibration.DEFAULT_CAB_ASSET
        if not asset.is_file():
            self.skipTest("default cabinet asset absent")
        with tempfile.TemporaryDirectory() as d:
            rc, text, rep, seen = self._run(d, extra=["--cab", "on",
                                                      "--cab-preset", str(asset)])
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(seen), 1)
            op_cab = rep["operating_point"]["cab"]
            self.assertEqual(op_cab["effective"], "on")
            self.assertEqual(rep["cab"]["mode"], "on")
            self.assertIn(calibration.DEFAULT_CAB_ASSET, json.dumps(rep["cab"]))

    def test_a_missing_asset_falls_back_and_says_so_once(self):
        with tempfile.TemporaryDirectory() as d:
            empty = Path(d) / "empty-assets"
            empty.mkdir()
            rc, text, rep, seen = self._run(d, extra=["--cab", "auto",
                                                      "--asset-root", str(empty)])
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(seen), 1)
            self.assertIn("the calibrated preset is not available", text)
            op_cab = rep["operating_point"]["cab"]
            self.assertEqual(op_cab["effective"], "off")
            self.assertIsNone(rep.get("cab"), "a Direct-Amp rig carries no cab block")

    def test_a_supplied_record_classifies_once_without_acquisition(self):
        base = calibration.load_table(TABLE, 44100)["reference_record_db"]
        with tempfile.TemporaryDirectory() as d:
            rc, text, rep, seen = self._run(d, payload_obj={"record_db": list(base)})
            self.assertEqual(rc, 0, text)
            self.assertEqual(len(seen), 1)
            self.assertTrue(seen[0][1].get("record_supplied"))
            self.assertEqual(rep["record"]["source"], "supplied")
            self.assertEqual(rep["operating_point"]["cab"]["effective"], "off")


class WorkCacheManifestTest(unittest.TestCase):
    """The render work-dir cache is keyed by file name, so it must prove it was warmed for
    **these** inputs: `renders.json` carries the digests, and a missing or stale manifest
    re-renders instead of trusting whatever files are sitting in the directory."""

    CACHE_FILES = ("di_44100.wav", "nam_44100.wav", "probe_m30.wav",
                   "probe_44100.wav", "nam_probe_44100.wav")

    def _inputs(self, d):
        nam, di, probe = (Path(d) / n for n in ("m.nam", "d.wav", "p.wav"))
        for f in (nam, di, probe):
            f.write_bytes(b"input" * 512)
        return nam, di, probe

    def _seed(self, work):
        work.mkdir(parents=True, exist_ok=True)
        for name in self.CACHE_FILES:
            (work / name).write_bytes(b"0" * 2048)

    def test_manifest_written_and_warm_hit_requires_matching_digests(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = self._inputs(d)
            work = Path(d) / "w"
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest), \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                cold = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", cold)
            man = json.loads((work / "renders.json").read_text())
            self.assertEqual(man["schema"], "nam2krig-work/2")
            self.assertIn("renderer", man,
                          "the manifest carries the renderer content digest")
            self.assertEqual(man["di"], hashlib.sha256(di.read_bytes()).hexdigest())
            self._seed(work)
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                warm = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertTrue(warm.get("cached"))
            run.assert_not_called()

    def test_missing_or_stale_manifest_re_renders(self):
        with tempfile.TemporaryDirectory() as d:
            nam, di, probe = self._inputs(d)
            work = Path(d) / "w"
            self._seed(work)
            # no manifest at all (the old behaviour trusted the files): must re-render
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                r = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", r)
            run.assert_called()
            # a manifest for a *different* DI: must re-render even with the files present
            man = {"schema": "nam2krig-work/1",
                   "nam": hashlib.sha256(nam.read_bytes()).hexdigest(),
                   "di": "f" * 64,
                   "probe": hashlib.sha256(probe.read_bytes()).hexdigest(),
                   "rate": 44100, "nam_rate": 44100}
            (work / "renders.json").write_text(json.dumps(man))
            self._seed(work)
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest) as run2, \
                    mock.patch.object(m, "rd", return_value=np.full(44100, 0.1)):
                r2 = converter.render_nam(nam, di, probe, 44100, 44100, work)
            self.assertNotIn("cached", r2)
            run2.assert_called()


@unittest.skipUnless(NAM.is_file() and CONTAINER.is_file() and TABLE.is_file(),
                     "the NAM, container or characterisation table is absent")
class EdgeCaseRobustnessTest(unittest.TestCase):
    """Optional measurement data must degrade to a printed 'n/a', never a crash — and a
    level shift must never ship uncompensated."""

    def _mocked_main(self, d, table, extra=(), h3_side_effect=None):
        out = Path(d) / "x.krig"
        buf = io.StringIO()
        patches = [
            mock.patch.object(m, "rd", return_value=np.zeros(10 * 44100 + 1)),
            mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav",
                                                              "nam_native": Path(d) / "n2.wav",
                                                              "probe_out": Path(d) / "p.wav"}),
            mock.patch.object(converter, "measure_nam", return_value=[0.0] * 256),
            mock.patch.object(converter, "measure_nam_power", return_value=[0.0] + [30.0] * 255),
            mock.patch.object(nsc, "check", return_value=dict(OK_RAIL)),
            mock.patch.object(converter, "nam_metrics",
                              return_value={"ss_gain_db": -9.2, "crest": 5.83,
                                            "decay_2_8k_dbs": -87.5, "decay_n": 5, "frames": 1}),
        ]
        patches.append(
            mock.patch.object(converter, "measure_h3_target",
                              **({"side_effect": h3_side_effect} if h3_side_effect
                                 else {"return_value": {"h3_dbc": -25.0}})))
        for pt in patches:
            pt.start()
        try:
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(out), "--table", str(table),
                              "--cab", "off", *extra])
        finally:
            for pt in reversed(patches):
                pt.stop()
        return rc, buf.getvalue(), out

    def test_table_without_class_gate_still_converts(self):
        table = json.loads(TABLE.read_text())
        # `load_table` resolves the law per `--ds` (`gain_law_ds`), so the gate has to be removed
        # from the block this run will actually select -- stripping the base block alone leaves the
        # default rung's gate in place and the test stops testing what it says.
        for block in [table.get("gain_law") or {}] + list((table.get("gain_law_ds") or {}).values()):
            block.pop("class_gate", None)
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "t.json"; tp.write_text(json.dumps(table))
            rc, text, out = self._mocked_main(d, tp, ["--gain", "h3"])
            self.assertEqual(rc, 0, text)
            self.assertIn("playing-level H3 unavailable", text)
            self.assertTrue(out.is_file())

    def test_unmeasurable_playing_h3_does_not_crash_the_report(self):
        with tempfile.TemporaryDirectory() as d:
            rc, text, out = self._mocked_main(
                d, TABLE, ["--gain", "h3"],
                h3_side_effect=[{"h3_dbc": -25.0}, {"h3_dbc": None}])
            self.assertEqual(rc, 0, text)
            self.assertIn("playing-level H3 unavailable", text)
            prov = Path(d, "x.krig.provenance.txt").read_text()
            seg = prov[prov.index("gain=h3"):][:400] if "gain=h3" in prov else ""
            self.assertNotIn("h3_playing=", seg)     # the guarded notes omit what is None
            self.assertNotIn("rail_margin=", seg)
            self.assertTrue(out.is_file())

    def test_record_fit_refuses_without_a_volume_field(self):
        table = json.loads(TABLE.read_text())
        for cell in table["cells"]:
            cell["param_units"] = {}
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d) / "t.json"; tp.write_text(json.dumps(table))
            rc, text, out = self._mocked_main(d, tp, ["--gain", "flat", "--cell", "high"])
            self.assertEqual(rc, 2, text)
            self.assertIn("no writable Volume field", text)
            self.assertFalse(out.is_file())



class RendererOverrideTest(unittest.TestCase):
    """`--nam-core` is a requested value that reaches every render explicitly.

    Task 03 replaced the sticky module-global override with an explicit
    parameter: `_run` resolves the renderer once and passes it to the render
    helpers, the rail check (`nam_source_check`) and the preflight. Nothing is
    written back to a global, so consecutive runs in one process each see their
    own defaults.
    """

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_nam_core_override_is_honoured_and_never_sticks(self):
        saved = (nk.NAM_CORE, nsc.NAM_CORE)
        try:
            with tempfile.TemporaryDirectory() as d:
                core = Path(d) / "render"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc = nk.main(["--nam", str(NAM), "--gain", "flat", "--cell", "high",
                                  "--out", str(Path(d) / "x.krig"), "--nam-core", str(core)])
                # `main` turns a Refusal into status 2 (it is the CLI wrapper)
                self.assertEqual(rc, 2, buf.getvalue())
                self.assertIn("NAM core render binary not found", buf.getvalue())
                # the refusal names the *requested* renderer, not the default one
                self.assertIn(str(core), buf.getvalue())
            # neither module global was touched: a second run in this process
            # sees its own (repository) default
            self.assertEqual(nk.NAM_CORE, saved[0])
            self.assertEqual(nsc.NAM_CORE, saved[1])
        finally:
            nk.NAM_CORE, nsc.NAM_CORE = saved

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_override_reaches_the_rail_check_as_a_parameter(self):
        """The rail check receives the resolved renderer as an argument."""
        sentinel = RuntimeError("stop-here")
        with tempfile.TemporaryDirectory() as d:
            core = Path(d) / "render"
            core.write_bytes(b"#!/bin/sh\nexit 0\n")  # preflight only checks existence
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), \
                    mock.patch.object(converter, "render_nam", return_value={"nam_out": Path(d) / "n.wav"}), \
                    mock.patch.object(nsc, "check", side_effect=sentinel) as spy:
                with self.assertRaises(RuntimeError):
                    nk.main(["--nam", str(NAM), "--cab", "off", "--gain", "flat",
                             "--cell", "high", "--out", str(Path(d) / "x.krig"),
                             "--nam-core", str(core)])
        self.assertTrue(spy.called)
        self.assertEqual(spy.call_args.kwargs.get("nam_core"), core)


class RequestStateTest(unittest.TestCase):
    """Task 03: parsing is separated from per-run state.

    `parse_request` yields a frozen typed request; `_run` derives effective
    settings without mutating it; consecutive `main()` calls in one process
    each see their own defaults (no sticky module-global overrides).
    """

    def test_parse_request_is_frozen_and_keeps_omitted_values(self):
        with tempfile.TemporaryDirectory() as d:
            req = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                    "--out", str(Path(d) / "a.krig")])
        self.assertIsNone(req.instrument)      # a custom container may supply it later
        self.assertIsNone(req.container)
        self.assertIsNone(req.nam_core)        # None means: the repository default
        self.assertIsNone(req.report_json)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            req.cab = "off"                    # frozen: effective settings are never
                                                # written back onto the request

    def test_equals_style_and_spaced_forms_parse_identically(self):
        base = ["--nam", "a.nam", "--out", "a.krig", "--gain", "flat", "--ds", "12288"]
        spaced = nk.parse_request(base)
        equals = nk.parse_request(["--nam=a.nam", "--out=a.krig", "--gain=flat",
                                   "--ds=12288"])
        self.assertEqual(spaced, equals)

    def test_resolve_paths_derives_once_and_honours_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            req = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                    "--out", str(Path(d) / "a.krig")])
            paths = nk.resolve_paths(req)
            self.assertEqual(paths.out, Path(d) / "a.krig")
            self.assertEqual(paths.report_json, Path(d) / "a.krig.json")
            self.assertEqual(paths.provenance, Path(d) / "a.krig.provenance.txt")
            self.assertEqual(paths.work, Path(d) / "a_work")
            self.assertTrue(paths.build.name.startswith(".a.krig."))

            req2 = nk.parse_request(["--nam", str(Path(d) / "a.nam"),
                                     "--out", str(Path(d) / "a.krig"),
                                     "--json", str(Path(d) / "report.json"),
                                     "--work", str(Path(d) / "w")])
            paths2 = nk.resolve_paths(req2)
            self.assertEqual(paths2.report_json, Path(d) / "report.json")
            self.assertEqual(paths2.work, Path(d) / "w")

    @unittest.skipUnless(nk.NAM_CORE.is_file(), "the NAM core renderer is absent")
    def test_consecutive_calls_do_not_leak_an_override(self):
        # Call 1 overrides the renderer with a missing path and fails cleanly.
        # Call 2 (same process, no override) must see its own defaults: the
        # render preflight passes and the run stops at the dummy NAM instead.
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"; di.write_bytes(b"x" * 16)
            con = Path(d) / "c.kipr"; con.write_bytes(b"x" * 16)
            probe = Path(d) / "p.wav"; probe.write_bytes(b"x" * 16)

            def run(*extra):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), mock.patch("shutil.which",
                                                                 return_value="/fake/ffmpeg"):
                    rc = nk.main(["--nam", str(Path(d) / "x.nam"),
                                  "--out", str(Path(d) / "x.krig"),
                                  "--di", str(di), "--container", str(con),
                                  "--probe", str(probe), *extra])
                return rc, buf.getvalue()

            rc1, text1 = run("--nam-core", str(Path(d) / "missing_render"))
            self.assertEqual(rc1, 2)
            self.assertIn("NAM core render binary not found", text1)

            rc2, text2 = run()
            self.assertEqual(rc2, 2)
            self.assertIn("NAM not found", text2)
            self.assertNotIn("render binary not found", text2)

    @unittest.skipUnless(NAM.is_file() and TABLE.is_file(), "fixtures absent")
    def test_custom_report_path_lands_where_asked(self):
        if not (DI.is_file() and PROBE.is_file()):
            self.skipTest("DI/probe absent")
        with tempfile.TemporaryDirectory() as d:
            rec = Path(d) / "rec.json"
            rec.write_text(json.dumps(
                {"record_db": calibration.load_table(TABLE, 44100)["reference_record_db"]}))
            out = Path(d) / "rig.krig"
            custom = Path(d) / "nested" / "report.json"
            custom.parent.mkdir()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(out),
                              "--di", str(DI), "--record-json", str(rec),
                              "--json", str(custom)])
            self.assertEqual(rc, 0, buf.getvalue()[-500:])
            self.assertTrue(custom.is_file())
            report = json.loads(custom.read_text())
            self.assertEqual(report["output"]["path"], str(out))
            self.assertTrue(out.is_file())
            # the default sibling name was not used
            self.assertFalse((Path(d) / "rig.krig.json").exists())


class CabAssetFallbackTest(unittest.TestCase):
    """`--cab auto` must not refuse when the calibrated asset is not on disk."""

    def test_missing_asset_reports_no_default(self):
        table = json.loads(TABLE.read_text())
        for row in table.get("cabs") or []:
            row["asset"] = dict(row.get("asset") or {},
                                path="fixtures/cabs/definitely-not-here.kpreset")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            p.write_text(json.dumps(table))
            self.assertIsNone(calibration.default_cab_preset(p, 16383))

    def test_present_asset_resolves(self):
        preset = ROOT / "fixtures/cabs" / calibration.DEFAULT_CAB_ASSET
        if not preset.is_file():
            self.skipTest("cab asset absent")
        got = calibration.default_cab_preset(TABLE, 16383)
        self.assertIsNotNone(got)
        self.assertEqual(got.resolve(), preset.resolve())

    def test_cab_on_builds_do_not_advise(self):
        far = {"schema": "far-score/1", "score": 0.91, "cut": 0.70,
               "far_advised": True, "refine_advised": True}
        got = converter.suppress_far_advice(far)
        self.assertFalse(got["far_advised"])       # the flag the output reads
        self.assertFalse(got["refine_advised"])
        self.assertTrue(got["cab_on_uncalibrated"])
        self.assertEqual(got["score"], 0.91)       # reported, only the advice is suppressed



class GainLawRungTest(unittest.TestCase):
    """The high-cell law exists at two rungs; the refusal must say which, not just one."""

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_gain_h3_names_the_compiled_rungs(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(Path(d) / "x.krig"),
                              "--ds", "12288", "--gain", "h3", "--cab", "off"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertIn("16383, 14336", buf.getvalue())
            self.assertIn("fixed base Gain", buf.getvalue())


class OutputPathTest(unittest.TestCase):
    """Output paths must be distinct from each other and from inputs."""

    def test_report_cannot_overwrite_rig_or_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "amp.krig"
            prov = Path(d) / "amp.krig.provenance.txt"
            prov.write_text("keep")
            link = Path(d) / "alias.json"
            link.symlink_to(out)  # Also check aliases before the target exists.
            hard = Path(d) / "hard.json"
            hard.hardlink_to(prov)
            for report in (out, prov, link, hard):
                with self.subTest(report=report):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = nk.main(["--nam", str(NAM), "--out", str(out),
                                      "--json", str(report)])
                    self.assertEqual(rc, 2, buf.getvalue())
                    self.assertIn("Choose separate output paths", buf.getvalue())
                    self.assertFalse(out.exists())
                    self.assertEqual(prov.read_text(), "keep")

    def test_refusal_leaves_an_existing_output_alone(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "keep.krig"
            out.write_text("sentinel")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(Path(d) / "x.nam"), "--out", str(out),
                              "--di", str(Path(d) / "nope.wav"), "--gain", "flat",
                              "--cell", "high"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertEqual(out.read_text(), "sentinel")

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_out_must_not_be_the_nam(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main(["--nam", str(NAM), "--out", str(NAM), "--cab", "off"])
        self.assertEqual(rc, 2, buf.getvalue())
        self.assertIn("would overwrite an input", buf.getvalue())
        self.assertIn("--nam", buf.getvalue())

    @unittest.skipUnless(NAM.is_file(), "NAM fixture absent")
    def test_out_must_not_be_the_di(self):
        with tempfile.TemporaryDirectory() as d:
            di = Path(d) / "di.wav"
            di.write_bytes(b"not really a wav")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = nk.main(["--nam", str(NAM), "--out", str(di), "--di", str(di),
                              "--cab", "off"])
            self.assertEqual(rc, 2, buf.getvalue())
            self.assertIn("--di", buf.getvalue())
            self.assertEqual(di.read_bytes(), b"not really a wav")

    def test_out_must_not_be_the_table(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main(["--nam", str(NAM), "--out", str(TABLE), "--cab", "off"])
        self.assertEqual(rc, 2, buf.getvalue())
        self.assertIn("--table", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

class FloorClampTest(unittest.TestCase):
    """A source *cleaner* than the compiled grid clamps to the floor instead of the hot base cell.

    Measured 2026-12-12 on a clean bass NAM: its playing-level H3 sits 0.18 dB below the clean
    cell's floor while the old fallback (`Gain` 12000) is 71 dB hotter — a 21 dB metric difference.
    The rail side keeps its validated fallback, so only `target < floor` clamps; an explicit
    `--gain h3` still refuses. No fixtures: the law and cell here are synthetic.
    """

    LAW = {
        "rows": [
            {"gain": 0, "A_mean_db": -67.0, "spread_db": 4.0, "fr_cost_db": {}},
            {"gain": 2000, "A_mean_db": -64.0, "spread_db": 2.0, "fr_cost_db": {}},
            {"gain": 4000, "A_mean_db": -56.0, "spread_db": 2.0, "fr_cost_db": {}},
            {"gain": 8000, "A_mean_db": -44.0, "spread_db": 2.0, "fr_cost_db": {}},
            {"gain": 16000, "A_mean_db": -9.0, "spread_db": 3.0, "fr_cost_db": {}},
        ],
        "shipped": {"gain_min": 4000, "gain_max": 16000},
        "ambiguous_a_band": [-55.0, -50.0],
        "monotone_segments": [[0, 2000, 4000, 8000, 16000]],
    }

    def test_below_the_floor_clamps_to_the_shipped_floor(self):
        got = decisions.gain_from_h3(self.LAW, -100.0, 0.0, clamp_out_of_range=True)
        self.assertEqual(got["clamped_at"], "min")
        self.assertEqual(got["gain"], 4000)
        self.assertLess(got["shortfall_dbc"], 0.0)

    def test_above_the_rail_still_refuses(self):
        with self.assertRaises(decisions.DecisionsError):
            decisions.gain_from_h3(self.LAW, 10.0, 0.0, clamp_out_of_range=True)

    def test_explicit_gain_still_refuses_below_the_floor(self):
        with self.assertRaises(decisions.DecisionsError):
            decisions.gain_from_h3(self.LAW, -100.0, 0.0)        # clamp_out_of_range defaults False

    def test_in_range_is_untouched_by_the_flag(self):
        plain = decisions.gain_from_h3(self.LAW, -44.0, 0.0)
        clamped = decisions.gain_from_h3(self.LAW, -44.0, 0.0, clamp_out_of_range=True)
        self.assertEqual(plain, clamped)

    def test_the_clean_cell_clamps_at_its_floor_and_says_how_far(self):
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -80.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -60.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 8000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        got = decisions.choose_gain_play(cell, [0.0] * 256, -80.5, 44100)
        self.assertEqual(got["gain"], 2000)
        self.assertEqual(got["clamped_at"], "min")
        self.assertAlmostEqual(got["below_floor_dbc"], -0.5, places=3)

    def test_the_clean_cell_gain_is_continuous_between_rows(self):
        # Rows 2000/-30 and 4000/-10: target -25 lies between them at Gain 2500. The old
        # nearest-row pick snapped to 2000 (-30) or 4000 (-10), leaving a 5 dB residual and a
        # fixed step. The solver now returns the in-between integer Gain and ~0 residual.
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -30.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -10.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 4000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        got = decisions.choose_gain_play(cell, [10.0] * 256, -25.0, 44100)
        self.assertEqual(got["gain"], 2500)
        self.assertIsNone(got["clamped_at"])
        self.assertAlmostEqual(got["residual_dbc"], 0.0, places=2)
        self.assertEqual(got["p_flat_row"]["between"], [2000, 4000])
        self.assertAlmostEqual(got["p_flat_row"]["t"], 0.25, places=3)

    def test_the_clean_cell_carries_the_cab_contribution(self):
        # Explicit `--cell clean` used to omit cab_add at its call site, so cab-on builds wrote
        # the cab-off p_flat and applied the cabinet curve twice (the pack caught c9557d4f).
        cell = {
            "rows": [{"gain": 2000, "A_30_dbc": -30.0, "p_flat_db": [0.0] * 256},
                     {"gain": 4000, "A_30_dbc": -10.0, "p_flat_db": [0.0] * 256}],
            "gain_min": 2000, "gain_max": 4000,
            "h3_playing_floor_dbc": -80.0, "level_dbfs": -30.0,
            "level_offset_db": 0.0, "shelf_db": 0.0,
        }
        cab_add = [0.0] + [1.5] * 255
        got = decisions.choose_gain_play(cell, [10.0] * 256, -25.0, 44100, cab_add=cab_add)
        self.assertEqual(got["gain"], 2500)
        self.assertAlmostEqual(got["p_flat_db"][1], 1.5, places=3)


class CompressionGainTest(unittest.TestCase):
    """`--gain compression`: one logistic curve over the 220 Hz swell compression knee."""

    def test_gain_from_compression_is_monotone_and_handles_no_knee(self):
        self.assertEqual(decisions.gain_from_compression(None), decisions.gain_from_compression(0.0))
        g_late = decisions.gain_from_compression(-14.0)
        g_mid = decisions.gain_from_compression(-40.0)
        g_early = decisions.gain_from_compression(-70.0)
        self.assertLess(decisions.gain_from_compression(0.0), g_late)
        self.assertLess(g_late, g_mid)
        self.assertLess(g_mid, g_early)
        # the krig-sweep refit's cross-checked values (linear rule over the compression knee)
        self.assertEqual(decisions.gain_from_compression(-14.02), 3253)
        self.assertEqual(decisions.gain_from_compression(-44.78), 8776)

    def test_measure_swell_knee_tracks_a_synthetic_compressor(self):
        rate = 8000
        levels = [-100.0 + 2.0 * k for k in range(48)]
        t = np.arange(int(round(0.3 * rate * len(levels)))) / rate
        # phase is arbitrary here; per-step amplitude is all the measurement reads
        x = np.zeros_like(t)
        for k, lvl in enumerate(levels):
            out_db = lvl + 10.0 if lvl <= -40.0 else -30.0 + 0.2 * (lvl + 40.0)
            a = 10.0 ** (out_db / 20.0)
            i0 = int(round(k * 0.3 * rate)); i1 = i0 + int(round(0.3 * rate))
            x[i0:i1] = a * np.sin(2 * np.pi * measurements.SWELL_HZ * t[i0:i1])
        with tempfile.TemporaryDirectory() as d:
            nam = Path(d) / "x.nam"
            nam.write_bytes(b"dummy")
            with mock.patch.object(measurements, "run", side_effect=_fake_run_writes_dest), mock.patch.object(measurements, "read_wav", return_value=x):
                got = converter.measure_swell_knee(nam, rate, Path(d) / "w")
        self.assertAlmostEqual(got["small_signal_gain_db"], 10.0, places=1)
        self.assertIsNotNone(got["knee_dbfs"])
        self.assertGreater(got["knee_dbfs"], -41.0)
        self.assertLess(got["knee_dbfs"], -36.0)

    def test_compression_cell_switch_rule(self):
        def _compression_switch(cell, cell_mode, gain, cc, knee, comp30):
            sw = decisions.compression_cell_switch(cell, cell_mode, gain, cc,
                                                   knee, comp30)
            return sw.new_cell, sw.why

        cc = {"gain_max": 8000}
        # no clamp -> stays clean
        self.assertEqual(_compression_switch("clean", "auto", 6000, cc, -50.0, 20.0),
                         ("clean", None))
        # clamped clean, ordinary knee -> switches to high
        cell, why = _compression_switch("clean", "auto", 10311, cc, -53.0, 24.0)
        self.assertEqual(cell, "high")
        # extreme-knee snapshot family (knee < -80 and comp@-30 <= 25) stays clean
        self.assertEqual(_compression_switch("clean", "auto", 16590, cc, -88.0, 15.0),
                         ("clean", None))
        self.assertEqual(_compression_switch("clean", "auto", 16590, cc, -88.0, 25.0),
                         ("clean", None))
        # extreme knee but hard compression at -30 -> switches to high
        self.assertEqual(_compression_switch("clean", "auto", 15180, cc, -88.0, 26.0)[0],
                         "high")
        # explicit --cell clean never switches
        self.assertEqual(_compression_switch("clean", "clean", 16590, cc, -50.0, 15.0),
                         ("clean", None))

    def test_clean_cell_composition_clamps_and_reports(self):
        cc = {"rows": [{"gain": 2000, "p_flat_db": [0.0] * 256},
                       {"gain": 8000, "p_flat_db": [0.0] * 256}],
              "gain_min": 2000, "gain_max": 8000, "level_offset_db": 0.0, "shelf_db": 0.0}
        got = converter.compose_cell_gain([0.0] * 256, {"ds": 14336}, "clean", cc, 9055)
        self.assertEqual(got["gain"], 8000)
        self.assertEqual(got["clamped_at"], "max")


class HotRowDriveErrorTest(unittest.TestCase):
    """`--hot-clean`'s fixed row is fitted only when its operating point is far from the source.

    The row is `Gain` 12000 at `DS` 12288, which delivers ~-9.1 dBc at the playing level; when that is
    more than `HOT_DRIVE_ERR_DB` from the source's H3 (either way) the switch rebuilds on the fitted
    clean cell (`--clean-ds 12288`) instead. Measured 2026-12-13: the six ear-rated (all 9) cases sit
    8.7-14.9 dB out; the builds that the hot row already served sit near the median (+2.2).
    """

    TABLE = {"hot_row": {"fixed_gain": 12000,
                         "rows": [{"gain": 10000, "A_30_dbc": -20.0},
                                  {"gain": 12000, "A_30_dbc": -9.12},
                                  {"gain": 16000, "A_30_dbc": -9.0}]}}

    def test_it_reads_the_nearest_fixed_gain_row(self):
        self.assertAlmostEqual(converter.hot_row_drive_error(self.TABLE, -23.37), 14.25, places=2)
        self.assertAlmostEqual(converter.hot_row_drive_error(self.TABLE, -7.0), -2.12, places=2)

    def test_it_is_none_without_the_data_or_a_source_h3(self):
        self.assertIsNone(converter.hot_row_drive_error({}, -20.0))
        self.assertIsNone(converter.hot_row_drive_error({"hot_row": None}, -20.0))
        self.assertIsNone(converter.hot_row_drive_error(self.TABLE, None))

    def test_the_threshold_is_the_documented_one(self):
        self.assertEqual(converter.HOT_DRIVE_ERR_DB, 8.0)


@unittest.skipUnless(NAM.is_file() and DI.is_file() and CONTAINER.is_file()
                     and TABLE.is_file() and nk.NAM_CORE.is_file(),
                     "fixtures/renderer absent")
class SyntheticCabinetCliTest(unittest.TestCase):
    """The shipped synthetic assets work on the patched converter itself."""

    FLAT_SHA = "551fa96ea2158b376b670971c399af11a0fefb1d7c91098f4fd1bbbb24737496"

    def _run(self, d, extra, table=None, sub="run"):
        d = Path(d)
        base = d / sub
        base.mkdir(parents=True, exist_ok=True)
        out = base / "rig.krig"
        argv = ["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                "--work", str(base / "work")]
        if table is not None:
            argv += ["--table", str(table)]
        argv += list(extra)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main(argv)
        rep_path = Path(str(out) + ".json")
        report = json.loads(rep_path.read_text()) if rep_path.is_file() else None
        return rc, buf.getvalue(), out, report

    def test_cab_flat_uses_generated_flat_control_and_banks(self):
        from nam2krig.krig_events import parse_krig_events
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, rep = self._run(d, ["--cab", "flat", "--ds", "14336"])
            self.assertEqual(rc, 0, text)
            self.assertTrue(out.is_file())
            cab = rep["cab"]
            self.assertEqual(cab["mode"], "flat")
            self.assertEqual(cab["asset"]["name"], "synthetic-flat-control.kpreset")
            self.assertEqual(cab["asset"]["sha256"], self.FLAT_SHA)
            self.assertEqual((rep.get("verify") or {}).get("structure_valid"), True)
            _, banks = parse_krig_events(str(out))
            asset = ROOT / "fixtures" / "cabs" / "synthetic-flat-control.kpreset"
            blocks = br.asset_banks(asset)
            self.assertEqual(banks[0x31], blocks[0x31])
            self.assertEqual(banks[0x41], blocks[0x41])

    def test_record_fit_success_and_missing_fine_response_refusal(self):
        preset = ROOT / "fixtures" / "cabs" / calibration.DEFAULT_CAB_ASSET
        with tempfile.TemporaryDirectory() as d:
            rc, text, out, rep = self._run(
                d, ["--cab", "on", "--cab-preset", str(preset), "--record-fit"],
                sub="ok")
            self.assertEqual(rc, 0, text)
            self.assertTrue((rep.get("record_fine") or {}).get("applied"),
                            rep.get("record_fine"))
            self.assertTrue(out.is_file())
            table = json.loads(TABLE.read_text())
            table.pop("cab_response_fine_db", None)
            p = Path(d) / "no_fine.json"
            p.write_text(json.dumps(table))
            rc2, text2, out2, rep2 = self._run(
                d, ["--cab", "on", "--cab-preset", str(preset), "--record-fit"],
                table=p, sub="refused")
            self.assertEqual(rc2, 2, text2)
            self.assertIn("needs an explicit 95-band fine response", text2)
            self.assertIn("synthetic-generic-4x12-v1.kpreset", text2)
            self.assertIn("--ds 14336", text2)
            self.assertFalse(out2.exists())
