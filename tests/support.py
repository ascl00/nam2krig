"""Shared fixtures and helpers for the test suite (not a test module).

Split out of the former tests/test_nam_to_krig.py monolith (item 13): the fixture
paths, the `nam_to_krig` CLI loader and the synthetic table-row builders every
focused test file needs. pytest never collects this module (no ``test_`` prefix).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest

from pathlib import Path

from nam2krig.kemper import banks as br

ROOT = Path(__file__).resolve().parents[1]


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
PROBE = ROOT / "src/nam2krig/calibration/assets/probe.wav"
CONTAINER = ROOT / "fixtures/reference.rig"
TABLE = ROOT / "src/nam2krig/calibration/assets/table.json"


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


def _fake_run_writes_dest(cmd):
    """Seam fake that behaves like a real binary: publish a file at the
    destination the command was given (the last argv element)."""
    Path(str(cmd[-1])).write_bytes(b"0" * 2048)


def rep_source(out: Path) -> str:
    return json.loads(Path(str(out) + ".json").read_text())["record"]["source"]


OK_RAIL = {"railed": False, "delta_db": -1.42, "slope_db_per_db": 0.236,
           "drop_db": 6.0, "level_db": -20.0, "threshold_db": 1.0}


RAILED = {"railed": True, "delta_db": -0.85, "slope_db_per_db": 0.142,
          "drop_db": 6.0, "level_db": -20.0, "threshold_db": 1.0}


CAB_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"


FLAT_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-flat-control.kpreset"
