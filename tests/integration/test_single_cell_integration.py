"""Task 93E integration tests: private single-cell pipeline, CLI/API, publication.

The tests build a small synthetic NAM JSON and use the real reference DI/probe
fixtures when available (the DI is a private fixture, so fixture-dependent tests
skip cleanly when it is absent, matching the rest of the suite).  No native NAM
core, ffmpeg, research tree or KRIG renderer is required: acquisition is
injected through ``PipelineServices`` while request validation, identities,
stage contracts, composition, verification, warnings, refusals and atomic
publication run the production code.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from nam2krig import contracts as a
from nam2krig import dense_asset_v2 as v2
from nam2krig import dense_measurement as dm
from nam2krig import dense_selector as ds
from nam2krig import io_utils
from nam2krig import single_cell_cli as cli
from nam2krig import single_cell_pipeline as pipe
from nam2krig.conversion import loader as pl
from nam2krig.conversion.contracts import RigAssets
from nam2krig.dense_types import KNEE_BINS
from nam2krig.krig_events import parse_krig_events
from nam2krig.measure.source import observations_from_records
from nam2krig.request import Request
from nam2krig.warning_policy import (
    classify_warnings,
    warning_context_from_trace,
)

ROOT = Path(__file__).resolve().parents[2]
DI = ROOT / "fixtures" / "di441.wav"
PROBE = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "probe.wav"
TABLE = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "table.json"
V2_ASSET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json"
C80_PRESET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "synthetic-generic-4x12-v1.kpreset"
FLAT_PRESET = ROOT / "fixtures" / "cabs" / "synthetic-flat-control.kpreset"

_CAL = None


def _calibration():
    global _CAL
    if _CAL is None:
        _CAL = v2.load_dense_v2(V2_ASSET)
    return _CAL


class SyntheticHarness:
    """Temporary request tree with real file identities and injected acquisition."""

    def __init__(self, root: Path, *, metadata=None, di_path=None):
        self.root = root
        self.nam = root / "synth.nam"
        self.di = root / "di.wav"
        self.probe = root / "probe.wav"
        self.core = root / "render"
        self.work = root / "work"
        meta = {
            "name": "Synthetic Amp",
            "modeled_by": "unit-test",
            "gear_type": "amp_cab",
            "gear_make": "Synthetic",
            "gear_model": "Synthetic",
            "gain": 0.8,
            "date": {"year": 2026, "month": 1, "day": 2,
                     "hour": 3, "minute": 4, "second": 5},
        }
        if metadata is not None:
            meta.update(metadata)
        self.metadata = meta
        nam_doc = {
            "version": "0.7.0",
            "architecture": "SyntheticTest",
            "sample_rate": 48000,
            "config": {},
            "weights": [0.0],
            "metadata": meta,
        }
        self.nam.write_text(json.dumps(nam_doc, sort_keys=True), encoding="utf-8")
        if not (DI if di_path is None else di_path).is_file() or not PROBE.is_file():
            raise unittest.SkipTest("reference DI/probe fixtures absent")
        shutil.copyfile(DI if di_path is None else di_path, self.di)
        shutil.copyfile(PROBE, self.probe)
        self.core.write_bytes(b"#!/bin/sh\n# synthetic renderer identity double\n")
        self.core.chmod(0o755)
        self.nam_sha = hashlib.sha256(self.nam.read_bytes()).hexdigest()
        self.di_sha = hashlib.sha256(self.di.read_bytes()).hexdigest()
        self.probe_sha = hashlib.sha256(self.probe.read_bytes()).hexdigest()
        self.core_sha = hashlib.sha256(self.core.read_bytes()).hexdigest()

    def request(self, *, out_name: str = "out.krig", **overrides) -> Request:
        values = dict(
            nam=self.nam, di=self.di, probe=self.probe, table=TABLE,
            container=None, cab_preset=None, record_json=None, record_eq_json=None,
            out=self.root / out_name, report_json=None, work=self.work,
            nam_core=self.core, asset_root=None, rate=44100, ds=8192,
            cab="auto", drive="flat", cell="auto", gain="auto", fixed_gain=None,
            h3_offset_db=0.0, volume_db=0.0, gate=None, clean_ds=None,
            hot_clean=True, hot_clean_cut=0.7, record_fit=False, fit_record=False,
            force=False, strict_record=False, strict_envelope=False,
            strict_rail=False, verbose=False, instrument=None, no_metadata=False,
        )
        values.update(overrides)
        return Request(**values)

    def records(self, route: str, *,
                knee_values: dict[int, float] | None = None,
                missing: dict[int, tuple[str, str]] | None = None,
                E: int = 6000):
        cal = _calibration()
        if knee_values is not None:
            values = {k: float(knee_values[k]) for k in KNEE_BINS}
        else:
            grid = cal.routes[route].selection_grid
            if E in {k.gain for k in grid.knots}:
                values = {k: float(v) for k, v in
                          zip(KNEE_BINS, next(k for k in grid.knots
                                              if k.gain == E).values_dbfs)}
            else:
                by = {k.gain: k.values_dbfs for k in grid.knots}
                low = max(g for g in by if g < E)
                high = min(g for g in by if g > E)
                w = (E - low) / float(high - low)
                values = {k: float(x) + w * (float(y) - float(x)) for k, x, y in
                          zip(KNEE_BINS, by[low], by[high], strict=True)}
        missing = missing or {}
        out = []
        for k in KNEE_BINS:
            if k in missing:
                status, reason = missing[k]
                out.append({"k": k, "hz": k * 44100.0 / 512.0, "status": status,
                            "knee_dbfs": None, "reason": reason})
            else:
                out.append({"k": k, "hz": k * 44100.0 / 512.0, "status": "ok",
                            "knee_dbfs": values[k], "reason": None})
        return out, values

    def observations(self, route: str, *, missing=None, E: int = 6000,
                     knee_values=None):
        records, values = self.records(route, missing=missing, E=E,
                                       knee_values=knee_values)
        obs = observations_from_records(
            records, source_digest=self.nam_sha, core_digest=self.core_sha,
            protocol_digest=dm.PROTOCOL_SHA256)
        return obs, values

    def services(self, route: str = "C80", *, hf: float = -12.0, railed: bool = False,
                 missing=None, E: int = 6000, target=None,
                 target_raises: BaseException | None = None,
                 render_exc: BaseException | None = None,
                 measure=None, predictor_asset=None):
        cal = _calibration()
        if target is None:
            base_p = v2.predict_base_v2(cal, route, E)
            if base_p.status == "supported" and base_p.values is not None:
                target = [0.0] + [float(v) for v in base_p.values[1:]]
            else:
                target = [0.0] * 256
        if measure is None:
            obs, _values = self.observations(route, missing=missing, E=E)
        else:
            obs = measure

        def render(*args, **kwargs):
            if render_exc is not None:
                raise render_exc
            return {"nam_out": self.root / "fake_nam.wav",
                    "nam_native": self.root / "fake_native.wav",
                    "probe_out": self.root / "fake_probe.wav"}

        def target_fn(paths):
            if target_raises is not None:
                raise target_raises
            return target

        rail = {
            "railed": bool(railed),
            "delta_db": -0.85 if railed else -1.42,
            "slope_db_per_db": 0.142 if railed else 0.236,
            "drop_db": 6.0,
            "level_db": -20.0,
            "threshold_db": 1.0,
            "peak_0": -3.0 if railed else -6.0,
        }
        return pipe.PipelineServices(
            render_work=render,
            target_spectrum=target_fn,
            hf_ratio=lambda paths: (hf, None),
            measure_dense=lambda *args, **kwargs: obs,
            check_rail=lambda *args, **kwargs: rail,
            predictor_asset=predictor_asset,
        )


class _Base(unittest.TestCase):
    metadata: dict | None = None

    def setUp(self):
        if not DI.is_file() or not PROBE.is_file() or not TABLE.is_file():
            self.skipTest("reference DI/probe/table fixtures absent")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.h = SyntheticHarness(self.tmp, metadata=self.metadata)


class ApiNormalTests(_Base):
    def test_normal_c80_raw_request_identities_contracts_json_and_readback(self):
        req = self.h.request()
        res = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(res.status, "normal")
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(Path(res.rig_path).is_file())
        self.assertEqual(res.rig_sha256,
                         hashlib.sha256(Path(res.rig_path).read_bytes()).hexdigest())
        self.assertEqual(res.outcome["status"], "normal")
        self.assertEqual(res.warnings, ())
        trace = res.trace
        self.assertEqual(trace["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(trace["schema_version"], pipe.REPORT_SCHEMA_VERSION)
        ids = trace["identities"]
        self.assertEqual(ids["nam_sha256"], self.h.nam_sha)
        self.assertEqual(ids["di_sha256"], a.DI_SHA256)
        self.assertEqual(ids["probe_sha256"], a.PROBE_SHA256)
        self.assertEqual(ids["renderer_sha256"], self.h.core_sha)
        self.assertEqual(ids["table_sha256"], a.TABLE_SHA256)
        self.assertEqual(ids["v2_asset_sha256"], v2.APPROVED_ASSET_SHA256)
        self.assertEqual(ids["predictor_asset_sha256"], pl.APPROVED_ASSET_SHA256)
        self.assertEqual(ids["predictor_protocol_stimulus_sha256"], a.DI_SHA256)
        route = trace["route"]["decision"]
        self.assertEqual(route["route"], "C80")
        self.assertEqual(trace["guards"]["stopped"], None)
        op = trace["operating_point"]["decision"]
        self.assertEqual((op["E"], op["written_gain"], op["ds"], op["definition"]),
                         (6000, 6000, 8192, 8192))
        result = trace["result"]
        for key, value in result["requested_controls"].items():
            self.assertEqual(result["applied_controls"][key], value)
        self.assertEqual(result["applied_controls"]["amp_volume"], 7160)
        self.assertEqual(result["applied_controls"]["rig_volume"], 8192)
        self.assertEqual(result["applied_controls"]["route_controls"], [1, 1, 1])
        self.assertEqual(result["transform_counts"],
                         {"K1": 0, "volume_redistribution": 0, "O1": 0})
        self.assertEqual(result["operations_applied"], [])
        # The JSON is the same versioned decision trace.
        report = json.loads(Path(res.report_path).read_text())
        self.assertEqual(report["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(report["status"], "normal")
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["result"]["rig_sha256"], res.rig_sha256)
        self.assertEqual(report["warnings"], list(res.warnings))
        self.assertEqual(report, json.loads(json.dumps(pipe._jsonable(res.trace))))
        # Pre-cap requested record and composition protection facts are retained.
        rec = trace["composition"]["record"]
        self.assertEqual(len(rec["requested_curve_db"]), 256)
        self.assertEqual(len(rec["used_curve_db"]), 256)
        self.assertEqual(len(rec["decoded_curve_db"]), 256)
        self.assertIn("requested_protection", rec)
        self.assertFalse(rec["lab_only_upper_band_cap"])
        for key, value in trace["composition"]["requested_controls"].items():
            self.assertEqual(trace["composition"]["applied_controls"][key], value)
        params, banks = parse_krig_events(Path(res.rig_path))
        self.assertEqual(params[1280][3], 7160)
        self.assertEqual(params[513][0], 8192)
        self.assertIn(0x11, banks)
        self.assertIn(0x21, banks)
        self.assertIn(0x31, banks)
        self.assertIn(0x41, banks)

    def test_normal_direct_route_applies_k1_volume_and_o1_once_in_order(self):
        (self.tmp / "direct").mkdir()
        h = SyntheticHarness(self.tmp / "direct", metadata={"gear_type": "amp"})
        req = h.request()
        res = pipe.convert(req, services=h.services(
            "Direct", hf=2.0, target=None))
        self.assertEqual(res.status, "normal")
        trace = res.trace
        self.assertEqual(trace["route"]["decision"]["route"], "Direct")
        result = trace["result"]
        self.assertEqual(result["operations_applied"],
                         ["K1", "volume_redistribution", "O1"])
        self.assertEqual(result["transform_counts"],
                         {"K1": 1, "volume_redistribution": 1, "O1": 1})
        self.assertEqual(result["applied_controls"]["route_controls"], [1, 1, 0])
        self.assertEqual(result["requested_controls"]["amp_volume"], 7160)
        self.assertEqual(result["requested_controls"]["rig_volume"], 8192)
        self.assertEqual(result["applied_controls"]["amp_volume"], 1560)
        self.assertEqual(result["applied_controls"]["rig_volume"], 13653)
        comp = trace["composition"]
        self.assertNotEqual(comp["pre_o1_rig_sha256"], comp["rig_sha256"])
        self.assertEqual(comp["cabinet"]["kind"], "zero")
        pc = trace["contracts"]["protections"]
        pairs = {(v["unit"], v["index"]): (v["before"], v["after"])
                 for v in pc["volume_edits"]}
        self.assertEqual(pairs[(1280, 3)], (7160, 1560))
        self.assertEqual(pairs[(513, 0)], (8192, 13653))
        self.assertTrue(any(e["kind"] == "volume_redistribution"
                            for e in comp["protection_edits"]))

    def test_direct_explicit_cab_off_route_is_first_class(self):
        req = self.h.request(cab="off")
        res = pipe.convert(req, services=self.h.services("Direct", hf=-12.0))
        self.assertEqual(res.status, "normal")
        self.assertEqual(res.trace["route"]["decision"]["route"], "Direct")
        self.assertIn("explicit-mode", res.trace["route"]["decision"]["codes"])
        self.assertEqual(res.trace["result"]["operations_applied"],
                         ["K1", "volume_redistribution", "O1"])


class ApiWarningAndRefusalTests(_Base):
    def test_multiple_warning_conversion_publishes_and_separates_bins(self):
        missing = {40: ("unavailable", "multiple_knee_slope_crossings"),
                   41: ("unavailable", "multiple_knee_slope_crossings")}
        req = self.h.request()
        res = pipe.convert(req, services=self.h.services("C80", missing=missing))
        self.assertEqual(res.status, "warning")
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(Path(res.rig_path).is_file())
        codes = [w["code"] for w in res.warnings]
        self.assertEqual(codes, [
            "partial_knee_evidence_selected",
            "unresolved_onset_evidence",
            "drive_correction_edge_held_treble",
            "unresolved_onset_used_for_interpolation",
        ])
        report = json.loads(Path(res.report_path).read_text())
        self.assertEqual([w["code"] for w in report["warnings"]], codes)
        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["outcome"]["status"], "warning")
        # Measured vs inferred bins are separate in the measurement/drive sections
        # and in the warning records.
        self.assertEqual(report["measurement"]["valid_bins"],
                         [k for k in KNEE_BINS if k not in (40, 41)])
        self.assertEqual(report["measurement"]["unmeasured_bins"], [40, 41])
        self.assertEqual(report["drive"]["measured_bins"],
                         [k for k in KNEE_BINS if k not in (40, 41)])
        self.assertEqual(report["drive"]["inferred_bins"], [40, 41])
        self.assertEqual(report["drive"]["bin_methods"][-2:],
                         ["edge_hold_nearest", "edge_hold_nearest"])
        for warning in report["warnings"]:
            self.assertFalse(set(warning["measured_bins"])
                             & set(warning["inferred_bins"]))
        drive_warning = next(w for w in report["warnings"]
                             if w["code"] == "drive_correction_edge_held_treble")
        self.assertEqual(drive_warning["inferred_bins"], [40, 41])

    def test_refusal_publishes_no_new_rig_and_retains_json_and_sentinel(self):
        req = self.h.request()
        sentinel = b"PRIOR-GOOD-RIG"
        req.out.write_bytes(sentinel)
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        res = pipe.convert(req, services=self.h.services("C80", missing=all_missing))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.exit_code, 2)
        self.assertEqual(req.out.read_bytes(), sentinel)
        self.assertIsNone(res.rig_path)
        self.assertEqual(res.refusal["code"],
                         "no_valid_source_knees_and_no_positive_clean_evidence")
        self.assertEqual(res.refusal["category"], "source_evidence_policy")
        report = json.loads(Path(res.report_path).read_text())
        self.assertEqual(report["status"], "refused")
        self.assertIsNone(report["output"])
        self.assertEqual(report["refusal"]["code"], res.refusal["code"])
        self.assertEqual(report["terminal_reason"]["code"], res.refusal["code"])
        self.assertTrue(report["warnings"])
        self.assertEqual(report["warnings"], list(res.warnings))
        # The source evidence policy is distinct from safety.
        self.assertTrue(report["guards"]["source_evidence_policy"]["separate_from_safety"])
        self.assertTrue(report["guards"]["stopped"]["separate_from_safety"])

    def test_railed_source_warns_and_continues_but_strict_rail_refuses(self):
        req = self.h.request()
        res = pipe.convert(req, services=self.h.services("C80", railed=True))
        self.assertEqual(res.status, "warning")
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(Path(res.rig_path).is_file())
        self.assertEqual([w["code"] for w in res.warnings], ["source_railed"])
        sentinel = b"KEEP-ME"
        req2 = self.h.request(out_name="strict.krig", strict_rail=True)
        req2.out.write_bytes(sentinel)
        res2 = pipe.convert(req2, services=self.h.services("C80", railed=True))
        self.assertEqual(res2.status, "refused")
        self.assertEqual(res2.exit_code, 2)
        self.assertEqual(res2.refusal["code"], "strict_rail_failure")
        self.assertEqual(res2.refusal["category"], "safety_delivery_policy")
        self.assertEqual(req2.out.read_bytes(), sentinel)
        self.assertIsNone(res2.rig_path)
        report = json.loads(Path(res2.report_path).read_text())
        self.assertEqual(report["refusal"]["code"], "strict_rail_failure")
        self.assertTrue(report["measurement"]["rail"]["railed"])

    def test_safety_delivery_guard_stops_before_prediction_and_keeps_legal_details(self):
        cases = [
            ("effective_gain_above_asset_maximum", 14000),
            ("ds_saturation_not_supported", 14975),
            ("ds_saturation_not_supported", 15000),
        ]
        for index, (code, E) in enumerate(cases):
            with self.subTest(E=E):
                (self.tmp / f"e{E}").mkdir()
                h = SyntheticHarness(self.tmp / f"e{E}",
                                     metadata={"gear_type": "amp"})
                # observations matching the Direct neutral interpolant at E
                cal = _calibration()
                grid = cal.routes["Direct"].selection_grid
                by = {k.gain: k.values_dbfs for k in grid.knots}
                low, high = 13500, 15000
                w = (E - low) / float(high - low)
                values = {k: float(x) + w * (float(y) - float(x))
                          for k, x, y in zip(KNEE_BINS, by[low], by[high],
                                             strict=True)}
                obs, _ = h.observations("Direct", E=6000, knee_values=values)
                req = h.request(out_name=f"r{index}.krig")
                res = pipe.convert(req, services=h.services(
                    "Direct", hf=2.0, E=6000, measure=obs,
                    target=[0.0] * 256))
                self.assertEqual(res.status, "refused")
                self.assertEqual(res.exit_code, 2)
                self.assertEqual(res.refusal["code"], code)
                self.assertEqual(res.refusal["category"], "safety_delivery_policy")
                self.assertEqual(res.trace["operating_point"]["decision"]["E"], E)
                self.assertFalse(req.out.exists())
                dchk = res.trace["operating_point"]["d_delivery_check"]
                self.assertEqual(dchk["code"], code)
                if code == "ds_saturation_not_supported":
                    law = dchk["linked_law"]
                    self.assertTrue(law["ds_legal_saturation"])
                    self.assertTrue(law["ds_saturated"])
                    self.assertTrue(law["adjustments"])
                    self.assertEqual(law["adjustments"][0]["code"],
                                     "control_legal_saturation")
                    self.assertEqual(law["adjustments"][0]["control"], "ds")
                    self.assertEqual(law["adjustments"][0]["applied"], 16383)
                    self.assertIn("14-bit field maximum", res.refusal["reason"])
                    self.assertIn("16383", res.refusal["reason"])
                report = json.loads(Path(res.report_path).read_text())
                self.assertEqual(report["refusal"]["code"], code)
                self.assertEqual(report["operating_point"]["decision"]["E"], E)
                self.assertEqual(
                    report["operating_point"]["d_delivery_check"]["code"], code)

    def test_neutral_edges_unavailable_on_both_routes_and_no_boundary_invention(self):
        cal = _calibration()
        for route in ("C80", "Direct"):
            for E in (5000, 14000, 14467):
                with self.subTest(route=route, E=E):
                    av = pipe._stage_availabilities(cal, route, E)
                    expected = {
                        5000: "effective_gain_below_path_support",
                        14000: "effective_gain_above_asset_maximum",
                        14467: "ds_saturation_not_supported",
                    }[E]
                    self.assertEqual(av["knees"]["status"], "unsupported")
                    self.assertEqual(av["base"]["status"], "unsupported")
                    self.assertEqual(av["knees"]["reason"], expected)
                    self.assertEqual(av["base"]["reason"], expected)
        # If an E=5000 operating point were ever passed to the pipeline, it must
        # refuse before prediction and never let a C boundary estimate supply a
        # missing neutral response.
        for route in ("C80", "Direct"):
            with self.subTest(route=route):
                d = self.tmp / f"e5000_{route}"
                d.mkdir()
                h = SyntheticHarness(d, metadata={"gear_type": "amp_cab"}
                                     if route == "C80" else {"gear_type": "amp"})
                base_obs, _ = h.observations(route, E=6000)
                from nam2krig.conversion.operating_point import (
                    neutral_grid_from_v2, operating_limits_from_v2,
                    resolve_operating_point,
                )
                real = resolve_operating_point(
                    base_obs, neutral_grid_from_v2(cal, route),
                    limits=operating_limits_from_v2(cal, route))
                self.assertTrue(real.selected)
                fake = replace(real, E=5000, written_gain=5000, ds=8192,
                               law=ds.effective_law(5000))
                req = h.request(out_name="e5000.krig")
                with mock.patch.object(pipe, "resolve_operating_point",
                                       return_value=fake), \
                        mock.patch.object(pipe, "predict_delta",
                                          side_effect=AssertionError(
                                              "C prediction must not run when neutral data is missing")):
                    res = pipe.convert(req, services=h.services(
                        route, hf=-12.0 if route == "C80" else 2.0, E=6000))
                self.assertEqual(res.status, "refused")
                self.assertEqual(res.refusal["code"], "neutral_knees_unavailable")
                self.assertEqual(res.refusal["category"], "calibration_domain")
                self.assertIn("effective_gain_below_path_support",
                              res.refusal["reason"])
                self.assertIn("base component status=unsupported",
                              res.refusal["reason"])
                self.assertFalse(req.out.exists())
                report = json.loads(Path(res.report_path).read_text())
                self.assertEqual(report["neutral_knees"]["reason"],
                                 "effective_gain_below_path_support")
                self.assertEqual(report["neutral_base"]["reason"],
                                 "effective_gain_below_path_support")

    def test_explicit_flat_and_custom_cabinet_never_substitute_c80(self):
        req = self.h.request(cab="flat")
        res = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"],
                         "explicit_flat_cabinet_unsupported_pending_validation")
        self.assertEqual(res.refusal["category"], "route_and_request")
        self.assertFalse(req.out.exists())
        # custom preset (different bytes) is refused, never mapped to C80
        custom = self.tmp / "custom.kpreset"
        shutil.copyfile(FLAT_PRESET, custom)
        req2 = self.h.request(out_name="on.krig", cab="on", cab_preset=custom)
        res2 = pipe.convert(req2, services=self.h.services("C80"))
        self.assertEqual(res2.status, "refused")
        self.assertEqual(res2.refusal["code"],
                         "explicit_custom_cabinet_unsupported_pending_validation")
        self.assertIn("never substituted", res2.refusal["reason"])
        self.assertFalse(req2.out.exists())
        # on without preset keeps the existing public CLI requirement
        req3 = self.h.request(out_name="on2.krig", cab="on")
        res3 = pipe.convert(req3, services=self.h.services("C80"))
        self.assertEqual(res3.refusal["code"], "incompatible_explicit_request")
        # a byte-identical copy of the validated C80 preset preserves actual identity
        c80_copy = self.tmp / "validated-c80-copy.kpreset"
        shutil.copyfile(C80_PRESET, c80_copy)
        req4 = self.h.request(out_name="copy.krig", cab="on", cab_preset=c80_copy)
        res4 = pipe.convert(req4, services=self.h.services("C80"))
        self.assertEqual(res4.status, "normal")
        self.assertTrue(Path(res4.rig_path).is_file())
        self.assertEqual(res4.trace["composition"]["cabinet"]["asset_path"],
                         str(c80_copy))
        self.assertEqual(res4.trace["composition"]["cabinet"]["asset_sha256"],
                         a.C80_SHA256)
        self.assertEqual(res4.trace["contracts"]["route"]["route"], "C80")

    def test_strict_legacy_options_and_programmer_errors(self):
        bad_options = [
            ("record_json", self.tmp / "rec.json", "unsupported_supplied_record_pending_validation"),
            ("record_eq_json", self.tmp / "eq.json", "incompatible_explicit_request"),
            ("record_fit", True, "incompatible_explicit_request"),
            ("fixed_gain", 6000, "incompatible_explicit_request"),
            ("gain", "flat", "incompatible_explicit_request"),
            ("cell", "clean", "incompatible_explicit_request"),
            ("ds", 14336, "incompatible_explicit_request"),
            ("force", True, "force_override_not_supported"),
            ("strict_envelope", True, "strict_envelope_not_supported_in_single_cell"),
            ("drive", "dense", "incompatible_explicit_request"),
            ("container", self.tmp / "c.krig", "custom_container_unsupported"),
            ("asset_root", self.tmp, "incompatible_explicit_request"),
            ("volume_db", -1.0, "incompatible_explicit_request"),
            ("gate", 0, "incompatible_explicit_request"),
            ("h3_offset_db", 1.0, "incompatible_explicit_request"),
            ("hot_clean", False, "incompatible_explicit_request"),
            ("drive_correction", True, "incompatible_explicit_request"),
            ("dense_drive", True, "incompatible_explicit_request"),
            ("clean_ds", 8192, "incompatible_explicit_request"),
            ("instrument", "triangle", "invalid_instrument"),
        ]
        for index, (field, value, code) in enumerate(bad_options):
            with self.subTest(field=field):
                req = self.h.request(out_name=f"bad{index}.krig", **{field: value})
                res = pipe.convert(req, services=self.h.services("C80"))
                self.assertEqual(res.status, "refused")
                self.assertEqual(res.exit_code, 2)
                self.assertEqual(res.refusal["code"], code)
                self.assertFalse(req.out.exists())
        # programmer errors propagate; they are never converted into warnings
        req = self.h.request(out_name="prog.krig")
        svc = self.h.services("C80", target_raises=RuntimeError("programmer failure"))
        with self.assertRaises(RuntimeError):
            pipe.convert(req, services=svc)
        self.assertFalse(req.out.exists())
        # failed I/O is distinguishable from a declined conversion
        req2 = self.h.request(out_name="io.krig")
        svc2 = self.h.services("C80", render_exc=OSError("renderer I/O failed"))
        res2 = pipe.convert(req2, services=svc2)
        self.assertEqual(res2.status, "error")
        self.assertEqual(res2.exit_code, 1)
        self.assertEqual(res2.error["code"], "io_error")
        self.assertFalse(req2.out.exists())

    def test_missing_predictor_asset_is_explicit_calibration_refusal_not_warning(self):
        req = self.h.request(out_name="nocal.krig")
        svc = self.h.services("C80")
        with mock.patch.object(pl, "load_packaged_predictor_asset",
                               side_effect=pl.PredictorCalibrationMissingError("resource")):
            res = pipe.convert(req, services=svc)
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"], "missing_calibration_file")
        self.assertEqual(res.refusal["category"], "asset_integrity")
        self.assertFalse(req.out.exists())
        with mock.patch.object(pl, "load_packaged_predictor_asset",
                               side_effect=pl.PredictorCalibrationError("corrupt")):
            res2 = pipe.convert(req, services=svc)
        self.assertEqual(res2.status, "refused")
        self.assertEqual(res2.refusal["code"], "predictor_calibration_corrupt")
        self.assertEqual(res2.refusal["category"], "asset_integrity")

    def test_c80_intermediate_between_knots_warns_continues_and_preserves_E(self):
        E = 12025
        obs, _ = self.h.observations("C80", E=E)
        req = self.h.request(out_name="mid.krig")
        res = pipe.convert(req, services=self.h.services(
            "C80", E=E, measure=obs, target=None))
        self.assertEqual(res.status, "warning")
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(Path(res.rig_path).is_file())
        codes = [w["code"] for w in res.warnings]
        self.assertIn("prediction_between_knot_estimate", codes)
        self.assertIn("prediction_ds_regime_boundary_crossed", codes)
        pred = res.trace["prediction"]
        self.assertEqual(pred["evaluation_kind"], "between_knots")
        self.assertTrue(pred["unvalidated_for_f"])
        self.assertEqual(res.trace["operating_point"]["decision"]["E"], E)
        self.assertEqual(res.trace["result"]["effective_gain"], E)
        contract = res.trace["contracts"]["predicted_response"]
        self.assertEqual(contract["requested_effective_gain_E"], E)
        self.assertEqual(contract["evaluated_effective_gain_E"], E)
        self.assertEqual(res.trace["drive"]["validation_status"],
                         "pending_validation_93F")

    def test_direct_intermediate_between_knot_estimate_preserves_controls(self):
        E = 8275
        (self.tmp / "mid_direct").mkdir()
        h = SyntheticHarness(self.tmp / "mid_direct", metadata={"gear_type": "amp"})
        obs, _ = h.observations("Direct", E=E)
        # target base at the requested E keeps the composed record small
        base = v2.predict_base_v2(_calibration(), "Direct", E).values
        target = [0.0] + [float(v) for v in base[1:]]
        req = h.request(out_name="mid_direct.krig")
        res = pipe.convert(req, services=h.services(
            "Direct", hf=2.0, E=E, measure=obs, target=target))
        self.assertEqual(res.status, "warning")
        self.assertTrue(Path(res.rig_path).is_file())
        codes = [w["code"] for w in res.warnings]
        self.assertIn("prediction_between_knot_estimate", codes)
        self.assertNotIn("prediction_out_of_domain_boundary_estimate", codes)
        pred = res.trace["prediction"]
        self.assertEqual(pred["evaluation_kind"], "between_knots")
        self.assertEqual(pred["result"]["requested_coordinates"]["effective_gain"], E)
        self.assertEqual(pred["result"]["evaluated_coordinates"]["effective_gain"], E)
        self.assertEqual(pred["result"]["evaluated_coordinates"]["bracket_low_effective_gain"], 6000)
        self.assertEqual(pred["result"]["evaluated_coordinates"]["bracket_high_effective_gain"], 10000)
        self.assertTrue(pred["unvalidated_for_f"])
        self.assertEqual(res.trace["result"]["effective_gain"], E)
        self.assertEqual(res.trace["result"]["requested_controls"]["effective_gain"], E)
        self.assertEqual(res.trace["result"]["applied_controls"]["effective_gain"], E)
        contract = res.trace["contracts"]["predicted_response"]
        self.assertEqual(contract["status"], "supported")
        self.assertFalse(contract["out_of_domain"])
        self.assertEqual(contract["requested_effective_gain_E"], E)
        self.assertEqual(contract["evaluated_effective_gain_E"], E)
        self.assertNotIn("ds_saturation_not_supported", codes)

    def test_direct_above_range_boundary_estimate_warns_without_rewriting_controls(self):
        E = 13700
        (self.tmp / "above").mkdir()
        h = SyntheticHarness(self.tmp / "above", metadata={"gear_type": "amp"})
        obs, _ = h.observations("Direct", E=E)
        base = v2.predict_base_v2(_calibration(), "Direct", E).values
        target = [0.0] + [float(v) for v in base[1:]]
        req = h.request(out_name="above.krig")
        res = pipe.convert(req, services=h.services(
            "Direct", hf=2.0, E=E, measure=obs, target=target))
        self.assertEqual(res.status, "warning")
        self.assertTrue(Path(res.rig_path).is_file())
        codes = [w["code"] for w in res.warnings]
        self.assertIn("prediction_out_of_domain_boundary_estimate", codes)
        self.assertIn("prediction_ds_regime_boundary_crossed", codes)
        pred = res.trace["prediction"]
        self.assertEqual(pred["evaluation_kind"], "out_of_domain_boundary")
        self.assertEqual(pred["result"]["requested_coordinates"]["effective_gain"], E)
        self.assertEqual(pred["result"]["evaluated_coordinates"]["effective_gain"], 13500)
        self.assertTrue(pred["unvalidated_for_f"])
        self.assertEqual(res.trace["result"]["effective_gain"], E)
        self.assertEqual(res.trace["result"]["requested_controls"]["effective_gain"], E)
        self.assertEqual(res.trace["result"]["applied_controls"]["effective_gain"], E)
        contract = res.trace["contracts"]["predicted_response"]
        self.assertEqual(contract["status"], "out_of_domain_boundary_evaluation")
        self.assertTrue(contract["out_of_domain"])
        self.assertEqual(contract["requested_effective_gain_E"], E)
        self.assertEqual(contract["evaluated_effective_gain_E"], 13500)
        self.assertNotIn("ds_saturation_not_supported", codes)

    def test_shipping_upper_cap_preserves_pre_cap_requested_record_and_warns(self):
        base = list(v2.predict_base_v2(_calibration(), "C80", 6000).values)
        target = [0.0] * 256
        for k in range(1, 256):
            target[k] = float(base[k]) + (30.0 if k >= 128 else 0.0)
        req = self.h.request(out_name="cap.krig")
        res = pipe.convert(req, services=self.h.services(
            "C80", target=target))
        self.assertEqual(res.status, "warning")
        self.assertTrue(Path(res.rig_path).is_file())
        codes = [w["code"] for w in res.warnings]
        self.assertIn("shipping_upper_cap_applied", codes)
        rec = res.trace["composition"]["record"]
        self.assertTrue(rec["shipping_upper_band_cap"])
        self.assertGreater(max(rec["requested_curve_db"][1:]), 26.0)
        self.assertLessEqual(max(rec["used_curve_db"][1:]), 26.0 + 1e-9)
        self.assertTrue(rec["cap_edits"])
        self.assertTrue(all(int(e["k"]) >= 128 for e in rec["cap_edits"]))
        self.assertEqual(rec["requested_protection"]["safe"], False)
        self.assertTrue(rec["decoded_protection"]["safe"])
        pc = res.trace["contracts"]["protections"]
        self.assertTrue(pc["shipping_upper_cap_applied"])
        self.assertFalse(pc["lab_only_upper_cap"])
        self.assertTrue(pc["range_fit_applied"] is False)
        self.assertEqual(pc["requested_curve_256_db"],
                         rec["requested_curve_db"])

    def test_record_ceiling_refusal_preserves_requested_curve_and_no_rig(self):
        base = list(v2.predict_base_v2(_calibration(), "C80", 6000).values)
        target = [0.0] + [float(v) + 50.0 for v in base[1:]]
        req = self.h.request(out_name="ceiling.krig")
        res = pipe.convert(req, services=self.h.services("C80", target=target))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"], "candidate_record_range_exceeded")
        self.assertEqual(res.refusal["category"], "safety_delivery_policy")
        self.assertFalse(req.out.exists())
        report = json.loads(Path(res.report_path).read_text())
        protection = report["refusal"]["details"]["protection"]
        self.assertEqual(len(protection["requested_curve_db"]), 256)
        self.assertGreater(max(protection["requested_curve_db"][1:]), 42.0)
        self.assertIsNone(protection["used_curve_db"])
        self.assertEqual(protection["shipping_upper_band_cap"], False)
        self.assertEqual(report["terminal_reason"]["code"],
                         "candidate_record_range_exceeded")

    def test_incompatible_stimulus_identity_refused(self):
        req = self.h.request(out_name="bad_di.krig")
        other = self.tmp / "other_di.wav"
        other.write_bytes(b"not the reference DI")
        req = replace(req, di=other)
        res = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"], "di_digest_mismatch")
        self.assertFalse(req.out.exists())

    def test_refusal_and_io_failure_preserve_existing_published_pair_on_same_paths(self):
        req = self.h.request(out_name="existing_pair.krig")
        first = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(first.status, "normal")
        report_path = Path(first.report_path)
        rig_bytes = req.out.read_bytes()
        report_bytes = report_path.read_bytes()
        # Refused rebuild on the same paths preserves both files; diagnostics
        # remain in the API result and no failure report replaces the good one.
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        refused = pipe.convert(
            req, services=self.h.services("C80", missing=all_missing))
        self.assertEqual(refused.status, "refused")
        self.assertEqual(refused.exit_code, 2)
        self.assertEqual(req.out.read_bytes(), rig_bytes)
        self.assertEqual(report_path.read_bytes(), report_bytes)
        self.assertIsNone(refused.report_path)
        self.assertEqual(refused.trace["preserved_report_path"], str(report_path))
        self.assertEqual(refused.refusal["code"],
                         "no_valid_source_knees_and_no_positive_clean_evidence")
        self.assertNotIn("report_write_error", refused.trace)
        self.assertFalse(pipe._txn_path(req.out).exists())
        # I/O failure on the same paths also preserves the existing pair.
        failed = pipe.convert(
            req, services=self.h.services("C80", render_exc=OSError("injected render I/O")))
        self.assertEqual(failed.status, "error")
        self.assertEqual(failed.exit_code, 1)
        self.assertEqual(failed.error["code"], "io_error")
        self.assertEqual(req.out.read_bytes(), rig_bytes)
        self.assertEqual(report_path.read_bytes(), report_bytes)
        self.assertIsNone(failed.report_path)
        self.assertEqual(failed.trace["preserved_report_path"], str(report_path))
        self.assertNotIn("report_write_error", failed.trace)


class CliAndPublicationTests(_Base):
    def _run_cli(self, argv, services):
        out = io.StringIO()
        err = io.StringIO()
        rc = cli.main(argv, services=services, stdout=out, stderr=err)
        return rc, out.getvalue(), err.getvalue()

    def _argv(self, req: Request, *extra: str):
        args = [
            "--nam", str(req.nam), "--out", str(req.out),
            "--di", str(req.di), "--probe", str(req.probe),
            "--table", str(req.table), "--nam-core", str(req.nam_core),
            "--work", str(req.work), "--cab", req.cab,
        ]
        if req.report_json is not None:
            args += ["--json", str(req.report_json)]
        if req.cab_preset is not None:
            args += ["--cab-preset", str(req.cab_preset)]
        if req.instrument is not None:
            args += ["--instrument", req.instrument]
        if req.strict_rail:
            args.append("--strict-rail")
        if req.verbose:
            args.append("--verbose")
        return args + list(extra)

    def test_cli_normal_multiple_warning_verbose_identical_and_refused(self):
        # normal
        req = self.h.request(out_name="cli_normal.krig")
        rc, out, err = self._run_cli(self._argv(req), self.h.services("C80"))
        self.assertEqual(rc, 0)
        self.assertIn("built ", out)
        self.assertEqual(err, "")
        self.assertTrue(req.out.is_file())
        # multiple warnings: warnings on stderr without verbose, rig bytes identical
        missing = {40: ("unavailable", "multiple_knee_slope_crossings"),
                   41: ("unavailable", "multiple_knee_slope_crossings")}
        svc_warn = self.h.services("C80", missing=missing)
        req_a = self.h.request(out_name="warn_a.krig")
        req_b = self.h.request(out_name="warn_b.krig", verbose=True)
        rc_a, out_a, err_a = self._run_cli(self._argv(req_a), svc_warn)
        rc_b, out_b, err_b = self._run_cli(self._argv(req_b), svc_warn)
        self.assertEqual((rc_a, rc_b), (0, 0))
        self.assertIn("built ", out_a)
        self.assertNotIn("decision trace", out_a)
        self.assertIn("decision trace (--verbose):", out_b)
        warning_lines_a = [line for line in err_a.splitlines()
                           if line.startswith("WARNING [")]
        warning_lines_b = [line for line in err_b.splitlines()
                           if line.startswith("WARNING [")]
        # 93L: overlapping partial-knee/onset/edge notices are consolidated
        # into one concise actionable warning line; diagnostics are not a
        # stderr warning banner.
        self.assertEqual(len(warning_lines_a), 1)
        self.assertEqual(warning_lines_a, warning_lines_b)
        self.assertIn("incomplete_inferred_drive", err_a)
        self.assertIn("k=40..41", err_a)
        self.assertIn("warnings=1 diagnostics=0", out_a)
        self.assertNotIn("WARNING [", out_b)
        self.assertIn("actionable warning causes (1):", out_b)
        self.assertIn("diagnostics (0):", out_b)
        self.assertIn("cause [decoded_drive/drive_correction_edge_held_treble]:", out_b)
        self.assertEqual(req_a.out.read_bytes(), req_b.out.read_bytes())
        self.assertEqual(hashlib.sha256(req_a.out.read_bytes()).hexdigest(),
                         pipe.convert(self.h.request(out_name="warn_c.krig"),
                                      services=svc_warn).rig_sha256)
        report = json.loads(Path(str(req_a.out) + ".json").read_text())
        self.assertEqual(report["status"], "warning")
        # Original events, schema and legacy accounting are intact.
        self.assertEqual(report["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(report["warning_count"], 4)
        self.assertEqual([w["code"] for w in report["warnings"]], [
            "partial_knee_evidence_selected",
            "unresolved_onset_evidence",
            "drive_correction_edge_held_treble",
            "unresolved_onset_used_for_interpolation",
        ])
        # refused: nonzero, reason on stderr, JSON, no new rig / prior rig kept
        sentinel = b"OLD-RIG"
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        req_r = self.h.request(out_name="cli_refused.krig")
        req_r.out.write_bytes(sentinel)
        rc_r, out_r, err_r = self._run_cli(
            self._argv(req_r), self.h.services("C80", missing=all_missing))
        self.assertEqual(rc_r, 2)
        self.assertIn("REFUSED [", err_r)
        self.assertIn("REFUSED [", out_r)
        self.assertIn("no_valid_source_knees", err_r)
        self.assertEqual(req_r.out.read_bytes(), sentinel)
        report_r = json.loads(Path(str(req_r.out) + ".json").read_text())
        self.assertEqual(report_r["status"], "refused")
        self.assertEqual(report_r["refusal"]["code"],
                         "no_valid_source_knees_and_no_positive_clean_evidence")

    def test_cli_bogner_ds_saturation_reason_includes_legal_details_on_stderr(self):
        (self.tmp / "bogner").mkdir()
        h = SyntheticHarness(self.tmp / "bogner", metadata={"gear_type": "amp"})
        cal = _calibration()
        grid = cal.routes["Direct"].selection_grid
        by = {k.gain: k.values_dbfs for k in grid.knots}
        # Direct E=14975 (Bogner uberschall mkii ultra): 25-step interpolant
        low, high = 13500, 15000
        w = (14975 - low) / float(high - low)
        values = {k: float(x) + w * (float(y) - float(x))
                  for k, x, y in zip(KNEE_BINS, by[low], by[high], strict=True)}
        obs, _ = h.observations("Direct", E=6000, knee_values=values)
        req = h.request(out_name="bogner.krig")
        svc = h.services("Direct", hf=2.0, E=6000, measure=obs,
                         target=[0.0] * 256)
        rc, out, err = self._run_cli(self._argv(req), svc)
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED [", err)
        self.assertIn("ds_saturation_not_supported", err)
        self.assertIn("14-bit field maximum", err)
        self.assertIn("16383", err)
        self.assertFalse(req.out.exists())
        report = json.loads(Path(str(req.out) + ".json").read_text())
        self.assertEqual(report["refusal"]["code"], "ds_saturation_not_supported")
        self.assertEqual(
            report["operating_point"]["d_delivery_check"]["linked_law"][
                "adjustments"][0]["applied"], 16383)

    def test_cli_collision_and_interrupted_publication(self):
        # output aliases the NAM: refused before any write; NAM untouched
        req = self.h.request(out_name="collision.krig")
        nam_bytes = req.nam.read_bytes()
        req_alias = replace(req, out=req.nam)
        rc, out, err = self._run_cli(
            self._argv(req_alias).copy(), self.h.services("C80"))
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED [", err)
        self.assertEqual(req.nam.read_bytes(), nam_bytes)
        # --json aliases the NAM: no sidecar writes over the input either
        req_json_alias = replace(req, out=self.tmp / "coll2.krig",
                                 report_json=req.nam)
        args = self._argv(req_json_alias)
        rc2, _out2, err2 = self._run_cli(args, self.h.services("C80"))
        self.assertEqual(rc2, 2)
        self.assertEqual(req.nam.read_bytes(), nam_bytes)
        # work path aliases a file
        req_work = replace(req, out=self.tmp / "coll3.krig", work=self.h.nam)
        rc3, _o3, e3 = self._run_cli(self._argv(req_work), self.h.services("C80"))
        self.assertEqual(rc3, 2)
        self.assertIn("--work", e3)
        # interrupted publication: old rig and old report preserved, no partials
        req_pub = self.h.request(out_name="pub.krig")
        old_rig = b"OLD-GOOD-RIG"
        req_pub.out.write_bytes(old_rig)
        report_path = Path(str(req_pub.out) + ".json")
        old_report = '{"old": true}\n'
        report_path.write_text(old_report)
        real_replace = os.replace

        def flaky_replace(src, dst, *args, **kwargs):
            try:
                dst_p = Path(dst).resolve()
            except OSError:
                dst_p = Path(str(dst))
            if dst_p == req_pub.out.resolve():
                raise OSError("injected final rig publish failure")
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(io_utils.os, "replace", side_effect=flaky_replace):
            res = pipe.convert(req_pub, services=self.h.services("C80"))
        self.assertEqual(res.status, "error")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.error["code"], "publication_failed")
        self.assertEqual(req_pub.out.read_bytes(), old_rig)
        self.assertEqual(report_path.read_text(), old_report)
        self.assertFalse(pipe._txn_path(req_pub.out).exists())
        leftovers = list(self.tmp.glob(".pub.krig.stage.*"))
        self.assertEqual(leftovers, [])

    def test_failed_report_rollback_retains_transaction_and_retry_succeeds(self):
        req = self.h.request(out_name="retry.krig")
        out = req.out
        report = Path(str(out) + ".json")
        old_rig = b"OLD-GOOD-RIG"
        old_report = '{"old": true}\n'
        out.write_bytes(old_rig)
        report.write_text(old_report, encoding="utf-8")
        real_replace = os.replace

        def flaky_replace(src, dst, *args, **kwargs):
            try:
                dst_p = Path(dst).resolve()
                src_p = Path(src).resolve()
            except OSError:
                dst_p = Path(str(dst))
                src_p = Path(str(src))
            if dst_p == out.resolve():
                raise OSError("injected final rig publish failure")
            if dst_p == report.resolve() and src_p.name == "report.backup":
                raise OSError("injected rollback restore failure")
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(io_utils.os, "replace", side_effect=flaky_replace):
            res = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(res.status, "error")
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.error["code"], "publication_failed")
        self.assertIn("rollback", res.error["reason"])
        self.assertEqual(out.read_bytes(), old_rig)
        self.assertTrue(pipe._txn_path(out).is_file())
        stages = list(self.tmp.glob(".retry.krig.stage.*"))
        self.assertEqual(len(stages), 1)
        backup = stages[0] / "report.backup"
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_text(encoding="utf-8"), old_report)
        self.assertTrue((stages[0] / "rig.stage").is_file())
        # The failed attempt left the new report in place; successful retry
        # recovers the prior report first, then publishes a complete new pair.
        retried = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(retried.status, "normal")
        self.assertNotEqual(out.read_bytes(), old_rig)
        self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(),
                         retried.rig_sha256)
        report_json = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(report_json["status"], "normal")
        self.assertEqual(report_json["result"]["rig_sha256"], retried.rig_sha256)
        self.assertFalse(pipe._txn_path(out).exists())
        self.assertEqual(list(self.tmp.glob(".retry.krig.stage.*")), [])

    def test_transaction_path_is_reserved_in_collision_checks(self):
        req = self.h.request(out_name="txn_collision.krig")
        txn_path = pipe._txn_path(req.out)
        req_json_alias = replace(req, report_json=txn_path)
        res = pipe.convert(req_json_alias, services=self.h.services("C80"))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"], "output_collision")
        self.assertFalse(req.out.exists())
        self.assertFalse(txn_path.exists())
        # The transaction path may not alias the work path either.
        req_work_alias = replace(req, work=txn_path)
        res2 = pipe.convert(req_work_alias, services=self.h.services("C80"))
        self.assertEqual(res2.status, "refused")
        self.assertEqual(res2.refusal["code"], "output_collision")
        self.assertFalse(req.out.exists())
        self.assertFalse(txn_path.exists())
        # The transaction path may not alias an input file either.
        nam_bytes = req.nam.read_bytes()
        txn_path.write_bytes(nam_bytes)
        req_input_alias = replace(req, nam=txn_path)
        res3 = pipe.convert(req_input_alias, services=self.h.services("C80"))
        self.assertEqual(res3.status, "refused")
        self.assertEqual(res3.refusal["code"], "output_collision")
        self.assertEqual(txn_path.read_bytes(), nam_bytes)
        self.assertFalse(req.out.exists())

    def test_cli_refusal_and_io_failure_report_on_stderr_and_preserve_pair(self):
        req = self.h.request(out_name="cli_existing.krig")
        rc, _out, _err = self._run_cli(self._argv(req), self.h.services("C80"))
        self.assertEqual(rc, 0)
        report_path = Path(str(req.out) + ".json")
        rig_bytes = req.out.read_bytes()
        report_bytes = report_path.read_bytes()
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        rc_r, out_r, err_r = self._run_cli(
            self._argv(req), self.h.services("C80", missing=all_missing))
        self.assertEqual(rc_r, 2)
        self.assertIn("REFUSED [", err_r)
        self.assertIn("REFUSED [", out_r)
        self.assertEqual(req.out.read_bytes(), rig_bytes)
        self.assertEqual(report_path.read_bytes(), report_bytes)
        rc_e, out_e, err_e = self._run_cli(
            self._argv(req), self.h.services("C80", render_exc=OSError("render I/O")))
        self.assertEqual(rc_e, 1)
        self.assertIn("ERROR [", err_e)
        self.assertIn("ERROR [", out_e)
        self.assertEqual(req.out.read_bytes(), rig_bytes)
        self.assertEqual(report_path.read_bytes(), report_bytes)

    def test_collision_aliases_renderer_asset_workfile_and_sidecar(self):
        # effective renderer aliased by --out
        core_bytes = self.h.core.read_bytes()
        req = self.h.request(out_name="coll_core.krig", out=self.h.core)
        res = pipe.convert(req, services=self.h.services("C80"))
        self.assertEqual(res.status, "refused")
        self.assertEqual(res.refusal["code"], "output_collision")
        self.assertEqual(self.h.core.read_bytes(), core_bytes)
        self.assertIsNone(res.rig_path)
        # sidecar JSON aliased with the characterisation table input
        req2 = replace(self.h.request(out_name="coll_table.krig"),
                       report_json=TABLE)
        before = TABLE.read_bytes()
        res2 = pipe.convert(req2, services=self.h.services("C80"))
        self.assertEqual(res2.status, "refused")
        self.assertEqual(res2.refusal["code"], "output_collision")
        self.assertEqual(TABLE.read_bytes(), before)
        self.assertFalse(req2.out.exists())
        # output aliases a named work file
        coll_work = self.tmp / "coll_work"
        req3 = self.h.request(out_name="coll_work.krig", work=coll_work,
                              out=coll_work / "renders.json")
        res3 = pipe.convert(req3, services=self.h.services("C80"))
        self.assertEqual(res3.status, "refused")
        self.assertIn("work file", res3.refusal["reason"])
        self.assertFalse(req3.out.exists())
        # output aliases an automatically chosen explicit C80 preset asset
        c80_copy = self.tmp / "asset-copy.kpreset"
        shutil.copyfile(C80_PRESET, c80_copy)
        before_c80 = c80_copy.read_bytes()
        req4 = self.h.request(out_name="coll_asset.krig", cab="on",
                              cab_preset=c80_copy, out=c80_copy)
        res4 = pipe.convert(req4, services=self.h.services("C80"))
        self.assertEqual(res4.status, "refused")
        self.assertEqual(res4.refusal["code"], "output_collision")
        self.assertEqual(c80_copy.read_bytes(), before_c80)

    def test_recover_pending_publication_rolls_back_or_finishes(self):
        out = self.tmp / "rec.krig"
        report = self.tmp / "rec.krig.json"
        old_rig = b"OLD-RIG"
        old_report = b"OLD-REPORT"
        new_report = b"NEW-REPORT"
        staged_rig_bytes = b"STAGED-NEW-RIG"
        out.write_bytes(old_rig)
        report.write_bytes(new_report)
        stage = self.tmp / ".rec.krig.stage.test"
        stage.mkdir()
        backup = stage / "report.backup"
        backup.write_bytes(old_report)
        (stage / "rig.stage").write_bytes(staged_rig_bytes)
        txn = pipe._txn_path(out)
        txn.write_text(json.dumps({
            "schema": pipe._PUBLICATION_TXN_SCHEMA,
            "out_path": str(out), "report_path": str(report),
            "stage_dir": str(stage), "staged_rig": str(stage / "rig.stage"),
            "rig_sha256_before": hashlib.sha256(old_rig).hexdigest(),
            "rig_sha256_after": hashlib.sha256(staged_rig_bytes).hexdigest(),
            "rig_existed": True,
            "report_sha256_after": hashlib.sha256(new_report).hexdigest(),
            "report_existed": True, "report_backup_path": str(backup),
            "report_backup_sha256": hashlib.sha256(old_report).hexdigest(),
        }))
        self.assertTrue(pipe.recover_pending_publication(out, report))
        self.assertEqual(out.read_bytes(), old_rig)
        self.assertEqual(report.read_bytes(), old_report)
        self.assertFalse(txn.exists())
        self.assertFalse(stage.exists())
        # committed rig and report: verify both, then cleanup only
        new_rig = b"NEW-RIG"
        out.write_bytes(new_rig)
        report.write_bytes(new_report)
        stage.mkdir()
        backup.write_bytes(old_report)
        # staged rig was moved to out at the rig commit point
        txn.write_text(json.dumps({
            "schema": pipe._PUBLICATION_TXN_SCHEMA,
            "out_path": str(out), "report_path": str(report),
            "stage_dir": str(stage), "staged_rig": str(stage / "rig.stage"),
            "rig_sha256_before": hashlib.sha256(old_rig).hexdigest(),
            "rig_sha256_after": hashlib.sha256(new_rig).hexdigest(),
            "rig_existed": True,
            "report_sha256_after": hashlib.sha256(new_report).hexdigest(),
            "report_existed": True, "report_backup_path": str(backup),
            "report_backup_sha256": hashlib.sha256(old_report).hexdigest(),
        }))
        self.assertTrue(pipe.recover_pending_publication(out, report))
        self.assertEqual(out.read_bytes(), new_rig)
        self.assertEqual(report.read_bytes(), new_report)
        self.assertFalse(txn.exists())
        self.assertFalse(stage.exists())


class PublicationRecoveryValidationTests(unittest.TestCase):
    """Fixture-free validation of the publication transaction recovery state."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _state(self, name: str = "rec.krig") -> dict:
        out = self.tmp / name
        report = out.with_name(out.name + ".json")
        old_rig = b"OLD-RIG"
        old_report = b"OLD-REPORT"
        new_rig = b"NEW-RIG"
        new_report = b"NEW-REPORT"
        out.write_bytes(old_rig)
        report.write_bytes(new_report)
        stage = out.parent / f".{out.name}.stage.unit"
        stage.mkdir()
        staged_rig = stage / "rig.stage"
        staged_rig.write_bytes(new_rig)
        backup = stage / "report.backup"
        backup.write_bytes(old_report)
        record = {
            "schema": pipe._PUBLICATION_TXN_SCHEMA,
            "out_path": str(out),
            "report_path": str(report),
            "stage_dir": str(stage),
            "staged_rig": str(staged_rig),
            "rig_sha256_before": hashlib.sha256(old_rig).hexdigest(),
            "rig_sha256_after": hashlib.sha256(new_rig).hexdigest(),
            "rig_existed": True,
            "report_sha256_after": hashlib.sha256(new_report).hexdigest(),
            "report_existed": True,
            "report_backup_path": str(backup),
            "report_backup_sha256": hashlib.sha256(old_report).hexdigest(),
        }
        txn = pipe._txn_path(out)
        txn.write_text(json.dumps(record), encoding="utf-8")
        return {
            "out": out, "report": report, "stage": stage,
            "staged_rig": staged_rig, "backup": backup, "txn": txn,
            "record": record, "old_rig": old_rig, "old_report": old_report,
            "new_rig": new_rig, "new_report": new_report,
        }

    def _assert_retained(self, state: dict) -> None:
        self.assertEqual(state["out"].read_bytes(), state["old_rig"])
        self.assertTrue(state["txn"].is_file())
        self.assertTrue(state["stage"].is_dir())
        self.assertTrue(state["backup"].is_file())
        self.assertEqual(state["backup"].read_bytes(), state["old_report"])

    def test_mismatched_transaction_destinations_rejected_without_deletion(self):
        state = self._state()
        other_report = self.tmp / "other.krig.json"
        other_report.write_bytes(b"OTHER-REPORT")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], other_report)
        self._assert_retained(state)
        self.assertEqual(state["report"].read_bytes(), state["new_report"])
        self.assertEqual(other_report.read_bytes(), b"OTHER-REPORT")
        # Saved output path must also match exactly.
        state2 = self._state("rec2.krig")
        record2 = dict(state2["record"])
        record2["out_path"] = str(self.tmp / "unrelated.krig")
        state2["txn"].write_text(json.dumps(record2), encoding="utf-8")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state2["out"], state2["report"])
        self._assert_retained(state2)
        # Correct destinations still recover normally.
        self.assertTrue(pipe.recover_pending_publication(state["out"], state["report"]))
        self.assertEqual(state["out"].read_bytes(), state["old_rig"])
        self.assertEqual(state["report"].read_bytes(), state["old_report"])
        self.assertFalse(state["txn"].exists())
        self.assertFalse(state["stage"].exists())

    def test_malformed_or_unowned_state_rejected_without_deleting_sentinels(self):
        sentinel = self.tmp / "unrelated-sentinel.txt"
        sentinel.write_bytes(b"KEEP-SENTINEL")
        # Malformed JSON must not unlink the transaction.
        state = self._state("bad_json.krig")
        state["txn"].write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], state["report"])
        self.assertEqual(state["txn"].read_text(), "{not valid json")
        self._assert_retained(state)
        self.assertEqual(sentinel.read_bytes(), b"KEEP-SENTINEL")
        # Wrong schema, missing fields, relative paths, and unowned staging
        # directories are rejected without touching the pointed-to sentinels.
        unowned = self.tmp / "unrelated-stage"
        unowned.mkdir()
        unrelated_file = unowned / "keep.txt"
        unrelated_file.write_bytes(b"KEEP-UNRELATED-DIR")
        sentinel_backup = self.tmp / "sentinel-report-backup"
        sentinel_backup.write_bytes(b"OLD-REPORT")
        cases = []

        def add(name, mutate):
            item = self._state(name)
            record = dict(item["record"])
            mutate(record)
            item["txn"].write_text(json.dumps(record), encoding="utf-8")
            cases.append(item)

        add("bad_schema.krig", lambda r: r.__setitem__("schema", "wrong/1"))
        add("missing_field.krig", lambda r: r.pop("rig_sha256_before"))
        add("relative_path.krig", lambda r: r.__setitem__("stage_dir", "relative/stage"))
        add("unowned_stage.krig", lambda r: (
            r.__setitem__("stage_dir", str(unowned)),
            r.__setitem__("staged_rig", str(unowned / "rig.stage")),
        ))
        add("unowned_backup.krig", lambda r: r.__setitem__(
            "report_backup_path", str(sentinel_backup)))
        for item in cases:
            with self.subTest(txn=item["txn"].name):
                with self.assertRaises(pipe.PublicationRecoveryError):
                    pipe.recover_pending_publication(item["out"], item["report"])
                self._assert_retained(item)
        self.assertEqual(sentinel.read_bytes(), b"KEEP-SENTINEL")
        self.assertEqual(unrelated_file.read_bytes(), b"KEEP-UNRELATED-DIR")
        self.assertEqual(sentinel_backup.read_bytes(), b"OLD-REPORT")
        # A tampered backup digest is also rejected; nothing is deleted.
        state_backup = self._state("tampered_backup.krig")
        state_backup["backup"].write_bytes(b"TAMPERED-SENTINEL")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(
                state_backup["out"], state_backup["report"])
        self.assertEqual(state_backup["backup"].read_bytes(), b"TAMPERED-SENTINEL")
        self.assertEqual(state_backup["report"].read_bytes(), state_backup["new_report"])
        self.assertTrue(state_backup["txn"].is_file())
        self.assertTrue(state_backup["stage"].is_dir())

    def test_committed_rig_requires_both_files_before_discarding_backups(self):
        state = self._state()
        # Rig commit point completed, staged rig moved to the destination.
        state["out"].write_bytes(state["new_rig"])
        state["staged_rig"].unlink()
        state["report"].unlink()  # missing committed report
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], state["report"])
        self.assertTrue(state["txn"].is_file())
        self.assertTrue(state["stage"].is_dir())
        self.assertTrue(state["backup"].is_file())
        self.assertFalse(state["report"].exists())
        # Different committed report is rejected and preserved.
        state["report"].write_bytes(b"DIFFERENT-COMMITTED-REPORT")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], state["report"])
        self.assertEqual(state["report"].read_bytes(), b"DIFFERENT-COMMITTED-REPORT")
        self.assertTrue(state["txn"].is_file())
        self.assertTrue(state["backup"].is_file())
        # Both committed files verified: backup/stage/txn are discarded.
        state["report"].write_bytes(state["new_report"])
        self.assertTrue(pipe.recover_pending_publication(state["out"], state["report"]))
        self.assertEqual(state["out"].read_bytes(), state["new_rig"])
        self.assertEqual(state["report"].read_bytes(), state["new_report"])
        self.assertFalse(state["txn"].exists())
        self.assertFalse(state["stage"].exists())

    def test_unrelated_report_and_rig_sentinels_are_preserved(self):
        state = self._state("sentinel_report.krig")
        state["report"].write_bytes(b"UNRELATED-REPORT-SENTINEL")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], state["report"])
        self.assertEqual(state["report"].read_bytes(), b"UNRELATED-REPORT-SENTINEL")
        self._assert_retained(state)
        self.assertEqual(state["staged_rig"].read_bytes(), state["new_rig"])
        state2 = self._state("sentinel_rig.krig")
        state2["out"].write_bytes(b"UNRELATED-RIG-SENTINEL")
        with self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state2["out"], state2["report"])
        self.assertEqual(state2["out"].read_bytes(), b"UNRELATED-RIG-SENTINEL")
        self.assertEqual(state2["report"].read_bytes(), state2["new_report"])
        self.assertTrue(state2["txn"].is_file())
        self.assertTrue(state2["stage"].is_dir())
        self.assertTrue(state2["backup"].is_file())

    def test_failed_backup_restore_retains_transaction_and_retry_succeeds(self):
        state = self._state("restore_fail.krig")
        real_replace = os.replace

        def fail_backup_restore(src, dst, *args, **kwargs):
            try:
                src_p = Path(src).resolve()
            except OSError:
                src_p = Path(str(src))
            if (src_p == state["backup"].resolve()
                    and Path(dst).resolve() == state["report"].resolve()):
                raise OSError("injected recovery restore failure")
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(io_utils.os, "replace", side_effect=fail_backup_restore), \
                self.assertRaises(pipe.PublicationRecoveryError):
            pipe.recover_pending_publication(state["out"], state["report"])
        self._assert_retained(state)
        self.assertEqual(state["report"].read_bytes(), state["new_report"])
        self.assertEqual(state["staged_rig"].read_bytes(), state["new_rig"])
        # Retry succeeds and restores the prior complete pair.
        self.assertTrue(pipe.recover_pending_publication(state["out"], state["report"]))
        self.assertEqual(state["out"].read_bytes(), state["old_rig"])
        self.assertEqual(state["report"].read_bytes(), state["old_report"])
        self.assertFalse(state["txn"].exists())
        self.assertFalse(state["stage"].exists())

    def test_first_build_recovery_removes_only_expected_uncommitted_report(self):
        out = self.tmp / "first.krig"
        report = out.with_name(out.name + ".json")
        new_rig = b"FIRST-NEW-RIG"
        new_report = b"FIRST-NEW-REPORT"
        report.write_bytes(new_report)
        stage = out.parent / f".{out.name}.stage.first"
        stage.mkdir()
        staged_rig = stage / "rig.stage"
        staged_rig.write_bytes(new_rig)
        record = {
            "schema": pipe._PUBLICATION_TXN_SCHEMA,
            "out_path": str(out),
            "report_path": str(report),
            "stage_dir": str(stage),
            "staged_rig": str(staged_rig),
            "rig_sha256_before": None,
            "rig_sha256_after": hashlib.sha256(new_rig).hexdigest(),
            "rig_existed": False,
            "report_sha256_after": hashlib.sha256(new_report).hexdigest(),
            "report_existed": False,
            "report_backup_path": None,
            "report_backup_sha256": None,
        }
        txn = pipe._txn_path(out)
        txn.write_text(json.dumps(record), encoding="utf-8")
        self.assertTrue(pipe.recover_pending_publication(out, report))
        self.assertFalse(out.exists())
        self.assertFalse(report.exists())
        self.assertFalse(txn.exists())
        self.assertFalse(stage.exists())

    def test_publish_pair_stores_absolute_paths_in_transaction_record(self):
        old_cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            out = Path("rel.krig")
            out.write_bytes(b"OLD-RIG")
            report = Path("rel.krig.json")
            report.write_text("OLD-REPORT", encoding="utf-8")
            stage = Path(".rel.krig.stage.unit")
            stage.mkdir()
            staged = stage / "rig.stage"
            staged.write_bytes(b"NEW-RIG")
            captured = []
            real_write = pipe._write_json_atomic

            def capture(path, payload):
                captured.append(pipe._jsonable(payload))
                return real_write(path, payload)

            with mock.patch.object(pipe, "_write_json_atomic", side_effect=capture):
                pipe._publish_pair(out, staged, report, {"status": "normal"},
                                   stage_dir=stage)
            self.assertEqual(len(captured), 1)
            record = captured[0]
            root = Path(os.getcwd())
            for field in ("out_path", "report_path", "stage_dir", "staged_rig",
                          "report_backup_path"):
                self.assertTrue(Path(record[field]).is_absolute(), field)
            self.assertEqual(Path(record["out_path"]), root / "rel.krig")
            self.assertEqual(Path(record["report_path"]), root / "rel.krig.json")
            self.assertEqual(Path(record["stage_dir"]),
                             root / ".rel.krig.stage.unit")
            self.assertEqual(Path(record["staged_rig"]),
                             root / ".rel.krig.stage.unit" / "rig.stage")
            self.assertEqual(Path(record["report_backup_path"]),
                             root / ".rel.krig.stage.unit" / "report.backup")
            self.assertEqual(record["rig_sha256_before"],
                             hashlib.sha256(b"OLD-RIG").hexdigest())
            self.assertEqual(record["rig_sha256_after"],
                             hashlib.sha256(b"NEW-RIG").hexdigest())
            self.assertEqual(out.read_bytes(), b"NEW-RIG")
            self.assertEqual(json.loads(report.read_text())["status"], "normal")
        finally:
            os.chdir(old_cwd)


class NoStockAndPackagingTests(unittest.TestCase):
    def test_packaged_resources_exist_and_are_pinned(self):
        assets = RigAssets()
        expected = {
            Path(assets.v2_asset_path): v2.APPROVED_ASSET_SHA256,
            Path(assets.table_path): a.TABLE_SHA256,
            Path(assets.defaults_path): pipe.RigAssets().defaults_expected_sha256,
            Path(assets.direct_asset_path): assets.direct_expected_sha256,
            Path(assets.c80_asset_path): a.C80_SHA256,
        }
        for path, digest in expected.items():
            self.assertTrue(path.is_file(), path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        predictor = ROOT / "src" / "nam2krig" / "calibration" / "assets" / pl.ASSET_FILENAME
        self.assertTrue(predictor.is_file())
        self.assertEqual(hashlib.sha256(predictor.read_bytes()).hexdigest(),
                         pl.APPROVED_ASSET_SHA256)
        c80_packaged = (ROOT / "src" / "nam2krig" / "calibration" / "assets" /
                        "synthetic-generic-4x12-v1.kpreset")
        self.assertEqual(hashlib.sha256(c80_packaged.read_bytes()).hexdigest(),
                         a.C80_SHA256)
        text = (ROOT / "pyproject.toml").read_text()
        for needed in ('assets/*.json', 'assets/*.kpreset', 'assets/probe.wav',
                       '"nam2krig.kemper"', '"nam2krig.measure"', '"nam2krig.calibration"'):
            self.assertIn(needed, text)

    def test_no_legacy_modules_imported_by_the_new_pipeline(self):
        script = (
            "import sys\n"
            "import nam2krig.single_cell_pipeline as p\n"
            "import nam2krig.single_cell_cli as c\n"
            "forbidden = [m for m in sys.modules if m.startswith('nam2krig.') and any(\n"
            "    x in m for x in ('converter', 'attempts', 'dense_single_cell',"
            " 'decisions', 'validation', 'far_score'))]\n"
            "print(','.join(forbidden))\n"
        )
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT / "src")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run([sys.executable, "-c", script], cwd=td,
                                  capture_output=True, text=True, check=True, env=env)
            self.assertEqual(proc.stdout.strip(), "")

    def test_fail_fast_doubles_on_legacy_selection_and_composition(self):
        if not DI.is_file() or not PROBE.is_file():
            self.skipTest("reference DI/probe/table fixtures absent")
        import importlib

        # Retired legacy modules must stay absent rather than becoming a second
        # conversion path; the public converter adapter only routes to pipeline.
        for name in ("attempts", "decisions", "dense_single_cell",
                     "dense_experimental", "drive_correction", "record_fit"):
            with self.subTest(module=name), self.assertRaises(ModuleNotFoundError):
                importlib.import_module(f"nam2krig.{name}")
        from nam2krig import converter
        self.assertFalse(hasattr(converter, "convert_legacy"))
        self.assertFalse(hasattr(converter, "select_and_compose"))

        with tempfile.TemporaryDirectory() as td:
            h = SyntheticHarness(Path(td))
            req = h.request()
            res = pipe.convert(req, services=h.services("C80"))
            self.assertEqual(res.status, "normal")
            self.assertTrue(req.out.is_file())

    def test_deterministic_repeat_rig_bytes(self):
        if not DI.is_file() or not PROBE.is_file():
            self.skipTest("reference DI/probe/table fixtures absent")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            h = SyntheticHarness(base)
            req1 = h.request(out_name="a.krig")
            req2 = replace(h.request(out_name="b.krig"),
                           work=base / "work")  # reuse same deterministic work dir
            r1 = pipe.convert(req1, services=h.services("C80"))
            r2 = pipe.convert(req2, services=h.services("C80"))
            self.assertEqual(r1.status, "normal")
            self.assertEqual(r2.status, "normal")
            self.assertEqual(req1.out.read_bytes(), req2.out.read_bytes())
            self.assertEqual(r1.rig_sha256, r2.rig_sha256)


class WarningPresentationTests(_Base):
    """Task 93L presentation, API parity and deterministic stream checks."""

    def _run_cli(self, argv, services):
        out = io.StringIO()
        err = io.StringIO()
        rc = cli.main(argv, services=services, stdout=out, stderr=err)
        return rc, out.getvalue(), err.getvalue()

    def _argv(self, req: Request, *extra: str):
        args = [
            "--nam", str(req.nam), "--out", str(req.out),
            "--di", str(req.di), "--probe", str(req.probe),
            "--table", str(req.table), "--nam-core", str(req.nam_core),
            "--work", str(req.work), "--cab", req.cab,
        ]
        if req.report_json is not None:
            args += ["--json", str(req.report_json)]
        if req.strict_rail:
            args.append("--strict-rail")
        if req.verbose:
            args.append("--verbose")
        return args + list(extra)

    def _cap_target(self):
        base = list(v2.predict_base_v2(_calibration(), "C80", 6000).values)
        target = [0.0] * 256
        for k in range(1, 256):
            target[k] = float(base[k]) + (30.0 if k >= 128 else 0.0)
        return target

    def test_diagnostics_only_cli_normal_verbose_no_banner_and_api_parity(self):
        target = self._cap_target()
        svc = self.h.services("C80", target=target)
        req_default = self.h.request(out_name="cap_default.krig")
        rc, out, err = self._run_cli(self._argv(req_default), svc)
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("warnings=0 diagnostics=1", out)
        self.assertNotIn("WARNING", out)
        self.assertNotIn("warning:", out.lower())
        report = json.loads(Path(str(req_default.out) + ".json").read_text())
        # Legacy event/status/schema/trace remain intact.
        self.assertEqual(report["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["warning_count"], 1)
        self.assertEqual([w["code"] for w in report["warnings"]],
                         ["shipping_upper_cap_applied"])
        self.assertEqual(report["warnings"][0]["observed_value"], 29.994588)
        self.assertEqual(report["warnings"][0]["observed_bin_values"][:2],
                         [26.0, 26.0])

        req_verbose = self.h.request(out_name="cap_verbose.krig", verbose=True)
        rc2, out2, err2 = self._run_cli(self._argv(req_verbose), svc)
        self.assertEqual(rc2, 0)
        self.assertEqual(err2, "")
        self.assertNotIn("WARNING [", out2)
        self.assertEqual(out2.count("DIAGNOSTIC [approved_automatic_upper_band_cap]"), 1)
        self.assertIn("diagnostics (1):", out2)
        self.assertIn("actionable warning causes (0):", out2)
        self.assertIn("prediction residual_max_abs_db=", out2)
        self.assertIn("observed=29.994588dB", out2)
        self.assertIn("observed_bin_values=[26.0 x 128]", out2)
        self.assertIn("warnings=0 diagnostics=1", out2)
        self.assertEqual(req_default.out.read_bytes(), req_verbose.out.read_bytes())

        api = pipe.convert(self.h.request(out_name="cap_api.krig"), services=svc)
        self.assertEqual(api.status, "warning")
        self.assertEqual(api.presentation_warning_count, 0)
        self.assertEqual(api.presentation_diagnostic_count, 1)
        classification = api.warning_classification
        self.assertEqual(classification.warning_count, 0)
        self.assertEqual(classification.diagnostic_count, 1)
        self.assertEqual(
            classification.to_dict(),
            classify_warnings(api.warnings,
                              context=warning_context_from_trace(api.trace)).to_dict(),
        )
        report_api = json.loads(Path(api.report_path).read_text())
        offline = classify_warnings(
            report_api["warnings"], context=warning_context_from_trace(report_api))
        self.assertEqual(classification.to_dict(), offline.to_dict())
        # Classification never alters the stored structured warning event.
        self.assertEqual(report_api["warnings"], [dict(w) for w in api.warnings])

    def test_actionable_direct_boundary_example_default_and_verbose(self):
        (self.tmp / "boundary").mkdir()
        h = SyntheticHarness(self.tmp / "boundary", metadata={"gear_type": "amp"})
        E = 13700
        obs, _ = h.observations("Direct", E=E)
        base = v2.predict_base_v2(_calibration(), "Direct", E).values
        target = [0.0] + [float(v) for v in base[1:]]
        svc = h.services("Direct", hf=2.0, E=E, measure=obs, target=target)
        req_a = h.request(out_name="boundary_a.krig")
        rc_a, out_a, err_a = self._run_cli(self._argv(req_a), svc)
        req_b = h.request(out_name="boundary_b.krig", verbose=True)
        rc_b, out_b, err_b = self._run_cli(self._argv(req_b), svc)
        self.assertEqual((rc_a, rc_b), (0, 0))
        warning_lines_a = [line for line in err_a.splitlines()
                           if line.startswith("WARNING [")]
        warning_lines_b = [line for line in err_b.splitlines()
                           if line.startswith("WARNING [")]
        self.assertEqual(len(warning_lines_a), 1)
        self.assertEqual(warning_lines_a, warning_lines_b)
        self.assertIn("WARNING [unsupported_domain_boundary_estimate]:", err_a)
        self.assertIn("E=13700", err_a)
        self.assertIn("E=13500", err_a)
        self.assertIn("controls preserved", err_a)
        self.assertNotIn("WARNING [", out_b)
        self.assertIn("cause [predicted_response/prediction_out_of_domain_boundary_estimate]:",
                      out_b)
        self.assertEqual(out_b.count(
            "cause [predicted_response/prediction_out_of_domain_boundary_estimate]:"), 1)
        report = json.loads(Path(str(req_a.out) + ".json").read_text())
        self.assertEqual(report["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(report["status"], "warning")
        self.assertIn("prediction_out_of_domain_boundary_estimate",
                      [w["code"] for w in report["warnings"]])
        self.assertEqual(req_a.out.read_bytes(), req_b.out.read_bytes())

    def test_incomplete_onset_default_verbose_causes_once_and_refusal_remains(self):
        missing = {40: ("unavailable", "multiple_knee_slope_crossings"),
                   41: ("unavailable", "multiple_knee_slope_crossings")}
        svc = self.h.services("C80", missing=missing)
        req_v = self.h.request(out_name="onset_v.krig", verbose=True)
        rc_v, out_v, err_v = self._run_cli(self._argv(req_v), svc)
        self.assertEqual(rc_v, 0)
        self.assertEqual(len([line for line in err_v.splitlines()
                              if line.startswith("WARNING [")]), 1)
        self.assertIn("incomplete_inferred_drive", err_v)
        self.assertIn("k=40..41", err_v)
        cause_lines = [line for line in out_v.splitlines()
                       if line.strip().startswith("cause [")]
        self.assertEqual(len(cause_lines), 4)
        for code in ("partial_knee_evidence_selected", "unresolved_onset_evidence",
                     "drive_correction_edge_held_treble",
                     "unresolved_onset_used_for_interpolation"):
            self.assertEqual(
                sum("cause [" in line and f"/{code}]:" in line
                    for line in cause_lines), 1)
        self.assertNotIn("WARNING [", out_v)

        # Refusal path: grouped warning plus refusal, no success or rig.
        all_missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
        svc_ref = self.h.services("C80", missing=all_missing)
        sentinel = b"KEEP-REFUSED"
        req_r = self.h.request(out_name="onset_ref.krig", verbose=True)
        req_r.out.write_bytes(sentinel)
        rc_r, out_r, err_r = self._run_cli(self._argv(req_r), svc_ref)
        self.assertEqual(rc_r, 2)
        self.assertIn("WARNING [incomplete_inferred_drive]:", err_r)
        self.assertIn("REFUSED [operating_point/no_valid_source_knees", err_r)
        self.assertIn("REFUSED [operating_point/no_valid_source_knees", out_r)
        self.assertNotIn("built ", out_r)
        self.assertNotIn("warnings=0", out_r)
        self.assertIn("actionable warning causes (1):", out_r)
        self.assertEqual(
            out_r.count("cause [operating_point/partial_knee_evidence_refused]:"), 1)
        self.assertEqual(req_r.out.read_bytes(), sentinel)
        report_r = json.loads(Path(str(req_r.out) + ".json").read_text())
        self.assertEqual(report_r["status"], "refused")
        self.assertEqual(report_r["refusal"]["code"],
                         "no_valid_source_knees_and_no_positive_clean_evidence")
        self.assertEqual(report_r["warning_count"], 5)

    def test_railed_source_warning_is_visible_and_strict_refusal_not_success(self):
        svc = self.h.services("C80", railed=True)
        req = self.h.request(out_name="railed.krig")
        rc, out, err = self._run_cli(self._argv(req), svc)
        self.assertEqual(rc, 0)
        self.assertIn("WARNING [unreliable_input_rail_observation]:", err)
        self.assertIn("railed", err)
        self.assertIn("warnings=1 diagnostics=0", out)
        report = json.loads(Path(str(req.out) + ".json").read_text())
        self.assertEqual([w["code"] for w in report["warnings"]], ["source_railed"])
        req_r = self.h.request(out_name="strict.krig", strict_rail=True)
        rc_r, out_r, err_r = self._run_cli(self._argv(req_r), svc)
        self.assertEqual(rc_r, 2)
        self.assertIn("REFUSED [outcome/strict_rail_failure]:", err_r)
        self.assertIn("REFUSED [outcome/strict_rail_failure]:", out_r)
        self.assertNotIn("built ", out_r)
        self.assertFalse(req_r.out.exists())
        self.assertNotIn("WARNING [", err_r)


if __name__ == "__main__":
    unittest.main()
