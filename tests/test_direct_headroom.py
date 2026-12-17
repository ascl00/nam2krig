"""Fixture-free tests for the automatic direct-amp headroom correction (task 34).

No private models, DI recordings or cabinet presets are used. The pure policy
tests exercise every guard and boundary; the full-path tests construct a real
generated container, the shipped calibration row, a synthetic composed record,
run the converter stage and the real writer, then read the rigs back through
the existing event parser.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nam2krig import calibration, converter, decisions, gen_container, measurements
from nam2krig import krig_events, record as record_ops


def _load_cli():
    spec = importlib.util.spec_from_file_location("nam_to_krig_t34", ROOT / "nam_to_krig.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("nam_to_krig_t34", module)
    spec.loader.exec_module(module)
    return module


nk = _load_cli()
TABLE = ROOT / "char" / "table.json"


def rec_with_peak(peak: float, *, dc: float = 0.0) -> list[float]:
    return [dc, float(peak)] + [0.0] * 254


def decision_for(record, **kwargs):
    args = dict(amp_before=9567, rig_before=8192, requested_ds=14336, resolved_ds=14336,
                evidence=decisions.DirectHeadroomEvidence())
    args.update(kwargs)
    return decisions.direct_headroom_decision(record, **args)


class DirectHeadroomDecisionTest(unittest.TestCase):
    def test_dc_excluded_and_peak_rounded_to_report_precision(self):
        a = decision_for(rec_with_peak(27.0, dc=0.0))
        b = decision_for(rec_with_peak(27.0, dc=999.0))
        self.assertEqual(a.peak_db, 27.0)
        self.assertEqual(b.peak_db, 27.0)
        self.assertEqual((a.applied_cut_db, a.amp_after, a.rig_after),
                         (b.applied_cut_db, b.amp_after, b.rig_after))
        self.assertEqual(record_ops.record_peak_db(rec_with_peak(36.6841)), 36.6841)

    def test_rule_boundaries_and_table_values(self):
        cases = [
            # record peak, rounded peak, cut, amp after, rig after, applied, makeup
            (24.5086, 24.5086, 0, 9567, 8192, False, 0),
            (25.99994, 25.9999, 0, 9567, 8192, False, 0),
            (26.0, 26.0, 0, 9567, 8192, False, 0),
            (26.00004, 26.0, 0, 9567, 8192, False, 0),
            (26.0001, 26.0001, 1, 8867, 8875, True, 1),
            (31.6298, 31.6298, 6, 5367, 12288, True, 6),
            (32.0, 32.0, 6, 5367, 12288, True, 6),
            (32.0001, 32.0001, 7, 4667, 12288, True, 6),
            (36.6841, 36.6841, 11, 1867, 12288, True, 11 - 5),
            (36.7660, 36.7660, 11, 1867, 12288, True, 11 - 5),
        ]
        for raw, expected_peak, cut, amp, rig, applied, makeup in cases:
            with self.subTest(peak=raw):
                d = decision_for(rec_with_peak(raw))
                self.assertEqual(d.peak_db, expected_peak)
                self.assertEqual(d.requested_cut_db, cut)
                self.assertEqual(d.applied_cut_db, cut if applied else 0)
                self.assertEqual(d.amp_before, 9567)
                self.assertEqual(d.rig_before, 8192)
                self.assertEqual(d.amp_after, amp)
                self.assertEqual(d.rig_after, rig)
                self.assertEqual(d.applied, applied)
                self.assertEqual(d.makeup_db, makeup)
                self.assertEqual(d.reason, "applied" if applied else "below-threshold")
                self.assertEqual(d.skip_reason is None, applied)

    def test_zero_cut_makes_no_edits(self):
        d = decision_for(rec_with_peak(26.0))
        self.assertFalse(d.eligible and d.applied)
        self.assertTrue(d.eligible)
        self.assertFalse(d.applied)
        self.assertEqual(d.reason, "below-threshold")
        self.assertEqual((d.requested_cut_db, d.applied_cut_db, d.makeup_db),
                         (0, 0, 0))
        self.assertEqual((d.amp_before, d.amp_after, d.rig_before, d.rig_after),
                         (9567, 9567, 8192, 8192))
        self.assertIn("zero cut", d.skip_reason)

    def test_invalid_values_skip_without_raising(self):
        bad_records = [None, [], [0.0], [0.0, float("nan")], [0.0, float("inf")],
                       [0.0, "loud"], [0.0, True]]
        for record in bad_records:
            with self.subTest(record=record):
                d = decision_for(record)
                self.assertFalse(d.applied)
                self.assertFalse(d.eligible)
                self.assertEqual(d.reason, "invalid_evidence")
                self.assertTrue(d.skip_reason)
        for field, values in {
            "amp_before": [None, True, 1.5, float("nan"), -1, 16384, "9567"],
            "rig_before": [None, True, 1.5, float("nan"), -1, 16384, "8192"],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    d = decision_for(rec_with_peak(30.0), **{field: value})
                    self.assertFalse(d.applied)
                    self.assertFalse(d.eligible)
                    self.assertEqual(d.reason, "invalid_evidence")
        for field in ("requested_ds", "resolved_ds"):
            for value in (None, True, "14336", float("nan")):
                with self.subTest(field=field, value=value):
                    d = decision_for(rec_with_peak(30.0), **{field: value})
                    self.assertFalse(d.applied)
                    self.assertEqual(d.reason, "invalid_evidence")
        for value in (float("nan"), float("inf"), "0"):
            with self.subTest(trim=value):
                d = decision_for(rec_with_peak(30.0), volume_trim_db=value)
                self.assertFalse(d.applied)
                self.assertEqual(d.reason, "invalid_evidence")

    def test_out_of_range_skips_both_writes_and_is_explicit(self):
        # 40 dB -> cut 14 -> 9567 - 14*700 = -233 (outside 0..16383).
        d = decision_for(rec_with_peak(40.0))
        self.assertTrue(d.eligible)
        self.assertFalse(d.applied)
        self.assertEqual(d.reason, "out_of_range")
        self.assertEqual(d.requested_cut_db, 14)
        self.assertEqual(d.applied_cut_db, 0)
        self.assertEqual(d.requested_makeup_db, 6)
        self.assertEqual(d.makeup_db, 0)
        self.assertEqual((d.amp_before, d.amp_after), (9567, 9567))
        self.assertEqual((d.rig_before, d.rig_after), (8192, 8192))
        self.assertEqual(d.amp_requested_after, -233)
        self.assertEqual(d.rig_requested_after, 12288)
        self.assertIn("out of range", d.skip_reason)
        self.assertIn("outside 0..16383", d.skip_reason)

    def test_every_exclusion_skips_and_explains(self):
        bool_exclusions = {
            "automatic_gain": ("manual_gain", False),
            "automatic_cell": ("manual_cell", False),
            "automatic_cab": ("manual_cab", False),
            "builtin_container": ("custom_container", False),
            "shipped_calibration": ("custom_calibration", False),
            "effective_compression": ("not_compression_mode", False),
            "high_cell": ("not_high_cell", False),
            "measured_direct_cab_off": ("cab_not_measured_direct", False),
            "forced": ("forced", True),
            "fallback_or_retry": ("fallback_or_retry", True),
            "supplied_record": ("supplied_record", True),
            "fixed_or_manual_mode": ("fixed_or_manual_mode", True),
            "custom_record_eq": ("custom_record_eq", True),
            "fine_fit": ("fine_fit", True),
            "range_fit_applied": ("range_fit_applied", True),
        }
        for field, (reason, value) in bool_exclusions.items():
            with self.subTest(field=field):
                ev = dataclasses.replace(decisions.DirectHeadroomEvidence(), **{field: value})
                d = decision_for(rec_with_peak(36.6841), evidence=ev)
                self.assertFalse(d.eligible)
                self.assertFalse(d.applied)
                self.assertEqual(d.reason, reason)
                self.assertTrue(d.skip_reason)
                # all reported skips leave both values untouched
                self.assertEqual((d.amp_before, d.amp_after), (9567, 9567))
                self.assertEqual((d.rig_before, d.rig_after), (8192, 8192))
                self.assertEqual(d.applied_cut_db, 0)
                self.assertEqual(d.makeup_db, 0)
        d = decision_for(rec_with_peak(36.6841), volume_trim_db=0.5)
        self.assertEqual((d.reason, d.applied), ("nonzero_volume_trim", False))
        for requested, resolved in ((16383, 14336), (14336, 12288), (14336, 8192)):
            d = decision_for(rec_with_peak(36.6841), requested_ds=requested, resolved_ds=resolved)
            self.assertEqual((d.reason, d.applied), ("ds_not_14336", False))
        d = decision_for(rec_with_peak(36.6841), amp_before=9566)
        self.assertEqual((d.reason, d.applied), ("amp_volume_not_9567", False))
        d = decision_for(rec_with_peak(36.6841), rig_before=8193)
        self.assertEqual((d.reason, d.applied), ("rig_volume_not_8192", False))

    def test_missing_evidence_skips_instead_of_assuming_eligibility(self):
        d = decision_for(rec_with_peak(36.6841), evidence=None)
        self.assertFalse(d.eligible)
        self.assertFalse(d.applied)
        self.assertEqual(d.reason, "missing_evidence")
        self.assertIn("evidence is missing", d.skip_reason)
        self.assertEqual((d.amp_before, d.amp_after), (9567, 9567))
        self.assertEqual((d.rig_before, d.rig_after), (8192, 8192))
        self.assertEqual(d.applied_cut_db, 0)
        self.assertEqual(d.makeup_db, 0)

    def test_report_object_has_units_and_explicit_skip(self):
        applied = decision_for(rec_with_peak(36.6841)).as_dict()
        self.assertEqual(applied["policy"], "direct_amp_headroom/1")
        self.assertTrue(applied["applied"])
        self.assertIsNone(applied["skip_reason"])
        self.assertEqual(applied["peak_db"], 36.6841)
        self.assertEqual(applied["requested_cut_db"], 11)
        self.assertEqual(applied["applied_cut_db"], 11)
        self.assertEqual(applied["makeup_db"], 6)
        self.assertEqual(applied["amp_before"], 9567)
        self.assertEqual(applied["amp_after"], 1867)
        self.assertEqual(applied["rig_before"], 8192)
        self.assertEqual(applied["rig_after"], 12288)
        self.assertEqual(applied["amp_volume"]["unit"], 1280)
        self.assertEqual(applied["amp_volume"]["index"], 3)
        self.assertEqual(applied["amp_volume"]["units_per_db"], 700)
        self.assertEqual(applied["rig_volume"]["unit"], 513)
        self.assertEqual(applied["rig_volume"]["index"], 0)
        self.assertEqual(applied["rig_volume"]["units_per_12db"], 8192)
        self.assertEqual(applied["amp_units_per_db"], 700)
        self.assertEqual(applied["rig_units_per_12db"], 8192)
        self.assertEqual(applied["units"]["peak"], "dB")
        skipped = decision_for(rec_with_peak(24.0)).as_dict()
        self.assertFalse(skipped["applied"])
        self.assertTrue(skipped["skip_reason"])
        self.assertEqual(skipped["threshold_db"], 26.0)


# ---------------------------------------------------------------------------
# Synthetic full-path tests: real generated container, shipped calibration row,
# converter.apply_direct_headroom, real writer and event-parser read-back.
# ---------------------------------------------------------------------------

def _synthetic_container(path: Path) -> bytes:
    """Generate the built-in container with extra 513 entries to test preservation."""
    defaults = copy.deepcopy(gen_container.load_defaults())
    for ev in defaults["events"]:
        if ev.get("kind") == "param" and ev.get("unit") == 513:
            ev["values"] = [8192, 4321, 1234]
    data = gen_container.generate(defaults)
    path.write_bytes(data)
    return data


def _make_state(tmp: Path, peak: float):
    """Construct a lightweight, real-dataclass selection for the stage and writer."""
    tmp.mkdir(parents=True, exist_ok=True)
    container = tmp / "container.krig"
    _synthetic_container(container)
    nam = tmp / "dummy.nam"
    nam.write_text("{}")
    di = tmp / "dummy.wav"
    di.write_bytes(b"")
    probe = tmp / "dummy_probe.wav"
    probe.write_bytes(b"")
    out = tmp / "out.krig"
    req0 = nk.parse_request(["--nam", str(nam), "--out", str(out), "--di", str(di),
                             "--probe", str(probe)])
    req = dataclasses.replace(req0, cab="off", container=None, table=TABLE)
    cal = calibration.Calibration.load(TABLE, 44100, 14336)
    row = copy.deepcopy(cal.row)
    record = rec_with_peak(peak)
    gain_decision = decisions.GainDecision(requested="auto", effective="compression",
                                           chosen_by="auto-compression")
    attempt = converter.AttemptResult(
        spec=converter.SelectionSpec(), gain_mode="compression", cell_mode="high",
        a_req=req, table=row, gain_prov={"mode": "compression", "cell": "high", "value": 12000},
        gain_override=12000, record=record, measured={}, guards={}, guard_reasons=[],
        guards_enforced=True, forced=False, record_offset={"applied": False},
        fixed_sweep=None, p_flat_fine_target=None, record_fine={"applied": False},
        record_eq=None, gain_decision=gain_decision, cab_row=None,
    )
    selected = converter.Selected(
        attempt=attempt, history=[{"selection": converter.SelectionSpec().describe(),
                                   "outcome": "ok"}],
        hot_info=None, far={}, cab_row=None, drive_entry=None, drive_row=None,
        cab_prov=None, drive_prov=None, gain_decision=gain_decision, law_block=[],
        gain_mode="compression", cell_mode="high", guards_enforced=True, guards={},
        guard_reasons=[], measured={}, forced=False, rail=None, rail_status="skipped",
        rail_warning=None, rail_reasons=[],
    )
    cab = decisions.decide_cabinet(
        "auto", metadata_gain=0.8, gear_type="amp",
        hf=measurements.HFRatio(ratio_db=-10.0), default_preset=None)
    loaded = SimpleNamespace(
        req=req, cab_decision=cab, container_generated=True, container_path=container,
        supplied_record=None, out=out, json_path=out.with_suffix(out.suffix + ".json"),
        prov_path=out.with_suffix(".provenance.txt"), build_path=tmp / "partial.krig",
        container_sha_generated="0" * 64, nam_info={}, cab_auto=cab.as_dict(),
        op_cab=cab, di_x=[],
    )
    return container, row, record, loaded, selected


class DirectHeadroomFullPathTest(unittest.TestCase):
    def test_synthetic_selection_and_writer_propagate_513_and_keep_banks(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            container, row, record, loaded, selected = _make_state(tmp, 36.6841)
            row_before = copy.deepcopy(row)
            sel = converter.apply_direct_headroom(loaded, selected, emit=lambda *a: None)
            self.assertTrue(sel.headroom.applied)
            self.assertEqual(sel.headroom.amp_after, 1867)
            self.assertEqual(sel.headroom.rig_after, 12288)
            self.assertEqual(row_before, row, "source row / shared param lists must not mutate")
            # Build a real pre-change reference rig and the corrected rig through the writer.
            pre = tmp / "pre.krig"
            converter.build_rig(record, row, container, pre, gate=10100)
            published = converter.build_verify_publish(loaded, sel, emit=lambda *a: None)
            post = loaded.out
            self.assertTrue(post.is_file())
            self.assertEqual(published.report["params"]["equal_requested"]["1280"], True)
            self.assertEqual(published.report["params"]["equal_requested"]["513"], True)
            pre_params, pre_banks = krig_events.parse_krig_events(pre)
            post_params, post_banks = krig_events.parse_krig_events(post)
            self.assertEqual(pre_banks, post_banks, "bank bytes must be identical")
            diffs = []
            for unit in sorted(set(pre_params) | set(post_params)):
                a, b = pre_params.get(unit, []), post_params.get(unit, [])
                self.assertEqual(len(a), len(b), f"unit {unit} block size changed")
                for i, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        diffs.append((unit, i, x, y))
            self.assertEqual(diffs, [(513, 0, 8192, 12288), (1280, 3, 9567, 1867)])
            # Other 513 entries are preserved from the container.
            self.assertEqual(post_params[513], [12288, 4321, 1234])
            self.assertEqual(pre_params[513], [8192, 4321, 1234])
            # The additive JSON report carries the decision, units and apply state.
            converter.write_report(loaded, sel, published, emit=lambda *a: None)
            rep = json.loads(loaded.json_path.read_text())
            self.assertEqual(rep["headroom"]["policy"], "direct_amp_headroom/1")
            self.assertTrue(rep["headroom"]["applied"])
            self.assertEqual(rep["headroom"]["peak_db"], 36.6841)
            self.assertEqual(rep["headroom"]["amp_after"], 1867)
            self.assertEqual(rep["headroom"]["rig_after"], 12288)
            self.assertEqual(rep["headroom"]["amp_volume"]["unit"], 1280)
            self.assertEqual(rep["headroom"]["rig_volume"]["unit"], 513)

    def test_unaffected_build_is_byte_identical_to_pre_change_reference(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            container, row, record, loaded, selected = _make_state(tmp, 24.5086)
            sel = converter.apply_direct_headroom(loaded, selected, emit=lambda *a: None)
            self.assertFalse(sel.headroom.applied)
            self.assertEqual(sel.headroom.reason, "below-threshold")
            baseline = tmp / "baseline.krig"
            post = tmp / "post.krig"
            converter.build_rig(record, row, container, baseline, gate=10100)
            rig_volume = sel.headroom.rig_after if sel.headroom.applied else None
            converter.build_rig(record, sel.attempt.table, container, post,
                                gate=10100, rig_volume=rig_volume)
            self.assertEqual(baseline.read_bytes(), post.read_bytes())

    def test_no_shared_mutation_between_back_to_back_builds(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            container, row, record, loaded, selected = _make_state(tmp, 36.6841)
            original_row = copy.deepcopy(row)
            original_table_list = list(row["param_units"]["1280"])
            sel1 = converter.apply_direct_headroom(loaded, selected, emit=lambda *a: None)
            sel2 = converter.apply_direct_headroom(loaded, selected, emit=lambda *a: None)
            self.assertEqual(sel1.headroom, sel2.headroom)
            self.assertEqual(selected.attempt.table, original_row)
            self.assertEqual(row["param_units"]["1280"], original_table_list)
            self.assertEqual(row, original_row)
            out1, out2 = tmp / "one.krig", tmp / "two.krig"
            for out, sel in ((out1, sel1), (out2, sel2)):
                converter.build_rig(record, sel.attempt.table, container, out, gate=10100,
                                    rig_volume=sel.headroom.rig_after if sel.headroom.applied else None)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_full_path_exclusions_leave_rigs_byte_identical(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            container, row, record, loaded, selected = _make_state(tmp, 36.6841)
            baseline = tmp / "baseline.krig"
            converter.build_rig(record, row, container, baseline, gate=10100)
            # A small set of representative request/selection exclusions through the real stage.
            variants = []
            variants.append(("force", dataclasses.replace(loaded.req, force=True), loaded.cab_decision, selected))
            variants.append(("manual_gain", dataclasses.replace(loaded.req, gain="compression"),
                             loaded.cab_decision, selected))
            variants.append(("manual_cab", dataclasses.replace(loaded.req, cab="off"),
                             decisions.CabinetDecision(requested="off", effective="off",
                                                       chosen="", legacy_class=None,
                                                       codes=("explicit-mode",)),
                             selected))
            fallback_cab = dataclasses.replace(loaded.cab_decision,
                                                codes=("measured-cab-in", "no-preset-fallback"))
            variants.append(("cab_fallback", loaded.req, fallback_cab, selected))
            supported = dataclasses.replace(loaded.req, volume_db=1.0)
            variants.append(("volume_trim", supported, loaded.cab_decision, selected))
            variants.append(("record_eq", dataclasses.replace(loaded.req, record_eq_json=Path("eq.json")),
                             loaded.cab_decision, selected))
            variants.append(("fine_fit", dataclasses.replace(loaded.req, record_fit=True),
                             loaded.cab_decision, selected))
            variants.append(("custom_table", dataclasses.replace(loaded.req, table=Path("other.json")),
                             loaded.cab_decision, selected))
            for name, req, cab, sel0 in variants:
                with self.subTest(name=name):
                    ld = SimpleNamespace(**{**loaded.__dict__, "req": req, "cab_decision": cab})
                    sel = converter.apply_direct_headroom(ld, sel0, emit=lambda *a: None)
                    self.assertFalse(sel.headroom.applied)
                    self.assertTrue(sel.headroom.skip_reason)
                    out = tmp / f"{name}.krig"
                    converter.build_rig(record, sel.attempt.table, ld.container_path, out,
                                        gate=10100,
                                        rig_volume=(sel.headroom.rig_after if sel.headroom.applied else None))
                    self.assertEqual(out.read_bytes(), baseline.read_bytes())
            # Range fit applied / supplied record / retry live on attempt/selection fields.
            bad_attempt = dataclasses.replace(selected.attempt, record_offset={"applied": True})
            sel = converter.apply_direct_headroom(
                loaded, dataclasses.replace(selected, attempt=bad_attempt), emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "range_fit_applied"))
            sel = converter.apply_direct_headroom(
                loaded, dataclasses.replace(selected, history=[
                    {"selection": {}, "outcome": "refused"}, {"selection": {}, "outcome": "ok"}]),
                emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "fallback_or_retry"))
            ld_supplied = SimpleNamespace(**{**loaded.__dict__, "supplied_record": record})
            sel = converter.apply_direct_headroom(ld_supplied, selected, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "supplied_record"))
            # Rail warning alone is not a reason to skip: only force/strict overrides skip.
            warned = dataclasses.replace(
                selected, rail={"railed": True}, rail_status="warning",
                rail_warning="source rail warning")
            sel = converter.apply_direct_headroom(loaded, warned, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (True, "applied"))
            # Remaining request/selection exclusions map to their clear reasons.
            extra = [
                ("manual_cell", SimpleNamespace(**{**loaded.__dict__,
                    "req": dataclasses.replace(loaded.req, cell="high")}), selected, "manual_cell"),
                ("custom_container", SimpleNamespace(**{**loaded.__dict__,
                    "container_generated": False}), selected, "custom_container"),
                ("fixed_mode", SimpleNamespace(**{**loaded.__dict__,
                    "req": dataclasses.replace(loaded.req, fixed_gain=12000)}), selected, "fixed_or_manual_mode"),
                ("not_compression", loaded, dataclasses.replace(selected, gain_mode="h3"), "not_compression_mode"),
            ]
            for name, ld, sel0, reason in extra:
                with self.subTest(name=name):
                    sel = converter.apply_direct_headroom(ld, sel0, emit=lambda *a: None)
                    self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, reason))
            bad_cell = dataclasses.replace(
                selected, attempt=dataclasses.replace(
                    selected.attempt, gain_prov={"mode": "compression", "cell": "clean"}))
            sel = converter.apply_direct_headroom(loaded, bad_cell, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "not_high_cell"))
            bad_ds = SimpleNamespace(**{**loaded.__dict__,
                                        "req": dataclasses.replace(loaded.req, ds=16383)})
            sel = converter.apply_direct_headroom(bad_ds, selected, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "ds_not_14336"))
            bad_amp_row = copy.deepcopy(row)
            bad_amp_row["param_units"]["1280"][3] = 9566
            bad_amp = dataclasses.replace(
                selected, attempt=dataclasses.replace(selected.attempt, table=bad_amp_row))
            sel = converter.apply_direct_headroom(loaded, bad_amp, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "amp_volume_not_9567"))
            rig_container = tmp / "rig_container.krig"
            d2 = copy.deepcopy(gen_container.load_defaults())
            for ev in d2["events"]:
                if ev.get("kind") == "param" and ev.get("unit") == 513:
                    ev["values"] = [8193]
            rig_container.write_bytes(gen_container.generate(d2))
            bad_rig = SimpleNamespace(**{**loaded.__dict__, "container_path": rig_container})
            sel = converter.apply_direct_headroom(bad_rig, selected, emit=lambda *a: None)
            self.assertEqual((sel.headroom.applied, sel.headroom.reason), (False, "rig_volume_not_8192"))


if __name__ == "__main__":
    unittest.main()
