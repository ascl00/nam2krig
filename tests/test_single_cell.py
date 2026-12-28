"""Tests for the opt-in renderer-free single-cell path (Task 89E).

Covers CLI tri-state preservation and conflict refusals, output-collision
protection, eligibility/fallback reasons, the applied C80 and Direct routes with
full readback, shifted segment/law controls, boundary refusals, support and
protection fallbacks, measurement relevance/cache-call discipline, tampered
readback rejection, packaging/no-private-material checks and converter call
order (fallback parity). Uses the real shipped v2 asset (pinned digest, NOT
approved) and synthetic Direct-supported calibration only as an injection
fixture; no native KRIG renderer or lab/private data is used.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nam2krig import (attempts, calibration, converter, decisions, dense_asset_v2 as v2,
                      dense_correction as dd, dense_selector as ds, dense_single_cell as sc, dense_types as dt,
                      gen_container, record)
from nam2krig import request as req_mod
from nam2krig.errors import Refusal
from nam2krig.krig_events import parse_krig_events

from support import ROOT, nk
from test_dense_correction import (make_case, make_request, mutate_bank_block, nsw,
                                   patch_param)

TABLE = ROOT / "char" / "table.json"
V2_ASSET = ROOT / "char" / "dense_drive_v2.json"
C80 = ROOT / "fixtures" / "cabs" / "synthetic-generic-4x12-v1.kpreset"
MESA = ROOT / "fixtures" / "Mesa 1.nam"
BIN_HZ = dt.BIN_HZ
ZERO_SHA = "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4"
C80_PIN = "62900185744ab91c027911c42bbe4e627487e199dce808a0bb503994793f3e20"
DIRECT_PIN = "f2972a665b301af1267f038b2cf70767c44abd6b7124e9187c5f37a0ec067777"
APPROVED_DIGEST = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextlib.contextmanager
def synthetic_inputs(tmp):
    """Synthetic NAM/DI paths + hash pins (no local untracked fixtures needed)."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    nam = tmp / "synthetic.nam"
    nam.write_bytes(b'{"metadata": {"name": "synthetic"}}')
    di = tmp / "synthetic_di.wav"
    di.write_bytes(b"synthetic-di-bytes")
    with mock.patch.object(sc, "DEFAULT_DI", di), \
            mock.patch.object(sc, "DI_SHA256", _sha(di)):
        yield nam, di


def _measurement(points, source_digest: str = ""):
    return dt.DenseMeasurement(
        points=tuple(points), protocol_digest=v2.PROTOCOL_SHA256,
        source_digest=source_digest, core_digest="1" * 64,
        cache_provenance={})


def _points_from_knees(knees, drive_db: float = 1.0):
    return tuple(
        dt.KneePoint(k=k, hz=BIN_HZ * k, status="ok",
                     knee_dbfs=float(knees[i]) - drive_db, reason=None,
                     quality_flags=(), stimulus_digest=None)
        for i, k in enumerate(dt.KNEE_BINS))


def measurement_at_asset_gain(cal, route: str, target_E: int,
                              drive_db: float = 1.0):
    knees = v2.predict_knees_v2(cal, route, target_E)
    if knees.status != "supported":
        raise AssertionError(f"no asset knees at E={target_E}: {knees.reason}")
    return _measurement(_points_from_knees(knees.values, drive_db))


def measurement_at_grid_gain(cal, route: str, gain: int,
                             drive_db: float = 1.0):
    grid = sc._neutral_grid_from_asset(cal, route)
    exact = grid.knot(gain)
    if exact is not None and exact.complete:
        values = exact.values
    else:
        complete = sorted((k for k in grid.knots if k.complete),
                          key=lambda k: k.gain)
        low = max((k for k in complete if k.gain < gain), key=lambda k: k.gain)
        high = min((k for k in complete if k.gain > gain), key=lambda k: k.gain)
        w = (gain - low.gain) / float(high.gain - low.gain)
        values = tuple(float(a) + w * (float(b) - float(a))
                       for a, b in zip(low.values, high.values))
    return _measurement(_points_from_knees(values, drive_db))


def synthetic_direct_calibration() -> v2.DenseCalibrationV2:
    """Real v2 asset with the C80 supported coefficient policy copied to Direct
    (only a test injection fixture; production asset is untouched)."""
    raw = json.loads(V2_ASSET.read_text())
    raw2 = copy.deepcopy(raw)
    raw2["routes"]["Direct"]["coefficient_policy"] = copy.deepcopy(
        raw["routes"]["C80"]["coefficient_policy"])
    return v2.validate_dense_v2(raw2)


def make_direct_case(tmp, *, cell: str = "high", gain: int = 6000,
                     target_above: float = 1.0, nam: Path | None = None,
                     di: Path | None = None):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    req = replace(make_request(out=tmp / "out.krig"), single_cell=True,
                  **({"nam": nam} if nam is not None else {}),
                  **({"di": di} if di is not None else {}))
    calobj = calibration.Calibration.load(TABLE, 44100, 14336)
    rows = attempts.resolve_rung_rows(calobj, cab_requested="off", cab_preset=None,
                                      drive="flat", ds=14336, asset_root=ROOT)
    table = attempts.overlay_rows(calobj.row, rows)
    zeros = [0.0] * 256
    base0 = record.compose_cell_gain(zeros, table, cell, table.get("clean_cell"),
                                     gain, rows.cab_add, want_fine=False)
    p_nam = [0.0] + [float(base0["p_flat_db"][k]) + target_above
                     for k in range(1, 256)]
    comp = record.compose_cell_gain(p_nam, table, cell, table.get("clean_cell"),
                                    gain, rows.cab_add, want_fine=False)
    table["p_flat_db"] = comp["p_flat_db"]
    table["reference_record_db"] = comp["reference_record_db"]
    container = tmp / "container.krig"
    container.write_bytes(gen_container.generate())
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    loaded_req = replace(req, cab="off", cab_preset=None)
    cabdec = decisions.CabinetDecision(
        requested="auto", effective="off", chosen="off", legacy_class="cab_out",
        measured=True, measured_class="cab_out", codes=("measured-cab-out",),
        asset=None)
    attempt = attempts.AttemptResult(
        **{f.name: None for f in fields(attempts.AttemptResult)})
    fit = record.fit_record_range(
        comp["record"], ceiling_db=42, param_units=table["param_units"],
        units_per_db=700).as_dict()
    fit["volume_applied"] = 0
    fit["volume_saturated"] = False
    gdec = decisions.GainDecision(requested="auto", effective="compression",
                                  chosen_by="auto-compression")
    attempt = replace(
        attempt, table=table, record=comp["record"], gain_override=gain,
        spec=attempts.SelectionSpec(), gain_mode="compression", cell_mode=cell,
        gain_prov={"cell": cell, "mode": "compression", "value": gain},
        gain_decision=gdec, a_req=loaded_req, record_offset=fit,
        record_fine={"applied": False}, record_eq=None, fixed_sweep=None,
        cab_row=None, forced=False)
    selected = converter.Selected(
        **{f.name: None for f in fields(converter.Selected)})
    selected = replace(
        selected, attempt=attempt, history=[{"outcome": "ok"}], hot_info=None,
        far={"score": 0.1, "far_advised": False, "cut": 0.7, "auc": 0.8},
        cab_row=None, drive_entry=None, drive_prov=None, cab_prov=None,
        gain_decision=gdec, law_block=[], gain_mode="compression",
        cell_mode=cell, guards_enforced=True,
        guards={"policy": "ok", "envelope_warning": False}, guard_reasons=[],
        measured={}, forced=False,
        rail={"railed": False, "delta_db": -1.4, "slope_db_per_db": 0.2,
              "drop_db": 6.0, "level_db": -20.0},
        rail_status="ok", rail_warning=None, rail_reasons=[])
    loaded = SimpleNamespace(
        req=loaded_req, nam_rate=48000, nam_core=None,
        container_generated=True, container_tmp=None,
        container_path=container,
        container_sha_generated=hashlib.sha256(container.read_bytes()).hexdigest(),
        work=work, cab_decision=cabdec, cab_row=None, cab_add=None,
        table=table, cal=calobj, cab_auto={"chosen": "off"}, op_cab=cabdec,
        out=req.out, json_path=req.out.with_suffix(req.out.suffix + ".json"),
        prov_path=req.out.with_suffix(req.out.suffix + ".provenance.txt"),
        build_path=req.out.with_name("." + req.out.name + ".partial"),
        nam_info={"nam": {"metadata": {}}}, asset_root=ROOT,
        supplied_record=None, drive_entry=None, drive_row=None, drive_prov=None)
    return req, loaded, selected


def rendered_for(cal, route: str, E: int, residual: float = 1.0):
    base = v2.predict_base_v2(cal, route, E)
    if base.status != "supported":
        raise AssertionError(f"no asset base at E={E}: {base.reason}")
    p_nam = list(base.values)
    for k in range(1, 256):
        p_nam[k] += residual
    return SimpleNamespace(p_nam=p_nam)


class SingleCellCliAndValidation(unittest.TestCase):
    def test_cli_flag_and_tri_state_dense_preserved(self):
        plain = nk.parse_request(["--nam", "a.nam", "--out", "a.krig"])
        self.assertFalse(plain.single_cell)
        self.assertFalse(plain.use_single_cell)
        self.assertIsNone(plain.dense_drive)
        self.assertTrue(plain.use_dense_drive)
        on = nk.parse_request(["--nam", "a.nam", "--out", "a.krig",
                               "--dense-drive"])
        off = nk.parse_request(["--nam", "a.nam", "--out", "a.krig",
                                "--no-dense-drive"])
        self.assertIs(on.dense_drive, True)
        self.assertIs(off.dense_drive, False)
        self.assertTrue(on.use_dense_drive)
        self.assertFalse(off.use_dense_drive)
        sc_req = nk.parse_request(["--nam", "a.nam", "--out", "a.krig",
                                   "--single-cell"])
        self.assertTrue(sc_req.single_cell)
        self.assertTrue(sc_req.use_single_cell)
        self.assertIsNone(sc_req.dense_drive)
        self.assertTrue(sc_req.use_dense_drive)  # default tri-state untouched
        both = nk.parse_request(["--nam", "a.nam", "--out", "a.krig",
                                 "--no-dense-drive", "--single-cell"])
        self.assertTrue(both.single_cell)   # parse keeps both; validation refuses
        self.assertIs(both.dense_drive, False)
        spaced = nk.parse_request(["--nam", "a.nam", "--out", "a.krig",
                                   "--single-cell", "--gate", "0"])
        equals = nk.parse_request(["--nam=a.nam", "--out=a.krig",
                                   "--single-cell", "--gate=0"])
        self.assertEqual(spaced, equals)

    def test_conflicting_flags_refuse_before_any_write(self):
        conflicts = [
            ["--dense-drive"], ["--no-dense-drive"], ["--drive-correction"],
            ["--drive", "cool"], ["--record-json", "rec.json"],
            ["--record-eq-json", "eq.json"], ["--record-fit"],
            ["--cab", "on", "--cab-preset", str(C80)], ["--cab", "off"],
            ["--cab", "flat"], ["--cab-preset", str(C80)],
            ["--fixed-gain", "7000"], ["--gain", "h3"], ["--cell", "clean"],
            ["--ds", "12288"], ["--clean-ds", "12288"],
            ["--h3-offset-db", "0.1"], ["--volume-db", "1.0"],
            ["--gate", "0"], ["--no-hot-clean"], ["--hot-clean-cut", "0.5"],
            ["--container", "container.krig"],
        ]
        for extra in conflicts:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                out = Path(td) / "out.krig"
                req = nk.parse_request_legacy(
                    ["--nam", "a.nam", "--out", str(out), "--single-cell", *extra])
                before = set(Path(td).iterdir())
                with self.assertRaises(Refusal) as ctx:
                    converter.load_inputs(req, emit=lambda *a: None)
                self.assertIn("--single-cell", str(ctx.exception))
                self.assertEqual(set(Path(td).iterdir()), before)
                self.assertFalse(out.exists())

    def test_validate_request_allows_nonconflicting_manual_independent_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            base = ["--nam", str(MESA), "--out", str(Path(td) / "o.krig"),
                    "--single-cell"]
            for extra in (["--force"], ["--strict-envelope"], ["--strict-rail"],
                          ["--strict-record"], ["--verbose"], ["--no-metadata"],
                          ["--table", "other.json"], ["--di", "d.wav"],
                          ["--asset-root", td], ["--nam-core", "core"]):
                req = nk.parse_request_legacy(base + extra)
                sc.validate_request(req)  # documented eligibility fallback, not refusal
            ordinary = nk.parse_request_legacy(["--nam", str(MESA), "--out",
                                                str(Path(td) / "o.krig")])
            sc.validate_request(ordinary)

    def test_resolve_paths_protects_v2_asset_and_inputs(self):
        asset = sc.calibration_path()
        self.assertEqual(asset, V2_ASSET)
        asset_sha_before = _sha(V2_ASSET)
        for target in (asset, V2_ASSET):
            req = replace(make_request(out=Path(target)), single_cell=True)
            with self.assertRaisesRegex(Refusal, "single-cell calibration"):
                req_mod.resolve_paths(req)
        # --json alias and provenance path alias via symlink
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.krig"
            req = replace(make_request(out=out, report_json=V2_ASSET),
                          single_cell=True)
            with self.assertRaisesRegex(Refusal, "single-cell calibration"):
                req_mod.resolve_paths(req)
            link = Path(td) / "alias.krig"
            link.symlink_to(V2_ASSET)
            req = replace(make_request(out=link), single_cell=True)
            with self.assertRaisesRegex(Refusal, "single-cell calibration"):
                req_mod.resolve_paths(req)
            # ordinary input collision (table) still protected
            req = replace(make_request(out=TABLE), single_cell=True)
            with self.assertRaisesRegex(Refusal, "--table"):
                req_mod.resolve_paths(req)
        self.assertEqual(_sha(V2_ASSET), asset_sha_before)


class SingleCellEligibility(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)
        self.syn_nam, self.syn_di = self._stack.enter_context(
            synthetic_inputs(Path(self._tmp.name) / "syn"))
        req, loaded, rendered, stock = make_case(
            "high", 6000, tmp=self._tmp.name)
        self.req = replace(req, single_cell=True, nam=self.syn_nam,
                           di=self.syn_di)
        self.loaded = nsw(
            loaded, req=replace(loaded.req, single_cell=True, nam=self.syn_nam,
                               di=self.syn_di))
        self.rendered = rendered
        self.stock = stock
        self.cal = sc.load_calibration_asset()

    def _elig(self, req=None, loaded=None, stock=None):
        return sc.check_eligibility(
            self.req if req is None else req,
            self.loaded if loaded is None else loaded,
            self.stock if stock is None else stock)

    def test_baseline_c80_and_direct_routes(self):
        e = self._elig()
        self.assertTrue(e.eligible, e.reasons)
        self.assertEqual(e.route, "C80")
        with tempfile.TemporaryDirectory() as td, synthetic_inputs(Path(td) / "syn") as (nam, di):
            req, loaded, stock = make_direct_case(td, nam=nam, di=di)
            e2 = sc.check_eligibility(req, loaded, stock)
            self.assertTrue(e2.eligible, e2.reasons)
            self.assertEqual(e2.route, "Direct")

    def test_every_eligibility_reason(self):
        cab = self.loaded.cab_decision
        cases = []

        def add(name, code, mutate):
            cases.append((name, code, mutate))

        add("manual op", "manual_operating_point",
            lambda: (replace(self.req, fixed_gain=7000), self.loaded, self.stock))
        add("forced", "forced",
            lambda: (replace(self.req, force=True), self.loaded, self.stock))
        add("record override", "record_override",
            lambda: (replace(self.req, record_eq_json=Path("x.json")),
                     self.loaded, self.stock))
        add("custom container", "custom_container",
            lambda: (self.req, nsw(self.loaded, container_generated=False),
                     self.stock))
        add("custom cal", "custom_calibration_or_stimulus",
            lambda: (replace(self.req, table=Path("other.json")),
                     self.loaded, self.stock))
        add("settings override", "settings_override",
            lambda: (replace(self.req, volume_db=1.0), self.loaded, self.stock))
        add("rate", "unsupported_rate",
            lambda: (self.req, nsw(self.loaded, nam_rate=44100), self.stock))
        add("manual cabinet", "manual_cabinet",
            lambda: (replace(self.req, cab="off"), self.loaded, self.stock))
        add("route not confirmed", "route_not_confirmed_automatic",
            lambda: (self.req, nsw(self.loaded, cab_decision=nsw(cab, explicit=True)),
                     self.stock))
        add("auto cab missing", "auto_cab_missing_asset",
            lambda: (self.req, nsw(self.loaded, cab_decision=nsw(
                cab, codes=("measured-cab-in", "auto-preset", "no-preset-fallback"))),
                self.stock))
        add("auto cab not on", "auto_cab_not_on",
            lambda: (self.req, nsw(self.loaded, cab_decision=nsw(cab, measured=False)),
                     self.stock))
        add("cab route mismatch", "cab_route_mismatch",
            lambda: (self.req, self.loaded, nsw(self.stock, cab_row=None)))
        add("fallback retry", "fallback_or_retry",
            lambda: (self.req, self.loaded,
                     nsw(self.stock, history=[{"outcome": "ok"}, {"outcome": "ok"}])))
        add("non ordinary", "not_ordinary_compression",
            lambda: (self.req, self.loaded,
                     nsw(self.stock, gain_mode="h3")))
        add("non flat drive", "non_flat_drive",
            lambda: (self.req, self.loaded,
                     nsw(self.stock, drive_entry={"id": "x"})))
        add("range fit", "range_fit_applied",
            lambda: (self.req, self.loaded, nsw(
                self.stock, attempt=nsw(self.stock.attempt,
                                        record_offset={"applied": True}))))
        add("headroom", "headroom_exception",
            lambda: (self.req, self.loaded,
                     nsw(self.stock, headroom=SimpleNamespace(applied=True))))
        for name, code, fn in cases:
            with self.subTest(name=name):
                e = self._elig(*fn())
                self.assertFalse(e.eligible)
                self.assertIn(code, e.reasons)
                self.assertEqual(e.reason, e.reasons[0])

        # digest reasons via a patched hashing seam; c80 asset mismatch too
        with mock.patch.object(sc, "_sha256_file", return_value="0" * 64):
            e = self._elig()
        self.assertIn("table_digest_mismatch", e.reasons)
        self.assertIn("di_digest_mismatch", e.reasons)
        self.assertIn("probe_digest_mismatch", e.reasons)
        real_sha = sc._sha256_file
        with mock.patch.object(sc, "_sha256_file",
                               side_effect=lambda p: ("0" * 64
                                                      if str(p).endswith(".kpreset")
                                                      else real_sha(p))):
            e = self._elig()
        self.assertIn("c80_asset_digest_mismatch", e.reasons)

    def test_ineligible_skips_asset_and_measurement_and_keeps_stock(self):
        req = replace(self.req, force=True)
        called = {"measure": 0, "build": 0}

        def measure(*a, **k):
            called["measure"] += 1
            raise AssertionError("must not measure")

        def build(*a, **k):
            called["build"] += 1
            raise AssertionError("must not build")

        dec = sc.apply(req, self.loaded, self.rendered, self.stock,
                       asset_path="/nonexistent/dense_drive_v2.json",
                       build_rig_fn=build, verify_fn=lambda *a, **k: None,
                       measure=measure)
        self.assertFalse(dec.applied)
        self.assertIs(dec.replacement, self.stock)
        self.assertEqual(dec.trace["status"], "skipped")
        self.assertEqual(dec.trace["reason"], "forced")
        self.assertTrue(dec.trace["fallback"])
        self.assertEqual(called, {"measure": 0, "build": 0})


class SingleCellStage(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)
        self.syn_nam, self.syn_di = self._stack.enter_context(
            synthetic_inputs(Path(self._tmp.name) / "syn"))
        self.cal = sc.load_calibration_asset()
        req, loaded, rendered, stock = make_case(
            "high", 6000, tmp=self._tmp.name)
        self.req = replace(req, single_cell=True, nam=self.syn_nam,
                           di=self.syn_di)
        self.loaded = nsw(
            loaded, req=replace(loaded.req, single_cell=True, nam=self.syn_nam,
                               di=self.syn_di))
        self.stock = stock
        self.rendered = rendered_for(sc.load_calibration_asset(), "C80", 6000)

    def _apply(self, meas, *, req=None, loaded=None, rendered=None, stock=None,
               cal=None, measure_call=None):
        measure_fn = measure_call or (lambda *a, **k: meas)
        return converter.apply_single_cell(
            req or self.req, loaded or self.loaded, rendered or self.rendered,
            stock or self.stock, calibration=self.cal if cal is None else cal,
            measure=measure_fn)

    def _decide(self, meas, *, req=None, loaded=None, rendered=None,
                stock=None, cal=None, measure_call=None):
        measure_fn = measure_call or (lambda *a, **k: meas)
        return sc.apply(
            req or self.req, loaded or self.loaded, rendered or self.rendered,
            stock or self.stock, calibration=self.cal if cal is None else cal,
            build_rig_fn=converter.build_rig, verify_fn=converter.verify,
            measure=measure_fn, work=(loaded or self.loaded).work,
            container_path=(loaded or self.loaded).container_path)

    def _report(self, loaded, applied):
        pub = converter.build_verify_publish(loaded, applied, emit=lambda *a: None)
        converter.write_report(loaded, applied, pub, emit=lambda *a: None)
        return json.loads(loaded.json_path.read_text())

    def test_c80_applied_readback_and_report_describes_delivered_rig(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        stock_record = list(self.stock.attempt.record)
        stock_params = copy.deepcopy(self.stock.attempt.table["param_units"])
        applied = self._apply(meas)
        trace = applied.single_cell
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        self.assertIsNone(trace["reason"])
        self.assertFalse(trace["fallback"])
        self.assertEqual(trace["effective_method"], "single_cell")
        self.assertEqual(trace["route"], "C80")
        self.assertEqual(trace["approval"]["asset_approved"], True)
        self.assertEqual(trace["approval"]["status"], sc.APPROVAL_STATUS)
        self.assertEqual(trace["asset"]["asset_sha256"], APPROVED_DIGEST)
        self.assertEqual(trace["asset"]["pinned_digest"], True)
        self.assertEqual(trace["model"]["sha256"], _sha(self.syn_nam))
        self.assertEqual(len(trace["measurement"]["points"]), 40)
        self.assertEqual(trace["measurement"]["invalid_points"], [])
        self.assertEqual(trace["selection"]["status"], "selected")
        E = trace["selection"]["E"]
        law = ds.effective_law(E)
        self.assertEqual(E, trace["selection"]["E"])
        self.assertIn(trace["selection"]["edge_status"],
                      ("lower_edge", "inside", "upper_edge"))
        self.assertEqual(trace["delta"]["status"], "supported")
        self.assertTrue(trace["delta"]["support_checks"])
        self.assertIn("delta", trace["brackets"])
        self.assertEqual(trace["delta"]["deep_cut_activation"], 0.0)
        self.assertEqual(
            [a["alpha"] for a in trace["delta"]["deep_cut_activations"]], [0.0, 0.0])
        self.assertFalse(trace["delta"]["deep_cut_correction_applied"])
        prov = trace["delta"]["deep_cut_provenance"]
        self.assertEqual([t["name"] for t in prov["terms"]],
                         ["deep_scoop_gain_extended", "mixed_and_persistent_tail"])
        self.assertEqual(prov["terms"][0]["dev_shape_ids"][:4],
                         ["DEV_NEG_00", "DEV_NEG_01", "DEV_NEG_02", "DEV_NEG_03"])
        self.assertEqual(prov["terms"][0]["asset_pin_sha256"],
                         "a88378d019ac6bce8510550950b93d7c1fe04d8ffee528d3f284b1755ade5c15")
        self.assertEqual(prov["terms"][1]["asset_pin_sha256"],
                         "b0887a5d9c2a79c6990b24ec1142335742fee7287782a3e90454c322eb00ad40")
        self.assertIn("ss(m_tail", prov["terms"][0]["activation_formula"])
        self.assertIn("alpha_drive=a_mixed+a_tail-a_mixed*a_tail",
                      prov["terms"][1]["activation_formula"])
        self.assertGreaterEqual(len(prov["terms"][0]["measured_delta_digests"]), 4)
        self.assertIn("knees", trace["brackets"])
        self.assertIn("base", trace["brackets"])
        record_trace = trace["record"]
        self.assertEqual(record_trace["status"], "supported")
        self.assertFalse(record_trace["lab_only_upper_band_cap"])
        self.assertTrue(record_trace["shipping_protection_compliant"])
        self.assertTrue(trace["headroom"]["requested_safe"])
        self.assertTrue(trace["headroom"]["decoded_safe"])
        self.assertFalse(trace["headroom"]["lab_only_upper_band_cap"])
        self.assertFalse(trace["headroom"]["volume_trim_applied"])
        self.assertFalse(trace["headroom"]["fixed_rescue"])
        self.assertFalse(trace["headroom"]["half_db_adjustment"])
        self.assertFalse(trace["headroom"]["native_watch"])
        actual = trace["controls"]["actual"]
        self.assertEqual(actual["written_gain"], law.written_gain)
        self.assertEqual(actual["ds"], law.ds)
        self.assertEqual(actual["definition"], 8192)
        self.assertEqual(actual["definition_linked"], 8192)
        self.assertEqual(actual["gate"], 10100)
        self.assertEqual(actual["amp_volume"], 7160)
        self.assertEqual(actual["rig_volume"], 8192)
        self.assertEqual(actual["route_controls"], [1, 1, 1])
        self.assertEqual(actual["unit_1408_0"], 1)
        self.assertEqual(actual["invariant_fingerprint"], C80_PIN)
        self.assertEqual(actual["bank_sha256"]["0x31"],
                         "45553bc88c9445e87424caaa1c4c7c84286296c6efcb37faf150865f3a487641")
        self.assertEqual(actual["bank_sha256"]["0x41"],
                         "276afdc6ce663a40fde1d20e4c48e99f871a83fac3bc7a6e3df912a5cbee52ad")
        self.assertTrue(trace["banks"]["unchanged"]["0x31"])
        self.assertTrue(trace["banks"]["unchanged"]["0x41"])
        # composition uses the mapped neutral base + delta and clean offsets once
        base_vals = trace["base"]["values"]
        delta_vals = trace["delta"]["delta_db"]
        flat = [0.0] + [base_vals[k] + delta_vals[k] for k in range(1, 256)]
        expected_record = record.compose_record(
            list(self.rendered.p_nam),
            {"p_flat_db": flat, "level_offset_db": 0.0, "shelf_db": 0.0})
        self.assertEqual(applied.attempt.record, expected_record)
        # stock objects untouched
        self.assertEqual(self.stock.attempt.record, stock_record)
        self.assertEqual(self.stock.attempt.table["param_units"], stock_params)
        self.assertIsNone(getattr(self.stock, "single_cell", None))
        # delivered build + report
        report = self._report(self.loaded, applied)
        self.assertEqual(report["single_cell"]["status"], "applied")
        self.assertEqual(report["single_cell"]["effective_method"], "single_cell")
        self.assertEqual(report["single_cell"]["requested_method"],
                         "single_cell_v2_opt_in")
        self.assertEqual(report["single_cell"]["delta"]["deep_cut_activation"], 0.0)
        self.assertIn("deep_cut_provenance", report["single_cell"]["delta"])
        self.assertEqual(
            [a["alpha"] for a in report["single_cell"]["delta"]["deep_cut_activations"]],
            [0.0, 0.0])
        self.assertIsNotNone(report["single_cell"]["verification"]["final"])
        self.assertNotIn("dense_drive", report)
        self.assertEqual(report["record"]["source"], "single_cell")
        self.assertEqual(report["record_policy"]["per_source_correction"], True)
        self.assertEqual(report["ds"], law.ds)
        self.assertEqual(report["table"]["cell"], "clean")
        self.assertEqual(report["gain"]["mode"], "fixed")
        self.assertEqual(report["gain"]["value"], law.written_gain)
        self.assertEqual(report["drive"]["id"], "dense_drive_v2_single_cell")
        self.assertEqual(report["operating_point"]["effective_gain_mode"],
                         "single_cell")
        self.assertEqual(report["operating_point"]["cell"]["chosen"], "clean")
        self.assertIsNone(report["headroom"])
        curve = applied.attempt.record
        self.assertEqual(report["record"]["min_db"], round(min(curve[1:]), 4))
        self.assertEqual(report["record"]["max_db"],
                         round(record.record_peak_db(curve), 4))
        prov_text = self.loaded.prov_path.read_text()
        self.assertIn("drive=single_cell", prov_text)
        self.assertIn("single_cell=applied", prov_text)
        self.assertTrue(self.loaded.out.is_file())
        self.assertEqual(report["output"]["sha256"], _sha(self.loaded.out))
        # final file readback verifies
        sc.verify_single_cell_candidate(self.loaded.out,
                                        applied.single_cell_readback)

    def test_shifted_segment_and_law_controls(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 12925)
        applied = self._apply(
            meas, rendered=rendered_for(self.cal, "C80", 12925))
        trace = applied.single_cell
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        E = trace["selection"]["E"]
        self.assertGreater(E, 12000)
        law = ds.effective_law(E)
        self.assertGreater(law.ds, 8192)
        self.assertEqual(trace["controls"]["actual"]["ds"], law.ds)
        self.assertEqual(trace["controls"]["actual"]["written_gain"],
                         law.written_gain)
        self.assertEqual(trace["delta"]["used_knots"], [12000])
        self.assertEqual(trace["delta"]["bracket"][0], 12000)
        self.assertEqual(trace["delta"]["exact_gain"], False)
        self.assertTrue(trace["verification"]["candidate_preview"][
            "operating_settings_ok"])
        sc.verify_single_cell_candidate(self.loaded.out if self.loaded.out.is_file()
                                        else self._rebuild_candidate(applied),
                                        applied.single_cell_readback)

    def _rebuild_candidate(self, applied):
        # helper to produce a candidate rig for verification tests
        out = self.loaded.work / "candidate-check.krig"
        a = applied.attempt
        rep = converter.build_rig(
            a.record, a.table, self.loaded.container_path, out,
            cab_row=applied.cab_row, drive=applied.drive_entry,
            gain_override=a.gain_override, gate=10100,
            companion_flat=(applied.single_cell["route"] == "Direct"))
        converter.verify(out, a.record, a.table, rep, cab_row=applied.cab_row,
                         drive=applied.drive_entry)
        return out

    def test_upper_edge_selection_and_shifted_segment_support(self):
        meas = measurement_at_grid_gain(self.cal, "C80", 13500)
        applied = self._apply(
            meas, rendered=rendered_for(self.cal, "C80", 13500))
        trace = applied.single_cell
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        self.assertEqual(trace["selection"]["E"], 13500)
        self.assertEqual(trace["selection"]["edge_status"], "upper_edge")
        law = ds.effective_law(13500)
        self.assertEqual(trace["controls"]["actual"]["ds"], law.ds)
        self.assertEqual(trace["controls"]["actual"]["written_gain"],
                         law.written_gain)
        self.assertEqual(trace["delta"]["used_knots"], [12000])
        self.assertTrue(trace["verification"]["candidate_preview"][
            "operating_settings_ok"])

    def test_zero_drive_exact_zero_and_repeat_builds_deterministic(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000, drive_db=0.0)
        first = self._apply(meas)
        trace = first.single_cell
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        self.assertEqual(trace["selection"]["E"], 6000)
        self.assertEqual(trace["selection"]["edge_status"], "lower_edge")
        self.assertTrue(trace["drive"]["zero_drive"])
        self.assertTrue(all(v == 0.0 for v in trace["delta"]["delta_db"]))
        first_rb = first.single_cell_readback
        # repeat apply: same readback banks/params
        req2, loaded2, rendered2, stock2 = make_case(
            "high", 6000, tmp=Path(self._tmp.name) / "repeat")
        req2 = replace(req2, single_cell=True, nam=self.syn_nam,
                       di=self.syn_di)
        loaded2 = nsw(
            loaded2, req=replace(loaded2.req, single_cell=True, nam=self.syn_nam,
                                 di=self.syn_di))
        rendered2 = rendered_for(self.cal, "C80", 6000)
        second = converter.apply_single_cell(
            req2, loaded2, rendered2, stock2, calibration=self.cal,
            measure=lambda *a, **k: meas)
        rb2 = second.single_cell_readback
        self.assertEqual(first_rb["banks"], rb2["banks"])
        self.assertEqual(first_rb["params"], rb2["params"])
        self.assertEqual(first_rb["candidate_record"], rb2["candidate_record"])
        self.assertEqual(first.single_cell["record"]["reproducible_twice"], True)

    def test_support_failure_falls_back_with_trace_and_no_build(self):
        knees = list(v2.predict_knees_v2(self.cal, "C80", 6000).values)
        knees[18] -= 20.0  # drive +20 dB spike at bin k=20: encodable, outside support
        points = tuple(
            dt.KneePoint(k=k, hz=BIN_HZ * k, status="ok", knee_dbfs=float(knees[i]),
                         reason=None, quality_flags=(), stimulus_digest=None)
            for i, k in enumerate(dt.KNEE_BINS))
        meas = _measurement(points)

        def build(*a, **k):
            raise AssertionError("candidate build must not run on support fallback")

        dec = sc.apply(self.req, self.loaded, self.rendered, self.stock,
                       calibration=self.cal, measure=lambda *a, **k: meas,
                       build_rig_fn=build, verify_fn=lambda *a, **k: None,
                       work=self.loaded.work,
                       container_path=self.loaded.container_path)
        self.assertFalse(dec.applied)
        self.assertIs(dec.replacement, self.stock)
        self.assertEqual(dec.trace["status"], "fallback")
        self.assertEqual(dec.trace["fallback"], True)
        self.assertTrue(dec.trace["reason"].startswith("support_"), dec.trace["reason"])
        self.assertEqual(dec.trace["delta"]["status"], "unsupported")
        self.assertTrue(dec.trace["delta"]["support_checks"])
        self.assertIsNotNone(dec.trace["delta"]["first_failing_coordinate"])

    def test_invalid_knees_fall_back_and_fatal_or_malformed_measurement_refuses(self):
        base_points = list(_points_from_knees(
            v2.predict_knees_v2(self.cal, "C80", 6000).values))
        bad = replace(base_points[0], status="no_knee", knee_dbfs=None,
                      reason="no_knee_slope_crossing")
        invalid_meas = dt.DenseMeasurement(
            points=tuple([bad] + base_points[1:]),
            protocol_digest=v2.PROTOCOL_SHA256,
            source_digest=_sha(self.syn_nam),
            core_digest="1" * 64, cache_provenance={})
        dec = self._apply(invalid_meas)
        self.assertEqual(dec.single_cell["status"], "fallback")
        self.assertEqual(dec.single_cell["reason"],
                         "incomplete_or_invalid_source_knees")
        self.assertIn(bad.k, dec.single_cell["selection"]["source_invalid_bins"])
        self.assertEqual(dec.single_cell["selection"]["status"], "refused")
        # fatal point reason -> explicit refusal
        fatal = replace(base_points[0], status="error", knee_dbfs=None,
                        reason="renderer_failed")
        fatal_meas = dt.DenseMeasurement(
            points=tuple([fatal] + base_points[1:]),
            protocol_digest=v2.PROTOCOL_SHA256,
            source_digest=_sha(self.syn_nam),
            core_digest="1" * 64, cache_provenance={})
        with self.assertRaisesRegex(Refusal, "NAM measurement failed"):
            self._apply(fatal_meas)
        # malformed shape / wrong protocol / wrong source digest
        wrong_proto = replace(invalid_meas, protocol_digest="0" * 64)
        with self.assertRaisesRegex(Refusal, "invalid NAM measurement"):
            self._apply(wrong_proto)
        wrong_source = replace(invalid_meas, source_digest="0" * 64)
        with self.assertRaisesRegex(Refusal, "invalid NAM measurement"):
            self._apply(wrong_source)
        with self.assertRaisesRegex(Refusal, "invalid NAM measurement"):
            self._apply(SimpleNamespace(points=()))

    def test_default_measure_uses_dense_measurement_cached_call_once(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        calls = []

        def fake_measure(nam, *, nam_rate, work, nam_core=None):
            calls.append((Path(nam), nam_rate, Path(work), nam_core))
            return meas

        with mock.patch.object(sc.dense_measurement, "measure_dense_knees",
                               side_effect=fake_measure):
            applied = converter.apply_single_cell(
                self.req, self.loaded, self.rendered, self.stock,
                calibration=self.cal)
        self.assertEqual(applied.single_cell["status"], "applied",
                         applied.single_cell.get("reason"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], (self.syn_nam, 48000, self.loaded.work, None))
        self.assertEqual(applied.single_cell["runtime"]["measurement_cache"], {})

    def test_measurement_called_once_only_when_relevant(self):
        calls = []
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)

        def measure(*a, **k):
            calls.append((a, k))
            return meas

        dec = self._apply(meas, measure_call=measure)
        self.assertEqual(dec.single_cell["status"], "applied")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["nam_rate"], 48000)
        self.assertEqual(calls[0][1]["nam_core"], None)
        # Direct real asset: coefficient policy fallback before measurement
        with tempfile.TemporaryDirectory() as td, \
                synthetic_inputs(Path(td) / "syn") as (nam, di):
            req, loaded, stock = make_direct_case(td, nam=nam, di=di)
            rendered = rendered_for(self.cal, "Direct", 6000)
            calls.clear()

            def measure_must_not(*a, **k):
                calls.append(1)
                raise AssertionError("measurement not relevant for route fallback")

            dec2 = converter.apply_single_cell(
                req, loaded, rendered, stock, calibration=self.cal,
                measure=measure_must_not)
            self.assertEqual(dec2.single_cell["status"], "fallback")
            self.assertEqual(dec2.single_cell["reason"], "route_delta_fallback")
            self.assertEqual(calls, [])

    def test_protection_and_range_refusals_fall_back_without_lab_cap(self):
        base = v2.predict_base_v2(self.cal, "C80", 6000)
        for residual, reason in ((30.0, "candidate_protection_required"),
                                 (60.0, "candidate_record_range_exceeded")):
            with self.subTest(residual=residual):
                p_nam = list(base.values)
                for k in range(1, 256):
                    p_nam[k] += residual
                rendered = SimpleNamespace(p_nam=p_nam)
                meas = measurement_at_asset_gain(self.cal, "C80", 6000)
                dec = self._decide(meas, rendered=rendered)
                self.assertEqual(dec.trace["status"], "fallback")
                self.assertEqual(dec.trace["reason"], reason)
                self.assertFalse(dec.trace["record"]["lab_only_upper_band_cap"])
                self.assertFalse(
                    bool(dec.trace["record"].get("shipping_protection_compliant")))
                self.assertFalse(dec.trace["headroom"]["lab_only_upper_band_cap"])
                self.assertFalse(dec.trace["headroom"]["fixed_rescue"])
                self.assertFalse(dec.trace["headroom"]["half_db_adjustment"])
                self.assertIs(dec.replacement, self.stock)

    def test_shipping_upper_cap_at_or_above_11khz_applies_without_lab_cap(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        base = v2.predict_base_v2(self.cal, "C80", 6000)
        # Peak above 26 dB only at k=128 (11025 Hz): shipping cap clamps to 26.
        p_hi = list(base.values)
        for k in range(1, 256):
            p_hi[k] += 1.0
        p_hi[128] += 30.0
        dec = self._decide(meas, rendered=SimpleNamespace(p_nam=p_hi))
        trace = dec.trace
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        rec = trace["record"]
        self.assertTrue(rec["shipping_upper_band_cap"])
        self.assertFalse(rec["lab_only_upper_band_cap"])
        self.assertTrue(rec["shipping_protection_compliant"])
        self.assertGreater(rec["requested_curve_db"][128], 26.0)
        self.assertEqual(rec["used_curve_db"][128], 26.0)
        self.assertEqual(len(rec["cap_edits"]), 1)
        self.assertEqual(rec["cap_edits"][0]["k"], 128)
        self.assertEqual(rec["cap_edits"][0]["after"], 26.0)
        self.assertEqual(rec["cap_provenance"]["cap_policy"],
                         "shipping_upper_band_cap_ge_11khz_26db")
        self.assertTrue(trace["headroom"]["shipping_upper_band_cap"])
        self.assertFalse(trace["headroom"]["lab_only_upper_band_cap"])
        self.assertTrue(trace["headroom"]["decoded_safe"])
        # k=127 (10938.5 Hz) is below 11 kHz: still refused, never capped.
        p_edge = list(base.values)
        for k in range(1, 256):
            p_edge[k] += 1.0
        p_edge[127] += 30.0
        dec2 = self._decide(meas, rendered=SimpleNamespace(p_nam=p_edge))
        self.assertEqual(dec2.trace["status"], "fallback")
        self.assertEqual(dec2.trace["reason"], "candidate_protection_required")

    def test_corrupt_and_missing_asset_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            tampered = Path(td) / "dense_drive_v2.json"
            raw = bytearray(V2_ASSET.read_bytes())
            pos = raw.find(b'"asset_version"')
            raw[pos + 1] = ord("Z") if raw[pos + 1] != ord("Z") else ord("Y")
            tampered.write_bytes(bytes(raw))
            with self.assertRaises(dd.DenseCalibrationError):
                sc.load_calibration_asset(tampered)
            with self.assertRaises(dd.DenseCalibrationError):
                sc.load_calibration_asset(Path(td) / "missing.json")
            with self.assertRaises(dd.DenseCalibrationError):
                sc.load_calibration_asset(V2_ASSET, expected_sha256="0" * 64)
            meas = measurement_at_asset_gain(self.cal, "C80", 6000)
            with self.assertRaisesRegex(Refusal, "single cell calibration"):
                sc.apply(self.req, self.loaded, self.rendered, self.stock,
                         asset_path=tampered, build_rig_fn=converter.build_rig,
                         verify_fn=converter.verify,
                         measure=lambda *a, **k: meas,
                         work=self.loaded.work,
                         container_path=self.loaded.container_path)
            with self.assertRaisesRegex(Refusal, "single cell calibration"):
                sc.apply(self.req, self.loaded, self.rendered, self.stock,
                         calibration={"schema": "bad"},
                         build_rig_fn=converter.build_rig,
                         verify_fn=converter.verify,
                         measure=lambda *a, **k: meas,
                         work=self.loaded.work,
                         container_path=self.loaded.container_path)

    def test_tampered_readback_rejected_for_every_bank_and_control(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        applied = self._apply(meas)
        self.assertEqual(applied.single_cell["status"], "applied")
        readback = applied.single_cell_readback
        good = self._rebuild_candidate(applied)
        sc.verify_single_cell_candidate(good, readback)
        for bank in (0x11, 0x21, 0x31, 0x41):
            with self.subTest(kind="bank", bank=hex(bank)):
                bad = good.with_name(f"bad-{bank}.krig")
                bad.write_bytes(good.read_bytes())
                mutate_bank_block(bad, bank)
                with self.assertRaisesRegex(Refusal, "read-back mismatch|changed"):
                    sc.verify_single_cell_candidate(bad, readback)
        params = [(1280, 4, 6001), (1280, 13, 6001), (1152, 3, 0),
                  (1152, 5, 12288), (1280, 6, 8193), (1280, 14, 8193),
                  (1280, 3, 7161), (513, 0, 8193), (1536, 0, 0),
                  (1536, 1, 0), (1536, 2, 0), (1408, 0, 0)]
        for unit, index, value in params:
            with self.subTest(kind="param", unit=unit, index=index):
                bad = good.with_name(f"bad-{unit}-{index}.krig")
                bad.write_bytes(good.read_bytes())
                cur = [int((parse_krig_events(bad)[0].get(unit) or [])[index])]
                if value == cur[0]:
                    value = value - 1
                patch_param(bad, unit, index, value)
                with self.assertRaisesRegex(Refusal, "read-back|changed|mismatch"):
                    sc.verify_single_cell_candidate(bad, readback)
        # final readback failure preserves the previous published destination
        self.loaded.out.write_bytes(b"previous-destination")
        with mock.patch.object(sc, "verify_single_cell_candidate",
                               side_effect=Refusal("forced final readback failure")), \
                self.assertRaisesRegex(Refusal, "forced final readback failure"):
            converter.build_verify_publish(self.loaded, applied, emit=lambda *a: None)
        self.assertEqual(self.loaded.out.read_bytes(), b"previous-destination")
        self.assertFalse(self.loaded.build_path.exists())

    def test_final_verification_catches_mutated_candidate_before_publish(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        applied = self._apply(meas)
        self.loaded.out.write_bytes(b"previous-destination")
        real_verify = sc.verify_single_cell_candidate

        def mutate_then_verify(path, readback):
            mutate_bank_block(path, 0x31)
            return real_verify(path, readback)

        with mock.patch.object(sc, "verify_single_cell_candidate",
                               side_effect=mutate_then_verify), \
                self.assertRaisesRegex(Refusal, "read-back mismatch|changed"):
            converter.build_verify_publish(self.loaded, applied, emit=lambda *a: None)
        self.assertEqual(self.loaded.out.read_bytes(), b"previous-destination")
        self.assertFalse(self.loaded.build_path.exists())

    def test_direct_route_real_asset_fallback_and_synthetic_applied(self):
        syn = synthetic_direct_calibration()
        with tempfile.TemporaryDirectory() as td, \
                synthetic_inputs(Path(td) / "syn") as (nam, di):
            req, loaded, stock = make_direct_case(td, nam=nam, di=di)
            rendered = rendered_for(self.cal, "Direct", 6000)
            # real approved revised asset: explicit Direct fallback, no measurement
            called = {"n": 0}

            def measure(*a, **k):
                called["n"] += 1
                raise AssertionError("not relevant")

            dec_real = converter.apply_single_cell(
                req, loaded, rendered, stock, calibration=self.cal,
                measure=measure)
            self.assertEqual(dec_real.single_cell["status"], "fallback")
            self.assertEqual(dec_real.single_cell["reason"], "route_delta_fallback")
            self.assertTrue(dec_real.single_cell["fallback"])
            self.assertEqual(dec_real.single_cell["route"], "Direct")
            self.assertEqual(called["n"], 0)
            self.assertIs(dec_real.attempt, stock.attempt)
            # synthetic Direct-supported calibration (injection only)
            meas = measurement_at_asset_gain(syn, "Direct", 6000)
            applied = converter.apply_single_cell(
                req, loaded, rendered, stock, calibration=syn,
                measure=lambda *a, **k: meas)
            trace = applied.single_cell
            self.assertEqual(trace["status"], "applied", trace.get("reason"))
            self.assertEqual(trace["route"], "Direct")
            actual = trace["controls"]["actual"]
            self.assertEqual(actual["route_controls"], [1, 1, 0])
            self.assertEqual(actual["invariant_fingerprint"], DIRECT_PIN)
            self.assertEqual(actual["bank_sha256"]["0x31"], ZERO_SHA)
            self.assertEqual(actual["bank_sha256"]["0x41"], ZERO_SHA)
            pub = converter.build_verify_publish(loaded, applied, emit=lambda *a: None)
            converter.write_report(loaded, applied, pub, emit=lambda *a: None)
            report = json.loads(loaded.json_path.read_text())
            self.assertEqual(report["single_cell"]["effective_method"], "single_cell")
            self.assertEqual(report["single_cell"]["route"], "Direct")
            self.assertIsNotNone(report["single_cell"]["verification"]["final"])
            self.assertTrue(loaded.out.is_file())
            sc.verify_single_cell_candidate(loaded.out, applied.single_cell_readback)

    def test_boundary_above_asset_maximum_and_ds_saturation_fall_back(self):
        syn = synthetic_direct_calibration()
        with tempfile.TemporaryDirectory() as td, \
                synthetic_inputs(Path(td) / "syn") as (nam, di):
            req, loaded, stock = make_direct_case(td, nam=nam, di=di)
            rendered = rendered_for(self.cal, "Direct", 6000)
            # Direct grid interpolates 13500<->15000; target 14200 > delivery 13850
            meas_hi = measurement_at_grid_gain(syn, "Direct", 14200)
            dec_hi = converter.apply_single_cell(
                req, loaded, rendered, stock, calibration=syn,
                measure=lambda *a, **k: meas_hi)
            tr = dec_hi.single_cell
            self.assertEqual(tr["status"], "fallback")
            self.assertEqual(tr["selection"]["status"], "selected")
            self.assertTrue(13850 < tr["selection"]["E"] < 14467,
                            tr["selection"]["E"])
            self.assertEqual(tr["reason"], "effective_gain_above_asset_maximum")
            # Direct grid exact 15000 -> DS saturation refusal
            meas_sat = measurement_at_grid_gain(syn, "Direct", 15000)
            dec_sat = converter.apply_single_cell(
                req, loaded, rendered, stock, calibration=syn,
                measure=lambda *a, **k: meas_sat)
            tr_sat = dec_sat.single_cell
            self.assertEqual(tr_sat["status"], "fallback")
            self.assertEqual(tr_sat["selection"]["E"], 15000)
            self.assertEqual(tr_sat["reason"], "ds_saturation_not_supported")
            self.assertIs(dec_sat.attempt, stock.attempt)
            self.assertIs(dec_hi.attempt, stock.attempt)

    def test_route_cab_integrity_failure_is_explicit(self):
        meas = measurement_at_asset_gain(self.cal, "C80", 6000)
        with mock.patch.object(sc.br, "asset_banks",
                               return_value={0x31: b"x" * 524, 0x41: b"y" * 524}), \
                self.assertRaisesRegex(Refusal, "route cabinet identity failed|cab"):
            sc.apply(self.req, self.loaded, self.rendered, self.stock,
                     calibration=self.cal, build_rig_fn=converter.build_rig,
                     verify_fn=converter.verify,
                     measure=lambda *a, **k: meas,
                     work=self.loaded.work,
                     container_path=self.loaded.container_path)

    def test_default_selected_has_no_single_cell_section(self):
        self.assertIsNone(getattr(self.stock, "single_cell", None))
        self.loaded.out.parent.mkdir(parents=True, exist_ok=True)
        # stock selection built through the normal path (no single-cell run)
        pub = converter.build_verify_publish(self.loaded, self.stock,
                                             emit=lambda *a: None)
        converter.write_report(self.loaded, self.stock, pub, emit=lambda *a: None)
        report = json.loads(self.loaded.json_path.read_text())
        self.assertNotIn("single_cell", report)


class SingleCellConverterOrder(unittest.TestCase):
    """Fallback parity and no-double-correction at the convert() call layer."""

    def _fake_stock(self, *, dense_status="skipped"):
        stock = SimpleNamespace(
            dense_correction={"status": dense_status, "reason": "test"},
            single_cell=None)
        return stock

    def _run(self, req, *, single_cell_result=None):
        calls: list[str] = []
        stock = self._fake_stock()
        loaded = SimpleNamespace(req=req, container_tmp=None)

        def load_inputs(request, *, emit=print):
            calls.append("load_inputs")
            return loaded

        def select_and_compose(loaded_, rendered, *, emit=print):
            calls.append("select")
            return stock

        def trim(selected, *, emit=print):
            calls.append("trim")
            return selected

        def headroom(loaded_, selected, *, emit=print):
            calls.append("headroom")
            return selected

        def dense(request, loaded_, rendered, selected):
            calls.append("dense")
            return selected

        def single_cell(request, loaded_, rendered, selected):
            calls.append("single_cell")
            return single_cell_result(selected) if single_cell_result else selected

        def build(loaded_, selected, *, emit=print):
            calls.append("build")
            return SimpleNamespace(selected=selected)

        def write(loaded_, selected, published, *, emit=print):
            calls.append("write")
            return 0

        with mock.patch.object(converter, "load_inputs", side_effect=load_inputs), \
                mock.patch.object(converter, "resolve_operating_point",
                                  side_effect=lambda loaded_, *, emit=print: (
                                      calls.append("resolve") or loaded_)), \
                mock.patch.object(converter, "acquire_source_signals",
                                  side_effect=lambda loaded_: (
                                      calls.append("acquire") or object())), \
                mock.patch.object(converter, "report_source_stage",
                                  side_effect=lambda loaded_, acquired, *, emit=print: (
                                      calls.append("report") or SimpleNamespace())), \
                mock.patch.object(converter, "select_and_compose",
                                  side_effect=select_and_compose), \
                mock.patch.object(converter, "apply_volume_trim", side_effect=trim), \
                mock.patch.object(converter, "apply_direct_headroom", side_effect=headroom), \
                mock.patch.object(converter, "apply_dense_drive", side_effect=dense), \
                mock.patch.object(converter, "apply_single_cell", side_effect=single_cell), \
                mock.patch.object(converter, "build_verify_publish", side_effect=build), \
                mock.patch.object(converter, "write_report", side_effect=write):
            rc = converter.convert_legacy(req, emit=lambda *a: None)
        return rc, calls

    def test_default_and_single_cell_fallback_share_original_sequence(self):
        base = replace(make_request(out=Path("/tmp/x.krig")), record_json=None)
        rc, calls = self._run(base)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["load_inputs", "resolve", "acquire", "report",
                                 "select", "trim", "headroom", "dense", "build",
                                 "write"])
        sc_req = replace(base, single_cell=True)
        fallback_trace = {"status": "fallback", "reason": "forced", "fallback": True}

        rc2, calls2 = self._run(
            sc_req,
            single_cell_result=lambda selected: nsw(selected,
                                                    single_cell=fallback_trace))
        self.assertEqual(rc2, 0)
        self.assertEqual(calls2, ["load_inputs", "resolve", "acquire", "report",
                                  "select", "single_cell", "trim", "headroom",
                                  "dense", "build", "write"])

    def test_applied_single_cell_skips_trim_headroom_and_dense(self):
        sc_req = replace(make_request(out=Path("/tmp/x.krig")), record_json=None,
                         single_cell=True)
        applied_trace = {"status": "applied", "reason": None, "fallback": False}

        rc, calls = self._run(
            sc_req,
            single_cell_result=lambda selected: nsw(selected,
                                                    single_cell=applied_trace))
        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["load_inputs", "resolve", "acquire", "report",
                                 "select", "single_cell", "build", "write"])


class SingleCellPackagingAndHygiene(unittest.TestCase):
    def test_pyproject_packages_v2_asset_and_asset_is_pinned(self):
        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn('"dense_drive_v2.json"', text)
        self.assertIn('"nam2krig.drive_data" = ["drive_correction_v1.json", '
                      '"dense_drive_v1.json", "dense_drive_v2.json", "table.json", '
                      '"rig_defaults.json", "direct_rig_assets_v1.json"]', text)
        self.assertEqual(sc.calibration_path(), V2_ASSET)
        self.assertEqual(_sha(V2_ASSET), APPROVED_DIGEST)
        loaded = sc.load_calibration_asset()
        self.assertEqual(loaded.asset_sha256, APPROVED_DIGEST)
        self.assertEqual(loaded.asset_version, "single-cell-v5")

    def test_no_private_paths_lab_imports_or_network_deps(self):
        source = (ROOT / "src" / "nam2krig" / "dense_single_cell.py").read_text()
        for needle in ("out" + "/research", "handover" + "/", "/" + "Users" + "/",
                       "http" + "://", "https" + "://"):
            self.assertNotIn(needle, source)
        tree = ast.parse(source)
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
        forbidden = ("subprocess", "socket", "urllib", "http", "requests",
                     "research", "render_krig", "native_render")
        for mod in imports:
            self.assertFalse(any(f in mod for f in forbidden), mod)
        asset = V2_ASSET.read_text()
        for needle in ("out" + "/research", "/" + "Users" + "/", "http" + "://",
                       "https" + "://", ".krig"):
            self.assertNotIn(needle, asset)
        # runtime module never calls a KRIG renderer
        self.assertNotIn("render_nam", source)
        self.assertNotIn("native_krig", source)

    def test_no_renderer_subprocess_in_single_cell_apply_seam(self):
        # The single-cell path only renders NAM knees via dense_measurement
        # (cache-aware); a fake measure proves no other subprocess is invoked.
        with tempfile.TemporaryDirectory() as td, \
                synthetic_inputs(Path(td) / "syn") as (nam, di):
            req, loaded, rendered, stock = make_case("high", 6000, tmp=td)
            req = replace(req, single_cell=True, nam=nam, di=di)
            loaded = nsw(loaded, req=replace(loaded.req, single_cell=True,
                                            nam=nam, di=di))
            cal = sc.load_calibration_asset()
            meas = measurement_at_asset_gain(cal, "C80", 6000)
            with mock.patch("subprocess.run", side_effect=AssertionError(
                    "no subprocess at the single-cell stage")), \
                    mock.patch("subprocess.Popen", side_effect=AssertionError(
                        "no subprocess at the single-cell stage")):
                dec = converter.apply_single_cell(
                    req, loaded, rendered, stock, calibration=cal,
                    measure=lambda *a, **k: meas)
            self.assertEqual(dec.single_cell["status"], "applied")


if __name__ == "__main__":
    unittest.main()
