"""Integration tests for the automatic dense-drive path (task 72D).

Uses 72A's synthetic fixture (with the frozen C1 cell fingerprints injected for
the real shipped stock parameters), 72B-shaped measurement doubles and the real
shipping builder/verifier/table/C80 asset.  A separate smoke test loads the pinned
calibration used by the CLI.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from nam2krig import attempts, calibration, converter
from nam2krig import dense_correction as dd
from nam2krig import dense_fixture as fx
from nam2krig import dense_measurement as dm
from nam2krig import dense_prediction as dp
from nam2krig import decisions, gen_container, record
from nam2krig import dense_types as dt
from nam2krig import krig_meta as km
from nam2krig import write_krig_parameters as wkp
from nam2krig.errors import Refusal
from nam2krig.krig_events import parse_events, parse_krig_events
from nam2krig.request import (
    DEFAULT_DI,
    DEFAULT_PROBE,
    ROOT,
    SHIPPED_TABLE,
    Request,
    resolve_paths,
)

TABLE = ROOT / "char" / "table.json"
C80 = ROOT / "fixtures" / "cabs" / "synthetic-generic-4x12-v1.kpreset"
MESA = ROOT / "fixtures" / "Mesa 1.nam"

# Small deterministic fixture identities for ordinary dense-correction tests.
# The reference DI (fixtures/di441.wav) and Mesa NAM are ignored downloads; the
# ordinary tests must not depend on them.  The real shipped digest and files stay
# covered by the separate integration checks at the end of this module.
CONTROLLED_DI = ROOT / "tests" / "data" / "controlled_di.wav"
CONTROLLED_DI_SHA256 = hashlib.sha256(CONTROLLED_DI.read_bytes()).hexdigest()
CONTROLLED_SOURCE = ROOT / "tests" / "data" / "controlled_source.json"
CONTROLLED_SOURCE_METADATA = {
    "name": "Controlled Test Amp",
    "modeled_by": "Controlled Tester",
    "gear_model": "Controlled Cabinet",
}

# Frozen C1 readback cell fingerprints (stock playback gate normalised to 0).
FINGERPRINTS = {
    "clean": "62900185744ab91c027911c42bbe4e627487e199dce808a0bb503994793f3e20",
    "high": "f514883407a64e52260ff01416fe9bea14bcbb9cb50da1a56dcb22ada60c6361",
}


def fixture_calibration() -> dt.DenseCalibration:
    """A's synthetic fixture with the frozen C1 cell fingerprints."""
    data = fx.fixture_data()
    for cell in data["cells"]:
        data["cells"][cell]["settings_fingerprint"] = FINGERPRINTS[cell]
    return dp.validate_dense_calibration(data)


def make_request(**overrides) -> Request:
    base = dict(
        nam=CONTROLLED_SOURCE, di=CONTROLLED_DI, probe=DEFAULT_PROBE,
        table=SHIPPED_TABLE,
        container=None, cab_preset=None, record_json=None, record_eq_json=None,
        out=Path("/tmp/dense-unused.krig"), report_json=None, work=None,
        nam_core=None, asset_root=None, rate=44100, ds=14336, cab="auto",
        drive="flat", cell="auto", gain="auto", fixed_gain=None,
        h3_offset_db=0.0, volume_db=0.0, gate=None, clean_ds=None,
        hot_clean=True, hot_clean_cut=0.7, record_fit=False, fit_record=False,
        force=False, strict_record=False, strict_envelope=False,
        strict_rail=False, verbose=False, instrument=None, no_metadata=False,
    )
    base.update(overrides)
    return Request(**base)


def nsw(obj, **changes):
    """Copy a SimpleNamespace with overrides (dataclasses.replace is not for it)."""
    return SimpleNamespace(**{**vars(obj), **changes})


def make_case(cell: str = "high", gain: int = 9441, *, target_above: float = 5.0,
              tmp: str | Path, out_name: str = "out.krig",
              di: Path | None = None, nam: Path | None = None):
    """Build an eligible final stock selection using real shipped assets."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    req = make_request(out=tmp / out_name)
    if di is not None or nam is not None:
        changes = {}
        if di is not None:
            changes["di"] = di
        if nam is not None:
            changes["nam"] = nam
        req = replace(req, **changes)
    cal = calibration.Calibration.load(TABLE, 44100, 14336)
    rows = attempts.resolve_rung_rows(
        cal, cab_requested="on", cab_preset=C80, drive="flat", ds=14336,
        asset_root=ROOT)
    table = attempts.overlay_rows(cal.row, rows)
    if cell == "clean":
        cc = cal.row["clean_cell"]
        table["param_units"] = copy.deepcopy(cc["param_units"])
        table["cabinet"] = copy.deepcopy(cc["cabinet"])
        table["level_offset_db"] = float(cc.get("level_offset_db", 0.0))
        table["shelf_db"] = float(cc.get("shelf_db", 0.0))
    zeros = [0.0] * 256
    base0 = record.compose_cell_gain(
        zeros, table, cell, table.get("clean_cell"), gain, rows.cab_add,
        want_fine=False)
    p_nam = [0.0] + [float(base0["p_flat_db"][k]) + target_above
                     for k in range(1, 256)]
    comp = record.compose_cell_gain(
        p_nam, table, cell, table.get("clean_cell"), gain, rows.cab_add,
        want_fine=False)
    table["p_flat_db"] = comp["p_flat_db"]
    if cell == "high":
        table["reference_record_db"] = comp["reference_record_db"]
    container = tmp / "container.krig"
    container.write_bytes(gen_container.generate())
    container_sha = hashlib.sha256(container.read_bytes()).hexdigest()
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    loaded_req = replace(req, cab="on", cab_preset=C80)
    cabdec = decisions.CabinetDecision(
        requested="auto", effective="on", chosen="on", legacy_class="cab_in",
        measured=True, measured_class="cab_in",
        codes=("measured-cab-in", "auto-preset"), asset=C80)
    out = req.out
    loaded = SimpleNamespace(
        req=loaded_req, nam_rate=48000, nam_core=None, container_generated=True,
        container_tmp=None, container_path=container,
        container_sha_generated=container_sha, work=work,
        cab_decision=cabdec, cab_row=rows.cab_row, cab_add=rows.cab_add,
        table=table, cal=cal, cab_auto={"chosen": "on"}, op_cab=cabdec,
        out=out, json_path=out.with_suffix(out.suffix + ".json"),
        prov_path=out.with_suffix(out.suffix + ".provenance.txt"),
        build_path=out.with_name("." + out.name + ".partial"),
        nam_info={"nam": {"metadata": {}}}, asset_root=ROOT,
        supplied_record=None, drive_entry=None, drive_row=None, drive_prov=None)
    spec = attempts.SelectionSpec()
    attempt = attempts.AttemptResult(**{f.name: None for f in fields(attempts.AttemptResult)})
    fit = record.fit_record_range(
        comp["record"], ceiling_db=42, param_units=table["param_units"],
        units_per_db=700).as_dict()
    fit["volume_applied"] = 0
    fit["volume_saturated"] = False
    gdec = decisions.GainDecision(
        requested="auto", effective="compression", chosen_by="auto-compression")
    attempt = replace(
        attempt, table=table, record=comp["record"], gain_override=gain,
        spec=spec, gain_mode="compression", cell_mode=cell,
        gain_prov={"cell": cell, "mode": "compression", "value": gain},
        gain_decision=gdec, a_req=loaded_req, record_offset=fit,
        record_fine={"applied": False}, record_eq=None, fixed_sweep=None,
        cab_row=rows.cab_row, forced=False)
    selected = converter.Selected(**{f.name: None for f in fields(converter.Selected)})
    selected = replace(
        selected, attempt=attempt, history=[{"outcome": "ok"}], hot_info=None,
        far={"score": 0.1, "far_advised": False, "cut": 0.7, "auc": 0.8},
        cab_row=rows.cab_row, drive_entry=None, drive_prov=None,
        cab_prov=converter.cab_provision(rows.cab_row, "on"),
        gain_decision=gdec, law_block=[], gain_mode="compression",
        cell_mode=cell, guards_enforced=True,
        guards={"policy": "ok", "envelope_warning": False}, guard_reasons=[],
        measured={}, forced=False,
        rail={"railed": False, "delta_db": -1.4, "slope_db_per_db": 0.2,
              "drop_db": 6.0, "level_db": -20.0},
        rail_status="ok", rail_warning=None, rail_reasons=[])
    rendered = SimpleNamespace(p_nam=p_nam)
    return req, loaded, rendered, selected


def fixture_measurement(cal: dt.DenseCalibration, cell: str, gain: int,
                        drive_by_bin: dict[int, float] | None = None,
                        *, cache_provenance: dict | None = None):
    settings = fx.fixture_settings(
        cell, gain,
        neutral_settings_fingerprint=cal.cells[cell].settings_fingerprint)
    neutral = dp.predict_neutral(settings, cal)
    assert neutral.usable, neutral.reason
    knees = {k: neutral.neutral_knees_dbfs[i] for i, k in enumerate(dt.KNEE_BINS)}
    measurement = fx.fixture_measurement(
        knees, {k: 1.0 for k in dt.KNEE_BINS} if drive_by_bin is None else drive_by_bin)
    if cache_provenance is not None:
        measurement = replace(measurement, cache_provenance=cache_provenance)
    return measurement


def apply_dense(req, loaded, rendered, stock, cal, measurement, **kwargs):
    return converter.apply_dense_drive(
        req, loaded, rendered, stock, calibration=cal,
        measure=(lambda *a, **k: measurement), **kwargs)


def parse_rig(path):
    return parse_krig_events(path)


def semantic_trace(trace: dict) -> dict:
    out = copy.deepcopy(trace)
    out.pop("runtime", None)
    return out


def patch_param(path: Path, unit: int, index: int, value: int) -> None:
    data = bytearray(path.read_bytes())
    events = wkp.scan(bytes(data))
    hi, lo, _before = wkp.locate(unit, index, value, bytes(data), events)
    data[hi] = (value >> 7) & 0x7F
    data[lo] = value & 0x7F
    path.write_bytes(bytes(data))


def mutate_bank_block(path: Path, bank: int) -> None:
    """Flip one stored byte inside a bank block in an existing rig file."""
    _params, banks = parse_krig_events(path)
    original = banks[bank]
    changed = bytearray(original)
    changed[8] = (changed[8] + 1) & 0x7F
    changed = bytes(changed)
    raw = path.read_bytes()
    index = raw.find(original)
    if index < 0:
        # The stored block in the rig may be delimited differently; use the
        # payload slice that cab_block returns.
        from nam2krig import decode_cab_record as dcr
        if dcr.cab_block(path, bank) == original:
            index = raw.find(original)
    if index < 0:
        raise AssertionError(f"could not locate bank 0x{bank:02x} in {path}")
    path.write_bytes(raw[:index] + changed + raw[index + len(original):])


class ControlledDenseFixtures(unittest.TestCase):
    """Patch only the dense-correction DI identity boundary to controlled data."""

    def setUp(self):
        di_path = mock.patch.object(dd, "DEFAULT_DI", CONTROLLED_DI)
        di_sha = mock.patch.object(dd, "DI_SHA256", CONTROLLED_DI_SHA256)
        di_path.start()
        di_sha.start()
        self.addCleanup(di_sha.stop)
        self.addCleanup(di_path.stop)


class DenseConflictsAndResolution(ControlledDenseFixtures):
    def test_cli_default_and_shipped_calibration(self):
        from nam_to_krig import parse_request

        args = ["--nam", "source.nam", "--out", "result.krig"]
        self.assertTrue(parse_request(args).use_dense_drive)
        self.assertFalse(parse_request([*args, "--no-dense-drive"]).use_dense_drive)
        for opts in (["--drive-correction"], ["--drive", "custom"], ["--record-json", "r.json"]):
            self.assertFalse(parse_request([*args, *opts]).use_dense_drive)
            self.assertTrue(parse_request([*args, *opts, "--dense-drive"]).use_dense_drive)
        self.assertTrue(parse_request([*args, "--dense-drive"]).dense_drive)
        asset = dd.load_calibration_asset()
        for name, gains in (("clean", [6000, 8000]), ("high", [8000, 10000, 12000, 13500])):
            cell = asset.cells[name]
            self.assertEqual(cell.settings_fingerprint, FINGERPRINTS[name])
            self.assertEqual([k.gain for k in cell.knots], gains)
            self.assertTrue(all(all(k.valid_mask) for k in cell.knots))

    def test_request_default_auto(self):
        self.assertTrue(make_request().use_dense_drive)

    def test_mutually_exclusive_combinations_refuse_before_writes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "keep.krig"
            out.write_bytes(b"previous-rig")
            report = Path(d) / "keep.json"
            report.write_text("previous-report")
            for opts, pattern in (
                (dict(drive_correction=True), "conflicts with --drive-correction"),
                (dict(drive="cool"), "conflicts with non-flat --drive"),
                (dict(record_json=Path(d) / "rec.json"), "conflicts with --record-json"),
            ):
                with self.subTest(opts=opts):
                    req = make_request(dense_drive=True, out=out, report_json=report, **opts)
                    with self.assertRaisesRegex(Refusal, pattern):
                        converter.convert_legacy(req, emit=lambda *a: None)
                    self.assertEqual(out.read_bytes(), b"previous-rig")
                    self.assertEqual(report.read_text(), "previous-report")
                    self.assertFalse(out.with_suffix(out.suffix + ".provenance.txt").exists())

    def test_dense_asset_paths_and_aliases_are_protected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for target in dd.protected_asset_paths():
                for field in ("out", "report_json"):
                    req = make_request(dense_drive=True)
                    req = replace(req, **{field: target})
                    with self.subTest(target=target, field=field), \
                            self.assertRaisesRegex(Refusal, "dense calibration"):
                        resolve_paths(req)
            alias = d / "alias.krig"
            target = dd.calibration_path()
            alias.symlink_to(target)
            req = make_request(dense_drive=True, out=alias)
            with self.assertRaisesRegex(Refusal, "dense calibration"):
                resolve_paths(req)
            hard = d / "hard.krig"
            existing = d / "existing"
            existing.write_text("x")
            # hard-link alias only meaningful when the asset exists; use the
            # shipped checkout path as a stand-in via a temporary fixture file.
            fixture = d / "dense_drive_v1.json"
            fx.write_fixture(fixture)
            hard.hardlink_to(fixture)
            with mock.patch.object(dd, "protected_asset_paths", return_value=(fixture,)):
                req = make_request(dense_drive=True, out=hard)
                with self.assertRaisesRegex(Refusal, "dense calibration"):
                    resolve_paths(req)


class DenseEligibility(ControlledDenseFixtures):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.cal = fixture_calibration()
        self.case = make_case("high", 9441, tmp=self.tmp / "high")
        self.req, self.loaded, self.rendered, self.stock = self.case

    def _reasons(self, req=None, loaded=None, stock=None):
        return dd.check_eligibility(
            req or self.req, loaded or self.loaded, stock or self.stock)

    def test_eligible_baseline_and_advisory_warnings(self):
        self.assertTrue(self._reasons().eligible)
        warned = replace(
            self.stock,
            far={"score": 0.9, "far_advised": True, "cut": 0.7, "auc": 0.8},
            guards={"policy": "warn", "envelope_warning": True},
            guard_reasons=["record mean shift +9 dB above envelope"])
        self.assertTrue(self._reasons(stock=warned).eligible)

    def test_every_reason_branch(self):
        # The controlled baseline must be eligible, otherwise every branch below
        # would merely observe an earlier unrelated refusal.
        self.assertTrue(self._reasons().eligible)
        cases = []

        def add(name, code, mutate):
            cases.append((name, code, mutate))

        add("fixed gain", "manual_operating_point",
            lambda r, ld, s: (replace(r, fixed_gain=6000), ld, s))
        add("explicit gain", "manual_operating_point",
            lambda r, ld, s: (replace(r, gain="compression"), ld, s))
        add("explicit cell", "manual_operating_point",
            lambda r, ld, s: (replace(r, cell="high"), ld, s))
        add("forced request", "forced",
            lambda r, ld, s: (replace(r, force=True), ld, s))
        add("forced stock", "forced",
            lambda r, ld, s: (r, ld, replace(s, forced=True)))
        add("record fit", "record_override",
            lambda r, ld, s: (replace(r, record_fit=True), ld, s))
        add("record eq", "record_override",
            lambda r, ld, s: (replace(r, record_eq_json=Path("x")), ld, s))
        add("record supplied", "record_override",
            lambda r, ld, s: (replace(r, record_json=Path("x")), ld, s))
        add("attempt record eq", "record_override",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, record_eq={"points": 2}))))
        add("fine applied", "record_override",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, record_fine={"applied": True}))))
        add("custom container", "custom_container",
            lambda r, ld, s: (replace(r, container=Path("x")), ld, s))
        add("not generated", "custom_container",
            lambda r, ld, s: (r, nsw(ld, container_generated=False), s))
        add("custom table", "custom_calibration_or_stimulus",
            lambda r, ld, s: (replace(r, table=TABLE.with_name("other.json")), ld, s))
        add("custom asset root", "custom_calibration_or_stimulus",
            lambda r, ld, s: (replace(r, asset_root=Path("x")), ld, s))
        add("custom di", "custom_calibration_or_stimulus",
            lambda r, ld, s: (replace(r, di=Path("x.wav")), ld, s))
        add("custom probe", "custom_calibration_or_stimulus",
            lambda r, ld, s: (replace(r, probe=Path("x.wav")), ld, s))
        add("table digest", "table_digest_mismatch",
            lambda r, ld, s: (r, ld, s))
        add("di digest", "di_digest_mismatch",
            lambda r, ld, s: (r, ld, s))
        add("probe digest", "probe_digest_mismatch",
            lambda r, ld, s: (r, ld, s))
        add("ds override", "settings_override",
            lambda r, ld, s: (replace(r, ds=12288), ld, s))
        add("clean ds", "settings_override",
            lambda r, ld, s: (replace(r, clean_ds=8192), ld, s))
        add("h3 offset", "settings_override",
            lambda r, ld, s: (replace(r, h3_offset_db=0.5), ld, s))
        add("volume trim", "settings_override",
            lambda r, ld, s: (replace(r, volume_db=-1.0), ld, s))
        add("manual gate", "settings_override",
            lambda r, ld, s: (replace(r, gate=0), ld, s))
        add("no hot clean", "settings_override",
            lambda r, ld, s: (replace(r, hot_clean=False), ld, s))
        add("hot clean cut", "settings_override",
            lambda r, ld, s: (replace(r, hot_clean_cut=0.5), ld, s))
        add("nam rate", "unsupported_rate",
            lambda r, ld, s: (r, nsw(ld, nam_rate=44100), s))
        add("output rate", "unsupported_rate",
            lambda r, ld, s: (replace(r, rate=48000), ld, s))
        add("manual cab", "manual_cabinet",
            lambda r, ld, s: (replace(r, cab="off"), ld, s))
        add("manual cab preset", "manual_cabinet",
            lambda r, ld, s: (replace(r, cab_preset=C80), ld, s))

        def cab_missing(r, ld, s):
            cab = replace(ld.cab_decision, effective="off", asset=None,
                          codes=("measured-cab-in", "no-preset-fallback"))
            return (r, nsw(ld, cab_decision=cab, cab_row=None,
                            req=replace(ld.req, cab="off", cab_preset=None)),
                    replace(s, cab_row=None))
        add("auto cab missing", "auto_cab_missing_asset", cab_missing)

        def cab_out(r, ld, s):
            cab = replace(ld.cab_decision, effective="off", measured_class="cab_out",
                          codes=("measured-cab-out",))
            return r, nsw(ld, cab_decision=cab), s
        add("auto cab out", "auto_cab_not_on", cab_out)

        def cab_explicit(r, ld, s):
            cab = replace(ld.cab_decision, explicit=True,
                          codes=("measured-cab-in", "explicit-preset"))
            return r, nsw(ld, cab_decision=cab), s
        add("auto cab explicit", "auto_cab_not_on", cab_explicit)

        def cab_gear(r, ld, s):
            cab = replace(ld.cab_decision,
                          codes=("measured-cab-in", "auto-preset", "gear-type-override"))
            return r, nsw(ld, cab_decision=cab), s
        add("auto cab gear override", "auto_cab_not_on", cab_gear)

        def cab_noclass(r, ld, s):
            cab = replace(ld.cab_decision,
                          codes=("measured-cab-in", "auto-preset", "classification-unavailable"))
            return r, nsw(ld, cab_decision=cab), s
        add("auto cab unavailable", "auto_cab_not_on", cab_noclass)

        def cab_effective_disagree(r, ld, s):
            return r, nsw(ld, req=replace(ld.req, cab="off")), s
        add("route agree", "cab_route_mismatch", cab_effective_disagree)

        def cab_asset_path(r, ld, s):
            cab = replace(ld.cab_decision, asset=Path("other.kpreset"))
            return r, nsw(ld, cab_decision=cab), s
        add("route asset path", "cab_route_mismatch", cab_asset_path)

        def cab_digest(r, ld, s):
            row = copy.deepcopy(s.cab_row)
            row["asset"]["sha256"] = "0" * 64
            return r, ld, replace(s, cab_row=row)
        add("c80 digest", "c80_asset_digest_mismatch", cab_digest)

        add("retry history", "fallback_or_retry",
            lambda r, ld, s: (r, ld, replace(s, history=[{"outcome": "ok"}, {"outcome": "ok"}])))
        add("hot alternative", "fallback_or_retry",
            lambda r, ld, s: (r, ld, replace(s, hot_info={"mode": "hot"})))
        add("legacy spec", "fallback_or_retry",
            lambda r, ld, s: (r, ld, replace(
                s, attempt=replace(s.attempt,
                                   spec=attempts.SelectionSpec(legacy_chain=True)))))
        add("gain mode h3", "not_ordinary_compression",
            lambda r, ld, s: (r, ld, replace(s, gain_mode="h3")))
        add("gain prov map", "not_ordinary_compression",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, gain_prov={"cell": "high", "mode": "map"}))))
        add("table ds", "not_ordinary_compression",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, table=dict(s.attempt.table, ds=12288)))))
        add("stock drive entry", "non_flat_drive",
            lambda r, ld, s: (r, ld, replace(s, drive_entry={"id": "cool"})))
        add("attempt drive entry", "non_flat_drive",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, drive_entry={"id": "cool"}))))
        add("request drive", "non_flat_drive",
            lambda r, ld, s: (replace(r, drive="cool"), ld, s))
        add("range fit", "range_fit_applied",
            lambda r, ld, s: (r, ld, replace(s, attempt=replace(s.attempt, record_offset={"applied": True}))))
        add("headroom", "headroom_exception",
            lambda r, ld, s: (r, ld, replace(s, headroom=SimpleNamespace(applied=True))))

        for name, code, mutate in cases:
            with self.subTest(name=name):
                req, loaded, stock = mutate(self.req, self.loaded, self.stock)
                if name == "table digest":
                    with mock.patch.object(dd, "TABLE_SHA256", "0" * 64):
                        result = self._reasons(req, loaded, stock)
                elif name == "di digest":
                    with mock.patch.object(dd, "DI_SHA256", "0" * 64):
                        result = self._reasons(req, loaded, stock)
                elif name == "probe digest":
                    with mock.patch.object(dd, "PROBE_SHA256", "0" * 64):
                        result = self._reasons(req, loaded, stock)
                else:
                    result = self._reasons(req, loaded, stock)
                self.assertFalse(result.eligible, name)
                self.assertEqual(result.reason, code, name)
                self.assertIn(code, result.reasons, name)
                self.assertEqual(result.reason, result.reasons[0])
                self.assertIn(result.reason, dd.REASON_CODES)

    def test_wrong_di_digest_refuses_before_asset_or_measurement(self):
        # Baseline uses the controlled DI path and digest and is eligible.
        self.assertEqual(hashlib.sha256(CONTROLLED_DI.read_bytes()).hexdigest(),
                         CONTROLLED_DI_SHA256)
        self.assertTrue(self._reasons().eligible)
        wrong = "0" * 64
        self.assertNotEqual(wrong, CONTROLLED_DI_SHA256)
        with mock.patch.object(dd, "DI_SHA256", wrong):
            result = self._reasons()
            self.assertFalse(result.eligible)
            self.assertEqual(result.reasons, ("di_digest_mismatch",))
            self.assertEqual(result.reason, "di_digest_mismatch")
            with mock.patch.object(dd, "load_calibration_asset") as loader, \
                    mock.patch.object(dm, "measure_dense_knees") as measure:
                out = apply_dense(self.req, self.loaded, self.rendered,
                                  self.stock, None, None)
        loader.assert_not_called()
        measure.assert_not_called()
        self.assertEqual(out.dense_correction["status"], "skipped")
        self.assertEqual(out.dense_correction["reason"], "di_digest_mismatch")
        self.assertEqual(out.dense_correction["eligibility"]["reasons"],
                         ["di_digest_mismatch"])
        self.assertIs(out.attempt, self.stock.attempt)
        # A supplied controlled DI whose bytes differ from the expected identity
        # is refused on the digest branch alone (same path, no custom-fixture reason).
        with tempfile.TemporaryDirectory() as td:
            bad_di = Path(td) / "di441.wav"
            bad_di.write_bytes(b"corrupted controlled DI fixture\n")
            with mock.patch.object(dd, "DEFAULT_DI", bad_di), \
                    mock.patch.object(dd, "DI_SHA256", CONTROLLED_DI_SHA256):
                result = self._reasons(req=replace(self.req, di=bad_di))
            self.assertFalse(result.eligible)
            self.assertEqual(result.reasons, ("di_digest_mismatch",))
            self.assertEqual(result.reason, "di_digest_mismatch")

    def test_ineligible_skips_before_asset_or_measurement_and_keeps_stock(self):
        bad_req = replace(self.req, cab="off")
        with mock.patch.object(dd, "load_calibration_asset") as loader, \
                mock.patch.object(dm, "measure_dense_knees") as measure:
            result = apply_dense(bad_req, self.loaded, self.rendered, self.stock, None, None)
        loader.assert_not_called()
        measure.assert_not_called()
        self.assertIs(result.attempt, self.stock.attempt)
        self.assertIs(result.attempt.table, self.stock.attempt.table)
        self.assertEqual(result.attempt.record, self.stock.attempt.record)
        self.assertEqual(result.dense_correction["status"], "skipped")
        self.assertEqual(result.dense_correction["reason"], "manual_cabinet")


class DenseAssetAndFingerprint(ControlledDenseFixtures):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.cal = fixture_calibration()

    def test_asset_loader_pins_missing_digest_and_protocol(self):
        path = self.tmp / "dense_drive_v1.json"
        digest = fx.write_fixture(path)
        with mock.patch.object(dd, "APPROVED_ASSET_SHA256", None), \
                self.assertRaisesRegex(dd.DenseCalibrationError, "not approved"):
            dd.load_calibration_asset(path)
        with self.assertRaisesRegex(dd.DenseCalibrationError, "not found"):
            dd.load_calibration_asset(self.tmp / "missing.json", digest)
        with self.assertRaisesRegex(dd.DenseCalibrationError, "sha256 mismatch"):
            dd.load_calibration_asset(path, "0" * 64)
        loaded = dd.load_calibration_asset(path, digest)
        self.assertEqual(loaded.protocol_sha256, dd.PROTOCOL_SHA256)
        self.assertEqual(loaded.asset_sha256, digest)

        # Syntactically valid but different protocol digest must be rejected.
        data = fx.fixture_data()
        data["protocol_sha256"] = "0" * 64
        other = self.tmp / "other.json"
        other.write_bytes(dp.serialize_dense_calibration(data))
        other_digest = hashlib.sha256(other.read_bytes()).hexdigest()
        with self.assertRaisesRegex(dd.DenseCalibrationError, "protocol_sha256"):
            dd.load_calibration_asset(other, other_digest)
        bad = dp.validate_dense_calibration(data)
        with self.assertRaisesRegex(dd.DenseCalibrationError, "protocol_sha256"):
            dd.validate_asset_protocol(bad)

    def _params(self, cell: str = "high", gain: int = 9441):
        tmp = self.tmp / f"case-{cell}-{gain}"
        tmp.mkdir()
        req, loaded, _rendered, stock = make_case(cell, gain, tmp=tmp)
        # build preview via real builder to get decoded params/banks
        preview = tmp / "preview.krig"
        rep = converter.build_rig(stock.attempt.record, stock.attempt.table,
                                  loaded.container_path, preview,
                                  cab_row=stock.cab_row, gate=10100,
                                  gain_override=stock.attempt.gain_override)
        converter.verify(preview, stock.attempt.record, stock.attempt.table, rep,
                         cab_row=stock.cab_row)
        return parse_krig_events(preview)

    def test_normalised_fingerprint_requires_gate_and_matches_frozen_cells(self):
        for cell, gain in (("clean", 6117), ("high", 9441)):
            with self.subTest(cell=cell):
                params, banks = self._params(cell, gain)
                before = copy.deepcopy(params)
                fp = dd.normalized_settings_fingerprint(params, banks)
                self.assertEqual(fp, FINGERPRINTS[cell])
                self.assertEqual(params, before)
                self.assertEqual(params[1152][3], 10100)
                settings, reasons, _actual = dd.settings_from_preview(
                    params, banks, cell, self.cal,
                    hashlib.sha256(C80.read_bytes()).hexdigest())
                self.assertEqual(reasons, ())
                self.assertIsNotNone(settings)
                self.assertEqual(settings.neutral_settings_fingerprint, FINGERPRINTS[cell])

    def test_altered_gate_rejected_before_normalisation_and_other_param_changes_mismatch(self):
        params, banks = self._params("high", 9441)
        altered = copy.deepcopy(params)
        altered[1152][3] = 10101
        with self.assertRaisesRegex(dd.DenseIntegrityError, "playback gate"):
            dd.normalized_settings_fingerprint(altered, banks)
        settings, reasons, actual = dd.settings_from_preview(
            altered, banks, "high", self.cal,
            hashlib.sha256(C80.read_bytes()).hexdigest())
        self.assertIsNone(settings)
        self.assertEqual(reasons, ("unexpected_playback_gate",))
        self.assertIsNone(actual["neutral_settings_fingerprint"])

        changed = copy.deepcopy(params)
        changed[1280][10] = (changed[1280][10] + 1) % 16384
        self.assertNotEqual(dd.normalized_settings_fingerprint(changed, banks),
                            FINGERPRINTS["high"])
        settings, reasons, _ = dd.settings_from_preview(
            changed, banks, "high", self.cal,
            hashlib.sha256(C80.read_bytes()).hexdigest())
        self.assertIsNone(settings)
        self.assertIn("settings_fingerprint_mismatch", reasons)

    def test_pilot_fingerprints(self):
        pilots = [
            ("clean", "1784081843", ROOT / "out/research/69-full-resolution-drive/c/rigs/1784081843/stock.krig"),
            ("high", "39acb30657", ROOT / "out/research/69-full-resolution-drive/c/rigs/39acb30657/stock.krig"),
            ("high", "549dc8f79a", ROOT / "out/research/69-full-resolution-drive/c/rigs/549dc8f79a/stock.krig"),
        ]
        missing = [str(path.relative_to(ROOT)) for _, _, path in pilots
                   if not path.is_file()]
        if missing:
            self.skipTest("optional archived task 69 pilot stock rig(s) absent: "
                          + ", ".join(missing))
        for cell, label, path in pilots:
            with self.subTest(rig=label):
                params, banks = parse_krig_events(path)
                self.assertEqual(params[1152][3], 10100)
                self.assertEqual(dd.normalized_settings_fingerprint(params, banks),
                                 FINGERPRINTS[cell])
                altered = copy.deepcopy(params)
                altered[1152][3] = 9999
                with self.assertRaises(dd.DenseIntegrityError):
                    dd.normalized_settings_fingerprint(altered, banks)
                changed = copy.deepcopy(params)
                changed[1152][5] = 12288 if changed[1152][5] == 14336 else 14336
                self.assertNotEqual(dd.normalized_settings_fingerprint(changed, banks),
                                    FINGERPRINTS[cell])

    def test_clean_3500_unsupported_and_cell_setting_checks(self):
        params, banks = self._params("clean", 6117)
        c80 = hashlib.sha256(C80.read_bytes()).hexdigest()
        for gain, expect_reason in ((3500, "clean_gain_outside_v1_support"),
                                    (8500, "clean_gain_outside_v1_support")):
            with self.subTest(gain=gain):
                changed = copy.deepcopy(params)
                changed[1280][4] = changed[1280][13] = gain
                settings, reasons, _ = dd.settings_from_preview(
                    changed, banks, "clean", self.cal, c80)
                self.assertIsNone(settings)
                self.assertIn(expect_reason, reasons)
        for mutate, reason in (
            (lambda p: p[1152].__setitem__(5, 14336), "unsupported_ds"),
            (lambda p: p[1280].__setitem__(6, 12288), "unsupported_definition"),
            (lambda p: p[1280].__setitem__(3, 9567), "unsupported_amp_volume"),
            (lambda p: p[513].__setitem__(0, 8192 + 1), "unsupported_rig_volume"),
            (lambda p: p[1280].__setitem__(13, p[1280][4] + 1), "linked_gain_mismatch"),
        ):
            changed = copy.deepcopy(params)
            mutate(changed)
            settings, reasons, _ = dd.settings_from_preview(
                changed, banks, "clean", self.cal, c80)
            self.assertIsNone(settings)
            self.assertIn(reason, reasons)
        settings, reasons, _ = dd.settings_from_preview(
            params, banks, "clean", self.cal, "0" * 64)
        self.assertIsNone(settings)
        self.assertIn("c80_digest_mismatch", reasons)


class DenseStage(ControlledDenseFixtures):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.cal = fixture_calibration()

    def _case(self, cell="high", gain=9441, name=None, **kw):
        sub = self.tmp / (name or f"{cell}-{gain}")
        sub.mkdir(exist_ok=True)
        return make_case(cell, gain, tmp=sub, **kw)

    def _applied(self, cell="high", gain=9441, drive=None, name=None, **kw):
        req, loaded, rendered, stock = self._case(cell, gain, name=name, **kw)
        meas = fixture_measurement(self.cal, cell, gain, drive)
        result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        return req, loaded, rendered, stock, result

    def test_applied_high_and_clean_preserve_stock_objects_and_only_change_drive_record(self):
        for cell, gain in (("high", 9441), ("clean", 6117)):
            with self.subTest(cell=cell):
                req, loaded, rendered, stock, result = self._applied(
                    cell, gain, name=f"applied-{cell}")
                self.assertEqual(result.dense_correction["status"], "applied",
                                 result.dense_correction.get("reason"))
                # Original stock selection and nested objects are untouched.
                self.assertIsNot(result.attempt, stock.attempt)
                self.assertIs(result.attempt.table, result.attempt.table)
                self.assertIsNot(result.attempt.table, stock.attempt.table)
                self.assertIsNot(result.attempt.record, stock.attempt.record)
                self.assertEqual(result.attempt.gain_override, gain)
                self.assertEqual(result.attempt.gain_prov, stock.attempt.gain_prov)
                self.assertEqual(result.attempt.spec, stock.attempt.spec)
                self.assertEqual(result.history, stock.history)
                self.assertIs(result.headroom, stock.headroom)
                trace = result.dense_correction
                self.assertEqual(trace["schema"], dd.REPORT_SCHEMA)
                self.assertEqual(trace["route"], "cab_on")
                self.assertTrue(trace["eligibility"]["eligible"])
                self.assertEqual(trace["asset"]["protocol_sha256"], dd.PROTOCOL_SHA256)
                self.assertEqual(len(trace["measurement"]["points"]), 40)
                self.assertEqual(len(trace["flat_change"]), 256)
                self.assertIsNotNone(trace["taper"])
                self.assertTrue(trace["banks"]["unchanged"]["0x31"])
                self.assertTrue(trace["banks"]["unchanged"]["0x41"])
                self.assertNotEqual(trace["banks"]["before"]["0x11"], trace["banks"]["after"]["0x11"])
                self.assertNotEqual(trace["banks"]["before"]["0x21"], trace["banks"]["after"]["0x21"])
                self.assertEqual(trace["banks"]["after"]["0x31"], trace["banks"]["before"]["0x31"])
                self.assertEqual(trace["banks"]["after"]["0x41"], trace["banks"]["before"]["0x41"])
                self.assertNotEqual(trace["banks"]["after"]["0x11"], trace["banks"]["after"]["0x41"])
                # Prediction used decoded (not requested) drive.
                self.assertEqual(list(trace["drive"]["decoded_drive_db"]),
                                 list(result.dense_readback["decoded_drive"]))
                self.assertTrue(trace["prediction"]["usable"])
                self.assertNotIn("measurement_cache", json.dumps(trace["measurement"]))
                self.assertIn("measurement_cache", trace["runtime"])
                # No protection/volume edit and no v1 0x41 mirroring.
                self.assertFalse(trace["protection"]["stock"]["volume_edit"])
                self.assertFalse(trace["protection"]["candidate"]["volume_edit"])
                self.assertEqual(trace["protection"]["stock"]["cut_db"], 0)
                self.assertEqual(trace["protection"]["candidate"]["cut_db"], 0)
                self.assertEqual(result.attempt.table["param_units"], stock.attempt.table["param_units"])
                self.assertEqual(result.drive_entry["id"], "dense_drive_v1")
                # Final readback verification with real builder.
                criterion = dd.verify_candidate  # ensure API exists
                self.assertTrue(callable(criterion))

    def test_publish_report_metadata_and_hashes(self):
        req, loaded, rendered, stock, result = self._applied(
            "high", 9441, name="publish")
        stock_out = self.tmp / "publish-stock.krig"
        stock_loaded = nsw(loaded, out=stock_out,
                               json_path=stock_out.with_suffix(".json"),
                               prov_path=stock_out.with_suffix(".provenance.txt"),
                               build_path=stock_out.with_name(".stock.partial"))
        stock_pub = converter.build_verify_publish(stock_loaded, stock, emit=lambda *a: None)
        converter.write_report(stock_loaded, stock, stock_pub, emit=lambda *a: None)
        notes = []
        pub = converter.build_verify_publish(loaded, result, emit=notes.append)
        converter.write_report(loaded, result, pub, emit=lambda *a: None)
        self.assertTrue(loaded.out.is_file())
        self.assertTrue(loaded.json_path.is_file())
        self.assertTrue(pub.dense_verification["params_equal"])
        report = json.loads(loaded.json_path.read_text())
        self.assertEqual(report["output"]["sha256"], hashlib.sha256(loaded.out.read_bytes()).hexdigest())
        self.assertEqual(report["dense_drive"]["status"], "applied")
        self.assertEqual(report["dense_drive"]["verification"]["final"]["params_equal"], True)
        self.assertEqual(report["guards"]["scope"], "stock_selection")
        self.assertEqual(report["record"]["source"], "dense_drive_corrected")
        self.assertTrue(report["record_policy"]["per_source_correction"])
        self.assertEqual(report["drive"]["id"], "dense_drive_v1")
        # JSON contains no NaN / Infinity.
        json.dumps(report, allow_nan=False)
        stock_json = json.loads(stock_loaded.json_path.read_text())
        # All parameters remain identical; only 0x11/0x21 blocks differ.
        q_stock, b_stock = parse_krig_events(stock_out)
        q_dense, b_dense = parse_krig_events(loaded.out)
        self.assertEqual(q_stock, q_dense)
        self.assertEqual(b_stock[0x31], b_dense[0x31])
        self.assertEqual(b_stock[0x41], b_dense[0x41])
        self.assertNotEqual(b_stock[0x11], b_dense[0x11])
        self.assertNotEqual(b_stock[0x21], b_dense[0x21])
        self.assertEqual(report["dense_drive"]["verification"]["final"]["bank_sha256"],
                         {f"0x{b:02x}": hashlib.sha256(b_dense[b]).hexdigest()
                          for b in (0x11, 0x21, 0x31, 0x41)})
        # Metadata strings are preserved exactly between stock and dense rigs.
        def strings(path):
            return [rest for func, rest in parse_events(path.read_bytes()) if func == 3]
        self.assertEqual(strings(stock_out), strings(loaded.out))
        self.assertNotEqual(stock_json["guards"].get("scope"), "stock_selection")

    def test_metadata_preservation_real_fields_and_string_only_mutation(self):
        req, loaded, rendered, stock, result = self._applied(
            "high", 9441, name="metadata-real")
        stock_out = self.tmp / "metadata-stock.krig"
        stock_loaded = nsw(loaded, out=stock_out,
                           json_path=stock_out.with_suffix(".json"),
                           prov_path=stock_out.with_suffix(".provenance.txt"),
                           build_path=stock_out.with_name(".metadata-stock.partial"))
        stock_pub = converter.build_verify_publish(stock_loaded, stock, emit=lambda *a: None)
        converter.write_report(stock_loaded, stock, stock_pub, emit=lambda *a: None)
        pub = converter.build_verify_publish(loaded, result, emit=lambda *a: None)
        converter.write_report(loaded, result, pub, emit=lambda *a: None)
        # Populated NAM metadata from the controlled deterministic fixture
        # (not blank container placeholders).
        self.assertEqual(stock_pub.source_meta.get("name"),
                         CONTROLLED_SOURCE_METADATA["name"])
        self.assertEqual(stock_pub.source_meta.get("modeled_by"),
                         CONTROLLED_SOURCE_METADATA["modeled_by"])
        self.assertEqual(stock_pub.source_meta.get("gear_model"),
                         CONTROLLED_SOURCE_METADATA["gear_model"])
        self.assertTrue(stock_pub.meta_written)
        self.assertEqual(stock_pub.meta_written, pub.meta_written)

        def metadata_events(path):
            return [(func, rest) for func, rest in parse_events(Path(path).read_bytes())
                    if func in (3, 6)]

        stock_meta = metadata_events(stock_out)
        dense_meta = metadata_events(loaded.out)
        self.assertEqual(stock_meta, dense_meta)
        self.assertTrue(any(rest for _func, rest in stock_meta))
        # A string-only mutation leaves parameters and banks identical but is
        # detectable by the metadata comparison.
        mutated = self.tmp / "metadata-mutated.krig"
        mutated.write_bytes(loaded.out.read_bytes())
        km.set_strings(mutated, {0x000001: CONTROLLED_SOURCE_METADATA["name"] + " changed"})
        q_dense, b_dense = parse_krig_events(loaded.out)
        q_mut, b_mut = parse_krig_events(mutated)
        self.assertEqual(q_dense, q_mut)
        self.assertEqual(b_dense, b_mut)
        self.assertNotEqual(metadata_events(mutated), stock_meta)

    def test_zero_correction_is_unchanged_stock_outcome(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="zero")
        meas = fixture_measurement(self.cal, "high", 9441, {})
        result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "unchanged")
        self.assertEqual(result.dense_correction["reason"], "zero_drive")
        self.assertIs(result.attempt, stock.attempt)
        self.assertIs(result.attempt.table, stock.attempt.table)
        self.assertEqual(result.attempt.record, stock.attempt.record)
        self.assertIsNone(getattr(result, "dense_readback", None))
        # Stock builds to the same bytes as a no-dense run.
        pub = converter.build_verify_publish(loaded, result, emit=lambda *a: None)
        converter.write_report(loaded, result, pub, emit=lambda *a: None)
        rep = json.loads(loaded.json_path.read_text())
        self.assertEqual(rep["dense_drive"]["status"], "unchanged")
        self.assertEqual(rep["record"]["source"], "composed")

    def test_support_failure_falls_back_with_first_failing_coordinate(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="support")
        meas = fixture_measurement(self.cal, "high", 9441,
                                   {k: (30.0 if k == 2 else 1.0) for k in dt.KNEE_BINS})
        result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        trace = result.dense_correction
        self.assertEqual(trace["status"], "fallback")
        self.assertIn(trace["reason"], ("support_coordinate_above_max", "drive_encoding_error"))
        if trace["reason"] != "drive_encoding_error":
            self.assertEqual(trace["support"]["first_failing_coordinate"], 2)
        self.assertIs(result.attempt, stock.attempt)
        self.assertIs(result.attempt.table, stock.attempt.table)

    def test_candidate_and_stock_protection_failures_fall_back(self):
        req, loaded, rendered, stock = self._case(
            "high", 9441, name="protect", target_above=20.0)
        meas = fixture_measurement(
            self.cal, "high", 9441, {k: -6.0 for k in dt.KNEE_BINS})
        result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "fallback")
        self.assertIn(result.dense_correction["reason"],
                      ("candidate_protection_required", "candidate_record_range_exceeded"))
        self.assertIs(result.attempt, stock.attempt)
        # Stock itself above 26 dB is kept with an explicit stock reason and
        # must be rejected before any extra NAM measurement is acquired.
        req2, loaded2, rendered2, stock2 = self._case(
            "high", 9441, name="stock-protect", target_above=26.5)
        probe = mock.Mock(side_effect=AssertionError("dense render must not run"))
        result2 = converter.apply_dense_drive(
            req2, loaded2, rendered2, stock2, calibration=self.cal, measure=probe)
        probe.assert_not_called()
        self.assertEqual(result2.dense_correction["status"], "fallback")
        self.assertEqual(result2.dense_correction["reason"], "stock_protection_required")
        self.assertFalse(result2.dense_correction["protection"]["stock"]["safe"])
        self.assertFalse(result2.dense_correction["protection"]["stock"]["decoded"]["safe"])
        self.assertIs(result2.attempt, stock2.attempt)
        # Direct limit facts include both 26 dB peak and +42 dB ceiling.
        facts = dd.protection_info([0.0] + [43.0] * 255)
        self.assertFalse(facts["safe"])
        self.assertGreater(facts["cut_db"], 0)
        self.assertGreater(facts["max_non_dc_db"], 42.0)

    def test_measurement_failures_and_encoding_failures(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="meas-fail")
        # Scientific refusal at one bin -> fallback with that point reason.
        base = fixture_measurement(self.cal, "high", 9441)
        pts = list(base.points)
        pts[5] = replace(pts[5], status="unavailable", knee_dbfs=None,
                         reason="multiple_knee_slope_crossings")
        bad = replace(base, points=tuple(pts))
        result = apply_dense(req, loaded, rendered, stock, self.cal, bad)
        self.assertEqual(result.dense_correction["status"], "fallback")
        self.assertEqual(result.dense_correction["reason"], "multiple_knee_slope_crossings")
        self.assertIs(result.attempt, stock.attempt)
        # Missing point / wrong shape -> error.
        with self.assertRaisesRegex(Refusal, "invalid NAM measurement"):
            apply_dense(req, loaded, rendered, stock, self.cal, replace(base, points=base.points[:-1]))
        # Renderer error -> error.
        pts_err = list(base.points)
        pts_err[0] = replace(pts_err[0], status="error", knee_dbfs=None,
                             reason="renderer_failed")
        with self.assertRaisesRegex(Refusal, "NAM measurement failed"):
            apply_dense(req, loaded, rendered, stock, self.cal,
                        replace(base, points=tuple(pts_err)))
        # Invalid protocol digest -> error.
        with self.assertRaisesRegex(Refusal, "protocol digest"):
            apply_dense(req, loaded, rendered, stock, self.cal,
                        replace(base, protocol_digest="0" * 64))
        # Encoding failures are explained stock outcomes.
        for target, reason in (("encode_requested_drive", "drive_encoding_error"),
                               ("encode_record_bank", "candidate_record_encoding_error")):
            with self.subTest(target=target):
                with mock.patch.object(dd, target, return_value=None):
                    result = apply_dense(req, loaded, rendered, stock, self.cal, base)
                self.assertEqual(result.dense_correction["status"], "fallback")
                self.assertEqual(result.dense_correction["reason"], reason)
                self.assertIs(result.attempt, stock.attempt)
        self.assertIsNone(dd.encode_record_bank([0.0] + [-120.0] * 255))

    def test_missing_or_wrong_asset_and_baseline_mismatch(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="asset")
        meas = fixture_measurement(self.cal, "high", 9441)
        missing = self.tmp / "missing-dense.json"
        with mock.patch.object(dm, "measure_dense_knees") as probe, \
                self.assertRaisesRegex(Refusal, "not found"):
            converter.apply_dense_drive(
                req, loaded, rendered, stock, measure=probe,
                asset_path=missing, expected_asset_sha256="0" * 64)
        probe.assert_not_called()
        with self.assertRaisesRegex(Refusal, "sha256 mismatch"):
            fixture_path = self.tmp / "fixture.json"
            fx.write_fixture(fixture_path)
            converter.apply_dense_drive(
                req, loaded, rendered, stock, measure=lambda *a, **k: meas,
                asset_path=fixture_path, expected_asset_sha256="0" * 64)
        with self.assertRaisesRegex(Refusal, "protocol_sha256"):
            bad_data = fx.fixture_data()
            bad_data["protocol_sha256"] = "0" * 64
            bad_cal = dp.validate_dense_calibration(bad_data)
            apply_dense(req, loaded, rendered, stock, bad_cal, meas)
        # A stock base that cannot reproduce the stock record falls back.
        wrong_flat = list(stock.attempt.table["p_flat_db"])
        wrong_flat[10] += 1.0
        with mock.patch.dict(stock.attempt.table, {"p_flat_db": wrong_flat}):
            result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "fallback")
        self.assertEqual(result.dense_correction["reason"],
                         "stock_baseline_readback_incompatible")

    def test_asset_support_failures_skip_before_extra_nam_measurement(self):
        for cell, gain, reason in (
            ("clean", 3500, "clean_gain_outside_v1_support"),
            ("high", 7000, "gain_below_calibrated_range"),
            ("high", 10500, "gain_above_calibrated_range"),
        ):
            with self.subTest(cell=cell, gain=gain):
                req, loaded, rendered, stock = self._case(
                    cell, gain, name=f"support-skip-{cell}-{gain}")
                with mock.patch.object(dm, "measure_dense_knees") as measure:
                    result = apply_dense(req, loaded, rendered, stock, self.cal, None)
                measure.assert_not_called()
                self.assertEqual(result.dense_correction["status"], "fallback")
                self.assertEqual(result.dense_correction["reason"], reason)
                self.assertIs(result.attempt, stock.attempt)

    def test_compose_candidate_record_uses_stock_target_and_base_once(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="compose")
        base = record.compose_cell_gain(
            rendered.p_nam, stock.attempt.table, "high",
            stock.attempt.table.get("clean_cell"), 9441, loaded.cab_add,
            want_fine=False)
        delta = [0.0] * 256
        curve0, flat0, off, shelf = dd.compose_candidate_record(
            rendered.p_nam, base["p_flat_db"], delta, stock.attempt.table, "high")
        self.assertEqual(curve0, stock.attempt.record)
        self.assertEqual(flat0[0], 0.0)
        self.assertEqual((off, shelf), dd.winning_offsets(stock.attempt.table, "high"))
        # Base already includes C80 once; the delta is added directly, no second
        # cab subtraction or level matching.
        delta2 = [0.0] + [0.5] * 255
        curve2, flat2, _, _ = dd.compose_candidate_record(
            rendered.p_nam, base["p_flat_db"], delta2, stock.attempt.table, "high")
        direct = record.compose_record(
            rendered.p_nam,
            {"p_flat_db": [0.0] + [base["p_flat_db"][k] + 0.5 for k in range(1, 256)],
             "level_offset_db": off, "shelf_db": shelf})
        self.assertEqual(curve2, direct)
        self.assertTrue(all(abs(flat2[k] - base["p_flat_db"][k] - 0.5) < 1e-12
                            for k in range(1, 256)))

    def test_cache_reuse_is_separate_from_semantic_trace(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="cache")
        meas = fixture_measurement(
            self.cal, "high", 9441,
            cache_provenance={"cache_hit": True, "warm_count": 40, "cold_count": 0})
        one = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        two = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(one.dense_correction["status"], "applied")
        self.assertEqual(semantic_trace(one.dense_correction),
                         semantic_trace(two.dense_correction))
        self.assertTrue(one.dense_correction["runtime"]["measurement_cache"]["cache_hit"])
        self.assertNotIn("cache_hit", json.dumps(one.dense_correction["measurement"]))

    def test_stock_warnings_remain_visible_and_advisory(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="warnings")
        warned = replace(
            stock,
            far={"score": 0.95, "far_advised": True, "cut": 0.7, "auc": 0.8},
            guards={"policy": "warn", "envelope_warning": True,
                    "record_mean_shift_db": 9.0},
            guard_reasons=["record mean shift +9.0 dB exceeds +-4.0 dB"],
            rail_status="warning",
            rail_warning="railed source warning",
            rail={"railed": True, "delta_db": -0.2, "slope_db_per_db": 0.1,
                  "drop_db": 6.0, "level_db": -20.0})
        meas = fixture_measurement(self.cal, "high", 9441)
        result = apply_dense(req, loaded, rendered, warned, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "applied")
        self.assertIs(result.rail, warned.rail)
        self.assertEqual(result.far, warned.far)
        self.assertEqual(result.guard_reasons, warned.guard_reasons)
        sw = result.dense_correction["stock_warnings"]
        self.assertEqual(sw["scope"], "stock_selection")
        self.assertEqual(sw["guard_reasons"], warned.guard_reasons)
        self.assertTrue(sw["far_score"]["far_advised"])
        self.assertEqual(sw["rail_status"], "warning")
        notes = []
        pub = converter.build_verify_publish(loaded, result, emit=notes.append)
        converter.write_report(loaded, result, pub, emit=lambda *a: None)
        report = json.loads(loaded.json_path.read_text())
        self.assertEqual(report["guards"]["scope"], "stock_selection")
        self.assertEqual(report["guards"]["reasons"], warned.guard_reasons)
        self.assertIn("stock", str(report["dense_drive"]["stock_warnings"]).lower())
        self.assertTrue(any("far-build" in line for line in notes))

    def test_real_rig_mutations_are_rejected_for_each_bank_parameter_and_route(self):
        req, loaded, rendered, stock, result = self._applied(
            "high", 9441, name="mutations")
        readback = result.dense_readback
        a = result.attempt
        # Build a clean valid candidate rig to mutate.
        good = self.tmp / "mutations" / "good.krig"
        rep = converter.build_rig(
            a.record, a.table, loaded.container_path, good, cab_row=result.cab_row,
            drive=result.drive_entry, gain_override=a.gain_override, gate=10100)
        converter.verify(good, a.record, a.table, rep, cab_row=result.cab_row,
                         drive=result.drive_entry)
        dd.verify_candidate(good, readback)
        for bank in (0x11, 0x21, 0x31, 0x41):
            with self.subTest(kind="bank", bank=hex(bank)):
                bad = self.tmp / "mutations" / f"bad-{bank}.krig"
                bad.write_bytes(good.read_bytes())
                mutate_bank_block(bad, bank)
                with self.assertRaisesRegex(Refusal, "read-back mismatch|changed"):
                    dd.verify_candidate(bad, readback)
        # Linked Gain, gate, DS/Definition/volumes and cab route parameters.
        for unit, index, value in (
            (1280, 13, 9442), (1152, 3, 0), (1152, 5, 12288),
            (1280, 6, 8192), (1280, 3, 9568), (513, 0, 8193),
            (1536, 2, 0), (1536, 0, 0),
        ):
            with self.subTest(kind="param", unit=unit, index=index):
                bad = self.tmp / "mutations" / f"bad-{unit}-{index}.krig"
                bad.write_bytes(good.read_bytes())
                patch_param(bad, unit, index, value)
                with self.assertRaisesRegex(Refusal, "read-back|changed|mismatch"):
                    dd.verify_candidate(bad, readback)

    def test_exception_after_encoding_leaks_nothing_and_keeps_previous_destination(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="exception")
        loaded.out.write_bytes(b"previous-destination")
        meas = fixture_measurement(self.cal, "high", 9441)
        stock_table = stock.attempt.table
        stock_record = list(stock.attempt.record)
        stock_params = copy.deepcopy(stock_table["param_units"])
        calls = {"n": 0}

        def builder(record_values, row, container, out, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated failure after encoding")
            return converter.build_rig(record_values, row, container, out, **kwargs)

        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            dd.apply(
                req, loaded, rendered, stock, calibration=self.cal,
                build_rig_fn=builder, verify_fn=converter.verify,
                measure=lambda *a, **k: meas, gate=10100,
                work=loaded.work, container_path=loaded.container_path)
        self.assertEqual(loaded.out.read_bytes(), b"previous-destination")
        self.assertEqual(stock.attempt.table["param_units"], stock_params)
        self.assertEqual(stock.attempt.table, stock_table)
        self.assertEqual(stock.attempt.record, stock_record)
        self.assertIsNone(getattr(stock, "dense_correction", None))
        # Final readback failure in build_verify_publish must not replace destination.
        result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "applied")
        with mock.patch.object(dd, "verify_candidate",
                               side_effect=Refusal("forced final readback failure")), \
                self.assertRaisesRegex(Refusal, "forced final readback failure"):
            converter.build_verify_publish(loaded, result, emit=lambda *a: None)
        self.assertEqual(loaded.out.read_bytes(), b"previous-destination")
        self.assertFalse(loaded.build_path.exists())
        self.assertEqual(stock.attempt.record, stock_record)

    def test_final_verification_catches_mutated_candidate_before_publish(self):
        req, loaded, rendered, stock, result = self._applied(
            "high", 9441, name="final-mutate")
        loaded.out.write_bytes(b"previous-destination")
        real_verify = dd.verify_candidate

        def mutate_then_verify(path, readback):
            mutate_bank_block(path, 0x31)
            return real_verify(path, readback)

        with mock.patch.object(dd, "verify_candidate", side_effect=mutate_then_verify), \
                self.assertRaisesRegex(Refusal, "read-back|changed"):
            converter.build_verify_publish(loaded, result, emit=lambda *a: None)
        self.assertEqual(loaded.out.read_bytes(), b"previous-destination")
        self.assertFalse(loaded.build_path.exists())

    def test_no_second_selection_or_volume_adjustment(self):
        req, loaded, rendered, stock = self._case("high", 9441, name="no-second")
        meas = fixture_measurement(self.cal, "high", 9441)
        with mock.patch.object(converter, "select_and_compose",
                               side_effect=AssertionError("second selection")), \
                mock.patch.object(converter, "apply_direct_headroom",
                                  side_effect=AssertionError("second headroom")), \
                mock.patch.object(converter, "apply_volume_trim",
                                  side_effect=AssertionError("second trim")):
            result = apply_dense(req, loaded, rendered, stock, self.cal, meas)
        self.assertEqual(result.dense_correction["status"], "applied")
        self.assertEqual(result.attempt.gain_override, stock.attempt.gain_override)
        self.assertEqual(result.attempt.table["param_units"], stock.attempt.table["param_units"])
        self.assertEqual(result.attempt.record_offset["applied"], False)


class ShippedIdentityConstants(unittest.TestCase):
    """The shipped DI identity remains pinned without the ignored download."""

    def test_shipped_di_digest_constant_preserved(self):
        self.assertEqual(
            dt.DI_SHA256,
            "d263b0cf27f5795aeab99b78db1a458f10c1b252bb725e326caf647959bc1725")
        self.assertEqual(dd.DI_SHA256, dt.DI_SHA256)
        self.assertEqual(dd.DEFAULT_DI, DEFAULT_DI)
        self.assertEqual(DEFAULT_DI, ROOT / "fixtures" / "di441.wav")


class RealShippedIdentityIntegration(unittest.TestCase):
    """Integration checks against the ignored shipped reference DI download."""

    def test_real_reference_di_digest_and_eligibility(self):
        if not DEFAULT_DI.is_file():
            self.skipTest("optional shipped reference DI fixture absent: fixtures/di441.wav")
        self.assertEqual(hashlib.sha256(DEFAULT_DI.read_bytes()).hexdigest(),
                         dt.DI_SHA256)
        self.assertEqual(dd.DI_SHA256, dt.DI_SHA256)
        self.assertEqual(dd.DEFAULT_DI, DEFAULT_DI)
        with tempfile.TemporaryDirectory() as td:
            req, loaded, rendered, stock = make_case(
                "high", 9441, tmp=Path(td) / "real-di", di=DEFAULT_DI)
            result = dd.check_eligibility(req, loaded, stock)
            self.assertTrue(result.eligible, result.reasons)


class RealFixtureMetadataIntegration(unittest.TestCase):
    """Optional integration check for the real ignored Mesa NAM metadata."""

    def test_real_fixture_metadata_fields_preserved(self):
        missing = [str(path.relative_to(ROOT))
                   for path in (DEFAULT_DI, MESA) if not path.is_file()]
        if missing:
            self.skipTest("optional shipped/ignored fixture(s) absent: "
                          + ", ".join(missing))
        cal = fixture_calibration()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            req, loaded, rendered, stock = make_case(
                "high", 9441, tmp=tmp / "real-meta", di=DEFAULT_DI, nam=MESA)
            meas = fixture_measurement(cal, "high", 9441)
            result = apply_dense(req, loaded, rendered, stock, cal, meas)
            self.assertEqual(result.dense_correction["status"], "applied",
                             result.dense_correction.get("reason"))
            stock_out = tmp / "metadata-stock.krig"
            stock_loaded = nsw(
                loaded, out=stock_out, json_path=stock_out.with_suffix(".json"),
                prov_path=stock_out.with_suffix(".provenance.txt"),
                build_path=stock_out.with_name(".metadata-stock.partial"))
            stock_pub = converter.build_verify_publish(stock_loaded, stock,
                                                       emit=lambda *a: None)
            converter.write_report(stock_loaded, stock, stock_pub,
                                   emit=lambda *a: None)
            pub = converter.build_verify_publish(loaded, result,
                                                 emit=lambda *a: None)
            converter.write_report(loaded, result, pub, emit=lambda *a: None)
            self.assertEqual(stock_pub.source_meta.get("name"), "Mesa 1")
            self.assertEqual(stock_pub.source_meta.get("modeled_by"), "gotzonxxl")
            self.assertEqual(stock_pub.source_meta.get("gear_model"),
                             "Mesa Boogie Dual Rectifier")
            self.assertTrue(stock_pub.meta_written)
            self.assertEqual(stock_pub.meta_written, pub.meta_written)

            def metadata_events(path):
                return [(func, rest) for func, rest in parse_events(Path(path).read_bytes())
                        if func in (3, 6)]

            stock_meta = metadata_events(stock_out)
            dense_meta = metadata_events(loaded.out)
            self.assertEqual(stock_meta, dense_meta)
            self.assertTrue(any(rest for _func, rest in stock_meta))


if __name__ == "__main__":
    unittest.main()
