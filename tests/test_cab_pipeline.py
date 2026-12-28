from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest

from pathlib import Path
from unittest import mock

from nam2krig import build_rig as br
from nam2krig import calibration
from nam2krig import converter
from nam2krig import decisions

from support import CAB_PRESET, CONTAINER, DI, NAM, nk, ROOT, TABLE


class CabFlagTest(unittest.TestCase):
    def test_on_without_preset_is_refused_before_any_work(self):
        with tempfile.TemporaryDirectory() as d:
            rc = nk.main_legacy(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"), "--cab", "on"])
            self.assertEqual(rc, 2)

    def test_preset_with_off_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            rc = nk.main_legacy(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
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
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(Path(d) / "r.krig"),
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
                rc = nk.main_legacy(["--nam", str(NAM), "--out", str(out), "--cab", "off",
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
            rc = nk.main_legacy(argv)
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
            rc = nk.main_legacy(argv)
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


if __name__ == "__main__":
    unittest.main()
