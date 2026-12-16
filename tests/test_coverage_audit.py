"""Tests for tools/coverage_audit.py — the usage/fallback audit (task 02).

Tiny hand-built reports only: duplicates, unknown requested mode, forced H3,
a refusal without a report, a missing knee, cabinet fallback vs explicit off,
incomplete reports, grouping, and a full `run` against a fake converter.
No real conversions and no private paths or model names in fixtures.
"""

from __future__ import annotations

import importlib.util
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("coverage_audit", ROOT / "tools" / "coverage_audit.py")
ca = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ca)

SHA_A = "a" * 64
SHA_B = "b" * 64


def report(nam_sha=SHA_A, table_sha="t" * 64, *, mode="compression", requested=None,
           cell="high", cab_mode="on", cab_chosen="on", cab_present=True, ds=14336,
           forced=False, fallback_reason=None, knee=-50.0, output_sha=None,
           hot_clean=None, record_fit=None, record_fine=None, clamped_at=None,
           schema=ca.BUILD_SCHEMA, drop_keys=(), op=None, attempts=None,
           gain_value=9818):
    data = {
        "schema": schema,
        "nam": {"sha256": nam_sha},
        "table": {"sha256": table_sha},
        "ds": ds,
        "forced": forced,
        "gain": {"mode": mode, "value": gain_value, "cell": cell,
                 "clamped_at": clamped_at},
        "cab": ({"mode": cab_mode} if cab_present else None),
        "cab_auto": {"chosen": cab_chosen},
        "verify": {"structure_valid": True, "worst_bin_rms_db": 0.01},
        "output": {"sha256": output_sha or f"o{nam_sha[:8]}"},
    }
    if requested is not None:
        data["gain"]["requested"] = requested
    if fallback_reason is not None:
        data["gain"]["fallback_reason"] = fallback_reason
    if mode == "compression":
        data["gain"]["compression"] = ({"knee_dbfs": knee} if knee is not None else {})
    for key, value in (("hot_clean", hot_clean), ("record_fit", record_fit),
                       ("record_fine", record_fine)):
        if value is not None:
            data[key] = value
    if op is not None:
        data["operating_point"] = op
    if attempts is not None:
        data["selection_attempts"] = attempts
    for key in drop_keys:
        data.pop(key, None)
    return data


def row(**kwargs):
    return ca.classify_report(report(**kwargs))


class Task11AuditTest(unittest.TestCase):
    """Task 11 item 3: recoveries count, cell candidates and algorithm retries
    stay separate, and dedup can never hide a recovery."""

    RECOVERY_ATTEMPTS = [
        {"selection": {"gain": None, "cell": None, "legacy_chain": False},
         "outcome": "unavailable:compose-rejected"},
        {"selection": {"gain": "map", "cell": "high", "legacy_chain": True},
         "outcome": "ok"},
    ]
    RECOVERY_OP = {"requested_gain_mode": "auto",
                   "cell": {"attempts": [{"candidate": "high", "ok": True,
                                           "reason": None}]}}

    def test_a_recorded_recovery_counts_as_one_fallback(self):
        r = row(mode="map", requested=None, attempts=self.RECOVERY_ATTEMPTS,
                op=self.RECOVERY_OP)
        self.assertTrue(r["fallback"])
        self.assertEqual(r["gain_requested"], "auto")
        self.assertEqual(r["initial_cell"], "high")
        self.assertEqual(r["initial_cell_scope"], "cell-attempts")
        self.assertEqual(r["first_candidate_rejection"], "unknown",
                         "a leading success has no rejection to report")

    def test_dedup_never_merges_a_recovery_with_a_direct_success(self):
        recovery = ca.classify_report(report(mode="map", attempts=self.RECOVERY_ATTEMPTS,
                                             op=self.RECOVERY_OP))
        direct = ca.classify_report(report(nam_sha=SHA_A, mode="compression",
                                           attempts=[{"selection": {}, "outcome": "ok"}],
                                           op={"requested_gain_mode": "auto",
                                               "cell": {"attempts": []}}))
        # aggregate directly over the two classified rows plus an exact repeat
        summary = ca.aggregate([recovery, direct, dict(recovery)], [])
        self.assertEqual(summary["unique_models_configurations"], 2,
                         "the exact repeat collapses; the direct success does not")
        self.assertEqual(summary["fallbacks"], 1)

    def test_a_single_explicit_h3_run_is_forced_and_not_a_fallback(self):
        r = row(mode="h3", requested="h3",
                attempts=[{"selection": {"gain": "h3"}, "outcome": "ok"}])
        self.assertFalse(r["fallback"])
        self.assertTrue(r["forced"])
        self.assertEqual(r["gain_requested"], "h3")

    def test_a_rejected_first_candidate_keeps_its_recorded_code(self):
        op = {"requested_gain_mode": "auto",
              "cell": {"attempts": [
                  {"candidate": "clean", "ok": False, "reason": "class-gate-rejected"},
                  {"candidate": "high", "ok": True, "reason": None}]}}
        r = row(mode="compression", attempts=[{"selection": {}, "outcome": "ok"}], op=op)
        self.assertEqual(r["initial_cell"], "clean")
        self.assertEqual(r["first_candidate_rejection"], "class-gate-rejected")
        self.assertEqual(r["final_cell"], "high")

    def test_a_requested_cell_is_not_a_measured_candidate(self):
        r = row(mode="compression", attempts=[{"selection": {}, "outcome": "ok"}],
                op={"requested_gain_mode": "auto", "cell_requested": "high",
                    "cell": {}})
        self.assertEqual(r["initial_cell"], "high")
        self.assertEqual(r["initial_cell_scope"], "requested")

    def test_a_failed_alternative_is_not_attributed_to_the_original(self):
        attempts = [{"selection": {}, "outcome": "ok"},
                    {"selection": {"hot_alt": True}, "outcome": "unavailable:hot-target"}]
        r = row(mode="compression", attempts=attempts, op=self.RECOVERY_OP)
        self.assertEqual(r["first_candidate_rejection"], "unknown")
        self.assertFalse(r["fallback"])

    def test_refusals_and_incomplete_reports_stay_separate(self):
        refusal = {"schema": ca.BUILD_SCHEMA, "status": "refused",
                   "reason": "railed source", "nam": {"sha256": SHA_B}}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rig.krig.json"
            p.write_text(json.dumps(refusal))
            q = Path(d) / "bad.krig.json"
            q.write_text(json.dumps(report(drop_keys=("gain", "output"))))
            rows, incomplete = ca.load_reports([Path(d)])
        self.assertEqual([r["kind"] for r in rows], ["refusal"])
        self.assertEqual(len(incomplete), 1)

    def test_cell_selection_is_a_configuration_dimension(self):
        # task 12a review: a forced clean cell and the default high build are
        # different configurations even when every other field matches
        a = ca.classify_report(report(cell="high"))
        b = ca.classify_report(report(cell="clean"))
        for order in ([a, b], [b, a]):
            summary = ca.aggregate(order, [])
            self.assertEqual(summary["unique_models_configurations"], 2)
            self.assertEqual(summary["duplicates_dropped"], 0)

    def test_pinned_gain_is_a_configuration_dimension(self):
        # flat base Gain and an explicitly pinned Gain share request and mode
        a = ca.classify_report(report(mode="fixed", gain_value=12000))
        b = ca.classify_report(report(mode="fixed", gain_value=9000))
        for order in ([a, b], [b, a]):
            summary = ca.aggregate(order, [])
            self.assertEqual(summary["unique_models_configurations"], 2)

    def test_dedup_is_order_independent_for_the_event_counters(self):
        # the reviewer's shape: same model, two genuinely different
        # configurations (a clamped clean cell vs the default high build); whichever
        # order they arrive in, both survive and the counters agree
        rows_a = [ca.classify_report(report(cell="clean", clamped_at="max")),
                  ca.classify_report(report(cell="high"))]
        rows_b = list(reversed(rows_a))
        sa, sb = ca.aggregate(rows_a, []), ca.aggregate(rows_b, [])
        self.assertEqual(sa["unique_models_configurations"], 2)
        self.assertEqual(sb["unique_models_configurations"], 2)
        self.assertEqual(sa["gain_clamped"], sb["gain_clamped"])
        self.assertEqual(sa["gain_clamped"], 1)

    def test_exact_repeats_still_collapse(self):
        r = ca.classify_report(report(cell="high"))
        summary = ca.aggregate([r, dict(r), dict(r)], [])
        self.assertEqual(summary["unique_models_configurations"], 1)
        self.assertEqual(summary["duplicates_dropped"], 2)

    def test_older_reports_stay_readable_and_unknown(self):
        r = row(mode="compression", requested=None)
        self.assertEqual(r["gain_requested"], "unknown")
        self.assertEqual(r["initial_cell"], "unknown")
        self.assertEqual(r["initial_cell_scope"], "unknown")
        self.assertEqual(r["first_candidate_rejection"], "unknown")


class ClassifyTest(unittest.TestCase):
    def test_explicit_h3_is_forced_and_not_a_fallback(self):
        r = row(requested="h3", mode="h3")
        self.assertEqual(r["gain_requested"], "h3")
        self.assertTrue(r["forced"])
        self.assertFalse(r["fallback"], "a final h3 mode alone must not prove a fallback")

    def test_bare_h3_with_unknown_request_is_not_counted_as_fallback(self):
        r = row(mode="h3")
        self.assertEqual(r["gain_requested"], "unknown")
        self.assertFalse(r["forced"])
        self.assertFalse(r["fallback"])

    def test_auto_to_map_without_reason_is_a_fallback(self):
        self.assertTrue(row(requested="auto", mode="map")["fallback"])

    def test_fallback_reason_counts_even_when_mode_matches_request(self):
        r = row(requested="compression", mode="compression", fallback_reason="law refused")
        self.assertTrue(r["fallback"])
        self.assertEqual(r["first_candidate_rejection"], "law refused")

    def test_cabinet_fallback_is_distinct_from_explicit_off(self):
        fb = row(cab_present=False, cab_chosen="off (no compiled cab asset)")
        self.assertEqual(fb["cab_path"], "fallback")
        self.assertTrue(fb["cab_fallback"])
        off = row(cab_mode="off", cab_chosen="off")
        self.assertEqual(off["cab_path"], "off")
        self.assertFalse(off["cab_fallback"])

    def test_cab_out_source_is_deliberate_direct_amp_not_fallback(self):
        # A DI (cab-out) source builds Direct-Amp on purpose: cab is None and
        # cab_auto.chosen is "off" — the absence of a cabinet is not a fallback.
        r = row(cab_present=False, cab_chosen="off")
        self.assertEqual(r["cab_path"], "off")
        self.assertFalse(r["cab_fallback"])

    def test_missing_knee_only_counts_in_compression_mode(self):
        self.assertTrue(row(mode="compression", knee=None)["knee_missing"])
        self.assertFalse(row(mode="map", knee=None)["knee_missing"])

    def test_unknown_context_is_labelled(self):
        r = row()
        self.assertEqual(r["converter_revision"], "unknown")
        self.assertEqual(r["initial_cell"], "unknown")
        self.assertEqual(r["first_candidate_rejection"], "unknown")
        hot = row(hot_clean={"applied": True, "from_cell": "clean"})
        self.assertEqual(hot["initial_cell"], "clean")


class AggregateTest(unittest.TestCase):
    def _summary(self, rows_data, refusals=(), incomplete_files=()):
        rows = [ca.classify_report(d) for d in rows_data]
        count = refusals if isinstance(refusals, int) else len(list(refusals))
        rows += [ca.classify_refusal({"model_sha256": SHA_B, "exit": 2})
                 for _ in range(count)]
        return ca.aggregate(rows, [{"source": f, "reason": "x"} for f in incomplete_files])

    def test_duplicates_collapse_within_a_configuration(self):
        s = self._summary([report(), report(), report(nam_sha=SHA_B)])
        self.assertEqual(s["reports_total"], 3)
        self.assertEqual(s["unique_models_configurations"], 2)
        self.assertEqual(s["duplicates_dropped"], 1)

    def test_same_model_different_configuration_is_not_a_duplicate(self):
        s = self._summary([report(requested="auto", mode="map"),
                           report(requested="h3", mode="h3")])
        self.assertEqual(s["unique_models_configurations"], 2)
        self.assertEqual(s["duplicates_dropped"], 0)

    def test_fine_fit_is_a_configuration_dimension_not_a_duplicate(self):
        # Regression: a --record-fit build collapsed onto the default row of
        # the same model, so the fine-fit observation disappeared from the
        # audit even though the rig bytes differ.
        s = self._summary([report(), report(record_fine={"applied": True})])
        self.assertEqual(s["reports_total"], 2)
        self.assertEqual(s["unique_models_configurations"], 2)
        self.assertEqual(s["duplicates_dropped"], 0)
        self.assertEqual(s["fine_fit"], 1)

    def test_range_fit_is_a_configuration_dimension_too(self):
        s = self._summary([report(),
                           report(nam_sha=SHA_B, record_fit={"applied": True, "shift_db": -2.0}),
                           report(nam_sha=SHA_B, record_fit={"applied": True, "shift_db": -2.0})])
        self.assertEqual(s["unique_models_configurations"], 2)  # A-default + B-range-fit
        self.assertEqual(s["duplicates_dropped"], 1)  # only the exact repeat collapses
        self.assertEqual(s["range_fit"], 1)

    def test_refusals_and_incomplete_are_counted_separately(self):
        s = self._summary([report()], refusals=1, incomplete_files=["broken.json"])
        self.assertEqual(s["refused_builds"], 1)
        self.assertEqual(s["incomplete_reports"], 1)
        self.assertEqual(s["unique_models_configurations"], 1)

    def test_grouping_and_default_vs_forced(self):
        s = self._summary([
            report(nam_sha="1" * 64, cell="high", cab_mode="on", ds=14336),
            report(nam_sha="2" * 64, cell="clean", cab_mode="off", ds=8192),
            report(nam_sha="3" * 64, requested="flat", mode="fixed", forced=True),
        ])
        self.assertEqual(s["default_runs"], 2)
        self.assertEqual(s["forced_experiments"], 1)
        self.assertIn("cell=high cab=on ds=14336", s["group_counts"])
        self.assertIn("cell=clean cab=off ds=8192", s["group_counts"])

    def test_event_counters(self):
        s = self._summary([
            report(nam_sha="1" * 64, mode="compression", knee=None),          # missing knee
            report(nam_sha="2" * 64, record_fit={"applied": True, "shift_db": -3.0}),
            report(nam_sha="3" * 64, record_fine={"applied": True}),
            report(nam_sha="4" * 64, clamped_at="high"),
            report(nam_sha="5" * 64, hot_clean={"applied": True, "from_cell": "clean"}),
        ])
        self.assertEqual(s["knee_missing"], 1)
        self.assertEqual(s["range_fit"], 1)
        self.assertEqual(s["fine_fit"], 1)
        self.assertEqual(s["gain_clamped"], 1)
        self.assertEqual(s["hot_clean_switches"], 1)


FAKE_CONVERTER = r'''
import json, hashlib, sys
from pathlib import Path
args = sys.argv[1:]
nam = Path(args[args.index("--nam") + 1])
out = Path(args[args.index("--out") + 1])
if "FAKE_REFUSE" in __import__("os").environ:
    print("REFUSED: fake", file=sys.stderr)
    raise SystemExit(2)
requested = args[args.index("--gain") + 1] if "--gain" in args else None
data = {"schema": "nam-krig-build/2",
        "nam": {"sha256": hashlib.sha256(nam.read_bytes()).hexdigest()},
        "table": {"sha256": "t" * 64}, "ds": 14336, "forced": requested is not None,
        "gain": {"mode": "compression" if requested is None else "fixed",
                 "cell": "high", "value": 9818,
                 "compression": {"knee_dbfs": -50.0}},
        "cab": {"mode": "on"}, "cab_auto": {"chosen": "on"},
        "verify": {"structure_valid": True, "worst_bin_rms_db": 0.01},
        "output": {"sha256": hashlib.sha256((requested or "default").encode()).hexdigest()}}
out.write_bytes(b"fake rig")
out.with_suffix(".krig.json").write_text(json.dumps(data))
'''


class LoadReportsTest(unittest.TestCase):
    def test_broken_and_keyless_reports_are_incomplete_not_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "good.krig.json").write_text(json.dumps(report()))
            (root / "keyless.krig.json").write_text(
                json.dumps(report(drop_keys=("gain",))))
            (root / "broken.krig.json").write_text("{not json")
            (root / "other.json").write_text(json.dumps({"hello": 1}))
            rows, incomplete = ca.load_reports([root, root / "other.json"])
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(incomplete), 3)

    def test_refusal_marker_files_are_rows_not_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "refusals.json").write_text(json.dumps(
                [{"model_sha256": SHA_B, "exit": 2, "reason": "railed"}]))
            rows, incomplete = ca.load_reports([root])
            self.assertEqual(incomplete, [])
            self.assertEqual([r["kind"] for r in rows], ["refusal"])


class RunModeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.model = self.d / "model.nam"
        self.model.write_bytes(b"fake nam contents")
        self.list = self.d / "models.txt"
        self.list.write_text(f"# a local list\n{self.model}\n")
        self.converter = self.d / "fake_converter.py"
        self.converter.write_text(FAKE_CONVERTER)
        self.out = self.d / "audit-out"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *extra):
        return ca.main(["run", str(self.list), "-o", str(self.out),
                        "--converter", str(self.converter), "--", *extra])

    def test_run_keys_output_by_digest_and_config_then_reuses(self):
        digest = ca.sha256_file(self.model)[:16]
        self.assertEqual(self._run(), 0)
        case = self.out / digest / "default"
        self.assertTrue((case / "rig.krig").is_file())
        self.assertTrue((case / "rig.krig.json").is_file())
        summary = json.loads((self.out / "summary-default.json").read_text())
        self.assertEqual(summary["run"]["converted"], 1)
        # second invocation reuses the existing report
        self._run()
        again = json.loads((self.out / "summary-default.json").read_text())
        self.assertEqual(again["run"]["reused"], 1)
        self.assertEqual(again["run"]["converted"], 0)

    def test_two_configs_of_one_model_show_distinct_rigs(self):
        self._run()
        self._run("--gain", "flat")
        digest = ca.sha256_file(self.model)[:16]
        summary = json.loads((self.out / "summary-gain_flat.json").read_text())
        self.assertEqual(summary["run"]["config"], "gain_flat")
        # auditing the whole root sees both configurations of the same model
        rows, incomplete = ca.load_reports([self.out])
        s = ca.aggregate(rows, incomplete)
        self.assertEqual(s["reports_total"], 2)
        cross = s["cross_config_same_model"][ca.sha256_file(self.model)]
        self.assertEqual(cross["configurations"], 2)
        self.assertEqual(cross["distinct_rigs"], 2)
        self.assertTrue((self.out / digest).is_dir())

    def test_refusal_writes_a_marker_without_a_report(self):
        import os
        os.environ["FAKE_REFUSE"] = "1"
        try:
            self.assertEqual(self._run(), 0)
        finally:
            os.environ.pop("FAKE_REFUSE", None)
        digest = ca.sha256_file(self.model)[:16]
        marker = self.out / digest / "default" / "refusals.json"
        self.assertTrue(marker.is_file())
        summary = json.loads((self.out / "summary-default.json").read_text())
        self.assertEqual(summary["run"]["refused"], 1)
        self.assertEqual(summary["refused_builds"], 1)
        self.assertEqual(summary["unique_models_configurations"], 0)

    def test_missing_input_model_is_not_silently_skipped(self):
        missing = self.d / "gone.nam"
        self.list.write_text(str(missing) + "\n")
        self.assertEqual(self._run(), 0)
        summary = json.loads((self.out / "summary-default.json").read_text())
        self.assertEqual(summary["run"]["missing_inputs"], 1)
        self.assertEqual(summary["reports_total"], 0)


if __name__ == "__main__":
    unittest.main()