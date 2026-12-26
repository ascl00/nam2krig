"""Tests for Task 89M reason-specific NAM measurement retries.

Synthetic observations cover both triggers, mixed eligible bins, ineligible
reasons, failed gates and exact boundaries, ambiguous crossings, missing bins,
renderer errors, cache corruption, identity changes, partial failure, cold/warm
equivalence and zero extra work on unaffected conversions.  No lab paths,
native KRIG renderer, frozen NAM survey or private research data is used.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nam2krig import dense_measurement as dm
from nam2krig import dense_retries as dr
from nam2krig import dense_single_cell as sc
from nam2krig import dense_types as dt
from nam2krig.errors import Refusal

from test_single_cell import (_sha, measurement_at_asset_gain, make_case, nsw,
                              synthetic_inputs)

MODEL_SHA = "a" * 64
CORE_SHA = "b" * 64


def stock_measurement(invalid: dict[int, str] | None = None, *,
                      source_digest: str = MODEL_SHA, core_digest: str = CORE_SHA,
                      n_points: int = 40) -> dt.DenseMeasurement:
    """Synthetic 40-point stock measurement with selected invalid reasons."""
    invalid = invalid or {}
    points = []
    for k in dt.KNEE_BINS[:n_points]:
        reason = invalid.get(k)
        if reason is not None:
            points.append(dt.KneePoint(
                k=k, hz=dm.KNEE_HZ[k], status="invalid", knee_dbfs=None,
                reason=reason, quality_flags=(), stimulus_digest="c" * 64))
        else:
            points.append(dt.KneePoint(
                k=k, hz=dm.KNEE_HZ[k], status="ok", knee_dbfs=-70.0 + 0.01 * k,
                reason=None, quality_flags=(), stimulus_digest="c" * 64))
    return dt.DenseMeasurement(
        points=tuple(points), protocol_digest=dm.PROTOCOL_SHA256,
        source_digest=source_digest, core_digest=core_digest,
        cache_provenance={"schema": dm.CACHE_SCHEMA, "cache_dirname": dm.CACHE_DIRNAME,
                          "cache_hits": {}, "warm_count": 40})


def synthetic_renderer(*, gain: float = 5.0, fail_repeat: int | None = None,
                       fail_mode: str = "no_crossing", calls: list | None = None,
                       render_s: float = 0.012):
    """Deterministic renderer seam producing a soft-compressed 48 kHz output."""
    calls = [] if calls is None else calls

    def render(model, core, protocol, clip, cache_root):
        calls.append((int(clip["frequency_hz"]), protocol["name"], len(calls)))
        if fail_repeat is not None and len(calls) - 1 == fail_repeat:
            if fail_mode == "raise":
                raise dr.RetryRenderError("synthetic renderer I/O failure")
            if fail_mode == "short":
                y = np.tanh(gain * clip["samples"])[:-1]
                out = {"input_sha256": "d" * 64, "output_sha256": "e" * 64,
                       "render_s": render_s}
                return y, out
            if fail_mode == "nonfinite":
                y = np.tanh(gain * clip["samples"]).copy()
                y[0] = np.nan
                return y, {"input_sha256": "d" * 64, "output_sha256": "e" * 64,
                           "render_s": render_s}
            gain_eff = 1.0  # no knee slope crossing
        else:
            gain_eff = gain
        y = np.tanh(gain_eff * clip["samples"])
        out = {
            "input_sha256": hashlib.sha256(
                dm._wav32_bytes(clip["samples"], dm.NATIVE_RATE_HZ)).hexdigest(),
            "output_sha256": hashlib.sha256(y.astype("<f4").tobytes()).hexdigest(),
            "render_s": render_s,
        }
        return y, out

    return render, calls


def run_retries(measurement, renderer, *, work, model_sha=MODEL_SHA,
                core_sha=CORE_SHA, nam_rate=48000, cache_root=None):
    return dr.apply_retries(
        measurement, model=Path(work) / "synthetic.nam", model_sha256=model_sha,
        core=Path(work) / "synthetic_core", core_sha256=core_sha,
        nam_rate=nam_rate, work=work, renderer=renderer, cache_root=cache_root)


class FrozenDefinitions(unittest.TestCase):
    def test_frozen_protocol_digests_and_definitions(self):
        self.assertEqual(dr.PROTOCOL_DIGESTS["EXT"], dr.FROZEN_PROTOCOL_DIGESTS["EXT"])
        self.assertEqual(dr.PROTOCOL_DIGESTS["M2A"], dr.FROZEN_PROTOCOL_DIGESTS["M2A"])
        self.assertNotIn(dm.PROTOCOL_SHA256, dr.PROTOCOL_DIGESTS.values())
        ext, m2a = dr.protocol_for("EXT"), dr.protocol_for("M2A")
        self.assertEqual(len(ext["levels_dbfs"]), 48)
        self.assertEqual(len(m2a["levels_dbfs"]), 48)
        self.assertEqual(ext["timing"]["settle_cycles"], 40)
        self.assertEqual(ext["timing"]["min_settle_s"], 0.35)
        self.assertEqual(ext["timing"]["measure_cycles"], 30)
        self.assertEqual(ext["timing"]["min_measure_s"], 0.35)
        self.assertEqual(ext["conditioning"]["level_dbfs"], -20.0)
        self.assertEqual(ext["conditioning"]["cycles"], 30)
        self.assertEqual(m2a["conditioning"]["level_dbfs"], -14.0)
        self.assertEqual(m2a["timing"]["measure_cycles"], 60)
        self.assertEqual(m2a["timing"]["min_measure_s"], 0.70)
        self.assertEqual(ext["extension"]["phase_radians"], 0.0)
        self.assertEqual(m2a["extension"]["phase_radians"], 0.0)
        self.assertEqual(ext["analysis"]["slope_threshold"],
                         dm.PROTOCOL["analysis"]["slope_threshold"])
        self.assertEqual(ext["markers"], dm.PROTOCOL["markers"])
        self.assertEqual(ext["alignment"], dm.PROTOCOL["alignment"])
        self.assertEqual(ext["levels_dbfs"], dm.PROTOCOL["levels_dbfs"])
        self.assertEqual(dr.retry_protocol_for_reason("window_not_settled"), "EXT")
        self.assertEqual(dr.retry_protocol_for_reason("floor_limited"), "M2A")
        self.assertIsNone(dr.retry_protocol_for_reason("marker_drift_exceeded"))
        self.assertNotEqual(dr.effective_protocol_digest(dm.PROTOCOL_SHA256, ("EXT",)),
                            dm.PROTOCOL_SHA256)

    def test_stock_protocol_and_cache_identity_unchanged(self):
        self.assertEqual(dm.PROTOCOL_VERSION, "69a-probe-protocol/1")
        self.assertEqual(dm.CACHE_SCHEMA, "nam2krig-dense-knee-cache/1")
        self.assertEqual(dm.CACHE_DIRNAME, "dense_knees")
        self.assertEqual(dr.RETRY_CACHE_DIRNAME, "dense_retry_knees")
        self.assertNotEqual(dr.RETRY_CACHE_SCHEMA, dm.CACHE_SCHEMA)


class GateBoundaries(unittest.TestCase):
    def _gates(self, *, conv=0.1, drift=0, snr=40.0, peak=0.5, rails=0,
               status="ok", valid=True, crossing=True, sweep=48, al_status="ok"):
        obs = SimpleNamespace(
            status=status, valid=valid, crossing_count=1 if crossing else 0,
            knee_dbfs=-70.0 if crossing else None)
        analysis = {"sweep_rows": sweep,
                    "alignment": {"status": al_status, "marker_drift_samples": drift}}
        crossings = ([{"direction": "down", "reliable": True, "ambiguous": False}]
                     if crossing else [])
        return dr.gate_values(obs, analysis,
                              {"max_abs_last_vs_prev_quarter_db": conv},
                              peak, rails, crossings, snr)

    def test_exact_boundaries(self):
        self.assertTrue(all(self._gates(conv=0.25, drift=240, snr=30.0,
                                        peak=0.999989).values()))
        self.assertTrue(all(self._gates(conv=0.25, drift=-240, snr=30.0).values()))
        self.assertFalse(self._gates(conv=0.2500001)["convergence_le_0_25"])
        self.assertFalse(self._gates(conv=None)["convergence_le_0_25"])
        self.assertFalse(self._gates(drift=241)["drift_le_240"])
        self.assertFalse(self._gates(drift=-241)["drift_le_240"])
        self.assertFalse(self._gates(snr=29.999)["snr_ge_30"])
        self.assertFalse(self._gates(peak=0.99999)["peak_ok"])
        self.assertFalse(self._gates(rails=1)["rails_ok"])
        self.assertFalse(self._gates(sweep=47)["sweep_rows_48"])
        self.assertFalse(self._gates(al_status="marker_drift_exceeded")["alignment_ok"])
        self.assertFalse(self._gates(status="unavailable")["status_ok"])
        self.assertFalse(self._gates(valid=False)["valid"])
        self.assertFalse(self._gates(crossing=False)["single_down_crossing"])
        for extra, label in (
            ({"direction": "up"}, "non_down"),
            ({"reliable": False}, "unreliable"),
            ({"ambiguous": True}, "ambiguous"),
        ):
            obs = SimpleNamespace(status="ok", valid=True, crossing_count=1, knee_dbfs=-70.0)
            c = {"direction": "down", "reliable": True, "ambiguous": False}
            c.update(extra)
            g = dr.gate_values(obs, {"sweep_rows": 48, "alignment": {"status": "ok",
                               "marker_drift_samples": 0}},
                               {"max_abs_last_vs_prev_quarter_db": 0.1}, 0.5, 0, [c], 40.0)
            self.assertFalse(g["single_down_crossing"], label)


class RetryBehaviour(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.work = Path(self._tmp.name)

    def test_no_retries_on_all_valid_measurement(self):
        calls: list = []
        renderer, _ = synthetic_renderer(calls=calls)
        rep = run_retries(stock_measurement(), renderer, work=self.work)
        self.assertFalse(rep.attempted)
        self.assertFalse(rep.applied)
        self.assertEqual(calls, [])
        self.assertFalse((self.work / dr.RETRY_CACHE_DIRNAME).exists())
        self.assertIsNone(rep.effective_measurement)
        self.assertEqual(rep.report["original_invalid_points"], [])

    def test_ext_trigger_and_effective_set(self):
        renderer, calls = synthetic_renderer()
        orig = stock_measurement({7: "window_not_settled"})
        rep = run_retries(orig, renderer, work=self.work)
        self.assertTrue(rep.applied)
        self.assertEqual(len(calls), 3)
        self.assertEqual({c[1] for c in calls}, {dr.protocol_for("EXT")["name"]})
        eff = rep.effective_measurement
        self.assertIsNotNone(eff)
        self.assertEqual(len(eff.points), 40)
        self.assertNotEqual(eff.protocol_digest, dm.PROTOCOL_SHA256)
        self.assertEqual(eff.source_digest, orig.source_digest)
        for a, b in zip(orig.points, eff.points):
            if a.k != 7:
                self.assertEqual(a, b)
        p7 = next(p for p in eff.points if p.k == 7)
        self.assertEqual(p7.status, "ok")
        self.assertIsNone(p7.reason)
        self.assertAlmostEqual(p7.knee_dbfs, -11.569299, places=5)
        info = rep.report["bins"]["7"]
        self.assertEqual(info["original_reason"], "window_not_settled")
        self.assertEqual(info["protocol_id"], "EXT")
        self.assertEqual(info["protocol_digest"], dr.PROTOCOL_DIGESTS["EXT"])
        self.assertAlmostEqual(info["repeat_spread_db"], 0.0, places=9)
        self.assertEqual(len(info["repeats"]), 3)
        self.assertTrue(all(all(r["gates"].values()) for r in info["repeats"]))
        self.assertEqual(rep.report["native_calls"], 3)
        self.assertEqual(rep.report["unchanged_valid_bins"], 39)
        self.assertTrue(rep.report["distinct_from_stock_protocol"])
        self.assertEqual(rep.report["module_version"], dr.MODULE_VERSION)
        self.assertEqual(rep.report["analysis_gate_version"], dr.ANALYSIS_GATE_VERSION)

    def test_mixed_eligible_bins_use_reason_specific_protocols(self):
        renderer, calls = synthetic_renderer()
        rep = run_retries(stock_measurement({7: "window_not_settled",
                                             39: "floor_limited"}),
                          renderer, work=self.work)
        self.assertTrue(rep.applied)
        self.assertEqual(len(calls), 6)
        self.assertEqual(rep.report["bins"]["7"]["protocol_id"], "EXT")
        self.assertEqual(rep.report["bins"]["39"]["protocol_id"], "M2A")
        self.assertEqual(rep.report["bins"]["39"]["protocol_digest"],
                         dr.PROTOCOL_DIGESTS["M2A"])
        self.assertEqual(rep.report["recovered_bins"], [7, 39])
        self.assertEqual(rep.report["unchanged_valid_bins"], 38)

    def test_ineligible_reason_skips_all_retries(self):
        for reason in ("multiple_knee_slope_crossings", "no_knee_slope_crossing",
                       "marker_drift_exceeded", "ambiguous_crossing", "overlap_disagreement"):
            with self.subTest(reason=reason):
                calls: list = []
                renderer, _ = synthetic_renderer(calls=calls)
                work = self.work / reason
                work.mkdir(exist_ok=True)
                rep = run_retries(stock_measurement({7: "window_not_settled",
                                                     39: reason}),
                                  renderer, work=work)
                self.assertFalse(rep.attempted)
                self.assertFalse(rep.applied)
                self.assertEqual(rep.skipped_reason, "ineligible_reason")
                self.assertEqual(rep.report["ineligible_points"],
                                 [{"k": 39, "status": "invalid", "reason": reason}])
                self.assertEqual(calls, [])
                self.assertIsNone(rep.effective_measurement)

    def test_partial_failure_never_caches(self):
        renderer, calls = synthetic_renderer(fail_repeat=2, fail_mode="no_crossing")
        rep = run_retries(stock_measurement({7: "window_not_settled"}),
                          renderer, work=self.work)
        self.assertFalse(rep.applied)
        self.assertTrue(rep.attempted)
        self.assertTrue(rep.report["attempted"])
        self.assertEqual(rep.failure_reason, "retry_gates_failed")
        self.assertEqual(rep.report["failed_bin"], 7)
        self.assertEqual(len(calls), 3)
        self.assertEqual(rep.report["native_calls"], 3)
        self.assertEqual(rep.report["cache_hits"], 0)
        self.assertEqual(rep.report["cache_misses"], 3)
        cache = self.work / dr.RETRY_CACHE_DIRNAME
        self.assertEqual(list(cache.glob("*.json")), [])
        # A retry after a partial failure still performs all three renders.
        renderer2, calls2 = synthetic_renderer()
        rep2 = run_retries(stock_measurement({7: "window_not_settled"}),
                           renderer2, work=self.work)
        self.assertTrue(rep2.applied)
        self.assertEqual(len(calls2), 3)

    def test_spread_boundary_rejects_over_limit(self):
        gains = [5.0, 5.0, 5.2]
        state = {"i": 0}

        def renderer(model, core, protocol, clip, cache_root):
            g = gains[state["i"] % 3]
            state["i"] += 1
            return np.tanh(g * clip["samples"]), {
                "input_sha256": "d" * 64, "output_sha256": "e" * 64, "render_s": 0.01}

        rep = run_retries(stock_measurement({7: "floor_limited"}),
                          renderer, work=self.work)
        self.assertFalse(rep.applied)
        self.assertEqual(rep.failure_reason, "retry_gates_failed")
        self.assertFalse(rep.report["bins"]["7"]["spread_pass"])
        self.assertGreater(rep.report["bins"]["7"]["repeat_spread_db"], 0.10)
        self.assertEqual(list((self.work / dr.RETRY_CACHE_DIRNAME).glob("*.json")), [])

    def test_cold_warm_equivalence_corruption_and_identity_binding(self):
        renderer, calls = synthetic_renderer()
        orig = stock_measurement({7: "window_not_settled"})
        cold = run_retries(orig, renderer, work=self.work)
        self.assertTrue(cold.applied)
        self.assertEqual(len(calls), 3)
        cache = self.work / dr.RETRY_CACHE_DIRNAME
        entries = sorted(cache.glob("*.json"))
        self.assertEqual(len(entries), 3)
        warm_renderer, warm_calls = synthetic_renderer()
        warm = run_retries(orig, warm_renderer, work=self.work)
        self.assertTrue(warm.applied)
        self.assertEqual(warm_calls, [])
        self.assertEqual(warm.effective_measurement.points, cold.effective_measurement.points)
        self.assertEqual(warm.effective_measurement.protocol_digest,
                         cold.effective_measurement.protocol_digest)
        self.assertEqual(warm.report["bins"]["7"]["selected_knee_dbfs"],
                         cold.report["bins"]["7"]["selected_knee_dbfs"])
        self.assertEqual(warm.report["cache_hits"], 3)

        # Corrupt one entry: whole group re-renders and result is identical.
        entries[0].write_text("{corrupt", encoding="utf-8")
        r2, c2 = synthetic_renderer()
        rep2 = run_retries(orig, r2, work=self.work)
        self.assertTrue(rep2.applied)
        self.assertEqual(len(c2), 3)
        self.assertEqual(rep2.report["bins"]["7"]["selected_knee_dbfs"],
                         cold.report["bins"]["7"]["selected_knee_dbfs"])

        # Tamper group digest: whole group rejected.
        entry = sorted(cache.glob("*.json"))[0]
        doc = json.loads(entry.read_text())
        doc["group_digest"] = "f" * 64
        entry.write_text(json.dumps(doc), encoding="utf-8")
        r3, c3 = synthetic_renderer()
        rep3 = run_retries(orig, r3, work=self.work)
        self.assertTrue(rep3.applied)
        self.assertEqual(len(c3), 3)

        # Tamper a stored knee value while leaving every stored digest untouched:
        # recomputation rejects the corrupted observation and re-renders.
        entry = sorted(cache.glob("*.json"))[0]
        doc = json.loads(entry.read_text())
        doc["observation"]["knee_dbfs"] += 0.5
        entry.write_text(json.dumps(doc), encoding="utf-8")
        r5, c5 = synthetic_renderer()
        rep5 = run_retries(orig, r5, work=self.work)
        self.assertTrue(rep5.applied)
        self.assertEqual(len(c5), 3)
        self.assertEqual(rep5.report["bins"]["7"]["selected_knee_dbfs"],
                         cold.report["bins"]["7"]["selected_knee_dbfs"])

        # Tamper group_digest consistently across all three entries: recomputation
        # from analysis digests still rejects the group.
        for entry in sorted(cache.glob("*.json")):
            doc = json.loads(entry.read_text())
            doc["group_digest"] = "f" * 64
            entry.write_text(json.dumps(doc), encoding="utf-8")
        r6, c6 = synthetic_renderer()
        rep6 = run_retries(orig, r6, work=self.work)
        self.assertTrue(rep6.applied)
        self.assertEqual(len(c6), 3)

        # Tamper cache_key consistently with the identity: recomputed key rejects.
        for entry in sorted(cache.glob("*.json")):
            doc = json.loads(entry.read_text())
            doc["cache_key"] = "f" * 64
            doc["observation"]["cache_key"] = "f" * 64
            entry.write_text(json.dumps(doc), encoding="utf-8")
        r7, c7 = synthetic_renderer()
        rep7 = run_retries(orig, r7, work=self.work)
        self.assertTrue(rep7.applied)
        self.assertEqual(len(c7), 3)

    def test_failed_retry_reports_exact_native_calls_after_warm_bin(self):
        renderer, calls = synthetic_renderer()
        orig = stock_measurement({7: "window_not_settled"})
        self.assertTrue(run_retries(orig, renderer, work=self.work).applied)
        self.assertEqual(len(calls), 3)
        # Reuse the warm bin-7 entries; force bin 39 to fail its gates.
        failing, fail_calls = synthetic_renderer(fail_repeat=2, fail_mode="no_crossing")
        rep = run_retries(stock_measurement({7: "window_not_settled",
                                             39: "floor_limited"}),
                          failing, work=self.work)
        self.assertFalse(rep.applied)
        self.assertTrue(rep.attempted)
        self.assertTrue(rep.report["attempted"])
        self.assertEqual(rep.failure_reason, "retry_gates_failed")
        self.assertEqual(rep.report["failed_bin"], 39)
        self.assertEqual(rep.report["native_calls"], 3)
        self.assertEqual(rep.report["cache_hits"], 3)
        self.assertEqual(len(fail_calls), 3)

        # Identity changes (model bytes, renderer bytes, rate) miss cache or refuse.
        for kwargs in ({"model_sha": "9" * 64}, {"core_sha": "8" * 64},
                       {"nam_rate": 44100}):
            with self.subTest(**kwargs):
                r4, c4 = synthetic_renderer()
                meas = replace(orig, source_digest=kwargs.get("model_sha", MODEL_SHA))
                with (self.assertRaises(dr.RetryError) if "nam_rate" in kwargs
                      else contextlib.nullcontext()):
                    rep4 = run_retries(meas, r4, work=self.work, **kwargs)
                if "nam_rate" not in kwargs:
                    self.assertTrue(rep4.applied)
                    self.assertEqual(len(c4), 3)

    def test_renderer_errors_are_fatal(self):
        for mode in ("raise", "short", "nonfinite"):
            with self.subTest(mode=mode):
                renderer, _ = synthetic_renderer(fail_repeat=0, fail_mode=mode)
                with self.assertRaises(dr.RetryError):
                    run_retries(stock_measurement({7: "window_not_settled"}),
                                renderer, work=self.work / mode)

    def test_missing_and_fatal_points_rejected(self):
        renderer, calls = synthetic_renderer()
        with self.assertRaises(dr.RetryError):
            run_retries(stock_measurement({7: "window_not_settled"}, n_points=39),
                        renderer, work=self.work)
        with self.assertRaises(dr.RetryError):
            run_retries(stock_measurement({7: "renderer_failed"}),
                        renderer, work=self.work)
        with self.assertRaises(dr.RetryError):
            run_retries(stock_measurement({7: "window_not_settled"}), renderer,
                        work=self.work, nam_rate=44100)
        self.assertEqual(calls, [])
        bad = replace(stock_measurement({7: "window_not_settled"}),
                      protocol_digest="f" * 64)
        with self.assertRaises(dr.RetryError):
            run_retries(bad, renderer, work=self.work)
        bad2 = replace(stock_measurement({7: "window_not_settled"}),
                       source_digest="9" * 64)
        with self.assertRaises(dr.RetryError):
            run_retries(bad2, renderer, work=self.work)


class SingleCellIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)
        self.syn_nam, self.syn_di = self._stack.enter_context(
            synthetic_inputs(Path(self._tmp.name) / "syn"))
        self.cal = sc.load_calibration_asset()
        req, loaded, rendered, stock = make_case("high", 6000, tmp=self._tmp.name)
        self.req = replace(req, single_cell=True, nam=self.syn_nam, di=self.syn_di)
        self.loaded = nsw(loaded, req=replace(loaded.req, single_cell=True,
                                             nam=self.syn_nam, di=self.syn_di))
        self.stock = stock
        self.rendered = rendered
        self.valid_meas = replace(
            measurement_at_asset_gain(self.cal, "C80", 6000),
            source_digest=_sha(self.syn_nam), core_digest="b" * 64)

    def _decide(self, meas, *, retry=None):
        from nam2krig import converter
        return sc.apply(
            self.req, self.loaded, self.rendered, self.stock,
            calibration=self.cal, measure=lambda *a, **k: meas, retry=retry,
            build_rig_fn=converter.build_rig, verify_fn=converter.verify,
            work=self.loaded.work, container_path=self.loaded.container_path)

    def test_zero_extra_work_and_report_parity_on_valid_measurement(self):
        seen = []

        def retry_must_not_run(**kwargs):
            seen.append(kwargs)
            raise AssertionError("retries must not run for valid measurement")

        dec = self._decide(self.valid_meas, retry=retry_must_not_run)
        trace = dec.trace
        self.assertEqual(trace["status"], "applied")
        self.assertEqual(seen, [])
        self.assertNotIn("measurement_retries", trace)
        self.assertNotIn("effective_measurement", trace)
        self.assertEqual(trace["measurement"]["invalid_points"], [])
        self.assertNotIn("retry_cache", trace["runtime"]["measurement_cache"])

    def test_eligible_retry_applied_and_distinct_effective_trace(self):
        pts = list(self.valid_meas.points)
        pts[5] = replace(pts[5], status="invalid", knee_dbfs=None,
                         reason="window_not_settled")
        orig = replace(self.valid_meas, points=tuple(pts))
        worker, calls = synthetic_renderer()

        def retry_fn(**kwargs):
            return run_retries(kwargs["measurement"], worker, work=self._tmp.name,
                               model_sha=kwargs["model_sha256"],
                               core_sha=kwargs["core_sha256"])

        dec = self._decide(orig, retry=retry_fn)
        trace = dec.trace
        self.assertEqual(len(calls), 3)
        self.assertEqual(trace["measurement"]["invalid_points"],
                         [{"k": 7, "status": "invalid", "reason": "window_not_settled",
                           "knee_dbfs": None}])
        self.assertEqual(trace["measurement"]["protocol_digest"], dm.PROTOCOL_SHA256)
        self.assertEqual(trace["measurement_retries"]["applied"], True)
        self.assertEqual(trace["effective_measurement"]["distinct_from_stock_protocol"], True)
        self.assertNotEqual(trace["effective_measurement"]["protocol_digest"],
                            dm.PROTOCOL_SHA256)
        self.assertEqual(trace["runtime"]["measurement_cache"]["retry_cache"]["native_calls"], 3)
        # A recovered measurement alone is not a successful conversion: the
        # synthetic knee lies outside C80 support, so the legitimate fallback is
        # recorded while the original stock observation stays intact.
        self.assertEqual(trace["status"], "fallback")
        self.assertEqual(trace["reason"], "support_coordinate_below_min")
        self.assertEqual(trace["knees"]["status"], "supported")
        self.assertEqual(trace["effective_measurement"]["recovered_bins"], [7])

    def test_eligible_retry_applied_conversion_with_supported_knee(self):
        knee_target = next(p.knee_dbfs for p in self.valid_meas.points if p.k == 7)
        pts = list(self.valid_meas.points)
        pts[5] = replace(pts[5], status="invalid", knee_dbfs=None,
                         reason="window_not_settled")
        orig = replace(self.valid_meas, points=tuple(pts))
        worker, calls = synthetic_renderer()

        def retry_fn(**kwargs):
            rep = run_retries(kwargs["measurement"], worker, work=self._tmp.name,
                              model_sha=kwargs["model_sha256"],
                              core_sha=kwargs["core_sha256"])
            eff_points = tuple(
                replace(p, knee_dbfs=knee_target) if p.k == 7 else p
                for p in rep.effective_measurement.points)
            rep2 = replace(rep, effective_measurement=replace(
                rep.effective_measurement, points=eff_points))
            rep2.report["bins"]["7"]["selected_knee_dbfs"] = knee_target
            return rep2

        dec = self._decide(orig, retry=retry_fn)
        trace = dec.trace
        self.assertEqual(len(calls), 3)
        self.assertEqual(trace["status"], "applied", trace.get("reason"))
        self.assertEqual(trace["effective_method"], "single_cell")
        self.assertNotEqual(trace["effective_measurement"]["protocol_digest"],
                            dm.PROTOCOL_SHA256)
        self.assertEqual(trace["measurement"]["protocol_digest"], dm.PROTOCOL_SHA256)

    def test_failed_and_skipped_retries_keep_legitimate_fallback(self):
        for reason, expect_reason in (
            ("window_not_settled", "retry_gates_failed"),
            ("marker_drift_exceeded", "ineligible_reason"),
        ):
            with self.subTest(reason=reason):
                pts = list(self.valid_meas.points)
                pts[5] = replace(pts[5], status="invalid", knee_dbfs=None, reason=reason)
                orig = replace(self.valid_meas, points=tuple(pts))
                worker, _ = synthetic_renderer(fail_repeat=0, fail_mode="no_crossing")

                def retry_fn(_worker=worker, _reason=reason, **kwargs):
                    return run_retries(kwargs["measurement"], _worker,
                                       work=str(Path(self._tmp.name) / _reason),
                                       model_sha=kwargs["model_sha256"],
                                       core_sha=kwargs["core_sha256"])

                dec = self._decide(orig, retry=retry_fn)
                trace = dec.trace
                self.assertEqual(trace["status"], "fallback")
                self.assertEqual(trace["reason"], "incomplete_or_invalid_source_knees")
                self.assertFalse(dec.applied)
                self.assertEqual(trace["measurement_retries"]["skipped_reason"]
                                 if reason == "marker_drift_exceeded"
                                 else trace["measurement_retries"]["failure_reason"],
                                 expect_reason)
                self.assertNotIn("effective_measurement", trace)
                self.assertEqual(trace["measurement"]["invalid_points"][0]["reason"], reason)

    def test_renderer_failure_becomes_refusal(self):
        pts = list(self.valid_meas.points)
        pts[5] = replace(pts[5], status="invalid", knee_dbfs=None,
                         reason="window_not_settled")
        orig = replace(self.valid_meas, points=tuple(pts))

        def retry_fail(**kwargs):
            raise dr.RetryRenderError("synthetic fatal I/O failure")

        with self.assertRaises(Refusal):
            self._decide(orig, retry=retry_fail)


if __name__ == "__main__":
    unittest.main()
