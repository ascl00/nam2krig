"""Task 08 characterisation: every reachable retry transition of the CLI.

Written while the recursive retries still existed: each test drives one
reachable transition and pins what the old implementation did (or, for the
invalid-retry cases, what it must do after the correction). Transitions
are driven with spies and stubs at the acquisition/decision seams so they are
deterministic; the mesa fixtures supply a real render (shared warm work dir).

The table this suite encodes:

* A  hot-clean eligible  -> hot row (--ds 12288) or fitted clean (--cell clean
     --clean-ds 12288); if the alternative cannot compose, keep the original.
* B  switched compression refused -> clamped-clean retry FIRST.
* C  auto compression composition unresolved -> legacy chain (law/map/fixed).
* D  eligible auto H3 law failure -> the Gain map (NOT fixed; a map refusal is
     terminal -- no fall-through to fixed).
* E  input/guard/strict/verify/preset/table failures terminate without any
     algorithm change. The old path misannounced C for these when the refusal
     happened after the mode resolution had set NAM_GAIN_AUTO_COMPRESSION
     (missing preset, invalid DI, strict record): those tests assert the
     corrected behaviour and are red against the old implementation on purpose.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

from nam2krig import decisions
from nam2krig import far_score as fs
from nam2krig import record as record_ops
from nam2krig import converter
from nam2krig import attempts


def _load():
    spec = importlib.util.spec_from_file_location("nk_fallbacks", ROOT / "nam_to_krig.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module


nk = _load()

NAM = ROOT / "fixtures" / "Mesa 1.nam"
DI = ROOT / "fixtures" / "di441.wav"
TABLE = ROOT / "char/table.json"
DEFAULT_RIG_SHA = "abb0258c37073717"   # task-01 baseline, mesa default
# the convention from tests/test_gen_container.py: fixture-backed classes skip
# when the private fixtures or the renderer are absent (clean checkouts)
HAVE_FIXTURES = (NAM.is_file() and DI.is_file() and TABLE.is_file()
                 and nk.NAM_CORE.is_file())
NEED_FIXTURES = unittest.skipUnless(HAVE_FIXTURES, "Mesa fixtures / renderer absent")


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


class FallbackCase(unittest.TestCase):
    """Shared harness: one warm work dir, a run counter and env-leak checks."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="fallbacks-")
        cls.work = Path(cls._tmp.name) / "work"
        cls._shared = tempfile.TemporaryDirectory(prefix="fallbacks-out-")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        cls._shared.cleanup()

    def setUp(self):
        self.runs = {"n": 0}
        real_run = nk._run_legacy

        def counting_run(argv=None):
            self.runs["n"] += 1
            return real_run(argv)

        patcher = mock.patch.object(nk, "_run_legacy", side_effect=counting_run)
        patcher.start()
        self.addCleanup(patcher.stop)

    def env_snapshot(self):
        return {k: v for k, v in os.environ.items() if k.startswith("NAM_")}

    def assertNoRetryEnvLeak(self):
        before = getattr(self, "_env_before", {})
        after = self.env_snapshot()
        leftovers = {k: v for k, v in after.items()
                     if k != "NAM_RAIL_RENDER" and (k not in before or after[k] != before.get(k))}
        self.assertEqual(leftovers, {}, f"retry state leaked: {leftovers}")
        for gone in ("_LAW_ACTIVE", "HotCleanSwitch", "_argv_value", "_argv_without",
                     "_argv_without_switch"):
            self.assertFalse(hasattr(nk, gone),
                             f"{gone} is retry machinery and must not exist any more")

    def run_main(self, *extra, out=None, work="shared"):
        out = Path(out) if out else Path(self._shared.name) / f"run{self.runs['n']}.krig"
        work_dir = self.fresh_work() if work is None else self.work
        argv = ["--nam", str(NAM), "--out", str(out), "--work", str(work_dir),
                "--di", str(DI)] + list(extra)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(argv)
        return rc, buf.getvalue(), out

    def fresh_work(self):
        return Path(self._shared.name) / f"cold{self.runs['n']}"

    def assertNoNote(self, text, *needles):
        for needle in needles:
            self.assertNotIn(needle, text)

    def attempts(self, out):
        """The bounded sequence's own record of what it tried (task 08)."""
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        return rep["selection_attempts"]


@NEED_FIXTURES
class TransitionCAutoCompressionLegacy(FallbackCase):
    """C: automatic compression with an unresolved composition uses legacy."""

    def test_composition_failure_falls_back_to_the_legacy_chain_once(self):
        def refuse_high(p_nam, table, cell, cc, gain, cab_add=None, want_fine=True):
            if cell == "high":
                raise nk.Refusal("synthetic: record cannot be composed")
            return {"cell": cell, "gain": gain, "record": [0.0] * 256,
                    "p_flat_db": [0.0] * 256, "reference_record_db": [0.0] * 256,
                    "clamped_at": None, "requested_gain": gain}

        with mock.patch.object(attempts, "compose_cell_gain", side_effect=refuse_high):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.runs["n"], 1, "the retry is an attempt inside one run")
        self.assertIn("compression Gain cannot build this source "
                      "(synthetic: record cannot be composed); falling back to the "
                      "legacy Gain law / map / fixed-base chain", text)
        hist = self.attempts(out)
        self.assertEqual(len(hist), 2, "one composition attempt + one legacy attempt")
        self.assertTrue(hist[0]["outcome"].startswith("unavailable:"), hist[0])
        self.assertTrue(hist[1]["selection"]["legacy_chain"], hist[1])
        self.assertEqual(hist[1]["outcome"], "ok", hist[1])
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        self.assertEqual(rep["gain"]["mode"], "h3")   # the legacy chain picked the law
        # task-08 review: the report renders the *winning* attempt's effective decision
        self.assertEqual(rep["operating_point"]["effective_gain_mode"], "h3")


@NEED_FIXTURES
class TransitionBSwitchedClampedClean(FallbackCase):
    """B: a switched high-cell compression failure retries the clamped clean
    cell BEFORE any broader fallback."""

    def _force_clean_first(self, *args, **kwargs):
        from nam2krig import decisions as d
        return d.decide_cell_compression_auto(*args, **kwargs)

    def test_switched_failure_retries_clean_before_legacy(self):
        real_decide = decisions.decide_cell_compression_auto

        def clean_first(**kw):
            # Pretend the gate put clean first so the post-check switch fires. The
            # automatic chain (plan_automatic) resolves before the attempts and
            # reads the same seam, so this must hold for every cascade call --
            # the converter re-resolves per attempt either way.
            dec = real_decide(**kw)
            if dec.chosen == "high":
                return type(dec)(**{**dec.__dict__, "chosen": "clean",
                                    "order": ("clean", "high"), "fallback": False})
            return dec

        def refuse_high(p_nam, table, cell, cc, gain, cab_add=None, want_fine=True):
            if cell == "high":
                raise nk.Refusal("synthetic high refusal")
            return {"cell": cell, "gain": min(gain, 8000), "record": [0.0] * 256,
                    "p_flat_db": [0.0] * 256, "reference_record_db": [0.0] * 256,
                    "clamped_at": "max", "requested_gain": gain}

        with mock.patch.object(decisions, "decide_cell_compression_auto", side_effect=clean_first), \
             mock.patch.object(attempts, "compose_cell_gain", side_effect=refuse_high):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertIn("the switched high-cell compression build refused "
                      "(synthetic high refusal); retrying the clean cell at its clamped Gain", text)
        self.assertNotIn("falling back to the legacy", text,
                         "the clamped-clean retry comes before broader fallback")
        self.assertEqual(self.runs["n"], 1, "the retry is an attempt inside one run")
        hist = self.attempts(out)
        self.assertEqual(len(hist), 2, hist)
        self.assertEqual(hist[1]["selection"]["cell"], "clean", hist[1])
        self.assertEqual(hist[1]["outcome"], "ok", hist[1])
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        self.assertEqual((rep["gain"]["mode"], rep["gain"]["cell"]), ("compression", "clean"))
        self.assertNotIn("NAM_COMPRESSION_SWITCHED", os.environ)


@NEED_FIXTURES
class TransitionDAutoH3ToMap(FallbackCase):
    """D: an eligible automatic H3 failure tries the Gain map; a map refusal is
    terminal (no fall-through to fixed)."""

    def _refuse_high_compose(self, p_nam, table, cell, cc, gain, cab_add=None, want_fine=True):
        if cell == "high":
            raise nk.Refusal("synthetic high refusal")
        return {"cell": cell, "gain": gain, "record": [0.0] * 256,
                "p_flat_db": [0.0] * 256, "reference_record_db": [0.0] * 256,
                "clamped_at": None, "requested_gain": gain}

    def test_law_failure_falls_back_to_map_not_fixed(self):
        from nam2krig import decisions as d
        # the chain is driven for real: auto compression cannot compose -> legacy law
        # cannot resolve -> the Gain map takes over (no env hook, no argv rewriting)
        with mock.patch.object(attempts, "compose_cell_gain", side_effect=self._refuse_high_compose), \
             mock.patch.object(decisions, "decide_cell_h3_auto",
                               side_effect=d.DecisionsError("synthetic law failure")):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.runs["n"], 1, "the retries are attempts inside one run")
        self.assertIn("the per-NAM Gain law cannot resolve this source "
                      "(synthetic law failure); falling back to the source's Gain map "
                      "(H3 growth slope -> Gain) in the high cell", text)
        hist = self.attempts(out)
        self.assertEqual([h["selection"].get("gain") for h in hist], [None, None, "map"], hist)
        self.assertEqual([h["outcome"] for h in hist],
                         ["unavailable:compose-rejected", "unavailable:law-unresolved", "ok"], hist)
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        self.assertEqual(rep["gain"]["mode"], "map")
        self.assertEqual(rep["operating_point"]["effective_gain_mode"], "map")
        self.assertIn("synthetic law failure", rep["gain"].get("fallback_reason") or "")

    def test_a_map_refusal_does_not_fall_through_to_fixed(self):
        from nam2krig import decisions as d
        with mock.patch.object(attempts, "compose_cell_gain", side_effect=self._refuse_high_compose), \
             mock.patch.object(decisions, "decide_cell_h3_auto",
                               side_effect=d.DecisionsError("synthetic law failure")), \
             mock.patch.object(attempts, "compose_fixed_gain",
                               side_effect=nk.Refusal("synthetic map refusal")):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 2)
        self.assertEqual(self.runs["n"], 1, "no attempt beyond the map one")
        self.assertIn("REFUSED: synthetic map refusal", text)
        # exactly two transition notes fired (compression->legacy, law->map); a third
        # fallback to the fixed base Gain would print a third note
        self.assertEqual(text.count("note:"), 2, text)


@NEED_FIXTURES
class TransitionAHotClean(FallbackCase):
    """A: hot-clean retries on the hot row or the fitted clean cell; a failing
    alternative keeps the viable original."""

    def _one_shot_eligible(self, mode_probe):
        seen = {"raised": False}

        def eligible(args, gain_prov, table, far):
            if seen["raised"] or os.environ.get("NAM_HOT_CLEAN_OFF"):
                return False
            if getattr(args, "cell", "auto") != "auto":
                return False
            seen["raised"] = True
            return True

        return eligible

    def _refuse_clean(self, p_nam, table, cell, cc, gain, cab_add=None, want_fine=True):
        # only the fitted alternative's compose fails; the original build succeeds
        if cell == "clean":
            raise nk.Refusal("synthetic fitted refusal")
        return self._real_compose(p_nam, table, cell, cc, gain, cab_add,
                                  want_fine=want_fine)

    @property
    def _real_compose(self):
        if not hasattr(self, "__real_compose"):
            import nam2krig.record as rec
            self.__real_compose = rec.compose_cell_gain
        return self.__real_compose

    def test_fitted_alternative_kept_when_the_original_builds(self):
        far = {"score": 0.9, "cut": 0.7, "auc": 0.91, "far_advised": True,
               "refine_advised": False}
        # Same-table control with otherwise identical settings (default build, no
        # hot-clean alternative). The retained original must be byte-identical to it.
        control_rc, control_text, control_out = self.run_main()
        self.assertEqual(control_rc, 0, control_text)
        compose_cells = []

        def refuse_clean(p_nam, table, cell, cc, gain, cab_add=None, want_fine=True):
            compose_cells.append(cell)
            if cell == "clean":
                raise nk.Refusal("synthetic fitted refusal")
            return self._real_compose(p_nam, table, cell, cc, gain, cab_add,
                                      want_fine=want_fine)

        with mock.patch.object(fs, "advice", return_value=far), \
             mock.patch.object(converter, "hot_clean_applies", side_effect=self._one_shot_eligible(None)), \
             mock.patch.object(converter, "hot_row_drive_error", return_value=10.0), \
             mock.patch.object(attempts, "compose_cell_gain",
                               side_effect=refuse_clean):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.runs["n"], 2, "control + converted run")
        self.assertIn("clean", compose_cells, "the fitted alternative was attempted")
        hist = self.attempts(out)
        self.assertEqual(len(hist), 2, hist)
        self.assertEqual(hist[0]["outcome"], "ok", hist[0])
        self.assertTrue(hist[1]["selection"]["hot_alt"], hist[1])
        self.assertEqual(hist[1]["outcome"], "unavailable:compose-rejected", hist[1])
        self.assertIn("fitted clean cell", text)
        self.assertIn("the hot knee row cannot build this source "
                      "(synthetic fitted refusal); keeping the clean-cell build", text)
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        # task-08 review: a failed alternative never claims to have been applied
        self.assertEqual(rep["hot_clean"], {"applied": False})
        self.assertEqual(out.read_bytes(), control_out.read_bytes(),
                         "the viable original is kept byte-identical to the same-table control")

    def test_hot_row_alternative_runs_at_ds_12288(self):
        far = {"score": 0.9, "cut": 0.7, "auc": 0.91, "far_advised": True,
               "refine_advised": False}
        with mock.patch.object(fs, "advice", return_value=far), \
             mock.patch.object(converter, "hot_clean_applies", side_effect=self._one_shot_eligible(None)), \
             mock.patch.object(converter, "hot_row_drive_error", return_value=0.0):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertEqual(self.runs["n"], 1, "the alternative is an attempt inside one run")
        hist = self.attempts(out)
        self.assertEqual([h["outcome"] for h in hist], ["ok", "ok"], hist)
        self.assertEqual(hist[1]["selection"]["ds"], 12288, hist[1])
        self.assertIn("rebuilt on the **hot knee row** (`--ds 12288`", text)
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        self.assertEqual(rep["ds"], 12288)
        # task-08 review: the applied alternative and the rung it composed on
        self.assertTrue(rep["hot_clean"]["applied"])
        self.assertEqual(rep["hot_clean"]["row_ds"], 12288)


@unittest.skipUnless(NAM.is_file() and DI.is_file(), "Mesa fixtures absent")
class MissingRendererTerminates(FallbackCase):
    """A missing NAM core binary is an S0 preflight refusal: no fixture read,
    no retry, exit 2 -- runnable on a clean checkout."""

    def test_a_missing_renderer_terminates_without_retry(self):
        with mock.patch.object(converter, "NAM_CORE",
                               Path(self._shared.name) / "no-renderer"):
            rc, text, out = self.run_main(out=Path(self._shared.name) / "missing.krig",
                                          work=None)
        self.assertEqual(rc, 2)
        self.assertIn("NAM core render binary not found", text)
        self.assertEqual(self.runs["n"], 1)
        self.assertNoNote(text, "falling back to the legacy")


@NEED_FIXTURES
class TerminalFailuresTerminate(FallbackCase):
    """E: these must terminate without changing algorithms -- and, after the
    correction, without announcing a legacy retry."""

    def test_missing_or_incompatible_preset_announces_no_legacy_retry(self):
        junk = Path(self._shared.name) / "junk.kpreset"
        junk.write_text("not a real preset")
        rc, text, out = self.run_main("--cab", "on", "--cab-preset", str(junk))
        self.assertEqual(rc, 2)
        self.assertEqual(self.runs["n"], 1, "an input refusal is never retried")
        self.assertNoNote(text, "falling back to the legacy", "cannot build this source")

    def test_invalid_di_announces_no_legacy_retry(self):
        short = Path(self._shared.name) / "short.wav"
        import numpy as np
        import wave
        with wave.open(str(short), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(np.zeros(44100 * 5, dtype=np.int16).tobytes())  # 5 s < 10 s
        rc, text, out = self.run_main("--di", str(short))
        self.assertEqual(rc, 2)
        self.assertEqual(self.runs["n"], 1)
        self.assertNoNote(text, "falling back to the legacy", "cannot build this source")

    def test_a_strict_record_refusal_announces_no_legacy_retry(self):
        # the range-fit seam refusing under --strict-record is a guard failure,
        # not an unresolved composition: it must terminate without a retry
        with mock.patch.object(record_ops, "fit_record_range",
                               side_effect=nk.Refusal("synthetic strict-record refusal")):
            rc, text, out = self.run_main("--strict-record")
        self.assertEqual(rc, 2)
        self.assertEqual(self.runs["n"], 1)
        self.assertNoNote(text, "falling back to the legacy", "cannot build this source")

    def test_explicit_h3_failure_keeps_its_refusal_semantics(self):
        from nam2krig import decisions as d
        with mock.patch.object(decisions, "decide_cell_h3_auto",
                               side_effect=d.DecisionsError("synthetic law failure")):
            rc, text, out = self.run_main("--gain", "h3")
        self.assertEqual(rc, 2, "an explicit --gain h3 never falls back")
        self.assertEqual(self.runs["n"], 1)
        self.assertIn("REFUSED: synthetic law failure", text)


@NEED_FIXTURES
class DriveCoolRegression(FallbackCase):
    """Task-08 review blocker: every attempt composes against the cab *and* drive
    calibration of its own rung (the first cut dropped the calibrated drive
    overlay). Pinned to the task-07 build of the same inputs and renderer."""

    def test_drive_cool_rig_is_byte_identical_to_the_task07_build(self):
        rc, text, out = self.run_main("--cab", "off", "--drive", "cool")
        self.assertEqual(rc, 0, text)
        self.assertEqual(_sha(out), "e82ecaf063965e2c")


@NEED_FIXTURES
class NoStateLeaks(FallbackCase):
    def test_repeated_calls_do_not_leak_state(self):
        for _ in range(2):
            rc, text, out = self.run_main()
            self.assertEqual(rc, 0, text)
        self.assertNoRetryEnvLeak()


@NEED_FIXTURES
class RetryStateLeakTest(FallbackCase):
    """The old design signalled retries through process environment; a successful
    auto-compression build (and the hot-clean path) left `NAM_GAIN_AUTO_COMPRESSION`
    behind. These are red against the old implementation on purpose."""

    def test_a_successful_build_leaves_no_retry_state(self):
        rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertNotIn("NAM_GAIN_AUTO_COMPRESSION", os.environ)
        self.assertNoRetryEnvLeak()

    def test_the_hot_clean_transition_leaves_no_retry_state(self):
        far = {"score": 0.9, "cut": 0.7, "auc": 0.91, "far_advised": True,
               "refine_advised": False}
        seen = {"raised": False}

        def eligible(args, gain_prov, table, far_):
            if seen["raised"] or os.environ.get("NAM_HOT_CLEAN_OFF"):
                return False
            if getattr(args, "cell", "auto") != "auto":
                return False
            seen["raised"] = True
            return True

        with mock.patch.object(fs, "advice", return_value=far), \
             mock.patch.object(converter, "hot_clean_applies", side_effect=eligible), \
             mock.patch.object(converter, "hot_row_drive_error", return_value=10.0), \
             mock.patch.object(attempts, "compose_cell_gain",
                               side_effect=nk.Refusal("synthetic fitted refusal")):
            rc, text, out = self.run_main()
        self.assertEqual(rc, 0, text)
        self.assertNoRetryEnvLeak()


if __name__ == "__main__":
    unittest.main()

@NEED_FIXTURES
class SingleExecutionTest(FallbackCase):
    """Task 09b review: the automatic algorithm runs exactly once per conversion.

    Counted at the *owner* modules (measurements / decisions / record), not at the
    converter's wrappers, so a wrapper-level mock cannot hide a duplicate run.
    """

    def _counted_run(self, extra=()):
        from nam2krig import decisions as dec, measurements as ms
        from nam2krig import record as rec
        counts = {"h3": 0, "cascade": 0, "compose": 0, "swell": 0}
        real = (ms.harmonics, dec.decide_cell_compression_auto,
                rec.compose_cell_gain, ms.acquire_swell)

        def wrap(key, fn):
            def f(*a, **k):
                counts[key] += 1
                return fn(*a, **k)
            return f

        out = Path(self._shared.name) / f"single{self.runs['n']}.krig"
        argv = ["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                "--work", str(self.work)] + list(extra)
        buf = io.StringIO()
        with mock.patch.object(ms, "harmonics", side_effect=wrap("h3", real[0])), \
             mock.patch.object(dec, "decide_cell_compression_auto",
                               side_effect=wrap("cascade", real[1])), \
             mock.patch.object(rec, "compose_cell_gain",
                               side_effect=wrap("compose", real[2])), \
             mock.patch.object(ms, "acquire_swell", side_effect=wrap("swell", real[3])), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(argv)
        return rc, buf.getvalue(), out, counts

    def test_the_default_build_measures_and_decides_each_thing_once(self):
        rc, text, out, counts = self._counted_run()
        self.assertEqual(rc, 0, text)
        # two H3 levels (reference + playing), one cascade, one compose, one swell
        self.assertEqual(counts, {"h3": 2, "cascade": 1, "compose": 1, "swell": 1})

    def test_a_composition_failure_at_the_owner_still_falls_back(self):
        # the reviewer's injection point: the underlying record module, which the
        # preliminary planning pass must not compose through (task 09b review)
        from nam2krig import record as rec

        def boom(*a, **k):
            raise rec.RecordError("synthetic owner-level compose refusal")

        out = Path(self._shared.name) / f"ownerfail{self.runs['n']}.krig"
        buf = io.StringIO()
        with mock.patch.object(rec, "compose_cell_gain", side_effect=boom), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", str(self.work)])
        text = buf.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("falling back to the legacy", text)
        self.assertNotIn("Traceback", text)

    def test_the_automatic_fallback_measures_growth_lazily_once(self):
        # Task 10a blocker: at rungs where compression composes fine, acquisition
        # skips the H3 growth slope because nothing on that path reads it. The
        # fallback to the legacy Gain map does read it, so the slope must be
        # measured at first demand -- never before, never twice.
        from nam2krig import measurements as ms, record as rec

        counts = {"growth": 0}
        real_growth = ms.h3_growth

        def counted_growth(*a, **k):
            counts["growth"] += 1
            return real_growth(*a, **k)

        base = ["--nam", str(NAM), "--di", str(DI), "--ds", "12288", "--cab",
                "off", "--work", str(self.work)]

        out = Path(self._shared.name) / f"lazyg{self.runs['n']}.krig"
        buf = io.StringIO()
        with mock.patch.object(ms, "h3_growth", side_effect=counted_growth), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(base + ["--out", str(out)])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertEqual(counts["growth"], 0,
                         "the compression path must not measure the growth slope")

        def boom(*a, **k):
            raise rec.RecordError("synthetic owner-level compose refusal")

        out2 = Path(self._shared.name) / f"lazyg-fb{self.runs['n']}.krig"
        buf2 = io.StringIO()
        with mock.patch.object(ms, "h3_growth", side_effect=counted_growth), \
             mock.patch.object(rec, "compose_cell_gain", side_effect=boom), \
             contextlib.redirect_stdout(buf2):
            rc = nk.main_legacy(base + ["--out", str(out2)])
        text = buf2.getvalue()
        self.assertEqual(rc, 0, text)
        self.assertIn("falling back to the legacy", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(counts["growth"], 1,
                         "the fallback must measure the slope exactly once")

    def test_automatic_h3_unavailable_recovers_to_the_gain_map(self):
        # Task 11 item 1: compression composes nowhere (owner refusal), the H3 target
        # is a completed-but-unmeasurable reference level; the bounded sequence must
        # reach the Gain map instead of refusing on a terminal planner error.
        import dataclasses as _dc
        from nam2krig import decisions as dec, measurements as ms, record as rec

        counts = {"harmonics": 0, "growth": 0, "compose": 0, "cascade": 0, "swell": 0,
                  "planner": 0}
        real_harm, real_growth = ms.harmonics, ms.h3_growth
        real_cascade = dec.decide_cell_compression_auto
        real_swell = ms.acquire_swell
        real_planner = dec.plan_automatic

        def planner(*a, **k):
            counts["planner"] += 1
            return real_planner(*a, **k)

        def harm(*a, **k):
            counts["harmonics"] += 1
            level = k.get("level_dbfs", a[3] if len(a) > 3 else None)
            out = real_harm(*a, **k)
            if level is not None and abs(float(level) - ms.GAIN_REF_LEVEL_DBFS) < 1e-9:
                return _dc.replace(out, h3_dbc=None)   # completed, fundamental unmeasurable
            return out

        def growth(*a, **k):
            counts["growth"] += 1
            return real_growth(*a, **k)

        def compose(*a, **k):
            counts["compose"] += 1
            raise rec.RecordError("synthetic owner-level compose refusal")

        def cascade(*a, **k):
            counts["cascade"] += 1
            return real_cascade(*a, **k)

        def swell(*a, **k):
            counts["swell"] += 1
            return real_swell(*a, **k)

        out = Path(self._shared.name) / f"h3unav{self.runs['n']}.krig"
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as work, \
             mock.patch.object(ms, "harmonics", side_effect=harm), \
             mock.patch.object(ms, "h3_growth", side_effect=growth), \
             mock.patch.object(rec, "compose_cell_gain", side_effect=compose), \
             mock.patch.object(dec, "decide_cell_compression_auto", side_effect=cascade), \
             mock.patch.object(ms, "acquire_swell", side_effect=swell), \
             mock.patch.object(dec, "plan_automatic", side_effect=planner), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", work])
        text = buf.getvalue()
        self.assertEqual(rc, 0, text)
        # the planner serves the attempts whose strategy it decides: compression
        # and the H3 retry, never the map retry whose result would be discarded
        # (task 12a review)
        self.assertEqual(counts["planner"], 2)
        self.assertIn("falling back to the legacy", text)
        self.assertIn("falling back to the source's Gain map", text)
        self.assertNotIn("Traceback", text)
        # one acquisition per thing, one publication
        self.assertEqual(counts, {"harmonics": 2, "growth": 1, "compose": 1,
                                  "cascade": 1, "swell": 1, "planner": 2})
        rep = json.loads(out.with_suffix(".krig.json").read_text())
        outcomes = [a["outcome"] for a in rep["selection_attempts"]]
        self.assertEqual(outcomes, ["unavailable:compose-rejected",
                                    "unavailable:h3-target-unavailable", "ok"])
        self.assertEqual(rep["gain"]["mode"], "map")
        self.assertEqual(rep["operating_point"]["requested_gain_mode"], "auto")

        # explicit --gain h3 still refuses, and never measures the growth slope
        out2 = Path(self._shared.name) / f"h3unav-exp{self.runs['n']}.krig"
        buf2 = io.StringIO()
        with tempfile.TemporaryDirectory() as work, \
             mock.patch.object(ms, "harmonics", side_effect=harm), \
             mock.patch.object(ms, "h3_growth", side_effect=growth), \
             mock.patch.object(rec, "compose_cell_gain", side_effect=compose), \
             contextlib.redirect_stdout(buf2):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--gain", "h3",
                          "--out", str(out2), "--work", work])
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED", buf2.getvalue())
        self.assertNotIn("Traceback", buf2.getvalue())

    def test_a_measured_zero_h3_target_is_not_the_unavailable_code(self):
        # task 11 keeps unavailable (None) and measured (0.0 dBc) distinct: with
        # a completed zero the sequence never reports h3-target-unavailable.
        import dataclasses as _dc
        from nam2krig import measurements as ms, record as rec

        real_harm = ms.harmonics

        def harm_zero(*a, **k):
            out = real_harm(*a, **k)
            level = k.get("level_dbfs", a[3] if len(a) > 3 else None)
            if level is not None and abs(float(level) - ms.GAIN_REF_LEVEL_DBFS) < 1e-9:
                return _dc.replace(out, h3_dbc=0.0)   # measured zero, usable
            return out

        def compose(*a, **k):
            raise rec.RecordError("synthetic owner-level compose refusal")

        out = Path(self._shared.name) / f"h3zero{self.runs['n']}.krig"
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as work, \
             mock.patch.object(ms, "harmonics", side_effect=harm_zero), \
             mock.patch.object(rec, "compose_cell_gain", side_effect=compose), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", work])
        rep = json.loads(out.with_suffix(".krig.json").read_text())
        outcomes = [a["outcome"] for a in rep["selection_attempts"]]
        self.assertNotIn("unavailable:h3-target-unavailable", outcomes)
        self.assertEqual(rc, 0, buf.getvalue())

    def test_map_also_unavailable_refuses_once_without_falling_through_to_fixed(self):
        import dataclasses as _dc
        from nam2krig import measurements as ms, record as rec

        real_harm, real_growth = ms.harmonics, ms.h3_growth

        def harm(*a, **k):
            out = real_harm(*a, **k)
            level = k.get("level_dbfs", a[3] if len(a) > 3 else None)
            if level is not None and abs(float(level) - ms.GAIN_REF_LEVEL_DBFS) < 1e-9:
                return _dc.replace(out, h3_dbc=None)
            return out

        def growth(*a, **k):
            return _dc.replace(real_growth(*a, **k), slope_db_per_db=None)

        def compose(*a, **k):
            raise rec.RecordError("synthetic owner-level compose refusal")

        out = Path(self._shared.name) / f"h3unav-flat{self.runs['n']}.krig"
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as work, \
             mock.patch.object(ms, "harmonics", side_effect=harm), \
             mock.patch.object(ms, "h3_growth", side_effect=growth), \
             mock.patch.object(rec, "compose_cell_gain", side_effect=compose), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                          "--work", work])
        self.assertEqual(rc, 2)
        text = buf.getvalue()
        self.assertNotIn("Traceback", text)
        self.assertIn("H3 growth slope is unmeasurable", text)
        # exactly one fall-through note (compression -> legacy chain) and one
        # (law -> map); the map refusal stands alone, no fixed-base attempt
        self.assertEqual(len([line for line in text.splitlines()
                              if line.startswith("note: the per-NAM Gain law")]), 1)
        self.assertNotIn("S3 fixed Gain", text)

    def test_an_unavailable_h3_target_is_a_normal_refusal_not_a_traceback(self):
        from dataclasses import replace as rp
        from nam2krig import measurements as ms
        real = ms.harmonics

        def no_fundamental(*a, **k):
            return rp(real(*a, **k), h3_dbc=None)

        out = Path(self._shared.name) / f"noh3{self.runs['n']}.krig"
        buf = io.StringIO()
        with mock.patch.object(ms, "harmonics", side_effect=no_fundamental), \
             contextlib.redirect_stdout(buf):
            rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--gain", "h3",
                          "--out", str(out), "--work", str(self.work)])
        text = buf.getvalue()
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED", text)
        self.assertNotIn("Traceback", text)

    def test_acquisition_follows_the_effective_mode_not_the_request(self):
        from nam2krig import measurements as ms
        counts = {"h3": 0, "swell": 0}

        def wrap(key, fn):
            def f(*a, **k):
                counts[key] += 1
                return fn(*a, **k)
            return f

        for extra, want_h3, want_swell in ([("--gain", "flat"), 0, 0],
                                           [("--gain", "compression", "--cell", "high"), 0, 1]):
            counts = {"h3": 0, "swell": 0}
            out = Path(self._shared.name) / f"lazy{abs(hash(extra)) % 999}.krig"
            buf = io.StringIO()
            with mock.patch.object(ms, "harmonics", side_effect=wrap("h3", ms.harmonics)), \
                 mock.patch.object(ms, "acquire_swell", side_effect=wrap("swell", ms.acquire_swell)), \
                 contextlib.redirect_stdout(buf):
                rc = nk.main_legacy(["--nam", str(NAM), "--di", str(DI), "--out", str(out),
                              "--work", str(self.work)] + list(extra))
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertEqual(counts["h3"], want_h3, extra)
            self.assertGreaterEqual(counts["swell"], want_swell, extra)

    def test_the_winning_cascades_cell_reason_reaches_the_report(self):
        rc, text, out, _ = self._counted_run()
        self.assertEqual(rc, 0, text)
        rep = json.loads((out.parent / (out.name + ".json")).read_text())
        # the cascade ran for this source: the report says so instead of guessing
        self.assertEqual(rep["operating_point"]["cell_reason"], "cascade")
