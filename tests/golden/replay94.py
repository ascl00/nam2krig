"""Self-contained Task 94 replay harness.

This harness uses the tracked controlled WAV and test-only synthetic copies of
the two calibration identity fields so the complete downstream pipeline can
replay without downloading or committing the private reference WAV. The
numerical calibration data, request validation, stages, codecs, verification
and publication are real. The identity context also patches DI validation only
for the tiny controlled fixture; strict audio validation has dedicated tests.
Converted WAV container digests are provenance/cache identities, not
whole-file compatibility pins.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

from nam2krig import contracts as a
from nam2krig import converter
from nam2krig import io_utils
from nam2krig import cli
from nam2krig import pipeline as pipe
from nam2krig.calibration import loader as pl
from nam2krig.conversion.contracts import RigAssets
from nam2krig.errors import Refusal
from nam2krig.dense_types import KNEE_BINS

from test_single_cell_integration import SyntheticHarness
import nam_to_krig as root_cli
from replay_common import canonical_trace

ROOT = Path(__file__).resolve().parents[2]
CONTROLLED_DI = ROOT / "tests" / "data" / "controlled_di.wav"
CONTROLLED_DI_SHA256 = hashlib.sha256(CONTROLLED_DI.read_bytes()).hexdigest()
REAL_DI_SHA256 = "d263b0cf27f5795aeab99b78db1a458f10c1b252bb725e326caf647959bc1725"

CASE_SPECS = {
    "direct_normal": {
        "metadata": {"gear_type": "amp"},
        "route": "Direct",
        "hf": 2.0,
        "cab": "off",
    },
    "c80_normal": {
        "metadata": {"gear_type": "amp_cab"},
        "route": "C80",
        "hf": -12.0,
        "cab": "auto",
    },
    "c80_partial_warning": {
        "metadata": {"gear_type": "amp_cab"},
        "route": "C80",
        "hf": -12.0,
        "cab": "auto",
        "missing": {
            40: ("unavailable", "multiple_knee_slope_crossings"),
            41: ("unavailable", "multiple_knee_slope_crossings"),
        },
    },
    "c80_refusal": {
        "metadata": {"gear_type": "amp_cab"},
        "route": "C80",
        "hf": -12.0,
        "cab": "auto",
        "missing": {
            k: ("unavailable", "multiple_knee_slope_crossings") for k in KNEE_BINS
        },
    },
}


def _canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OfflineReplay:
    """Build synthetic inputs and inject only acquisition/identity test seams."""

    def __init__(self, root: Path, *, metadata=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.h = SyntheticHarness(self.root, metadata=metadata, di_path=CONTROLLED_DI)
        self._assets = None
        self._predictor = None

    def _make_synthetic_assets(self):
        if self._assets is not None:
            return
        asset = ROOT / "src/nam2krig/calibration/assets/dense_drive_v2.json"
        v2_raw = json.loads(asset.read_text(encoding="utf-8"))
        v2_raw["di_sha256"] = CONTROLLED_DI_SHA256
        v2_bytes = _canonical(v2_raw)
        v2_path = self.root / "synthetic-dense-v2.json"
        v2_path.write_bytes(v2_bytes)
        self._assets = RigAssets(
            v2_asset_path=v2_path,
            v2_expected_sha256=hashlib.sha256(v2_bytes).hexdigest(),
        )
        predictor = json.loads(
            (ROOT / "src" / "nam2krig" / "calibration/assets" / "dense_predictor_v1.json")
            .read_text(encoding="utf-8"))
        predictor["protocol"]["stimulus_sha256"] = CONTROLLED_DI_SHA256
        self._predictor = predictor

    @contextmanager
    def identity(self):
        """Patch expected identities only inside this offline test boundary."""
        self._make_synthetic_assets()
        with mock.patch.object(a, "DI_SHA256", CONTROLLED_DI_SHA256), \
                mock.patch.object(pl, "DI_SHA256", CONTROLLED_DI_SHA256), \
                mock.patch.object(pl, "_validate_di_audio", lambda di: None):
            yield

    def base_services(self, spec):
        # Construct the numerical fixture before patching identity constants;
        # its source calibration is the same tracked numerical asset.
        return self.h.services(
            spec["route"], hf=spec["hf"], missing=spec.get("missing"),
        )

    def services(self, base):
        self._make_synthetic_assets()
        return replace(base, rig_assets=self._assets, predictor_asset=self._predictor)

    def request(self, spec, out_name="case.krig"):
        return self.h.request(out_name=out_name, cab=spec["cab"])

    @staticmethod
    def argv(request):
        args = [
            "--nam", str(request.nam), "--out", str(request.out),
            "--di", str(request.di), "--probe", str(request.probe),
            "--nam-core", str(request.nam_core),
            "--work", str(request.work), "--cab", request.cab,
        ]
        if request.report_json is not None:
            args += ["--json", str(request.report_json)]
        if request.verbose:
            args.append("--verbose")
        if request.strict_rail:
            args.append("--strict-rail")
        if request.instrument is not None:
            args += ["--instrument", request.instrument]
        return args


def run_case(case: str, root: Path, entry: str = "api"):
    """Run one case through the public Python, module CLI or root CLI API."""
    spec = CASE_SPECS[case]
    replay = OfflineReplay(Path(root), metadata=spec["metadata"])
    request = replay.request(spec)
    base = replay.base_services(spec)
    captured = {}
    original_convert = pipe.convert

    with replay.identity():
        services = replay.services(base)

        def wrapped_convert(req, **kwargs):
            result = original_convert(req, services=services)
            captured["result"] = result
            return result

        if entry == "api":
            with (
                mock.patch.object(pipe, "convert", side_effect=wrapped_convert),
                contextlib.suppress(Refusal),
            ):
                converter.convert(request)
            rc = 0 if captured["result"].status in ("normal", "warning") else captured["result"].exit_code
            out = err = ""
        elif entry in ("module", "root"):
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "convert", side_effect=wrapped_convert):
                if entry == "module":
                    rc = cli.main(replay.argv(request), stdout=stdout, stderr=stderr)
                else:
                    with contextlib.redirect_stdout(stdout), \
                            contextlib.redirect_stderr(stderr):
                        rc = root_cli.main(replay.argv(request))
            out, err = stdout.getvalue(), stderr.getvalue()
        else:
            raise ValueError(entry)
    return {
        "result": captured["result"], "request": request, "replay": replay,
        "returncode": rc, "stdout": out, "stderr": err,
    }


def run_publication_failure(root: Path):
    """Run a real publication transaction with an injected final-rename failure."""
    spec = CASE_SPECS["c80_normal"]
    replay = OfflineReplay(Path(root), metadata=spec["metadata"])
    request = replay.request(spec)
    request.out.write_bytes(b"OLD-GOOD-RIG")
    report_path = Path(str(request.out) + ".json")
    report_path.write_text('{"old": true}\n', encoding="utf-8")
    old_rig_sha = _sha(request.out)
    old_report_sha = _sha(report_path)
    base = replay.base_services(spec)
    captured = {}
    original_convert = pipe.convert
    real_replace = os.replace

    with replay.identity():
        services = replay.services(base)

        def wrapped_convert(req, **kwargs):
            result = original_convert(req, services=services)
            captured["result"] = result
            return result

        def flaky_replace(src, dst, *args, **kwargs):
            try:
                same = Path(dst).resolve() == request.out.resolve()
            except OSError:
                same = False
            if same:
                raise OSError("injected final rig publish failure")
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(pipe, "convert", side_effect=wrapped_convert), \
                mock.patch.object(io_utils.os, "replace", side_effect=flaky_replace), contextlib.suppress(Refusal):
            converter.convert(request)
    return {
        "result": captured["result"], "request": request, "replay": replay,
        "old_rig_sha256": old_rig_sha, "old_report_sha256": old_report_sha,
        "old_report": report_path.read_bytes(),
    }


def _normalise_value(value, root: Path):
    if isinstance(value, dict):
        return {str(k): _normalise_value(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise_value(v, root) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        value = value.replace(str(root), "<scratch>").replace(str(ROOT), "<checkout>")
        # Match the paths recorded by the original pre-refactor baseline.
        prefix = "<checkout>/src/nam2krig/calibration/assets/"
        if value.startswith(prefix):
            name = value[len(prefix):]
            if name in {"table.json", "rig_defaults.json", "direct_rig_assets_v1.json"}:
                return "<checkout>/char/" + name
            if name in {"dense_predictor_v1.json", "synthetic-generic-4x12-v1.kpreset"}:
                return "<checkout>/src/nam2krig/calibration_assets/" + name
        if value.startswith("/"):
            return "<absolute-path>"
        return value
    return value


def normalise_trace(trace, root: Path):
    """Normalize paths and roundoff without changing replay decisions."""
    normalized = _normalise_value(io_utils.jsonable(trace), Path(root))
    return canonical_trace(normalized)


def digest_projection(value, prefix=""):
    """Collect digest fields without duplicating the full decision trace."""
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, str) and ("sha256" in key or key in {"digest", "asset_sha"}):
                out[path] = item
            else:
                out.update(digest_projection(item, path))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            out.update(digest_projection(item, f"{prefix}[{index}]"))
    return out


def snapshot(run, *, include_trace=True):
    result = run["result"]
    request = run["request"]
    replay = run["replay"]
    report_path = Path(str(request.out) + ".json")
    trace = normalise_trace(result.trace, replay.root)
    output = {
        "rig_exists": request.out.is_file(),
        "report_exists": report_path.is_file(),
        "rig_sha256": _sha(request.out) if request.out.is_file() else None,
        # Raw JSON contains scratch paths; pin its canonical normalized form.
        "report_sha256": hashlib.sha256(_canonical(trace)).hexdigest()
        if report_path.is_file() else None,
        "partial_names": sorted(
            p.name for p in request.out.parent.iterdir()
            if p.name.startswith(f".{request.out.name}.") or "publish-txn" in p.name
        ),
    }
    snap = {
        "trace_sha256": hashlib.sha256(_canonical(trace)).hexdigest(),
        "status": result.status,
        "exit_code": result.exit_code,
        "returncode": run.get("returncode", result.exit_code),
        "route": ((result.trace.get("route") or {}).get("decision") or {}).get("route"),
        "warnings": list(result.warnings),
        "refusal": result.refusal,
        "error": result.error,
        "input_identities": {
            "nam_sha256": replay.h.nam_sha,
            "di_sha256": replay.h.di_sha,
            "probe_sha256": replay.h.probe_sha,
            "renderer_sha256": replay.h.core_sha,
            "controlled_di_expected_sha256": CONTROLLED_DI_SHA256,
        },
        "controls": (result.trace.get("result") or {}).get("requested_controls"),
        "applied_controls": (result.trace.get("result") or {}).get("applied_controls"),
        "intermediate_digests": digest_projection(trace),
        "output": output,
    }
    if include_trace:
        snap["trace"] = trace
    if "old_rig_sha256" in run:
        snap["preserved"] = {
            "old_rig_sha256": run["old_rig_sha256"],
            "old_report_sha256": run["old_report_sha256"],
            "rig_unchanged": _sha(request.out) == run["old_rig_sha256"],
            "report_unchanged": _sha(report_path) == run["old_report_sha256"],
        }
    return snap


def expected_document():
    """Return the immutable shape used by the checked-in baseline expectations."""
    return {
        "schema": "nam2krig.task94.replay/1",
        "provenance": {
            "starting_sha256": "697306d4940f404c1ffdfa3438687bf103e01735",
            "controlled_di_sha256": CONTROLLED_DI_SHA256,
            "identity_scope": "test-only synthetic calibration identity copies; numerical assets unchanged",
            "numeric_canonicalization": "finite floats rounded to 9 decimal places for golden hashes only",
            "volatile_fields": (
                "absolute scratch/checkout paths and floating-point roundoff only; "
                "fixed synthetic metadata retained"
            ),
        },
        "cases": {},
    }
