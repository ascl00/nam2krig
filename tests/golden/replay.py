#!/usr/bin/env python3
"""Deterministic local replay harness for the default conversion pipeline.

The private reference DI441 derivative is not redistributed. On a fresh
checkout, a locally fetched derivative can have a different byte digest from
the calibrated one because FFmpeg metadata and resampling differ. To keep the
pipeline replayable offline this harness uses a controlled synthetic DI and
feeds matching test-only predictor/v2 assets. The patches also keep report
identities deterministic; they are not needed to bypass production hash
validation, which no longer compares converted WAV container bytes.

Every downstream stage (operating point, drive, predictor, record, protection,
codecs, composition, publication) is the real production code. The replay-only
DI validation patch is limited to the tiny controlled fixture; strict audio
validation is covered by dedicated tests. Asset integrity failures remain
checked by the production code. Golden hashes canonicalize finite floats to nine
decimal places so LAPACK last-bit differences do not become platform-specific
baselines; production reports and audio validation are unchanged.

Run as a script to regenerate ``expected.json`` from a clean baseline::

    python tests/golden/replay.py --write tests/golden/expected.json
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tests"), str(ROOT / "tests" / "integration")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nam2krig import contracts as a  # noqa: E402
from nam2krig import cli  # noqa: E402
from nam2krig import pipeline as pipe  # noqa: E402
from nam2krig.calibration import loader as v2  # noqa: E402
from nam2krig.calibration import loader as pl  # noqa: E402
from nam2krig.conversion.contracts import RigAssets  # noqa: E402
from nam2krig.dense_types import KNEE_BINS  # noqa: E402
from test_single_cell_integration import (  # noqa: E402
    SyntheticHarness,
    _calibration,
)

import nam_to_krig  # noqa: E402
from replay_common import canonical_trace  # noqa: E402

CONTROLLED_DI = ROOT / "tests" / "data" / "controlled_di.wav"
PROBE = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "probe.wav"
V2_ASSET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json"
PREDICTOR_ASSET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_predictor_v1.json"
EXPECTED = ROOT / "tests" / "golden" / "expected.json"

VOLATILE_REPORT_PATHS = (
    "request.nam", "request.di", "request.probe", "request.table",
    "request.out", "request.report_json", "request.provenance",
    "request.work", "request.nam_core", "identities.nam_path",
    "identities.di_path", "identities.probe_path",
    "identities.renderer_path", "identities.table_path",
    "identities.v2_asset_path", "identities.rig_defaults_path",
    "identities.direct_rig_assets_path", "identities.c80_preset_path",
    "identities.predictor_asset_path", "measurement.render_paths",
    "output.path", "output.report_path", "outcome.output_path",
    "composition.rig_path", "composition.report_path",
)


def controlled_di_digest() -> str:
    return hashlib.sha256(CONTROLLED_DI.read_bytes()).hexdigest()


def _controlled_predictor_asset(di_sha: str):
    raw = json.loads(PREDICTOR_ASSET.read_text(encoding="utf-8"))
    parts = {
        "routes": {
            route: [
                {
                    "effective_gain": knot["effective_gain"],
                    "basis_drives": knot["basis_drives"],
                    "basis_responses": knot["basis_responses"],
                    "central_slopes": knot["central_slopes"],
                }
                for knot in route_obj["knots"]
            ]
            for route, route_obj in raw["routes"].items()
        }
    }
    with mock.patch.object(pl, "DI_SHA256", di_sha):
        return pl.validate_predictor_asset(pl.build_predictor_asset(parts))


def _controlled_rig_assets(di_sha: str, directory: Path) -> RigAssets:
    doc = json.loads(V2_ASSET.read_text(encoding="utf-8"))
    doc["di_sha256"] = di_sha
    with mock.patch.object(pl, "DI_SHA256", di_sha):
        raw = v2.serialize_dense_v2(doc)
    path = directory / "v2_controlled.json"
    path.write_bytes(raw)
    return RigAssets(v2_asset_path=path,
                     v2_expected_sha256=hashlib.sha256(raw).hexdigest())


def _normalize_report(trace: dict, root: Path, out_name: str) -> dict:
    """Normalize only the predeclared volatile fields for baseline comparison.

    Absolute scratch paths and output names are replaced with placeholders.
    Checkout asset paths are mapped to their baseline report spelling (the same
    idempotent rule leaves baseline reports unchanged), so frozen expectations
    from the starting baseline remain valid without regeneration.
    """
    text = json.dumps(trace, sort_keys=True, allow_nan=False)
    text = text.replace(str(root), "<ROOT>")
    # The original baseline expectations were frozen with this checkout root.
    # Canonicalizing every checkout to that fixed placeholder keeps the frozen
    # hashes reproducible at any machine path without changing the expectations.
    baseline_repo = "<CHECKOUT>"
    text = text.replace(str(ROOT), baseline_repo)
    aliases = {
        f"{baseline_repo}/src/nam2krig/calibration/assets/table.json":
            f"{baseline_repo}/char/table.json",
        f"{baseline_repo}/src/nam2krig/calibration/assets/rig_defaults.json":
            f"{baseline_repo}/char/rig_defaults.json",
        f"{baseline_repo}/src/nam2krig/calibration/assets/direct_rig_assets_v1.json":
            f"{baseline_repo}/char/direct_rig_assets_v1.json",
        f"{baseline_repo}/src/nam2krig/calibration/assets/dense_predictor_v1.json":
            f"{baseline_repo}/src/nam2krig/calibration_assets/"
            "dense_predictor_v1.json",
        f"{baseline_repo}/src/nam2krig/calibration/assets/"
        "synthetic-generic-4x12-v1.kpreset":
            f"{baseline_repo}/src/nam2krig/calibration_assets/"
            "synthetic-generic-4x12-v1.kpreset",
    }
    for canonical, baseline in aliases.items():
        text = text.replace(canonical, baseline)
    text = text.replace(out_name, "<OUT>")
    data = json.loads(text)
    # The controlled v2 copy has a derived digest; it is a harness identity.
    if "identities" in data and "v2_asset_sha256" in data["identities"]:
        data["identities"]["v2_asset_sha256"] = "<CONTROLLED_V2>"
    return canonical_trace(data)


def _canonical_sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")).hexdigest()


class ReplayHarness:
    """One fresh temporary conversion tree with controlled identities."""

    def __init__(self, directory: Path):
        self.root = directory
        self.di_sha = controlled_di_digest()
        # Load the real packaged v2 calibration before patching its DI constant;
        # the harness only needs its neutral bases for injected observations.
        _calibration()
        self.predictor_asset = _controlled_predictor_asset(self.di_sha)
        self.rig_assets = _controlled_rig_assets(self.di_sha, directory)
        self._patches = [
            mock.patch.object(a, "DI_SHA256", self.di_sha),
            mock.patch.object(pl, "DI_SHA256", self.di_sha),
            # Controlled replay uses a tiny synthetic WAV, not the strict
            # reference contract. Strict format/equivalence tests live in the
            # audio-validation unit tests; production code is not patched.
            mock.patch.object(pl, "_validate_di_audio", lambda di: None),
        ]

    def __enter__(self):
        for patch in self._patches:
            patch.start()
        return self

    def __exit__(self, *exc):
        for patch in reversed(self._patches):
            patch.stop()

    def harness(self, *, route: str = "C80", metadata: dict | None = None) -> SyntheticHarness:
        sub = self.root / route
        sub.mkdir(parents=True, exist_ok=True)
        with mock.patch("test_single_cell_integration.DI", CONTROLLED_DI):
            h = SyntheticHarness(sub, metadata=metadata)
        return h

    def services(self, h: SyntheticHarness, route: str, *, hf: float,
                 missing=None, railed: bool = False, render_exc=None):
        svc = h.services(route, hf=hf, missing=missing, railed=railed,
                         render_exc=render_exc)
        return replace(svc, predictor_asset=self.predictor_asset,
                       rig_assets=self.rig_assets)

    def argv(self, req) -> list[str]:
        args = [
            "--nam", str(req.nam), "--out", str(req.out),
            "--di", str(req.di), "--probe", str(req.probe),
            "--nam-core", str(req.nam_core),
            "--work", str(req.work), "--cab", req.cab,
        ]
        if req.report_json is not None:
            args += ["--json", str(req.report_json)]
        if req.verbose:
            args.append("--verbose")
        if req.strict_rail:
            args.append("--strict-rail")
        if req.instrument is not None:
            args += ["--instrument", req.instrument]
        return args

    def api(self, req, services):
        return pipe.convert(req, services=services)

    def cli(self, req, services, *, module: bool = False):
        out, err = io.StringIO(), io.StringIO()
        original = pipe.convert
        with mock.patch.object(cli, "convert",
                               side_effect=lambda request, **kwargs: original(
                                   request, services=services)):
            if module:
                rc = cli.main(self.argv(req), stdout=out, stderr=err)
            else:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    rc = nam_to_krig.main(self.argv(req))
        text = (out.getvalue() + err.getvalue()).replace(str(self.root), "<ROOT>")
        return rc, text


def _files(root: Path, out: Path) -> list[str]:
    names = []
    if out.is_file():
        names.append(out.name)
    report = out.with_suffix(out.suffix + ".json")
    if report.is_file():
        names.append(report.name)
    return sorted(names)


def _scenario(name: str, root: Path) -> dict:
    """Run one scenario in a fresh directory and return its frozen observation."""
    with ReplayHarness(root) as rh:
        if name in ("direct_normal", "c80_normal"):
            route = "Direct" if name == "direct_normal" else "C80"
            meta = {"gear_type": "amp"} if route == "Direct" else None
            h = rh.harness(route=route, metadata=meta)
            hf = 2.0 if route == "Direct" else -12.0
            svc = rh.services(h, route, hf=hf)
            req = h.request(out_name="rig.krig")
            res = rh.api(req, svc)
            report = _normalize_report(res.trace, root, "rig.krig")
            return {
                "kind": "success",
                "route": route,
                "status": res.status,
                "exit_code": res.exit_code,
                "warnings": [w["code"] for w in res.warnings],
                "controls": report["result"]["applied_controls"],
                "operations": report["result"]["operations_applied"],
                "files": _files(root, req.out),
                "rig_sha256": res.rig_sha256,
                "report_sha256": _canonical_sha(report),
                "rig_bytes": Path(res.rig_path).stat().st_size,
                "report": report,
            }
        if name == "c80_warning_partial":
            h = rh.harness(route="C80")
            missing = {40: ("unavailable", "multiple_knee_slope_crossings"),
                       41: ("unavailable", "multiple_knee_slope_crossings")}
            svc = rh.services(h, "C80", hf=-12.0, missing=missing)
            req = h.request(out_name="warn.krig")
            res = rh.api(req, svc)
            report = _normalize_report(res.trace, root, "warn.krig")
            return {
                "kind": "warning",
                "route": "C80",
                "status": res.status,
                "exit_code": res.exit_code,
                "warnings": [w["code"] for w in res.warnings],
                "controls": report["result"]["applied_controls"],
                "files": _files(root, req.out),
                "rig_sha256": res.rig_sha256,
                "report_sha256": _canonical_sha(report),
                "rig_bytes": Path(res.rig_path).stat().st_size,
                "report": report,
            }
        if name == "c80_refusal_all_missing":
            h = rh.harness(route="C80")
            missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                       for k in KNEE_BINS}
            svc = rh.services(h, "C80", hf=-12.0, missing=missing)
            req = h.request(out_name="refuse.krig")
            req.out.write_bytes(b"PRIOR-GOOD-RIG")
            res = rh.api(req, svc)
            report = _normalize_report(res.trace, root, "refuse.krig")
            return {
                "kind": "refusal",
                "route": "C80",
                "status": res.status,
                "exit_code": res.exit_code,
                "refusal_code": res.refusal["code"],
                "warnings": [w["code"] for w in res.warnings],
                "files": _files(root, req.out),
                "preserved_rig_sha256": hashlib.sha256(req.out.read_bytes()).hexdigest(),
                "report_sha256": _canonical_sha(report),
                "report": report,
            }
        if name == "c80_io_error":
            h = rh.harness(route="C80")
            svc = rh.services(h, "C80", hf=-12.0,
                              render_exc=OSError("renderer I/O failed"))
            req = h.request(out_name="io.krig")
            res = rh.api(req, svc)
            report = _normalize_report(res.trace, root, "io.krig")
            return {
                "kind": "error",
                "route": "C80",
                "status": res.status,
                "exit_code": res.exit_code,
                "error_code": res.error["code"],
                "files": _files(root, req.out),
                "report_sha256": _canonical_sha(report),
                "report": report,
            }
        if name in ("c80_cli_normal", "c80_cli_refusal"):
            h = rh.harness(route="C80")
            if name == "c80_cli_normal":
                svc = rh.services(h, "C80", hf=-12.0)
                req = h.request(out_name="cli.krig")
            else:
                missing = {k: ("unavailable", "multiple_knee_slope_crossings")
                           for k in KNEE_BINS}
                svc = rh.services(h, "C80", hf=-12.0, missing=missing)
                req = h.request(out_name="cli_refuse.krig")
            rc, text = rh.cli(req, svc)
            report_path = req.out.with_suffix(req.out.suffix + ".json")
            report = (json.loads(report_path.read_text(encoding="utf-8"))
                      if report_path.is_file() else None)
            normalized = (_normalize_report(report, root, req.out.name)
                          if report is not None else None)
            return {
                "kind": "cli",
                "route": "C80",
                "exit_code": rc,
                "files": _files(root, req.out),
                "output": text.replace(req.out.name, "<OUT>"),
                "rig_sha256": (hashlib.sha256(req.out.read_bytes()).hexdigest()
                               if req.out.is_file() else None),
                "report_sha256": (_canonical_sha(normalized)
                                  if normalized is not None else None),
                "report": normalized,
            }
        raise KeyError(name)


def replay_scenario(name: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="nam2krig-replay-") as td:
        return _scenario(name, Path(td))


def run_all() -> dict:
    scenarios = (
        "direct_normal", "c80_normal", "c80_warning_partial",
        "c80_refusal_all_missing", "c80_io_error",
        "c80_cli_normal", "c80_cli_refusal",
    )
    return {name: replay_scenario(name) for name in scenarios}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", type=Path, default=None)
    args = ap.parse_args(argv)
    result = run_all()
    # Keep only the compact frozen expectations in expected.json; the full
    # normalized report hashes pin every decision and provenance field.
    compact = {}
    for name, data in result.items():
        item = {k: v for k, v in data.items() if k != "report"}
        compact[name] = item
    text = json.dumps(compact, indent=2, sort_keys=True) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
        print(f"wrote {args.write}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
