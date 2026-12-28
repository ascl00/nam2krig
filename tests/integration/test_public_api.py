"""Regression tests for the documented module and package-level APIs."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import nam2krig
from nam2krig import converter, pipeline
from nam2krig.request import DEFAULT_PROBE


def test_package_exports_share_canonical_entry_points():
    assert nam2krig.__version__
    assert nam2krig.convert is pipeline.convert
    assert callable(converter.convert)
    for name in (
        "BuildResult", "PipelineServices", "Request", "ResolvedPaths",
        "Refusal", "CompositionRefusal", "main", "parse_request", "run_request",
    ):
        assert hasattr(nam2krig, name), name


def test_single_cell_module_cli_runs_instead_of_exiting_silently(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    out = tmp_path / "missing.krig"
    proc = subprocess.run(
        [sys.executable, "-m", "nam2krig.single_cell_cli",
         "--nam", str(tmp_path / "missing.nam"), "--out", str(out)],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "REFUSED" in proc.stdout + proc.stderr
    assert not out.exists()


def test_default_probe_and_packaged_probe_are_present():
    import hashlib

    packaged = Path(__file__).resolve().parents[2] / "src" / "nam2krig" / "calibration" / "assets" / "probe.wav"
    assert packaged.is_file()
    assert DEFAULT_PROBE.is_file()
    expected = "3050f637abd871bfab26ce06bf1eabc73d80bf2838fb1ab1e70f25a3f0c10823"
    assert hashlib.sha256(packaged.read_bytes()).hexdigest() == expected


def test_single_cell_module_help_is_visible():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "nam2krig.single_cell_cli", "--help"],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode == 0
    assert "usage:" in proc.stdout
    assert "validated single-cell pipeline" in proc.stdout


def test_unreadable_bundled_cabinet_returns_io_error(tmp_path, monkeypatch):
    from test_single_cell_integration import SyntheticHarness
    h = SyntheticHarness(tmp_path)
    req = h.request(cab="on")
    preset = pipeline.RigAssets().c80_asset_path
    original = pipeline._sha_file

    def fail_read(path):
        if path == preset:
            raise PermissionError(13, "Permission denied", str(path))
        return original(path)

    monkeypatch.setattr(pipeline, "_sha_file", fail_read)
    result = pipeline.convert(req, services=h.services("C80"))
    assert result.status == "error" and result.exit_code == 1
    assert result.error["code"] == "io_error"
    assert str(preset) in result.error["reason"]
    assert not req.out.exists()


def test_rail_and_render_paths_match_request_defaults():
    from nam2krig import request
    from nam2krig.measure import renderer, source

    assert renderer.DEFAULT_NAM_CORE == source.NAM_CORE == request.NAM_CORE
    assert source.DEFAULT_DI == request.DEFAULT_DI
