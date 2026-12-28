"""Task 94A deterministic, redistributable baseline replay."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import replay94

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = json.loads((ROOT / "tests" / "data" / "94_replay_expectations.json").read_text())


def _run(case, root, entry="api"):
    if case == "publication_failure":
        return replay94.run_publication_failure(root)
    return replay94.run_case(case, root, entry=entry)


@pytest.mark.parametrize("case", [*replay94.CASE_SPECS, "publication_failure"])
def test_frozen_baseline_replay(case, tmp_path):
    actual = replay94.snapshot(_run(case, tmp_path), include_trace=False)
    assert actual == EXPECTED["cases"][case]


@pytest.mark.parametrize("case", list(replay94.CASE_SPECS))
@pytest.mark.parametrize("entry", ["api", "module", "root"])
def test_public_entry_point_parity(case, entry, tmp_path):
    run = _run(case, tmp_path, entry=entry)
    actual = replay94.snapshot(run, include_trace=False)
    assert actual == EXPECTED["cases"][case]
    assert run["returncode"] == EXPECTED["cases"][case]["exit_code"]
    if entry != "api":
        if actual["status"] in ("normal", "warning"):
            assert "built " in run["stdout"]
        elif actual["status"] == "refused":
            assert "REFUSED [" in run["stdout"]
            assert "REFUSED [" in run["stderr"]
        else:
            assert "ERROR [" in run["stdout"]
            assert "ERROR [" in run["stderr"]


def test_warning_and_refusal_diagnostics_are_not_hidden(tmp_path):
    warning = _run("c80_partial_warning", tmp_path / "warning", entry="module")
    assert warning["returncode"] == 0
    assert "WARNING [incomplete_inferred_drive]" in warning["stderr"]
    assert "warnings=1" in warning["stdout"]
    refusal = _run("c80_refusal", tmp_path / "refusal", entry="root")
    assert refusal["returncode"] == 2
    assert "no_valid_source_knees" in refusal["stderr"]
    assert not refusal["request"].out.exists()


def test_controlled_di_is_rejected_without_test_identity_patch(tmp_path):
    replay = replay94.OfflineReplay(tmp_path, metadata={"gear_type": "amp_cab"})
    spec = replay94.CASE_SPECS["c80_normal"]
    request = replay.request(spec)
    result = replay94.pipe.convert(request, services=replay.base_services(spec))
    assert result.status == "refused"
    assert result.refusal["code"] == "di_digest_mismatch"
    assert replay94._sha(request.di) == replay94.CONTROLLED_DI_SHA256
    assert replay94.CONTROLLED_DI_SHA256 != replay94.REAL_DI_SHA256
    assert not request.out.exists()


def test_repeat_runs_are_byte_and_semantic_deterministic(tmp_path):
    first = _run("c80_normal", tmp_path / "first")
    second = _run("c80_normal", tmp_path / "second")
    a = replay94.snapshot(first, include_trace=False)
    b = replay94.snapshot(second, include_trace=False)
    assert a == b
    assert first["request"].out.read_bytes() == second["request"].out.read_bytes()
