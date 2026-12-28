"""Task 93B source-observation and bounded-retry stage tests."""
from __future__ import annotations


import pytest

from nam2krig.measure import compression as dr
from nam2krig.dense_types import DenseMeasurement, KneePoint
from nam2krig.measure.source import (
    BOUNDED_RETRY_POLICY,
    KEMPER_RATE_HZ,
    KNEE_BINS,
    KNEE_HZ,
    NATIVE_RATE_HZ,
    SourceObservationError,
    observations_from_records,
    observe_source,
    validate_observation_records,
)

PROTOCOL = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
EFFECTIVE = "1fa860721b328eceb3d722db2f4cd32dff07579e40b2ca59c9b33f292fa38895"
SRC = "a" * 64
CORE = "b" * 64


def _points(*overrides):
    by_k = {k: dict(k=k, hz=KNEE_HZ[k], status="ok", knee_dbfs=-30.0 - 0.1 * k,
                    reason=None, quality_flags=(), stimulus_digest=None)
            for k in KNEE_BINS}
    for item in overrides:
        by_k[item["k"]].update(item)
    return [by_k[k] for k in KNEE_BINS]


def _measurement(points=None):
    pts = tuple(KneePoint(**p) for p in (points or _points()))
    return DenseMeasurement(points=pts, protocol_digest=PROTOCOL,
                            source_digest=SRC, core_digest=CORE,
                            cache_provenance={"cache": "synthetic"})


def _retry_report(effective_points, *, applied=True, attempted=True,
                  skipped=None, failure=None, recovered=(7,), protocol="EXT",
                  bins=None, failed_bin=None):
    eff = None
    if effective_points is not None:
        eff = DenseMeasurement(points=tuple(KneePoint(**p) for p in effective_points),
                               protocol_digest=EFFECTIVE, source_digest=SRC,
                               core_digest=CORE, cache_provenance={})
    report = {
        "schema": "nam2krig.single-cell.measurement-retries/1",
        "applied": bool(applied), "attempted": bool(attempted),
        "skipped_reason": skipped, "failure_reason": failure,
        "recovered_bins": list(recovered), "bins": bins or {},
    }
    if failed_bin is not None:
        report["failed_bin"] = failed_bin
    return dr.RetryReport(
        attempted=attempted, applied=applied, skipped_reason=skipped,
        failure_reason=failure, original_measurement=_measurement(),
        effective_measurement=eff, report=report)


def test_bounded_policy_is_one_pass_reason_specific_three_repeats():
    assert BOUNDED_RETRY_POLICY["max_passes_per_source"] == 1
    assert BOUNDED_RETRY_POLICY["protocols_per_bin"] == 1
    assert BOUNDED_RETRY_POLICY["repeat_count"] == 3
    assert BOUNDED_RETRY_POLICY["loop_until_pass"] is False
    assert BOUNDED_RETRY_POLICY["eligible_reasons"] == {
        "floor_limited": "M2A", "window_not_settled": "EXT"}
    assert set(BOUNDED_RETRY_POLICY["eligible_reasons"].values()) == {"EXT", "M2A"}


def test_rates_and_grid_are_exact_and_inconsistent_rates_rejected():
    assert NATIVE_RATE_HZ == 48000 and KEMPER_RATE_HZ == 44100
    for k in KNEE_BINS:
        assert KNEE_HZ[k] == pytest.approx(k * 44100.0 / 512.0, rel=0, abs=0)
    obs = observe_source(_measurement(), allow_retries=False)
    assert obs.native_rate_hz == 48000 and obs.kemper_rate_hz == 44100
    assert obs.bin_hz == 44100.0 / 512.0
    with pytest.raises(SourceObservationError, match="native NAM rate"):
        observe_source(_measurement(), native_rate_hz=44100, allow_retries=False)
    with pytest.raises(SourceObservationError, match="output rate"):
        observe_source(_measurement(), output_rate_hz=48000, allow_retries=False)
    bad = _points({"k": 7, "hz": 602.9})
    with pytest.raises(SourceObservationError, match="wrong_source_knee_frequency"):
        validate_observation_records(bad)


def test_all_40_observations_and_reasons_preserved_without_retry():
    pts = _points(
        {"k": 5, "status": "invalid", "knee_dbfs": None, "reason": "marker_drift_exceeded",
         "quality_flags": ("restart_probe_window_not_settled:1",)},
        {"k": 32, "status": "unavailable", "knee_dbfs": None,
         "reason": "multiple_knee_slope_crossings"},
        {"k": 39, "status": "unavailable", "knee_dbfs": None,
         "reason": "no_knee_slope_crossing"},
    )
    obs = observe_source(_measurement(pts), allow_retries=False,
                         protocol_digest=PROTOCOL, source_digest=SRC, core_digest=CORE)
    assert len(obs.points) == 40 and len(obs.original_points) == 40
    assert obs.valid_bins == tuple(k for k in KNEE_BINS if k not in (5, 32, 39))
    assert dict(obs.invalid_reasons) == {
        5: "marker_drift_exceeded", 32: "multiple_knee_slope_crossings",
        39: "no_knee_slope_crossing"}
    assert obs.points[3].quality_flags == ("restart_probe_window_not_settled:1",)
    assert obs.retries.attempted is False and obs.retries.attempts == 0
    assert obs.unresolved_onset_bins == (32,)
    payload = obs.to_dict()
    assert payload["knee_count"] == 40
    assert payload["invalid_reasons"] == [[5, "marker_drift_exceeded"],
                                          [32, "multiple_knee_slope_crossings"],
                                          [39, "no_knee_slope_crossing"]]
    # No native/timing dependence in the pure record.
    assert obs.points[0].to_knee_point().k == 2


def test_bounded_retry_applied_once_preserves_original_reason_and_marks_origin():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})
    eff = _points({"k": 7, "status": "ok", "knee_dbfs": -73.381681, "reason": None})
    calls = []

    def fake_retry(**kwargs):
        calls.append(kwargs)
        return _retry_report(
            eff, recovered=(7,), protocol="EXT",
            bins={"7": {"protocol_id": "EXT", "accepted": True,
                        "selected_knee_dbfs": -73.381681}})

    obs = observe_source(_measurement(pts), retry_fn=fake_retry,
                         retry_kwargs={"marker": 1})
    assert len(calls) == 1 and calls[0] == {"marker": 1}
    assert obs.retries.attempted is True and obs.retries.applied is True
    assert obs.retries.attempts == 1 and obs.retries.max_attempts == 1
    assert obs.retries.recovered_bins == (7,)
    assert obs.retries.protocols == ("EXT",)
    assert obs.retries.repeat_count == 3
    assert obs.retries.original_invalid_bins[0]["reason"] == "window_not_settled"
    by_orig = {p.k: p for p in obs.original_points}
    by_eff = {p.k: p for p in obs.points}
    assert by_orig[7].ok is False and by_orig[7].reason == "window_not_settled"
    assert by_eff[7].ok is True and by_eff[7].knee_dbfs == -73.381681
    assert by_eff[7].retry_protocol == "EXT" and by_eff[7].retry_selected is True
    assert by_eff[7].origin == "retry"
    assert by_eff[8] == by_orig[8]
    assert obs.protocol_digest == EFFECTIVE
    assert obs.original_protocol_digest == PROTOCOL
    assert obs.warnings == ()
    assert obs.attempted_mask == (True,) * len(KNEE_BINS)
    assert obs.measured_mask == obs.attempted_mask


def test_floor_limited_maps_to_m2a_and_retry_calls_stay_bounded():
    pts = _points({"k": 17, "status": "invalid", "knee_dbfs": None,
                   "reason": "floor_limited"})
    eff = _points({"k": 17, "status": "ok", "knee_dbfs": -32.698902, "reason": None})
    calls = []

    def fake_retry(**kwargs):
        calls.append(1)
        return _retry_report(
            eff, recovered=(17,), protocol="M2A",
            bins={"17": {"protocol_id": "M2A", "accepted": True}})

    obs = observe_source(_measurement(pts), retry_fn=fake_retry)
    assert calls == [1]
    assert obs.retries.protocols == ("M2A",)
    assert obs.points[KNEE_BINS.index(17)].retry_protocol == "M2A"
    assert obs.points[KNEE_BINS.index(17)].ok


def test_ineligible_reason_skips_retries_with_zero_calls():
    pts = _points({"k": 32, "status": "unavailable", "knee_dbfs": None,
                   "reason": "multiple_knee_slope_crossings"})

    def should_not_call(**kwargs):
        raise AssertionError("ineligible reason must not invoke retry stage")

    obs = observe_source(_measurement(pts), retry_fn=should_not_call)
    assert obs.retries.attempted is False
    assert obs.retries.skipped_reason == "ineligible_reason"
    assert obs.retries.attempts == 0
    assert obs.warnings == ()
    assert obs.points[KNEE_BINS.index(32)].reason == "multiple_knee_slope_crossings"


def test_retries_disabled_skips_with_zero_calls():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})

    def should_not_call(**kwargs):
        raise AssertionError("disabled retries must not invoke retry stage")

    obs = observe_source(_measurement(pts), retry_fn=should_not_call,
                         allow_retries=False)
    assert obs.retries.skipped_reason == "retries_disabled"
    assert obs.retries.attempts == 0
    # A skipped retry does not erase the original acquisition attempt.
    assert obs.attempted_mask == (True,) * len(KNEE_BINS)
    assert all(p.attempted for p in obs.original_points)


def test_failed_retry_keeps_original_observation_and_warns_once():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})
    calls = []

    def fake_retry(**kwargs):
        calls.append(1)
        return _retry_report(None, applied=False, attempted=True,
                             failure="retry_gates_failed", recovered=(),
                             failed_bin=7,
                             bins={"7": {"protocol_id": "EXT", "accepted": False}})

    obs = observe_source(_measurement(pts), retry_fn=fake_retry)
    assert calls == [1]
    assert obs.retries.attempted is True and obs.retries.applied is False
    assert obs.retries.failure_reason == "retry_gates_failed"
    assert obs.retries.attempts == 1
    assert obs.points[KNEE_BINS.index(7)].ok is False
    assert obs.points[KNEE_BINS.index(7)].reason == "window_not_settled"
    assert obs.protocol_digest == PROTOCOL
    assert len(obs.warnings) == 1
    warning = obs.warnings[0]
    assert warning.code == "measurement_retry_failed"
    assert warning.stage == "measurement"
    assert warning.bins == (7,)
    assert "failed bin k=7" in warning.observed
    assert warning.action and warning.consequence


def test_retry_effective_measurement_must_not_change_previously_valid_bin():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})
    tampered = _points(
        {"k": 7, "status": "ok", "knee_dbfs": -73.0, "reason": None},
        {"k": 8, "status": "ok", "knee_dbfs": -99.0, "reason": None},
    )

    def fake_retry(**kwargs):
        return _retry_report(tampered, recovered=(7,), protocol="EXT",
                             bins={"7": {"protocol_id": "EXT"}})

    with pytest.raises(SourceObservationError,
                       match="retry_modified_previously_valid_observation"):
        observe_source(_measurement(pts), retry_fn=fake_retry)


def test_retry_must_use_an_approved_protocol_and_have_distinct_digest():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})
    eff = _points({"k": 7, "status": "ok", "knee_dbfs": -73.0, "reason": None})

    def bad_protocol(**kwargs):
        return _retry_report(eff, recovered=(7,), protocol="M4A",
                             bins={"7": {"protocol_id": "M4A"}})

    with pytest.raises(SourceObservationError, match="retry_used_unapproved_protocol"):
        observe_source(_measurement(pts), retry_fn=bad_protocol)

    def same_digest(**kwargs):
        rep = _retry_report(eff, recovered=(7,), protocol="EXT",
                            bins={"7": {"protocol_id": "EXT"}})
        eff_same = DenseMeasurement(
            points=rep.effective_measurement.points, protocol_digest=PROTOCOL,
            source_digest=SRC, core_digest=CORE, cache_provenance={})
        return dr.RetryReport(
            attempted=True, applied=True, skipped_reason=None, failure_reason=None,
            original_measurement=rep.original_measurement,
            effective_measurement=eff_same, report=rep.report)

    with pytest.raises(SourceObservationError, match="distinct"):
        observe_source(_measurement(pts), retry_fn=same_digest)


def test_retry_errors_propagate_and_are_not_benign_fallbacks():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})

    def failing(**kwargs):
        raise dr.RetryRenderError("native renderer launch failed")

    with pytest.raises(dr.RetryRenderError):
        observe_source(_measurement(pts), retry_fn=failing)


def test_retry_applied_without_effective_measurement_is_an_error():
    pts = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                   "reason": "window_not_settled"})

    def fake(**kwargs):
        return _retry_report(None, applied=True, attempted=True, recovered=(7,))

    with pytest.raises(SourceObservationError, match="without an effective measurement"):
        observe_source(_measurement(pts), retry_fn=fake)


def test_live_observer_rejects_explicitly_skipped_probe():
    points = _points()
    points[0].update(status="skipped", knee_dbfs=None, reason="probe_skipped")
    with pytest.raises(SourceObservationError, match="skipped source probe"):
        observe_source(_measurement(points), allow_retries=False)


def test_contradictory_observations_and_malformed_shapes_raise():
    duplicate = _points() + [dict(k=2, hz=KNEE_HZ[2], status="ok", knee_dbfs=-1.0)]
    with pytest.raises(SourceObservationError, match="contradictory_duplicate_observation"):
        validate_observation_records(duplicate)
    conflicting = _points({"k": 7, "status": "ok", "knee_dbfs": -30.0, "valid": False})
    with pytest.raises(SourceObservationError, match="contradictory_observation_validity"):
        validate_observation_records(conflicting)
    missing_record = _points()[:-1]
    with pytest.raises(SourceObservationError, match="incomplete_source_observations"):
        validate_observation_records(missing_record)
    nonfinite = _points({"k": 7, "status": "ok", "knee_dbfs": float("nan")})
    with pytest.raises(SourceObservationError, match="must be finite"):
        validate_observation_records(nonfinite)
    with pytest.raises(SourceObservationError, match="outside 2..41"):
        validate_observation_records(_points() + [dict(k=42, hz=42 * KNEE_HZ[2],
                                                       status="ok", knee_dbfs=-10.0)])


def test_ok_status_without_value_is_retained_invalid_not_invented():
    pts = _points({"k": 7, "status": "ok", "knee_dbfs": None, "reason": None})
    records = validate_observation_records(pts)
    rec = records[KNEE_BINS.index(7)]
    assert rec.ok is False and rec.valid is False
    assert rec.reason == "missing_knee_value" and rec.knee_dbfs is None


def test_frozen_record_constructor_validates_retry_consistency():
    original = _points({"k": 7, "status": "invalid", "knee_dbfs": None,
                        "reason": "window_not_settled"})
    effective = _points({"k": 7, "status": "ok", "knee_dbfs": -73.381681,
                         "retry_protocol": "EXT", "retry_selected": True,
                         "origin": "retry"})
    obs = observations_from_records(
        effective, original_points=original, source_digest=SRC, core_digest=CORE,
        protocol_digest=EFFECTIVE, original_protocol_digest=PROTOCOL,
        retry_applied=True, retry_attempted=True, retry_protocols=("EXT",))
    assert obs.valid_bins == KNEE_BINS
    assert obs.retries.applied is True and obs.retries.protocols == ("EXT",)
    assert obs.original_points[KNEE_BINS.index(7)].reason == "window_not_settled"
    assert obs.points[KNEE_BINS.index(7)].retry_protocol == "EXT"
    with pytest.raises(SourceObservationError, match="distinct effective protocol"):
        observations_from_records(
            effective, original_points=original, source_digest=SRC, core_digest=CORE,
            protocol_digest=PROTOCOL, original_protocol_digest=PROTOCOL,
            retry_applied=True)
    bad_effective = list(effective)
    bad_effective[KNEE_BINS.index(8)] = dict(
        bad_effective[KNEE_BINS.index(8)], knee_dbfs=-99.0)
    with pytest.raises(SourceObservationError,
                       match="retry_modified_previously_valid_observation"):
        observations_from_records(
            bad_effective, original_points=original, source_digest=SRC,
            core_digest=CORE, protocol_digest=EFFECTIVE,
            original_protocol_digest=PROTOCOL, retry_applied=True)
