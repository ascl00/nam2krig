"""Task 93B drive-correction inference prototype tests."""
from __future__ import annotations

import math

import pytest

from nam2krig import dense_prediction as dp
from nam2krig.conversion.drive import (
    DRIVE_PROPOSAL_STATUS,
    build_drive_with_inferred_corrections,
)
from nam2krig.dense_types import (
    BIN_HZ,
    KNEE_BINS,
    KNEE_COUNT,
    TAPER_BINS,
    NeutralPrediction,
    GainBracket,
)
from nam2krig.measure.source import SourceObservationError, observations_from_records

PROTOCOL = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
SRC = "a" * 64
CORE = "b" * 64


def _neutral():
    return tuple(-25.0 - 0.3 * k + 4.0 * math.sin(k / 5.0) for k in KNEE_BINS)


def _records(valid=KNEE_BINS, *, values=None, reasons=None, statuses=None):
    values = values or {k: -30.0 - 0.05 * k for k in KNEE_BINS}
    reasons = reasons or {}
    statuses = statuses or {}
    out = []
    for k in KNEE_BINS:
        if k in valid:
            out.append({"k": k, "hz": k * BIN_HZ, "status": "ok",
                        "knee_dbfs": float(values[k]), "reason": None})
        else:
            out.append({
                "k": k, "hz": k * BIN_HZ,
                "status": statuses.get(k, "unavailable"),
                "knee_dbfs": None,
                "reason": reasons.get(k, "multiple_knee_slope_crossings"),
            })
    return out


def _obs(valid=KNEE_BINS, **kwargs):
    return observations_from_records(
        _records(valid, **kwargs), source_digest=SRC, core_digest=CORE,
        protocol_digest=PROTOCOL)


def test_complete_drive_is_bit_exact_parity_with_dense_prediction():
    neutral = _neutral()
    obs = _obs()
    neutral_pred = NeutralPrediction(
        status="supported", reason=None, reasons=(), usable=True, cell="C80",
        gain=6000, bracket=GainBracket(low_gain=6000, high_gain=6000, weight=0.0,
                                       exact_gain=True),
        neutral_knees_dbfs=neutral, first_failing_coordinate=None,
        used_knot_gains=(6000,), settings_fingerprint=None,
        asset_sha256="c" * 64, asset_version="synthetic", schema="nam2krig.dense.v1")
    reference = dp.build_drive(obs.to_knee_points(), neutral_pred)
    assert reference.usable and reference.requested_drive_db is not None
    result = build_drive_with_inferred_corrections(
        obs, neutral, route="C80", E=6000)
    assert result.status == "supported"
    assert result.proposal is True and result.validation_status == DRIVE_PROPOSAL_STATUS
    assert result.requested_drive_db == reference.requested_drive_db
    assert result.taper_db == reference.taper_db
    assert result.measured_mask == (True,) * KNEE_COUNT
    assert result.inferred_mask == (False,) * KNEE_COUNT
    assert result.missing_bins == () and result.warnings == ()
    assert result.bin_methods == ("measured",) * KNEE_COUNT
    assert all(c == neutral[i] - obs.points[i].knee_dbfs
               for i, c in enumerate(result.measured_corrections_db))
    assert result.requested_drive_db[0] == 0.0
    assert result.requested_drive_db[1] == 0.0
    assert all(result.requested_drive_db[k] == 0.0 for k in range(48, 256))
    # Half-cosine taper from k41 preserved exactly.
    top = result.drive_bins_db[-1]
    for i, k in enumerate(TAPER_BINS):
        expected = top * (1.0 + math.cos(math.pi * (k - 41) / 7.0)) / 2.0
        assert result.taper_db[i] == expected
        assert result.requested_drive_db[k] == expected


def test_interior_gap_linear_interpolation_preserves_measured_points():
    neutral = _neutral()
    missing = (5, 6, 7, 8, 9, 10, 33)  # Diezel pattern
    reasons = {k: "marker_drift_exceeded" for k in missing}
    obs = _obs([k for k in KNEE_BINS if k not in missing],
               values={k: -30.0 - 0.2 * k for k in KNEE_BINS}, reasons=reasons)
    r = build_drive_with_inferred_corrections(obs, neutral, route="C80", E=12025)
    assert r.supported and r.proposal is True
    assert r.missing_bins == missing
    assert set(r.unresolved_onset_bins) == set()
    assert r.inferred_mask == tuple(k in missing for k in KNEE_BINS)
    assert r.measured_mask == tuple(k not in missing for k in KNEE_BINS)
    assert all(r.measured_corrections_db[i] is None
               for i, k in enumerate(KNEE_BINS) if k in missing)
    for i, k in enumerate(KNEE_BINS):
        if k not in missing:
            expected = neutral[i] - float(obs.points[i].knee_dbfs)
            assert r.measured_corrections_db[i] == expected
            assert r.drive_bins_db[i] == expected
            assert r.bin_methods[i] == "measured"
            assert r.requested_drive_db[k] == expected
        if 5 <= k <= 10:
            c4 = neutral[KNEE_BINS.index(4)] - float(obs.points[KNEE_BINS.index(4)].knee_dbfs)
            c11 = neutral[KNEE_BINS.index(11)] - float(obs.points[KNEE_BINS.index(11)].knee_dbfs)
            expected = c4 + (k - 4) / float(11 - 4) * (c11 - c4)
            assert r.drive_bins_db[i] == pytest.approx(expected, abs=0, rel=0)
            assert r.requested_drive_db[k] == pytest.approx(expected, abs=0, rel=0)
            assert r.bin_methods[i] == "linear_interpolation"
        if k == 33:
            c32 = neutral[KNEE_BINS.index(32)] - float(obs.points[KNEE_BINS.index(32)].knee_dbfs)
            c34 = neutral[KNEE_BINS.index(34)] - float(obs.points[KNEE_BINS.index(34)].knee_dbfs)
            expected = c32 + (33 - 32) / float(34 - 32) * (c34 - c32)
            assert r.drive_bins_db[i] == pytest.approx(expected, abs=0, rel=0)
            assert r.bin_methods[i] == "linear_interpolation"
    interpolated = [w for w in r.warnings if w.code == "drive_corrections_interpolated"]
    assert len(interpolated) == 2
    assert interpolated[0].bins == (5, 6, 7, 8, 9, 10)
    assert interpolated[1].bins == (33,)
    assert "marker_drift_exceeded" in interpolated[0].observed
    assert interpolated[0].action and "not measured" in interpolated[0].consequence
    # Source observations were not modified and no knee was invented.
    assert obs.invalid_bins == missing
    assert all(p.knee_dbfs is None for p in obs.points if p.k in missing)


def test_missing_bass_edge_holds_nearest_correction_with_warning():
    neutral = _neutral()
    missing = tuple(range(2, 9))  # Fender/6505 pattern (bass edge)
    obs = _obs([k for k in KNEE_BINS if k not in missing],
               values={k: -30.0 - 0.3 * k for k in KNEE_BINS},
               reasons={k: "no_knee_slope_crossing" for k in missing})
    r = build_drive_with_inferred_corrections(obs, neutral, route="C80", E=6000)
    assert r.supported
    assert r.missing_bins == missing
    assert set(r.inferred_mask) == set(k in missing for k in KNEE_BINS)
    c9 = neutral[KNEE_BINS.index(9)] - float(obs.points[KNEE_BINS.index(9)].knee_dbfs)
    for k in missing:
        i = KNEE_BINS.index(k)
        assert r.drive_bins_db[i] == c9
        assert r.requested_drive_db[k] == c9
        assert r.bin_methods[i] == "edge_hold_nearest"
    warn = [w for w in r.warnings if w.code == "drive_correction_edge_held_bass"]
    assert len(warn) == 1 and warn[0].bins == missing
    assert warn[0].ranges_hz[0] == (KNEE_HZ(missing[0]), KNEE_HZ(missing[-1]))
    assert "Bass response may differ" in warn[0].consequence
    # No unresolved onset warning for pure no-crossing bins.
    assert not any(w.code == "unresolved_onset_used_for_interpolation" for w in r.warnings)


def test_missing_treble_edge_holds_nearest_and_taper_uses_k41_value():
    neutral = _neutral()
    missing = (37, 38, 39, 40, 41)
    obs = _obs([k for k in KNEE_BINS if k not in missing],
               values={k: -30.0 - 0.1 * k for k in KNEE_BINS},
               reasons={k: "multiple_knee_slope_crossings" for k in missing})
    r = build_drive_with_inferred_corrections(obs, neutral, route="C80", E=6000)
    assert r.supported
    c36 = neutral[KNEE_BINS.index(36)] - float(obs.points[KNEE_BINS.index(36)].knee_dbfs)
    for k in missing:
        i = KNEE_BINS.index(k)
        assert r.drive_bins_db[i] == c36
        assert r.bin_methods[i] == "edge_hold_nearest"
    assert r.drive_bins_db[-1] == c36
    for i, k in enumerate(TAPER_BINS):
        expected = c36 * (1.0 + math.cos(math.pi * (k - 41) / 7.0)) / 2.0
        assert r.taper_db[i] == expected
        assert r.requested_drive_db[k] == expected
    warn = [w for w in r.warnings if w.code == "drive_correction_edge_held_treble"]
    assert len(warn) == 1 and warn[0].bins == missing
    assert "Treble response may differ" in warn[0].consequence
    unresolved = [w for w in r.warnings
                  if w.code == "unresolved_onset_used_for_interpolation"]
    assert len(unresolved) == 1 and unresolved[0].bins == missing
    assert r.unresolved_onset_bins == missing


def test_tweed_and_windsor_unresolved_onset_bins_stay_visible():
    neutral = _neutral()
    # Tweed Deluxe k32 multiple crossings (interior gap).
    obs_tweed = _obs([k for k in KNEE_BINS if k != 32],
                     reasons={32: "multiple_knee_slope_crossings"})
    r_tweed = build_drive_with_inferred_corrections(obs_tweed, neutral)
    assert r_tweed.unresolved_onset_bins == (32,)
    assert any(w.code == "unresolved_onset_used_for_interpolation" and w.bins == (32,)
               for w in r_tweed.warnings)
    assert r_tweed.bin_methods[32 - 2] == "linear_interpolation"
    assert r_tweed.measured_mask[32 - 2] is False
    # Windsor k39 multiple crossings (interior near treble, k40/41 valid).
    obs_windsor = _obs([k for k in KNEE_BINS if k != 39],
                       reasons={39: "multiple_knee_slope_crossings"})
    r_windsor = build_drive_with_inferred_corrections(obs_windsor, neutral)
    assert r_windsor.unresolved_onset_bins == (39,)
    assert any(w.code == "unresolved_onset_used_for_interpolation" and w.bins == (39,)
               for w in r_windsor.warnings)
    assert r_windsor.bin_methods[39 - 2] == "linear_interpolation"
    assert r_windsor.measured_mask[39 - 2] is False
    # Diezel marker drift is not an onset case; remains in missing reasons only.
    missing = (5, 6, 7, 8, 9, 10, 33)
    obs_diezel = _obs([k for k in KNEE_BINS if k not in missing],
                      reasons={k: "marker_drift_exceeded" for k in missing})
    r_diezel = build_drive_with_inferred_corrections(obs_diezel, neutral)
    assert r_diezel.unresolved_onset_bins == ()
    assert dict(r_diezel.missing_reasons)[7] == "marker_drift_exceeded"


def test_sparse_and_absent_drive_evidence_refuse_with_specific_impossibility():
    neutral = _neutral()
    one = _obs([7])
    r1 = build_drive_with_inferred_corrections(one, neutral)
    assert r1.status == "refused"
    assert r1.reason == "insufficient_measured_knees_for_frequency_shape"
    assert "single_valid_bin" in r1.reasons
    assert "only one valid measured knee" in r1.impossibility
    assert r1.drive_bins_db is None and r1.requested_drive_db is None
    assert r1.missing_bins == tuple(k for k in KNEE_BINS if k != 7)
    none = _obs(())
    r0 = build_drive_with_inferred_corrections(none, neutral)
    assert r0.status == "refused" and r0.reason == "no_valid_measured_knees"
    assert "cannot_constrain_frequency_dependent_shape" in r0.reasons
    assert "automatic zero drive is forbidden" in r0.impossibility
    assert r0.requested_drive_db is None
    # Two valid edge points are enough to constrain a linear/held shape.
    two = _obs((2, 41), reasons={k: "no_knee_slope_crossing"
                                 for k in KNEE_BINS if k not in (2, 41)})
    r2 = build_drive_with_inferred_corrections(two, neutral)
    assert r2.supported
    assert r2.bin_methods[0] == "measured" and r2.bin_methods[-1] == "measured"
    assert all(m == "linear_interpolation" for m in r2.bin_methods[1:-1])
    assert len(r2.warnings) == 1 and r2.warnings[0].code == "drive_corrections_interpolated"
    assert r2.warnings[0].bins == tuple(range(3, 41))


def test_unavailable_neutral_knees_refused_and_not_substituted():
    neutral = list(_neutral())
    neutral[10] = None
    r = build_drive_with_inferred_corrections(_obs(), neutral)
    assert r.status == "refused" and r.reason == "neutral_knees_unavailable"
    assert r.warnings[0].code == "neutral_response_unavailable"
    assert r.warnings[0].bins == (12,)


def test_measured_zero_correction_is_not_automatic_zero_drive():
    neutral = _neutral()
    # Make measured knees equal neutral so every measured correction is exactly 0.
    values = {k: neutral[i] for i, k in enumerate(KNEE_BINS)}
    obs = observations_from_records(
        _records(KNEE_BINS, values=values), source_digest=SRC, core_digest=CORE,
        protocol_digest=PROTOCOL)
    r = build_drive_with_inferred_corrections(obs, neutral)
    assert r.supported
    assert all(v == 0.0 for v in r.drive_bins_db)
    assert all(v == 0.0 for v in r.requested_drive_db)
    assert r.warnings == ()
    # Absent evidence with the same neutral is refused instead of zero drive.
    absent = build_drive_with_inferred_corrections(_obs(()), neutral)
    assert absent.status == "refused" and absent.requested_drive_db is None


def test_drive_input_contradictions_and_wrong_shapes_raise():
    neutral = _neutral()
    records = _records()
    with pytest.raises(SourceObservationError, match="contradictory_duplicate_observation"):
        build_drive_with_inferred_corrections(records + [records[0]], neutral)
    bad = [dict(r) for r in records]
    bad[4]["hz"] = 600.0
    with pytest.raises(SourceObservationError, match="wrong_source_knee_frequency"):
        build_drive_with_inferred_corrections(bad, neutral)
    with pytest.raises(ValueError, match="exactly 40"):
        build_drive_with_inferred_corrections(records, list(neutral)[:-1])
    # Zero-length or nonfinite neutral sequence is malformed.
    with pytest.raises(ValueError):
        build_drive_with_inferred_corrections(records, ())


def KNEE_HZ(k: int) -> float:
    return k * BIN_HZ


def test_drive_inference_has_no_220hz_or_model_specific_branch():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = (root / "src/nam2krig/conversion/drive.py").read_text()
    assert "gain_from_compression" not in source
    assert "GAIN_REF_HZ" not in source
    assert "220.0" not in source
    assert "diezel" not in source.lower() and "tweed" not in source.lower()
    assert "windsor" not in source.lower()
