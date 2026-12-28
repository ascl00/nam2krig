"""Task 93B operating-point selection tests (complete, partial, refusal)."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from nam2krig.calibration import loader as v2
from nam2krig.conversion import operating_point as ds
from nam2krig.conversion.operating_point import (
    BANDS,
    CleanEvidence,
    SelectionPolicy,
    neutral_grid_from_v2,
    operating_limits_from_v2,
    resolve_operating_point,
    select_effective_gain_masked,
)
from nam2krig.dense_types import KNEE_BINS
from nam2krig.measure.source import (
    KNEE_HZ,
    observations_from_records,
)

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "src" / "nam2krig" / "calibration" / "assets" / "dense_drive_v2.json"
ASSET_SHA = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"
PROTOCOL = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
EFFECTIVE = "1fa860721b328eceb3d722db2f4cd32dff07579e40b2ca59c9b33f292fa38895"
SRC = "a" * 64
CORE = "b" * 64


@pytest.fixture(scope="module")
def cal():
    return v2.load_dense_v2(ASSET, ASSET_SHA)


def _records(values=None, *, missing=(), reasons=None, status="unavailable",
             quality_flags=None):
    """Build 40 observation mappings; missing bins carry explicit reasons."""
    reasons = reasons or {}
    values = values or {}
    out = []
    for k in KNEE_BINS:
        if k in missing:
            out.append({
                "k": k, "hz": KNEE_HZ[k], "status": status, "knee_dbfs": None,
                "reason": reasons.get(k, "multiple_knee_slope_crossings"),
                "quality_flags": tuple((quality_flags or {}).get(k, ())),
            })
        else:
            out.append({
                "k": k, "hz": KNEE_HZ[k], "status": "ok",
                "knee_dbfs": float(values[k]), "reason": None,
                "quality_flags": tuple((quality_flags or {}).get(k, ())),
            })
    return out


def _obs(cal, route, target_E=13500, *, missing=(), reasons=None,
         retry_applied=False, retry_recovered=(), quality_flags=None):
    grid = neutral_grid_from_v2(cal, route)
    knot = grid.knot(target_E)
    if knot is None or not knot.complete:
        # Interpolate values exactly for non-knot targets.
        complete = sorted((k for k in grid.knots if k.complete), key=lambda k: k.gain)
        if knot is not None and knot.values and all(v is not None for v in knot.values):
            values = {k: float(knot.values[i]) for i, k in enumerate(KNEE_BINS)}
        else:
            low = max((k for k in complete if k.gain < target_E), key=lambda k: k.gain)
            high = min((k for k in complete if k.gain > target_E), key=lambda k: k.gain)
            w = (target_E - low.gain) / float(high.gain - low.gain)
            values = {k: float(low.values[i]) + w * (float(high.values[i]) - float(low.values[i]))
                      for i, k in enumerate(KNEE_BINS)}
    else:
        values = {k: float(knot.values[i]) for i, k in enumerate(KNEE_BINS)}
    records = _records(values, missing=missing, reasons=reasons,
                       quality_flags=quality_flags)
    original = None
    if retry_applied:
        original = _records(values, missing=tuple(set(missing) | set(retry_recovered)),
                            reasons={**{k: "multiple_knee_slope_crossings" for k in missing},
                                     **{k: "window_not_settled" for k in retry_recovered}})
        for k in retry_recovered:
            rec = records[KNEE_BINS.index(k)]
            rec["retry_protocol"] = "EXT"
            rec["retry_selected"] = True
            rec["origin"] = "retry"
    return observations_from_records(
        records, original_points=original, source_digest=SRC, core_digest=CORE,
        protocol_digest=EFFECTIVE if retry_applied else PROTOCOL,
        original_protocol_digest=PROTOCOL if retry_applied else None,
        retry_applied=retry_applied, retry_attempted=retry_applied,
        retry_protocols=("EXT",) if retry_applied else (),
        retry_recovered_bins=retry_recovered if retry_applied else ())


def test_complete_evidence_reproduces_effective_gain_written_gain_ds_definition(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500)
    d = resolve_operating_point(obs, grid, limits=operating_limits_from_v2(cal, "C80"))
    assert d.selected and d.tier == "complete"
    assert (d.E, d.written_gain, d.ds, d.definition) == (13500, 12000, 13174, 8192)
    assert d.law is not None and d.law.within_validated_domain
    assert d.reasons == () and d.warnings == ()
    assert d.evidence_count == 40 and d.distributed is True
    assert all(b.present for b in d.band_support)
    # Lower Gain complete fixture: direct E=8275 reproduces the fixed law.
    obs_d = _obs(cal, "Direct", 8275)
    dd = resolve_operating_point(
        obs_d, neutral_grid_from_v2(cal, "Direct"),
        limits=operating_limits_from_v2(cal, "Direct"))
    assert dd.selected and (dd.E, dd.written_gain, dd.ds, dd.definition) == (8275, 8275, 8192, 8192)


def test_complete_evidence_ds_saturation_and_delivery_max_are_refused(cal):
    grid = neutral_grid_from_v2(cal, "Direct")
    limits = operating_limits_from_v2(cal, "Direct")
    sat = resolve_operating_point(_obs(cal, "Direct", 15000), grid, limits=limits)
    assert sat.status == "refused" and sat.reason == "ds_saturation_not_supported"
    assert sat.E == 15000 and sat.written_gain is None and sat.ds is None
    assert sat.law is not None and sat.law.ds_saturated is True
    over = resolve_operating_point(_obs(cal, "Direct", 13875), grid, limits=limits)
    assert over.status == "refused"
    assert over.reason == "effective_gain_above_asset_maximum"


def test_complete_evidence_retry_record_is_conditioned_and_kept(cal):
    obs = _obs(cal, "C80", 13500, retry_applied=True, retry_recovered=(7,))
    d = resolve_operating_point(obs, neutral_grid_from_v2(cal, "C80"),
                               limits=operating_limits_from_v2(cal, "C80"))
    assert d.selected and d.tier == "complete" and d.E == 13500
    assert d.conditioning.retry_applied is True
    assert d.conditioning.retry_recovered_bins == (7,)
    assert d.conditioning.protocol_digest == EFFECTIVE
    assert d.conditioning.original_protocol_digest == PROTOCOL
    assert d.conditioning.valid_count == 40
    assert obs.original_points[KNEE_BINS.index(7)].reason == "window_not_settled"
    assert obs.points[KNEE_BINS.index(7)].retry_protocol == "EXT"


def test_masked_full_mask_parity_with_dense_selector(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500)
    knees = obs.source_knees()
    full = ds.select_effective_gain(grid, knees)
    masked = select_effective_gain_masked(grid, knees)
    assert masked.status == "selected" and full.selected
    assert masked.E == full.E
    assert masked.rms_db == full.rms_db and masked.max_abs_db == full.max_abs_db
    assert masked.rms_rounded == full.rms_rounded
    assert masked.max_abs_rounded == full.max_abs_rounded
    assert masked.complete_knots == tuple(full.complete_knots)
    assert masked.incomplete_knots == tuple(full.incomplete_knots)
    assert masked.n_candidates == full.n_candidates
    assert masked.best_error.gain == full.E
    assert masked.best_error.rms_db == full.rms_db
    assert masked.mask == (True,) * 40


def test_masked_objective_normalized_by_available_weight(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500, missing=(32,))
    knees = obs.source_knees()
    masked = select_effective_gain_masked(grid, knees)
    assert masked.status == "selected"
    assert masked.evidence_count == 39 and all(masked.mask[k - 2] for k in KNEE_BINS if k != 32)
    assert not masked.mask[32 - 2]
    assert masked.invalid_or_missing_bins == (32,)
    assert dict(masked.invalid_reasons)[32] == "multiple_knee_slope_crossings"
    # Manually verify the winning RMS is sqrt(sum over 39 reliable points / 39).
    vals = {k.k: k.knee_dbfs for k in knees if k.ok}
    grid_values = {int(k.gain): k.values for k in grid.knots}
    E = masked.E
    assert masked.winner_kind in ("exact_complete_knot",
                                  "interpolated_between_complete_knots")
    lo, hi = masked.bracket_low, masked.bracket_high
    w = masked.bracket_weight
    total = 0.0
    for i, k in enumerate(KNEE_BINS):
        if k == 32:
            continue
        if masked.winner_kind == "exact_complete_knot":
            neutral = float(grid_values[E][i])
        else:
            a, b = grid_values[lo][i], grid_values[hi][i]
            neutral = float(a) + w * (float(b) - float(a))
        total += (neutral - float(vals[k])) ** 2
    expected_rms = math.sqrt(total / 39.0)
    assert masked.rms_db == pytest.approx(expected_rms, abs=1e-12)
    assert masked.rms_rounded == round(expected_rms, 12)


def test_partial_evidence_interior_gap_selected_with_support_and_warning(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500, missing=(5, 6, 7, 8, 9, 10, 33),
               reasons={5: "marker_drift_exceeded", 6: "marker_drift_exceeded",
                        7: "marker_drift_exceeded", 8: "marker_drift_exceeded",
                        9: "marker_drift_exceeded", 10: "marker_drift_exceeded",
                        33: "marker_drift_exceeded"},
               quality_flags={7: ("restart_probe_window_not_settled:1",)})
    d = resolve_operating_point(obs, grid, limits=operating_limits_from_v2(cal, "C80"))
    assert d.selected and d.tier == "partial"
    assert d.E is not None and d.written_gain == ds.effective_law(d.E).written_gain
    assert d.ds == ds.effective_law(d.E).ds and d.definition == 8192
    assert d.valid_bins == tuple(k for k in KNEE_BINS if k not in (5, 6, 7, 8, 9, 10, 33))
    assert set(d.invalid_bins) == {5, 6, 7, 8, 9, 10, 33}
    assert dict(d.invalid_reasons)[5] == "marker_drift_exceeded"
    assert d.conditioning.valid_count == 33 and d.conditioning.invalid_count == 7
    assert ("marker_drift_exceeded", 7) in d.conditioning.invalid_reasons
    assert ("restart_probe_window_not_settled:1", 1) in d.conditioning.quality_flags
    band_low = next(b for b in d.band_support if b.name == "low_k2_10")
    assert band_low.present is True
    assert set(band_low.missing_bins) == {5, 6, 7, 8, 9, 10}
    assert len(band_low.valid_bins) == 3
    codes = [w.code for w in d.warnings]
    assert "partial_knee_evidence_selected" in codes
    w = d.warnings[0]
    assert w.stage == "selection" and set(w.bins) == {5, 6, 7, 8, 9, 10, 33}
    assert w.action and w.consequence and "not assumed clean" in w.consequence
    assert d.masked_selection is not None and d.masked_selection.status == "selected"


def test_partial_interior_masks_change_gain_on_some_sources(cal):
    """Masking unreliable bins can change E/Gain/DS; never pretend it cannot."""
    grid = neutral_grid_from_v2(cal, "C80")
    # Build a complete curve whose low band points pull toward a different gain
    # than the remaining mid/high points.  Removing them must change selection.
    low_values = {k: float(grid.knot(13500).values[i]) for i, k in enumerate(KNEE_BINS)
                  if 2 <= k <= 10}
    mid_values = {k: float(grid.knot(12000).values[i]) for i, k in enumerate(KNEE_BINS)
                  if not 2 <= k <= 10}
    values = {**mid_values, **low_values}
    complete = observations_from_records(
        _records(values), source_digest=SRC, core_digest=CORE, protocol_digest=PROTOCOL)
    base = resolve_operating_point(complete, grid)
    assert base.selected and base.tier == "complete"
    changed = 0
    for missing in ((32,), (39,), (5, 6, 7, 8, 9, 10, 33), (2, 3, 4, 5, 6, 7, 8)):
        obs = observations_from_records(
            _records(values, missing=missing), source_digest=SRC, core_digest=CORE,
            protocol_digest=PROTOCOL)
        d = resolve_operating_point(obs, grid)
        if d.selected and (d.E, d.written_gain, d.ds) != (
                base.E, base.written_gain, base.ds):
            changed += 1
    assert changed >= 1


def test_missing_bass_band_absent_refuses_with_specific_missing_support(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    missing = tuple(range(2, 11))
    obs = _obs(cal, "C80", 13500, missing=missing,
               reasons={k: "no_knee_slope_crossing" for k in missing})
    d = resolve_operating_point(obs, grid)
    assert d.status == "refused" and d.tier == "partial"
    assert d.reason == "missing_band_presence"
    assert "missing_frequency_band_low_k2_10" in d.reasons
    assert "cannot_constrain_gain" in d.reasons
    low = next(b for b in d.band_support if b.name == "low_k2_10")
    assert low.present is False and low.missing_bins == missing
    assert d.E is None and d.written_gain is None and d.ds is None
    assert "low_k2_10" in d.impossibility and str(list(missing)) in d.impossibility
    assert "220 Hz" in d.impossibility
    codes = [w.code for w in d.warnings]
    assert "partial_knee_evidence_refused" in codes
    assert "missing_frequency_band_low_k2_10" in codes


def test_missing_treble_band_absent_refuses_and_partial_treble_gap_selects(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    missing_high = tuple(range(24, 42))
    obs = _obs(cal, "C80", 13500, missing=missing_high)
    d = resolve_operating_point(obs, grid)
    assert d.status == "refused" and d.reason == "missing_band_presence"
    assert "missing_frequency_band_high_k24_41" in d.reasons
    high = next(b for b in d.band_support if b.name == "high_k24_41")
    assert high.present is False and high.missing_bins == missing_high
    # Missing only the treble edge (k39..41) still has high-band support and selects.
    obs2 = _obs(cal, "C80", 13500, missing=(39, 40, 41),
                reasons={39: "multiple_knee_slope_crossings", 40: "no_knee_slope_crossing",
                         41: "no_knee_slope_crossing"})
    d2 = resolve_operating_point(obs2, grid)
    assert d2.selected and d2.tier == "partial" and d2.E is not None
    assert d2.definition == 8192
    assert any(w.code == "unresolved_onset_evidence" and w.bins == (39,)
               for w in d2.warnings)


def test_sparse_evidence_refuses_with_exact_counts_and_no_substitute(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    # 19 valid, distributed across all three bands: below the declared minimum 20.
    keep = (2, 5, 8, 10, 11, 14, 17, 20, 23, 24, 27, 30, 33, 36, 38, 39, 40, 41, 9)
    missing = tuple(k for k in KNEE_BINS if k not in keep)
    obs = _obs(cal, "C80", 13500, missing=missing)
    d = resolve_operating_point(obs, grid)
    assert d.status == "refused" and d.tier == "partial"
    assert d.reason == "valid_points_below_min"
    assert d.evidence_count == 19 and d.min_valid == 20
    assert d.E is None and d.written_gain is None and d.ds is None
    assert d.reasons.count("cannot_constrain_gain") == 1
    assert "19/40" in d.impossibility
    assert "220 Hz" in d.impossibility and "automatic zero drive" in d.impossibility
    # Policy injection can allow lower thresholds for research, but still uses
    # the same masked objective and warnings; no zero-drive shortcut.
    allowed = resolve_operating_point(
        obs, grid, policy=SelectionPolicy(min_valid=10, require_distribution=True))
    assert allowed.selected and allowed.tier == "partial" and allowed.E is not None


def test_absent_evidence_refuses_and_requires_positive_clean_evidence(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500, missing=tuple(KNEE_BINS),
               reasons={k: "no_knee_slope_crossing" for k in KNEE_BINS})
    d = resolve_operating_point(obs, grid)
    assert d.status == "refused" and d.tier == "absent"
    assert d.reason == "no_valid_source_knees_and_no_positive_clean_evidence"
    assert "no_positive_clean_evidence" in d.reasons
    assert "no_220hz_substitute" in d.reasons
    assert d.E is None and d.written_gain is None
    assert all(not b.present for b in d.band_support)
    assert "missing knee alone never establishes a clean response" in d.impossibility
    # Positive clean evidence is recorded but cannot invent a frequency shape
    # or turn on automatic zero drive.
    clean = CleanEvidence(positive=True, source="synthetic_91a", detail="clean verified")
    d2 = resolve_operating_point(obs, grid, clean_evidence=clean)
    assert d2.status == "refused"
    assert d2.reason == "clean_evidence_without_measured_knees_cannot_constrain_frequency_shape"
    assert "automatic_zero_drive_forbidden" in d2.reasons
    assert d2.clean_evidence == clean
    assert d2.E is None


def test_contradictory_evidence_refused(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    # Duplicate source knees with conflicting values: dense_selector validation
    # refuses the duplicate; nothing is selected.
    obs = _obs(cal, "C80", 13500)
    knees = list(obs.source_knees())
    bad = ds.SourceKnee(k=7, hz=KNEE_HZ[7], status="ok", knee_dbfs=-999.0, valid=True)
    res = select_effective_gain_masked(grid, knees + [bad])
    assert res.status == "refused" and res.reason == "duplicate_source_knee_bin"
    d = resolve_operating_point(knees + [bad], grid)
    assert d.status == "refused" and d.reason == "duplicate_source_knee_bin"
    # Contradictory explicit validity/status is rejected at observation boundary.
    from nam2krig.measure.source import SourceObservationError

    bad_records = _records({k: -30.0 for k in KNEE_BINS})
    bad_records[5]["valid"] = False  # status ok + finite knee but explicit valid False
    with pytest.raises(SourceObservationError, match="contradictory_observation_validity"):
        observations_from_records(bad_records, source_digest=SRC, core_digest=CORE,
                                  protocol_digest=PROTOCOL)
    # Contradictory law constraint: partial evidence selects E but is refused by limits.
    obs_sat = _obs(cal, "Direct", 15000, missing=(32,))
    sat = resolve_operating_point(obs_sat, neutral_grid_from_v2(cal, "Direct"),
                                  limits=operating_limits_from_v2(cal, "Direct"))
    assert sat.status == "refused" and sat.reason == "ds_saturation_not_supported"
    assert sat.impossibility is not None and "missing bins" in sat.impossibility


def test_band_support_totals_for_complete_partial_and_empty_masks(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    cases = (
        ("complete", _obs(cal, "C80", 13500), (0, 0, 0)),
        ("partial", _obs(cal, "C80", 13500, missing=(2, 3, 11, 24)), (2, 1, 1)),
        ("empty", _obs(cal, "C80", 13500, missing=tuple(KNEE_BINS)), (9, 13, 18)),
    )
    for label, obs, expected_missing in cases:
        decision = resolve_operating_point(obs, grid)
        bands = decision.band_support
        assert [b.total_count for b in bands] == [9, 13, 18]
        assert sum(b.total_count for b in bands) == 40
        assert [len(b.missing_bins) for b in bands] == list(expected_missing)
        for band in bands:
            payload = band.to_dict()
            assert band.valid_count + len(band.missing_bins) == band.total_count
            assert payload["total_count"] == band.total_count
            assert payload["valid_count"] == band.valid_count
        if label == "empty":
            assert not decision.selected


def test_support_records_frequency_bands_and_conditioning(cal):
    grid = neutral_grid_from_v2(cal, "C80")
    obs = _obs(cal, "C80", 13500, missing=(2, 3, 4, 32),
               reasons={2: "no_knee_slope_crossing", 3: "no_knee_slope_crossing",
                        4: "no_knee_slope_crossing", 32: "multiple_knee_slope_crossings"})
    d = resolve_operating_point(obs, grid)
    assert d.selected and d.tier == "partial"
    assert [b.name for b in d.band_support] == [b[0] for b in BANDS]
    assert [b.k_low for b in d.band_support] == [2, 11, 24]
    assert [b.k_high for b in d.band_support] == [10, 23, 41]
    low = d.band_support[0]
    assert low.hz_low == pytest.approx(KNEE_HZ[2]) and low.hz_high == pytest.approx(KNEE_HZ[10])
    assert set(low.missing_bins) == {2, 3, 4}
    assert d.conditioning.invalid_reasons == (("multiple_knee_slope_crossings", 1),
                                              ("no_knee_slope_crossing", 3))
    assert d.conditioning.unresolved_onset_bins == (32,)
    assert any(w.code == "unresolved_onset_evidence" and w.bins == (32,)
               for w in d.warnings)
    payload = d.to_dict()
    assert payload["band_support"][0]["present"] is True
    assert payload["conditioning"]["unresolved_onset_bins"] == [32]
    assert payload["definition"] == 8192


def test_operating_point_has_no_220hz_mapping_or_model_specific_path():
    source = (ROOT / "src/nam2krig/conversion/operating_point.py").read_text()
    assert "gain_from_compression" not in source
    assert "220 Hz" in source  # only in refusal explanation/reason codes, not a mapping
    assert "model_id" not in source and "nam_sha" not in source
