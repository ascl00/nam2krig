"""Pure synthetic tests for the additive Task 88 experimental interface."""
from __future__ import annotations

from dataclasses import replace
import inspect

import pytest

from nam2krig import dense_correction as dc
from nam2krig import dense_experimental as dx
from nam2krig import dense_prediction as dp
from nam2krig.dense_types import (
    C80_SHA256,
    DenseIntegrityError,
    DenseSettings,
    KneePoint,
)

KNEE_BINS = tuple(range(2, 42))
BIN_HZ = 44100.0 / 512.0


def _settings(gain=6000, ds=8192, fingerprint=None, cell="clean",
              definition=8192, amp_volume=7160, rig_volume=8192,
              c80_sha256=C80_SHA256):
    cal = dx.load_v1_calibration()
    fp = fingerprint or cal.cells[cell].settings_fingerprint
    return DenseSettings(
        cell=cell, gain=gain, ds=ds, definition=definition,
        c80_sha256=c80_sha256, neutral_settings_fingerprint=fp,
        amp_volume=amp_volume, rig_volume=rig_volume,
    )


def _cal():
    return dx.load_v1_calibration()


def _nam_points(knees):
    return tuple(
        KneePoint(k=k, hz=k * BIN_HZ, status="ok",
                  knee_dbfs=float(v), reason=None, quality_flags=(),
                  stimulus_digest=None)
        for k, v in zip(KNEE_BINS, knees)
    )


def _path_with(knees, base=None, E=6000, route="C80", fp=None, source="synthetic",
               cab_digests=None):
    law = dx.effective_law(E)
    knot = dx.OperatingPathKnot(
        route=route, effective_gain=E, written_gain=law.written_gain,
        ds=law.ds,
        invariant_fingerprint=fp or dx.ROUTE_INVARIANT_FINGERPRINTS[route],
        cab_bank_digests=(dict(cab_digests) if cab_digests is not None
                          else dict(dx.ROUTE_CAB_BANK_DIGESTS[route])),
        neutral_knees_dbfs=tuple(float(v) for v in knees),
        neutral_base_db=tuple(base if base is not None else [0.0] * 256),
        source=source,
    )
    return dx.OperatingPath(route=route, knots=(knot,))


def _rig_params(route="C80", E=6000, ds=None, gain=None, gate=10100,
                definition=8192, amp=7160, rig=8192, route_vals=None,
                extra_edit=False):
    law = dx.effective_law(E)
    ds = law.ds if ds is None else ds
    gain = law.written_gain if gain is None else gain
    route_vals = route_vals or ([1, 1, 1] if route == "C80" else [1, 1, 0])
    params = {
        513: [rig],
        1152: [1, 1, 1, gate, 8192, ds],
        1280: [1, 1, 1, amp, gain, 16383, definition, 0, 0, 8192, 0, 5376, 0,
               gain, definition, 0, 0],
        1408: [1, 1, 1, 8192, 8192, 8192, 8192, 8192, 0],
        1536: [1, 1, route_vals[2], 8192, 8192, 8192, 8192, 0, 127],
    }
    if extra_edit:
        params[1408][1] = 2
    zero = dc.br.computed_block(dc.br.db_to_bins([0.0] * 256))
    preset = dc.br.computed_block(dc.br.db_to_bins([0.0] * 256))
    # Use a deterministic non-zero C80 block for validity tests.
    c80_block = bytes([1]) + preset[1:]
    if route == "C80":
        banks = {"0x31": c80_block, "0x41": c80_block}
    else:
        banks = {"0x31": zero, "0x41": zero}
    return params, banks


def test_invariant_fingerprint_ignores_only_variable_controls():
    p1, b1 = _rig_params(E=6000)
    fp1 = dx.operating_invariant_fingerprint(p1, b1)
    p2, b2 = _rig_params(E=12900)
    assert dx.operating_invariant_fingerprint(p2, b2) == fp1
    p3, b3 = _rig_params(E=6000, gate=0)
    assert dx.operating_invariant_fingerprint(p3, b3) == fp1
    p4, _ = _rig_params(E=6000, amp=7000)
    assert dx.operating_invariant_fingerprint(p4, b1) == fp1  # v1 excludes volume
    p5, _ = _rig_params(E=6000, extra_edit=True)
    assert dx.operating_invariant_fingerprint(p5, b1) != fp1
    changed_bank = {"0x31": b1["0x31"][:-1] + bytes([b1["0x31"][-1] ^ 1]),
                    "0x41": b1["0x41"]}
    assert dx.operating_invariant_fingerprint(p1, changed_bank) != fp1


def test_validate_operating_settings_law_and_invariants():
    cal = _cal()
    exp_fp = cal.cells["clean"].settings_fingerprint
    params, banks = _rig_params(route="C80", E=12900)
    p2 = {u: list(v) for u, v in params.items()}
    # Align our synthetic invariant params to the real v1 clean fingerprint only
    # by checking mismatch is reported; then test all explicit controls.
    result = dx.validate_operating_settings(
        params, banks, route="C80", effective_gain=12900,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(params, banks),
        expected_gate=10100,
    )
    assert result.ok and result.law.ds == 11181 and result.law.written_gain == 12000
    assert result.checks["ds_matches_law"] and result.checks["written_gain_matches_law"]
    bad = {u: list(v) for u, v in params.items()}
    bad[1152][5] = 8192
    res = dx.validate_operating_settings(
        bad, banks, route="C80", effective_gain=12900,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(params, banks),
        expected_gate=10100)
    assert not res.ok and "ds_matches_law" in res.reasons
    bad = {u: list(v) for u, v in params.items()}
    bad[1280][4] = 11999
    bad[1280][13] = 11999
    res = dx.validate_operating_settings(
        bad, banks, route="C80", effective_gain=12900,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(params, banks))
    assert not res.ok and "written_gain_matches_law" in res.reasons
    res = dx.validate_operating_settings(
        params, banks, route="C80", effective_gain=12900,
        expected_invariant_fingerprint="0" * 64)
    assert not res.ok and "invariant_fingerprint_mismatch" in res.reasons
    # Direct zero-bank requirement and route values.
    dp_, db_ = _rig_params(route="Direct", E=12650)
    res = dx.validate_operating_settings(
        dp_, db_, route="Direct", effective_gain=12650,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(dp_, db_))
    assert res.ok and res.law.ds == 10351 and res.law.written_gain == 12000
    mix, mb = _rig_params(route="C80", E=6000)
    res = dx.validate_operating_settings(
        mix, mb, route="Direct", effective_gain=6000,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(mix, mb))
    assert not res.ok and "route_controls_match" in res.reasons
    # Outside validated law domain is refused via reason.
    p16, b16 = _rig_params(route="C80", E=15000)
    p16[1152][5] = 16383
    p16[1280][4] = 12534
    p16[1280][13] = 12534
    res = dx.validate_operating_settings(
        p16, b16, route="C80", effective_gain=16000,
        expected_invariant_fingerprint=dx.operating_invariant_fingerprint(p16, b16))
    assert "law_domain_unvalidated" in res.reasons


def test_operating_path_interpolation_holes_and_route_mismatch():
    vals6000 = [10.0 + 0.01 * k for k in KNEE_BINS]
    vals8000 = [20.0 + 0.01 * k for k in KNEE_BINS]
    law6, law8 = dx.effective_law(6000), dx.effective_law(8000)
    k1 = dx.OperatingPathKnot(route="C80", effective_gain=6000,
                              written_gain=law6.written_gain, ds=law6.ds,
                              invariant_fingerprint="a" * 64,
                              cab_bank_digests={"0x31": "b" * 64, "0x41": "c" * 64},
                              neutral_knees_dbfs=tuple(vals6000),
                              neutral_base_db=tuple([0.0] + [1.0] * 255))
    k2 = dx.OperatingPathKnot(route="C80", effective_gain=8000,
                              written_gain=law8.written_gain, ds=law8.ds,
                              invariant_fingerprint="a" * 64,
                              cab_bank_digests={"0x31": "b" * 64, "0x41": "c" * 64},
                              neutral_knees_dbfs=tuple(vals8000),
                              neutral_base_db=tuple([0.0] + [3.0] * 255))
    path = dx.OperatingPath(route="C80", knots=(k1, k2))
    exact = dx.predict_path_component(path, 6000, "knees")
    assert exact.status == "supported" and exact.values == tuple(vals6000)
    interp = dx.predict_path_component(path, 7000, "knees")
    assert interp.status == "supported" and interp.bracket_weight == 0.5
    assert interp.values[0] == pytest.approx(15.02)
    base = dx.predict_path_component(path, 7000, "base")
    assert base.status == "supported" and base.values[1] == pytest.approx(2.0)
    assert dx.predict_path_component(path, 5000, "knees").reason == "effective_gain_below_path_support"
    assert dx.predict_path_component(path, 9000, "knees").reason == "effective_gain_above_path_support"
    # Missing knees/base on one knot is an explicit refusal, never interpolation.
    k2_missing = dx.OperatingPathKnot(
        route="C80", effective_gain=8000, written_gain=law8.written_gain,
        ds=law8.ds, invariant_fingerprint="a" * 64,
        cab_bank_digests={"0x31": "b" * 64, "0x41": "c" * 64},
        neutral_knees_dbfs=(None,) * 40, neutral_base_db=None)
    hole = dx.OperatingPath(route="C80", knots=(k1, k2_missing))
    assert dx.predict_path_component(hole, 7000, "knees").status == "unsupported"
    assert dx.predict_path_component(hole, 7000, "base").reason == "missing_neutral_base"
    # A path knot whose actual controls do not match the fixed law fails.
    badlaw = dx.OperatingPathKnot(
        route="C80", effective_gain=8000, written_gain=12000, ds=8192,
        invariant_fingerprint="a" * 64,
        cab_bank_digests={"0x31": "b" * 64, "0x41": "c" * 64},
        neutral_knees_dbfs=tuple(vals8000))
    assert dx.predict_path_component(dx.OperatingPath(route="C80", knots=(k1, badlaw)), 7000, "knees").reason == "knot_does_not_match_fixed_law"
    # Mixed route/fingerprint refused.
    k2_direct = dx.OperatingPathKnot(
        route="Direct", effective_gain=8000, written_gain=law8.written_gain,
        ds=law8.ds, invariant_fingerprint="a" * 64,
        neutral_knees_dbfs=tuple(vals8000))
    assert dx.predict_path_component(dx.OperatingPath(route="C80", knots=(k1, k2_direct)), 7000, "knees").reason == "route_mismatch_operating_path"
    # A missing intermediate knot (hole) is not jumped over.
    k_mid = dx.OperatingPathKnot(route="C80", effective_gain=6500,
                                 written_gain=6500, ds=8192,
                                 invariant_fingerprint="a" * 64,
                                 neutral_knees_dbfs=(None,) * 40)
    # 6500 sits between 6000 and 8000, but its knees are missing; adjacent
    # bracket endpoints still exist, so only its own component is missing.
    # A true gap is created by removing the endpoint instead.
    gap_path = dx.OperatingPath(route="C80", knots=(k1,))
    assert dx.predict_path_component(gap_path, 7000, "knees").reason == "effective_gain_above_path_support"
    # Interpolation across the DS 8192 -> shifted-DS regime boundary is refused.
    law129 = dx.effective_law(12900)
    shifted = dx.OperatingPathKnot(
        route="C80", effective_gain=12900, written_gain=law129.written_gain,
        ds=law129.ds, invariant_fingerprint="a" * 64,
        cab_bank_digests={"0x31": "b" * 64, "0x41": "c" * 64},
        neutral_knees_dbfs=tuple(vals8000))
    cross = dx.OperatingPath(route="C80", knots=(k2, shifted))
    assert dx.predict_path_component(cross, 12500, "knees").reason == "ds_regime_boundary_not_interpolated"
    assert dx.predict_path_component(cross, 10000, "knees").reason == "ds_regime_boundary_not_interpolated"


def test_mapped_record_base_and_cabinet_counted_once():
    flat = [0.0] + [10.0] * 255
    mean = [0.0] + [1.0] * 255
    base = dx.mapped_record_base(flat, mean)
    assert base[0] == 0.0 and base[1] == 9.0 and base[255] == 9.0
    with pytest.raises(DenseIntegrityError):
        dx.mapped_record_base(flat[:-1], mean)


def test_record_composition_reuses_v1_and_flags_lab_cap():
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    p_nam = [0.0] * 256
    base = [0.0] * 256
    delta = [0.0] * 256
    comp = dx.compose_experimental_record(p_nam, base, delta, table)
    assert comp.status == "supported"
    assert comp.level_offset_db == 0.0 and comp.shelf_db == 0.0
    assert len(comp.requested_curve_db) == 256
    assert len(comp.decoded_record_db) == 256
    assert comp.requested_protection["safe"] and comp.decoded_protection["safe"]
    assert comp.lab_only_upper_band_cap is False
    assert comp.shipping_protection_compliant is True
    assert comp.reproducible_twice is True
    # Must refuse non-clean offsets rather than borrow clean offsets silently.
    bad_table = {"clean_cell": {"level_offset_db": 1.0, "shelf_db": 0.0}}
    assert dx.compose_experimental_record(
        p_nam, base, delta, bad_table).reason == "unexpected_clean_offsets"
    # Promoted shipping cap: >26 dB bins at or above 11 kHz are capped to 26 dB
    # and remain shipping-protection compliant (no lab cap). k=128 is 11025 Hz.
    delta_hi = [0.0] * 256
    delta_hi[128] = -30.0  # flat cut -> +30 dB record peak at 11025 Hz
    capped = dx.compose_experimental_record(p_nam, base, delta_hi, table)
    assert capped.status == "supported"
    assert capped.shipping_upper_band_cap is True
    assert capped.lab_only_upper_band_cap is False
    assert capped.shipping_protection_compliant is True
    assert capped.used_curve_db[128] == dx.SHIPPING_UPPER_CAP_LIMIT_DB == 26.0
    assert capped.requested_curve_db[128] == 30.0
    assert len(capped.cap_edits) == 1 and capped.cap_edits[0]["k"] == 128
    assert capped.cap_edits[0]["after"] == 26.0
    assert capped.cap_provenance["cap_policy"] == "shipping_upper_band_cap_ge_11khz_26db"
    assert capped.requested_protection["safe"] is False
    assert capped.used_protection["safe"] is True
    # Even a much larger >26 dB ask at >=11 kHz is capped to 26 dB.
    delta_huge = [0.0] * 256
    delta_huge[128] = -60.0
    huge = dx.compose_experimental_record(p_nam, base, delta_huge, table)
    assert huge.status == "supported" and huge.used_curve_db[128] == 26.0
    # Below 11 kHz is never shipping-capped: k=127 is 10938.5 Hz.
    delta_edge = [0.0] * 256
    delta_edge[127] = -30.0
    edge = dx.compose_experimental_record(p_nam, base, delta_edge, table)
    assert edge.status == "unsupported" and edge.reason == "candidate_protection_required"
    # Shipping cap can be disabled explicitly; legacy behavior preserved.
    refused = dx.compose_experimental_record(
        p_nam, base, delta_hi, table, allow_shipping_upper_cap=False)
    assert refused.status == "unsupported"
    assert refused.reason == "candidate_protection_required"
    # Research-only >8 kHz 25.5 dB cap remains opt-in/lab-labelled.
    rescued = dx.compose_experimental_record(
        p_nam, base, delta_hi, table, allow_lab_upper_band_cap=True)
    assert rescued.status == "supported"
    assert rescued.lab_only_upper_band_cap is True
    assert rescued.shipping_upper_band_cap is False
    assert rescued.shipping_protection_compliant is False
    assert len(rescued.cap_edits) == 1 and rescued.cap_edits[0]["k"] == 128
    # Low-band >26 dB must never be capped even with lab opt-in.
    delta_lo = [0.0] * 256
    delta_lo[10] = -30.0
    low = dx.compose_experimental_record(
        p_nam, base, delta_lo, table, allow_lab_upper_band_cap=True)
    assert low.status == "unsupported" and low.reason == "candidate_protection_required"
    low_shipping = dx.compose_experimental_record(p_nam, base, delta_lo, table)
    assert low_shipping.status == "unsupported"
    assert low_shipping.reason == "candidate_protection_required"


def test_predict_single_cell_zero_drive_identity_and_support_provenance():
    cal = _cal()
    clean = cal.cells["clean"]
    knot6000 = clean.knot(6000)
    assert knot6000 is not None
    knees = [float(v) for v in knot6000.knees_dbfs]
    nam = _nam_points(knees)  # zero drive
    path = _path_with(knees, base=[0.0] * 256, E=6000,
                      fp=clean.settings_fingerprint)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    pred = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=nam, path=path,
        calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert pred.usable
    assert pred.neutral_knees_dbfs == tuple(knees)
    assert pred.neutral_base_db == tuple([0.0] * 256)
    assert pred.drive_status == "supported"
    assert pred.decoded_drive_db == tuple([0.0] * 256)
    assert pred.delta_status == "supported"
    assert pred.predicted_delta_db == tuple([0.0] * 256)
    assert pred.record_status == "supported"
    assert len(pred.final_record_db) == 256
    assert pred.support["stage_order"] == [
        "neutral_knees", "neutral_base", "drive", "predicted_delta", "final_record"]
    assert pred.support["delta_stage"]["asset_sha256"] == cal.asset_sha256
    assert pred.support["overrides"] == {
        "neutral_knees": False, "neutral_base": False,
        "decoded_drive": False, "delta": False}
    # No stock base at another Gain: requesting a Gain outside the supplied path
    # leaves base explicit unsupported, not borrowed from 6000.
    path8000 = _path_with(knees, base=[0.0] * 256, E=6000,
                          fp=clean.settings_fingerprint)
    pred_missing_base = dx.predict_single_cell(
        route="C80", effective_gain=8000, nam_points=nam, path=path8000,
        calibration=cal, settings=_settings(gain=8000),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert not pred_missing_base.usable
    assert pred_missing_base.neutral_base_status == "unsupported"
    assert pred_missing_base.neutral_base_reason == "effective_gain_above_path_support"
    assert pred_missing_base.final_record_db is None


def test_predict_single_cell_shifted_ds_does_not_bypass_v1_fingerprint():
    cal = _cal()
    clean = cal.cells["clean"]
    knot = clean.knot(6000)
    knees = [float(v) for v in knot.knees_dbfs]
    nam = _nam_points(knees)
    E = 12900  # DS 11181 / written 12000
    law = dx.effective_law(E)
    k = dx.OperatingPathKnot(
        route="C80", effective_gain=E, written_gain=law.written_gain, ds=law.ds,
        invariant_fingerprint=clean.settings_fingerprint,
        cab_bank_digests=dict(dx.ROUTE_CAB_BANK_DIGESTS["C80"]),
        neutral_knees_dbfs=tuple(knees), neutral_base_db=tuple([0.0] * 256))
    path = dx.OperatingPath(route="C80", knots=(k,))
    # The DenseSettings deliberately keeps clean asset fingerprint but shifted DS;
    # v1 predict_flat must refuse rather than bypass compatibility.
    settings = _settings(gain=12000, ds=11181)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    # Production delivery path stops at the validated clean-cell asset max
    # (8000 in the v1 asset) before any stage reports support.
    pred = dx.predict_single_cell(
        route="C80", effective_gain=E, nam_points=nam, path=path,
        calibration=cal, settings=settings,
        target_p_nam=[0.0] * 256, composition_table=table)
    assert not pred.usable
    assert pred.reason == "effective_gain_above_validated_asset_maximum"
    assert pred.production_fallback is True
    assert pred.neutral_knees_status == "unsupported"
    assert pred.delta_status == "unsupported"
    assert pred.predicted_delta_db is None
    assert pred.final_record_db is None
    # The isolated diagnostic adapter can replay archived components beyond the
    # asset max, but the v1 compatibility guard still refuses the shifted DS.
    diag = dx.predict_single_cell_diagnostic(
        route="C80", effective_gain=E, nam_points=nam, path=path,
        calibration=cal, settings=settings,
        target_p_nam=[0.0] * 256, composition_table=table,
        overrides=dx.DiagnosticComponentOverrides(
            neutral_knees=tuple(knees), neutral_base=tuple([0.0] * 256),
            decoded_drive=tuple([0.0] * 256)),
        allow_diagnostic_overrides=True)
    assert diag.support["settings_validation"]["ok"] is True
    assert not diag.usable
    assert diag.delta_status == "unsupported"
    assert diag.delta_reason in ("unsupported_ds", "settings_fingerprint_mismatch",
                                 "gain_above_calibrated_range")
    assert diag.predicted_delta_db is None
    assert diag.final_record_db is None


def test_toneking_like_broad_negative_drive_v1_support_pinned():
    cal = _cal()
    clean = cal.cells["clean"]
    knot = clean.knot(6000)
    support = knot.support
    # Broad Tone King-like negative cut in bins 4..18, beyond the frozen lower
    # support envelope in every one of those bins.  The v1 evaluator must refuse
    # with support_coordinate_below_min at bin 4; no clipping/substitution and no
    # special-case bypass is permitted.
    drive = [0.0] * 256
    for k in range(4, 19):
        idx = k - 2
        drive[k] = float(support.min_db[idx]) - 0.5 - 0.05 * (k - 4)
    settings = _settings(gain=6000)
    pred = dp.predict_flat(settings, drive, cal)
    assert pred.status == "unsupported"
    assert pred.reason == "support_coordinate_below_min"
    assert pred.first_failing_coordinate == 4
    assert pred.flat_change_db is None
    # A boundary at min_db is accepted (no silent loosening/tightening); one
    # epsilon below is refused.
    at_min = [0.0] * 256
    for k in range(4, 19):
        at_min[k] = float(support.min_db[k - 2])
    ok_pred = dp.predict_flat(settings, at_min, cal)
    assert ok_pred.status == "supported"
    below = list(at_min)
    below[10] = float(support.min_db[8]) - 0.01
    assert dp.predict_flat(settings, below, cal).reason == "support_coordinate_below_min"
    # The experimental interface with archived exact neutral knees and this
    # negative drive (neutral - NAM) also refuses explicitly rather than clipping.
    knees = [float(v) for v in knot.knees_dbfs]
    nam_knees = [knees[i] - drive[i + 2] for i in range(40)]
    path = _path_with(knees, base=[0.0] * 256, E=6000,
                      fp=clean.settings_fingerprint)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    prediction = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=_nam_points(nam_knees),
        path=path, calibration=cal, settings=settings,
        target_p_nam=[0.0] * 256, composition_table=table)
    assert prediction.drive_status == "supported"
    assert prediction.decoded_drive_db is not None
    assert prediction.delta_status == "unsupported"
    assert prediction.delta_reason == "support_coordinate_below_min"
    assert prediction.predicted_delta_db is None
    assert prediction.final_record_db is None


def test_production_entry_point_has_no_diagnostic_inputs_and_cap_limits():
    sig = inspect.signature(dx.predict_single_cell)
    names = set(sig.parameters)
    assert not names & {
        "allow_lab_upper_band_cap", "override_neutral_knees",
        "override_neutral_base", "override_decoded_drive", "override_delta",
        "allow_diagnostic_overrides", "expected_cell",
    }
    assert "overrides" not in names and "diagnostic" not in names
    dsig = inspect.signature(dx.predict_single_cell_diagnostic)
    assert "overrides" in dsig.parameters and "allow_diagnostic_overrides" in dsig.parameters
    # Identifiers are derived from the validated asset / verified constants.
    cal = _cal()
    assert dx.validated_asset_max_gain(cal) == 8000
    assert dx.delivery_max_effective_gain(cal) == 8000
    fp, cabs = dx.route_identity("C80", cal)
    assert fp == cal.cells["clean"].settings_fingerprint
    assert fp == dx.ROUTE_INVARIANT_FINGERPRINTS["C80"]
    assert cabs == dict(dx.ROUTE_CAB_BANK_DIGESTS["C80"])
    fp_d, cabs_d = dx.route_identity("Direct", cal)
    assert fp_d == dx.ROUTE_INVARIANT_FINGERPRINTS["Direct"]
    assert cabs_d == dict(dx.ROUTE_CAB_BANK_DIGESTS["Direct"])
    # E=8000 is inclusive and the complete zero-drive prediction is supported.
    clean = cal.cells["clean"]
    knot8000 = clean.knot(8000)
    knees8 = [float(v) for v in knot8000.knees_dbfs]
    base = [0.0] * 256
    path8000 = _path_with(knees8, base=base, E=8000)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    ok = dx.predict_single_cell(
        route="C80", effective_gain=8000, nam_points=_nam_points(knees8),
        path=path8000, calibration=cal, settings=_settings(gain=8000),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert ok.usable and ok.production_fallback is False
    # E=8025 is above the validated clean-cell asset maximum.
    path8025 = _path_with(knees8, base=base, E=8025)
    over = dx.predict_single_cell(
        route="C80", effective_gain=8025, nam_points=_nam_points(knees8),
        path=path8025, calibration=cal, settings=_settings(gain=8025),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert not over.usable and over.production_fallback is True
    assert over.reason == "effective_gain_above_validated_asset_maximum"
    assert over.neutral_knees_status == over.neutral_base_status == "unsupported"
    assert over.drive_status == over.delta_status == over.record_status == "unsupported"
    assert over.final_record_db is None
    # E=14467 (DS saturation) and E=15000 are explicitly refused even in the
    # diagnostic adapter (which bypasses only the asset-maximum cap).
    for E in (14467, 15000):
        law = dx.effective_law(E)
        k = _path_knot(E, knees8, base)
        p = dx.OperatingPath(route="C80", knots=(k,))
        s = _settings(gain=law.written_gain, ds=law.ds)
        prod = dx.predict_single_cell(
            route="C80", effective_gain=E, nam_points=_nam_points(knees8),
            path=p, calibration=cal, settings=s,
            target_p_nam=[0.0] * 256, composition_table=table)
        assert not prod.usable and prod.production_fallback is True
        assert "ds_saturation_not_supported" in prod.reasons
        diag = dx.predict_single_cell_diagnostic(
            route="C80", effective_gain=E, nam_points=_nam_points(knees8),
            path=p, calibration=cal, settings=s,
            target_p_nam=[0.0] * 256, composition_table=table,
            overrides=dx.DiagnosticComponentOverrides(
                neutral_knees=tuple(knees8), neutral_base=tuple(base),
                decoded_drive=tuple([0.0] * 256), delta=tuple([0.0] * 256)),
            allow_diagnostic_overrides=True)
        assert not diag.usable and "ds_saturation_not_supported" in diag.reasons


def test_rig_control_binding_gate_unit1408_mirror_and_route_identity():
    cal = _cal()
    clean = cal.cells["clean"]
    knees = [float(v) for v in clean.knot(6000).knees_dbfs]
    base = [0.0] * 256
    path = _path_with(knees, base=base, E=6000)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    params, banks = _rig_params(route="C80", E=6000)
    # Synthetic params/cabs cannot satisfy the route-pinned identity.
    r = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=_nam_points(knees),
        path=path, calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table,
        rig_params=params, rig_banks=banks)
    assert not r.usable and r.production_fallback is True
    assert "invariant_fingerprint_mismatch" in r.reasons
    assert "cab_bank_0x31_mismatch" in r.reasons
    rv = r.support["settings_validation"]
    assert rv["rig_controls_bound"] is True and rv["rig_validation"]["ok"] is False
    # Explicit gate and unit1408 mismatches are reported separately.
    bad_gate, banks_g = _rig_params(route="C80", E=6000, gate=0)
    r = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=_nam_points(knees),
        path=path, calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table,
        rig_params=bad_gate, rig_banks=banks_g)
    assert "gate_matches_expected" in r.reasons
    bad_unit, banks_u = _rig_params(route="C80", E=6000)
    bad_unit[1408][0] = 2
    r = dx.predict_single_cell(
        route="C80", effective_gain=5000, nam_points=_nam_points(knees),
        path=_path_with(knees, base=base, E=6000), calibration=cal,
        settings=_settings(gain=6000), target_p_nam=[0.0] * 256,
        composition_table=table, rig_params=bad_unit, rig_banks=banks_u)
    assert r.support["settings_validation"]["rig_validation"]["ok"] is False
    assert "unit_1408_0_matches" in r.reasons
    # Linked Gain mirror mismatch is also reported (4 vs 13).
    bad_link, banks_l = _rig_params(route="C80", E=6000)
    bad_link[1280][13] = 6001
    r = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=_nam_points(knees),
        path=path, calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table,
        rig_params=bad_link, rig_banks=banks_l)
    assert "linked_gain_equal" in r.reasons
    # Rig params/banks must be supplied together.
    with pytest.raises(DenseIntegrityError):
        dx.predict_single_cell(
            route="C80", effective_gain=6000, nam_points=_nam_points(knees),
            path=path, calibration=cal, settings=_settings(gain=6000),
            target_p_nam=[0.0] * 256, composition_table=table,
            rig_params=params)
    # Path knot gate/unit1408 are bound to the open-measurement fixed policy.
    bad_knot = dx.OperatingPathKnot(
        route="C80", effective_gain=6000,
        written_gain=dx.effective_law(6000).written_gain,
        ds=dx.effective_law(6000).ds, gate=10100, unit_1408_0=2,
        invariant_fingerprint=dx.ROUTE_INVARIANT_FINGERPRINTS["C80"],
        cab_bank_digests=dict(dx.ROUTE_CAB_BANK_DIGESTS["C80"]),
        neutral_knees_dbfs=tuple(knees), neutral_base_db=tuple(base))
    r = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=_nam_points(knees),
        path=dx.OperatingPath(route="C80", knots=(bad_knot,)),
        calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert not r.usable
    assert "path_knot_gate_mismatch" in r.reasons
    assert "path_knot_unit_1408_mismatch" in r.reasons
    assert "path_knot_law_mismatch" in r.reasons
    # Inconsistent validated calibration hashes / route identity fail explicitly.
    with pytest.raises(DenseIntegrityError):
        dx.predict_single_cell(
            route="C80", effective_gain=6000, nam_points=_nam_points(knees),
            path=path, calibration=replace(cal, table_sha256="0" * 64),
            settings=_settings(gain=6000), target_p_nam=[0.0] * 256,
            composition_table=table)
    bad_cell = replace(clean, settings_fingerprint="0" * 64)
    bad_cal = replace(cal, cells={**cal.cells, "clean": bad_cell})
    with pytest.raises(DenseIntegrityError):
        dx.route_identity("C80", bad_cal)


def test_malformed_nonfinite_and_out_of_range_inputs_fail_explicitly():
    cal = _cal()
    clean = cal.cells["clean"]
    knees = [float(v) for v in clean.knot(6000).knees_dbfs]
    base = [0.0] * 256
    path = _path_with(knees, base=base, E=6000)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    # Wrong target shapes / nonfinite values.
    for bad_target in ([0.0] * 255, [0.0] * 256 + [0.0],
                       [float("nan")] + [0.0] * 255, [float("inf")] + [0.0] * 255):
        with pytest.raises(DenseIntegrityError):
            dx.predict_single_cell(
                route="C80", effective_gain=6000,
                nam_points=_nam_points(knees), path=path, calibration=cal,
                settings=_settings(gain=6000), target_p_nam=bad_target,
                composition_table=table)
    with pytest.raises(DenseIntegrityError):
        dx.predict_single_cell(
            route="C80", effective_gain=6000, nam_points=_nam_points(knees),
            path=path, calibration=cal, settings=_settings(gain=6000),
            target_p_nam=[0.0] * 256, composition_table=["not", "a", "mapping"])
    # Nonfinite NAM observation fails explicitly.
    bad_nam = list(_nam_points(knees))
    bad_nam[0] = replace(bad_nam[0], knee_dbfs=float("nan"))
    with pytest.raises(DenseIntegrityError):
        dx.predict_single_cell(
            route="C80", effective_gain=6000, nam_points=tuple(bad_nam),
            path=path, calibration=cal, settings=_settings(gain=6000),
            target_p_nam=[0.0] * 256, composition_table=table)
    # Nonfinite path knees/base are explicit unsupported refusals (not crashes).
    nan_path_knot = dx.OperatingPathKnot(
        route="C80", effective_gain=6000,
        written_gain=dx.effective_law(6000).written_gain,
        ds=dx.effective_law(6000).ds,
        invariant_fingerprint=dx.ROUTE_INVARIANT_FINGERPRINTS["C80"],
        cab_bank_digests=dict(dx.ROUTE_CAB_BANK_DIGESTS["C80"]),
        neutral_knees_dbfs=(float("nan"),) + tuple(knees[1:]),
        neutral_base_db=(float("inf"),) + tuple(base[1:]))
    nan_path = dx.OperatingPath(route="C80", knots=(nan_path_knot,))
    rk = dx.predict_path_component(nan_path, 6000, "knees")
    rb = dx.predict_path_component(nan_path, 6000, "base")
    assert rk.status == "unsupported" and rk.reason.startswith("nonfinite_neutral_knee_bin_")
    assert rb.status == "unsupported" and rb.reason.startswith("nonfinite_neutral_base_bin_")
    # Out-of-range requested drive encoding fails explicitly with a fallback.
    huge_drive_nam = _nam_points([v + 500.0 for v in knees])  # neutral - NAM = -500 dB
    r = dx.predict_single_cell(
        route="C80", effective_gain=6000, nam_points=huge_drive_nam,
        path=path, calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table)
    assert not r.usable and r.production_fallback is True
    assert r.requested_drive_db is not None
    assert r.drive_status == "unsupported" and r.drive_reason == "drive_encoding_error"
    assert r.decoded_drive_db is None and r.final_record_db is None
    # Nonfinite / wrong-shape record inputs fail explicitly in composition and
    # mapped base helpers.
    with pytest.raises(DenseIntegrityError):
        dx.compose_experimental_record(
            [float("nan")] + [0.0] * 255, base, base, table)
    with pytest.raises(DenseIntegrityError):
        dx.compose_experimental_record([0.0] * 255, base, base, table)
    with pytest.raises(DenseIntegrityError):
        dx.mapped_record_base([float("inf")] + [0.0] * 255, base)


def test_runtime_module_has_no_lab_renderer_or_codec_duplication():
    import ast
    from pathlib import Path

    source_path = Path(dx.__file__)
    text = source_path.read_text(encoding="utf-8")
    assert ("/" + "Users" + "/") not in text
    assert ("out/" + "research") not in text
    tree = ast.parse(text)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            # relative imports inside the package are expected
            if node.level == 0:
                imported.add(base)
    forbidden_roots = {
        "subprocess", "requests", "urllib", "native_" + "render",
        "render" + "er", "prepare87", "common87", "out", "research",
    }
    assert not {name.split(".")[0] for name in imported} & forbidden_roots
    # Codec/record encoding must be reused from v1, not reimplemented here.
    assert "dc.encode_requested_drive" in text
    assert "dc.encode_record_bank" in text
    assert "dc.compose_candidate_record" in text


def _path_knot(E, knees, base=None, route="C80", fp=None, cabs=None,
               knees_available=True, base_available=None, source="synthetic"):
    law = dx.effective_law(E)
    kw = {}
    if base_available is not None:
        kw["base_available"] = base_available
    return dx.OperatingPathKnot(
        route=route, effective_gain=E, written_gain=law.written_gain,
        ds=law.ds,
        invariant_fingerprint=fp or "a" * 64,
        cab_bank_digests=dict(cabs or {"0x31": "b" * 64, "0x41": "c" * 64}),
        neutral_knees_dbfs=tuple(float(v) for v in knees),
        neutral_base_db=(None if base is None else tuple(float(v) for v in base)),
        knees_available=knees_available, **kw, source=source,
    )


def test_predict_path_component_12000_anchor_regimes_saturation_and_holes():
    v10 = [10.0 + 0.01 * k for k in KNEE_BINS]
    v12 = [12.0 + 0.01 * k for k in KNEE_BINS]
    v138 = [13.85 + 0.01 * k for k in KNEE_BINS]
    b10 = [0.0] + [1.0] * 255
    b12 = [0.0] + [2.0] * 255
    b138 = [0.0] + [3.0] * 255
    fp, cabs = "a" * 64, {"0x31": "b" * 64, "0x41": "c" * 64}
    k10 = _path_knot(10000, v10, b10, fp=fp, cabs=cabs)
    k12 = _path_knot(12000, v12, b12, fp=fp, cabs=cabs)
    k138 = _path_knot(13850, v138, b138, fp=fp, cabs=cabs)
    path = dx.OperatingPath(route="C80", knots=(k10, k12, k138))
    # Exact E12000 is retained exactly.
    ex = dx.predict_path_component(path, 12000, "knees")
    assert ex.status == "supported" and ex.values == tuple(v12)
    assert ex.bracket_low_E == 12000 and ex.bracket_high_E == 12000
    # Both sides: unshifted below 12000 and new allowed anchored upper bracket.
    lo = dx.predict_path_component(path, 11000, "knees")
    assert lo.status == "supported"
    assert (lo.bracket_low_E, lo.bracket_high_E) == (10000, 12000)
    assert lo.values[0] == pytest.approx(11.02)
    hi = dx.predict_path_component(path, 12900, "knees")
    assert hi.status == "supported"
    assert (hi.bracket_low_E, hi.bracket_high_E) == (12000, 13850)
    w = (12900 - 12000) / (13850 - 12000)
    assert hi.bracket_weight == pytest.approx(w)
    assert hi.values[0] == pytest.approx(v12[0] + w * (v138[0] - v12[0]))
    # Component-specific: base is interpolated separately and can be absent by
    # design on the upper knot without blocking knees.
    k138_nobase = dx.OperatingPathKnot(
        route="C80", effective_gain=13850,
        written_gain=dx.effective_law(13850).written_gain,
        ds=dx.effective_law(13850).ds, invariant_fingerprint=fp,
        cab_bank_digests=cabs, neutral_knees_dbfs=tuple(v138),
        neutral_base_db=None, base_available=False, source="synthetic")
    p_nobase = dx.OperatingPath(route="C80", knots=(k10, k12, k138_nobase))
    assert dx.predict_path_component(p_nobase, 12900, "knees").status == "supported"
    assert dx.predict_path_component(p_nobase, 12900, "base").reason == "effective_gain_above_path_support"
    # Missing anchor: a bracket straddling 12000 without the E12000 knot fails.
    cross_no_anchor = dx.OperatingPath(route="C80", knots=(k10, k138))
    for E in (12000, 12900):
        r = dx.predict_path_component(cross_no_anchor, E, "knees")
        assert r.status == "unsupported"
        assert r.reason == "ds_regime_boundary_not_interpolated"
    # A shifted lower endpoint with unshifted upper (reverse) also fails.
    rev = dx.OperatingPath(route="C80", knots=(k10, k12, k138))
    assert dx.predict_path_component(rev, 9000, "knees").reason == "effective_gain_below_path_support"
    assert dx.predict_path_component(rev, 15000, "knees").reason == "effective_gain_above_path_support"
    # Saturation bend at E=14467 is not silently bridged.
    law14466, law14550 = dx.effective_law(14466), dx.effective_law(14550)
    assert not law14466.ds_saturated and law14550.ds_saturated
    k14466 = _path_knot(14466, v138, b138, fp=fp, cabs=cabs)
    k14550 = _path_knot(14550, v138, b138, fp=fp, cabs=cabs)
    sat_path = dx.OperatingPath(route="C80", knots=(k14466, k14550))
    rs = dx.predict_path_component(sat_path, 14500, "knees")
    assert rs.status == "unsupported" and rs.reason == "ds_saturation_bend_not_interpolated"
    # 12000 -> saturated upper endpoint is also refused at the bend.
    sat_from_anchor = dx.OperatingPath(route="C80", knots=(k12, k14550))
    ra = dx.predict_path_component(sat_from_anchor, 13000, "knees")
    assert ra.status == "unsupported" and ra.reason == "ds_saturation_bend_not_interpolated"
    # A valid unsaturated shifted bracket (12000 -> 13850) stays supported.
    law138 = dx.effective_law(13850)
    assert (law138.ds, law138.written_gain) == (14336, 12000)
    # Absent-by-design component knot is skipped; measured-invalid intermediate
    # knot is never bridged.
    k1300_absent = dx.OperatingPathKnot(
        route="C80", effective_gain=13000,
        written_gain=dx.effective_law(13000).written_gain,
        ds=dx.effective_law(13000).ds, invariant_fingerprint=fp,
        cab_bank_digests=cabs, neutral_knees_dbfs=(None,) * 40,
        neutral_base_db=tuple(b12), knees_available=False, base_available=True,
        source="base_only")
    p_absent = dx.OperatingPath(route="C80", knots=(k12, k1300_absent, k138))
    okk = dx.predict_path_component(p_absent, 13400, "knees")
    assert okk.status == "supported"
    assert (okk.bracket_low_E, okk.bracket_high_E) == (12000, 13850)
    assert dx.predict_path_component(p_absent, 13400, "base").status == "supported"
    k1300_invalid = dx.OperatingPathKnot(
        route="C80", effective_gain=13000,
        written_gain=dx.effective_law(13000).written_gain,
        ds=dx.effective_law(13000).ds, invariant_fingerprint=fp,
        cab_bank_digests=cabs, neutral_knees_dbfs=(None,) * 40,
        neutral_base_db=tuple(b12), knees_available=True, base_available=True,
        source="invalid_measured")
    p_invalid = dx.OperatingPath(route="C80", knots=(k12, k1300_invalid, k138))
    for E in (12500, 13000, 13400):
        r = dx.predict_path_component(p_invalid, E, "knees")
        assert r.status == "unsupported"
        assert r.reason and r.reason.startswith("missing_neutral_knee_bin_")
    # Base is still valid on the same invalid-knee intermediate knot.
    assert dx.predict_path_component(p_invalid, 13400, "base").status == "supported"
    # Invalid measured base hole is not bridged either.
    k1300_badbase = dx.OperatingPathKnot(
        route="C80", effective_gain=13000,
        written_gain=dx.effective_law(13000).written_gain,
        ds=dx.effective_law(13000).ds, invariant_fingerprint=fp,
        cab_bank_digests=cabs, neutral_knees_dbfs=tuple(v12),
        neutral_base_db=None, knees_available=True, base_available=True,
        source="invalid_base")
    p_badbase = dx.OperatingPath(route="C80", knots=(k12, k1300_badbase, k138))
    assert dx.predict_path_component(p_badbase, 13400, "base").reason == "missing_neutral_base"
    assert dx.predict_path_component(p_badbase, 13400, "knees").status == "supported"
    # Exact saturated knot and both-saturated brackets are refused explicitly.
    assert dx.predict_path_component(sat_path, 14550, "knees").reason == "ds_saturation_not_supported"
    sat_both = dx.OperatingPath(route="C80", knots=(
        _path_knot(14550, v138, b138, fp=fp, cabs=cabs),
        _path_knot(15000, v138, b138, fp=fp, cabs=cabs)))
    assert dx.predict_path_component(sat_both, 14700, "knees").reason == "ds_saturation_not_supported"
    # Malformed path knot types/shapes are explicit refusals, not crashes.
    bad_digest_knot = dx.OperatingPathKnot(
        route="C80", effective_gain=6000,
        written_gain=dx.effective_law(6000).written_gain,
        ds=dx.effective_law(6000).ds, invariant_fingerprint=fp,
        cab_bank_digests={"0x31": 123}, neutral_knees_dbfs=tuple(v10),
        neutral_base_db=tuple(b10))
    assert dx.predict_path_component(
        dx.OperatingPath(route="C80", knots=(bad_digest_knot,)), 6000, "knees").reason == "malformed_operating_knot"


def test_predict_single_cell_rejects_route_path_law_settings_and_identity():
    cal = _cal()
    clean = cal.cells["clean"]
    knees = [float(v) for v in clean.knot(6000).knees_dbfs]
    nam = _nam_points(knees)
    table = {"clean_cell": {"level_offset_db": 0.0, "shelf_db": 0.0}}
    base = [0.0] * 256
    path = _path_with(knees, base=base, E=6000, route="C80")

    def call(**kw):
        args = dict(route="C80", effective_gain=6000, nam_points=nam,
                    path=path, calibration=cal, settings=_settings(gain=6000),
                    target_p_nam=[0.0] * 256, composition_table=table)
        args.update(kw)
        return dx.predict_single_cell(**args)

    # Route vs path mismatch.
    r = call(route="Direct")
    assert not r.usable and "route_path_mismatch" in r.reasons
    assert r.predicted_delta_db is None and r.final_record_db is None
    # Plausible but wrong v1 Gain (6050 is a valid v1 bracket point at clean cell).
    wrong_gain = _settings(gain=6050)
    v1_check = dp.predict_flat(wrong_gain, [0.0] * 256, cal)
    assert v1_check.usable  # v1 settings are internally valid in isolation
    r = call(settings=wrong_gain)
    assert not r.usable and r.reason == "settings_gain_mismatch"
    assert r.predicted_delta_db is None and r.final_record_db is None
    # DS, Definition, volumes, cell mismatches.
    for kw, code in [
        (dict(settings=_settings(gain=6000, ds=8193)), "settings_ds_mismatch"),
        (dict(settings=_settings(gain=6000, definition=12288)), "settings_definition_mismatch"),
        (dict(settings=_settings(gain=6000, amp_volume=7000)), "settings_amp_volume_mismatch"),
        (dict(settings=_settings(gain=6000, rig_volume=7000)), "settings_rig_volume_mismatch"),
        (dict(settings=_settings(gain=6000, cell="high", fingerprint=clean.settings_fingerprint)),
         "settings_cell_mismatch"),
        (dict(settings=_settings(gain=6000, fingerprint="0" * 64)),
         "settings_fingerprint_mismatch"),
        (dict(settings=_settings(gain=6000, c80_sha256="0" * 64)),
         "settings_c80_digest_mismatch"),
    ]:
        r = call(**kw)
        assert not r.usable and code in r.reasons, (kw, r.reasons)
        assert r.final_record_db is None
    # Path invariant fingerprint and route bank identity mismatches.
    bad_fp_path = _path_with(knees, base=base, E=6000, fp="f" * 64)
    r = call(path=bad_fp_path)
    assert not r.usable and "path_invariant_fingerprint_mismatch" in r.reasons
    bad_cab_path = _path_with(knees, base=base, E=6000,
                              cab_digests={"0x31": "b" * 64, "0x41": "c" * 64})
    r = call(path=bad_cab_path)
    assert not r.usable and "path_route_bank_identity_mismatch" in r.reasons
    # Wrong expected fingerprint / route cab identity declarations.
    r = call(expected_invariant_fingerprint="0" * 64)
    assert not r.usable and "expected_invariant_fingerprint_route_mismatch" in r.reasons
    r = call(expected_cab_bank_digests={"0x31": "0" * 64, "0x41": "0" * 64})
    assert not r.usable and "route_bank_identity_mismatch" in r.reasons
    # Direct route with matching Direct identity passes precheck but the v1
    # guard still refuses delta because no Direct coefficients are shared.
    direct_path = _path_with(knees, base=base, E=6000, route="Direct")
    direct_settings = _settings(gain=6000,
                               fingerprint=dx.ROUTE_INVARIANT_FINGERPRINTS["Direct"])
    r = call(route="Direct", path=direct_path, settings=direct_settings)
    assert r.support["settings_validation"]["ok"] is True
    assert not r.usable and r.delta_status == "unsupported"
    assert r.delta_reason == "settings_fingerprint_mismatch"
    # The production entry point has no diagnostic override inputs at all.
    with pytest.raises(TypeError):
        call(override_delta=[0.0] * 256)
    ov = dx.DiagnosticComponentOverrides(delta=tuple([0.0] * 256))
    with pytest.raises(DenseIntegrityError):
        dx.predict_single_cell_diagnostic(
            route="C80", effective_gain=6000, nam_points=nam, path=path,
            calibration=cal, settings=_settings(gain=6000),
            target_p_nam=[0.0] * 256, composition_table=table, overrides=ov)
    r = dx.predict_single_cell_diagnostic(
        route="C80", effective_gain=6000, nam_points=nam, path=path,
        calibration=cal, settings=_settings(gain=6000),
        target_p_nam=[0.0] * 256, composition_table=table, overrides=ov,
        allow_diagnostic_overrides=True)
    assert r.support["diagnostic_overrides_allowed"] is True
    assert r.support["diagnostic_mode"] is True
    assert r.usable and r.production_fallback is False
