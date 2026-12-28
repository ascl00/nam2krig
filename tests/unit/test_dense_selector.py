"""Pure synthetic tests for the additive Task 88 selector and fixed law."""
from __future__ import annotations

from fractions import Fraction

import pytest

from nam2krig.conversion import operating_point as ds


def _grid(route="C80", version=None, knots=None, ds_value=8192, definition=8192):
    version = version or ds.ROUTE_GRID_SPECS[route]["grid_version"]
    if knots is None:
        gains = (6000, 8000, 10000, 12000, 13500)
        knots = []
        for gain in gains:
            vals = tuple(-30.0 - 0.001 * (gain - 6000) - 0.01 * k for k in ds.KNEE_BINS)
            knots.append(ds.NeutralKnot(gain=gain, values=vals))
    return ds.NeutralGrid(route=route, ds=ds_value, definition=definition,
                          grid_version=version, knots=tuple(knots))


def _knees(values=None, *, missing=(), invalid=(), wrong_hz=False, extra=None):
    values = values or {k: -30.0 - 0.01 * k for k in ds.KNEE_BINS}
    out = []
    for k in ds.KNEE_BINS:
        if k in missing:
            continue
        if k in invalid:
            out.append(ds.SourceKnee(k=k, hz=k * ds.BIN_HZ, status="invalid",
                                     knee_dbfs=None, valid=False,
                                     reason="window_not_settled"))
            continue
        hz = k * ds.BIN_HZ + (1.0 if wrong_hz and k == 7 else 0.0)
        out.append(ds.SourceKnee(k=k, hz=hz, status="ok",
                                 knee_dbfs=values[k], valid=True))
    if extra is not None:
        out.append(extra)
    return out


def _flat_knot(gain, value, status="ok", reason=None):
    return ds.NeutralKnot(gain=gain, values=(value,) * ds.KNEE_COUNT,
                          status=status, reason=reason)


def test_law_frozen_boundaries_and_no_double_rounding():
    cases = {
        11999: (8192, 11999),
        12000: (8192, 12000),
        12001: (8195, 12000),
        12900: (11181, 12000),
        13450: (13008, 12000),
        13825: (14253, 12000),
        14466: (16382, 12000),
        14467: (16383, 12001),
        15000: (16383, 12534),
    }
    for E, expected in cases.items():
        law = ds.effective_law(E)
        assert (law.ds, law.written_gain) == expected
        assert law.within_validated_domain is True
        assert law.ds_saturated is (law.ds == 16383)
        assert law.ds_activated is (law.ds != 8192)
    law = ds.effective_law(15000)
    assert law.shift_target == 3000
    assert law.residual_written_minus_12000 == 534
    assert law.residual_exact == pytest.approx(533.634, abs=1e-3)
    assert ds.effective_law(1999).within_validated_domain is False
    assert ds.effective_law(15001).within_validated_domain is False
    assert ds.round_half_up_fraction(Fraction(1, 2)) == 1
    assert ds.round_half_up_fraction(Fraction(3, 2)) == 2
    with pytest.raises(ds.DenseSelectorError):
        ds.effective_law(True)
    with pytest.raises(ds.DenseSelectorError):
        ds.effective_law(-1)


def test_measured_alternative_is_sensitivity_only_and_exact_nodes():
    assert ds.measured_alternative_shift_db(8192) == Fraction(0)
    assert ds.measured_alternative_shift_db(11264) == Fraction(922)
    assert ds.measured_alternative_shift_db(14336) == Fraction(1842)
    assert ds.measured_alternative_shift_db(16383) == Fraction(4911, 2)
    assert ds.measured_alternative_shift_db(12288) == Fraction(3686, 3)
    with pytest.raises(ds.DenseSelectorError):
        ds.measured_alternative_shift_db(4000)


def test_selector_exact_knot_and_interpolation():
    grid = _grid()
    # NAM equals the grid interpolation at 7000 exactly for a flat synthetic.
    base = {k: -30.0 - 0.001 * (7000 - 6000) - 0.01 * k for k in ds.KNEE_BINS}
    res = ds.select_effective_gain(grid, _knees(base))
    assert res.selected and res.E == 7000
    assert res.law.ds == 8192 and res.law.written_gain == 7000
    assert res.winner_kind == "interpolated_between_complete_knots"
    assert (res.bracket_low, res.bracket_high) == (6000, 8000)
    assert res.bracket_weight == pytest.approx(0.5)
    assert res.rms_db == pytest.approx(0.0, abs=1e-12)
    # Exact knot retained, not duplicated by interpolation.
    exact = {k: -30.0 - 0.01 * k for k in ds.KNEE_BINS}
    res = ds.select_effective_gain(grid, _knees(exact))
    assert res.selected and res.E == 6000
    assert res.edge_status == "lower_edge"
    assert res.winner_kind == "exact_complete_knot"
    gains = [c.gain for c in res.candidates]
    assert len(gains) == len(set(gains))


def test_holes_are_explicit_and_never_interpolated_through():
    # 8000 is explicitly incomplete; 6000 and 10000 are complete.  The
    # selector must not interpolate across 8000.
    knots = [
        _flat_knot(6000, -30.0),
        ds.NeutralKnot(gain=8000, values=(-30.0,) * 39 + (None,),
                       status="incomplete", reason="multiple_knee_slope_crossings"),
        _flat_knot(10000, -20.0),
    ]
    grid = _grid(knots=knots)
    nam = {k: -35.0 for k in ds.KNEE_BINS}
    res = ds.select_effective_gain(grid, _knees(nam))
    assert res.selected
    assert res.complete_knots == (6000, 10000)
    assert res.incomplete_knots == (8000,)
    assert res.incomplete_missing_bins == ((8000, (41,)),)
    assert {c.gain for c in res.candidates} == {6000, 10000}
    # An isolated exact complete knot is still retained.
    assert res.E == 6000  # -30 closer to -35 than -20
    assert res.edge_status == "lower_edge"


def test_only_incomplete_grid_refuses_with_production_fallback():
    grid = _grid(knots=[
        ds.NeutralKnot(gain=6000, values=(None,) * 40, status="incomplete"),
    ])
    res = ds.select_effective_gain(grid, _knees())
    assert res.status == "refused"
    assert res.reason == "no_complete_neutral_knot"
    assert res.production_fallback is True
    assert res.law is None


def test_tie_break_rounds_to_12_decimals_then_lower_gain():
    # Two mirror candidates with exactly equal RMS/max; lower gain wins.
    knots = [_flat_knot(6000, -20.0), _flat_knot(6025, -40.0)]
    grid = _grid(knots=knots)
    nam = {k: -30.0 for k in ds.KNEE_BINS}
    res = ds.select_effective_gain(grid, _knees(nam))
    assert res.selected and res.E == 6000
    # Equal rounded triples choose the lower Gain even if raw differs below 1e-12.
    # 6000 has the *larger* raw residual here, but both round to 0.0.
    eps = 1e-14
    knots = [_flat_knot(6000, -30.0 + 2 * eps), _flat_knot(6025, -30.0 + eps)]
    grid = _grid(knots=knots)
    res = ds.select_effective_gain(grid, _knees({k: -30.0 for k in ds.KNEE_BINS}))
    assert res.selected and res.E == 6000
    assert res.rms_rounded == res.max_abs_rounded == 0.0


def test_edge_status_and_upper_edge():
    knots = [_flat_knot(6000, -100.0), _flat_knot(8000, -50.0),
             _flat_knot(10000, -40.0)]
    grid = _grid(knots=knots)
    res = ds.select_effective_gain(grid, _knees({k: -40.0 for k in ds.KNEE_BINS}))
    assert res.selected and res.E == 10000
    assert res.edge_status == "upper_edge"


def test_route_grid_versions_and_selection_ds_are_distinct():
    # Direct's version cannot silently label a C80 grid.
    c80 = _grid("C80")
    direct = _grid("Direct")
    assert c80.grid_version != direct.grid_version
    res = ds.select_effective_gain(direct, _knees())
    assert res.selected and res.route == "Direct"
    bad_version = _grid("Direct", version=ds.ROUTE_GRID_SPECS["C80"]["grid_version"])
    res = ds.select_effective_gain(bad_version, _knees())
    assert res.status == "refused" and res.reason == "grid_version_mismatch"
    res = ds.select_effective_gain(_grid("C80", ds_value=11264), _knees())
    assert res.status == "refused" and res.reason == "unsupported_selection_ds"
    res = ds.select_effective_gain(_grid("C80", definition=10240), _knees())
    assert res.status == "refused" and res.reason == "unsupported_selection_definition"


def test_missing_invalid_malformed_source_knees_refuse():
    grid = _grid()
    res = ds.select_effective_gain(grid, _knees(missing=(2, 41)))
    assert res.status == "refused"
    assert res.reason == "incomplete_or_invalid_source_knees"
    assert res.source_missing_bins == (2, 41)
    assert res.production_fallback is True
    res = ds.select_effective_gain(grid, _knees(invalid=(7,)))
    assert res.status == "refused"
    assert res.source_invalid_bins == (7,)
    assert "window_not_settled" in res.reasons
    res = ds.select_effective_gain(grid, _knees(wrong_hz=True))
    assert res.status == "refused" and res.reason == "wrong_source_knee_frequency"
    res = ds.select_effective_gain(grid, _knees(extra=ds.SourceKnee(
        k=42, hz=42 * ds.BIN_HZ, status="ok", knee_dbfs=-20.0, valid=True)))
    assert res.status == "refused" and res.reason == "unexpected_source_knee_bin"
    dup = _knees() + [_knees()[0]]
    res = ds.select_effective_gain(grid, dup)
    assert res.status == "refused" and res.reason == "duplicate_source_knee_bin"
    res = ds.select_effective_gain(grid, "not-points")
    assert res.status == "refused" and res.reason == "malformed_source_knees"
    res = ds.select_effective_gain(object(), _knees())
    assert res.status == "refused" and res.reason == "malformed_grid"


def test_law_domain_not_extrapolated_and_saturation_boundary():
    # A grid containing a measured 16000 knot must not silently extrapolate law.
    grid = _grid(knots=[_flat_knot(15000, -40.0), _flat_knot(16000, -50.0)])
    res = ds.select_effective_gain(grid, _knees({k: -50.0 for k in ds.KNEE_BINS}))
    assert res.status == "refused"
    assert res.reason == "law_domain_unvalidated"
    assert res.production_fallback is True


def test_toneking_like_edge_winner_and_negative_drive_shape_pinned():
    # Synthetic censored lower edge: winner at lowest complete knot 6000 and a
    # broad negative neutral-NAM residual in bins 4..18 is preserved exactly.
    knots = [
        ds.NeutralKnot(gain=4000, values=(None,) * ds.KNEE_COUNT, status="incomplete"),
        _flat_knot(6000, -30.0),
        _flat_knot(8000, -100.0),
        _flat_knot(10000, -100.0),
        _flat_knot(12000, -100.0),
        _flat_knot(13500, -100.0),
    ]
    grid = _grid(knots=knots)
    nam = {}
    for k in ds.KNEE_BINS:
        if 4 <= k <= 18:
            nam[k] = -18.0  # broad negative drive near -12 requested plus more
        else:
            nam[k] = -30.0
    res = ds.select_effective_gain(grid, _knees(nam))
    assert res.selected
    assert res.E == 6000
    assert res.edge_status == "lower_edge"
    assert res.complete_knots == (6000, 8000, 10000, 12000, 13500)
    # The selector must not clip or smooth the broad negative residual.
    assert res.rms_db > 1.0
    assert res.max_abs_db == pytest.approx(12.0, abs=1e-12)
