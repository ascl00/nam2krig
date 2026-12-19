"""Opt-in drive EQ after stock selection. No changes to the scalar Gain policy."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import ceil

from . import build_rig as br, drive_measurement, drive_prediction, record
from .errors import Refusal
from .krig_events import parse_krig_events
from .request import DEFAULT_DI, DEFAULT_PROBE, SHIPPED_TABLE

TABLE_SHA256 = "dcd13a612095cd159262c3334a17e6962da892d0d3735474a9ef139c76551f71"
ASSET_SHA256 = "ca37a8ca31bbf8114e3b60be69cb3c141827eb05791b47f8e76e2355fe5417bb"


def skip_reason(req, loaded, stock, measured_direct):
    """Check both original intent and the winner before spending any extra renders."""
    a = stock.attempt
    if req.fixed_gain is not None or req.gain != "auto" or req.cell != "auto":
        return "manual_operating_point"
    if req.force or stock.forced or a.forced:
        return "forced"
    if req.record_fit or req.record_eq_json is not None:
        return "record_override"
    if req.container is not None or not loaded.container_generated:
        return "custom_container"
    if (req.table.resolve() != SHIPPED_TABLE.resolve() or req.asset_root is not None
            or req.di.resolve() != DEFAULT_DI.resolve() or req.probe.resolve() != DEFAULT_PROBE.resolve()):
        return "custom_calibration_or_stimulus"
    if (req.ds != 14336 or req.clean_ds is not None or req.h3_offset_db or req.volume_db
            or req.gate is not None or not req.hot_clean or req.hot_clean_cut != 0.7):
        return "settings_override"
    if loaded.nam_rate != 48000 or req.rate != 44100:
        return "unsupported_rate"
    if req.cab != "auto" or req.cab_preset is not None:
        return "manual_cabinet"
    if stock.cab_row is not None:
        return "cab_route_not_validated"
    if not measured_direct:
        return "unverified_direct_route"
    if (a.gain_mode != "compression" or stock.gain_mode != "compression"
            or a.gain_prov.get("mode") != "compression" or stock.drive_entry is not None
            or a.table["ds"] != 14336):
        return "fallback_or_nonstandard_selection"
    if sha256(req.table.read_bytes()).hexdigest() != TABLE_SHA256:
        return "unrecognized_table"
    return None


def hashes(banks):
    return {hex(i): sha256(data).hexdigest() for i, data in banks.items()}


def stock_settings(params, banks, cell):
    amp, inp, route = params[1280], params[1152], params[1536]
    h = hashes(banks)
    return drive_prediction.DriveSettings(
        cell=cell, gain=amp[4], ds=inp[5], definition=amp[6], gate_playback=inp[3],
        cab_enable=route[2], unit_1536=tuple(route), drive_bank_sha256=h["0x11"],
        record_bank_sha256=h["0x21"], amp_volume=amp[3], rig_volume=params[513][0])


def baseline_matches(base, fit, cut, settings, support):
    """Check stock range fitting and headroom against the nominal calibration."""
    curve = base["record"]
    if fit.get("applied"):
        shift = max(curve[1:]) - 42.
        curve = [curve[0]] + [round(v - shift, 6) for v in curve[1:]]
    amp = support.amp_volume + int(fit.get("volume_units") or 0) - 700 * cut
    rig = support.rig_volume + round(8192 * min(cut, 6) / 12)
    return (settings.amp_volume == amp and settings.rig_volume == rig
            and settings.record_bank_sha256 == sha256(br.computed_block(br.db_to_bins(curve))).hexdigest())


@dataclass(frozen=True)
class Protection:
    peak_db: float
    applied_cut_db: int
    makeup_db: int
    amp_after: int
    rig_after: int

    @property
    def safe(self):
        return 0 <= self.amp_after <= 16383 and 0 <= self.rig_after <= 16383


def compose_candidate(target, baseline, change, table, support):
    """Recompose from unshifted band powers. The baseline already includes any cab."""
    flat = [v + delta for v, delta in zip(baseline, change, strict=True)]
    curve = record.compose_record(target, dict(p_flat_db=flat, level_offset_db=table["level_offset_db"],
                                               shelf_db=table.get("shelf_db", 0.)))
    peak = record.record_peak_db(curve)
    cut = max(0, ceil(peak - 26))
    makeup = min(cut, 6)
    protection = Protection(peak, cut, makeup, support.amp_volume - 700 * cut,
                            support.rig_volume + round(8192 * makeup / 12))
    if max(curve[1:]) > 42 or not protection.safe:
        return None, protection
    return curve, protection


def _encoded(curve, unit):
    bins = br.db_to_bins(curve)
    block = br.computed_block(bins)
    check = br._bank_checks(block, block, unit, bins, "drive correction")
    return block if check["bins"]["rms_db_vs_request"] <= .05 else None


def apply(loaded, rendered, stock, preview, calibration, trace):
    """The preview is private. On any eligibility miss return the untouched selection."""
    a = stock.attempt
    q, banks = parse_krig_events(preview)
    s = stock_settings(q, banks, a.gain_prov["cell"])
    fit = a.record_offset or {}
    head = stock.headroom.as_dict() if stock.headroom else {}
    trace.update(stock_banks=hashes(banks), stock_record_fit=fit, stock_headroom=head,
                 settings=asdict(s), calibration_sha256=calibration.asset_sha256,
                 calibration_version=calibration.asset_version, model_versions=calibration.model_versions,
                 table_sha256=TABLE_SHA256)

    def fallback(reason):
        return replace(stock, correction=dict(trace, status="fallback_stock", applied=False, reason=reason))

    if s.cell not in calibration.cells:
        return fallback("unsupported_cell")
    support = calibration.cells[s.cell]
    if not support.calibrated_gains[0] <= s.gain <= support.calibrated_gains[-1]:
        return fallback("gain_outside_calibration")
    reasons, _, _ = drive_prediction._validate_settings(s, support)
    if reasons:
        return fallback(reasons[0])
    if q[1280][13] != s.gain or s.gain != a.gain_override:
        raise Refusal("drive correction: inconsistent linked Gain")
    if not stock.cab_row and banks[17] != banks[65]:
        raise Refusal("drive correction: inconsistent Direct Amp banks")
    tab = loaded.cal.row
    base = record.compose_cell_gain(rendered.p_nam, tab, s.cell, tab["clean_cell"], s.gain,
                                    loaded.cab_add, want_fine=False)
    if not baseline_matches(base, fit, int(head.get("applied_cut_db") or 0), s, support):
        return fallback("stock_baseline_readback_incompatible")

    m = drive_measurement.measure_drive_knees(loaded.req.nam, nam_rate=loaded.nam_rate,
                                             work=loaded.work, nam_core=loaded.nam_core)
    trace["source"] = asdict(m)
    for observation in m.observations:
        if observation.status == "error" or observation.reason in {
            "rate_mismatch", "frame_count_mismatch", "wav_invalid", "wav_format_invalid",
            "channel_count_not_mono", "wav_header_invalid", "wav_data_invalid",
            "output_missing", "output_unreadable", "nonfinite_output",
            "analysis_failed",
        }:
            raise Refusal(f"drive correction: {observation.frequency_hz} Hz measurement failed "
                          f"({observation.reason})")
    if m.status != "ok":
        return fallback(m.reason or m.status)
    pred = drive_prediction.predict_drive(s, m.knees_dbfs, calibration)
    trace["prediction"] = {k: v for k, v in asdict(pred).items()
                           if k not in ("drive_bins", "flat_changes", "bin_hz", "settings")}
    if not pred.usable:
        return fallback(pred.reason)
    curve, protection = compose_candidate(rendered.p_nam, base["p_flat_db"], pred.flat_changes,
                                          a.table, support)
    trace["protection"] = dict(asdict(protection), trigger_db=26, makeup_cap_db=6,
                               ceiling_db=42, amp_before=support.amp_volume, rig_before=support.rig_volume,
                               safe=curve is not None)
    if curve is None:
        return fallback("protection_or_record_range_failure")
    drive = _encoded(pred.drive_bins, 17)
    rec = _encoded(curve, 33)
    if drive is None or rec is None:
        return fallback("bank_encoding_error")
    banks[17], banks[33] = drive, rec
    if not stock.cab_row:
        banks[65] = drive
    q[1280][3], q[513][0] = protection.amp_after, protection.rig_after
    trace.update(status="applied", reason=None, applied=True, expected_banks=hashes(banks),
                 expected_params=q)
    units = dict(a.table["param_units"])
    key = "1280" if "1280" in units else 1280
    units[key] = list(units[key])
    units[key][3] = protection.amp_after
    result = replace(a, record=curve, table=dict(a.table, param_units=units),
                     record_offset={"applied": False, "shift_db": 0.0})
    return replace(stock, attempt=result, correction=trace, headroom=None,
                   drive_entry={"id": "measured", "bins_db": pred.drive_bins},
                   drive_prov={"id": "measured", "stage": "0x11", "anchors_db": pred.anchors})


def verify_candidate(path, trace):
    q, banks = parse_krig_events(path)
    if q != trace["expected_params"] or hashes(banks) != trace["expected_banks"]:
        raise Refusal("drive correction: parameter or bank read-back mismatch")
