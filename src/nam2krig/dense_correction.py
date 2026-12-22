"""Automatic dense-drive integration after stock selection (task 72D).

The dense path is deliberately narrow: an ordinary automatic, cab-on,
compression winner is previewed, decoded and checked; only then are forty extra
NAM knees measured, the requested ``0x11`` bank encoded/decoded through the
shipping codec, the flat response change predicted from that *decoded* drive,
and a candidate record composed from the stock target and the verified
stock base.  Only the drive bank ``0x11`` and the record bank ``0x21`` may
change; every parameter, both cabinet banks ``0x31``/``0x41`` and all metadata
remain the stock values.

Unsupported requests keep
the exact stock selection with a stable reason.  Missing/corrupt required
assets, invalid renderer output and unexpected readback are errors (``Refusal``)
and publish nothing.  No calibration fitting, per-model lookup, second Gain
selection, volume adjustment or research-tree import happens here.
"""

from __future__ import annotations

import copy
import hashlib
import math
import tempfile
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any

from . import build_rig as br
from . import dense_measurement
from . import dense_prediction as dp
from . import record as record_ops
from .dense_types import (
    C80_SHA256,
    DI_SHA256,
    SUPPORT_TOLERANCE_DB,
    TABLE_SHA256,
    DenseCalibration,
    DenseCalibrationError,
    DenseDecision,
    DenseIntegrityError,
    DenseMeasurement,
    DensePrediction,
    DenseSettings,
    DriveBuild,
    KneePoint,
    neutral_settings_fingerprint,
)
from .errors import Refusal
from .krig_events import KrigParseError, parse_krig_events
from .request import DEFAULT_DI, DEFAULT_PROBE, ROOT, SHIPPED_TABLE

# Frozen implementation identifiers (task 72 / B / C1).
PROTOCOL_SHA256 = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"
PROBE_SHA256 = "3050f637abd871bfab26ce06bf1eabc73d80bf2838fb1ab1e70f25a3f0c10823"
ASSET_FILENAME = "dense_drive_v1.json"
REPORT_SCHEMA = "nam2krig.dense.report/1"

# Frozen C80 calibration for the automatic cab-on path.
APPROVED_ASSET_SHA256 = "120584908a325f14ae15e16692dbd6d2afb3b1e337bc29d44a865766724a0c3c"

SHIPPED_GATE_PLAYBACK = 10100
PROTECTION_PEAK_LIMIT_DB = 26.0
RECORD_CEILING_DB = 42.0
AMP_UNITS_PER_DB = 700
MAX_DRIVE_DECODE_ERROR_DB = 0.05
MAX_RECORD_RMS_ERROR_DB = 0.05

EXPECTED_CELL_DS_DEFINITION = {
    "clean": (8192, 8192),
    "high": (14336, 12288),
}
EXPECTED_CELL_VOLUMES = {
    "clean": (7160, 8192),
    "high": (9567, 8192),
}
CLEAN_V1_GAIN_RANGE = (6000, 8000)

#: Human-readable table of every stable dense reason code.  Tests exercise
#: every entry; the JSON report always carries the machine-readable code.
REASON_CODES: dict[str, str] = {
    "manual_operating_point": "fixed Gain, explicit Gain mode or explicit cell",
    "forced": "request or winning attempt was forced",
    "record_override": "record JSON, record EQ, supplied record or record fit",
    "custom_container": "explicit or non-generated container",
    "custom_calibration_or_stimulus": "non-shipped table/DI/probe or asset root",
    "table_digest_mismatch": "characterisation table bytes differ from the shipped digest",
    "di_digest_mismatch": "DI bytes differ from the shipped digest",
    "probe_digest_mismatch": "probe bytes differ from the shipped digest",
    "settings_override": "requested DS/defaults, trim, gate, hot-clean or tuning override",
    "unsupported_rate": "NAM or output rate is not 48 kHz / 44.1 kHz",
    "manual_cabinet": "explicit cabinet mode or preset",
    "auto_cab_missing_asset": "automatic cab-in had no compiled/available C80 asset",
    "auto_cab_not_on": "automatic cabinet decision was not measured cab-in with C80 on",
    "cab_route_mismatch": "cabinet capture and effective build route disagree",
    "c80_asset_digest_mismatch": "cabinet asset bytes do not match the shipped C80 digest",
    "fallback_or_retry": "winner came from a retry/fallback or hot-clean alternative",
    "not_ordinary_compression": "winner is not the ordinary automatic compression path",
    "non_flat_drive": "stock winner already carries a non-flat drive bank",
    "range_fit_applied": "automatic record range fit was active",
    "headroom_exception": "direct-headroom correction was applied",
    "unexpected_playback_gate": "decoded stock gate is not the shipped 10100",
    "unsupported_cell": "winner cell is not calibrated",
    "linked_gain_mismatch": "both Gain links are not equal and consistent",
    "unsupported_ds": "cell DS does not match the calibrated cell",
    "unsupported_definition": "cell Definition does not match the calibrated cell",
    "unsupported_amp_volume": "Amp Volume does not match the calibrated nominal",
    "unsupported_rig_volume": "Rig Volume does not match the calibrated nominal",
    "settings_fingerprint_mismatch": "normalised stock settings fingerprint differs from the asset cell",
    "c80_digest_mismatch": "decoded cabinet asset digest differs from the calibration asset",
    "clean_gain_outside_v1_support": "v1 admits clean Gains only in [6000, 8000]",
    "invalid_stock_settings": "decoded stock parameters cannot be fingerprinted",
    "asset_cell_settings_mismatch": "asset cell metadata disagrees with the frozen cell settings",
    "stock_baseline_readback_incompatible": "stock record could not be reproduced from the stock target/base",
    "gain_below_calibrated_range": "Gain is below the calibrated asset range",
    "gain_above_calibrated_range": "Gain is above the calibrated asset range",
    "missing_neutral_knee": "neutral calibration is missing a required knee",
    "knee_point_not_ok": "a required NAM dense measurement point is unavailable/invalid",
    "missing_knee_bin": "the dense NAM measurement is missing a required bin",
    "duplicate_knee_bin": "the dense NAM measurement repeats a bin",
    "wrong_frequency": "a dense NAM measurement point has the wrong exact frequency",
    "drive_encoding_error": "requested dense drive does not encode/quantise in the 0x11 bank",
    "support_coordinate_below_min": "decoded drive coordinate is below a used knot's support",
    "support_coordinate_above_max": "decoded drive coordinate is above a used knot's support",
    "support_first_difference_exceeded": "decoded drive first difference exceeds support",
    "support_l2_exceeded": "decoded drive L2 norm exceeds support",
    "stock_protection_required": "stock record needs a protection cut or exceeds +42 dB",
    "candidate_protection_required": "candidate record needs a protection cut (>26 dB peak)",
    "candidate_record_range_exceeded": "candidate record exceeds the +42 dB ceiling",
    "candidate_record_encoding_error": "candidate record is not representable in the 0x21 bank",
    "decoded_record_protection_failure": "decoded candidate record fails protection checks",
    "zero_drive": "measured drive is exactly zero; stock is already unchanged",
    # Scientific measurement outcomes forwarded from 72B / 72A.
    "no_knee_slope_crossing": "the NAM sweep never crossed compression slope 0.5",
    "multiple_knee_slope_crossings": "the NAM sweep had multiple knee crossings",
    "ambiguous_crossing": "the NAM compression knee crossing is ambiguous",
    "unreliable_crossing": "the NAM compression knee crossing is unreliable",
    "non_down_crossing": "the NAM compression knee crossing is not downward",
    "window_not_settled": "a measurement half-window did not settle",
    "floor_limited": "the NAM measurement was limited by the analysis floor",
    "invalid_window": "a measurement window was invalid",
    "missing_fundamental": "the fundamental could not be measured",
    "ill_conditioned_fit": "the harmonic fit was ill-conditioned",
    "alias_coincident_with_fundamental": "an alias coincides with the fundamental",
    "unsupported_frequency": "the exact frequency is unsupported",
    "overlap_disagreement": "overlap checkpoints disagreed",
    "restart_history_disagreement": "restart probe disagreed with sweep history",
}

FATAL_MEASUREMENT_REASONS = frozenset({
    "renderer_failed", "render_failed", "model_unreadable", "work_io_failed",
    "analysis_failed", "output_missing", "output_unreadable", "nonfinite_output",
    "rate_mismatch", "frame_count_mismatch", "wav_invalid", "wav_format_invalid",
    "channel_count_not_mono", "wav_header_invalid", "wav_data_invalid",
    "unsupported_native_rate", "peak_at_or_over_fullscale",
    "nonfinite_samples", "incomplete_sweep", "aligned_window_out_of_range",
    "alignment_invalid", "nonfinite_crossing",
})


# --------------------------------------------------------------------------- asset paths / loader
def _packaged_asset_path() -> Path:
    return Path(__file__).parent / "drive_data" / ASSET_FILENAME


def _checkout_asset_path() -> Path:
    return Path(__file__).resolve().parents[2] / "char" / ASSET_FILENAME


def calibration_path() -> Path:
    """Installed wheel resource when present, else the checkout's ``char/`` path."""
    packaged = _packaged_asset_path()
    return packaged if packaged.is_file() else _checkout_asset_path()


def protected_asset_paths() -> tuple[Path, ...]:
    """Both possible dense asset locations, for output-collision protection."""
    seen: list[Path] = []
    for path in (calibration_path(), _packaged_asset_path(), _checkout_asset_path()):
        if path not in seen:
            seen.append(path)
    return tuple(seen)


def load_calibration_asset(path: str | Path | None = None,
                           expected_sha256: str | None = None) -> DenseCalibration:
    """Load, hash-validate, schema-validate and protocol-pin the dense asset."""
    asset_path = Path(calibration_path() if path is None else path)
    if not asset_path.is_file():
        raise DenseCalibrationError(f"dense drive calibration asset not found: {asset_path}")
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or len(expected) != 64:
        raise DenseCalibrationError(
            "dense drive calibration asset is not approved (no pinned sha256)")
    calibration = dp.load_dense_calibration(asset_path, expected)
    validate_asset_protocol(calibration)
    return calibration


def validate_asset_protocol(calibration: DenseCalibration) -> None:
    """Require the exact frozen dense measurement protocol file digest."""
    if not isinstance(calibration, DenseCalibration):
        raise DenseCalibrationError("calibration must be a validated DenseCalibration")
    if calibration.protocol_sha256 != PROTOCOL_SHA256:
        raise DenseCalibrationError(
            "dense calibration protocol_sha256 does not match the frozen dense "
            f"measurement protocol ({PROTOCOL_SHA256}); got {calibration.protocol_sha256}")


def _sha256_file(path: Any) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError, ValueError):
        return None


def _resolved(path: Any) -> Path | None:
    try:
        return Path(path).resolve()
    except (OSError, TypeError, ValueError):
        return None


def _asset_file(cab_row: dict | None) -> Path | None:
    if not isinstance(cab_row, dict):
        return None
    raw = cab_row.get("preset_path") or (cab_row.get("asset") or {}).get("path")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute() and not path.is_file():
        candidate = ROOT / path
        if candidate.is_file():
            return candidate
    return path


# --------------------------------------------------------------------------- eligibility
@dataclass(frozen=True, kw_only=True)
class DenseEligibility:
    eligible: bool
    reason: str | None
    reasons: tuple[str, ...]
    route: str


def _param(params: Any, unit: int, index: int) -> int | None:
    if not isinstance(params, dict):
        return None
    values = params.get(unit)
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        return None
    if index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _selection_is_ordinary(stock: Any) -> bool:
    attempt = getattr(stock, "attempt", None)
    spec = getattr(attempt, "spec", None)
    plain = bool(
        spec is not None
        and getattr(spec, "gain", None) is None
        and getattr(spec, "cell", None) is None
        and getattr(spec, "ds", None) is None
        and getattr(spec, "clean_ds", None) is None
        and not getattr(spec, "legacy_chain", False)
        and getattr(spec, "hot_alt", None) is None
    )
    history = getattr(stock, "history", None)
    history_plain = bool(
        isinstance(history, list) and len(history) == 1
        and isinstance(history[0], dict) and history[0].get("outcome") == "ok"
    )
    return plain and history_plain and getattr(stock, "hot_info", None) is None


def check_eligibility(req: Any, loaded: Any, stock: Any) -> DenseEligibility:
    """Pure eligibility predicate starting from the final stock selection.

    Returns all failed reason codes in priority order; the first is the stable
    report reason.  No asset, measurement, temporary file or output is touched.
    """
    reasons: list[str] = []

    def fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    attempt = getattr(stock, "attempt", None)
    loaded_req = getattr(loaded, "req", req)
    yes = lambda value: bool(value)  # noqa: E731

    route = "cab_on" if getattr(stock, "cab_row", None) is not None else "direct"
    if (getattr(req, "fixed_gain", None) is not None
            or getattr(req, "gain", "auto") != "auto"
            or getattr(req, "cell", "auto") != "auto"):
        fail("manual_operating_point")
    if yes(getattr(req, "force", False)) or yes(getattr(stock, "forced", False)) \
            or yes(getattr(attempt, "forced", False)):
        fail("forced")
    if (yes(getattr(req, "record_fit", False))
            or getattr(req, "record_eq_json", None) is not None
            or getattr(req, "record_json", None) is not None
            or getattr(attempt, "record_eq", None) is not None
            or yes((getattr(attempt, "record_fine", None) or {}).get("applied"))):
        fail("record_override")
    if getattr(req, "container", None) is not None or not yes(getattr(loaded, "container_generated", False)):
        fail("custom_container")
    if (getattr(req, "asset_root", None) is not None
            or _resolved(getattr(req, "table", None)) != _resolved(SHIPPED_TABLE)
            or _resolved(getattr(req, "di", None)) != _resolved(DEFAULT_DI)
            or _resolved(getattr(req, "probe", None)) != _resolved(DEFAULT_PROBE)):
        fail("custom_calibration_or_stimulus")
    if getattr(req, "asset_root", None) is None:
        if _sha256_file(getattr(req, "table", None)) != TABLE_SHA256:
            fail("table_digest_mismatch")
        if _sha256_file(getattr(req, "di", None)) != DI_SHA256:
            fail("di_digest_mismatch")
        if _sha256_file(getattr(req, "probe", None)) != PROBE_SHA256:
            fail("probe_digest_mismatch")
    if (getattr(req, "ds", None) != 14336
            or getattr(req, "clean_ds", None) is not None
            or float(getattr(req, "h3_offset_db", 0.0) or 0.0) != 0.0
            or float(getattr(req, "volume_db", 0.0) or 0.0) != 0.0
            or getattr(req, "gate", None) is not None
            or not yes(getattr(req, "hot_clean", True))
            or float(getattr(req, "hot_clean_cut", 0.7)) != 0.7):
        fail("settings_override")
    nam_rate = getattr(loaded, "nam_rate", None)
    if nam_rate != 48000 or getattr(req, "rate", 44100) != 44100:
        fail("unsupported_rate")
    if getattr(req, "cab", None) != "auto" or getattr(req, "cab_preset", None) is not None:
        fail("manual_cabinet")

    cab = getattr(loaded, "cab_decision", None)
    codes = set(getattr(cab, "codes", ()) or ())
    cab_row = getattr(stock, "cab_row", None)
    if (getattr(req, "cab", None) == "auto"
            and getattr(req, "cab_preset", None) is None):
        if cab is None or getattr(cab, "requested", None) != "auto" \
                or yes(getattr(cab, "explicit", False)):
            fail("auto_cab_not_on")
        elif "no-preset-fallback" in codes:
            fail("auto_cab_missing_asset")
        elif (getattr(cab, "effective", None) != "on"
              or not yes(getattr(cab, "measured", False))
              or getattr(cab, "measured_class", None) != "cab_in"
              or "measured-cab-in" not in codes
              or "auto-preset" not in codes
              or "gear-type-override" in codes
              or "classification-unavailable" in codes
              or getattr(cab, "asset", None) is None):
            fail("auto_cab_not_on")
        # Capture and effective route must agree, as must the loaded/winning rows.
        cab_asset = _resolved(getattr(cab, "asset", None))
        if (getattr(loaded_req, "cab", None) != "on"
                or getattr(loaded_req, "cab_preset", None) is None
                or getattr(loaded, "cab_row", None) is None
                or cab_row is None
                or getattr(attempt, "cab_row", None) is None
                or cab_asset is None
                or cab_asset != _resolved(_asset_file(cab_row))):
            fail("cab_route_mismatch")
        asset = (cab_row or {}).get("asset") or {}
        asset_file = _asset_file(cab_row)
        if (asset.get("sha256") != C80_SHA256
                or asset_file is None or _sha256_file(asset_file) != C80_SHA256):
            fail("c80_asset_digest_mismatch")

    if not _selection_is_ordinary(stock):
        fail("fallback_or_retry")
    gain_prov = getattr(attempt, "gain_prov", None) or {}
    gdec = getattr(attempt, "gain_decision", None)
    table = getattr(attempt, "table", None) or {}
    if (getattr(stock, "gain_mode", None) != "compression"
            or getattr(attempt, "gain_mode", None) != "compression"
            or gain_prov.get("mode") != "compression"
            or (gdec is not None and getattr(gdec, "effective", None) != "compression")
            or table.get("ds") != 14336):
        fail("not_ordinary_compression")
    if (getattr(stock, "drive_entry", None) is not None
            or getattr(attempt, "drive_entry", None) is not None
            or getattr(req, "drive", "flat") != "flat"):
        fail("non_flat_drive")
    if (getattr(attempt, "record_offset", None) or {}).get("applied"):
        fail("range_fit_applied")
    headroom = getattr(stock, "headroom", None)
    if headroom is not None and yes(getattr(headroom, "applied", False)):
        fail("headroom_exception")

    return DenseEligibility(
        eligible=not reasons,
        reason=reasons[0] if reasons else None,
        reasons=tuple(reasons),
        route=route,
    )


# --------------------------------------------------------------------------- stock settings / fingerprint
def normalized_settings_fingerprint(params: dict[int, list[int]],
                                    banks: dict[int, bytes]) -> str:
    """Fingerprint a private copy with gate ``1152:3`` zeroed first.

    The shipped playback gate is 10100 and is required *before* this function
    copies the rows.  The original parameter mapping is never mutated; only the
    comparison copy has its gate set to zero.  Any other changed DSP parameter
    still changes the fingerprint.
    """
    gate = _param(params, 1152, 3)
    if gate != SHIPPED_GATE_PLAYBACK:
        raise DenseIntegrityError(
            f"unexpected playback gate 1152:3={gate!r}; expected {SHIPPED_GATE_PLAYBACK}")
    copy_params: dict[int, list[int]] = {}
    for unit, values in params.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
            raise DenseIntegrityError(f"parameter unit {unit} must be a sequence")
        copy_params[int(unit)] = [int(v) for v in values]
    if 1152 not in copy_params or len(copy_params[1152]) <= 3:
        raise DenseIntegrityError("missing playback gate 1152:3")
    copy_params[1152][3] = 0
    return neutral_settings_fingerprint(copy_params, banks)


def settings_from_preview(params: dict[int, list[int]], banks: dict[int, bytes],
                          cell: Any, calibration: DenseCalibration,
                          c80_sha256: str) -> tuple[DenseSettings | None, tuple[str, ...],
                                                     dict[str, Any] | None]:
    """Decode and validate a stock preview's parameters into ``DenseSettings``.

    Returns ``(settings, reasons, actual)``.  ``actual`` is a serialisable
    record of the decoded values (and normalised fingerprint when the gate is
    the shipped 10100) for the report even when settings are incompatible.
    """
    reasons: list[str] = []

    def fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    gate = _param(params, 1152, 3)
    gain4 = _param(params, 1280, 4)
    gain13 = _param(params, 1280, 13)
    ds = _param(params, 1152, 5)
    definition = _param(params, 1280, 6)
    definition14 = _param(params, 1280, 14)
    amp_volume = _param(params, 1280, 3)
    rig_volume = _param(params, 513, 0)
    fingerprint: str | None = None
    if gate != SHIPPED_GATE_PLAYBACK:
        fail("unexpected_playback_gate")
    else:
        try:
            fingerprint = normalized_settings_fingerprint(params, banks)
        except DenseIntegrityError:
            fail("invalid_stock_settings")

    actual = {
        "cell": cell if isinstance(cell, str) else None,
        "gain": gain4,
        "gain_linked": gain13,
        "ds": ds,
        "definition": definition,
        "definition_linked": definition14,
        "amp_volume": amp_volume,
        "rig_volume": rig_volume,
        "gate_playback": gate,
        "c80_sha256": c80_sha256,
        "neutral_settings_fingerprint": fingerprint,
    }
    if not isinstance(cell, str) or cell not in calibration.cells:
        fail("unsupported_cell")
        return None, tuple(reasons), actual
    cell_obj = calibration.cells[cell]
    if cell not in EXPECTED_CELL_DS_DEFINITION:
        fail("unsupported_cell")
        return None, tuple(reasons), actual
    expected_ds, expected_definition = EXPECTED_CELL_DS_DEFINITION[cell]
    expected_amp, expected_rig = EXPECTED_CELL_VOLUMES[cell]
    if (cell_obj.ds, cell_obj.definition) != (expected_ds, expected_definition) \
            or (cell_obj.amp_volume, cell_obj.rig_volume) != (expected_amp, expected_rig):
        fail("asset_cell_settings_mismatch")
    if gain4 is None or gain13 is None or gain4 != gain13:
        fail("linked_gain_mismatch")
    if ds != expected_ds or ds != cell_obj.ds:
        fail("unsupported_ds")
    if (definition != expected_definition or definition14 != expected_definition
            or definition != cell_obj.definition):
        fail("unsupported_definition")
    if amp_volume != expected_amp or amp_volume != cell_obj.amp_volume:
        fail("unsupported_amp_volume")
    if rig_volume != expected_rig or rig_volume != cell_obj.rig_volume:
        fail("unsupported_rig_volume")
    if fingerprint is not None and fingerprint != cell_obj.settings_fingerprint:
        fail("settings_fingerprint_mismatch")
    expected_c80 = calibration.c80_sha256.lower()
    if str(c80_sha256).lower() != expected_c80 or expected_c80 != C80_SHA256:
        fail("c80_digest_mismatch")
    if cell == "clean" and gain4 is not None \
            and not (CLEAN_V1_GAIN_RANGE[0] <= gain4 <= CLEAN_V1_GAIN_RANGE[1]):
        fail("clean_gain_outside_v1_support")
    if reasons or fingerprint is None or gain4 is None:
        return None, tuple(reasons), actual
    settings = DenseSettings(
        cell=cell, gain=int(gain4), ds=int(ds), definition=int(definition),
        c80_sha256=str(c80_sha256).lower(),
        neutral_settings_fingerprint=fingerprint,
        amp_volume=int(amp_volume), rig_volume=int(rig_volume),
    )
    return settings, (), actual


# --------------------------------------------------------------------------- pure record/encoding helpers
def winning_offsets(table: dict, cell: str) -> tuple[float, float]:
    """Return the winning (level_offset_db, shelf_db) for the selected cell."""
    if cell == "clean":
        block = table.get("clean_cell") or {}
        return float(block.get("level_offset_db", 0.0)), float(block.get("shelf_db", 0.0))
    return float(table["level_offset_db"]), float(table.get("shelf_db", 0.0))


def compose_candidate_record(p_nam: list[float], base_flat_db: list[float],
                             flat_change_db, table: dict, cell: str
                             ) -> tuple[list[float], list[float], float, float]:
    """Recompose the record from the stock target and verified stock base.

    ``base_flat_db`` already includes the cabinet contribution exactly once;
    the passed change is the decoded-drive flat response delta.  No cab
    subtraction, second level matching, gain edit or record refinement occurs.
    """
    delta = list(flat_change_db)
    if len(delta) != 256:
        raise DenseIntegrityError("flat_change_db must have 256 bins")
    flat = [0.0] + [
        float(base_flat_db[k]) + float(delta[k]) for k in range(1, 256)
    ]
    offset, shelf = winning_offsets(table, cell)
    curve = record_ops.compose_record(
        p_nam, {"p_flat_db": flat, "level_offset_db": offset, "shelf_db": shelf})
    return curve, flat, offset, shelf


def protection_info(curve: list[float]) -> dict[str, Any]:
    """Protection facts using the existing peak metric and +42 dB ceiling."""
    values = [float(v) for v in curve[1:]]
    if any(not math.isfinite(v) for v in values):
        return {"peak_db": None, "cut_db": None, "max_non_dc_db": None,
                "safe": False, "reason": "nonfinite_record"}
    peak = record_ops.record_peak_db(curve)
    max_non_dc = max(values)
    cut = max(0, math.ceil(peak - PROTECTION_PEAK_LIMIT_DB))
    safe = cut == 0 and max_non_dc <= RECORD_CEILING_DB
    return {
        "peak_db": float(peak),
        "cut_db": int(cut),
        "makeup_db": int(min(cut, 6)),
        "max_non_dc_db": float(max_non_dc),
        "threshold_db": PROTECTION_PEAK_LIMIT_DB,
        "ceiling_db": RECORD_CEILING_DB,
        "volume_edit": False,
        "safe": bool(safe),
    }


def _decode_linear_words(block: bytes, bank: int) -> tuple[list[float], list[int]]:
    words = br.decode_bank_words(block, bank)
    if len(words) < 260:
        raise DenseIntegrityError(f"bank 0x{bank:02x} decoded {len(words)} words")
    bins = [value / 2.0 ** 23 for value in words[4:260]]
    return bins, words[:4]


def _linear_to_db(values: list[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        if not math.isfinite(value) or value == 0.0:
            raise DenseIntegrityError("decoded bank contains zero or nonfinite magnitude")
        db = 20.0 * math.log10(abs(value) / br.FLAT_UNIT)
        if not math.isfinite(db):
            raise DenseIntegrityError("decoded bank produced nonfinite dB")
        out.append(float(db))
    return out


def encode_requested_drive(requested_db) -> dict[str, Any] | None:
    """Encode/decode the requested 0x11 vector through the shipping codec."""
    values = [float(v) for v in requested_db]
    if len(values) != 256 or any(not math.isfinite(v) for v in values):
        return None
    try:
        bins = br.db_to_bins(values)
        block = br.computed_block(bins)
        check = br._bank_checks(block, block, 0x11, bins, "dense drive")
        linear, header = _decode_linear_words(block, 0x11)
        decoded = _linear_to_db(linear)
    except (br.BuildError, ValueError, DenseIntegrityError, OverflowError):
        return None
    stock_bins = (0, 1) + tuple(range(48, 256))
    if any(abs(decoded[k]) > 1.0e-9 for k in stock_bins):
        return None
    quant = check["bins"]
    if quant["rms_db_vs_request"] > MAX_RECORD_RMS_ERROR_DB:
        return None
    max_err = max(abs(decoded[k] - values[k]) for k in range(256))
    if not math.isfinite(max_err) or max_err > MAX_DRIVE_DECODE_ERROR_DB:
        return None
    return {
        "block": block,
        "decoded_db": tuple(decoded),
        "decoded_linear": tuple(linear),
        "header": list(header),
        "check": check,
        "max_request_decode_error_db": float(max_err),
    }


def encode_record_bank(curve: list[float]) -> dict[str, Any] | None:
    """Encode/decode the candidate 0x21 record through the shipping codec."""
    values = [float(v) for v in curve]
    if len(values) != 256 or any(not math.isfinite(v) for v in values):
        return None
    try:
        bins = br.db_to_bins(values)
        if any(abs(b) == 0.0 for b in bins):
            return None
        block = br.computed_block(bins)
        check = br._bank_checks(block, block, 0x21, bins, "dense drive record")
        linear, header = _decode_linear_words(block, 0x21)
        decoded = _linear_to_db(linear)
    except (br.BuildError, ValueError, DenseIntegrityError, OverflowError):
        return None
    quant = check["bins"]
    if quant["rms_db_vs_request"] > MAX_RECORD_RMS_ERROR_DB:
        return None
    protection = protection_info(decoded)
    if not protection["safe"]:
        return None
    return {
        "block": block,
        "decoded_db": tuple(decoded),
        "decoded_linear": tuple(linear),
        "header": list(header),
        "check": check,
        "protection": protection,
    }


# --------------------------------------------------------------------------- readback verification
def _bank_digests(banks: dict[int, bytes]) -> dict[str, str]:
    return {f"0x{bank:02x}": hashlib.sha256(data).hexdigest()
            for bank, data in sorted(banks.items())}


def _expected_explicit_params(attempt: Any, table: dict, cab_row: dict | None,
                              gate: int, rig_volume: int | None) -> dict[tuple[int, int], int]:
    expected: dict[tuple[int, int], int] = {}
    for unit, values in (table.get("param_units") or {}).items():
        for index, value in enumerate(values):
            expected[(int(unit), index)] = int(value)
    for key, value in ((cab_row or {}).get("cabinet") or {}).items():
        unit, index = key.split(":")
        expected[(int(unit), int(index))] = int(value)
    gain_override = getattr(attempt, "gain_override", None)
    if gain_override is not None:
        expected[(1280, 4)] = int(gain_override)
        expected[(1280, 13)] = int(gain_override)
    if gate is not None:
        expected[(1152, 3)] = int(gate)
    if rig_volume is not None:
        expected[(513, 0)] = int(rig_volume)
    return expected


def _check_params_readback(params: dict[int, list[int]],
                           expected: dict[tuple[int, int], int]) -> None:
    for (unit, index), want in sorted(expected.items()):
        got = _param(params, unit, index)
        if got != want:
            raise Refusal(
                f"dense drive: stock preview parameter read-back mismatch at "
                f"{unit}:{index}: got {got!r}, expected {want}")


def verify_candidate(path: str | Path, readback: dict[str, Any]) -> dict[str, Any]:
    """Verify the final or preview candidate's full readback."""
    try:
        params, banks = parse_krig_events(path)
    except (KrigParseError, OSError) as exc:
        raise Refusal(f"dense drive: candidate read-back failed: {exc}") from exc
    expected_params = readback.get("params")
    if not isinstance(expected_params, dict) or params != expected_params:
        raise Refusal("dense drive: parameter read-back mismatch")
    expected_banks = readback.get("banks")
    if not isinstance(expected_banks, dict) or set(expected_banks) != {0x11, 0x21, 0x31, 0x41}:
        raise Refusal("dense drive: expected bank read-back set is incomplete")
    for bank in (0x11, 0x21, 0x31, 0x41):
        if banks.get(bank) != expected_banks.get(bank):
            raise Refusal(f"dense drive: bank 0x{bank:02x} read-back mismatch")
    if _param(params, 1280, 4) != _param(params, 1280, 13):
        raise Refusal("dense drive: linked Gain read-back mismatch")
    if _param(params, 1280, 4) != readback.get("gain"):
        raise Refusal("dense drive: Gain read-back mismatch")
    if _param(params, 1152, 3) != SHIPPED_GATE_PLAYBACK:
        raise Refusal("dense drive: gate read-back mismatch")
    if (_param(params, 1536, 0) != 1 or _param(params, 1536, 2) != 1):
        raise Refusal("dense drive: cabinet route read-back mismatch")
    if (_param(params, 1152, 5) != readback.get("ds")
            or _param(params, 1280, 6) != readback.get("definition")
            or _param(params, 1280, 14) != readback.get("definition")):
        raise Refusal("dense drive: DS/Definition read-back mismatch")
    if (_param(params, 1280, 3) != readback.get("amp_volume")
            or _param(params, 513, 0) != readback.get("rig_volume")):
        raise Refusal("dense drive: volume read-back mismatch")
    if banks.get(0x31) != readback["stock_banks"].get(0x31) \
            or banks.get(0x41) != readback["stock_banks"].get(0x41):
        raise Refusal("dense drive: protected cabinet bank changed")
    try:
        drive_linear, _ = _decode_linear_words(banks[0x11], 0x11)
        drive_db = _linear_to_db(drive_linear)
        record_linear, _ = _decode_linear_words(banks[0x21], 0x21)
        record_db = _linear_to_db(record_linear)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: final decode failed: {exc}") from exc
    expected_decoded = list(readback.get("decoded_drive", ()))
    if expected_decoded and len(expected_decoded) == 256 \
            and max(abs(drive_db[k] - expected_decoded[k]) for k in range(256)) > 1.0e-9:
        raise Refusal("dense drive: decoded 0x11 differs from the predicted decoded drive")
    decoded_protection = protection_info(record_db)
    if not decoded_protection["safe"]:
        raise Refusal("dense drive: decoded candidate record fails protection checks")
    return {
        "params_equal": True,
        "all_banks_equal": True,
        "protected_cab_banks_equal_stock": True,
        "gain_linked": int(_param(params, 1280, 4)),
        "gate": int(_param(params, 1152, 3)),
        "ds": int(_param(params, 1152, 5)),
        "definition": int(_param(params, 1280, 6)),
        "amp_volume": int(_param(params, 1280, 3)),
        "rig_volume": int(_param(params, 513, 0)),
        "bank_sha256": _bank_digests(banks),
        "decoded_drive_sha256": hashlib.sha256(
            ",".join(f"{v:.12g}" for v in drive_db).encode()).hexdigest(),
        "decoded_record_protection": decoded_protection,
    }


# --------------------------------------------------------------------------- trace helpers
def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _trace_base(route: str, stock: Any) -> dict[str, Any]:
    far = getattr(stock, "far", None)
    headroom = getattr(stock, "headroom", None)
    return {
        "schema": REPORT_SCHEMA,
        "requested": True,
        "status": None,
        "reason": None,
        "route": route,
        "eligibility": None,
        "stock_settings": None,
        "protocol_sha256": PROTOCOL_SHA256,
        "asset": None,
        "measurement": None,
        "neutral_prediction": None,
        "drive": None,
        "prediction": None,
        "support": None,
        "flat_change": None,
        "taper": None,
        "protection": {"stock": None, "candidate": None},
        "banks": {"before": None, "after": None, "unchanged": None},
        "verification": None,
        "stock_warnings": {
            "scope": "stock_selection",
            "guards": _jsonable(getattr(stock, "guards", None)),
            "guard_reasons": _jsonable(getattr(stock, "guard_reasons", None)),
            "rail_status": getattr(stock, "rail_status", None),
            "rail_warning": getattr(stock, "rail_warning", None),
            "far_score": _jsonable(far),
            "headroom_skip_reason": getattr(headroom, "skip_reason", None)
            if headroom is not None else None,
            "gain_mode": getattr(stock, "gain_mode", None),
            "cell_mode": getattr(stock, "cell_mode", None),
            "forced": bool(getattr(stock, "forced", False)),
        },
        "runtime": None,
    }


def _measurement_trace(measurement: DenseMeasurement) -> tuple[dict[str, Any], dict[str, Any]]:
    points = []
    for point in measurement.points:
        if not isinstance(point, KneePoint):
            raise DenseIntegrityError("measurement points must be KneePoint records")
        points.append({
            "k": point.k,
            "hz": float(point.hz),
            "status": point.status,
            "knee_dbfs": None if point.knee_dbfs is None else float(point.knee_dbfs),
            "reason": point.reason,
            "quality_flags": list(point.quality_flags),
            "stimulus_digest": point.stimulus_digest,
        })
    semantic = {
        "protocol_digest": measurement.protocol_digest,
        "source_digest": measurement.source_digest,
        "core_digest": measurement.core_digest,
        "points": points,
    }
    runtime = {
        "measurement_cache": _jsonable(dict(measurement.cache_provenance or {})),
    }
    return semantic, runtime


def _validate_measurement(measurement: Any) -> DenseMeasurement:
    if not isinstance(measurement, DenseMeasurement):
        raise DenseIntegrityError("measurement must be a DenseMeasurement record")
    if measurement.protocol_digest != PROTOCOL_SHA256:
        raise DenseIntegrityError(
            "measurement protocol digest does not match the frozen protocol")
    if len(measurement.points) != 40:
        raise DenseIntegrityError("measurement must contain exactly 40 points")
    return measurement


# --------------------------------------------------------------------------- the stage
def apply(req: Any, loaded: Any, rendered: Any, stock: Any, *,
          calibration: DenseCalibration | None = None,
          asset_path: str | Path | None = None,
          expected_asset_sha256: str | None = None,
          build_rig_fn=None, verify_fn=None,
          gate: int = SHIPPED_GATE_PLAYBACK,
          measure=None,
          work: str | Path | None = None,
          container_path: str | Path | None = None) -> DenseDecision:
    """Evaluate the dense path from the final stock selection.

    ``calibration``/``measure``/``build_rig_fn``/``verify_fn`` are dependency
    injection seams for tests; the converter passes its normal builder/verifier
    and leaves calibration/measurement at their production defaults.
    """
    if build_rig_fn is None or verify_fn is None:
        raise Refusal("dense drive: builder/verifier callbacks are required")
    eligibility = check_eligibility(req, loaded, stock)
    trace = _trace_base(eligibility.route, stock)
    trace["eligibility"] = {
        "eligible": eligibility.eligible,
        "reason": eligibility.reason,
        "reasons": list(eligibility.reasons),
    }
    if not eligibility.eligible:
        trace.update(status="skipped", reason=eligibility.reason)
        return DenseDecision(original=stock, replacement=stock, trace=_jsonable(trace),
                             expected_readback={})

    attempt = stock.attempt
    table = attempt.table
    cab_row = stock.cab_row
    work_dir = Path(work if work is not None else getattr(loaded, "work", tempfile.gettempdir()))
    container = Path(container_path if container_path is not None
                     else loaded.container_path)
    gate_value = int(gate)
    headroom = getattr(stock, "headroom", None)
    rig_volume = (headroom.rig_after if headroom is not None
                  and getattr(headroom, "applied", False) else None)

    def fallback(status: str, reason: str | None) -> DenseDecision:
        trace.update(status=status, reason=reason)
        return DenseDecision(original=stock, replacement=stock, trace=_jsonable(trace),
                             expected_readback={})

    # ---- private stock preview: build, verify, decode and reproduce ----------
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=work_dir, prefix="dense-stock-") as td:
            preview = Path(td) / "stock.krig"
            try:
                stock_report = build_rig_fn(
                    attempt.record, table, container, preview, cab_row=cab_row,
                    drive=getattr(stock, "drive_entry", None),
                    gain_override=attempt.gain_override, gate=gate_value,
                    rig_volume=rig_volume)
                verify_fn(preview, attempt.record, table, stock_report,
                          cab_row=cab_row, drive=getattr(stock, "drive_entry", None))
                params, banks = parse_krig_events(preview)
                preview_sha = _sha256_file(preview)
            except (Refusal, br.BuildError, OSError, KrigParseError, ValueError) as exc:
                raise Refusal(f"dense drive: stock preview failed: {exc}") from exc
    except OSError as exc:
        raise Refusal(f"dense drive: cannot create private preview: {exc}") from exc

    trace["banks"]["before"] = _bank_digests(banks)
    trace["verification"] = {
        "stock_preview_sha256": preview_sha,
        "stock_preview": {
            "built": True,
            "verified": True,
            "params": True,
            "banks": _bank_digests(banks),
        },
        "candidate_preview": None,
        "final": None,
    }
    try:
        expected_explicit = _expected_explicit_params(
            attempt, table, cab_row, gate_value, rig_volume)
        _check_params_readback(params, expected_explicit)
        if len(banks) != 4 or any(bank not in banks for bank in (0x11, 0x21, 0x31, 0x41)):
            raise Refusal("dense drive: stock preview does not carry all four banks")
        if (_param(params, 1280, 4) != _param(params, 1280, 13)
                or (attempt.gain_override is not None
                    and _param(params, 1280, 4) != int(attempt.gain_override))):
            raise Refusal("dense drive: stock preview linked Gain read-back mismatch")
        if _param(params, 1536, 0) != 1 or _param(params, 1536, 2) != 1:
            return fallback("fallback", "cab_route_mismatch")
        flat_drive_block = br.computed_block(br.db_to_bins([0.0] * 256))
        if banks[0x11] != flat_drive_block:
            raise Refusal("dense drive: stock preview 0x11 is not the flat drive")
        expected_record_block = br.computed_block(br.db_to_bins(attempt.record))
        if banks[0x21] != expected_record_block:
            raise Refusal("dense drive: stock preview 0x21 does not reproduce the stock record")
        for label, bank in (("0x31", 0x31), ("0x41", 0x41)):
            want_md5 = ((cab_row or {}).get("asset") or {}).get("blocks", {}).get(label, {}).get("md5")
            if want_md5 is None or hashlib.md5(banks[bank]).hexdigest() != want_md5:
                raise Refusal(f"dense drive: stock preview {label} differs from the C80 asset")
    except Refusal:
        raise

    # ---- stock protection is known from the preview, before asset/measurement ----
    try:
        stock_linear, _ = _decode_linear_words(banks[0x21], 0x21)
        stock_decoded_db = _linear_to_db(stock_linear)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: stock preview 0x21 decode failed: {exc}") from exc
    stock_before = protection_info(attempt.record)
    stock_decoded = protection_info(stock_decoded_db)
    stock_protection = dict(stock_before)
    stock_protection.update({
        "safe": bool(stock_before["safe"] and stock_decoded["safe"]),
        "before_encoding": stock_before,
        "decoded": stock_decoded,
    })
    trace["protection"]["stock"] = stock_protection
    trace["verification"]["stock_preview"]["decoded_record_protection"] = stock_decoded
    if not stock_protection["safe"]:
        return fallback("fallback", "stock_protection_required")

    if calibration is None:
        try:
            calibration = load_calibration_asset(asset_path, expected_asset_sha256)
        except DenseCalibrationError as exc:
            raise Refusal(f"dense drive calibration: {exc}") from exc
    else:
        try:
            validate_asset_protocol(calibration)
            if not isinstance(calibration, DenseCalibration):
                raise DenseCalibrationError("calibration must be a DenseCalibration")
        except DenseCalibrationError as exc:
            raise Refusal(f"dense drive calibration: {exc}") from exc
    trace["asset"] = {
        "schema": calibration.schema,
        "asset_version": calibration.asset_version,
        "asset_sha256": calibration.asset_sha256,
        "protocol_sha256": calibration.protocol_sha256,
        "table_sha256": calibration.table_sha256,
        "c80_sha256": calibration.c80_sha256,
        "di_sha256": calibration.di_sha256,
    }

    # ---- decode settings, normalise only the copy, compare with the asset ----
    cell = (attempt.gain_prov or {}).get("cell")
    c80_digest = ((cab_row or {}).get("asset") or {}).get("sha256", "")
    settings, setting_reasons, actual_settings = settings_from_preview(
        params, banks, cell, calibration, c80_digest)
    trace["stock_settings"] = _jsonable(settings) if settings is not None else actual_settings
    if setting_reasons:
        return fallback("fallback", setting_reasons[0])

    # ---- A: neutral prediction before B's extra NAM measurement -------------
    try:
        neutral = dp.predict_neutral(settings, calibration)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: invalid settings/neutral prediction: {exc}") from exc
    trace["neutral_prediction"] = _jsonable(neutral)
    if not neutral.usable:
        return fallback("fallback", neutral.reason)

    # The winning compression attempt already interpolated this curve and
    # added the cabinet once. Verify it before using it for the correction.
    try:
        base_flat = table["p_flat_db"]
        if len(base_flat) != 256:
            raise ValueError("expected 256 flat-response bins")
        baseline = record_ops.compose_record(rendered.p_nam, table)
    except (record_ops.RecordError, KeyError, TypeError, ValueError) as exc:
        raise Refusal(f"dense drive: stock base verification failed: {exc}") from exc
    if baseline != attempt.record:
        return fallback("fallback", "stock_baseline_readback_incompatible")

    # ---- B: forty NAM knees (cache-aware), then A's drive law ----------------
    measure_fn = measure if measure is not None else dense_measurement.measure_dense_knees
    try:
        measurement = measure_fn(
            getattr(getattr(loaded, "req", req), "nam", getattr(req, "nam", None)),
            nam_rate=getattr(loaded, "nam_rate", None),
            work=work_dir,
            nam_core=getattr(loaded, "nam_core", None))
        measurement = _validate_measurement(measurement)
        for point in measurement.points:
            if point.status in ("error", "unsupported") or point.reason in FATAL_MEASUREMENT_REASONS:
                raise Refusal(
                    f"dense drive: NAM measurement failed at bin k={point.k} "
                    f"({point.reason or point.status})")
        measurement_semantic, runtime = _measurement_trace(measurement)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: invalid NAM measurement: {exc}") from exc
    trace["measurement"] = measurement_semantic
    trace["runtime"] = runtime

    try:
        drive: DriveBuild = dp.build_drive(measurement, neutral)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: invalid drive construction: {exc}") from exc
    trace["taper"] = _jsonable(drive.taper_provenance)
    trace["drive"] = {
        "status": drive.status,
        "reason": drive.reason,
        "reasons": list(drive.reasons),
        "usable": drive.usable,
        "nam_knees_dbfs": _jsonable(drive.nam_knees_dbfs),
        "drive_bins_db": _jsonable(drive.drive_bins_db),
        "requested_drive_db": _jsonable(drive.requested_drive_db),
        "decoded_drive_db": None,
        "first_failing_k": drive.first_failing_k,
        "quantization": None,
    }
    if not drive.usable:
        reason = drive.reason
        if reason in ("knee_point_not_ok", "missing_knee_value") and drive.first_failing_k is not None:
            point = next((p for p in measurement.points if p.k == drive.first_failing_k), None)
            if point is not None and point.reason:
                reason = point.reason
        return fallback("fallback", reason)

    requested = drive.requested_drive_db
    if requested is None:
        return fallback("fallback", "drive_encoding_error")
    if all(abs(float(v)) == 0.0 for v in requested):
        try:
            prediction_zero = dp.predict_flat(settings, (0.0,) * 256, calibration)
            if prediction_zero.usable:
                trace["prediction"] = _jsonable(prediction_zero)
                trace["flat_change"] = _jsonable(prediction_zero.flat_change_db)
        except DenseIntegrityError:
            pass
        trace["drive"]["decoded_drive_db"] = [0.0] * 256
        return fallback("unchanged", "zero_drive")

    encoded_drive = encode_requested_drive(requested)
    if encoded_drive is None:
        return fallback("fallback", "drive_encoding_error")
    decoded_drive = encoded_drive["decoded_db"]
    trace["drive"]["decoded_drive_db"] = _jsonable(decoded_drive)
    trace["drive"]["quantization"] = {
        "rms_db_vs_request": encoded_drive["check"]["bins"]["rms_db_vs_request"],
        "max_request_decode_error_db": encoded_drive["max_request_decode_error_db"],
        "stock_bins_zero": True,
    }
    if all(abs(float(v)) == 0.0 for v in decoded_drive):
        return fallback("unchanged", "zero_drive")

    try:
        prediction: DensePrediction = dp.predict_flat(settings, decoded_drive, calibration)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: invalid flat prediction input/output: {exc}") from exc
    trace["prediction"] = _jsonable(prediction)
    trace["support"] = {
        "checks": _jsonable(prediction.support_checks),
        "first_failing_coordinate": prediction.first_failing_coordinate,
        "tolerance_db": SUPPORT_TOLERANCE_DB,
    }
    trace["flat_change"] = (_jsonable(prediction.flat_change_db)
                            if prediction.usable else None)
    if not prediction.usable:
        return fallback("fallback", prediction.reason)

    # ---- recompose candidate record and encode/decode it ---------------------
    try:
        curve, flat, offset, shelf = compose_candidate_record(
            rendered.p_nam, base_flat, prediction.flat_change_db,
            table, settings.cell)
    except DenseIntegrityError as exc:
        raise Refusal(f"dense drive: candidate composition failed: {exc}") from exc
    candidate_protection = protection_info(curve)
    trace["protection"]["candidate"] = candidate_protection
    if candidate_protection["cut_db"]:
        return fallback("fallback", "candidate_protection_required")
    if (candidate_protection["max_non_dc_db"] is not None
            and candidate_protection["max_non_dc_db"] > RECORD_CEILING_DB):
        return fallback("fallback", "candidate_record_range_exceeded")
    encoded_record = encode_record_bank(curve)
    if encoded_record is None:
        return fallback("fallback", "candidate_record_encoding_error")
    candidate_protection["decoded"] = encoded_record["protection"]
    if not encoded_record["protection"]["safe"]:
        return fallback("fallback", "decoded_record_protection_failure")

    expected_banks = {
        0x11: encoded_drive["block"],
        0x21: encoded_record["block"],
        0x31: banks[0x31],
        0x41: banks[0x41],
    }
    expected_params = {int(unit): list(values) for unit, values in params.items()}
    readback = {
        "params": expected_params,
        "banks": expected_banks,
        "bank_sha256": _bank_digests(expected_banks),
        "stock_banks": {0x31: banks[0x31], 0x41: banks[0x41]},
        "gain": int(_param(params, 1280, 4)),
        "gate": SHIPPED_GATE_PLAYBACK,
        "ds": int(_param(params, 1152, 5)),
        "definition": int(_param(params, 1280, 6)),
        "amp_volume": int(_param(params, 1280, 3)),
        "rig_volume": int(_param(params, 513, 0)),
        "decoded_drive": tuple(decoded_drive),
        "requested_drive": tuple(float(v) for v in requested),
        "candidate_record": list(curve),
        "decoded_record": tuple(encoded_record["decoded_db"]),
        "flat": list(flat),
        "level_offset_db": offset,
        "shelf_db": shelf,
    }
    trace["banks"]["after"] = readback["bank_sha256"]
    trace["banks"]["unchanged"] = {
        "0x31": expected_banks[0x31] == banks[0x31],
        "0x41": expected_banks[0x41] == banks[0x41],
        "params": ("unchanged" if expected_params == {int(k): list(v) for k, v in params.items()} else False),
    }

    drive_entry = {
        "id": "dense_drive_v1",
        "description": "dense 40-bin measured drive (requested vector for 0x11)",
        "bins_db": [float(v) for v in requested],
        "asset_sha256": calibration.asset_sha256,
        "protocol_sha256": PROTOCOL_SHA256,
        "decoded_drive_db": [float(v) for v in decoded_drive],
    }
    drive_prov = {
        "id": "dense_drive_v1",
        "stage": "0x11",
        "description": drive_entry["description"],
        "bins_db_min_max": [round(min(requested[1:]), 3), round(max(requested[1:]), 3)],
        "requested_bins_db_sha256": hashlib.sha256(
            ",".join(f"{float(v):.12g}" for v in requested).encode()).hexdigest(),
        "decoded_bins_db_sha256": hashlib.sha256(
            ",".join(f"{float(v):.12g}" for v in decoded_drive).encode()).hexdigest(),
        "asset_sha256": calibration.asset_sha256,
        "asset_version": calibration.asset_version,
        "protocol_sha256": PROTOCOL_SHA256,
        "taper": _jsonable(drive.taper_provenance),
        "stage_note": "dense correction writes 0x11 and 0x21 only; 0x31/0x41 stay the C80 asset",
    }

    # ---- normal private candidate preview: build, verify, compare readback ---
    try:
        with tempfile.TemporaryDirectory(dir=work_dir, prefix="dense-candidate-") as td:
            candidate_path = Path(td) / "candidate.krig"
            try:
                candidate_report = build_rig_fn(
                    curve, table, container, candidate_path, cab_row=cab_row,
                    drive=drive_entry, gain_override=attempt.gain_override,
                    gate=gate_value, rig_volume=rig_volume)
                verify_fn(candidate_path, curve, table, candidate_report,
                          cab_row=cab_row, drive=drive_entry)
                candidate_verification = verify_candidate(candidate_path, readback)
                candidate_preview_sha = _sha256_file(candidate_path)
            except (Refusal, br.BuildError, OSError, KrigParseError, ValueError) as exc:
                if isinstance(exc, Refusal):
                    raise
                raise Refusal(f"dense drive: candidate preview failed: {exc}") from exc
    except OSError as exc:
        raise Refusal(f"dense drive: cannot create private candidate preview: {exc}") from exc
    trace["verification"]["candidate_preview"] = {
        "sha256": candidate_preview_sha,
        **candidate_verification,
    }
    trace["verification"]["checks"] = {
        "stock_record_reproduced": True,
        "stock_settings": True,
        "neutral_before_measurement": True,
        "prediction_from_decoded_drive": True,
        "only_drive_and_record_change": True,
        "protected_banks_unchanged": True,
        "parameters_unchanged": True,
        "candidate_readback": True,
    }
    trace.update(status="applied", reason=None)

    try:
        fit = record_ops.fit_record_range(
            curve, ceiling_db=RECORD_CEILING_DB,
            param_units=table["param_units"], units_per_db=AMP_UNITS_PER_DB, strict=False)
        candidate_offset = fit.as_dict()
        candidate_offset["volume_applied"] = fit.volume_applied
        candidate_offset["volume_saturated"] = fit.volume_saturated
    except record_ops.RecordError:
        candidate_offset = {"applied": False, "shift_db": 0.0, "volume_units": 0}
    new_attempt = replace(
        attempt,
        record=list(curve),
        table=copy.deepcopy(table),
        record_offset=candidate_offset,
        drive_entry=drive_entry,
    )
    replacement = replace(
        stock,
        attempt=new_attempt,
        dense_correction=_jsonable(trace),
        dense_readback=readback,
        drive_entry=drive_entry,
        drive_prov=drive_prov,
    )
    return DenseDecision(
        original=stock,
        replacement=replacement,
        trace=_jsonable(trace),
        expected_readback=readback,
    )


__all__ = [
    "PROTOCOL_SHA256", "PROBE_SHA256", "ASSET_FILENAME", "REPORT_SCHEMA",
    "APPROVED_ASSET_SHA256", "SHIPPED_GATE_PLAYBACK", "REASON_CODES",
    "DenseEligibility", "check_eligibility", "normalized_settings_fingerprint",
    "settings_from_preview", "winning_offsets", "compose_candidate_record",
    "protection_info", "encode_requested_drive", "encode_record_bank",
    "verify_candidate", "calibration_path", "protected_asset_paths",
    "load_calibration_asset", "validate_asset_protocol", "apply",
]
