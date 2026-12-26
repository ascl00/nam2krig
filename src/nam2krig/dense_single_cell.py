#!/usr/bin/env python3
"""Opt-in renderer-free single-cell integration (Task 89E).

This module implements the strictly opt-in ``--single-cell`` path requested by
the 89E brief.  It is **not** the default conversion and changes no existing
default, asset, v1 loader or CLI option.  The revised v2 asset
``char/dense_drive_v2.json`` (revised 89G3 v5 schema: 89D metadata + tightened
support + render-free deep-cut correction family with dev-only E8000 tilt
recalibration) is loaded with its pinned
canonical digest exactly as designed.  The reviewer
approved the asset on 2026-12-25 after 89F end-to-end validation and blind
listening; Direct remains an explicit fallback.  Every report for this path
records that approval state; using it requires the explicit ``--single-cell``
flag.  No default promotion or release change is implied.

The single-cell candidate is built independently from source measurements and
the confirmed automatic route (C80 cab-in or Direct cab-out): forty dense NAM
knees from :func:`nam2krig.dense_measurement.measure_dense_knees` (content-cached),
A's :mod:`nam2krig.dense_selector` over the v2 route selection grid, the v2
knee/base/coefficient evaluator, the shipping 0x11/0x21 codecs and the clean
parent controls at the frozen Gain/DS law.  It never starts from an already
corrected bank, never runs a second Gain selection, volume trim, headroom cut
or research-only cap/rescue/watch, and falls back to the original stock
conversion (including eligible v1 dense behaviour) whenever the single-cell
candidate is unsupported.  Malformed/corrupt asset or measurement failures are
explicit refusals and publish nothing.

Unsupported requests keep the exact stock selected object unchanged.  Only the
drive bank ``0x11``, the record bank ``0x21`` and the clean-parent controls
(linked Gain, DS, Definition, gate, volumes, route controls, unit 1408:0) may
change; both cabinet banks ``0x31``/``0x41`` and all metadata remain the route
pin (C80 asset verbatim or the Direct flat/zero banks).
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
from . import calibration
from . import dense_correction as dc
from . import dense_measurement
from . import dense_retries as dr
from . import dense_prediction as dp
from . import dense_selector as ds
from . import dense_asset_v2 as v2
from . import dense_experimental as dx
from . import record as record_ops
from .dense_types import (
    BIN_COUNT,
    C80_SHA256,
    DI_SHA256,
    KNEE_COUNT,
    TABLE_SHA256,
    DenseCalibrationError,
    DenseIntegrityError,
    DenseMeasurement,
    KneePoint,
    NeutralPrediction,
    GainBracket,
)
from .errors import Refusal
from .krig_events import KrigParseError, parse_krig_events
from .request import DEFAULT_DI, DEFAULT_PROBE, ROOT, SHIPPED_TABLE

ASSET_FILENAME = v2.ASSET_FILENAME
REPORT_SCHEMA = "nam2krig.single_cell.report/1"
#: Pinned canonical digest from the revised 89D export.
APPROVED_ASSET_SHA256 = v2.APPROVED_ASSET_SHA256
APPROVAL_STATUS = "approved_by_reviewer_2026-12-25"
APPROVAL_NOTE = (
    "Revised 89D v2 asset approved by reviewer 2026-12-25 after 89F end-to-end "
    "validation and blind listening; used only through the explicit opt-in "
    "--single-cell path; Direct remains an explicit fallback; no default "
    "promotion or release change is implied"
)

PROTOCOL_SHA256 = v2.PROTOCOL_SHA256
PROBE_SHA256 = dc.PROBE_SHA256
SHIPPED_GATE_PLAYBACK = dc.SHIPPED_GATE_PLAYBACK
EXPECTED_DS_RUNG = int(calibration.DEFAULT_DS)
DEFAULT_CAB_MODE = "auto"
DEFAULT_DRIVE = calibration.DRIVE_FLAT

FIXED_DEFINITION = v2.FIXED_DEFINITION
FIXED_AMP_VOLUME = v2.FIXED_AMP_VOLUME
FIXED_RIG_VOLUME = v2.FIXED_RIG_VOLUME
UNIT_1408_0_EXPECTED = v2.UNIT_1408_0_EXPECTED
CLEAN_OFFSETS = (0.0, 0.0)
PROTECTION_PEAK_LIMIT_DB = dc.PROTECTION_PEAK_LIMIT_DB
RECORD_CEILING_DB = dc.RECORD_CEILING_DB
AMP_UNITS_PER_DB = dc.AMP_UNITS_PER_DB
ROUTE_CONTROLS = {"C80": [1, 1, 1], "Direct": [1, 1, 0]}

#: Stable reason codes for the single-cell trace.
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
    "route_not_confirmed_automatic": "automatic route (C80 cab-in or Direct cab-out) not confirmed",
    "auto_cab_missing_asset": "automatic cab-in had no compiled/available C80 asset",
    "auto_cab_not_on": "automatic cabinet decision was not measured cab-in with C80 on",
    "direct_route_not_confirmed": "automatic cabinet decision was not measured Direct cab-out",
    "cab_route_mismatch": "cabinet capture and effective build route disagree",
    "c80_asset_digest_mismatch": "cabinet asset bytes do not match the shipped C80 digest",
    "fallback_or_retry": "winner came from a retry/fallback or hot-clean alternative",
    "not_ordinary_compression": "winner is not the ordinary automatic compression path",
    "non_flat_drive": "stock winner already carries a non-flat drive bank",
    "range_fit_applied": "automatic record range fit was active",
    "headroom_exception": "direct-headroom correction was applied",
    "source_measurements_missing": "target source spectrum unavailable",
    "route_delta_fallback": "v2 asset marks this route's coefficient policy as fallback",
    "route_not_supported": "route not present in the v2 asset",
    "incomplete_or_invalid_source_knees": "fewer than 40 valid source knees",
    "drive_encoding_error": "requested drive does not encode/quantise in 0x11",
    "candidate_protection_required": "candidate record needs a protection cut or exceeds +42 dB",
    "candidate_record_range_exceeded": "candidate record exceeds the +42 dB ceiling",
    "candidate_record_encoding_error": "candidate record is not representable in 0x21",
    "decoded_record_protection_failure": "decoded candidate record fails protection checks",
    "unexpected_clean_offsets": "clean offsets are not the frozen (0, 0)",
    "record_composition_failed": "candidate record composition failed",
    "invalid_composition_table": "composition table lacks the clean cell",
    "effective_gain_above_asset_maximum": "effective Gain above the v2 delivery maximum",
    "effective_gain_below_path_support": "effective Gain below the path support",
    "effective_gain_above_path_support": "effective Gain above the path support",
    "path_hole_between_knots": "path knot hole between bracketing knots",
    "ds_saturation_not_supported": "DS saturation not supported by delivery",
    "law_domain_unvalidated": "effective Gain outside the validated law domain",
    "support_coordinate_below_min": "decoded drive coordinate below support",
    "support_coordinate_above_max": "decoded drive coordinate above support",
    "support_first_difference_exceeded": "decoded drive first difference exceeds support",
    "support_l2_exceeded": "decoded drive L2 norm exceeds support",
}


class SingleCellIntegrityError(DenseIntegrityError):
    """Malformed shape or internal contract failure in the single-cell path."""


# --------------------------------------------------------------------------- asset paths
def _packaged_asset_path() -> Path:
    return Path(__file__).parent / "drive_data" / ASSET_FILENAME


def _checkout_asset_path() -> Path:
    return Path(__file__).resolve().parents[2] / "char" / ASSET_FILENAME


def calibration_path() -> Path:
    """Installed wheel resource when present, else the checkout ``char/`` path."""
    packaged = _packaged_asset_path()
    return packaged if packaged.is_file() else _checkout_asset_path()


def protected_asset_paths() -> tuple[Path, ...]:
    """Both possible v2 asset locations, for output-collision protection."""
    seen: list[Path] = []
    for path in (calibration_path(), _packaged_asset_path(), _checkout_asset_path()):
        if path not in seen:
            seen.append(path)
    return tuple(seen)


def load_calibration_asset(path: str | Path | None = None,
                           expected_sha256: str | None = None) -> v2.DenseCalibrationV2:
    """Load/hash/schema-validate the pinned v2 asset (explicit failure on corruption)."""
    asset_path = Path(calibration_path() if path is None else path)
    if not asset_path.is_file():
        raise DenseCalibrationError(f"single-cell calibration asset not found: {asset_path}")
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or len(expected) != 64:
        raise DenseCalibrationError(
            "single-cell calibration asset is not pinned (no sha256 digest)")
    try:
        calibration = v2.load_dense_v2(asset_path, expected)
    except (v2.DenseAssetV2Error, OSError) as exc:
        raise DenseCalibrationError(f"single-cell calibration: {exc}") from exc
    return calibration


def _validate_v2_calibration(calibration: object) -> v2.DenseCalibrationV2:
    if not isinstance(calibration, v2.DenseCalibrationV2):
        try:
            calibration = v2.validate_dense_v2(calibration)
        except v2.DenseAssetV2Error as exc:
            raise DenseCalibrationError(f"single-cell calibration: {exc}") from exc
    return calibration


# --------------------------------------------------------------------------- small helpers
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
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    return str(value)


def _sha256_file(path: Any) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except (OSError, TypeError, ValueError):
        return None


def _sha256_curve(values: Any) -> str:
    return hashlib.sha256(
        ",".join(f"{float(v):.12g}" for v in values).encode()).hexdigest()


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


def _param(params: Any, unit: int, index: int) -> int | None:
    if not isinstance(params, dict):
        return None
    values = params.get(unit)
    if values is None:
        values = params.get(str(unit))
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        return None
    if index >= len(values):
        return None
    value = values[index]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


def _bank_digests(banks: dict[int, bytes]) -> dict[str, str]:
    return {f"0x{bank:02x}": hashlib.sha256(data).hexdigest()
            for bank, data in sorted(banks.items())}


# --------------------------------------------------------------------------- eligibility
@dataclass(frozen=True, kw_only=True)
class SingleCellEligibility:
    eligible: bool
    reason: str | None
    reasons: tuple[str, ...]
    route: str | None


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


def _route_check(req: Any, loaded: Any, stock: Any,
                 attempt: Any) -> tuple[str | None, list[str]]:
    loaded_req = getattr(loaded, "req", req)
    cab = getattr(loaded, "cab_decision", None)
    codes = set(getattr(cab, "codes", ()) or ())
    req_cab = getattr(req, "cab", None)
    req_preset = getattr(req, "cab_preset", None)
    loaded_cab = getattr(loaded_req, "cab", None)
    loaded_preset = getattr(loaded_req, "cab_preset", None)
    stock_cab = getattr(stock, "cab_row", None)
    attempt_cab = getattr(attempt, "cab_row", None)
    if req_cab != DEFAULT_CAB_MODE or req_preset is not None:
        return None, ["manual_cabinet"]
    if cab is None or getattr(cab, "requested", None) != "auto" \
            or bool(getattr(cab, "explicit", False)):
        return None, ["route_not_confirmed_automatic"]
    effective = getattr(cab, "effective", None)
    if effective == "on":
        reasons: list[str] = []
        if "no-preset-fallback" in codes:
            reasons.append("auto_cab_missing_asset")
        if not (getattr(cab, "measured", False)
                and getattr(cab, "measured_class", None) == "cab_in"
                and "measured-cab-in" in codes and "auto-preset" in codes
                and "gear-type-override" not in codes
                and "classification-unavailable" not in codes
                and getattr(cab, "asset", None) is not None):
            reasons.append("auto_cab_not_on")
        cab_asset = _resolved(getattr(cab, "asset", None))
        if (loaded_cab != "on" or loaded_preset is None
                or getattr(loaded, "cab_row", None) is None
                or stock_cab is None or attempt_cab is None or cab_asset is None
                or cab_asset != _resolved(_asset_file(stock_cab))):
            reasons.append("cab_route_mismatch")
        asset = (stock_cab or {}).get("asset") or {}
        asset_file = _asset_file(stock_cab)
        if (asset.get("sha256") != C80_SHA256
                or asset_file is None or _sha256_file(asset_file) != C80_SHA256):
            reasons.append("c80_asset_digest_mismatch")
        return "C80", reasons
    if effective == "off":
        reasons = []
        if "no-preset-fallback" in codes:
            reasons.append("auto_cab_missing_asset")
        if not (getattr(cab, "measured", False)
                and getattr(cab, "measured_class", None) == "cab_out"
                and "measured-cab-out" in codes
                and "classification-unavailable" not in codes
                and "supplied-record" not in codes
                and getattr(cab, "asset", None) is None):
            reasons.append("direct_route_not_confirmed")
        if (loaded_cab != "off" or loaded_preset is not None
                or getattr(loaded, "cab_row", None) is not None
                or stock_cab is not None or attempt_cab is not None):
            reasons.append("cab_route_mismatch")
        return "Direct", reasons
    return None, ["route_not_confirmed_automatic"]


def check_eligibility(req: Any, loaded: Any, stock: Any) -> SingleCellEligibility:
    """Pure eligibility predicate for the opt-in single-cell path.

    Mirrors the v1 dense eligibility guards and additionally confirms the
    automatic C80 or Direct route.  No asset, measurement, temporary file or
    output is touched.  Hard CLI conflicts are rejected earlier in
    :func:`validate_request`; this predicate protects programmatic callers and
    documents every fallback in priority order.
    """
    reasons: list[str] = []

    def fail(code: str) -> None:
        if code not in reasons:
            reasons.append(code)

    attempt = getattr(stock, "attempt", None)
    loaded_req = getattr(loaded, "req", req)
    yes = lambda value: bool(value)  # noqa: E731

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
    if getattr(req, "container", None) is not None \
            or not yes(getattr(loaded, "container_generated", False)):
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
    if (getattr(req, "ds", None) != EXPECTED_DS_RUNG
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
    if getattr(req, "cab", None) != DEFAULT_CAB_MODE \
            or getattr(req, "cab_preset", None) is not None:
        fail("manual_cabinet")

    route, route_reasons = _route_check(req, loaded, stock, attempt)
    for code in route_reasons:
        fail(code)

    if not _selection_is_ordinary(stock):
        fail("fallback_or_retry")
    gain_prov = getattr(attempt, "gain_prov", None) or {}
    gdec = getattr(attempt, "gain_decision", None)
    table = getattr(attempt, "table", None) or {}
    if (getattr(stock, "gain_mode", None) != "compression"
            or getattr(attempt, "gain_mode", None) != "compression"
            or gain_prov.get("mode") != "compression"
            or (gdec is not None and getattr(gdec, "effective", None) != "compression")
            or table.get("ds") != EXPECTED_DS_RUNG):
        fail("not_ordinary_compression")
    if (getattr(stock, "drive_entry", None) is not None
            or getattr(attempt, "drive_entry", None) is not None
            or getattr(req, "drive", DEFAULT_DRIVE) != DEFAULT_DRIVE):
        fail("non_flat_drive")
    if (getattr(attempt, "record_offset", None) or {}).get("applied"):
        fail("range_fit_applied")
    headroom = getattr(stock, "headroom", None)
    if headroom is not None and yes(getattr(headroom, "applied", False)):
        fail("headroom_exception")
    # loaded.req is the resolved request; keep its heavy fields consistent too.
    if loaded_req is not req and getattr(loaded_req, "single_cell", None) is not None:
        pass

    return SingleCellEligibility(
        eligible=not reasons,
        reason=reasons[0] if reasons else None,
        reasons=tuple(reasons),
        route=route,
    )


# --------------------------------------------------------------------------- request validation
def validate_request(req: Any) -> None:
    """Reject conflicting explicit options for ``--single-cell`` (no silent override).

    Called from :func:`nam2krig.converter.load_inputs` before any output or
    report can be written.  Manual operating-point, cabinet/route, drive,
    record and explicit dense/correction flags are hard refusals with useful
    messages.  Unsupported *inputs* (non-shipped table/DI/probe, asset root,
    rates, forced runs, custom containers) are documented eligibility fallbacks
    handled in :func:`check_eligibility`.
    """
    if not getattr(req, "single_cell", False):
        return
    if getattr(req, "dense_drive", None) is not None:
        raise Refusal(
            "--single-cell conflicts with explicit --dense-drive/--no-dense-drive; "
            "choose one drive path")
    if getattr(req, "drive_correction", False):
        raise Refusal("--single-cell conflicts with --drive-correction")
    if getattr(req, "drive", DEFAULT_DRIVE) != DEFAULT_DRIVE:
        raise Refusal(
            f"--single-cell conflicts with --drive {getattr(req, 'drive', None)!r}; "
            "the single-cell path writes its own 0x11 drive")
    if getattr(req, "record_json", None) is not None:
        raise Refusal("--single-cell conflicts with --record-json")
    if getattr(req, "record_eq_json", None) is not None:
        raise Refusal("--single-cell conflicts with --record-eq-json")
    if getattr(req, "record_fit", False):
        raise Refusal("--single-cell conflicts with --record-fit")
    if getattr(req, "cab", DEFAULT_CAB_MODE) != DEFAULT_CAB_MODE \
            or getattr(req, "cab_preset", None) is not None:
        raise Refusal(
            "--single-cell requires automatic route selection (--cab auto without "
            "--cab-preset); the route is confirmed from the source's measured class")
    if (getattr(req, "fixed_gain", None) is not None
            or getattr(req, "gain", "auto") != "auto"
            or getattr(req, "cell", "auto") != "auto"
            or getattr(req, "ds", EXPECTED_DS_RUNG) != EXPECTED_DS_RUNG
            or getattr(req, "clean_ds", None) is not None):
        raise Refusal(
            "--single-cell selects its own operating point (effective Gain, written "
            "Gain, DS, clean parent); conflicts with --fixed-gain/--gain/--cell/--ds/"
            "--clean-ds")
    if (float(getattr(req, "h3_offset_db", 0.0) or 0.0) != 0.0
            or float(getattr(req, "volume_db", 0.0) or 0.0) != 0.0
            or getattr(req, "gate", None) is not None):
        raise Refusal(
            "--single-cell uses fixed clean-parent controls; conflicts with "
            "--h3-offset-db/--volume-db/--gate")
    if (not bool(getattr(req, "hot_clean", True))
            or float(getattr(req, "hot_clean_cut", 0.7)) != 0.7):
        raise Refusal("--single-cell conflicts with --no-hot-clean/--hot-clean-cut")
    if getattr(req, "container", None) is not None:
        raise Refusal(
            "--single-cell builds its own clean parent from the shipped table and "
            "container; conflicts with --container")


# --------------------------------------------------------------------------- v2 adapters
def _neutral_grid_from_asset(calibration: v2.DenseCalibrationV2,
                             route: str) -> ds.NeutralGrid:
    grid = calibration.routes[route].selection_grid
    knots: list[ds.NeutralKnot] = []
    for knot in grid.knots:
        values = tuple(knot.values_dbfs)
        complete = bool(knot.complete and len(values) == KNEE_COUNT
                        and all(v is not None and math.isfinite(float(v)) for v in values))
        reason = None
        if not complete and knot.missing_bins:
            reason = "missing_neutral_knee_bin_" + "_".join(str(k) for k in knot.missing_bins)
        knots.append(ds.NeutralKnot(
            gain=int(knot.gain), values=values,
            status="ok" if complete else "incomplete", reason=reason))
    return ds.NeutralGrid(route=route, ds=int(grid.ds),
                          definition=int(grid.definition),
                          grid_version=grid.grid_version, knots=tuple(knots))


def _source_knees_from_measurement(measurement: DenseMeasurement) -> list[ds.SourceKnee]:
    out: list[ds.SourceKnee] = []
    for point in measurement.points:
        ok = (point.status in ("ok", "valid")
              and point.knee_dbfs is not None
              and isinstance(point.knee_dbfs, (int, float))
              and not isinstance(point.knee_dbfs, bool)
              and math.isfinite(float(point.knee_dbfs)))
        out.append(ds.SourceKnee(
            k=int(point.k), hz=float(point.hz), status=str(point.status),
            knee_dbfs=None if point.knee_dbfs is None else float(point.knee_dbfs),
            valid=bool(ok), reason=point.reason))
    return out


def _neutral_prediction_from_v2(calibration: v2.DenseCalibrationV2, route: str,
                                E: int, knees: tuple[float, ...]) -> NeutralPrediction:
    return NeutralPrediction(
        status="supported", reason=None, reasons=(), usable=True,
        cell=route, gain=int(E),
        bracket=GainBracket(low_gain=int(E), high_gain=int(E), weight=0.0,
                            exact_gain=True),
        neutral_knees_dbfs=tuple(float(v) for v in knees),
        first_failing_coordinate=None, used_knot_gains=(int(E),),
        settings_fingerprint=None, asset_sha256=calibration.asset_sha256,
        asset_version=calibration.asset_version, schema=calibration.schema)


def _validate_measurement(measurement: Any, expected_source_sha: str | None) -> DenseMeasurement:
    if not isinstance(measurement, DenseMeasurement):
        raise DenseIntegrityError("measurement must be a DenseMeasurement record")
    if measurement.protocol_digest != PROTOCOL_SHA256:
        raise DenseIntegrityError(
            "measurement protocol digest does not match the frozen protocol")
    if len(measurement.points) != 40:
        raise DenseIntegrityError("measurement must contain exactly 40 points")
    if expected_source_sha and measurement.source_digest \
            and measurement.source_digest.lower() != expected_source_sha.lower():
        raise DenseIntegrityError(
            "measurement source digest does not match the NAM model bytes")
    return measurement


def _measurement_trace(measurement: DenseMeasurement) -> dict[str, Any]:
    points = []
    for point in measurement.points:
        if not isinstance(point, KneePoint):
            raise DenseIntegrityError("measurement points must be KneePoint records")
        points.append({
            "k": int(point.k), "hz": float(point.hz), "status": point.status,
            "knee_dbfs": None if point.knee_dbfs is None else float(point.knee_dbfs),
            "reason": point.reason, "quality_flags": list(point.quality_flags),
            "stimulus_digest": point.stimulus_digest,
        })
    return {
        "protocol_digest": measurement.protocol_digest,
        "source_digest": measurement.source_digest,
        "core_digest": measurement.core_digest,
        "points": points,
    }


def _invalid_points(measurement: DenseMeasurement) -> list[dict[str, Any]]:
    return [{"k": int(p.k), "status": p.status, "reason": p.reason,
             "knee_dbfs": None if p.knee_dbfs is None else float(p.knee_dbfs)}
            for p in measurement.points
            if not (p.status in ("ok", "valid") and p.knee_dbfs is not None)]


def _clean_parent(table: Any, route: str) -> tuple[dict[str, list[int]], dict[str, int], dict[str, Any]]:
    """Build clean-parent parameter rows and cabinet controls for one route."""
    clean = table.get("clean_cell") if isinstance(table, dict) else None
    if not isinstance(clean, dict):
        raise Refusal("single-cell: shipped calibration has no clean_cell block")
    raw_units = clean.get("param_units")
    if not isinstance(raw_units, dict):
        raise Refusal("single-cell: clean_cell has no param_units")
    units: dict[str, list[int]] = {}
    for unit, values in raw_units.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
            raise Refusal(f"single-cell: clean_cell unit {unit} is not a sequence")
        row = []
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, int):
                raise Refusal(f"single-cell: clean_cell {unit}:{index} is not an integer")
            row.append(int(value))
        units[str(unit)] = row
    # Explicit clean-parent controls (also validated by the final readback).
    if "1280" not in units or len(units["1280"]) <= 14:
        raise Refusal("single-cell: clean_cell lacks linked Gain/Definition controls")
    if "1152" not in units or len(units["1152"]) <= 5:
        raise Refusal("single-cell: clean_cell lacks gate/DS controls")
    if "1408" not in units or len(units["1408"]) < 1:
        raise Refusal("single-cell: clean_cell lacks unit 1408")
    if units["1280"][3] != FIXED_AMP_VOLUME:
        raise Refusal("single-cell: clean_cell Amp Volume is not the frozen 7160")
    if units["1280"][6] != FIXED_DEFINITION or units["1280"][14] != FIXED_DEFINITION:
        raise Refusal("single-cell: clean_cell Definition is not the frozen 8192")
    if units["1408"][0] != UNIT_1408_0_EXPECTED:
        raise Refusal("single-cell: clean_cell unit 1408:0 is not the frozen 1")
    if "513" not in units:
        units["513"] = [FIXED_RIG_VOLUME]
    elif not units["513"] or units["513"][0] != FIXED_RIG_VOLUME:
        units["513"][0] = FIXED_RIG_VOLUME
    raw_cab = clean.get("cabinet") or {}
    if not isinstance(raw_cab, dict):
        raise Refusal("single-cell: clean_cell cabinet is not a mapping")
    cabinet = {str(k): int(v) for k, v in raw_cab.items()}
    cabinet["1536:0"] = int(ROUTE_CONTROLS[route][0])
    cabinet["1536:1"] = int(ROUTE_CONTROLS[route][1])
    cabinet["1536:2"] = int(ROUTE_CONTROLS[route][2])
    off = (float(clean.get("level_offset_db", 0.0)), float(clean.get("shelf_db", 0.0)))
    if off != CLEAN_OFFSETS:
        raise Refusal(
            "single-cell: clean offsets are not the frozen (0, 0); "
            f"got {off}")
    return units, cabinet, clean


def _apply_law_controls(units: dict[str, list[int]], cabinet: dict[str, int],
                        *, route: str, E: int, ds_value: int, written_gain: int,
                        gate: int) -> None:
    if route not in ROUTE_CONTROLS:
        raise Refusal(f"single-cell: unsupported route {route!r}")
    units["1280"][4] = int(written_gain)
    units["1280"][13] = int(written_gain)
    units["1280"][3] = FIXED_AMP_VOLUME
    units["1280"][6] = FIXED_DEFINITION
    units["1280"][14] = FIXED_DEFINITION
    units["1152"][3] = int(gate)
    units["1152"][5] = int(ds_value)
    units["1408"][0] = UNIT_1408_0_EXPECTED
    units["513"][0] = FIXED_RIG_VOLUME
    cabinet["1536:0"] = int(ROUTE_CONTROLS[route][0])
    cabinet["1536:1"] = int(ROUTE_CONTROLS[route][1])
    cabinet["1536:2"] = int(ROUTE_CONTROLS[route][2])


def _expected_explicit_params(table: dict, cab_row: dict | None, gain_override: int | None,
                              gate: int | None, rig_volume: int | None,
                              companion_flat: bool = False) -> dict[tuple[int, int], int]:
    expected: dict[tuple[int, int], int] = {}
    for unit, values in (table.get("param_units") or {}).items():
        for index, value in enumerate(values):
            expected[(int(unit), index)] = int(value)
    for key, value in ((cab_row or {}).get("cabinet") or {}).items():
        unit, index = key.split(":")
        expected[(int(unit), int(index))] = int(value)
    for key, value in (table.get("cabinet") or {}).items():
        unit, index = key.split(":")
        expected[(int(unit), int(index))] = int(value)
    if cab_row is not None:
        for key, value in calibration.CAB_ON_PARAMS.items():
            unit, index = key.split(":")
            expected[(int(unit), int(index))] = int(value)
    if gain_override is not None:
        expected[(1280, 4)] = int(gain_override)
        expected[(1280, 13)] = int(gain_override)
    if gate is not None:
        expected[(1152, 3)] = int(gate)
    if rig_volume is not None:
        expected[(513, 0)] = int(rig_volume)
    return expected


def _check_expected_params(params: dict[int, list[int]],
                           expected: dict[tuple[int, int], int]) -> None:
    for (unit, index), want in sorted(expected.items()):
        got = _param(params, unit, index)
        if got != want:
            raise Refusal(
                f"single cell: candidate parameter read-back mismatch at "
                f"{unit}:{index}: got {got!r}, expected {want}")


# --------------------------------------------------------------------------- readback verification
def verify_single_cell_candidate(path: str | Path, readback: dict[str, Any]) -> dict[str, Any]:
    """Verify the final (or preview) candidate's full readback before publish.

    Checks every linked control, route control, law value and all four banks,
    plus the route-pinned invariant fingerprint/cab digests via the existing
    operating-settings validator.  Any mismatch raises ``Refusal``.
    """
    try:
        params, banks = parse_krig_events(path)
    except (KrigParseError, OSError) as exc:
        raise Refusal(f"single cell: candidate read-back failed: {exc}") from exc
    if not isinstance(readback, dict):
        raise Refusal("single cell: missing candidate read-back expectation")
    expected_params = readback.get("params")
    if not isinstance(expected_params, dict) or params != expected_params:
        raise Refusal("single cell: parameter read-back mismatch")
    expected_banks = readback.get("banks")
    if not isinstance(expected_banks, dict) or set(expected_banks) != {0x11, 0x21, 0x31, 0x41}:
        raise Refusal("single cell: expected bank read-back set is incomplete")
    for bank in (0x11, 0x21, 0x31, 0x41):
        if banks.get(bank) != expected_banks.get(bank):
            raise Refusal(f"single cell: bank 0x{bank:02x} read-back mismatch")
    route = readback.get("route")
    if route not in ROUTE_CONTROLS:
        raise Refusal("single cell: read-back route missing/unsupported")
    E = readback.get("effective_gain")
    if isinstance(E, bool) or not isinstance(E, int):
        raise Refusal("single cell: read-back effective Gain missing")
    law = ds.effective_law(E)
    if not law.within_validated_domain or law.ds_saturated:
        raise Refusal("single cell: read-back effective Gain outside the delivery law")
    gain4 = _param(params, 1280, 4)
    gain13 = _param(params, 1280, 13)
    if gain4 != gain13:
        raise Refusal("single cell: linked Gain read-back mismatch")
    if gain4 != law.written_gain or gain4 != readback.get("gain"):
        raise Refusal("single cell: Gain read-back mismatch")
    ds_val = _param(params, 1152, 5)
    if ds_val != law.ds or ds_val != readback.get("ds"):
        raise Refusal("single cell: DS read-back mismatch")
    def6 = _param(params, 1280, 6)
    def14 = _param(params, 1280, 14)
    if def6 != FIXED_DEFINITION or def14 != FIXED_DEFINITION \
            or def6 != readback.get("definition"):
        raise Refusal("single cell: Definition read-back mismatch")
    gate = _param(params, 1152, 3)
    if gate != SHIPPED_GATE_PLAYBACK or gate != readback.get("gate"):
        raise Refusal("single cell: gate read-back mismatch")
    amp_volume = _param(params, 1280, 3)
    if amp_volume != FIXED_AMP_VOLUME or amp_volume != readback.get("amp_volume"):
        raise Refusal("single cell: Amp Volume read-back mismatch")
    rig_volume = _param(params, 513, 0)
    if rig_volume != FIXED_RIG_VOLUME or rig_volume != readback.get("rig_volume"):
        raise Refusal("single cell: Rig Volume read-back mismatch")
    route_vals = [_param(params, 1536, i) for i in range(3)]
    if route_vals != ROUTE_CONTROLS[route] or route_vals != readback.get("route_controls"):
        raise Refusal("single cell: route control read-back mismatch")
    unit_1408 = _param(params, 1408, 0)
    if unit_1408 != UNIT_1408_0_EXPECTED or unit_1408 != readback.get("unit_1408_0"):
        raise Refusal("single cell: unit 1408:0 read-back mismatch")
    if banks.get(0x31) != readback["stock_banks"].get(0x31) \
            or banks.get(0x41) != readback["stock_banks"].get(0x41):
        raise Refusal("single cell: protected cabinet bank changed")
    try:
        drive_linear, _ = dc._decode_linear_words(banks[0x11], 0x11)
        drive_db = dc._linear_to_db(drive_linear)
        record_linear, _ = dc._decode_linear_words(banks[0x21], 0x21)
        record_db = dc._linear_to_db(record_linear)
    except DenseIntegrityError as exc:
        raise Refusal(f"single cell: final decode failed: {exc}") from exc
    expected_decoded = list(readback.get("decoded_drive", ()))
    if len(expected_decoded) != 256 or max(
            abs(drive_db[k] - expected_decoded[k]) for k in range(256)) > 1.0e-9:
        raise Refusal("single cell: decoded 0x11 differs from the predicted decoded drive")
    decoded_protection = dc.protection_info(record_db)
    if not decoded_protection["safe"]:
        raise Refusal("single cell: decoded candidate record fails protection checks")
    # Full route-pinned operating-settings validation (fingerprint + cab digests).
    expected_fp = readback.get("invariant_fingerprint")
    expected_cabs = readback.get("cab_bank_digests")
    if not isinstance(expected_fp, str) or not isinstance(expected_cabs, dict):
        raise Refusal("single cell: read-back lacks route identity pins")
    try:
        validation = dx.validate_operating_settings(
            {int(k): list(v) for k, v in params.items()}, banks,
            route=route, effective_gain=E,
            expected_invariant_fingerprint=expected_fp,
            expected_cab_bank_digests=expected_cabs,
            expected_gate=SHIPPED_GATE_PLAYBACK,
            c80_sha256=readback.get("c80_sha256"),
            expected_c80_sha256=C80_SHA256,
            enforce_pinned_route_identity=True)
    except (DenseIntegrityError, ValueError, TypeError) as exc:
        raise Refusal(f"single cell: operating-settings validation failed: {exc}") from exc
    if not validation.ok:
        raise Refusal(
            "single cell: operating-settings validation failed: "
            + ", ".join(validation.reasons))
    return {
        "params_equal": True,
        "all_banks_equal": True,
        "protected_cab_banks_equal_stock": True,
        "route": route,
        "effective_gain": E,
        "route_controls": route_vals,
        "gain_linked": int(gain4),
        "gate": int(gate),
        "ds": int(ds_val),
        "definition": int(def6),
        "definition_linked": int(def14),
        "amp_volume": int(amp_volume),
        "rig_volume": int(rig_volume),
        "unit_1408_0": int(unit_1408),
        "bank_sha256": _bank_digests(banks),
        "decoded_drive_sha256": _sha256_curve(drive_db),
        "decoded_record_protection": decoded_protection,
        "invariant_fingerprint": validation.computed_invariant_fingerprint,
        "operating_settings_ok": True,
    }


# --------------------------------------------------------------------------- the stage
def _trace_base(route: str | None, stock: Any) -> dict[str, Any]:
    far = getattr(stock, "far", None)
    headroom = getattr(stock, "headroom", None)
    return {
        "schema": REPORT_SCHEMA,
        "requested": True,
        "requested_method": "single_cell_v2_opt_in",
        "effective_method": "stock_default_fallback",
        "status": None,
        "reason": None,
        "fallback": False,
        "delivered_rig": None,
        "route": route,
        "approval": {
            "asset_approved": True,
            "status": APPROVAL_STATUS,
            "note": APPROVAL_NOTE,
            "opt_in_flag": "--single-cell",
        },
        "eligibility": None,
        "model": None,
        "asset": None,
        "measurement": None,
        "measurement_skipped_reason": None,
        "selection": None,
        "law": None,
        "knees": None,
        "base": None,
        "drive": None,
        "delta": None,
        "support": None,
        "record": None,
        "headroom": None,
        "controls": {"expected": None, "actual": None},
        "brackets": {},
        "changes": {"drive_changed": False, "record_changed": False,
                    "parameters_changed": False, "cab_banks_unchanged": None,
                    "volume_trim_applied": False, "gain_adjustment": "law written Gain only",
                    "headroom_cut_applied": False, "native_watch": False},
        "banks": {"before": None, "after": None, "unchanged": None},
        "verification": {"candidate_preview": None, "final": None},
        "stock_baseline": {
            "gain_mode": getattr(stock, "gain_mode", None),
            "cell_mode": getattr(stock, "cell_mode", None),
            "record_sha256": None,
            "record_peak_db": None,
            "drive": None,
            "warnings": {
                "scope": "stock_selection",
                "guards": _jsonable(getattr(stock, "guards", None)),
                "guard_reasons": _jsonable(getattr(stock, "guard_reasons", None)),
                "rail_status": getattr(stock, "rail_status", None),
                "rail_warning": getattr(stock, "rail_warning", None),
                "far_score": _jsonable(far),
                "headroom_skip_reason": (
                    getattr(headroom, "skip_reason", None)
                    if headroom is not None else None),
                "forced": bool(getattr(stock, "forced", False)),
            },
        },
        "runtime": None,
    }


def apply(req: Any, loaded: Any, rendered: Any, stock: Any, *,
          calibration: v2.DenseCalibrationV2 | None = None,
          asset_path: str | Path | None = None,
          expected_asset_sha256: str | None = None,
          build_rig_fn=None, verify_fn=None,
          gate: int = SHIPPED_GATE_PLAYBACK,
          measure=None,
          retry=None,
          work: str | Path | None = None,
          container_path: str | Path | None = None):
    """Evaluate the opt-in single-cell path from the final stock selection.

    ``calibration``/``measure``/``retry``/``build_rig_fn``/``verify_fn`` are
    dependency injection seams for tests; the converter passes its normal
    builder/verifier and leaves calibration/measurement at their production
    defaults (pinned v2 asset, cached dense measurement, reason-specific
    eligible retries).
    """
    from .dense_types import DenseDecision

    if build_rig_fn is None or verify_fn is None:
        raise Refusal("single cell: builder/verifier callbacks are required")
    eligibility = check_eligibility(req, loaded, stock)
    trace = _trace_base(eligibility.route, stock)
    trace["eligibility"] = {
        "eligible": eligibility.eligible,
        "reason": eligibility.reason,
        "reasons": list(eligibility.reasons),
    }
    try:
        trace["model"] = {
            "sha256": _sha256_file(getattr(req, "nam", None)),
            "name": Path(getattr(req, "nam", "")).name,
        }
    except (TypeError, ValueError):
        trace["model"] = {"sha256": None, "name": None}

    def unchanged(status: str, reason: str | None, *, fallback: bool,
                  **updates: Any):
        trace.update(status=status, reason=reason, fallback=bool(fallback),
                     effective_method="stock_default_fallback")
        trace.update(updates)
        return DenseDecision(original=stock, replacement=stock,
                             trace=_jsonable(trace), expected_readback={})

    if not eligibility.eligible:
        return unchanged("skipped", eligibility.reason, fallback=True)

    route = eligibility.route
    if route is None:
        return unchanged("skipped", "route_not_confirmed_automatic", fallback=True)

    # ---- asset load / integrity (explicit failure on corrupt/missing asset) ----
    if calibration is None:
        try:
            calibration = load_calibration_asset(asset_path, expected_asset_sha256)
        except DenseCalibrationError as exc:
            raise Refusal(f"single cell calibration: {exc}") from exc
    else:
        try:
            calibration = _validate_v2_calibration(calibration)
        except DenseCalibrationError as exc:
            raise Refusal(f"single cell calibration: {exc}") from exc
    if route not in calibration.routes:
        return unchanged("fallback", "route_not_supported", fallback=True)
    route_obj = calibration.routes[route]
    pinned = bool(calibration.asset_sha256 == APPROVED_ASSET_SHA256)
    trace["asset"] = {
        "schema": calibration.schema,
        "asset_version": calibration.asset_version,
        "asset_sha256": calibration.asset_sha256,
        "protocol_sha256": calibration.protocol_sha256,
        "table_sha256": calibration.table_sha256,
        "c80_sha256": calibration.c80_sha256,
        "di_sha256": calibration.di_sha256,
        "pinned_digest": pinned,
        "approval": (APPROVAL_STATUS if pinned else "synthetic_test_calibration"),
    }
    trace["law"] = {
        "law_version": route_obj.operating_law.law_version,
        "domain_start": route_obj.operating_law.domain_start,
        "domain_end": route_obj.operating_law.domain_end,
        "delivery_max_E": route_obj.operating_law.delivery_max_E,
        "ds_saturation_start_E": route_obj.operating_law.ds_saturation_start_E,
        "route_policy": route_obj.coefficient_policy.route_policy,
        "coefficient_policy_status": route_obj.coefficient_policy.status,
        "coefficient_policy_reason": route_obj.coefficient_policy.reason,
    }
    if route_obj.coefficient_policy.status != "supported":
        trace["law"]["coefficient_policy_reason"] = route_obj.coefficient_policy.reason
        return unchanged(
            "fallback", "route_delta_fallback",
            fallback=True, measurement_skipped_reason="route_delta_fallback")

    if rendered is None or getattr(rendered, "p_nam", None) is None:
        return unchanged("fallback", "source_measurements_missing", fallback=True)
    try:
        p_nam = [float(v) for v in rendered.p_nam]
    except (TypeError, ValueError):
        raise Refusal("single cell: target source spectrum is malformed") from None
    if len(p_nam) != BIN_COUNT or any(not math.isfinite(v) for v in p_nam):
        raise Refusal("single cell: target source spectrum must be 256 finite bins")

    # ---- route/table/cab integrity before any measurement ---------------------
    try:
        expected_cab_blocks = _route_cab_blocks(route, route_obj, stock)
    except (Refusal, br.BuildError, OSError, DenseIntegrityError, KeyError, TypeError) as exc:
        raise Refusal(f"single cell: route cabinet identity failed: {exc}") from exc
    try:
        stock_cab_row = getattr(stock, "cab_row", None)
        clean_source_table = getattr(loaded, "table", None) or getattr(
            getattr(stock, "attempt", None), "table", None)
        if not isinstance(clean_source_table, dict):
            raise Refusal("single cell: calibration table unavailable")
        units, cabinet, _clean = _clean_parent(clean_source_table, route)
    except Refusal:
        raise
    except (DenseIntegrityError, KeyError, TypeError, ValueError) as exc:
        raise Refusal(f"single cell: clean parent unavailable: {exc}") from exc

    # ---- measure once (cached by complete source/renderer/protocol identity) ----
    work_dir = Path(work if work is not None else getattr(loaded, "work", tempfile.gettempdir()))
    container = Path(container_path if container_path is not None
                     else loaded.container_path)
    gate_value = int(gate)
    measure_fn = measure if measure is not None else dense_measurement.measure_dense_knees
    model_path = getattr(getattr(loaded, "req", req), "nam",
                         getattr(req, "nam", None))
    try:
        measurement = measure_fn(
            model_path, nam_rate=getattr(loaded, "nam_rate", None),
            work=work_dir, nam_core=getattr(loaded, "nam_core", None))
        measurement = _validate_measurement(
            measurement, trace["model"]["sha256"] if trace["model"] else None)
        for point in measurement.points:
            if point.status in ("error", "unsupported") \
                    or point.reason in dc.FATAL_MEASUREMENT_REASONS:
                raise Refusal(
                    f"single cell: NAM measurement failed at bin k={point.k} "
                    f"({point.reason or point.status})")
    except Refusal:
        raise
    except DenseIntegrityError as exc:
        raise Refusal(f"single cell: invalid NAM measurement: {exc}") from exc
    trace["measurement"] = _measurement_trace(measurement)
    trace["runtime"] = {"measurement_cache": _jsonable(dict(measurement.cache_provenance or {}))}
    invalid_points = _invalid_points(measurement)
    trace["measurement"]["invalid_points"] = invalid_points

    # ---- reason-specific retries for originally invalid eligible bins only ----
    if invalid_points:
        stock_model_sha = trace["model"]["sha256"] if trace["model"] else None
        measured_model_sha = measurement.source_digest
        if stock_model_sha and measured_model_sha \
                and stock_model_sha.lower() != measured_model_sha.lower():
            raise Refusal("single cell: stock measurement source identity differs from NAM bytes")
        model_sha = measured_model_sha or stock_model_sha
        core = getattr(loaded, "nam_core", None) \
            or dense_measurement._measurements.DEFAULT_NAM_CORE
        core_sha = measurement.core_digest \
            or dense_measurement._measurements.renderer_identity(Path(core))
        retry_args = {
            "measurement": measurement,
            "model": model_path,
            "model_sha256": model_sha,
            "core": core,
            "core_sha256": core_sha,
            "nam_rate": getattr(loaded, "nam_rate", None),
            "work": work_dir,
        }
        try:
            report = retry(**retry_args) if retry is not None \
                else dr.apply_retries(**retry_args)
        except dr.RetryError as exc:
            raise Refusal(f"single cell: NAM measurement retry failed: {exc}") from exc
        trace["measurement_retries"] = _jsonable(report.report)
        cache_runtime = trace["runtime"].setdefault("measurement_cache", {})
        cache_runtime["retry_cache"] = {
            "cache_dirname": dr.RETRY_CACHE_DIRNAME,
            "applied": bool(report.applied),
            "skipped_reason": report.skipped_reason,
            "failure_reason": report.failure_reason,
            "cache_hits": int(report.report.get("cache_hits", 0)),
            "cache_misses": int(report.report.get("cache_misses", 0)),
            "native_calls": int(report.report.get("native_calls", 0)),
        }
        if report.applied and report.effective_measurement is not None:
            measurement = report.effective_measurement
            trace["effective_measurement"] = {
                "protocol_digest": measurement.protocol_digest,
                "distinct_from_stock_protocol": (
                    measurement.protocol_digest != PROTOCOL_SHA256),
                "protocol_identities": report.report.get("protocol_identities"),
                "bins": report.report.get("bins"),
                "unchanged_valid_bins": report.report.get("unchanged_valid_bins"),
                "recovered_bins": report.report.get("recovered_bins"),
                "cache_provenance": _jsonable(
                    (measurement.cache_provenance or {}).get("retry") or {}),
            }

    # ---- A's selector over the v2 route selection grid and 40 source knees ----
    try:
        grid = _neutral_grid_from_asset(calibration, route)
        source_knees = _source_knees_from_measurement(measurement)
        selection = ds.select_and_link(grid, source_knees)
    except (DenseIntegrityError, ds.DenseSelectorError, ValueError, TypeError) as exc:
        raise Refusal(f"single cell: invalid selector input: {exc}") from exc
    trace["selection"] = {
        "status": selection.status,
        "reason": selection.reason,
        "reasons": list(selection.reasons),
        "route": selection.route,
        "grid_version": selection.grid_version,
        "selection_ds": selection.selection_ds,
        "selection_definition": selection.selection_definition,
        "E": selection.E,
        "edge_status": selection.edge_status,
        "bracket_low": selection.bracket_low,
        "bracket_high": selection.bracket_high,
        "bracket_weight": selection.bracket_weight,
        "winner_kind": selection.winner_kind,
        "rms_db": selection.rms_db,
        "max_abs_db": selection.max_abs_db,
        "complete_knots": list(selection.complete_knots),
        "incomplete_knots": list(selection.incomplete_knots),
        "incomplete_missing_bins": _jsonable(selection.incomplete_missing_bins),
        "source_missing_bins": list(selection.source_missing_bins),
        "source_invalid_bins": list(selection.source_invalid_bins),
        "n_candidates": selection.n_candidates,
        "tie_break": selection.tie_break,
        "production_fallback": bool(selection.production_fallback),
    }
    if not selection.selected or selection.E is None:
        return unchanged("fallback", selection.reason or "selection_refused",
                         fallback=True)
    E = int(selection.E)
    law = selection.law or ds.effective_law(E)
    if not law.within_validated_domain or law.ds_saturated \
            or route_obj.operating_law.ds_saturation_start_E <= E:
        return unchanged("fallback", "ds_saturation_not_supported", fallback=True)
    ds_value = int(law.ds)
    written_gain = int(law.written_gain)
    trace["selection"]["law"] = _jsonable(law)

    # ---- neutral knees / base from the v2 asset at the selected E -------------
    try:
        knees_p = v2.predict_knees_v2(calibration, route, E)
        base_p = v2.predict_base_v2(calibration, route, E)
    except v2.DenseAssetV2Error as exc:
        raise Refusal(f"single cell calibration: {exc}") from exc
    for component, pred in (("knees", knees_p), ("base", base_p)):
        section = {
            "status": pred.status,
            "reason": pred.reason,
            "reasons": list(pred.reasons),
            "component": pred.component,
            "bracket": _jsonable(pred.bracket),
            "exact_gain": bool(pred.exact_gain),
            "used_knots": list(pred.used_knots),
            "asset_sha256": pred.asset_sha256,
            "sha256": (_sha256_curve(pred.values)
                       if pred.values is not None else None),
        }
        if pred.values is not None:
            section["values"] = [float(v) for v in pred.values]
        trace[component] = section
        if pred.bracket is not None:
            trace["brackets"][component] = list(pred.bracket)
    if knees_p.status != "supported" or knees_p.values is None:
        return unchanged("fallback", knees_p.reason or "neutral_knees_unsupported",
                         fallback=True)
    if base_p.status != "supported" or base_p.values is None:
        return unchanged("fallback", base_p.reason or "neutral_base_unsupported",
                         fallback=True)
    knees_values = tuple(float(v) for v in knees_p.values)
    base_values = tuple(float(v) for v in base_p.values)

    # ---- drive from measured NAM knees and neutral knees (shipping codec) -----
    neutral_pred = _neutral_prediction_from_v2(calibration, route, E, knees_values)
    try:
        drive_build = dp.build_drive(measurement, neutral_pred)
    except DenseIntegrityError as exc:
        raise Refusal(f"single cell: invalid drive construction: {exc}") from exc
    trace["drive"] = {
        "status": drive_build.status,
        "reason": drive_build.reason,
        "reasons": list(drive_build.reasons),
        "usable": bool(drive_build.usable),
        "requested_drive_db": _jsonable(drive_build.requested_drive_db),
        "decoded_drive_db": None,
        "first_failing_k": drive_build.first_failing_k,
        "taper": _jsonable(drive_build.taper_provenance),
        "quantization": None,
    }
    if not drive_build.usable or drive_build.requested_drive_db is None:
        reason = drive_build.reason
        if reason in ("knee_point_not_ok", "missing_knee_value") \
                and drive_build.first_failing_k is not None:
            point = next((p for p in measurement.points
                          if p.k == drive_build.first_failing_k), None)
            if point is not None and point.reason:
                reason = point.reason
        return unchanged("fallback", reason or "drive_build_unsupported", fallback=True)
    requested = tuple(float(v) for v in drive_build.requested_drive_db)
    trace["drive"]["requested_sha256"] = _sha256_curve(requested)
    encoded_drive = dc.encode_requested_drive(list(requested))
    if encoded_drive is None:
        return unchanged("fallback", "drive_encoding_error", fallback=True)
    decoded_drive = tuple(float(v) for v in encoded_drive["decoded_db"])
    trace["drive"].update({
        "decoded_drive_db": _jsonable(decoded_drive),
        "decoded_sha256": _sha256_curve(decoded_drive),
        "block_sha256": hashlib.sha256(encoded_drive["block"]).hexdigest(),
        "quantization": {
            "rms_db_vs_request": encoded_drive["check"]["bins"]["rms_db_vs_request"],
            "max_request_decode_error_db": encoded_drive["max_request_decode_error_db"],
            "stock_bins_zero": True,
            "codec": "shipping dense_correction.encode_requested_drive",
        },
        "zero_drive": all(abs(v) == 0.0 for v in requested),
    })

    # ---- driven delta from the decoded drive (v2 coefficients/support) --------
    try:
        delta_p = v2.predict_delta_v2(calibration, route, E, decoded_drive)
    except v2.DenseAssetV2Error as exc:
        raise Refusal(f"single cell calibration: {exc}") from exc
    trace["delta"] = {
        "status": delta_p.status,
        "reason": delta_p.reason,
        "reasons": list(delta_p.reasons),
        "route": delta_p.route,
        "effective_gain": delta_p.effective_gain,
        "asset_sha256": delta_p.asset_sha256,
        "bracket": _jsonable(delta_p.bracket),
        "exact_gain": bool(delta_p.exact_gain),
        "used_knots": list(delta_p.used_knots),
        "support_checks": _jsonable(delta_p.support_checks),
        "first_failing_coordinate": delta_p.first_failing_coordinate,
        "feature_vector_sha256": (
            _sha256_curve(delta_p.feature_vector)
            if delta_p.feature_vector is not None else None),
        "delta_db": _jsonable(delta_p.delta_db),
        "delta_sha256": (_sha256_curve(delta_p.delta_db)
                         if delta_p.delta_db is not None else None),
        "deep_cut_activation": float(delta_p.deep_cut_activation),
        "deep_cut_activations": [
            {
                "name": term.name,
                "alpha": float(alpha),
                "correction_reference_sha256": _sha256_curve(term.correction_db),
                "gain_knot_correction_sha256": {
                    str(knot.E): _sha256_curve(knot.correction_db)
                    for knot in term.gain_knots
                },
            }
            for term, alpha in zip(calibration.deep_cut_corrections,
                                   delta_p.deep_cut_activations, strict=True)
        ],
        "deep_cut_correction_applied": bool(
            any(alpha != 0.0 for alpha in delta_p.deep_cut_activations)),
        "deep_cut_provenance": _jsonable({
            "terms": [
                {
                    "name": term.name,
                    "activation_formula": term.activation_formula,
                    "alpha_constants": dict(term.alpha_constants),
                    "gain_interpolation_rule": term.gain_interpolation_rule,
                    "correction_sha256": _sha256_curve(term.correction_db),
                    "gain_knot_correction_sha256": {
                        str(knot.E): _sha256_curve(knot.correction_db)
                        for knot in term.gain_knots
                    },
                    "dev_shape_ids": list(term.provenance.dev_shape_ids),
                    "measured_delta_digests": dict(
                        term.provenance.measured_delta_digests),
                    "fit_script_sha256": term.provenance.fit_script_sha256,
                    "asset_pin_sha256": term.provenance.asset_pin_sha256,
                }
                for term in calibration.deep_cut_corrections
            ],
        }),
    }
    trace["support"] = {
        "checks": _jsonable(delta_p.support_checks),
        "first_failing_coordinate": delta_p.first_failing_coordinate,
        "tolerance_db": calibration.support_tolerance_db,
    }
    if delta_p.bracket is not None:
        trace["brackets"]["delta"] = list(delta_p.bracket)
    if delta_p.status != "supported" or delta_p.delta_db is None:
        return unchanged("fallback", delta_p.reason or "delta_prediction_unsupported",
                         fallback=True)
    delta_values = tuple(float(v) for v in delta_p.delta_db)

    # ---- compose the candidate record with clean offsets / source target ------
    try:
        composition_table = dict(clean_source_table)
        composition_table["clean_cell"] = _clean
        composition = dx.compose_experimental_record(
            p_nam, base_values, delta_values, composition_table,
            cell="clean", allow_lab_upper_band_cap=False,
            allow_shipping_upper_cap=True)
    except (DenseIntegrityError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise Refusal(f"single cell: candidate record composition failed: {exc}") from exc
    trace["record"] = {
        "status": composition.status,
        "reason": composition.reason,
        "reasons": list(composition.reasons),
        "cell": composition.cell,
        "level_offset_db": (None if not math.isfinite(composition.level_offset_db)
                            else composition.level_offset_db),
        "shelf_db": (None if not math.isfinite(composition.shelf_db)
                     else composition.shelf_db),
        "requested_protection": _jsonable(composition.requested_protection),
        "used_protection": _jsonable(composition.used_protection),
        "decoded_protection": _jsonable(composition.decoded_protection),
        "requested_curve_db": _jsonable(composition.requested_curve_db),
        "used_curve_db": _jsonable(composition.used_curve_db),
        "decoded_record_db": _jsonable(composition.decoded_record_db),
        "block_sha256": composition.block_sha256,
        "quantization": {
            "max_request_decode_error_db": composition.max_request_decode_error_db,
            "rms_db_vs_request": composition.quantization_rms_db_vs_request,
        },
        "reproducible_twice": composition.reproducible_twice,
        "shipping_protection_compliant": composition.shipping_protection_compliant,
        "lab_only_upper_band_cap": composition.lab_only_upper_band_cap,
        "shipping_upper_band_cap": composition.shipping_upper_band_cap,
        "cap_provenance": _jsonable(composition.cap_provenance),
        "cap_edits": _jsonable(composition.cap_edits),
    }
    trace["headroom"] = {
        "policy": "shipping_protection_source_only_plus_shipping_upper_cap_ge_11khz",
        "source_only_evidence": True,
        "requested_protection": _jsonable(composition.requested_protection),
        "used_protection": _jsonable(composition.used_protection),
        "decoded_protection": _jsonable(composition.decoded_protection),
        "requested_safe": bool((composition.requested_protection or {}).get("safe")),
        "decoded_safe": bool((composition.decoded_protection or {}).get("safe")),
        "shipping_protection_compliant": composition.shipping_protection_compliant,
        "lab_only_upper_band_cap": composition.lab_only_upper_band_cap,
        "shipping_upper_band_cap": composition.shipping_upper_band_cap,
        "ship_cap_limit_db": dx.SHIPPING_UPPER_CAP_LIMIT_DB,
        "ship_cap_frequency_hz": dx.SHIPPING_UPPER_CAP_FREQUENCY_HZ,
        "volume_trim_applied": False,
        "fixed_rescue": False,
        "half_db_adjustment": False,
        "native_watch": False,
        "peak_limit_db": PROTECTION_PEAK_LIMIT_DB,
        "ceiling_db": RECORD_CEILING_DB,
        "fallback_on_unsafe": True,
        "task87_universal_safety_inferred": False,
        "basis": ("candidate peak/ceiling checked before and after shipping 0x21 "
                  "decode from source p_nam, mapped neutral base and v2 delta only; "
                  "bins at or above 11 kHz may be capped to the 26 dB shipping peak limit"),
    }
    if composition.status != "supported" or composition.used_curve_db is None \
            or composition.decoded_record_db is None or composition.block_sha256 is None:
        return unchanged("fallback", composition.reason or "record_composition_failed",
                         fallback=True)
    curve = [float(v) for v in composition.used_curve_db]
    record_enc = dc.encode_record_bank(curve)
    if record_enc is None:
        raise Refusal("single cell: candidate record re-encoding failed after composition")
    if hashlib.sha256(record_enc["block"]).hexdigest() != composition.block_sha256:
        raise Refusal("single cell: candidate record block is not deterministic")
    decoded_record = tuple(float(v) for v in record_enc["decoded_db"])
    if len(decoded_record) != 256:
        raise Refusal("single cell: candidate decoded record shape invalid")

    # ---- candidate controls/table (immutable copies of stock, never mutated) ---
    try:
        _apply_law_controls(units, cabinet, route=route, E=E, ds_value=ds_value,
                            written_gain=written_gain, gate=gate_value)
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise Refusal(f"single cell: clean parent controls invalid: {exc}") from exc
    candidate_table = copy.deepcopy(clean_source_table)
    candidate_table.update({
        "cell": "clean",
        "ds": ds_value,
        "param_units": units,
        "cabinet": cabinet,
        "level_offset_db": CLEAN_OFFSETS[0],
        "shelf_db": CLEAN_OFFSETS[1],
        "hf_excess_db": 0.0,
        "p_flat_db": list(base_values),
    })
    cab_row = stock_cab_row if route == "C80" else None
    companion_flat = route == "Direct"
    drive_entry = {
        "id": "dense_drive_v2_single_cell",
        "description": ("single-cell 40-bin measured drive (requested vector for 0x11, "
                        "source knees minus v2 neutral knees)"),
        "bins_db": [float(v) for v in requested],
        "asset_sha256": calibration.asset_sha256,
        "protocol_sha256": calibration.protocol_sha256,
        "decoded_drive_db": [float(v) for v in decoded_drive],
        "effective_gain_E": E,
    }
    drive_prov = {
        "id": "dense_drive_v2_single_cell",
        "stage": "0x11",
        "description": drive_entry["description"],
        "bins_db_min_max": [round(min(requested[1:]), 3),
                            round(max(requested[1:]), 3)],
        "requested_bins_db_sha256": _sha256_curve(requested),
        "decoded_bins_db_sha256": _sha256_curve(decoded_drive),
        "asset_sha256": calibration.asset_sha256,
        "asset_version": calibration.asset_version,
        "protocol_sha256": calibration.protocol_sha256,
        "effective_gain_E": E,
        "ds": ds_value,
        "written_gain": written_gain,
        "taper": _jsonable(drive_build.taper_provenance),
        "stage_note": ("single-cell writes 0x11 and 0x21 only; 0x31/0x41 stay the "
                       "route pin (C80 asset verbatim or Direct flat/zero banks)"),
    }
    expected_banks = {
        0x11: encoded_drive["block"],
        0x21: record_enc["block"],
        0x31: expected_cab_blocks[0x31],
        0x41: expected_cab_blocks[0x41],
    }

    # ---- private candidate preview: build, verify, full readback --------------
    work_dir.mkdir(parents=True, exist_ok=True)
    expected_explicit = _expected_explicit_params(
        candidate_table, cab_row, written_gain, gate_value, FIXED_RIG_VOLUME,
        companion_flat=companion_flat)
    try:
        with tempfile.TemporaryDirectory(dir=work_dir, prefix="single-cell-") as td:
            candidate_path = Path(td) / "candidate.krig"
            try:
                candidate_report = build_rig_fn(
                    curve, candidate_table, container, candidate_path,
                    cab_row=cab_row, drive=drive_entry, gain_override=written_gain,
                    gate=gate_value, rig_volume=FIXED_RIG_VOLUME,
                    companion_flat=companion_flat)
                verify_fn(candidate_path, curve, candidate_table, candidate_report,
                          cab_row=cab_row, drive=drive_entry)
                params, banks = parse_krig_events(candidate_path)
                preview_sha = _sha256_file(candidate_path)
            except Refusal:
                raise
            except (br.BuildError, OSError, KrigParseError, ValueError, TypeError) as exc:
                raise Refusal(f"single cell: candidate preview failed: {exc}") from exc
            _check_expected_params(params, expected_explicit)
            for bank in (0x11, 0x21, 0x31, 0x41):
                if banks.get(bank) != expected_banks[bank]:
                    raise Refusal(
                        f"single cell: candidate preview bank 0x{bank:02x} mismatch")
            expected_params = {int(unit): list(values)
                               for unit, values in params.items()}
            readback = {
                "params": expected_params,
                "banks": expected_banks,
                "bank_sha256": _bank_digests(expected_banks),
                "stock_banks": {0x31: expected_cab_blocks[0x31],
                                0x41: expected_cab_blocks[0x41]},
                "route": route,
                "effective_gain": E,
                "gain": written_gain,
                "gate": gate_value,
                "ds": ds_value,
                "definition": FIXED_DEFINITION,
                "amp_volume": FIXED_AMP_VOLUME,
                "rig_volume": FIXED_RIG_VOLUME,
                "route_controls": ROUTE_CONTROLS[route],
                "unit_1408_0": UNIT_1408_0_EXPECTED,
                "invariant_fingerprint": route_obj.invariant_fingerprint,
                "cab_bank_digests": dict(route_obj.cab_bank_digests),
                "c80_sha256": calibration.c80_sha256,
                "decoded_drive": tuple(decoded_drive),
                "requested_drive": tuple(float(v) for v in requested),
                "candidate_record": list(curve),
                "decoded_record": decoded_record,
                "flat": list(composition.flat_change_db or [0.0] * BIN_COUNT),
                "level_offset_db": CLEAN_OFFSETS[0],
                "shelf_db": CLEAN_OFFSETS[1],
            }
            try:
                candidate_verification = verify_single_cell_candidate(
                    candidate_path, readback)
            except Refusal:
                raise
            except (DenseIntegrityError, ValueError, TypeError) as exc:
                raise Refusal(f"single cell: candidate read-back failed: {exc}") from exc
    except OSError as exc:
        raise Refusal(f"single cell: cannot create private candidate preview: {exc}") from exc
    trace["verification"]["candidate_preview"] = {
        "sha256": preview_sha, **candidate_verification,
    }
    trace["controls"]["expected"] = {
        "route": route,
        "effective_gain_E": E,
        "written_gain": written_gain,
        "gain_linked": written_gain,
        "ds": ds_value,
        "definition": FIXED_DEFINITION,
        "definition_linked": FIXED_DEFINITION,
        "gate": gate_value,
        "amp_volume": FIXED_AMP_VOLUME,
        "rig_volume": FIXED_RIG_VOLUME,
        "route_controls": ROUTE_CONTROLS[route],
        "unit_1408_0": UNIT_1408_0_EXPECTED,
        "invariant_fingerprint": route_obj.invariant_fingerprint,
        "cab_bank_digests": dict(route_obj.cab_bank_digests),
    }
    trace["controls"]["actual"] = {
        "written_gain": candidate_verification["gain_linked"],
        "ds": candidate_verification["ds"],
        "definition": candidate_verification["definition"],
        "definition_linked": candidate_verification["definition_linked"],
        "gate": candidate_verification["gate"],
        "amp_volume": candidate_verification["amp_volume"],
        "rig_volume": candidate_verification["rig_volume"],
        "route_controls": candidate_verification["route_controls"],
        "unit_1408_0": candidate_verification["unit_1408_0"],
        "invariant_fingerprint": candidate_verification["invariant_fingerprint"],
        "bank_sha256": candidate_verification["bank_sha256"],
    }
    trace["banks"]["before"] = {
        "0x31": hashlib.sha256(expected_cab_blocks[0x31]).hexdigest(),
        "0x41": hashlib.sha256(expected_cab_blocks[0x41]).hexdigest(),
        "stock_record_peak_db": (
            record_ops.record_peak_db(getattr(stock.attempt, "record", [0.0] * 256))
            if getattr(stock, "attempt", None) is not None else None),
        "stock_record_sha256": _sha256_curve(getattr(stock.attempt, "record", [])),
        "stock_drive": "flat (0x11 zero vector)",
    }
    trace["banks"]["after"] = {
        "0x11": hashlib.sha256(expected_banks[0x11]).hexdigest(),
        "0x21": hashlib.sha256(expected_banks[0x21]).hexdigest(),
        "0x31": hashlib.sha256(expected_banks[0x31]).hexdigest(),
        "0x41": hashlib.sha256(expected_banks[0x41]).hexdigest(),
    }
    trace["banks"]["unchanged"] = {
        "0x31": expected_banks[0x31] == expected_cab_blocks[0x31],
        "0x41": expected_banks[0x41] == expected_cab_blocks[0x41],
        "params_match_stock": expected_params == {
            int(k): list(v) for k, v in
            ((getattr(stock.attempt, "table", {}) or {}).get("param_units") or {}).items()},
    }
    stock_record = getattr(stock.attempt, "record", None)
    trace["changes"] = {
        "drive_changed": not all(abs(v) == 0.0 for v in requested),
        "record_changed": (list(stock_record) != list(curve)
                           if isinstance(stock_record, (list, tuple)) else True),
        "parameters_changed": True,
        "cab_banks_unchanged": True,
        "volume_trim_applied": False,
        "gain_adjustment": "law written Gain only",
        "headroom_cut_applied": False,
        "native_watch": False,
        "drive_before": "flat (0x11 zero vector)",
        "drive_after_sha256": _sha256_curve(decoded_drive),
        "record_before_sha256": _sha256_curve(stock_record) if stock_record else None,
        "record_after_sha256": _sha256_curve(curve),
    }
    trace["stock_baseline"].update({
        "record_sha256": _sha256_curve(stock_record) if stock_record else None,
        "record_peak_db": (record_ops.record_peak_db(stock_record)
                           if stock_record else None),
        "drive": "flat" if getattr(stock, "drive_entry", None) is None else "non-flat",
        "gain_prov": _jsonable(getattr(stock.attempt, "gain_prov", None)),
        "record_offset": _jsonable(getattr(stock.attempt, "record_offset", None)),
    })

    # ---- replacement Selected (copies only; stock object never mutated) -------
    try:
        fit = record_ops.fit_record_range(
            curve, ceiling_db=RECORD_CEILING_DB,
            param_units=candidate_table["param_units"],
            units_per_db=AMP_UNITS_PER_DB, strict=False)
        candidate_offset = fit.as_dict()
        candidate_offset["volume_applied"] = fit.volume_applied
        candidate_offset["volume_saturated"] = fit.volume_saturated
    except record_ops.RecordError:
        candidate_offset = {"applied": False, "shift_db": 0.0, "volume_units": 0,
                            "volume_applied": False, "volume_saturated": False}
    if candidate_offset.get("applied"):
        # Shipping protection guarantees peak <= 26 dB < 42 dB; a fit here would be
        # a policy violation, so fall back rather than ship an unexpected shift.
        return unchanged("fallback", "candidate_record_range_exceeded", fallback=True)

    delivered_gain_prov = {
        "mode": "fixed",
        "cell": "clean",
        "value": written_gain,
        "raw_gain": written_gain,
        "record_gain": written_gain,
        "record_policy": "single_cell_law",
        "requested_gain": written_gain,
        "clamped_at": None,
        "clean_ds": None,
        "h3_playing_level": None,
        "class_gate": None,
        "effective_gain_E": E,
        "ds": ds_value,
        "law": _jsonable(law),
        "single_cell_asset_sha256": calibration.asset_sha256,
        "why": ("single-cell law: linked written Gain and DS derived from the selected "
                "effective Gain E on the clean parent; no second Gain selection"),
    }
    delivered_gdec = decisions_gain_decision()
    delivered_cell = decisions_cell_decision()
    new_attempt = replace(
        stock.attempt,
        record=list(curve),
        table=candidate_table,
        drive_entry=drive_entry,
        drive_row=None,
        gain_override=written_gain,
        gain_prov=delivered_gain_prov,
        gain_decision=delivered_gdec,
        gain_mode="single_cell",
        cell_mode="clean",
        record_offset=candidate_offset,
        record_fine={"applied": False},
        record_eq=None,
        fixed_sweep=None,
        op_cell=delivered_cell,
        op_switch=None,
        op_knee=None,
        op_raw=None,
        op_applied=written_gain,
        op_clamped=None,
        op_cell_reason="single_cell_clean_parent",
        cab_row=cab_row,
    )
    trace.update(status="applied", reason=None, fallback=False,
                 effective_method="single_cell",
                 delivered_rig="single_cell_candidate")
    trace_json = _jsonable(trace)
    replacement = replace(
        stock,
        attempt=new_attempt,
        drive_entry=drive_entry,
        drive_prov=drive_prov,
        gain_decision=delivered_gdec,
        gain_mode="single_cell",
        cell_mode="clean",
        headroom=None,
        correction=None,
        dense_correction=None,
        dense_readback=None,
        single_cell=trace_json,
        single_cell_readback=readback,
    )
    return DenseDecision(original=stock, replacement=replacement,
                         trace=trace_json, expected_readback=readback)


def decisions_gain_decision():
    """Delivered Gain decision for the single-cell path (no stock gain mode)."""
    from . import decisions
    return decisions.GainDecision(
        requested="single_cell", effective="single_cell",
        chosen_by="single_cell")


def decisions_cell_decision():
    """Delivered cell decision: the fixed clean parent (not a stock cascade)."""
    from . import decisions
    return decisions.CellDecision(
        mode="single_cell", order=("clean",), chosen="clean",
        reason="single_cell_clean_parent")


def _route_cab_blocks(route: str, route_obj: v2.V2Route,
                      stock: Any) -> dict[int, bytes]:
    """Return the pinned route cabinet banks and verify their digests."""
    pins = dict(route_obj.cab_bank_digests)
    if route == "C80":
        cab_row = getattr(stock, "cab_row", None)
        preset = _asset_file(cab_row)
        if preset is None or not Path(preset).is_file():
            raise Refusal("single cell: C80 cabinet asset path is unavailable")
        blocks = br.asset_banks(preset)
        out: dict[int, bytes] = {}
        for bank, label in ((0x31, "0x31"), (0x41, "0x41")):
            block = blocks.get(bank)
            if block is None:
                raise Refusal(f"single cell: C80 asset lacks bank {label}")
            digest = hashlib.sha256(block).hexdigest()
            if digest != pins[label]:
                raise Refusal(
                    f"single cell: C80 asset bank {label} digest {digest} differs "
                    f"from the route pin {pins[label]}")
            out[bank] = bytes(block)
        # Verify the compiled cab row still agrees with the asset blocks.
        asset = (cab_row or {}).get("asset") or {}
        for bank, label in ((0x31, "0x31"), (0x41, "0x41")):
            want_md5 = ((asset.get("blocks") or {}).get(label) or {}).get("md5")
            if want_md5 is not None \
                    and hashlib.md5(out[bank]).hexdigest() != want_md5:
                raise Refusal(f"single cell: C80 asset bank {label} md5 mismatch")
        return out
    # Direct route: both cabinet banks are the flat/zero computed block.
    zero = br.computed_block(br.db_to_bins([0.0] * BIN_COUNT))
    digest = hashlib.sha256(zero).hexdigest()
    for label in ("0x31", "0x41"):
        if digest != pins[label]:
            raise Refusal(
                f"single cell: Direct zero bank digest differs from the route pin {label}")
    return {0x31: bytes(zero), 0x41: bytes(zero)}


__all__ = [
    "ASSET_FILENAME", "REPORT_SCHEMA", "APPROVED_ASSET_SHA256",
    "APPROVAL_STATUS", "APPROVAL_NOTE", "PROTOCOL_SHA256", "PROBE_SHA256",
    "SHIPPED_GATE_PLAYBACK", "REASON_CODES", "SingleCellIntegrityError",
    "SingleCellEligibility", "calibration_path", "protected_asset_paths",
    "load_calibration_asset", "check_eligibility", "validate_request",
    "verify_single_cell_candidate", "apply",
]
