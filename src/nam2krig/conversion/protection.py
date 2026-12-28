"""Record protection, 26 dB policy, 42 dB ceiling and bank codecs (Task 93D).

Two distinct limits are enforced and never conflated:

* the **26 dB candidate protection limit** caps representable candidate peaks
  (the standard shipping rule applies only to bins at or above 11 kHz, k>=128);
* the **42 dB representation ceiling** is the absolute range of the encoded
  record bank and is reported separately.

Per-bin protective edits (the standard upper-band cap) are retained and
reported with requested/applied/decoded values; unsafe requests are refused,
never silently clamped or bypassed.  The shipping 7-bit bank codec is reused
from :mod:`nam2krig.kemper.banks` / :mod:`nam2krig.kemper.codec`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..kemper import banks as br
from .errors import CompositionRefusal
from .contracts import CompositionInputs
from .record import BIN_COUNT, BIN_HZ, CLEAN_OFFSETS, compose_record_curve, validate_spectrum

PROTECTION_PEAK_LIMIT_DB = 26.0
REPRESENTATION_CEILING_DB = 42.0
SHIPPING_UPPER_CAP_FREQUENCY_HZ = 11000.0
SHIPPING_UPPER_CAP_LIMIT_DB = PROTECTION_PEAK_LIMIT_DB
MAX_RECORD_RMS_ERROR_DB = 0.05
MAX_DRIVE_DECODE_ERROR_DB = 0.05
AMP_UNITS_PER_DB = 700


def record_peak_db(record: Sequence[float]) -> float:
    return round(max(float(v) for v in record[1:]), 4)


def protection_info(curve: Sequence[float]) -> dict[str, Any]:
    """Protection facts using the existing peak metric and +42 dB ceiling."""
    values = [float(v) for v in curve[1:]]
    if any(not math.isfinite(v) for v in values):
        return {"peak_db": None, "cut_db": None, "makeup_db": None,
                "max_non_dc_db": None, "threshold_db": PROTECTION_PEAK_LIMIT_DB,
                "ceiling_db": REPRESENTATION_CEILING_DB, "volume_edit": False,
                "safe": False, "reason": "nonfinite_record"}
    # Policy decisions use the full-precision non-DC maximum.  The existing
    # four-decimal peak is reporting precision only and must not hide a
    # near-limit request from the protection checks.
    max_non_dc = max(values)
    cut = max(0, math.ceil(max_non_dc - PROTECTION_PEAK_LIMIT_DB))
    safe = (max_non_dc <= PROTECTION_PEAK_LIMIT_DB
            and max_non_dc <= REPRESENTATION_CEILING_DB)
    peak = record_peak_db(curve)
    return {
        "peak_db": float(peak),
        "cut_db": int(cut),
        "makeup_db": int(min(cut, 6)),
        "max_non_dc_db": float(max_non_dc),
        "threshold_db": PROTECTION_PEAK_LIMIT_DB,
        "ceiling_db": REPRESENTATION_CEILING_DB,
        "volume_edit": False,
        "safe": bool(safe),
    }


def _decode_linear_words(block: bytes, bank: int) -> tuple[list[float], list[int]]:
    words = br.decode_bank_words(block, bank)
    if len(words) < 260:
        raise CompositionRefusal("decoded_bank_invalid", stage="decode",
                                 detail=f"bank 0x{bank:02x} decoded {len(words)} words")
    bins = [value / 2.0 ** 23 for value in words[4:260]]
    return bins, words[:4]


def _linear_to_db(values: Sequence[float], bank: int) -> list[float]:
    out: list[float] = []
    for value in values:
        if not math.isfinite(value) or value == 0.0:
            raise CompositionRefusal("decoded_bank_invalid", stage="decode",
                                     detail=f"bank 0x{bank:02x} contains zero or non-finite magnitude")
        db = 20.0 * math.log10(abs(value) / br.FLAT_UNIT)
        if not math.isfinite(db):
            raise CompositionRefusal("decoded_bank_invalid", stage="decode",
                                     detail=f"bank 0x{bank:02x} produced non-finite dB")
        out.append(float(db))
    return out


def decode_bank_db(block: bytes, bank: int) -> list[float]:
    """Decode a computed legacy bank (0x11 or 0x21) into 256 dB values."""
    linear, _ = _decode_linear_words(block, bank)
    return _linear_to_db(linear, bank)


def encode_record_bank(curve: Sequence[float]) -> dict[str, Any] | None:
    """Encode/decode the candidate 0x21 record through the shipping codec."""
    try:
        values = list(float(v) for v in curve)
    except (TypeError, ValueError):
        return None
    if len(values) != BIN_COUNT or any(not math.isfinite(v) for v in values):
        return None
    try:
        bins = br.db_to_bins(values)
        if any(abs(b) == 0.0 for b in bins):
            return None
        block = br.computed_block(bins)
        check = br._bank_checks(block, block, 0x21, bins, "dense drive record")
        linear, header = _decode_linear_words(block, 0x21)
        decoded = _linear_to_db(linear, 0x21)
    except (br.BuildError, ValueError, OverflowError, CompositionRefusal):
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


def encode_drive_bank(requested_db: Sequence[float]) -> dict[str, Any] | None:
    """Encode/decode the requested 0x11 drive vector through the shipping codec."""
    try:
        values = [float(v) for v in requested_db]
    except (TypeError, ValueError):
        return None
    if len(values) != BIN_COUNT or any(not math.isfinite(v) for v in values):
        return None
    try:
        bins = br.db_to_bins(values)
        block = br.computed_block(bins)
        check = br._bank_checks(block, block, 0x11, bins, "dense drive")
        linear, header = _decode_linear_words(block, 0x11)
        decoded = _linear_to_db(linear, 0x11)
    except (br.BuildError, ValueError, OverflowError, CompositionRefusal):
        return None
    stock_bins = (0, 1) + tuple(range(48, 256))
    if any(abs(decoded[k]) > 1.0e-9 for k in stock_bins):
        return None
    quant = check["bins"]
    if quant["rms_db_vs_request"] > MAX_RECORD_RMS_ERROR_DB:
        return None
    max_err = max(abs(decoded[k] - values[k]) for k in range(BIN_COUNT))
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


@dataclass(frozen=True, kw_only=True)
class RecordProtectionResult:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    requested_curve_db: tuple[float, ...] | None
    used_curve_db: tuple[float, ...] | None
    decoded_record_db: tuple[float, ...] | None
    block_sha256: str | None
    requested_protection: Mapping[str, Any] | None
    used_protection: Mapping[str, Any] | None
    decoded_protection: Mapping[str, Any] | None
    shipping_upper_band_cap: bool
    lab_only_upper_band_cap: bool
    shipping_protection_compliant: bool | None
    cap_edits: tuple[Mapping[str, Any], ...]
    cap_provenance: Mapping[str, Any]
    max_request_decode_error_db: float | None
    quantization_rms_db_vs_request: float | None
    reproducible_twice: bool | None
    requested_count: int
    decoded_count: int | None
    level_offset_db: float
    shelf_db: float

    @property
    def status_supported(self) -> bool:
        return self.status == "supported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "reasons": list(self.reasons),
            "requested_curve_db": (None if self.requested_curve_db is None
                                   else list(self.requested_curve_db)),
            "used_curve_db": (None if self.used_curve_db is None
                              else list(self.used_curve_db)),
            "decoded_record_db": (None if self.decoded_record_db is None
                                  else list(self.decoded_record_db)),
            "block_sha256": self.block_sha256,
            "requested_protection": dict(self.requested_protection or {}),
            "used_protection": dict(self.used_protection or {}),
            "decoded_protection": dict(self.decoded_protection or {}),
            "shipping_upper_band_cap": self.shipping_upper_band_cap,
            "lab_only_upper_band_cap": self.lab_only_upper_band_cap,
            "shipping_protection_compliant": self.shipping_protection_compliant,
            "cap_edits": [dict(e) for e in self.cap_edits],
            "cap_provenance": dict(self.cap_provenance),
            "max_request_decode_error_db": self.max_request_decode_error_db,
            "quantization_rms_db_vs_request": self.quantization_rms_db_vs_request,
            "reproducible_twice": self.reproducible_twice,
            "requested_count": self.requested_count,
            "decoded_count": self.decoded_count,
            "level_offset_db": self.level_offset_db,
            "shelf_db": self.shelf_db,
        }


def compose_protected_record(
    target_db: Sequence[float],
    neutral_base_db: Sequence[float],
    predicted_delta_db: Sequence[float], *,
    level_offset_db: float = CLEAN_OFFSETS[0],
    shelf_db: float = CLEAN_OFFSETS[1],
    allow_shipping_upper_cap: bool = True,
) -> RecordProtectionResult:
    """Compose the clean-offset record and apply/check the shipping protection.

    Returns a typed result with ``status`` ``"supported"`` or ``"refused"``.
    Requested, used, and decoded curves, protection snapshots (including the
    distinct 26 dB threshold and 42 dB ceiling), and every protective edit are
    retained on refusal as well as success.
    """
    try:
        offsets = (float(level_offset_db), float(shelf_db))
    except (TypeError, ValueError):
        offsets = (float("nan"), float("nan"))
    clean_offset_ok = (
        math.isfinite(offsets[0]) and math.isfinite(offsets[1])
        and offsets == CLEAN_OFFSETS
    )
    requested = None
    if clean_offset_ok:
        try:
            requested = tuple(compose_record_curve(
                target_db, neutral_base_db, predicted_delta_db,
                level_offset_db=offsets[0], shelf_db=offsets[1]))
        except CompositionRefusal:
            raise
    reasons: list[str] = []

    def refuse(reason: str, *extra: str, **updates: Any) -> RecordProtectionResult:
        vals: dict[str, Any] = dict(
            requested_curve_db=requested,
            used_curve_db=None,
            decoded_record_db=None,
            block_sha256=None,
            requested_protection=None,
            used_protection=None,
            decoded_protection=None,
            shipping_upper_band_cap=False,
            lab_only_upper_band_cap=False,
            shipping_protection_compliant=None,
            cap_edits=(),
            cap_provenance={"cap_policy": "none"},
            max_request_decode_error_db=None,
            quantization_rms_db_vs_request=None,
            reproducible_twice=None,
            requested_count=0,
            decoded_count=None,
            level_offset_db=float(offsets[0]),
            shelf_db=float(offsets[1]),
        )
        vals.update(updates)
        all_reasons = tuple(dict.fromkeys((reason,) + extra))
        return RecordProtectionResult(status="refused", reason=reason,
                                      reasons=all_reasons, **vals)

    if not clean_offset_ok:
        return refuse("unexpected_clean_offsets", "nonfinite_clean_offsets"
                      if not (math.isfinite(offsets[0]) and math.isfinite(offsets[1]))
                      else f"got_{offsets[0]}_{offsets[1]}")
    assert requested is not None
    pre_req = protection_info(requested)
    used = list(requested)
    cap_edits: list[dict[str, Any]] = []
    shipping_cap_applied = False
    cap_prov: dict[str, Any] = {
        "cap_policy": "no_cap_default_shipping_protection",
        "limit_db": SHIPPING_UPPER_CAP_LIMIT_DB,
        "frequency_hz": SHIPPING_UPPER_CAP_FREQUENCY_HZ,
        "requested_safe": bool(pre_req.get("safe")),
    }
    if not pre_req.get("safe"):
        gt26 = [k for k in range(1, BIN_COUNT) if requested[k] > PROTECTION_PEAK_LIMIT_DB]
        above11k = bool(gt26) and all(
            k * BIN_HZ >= SHIPPING_UPPER_CAP_FREQUENCY_HZ for k in gt26)
        cap_prov["requested_gt26_bins"] = [
            {"k": k, "hz": k * BIN_HZ, "db": requested[k]} for k in gt26
        ]
        cap_prov["gt26_exclusively_at_or_above_11khz"] = above11k
        # The 42 dB representation ceiling is a hard representability limit
        # independent of the 26 dB candidate protection policy/cap.
        if (pre_req.get("max_non_dc_db") is not None
                and pre_req["max_non_dc_db"] > REPRESENTATION_CEILING_DB):
            return refuse("candidate_record_range_exceeded",
                          requested_protection=pre_req,
                          cap_provenance=cap_prov,
                          requested_count=len(requested))
        if allow_shipping_upper_cap and above11k:
            for k in range(1, BIN_COUNT):
                if k * BIN_HZ >= SHIPPING_UPPER_CAP_FREQUENCY_HZ \
                        and used[k] > SHIPPING_UPPER_CAP_LIMIT_DB:
                    cap_edits.append({"k": k, "hz": k * BIN_HZ,
                                      "before": used[k],
                                      "after": SHIPPING_UPPER_CAP_LIMIT_DB})
                    used[k] = SHIPPING_UPPER_CAP_LIMIT_DB
            shipping_cap_applied = True
            cap_prov["cap_policy"] = "shipping_upper_band_cap_ge_11khz_26db"
            cap_prov["limit_db"] = SHIPPING_UPPER_CAP_LIMIT_DB
            cap_prov["frequency_hz"] = SHIPPING_UPPER_CAP_FREQUENCY_HZ
            cap_prov["shipping_upper_band_cap_applied"] = True
            cap_prov["cap_rule"] = (
                "Shipping protection cap: bins at or above 11 kHz capped to the "
                "26.0 dB shipping peak limit; no low-frequency cut, makeup or volume change")
            pre_used = protection_info(used)
            if not pre_used.get("safe"):
                return refuse("candidate_protection_required",
                              "shipping_cap_did_not_satisfy_policy",
                              requested_protection=pre_req,
                              cap_provenance=cap_prov,
                              cap_edits=tuple(cap_edits),
                              requested_count=len(requested))
        else:
            reason = "candidate_protection_required"
            if not allow_shipping_upper_cap and above11k:
                reasons.append("shipping_upper_band_cap_disabled")
            return refuse(reason, *reasons,
                          requested_protection=pre_req,
                          cap_provenance=cap_prov,
                          requested_count=len(requested))
    else:
        pre_used = dict(pre_req)
        cap_prov["shipping_upper_band_cap_applied"] = False

    used_tuple = tuple(float(v) for v in used)
    if len(used_tuple) != BIN_COUNT:
        return refuse("record_shape_invalid", requested_protection=pre_req,
                      requested_count=len(requested))
    enc = encode_record_bank(list(used_tuple))
    if enc is None:
        return refuse("candidate_record_encoding_error",
                      "decoded_record_protection_failure",
                      requested_protection=pre_req, used_protection=pre_used,
                      cap_provenance=cap_prov,
                      shipping_upper_band_cap=shipping_cap_applied,
                      cap_edits=tuple(cap_edits), requested_count=len(requested))
    enc2 = encode_record_bank(list(used_tuple))
    decoded = tuple(float(v) for v in enc["decoded_db"])
    if len(decoded) != BIN_COUNT:
        return refuse("record_shape_invalid", requested_protection=pre_req,
                      used_protection=pre_used, requested_count=len(requested))
    post = protection_info(decoded)
    max_err = max(abs(decoded[k] - used_tuple[k]) for k in range(BIN_COUNT))
    block_sha = hashlib.sha256(enc["block"]).hexdigest()
    quant = enc["check"]["bins"]
    reproducible = bool(enc2 is not None
                        and hashlib.sha256(enc2["block"]).hexdigest() == block_sha)
    shipping_ok = bool(post.get("safe"))
    cap_prov = dict(cap_prov)
    cap_prov.update({
        "lab_only_upper_band_cap": False,
        "shipping_upper_band_cap": bool(shipping_cap_applied),
        "cap_edits_count": len(cap_edits),
        "shipping_protection_compliant": shipping_ok,
        "decoded_safe": bool(post.get("safe")),
    })
    if not post.get("safe") or not reproducible:
        return refuse("decoded_record_protection_failure",
                      requested_protection=pre_req, used_protection=pre_used,
                      decoded_protection=post,
                      shipping_upper_band_cap=shipping_cap_applied,
                      cap_provenance=cap_prov, cap_edits=tuple(cap_edits),
                      shipping_protection_compliant=False,
                      requested_curve_db=requested, used_curve_db=used_tuple,
                      decoded_record_db=decoded, block_sha256=block_sha,
                      max_request_decode_error_db=max_err,
                      quantization_rms_db_vs_request=quant.get("rms_db_vs_request"),
                      reproducible_twice=reproducible,
                      requested_count=len(requested), decoded_count=len(decoded))
    return RecordProtectionResult(
        status="supported", reason=None, reasons=(),
        requested_curve_db=requested, used_curve_db=used_tuple,
        decoded_record_db=decoded, block_sha256=block_sha,
        requested_protection=pre_req, used_protection=pre_used,
        decoded_protection=post,
        shipping_upper_band_cap=shipping_cap_applied,
        lab_only_upper_band_cap=False,
        shipping_protection_compliant=shipping_ok,
        cap_edits=tuple(cap_edits), cap_provenance=cap_prov,
        max_request_decode_error_db=max_err,
        quantization_rms_db_vs_request=quant.get("rms_db_vs_request"),
        reproducible_twice=reproducible, requested_count=len(requested),
        decoded_count=len(decoded), level_offset_db=offsets[0],
        shelf_db=offsets[1],
    )


__all__ = [
    "MAX_DRIVE_DECODE_ERROR_DB",
    "MAX_RECORD_RMS_ERROR_DB",
    "PROTECTION_PEAK_LIMIT_DB",
    "REPRESENTATION_CEILING_DB",
    "RecordProtectionResult",
    "SHIPPING_UPPER_CAP_FREQUENCY_HZ",
    "SHIPPING_UPPER_CAP_LIMIT_DB",
    "compose_protected_record",
    "decode_bank_db",
    "encode_drive_bank",
    "encode_record_bank",
    "protection_info",
    "record_peak_db",
]


# --------------------------------------------------------------------------- drive input validation
def validate_drive_input(inputs: CompositionInputs) -> tuple[list[float], dict[str, Any]]:
    drive = inputs.drive
    if drive is None or drive.status != "supported":
        raise CompositionRefusal(
            "no_computable_estimate", stage="drive",
            detail="the pre-amp drive estimate is unavailable or unsupported",
            details={"reason": getattr(drive, "reason", None)})
    if drive.requested_drive_db is None:
        raise CompositionRefusal("no_computable_estimate", stage="drive",
                                 detail="the requested drive vector is missing")
    try:
        requested = list(validate_spectrum(drive.requested_drive_db, "requested_drive_db"))
    except CompositionRefusal as exc:
        raise CompositionRefusal("invalid_drive", stage="drive",
                                 detail=exc.detail, cause=exc.cause) from exc
    encoded = encode_drive_bank(requested)
    if encoded is None:
        raise CompositionRefusal(
            "drive_encoding_error", stage="drive",
            detail="requested drive does not encode/quantise in the 0x11 bank")
    if getattr(drive, "block_sha256", None) is not None:
        computed_block_sha = hashlib.sha256(encoded["block"]).hexdigest()
        if str(drive.block_sha256).lower() != computed_block_sha:
            raise CompositionRefusal(
                "decoded_drive_mismatch", stage="drive",
                detail="supplied drive block digest differs from the shipping codec encoding",
                details={"supplied": drive.block_sha256, "computed": computed_block_sha})
    if drive.decoded_drive_db is not None:
        try:
            supplied_decoded = list(validate_spectrum(drive.decoded_drive_db,
                                                      "decoded_drive_db"))
        except CompositionRefusal as exc:
            raise CompositionRefusal("inconsistent_drive_contract", stage="drive",
                                     detail=exc.detail) from exc
        worst = max(abs(encoded["decoded_db"][k] - supplied_decoded[k])
                    for k in range(BIN_COUNT))
        if worst > 1.0e-9:
            raise CompositionRefusal(
                "inconsistent_drive_contract", stage="drive",
                detail="supplied decoded drive differs from the codec decode of the requested drive",
                details={"max_abs_diff": worst})
    return requested, encoded
