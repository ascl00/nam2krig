"""Pure record composition arithmetic for the single-cell converter.

Extracted from the legacy :mod:`nam2krig.record` arithmetic with the same bin
conventions: bin 0 is the 0 dB DC placeholder, bins 1-255 are rounded to six
decimals, and the calibrated neutral response plus predicted drive change is
subtracted from the calibrated NAM target exactly once:

``R[k] = target[k] - (neutral_base[k] + predicted_delta[k]) + offset + shelf[k]``

No file access, rendering, eligibility or policy decision lives here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..dense_types import neutral_settings_fingerprint
from .errors import CompositionRefusal
from .. import contracts as a
from ..contracts import RUNTIME_VERIFICATION_SCOPE
from ..io_utils import jsonable as _jsonable, sha256_file as _sha_file
from ..kemper import banks as bank_builder
from ..kemper import banks as cabinet_ops
from ..kemper import container as container_ops
from ..kemper import metadata as metadata_ops
from ..kemper.codec import parse_krig_events
from .contracts import CompositionInputs, RigMetadata, ZERO_BANK_SHA256
from .operating_point import (
    DS_BASE, FIXED_AMP_VOLUME, FIXED_DEFINITION, FIXED_RIG_VOLUME,
    SHIPPED_GATE_PLAYBACK, UNIT_1408_0_EXPECTED, ControlAdjustment,
    apply_linked_law, delivery_refusal_reason,
)
from .warnings import coerce_warning, warning_to_dict

BIN_COUNT = 256
BIN_HZ = 44100.0 / 512.0
CLEAN_OFFSETS = (0.0, 0.0)

FIELD_MIN = 0
FIELD_MAX = 16383
DIRECT_AMP_CUT_DB = 8.0
DIRECT_RIG_MAKEUP_DB = 8.0
AMP_UNITS_PER_DB = 700.0
RIG_UNITS_PER_DB = 8192.0 / 12.0


def _validate_curve(values: Sequence[float], label: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} must be a 256-bin sequence")
    if len(values) != BIN_COUNT:
        raise CompositionRefusal("invalid_spectrum", stage="record",
                                 detail=f"{label} has {len(values)} bins, expected 256")
    out: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or value is None:
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is not a finite number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is not numeric") from None
        if not math.isfinite(number):
            raise CompositionRefusal("invalid_spectrum", stage="record",
                                     detail=f"{label}[{index}] is non-finite")
        out.append(number)
    return out


def validate_spectrum(values: Sequence[float], label: str) -> tuple[float, ...]:
    """Validate a finite 256-bin spectrum and return it as an immutable tuple."""
    return tuple(_validate_curve(values, label))


def _shelf_curve(shelf_db: float) -> list[float]:
    """The legacy shelf curve, reproduced locally (0 below 2 kHz, cut above 4 kHz)."""
    if shelf_db == 0.0:
        return [0.0] * BIN_COUNT
    out: list[float] = []
    for k in range(BIN_COUNT):
        f = k * BIN_HZ
        if k == 0 or f <= 2000.0:
            out.append(0.0)
        elif f >= 4000.0:
            out.append(float(shelf_db))
        else:
            t = ((math.log(f) - math.log(2000.0))
                 / (math.log(4000.0) - math.log(2000.0)))
            out.append(float(shelf_db) * 0.5 * (1.0 - math.cos(math.pi * t)))
    return out


def compose_record_curve(target_db: Sequence[float],
                         neutral_base_db: Sequence[float],
                         predicted_delta_db: Sequence[float], *,
                         level_offset_db: float = 0.0,
                         shelf_db: float = 0.0) -> list[float]:
    """Compose the 256-bin record request in the frozen order and rounding.

    The target is the calibrated NAM spectrum (Direct has already had K1
    applied by the caller when applicable).  ``neutral_base_db`` already
    contains the physical cabinet contribution exactly once; ``predicted_delta_db``
    is the predicted driven-minus-neutral change.
    """
    target = _validate_curve(target_db, "target")
    base = _validate_curve(neutral_base_db, "neutral_base")
    delta = _validate_curve(predicted_delta_db, "predicted_delta")
    offset = float(level_offset_db)
    shelf_value = float(shelf_db)
    if not (math.isfinite(offset) and math.isfinite(shelf_value)):
        raise CompositionRefusal("invalid_record_offsets", stage="record",
                                 detail="clean offsets must be finite")
    shelf = _shelf_curve(shelf_value)
    flat = [0.0] + [base[k] + delta[k] for k in range(1, BIN_COUNT)]
    out = [0.0]
    for k in range(1, BIN_COUNT):
        value = target[k] - flat[k] + offset + shelf[k]
        out.append(round(value, 6))
    out[0] = 0.0
    return out




# --------------------------------------------------------------------------- Direct-route transforms (K1/O1)
DIRECT_ASSET_SCHEMA = "nam2krig.direct-rig-assets/1"


O1_M_SHA256 = "22e5f359d8d13930a47d4063ff2ef3a8ab12a33d62ee9dff8fa6834128ac2708"


K1_KNEE_BIN = 128


K1_GAMMA = 1.0


K1_MARGIN_DB = 3.0


K1_SMOOTH_WIDTH_BINS = 0


K1_FLOOR_DB = -120.0


@dataclass(frozen=True, kw_only=True)
class DirectAssets:
    asset_sha256: str
    k1_params: dict[str, Any]
    o1_m_db: tuple[float, ...]
    provenance: dict[str, Any]


def _sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"Direct calibration asset is unreadable: {path}",
                                 cause=str(exc)) from exc


def load_direct_assets(path: str | Path, expected_sha256: str) -> DirectAssets:
    asset_path = Path(path)
    if not asset_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"Direct calibration asset not found: {asset_path}")
    digest = _sha256_file(asset_path)
    if digest != expected_sha256:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset digest mismatch",
                                 details={"expected": expected_sha256, "actual": digest})
    try:
        raw = json.loads(asset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset is not valid JSON",
                                 cause=str(exc)) from exc
    if not isinstance(raw, dict) or raw.get("schema") != DIRECT_ASSET_SCHEMA:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset schema mismatch")
    if raw.get("applies_only_to_route") != "Direct":
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset applies to another route")
    k1 = raw.get("k1")
    o1 = raw.get("o1")
    if not isinstance(k1, dict) or not isinstance(o1, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset lacks k1/o1 blocks")
    params = {
        "mechanism": k1.get("mechanism"),
        "knee_bin": k1.get("knee_bin"),
        "gamma": k1.get("gamma"),
        "smooth_width_bins": k1.get("smooth_width_bins"),
        "margin_db": k1.get("margin_db"),
    }
    if params != {
        "mechanism": "K1",
        "knee_bin": K1_KNEE_BIN,
        "gamma": K1_GAMMA,
        "smooth_width_bins": K1_SMOOTH_WIDTH_BINS,
        "margin_db": K1_MARGIN_DB,
    }:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct K1 parameters differ from the validated K1 asset")
    m_raw = o1.get("m_db")
    if not isinstance(m_raw, list) or len(m_raw) != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct O1 library curve must contain 255 values")
    m_values: list[float] = []
    for index, value in enumerate(m_raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"Direct O1 curve value {index} is not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"Direct O1 curve value {index} is non-finite")
        m_values.append(number)
    if o1.get("m_sha256") != O1_M_SHA256 or o1.get("bin_k_start") != 1 \
            or o1.get("bin_k_end") != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct O1 asset identity metadata mismatch")
    provenance = raw.get("provenance")
    if not isinstance(provenance, dict):
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="Direct calibration asset lacks provenance")
    return DirectAssets(
        asset_sha256=digest,
        k1_params=params,
        o1_m_db=tuple(m_values),
        provenance=dict(provenance),
    )


def apply_k1(target_db: Sequence[float], neutral_base_db: Sequence[float],
             predicted_delta_db: Sequence[float], effective_gain: int,
             route: str) -> list[float]:
    """Apply the frozen 89K K1 p_nam-rolloff shelf once for the Direct route.

    Below the knee and for every non-Direct route the target is returned
    bit-identically unchanged.  For Direct the shelf is a non-positive
    attenuation above ``knee_bin`` with the frozen dead-band margin and hard
    no-boost ceiling ``p_nam + margin``.
    """
    p = list(validate_spectrum(target_db, "target_spectrum_db"))
    if str(route or "").lower() != "direct":
        return list(p)
    # The base/delta arguments are part of the frozen K1 call signature; K1
    # itself depends only on p_nam and the validated parameters.
    validate_spectrum(neutral_base_db, "neutral_base_db")
    validate_spectrum(predicted_delta_db, "predicted_delta_db")
    knee = K1_KNEE_BIN
    margin = K1_MARGIN_DB
    floor = K1_FLOOR_DB
    ref = p[knee]
    out = list(p)
    for k in range(knee, BIN_COUNT):
        raw = K1_GAMMA * max(0.0, ref - p[k])
        raw = max(0.0, raw - margin)
        if raw <= 0.0:
            continue
        shelf = raw
        cand = max(floor, p[k] - shelf)
        cand = min(cand, p[k] + margin)
        out[k] = min(p[k], cand)
    out[0] = p[0]
    return out


def o1_requested_drive(k1_requested_db: Sequence[float],
                       o1_m_db: Sequence[float]) -> list[float]:
    """Apply the frozen 89O O1 upper-drive edit to the pre-O1 requested vector.

    Requires the K1 input's upper drive k93..255 to be zero (a non-zero input
    would mean a double O1 or non-K1 source and is refused).  The library curve
    is non-positive-capped; k93..104 is cosine-eased from the start.
    """
    k1_req = _validate_length(k1_requested_db)
    if len(o1_m_db) != 255:
        raise CompositionRefusal("corrupt_required_asset", stage="o1_edit",
                                 detail="O1 library curve must have 255 values")
    m = [float(v) for v in o1_m_db]
    if any(not math.isfinite(v) for v in m):
        raise CompositionRefusal("corrupt_required_asset", stage="o1_edit",
                                 detail="O1 library curve contains non-finite values")
    if max(abs(k1_req[k]) for k in range(93, BIN_COUNT)) > 1.0e-9:
        raise CompositionRefusal("direct_o1_invalid", stage="o1_edit",
                                 detail="K1 requested drive k93..255 is not zero (double O1 or "
                                        "non-K1 input); refusing the O1 edit")
    weights = [1.0] * 255
    for k in range(1, 256):
        if 93 <= k <= 104:
            weights[k - 1] = 0.5 - 0.5 * math.cos(math.pi * (k - 92) / 12.0)
        elif k < 93:
            weights[k - 1] = 0.0
    out = list(k1_req)
    for k in range(93, BIN_COUNT):
        out[k] = min(0.0, m[k - 1]) * weights[k - 1]
    if out[:93] != k1_req[:93]:
        raise CompositionRefusal("unresolved_unsafe_result", stage="o1_edit",
                                 detail="O1 edit changed bins below k93")
    return out


def _validate_length(values: Sequence[float]) -> list[float]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                 detail="drive vector must be a 256-bin sequence")
    if len(values) != BIN_COUNT:
        raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                 detail=f"drive vector has {len(values)} bins, expected 256")
    out: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or value is None:
            raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                     detail=f"drive bin {index} is not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise CompositionRefusal("invalid_drive", stage="o1_edit",
                                     detail=f"drive bin {index} is non-finite")
        out.append(number)
    return out

# --------------------------------------------------------------------------- Direct volume redistribution
@dataclass(frozen=True, kw_only=True)
class DirectVolumeResult:
    amp_volume: int
    rig_volume: int
    amp_before: int
    rig_before: int
    amp_cut_db: float
    rig_makeup_db: float
    label: str
    adjustment: ControlAdjustment

    def to_dict(self) -> dict[str, Any]:
        return {
            "amp_volume": self.amp_volume,
            "rig_volume": self.rig_volume,
            "amp_before": self.amp_before,
            "rig_before": self.rig_before,
            "amp_cut_db": self.amp_cut_db,
            "rig_makeup_db": self.rig_makeup_db,
            "label": self.label,
            "adjustment": self.adjustment.to_dict(),
        }


def _round_half_up_float(x: float) -> int:
    if not math.isfinite(x):
        raise CompositionRefusal("invalid_control", stage="volume_protection",
                                 detail="volume cut/makeup must be finite")
    return int(math.floor(x + 0.5))


def redistribute_direct_volumes(
    *,
    amp_before: int = FIXED_AMP_VOLUME,
    rig_before: int = FIXED_RIG_VOLUME,
    amp_cut_db: float = DIRECT_AMP_CUT_DB,
    rig_makeup_db: float = DIRECT_RIG_MAKEUP_DB,
    gate: int = SHIPPED_GATE_PLAYBACK,
    route: tuple[int, int, int] | list[int] = (1, 1, 0),
    unit_1408_0: int = UNIT_1408_0_EXPECTED,
    cabinet_banks_zero: bool = True,
    gear_type_is_pedal: bool = False,
) -> DirectVolumeResult:
    """The validated 90C Direct pair M (Amp -8 dB / Rig +8 dB), no clamp."""
    if amp_before != FIXED_AMP_VOLUME or rig_before != FIXED_RIG_VOLUME:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires the frozen clean "
                                        "parent volumes 7160/8192")
    if gate != SHIPPED_GATE_PLAYBACK:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires gate 10100")
    if list(route) != [1, 1, 0]:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct volume redistribution never applies to C80")
    if unit_1408_0 != UNIT_1408_0_EXPECTED or not cabinet_banks_zero:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="Direct redistribution requires unit 1408:0=1 and zero "
                                        "cabinet banks")
    if gear_type_is_pedal:
        raise CompositionRefusal("incompatible_explicit_request", stage="volume_protection",
                                 detail="pedal captures are outside the validated Direct volume pair")
    if amp_cut_db < 0 or rig_makeup_db < 0:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="negative attenuation/makeup is not a supported arm")
    amp = amp_before - _round_half_up_float(AMP_UNITS_PER_DB * amp_cut_db)
    rig = rig_before + _round_half_up_float(RIG_UNITS_PER_DB * rig_makeup_db)
    if amp < FIELD_MIN:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="Amp Volume would fall below 0; no clamp is permitted")
    if not (FIELD_MIN <= rig <= FIELD_MAX):
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="Rig Volume would leave the 14-bit field; no clamp is permitted")
    if rig == FIELD_MAX:
        raise CompositionRefusal("control_out_of_physical_range", stage="volume_protection",
                                 detail="maxed Rig Volume is refused")
    label = ("M" if (amp_cut_db, rig_makeup_db) == (8.0, 8.0)
             else "P" if (amp_cut_db, rig_makeup_db) == (6.0, 6.0) else "custom")
    adjustment = ControlAdjustment(
        code="volume_redistribution",
        control="amp_volume+rig_volume",
        requested={"amp_volume": amp_before, "rig_volume": rig_before},
        applied={"amp_volume": int(amp), "rig_volume": int(rig)},
        legal_basis=("validated Task 90C Direct pair M: Amp -8 dB at 700 units/dB, "
                     "Rig +8 dB at 8192/12 units/dB, half-up rounding, no clamp"),
        recomputed={
            "amp_cut_db": float(amp_cut_db),
            "rig_makeup_db": float(rig_makeup_db),
            "label": label,
        },
        detail=(f"Direct protective volume redistribution {amp_before}/{rig_before} -> "
                f"{amp}/{rig} (pair {label})"),
    )
    return DirectVolumeResult(
        amp_volume=int(amp), rig_volume=int(rig),
        amp_before=int(amp_before), rig_before=int(rig_before),
        amp_cut_db=float(amp_cut_db), rig_makeup_db=float(rig_makeup_db),
        label=label, adjustment=adjustment,
    )

__all__ = [name for name in globals() if not name.startswith("__")]

from .predictor import validate_prediction_input

# --------------------------------------------------------------------------- composition / protection / read-back
def _curve_sha(values: Sequence[float] | None) -> str | None:
    if values is None:
        return None
    import hashlib as _hashlib
    import json as _json
    return _hashlib.sha256(
        _json.dumps([float(v) for v in values], separators=(",", ":")).encode()
    ).hexdigest()


ROUTE_CONTROLS: dict[str, tuple[int, int, int]] = {
    "C80": (1, 1, 1),
    "Direct": (1, 1, 0),
}


KNOWN_OPERATIONS = ("K1", "volume_redistribution", "O1")


def _coerce_warning(item: Any) -> a.Warning:
    return coerce_warning(item, default_stage="outcome")


@dataclass(frozen=True, kw_only=True)
class CompositionOutcome:
    status: str
    route: str
    effective_gain: int
    written_gain: int
    ds: int
    definition: int
    gate: int
    amp_volume: int
    rig_volume: int
    route_controls: tuple[int, int, int]
    unit_1408_0: int
    rig_path: str
    rig_sha256: str
    rig_bytes: int
    pre_o1_rig_sha256: str | None
    bank_sha256: Mapping[str, str]
    warnings: tuple[Any, ...]
    adjustments: tuple[ControlAdjustment, ...]
    protection_edits: tuple[Mapping[str, Any], ...]
    requested_controls: Mapping[str, Any]
    applied_controls: Mapping[str, Any]
    drive: Mapping[str, Any]
    record: Mapping[str, Any]
    verification: Mapping[str, Any]
    operations_applied: tuple[str, ...]
    transform_counts: Mapping[str, int]
    metadata: Mapping[str, Any]
    cabinet: Mapping[str, Any]
    runtime_verification_scope: str = RUNTIME_VERIFICATION_SCOPE

    def to_dict(self) -> dict[str, Any]:
        return _jsonable({
            "status": self.status,
            "route": self.route,
            "effective_gain": self.effective_gain,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
            "gate": self.gate,
            "amp_volume": self.amp_volume,
            "rig_volume": self.rig_volume,
            "route_controls": list(self.route_controls),
            "unit_1408_0": self.unit_1408_0,
            "rig_path": self.rig_path,
            "rig_sha256": self.rig_sha256,
            "rig_bytes": self.rig_bytes,
            "pre_o1_rig_sha256": self.pre_o1_rig_sha256,
            "bank_sha256": dict(self.bank_sha256),
            "warnings": [warning_to_dict(w) for w in self.warnings],
            "adjustments": [a.to_dict() for a in self.adjustments],
            "protection_edits": [dict(e) for e in self.protection_edits],
            "requested_controls": dict(self.requested_controls),
            "applied_controls": dict(self.applied_controls),
            "drive": dict(self.drive),
            "record": dict(self.record),
            "verification": dict(self.verification),
            "operations_applied": list(self.operations_applied),
            "transform_counts": dict(self.transform_counts),
            "metadata": dict(self.metadata),
            "cabinet": dict(self.cabinet),
            "runtime_verification_scope": self.runtime_verification_scope,
            "runtime_checks_measure_internal_dsp_clipping": False,
        })

    def outcome_contract(self) -> a.OutcomeContract:
        """The validated Task 93A terminal outcome for this successful build."""
        contract = a.OutcomeContract(
            status=("warning" if self.warnings else "normal"),
            warnings=tuple(self.warnings),
            refusal=None,
            route=self.route,
            output_path=self.rig_path,
            output_sha256=self.rig_sha256,
            verification_ok=True,
            reason=None,
        )
        contract.validate()
        return contract

    def protections_contract(self) -> a.ProtectionsContract:
        """The validated Task 93A protections record for this build."""
        from .protection import PROTECTION_PEAK_LIMIT_DB, REPRESENTATION_CEILING_DB
        rec = self.record
        edits = tuple(
            a.ProtectionEdit(
                k=int(e["k"]), hz=float(e["hz"]), before=float(e["before"]),
                after=float(e["after"]),
                rule="shipping_upper_band_cap_ge_11khz_26db",
            )
            for e in rec.get("cap_edits", ())
        )
        volume_edits: list[a.VolumeEdit] = []
        for edit in self.protection_edits:
            if edit.get("kind") != "volume_redistribution":
                continue
            before = edit["before"]
            after = edit["after"]
            for unit, index, key in ((1280, 3, "amp_volume"), (513, 0, "rig_volume")):
                b = int(before[key])
                af = int(after[key])
                volume_edits.append(a.VolumeEdit(
                    unit=unit, index=index, before=b, requested=af, after=af,
                    rule="direct_volume_redistribution_pair_M", saturated=False,
                ))
        requested_protection = rec.get("requested_protection") or {}
        used_protection = rec.get("used_protection") or {}
        decoded_protection = rec.get("decoded_protection") or {}
        requested = rec.get("requested_curve_db")
        used = rec.get("used_curve_db")
        decoded = rec.get("decoded_curve_db")
        contract = a.ProtectionsContract(
            status="supported",
            route=self.route,
            record_ceiling_db=float(REPRESENTATION_CEILING_DB),
            protection_peak_limit_db=float(PROTECTION_PEAK_LIMIT_DB),
            requested_curve_256_db=(None if requested is None else tuple(float(v) for v in requested)),
            used_curve_256_db=(None if used is None else tuple(float(v) for v in used)),
            decoded_curve_256_db=(None if decoded is None else tuple(float(v) for v in decoded)),
            requested_sha256=rec.get("requested_curve_sha256"),
            used_sha256=rec.get("used_curve_sha256"),
            decoded_sha256=rec.get("decoded_curve_sha256"),
            requested_peak_db=requested_protection.get("peak_db"),
            requested_max_non_dc_db=requested_protection.get("max_non_dc_db"),
            requested_safe=bool(requested_protection.get("safe")),
            used_safe=(None if not used_protection else bool(used_protection.get("safe"))),
            decoded_safe=(None if not decoded_protection else bool(decoded_protection.get("safe"))),
            shipping_protection_compliant=rec.get("shipping_protection_compliant"),
            shipping_upper_cap_applied=bool(rec.get("shipping_upper_band_cap")),
            lab_only_upper_cap=False,
            edits=edits,
            volume_edits=tuple(volume_edits),
            range_fit_applied=False,
            warnings=(),
            reason=None,
        )
        contract.validate()
        return contract


_A_STAGE_BY_INTERNAL = {
    "model": "outcome",
    "assets": "outcome",
    "request": "outcome",
    "route": "route",
    "cabinet": "protections",
    "operating_point": "operating_point",
    "prediction": "predicted_response",
    "drive": "decoded_drive",
    "record_protection": "protections",
    "record": "protections",
    "volume_protection": "protections",
    "o1_edit": "protections",
    "build": "verification",
    "decode": "verification",
    "metadata": "verification",
    "verification": "verification",
    "source_rail": "outcome",
    "outcome": "outcome",
}


def _validate_composition_model(inputs: CompositionInputs) -> None:
    model = inputs.model
    if model is None or not getattr(model, "valid", False):
        raise CompositionRefusal("invalid_model", stage="model",
                                 detail="the source model is invalid or unreadable")
    sha = model.model_sha256
    if not isinstance(sha, str) or len(sha) != 64:
        raise CompositionRefusal("invalid_model", stage="model",
                                 detail="the source model identity is missing or malformed")
    try:
        int(sha, 16)
    except ValueError:
        raise CompositionRefusal("invalid_model", stage="model",
                                 detail="the source model identity is not hexadecimal") from None
    if model.model_rate_hz != 48000 or model.grid_rate_hz != 44100:
        raise CompositionRefusal(
            "invalid_rate", stage="model",
            detail=(f"unsupported rate pair: source={model.model_rate_hz!r}, "
                    f"grid={model.grid_rate_hz!r}; expected 48000 -> 44100"))


def _validate_route(inputs: CompositionInputs) -> str:
    route = inputs.route
    if route is None or not getattr(route, "confirmed", False):
        raise CompositionRefusal(
            "indeterminate_route", stage="route",
            detail="the required physical route (Direct or C80) was not confirmed",
            details={"reasons": list(getattr(route, "reasons", ()) or ())})
    value = getattr(route, "route", None)
    if value not in ROUTE_CONTROLS:
        raise CompositionRefusal("indeterminate_route", stage="route",
                                 detail=f"unsupported route {value!r}; expected Direct or C80",
                                 details={"reasons": list(getattr(route, "reasons", ()) or ())})
    return str(value)


def _validate_operations(inputs: CompositionInputs) -> None:
    applied = tuple(inputs.applied_operations or ())
    seen: set[str] = set()
    for name in applied:
        if name not in KNOWN_OPERATIONS:
            raise CompositionRefusal("invalid_contract", stage="request",
                                     detail=f"unknown applied operation {name!r}")
        if name in seen:
            raise CompositionRefusal("duplicate_transform", stage="request",
                                     detail=f"operation {name} appears more than once in the input")
        seen.add(name)
    if seen:
        raise CompositionRefusal(
            "duplicate_transform", stage="request",
            detail=f"refusing to apply already-applied operation(s): {sorted(seen)}")


def _validate_request(inputs: CompositionInputs) -> None:
    request = inputs.explicit_request
    if request.bypass_protection:
        raise CompositionRefusal("incompatible_explicit_request", stage="request",
                                 detail="an explicit request to bypass record/volume protection is refused")
    if request.use_lab_cap:
        raise CompositionRefusal("incompatible_explicit_request", stage="request",
                                 detail="the lab-only upper-band cap is not an approved shipping path")
    if request.manual_controls:
        raise CompositionRefusal(
            "incompatible_explicit_request", stage="request",
            detail="manual control overrides are incompatible with the single-cell composition path",
            details={"controls": sorted(str(k) for k in request.manual_controls)})


def _validate_clean_defaults(clean: container_ops.CleanParentDefaults) -> None:
    if (clean.level_offset_db, clean.shelf_db) != CLEAN_OFFSETS:
        raise CompositionRefusal("unexpected_clean_offsets", stage="assets",
                                 detail=(f"clean offsets are not the frozen (0, 0); "
                                         f"got {(clean.level_offset_db, clean.shelf_db)}"))
    units = clean.param_units
    if units["1280"][3] != FIXED_AMP_VOLUME:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="validated clean parent Amp Volume is not 7160")
    if units["1280"][6] != FIXED_DEFINITION or units["1280"][14] != FIXED_DEFINITION:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="validated clean parent Definition is not 8192")
    if units["1408"][0] != UNIT_1408_0_EXPECTED:
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail="validated clean parent unit 1408:0 is not 1")


def _expected_fingerprint(params: Mapping[int, Sequence[int]],
                          banks: Mapping[int, bytes]) -> str:
    copy_params = {int(unit): [int(v) for v in values]
                   for unit, values in params.items()}
    copy_params[1152][3] = 0
    copy_params[1152][5] = 8192
    return neutral_settings_fingerprint(
        copy_params, {0x31: bytes(banks[0x31]), 0x41: bytes(banks[0x41])})


def _build_expected_params(baseline: Mapping[int, Sequence[int]],
                           clean: container_ops.CleanParentDefaults,
                           *, written_gain: int, ds: int, gate: int,
                           amp_volume: int, rig_volume: int,
                           route_controls: tuple[int, int, int],
                           definition: int) -> tuple[dict[int, list[int]],
                                                     dict[tuple[int, int], int]]:
    expected = {int(unit): [int(v) for v in values] for unit, values in baseline.items()}
    explicit: dict[tuple[int, int], int] = {}
    for unit_key, values in clean.param_units.items():
        unit = int(unit_key)
        expected[unit] = [int(v) for v in values]
        for index, value in enumerate(expected[unit]):
            explicit[(unit, index)] = int(value)
    # Clean-parent linked controls / route / gate / volumes.
    expected[1280][3] = int(amp_volume)
    expected[1280][4] = int(written_gain)
    expected[1280][6] = int(definition)
    expected[1280][13] = int(written_gain)
    expected[1280][14] = int(definition)
    explicit[(1280, 3)] = int(amp_volume)
    explicit[(1280, 4)] = int(written_gain)
    explicit[(1280, 6)] = int(definition)
    explicit[(1280, 13)] = int(written_gain)
    explicit[(1280, 14)] = int(definition)
    expected[1152][3] = int(gate)
    expected[1152][5] = int(ds)
    explicit[(1152, 3)] = int(gate)
    explicit[(1152, 5)] = int(ds)
    expected[1408][0] = int(UNIT_1408_0_EXPECTED)
    explicit[(1408, 0)] = int(UNIT_1408_0_EXPECTED)
    if 513 not in expected:
        expected[513] = [int(rig_volume)]
    expected[513][0] = int(rig_volume)
    explicit[(513, 0)] = int(rig_volume)
    if 1536 not in expected:
        expected[1536] = [int(route_controls[0]), int(route_controls[1]),
                          int(route_controls[2])]
    for index, value in enumerate(route_controls):
        expected[1536][index] = int(value)
        explicit[(1536, index)] = int(value)
    for key, value in clean.cabinet.items():
        unit_s, index_s = str(key).split(":")
        unit, index = int(unit_s), int(index_s)
        if unit == 1536 and index < 3:
            continue  # route controls above always win
        if unit not in expected or index >= len(expected[unit]):
            raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                     detail=f"clean parent cabinet field {key} is out of range")
        expected[unit][index] = int(value)
        explicit[(unit, index)] = int(value)
    return expected, explicit


def _stage_metadata_and_verify(rig_path: Path, metadata: RigMetadata,
                               expectation: Any,
                               baseline_metadata: Mapping[int, str],
                               baseline_instrument: str | None) -> tuple[Any, dict[str, Any]]:
    from ..kemper.verify import VerifyExpectation
    expected_strings = dict(baseline_metadata)
    if metadata.strings is not None:
        for addr, text in metadata.strings.items():
            expected_strings[int(addr)] = str(text)[:120]
    expected_instrument = (metadata.instrument if metadata.instrument is not None
                           else baseline_instrument)
    pre = VerifyExpectation(**{**expectation.__dict__,
                               "expected_metadata": dict(baseline_metadata),
                               "expected_instrument": baseline_instrument})
    first = verify_rig_readback(rig_path, pre)
    writes_metadata = (metadata.strings is not None and len(metadata.strings) > 0) \
        or metadata.instrument is not None
    if writes_metadata:
        metadata_ops.write_metadata(rig_path, metadata)
        post = VerifyExpectation(**{**expectation.__dict__,
                                    "expected_metadata": expected_strings,
                                    "expected_instrument": expected_instrument})
        second = verify_rig_readback(rig_path, post)
        second = {**second, "verified_before_metadata": True,
                  "verified_after_metadata": True}
        return post, second
    return pre, first


def compose(inputs: CompositionInputs, out_path: str | Path, *,
            work_dir: str | Path | None = None) -> CompositionOutcome:
    """Compose, protect, build and verify one rig; publish only after readback."""
    from ..kemper.verify import VerifyExpectation, rig_delta
    from .protection import (
        PROTECTION_PEAK_LIMIT_DB, REPRESENTATION_CEILING_DB,
        compose_protected_record, decode_bank_db, encode_record_bank,
        validate_drive_input,
    )
    out = Path(out_path)
    warnings: list[a.Warning] = [_coerce_warning(w) for w in (inputs.warnings or ())]
    adjustments: list[ControlAdjustment] = []
    protection_edits: list[dict[str, Any]] = []

    def add_warning(warning: a.Warning) -> None:
        warning.validate()
        warnings.append(warning)

    _validate_composition_model(inputs)
    route = _validate_route(inputs)
    _validate_operations(inputs)
    _validate_request(inputs)

    if inputs.rail is not None and inputs.rail.railed:
        if inputs.rail.strict:
            raise CompositionRefusal(
                "strict_rail_failure", stage="outcome",
                detail="the source model output is railed and strict rail handling is enabled",
                details={"peak_dbfs": inputs.rail.peak_dbfs,
                         "detail": inputs.rail.detail},
                warnings=tuple(warnings))
        add_warning(a.Warning(
            code="source_railed",
            stage="observations",
            applicable_range=a.ApplicableRange(
                description="rail detector: delta_db > -1.0 dB for a 6 dB input cut at -20 dB reference"),
            action="continue_with_estimated_linear_record",
            consequence=("The model output may be railed; the linear record may transfer poorly."),
            observed_value=inputs.rail.peak_dbfs,
            observed_unit=("dBFS" if inputs.rail.peak_dbfs is not None else None),
            details=(("detail", str(inputs.rail.detail or "source rail observed")),),
        ))

    # ---- validated assets -------------------------------------------------
    assets = inputs.assets
    calibration = container_ops.load_v2_asset(assets.v2_asset_path,
                                              assets.v2_expected_sha256)
    container_ops.validate_v2_asset_identity(calibration)
    route_obj = calibration.routes.get(route)
    if route_obj is None:
        raise CompositionRefusal("indeterminate_route", stage="route",
                                 detail=f"route {route!r} is not present in the validated asset")
    clean = container_ops.load_clean_parent_defaults(assets.table_path,
                                                     assets.table_expected_sha256)
    _validate_clean_defaults(clean)
    container_ops.load_defaults(assets.defaults_path,
                                assets.defaults_expected_sha256)
    direct_assets = None
    if route == "Direct":
        direct_assets = load_direct_assets(assets.direct_asset_path,
                                           assets.direct_expected_sha256)

    if route == "Direct":
        if inputs.route.cabinet is not None and inputs.route.cabinet.kind != "zero":
            raise CompositionRefusal(
                "incompatible_explicit_request", stage="cabinet",
                detail="Direct route cannot use a non-zero cabinet block")
        cabinet_spec = cabinet_ops.direct_cabinet_spec()
    else:
        if inputs.route.cabinet is not None:
            cabinet_spec = inputs.route.cabinet
        else:
            if assets.c80_expected_sha256 != calibration.c80_sha256:
                raise CompositionRefusal(
                    "corrupt_required_asset", stage="assets",
                    detail="C80 asset digest pin disagrees with the validated calibration asset")
            cabinet_spec = cabinet_ops.default_c80_cabinet_spec(calibration, assets)
    cabinet_ops.validate_explicit_cabinet_request(inputs.explicit_request, route,
                                                  cabinet_spec)
    cabinet_blocks = cabinet_ops.load_cabinet_banks(cabinet_spec)

    # ---- operating point / controls --------------------------------------
    op = inputs.operating_point
    if op is None or op.effective_gain is None:
        raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                 detail="effective Gain E is missing")
    law = apply_linked_law(op.effective_gain)
    # Keep the calibrated DS coordinate for prediction and domain checks.
    # Neutral playback reduces pickup noise. Raising Gain to compensate would
    # restore that noise and consume internal headroom.
    delivery_ds = DS_BASE
    for adjustment in law.adjustments:
        adjustments.append(adjustment)
        add_warning(a.Warning(
            code="legal_control_adjustment",
            stage="operating_point",
            applicable_range=a.ApplicableRange(
                description="14-bit DS field 0..16383",
                low=0.0, high=16383.0, unit="DS", inclusive=True),
            action="apply_documented_legal_adjustment_recompute_and_recheck",
            consequence=("DS was saturated at the legal field maximum and written Gain was "
                         "recomputed from the applied DS; delivery policy is rechecked and may refuse."),
            observed_value=(float(adjustment.requested)
                            if isinstance(adjustment.requested, (int, float)) else None),
            observed_unit="DS",
            details=(("requested_ds", str(adjustment.requested)),
                     ("applied_ds", str(adjustment.applied)),
                     ("written_gain", str(law.written_gain)),
                     ("stable_code", "legal_control_adjustment")),
        ))
    delivery_law = route_obj.operating_law
    refusal = delivery_refusal_reason(
        law,
        delivery_max_e=int(delivery_law.delivery_max_E),
        ds_saturation_start_e=int(delivery_law.ds_saturation_start_E),
        domain_start=int(delivery_law.domain_start),
        domain_end=int(delivery_law.domain_end),
    )
    if refusal is not None:
        code, detail = refusal
        raise CompositionRefusal(
            code, stage="operating_point", detail=detail,
            details={"E": law.E, "ds": law.ds, "written_gain": law.written_gain,
                     "law": law.to_dict()},
            warnings=tuple(warnings))

    for name, value, expected_value in (
            ("definition", op.definition, FIXED_DEFINITION),
            ("gate", op.gate, SHIPPED_GATE_PLAYBACK)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int):
                raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                         detail=f"requested {name} is not an integer")
            if not 0 <= value <= 16383:
                raise CompositionRefusal("control_out_of_physical_range", stage="operating_point",
                                         detail=f"requested {name}={value} is outside the 14-bit field")
            if value != expected_value:
                raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                         detail=f"requested {name}={value} is incompatible with "
                                                f"the frozen single-cell value {expected_value}")
    written_gain = law.written_gain
    if op.written_gain is not None:
        if isinstance(op.written_gain, bool) or not isinstance(op.written_gain, int):
            raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                     detail="requested written Gain is not an integer")
        if not 0 <= op.written_gain <= 16383:
            raise CompositionRefusal("control_out_of_physical_range", stage="operating_point",
                                     detail=f"requested written Gain {op.written_gain} is outside "
                                            "the 14-bit field")
        if op.written_gain != written_gain:
            raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                     detail=f"requested written Gain {op.written_gain} differs "
                                            f"from the linked law value {written_gain}")
    if op.ds is not None:
        if isinstance(op.ds, bool) or not isinstance(op.ds, int):
            raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                     detail="requested DS is not an integer")
        if not 0 <= op.ds <= 16383:
            raise CompositionRefusal("control_out_of_physical_range", stage="operating_point",
                                     detail=f"requested DS {op.ds} is outside the 14-bit field")
        if op.ds != law.ds:
            raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                     detail=f"requested DS {op.ds} differs from the linked law "
                                            f"value {law.ds}")

    route_controls = ROUTE_CONTROLS[route]
    definition = FIXED_DEFINITION
    gate = SHIPPED_GATE_PLAYBACK
    amp_volume = FIXED_AMP_VOLUME
    rig_volume = FIXED_RIG_VOLUME
    transform_counts = {"K1": 0, "volume_redistribution": 0, "O1": 0}
    operations_applied: list[str] = []

    # ---- prediction / drive ----------------------------------------------
    target, base, delta = validate_prediction_input(inputs)
    requested_drive, drive_enc = validate_drive_input(inputs)
    # ---- record composition and protection -------------------------------
    calibrated_target = target
    if route == "Direct":
        calibrated_target = apply_k1(target, base, delta, law.E, "Direct")
        transform_counts["K1"] = 1
        operations_applied.append("K1")
    elif route != "C80":
        raise CompositionRefusal("indeterminate_route", stage="record",
                                 detail=f"unsupported route {route!r}")
    record_result = compose_protected_record(
        calibrated_target, base, delta,
        level_offset_db=clean.level_offset_db, shelf_db=clean.shelf_db,
        allow_shipping_upper_cap=True,
    )
    if record_result.status != "supported" or record_result.used_curve_db is None \
            or record_result.decoded_record_db is None or record_result.block_sha256 is None:
        reason = record_result.reason or "unresolved_unsafe_result"
        raise CompositionRefusal(
            reason, stage="record_protection",
            detail=f"record protection refused: {reason}",
            details={"protection": record_result.to_dict(),
                     "category": "unresolved_unsafe_result",
                     "threshold_db": PROTECTION_PEAK_LIMIT_DB,
                     "ceiling_db": REPRESENTATION_CEILING_DB},
            warnings=tuple(warnings))
    for edit in record_result.cap_edits:
        protection_edits.append({
            "kind": "record_upper_band_cap",
            "policy": "standard shipping >=11 kHz 26 dB cap",
            "bins": [int(edit["k"])],
            "before": {str(edit["k"]): edit["before"]},
            "after": {str(edit["k"]): edit["after"]},
            "effects": {"peak_db_before": record_result.requested_protection["peak_db"],
                        "peak_db_after": record_result.used_protection["peak_db"]},
        })
    if record_result.shipping_upper_band_cap:
        edits = list(record_result.cap_edits)
        first_before = float(edits[0]["before"]) if edits else None
        add_warning(a.Warning(
            code="shipping_upper_cap_applied",
            stage="protections",
            applicable_range=a.ApplicableRange(
                description="shipping protection cap at/above 11 kHz (k>=128)",
                low=float(PROTECTION_PEAK_LIMIT_DB), high=None, unit="dB", inclusive=True),
            action="apply_documented_legal_edit_and_recheck",
            consequence=("Requested record bins above 11 kHz were capped to the 26 dB "
                         "shipping protection limit; all other bins were preserved and the "
                         "decoded record was rechecked safe."),
            observed_value=first_before,
            observed_unit="dB",
            observed_bins=tuple(int(e["k"]) for e in edits),
            observed_bin_values=tuple(float(e["after"]) for e in edits),
            details=(),
        ))
    record_enc = encode_record_bank(list(record_result.used_curve_db))
    if record_enc is None:
        raise CompositionRefusal("candidate_record_encoding_error", stage="record_protection",
                                 detail="candidate record re-encoding failed after composition")
    if hashlib.sha256(record_enc["block"]).hexdigest() != record_result.block_sha256:
        raise CompositionRefusal("record_reencode_nondeterministic", stage="record_protection",
                                 detail="candidate record re-encoding is not deterministic")
    if len(record_enc["decoded_db"]) != BIN_COUNT:
        raise CompositionRefusal("record_shape_invalid", stage="record_protection",
                                 detail="candidate decoded record shape invalid")

    # ---- Direct volume redistribution (after record composition) ----------
    if route == "Direct":
        volume_result = redistribute_direct_volumes(
            amp_before=FIXED_AMP_VOLUME, rig_before=FIXED_RIG_VOLUME,
            gate=gate, route=list(route_controls),
            unit_1408_0=UNIT_1408_0_EXPECTED,
            cabinet_banks_zero=all(
                hashlib.sha256(cabinet_blocks[b]).hexdigest() == ZERO_BANK_SHA256
                for b in (0x31, 0x41)),
            gear_type_is_pedal=False,
        )
        transform_counts["volume_redistribution"] = 1
        operations_applied.append("volume_redistribution")
        amp_volume = volume_result.amp_volume
        rig_volume = volume_result.rig_volume
        adjustments.append(volume_result.adjustment)
        protection_edits.append({
            "kind": "volume_redistribution",
            "policy": "Task 90C Direct pair M (-8 dB Amp / +8 dB Rig)",
            "before": {"amp_volume": volume_result.amp_before,
                       "rig_volume": volume_result.rig_before},
            "after": {"amp_volume": volume_result.amp_volume,
                      "rig_volume": volume_result.rig_volume},
            "label": volume_result.label,
            "effects": {"amp_cut_db": volume_result.amp_cut_db,
                        "rig_makeup_db": volume_result.rig_makeup_db},
        })
    if op.amp_volume is not None or op.rig_volume is not None:
        for label, supplied, final, clean_value in (
                ("amp_volume", op.amp_volume, amp_volume, FIXED_AMP_VOLUME),
                ("rig_volume", op.rig_volume, rig_volume, FIXED_RIG_VOLUME)):
            if supplied is None:
                continue
            if isinstance(supplied, bool) or not isinstance(supplied, int):
                raise CompositionRefusal("invalid_operating_point", stage="operating_point",
                                         detail=f"requested {label} is not an integer")
            if not 0 <= supplied <= 16383:
                raise CompositionRefusal("control_out_of_physical_range", stage="operating_point",
                                         detail=f"requested {label}={supplied} is outside the 14-bit field")
            if route == "C80" and supplied != clean_value:
                raise CompositionRefusal(
                    "incompatible_explicit_request", stage="operating_point",
                    detail=f"C80 retains fixed {label} {clean_value}, got request {supplied}")
            if route == "Direct" and supplied not in (final, clean_value):
                raise CompositionRefusal(
                    "invalid_operating_point", stage="operating_point",
                    detail=f"requested {label}={supplied} does not match the clean parent or "
                           f"the validated Direct pair {final}")

    # ---- rigid build and readback ----------------------------------------
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
            prefix="nam2krig-compose-",
            dir=(str(Path(work_dir)) if work_dir is not None else None)) as td:
        work = Path(td)
        container_path, container_sha = bank_builder.write_container_from_defaults(
            defaults_path=assets.defaults_path,
            expected_sha256=assets.defaults_expected_sha256,
            out_path=work / "container.krig",
        )
        baseline_params_raw, _ = parse_krig_events(container_path)
        baseline_params = {int(k): [int(x) for x in v]
                           for k, v in baseline_params_raw.items()}
        baseline_metadata = metadata_ops.read_metadata(container_path)
        baseline_instrument = metadata_ops.read_instrument(container_path)
        expected_params, explicit_params = _build_expected_params(
            baseline_params, clean,
            written_gain=written_gain, ds=delivery_ds, gate=gate,
            amp_volume=amp_volume, rig_volume=rig_volume,
            route_controls=route_controls, definition=definition,
        )
        initial_banks = {
            0x11: bytes(drive_enc["block"]),
            0x21: bytes(record_enc["block"]),
            0x31: bytes(cabinet_blocks[0x31]),
            0x41: bytes(cabinet_blocks[0x41]),
        }
        expected_fp = _expected_fingerprint(expected_params, initial_banks)
        pinned_pins = {str(k): str(v).lower()
                       for k, v in route_obj.cab_bank_digests.items()}
        if dict(cabinet_spec.block_sha256) == pinned_pins \
                and str(expected_fp) != str(route_obj.invariant_fingerprint):
            raise CompositionRefusal(
                "readback_mismatch", stage="verification",
                detail="composed controls do not match the validated route identity fingerprint",
                details={"expected": route_obj.invariant_fingerprint, "actual": expected_fp})
        expected_fp_pin = (str(route_obj.invariant_fingerprint)
                           if dict(cabinet_spec.block_sha256) == pinned_pins else expected_fp)

        k1_path = work / "k1.krig"
        bank_builder.build_initial_rig(
            container_path=container_path, out_path=k1_path,
            drive_curve_db=requested_drive,
            record_curve_db=[float(v) for v in record_result.used_curve_db],
            route=route, cabinet_spec=cabinet_spec,
            explicit_params=explicit_params,
            note="nam2krig single-cell composition",
        )
        expectation = VerifyExpectation(
            route=route, effective_gain=law.E, written_gain=written_gain,
            ds=delivery_ds, definition=definition, gate=gate,
            amp_volume=amp_volume, rig_volume=rig_volume,
            route_controls=route_controls, unit_1408_0=UNIT_1408_0_EXPECTED,
            expected_params=expected_params, expected_banks=initial_banks,
            cabinet_block_sha256=dict(cabinet_spec.block_sha256),
            expected_decoded_drive=tuple(float(v) for v in drive_enc["decoded_db"]),
            expected_decoded_record=tuple(float(v) for v in record_enc["decoded_db"]),
            expected_invariant_fingerprint=expected_fp_pin,
        )
        expectation, k1_verification = _stage_metadata_and_verify(
            k1_path, inputs.metadata, expectation,
            baseline_metadata, baseline_instrument)
        pre_o1_sha = _sha_file(k1_path)

        final_stage = k1_path
        final_banks = dict(initial_banks)
        final_decoded_drive = [float(v) for v in drive_enc["decoded_db"]]
        if route == "Direct":
            o1_req = o1_requested_drive(requested_drive, direct_assets.o1_m_db)
            try:
                o1_bins = bank_builder.db_to_bins(o1_req)
                o1_block = bank_builder.computed_block(o1_bins)
                bank_builder._bank_checks(o1_block, o1_block, 0x11, o1_bins, "Direct O1 drive")
            except (bank_builder.BuildError, ValueError, TypeError, OverflowError) as exc:
                raise CompositionRefusal("direct_o1_invalid", stage="o1_edit",
                                         detail="Direct O1 drive does not encode in 0x11",
                                         cause=str(exc), warnings=tuple(warnings)) from exc
            o1_decoded = decode_bank_db(o1_block, 0x11)
            final_path = work / "final.krig"
            bank_builder.replace_drive_block(
                source_rig=k1_path, out_path=final_path, new_drive_block=o1_block)
            delta_report = rig_delta(k1_path, final_path)
            if (not delta_report["params_equal"]
                    or delta_report["changed_banks"] != [0x11]
                    or not delta_report["strings_equal"]):
                raise CompositionRefusal(
                    "readback_mismatch", stage="o1_edit",
                    detail="O1 edit changed fields other than the 0x11 drive bank",
                    details={"delta": delta_report}, warnings=tuple(warnings))
            k1_decoded = [float(v) for v in drive_enc["decoded_db"]]
            if max(abs(o1_decoded[k] - k1_decoded[k]) for k in range(93)) > 1.0e-9:
                raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                         detail="O1 edit changed decoded drive below k93",
                                         warnings=tuple(warnings))
            transform_counts["O1"] = 1
            operations_applied.append("O1")
            final_stage = final_path
            final_banks = {**initial_banks, 0x11: bytes(o1_block)}
            final_decoded_drive = o1_decoded
            final_expectation = VerifyExpectation(
                route=route, effective_gain=law.E, written_gain=written_gain,
                ds=delivery_ds, definition=definition, gate=gate,
                amp_volume=amp_volume, rig_volume=rig_volume,
                route_controls=route_controls, unit_1408_0=UNIT_1408_0_EXPECTED,
                expected_params=expected_params, expected_banks=final_banks,
                cabinet_block_sha256=dict(cabinet_spec.block_sha256),
                expected_decoded_drive=tuple(float(v) for v in final_decoded_drive),
                expected_decoded_record=tuple(float(v) for v in record_enc["decoded_db"]),
                expected_metadata=expectation.expected_metadata,
                expected_instrument=expectation.expected_instrument,
                expected_invariant_fingerprint=expected_fp_pin,
            )
            final_verification = verify_rig_readback(final_stage, final_expectation)
        else:
            final_verification = k1_verification
        final_sha = _sha_file(final_stage)
        final_bytes = final_stage.read_bytes()
        final_bank_hashes = {f"0x{k:02x}": hashlib.sha256(v).hexdigest()
                             for k, v in sorted(final_banks.items())}
        # Publish atomically only now; preserve any existing output on failure.
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=str(out.parent), prefix=f".{out.name}.", suffix=".partial")
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(final_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            verify_rig_readback(temp_path, final_expectation
                                if route == "Direct" else expectation)
            os.replace(temp_path, out)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
        published_sha = _sha_file(out)
        if published_sha != final_sha:
            raise CompositionRefusal("readback_mismatch", stage="verification",
                                     detail="published rig digest differs from the verified staging rig",
                                     details={"staged": final_sha, "published": published_sha},
                                     warnings=tuple(warnings))

    record_summary = {
        "requested_curve_sha256": _curve_sha(record_result.requested_curve_db),
        "used_curve_sha256": _curve_sha(record_result.used_curve_db),
        "decoded_curve_sha256": _curve_sha(record_result.decoded_record_db),
        "block_sha256": record_result.block_sha256,
        "requested_protection": dict(record_result.requested_protection or {}),
        "used_protection": dict(record_result.used_protection or {}),
        "decoded_protection": dict(record_result.decoded_protection or {}),
        "shipping_upper_band_cap": record_result.shipping_upper_band_cap,
        "lab_only_upper_band_cap": False,
        "shipping_protection_compliant": record_result.shipping_protection_compliant,
        "cap_edits": [dict(e) for e in record_result.cap_edits],
        "cap_provenance": dict(record_result.cap_provenance),
        "threshold_db": PROTECTION_PEAK_LIMIT_DB,
        "ceiling_db": REPRESENTATION_CEILING_DB,
        "quantization": {
            "max_request_decode_error_db": record_result.max_request_decode_error_db,
            "rms_db_vs_request": record_result.quantization_rms_db_vs_request,
        },
        "reproducible_twice": record_result.reproducible_twice,
        "requested_curve_db": record_result.requested_curve_db,
        "used_curve_db": record_result.used_curve_db,
        "decoded_curve_db": record_result.decoded_record_db,
    }
    drive_summary = {
        "requested_drive_db": requested_drive,
        "decoded_drive_db": [float(v) for v in drive_enc["decoded_db"]],
        "final_decoded_drive_db": final_decoded_drive,
        "requested_sha256": _curve_sha(requested_drive),
        "decoded_sha256": _curve_sha([float(v) for v in drive_enc["decoded_db"]]),
        "final_decoded_sha256": _curve_sha(final_decoded_drive),
        "k1_block_sha256": hashlib.sha256(drive_enc["block"]).hexdigest(),
        "final_block_sha256": final_bank_hashes["0x11"],
        "max_request_decode_error_db": drive_enc["max_request_decode_error_db"],
        "o1_applied": route == "Direct",
    }
    metadata_summary = {
        "strings": dict(expectation.expected_metadata or {}),
        "instrument": expectation.expected_instrument,
        "volatile_addresses": list(metadata_ops.VOLATILE_METADATA_ADDRESSES),
        "written": (inputs.metadata.strings is not None and len(inputs.metadata.strings) > 0)
        or inputs.metadata.instrument is not None,
    }
    cabinet_summary = {
        "route": route,
        "spec_name": cabinet_spec.name,
        "kind": cabinet_spec.kind,
        "asset_path": (None if cabinet_spec.asset_path is None
                       else str(cabinet_spec.asset_path)),
        "asset_sha256": cabinet_spec.asset_sha256,
        "block_sha256": dict(cabinet_spec.block_sha256),
        "swappable": True,
        "direct_zero": route == "Direct",
    }
    requested_controls = {
        "effective_gain": law.E,
        "written_gain": op.written_gain,
        "ds": op.ds,
        "definition": op.definition,
        "gate": op.gate,
        "amp_volume": op.amp_volume,
        "rig_volume": op.rig_volume,
    }
    applied_controls = {
        "effective_gain": law.E,
        "written_gain": written_gain,
        "ds": delivery_ds,
        "definition": definition,
        "gate": gate,
        "amp_volume": amp_volume,
        "rig_volume": rig_volume,
        "route_controls": list(route_controls),
        "unit_1408_0": UNIT_1408_0_EXPECTED,
    }
    if delivery_ds != law.ds:
        applied_controls["ds_policy"] = "neutral_playback"
    if route == "C80":
        operations_applied = []
    return CompositionOutcome(
        status="applied",
        route=route,
        effective_gain=law.E,
        written_gain=written_gain,
        ds=delivery_ds,
        definition=definition,
        gate=gate,
        amp_volume=amp_volume,
        rig_volume=rig_volume,
        route_controls=route_controls,
        unit_1408_0=UNIT_1408_0_EXPECTED,
        rig_path=str(out),
        rig_sha256=final_sha,
        rig_bytes=len(final_bytes),
        pre_o1_rig_sha256=pre_o1_sha,
        bank_sha256=final_bank_hashes,
        warnings=tuple(warnings),
        adjustments=tuple(adjustments),
        protection_edits=tuple(protection_edits),
        requested_controls=requested_controls,
        applied_controls=applied_controls,
        drive=drive_summary,
        record=record_summary,
        verification=final_verification,
        operations_applied=tuple(operations_applied),
        transform_counts=transform_counts,
        metadata=metadata_summary,
        cabinet=cabinet_summary,
    )


def verify_rig_readback(*args: Any, **kwargs: Any) -> Any:
    from ..kemper.verify import verify_rig_readback as _verify
    return _verify(*args, **kwargs)


# --------------------------------------------------------------------------- refusal reason adapter
_A_STAGE_BY_INTERNAL = {
    "model": "outcome",
    "assets": "outcome",
    "request": "outcome",
    "route": "route",
    "cabinet": "protections",
    "operating_point": "operating_point",
    "prediction": "predicted_response",
    "drive": "decoded_drive",
    "record_protection": "protections",
    "record": "protections",
    "volume_protection": "protections",
    "o1_edit": "protections",
    "build": "verification",
    "decode": "verification",
    "metadata": "verification",
    "verification": "verification",
    "source_rail": "outcome",
    "outcome": "outcome",
}


def refusal_to_outcome_contract(refusal: CompositionRefusal, *,
                                route: str | None = None) -> a.OutcomeContract:
    """Convert a structured composition refusal to the frozen 93A outcome."""
    stage = _A_STAGE_BY_INTERNAL.get(refusal.stage, refusal.stage)
    if stage not in a.STAGES:
        stage = "outcome"
    warnings = tuple(coerce_warning(w, default_stage=stage) for w in refusal.warnings)
    observed_value = refusal.details.get("observed_value") if refusal.details else None
    if isinstance(observed_value, bool) or not isinstance(observed_value, (int, float)):
        observed_value = None
    refusal_reason = a.RefusalReason(
        code=refusal.code if all(c.islower() or c.isdigit() or c == "_" for c in refusal.code)
        else "composition_refused",
        stage=stage,
        reason=refusal.detail or refusal.code,
        observed_value=(float(observed_value) if observed_value is not None else None),
    )
    contract = a.OutcomeContract(
        status="refused",
        warnings=warnings,
        refusal=refusal_reason,
        route=route if route in a.ROUTE_CONTROLS else None,
        output_path=None,
        output_sha256=None,
        verification_ok=False,
        reason=refusal.detail,
    )
    contract.validate()
    return contract
