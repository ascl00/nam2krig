"""Typed, immutable stage contracts for the Task 93 single-cell converter.

These contracts are the boundary between the measurement/selection stages
(93A/B), prediction/calibration stage (93C) and composition/protection/readback
(93D).  All values are explicit: no stage reaches back into a stock converter
selection object, a donor rig, a research tree or a model identity lookup.

The warning record matches the frozen 93A shape requested in the plan: a stable
``code``, ``stage``, observed value or bins, ``applicable_range``, ``action``
and a plain-language ``consequence``.  Warnings never reject a conversion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..calibration.loader import V2_APPROVED_ASSET_SHA256 as APPROVED_ASSET_SHA256
from ..dense_types import C80_SHA256, TABLE_SHA256

#: Frozen first-party asset digests validated by the runtime loader.
RIG_DEFAULTS_SHA256 = "7529c562d1a474c06b9736cb34b55a46f8250363ade1aefc9fdbb97c3de04136"
DIRECT_RIG_ASSETS_SHA256 = "a0990aead3d67af9290740388beacbfd437fe38b8ce1a92005b2db1a0f925b08"
DIRECT_RIG_ASSETS_FILENAME = "direct_rig_assets_v1.json"
DEFAULT_C80_ASSET_NAME = "synthetic-generic-4x12-v1.kpreset"


def _calibration_asset_path(filename: str) -> Path:
    """The canonical packaged calibration asset path."""
    return Path(__file__).resolve().parents[1] / "calibration" / "assets" / filename


DEFAULT_C80_ASSET_PATH = _calibration_asset_path(DEFAULT_C80_ASSET_NAME)
ZERO_BANK_SHA256 = "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4"


def _char_asset_path(filename: str) -> Path:
    """The canonical packaged calibration asset path."""
    return Path(__file__).resolve().parents[1] / "calibration" / "assets" / filename


@dataclass(frozen=True, kw_only=True)
class StageWarning:
    """A stable, non-terminal warning from a 93A-93D stage."""

    code: str
    stage: str
    observed: object = None
    applicable_range: object = None
    action: str = ""
    consequence: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("warning code must be a non-empty string")
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("warning stage must be a non-empty string")
        if not isinstance(self.action, str) or not isinstance(self.consequence, str):
            raise ValueError("warning action/consequence must be strings")

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "stage": self.stage,
            "observed": _jsonable(self.observed),
            "applicable_range": _jsonable(self.applicable_range),
            "action": self.action,
            "consequence": self.consequence,
        }


def _jsonable(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


@dataclass(frozen=True, kw_only=True)
class RailObservation:
    """Source rail observation; only a strict rail failure stops composition."""

    railed: bool = False
    strict: bool = False
    peak_dbfs: float | None = None
    detail: str | None = None


@dataclass(frozen=True, kw_only=True)
class ModelContract:
    """Source model identity and rate contract."""

    model_sha256: str | None
    model_name: str | None = None
    valid: bool = True
    model_rate_hz: int | None = 48000
    grid_rate_hz: int | None = 44100


@dataclass(frozen=True, kw_only=True)
class CabinetSpec:
    """A swappable validated cabinet block selection.

    ``kind`` is ``"preset"`` (asset file with 0x31/0x41 blocks), ``"flat"``
    (cabinet enabled with a flat asset) or ``"zero"`` (Direct disabled/empty
    banks).  ``block_sha256`` pins the two cabinet bank digests.  The default
    C80 spec is constructed from the validated v2 route pins; callers may swap
    in another validated spec without touching Direct composition.
    """

    name: str
    kind: str
    block_sha256: Mapping[str, str]
    asset_path: Path | None = None
    asset_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("preset", "flat", "zero"):
            raise ValueError(f"unsupported cabinet kind {self.kind!r}")
        if set(self.block_sha256) != {"0x31", "0x41"}:
            raise ValueError("cabinet spec must pin 0x31 and 0x41 block digests")
        for label, digest in self.block_sha256.items():
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"cabinet spec {label} digest is not a sha256 hex string")
        if self.kind != "zero":
            if self.asset_path is None or not isinstance(self.asset_sha256, str) \
                    or len(self.asset_sha256) != 64:
                raise ValueError("cabinet preset/flat spec needs asset_path and sha256")
        else:
            if self.asset_path is not None or self.asset_sha256 is not None:
                raise ValueError("zero cabinet spec must not carry an asset")


@dataclass(frozen=True, kw_only=True)
class RouteContract:
    """Resolved physical route from the cabinet/route stage."""

    route: str | None
    confirmed: bool = True
    cabinet: CabinetSpec | None = None
    reasons: tuple[str, ...] = ()
    evidence: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class OperatingPointContract:
    """Effective Gain and linked controls chosen by the operating-point stage.

    ``written_gain`` / ``ds`` / ``amp_volume`` / ``rig_volume`` may be supplied
    by the upstream stage; when supplied they are checked against the frozen
    link law and fixed defaults rather than silently overridden.
    """

    effective_gain: int | None
    written_gain: int | None = None
    ds: int | None = None
    definition: int | None = None
    gate: int | None = None
    amp_volume: int | None = None
    rig_volume: int | None = None


@dataclass(frozen=True, kw_only=True)
class DriveContract:
    """Pre-amp drive request and its decoded representation from B/C."""

    requested_drive_db: Sequence[float] | None
    decoded_drive_db: Sequence[float] | None = None
    block_sha256: str | None = None
    status: str = "supported"
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class PredictionContract:
    """Calibrated target and predicted driven response from C.

    ``predicted_delta_db`` is the driven-minus-neutral change; when
    ``predicted_response_db`` is supplied it is checked to equal
    ``neutral_base_db + predicted_delta_db`` within floating tolerance.
    """

    target_spectrum_db: Sequence[float] | None
    neutral_base_db: Sequence[float] | None
    predicted_delta_db: Sequence[float] | None
    predicted_response_db: Sequence[float] | None = None
    status: str = "supported"
    reason: str | None = None
    fit_residual_db: float | None = None
    calibration_distance: float | None = None
    predicted_tonal_error_db: float | None = None


@dataclass(frozen=True, kw_only=True)
class ExplicitRequest:
    """Explicit user request choices that remain binding at composition."""

    cabinet: str = "auto"          # auto | off | on | flat
    cabinet_preset: Path | None = None
    bypass_protection: bool = False
    use_lab_cap: bool = False
    manual_controls: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class RigMetadata:
    """Optional metadata strings/instrument to write into the rig container.

    The string slots are volatile source metadata.  Composition/readback owns
    writing and verifying them when supplied; the banks and controls never
    depend on them.
    """

    strings: Mapping[int, str] | None = None
    instrument: str | None = None


@dataclass(frozen=True, kw_only=True)
class RigAssets:
    """Validated asset inputs with pinned digests (overridable for tests)."""

    v2_asset_path: Path = _char_asset_path("dense_drive_v2.json")
    v2_expected_sha256: str = APPROVED_ASSET_SHA256
    table_path: Path = _char_asset_path("table.json")
    table_expected_sha256: str = TABLE_SHA256
    defaults_path: Path = _char_asset_path("rig_defaults.json")
    defaults_expected_sha256: str = RIG_DEFAULTS_SHA256
    direct_asset_path: Path = _char_asset_path(DIRECT_RIG_ASSETS_FILENAME)
    direct_expected_sha256: str = DIRECT_RIG_ASSETS_SHA256
    c80_asset_path: Path = DEFAULT_C80_ASSET_PATH
    c80_expected_sha256: str = C80_SHA256


@dataclass(frozen=True, kw_only=True)
class CompositionInputs:
    """Complete, immutable input to the composition/protection/readback stage."""

    model: ModelContract
    route: RouteContract
    operating_point: OperatingPointContract
    prediction: PredictionContract
    drive: DriveContract
    explicit_request: ExplicitRequest = ExplicitRequest()
    warnings: tuple[StageWarning, ...] = ()
    rail: RailObservation | None = None
    metadata: RigMetadata = RigMetadata()
    applied_operations: tuple[str, ...] = ()
    assets: RigAssets = RigAssets()


__all__ = [
    "CabinetSpec",
    "CompositionInputs",
    "DEFAULT_C80_ASSET_NAME",
    "DEFAULT_C80_ASSET_PATH",
    "DIRECT_RIG_ASSETS_FILENAME",
    "DIRECT_RIG_ASSETS_SHA256",
    "DriveContract",
    "ExplicitRequest",
    "ModelContract",
    "OperatingPointContract",
    "PredictionContract",
    "RIG_DEFAULTS_SHA256",
    "RailObservation",
    "RigAssets",
    "RigMetadata",
    "RouteContract",
    "StageWarning",
    "ZERO_BANK_SHA256",
]


# --------------------------------------------------------------------------- shared control adjustment type
@dataclass(frozen=True, kw_only=True)
class ControlAdjustment:
    """A documented legal adjustment applied to a requested control."""

    code: str
    control: str
    requested: Any
    applied: Any
    legal_basis: str
    recomputed: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        def enc(value: Any) -> Any:
            if isinstance(value, Fraction):
                return f"{value.numerator}/{value.denominator}"
            if isinstance(value, Mapping):
                return {str(k): enc(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [enc(v) for v in value]
            return value
        return {
            "code": self.code,
            "control": self.control,
            "requested": enc(self.requested),
            "applied": enc(self.applied),
            "legal_basis": self.legal_basis,
            "recomputed": enc(dict(self.recomputed)),
            "detail": self.detail,
        }
