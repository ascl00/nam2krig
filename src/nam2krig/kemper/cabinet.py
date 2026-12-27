"""Route cabinet selection and swappable validated cabinet blocks (Task 93D).

Direct uses the prescribed empty zero cabinet banks.  C80 is a separate,
swappable cabinet component: the default spec comes from the validated v2
route pins and the shipped synthetic C80 asset, while a caller may supply
another fully digest-pinned :class:`CabinetSpec` without touching Direct.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .. import build_rig as br
from .. import build_published_krig as bpk
from ..conversion.contracts import (
    CabinetSpec,
    DEFAULT_C80_ASSET_NAME,
    ExplicitRequest,
    RigAssets,
    ZERO_BANK_SHA256,
)
from ..conversion.errors import CompositionRefusal
from .container import sha256_file


def direct_cabinet_spec() -> CabinetSpec:
    return CabinetSpec(name="direct-zero", kind="zero",
                       block_sha256={"0x31": ZERO_BANK_SHA256,
                                     "0x41": ZERO_BANK_SHA256})


def default_c80_cabinet_spec(calibration: Any, assets: RigAssets) -> CabinetSpec:
    try:
        route_obj = calibration.routes["C80"]
    except (KeyError, AttributeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="validated calibration lacks the C80 route",
                                 cause=str(exc)) from exc
    pins = {str(k): str(v).lower() for k, v in route_obj.cab_bank_digests.items()}
    return CabinetSpec(
        name=DEFAULT_C80_ASSET_NAME,
        kind="preset",
        block_sha256=pins,
        asset_path=Path(assets.c80_asset_path),
        asset_sha256=assets.c80_expected_sha256,
    )


def _zero_block() -> bytes:
    return br.computed_block(br.db_to_bins([0.0] * 256))


def load_cabinet_banks(spec: CabinetSpec) -> dict[int, bytes]:
    """Validate a cabinet spec and return its two 0x31/0x41 blocks."""
    if spec.kind == "zero":
        zero = _zero_block()
        digest = hashlib.sha256(zero).hexdigest()
        for label in ("0x31", "0x41"):
            if digest != spec.block_sha256[label]:
                raise CompositionRefusal(
                    "corrupt_required_asset", stage="cabinet",
                    detail=f"Direct zero cabinet bank {label} digest mismatch",
                    details={"expected": spec.block_sha256[label], "actual": digest})
        return {0x31: bytes(zero), 0x41: bytes(zero)}
    if spec.asset_path is None or spec.asset_sha256 is None:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="cabinet spec lacks a validated asset")
    asset_path = Path(spec.asset_path)
    if not asset_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail=f"cabinet asset missing: {asset_path}")
    actual_sha = sha256_file(asset_path)
    if actual_sha != spec.asset_sha256:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="cabinet",
            detail="cabinet asset digest mismatch",
            details={"path": str(asset_path),
                     "expected": spec.asset_sha256, "actual": actual_sha})
    try:
        blocks = br.asset_banks(asset_path)
    except (br.BuildError, OSError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="cabinet asset is not usable",
                                 cause=str(exc)) from exc
    out: dict[int, bytes] = {}
    for bank, label in ((0x31, "0x31"), (0x41, "0x41")):
        block = blocks.get(bank)
        if block is None:
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset lacks bank {label}")
        if not bpk.looks_like_block(block):
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset bank {label} checksum does not verify")
        try:
            bpk.block_layout(block)
        except bpk.BuildError as exc:
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset bank {label} layout is invalid",
                                     cause=str(exc)) from exc
        digest = hashlib.sha256(block).hexdigest()
        if digest != spec.block_sha256[label]:
            raise CompositionRefusal(
                "corrupt_required_asset", stage="cabinet",
                detail=f"cabinet asset bank {label} digest differs from its validated pin",
                details={"expected": spec.block_sha256[label], "actual": digest})
        out[bank] = bytes(block)
    return out


def validate_explicit_cabinet_request(request: ExplicitRequest, route: str,
                                      spec: CabinetSpec) -> None:
    """Check explicit cabinet choices against the resolved route/cabinet spec."""
    choice = str(request.cabinet or "auto").lower()
    if choice not in ("auto", "off", "on", "flat"):
        raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                 detail=f"unknown explicit cabinet choice {request.cabinet!r}")
    if route == "Direct":
        if choice in ("on", "flat") or request.cabinet_preset is not None:
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail=(f"explicit cabinet request {choice!r}"
                        + (" with a preset" if request.cabinet_preset is not None else "")
                        + " is incompatible with the resolved Direct route"))
    elif route == "C80":
        if spec.kind == "zero":
            raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                     detail="C80 route requires a cabinet asset, not zero banks")
        if choice == "off":
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail="explicit cabinet 'off' is incompatible with the resolved C80 route")
        if choice == "flat" and spec.kind != "flat":
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail="explicit cabinet 'flat' is incompatible with the validated C80 preset asset")
        if request.cabinet_preset is not None:
            if spec.asset_path is None:
                raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                         detail="C80 cabinet spec has no asset path for the explicit preset")
            try:
                same = Path(request.cabinet_preset).resolve() == Path(spec.asset_path).resolve()
            except OSError:
                same = False
            if not same:
                raise CompositionRefusal(
                    "cab_route_mismatch", stage="protections",
                    detail="explicit cabinet preset does not match the resolved validated C80 asset",
                    details={"requested": str(request.cabinet_preset),
                             "resolved": str(spec.asset_path)})
    else:
        raise CompositionRefusal("indeterminate_route", stage="cabinet",
                                 detail=f"unsupported route {route!r}")


__all__ = [
    "default_c80_cabinet_spec",
    "direct_cabinet_spec",
    "load_cabinet_banks",
    "validate_explicit_cabinet_request",
]
