"""Four-bank rig assembly from generated defaults and validated blocks (Task 93D).

No source-rig bytes, session-bank transplant or donor profile are accepted.
The four banks are planned explicitly:

* ``0x11`` drive: computed from the requested drive (Direct final O1 applied
  once after the K1 composition; C80 keeps the calibrated drive unchanged);
* ``0x21`` record: computed from the protected record curve;
* ``0x31`` / ``0x41`` cabinet: the validated swappable C80 asset blocks
  verbatim, or the prescribed Direct flat/zero computed block.

The builder itself re-reads every written bank and parameter block.  This
module additionally stages the intermediate K1 rig and the final O1 edit so
each Direct transform is applied exactly once.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .. import build_rig as br
from ..conversion.errors import CompositionRefusal
from .container import generate_container_bytes, load_defaults


def write_container_from_defaults(*, defaults_path: Path, expected_sha256: str,
                                  out_path: Path) -> tuple[Path, str]:
    """Validate defaults and write the generated container skeleton to disk."""
    data = load_defaults(defaults_path, expected_sha256)
    generated = generate_container_bytes(data)
    out_path.write_bytes(generated)
    return out_path, hashlib.sha256(generated).hexdigest()


def build_initial_rig(*, container_path: Path, out_path: Path,
                      drive_curve_db: list[float], record_curve_db: list[float],
                      route: str, cabinet_spec: Any,
                      explicit_params: dict[tuple[int, int], int],
                      note: str = "") -> dict[str, Any]:
    """Build the clean-parent four-bank rig from the generated container."""
    try:
        drive_bins = br.db_to_bins(drive_curve_db)
        record_bins = br.db_to_bins(record_curve_db)
        flat_bins = br.flat_bins()
    except (br.BuildError, ValueError, TypeError, OverflowError) as exc:
        raise CompositionRefusal("invalid_spectrum", stage="build",
                                 detail="drive or record curve is not encodable",
                                 cause=str(exc)) from exc
    plans: dict[int, br.BankPlan] = {
        0x11: br.BankPlan("derive", drive_bins),
        0x21: br.BankPlan("derive", record_bins),
        0x31: br.BankPlan("derive", flat_bins),
        0x41: br.BankPlan("derive", flat_bins,
                          reason="Direct route: 0x41 stays the flat zero bank"),
    }
    if route == "C80":
        if cabinet_spec.kind == "zero" or cabinet_spec.asset_path is None:
            raise CompositionRefusal("corrupt_required_asset", stage="build",
                                     detail="C80 route requires a validated cabinet asset")
        preset = Path(cabinet_spec.asset_path)
        reason = f"validated cabinet asset {cabinet_spec.name}, verbatim (swappable block)"
        plans[0x31] = br.BankPlan("asset", source=preset, reason=reason)
        plans[0x41] = br.BankPlan("asset", source=preset, reason=reason)
    elif route != "Direct":
        raise CompositionRefusal("indeterminate_route", stage="build",
                                 detail=f"unsupported route {route!r}")
    try:
        result = br.build_rig(
            Path(container_path), Path(out_path), plans=plans,
            explicit_params={k: int(v) for k, v in explicit_params.items()},
            note=note, write_report=False,
        )
    except (br.BuildError, OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositionRefusal("build_failed", stage="build",
                                 detail="rig assembly failed",
                                 cause=str(exc)) from exc
    return dict(result.report)


def replace_drive_block(*, source_rig: Path, out_path: Path,
                        new_drive_block: bytes) -> dict[str, Any]:
    """Replace only bank 0x11 of a verified K1 rig for the single O1 edit."""
    from ..krig_events import parse_krig_events

    try:
        params, banks = parse_krig_events(Path(source_rig))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="could not parse the K1 rig for the O1 edit",
                                 cause=str(exc)) from exc
    if set(banks) != {0x11, 0x21, 0x31, 0x41}:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="K1 rig does not carry the expected four banks")
    if not isinstance(new_drive_block, (bytes, bytearray)) or len(new_drive_block) != 524:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="new O1 drive block has an invalid shape")
    plans = {bank: br.BankPlan("session", block=bytes(data))
             for bank, data in banks.items() if bank != 0x11}
    plans[0x11] = br.BankPlan("session", block=bytes(new_drive_block))
    try:
        result = br.build_rig(Path(source_rig), Path(out_path), plans=plans,
                              explicit_params={}, write_report=False)
    except (br.BuildError, OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositionRefusal("build_failed", stage="o1_edit",
                                 detail="could not write the O1 drive edit",
                                 cause=str(exc)) from exc
    try:
        new_params, new_banks = parse_krig_events(Path(out_path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="could not parse the O1 rig after the edit",
                                 cause=str(exc)) from exc
    if {int(k): [int(x) for x in v] for k, v in new_params.items()} != \
            {int(k): [int(x) for x in v] for k, v in params.items()}:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="O1 edit changed parameters")
    for bank in (0x21, 0x31, 0x41):
        if new_banks.get(bank) != banks.get(bank):
            raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                     detail=f"O1 edit changed bank 0x{bank:02x}")
    if new_banks.get(0x11) != bytes(new_drive_block):
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="O1 edit did not install the expected 0x11 block")
    return {"report": dict(result.report), "updated_bank": "0x11"}


__all__ = [
    "build_initial_rig",
    "replace_drive_block",
    "write_container_from_defaults",
]
