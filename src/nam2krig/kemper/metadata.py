"""Rig string metadata helpers and volatile-metadata documentation (Task 93D).

The source NAM string slots (rig name/author/date/comment, amp/cab names) are
volatile metadata: they depend on the source model file and never influence
the profile banks or controls.  Composition writes them when a metadata
contract is supplied and verifies the exact read-back; the deterministic bank
and parameter readback is independent of these slots.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .. import krig_meta as km
from ..conversion.contracts import RigMetadata
from ..conversion.errors import CompositionRefusal

INSTRUMENTS = {"guitar": 1, "bass": 2, "acoustic": 3}

#: Addresses filled from the source NAM/source asset metadata by the converter.
VOLATILE_METADATA_ADDRESSES = (
    0x000001,  # Rig Name
    0x000002,  # Rig Author
    0x000003,  # Rig Date (the model's own date, deterministic per NAM)
    0x000004,  # Rig Comment
    0x000010,  # Amp Name
    0x000011,  # Amp Author
    0x000020,  # Cabinet Name
)


def read_metadata(path: Path) -> dict[int, str]:
    try:
        return km.read_strings(Path(path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="could not read rig string metadata",
                                 cause=str(exc)) from exc


def _instrument_payloads(path: Path) -> list[bytes]:
    try:
        events = km.walk(Path(path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="could not inspect instrument metadata",
                                 cause=str(exc)) from exc
    return [event["payload"] for event in events
            if len(event["payload"]) >= 12
            and event["payload"][:3] == km.MANUFACTURER
            and event["payload"][5:12] == b"\x06" + km._INSTRUMENT_ADDRESS]


def read_instrument(path: Path) -> str | None:
    payloads = _instrument_payloads(path)
    if not payloads:
        return None
    if len(payloads) != 1:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="expected exactly one instrument event")
    payload = payloads[0]
    if len(payload) != 68 or payload[-1] != 0xF7:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="unsupported instrument event layout")
    value = payload[km._INSTRUMENT_OFFSET]
    for name, code in INSTRUMENTS.items():
        if value == code:
            return name
    return None


def expected_metadata(path: Path, metadata: RigMetadata) -> tuple[dict[int, str], str | None]:
    """Compute the exact expected string slots and instrument kind for a build."""
    try:
        current = read_metadata(path)
        current_instrument = read_instrument(path)
    except CompositionRefusal:
        current, current_instrument = {}, None
    if metadata.strings is not None:
        if not isinstance(metadata.strings, Mapping):
            raise CompositionRefusal("invalid_metadata", stage="metadata",
                                     detail="metadata strings must be a mapping")
        for addr, text in metadata.strings.items():
            if isinstance(addr, bool) or not isinstance(addr, int) \
                    or addr < 0 or addr > 0xFFFFFF:
                raise CompositionRefusal("invalid_metadata", stage="metadata",
                                         detail=f"metadata address {addr!r} is invalid")
            if not isinstance(text, str):
                raise CompositionRefusal("invalid_metadata", stage="metadata",
                                         detail=f"metadata string at {addr:#x} is not text")
            current[addr] = text[:120]
    instrument = metadata.instrument
    if instrument is not None and instrument not in INSTRUMENTS:
        raise CompositionRefusal("invalid_metadata", stage="metadata",
                                 detail=f"unknown instrument {instrument!r}")
    return current, (instrument if instrument is not None else current_instrument)


def write_metadata(path: Path, metadata: RigMetadata) -> dict[int, str]:
    """Write supplied metadata strings/instrument in place and validate input."""
    if metadata.strings is not None:
        if not isinstance(metadata.strings, Mapping):
            raise CompositionRefusal("invalid_metadata", stage="metadata",
                                     detail="metadata strings must be a mapping")
        values: dict[int, str] = {}
        for addr, text in metadata.strings.items():
            if isinstance(addr, bool) or not isinstance(addr, int) \
                    or addr < 0 or addr > 0xFFFFFF:
                raise CompositionRefusal("invalid_metadata", stage="metadata",
                                         detail=f"metadata address {addr!r} is invalid")
            if not isinstance(text, str):
                raise CompositionRefusal("invalid_metadata", stage="metadata",
                                         detail=f"metadata string at {addr:#x} is not text")
            values[addr] = text
    else:
        values = {}
    instrument = metadata.instrument
    if instrument is not None and instrument not in INSTRUMENTS:
        raise CompositionRefusal("invalid_metadata", stage="metadata",
                                 detail=f"unknown instrument {instrument!r}")
    if not values and instrument is None:
        return {}
    try:
        km.set_strings(Path(path), values, instrument=instrument)
    except (OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal("invalid_metadata", stage="metadata",
                                 detail="could not write rig metadata",
                                 cause=str(exc)) from exc
    return values


__all__ = [
    "INSTRUMENTS",
    "VOLATILE_METADATA_ADDRESSES",
    "expected_metadata",
    "read_instrument",
    "read_metadata",
    "write_metadata",
]
