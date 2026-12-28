"""Rig string metadata helpers and volatile-metadata documentation (Task 93D).

The source NAM string slots (rig name/author/date/comment, amp/cab names) are
volatile metadata: they depend on the source model file and never influence
the profile banks or controls.  Composition writes them when a metadata
contract is supplied and verifies the exact read-back; the deterministic bank
and parameter readback is independent of these slots.
"""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Mapping
from pathlib import Path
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
        return read_strings(Path(path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="could not read rig string metadata",
                                 cause=str(exc)) from exc


def _instrument_payloads(path: Path) -> list[bytes]:
    try:
        events = walk(Path(path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="metadata",
                                 detail="could not inspect instrument metadata",
                                 cause=str(exc)) from exc
    return [event["payload"] for event in events
            if len(event["payload"]) >= 12
            and event["payload"][:3] == MANUFACTURER
            and event["payload"][5:12] == b"\x06" + _INSTRUMENT_ADDRESS]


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
    value = payload[_INSTRUMENT_OFFSET]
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
        set_strings(Path(path), values, instrument=instrument)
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


# --------------------------------------------------------------------------- string metadata codec
TRACK_START = 22          # 'KThd' (12) + 'KTrk' (12) + name/length (8)


TRACK_LEN_OFFSET = 18


MANUFACTURER = b"\x00\x20\x33"


INSTRUMENTS = {"guitar": 1, "bass": 2, "acoustic": 3}


_INSTRUMENT_ADDRESS = bytes.fromhex("000000010200")


_INSTRUMENT_OFFSET = 6 + 15


LABELS = {
    0x000001: "Rig Name", 0x000002: "Rig Author", 0x000003: "Rig Date", 0x000004: "Rig Comment",
    0x000010: "Amp Name", 0x000011: "Amp Author", 0x000014: "Amp Location", 0x000016: "Amp Comment",
    0x000018: "Amp Model", 0x00001A: "Amp Pickup", 0x00001B: "Amp Model Year",
    0x000020: "Cabinet Name", 0x000021: "Cabinet Author", 0x000026: "Mic Type",
    0x000028: "Mic Position", 0x000029: "Cabinet Configuration", 0x00002C: "Speaker Manufacturer",
    0x00002D: "Speaker Model",
}


def _varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos
    raise ValueError("variable-length integer exceeds four bytes")


def _varlen_bytes(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def walk(path: pathlib.Path) -> list[dict]:
    """Every track event: delta bytes, payload, and (for strings) address + text."""
    data = pathlib.Path(path).read_bytes()
    body = data[TRACK_START:]
    out, pos = [], 0
    while pos < len(body):
        start = pos
        delta, pos = _varlen(body, start)
        if pos >= len(body) or body[pos] != 0xF0:
            break
        pos += 1
        length, pos = _varlen(body, pos)
        payload = body[pos:pos + length]
        pos += length
        event = {"delta": delta, "payload": payload, "addr": None, "text": None}
        if payload[:3] == MANUFACTURER and len(payload) >= 7 and payload[5] == 0x03:
            rest = payload[6:]
            if rest.endswith(b"\xF7"):
                rest = rest[:-1]
            if rest.endswith(b"\x00"):
                rest = rest[:-1]
            event["addr"] = int.from_bytes(rest[:3], "big")
            event["text"] = rest[3:]
        out.append(event)
    return out


def read_strings(path: pathlib.Path) -> dict[int, str]:
    return {e["addr"]: e["text"].decode("latin-1") for e in walk(path) if e["addr"] is not None}


def set_strings(path: pathlib.Path, values: dict[int, str], *,
                instrument: str | None = None) -> dict[int, str]:
    path = pathlib.Path(path)
    data = path.read_bytes()
    head = data[:TRACK_START]
    evs = walk(path)
    if not evs:
        raise ValueError(f"{path.name}: no track events found")
    if instrument is not None:
        if instrument not in INSTRUMENTS:
            raise ValueError(f"unknown instrument {instrument!r}")
        matches = [e for e in evs if e["payload"].startswith(MANUFACTURER)
                   and e["payload"][5:12] == b"\x06" + _INSTRUMENT_ADDRESS]
        if len(matches) != 1:
            raise ValueError("expected one instrument event (0x0200)")
        payload = bytearray(matches[0]["payload"])
        if len(payload) != 68 or payload[-1] != 0xF7:
            raise ValueError("unsupported instrument event layout (0x0200)")
        payload[_INSTRUMENT_OFFSET] = INSTRUMENTS[instrument]
        matches[0]["payload"] = bytes(payload)
    out = bytearray()
    for e in evs:
        delta = e["delta"]
        payload = e["payload"]
        if e["addr"] is not None and e["addr"] in values:
            text = str(values[e["addr"]]).encode("latin-1", errors="replace")[:120]
            payload = MANUFACTURER + b"\x00\x00\x03" + e["addr"].to_bytes(3, "big") + text + b"\x00\xF7"
        out += _varlen_bytes(delta) + b"\xF0" + _varlen_bytes(len(payload)) + payload
    new = head + bytes(out)
    new = new[:TRACK_LEN_OFFSET] + (len(new) - TRACK_START).to_bytes(4, "big") \
        + new[TRACK_LEN_OFFSET + 4:]
    path.write_bytes(new)
    return {k: v for k, v in values.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", type=pathlib.Path, required=True)
    ap.add_argument("--set", action="append", default=[], metavar="ADDR=TEXT")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)
    if args.show or not args.set:
        for addr, text in sorted(read_strings(args.rig).items()):
            label = LABELS.get(addr, "")
            if text or label:
                print(f"  {addr:#08x} {label:22s} {text!r}")
        return 0
    values = {}
    for spec in args.set:
        addr, text = spec.split("=", 1)
        values[int(addr, 0)] = text
    set_strings(args.rig, values)
    print(f"  wrote {len(values)} string(s) into {args.rig.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def nam_strings(meta: dict, nam: pathlib.Path, table: dict, rate: int,
                cab_asset: str | None = None) -> dict[int, str]:
    """The container's string slots, filled from the NAM's metadata (slot addresses follow the container format).

    The date is the **model's own** (`metadata.date`), not "now": a build must stay byte-deterministic, and two
    runs of the same NAM are the same rig. Missing dates are left blank.
    """
    name = str(meta.get("name") or nam.stem)[:40]
    author = str(meta.get("modeled_by") or "")[:40]
    amp = str(meta.get("gear_model") or meta.get("gear_make") or name)[:40]
    gear = str(meta.get("gear_type") or "")
    if cab_asset:
        short = str(cab_asset).split(" - ")[0][:34]
        cab = f"cab on: {short} (chosen; swap it)"
    else:
        cab = ("cab baked, cab module off" if gear == "amp_cab" else "DI, no cab")
    comment = f"NAM {nam.stem} / {author or 'unknown'} / {amp} / {cab} / {rate // 1000} k"
    return {
        0x000001: name,                       # Rig Name
        0x000002: author,                     # Rig Author
        0x000003: _nam_date(meta),              # Rig Date (the model's own, for determinism)
        0x000004: comment[:120],              # Rig Comment
        # No source for the template's extra attribution and cabinet timestamps.
        0x000006: "", 0x000021: "", 0x000022: "", 0x000023: "",
        0x000010: amp,                        # Amp Name
        0x000011: author,                     # Amp Author
        0x000020: ((str(cab_asset).split(" - ")[0][:40] if cab_asset else "")
                   or ("NAM cabinet (baked)" if gear == "amp_cab" else "")),  # Cabinet Name
    }


def _nam_date(meta: dict) -> str:
    d = meta.get("date") or {}
    try:
        return (f"{int(d['year']):04d}-{int(d['month']):02d}-{int(d['day']):02d} "
                f"{int(d.get('hour', 0)):02d}:{int(d.get('minute', 0)):02d}:{int(d.get('second', 0)):02d}")
    except (KeyError, TypeError, ValueError):
        return ""
