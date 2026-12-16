#!/usr/bin/env python3
"""Write a `.krig`'s instrument classification and string metadata (rig name, author, comment, amp/cab names) in place.

The container carries its strings as Kemper SysEx events:

    delta (varlen) | F0 | length (varlen) | payload: 00 20 33 00 00 03 <addr:3> <text> 00 F7

`length` counts the payload, so changing a value changes both the event's size **and** its length byte, and the
track length field (`KTrl`/`KTrk` chunk + 4-byte big-endian size at offset 18) must be rewritten. This module
walks the track exactly as `tonekemper.formats` does, so the result re-inspects cleanly.

A template rig's string slots are exactly what the Profiler displays; the converter
fills them from the NAM's own metadata.

    PYTHONPATH=src python3 -m nam2krig.krig_meta --rig out.krig --show
    PYTHONPATH=src python3 -m nam2krig.krig_meta --rig out.krig --set 1="Mesa 1" --set 2="gotzonxxl"
"""
from __future__ import annotations

import argparse
import pathlib

TRACK_START = 22          # 'KThd' (12) + 'KTrk' (12) + name/length (8)
TRACK_LEN_OFFSET = 18
MANUFACTURER = b"\x00\x20\x33"

INSTRUMENTS = {"guitar": 1, "bass": 2, "acoustic": 3}
# Function 6, address 0x0200. Offsets in the decoded body exclude the six-byte header.
_INSTRUMENT_ADDRESS = bytes.fromhex("000000010200")
_INSTRUMENT_OFFSET = 6 + 15

#: The addresses the inspector names.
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
    head, body = data[:TRACK_START], data[TRACK_START:]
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


def nam_strings(meta: dict, nam: Path, table: dict, rate: int,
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
