#!/usr/bin/env python3
"""Rewrite ordinary parameter values inside a `.kipr`/`.krig` rig, in place.

`build_published_krig.py` transplants the four *profile* banks into a template rig; this
tool edits the *ordinary* parameters next to them — amp fields, and by extension any unit
the rig carries. That gap is what blocks the `Gain`/`AmpGainOriginal` experiment on
hardware: the test needs two rigs that differ in one field and nothing else.

How it works. The container is `KThd` header + `KTrk` track, then events of
`<varlen delta> F0 <varlen length> <payload> F7`, where the payload is
`00 20 33 <product> <device> <func> ...`:

* `func 2` carries a parameter block: `<slot> <id_hi> <id_lo> (<value_hi> <value_lo>)*`,
  each value a 14-bit pair. That is the only place the DSP-facing parameter values live
  (the `func 6` records in these files are effect/scale tables the stream builder ignores).
* One `func 2` record per parameter id — verified across the local corpus, and the tool
  refuses to guess if a file ever carries two.

So changing a value is a **two-byte patch**: the event length, the track length and every
checksum stay valid because nothing changes size. The tool refuses edits that would need a
size change (an index past the end of the block) rather than inventing padding.

Every write is re-parsed and checked before it is called done: the profile banks must be
byte-identical, the stream builder's view of the parameters must differ only in the values
asked for, and each changed byte must be attributable to a requested edit. `--verify
strict` also requires that the file still passes the project's structural inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def _varlen(data: bytes, index: int) -> tuple[int, int]:
    value = 0
    while True:
        value = (value << 7) | (data[index] & 0x7F)
        more = data[index] & 0x80
        index += 1
        if not more:
            return value, index


def scan(data: bytes) -> list[dict[str, Any]]:
    """Return every event with the offsets needed to patch it in place."""
    if data[:4] != b"KThd":
        raise SystemExit("error: not a Kemper rig (missing KThd)")
    track = data.find(b"KTrk")
    if track < 0:
        raise SystemExit("error: not a Kemper rig (missing KTrk)")
    declared = int.from_bytes(data[track + 4:track + 8], "big")
    position = track + 8
    if declared and declared != len(data) - position:
        raise SystemExit(
            f"error: KTrk declares {declared} body bytes but {len(data) - position} are present")
    events: list[dict[str, Any]] = []
    while position < len(data):
        start = position
        _delta, position = _varlen(data, position)
        if position >= len(data):
            break
        if data[position] != 0xF0:
            raise SystemExit(f"error: expected F0 at {position}, found {data[position]:#04x}")
        position += 1
        length, position = _varlen(data, position)
        payload_start = position
        payload = data[position:position + length]
        if len(payload) != length:
            raise SystemExit(f"error: event at {start} runs past the end of the file")
        position += length
        if payload[:3] != b"\x00\x20\x33" or len(payload) < 7:
            events.append({"offset": start, "func": None})
            continue
        events.append({
            "offset": start,
            "func": payload[5],
            "payload_start": payload_start,
            "payload_length": length,
            "nrpn": (payload[7] * 128 + payload[8]) if payload[5] == 2 and length >= 9 else None,
            "value_count": (length - 1 - 9) // 2 if payload[5] == 2 and length >= 9 else 0,
        })
    return events


def _parse_set(text: str) -> tuple[int, int, int]:
    """`id:index=value` -> (id, index, value)."""
    try:
        target, _, value_text = text.partition("=")
        unit_text, _, index_text = target.partition(":")
        return int(unit_text, 0), int(index_text, 0), int(value_text, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected id:index=value (e.g. 1280:13=3400), got {text!r}") from exc


def locate(nrpn: int, index: int, value: int, data: bytes,
           events: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Resolve one edit to (hi_offset, lo_offset, current_value)."""
    if not 0 <= value <= 0x3FFF:
        raise SystemExit(f"error: {value} is outside the 14-bit range used by the container")
    matches = [event for event in events if event.get("nrpn") == nrpn]
    if not matches:
        raise SystemExit(f"error: no parameter block for id {nrpn} in this rig")
    if len(matches) > 1:
        raise SystemExit(f"error: {len(matches)} parameter blocks for id {nrpn}; refusing to guess")
    event = matches[0]
    if index >= event["value_count"]:
        raise SystemExit(
            f"error: id {nrpn} carries {event['value_count']} values; index {index} is past the end. "
            "Only in-place edits are supported (growing a block would change the framing)")
    offset = event["payload_start"] + 9 + 2 * index
    current = data[offset] * 128 + data[offset + 1]
    return offset, offset + 1, current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rig", type=Path, help="source .kipr/.krig (never modified)")
    parser.add_argument("--set", type=_parse_set, action="append", required=True,
                        metavar="ID:INDEX=VALUE", help="14-bit parameter value to write; repeatable")
    parser.add_argument("--out", type=Path, required=True, help="rig file to write")
    parser.add_argument("--manifest", type=Path, help="JSON record of every edit")
    parser.add_argument("--verify", choices=("strict", "off"), default="strict",
                        help="strict (default) re-parses, re-inspects and diffs the exact bytes")
    args = parser.parse_args(argv)

    data = args.rig.read_bytes()
    events = scan(data)
    patched = bytearray(data)
    edits: list[dict[str, Any]] = []
    for nrpn, index, value in args.set:
        hi, lo, before = locate(nrpn, index, value, data, events)
        patched[hi] = (value >> 7) & 0x7F
        patched[lo] = value & 0x7F
        edits.append({"id": nrpn, "index": index, "before": before, "after": value,
                      "changed": before != value, "file_offsets": [hi, lo]})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(bytes(patched))

    manifest: dict[str, Any] = {
        "source": str(args.rig.resolve()),
        "out": str(args.out.resolve()),
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "out_sha256": hashlib.sha256(bytes(patched)).hexdigest(),
        "bytes_changed": sum(1 for a, b in zip(data, patched) if a != b),
        "size_unchanged": len(data) == len(patched),
        "edits": edits,
    }

    if args.verify == "strict":
        from .krig_events import parse_krig_events

        source_params, source_blobs = parse_krig_events(args.rig)
        out_params, out_blobs = parse_krig_events(args.out)
        if source_blobs != out_blobs:
            raise SystemExit("error: verification failed — the profile banks changed")
        expected = {(edit["id"], edit["index"]): edit["after"] for edit in edits if edit["changed"]}
        changed: list[str] = []
        for unit, values in source_params.items():
            new_values = out_params.get(unit)
            if new_values is None or len(new_values) != len(values):
                raise SystemExit(f"error: verification failed — unit {unit} changed size")
            for index, (a, b) in enumerate(zip(values, new_values)):
                if a != b:
                    if expected.get((unit, index)) != b:
                        raise SystemExit(
                            f"error: verification failed — unit {unit} index {index} "
                            f"changed {a} -> {b} without being requested")
                    changed.append(f"{unit}:{index}")
        missing = [key for key in expected if f"{key[0]}:{key[1]}" not in changed]
        if missing:
            raise SystemExit(f"error: verification failed — requested edits not applied: {missing}")
        expected_offsets = {
            offset
            for edit in edits
            for offset, shift in zip(edit["file_offsets"], (7, 0))
            if ((edit["before"] ^ edit["after"]) >> shift) & 0x7F
        }
        changed_offsets = {i for i, (a, b) in enumerate(zip(data, patched)) if a != b}
        if changed_offsets != expected_offsets:
            raise SystemExit(
                "error: verification failed — bytes differ outside the requested parameter changes")

        from tonekemper.formats import inspect_file

        inspection = inspect_file(args.out)
        manifest["structure_valid"] = inspection["valid"]
        manifest["structure_warnings"] = inspection["warnings"]
        if not inspection["valid"] or inspection["warnings"]:
            raise SystemExit(
                f"error: verification failed — output does not validate: {inspection['warnings']}")
        manifest["verified"] = "strict"

    print(f"wrote {args.out} ({len(patched)} bytes, {manifest['bytes_changed']} changed)")
    for edit in edits:
        note = "" if edit["changed"] else "  (already had that value)"
        print(f"  id {edit['id']:>5d} [{edit['index']:>2d}] {edit['before']} -> {edit['after']}"
              f"  (offsets {edit['file_offsets'][0]}, {edit['file_offsets'][1]}){note}")
    if manifest.get("verified"):
        print(f"  verified: banks identical, only the requested values differ, structure valid")
    if args.manifest:
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"  manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
