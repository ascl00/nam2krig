#!/usr/bin/env python3
"""Parse a Kemper .krig/.kipr container into its parameter blocks and profile blobs.

The converter needs exactly one read-back operation after it writes a rig: re-parse
the file it just produced and prove that every parameter value landed and every
profile bank is intact. This module provides that parse; the format is described
below from first principles.

The format
----------
A rig file is MIDI-SMF-like: a ``KThd`` header, then a ``KTrk`` track consisting of
a 4-byte declared body length followed by events of::

    <varlen delta-time> F0 <varlen length> <payload> [F7]

where the payload starts with Kemper's manufacturer id ``00 20 33`` followed by
``<product> <device> <func> <rest...>``. The funcs that matter to the converter:

* **func 2 — parameter block**: ``<slot> <id_hi> <id_lo> (<val_hi> <val_lo>)*``.
  Each value is two 7-bit bytes forming one 14-bit number; the unit id is
  ``id_hi * 128 + id_lo``. A trailing odd byte, if present, is ignored.
* **func 3 — strings** (rig/amp names): not consumed here.
* **func 4 — profile blob**: ``<00> <00> <bank> <00> <00> <len_hi> <len_lo>
  <data[len]>``; the stored block bytes are everything from offset 7 on.

Both dictionaries returned by :func:`parse_krig_events` use last-wins semantics per
key, matching how a rig stores one block per unit/bank.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

MANUFACTURER = b"\x00\x20\x33"


class KrigParseError(ValueError):
    """The file is not a readable Kemper rig container."""


def _varlen(data: bytes, i: int) -> tuple[int, int]:
    """Read one MIDI variable-length quantity at *i*; return (value, next index)."""
    value = 0
    while True:
        if i >= len(data):
            raise KrigParseError("truncated variable-length quantity")
        b = data[i]
        i += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, i


def parse_events(data: bytes) -> list[tuple[int, bytes]]:
    """Return every ``(func, rest)`` event in the rig track.

    *rest* is the payload after ``00 20 33 <product> <device> <func>``, with one
    trailing ``F7`` event terminator removed when present. Events that are not
    SysEx, or whose payload is not a Kemper manufacturer message, are skipped;
    this mirrors the tolerance the container shows in the wild (metadata tracks
    and unknown funcs must not break a read-back).
    """
    if data[:4] != b"KThd":
        raise KrigParseError("not a Kemper rig (missing KThd)")
    track = data.find(b"KTrk")
    if track < 0:
        raise KrigParseError("not a Kemper rig (missing KTrk)")
    i = track + 4 + 4  # past the 'KTrk' tag and the declared body length
    events: list[tuple[int, bytes]] = []
    while i < len(data):
        try:
            _, i = _varlen(data, i)  # delta time
            if i >= len(data):
                break
            if data[i] != 0xF0:
                i += 1
                continue
            i += 1
            length, i = _varlen(data, i)
        except KrigParseError:
            break
        payload = data[i:i + length]
        i += length
        if len(payload) != length or payload[:3] != MANUFACTURER or length < 6:
            continue
        func = payload[5]
        rest = payload[6:]
        if rest and rest[-1] == 0xF7:
            rest = rest[:-1]
        events.append((func, rest))
    return events


def parse_krig_events(path: str | Path) -> tuple[dict[int, list[int]], dict[int, bytes]]:
    """Parse a rig file into ``(params, blobs)``.

    *params* maps unit id (``id_hi * 128 + id_lo``) to its list of 14-bit values;
    *blobs* maps bank (e.g. ``0x21``) to the stored profile-block bytes.
    """
    path = Path(path)
    events = parse_events(path.read_bytes())
    params: dict[int, list[int]] = {}
    blobs: dict[int, bytes] = {}
    for func, p in events:
        if func == 2 and len(p) >= 3:
            nrpn = p[1] * 128 + p[2]
            v = p[3:]
            params[nrpn] = [v[k] * 128 + v[k + 1] for k in range(0, len(v) - 1, 2)]
        elif func == 4 and len(p) >= 7:
            blobs[p[2]] = bytes(p[7:])
    return params, blobs


def unit_values(path: str | Path, nrpn: int) -> list[int] | None:
    """Convenience: the parameter block for one unit id, or None if absent."""
    params, _ = parse_krig_events(path)
    return params.get(nrpn)


if __name__ == "__main__":  # pragma: no cover - manual inspection helper
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rig", type=Path)
    args = ap.parse_args()
    params, blobs = parse_krig_events(args.rig)
    print(f"{len(params)} parameter units, {len(blobs)} blobs")
    print("units:", ", ".join(str(u) for u in sorted(params)))
    print("banks:", ", ".join(f"0x{b:02x}" for b in sorted(blobs)))
