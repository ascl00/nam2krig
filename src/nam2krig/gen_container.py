#!/usr/bin/env python3
"""Assemble a rig container from first-party default data — no fixture seed needed.

``char/rig_defaults.json`` (schema ``nam2krig-rig-defaults/1``) carries the full
event skeleton of a rig container: default parameter values, the string-slot
layout, verbatim extended blocks, structural blob placeholders, and a per-field
provenance mark (see the file and TODO.md). This module replays that skeleton
as bytes:

* **parameter blocks** (func 2) are re-encoded from unit id and values —
  14-bit values stored as 7-bit big-endian pairs, mirroring the ``krig_events``
  decoder exactly;
* **string slots** (func 3) use a three-byte address field; runtime slots are
  emitted empty and filled by ``krig_meta`` at build time from the model's
  metadata;
* **blob events** (func 4) get a structural placeholder envelope (legacy
  discriminator, zero record, valid checksum) — the builder always replaces
  record words and checksums, so no profile content ever flows through here;
* **extended blocks** (func 6) are replayed verbatim from the data file.

The contract is byte-identity: a full conversion starting from ``generate()``
must reproduce bit-for-bit what the reference-seeded pipeline produced (oracle
sha256 ``aad58162…`` for the default Mesa 1 build). Tests pin both the
emitter↔parser round-trip and that oracle.

Run standalone with::

    PYTHONPATH=src python3 -m nam2krig.gen_container --out container.krig
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from .build_published_krig import blob_checksum, encode14, write_varlen

DEFAULTS_PATH = ROOT / "char" / "rig_defaults.json"
SCHEMA = "nam2krig-rig-defaults/1"
MANUFACTURER = b"\x00\x20\x33"
_KNOWN_KINDS = ("param", "string", "extended", "blob")

# The legacy envelope's record is always replaced at build time; the placeholder
# only has to parse (discriminator byte, a record, a valid 7-bit checksum).
_PLACEHOLDER_RECORD = b"\x00" * 8


class GenError(ValueError):
    """The defaults file is missing, malformed, or contradicts its schema."""


def _placeholder_block() -> bytes:
    body = b"\x03" + _PLACEHOLDER_RECORD
    return body + bytes([blob_checksum(body)])


def load_defaults(path: Path | str | None = None) -> dict:
    """Load and validate ``char/rig_defaults.json``."""
    path = Path(path or DEFAULTS_PATH)
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise GenError(f"defaults file not found: {path}")
    except json.JSONDecodeError as exc:
        raise GenError(f"defaults file is not valid JSON: {exc}")
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise GenError(f"defaults schema must be {SCHEMA!r}, got {data.get('schema')!r}"
                       if isinstance(data, dict) else "defaults file is not an object")
    events = data.get("events")
    if not isinstance(events, list) or not events:
        raise GenError("defaults carry no event skeleton")
    for n, ev in enumerate(events):
        kind = ev.get("kind") if isinstance(ev, dict) else None
        if kind not in _KNOWN_KINDS:
            raise GenError(f"event {n}: unknown kind {kind!r}")
        if kind == "param":
            unit, vals = ev.get("unit"), ev.get("values")
            if not isinstance(unit, int) or not (0 <= unit < 1 << 15):
                raise GenError(f"event {n}: bad parameter unit {unit!r}")
            if not isinstance(vals, list):
                raise GenError(f"event {n}: parameter values must be a list")
            for v in vals:
                if not isinstance(v, int) or not (0 <= v < 1 << 14):
                    raise GenError(f"event {n}: value {v!r} outside the 14-bit range")
        elif kind == "string":
            slot, policy = ev.get("slot"), ev.get("policy")
            if not isinstance(slot, int) or not (0 <= slot < 1 << 24):
                raise GenError(f"event {n}: bad string slot {slot!r}")
            if policy not in ("runtime", "literal"):
                raise GenError(f"event {n}: bad string policy {policy!r}")
            if policy == "literal":
                try:
                    bytes.fromhex(ev.get("value_hex", ""))
                except ValueError:
                    raise GenError(f"event {n}: literal string has invalid value_hex")
        elif kind == "extended":
            raw = _hex_or_raise(ev, n, "payload_hex")
            if len(raw) < 7 or not raw.startswith(MANUFACTURER):
                raise GenError(f"event {n}: extended block is not a Kemper message")
        else:  # blob
            bank = ev.get("bank")
            if not isinstance(bank, int) or not (0 <= bank < 256):
                raise GenError(f"event {n}: bad blob bank {bank!r}")
    consts = data.get("constants") or {}
    try:
        head = bytes.fromhex(consts.get("kthd_hex", ""))
    except ValueError:
        raise GenError("constants.kthd_hex is missing or not valid hex")
    if not head.startswith(b"KThd"):
        raise GenError("constants.kthd_hex is not a KThd header")
    return data


def _hex_or_raise(ev: dict, n, key: str) -> bytes:
    try:
        return bytes.fromhex(ev.get(key, ""))
    except (ValueError, AttributeError):
        raise GenError(f"event {n}: missing or invalid {key}")


def generate(defaults: dict | None = None) -> bytes:
    """Return the complete container bytes assembled from the defaults skeleton."""
    data = defaults if isinstance(defaults, dict) else load_defaults(defaults)
    head = bytes.fromhex(data["constants"]["kthd_hex"])
    placeholder = _placeholder_block()
    body = bytearray()
    for ev in data["events"]:
        kind = ev["kind"]
        if kind == "param":
            unit, vals = ev["unit"], ev["values"]
            payload = (MANUFACTURER + b"\x00\x00\x02" + b"\x00"
                       + bytes((unit >> 7, unit & 0x7F))
                       + b"".join(bytes((v >> 7, v & 0x7F)) for v in vals)
                       + b"\xF7")
        elif kind == "string":
            content = (bytes.fromhex(ev["value_hex"])
                       if ev["policy"] == "literal" else b"")
            payload = (MANUFACTURER + b"\x00\x00\x03"
                       + ev["slot"].to_bytes(3, "big") + content + b"\x00\xF7")
        elif kind == "extended":
            payload = bytes.fromhex(ev["payload_hex"])   # verbatim
        else:
            rest = (b"\x00\x00" + bytes((ev["bank"],)) + b"\x00\x00"
                    + encode14(len(placeholder)) + placeholder)
            payload = MANUFACTURER + b"\x00\x00\x04" + rest + b"\xF7"
        body += write_varlen(0) + b"\xF0" + write_varlen(len(payload)) + payload
    return head + b"KTrk" + len(body).to_bytes(4, "big") + bytes(body)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True,
                        help="write the generated container here")
    parser.add_argument("--defaults", type=Path, default=None,
                        help=f"defaults JSON (default: {DEFAULTS_PATH})")
    args = parser.parse_args(argv)
    try:
        data = load_defaults(args.defaults)
        blob = generate(data)
    except GenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"wrote {args.out}  ({len(blob)} B, sha256 "
          f"{hashlib.sha256(blob).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())