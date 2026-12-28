#!/usr/bin/env python3
"""Kemper wire codec: SysEx/container encoding, decoding, checksums and events.

Owns the byte-level format: variable-length fields, 14-bit encoding, profile
blob checksums, parameter blocks, rig container assembly/parsing and event
streams.  Bank-value curve translation lives in :mod:`nam2krig.kemper.banks`.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
_self_module = sys.modules[__name__]
bpk = blob = dcr = _self_module


BLOB_BANKS = (0x11, 0x21, 0x31, 0x41)


SYSEX_MFR = b"\x00\x20\x33"


FUNCTION_BLOB = 0x04


PROF20_PREFIX = bytes((0x14, 0x01))


Block = tuple[str, bytes]


class BuildError(RuntimeError):
    pass


def read_varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        if pos >= len(data):
            raise BuildError("varlen runs past end of data")
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def write_varlen(value: int) -> bytes:
    if value < 0:
        raise BuildError("negative varlen")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def encode14(value: int) -> bytes:
    if not 0 <= value <= 0x3FFF:
        raise BuildError(f"value {value} does not fit 14 bits")
    return bytes((value >> 7, value & 0x7F))


def decode14(data: bytes, pos: int) -> int:
    if pos + 2 > len(data):
        raise BuildError("14-bit field runs past end of data")
    return (data[pos] << 7) | data[pos + 1]


def walk_events(track: bytes) -> list[dict]:
    """Return the SysEx events of a track body as {delta, payload} records."""
    events: list[dict] = []
    pos = 0
    while pos < len(track):
        delta, pos = read_varlen(track, pos)
        if pos >= len(track):
            raise BuildError("track ends before a status byte")
        status = track[pos]
        pos += 1
        if status != 0xF0:
            raise BuildError(
                f"unexpected status 0x{status:02x} at track offset {pos - 1} "
                "(this writer only understands SysEx streams)")
        length, pos = read_varlen(track, pos)
        end = pos + length
        if end > len(track):
            raise BuildError("SysEx length runs past end of track")
        events.append({"delta": delta, "payload": track[pos:end]})
        pos = end
    return events


def split_events(track: bytes) -> tuple[bytes, list[dict]]:
    """Split a track into (prefix-with-length-slot, events) keeping the length field."""
    if track[:4] != b"KTrk":
        raise BuildError("template track does not start with KTrk")
    # KTrk carries a 32-bit big-endian length; only the MIDI *events* use varlen.
    length = int.from_bytes(track[4:8], "big")
    after = 8
    body = track[after:after + length]
    if len(body) != length:
        raise BuildError("KTrk length exceeds the file")
    return track[:after], walk_events(body)


def is_blob(payload: bytes) -> bool:
    return (len(payload) > 7 and payload[:3] == SYSEX_MFR
            and payload[5] == FUNCTION_BLOB)


def blob_bank(payload: bytes) -> int:
    return payload[6 + 2]


def blob_checksum(data: bytes) -> int:
    """The 7-bit checksum the DSP BLOB handler uses (recovered, see
    :func:`decode_blob_payload`).

    Takes the bytes that PRECEDE the checksum.  The verification helper
    :func:`decode_blob_payload` takes the payload *including* the checksum and
    skips its last byte; passing a payload-less body to that form silently
    drops the final record word, which is a real bug this writer had.)
    """
    accumulator = 0
    for value in data:
        accumulator = (-accumulator + value) & 0xFFFFFF
    return (accumulator ^ 0x52) & 0x7F


def block_layout(block: bytes) -> tuple[str, int, int]:
    """Return (schema, record_start, declared_words) for a stored block.

    Two envelope generations are observed in the wild (see AMP_BLOB_READER):

    - Prof20: `04 00 00 14 01 1c|1d ...`, 26-byte header, a 14-bit
      record-word count at bytes 24..25, then the record, then the checksum.
    - legacy: a one-byte discriminator (observed 3), then the record, then the
      checksum. The word count is implicit in the block length.

    `block` excludes the trailing SysEx terminator. The third version byte is
    observed as both 0x1c and 0x1d and is not otherwise interpreted here.
    """
    if (len(block) >= 25 and block[0] == 4 and block[2] == 0
            and block[3:5] == PROF20_PREFIX):
        count = block[24] * 128 + block[25]
        return "prof20", 26, count
    return "legacy", 1, len(block) - 2


def block_record_words(block: bytes) -> tuple[str, bytes]:
    """Return (schema, record words) for a stored block without the terminator."""
    schema, start, count = block_layout(block)
    record = block[start:start + count]
    if len(record) != count:
        raise BuildError(
            f"{schema} block declares {count} record words but holds {len(record)}")
    return schema, record


def looks_like_block(candidate: bytes) -> bool:
    return (len(candidate) >= 4 and candidate[0] in (3, 4)
            and blob_checksum(candidate[:-1]) == candidate[-1])


def split_wire_body(body: bytes) -> Block:
    """Interpret a published wire payload body as a block or as bare words.

    A length-prefixed legacy block is the observed form. Anything else that is
    self-consistent as 7-bit record words is passed through unchanged.
    """
    if len(body) >= 4:
        declared = (body[0] << 7) | body[1]
        candidate = body[2:]
        if declared == len(candidate) and looks_like_block(candidate):
            return "block", candidate
    return "words", body


_WIRE_BANK = re.compile(r"^SYSEX .*?\bdata=([0-9a-fA-F]+)")


_WIRE_PARAMETER = re.compile(r"^MSG .*?\bdata=(f40b00[0-9a-f]{8}f7)\s*$", re.IGNORECASE)


CAPTURED_AMP_PARAMETERS = {1284: "Gain", 1293: "AmpGainOriginal",
                           1286: "Definition", 1294: "AmpDefinitionOriginal"}


AMP_UNIT_IDS = range(1280, 1304)


AMP_REPORT_NAMES = {1280: "Type", 1283: "Volume", 1284: "Gain", 1285: "CleanGain",
                    1286: "Definition", 1287: "Clarity", 1293: "AmpGainOriginal",
                    1294: "AmpDefinitionOriginal", 1296: "AmpModelWatermark",
                    1297: "AmpModelOriginal", 1300: "AmpModelGain",
                    1301: "BrightCabIntensity"}


REQUIRED_AMP_SETTINGS = ("Gain", "AmpGainOriginal")


AMP_REPORT_GAP_FRAMES = 16_384


BANK_GROUP_GAP_FRAMES = 120_000


def _wire_bank(line: str) -> tuple[int, bytes] | None:
    match = _WIRE_BANK.match(line)
    if not match:
        return None
    message = bytes.fromhex(match.group(1))
    if (len(message) < 12 or message[0] != 0xF0 or message[-1] != 0xF7
            or message[1:4] != SYSEX_MFR or message[6] != 0x07):
        return None
    return message[8], message[9:-1]


def sysex_banks(path: Path) -> dict[int, Block]:
    """Read the session capture's `SYSEX ... data=<hex>` lines into {bank: source}."""
    found: dict[int, Block] = {}
    for line in path.read_text().splitlines():
        if wire := _wire_bank(line):
            bank, body = wire
            found[bank] = split_wire_body(body)
    return found


def amp_echo_blocks(path: Path) -> list[dict]:
    """Every contiguous block of function-`0x0B` amp reports, with its frame span.

    The DSP echoes the amp block's parameters several times in a session and the echoes
    *disagree*: the rig-load echo reports the donor's post-load state (`Definition` 8192,
    `Amp Type` 1 in every archived capture) and the finalised echo reports the captured
    profile. `published_amp_settings` must therefore pick a whole block, never merge fields
    across blocks — an earlier version kept a last-writer-wins dictionary, so a field missing
    from the finalised echo silently inherited a stale value from the load echo.

    A block is a run of `Stack/Amp` reports with no report more than `AMP_REPORT_GAP_FRAMES`
    apart and no field id repeated; either condition opens a new block.
    """
    blocks: list[dict] = []
    current: dict | None = None
    previous_frame: int | None = None
    for line in path.read_text().splitlines():
        report = _WIRE_PARAMETER.match(line)
        if report is None:
            continue
        packet = bytes.fromhex(report.group(1))
        if any(word >= 0x80 for word in packet[3:7]):
            continue
        identifier = decode14(packet, 3)
        if identifier not in AMP_UNIT_IDS:
            continue
        name = AMP_REPORT_NAMES.get(identifier, f"ampparam{identifier}")
        frame = _line_frame(line)
        if (current is None or name in current["values"]
                or (previous_frame is not None
                    and frame - previous_frame > AMP_REPORT_GAP_FRAMES)):
            current = {"first_frame": frame, "last_frame": frame, "values": {}}
            blocks.append(current)
        current["values"][name] = decode14(packet, 5)
        current["last_frame"] = frame
        previous_frame = frame
    return blocks


def _line_frame(line: str) -> int:
    match = re.search(r"\bframe=(\d+)", line)
    return int(match.group(1)) if match else -1


def publication_groups(path: Path) -> list[dict]:
    """Group the capture's published banks into transactions.

    A transaction opens at bank 0x11 (the order published rigs use), at a repeated
    bank, or after a gap far longer than the ~20 000 frames between banks of one transaction.
    """
    groups: list[dict] = []
    for line in path.read_text().splitlines():
        wire = _wire_bank(line)
        if wire is None:
            continue
        bank, frame = wire[0], _line_frame(line)
        if (not groups or bank == 0x11 or bank in groups[-1]["banks"]
                or frame - groups[-1]["last_frame"] > BANK_GROUP_GAP_FRAMES):
            groups.append({"first_frame": frame, "last_frame": frame, "banks": []})
        groups[-1]["banks"].append(bank)
        groups[-1]["last_frame"] = frame
    return groups


def published_amp_settings_report(path: Path) -> dict:
    """Which echo block supplied the published amp settings, and what it displaced.

    Authority is ordering: the device
    finalises `Gain`/`Definition` a few messages *before* the banks publish, so the last
    complete echo block inside the interval that precedes the latest publication is the
    captured state. Everything earlier is history; a disagreement between two blocks is
    reported rather than hidden, so a session can be re-read without wondering which echo
    was sampled.
    """
    blocks = amp_echo_blocks(path)
    groups = publication_groups(path)
    reports = [{"first_frame": b["first_frame"], "last_frame": b["last_frame"],
                "complete": all(k in b["values"] for k in REQUIRED_AMP_SETTINGS),
                "values": dict(b["values"])} for b in blocks]
    empty = {"final": {}, "source": None, "reports": reports, "superseded": [], "conflicts": {},
             "publication_frame": None}
    if not groups or 0x11 not in groups[-1]["banks"]:
        return empty | {"note": "no bank 0x11 in the latest publication: nothing ties an "
                                "echo to a published amp pair"}
    # The echo must sit between the previous publication and this one: a later,
    # settings-free publication must not inherit an earlier one's values.
    low = groups[-2]["last_frame"] if len(groups) > 1 else -1
    high = groups[-1]["first_frame"]
    candidates = [block for block in blocks
                  if block["first_frame"] > low and block["last_frame"] < high]
    complete = [block for block in candidates
                if all(key in block["values"] for key in REQUIRED_AMP_SETTINGS)]
    final = complete[-1] if complete else None
    superseded: list[dict] = []
    conflicts: dict[str, list[dict]] = {}
    if final is not None:
        for block in candidates:
            if block is final:
                continue
            shared = set(block["values"]) & set(final["values"])
            differing = {key for key in shared if block["values"][key] != final["values"][key]}
            if differing:
                superseded.append({"first_frame": block["first_frame"],
                                   "last_frame": block["last_frame"],
                                   "values": dict(block["values"]),
                                   "differs_in": sorted(differing)})
                for key in sorted(differing):
                    conflicts.setdefault(key, []).append(
                        {"frame": block["last_frame"], "value": block["values"][key],
                         "superseded": True})
        for key in conflicts:
            conflicts[key].append(
                {"frame": final["last_frame"], "value": final["values"][key], "superseded": False})
    return {
        "final": dict(final["values"]) if final else {},
        "source": ({"first_frame": final["first_frame"], "last_frame": final["last_frame"]}
                   if final else None),
        "reports": reports,
        "superseded": superseded,
        "conflicts": conflicts,
        "publication_frame": high,
    }


def published_amp_settings(path: Path) -> dict[str, int]:
    """The finalised amp settings: the echo block immediately before bank publication.

    Only the captured-amp-parameter fields are returned, and they
    always come from one block. Returns `{}` when no complete echo block precedes the
    publication, so a later settings-free publication cannot inherit an earlier one's values.
    """
    block = published_amp_settings_report(path)["final"]
    published = {name: block[name] for name in CAPTURED_AMP_PARAMETERS.values() if name in block}
    if all(key in published for key in REQUIRED_AMP_SETTINGS):
        return published
    return {}


def krig_banks(path: Path) -> dict[int, bytes]:
    """Return {bank: record_words} for the profile BLOBs stored in a .krig."""
    found = krig_blocks(path)
    out: dict[int, bytes] = {}
    for bank, (kind, data) in found.items():
        out[bank] = block_record_words(data)[1] if kind == "block" else data
    return out


def krig_blocks(path: Path) -> dict[int, Block]:
    """Return {bank: ("block", stored block)} for the profile BLOBs in a .krig."""
    data = path.read_bytes()
    if not data.startswith(b"KThd"):
        raise BuildError(f"{path} is not a KThd/KTrk rig")
    track_start = data.find(b"KTrk")
    if track_start < 0:
        raise BuildError(f"{path} has no KTrk chunk")
    _, events = split_events(data[track_start:])
    found: dict[int, Block] = {}
    for event in events:
        payload = event["payload"]
        if not is_blob(payload) or blob_bank(payload) not in BLOB_BANKS:
            continue
        bank = blob_bank(payload)
        stored = payload[6:][7:]
        block = stored[:-1] if stored.endswith(b"\xF7") else stored
        block_record_words(block)      # validate the declared count
        found[bank] = ("block", block)
    missing = [b for b in BLOB_BANKS if b not in found]
    if missing:
        raise BuildError(
            f"{path}: missing profile bank(s) "
            + ", ".join(f"0x{b:02x}" for b in missing))
    return found


def encode_block(template_block: bytes, record: bytes) -> bytes:
    """Re-encode a stored block as `record` in the same envelope generation."""
    schema, start, _ = block_layout(template_block)
    if schema == "prof20":
        body = bytearray(template_block[:start - 2] + encode14(len(record)) + record)
    else:
        body = bytearray(template_block[:start] + record)
    body.append(blob_checksum(bytes(body)))
    return bytes(body)


def build(template: bytes, sources: dict[int, Block],
          banks: tuple[int, ...] = BLOB_BANKS,
          store_as: str = "auto") -> tuple[bytes, dict]:
    if not template.startswith(b"KThd"):
        raise BuildError("template is not a KThd/KTrk rig")

    track_start = template.find(b"KTrk")
    if track_start < 0:
        raise BuildError("template has no KTrk chunk")
    head = template[:track_start]
    prefix, events = split_events(template[track_start:])

    replaced: dict[int, dict] = {}
    rebuilt: list[bytes] = []
    for event in events:
        payload = event["payload"]
        if (is_blob(payload) and blob_bank(payload) in BLOB_BANKS
                and blob_bank(payload) in banks):
            bank = blob_bank(payload)
            if bank not in sources:
                raise BuildError(f"no source payload for bank 0x{bank:02x}")
            kind, data = sources[bank]
            rest = payload[6:]
            stored = rest[7:]                     # envelope + words + checksum [+ F7]
            template_block = stored[:-1] if stored.endswith(b"\xF7") else stored
            if len(template_block) < 3:
                raise BuildError(f"template block for bank 0x{bank:02x} is too small")
            template_schema, _, old_count = block_layout(template_block)

            mode = store_as
            if mode == "auto":
                mode = "verbatim" if kind == "block" else "prof20"
            if mode == "verbatim":
                if kind != "block":
                    raise BuildError(
                        f"bank 0x{bank:02x}: --store-as verbatim needs a block, "
                        "but the source carries bare record words")
                if not looks_like_block(data):
                    raise BuildError(
                        f"bank 0x{bank:02x}: source block fails its own checksum")
                new_block = data
            else:
                words = data if kind == "words" else block_record_words(data)[1]
                new_block = encode_block(template_block, words)

            new_schema, _, new_count = block_layout(new_block)
            new_rest = (rest[0:2] + bytes((bank,)) + rest[3:5]
                        + encode14(len(new_block)) + new_block)
            payload = payload[:6] + new_rest + b"\xF7"
            replaced[bank] = {"old_schema": template_schema, "new_schema": new_schema,
                              "old_words": old_count, "new_words": new_count,
                              "old_block": len(template_block),
                              "new_block": len(new_block),
                              "mode": mode,
                              "start": int.from_bytes(rest[3:5], "big")}
        rebuilt.append(write_varlen(event["delta"]) + b"\xF0"
                       + write_varlen(len(payload)) + payload)

    body = b"".join(rebuilt)
    # rebuild the chunk with a fresh 32-bit length
    chunk = b"KTrk" + len(body).to_bytes(4, "big") + body
    if len(prefix) < 4:
        raise BuildError("bad track prefix")
    return head + chunk, replaced


def parse_bank_list(text: str) -> tuple[int, ...]:
    banks: list[int] = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            bank = int(piece, 0)
        except ValueError as exc:
            raise BuildError(f"not a bank value: {piece!r}") from exc
        if bank not in BLOB_BANKS:
            raise BuildError(
                f"bank 0x{bank:02x} is not one of "
                + ", ".join(f"0x{b:02x}" for b in BLOB_BANKS))
        if bank not in banks:
            banks.append(bank)
    if not banks:
        raise BuildError("--banks selected no banks")
    return tuple(banks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", required=True, type=Path,
                        help="owner-held rig whose BLOBs will be replaced")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sysex", type=Path,
                        help="session capture file containing SYSEX lines")
    source.add_argument("--bank-source", type=Path,
                        help="another .krig to take profile blocks from")
    parser.add_argument("--banks", default=None,
                        help="comma-separated banks to replace, e.g. 0x11,0x21 "
                             "(default: all four)")
    parser.add_argument("--store-as", choices=("auto", "verbatim", "prof20"),
                        default="auto",
                        help="how to frame the source: verbatim keeps a complete "
                             "stored block, prof20 re-encodes record words into the "
                             "template's Prof20 envelope (default: auto)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        banks = parse_bank_list(args.banks) if args.banks else BLOB_BANKS
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.sysex is not None:
        sources = sysex_banks(args.sysex)
        source_label = str(args.sysex)
    else:
        try:
            sources = krig_blocks(args.bank_source)
        except BuildError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        source_label = str(args.bank_source)

    missing = [b for b in banks if b not in sources]
    if missing:
        print("error: no source payload for bank(s) "
              + ", ".join(f"0x{b:02x}" for b in missing), file=sys.stderr)
        return 2

    template = args.template.read_bytes()
    try:
        out, replaced = build(template, sources, banks, args.store_as)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(out)

    print(f"template : {args.template} ({len(template)} bytes)")
    print(f"source   : {source_label}")
    print(f"output   : {args.output} ({len(out)} bytes)")
    print(f"sha256   : {hashlib.sha256(out).hexdigest()}")
    for bank in sorted(replaced):
        info = replaced[bank]
        print(f"  bank 0x{bank:02x}: [{info['old_schema']} -> {info['new_schema']}] "
              f"{info['mode']}, record words {info['old_words']} -> "
              f"{info['new_words']}, block {info['old_block']} -> "
              f"{info['new_block']} bytes (start={info['start']})")
    kept = [b for b in BLOB_BANKS if b not in replaced]
    if kept:
        print("  kept from template: " + ", ".join(f"0x{b:02x}" for b in kept))
    print()
    print("NOTE: a profiled legacy block and a Prof20 record are not proven "
          "semantically equivalent; structural validation is not hardware acceptance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# --------------------------------------------------------------------------- rig event parser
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


# --------------------------------------------------------------------------- record/blob/cab/parameter decoders
MASK24 = (1 << 24) - 1


MASK56 = (1 << 56) - 1


MAC_IMMEDIATE_INDEX = 7


MAC_IMMEDIATE_VALUE = 0x800000 >> MAC_IMMEDIATE_INDEX


def sign_extend(value: int, width: int) -> int:
    """Return *value* interpreted as a signed integer of *width* bits."""

    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return value - (1 << width) if value & sign else value


def mask56(value: int) -> int:
    """Return the stored 56-bit accumulator representation."""

    return value & MASK56


def dsp_asl56(value: int, amount: int) -> int:
    """Apply the signed 56-bit arithmetic left shift."""

    return mask56(sign_extend(value, 56) << amount)


def transfer24(value: int) -> int:
    """Model the unscaled accumulator-to-X 24-bit transfer used here."""

    signed = sign_extend(value, 56)
    # These are the exact bounds used by DSP::limit_transfer for a 24-bit
    # memory transfer. The normal loader route has S0/S1 clear; scaling is
    # intentionally not guessed by this helper.
    if signed < -(1 << 47):
        return 0x800000
    if signed > (0x7FFFFF << 24):
        return 0x7FFFFF
    return (signed >> 24) & MASK24


def decode_record(x_word: int, y_word: int) -> dict[str, Any]:
    """Decode the two 24-bit source words consumed by one compact record.

    The returned values preserve the DSP representation (unsigned masked
    words) so they can be compared directly with reference decode output.
    """

    x_word &= MASK24
    y_word &= MASK24

    # move x:(r2)+,b converts a signed 24-bit X word to the high 24 bits of a
    # 56-bit accumulator. mac y1,#$7,b uses decode_sssss(7) = 0x010000,
    # treats y1 as signed and the immediate as unsigned, then post-shifts by
    # one for fractional multiplication.
    b_after_load = mask56(sign_extend(x_word, 24) << 24)
    mac_product = (sign_extend(y_word, 24) * MAC_IMMEDIATE_VALUE) << 1
    b_after_mac = mask56(sign_extend(b_after_load, 56) + mac_product)
    b_after_asl = dsp_asl56(b_after_mac, 1)

    n5 = (b_after_asl >> 24) & MASK24
    extracted = (b_after_asl >> 34) & 0x1FF
    a_after_extract = extracted
    a_after_extract_shift = dsp_asl56(a_after_extract, 24)

    scale_nibble = (b_after_asl >> 43) & 0xF
    shift_amount = scale_nibble - 1 if scale_nibble else 0
    a_before_sign = a_after_extract_shift
    if scale_nibble:
        a_before_sign |= 1 << (24 + 9)
        a_before_sign = dsp_asl56(a_before_sign, shift_amount)

    negated = bool(n5 & (1 << 23))
    a_final = mask56(-sign_extend(a_before_sign, 56)) if negated else a_before_sign

    return {
        "x_word": x_word,
        "y_word": y_word,
        "mac_immediate_index": MAC_IMMEDIATE_INDEX,
        "mac_immediate_value": MAC_IMMEDIATE_VALUE,
        "b_after_load": b_after_load,
        "b_after_mac": b_after_mac,
        "b_after_asl": b_after_asl,
        "n5": n5,
        "extracted_width9": extracted,
        "scale_nibble": scale_nibble,
        "shift_amount": shift_amount,
        "negated": negated,
        "a_before_sign": a_before_sign,
        "a_final": a_final,
        "output_word": transfer24(a_final),
    }


def _hex(value: int) -> str:
    return f"0x{value:x}"


NORMALIZER_X1 = 0x523409


LOW_MODE_X1 = 0x520000


NORMALIZER_MASK = 0x7F0000


def convert24_to56(value: int) -> int:
    """Model DSP56k conversion of a signed 24-bit word to accumulator state."""

    return (sign_extend(value, 24) << 24) & MASK56


def arithmetic_shift_right56(value: int, amount: int = 1) -> int:
    return (sign_extend(value, 56) >> amount) & MASK56


def add56(left: int, right: int) -> int:
    return (sign_extend(left, 56) + sign_extend(right, 56)) & MASK56


def high_word(value: int) -> int:
    return (value >> 24) & MASK24


def normalize_high_mode(words: list[int], loop_count: int) -> list[int]:
    """Return the in-place high-mode transform of a record word array.

    ``words[0]`` and ``words[1]`` seed A and X0. Each following source word is
    consumed once and replaced by the masked B1 result. The returned list is a
    copy; the input list is not modified.
    """

    if loop_count < 0 or len(words) < loop_count + 2:
        raise ValueError("record does not contain the requested high-mode words")

    normalized = [word & MASK24 for word in words]
    accumulator = convert24_to56(normalized[0])
    x0 = normalized[1]

    for index in range(loop_count):
        source = normalized[index + 2]

        # tfr x0,a with a1,x0: both sides observe the pre-transfer state.
        old_a1 = high_word(accumulator)
        accumulator = convert24_to56(x0)
        x0 = old_a1

        accumulator = arithmetic_shift_right56(accumulator)
        accumulator = add56(accumulator, convert24_to56(x0))
        accumulator = add56(accumulator, convert24_to56(NORMALIZER_X1))

        # The first EOR creates the value whose A1 is copied into B. The
        # second EOR at 0x003c6d restores A for the next iteration.
        accumulator ^= convert24_to56(source)
        b = convert24_to56(high_word(accumulator))
        b &= (NORMALIZER_MASK << 24) | 0xFF000000FFFFFF
        accumulator ^= convert24_to56(source)
        normalized[index + 2] = high_word(b)

    return normalized


def normalize_low_mode(words: list[int], loop_count: int) -> list[int]:
    """Model the in-place recurrence at P24 ``0x003c47``.

    The same recurrence also models the temporary working-vector stage at
    ``0x003c1d..0x003c2e``. That stage has been validated under a diagnostic
    discriminator override; the later in-place ``0x003c47`` writeback remains
    unvalidated against a natural owner-held discriminator-1--3 record. Its
    distinction from the active high mode is the low-mode constant ``0x520000``
    and the mask being applied to A before the source-word EOR; the output is
    A1 directly.
    """

    if loop_count < 0 or len(words) < loop_count + 2:
        raise ValueError("record does not contain the requested low-mode words")

    normalized = [word & MASK24 for word in words]
    accumulator = convert24_to56(normalized[0])
    x0 = normalized[1]

    for index in range(loop_count):
        source = normalized[index + 2]
        old_a1 = high_word(accumulator)
        accumulator = convert24_to56(x0)
        x0 = old_a1
        accumulator = arithmetic_shift_right56(accumulator)
        accumulator = add56(accumulator, convert24_to56(x0))
        accumulator = add56(accumulator, convert24_to56(LOW_MODE_X1))
        accumulator &= (NORMALIZER_MASK << 24) | 0xFF000000FFFFFF
        accumulator ^= convert24_to56(source)
        normalized[index + 2] = high_word(accumulator)
        accumulator ^= convert24_to56(source)

    return normalized


def kemper_blob_checksum(payload: bytes) -> int:
    """Return the checksum observed in the DSP BLOB handler."""

    if len(payload) < 2:
        raise ValueError("a BLOB payload must contain data and a checksum")
    accumulator = 0
    for value in payload[:-1]:
        accumulator = (-accumulator + value) & 0xFFFFFF
    return (accumulator ^ 0x52) & 0x7F


def _frame_messages(data: bytes) -> Iterable[bytes]:
    """Yield F4 or Kemper SysEx frames from a concatenated runtime stream."""

    position = 0
    while position < len(data):
        marker = data.find(b"\xf4", position)
        sysex = data.find(b"\xf0\x00\x20\x33", position)
        candidates = [candidate for candidate in (marker, sysex) if candidate >= 0]
        if not candidates:
            return
        start = min(candidates)
        end = data.find(b"\xf7", start + 1)
        if end < 0:
            raise ValueError(f"unterminated frame at byte offset {start}")
        yield data[start : end + 1]
        position = end + 1


def _decode_blob_frame(frame: bytes) -> dict[str, Any] | None:
    if frame.startswith(b"\xf4"):
        if len(frame) < 7:
            raise ValueError("short F4 frame")
        function = frame[1]
        payload = frame[2:-1]
    elif frame.startswith(b"\xf0\x00\x20\x33"):
        if len(frame) < 11:
            raise ValueError("short Kemper SysEx frame")
        function = frame[6]
        payload = frame[7:-1]
    else:
        return None

    if function & 0x0F not in (1, 7):
        return None
    if len(payload) < 4:
        raise ValueError("short BLOB frame payload")
    declared_size = payload[2] * 128 + payload[3]
    blob = bytes(payload[4:])
    if declared_size != len(blob):
        raise ValueError(
            f"BLOB declares {declared_size} bytes but carries {len(blob)}"
        )
    return {
        "function": function,
        "slot": payload[0],
        "bank": payload[1],
        "declared_size": declared_size,
        "payload": blob,
    }


def detect_blob_layout(payload: bytes) -> dict[str, Any]:
    """Identify the two observed record envelopes without assigning semantics."""

    if len(payload) >= 25 and payload[0] == 4 and payload[2] == 0 and payload[3:5] == bytes(
        (0x14, 0x01)
    ):
        # The third version byte is observed as both 0x1c and 0x1d in the local
        # corpus and is not consumed by the parser (payload[3] is the header-skip
        # count), so both variants share this layout.
        return {
            "schema": "prof20-envelope",
            "record_start": 26,
            "header_size": 26,
            "envelope_header_size": 24,
            "length_word_offset": 24,
            "header_preview": payload[:26],
        }
    return {
        "schema": "legacy-compact-envelope",
        "record_start": 1,
        "header_size": 1,
        "header_preview": payload[:1],
    }


def _decode_prof20_count(first: int, second: int) -> int:
    """Decode the two-word Prof20 metadata count used by the DSP.

    The P24 sequence is ``asr #9`` on the first high-justified word followed
    by ``mac x0,#$10`` with the second word.  DSP56k's immediate decoder maps
    ``#$10`` to ``0x80``; for the non-negative 7-bit metadata values observed
    here, the resulting high word is therefore ``(first_byte << 7) +
    second_byte``.  Keeping this as a named operation makes the generation-
    specific parser boundary explicit instead of treating the header as an
    arbitrary byte skip.
    """

    first_word = (first >> 16) & 0x7F
    second_word = (second >> 16) & 0x7F
    return (first_word << 7) + second_word


def read_stream_blobs(path: Path, bank: int) -> list[dict[str, Any]]:
    data = path.read_bytes()
    matches: list[dict[str, Any]] = []
    for index, frame in enumerate(_frame_messages(data)):
        decoded = _decode_blob_frame(frame)
        if decoded is not None and decoded["bank"] == bank:
            decoded["frame_index"] = index
            matches.append(decoded)
    return matches


def decode_blob_payload(
    payload: bytes,
    *,
    bank: int | None = None,
    function: int | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """Decode one observed payload through the recovered record pipeline.

    A legacy payload has one high-justified discriminator byte, its record
    bytes, and one checksum byte. Prof20 payloads have a 26-byte parser header;
    the DSP normalizes the bytes beginning at offset 26, then consumes a small
    normalized metadata prologue before the compact pairs. ``low-static`` is
    explicitly experimental: it models the statically reconstructed in-place
    low branch, while the natural low-mode selection path is not yet proven.
    """

    if not payload:
        raise ValueError("empty BLOB payload")
    if any(value >= 0x80 for value in payload):
        raise ValueError("BLOB payload is not 7-bit safe")
    if len(payload) < 4:
        raise ValueError("BLOB payload is too short for a record")

    discriminator = payload[0]
    if discriminator == 0 or discriminator > 4:
        raise ValueError(f"unsupported record discriminator {discriminator}")
    checksum_observed = payload[-1]
    checksum_expected = kemper_blob_checksum(payload)
    layout = detect_blob_layout(payload)
    record_start = layout["record_start"]
    record_bytes = payload[record_start:-1]
    if len(record_bytes) < 2 or len(record_bytes) % 2:
        raise ValueError("record byte count must be a positive even number")

    if layout["schema"] == "prof20-envelope" and mode == "low-static":
        raise ValueError("Prof20 parser is only validated for the high-mode path")

    if mode == "auto":
        mode = "high" if discriminator >= 3 else "low-static"
    if mode not in ("high", "low-static"):
        raise ValueError(f"unsupported decode mode {mode!r}")

    words = [value << 16 for value in record_bytes]
    parser_metadata: dict[str, Any] | None = None
    compact_start_word = 2
    pair_count = (len(words) - 2) // 2

    if layout["schema"] == "prof20-envelope":
        declared_word_count = (payload[24] << 7) + payload[25]
        if declared_word_count != len(words):
            raise ValueError(
                "Prof20 record length field declares "
                f"{declared_word_count} words, but offset 26 carries {len(words)}"
            )
        header_skip_count = (payload[2] << 7) + payload[3]
        if header_skip_count != 20:
            raise ValueError(
                "unsupported Prof20 header skip count "
                f"{header_skip_count}; expected the observed 20-word header"
            )
    loop_count = len(words) - 2
    if mode == "high":
        normalized = normalize_high_mode(words, loop_count)
        if layout["schema"] == "prof20-envelope":
            # The 14.2.2 Prof20 parser at 0x003b7d..0x003b9c stores a pointer
            # at payload offset 26, normalizes the record in place, and then
            # reads two metadata count pairs from the normalized record.  The
            # first pair selects a variable metadata skip; the next two pairs
            # select the post-header route and compact-pair count.
            if len(normalized) < 12:
                raise ValueError("Prof20 record is too short for parser metadata")
            metadata_skip_count = _decode_prof20_count(
                normalized[2], normalized[3]
            )
            metadata_cursor = 4 + (metadata_skip_count * 2)
            if metadata_cursor + 4 > len(normalized):
                raise ValueError("Prof20 metadata skip exceeds the normalized record")
            post_decode_route = _decode_prof20_count(
                normalized[metadata_cursor], normalized[metadata_cursor + 1]
            )
            pair_count = _decode_prof20_count(
                normalized[metadata_cursor + 2], normalized[metadata_cursor + 3]
            )
            compact_start_word = metadata_cursor + 4
            expected_end = compact_start_word + (pair_count * 2)
            if expected_end != len(normalized):
                raise ValueError(
                    "Prof20 metadata pair count does not consume the normalized "
                    f"record: start={compact_start_word}, pairs={pair_count}, "
                    f"words={len(normalized)}"
                )
            parser_metadata = {
                "header_skip_count": header_skip_count,
                "declared_word_count": declared_word_count,
                "normalization_record_offset": record_start,
                "normalization_word_count": len(words),
                "metadata_skip_count": metadata_skip_count,
                "post_decode_route": (
                    "special-0033b0" if post_decode_route == 1 else "standard-003bd8"
                ),
                "post_decode_route_value": post_decode_route,
                "compact_start_word": compact_start_word,
                "compact_start_payload_offset": record_start + compact_start_word,
                "compact_pair_count": pair_count,
            }
            confidence = "runtime-validated Prof20 parser and compact decoder"
        else:
            confidence = "runtime-validated active branch for discriminator 3/4"
    else:
        normalized = normalize_low_mode(words, loop_count)
        confidence = (
            "static low writeback model; working-vector recurrence is only "
            "diagnostically runtime-validated"
        )

    record_words = normalized[compact_start_word : compact_start_word + (pair_count * 2)]
    decoded = [
        decode_record(record_words[index], record_words[index + 1])
        for index in range(0, len(record_words), 2)
    ]
    derived_words = [item["output_word"] for item in decoded]
    derived_map_preview = [
        {
            "record_index": index,
            "payload_offsets": [
                record_start + compact_start_word + (index * 2),
                record_start + compact_start_word + 1 + (index * 2),
            ],
            "x_word": item["x_word"],
            "y_word": item["y_word"],
            "output_word": item["output_word"],
            "scale_nibble": item["scale_nibble"],
            "negated": item["negated"],
        }
        for index, item in enumerate(decoded[:16])
    ]
    # `output_word` is a magnitude; `negated` carries the sign. Expose the full
    # signed kernel so callers do not mistake an all-positive magnitude list for
    # a low-pass response (the sign is applied by the DSP's expansion).
    derived_map = [
        {
            "record_index": index,
            "x_word": item["x_word"],
            "y_word": item["y_word"],
            "output_word": item["output_word"],
            "scale_nibble": item["scale_nibble"],
            "negated": item["negated"],
        }
        for index, item in enumerate(decoded)
    ]
    signed_words = [
        -item["output_word"] if item["negated"] else item["output_word"]
        for item in decoded
    ]
    return {
        "schema_version": 1,
        "kind": "decoded-kemper-amp-blob",
        "bank": bank,
        "function": function,
        "payload_size": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "discriminator": discriminator,
        "layout": {
            "schema": layout["schema"],
            "record_start": record_start,
            "header_size": layout["header_size"],
            "envelope_header_size": layout.get("envelope_header_size"),
            "length_word_offset": layout.get("length_word_offset"),
            "header_preview": list(layout["header_preview"]),
        },
        "checksum": {
            "observed": checksum_observed,
            "expected": checksum_expected,
            "valid": checksum_observed == checksum_expected,
        },
        "record": {
            "byte_count": len(record_bytes),
            "word_count": len(words),
            "seed_words": words[:2],
            "normalization_mode": mode,
            "normalization_confidence": confidence,
            "loop_count": loop_count,
            "compact_start_word": compact_start_word,
            "compact_pair_count": pair_count,
        },
        "parser_metadata": parser_metadata,
        "derived_word_count": len(derived_words),
        "derived_words": derived_words,
        "derived_preview": derived_words[:16],
        "derived_map_preview": derived_map_preview,
        "derived_map": derived_map,
        "signed_words": signed_words,
    }


_TRACE_FIELD = re.compile(
    r"addr=(?P<addr>[0-9a-f]+) val=(?P<value>[0-9a-f]+) pc=(?P<pc>[0-9a-f]+)"
)


def compare_derived_trace(
    path: Path,
    expected: list[int],
    *,
    base: int = 0xF2C,
    trace_pcs: tuple[int, ...] = (0x3B6A, 0x3BD4),
) -> dict[str, Any]:
    """Compare the first decoded-state write block with decoded words."""

    observed: list[tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _TRACE_FIELD.search(line)
        if not match or int(match["pc"], 16) not in trace_pcs:
            continue
        address = int(match["addr"], 16)
        if base <= address < base + len(expected):
            observed.append((address, int(match["value"], 16)))

    mismatches = []
    for index, (address, actual) in enumerate(observed[: len(expected)]):
        wanted = expected[index]
        if actual != wanted:
            mismatches.append(
                {"index": index, "address": address, "expected": wanted, "observed": actual}
            )
    complete = len(observed) >= len(expected)
    return {
        "path": str(path.resolve()),
        "base": base,
        "observed_count": len(observed),
        "expected_count": len(expected),
        "trace_pcs": [f"0x{pc:04x}" for pc in trace_pcs],
        "complete": complete,
        "mismatch_count": len(mismatches),
        "matches": complete and not mismatches,
        "mismatches": mismatches[:16],
    }


def _blob_hex(value: int) -> str:
    return f"0x{value:06x}"


CAB_BANK = 0x31


AMP_BANK = 0x21


FLAT_UNIT = 1.0 / 128.0


BIN_HZ = 48000.0 / 512.0


CURVE_GENERATION_MAX = 300


class CabRecordError(RuntimeError):
    pass


def cab_block(path: Path, bank: int = CAB_BANK) -> bytes:
    """Return the stored block for *bank* from a rig or cab preset."""
    path = Path(path)
    if path.suffix.lower() == ".stream":
        raise CabRecordError(
            f"{path}: .stream decoding is not bundled with this repository; "
            "pass the .krig/.kipr rig file instead")

    data = path.read_bytes()
    for marker in (b"KTrk", b"MTrk"):
        start = data.find(marker)
        if start >= 0:
            break
    else:
        raise CabRecordError(f"{path}: neither a KTrk nor an MTrk chunk")
    # split_events insists on KTrk; the .kipr cab presets use MTrk.
    _prefix, events = bpk.split_events(b"KTrk" + data[start + 4:])
    for event in events:
        payload = event["payload"]
        if not bpk.is_blob(payload) or bpk.blob_bank(payload) != bank:
            continue
        stored = payload[6:][7:]
        block = stored[:-1] if stored.endswith(b"\xF7") else stored
        bpk.block_layout(block)          # validates the declared word count
        return block
    raise CabRecordError(f"{path}: no bank 0x{bank:02x} blob")


def decode(path: Path, bank: int = CAB_BANK) -> dict:
    """Decode one bank and return its vector plus the provenance of the decode."""
    block = cab_block(path, bank)
    info = blob.decode_blob_payload(block, bank=bank)
    schema, _start, declared = bpk.block_layout(block)
    signed = info["signed_words"]
    return {
        "path": str(path),
        "bank": bank,
        "schema": schema,
        "discriminator": block[0],
        "block_bytes": len(block),
        "declared_words": declared,
        "record_words": info["record"]["word_count"],
        "normalization_mode": info["record"]["normalization_mode"],
        "values": len(signed),
        "vector": [value / float(2 ** 23) for value in signed],
        "checksum_valid": info["checksum"]["valid"],
    }


def describe(vector: list[float]) -> str:
    """Say what kind of vector the decode produced, and what that implies."""
    peak = max(range(len(vector)), key=lambda index: abs(vector[index])) if vector else -1
    peak_value = abs(vector[peak]) if vector else 0.0
    if peak_value > 0.0:
        rest = [value for index, value in enumerate(vector) if index != peak]
        if rest and max((abs(value) for value in rest), default=0.0) < 1e-3 * peak_value:
            return f"unit impulse at index {peak} — a flat response"
    if len(vector) <= CURVE_GENERATION_MAX:
        return (f"legacy magnitude curve ({sum(1 for v in vector if v)} non-zero values); "
                "the player applies this directly")
    return (f"{len(vector)} values — NOT presented as a magnitude curve: this "
            "generation is the tap-storing one (its flat record is an impulse)")


def bands(low: float, high: float, per_octave: int) -> list[float]:
    """True 1/`per_octave`-octave edges anchored at *low*.

    Exact `2**(1/per_octave)` steps, not a rounded band count: a stretch of 0.04 %
    moves the 7.1-7.3 kHz rows by up to 2 dB on this slope.
    """
    ratio = 2.0 ** (1.0 / per_octave)
    edges = [low]
    while edges[-1] < high:
        edges.append(edges[-1] * ratio)
    return edges


def band_curve(vector: list[float], edges: list[float]) -> list[float]:
    """Mean |value| per band, in dB re the flat unit.

    Bins are picked by index range rather than by centre so a band narrower than one
    93.75 Hz bin still averages one bin instead of reporting an empty band.
    """
    out: list[float] = []
    for low, high in zip(edges, edges[1:]):
        start = max(1, int(math.floor(low / BIN_HZ)))
        end = max(start + 1, int(math.ceil(high / BIN_HZ)))
        picked = [abs(value) for value in vector[start:end] if value]
        out.append(20.0 * math.log10(sum(picked) / len(picked) / FLAT_UNIT)
                   if picked else float("nan"))
    return out


def shape_error(a: list[float], b: list[float]) -> dict:
    """Level-removed rms difference of two curves, in dB (nan bands skipped)."""
    pairs = [(x, y) for x, y in zip(a, b) if not math.isnan(x) and not math.isnan(y)]
    if not pairs:
        return {"bands": 0, "level": float("nan"), "shape": float("nan")}
    diff = [x - y for x, y in pairs]
    level = sum(diff) / len(diff)
    centred = [value - level for value in diff]
    return {"bands": len(pairs), "level": level,
            "shape": math.sqrt(sum(value * value for value in centred) / len(centred))}


def identical(a: list[float], b: list[float]) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= 1e-9 for x, y in zip(a, b))


sys.path.insert(0, str(ROOT / "src"))


def _param_varlen(data: bytes, index: int) -> tuple[int, int]:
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
