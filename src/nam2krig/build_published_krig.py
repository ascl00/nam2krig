#!/usr/bin/env python3
"""Build a .krig from a profiler session's published profile banks.

Takes an owner-held template rig and replaces some or all of its four
function-0x04 profile BLOBs (banks 0x11/0x21/0x31/0x41) with profile blocks that
another source supplies — by default the four manufacturer-SysEx messages a
profiling session publishes (in a capture file as `SYSEX ...` lines).

Everything else in the template — ordinary parameters, names, the KThd header —
is preserved byte for byte. The SysEx length, the 14-bit declared-size field and
the KTrk chunk length are recomputed.

`--banks` selects which banks to replace, and `--bank-source` takes the blocks
from another `.krig` instead of a session capture. Together they turn this into a
general bank-swap tool, which is what the attribution controls need: build a rig
that differs from the template in exactly one profile bank.

WIRE FORMAT (corrected 2026-11-17; the earlier reading was wrong)
A published wire payload is NOT the stored record. It is a 2-byte 14-bit length
followed by a complete *legacy-generation* profile block:

    payload = encode14(len(block)) + block
    block   = 0x03 discriminator + 522 record words + 7-bit checksum   (524 bytes)

All four published banks satisfy this exactly: prefix == remaining length,
block[0] == 3, checksum valid under the same equation the container uses. The
legacy block can therefore be stored verbatim, and `--store-as` defaults to doing
so. `--store-as prof20` re-encodes the record words into the template's Prof20
envelope instead; that transform is *not* proven and is what an earlier version
of this tool did unconditionally.

HONESTY NOTE (read before trusting the output)
Two envelope generations exist in the wild: legacy (0x03, 522 words) and Prof20
(0x04, 26-byte header + 526 words). The corpus is otherwise all-one-generation
per rig, but the discriminator is per block, so a per-block choice is legal in
the container. What is not proven is that a *profiled* legacy block is
semantically equivalent to a Prof20 record of the same amp. Structural
validation is evidence that the block is parsed as profile state, not proof of semantic
identity. Load it on hardware before believing it.

This tool writes a rig assembled from the user's own assets; it never
redistributes third-party rig packs.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

BLOB_BANKS = (0x11, 0x21, 0x31, 0x41)
SYSEX_MFR = b"\x00\x20\x33"
FUNCTION_BLOB = 0x04
PROF20_PREFIX = bytes((0x14, 0x01))

# A source bank is either a complete stored block ("block") or bare Prof20
# record words ("words") that still need the template's envelope.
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
    """The 7-bit checksum the DSP BLOB handler uses (recovered, see decode_amp_blob).

    Takes the bytes that PRECEDE the checksum. (The verification helper in
    src/nam2krig/decode_amp_blob.py takes the payload *including* the checksum and skips
    its last byte; passing a payload-less body to that form silently drops the
    final record word, which is a real bug this writer had.)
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
# `Stack/Amp` is unit 1280; the per-field ids below it are 1280..1303. The whole range delimits an
# echo block; only
# CAPTURED_AMP_PARAMETERS are part of the settings the applier writes.
AMP_UNIT_IDS = range(1280, 1304)
AMP_REPORT_NAMES = {1280: "Type", 1283: "Volume", 1284: "Gain", 1285: "CleanGain",
                    1286: "Definition", 1287: "Clarity", 1293: "AmpGainOriginal",
                    1294: "AmpDefinitionOriginal", 1296: "AmpModelWatermark",
                    1297: "AmpModelOriginal", 1300: "AmpModelGain",
                    1301: "BrightCabIntensity"}
# The fields that make an echo block a usable capture: the profiler writes Gain and
# AmpGainOriginal together, so a block carrying only one of them is a partial report.
REQUIRED_AMP_SETTINGS = ("Gain", "AmpGainOriginal")
# An echo block is a run of function-0x0B amp reports with no report further apart than this.
# Adjacent reports inside one block are 200-400 frames apart in every archived session; the
# rig-load echo and the finalised echo are tens of thousands of frames apart.
AMP_REPORT_GAP_FRAMES = 16_384
# Banks published by one transaction arrive ~20 000 frames apart; separate publications are
# seconds apart. A bank 0x11 also always opens a publication, so either test splits them.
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
