#!/usr/bin/env python3
"""Inspect and decode the recovered compact Kemper amp-state BLOB path.

This is an evidence-bounded reader for the current 14.2.2 DSP fixture. It
decodes the observed wire payload shape, checksum, normalization, and compact
record expansion. It does not assign semantic names to the resulting words,
write a Kemper file, or claim to synthesize a profile from NAM weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any
from collections.abc import Iterable

ROOT = Path(__file__).resolve().parents[2]

from .decode_amp_record import decode_record  # noqa: E402
from .normalize_amp_record import (  # noqa: E402
    normalize_high_mode,
    normalize_low_mode,
)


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


def _hex(value: int) -> str:
    return f"0x{value:06x}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--payload", type=Path, help="raw payload bytes")
    source.add_argument("--stream", type=Path, help="concatenated runtime stream")
    parser.add_argument("--bank", type=lambda value: int(value, 0))
    parser.add_argument("--occurrence", type=int, default=0)
    parser.add_argument("--mode", choices=("auto", "high", "low-static"), default="auto")
    parser.add_argument("--derived-trace", type=Path)
    parser.add_argument("--derived-base", type=lambda value: int(value, 0), default=0xF2C)
    parser.add_argument(
        "--derived-pc",
        type=lambda value: int(value, 0),
        action="append",
        help="decoded-state write PC to compare (repeatable; default: 0x3b6a and 0x3bd4)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.stream:
            if args.bank is None:
                parser.error("--bank is required with --stream")
            matches = read_stream_blobs(args.stream, args.bank)
            if not matches:
                raise ValueError(f"bank 0x{args.bank:02x} was not found in the stream")
            if args.occurrence < 0 or args.occurrence >= len(matches):
                raise ValueError(
                    f"occurrence {args.occurrence} is outside 0..{len(matches) - 1}"
                )
            selected = matches[args.occurrence]
            report = decode_blob_payload(
                selected["payload"],
                bank=selected["bank"],
                function=selected["function"],
                mode=args.mode,
            )
            report["source"] = {
                "kind": "runtime-stream",
                "path": str(args.stream.resolve()),
                "frame_index": selected["frame_index"],
                "bank_occurrence": args.occurrence,
            }
        else:
            report = decode_blob_payload(
                args.payload.read_bytes(), bank=args.bank, mode=args.mode
            )
            report["source"] = {"kind": "payload", "path": str(args.payload.resolve())}
        if args.derived_trace:
            report["derived_trace"] = compare_derived_trace(
                args.derived_trace,
                report["derived_words"],
                base=args.derived_base,
                trace_pcs=tuple(args.derived_pc or (0x3B6A, 0x3BD4)),
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"source: {report['source']['path']}")
        print(f"payload: {report['payload_size']} B sha256={report['payload_sha256']}")
        print(f"bank: {report['bank']!r} discriminator: {_hex(report['discriminator'])}")
        checksum = report["checksum"]
        print(
            "checksum: "
            f"{'valid' if checksum['valid'] else 'INVALID'} "
            f"observed={_hex(checksum['observed'])} expected={_hex(checksum['expected'])}"
        )
        record = report["record"]
        print(
            f"record: {record['word_count']} words, loop={record['loop_count']}, "
            f"mode={record['normalization_mode']}"
        )
        print("derived preview:", " ".join(_hex(value) for value in report["derived_preview"]))
        if "derived_trace" in report:
            trace = report["derived_trace"]
            print(
                f"derived trace: {'PASS' if trace['matches'] else 'FAIL'} "
                f"observed={trace['observed_count']} expected={trace['expected_count']} "
                f"mismatches={trace['mismatch_count']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
