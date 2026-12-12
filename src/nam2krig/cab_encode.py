#!/usr/bin/env python3
"""Step 1: encode a computed 256-bin cabinet magnitude curve into bank `0x31`.

The decoder (`decode_cab_record` + `decode_amp_blob` + `normalize_amp_record`) is a chain of
integer operations from the 522 stored record bytes to the 260 signed words the player
applies. This tool inverts it:

  1. `normalize_high_mode` is a whitening recurrence whose accumulator chain depends only on
     the two seed words, not on the data — so it can be run forward and its per-word high
     field `A_hw[i]` used as a one-time pad.
  2. Each stored byte `s_i` enters as `hw_i = A_hw[i] ^ (s_i << 16)`, and the normalized word
     keeps only `((hw_i >> 16) & 0x7F) << 16`. So `s_i = ((A_hw[i] >> 16) & 0x7F) ^ b_i`
     for any desired 7-bit field `b_i`.
  3. Two consecutive normalized words form one value: `W = 128*o_i + o_{i+1}`,
     `H = W >> 16`, with `e = (H >> 9) & 0xF`, `m = H & 0x1FF`, `neg = H >= 8192`, and the
     decoded magnitude `= m` (e = 0) or `(m + 512) << (e - 1)`. That is a 9-bit mantissa with
     a 4-bit exponent — ~0.1 % resolution — and it is invertible exactly: `H = 128*b_i + b_{i+1}`
     covers every H in 0..16383.

Round-trip control: re-encoding the rig's *own* 260 decoded values must reproduce its
522 stored bytes byte-for-byte. If it does, the inverse is the encoder.

Usage::

    # round-trip control and write a rig with a computed curve
    PYTHONPATH=src python3 -m nam2krig.cab_encode \
        "yourrig.krig" \
        --out out/cab_computed --curve shelf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from . import build_published_krig as bpk  # noqa: E402
from . import decode_cab_record as dcr  # noqa: E402
from .decode_amp_blob import decode_blob_payload  # noqa: E402
from .normalize_amp_record import (  # noqa: E402
    NORMALIZER_X1, add56, arithmetic_shift_right56, convert24_to56, high_word,
    normalize_high_mode,
)

BIN_HZ = 48000.0 / 512.0      # the record's own bin spacing, from the archived decode
FLAT_UNIT = 1.0 / 128.0       # a flat record reads 1/128 per bin, i.e. 0 dB
HEADER_PAIRS = 4              # decoded[0:4] are header; decoded[4:260] are the 256 bins


def record_bytes(block: bytes) -> bytes:
    schema, start, count = bpk.block_layout(block)
    if schema != "legacy":
        raise SystemExit(f"this tool encodes the legacy (0x03, 522-word) generation, got {schema}")
    return block[start:start + count]


def stored_words(block: bytes) -> list[int]:
    return [value << 16 for value in record_bytes(block)]


def accumulator_high_fields(words: list[int]) -> list[int]:
    """Run the whitening recurrence forward and return `A_hw[i]` for every stored byte.

    Transcribed from `normalize_amp_record.normalize_high_mode`; the accumulator before the
    source XOR is captured instead of the normalized word. It depends only on `words[0]`
    and `words[1]`, so it is a fixed pad for any record with these seeds.
    """
    loop_count = len(words) - 2
    normalized = [word & 0xFFFFFF for word in words]
    accumulator = convert24_to56(normalized[0])
    x0 = normalized[1]
    out = []
    for index in range(loop_count):
        old_a1 = high_word(accumulator)
        accumulator = convert24_to56(x0)
        x0 = old_a1
        accumulator = arithmetic_shift_right56(accumulator)
        accumulator = add56(accumulator, convert24_to56(x0))
        accumulator = add56(accumulator, convert24_to56(NORMALIZER_X1))
        out.append(high_word(accumulator))
        source = normalized[index + 2]
        accumulator ^= convert24_to56(source)
        accumulator ^= convert24_to56(source)
    return out


def magnitude_to_h(magnitude: int, negative: bool) -> int:
    """Invert the decoder's float-ish field: |word| -> (exponent, mantissa) -> H."""
    if magnitude < 0:
        raise ValueError("magnitude must be non-negative")
    if magnitude < 512:
        e, m = 0, magnitude
    else:
        e = None
        for candidate in range(1, 16):
            shifted = magnitude >> (candidate - 1)
            if 512 <= shifted <= 1023:
                e = candidate
                m = shifted - 512
                break
        if e is None:
            # Clamp into the top exponent's window rather than silently wrapping.
            e, m = 15, min(511, (magnitude >> 14) - 512)
    h = (e << 9) | m
    if negative:
        h += 8192
    return h


def h_to_magnitude(h: int) -> tuple[int, bool]:
    """The decoder's side, for self-checks."""
    negative = h >= 8192
    if negative:
        h -= 8192
    e, m = (h >> 9) & 0xF, h & 0x1FF
    value = m if e == 0 else (m + 512) << (e - 1)
    return value, negative


def encode_bins(template_block: bytes, bins: list[float], keep_header: bool = True) -> bytes:
    """Return a legacy block whose 256 applied bins are `bins` (linear, re the flat unit)."""
    if len(bins) != 256:
        raise ValueError("need exactly 256 bins")
    words = stored_words(template_block)
    normalized = normalize_high_mode(words, len(words) - 2)
    ahw = accumulator_high_fields(words)

    # Target normalized words: header pairs keep the template's own values; the 256 bins
    # replace decoded[4:260], i.e. normalized[10:522].
    target = list(normalized)
    for k, value in enumerate(bins):
        magnitude = int(round(abs(value) * (2 ** 23)))
        magnitude = min(magnitude, 2 ** 23 - 1)
        h = magnitude_to_h(magnitude, value < 0)
        base = 10 + 2 * k                       # normalized index of pair (4 + k)
        target[base] = ((h >> 7) & 0x7F) << 16        # b_i  = H // 128
        target[base + 1] = (h & 0x7F) << 16           # b_{i+1} = H % 128
    if not keep_header:
        raise SystemExit("header must be kept: it is not part of the applied curve")

    # Invert the whitening byte by byte.
    stored = [0] * len(words)
    stored[0], stored[1] = words[0], words[1]
    for i in range(len(words) - 2):
        b = (target[i + 2] >> 16) & 0x7F
        stored[i + 2] = (((ahw[i] >> 16) & 0x7F) ^ b) << 16

    record = bytes((word >> 16) & 0x7F for word in stored)
    body = bytes((template_block[0],)) + record
    return body + bytes((bpk.blob_checksum(body),))


def decoded_words(block: bytes) -> list[int]:
    return decode_blob_payload(block, bank=0x31)["signed_words"]


def curve_shelf(f) -> float:
    """A smooth, deliberately non-flat target: +6 dB low shelf, a 443 Hz dip, HF rolloff.

    Expressed in dB re the flat unit, so a flat record is the zero function. Chosen to be
    analytic (no fitting, no score) and to exercise every part of the scale.
    """
    if f <= 0:
        return 0.0
    low = 6.0 / (1.0 + (f / 120.0) ** 2)                      # +6 dB well below 120 Hz
    dip = -9.0 / (1.0 + ((math.log2(max(f, 1.0) / 443.0)) / 0.18) ** 2)   # notch at 443 Hz
    hf = -18.0 / (1.0 + (5000.0 / max(f, 1.0)) ** 4)          # -18 dB well above ~5 kHz
    return low + dip + hf


def curve_bin_values(function, bin_hz: float = BIN_HZ) -> list[float]:
    """256 linear magnitudes on the record's own bin grid, relative to the flat unit."""
    out = []
    for k in range(256):
        f = k * bin_hz
        db = function(f)
        out.append(FLAT_UNIT * 10.0 ** (db / 20.0))
    return out


CURVES = {"shelf": curve_shelf}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rig", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--curve", choices=sorted(CURVES), default="shelf")
    p.add_argument("--write-rig", action="store_true",
                   help="also write <out>/rig.krig with bank 0x31 replaced")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    template = args.rig.read_bytes()
    block = dcr.cab_block(args.rig, 0x31)
    words = decoded_words(block)
    print(f"template 0x31: {len(block)} B, {len(words)} decoded words "
          f"({len(words) - HEADER_PAIRS} bins), checksum {'ok' if bpk.looks_like_block(block) else 'BAD'}")

    # ---- round-trip control: re-encode the rig's own values -------------------------
    # Keep the *whole* decoded vector, including the 4 header words, so the byte-level
    # round-trip is a complete test of the inverse rather than of the bin path only.
    words_r = stored_words(block)
    normalized = normalize_high_mode(words_r, len(words_r) - 2)
    ahw = accumulator_high_fields(words_r)
    re_stored = [0] * len(words_r)
    re_stored[0], re_stored[1] = words_r[0], words_r[1]
    for i in range(len(words_r) - 2):
        b = (normalized[i + 2] >> 16) & 0x7F
        re_stored[i + 2] = (((ahw[i] >> 16) & 0x7F) ^ b) << 16
    re_record = bytes((word >> 16) & 0x7F for word in re_stored)
    roundtrip_ok = re_record == record_bytes(block)
    print(f"round-trip control: re-encoded record == stored record: {roundtrip_ok}")

    # ---- the computed curve ---------------------------------------------------------
    bins = curve_bin_values(CURVES[args.curve])
    new_block = encode_bins(block, bins)
    new_words = decoded_words(new_block)
    applied = new_words[HEADER_PAIRS:]
    want = [int(round(abs(v) * (2 ** 23))) for v in bins]
    got = [abs(v) for v in applied]
    sign_ok = all((a < 0) == (b < 0) for a, b in zip(applied, bins))
    err_db = [20 * math.log10(max(g, 1) / max(w, 1)) for g, w in zip(got, want)]
    worst = max(range(len(err_db)), key=lambda i: abs(err_db[i]))
    print(f"computed curve: {len(bins)} bins, {20 * math.log10(max(bins) / FLAT_UNIT):+.1f} .. "
          f"{20 * math.log10(min(bins) / FLAT_UNIT):+.1f} dB re flat, signs preserved {sign_ok}")
    print(f"decode of the written block vs the computed curve: exact words "
          f"{sum(1 for g, w in zip(got, want) if g == w)}/{len(want)}, "
          f"max {abs(err_db[worst]):.4f} dB at bin {worst} ({worst * BIN_HZ:.0f} Hz), "
          f"rms {math.sqrt(sum(e * e for e in err_db) / len(err_db)):.4f} dB")

    report = {
        "rig": str(args.rig),
        "template_block_sha256": hashlib.sha256(block).hexdigest(),
        "record_words": len(words_r),
        "bins": len(applied),
        "roundtrip_byte_identical": roundtrip_ok,
        "curve": args.curve,
        "bin_hz": BIN_HZ,
        "curve_db_re_flat": [round(20 * math.log10(v / FLAT_UNIT), 3) for v in bins],
        "written_block_sha256": hashlib.sha256(new_block).hexdigest(),
        "self_check": {
            "exact_words": sum(1 for g, w in zip(got, want) if g == w),
            "total_words": len(want),
            "max_abs_db_error": round(abs(err_db[worst]), 5),
            "rms_db_error": round(math.sqrt(sum(e * e for e in err_db) / len(err_db)), 5),
            "signs_preserved": sign_ok,
        },
    }

    (args.out / "cab_block.bin").write_bytes(new_block)
    if args.write_rig:
        template_bytes = args.rig.read_bytes()
        built, replaced = bpk.build(template_bytes, {0x31: ("block", new_block)},
                                    banks=(0x31,), store_as="verbatim")
        target = args.out / "rig.krig"
        target.write_bytes(built)
        report["written_rig"] = str(target)
        report["replaced"] = replaced
        print(f"written rig: {target} ({replaced})")
    (args.out / "cab_encode.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"written: {args.out}/cab_encode.json, cab_block.bin"
          + (", rig.krig" if args.write_rig else ""))
    return 0 if roundtrip_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
