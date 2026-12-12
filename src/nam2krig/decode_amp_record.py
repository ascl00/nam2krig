#!/usr/bin/env python3
"""Decode one compact Kemper amp-state record.

This implements the record unpacking sequence for the compact (legacy) record
format. It is useful for auditing profile state and for generating hypotheses about
the opaque payload; it is not a NAM-weight
decoder and does not infer semantic Kemper field names.
"""

from __future__ import annotations

import argparse
import json
from typing import Any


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("x_word", type=lambda value: int(value, 0), help="24-bit X source word")
    parser.add_argument("y_word", type=lambda value: int(value, 0), help="24-bit Y source word")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    report = decode_record(args.x_word, args.y_word)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for key, value in report.items():
            if isinstance(value, int):
                print(f"{key}: {_hex(value)}")
            else:
                print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
