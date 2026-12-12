#!/usr/bin/env python3
"""Reference the active high-mode amp-record normalizer.

The recurrence is the P24 path at 0x003c5b..0x003c6e in the aligned 14.2.2
fixture. It operates on high-justified 24-bit DSP words and is intentionally
kept separate from the compact-field decoder: normalization changes the
record in place before the later 0x003bd1 unpacker runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from .decode_amp_record import MASK24, MASK56, sign_extend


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("words", nargs="+", type=lambda value: int(value, 0))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--mode", choices=("high", "low"), default="high")
    args = parser.parse_args(argv)
    normalizer = normalize_high_mode if args.mode == "high" else normalize_low_mode
    for word in normalizer(args.words, args.count):
        print(f"0x{word:06x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
