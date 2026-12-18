#!/usr/bin/env python3
"""One four-bank builder for the direct-record family - **no source bytes, ever**.

The rule (owner, 2026-12-07)
----------------------------
No bank value may be copied from a source krig. Every bank is either

* **computed** - we measure/encode it here (a 256-bin curve into a fresh legacy block with a
                 fixed seed pair and the **computed neutral header**), or
* **session**  - the DSP published it during a profiling session (supplied block, verified), or
* **asset**    - a **cabinet asset**: the `0x31`/`0x41` records of a cabinet *preset*
                 (`.kpreset` / a cab-only `.kipr`), carried verbatim. This is an IR-like input,
                 not profile data: it is the cabinet we choose to ship, recorded by name and
                 sha256, exactly as an impulse response would be. The builder refuses any asset
                 file that also carries amp profile banks (`0x11`/`0x21`), so a *rig* can never
                 be laundered through this path.

A source rig may supply **ordinary parameters only** (Gain, Volume, Definition, tonestack,
cabinet settings ...); its profile banks may not be used as a block, a header or a seed source.

Why an `asset` kind and not a copy
----------------------------------
The no-source-copy policy is about **profile** banks: a donor's amp/cab curve would make the
result depend on the donor instead of our measurement. A cabinet preset is the input we are
converting *to*, not a profile we borrowed: a cab-enabled build needs a real cabinet record in
`0x31`, and there is no encoder from an IR in this tree, so the cabinet record is an asset.
It is provenance'd `asset`, never `computed` or
`session`, so a report can always tell the difference.

To reproduce an archived *transplant* build, `legacy_source_copy=True` is required, and every
bank built through it is marked `transplant-legacy`, printed as a warning, and refused by any
path that claims to convert. It is not the default and must never be one.

Why this replaced the previous contract
---------------------------------------
The earlier builder fixed a real header-carrying bug by deriving each bank onto *the source
rig's own block* and copying the other banks verbatim. That was correct as a stopgap, but it
is still a source copy: the `0x31` header (a live post-shaper shelf), the seeds and the
three untouched banks all came out of the reference. The derived path now owns the whole
four-bank block set, and the shelf is carried by the measured record instead of the header.

Read-back
---------
Every build re-reads the written rig and checks, for **all four banks**: block size,
discriminator, declared word count, checksum, the two seed words, the four header values
and the 256 bins (exact decoded words plus dB error vs the requested curve). A mismatch
raises `BuildError` naming the bank and the field. `build.json` (next to the rig, unless
`write_report=False`) carries per-bank `provenance` and header/seeds/bin error/block md5, and
`provenance.txt` carries one line naming every bank's origin and provenance.

This module writes only the rig it is asked for; it never edits an archived build.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from . import build_published_krig as bpk  # noqa: E402
from . import decode_cab_record as dcr  # noqa: E402
from .cab_encode import (  # noqa: E402
    FLAT_UNIT, accumulator_high_fields, magnitude_to_h, record_bytes, stored_words,
)
from .decode_amp_blob import decode_blob_payload  # noqa: E402
from .normalize_amp_record import normalize_high_mode  # noqa: E402

BANKS = (0x11, 0x21, 0x31, 0x41)
SCHEMA = "four-bank-build/3"
BIN_TOLERANCE_DB = 0.02          # format bound: 9-bit mantissa floors at 1/512 = 0.017 dB
TABLE_SOURCE = "source"
TABLE_CONTAINER = "container"
TABLE_COMPUTED = "computed"

# --------------------------------------------------------------------------- computed constants
# Provenance vocabulary. "session" is a DSP-published block; "computed" is ours; "asset" is a
# cabinet preset's own record (IR-like input, see the module docstring).
PROV_SESSION = "session"
PROV_COMPUTED = "computed"
PROV_ASSET = "asset"
PROV_TRANSPLANT = "transplant-legacy"

# The `0x31` header slot 0 drives a post-shaper low shelf (0.5 -> 0 is
# -15.6 dB at 100 Hz). The neutral value was *measured* by sweeping the field on a flat
# record and taking the top of its range, where the shelf has stopped moving.
# It is pinned as a computed constant for every bank; it is
# not read from the source or from the container.
NEUTRAL_HEADER_VALUE = 1.0
NEUTRAL_HEADER = (NEUTRAL_HEADER_VALUE, -1.0, -1.0, -1.0)
# A fixed whitening-pad key. The seeds are the decoder's pad only, so any
# 7-bit pair is audio-inert; a constant makes the block reproducible without a source.
NEUTRAL_SEEDS = (0x27, 0x53)


class BuildError(RuntimeError):
    pass


def _retry(fn, tries: int = 12, delay: float = 0.5):
    """Retry a filesystem read.

    The workspace is under an iCloud-synced `~/Documents`, and a freshly written or synced file
    can transiently fail to open. That is an `ENOENT` for a fixture that is present, not a
    missing one, so reads retry before failing the build.
    """
    import time
    last_error = None
    for attempt in range(tries):
        try:
            return fn()
        except FileNotFoundError as exc:
            last_error = exc
            time.sleep(delay * (attempt + 1))
    raise BuildError(f"could not read a fixture after {tries} tries: {last_error}") from last_error


@dataclass(frozen=True)
class BankPlan:
    """One bank's intent.

    * `kind="derive"` (default) = a **computed** bank: encode `bins` into a fresh block with the
      computed neutral header and a fixed seed pair. `template="computed"` (the default) is
      the only allowed template unless the legacy escape hatch is on.
    * `kind="session"` = a **session** bank: `block` is the DSP-published legacy block, carried
      verbatim after verification.
    * `kind="asset"` = an **asset** bank: `source` is a cabinet preset file (`.kpreset` or a
      cab-only `.kipr`) and this bank's record is carried verbatim. The file must not carry
      amp banks `0x11`/`0x21`; see `asset_bank`.
    * `kind="copy"` and `template="source"|"container"` are **transplant-legacy** only and are
      refused unless `build_rig(legacy_source_copy=True)` is passed explicitly.
    """

    kind: str = "derive"                        # "derive" | "session" | "asset" | "copy"
    bins: tuple[float, ...] | None = None       # 256 linear magnitudes for "derive"
    template: str = TABLE_COMPUTED              # "computed" | "source" | "container"
    header: tuple[float, float, float, float] | None = None   # decoded values, 2**23 = 1.0
    seeds: tuple[int, int] | None = None        # stored 7-bit seed bytes
    source: Path | None = None                  # per-bank asset or source rig (legacy only)
    block: bytes | None = None                  # a session-published legacy block
    reason: str = ""

    def resolved_template(self) -> str:
        if self.kind == "session":
            return PROV_SESSION
        if self.kind == "asset":
            return PROV_ASSET
        if self.kind == "copy":
            return TABLE_SOURCE
        return self.template

    def wants_legacy_copy(self) -> bool:
        return self.kind == "copy" or self.template in (TABLE_SOURCE, TABLE_CONTAINER)


@dataclass
class BuildResult:
    report: dict
    path: Path
    build_json: Path | None = None
    provenance: Path | None = None


# --------------------------------------------------------------------------- record codec
def decode_bank_words(block: bytes, bank: int) -> list[int]:
    return decode_blob_payload(block, bank=bank)["signed_words"]


def seed_words(block: bytes) -> list[int]:
    return list(record_bytes(block)[:2])


def _set_pair(target: list[int], base: int, h: int) -> None:
    target[base] = ((h >> 7) & 0x7F) << 16
    target[base + 1] = (h & 0x7F) << 16


def _magnitude_h(value: float, clamp: int = 2 ** 23 - 1) -> int:
    magnitude = min(int(round(abs(value) * (2 ** 23))), clamp)
    return magnitude_to_h(magnitude, value < 0)


def blank_legacy_block() -> bytes:
    """A blank 524-byte legacy block: discriminator 3, 522 zero record bytes, checksum.

    It carries no source information. `encode_record` derives the whitening pad from the seed
    words it is given and writes the four header values and all 256 bins, so the zero payload
    never survives into a computed bank. It exists only to give the encoder a 522-word frame.
    """
    body = bytes((3,)) + bytes(522)
    return body + bytes((bpk.blob_checksum(body),))


# --------------------------------------------------------------------------- cabinet assets
def asset_banks(path) -> dict[int, bytes]:
    """Every BLOB bank in a cabinet preset, keyed by bank number.

    Accepts the two container flavours a cabinet is exported in (`KTrk` for the modern
    `.kpreset`, `MTrk` for an old MIDI-file `.kipr`). Raises `BuildError` when the file carries
    amp profile banks (`0x11`/`0x21`), because an `asset` bank must be a **cabinet**, not a
    profile: copying a donor profile's banks is what the no-source-copy policy forbids.
    """
    path = Path(path)
    data = _retry(path.read_bytes)
    for marker in (b"KTrk", b"MTrk"):
        start = data.find(marker)
        if start >= 0:
            break
    else:
        raise BuildError(f"{path.name}: neither a KTrk nor an MTrk chunk (not a Kemper preset)")
    _prefix, events = bpk.split_events(b"KTrk" + data[start + 4:])
    found: dict[int, bytes] = {}
    for event in events:
        payload = event["payload"]
        if not bpk.is_blob(payload):
            continue
        stored = payload[6:][7:]
        block = stored[:-1] if stored.endswith(b"\xF7") else stored
        found[bpk.blob_bank(payload)] = block
    if 0x11 in found or 0x21 in found:
        raise BuildError(
            f"{path.name} carries amp profile banks (0x11/0x21): an asset bank must be a "
            "cabinet preset, not a rig; copying a source profile's banks is not allowed")
    if not found:
        raise BuildError(f"{path.name}: no profile BLOB banks")
    return found


def asset_bank(path, bank: int) -> bytes:
    """The `bank` record of a cabinet preset, verified to parse with its declared length."""
    blocks = asset_banks(path)
    if bank not in blocks:
        raise BuildError(f"{Path(path).name}: the cabinet asset has no 0x{bank:02x} bank "
                         f"(it carries {', '.join(f'0x{b:02x}' for b in sorted(blocks))})")
    block = blocks[bank]
    bpk.block_layout(block)                     # validates the declared word count
    if not bpk.looks_like_block(block):
        raise BuildError(f"{Path(path).name} 0x{bank:02x}: checksum does not verify")
    return block


def computed_block(bins, header=None, seeds=NEUTRAL_SEEDS) -> bytes:
    """Encode `bins` into a fresh legacy block with the computed neutral header/seeds."""
    return encode_record(blank_legacy_block(), bins,
                         header=NEUTRAL_HEADER if header is None else header,
                         seeds=NEUTRAL_SEEDS if seeds is None else seeds)


def encode_record(template_block: bytes, bins, header=None, seeds=None) -> bytes:
    """Encode `bins` (256 linear magnitudes) into a legacy block.

    The template's own seed words and header are kept unless overridden. Overriding the
    seeds changes the whitening pad, so the stored bytes are re-derived with the new pad
    (the seeds are the pad key, not data).
    """
    if len(bins) != 256:
        raise ValueError("need exactly 256 bins")
    schema, _start, _count = bpk.block_layout(template_block)
    if schema != "legacy":
        raise BuildError(f"the encoder handles the legacy generation only, got {schema}")

    words = stored_words(template_block)
    if seeds is not None:
        if len(seeds) != 2 or any(not 0 <= s <= 0x7F for s in seeds):
            raise BuildError(f"seeds must be two 7-bit bytes, got {seeds!r}")
        words[0], words[1] = (seeds[0] << 16) & 0xFFFFFF, (seeds[1] << 16) & 0xFFFFFF
    normalized = normalize_high_mode(words, len(words) - 2)
    ahw = accumulator_high_fields(words)

    target = list(normalized)
    if header is not None:
        if len(header) != 4:
            raise BuildError("header needs 4 values")
        for k, value in enumerate(header):
            # The decoded header's `-1.0` is the 24-bit saturation field (magnitude 2**23),
            # which the ordinary bin encoder cannot reach; allow that one value here.
            _set_pair(target, 2 + 2 * k, _magnitude_h(float(value), clamp=2 ** 23))
    for k, value in enumerate(bins):
        if not value:
            raise BuildError(f"bin {k} is zero: the encoder's sign path needs a non-zero value")
        _set_pair(target, 10 + 2 * k, _magnitude_h(float(value)))

    stored = [0] * len(words)
    stored[0], stored[1] = words[0], words[1]
    for i in range(len(words) - 2):
        b = (target[i + 2] >> 16) & 0x7F
        stored[i + 2] = (((ahw[i] >> 16) & 0x7F) ^ b) << 16
    record = bytes((word >> 16) & 0x7F for word in stored)
    body = bytes((template_block[0],)) + record
    return body + bytes((bpk.blob_checksum(body),))


# --------------------------------------------------------------------------- read-back
def _bank_checks(built_block: bytes, expected_block: bytes, bank: int,
                 want_bins, template_origin: str, asset: bool = False) -> dict:
    label = f"0x{bank:02x}"
    if built_block != expected_block:
        raise BuildError(f"{label}: written block differs from the encoded block "
                         f"(md5 {hashlib.md5(built_block).hexdigest()} vs "
                         f"{hashlib.md5(expected_block).hexdigest()})")
    schema, _start, declared = bpk.block_layout(built_block)
    if not bpk.looks_like_block(built_block):
        raise BuildError(f"{label}: checksum does not verify")
    if declared != bpk.block_layout(expected_block)[2]:
        raise BuildError(f"{label}: {declared} declared words, expected "
                         f"{bpk.block_layout(expected_block)[2]}")

    got_words = decode_bank_words(built_block, bank)
    want_words = decode_bank_words(expected_block, bank)
    if len(got_words) != len(want_words):
        raise BuildError(f"{label}: decode returned {len(got_words)} values, expected "
                         f"{len(want_words)}")

    if asset:
        # An asset block is carried whole: equality (above) plus the format checks are the
        # whole contract. Its header/bin layout is the preset's own generation (prof20
        # blocks do not have the legacy 4-header + 256-bin layout), so nothing is
        # re-derived and nothing is compared against a requested curve.
        return {
            "block": {"bytes": len(built_block), "schema": schema,
                      "discriminator": built_block[0], "words": declared, "checksum": True,
                      "md5": hashlib.md5(built_block).hexdigest()},
            "header": None,
            "header_signed": None,
            "seeds": None,
            "bins": None,
            "block_bytes_sha256": hashlib.sha256(built_block).hexdigest(),
        }

    if schema != "legacy":
        raise BuildError(f"{label}: schema is {schema}, expected legacy")
    if built_block[0] != 3:
        raise BuildError(f"{label}: discriminator is {built_block[0]}, expected 3")
    if len(built_block) != 524 or declared != 522:
        raise BuildError(f"{label}: block {len(built_block)} B / {declared} words, "
                         "expected 524 B / 522 words")

    got_header, want_header = got_words[:4], want_words[:4]
    if got_header != want_header:
        raise BuildError(f"{label}: header {got_header} != {want_header} ({template_origin})")
    got_seeds = seed_words(built_block)
    want_seeds = seed_words(expected_block)
    if got_seeds != want_seeds:
        raise BuildError(f"{label}: seeds {got_seeds} != {want_seeds} ({template_origin})")

    diff = [g - w for g, w in zip(got_words[4:], want_words[4:])]
    if any(diff):
        k = next(i for i, d in enumerate(diff) if d)
        raise BuildError(f"{label}: decoded bin {k} differs from the template's own "
                         f"decode by {diff[k]} word(s)")

    bins = list(want_bins)
    got = [value / 2.0 ** 23 for value in got_words[4:]]
    # Two comparisons: against the request quantised to the record's own integer word
    # (the fail bound: 9-bit mantissa floors into its window, worst 1/512 = 0.017 dB),
    # and against the raw request (reported: at a tiny bin one word is coarse in dB, so
    # this is the curve's unavoidable rounding, not a write error).
    want_words = [(-1 if v < 0 else 1) * min(int(round(abs(v) * 2 ** 23)), 2 ** 23 - 1)
                  for v in bins]
    got_w = got_words[4:]
    errs = [(abs(20.0 * math.log10(abs(gw) / abs(w))), k, abs(gw), abs(w))
            for k, (gw, w) in enumerate(zip(got_w, want_words)) if gw and w]
    requested = [(abs(20.0 * math.log10(abs(a) / abs(b))), k)
                 for k, (a, b) in enumerate(zip(got, bins)) if a and b]
    sign_ok = all((gw < 0) == (w < 0) for gw, w in zip(got_w, want_words))
    if not sign_ok:
        k = next(i for i, (gw, w) in enumerate(zip(got_w, want_words)) if (gw < 0) != (w < 0))
        raise BuildError(f"{label}: bin {k} sign changed ({got_w[k]} vs {want_words[k]})")
    if errs and max(e for e, *_ in errs) > BIN_TOLERANCE_DB:
        worst = max(errs)
        raise BuildError(f"{label}: bin {worst[1]} off by {worst[0]:.4f} dB from the "
                         f"quantised request ({worst[2]} vs {worst[3]} words; tolerance "
                         f"{BIN_TOLERANCE_DB} dB)")
    exact = sum(1 for gw, w in zip(got_w, want_words) if gw == w)
    return {
        "block": {"bytes": len(built_block), "discriminator": built_block[0],
                  "words": declared, "checksum": True,
                  "md5": hashlib.md5(built_block).hexdigest()},
        "header": [round(v / 2.0 ** 23, 6) for v in got_header],
        "header_signed": got_header,
        "seeds": got_seeds,
        "bins": {"count": 256, "exact_words": exact,
                 "rms_db_vs_quantised": round(math.sqrt(sum(e * e for e, *_ in errs) / len(errs)), 5)
                 if errs else 0.0,
                 "max_db_vs_quantised": round(max(e for e, *_ in errs), 5) if errs else 0.0,
                 "rms_db_vs_request": round(math.sqrt(sum(e * e for e, _ in requested) / len(requested)), 5)
                 if requested else 0.0,
                 "max_db_vs_request": round(max(e for e, _ in requested), 5) if requested else 0.0},
        "block_bytes_sha256": hashlib.sha256(built_block).hexdigest(),
    }


# --------------------------------------------------------------------------- the builder
def build_rig(container: Path, out: Path, *, plans: dict[int, BankPlan],
              reference: Path | None = None, params_from: Path | None = None,
              param_units: tuple[int, ...] = (), explicit_params: dict[tuple[int, int], int] | None = None,
              allow_partial_params: bool = False, legacy_source_copy: bool = False,
              note: str = "", write_report: bool = True) -> BuildResult:
    """Assemble one rig from `container`, with every bank planned explicitly.

    `plans` must name all four banks. A bank is `computed` (derived here from a fresh block
    with the neutral header), `session` (a supplied published block) or `asset` (a cabinet
    preset's own `0x31`/`0x41` record, carried verbatim). Any plan that would take a block,
    header or seed from a source *rig* is refused by default; pass
    `legacy_source_copy=True` only to reproduce an archived transplant build.
    """
    container = Path(container)
    out = Path(out)
    reference = Path(reference) if reference is not None else None
    missing = [b for b in BANKS if b not in plans]
    if missing:
        raise BuildError("this builder always writes all four banks; missing "
                         + ", ".join(f"0x{b:02x}" for b in missing))
    extra = [b for b in plans if b not in BANKS]
    if extra:
        raise BuildError("unknown bank(s): " + ", ".join(f"0x{b:02x}" for b in extra))

    container_bytes = _retry(container.read_bytes)
    sources: dict[int, tuple[str, bytes]] = {}
    expected: dict[int, bytes] = {}
    origins: dict[int, str] = {}
    provenance: dict[int, str] = {}
    legacy_used = False

    for bank in BANKS:
        plan = plans[bank]
        label = f"0x{bank:02x}"
        if plan.kind not in ("copy", "derive", "session", "asset"):
            raise BuildError(f"{label}: kind must be derive, session, asset or copy, "
                             f"got {plan.kind!r}")

        if plan.kind == "session":
            if plan.block is None:
                raise BuildError(f"{label}: a session bank needs the published block")
            block = bytes(plan.block)
            if not bpk.looks_like_block(block) or len(block) != 524 or block[0] != 3:
                raise BuildError(f"{label}: the supplied session block is not a valid "
                                 f"legacy block ({len(block)} B, discriminator "
                                 f"{block[0] if block else None}, checksum "
                                 f"{bpk.looks_like_block(block)})")
            if plan.bins is not None or plan.header is not None or plan.seeds is not None:
                raise BuildError(f"{label}: a session block is carried whole; "
                                 "bins/header/seeds must not be set")
            sources[bank] = ("block", block)
            expected[bank] = block
            provenance[bank] = PROV_SESSION
            origins[bank] = f"session(published 0x{bank:02x})"
            if plan.reason:
                origins[bank] += f" [{plan.reason}]"
            continue

        if plan.kind == "copy" or plan.template in (TABLE_SOURCE, TABLE_CONTAINER):
            if not legacy_source_copy:
                raise BuildError(
                    f"{label}: refusing to take this bank's block, header or seeds from a "
                    f"source rig (provenance 0x{bank:02x} would not be session|computed). "
                    "Use computed banks, or pass legacy_source_copy=True to reproduce an "
                    "archived transplant (marked transplant-legacy).")
            legacy_used = True

        if plan.kind == "asset":
            if plan.source is None:
                raise BuildError(f"{label}: an asset bank needs the cabinet preset path")
            if plan.bins is not None or plan.header is not None or plan.seeds is not None:
                raise BuildError(f"{label}: an asset bank is carried whole; "
                                 "bins/header/seeds must not be set")
            if plan.template != TABLE_COMPUTED:
                raise BuildError(f"{label}: an asset bank does not take a template")
            block = _retry(partial(asset_bank, plan.source, bank))
            sources[bank] = ("block", block)
            expected[bank] = block
            provenance[bank] = PROV_ASSET
            origins[bank] = f"asset({Path(plan.source).name} 0x{bank:02x} verbatim, " \
                            f"{len(block)} B)"
            if plan.reason:
                origins[bank] += f" [{plan.reason}]"
            continue

        if plan.kind == "copy":
            src = Path(plan.source) if plan.source is not None else reference
            if src is None:
                raise BuildError(f"{label}: copy needs a source rig")
            if plan.bins is not None or plan.header is not None or plan.seeds is not None:
                raise BuildError(f"{label}: a copied bank takes the whole block; "
                                 "bins/header/seeds must not be set")
            block = _retry(partial(dcr.cab_block, src, bank))
            sources[bank] = ("block", block)
            expected[bank] = block
            provenance[bank] = PROV_TRANSPLANT
            origins[bank] = f"transplant(copy 0x{bank:02x} from {src.name})"
            if plan.reason:
                origins[bank] += f" [{plan.reason}]"
            continue

        if plan.bins is None or len(plan.bins) != 256:
            raise BuildError(f"{label}: derived bank needs 256 bins")
        if plan.template not in (TABLE_COMPUTED, TABLE_SOURCE, TABLE_CONTAINER):
            raise BuildError(f"{label}: template must be computed (or source/container "
                             f"under legacy_source_copy), got {plan.template!r}")
        if (plan.header is not None or plan.seeds is not None) and not plan.reason:
            raise BuildError(f"{label}: header/seeds overrides need a reason")

        if plan.template == TABLE_COMPUTED:
            block = computed_block(plan.bins, header=plan.header, seeds=plan.seeds)
            provenance[bank] = PROV_COMPUTED
            origins[bank] = (f"computed(256 bins, neutral header "
                             f"{[round(float(v), 6) for v in (plan.header or NEUTRAL_HEADER)]}, "
                             f"seeds {list(plan.seeds or NEUTRAL_SEEDS)})")
        else:
            template = (_retry(partial(dcr.cab_block,
                                       Path(plan.source) if plan.source is not None else reference,
                                       bank))
                        if plan.template == TABLE_SOURCE else
                        _retry(partial(dcr.cab_block, container, bank)))
            block = encode_record(template, plan.bins, header=plan.header, seeds=plan.seeds)
            provenance[bank] = PROV_TRANSPLANT
            origins[bank] = f"transplant(derive template={plan.template} 0x{bank:02x})"
        sources[bank] = ("block", block)
        expected[bank] = block
        if plan.reason:
            origins[bank] += f" [{plan.reason}]"

    built, replaced = bpk.build(container_bytes, sources, banks=tuple(sources),
                                store_as="verbatim")
    data = bytearray(built)

    applied: dict[str, dict] = {}
    param_expected: dict[int, list[tuple[int, int]]] = {}
    param_unwritable: list[str] = []
    if params_from is not None:
        if not param_units:
            raise BuildError("params_from needs param_units")
        from .krig_events import parse_krig_events
        from .write_krig_parameters import locate, scan

        events = scan(bytes(data))
        src, _ = _retry(lambda: parse_krig_events(str(params_from)))
        for unit in param_units:
            if unit not in src:
                raise BuildError(f"{params_from}: unit {unit} absent")
            param_expected[unit] = []
            for index, value in enumerate(src[unit]):
                try:
                    hi, lo, before = locate(unit, index, value, bytes(data), events)
                except SystemExit as exc:
                    # The container's block is shorter than the source's (fields added
                    # in later generations). Growing a block would change the framing, so
                    # the field is reported rather than invented.
                    if not allow_partial_params:
                        raise BuildError(f"unit {unit} index {index}: {exc}") from exc
                    param_unwritable.append(f"{unit}:{index}")
                    continue
                data[hi] = (value >> 7) & 0x7F
                data[lo] = value & 0x7F
                applied[f"{unit}:{index}"] = {"before": before, "after": value}
                param_expected[unit].append((index, value))

    for (unit, index), value in (explicit_params or {}).items():
        from . import write_krig_parameters
        events = write_krig_parameters.scan(bytes(data))
        hi, lo, before = write_krig_parameters.locate(unit, index, value, bytes(data), events)
        data[hi] = (value >> 7) & 0x7F
        data[lo] = value & 0x7F
        applied[f"{unit}:{index}"] = {"before": before, "after": value}
        param_expected.setdefault(unit, []).append((index, value))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(data))

    # ---- read-back of every bank ------------------------------------------------
    readback: dict[str, dict] = {}
    for bank in BANKS:
        label = f"0x{bank:02x}"
        try:
            built_block = _retry(partial(dcr.cab_block, out, bank))
        except Exception as exc:                                  # noqa: BLE001
            raise BuildError(f"{label}: written rig does not carry the bank: {exc}") from exc
        plan = plans[bank]
        want_bins = plan.bins if plan.kind == "derive" else (
            None if plan.kind == "asset" else
            [value / 2.0 ** 23 for value in decode_bank_words(expected[bank], bank)[4:]])
        readback[label] = _bank_checks(built_block, expected[bank], bank, want_bins,
                                       origins[bank], asset=plan.kind == "asset")
        readback[label]["mode"] = plan.kind
        readback[label]["provenance"] = provenance[bank]
        readback[label]["template"] = plan.resolved_template()
        readback[label]["origin"] = origins[bank]
        readback[label]["reason"] = plan.reason

    # ---- parameters -------------------------------------------------------------
    param_report: dict = {"copied_from": str(params_from) if params_from else None,
                          "units": list(param_units), "edits": len(applied),
                          "value_changes": sum(1 for e in applied.values()
                                               if e["before"] != e["after"]),
                          "unwritable": param_unwritable}
    if param_expected:
        from .krig_events import parse_krig_events
        got, _ = _retry(lambda: parse_krig_events(str(out)))
        ok = {}
        for unit, pairs in param_expected.items():
            actual = got.get(unit)
            good = actual is not None and all(
                index < len(actual) and actual[index] == value for index, value in pairs)
            ok[str(unit)] = bool(good)
            if not good:
                raise BuildError(f"parameters unit {unit}: read-back does not equal the "
                                 f"requested values ({actual}) for {pairs}")
        param_report["equal_requested"] = ok

    report = {
        "schema": SCHEMA,
        "container": {"path": str(container),
                      "sha256": hashlib.sha256(container_bytes).hexdigest()},
        "reference": ({"path": str(reference),
                       "sha256": hashlib.sha256(_retry(reference.read_bytes)).hexdigest()}
                      if reference is not None else None),
        "output": {"path": str(out),
                   "sha256": hashlib.sha256(bytes(data)).hexdigest(),
                   "bytes": len(data),
                   "bytes_changed_vs_container": sum(1 for a, b in zip(container_bytes, data)
                                                     if a != b)},
        "banks": readback,
        "provenance": {f"0x{bank:02x}": provenance[bank] for bank in BANKS},
        "legacy_source_copy": legacy_used,
        "replaced": sorted(replaced),
        "params": param_report,
        "note": note,
    }
    if legacy_source_copy:
        import warnings
        warnings.warn("build_rig: legacy_source_copy=True — this build transplants source "
                      "bytes and is marked transplant-legacy; it is not a conversion.",
                      RuntimeWarning, stacklevel=2)
    prov_line = (f"provenance: container={container} sha256={report['container']['sha256'][:16]}; "
                 f"reference={reference if reference else 'none'}; "
                 + "; ".join(f"0x{bank:02x}={provenance[bank]}:{origins[bank]}"
                             for bank in BANKS)
                 + (f"; note={note}" if note else ""))

    result = BuildResult(report=report, path=out)
    if write_report:
        build_json = out.parent / "build.json"
        provenance = out.parent / "provenance.txt"
        build_json.write_text(json.dumps(report, indent=2) + "\n")
        provenance.write_text(prov_line + "\n")
        result.build_json, result.provenance = build_json, provenance
    return result


# --------------------------------------------------------------------------- shared flats
def flat_bins() -> tuple[float, ...]:
    return tuple([FLAT_UNIT] * 256)


def db_to_bins(db) -> tuple[float, ...]:
    if len(db) != 256:
        raise BuildError("need 256 dB values")
    return tuple(FLAT_UNIT * 10.0 ** (float(v) / 20.0) for v in db)


def main(argv=None):
    """Inspection entry point: dump a bank's block facts (no writes)."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rig", type=Path)
    p.add_argument("--bank", type=lambda t: int(t, 0), default=None)
    args = p.parse_args(argv)
    banks = [args.bank] if args.bank is not None else list(BANKS)
    for bank in banks:
        block = _retry(partial(dcr.cab_block, args.rig, bank))
        schema, _start, words = bpk.block_layout(block)
        values = decode_bank_words(block, bank)
        print(f"0x{bank:02x}: {len(block)} B, disc {block[0]}, {words} words, "
              f"checksum {bpk.looks_like_block(block)}")
        print(f"      header {[round(v / 2.0 ** 23, 6) for v in values[:4]]} "
              f"seeds {seed_words(block)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
