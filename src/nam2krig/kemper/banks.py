"""Four-bank rig assembly from generated defaults and validated blocks (Task 93D).

No source-rig bytes, session-bank transplant or donor profile are accepted.
The four banks are planned explicitly:

* ``0x11`` drive: computed from the requested drive (Direct final O1 applied
  once after the K1 composition; C80 keeps the calibrated drive unchanged);
* ``0x21`` record: computed from the protected record curve;
* ``0x31`` / ``0x41`` cabinet: the validated swappable C80 asset blocks
  verbatim, or the prescribed Direct flat/zero computed block.

The builder itself re-reads every written bank and parameter block.  This
module additionally stages the intermediate K1 rig and the final O1 edit so
each Direct transform is applied exactly once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys as _sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from .. import build_published_krig as bpk
from .. import decode_cab_record as dcr
from .. import write_krig_parameters
from ..krig_events import parse_krig_events
from ..normalize_amp_record import (
    NORMALIZER_X1, add56, arithmetic_shift_right56, convert24_to56, high_word,
    normalize_high_mode,
)
from ..decode_amp_blob import decode_blob_payload
from ..conversion.contracts import (
    CabinetSpec, DEFAULT_C80_ASSET_NAME, ExplicitRequest, RigAssets, ZERO_BANK_SHA256,
)
from ..conversion.errors import CompositionRefusal
from .container import generate_container_bytes, load_defaults, sha256_file

br = _sys.modules[__name__]


def write_container_from_defaults(*, defaults_path: Path, expected_sha256: str,
                                  out_path: Path) -> tuple[Path, str]:
    """Validate defaults and write the generated container skeleton to disk."""
    data = load_defaults(defaults_path, expected_sha256)
    generated = generate_container_bytes(data)
    out_path.write_bytes(generated)
    return out_path, hashlib.sha256(generated).hexdigest()


def build_initial_rig(*, container_path: Path, out_path: Path,
                      drive_curve_db: list[float], record_curve_db: list[float],
                      route: str, cabinet_spec: Any,
                      explicit_params: dict[tuple[int, int], int],
                      note: str = "") -> dict[str, Any]:
    """Build the clean-parent four-bank rig from the generated container."""
    try:
        drive_bins = br.db_to_bins(drive_curve_db)
        record_bins = br.db_to_bins(record_curve_db)
        flat_bins = br.flat_bins()
    except (br.BuildError, ValueError, TypeError, OverflowError) as exc:
        raise CompositionRefusal("invalid_spectrum", stage="build",
                                 detail="drive or record curve is not encodable",
                                 cause=str(exc)) from exc
    plans: dict[int, br.BankPlan] = {
        0x11: br.BankPlan("derive", drive_bins),
        0x21: br.BankPlan("derive", record_bins),
        0x31: br.BankPlan("derive", flat_bins),
        0x41: br.BankPlan("derive", flat_bins,
                          reason="Direct route: 0x41 stays the flat zero bank"),
    }
    if route == "C80":
        if cabinet_spec.kind == "zero" or cabinet_spec.asset_path is None:
            raise CompositionRefusal("corrupt_required_asset", stage="build",
                                     detail="C80 route requires a validated cabinet asset")
        preset = Path(cabinet_spec.asset_path)
        reason = f"validated cabinet asset {cabinet_spec.name}, verbatim (swappable block)"
        plans[0x31] = br.BankPlan("asset", source=preset, reason=reason)
        plans[0x41] = br.BankPlan("asset", source=preset, reason=reason)
    elif route != "Direct":
        raise CompositionRefusal("indeterminate_route", stage="build",
                                 detail=f"unsupported route {route!r}")
    try:
        result = br.build_rig(
            Path(container_path), Path(out_path), plans=plans,
            explicit_params={k: int(v) for k, v in explicit_params.items()},
            note=note, write_report=False,
        )
    except (br.BuildError, OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositionRefusal("build_failed", stage="build",
                                 detail="rig assembly failed",
                                 cause=str(exc)) from exc
    return dict(result.report)


def replace_drive_block(*, source_rig: Path, out_path: Path,
                        new_drive_block: bytes) -> dict[str, Any]:
    """Replace only bank 0x11 of a verified K1 rig for the single O1 edit."""

    try:
        params, banks = parse_krig_events(Path(source_rig))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="could not parse the K1 rig for the O1 edit",
                                 cause=str(exc)) from exc
    if set(banks) != {0x11, 0x21, 0x31, 0x41}:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="K1 rig does not carry the expected four banks")
    if not isinstance(new_drive_block, (bytes, bytearray)) or len(new_drive_block) != 524:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="new O1 drive block has an invalid shape")
    plans = {bank: br.BankPlan("session", block=bytes(data))
             for bank, data in banks.items() if bank != 0x11}
    plans[0x11] = br.BankPlan("session", block=bytes(new_drive_block))
    try:
        result = br.build_rig(Path(source_rig), Path(out_path), plans=plans,
                              explicit_params={}, write_report=False)
    except (br.BuildError, OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositionRefusal("build_failed", stage="o1_edit",
                                 detail="could not write the O1 drive edit",
                                 cause=str(exc)) from exc
    try:
        new_params, new_banks = parse_krig_events(Path(out_path))
    except (OSError, ValueError) as exc:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="could not parse the O1 rig after the edit",
                                 cause=str(exc)) from exc
    if {int(k): [int(x) for x in v] for k, v in new_params.items()} != \
            {int(k): [int(x) for x in v] for k, v in params.items()}:
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="O1 edit changed parameters")
    for bank in (0x21, 0x31, 0x41):
        if new_banks.get(bank) != banks.get(bank):
            raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                     detail=f"O1 edit changed bank 0x{bank:02x}")
    if new_banks.get(0x11) != bytes(new_drive_block):
        raise CompositionRefusal("readback_mismatch", stage="o1_edit",
                                 detail="O1 edit did not install the expected 0x11 block")
    return {"report": dict(result.report), "updated_bank": "0x11"}


__all__ = [
    "build_initial_rig",
    "replace_drive_block",
    "write_container_from_defaults",
]


# --------------------------------------------------------------------------- four-bank builder (from build_rig)
ROOT = Path(__file__).resolve().parents[3]


BANKS = (0x11, 0x21, 0x31, 0x41)


SCHEMA = "four-bank-build/3"


BIN_TOLERANCE_DB = 0.02          # format bound: 9-bit mantissa floors at 1/512 = 0.017 dB


TABLE_SOURCE = "source"


TABLE_CONTAINER = "container"


TABLE_COMPUTED = "computed"


PROV_SESSION = "session"


PROV_COMPUTED = "computed"


PROV_ASSET = "asset"


PROV_TRANSPLANT = "transplant-legacy"


NEUTRAL_HEADER_VALUE = 1.0


NEUTRAL_HEADER = (NEUTRAL_HEADER_VALUE, -1.0, -1.0, -1.0)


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
        from ..write_krig_parameters import locate, scan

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


# --------------------------------------------------------------------------- cabinet bank encoding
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

# --------------------------------------------------------------------------- swappable cabinet blocks
def direct_cabinet_spec() -> CabinetSpec:
    return CabinetSpec(name="direct-zero", kind="zero",
                       block_sha256={"0x31": ZERO_BANK_SHA256,
                                     "0x41": ZERO_BANK_SHA256})


def default_c80_cabinet_spec(calibration: Any, assets: RigAssets) -> CabinetSpec:
    try:
        route_obj = calibration.routes["C80"]
    except (KeyError, AttributeError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="validated calibration lacks the C80 route",
                                 cause=str(exc)) from exc
    pins = {str(k): str(v).lower() for k, v in route_obj.cab_bank_digests.items()}
    return CabinetSpec(
        name=DEFAULT_C80_ASSET_NAME,
        kind="preset",
        block_sha256=pins,
        asset_path=Path(assets.c80_asset_path),
        asset_sha256=assets.c80_expected_sha256,
    )


def _zero_block() -> bytes:
    return br.computed_block(br.db_to_bins([0.0] * 256))


def load_cabinet_banks(spec: CabinetSpec) -> dict[int, bytes]:
    """Validate a cabinet spec and return its two 0x31/0x41 blocks."""
    if spec.kind == "zero":
        zero = _zero_block()
        digest = hashlib.sha256(zero).hexdigest()
        for label in ("0x31", "0x41"):
            if digest != spec.block_sha256[label]:
                raise CompositionRefusal(
                    "corrupt_required_asset", stage="cabinet",
                    detail=f"Direct zero cabinet bank {label} digest mismatch",
                    details={"expected": spec.block_sha256[label], "actual": digest})
        return {0x31: bytes(zero), 0x41: bytes(zero)}
    if spec.asset_path is None or spec.asset_sha256 is None:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="cabinet spec lacks a validated asset")
    asset_path = Path(spec.asset_path)
    if not asset_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail=f"cabinet asset missing: {asset_path}")
    actual_sha = sha256_file(asset_path)
    if actual_sha != spec.asset_sha256:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="cabinet",
            detail="cabinet asset digest mismatch",
            details={"path": str(asset_path),
                     "expected": spec.asset_sha256, "actual": actual_sha})
    try:
        blocks = br.asset_banks(asset_path)
    except (br.BuildError, OSError) as exc:
        raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                 detail="cabinet asset is not usable",
                                 cause=str(exc)) from exc
    out: dict[int, bytes] = {}
    for bank, label in ((0x31, "0x31"), (0x41, "0x41")):
        block = blocks.get(bank)
        if block is None:
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset lacks bank {label}")
        if not bpk.looks_like_block(block):
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset bank {label} checksum does not verify")
        try:
            bpk.block_layout(block)
        except bpk.BuildError as exc:
            raise CompositionRefusal("corrupt_required_asset", stage="cabinet",
                                     detail=f"cabinet asset bank {label} layout is invalid",
                                     cause=str(exc)) from exc
        digest = hashlib.sha256(block).hexdigest()
        if digest != spec.block_sha256[label]:
            raise CompositionRefusal(
                "corrupt_required_asset", stage="cabinet",
                detail=f"cabinet asset bank {label} digest differs from its validated pin",
                details={"expected": spec.block_sha256[label], "actual": digest})
        out[bank] = bytes(block)
    return out


def validate_explicit_cabinet_request(request: ExplicitRequest, route: str,
                                      spec: CabinetSpec) -> None:
    """Check explicit cabinet choices against the resolved route/cabinet spec."""
    choice = str(request.cabinet or "auto").lower()
    if choice not in ("auto", "off", "on", "flat"):
        raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                 detail=f"unknown explicit cabinet choice {request.cabinet!r}")
    if route == "Direct":
        if choice in ("on", "flat") or request.cabinet_preset is not None:
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail=(f"explicit cabinet request {choice!r}"
                        + (" with a preset" if request.cabinet_preset is not None else "")
                        + " is incompatible with the resolved Direct route"))
    elif route == "C80":
        if spec.kind == "zero":
            raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                     detail="C80 route requires a cabinet asset, not zero banks")
        if choice == "off":
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail="explicit cabinet 'off' is incompatible with the resolved C80 route")
        if choice == "flat" and spec.kind != "flat":
            raise CompositionRefusal(
                "cab_route_mismatch", stage="protections",
                detail="explicit cabinet 'flat' is incompatible with the validated C80 preset asset")
        if request.cabinet_preset is not None:
            if spec.asset_path is None:
                raise CompositionRefusal("cab_route_mismatch", stage="protections",
                                         detail="C80 cabinet spec has no asset path for the explicit preset")
            try:
                same = Path(request.cabinet_preset).resolve() == Path(spec.asset_path).resolve()
            except OSError:
                same = False
            if not same:
                raise CompositionRefusal(
                    "cab_route_mismatch", stage="protections",
                    detail="explicit cabinet preset does not match the resolved validated C80 asset",
                    details={"requested": str(request.cabinet_preset),
                             "resolved": str(spec.asset_path)})
    else:
        raise CompositionRefusal("indeterminate_route", stage="cabinet",
                                 detail=f"unsupported route {route!r}")
