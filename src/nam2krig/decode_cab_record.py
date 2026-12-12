#!/usr/bin/env python3
"""Decode a Kemper cabinet record (bank `0x31`) and report what it carries.

Why this exists: the cabinet A/B is scored in 1/24-octave bands while the record is
opaque bytes, and the one question that decides whether a cabinet gap is a bug or a
bound is *does this record carry a curve different from the one we already use?*
This tool extracts bank `0x31` from a rig, cab preset or runtime stream, runs it
through the recovered record pipeline (`decode_amp_blob`) and reports:

* the envelope, size and checksum of the block;
* how many values the decode yields, and which of the two observed generations it
  looks like (see below);
* for a legacy 524-byte block, the 1/24-octave curve the player actually uses;
* with `--rig`, whether the cabinet decodes to the *same* vector as that rig's amp
  bank `0x21` — the duplicate case, in which a cab/amp ratio stage sees unity and
  the record contributes no colour at all.

Two generations, and they are not interchangeable:

* **legacy** (`0x03`, 524 B): 260 values that the player uses directly as its
  256-bin magnitude curve (the decoded values round-trip to the stored bytes exactly).
* **Prof20** (`0x04`, variable size): a longer array that does **not** read as a
  magnitude curve. The *flat* IR's record decodes to a unit impulse — the correct
  answer for a flat response only if the array is time-domain taps — so this
  generation is reported as taps and deliberately not band-averaged. An earlier
  reading of these records as "256 magnitude bins at 93.75 Hz/bin" does not
  survive the sizes.

Honesty notes: the decoder is validated by byte-exact round-trip on known records,
not against hardware playback. A cab record
carries no phase. This tool never writes anything.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from . import build_published_krig as bpk  # noqa: E402
from . import decode_amp_blob as blob  # noqa: E402

CAB_BANK = 0x31
AMP_BANK = 0x21
# The player normalises the decoded vector so a flat record reads 1/128.
FLAT_UNIT = 1.0 / 128.0
BIN_HZ = 48000.0 / 512.0
# A legacy block carries one value per magnitude bin (260 = 4 header + 256); a
# longer vector is the tap-storing generation.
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record", type=Path, help=".krig, .kipr, .kpreset or .stream")
    parser.add_argument("--bank", type=lambda text: int(text, 0), default=CAB_BANK,
                        help="bank to decode (default 0x31, the cabinet)")
    parser.add_argument("--rig", type=Path,
                        help="also test this record against the same rig's amp bank "
                             "0x21 — the duplicate/collapse test")
    parser.add_argument("--against", type=Path, nargs="+", metavar="FILE",
                        help="other record files to compare against in bands")
    parser.add_argument("--low", type=float, default=3500.0)
    parser.add_argument("--high", type=float, default=8000.0)
    parser.add_argument("--bands-per-octave", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        primary = decode(args.record, args.bank)
    except (CabRecordError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Anchor the grid two bins above DC so every band covers a real bin, and build it
    # once: the table and the comparisons must share one grid.
    edges = bands(max(args.low, BIN_HZ * 2), args.high, args.bands_per_octave)
    rows = [{"hz": math.sqrt(low * high)} for low, high in zip(edges, edges[1:])]
    show_bands = primary["values"] <= CURVE_GENERATION_MAX

    report = {
        "record": {key: value for key, value in primary.items() if key != "vector"},
        "description": describe(primary["vector"]),
        "bands": ({"low": edges[0], "high": edges[-1], "per_octave": args.bands_per_octave}
                  if show_bands else None),
        "curve_db": band_curve(primary["vector"], edges) if show_bands else None,
        "comparisons": [],
    }

    comparisons: list[tuple[str, list[float]]] = []
    if args.rig is not None:
        try:
            amp = decode(args.rig, AMP_BANK)
        except (CabRecordError, OSError, ValueError) as exc:
            print(f"error: --rig: {exc}", file=sys.stderr)
            return 2
        same = identical(primary["vector"], amp["vector"])
        report["duplicate_of_amp"] = {
            "amp_path": str(args.rig),
            "identical_after_decode": same,
            "values": primary["values"],
            "note": ("this cabinet record decodes to the same vector as the rig's amp "
                     "bank, so a cab/amp ratio stage sees unity and the record "
                     "contributes no colour" if same else
                     "the cabinet record carries a different vector from the amp bank"),
        }
    if show_bands:
        for path in args.against or []:
            other = decode(Path(path), args.bank)
            comparisons.append((Path(path).stem, band_curve(other["vector"], edges)))
            report["comparisons"].append({
                "path": str(path),
                **shape_error(band_curve(primary["vector"], edges),
                              band_curve(other["vector"], edges))})

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"record   : {primary['path']}")
    print(f"bank     : 0x{primary['bank']:02x}")
    print(f"envelope : {primary['schema']} (discriminator {primary['discriminator']}), "
          f"{primary['block_bytes']} B, {primary['record_words']} record words, "
          f"checksum {'ok' if primary['checksum_valid'] else 'INVALID'}")
    print(f"decode   : {primary['normalization_mode']} mode — {describe(primary['vector'])}")
    if "duplicate_of_amp" in report:
        duplicate = report["duplicate_of_amp"]
        verdict = ("DUPLICATE of the amp bank" if duplicate["identical_after_decode"]
                   else "distinct from the amp bank")
        print(f"vs 0x21  : {verdict} — {duplicate['note']}")

    if not show_bands:
        print("\n(no band table: this generation is reported as taps, not as a curve)")
        return 0

    columns = [("record", band_curve(primary["vector"], edges))] + comparisons
    width = max(12, *(len(name) for name, _ in columns))
    print(f"\n1/{args.bands_per_octave}-octave levels, dB re the flat unit "
          f"(a flat record reads 0.0):")
    print(f"{'Hz':>8}" + "".join(f" {name:>{width - 1}}" for name, _ in columns))
    for index, row in enumerate(rows):
        line = f"{row['hz']:8.0f}"
        for _name, values in columns:
            value = values[index]
            line += (" " * width + "nan") if math.isnan(value) else f" {value:+{width - 1}.2f}"
        print(line)
    for entry in report["comparisons"]:
        print(f"\nvs {Path(entry['path']).name}: level {entry['level']:+.2f} dB, "
              f"shape {entry['shape']:.2f} dB rms over {entry['bands']} bands")
    print("\nNOTE: a cab record has no phase and this is a magnitude comparison; it "
          "does not by itself say what the hardware plays.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
