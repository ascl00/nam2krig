#!/usr/bin/env python3
"""Deterministic generator for the shipped synthetic cabinet preset assets.

This tool regenerates the byte-exact `.kpreset` cabinet assets shipped under
``src/nam2krig/calibration/assets/`` from a sanitized preset manifest
(``synthetic_cabinet_manifest.json``)
and the first-party container constants in ``char/rig_defaults.json``. It does
not measure calibration: the cabinet contribution rows in ``char/table.json`` are
measured offline against the DSP and frozen separately.

Commands
--------
``generate-preset``  deterministic synthetic preset + flat control + manifest
``inspect-preset``   decode a generated preset and verify headers/readback
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

sys.dont_write_bytecode = True

PRESET_SCHEMA = "nam-krig-synthetic-preset/1"
GENERATED_PRESET_SCHEMA = "nam-krig-generated-synthetic-preset/1"
FLAT_UNIT = 1.0 / 128.0
HEADER_PAIRS = 4

# First-party container constants (deterministic metadata writer).
SYSEX_MFR_DEFAULT = b"\x00\x20\x33"
LEGACY_DISCRIMINATOR = 3
LEGACY_RECORD_WORDS = 522
NEUTRAL_SEEDS_DEFAULT = (0x27, 0x53)

# The repository's DSP high-mode normalizer constants (validate via round-trip).
MASK24 = (1 << 24) - 1
MASK56 = (1 << 56) - 1
NORMALIZER_X1 = 0x523409
NORMALIZER_MASK = 0x7F0000


class GeneratorError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(pathlib.Path(path).read_bytes())


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def read_json(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def write_json(path, obj) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


# --------------------------------------------------------------------- PRNG/varint frame
def write_varlen(value: int) -> bytes:
    if value < 0:
        raise GeneratorError("negative varlen")
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def read_varlen(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    while True:
        if pos >= len(data):
            raise GeneratorError("varlen runs past end of data")
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def encode14(value: int) -> bytes:
    if not 0 <= value <= 0x3FFF:
        raise GeneratorError(f"value {value} does not fit 14 bits")
    return bytes((value >> 7, value & 0x7F))


def blob_checksum(data: bytes) -> int:
    accumulator = 0
    for value in data:
        accumulator = (-accumulator + value) & 0xFFFFFF
    return (accumulator ^ 0x52) & 0x7F


def block_layout(block: bytes) -> tuple[str, int, int]:
    if (len(block) >= 25 and block[0] == 4 and block[2] == 0
            and block[3:5] == bytes((0x14, 0x01))):
        count = block[24] * 128 + block[25]
        return "prof20", 26, count
    return "legacy", 1, len(block) - 2


def looks_like_block(candidate: bytes) -> bool:
    return (len(candidate) >= 4 and candidate[0] in (3, 4)
            and blob_checksum(candidate[:-1]) == candidate[-1])


# --------------------------------------------------------------------- legacy record codec
def sign_extend(value: int, width: int) -> int:
    mask = (1 << width) - 1
    value &= mask
    sign = 1 << (width - 1)
    return value - (1 << width) if value & sign else value


def convert24_to56(value: int) -> int:
    return (sign_extend(value, 24) << 24) & MASK56


def arithmetic_shift_right56(value: int, amount: int = 1) -> int:
    return (sign_extend(value, 56) >> amount) & MASK56


def add56(left: int, right: int) -> int:
    return (sign_extend(left, 56) + sign_extend(right, 56)) & MASK56


def high_word(value: int) -> int:
    return (value >> 24) & MASK24


def normalize_high_mode(words: list[int], loop_count: int) -> list[int]:
    if loop_count < 0 or len(words) < loop_count + 2:
        raise GeneratorError("record does not contain requested high-mode words")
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
        accumulator = add56(accumulator, convert24_to56(NORMALIZER_X1))
        accumulator ^= convert24_to56(source)
        b = convert24_to56(high_word(accumulator))
        b &= (NORMALIZER_MASK << 24) | 0xFF000000FFFFFF
        accumulator ^= convert24_to56(source)
        normalized[index + 2] = high_word(b)
    return normalized


def accumulator_high_fields(words: list[int]) -> list[int]:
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
    if magnitude < 0:
        raise GeneratorError("magnitude must be non-negative")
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
            e, m = 15, min(511, (magnitude >> 14) - 512)
    h = (e << 9) | m
    if negative:
        h += 8192
    return h


def _set_pair(target: list[int], base: int, h: int) -> None:
    target[base] = ((h >> 7) & 0x7F) << 16
    target[base + 1] = (h & 0x7F) << 16


def blank_legacy_block() -> bytes:
    body = bytes((LEGACY_DISCRIMINATOR,)) + bytes(LEGACY_RECORD_WORDS)
    return body + bytes((blob_checksum(body),))


def record_bytes(block: bytes) -> bytes:
    schema, start, count = block_layout(block)
    if schema != "legacy":
        raise GeneratorError(f"expected legacy block, got {schema}")
    return block[start:start + count]


def encode_legacy_block(bins, header, seeds) -> bytes:
    """Encode 256 linear bins into a fresh 524-byte legacy block."""
    if len(bins) != 256:
        raise GeneratorError("need exactly 256 bins")
    if header is None or len(header) != 4:
        raise GeneratorError("header needs 4 values")
    if seeds is None or len(seeds) != 2 or any(not 0 <= s <= 0x7F for s in seeds):
        raise GeneratorError(f"seeds must be two 7-bit bytes, got {seeds!r}")
    template = blank_legacy_block()
    record = record_bytes(template)
    words = [value << 16 for value in record]
    words[0], words[1] = (int(seeds[0]) << 16) & 0xFFFFFF, (int(seeds[1]) << 16) & 0xFFFFFF
    normalized = normalize_high_mode(words, len(words) - 2)
    ahw = accumulator_high_fields(words)
    target = list(normalized)
    for k, value in enumerate(header):
        magnitude = int(round(abs(float(value)) * (2 ** 23)))
        magnitude = min(magnitude, 2 ** 23)
        h = magnitude_to_h(magnitude, float(value) < 0)
        _set_pair(target, 2 + 2 * k, h)
    for k, value in enumerate(bins):
        value = float(value)
        if not value:
            raise GeneratorError(f"bin {k} is zero: encoder sign path needs non-zero")
        magnitude = int(round(abs(value) * (2 ** 23)))
        magnitude = min(magnitude, 2 ** 23 - 1)
        h = magnitude_to_h(magnitude, value < 0)
        _set_pair(target, 10 + 2 * k, h)
    stored = [0] * len(words)
    stored[0], stored[1] = words[0], words[1]
    for i in range(len(words) - 2):
        b = (target[i + 2] >> 16) & 0x7F
        stored[i + 2] = (((ahw[i] >> 16) & 0x7F) ^ b) << 16
    record_out = bytes((word >> 16) & 0x7F for word in stored)
    body = bytes((template[0],)) + record_out
    return body + bytes((blob_checksum(body),))


def _mask56(value: int) -> int:
    return value & MASK56


def _dsp_asl56(value: int, amount: int) -> int:
    return _mask56(sign_extend(value, 56) << amount)


def _transfer24(value: int) -> int:
    signed = sign_extend(value, 56)
    if signed < -(1 << 47):
        return 0x800000
    if signed > (0x7FFFFF << 24):
        return 0x7FFFFF
    return (signed >> 24) & MASK24


def _decode_pair(x_word: int, y_word: int) -> tuple[int, bool]:
    """One compact record pair, matching kemper.codec.decode_record."""
    x_word &= MASK24
    y_word &= MASK24
    mac_immediate_value = 0x800000 >> 7
    b_after_load = _mask56(sign_extend(x_word, 24) << 24)
    mac_product = (sign_extend(y_word, 24) * mac_immediate_value) << 1
    b_after_mac = _mask56(sign_extend(b_after_load, 56) + mac_product)
    b_after_asl = _dsp_asl56(b_after_mac, 1)
    n5 = (b_after_asl >> 24) & MASK24
    extracted = (b_after_asl >> 34) & 0x1FF
    a_after_extract_shift = _dsp_asl56(extracted, 24)
    scale_nibble = (b_after_asl >> 43) & 0xF
    shift_amount = scale_nibble - 1 if scale_nibble else 0
    a_before_sign = a_after_extract_shift
    if scale_nibble:
        a_before_sign |= 1 << (24 + 9)
        a_before_sign = _dsp_asl56(a_before_sign, shift_amount)
    negated = bool(n5 & (1 << 23))
    a_final = (_mask56(-sign_extend(a_before_sign, 56)) if negated else a_before_sign)
    return _transfer24(a_final), negated


def decode_legacy_block(block: bytes) -> dict:
    """Decode a legacy block to signed header/bins (same math as the repo decoder)."""
    schema, _start, declared = block_layout(block)
    if schema != "legacy":
        raise GeneratorError(f"cannot decode {schema} as legacy")
    if len(block) != 524 or declared != 522 or block[0] != 3:
        raise GeneratorError(f"unexpected legacy block shape len={len(block)} "
                             f"declared={declared} disc={block[0]}")
    if not looks_like_block(block):
        raise GeneratorError("legacy block checksum does not verify")
    record = record_bytes(block)
    words = [value << 16 for value in record]
    normalized = normalize_high_mode(words, len(words) - 2)
    record_words = normalized[2:2 + (len(normalized) - 2)]
    signed = []
    for i in range(0, len(record_words), 2):
        out_word, negated = _decode_pair(record_words[i], record_words[i + 1])
        signed.append(-out_word if negated else out_word)
    if len(signed) != 260:
        raise GeneratorError(f"decoded {len(signed)} values, expected 260")
    return {
        "schema": schema,
        "declared_words": declared,
        "values": len(signed),
        "signed_words": signed,
        "header": [v / float(2 ** 23) for v in signed[:4]],
        "bins": [v / float(2 ** 23) for v in signed[4:]],
    }


# --------------------------------------------------------------------- preset frame reader/writer
def parse_preset(path) -> dict:
    data = pathlib.Path(path).read_bytes()
    at = data.find(b"KTrk")
    if at < 0:
        raise GeneratorError(f"{path}: no KTrk chunk")
    track = data[at:]
    length = int.from_bytes(track[4:8], "big")
    body = track[8:8 + length]
    if len(body) != length:
        raise GeneratorError(f"{path}: KTrk length exceeds file")
    pos = 0
    strings = {}
    blocks = {}
    event_count = 0
    while pos < len(body):
        _delta, pos = read_varlen(body, pos)
        status = body[pos]
        pos += 1
        if status != 0xF0:
            raise GeneratorError(f"{path}: unexpected status 0x{status:02x}")
        plen, pos = read_varlen(body, pos)
        payload = body[pos:pos + plen]
        pos += plen
        event_count += 1
        if len(payload) >= 12 and payload[:3] == SYSEX_MFR_DEFAULT and payload[5] == 3:
            slot = int.from_bytes(payload[6:9], "big")
            text = payload[9:-1]
            if text.endswith(b"\x00"):
                text = text[:-1]
            strings[slot] = text.decode("ascii")
        elif len(payload) > 13 and payload[:3] == SYSEX_MFR_DEFAULT and payload[5] == 4:
            bank = payload[8]
            stored = payload[6:][7:]
            block = stored[:-1] if stored.endswith(b"\xF7") else stored
            blocks[bank] = block
    return {"path": str(path), "bytes": len(data), "sha256": sha256_bytes(data),
            "event_count": event_count, "strings": strings, "blocks": blocks}


def build_preset_bytes(block31: bytes, block41: bytes, metadata: dict,
                       defaults: dict) -> bytes:
    head = bytes.fromhex(defaults["constants"]["kthd_hex"])
    mfr = bytes.fromhex(defaults["constants"]["manufacturer"])
    if mfr != SYSEX_MFR_DEFAULT:
        raise GeneratorError(f"unexpected manufacturer bytes {mfr!r}")
    events = []

    def string_event(slot: int, text: str) -> None:
        events.append(mfr + b"\x00\x00\x03" + int(slot).to_bytes(3, "big")
                      + text.encode("ascii") + b"\x00\xF7")

    def blob_event(bank: int, block: bytes) -> None:
        rest = (b"\x00\x00" + bytes((bank,)) + b"\x00\x00"
                + encode14(len(block)) + block)
        events.append(mfr + b"\x00\x00\x04" + rest + b"\xF7")

    string_event(0x00000C, metadata["title"])
    string_event(0x000000, metadata["format"])
    string_event(0x000020, metadata["title"])
    string_event(0x000021, metadata["author"])
    string_event(0x000022, metadata["date"])
    string_event(0x000023, metadata["time"])
    string_event(0x000024, metadata["comment"])
    blob_event(0x31, block31)
    blob_event(0x41, block41)
    body = b"".join(write_varlen(0) + b"\xF0" + write_varlen(len(pl)) + pl
                    for pl in events)
    return head + b"KTrk" + len(body).to_bytes(4, "big") + body


# --------------------------------------------------------------------- curve arithmetic
def analytic_curve(curve: dict) -> tuple[np.ndarray, np.ndarray]:
    rate = int(curve.get("sample_rate", 44100))
    if rate != 44100:
        raise GeneratorError(f"only 44100 Hz record grid is supported, got {rate}")
    if int(curve.get("bins", 256)) != 256:
        raise GeneratorError("curve must carry 256 bins")
    low = curve["low_rolloff"]
    bass = curve["bass_resonance"]
    mid = curve["mid_voicing"]
    high = curve["upper_rolloff"]
    norm_hz = float(curve.get("normalization_hz", 1000.0))
    bounds = [float(x) for x in curve.get("bounds_db", [-36.0, 6.0])]
    if len(bounds) != 2 or bounds[0] >= bounds[1]:
        raise GeneratorError("bounds_db must be [min,max]")

    def raw_scalar(f: float) -> float:
        f = max(float(f), 1e-6)
        lo = -10.0 * math.log10(1.0 + (float(low["fc_hz"]) / f) ** int(low["order"]))
        ba = (float(bass["gain_db"])
              * math.exp(-0.5 * (math.log2(f / float(bass["centre_hz"]))
                                 / float(bass["width_octaves"])) ** 2))
        mi = (float(mid["gain_db"])
              * math.exp(-0.5 * (math.log2(f / float(mid["centre_hz"]))
                                 / float(mid["width_octaves"])) ** 2))
        hi = -10.0 * math.log10(1.0 + (f / float(high["fc_hz"])) ** int(high["order"]))
        return lo + ba + mi + hi

    f = np.arange(256, dtype=float) * (rate / 512.0)
    fs = np.maximum(f, 1e-6)
    # Same operation ordering as the original curve implementation.
    low_part = -10.0 * np.log10(1.0 + (float(low["fc_hz"]) / fs) ** int(low["order"]))
    bass_part = (float(bass["gain_db"])
                 * np.exp(-0.5 * (np.log2(fs / float(bass["centre_hz"]))
                                  / float(bass["width_octaves"])) ** 2))
    mid_part = (float(mid["gain_db"])
                * np.exp(-0.5 * (np.log2(fs / float(mid["centre_hz"]))
                                 / float(mid["width_octaves"])) ** 2))
    high_part = -10.0 * np.log10(1.0 + (fs / float(high["fc_hz"])) ** int(high["order"]))
    d = low_part + bass_part + mid_part + high_part
    d = d - float(raw_scalar(norm_hz))
    d = np.clip(d, bounds[0], bounds[1])
    db = np.zeros(256, dtype=float)
    db[1:] = d[1:]
    lin = FLAT_UNIT * 10.0 ** (db / 20.0)
    return db, lin


def _validate_preset_manifest(manifest: dict) -> None:
    if manifest.get("schema") != PRESET_SCHEMA:
        raise GeneratorError(f"preset manifest schema {manifest.get('schema')!r} != {PRESET_SCHEMA!r}")
    for key in ("preset_version", "asset", "curve", "blocks"):
        if key not in manifest:
            raise GeneratorError(f"preset manifest missing {key!r}")
    asset = manifest["asset"]
    for key in ("filename", "title", "comment", "metadata", "flat_control"):
        if key not in asset:
            raise GeneratorError(f"preset manifest asset missing {key!r}")
    if not asset["filename"].endswith(".kpreset"):
        raise GeneratorError("preset filename must end .kpreset")
    curve = manifest["curve"]
    for key in ("low_rolloff", "bass_resonance", "mid_voicing", "upper_rolloff"):
        if key not in curve:
            raise GeneratorError(f"curve missing {key!r}")


def generate_preset(manifest_path, out_dir, defaults_path=None) -> dict:
    manifest_path = pathlib.Path(manifest_path)
    manifest = read_json(manifest_path)
    _validate_preset_manifest(manifest)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if defaults_path is None:
        defaults_path = (pathlib.Path(__file__).resolve().parents[1] / "src" /
                         "nam2krig" / "calibration" / "assets" / "rig_defaults.json")
    defaults_path = pathlib.Path(defaults_path)
    defaults = read_json(defaults_path)

    db31, lin31 = analytic_curve(manifest["curve"])
    flat_lin = np.full(256, FLAT_UNIT, dtype=float)
    blocks_cfg = manifest["blocks"]
    hdr31 = blocks_cfg["header_0x31"]
    hdr41 = blocks_cfg["header_0x41"]
    seeds = blocks_cfg["seeds"]
    if "flat" not in str(blocks_cfg.get("companion_0x41", "")).lower():
        raise GeneratorError("companion_0x41 must be an explicit neutral flat record")
    b31 = encode_legacy_block(lin31, hdr31, seeds)
    b41 = encode_legacy_block(flat_lin, hdr41, seeds)

    asset = manifest["asset"]
    md = asset["metadata"]
    meta = {
        "format": str(md.get("format", "2")),
        "author": str(md["author"]),
        "date": str(md["date"]),
        "time": str(md["time"]),
    }
    preset_bytes = build_preset_bytes(b31, b41, {
        **meta, "title": asset["title"], "comment": asset["comment"]}, defaults)
    flat_cfg = asset["flat_control"]
    flat_bytes = build_preset_bytes(b41, b41, {
        **meta, "title": flat_cfg["title"], "comment": flat_cfg["comment"]}, defaults)

    # Determinism check (same calculation in memory, repeated).
    if build_preset_bytes(
            encode_legacy_block(analytic_curve(manifest["curve"])[1], hdr31, seeds),
            encode_legacy_block(flat_lin, hdr41, seeds),
            {**meta, "title": asset["title"], "comment": asset["comment"]}, defaults) != preset_bytes:
        raise GeneratorError("determinism check failed for generated preset")

    preset_path = out_dir / asset["filename"]
    flat_path = out_dir / flat_cfg["filename"]
    preset_path.write_bytes(preset_bytes)
    flat_path.write_bytes(flat_bytes)

    # Readback / metadata verification from the written files.
    parsed = parse_preset(preset_path)
    flat_parsed = parse_preset(flat_path)
    if set(parsed["blocks"]) != {0x31, 0x41}:
        raise GeneratorError(f"generated preset banks {sorted(parsed['blocks'])}")
    if parsed["blocks"][0x31] != b31 or parsed["blocks"][0x41] != b41:
        raise GeneratorError("written preset blocks differ from encoded blocks")
    expected_strings = {
        0x0C: asset["title"], 0x00: meta["format"], 0x20: asset["title"],
        0x21: meta["author"], 0x22: meta["date"], 0x23: meta["time"], 0x24: asset["comment"],
    }
    if parsed["strings"] != expected_strings:
        raise GeneratorError(f"metadata strings mismatch: {parsed['strings']}")
    if flat_parsed["blocks"][0x31] != b41 or flat_parsed["blocks"][0x41] != b41:
        raise GeneratorError("flat control blocks are not both neutral flat")

    dec31 = decode_legacy_block(parsed["blocks"][0x31])
    dec41 = decode_legacy_block(parsed["blocks"][0x41])

    def close(a, b, tol=1e-12):
        return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))
    if not close(dec31["header"], hdr31, 1e-9):
        raise GeneratorError(f"0x31 header readback {dec31['header']} != {hdr31}")
    if not close(dec41["header"], hdr41, 1e-9):
        raise GeneratorError(f"0x41 header readback {dec41['header']} != {hdr41}")
    max_flat_err = max(abs(v - FLAT_UNIT) for v in dec41["bins"])
    if max_flat_err > 1e-12:
        raise GeneratorError(f"0x41 neutral flat readback error {max_flat_err}")
    got_db = np.full(256, 0.0)
    for k in range(1, 256):
        got_db[k] = 20.0 * math.log10(max(abs(dec31["bins"][k]), 1e-30) / FLAT_UNIT)
    err = got_db[1:] - db31[1:]
    max_err = float(np.max(np.abs(err)))
    rms_err = float(np.sqrt(np.mean(err ** 2)))
    tol = float(manifest.get("readback_tolerance_db", 0.02))
    if max_err > tol:
        raise GeneratorError(f"0x31 readback error {max_err:.6f} dB > {tol}")

    expected = manifest.get("expected_outputs") or {}
    preset_sha = sha256_bytes(preset_bytes)
    flat_sha = sha256_bytes(flat_bytes)
    checks = {
        "preset_sha256_matches_expected": (
            expected.get("preset_sha256") is None or preset_sha == expected["preset_sha256"]),
        "preset_bytes_matches_expected": (
            expected.get("preset_bytes") is None or len(preset_bytes) == expected["preset_bytes"]),
        "flat_control_sha256_matches_expected": (
            expected.get("flat_control_sha256") is None
            or flat_sha == expected["flat_control_sha256"]),
        "block_0x31_md5_matches_expected": (
            expected.get("block_0x31_md5") is None
            or md5_bytes(b31) == expected["block_0x31_md5"]),
        "block_0x41_md5_matches_expected": (
            expected.get("block_0x41_md5") is None
            or md5_bytes(b41) == expected["block_0x41_md5"]),
    }
    if not all(checks.values()):
        raise GeneratorError(f"frozen expected output mismatch: {checks}")

    def block_facts(block: bytes) -> dict:
        dec = decode_legacy_block(block)
        return {
            "bytes": len(block),
            "schema": block_layout(block)[0],
            "declared_words": block_layout(block)[2],
            "checksum_valid": looks_like_block(block),
            "md5": md5_bytes(block),
            "sha256": sha256_bytes(block),
            "header": [round(float(v), 6) for v in dec["header"]],
            "decoded_values": dec["values"],
            "bins_db_min": round(float(min(20 * math.log10(max(abs(v), 1e-30) / FLAT_UNIT)
                                          for v in dec["bins"][1:])), 6),
            "bins_db_max": round(float(max(20 * math.log10(max(abs(v), 1e-30) / FLAT_UNIT)
                                          for v in dec["bins"][1:])), 6),
        }

    out_manifest = {
        "schema": GENERATED_PRESET_SCHEMA,
        "preset_version": manifest["preset_version"],
        "status": manifest.get("status"),
        "scope": "generates the preset assets only; cabinet calibration rows in "
                 "char/table.json are measured offline and are not produced by this tool",
        "input_manifest": {
            "filename": manifest_path.name,
            "sha256": sha256_file(manifest_path),
        },
        "inputs_read": {
            "preset_manifest_filename": manifest_path.name,
            "preset_manifest_sha256": sha256_file(manifest_path),
            "defaults_filename": defaults_path.name,
            "defaults_sha256": sha256_file(defaults_path),
        },
        "seed_source": "char/rig_defaults.json first-party KThd/manufacturer constants only",
        "preset": {
            "path": preset_path.name, "filename": preset_path.name,
            "sha256": preset_sha, "bytes": len(preset_bytes),
            "blocks": {"0x31": block_facts(b31), "0x41": block_facts(b41)},
            "metadata_strings": [{"slot": s, "slot_hex": f"0x{s:06x}", "text": t}
                                 for s, t in parsed["strings"].items()],
            "only_banks": ["0x31", "0x41"],
        },
        "flat_control_preset": {
            "path": flat_path.name, "filename": flat_path.name,
            "sha256": flat_sha, "bytes": len(flat_bytes),
            "blocks": {"0x31": block_facts(b41), "0x41": block_facts(b41)},
            "metadata_strings": [{"slot": s, "slot_hex": f"0x{s:06x}", "text": t}
                                 for s, t in flat_parsed["strings"].items()],
            "purpose": "neutral flat control preset for --cab flat; calibration is measured separately",
        },
        "curve": {
            "requested_db": [round(float(v), 6) for v in db31],
            "decoded_readback_db_0x31": [round(float(v), 6) for v in got_db],
            "bin0_flat_placeholder_db": 0.0,
            "range_db_bins_1_255": [round(float(db31[1:].min()), 6),
                                    round(float(db31[1:].max()), 6)],
            "bounds_active": bool(np.any((db31[1:] <= manifest["curve"]["bounds_db"][0] + 1e-9)
                                         | (db31[1:] >= manifest["curve"]["bounds_db"][1] - 1e-9))),
        },
        "readback": {
            "header_0x31_matches": True,
            "header_0x41_matches": True,
            "neutral_0x41_max_abs_error": max_flat_err,
            "max_abs_error_db": round(max_err, 6),
            "rms_error_db": round(rms_err, 6),
            "bins_checked": 255,
            "dc_bin0_db": 0.0,
        },
        "checks": checks,
        "deterministic": True,
    }
    write_json(out_dir / "generated_preset_manifest.json", out_manifest)
    return out_manifest


def inspect_preset(path) -> dict:
    parsed = parse_preset(path)
    out = {"path": str(path), "sha256": parsed["sha256"], "bytes": parsed["bytes"],
           "strings": parsed["strings"], "blocks": {}}
    for bank, block in sorted(parsed["blocks"].items()):
        if block_layout(block)[0] == "legacy":
            dec = decode_legacy_block(block)
            bins_db = [0.0] + [round(20.0 * math.log10(max(abs(v), 1e-30) / FLAT_UNIT), 6)
                               for v in dec["bins"][1:]]
            out["blocks"][f"0x{bank:02x}"] = {
                "bytes": len(block), "md5": md5_bytes(block),
                "schema": "legacy", "header": [round(float(v), 6) for v in dec["header"]],
                "bins_db_0_to_5": bins_db[:6],
                "neutral_flat": all(abs(v - FLAT_UNIT) <= 1e-12 for v in dec["bins"]),
            }
        else:
            out["blocks"][f"0x{bank:02x}"] = {"bytes": len(block), "md5": md5_bytes(block),
                                              "schema": block_layout(block)[0]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-preset")
    g.add_argument("--manifest", required=True, type=pathlib.Path)
    g.add_argument("--out-dir", required=True, type=pathlib.Path)
    g.add_argument("--defaults", type=pathlib.Path, default=None)
    i = sub.add_parser("inspect-preset")
    i.add_argument("preset", type=pathlib.Path)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "generate-preset":
            out = generate_preset(args.manifest, args.out_dir, args.defaults)
            print(json.dumps({
                "preset_sha256": out["preset"]["sha256"],
                "flat_control_sha256": out["flat_control_preset"]["sha256"],
                "blocks": {k: v["md5"] for k, v in out["preset"]["blocks"].items()},
                "readback_max_abs_error_db": out["readback"]["max_abs_error_db"],
                "neutral_0x41_max_abs_error": out["readback"]["neutral_0x41_max_abs_error"],
            }, indent=1))
            return 0
        if args.cmd == "inspect-preset":
            print(json.dumps(inspect_preset(args.preset), indent=1))
            return 0
    except (GeneratorError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
