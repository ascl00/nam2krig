"""Independent final rig read-back verification (Task 93D).

Reparses the written rig and checks the container framing, every bank
checksum/length/bytes, all decodable parameters, linked Gain/DS/Definition,
volumes, route controls, unit 1408:0, decoded drive, decoded record and its
protection state, cabinet identity, metadata strings/instrument and the
invariant settings fingerprint.  Any mismatch is a hard refusal; no claim is
made about internal DSP clipping -- these are structural and parameter checks
only.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import build_published_krig as bpk
from .. import build_rig as br
from ..dense_types import DenseIntegrityError, neutral_settings_fingerprint
from ..krig_events import KrigParseError, parse_krig_events
from ..conversion.errors import CompositionRefusal
from ..conversion.protection import decode_bank_db, protection_info
from .metadata import read_instrument, read_metadata

RUNTIME_VERIFICATION_SCOPE = (
    "structural_parameter_bank_readback_only_not_internal_dsp_clipping"
)


def _mismatch(detail: str, **details: Any) -> CompositionRefusal:
    return CompositionRefusal("readback_mismatch", stage="verification",
                              detail=detail, details=details)


def _param(params: Mapping[int, Sequence[int]], unit: int, index: int) -> int | None:
    values = params.get(unit)
    if values is None or index >= len(values):
        return None
    return int(values[index])


def _check_container_framing(data: bytes) -> None:
    if not data.startswith(b"KThd"):
        raise _mismatch("written rig lacks the KThd header", reason="header")
    track = data.find(b"KTrk")
    if track < 0 or track + 8 > len(data):
        raise _mismatch("written rig lacks a valid KTrk chunk", reason="track")
    declared = int.from_bytes(data[track + 4:track + 8], "big")
    if track + 8 + declared != len(data):
        raise _mismatch("written rig track length is inconsistent",
                        expected=declared, actual=len(data) - track - 8)
    try:
        _prefix, events = bpk.split_events(data[track:])
    except bpk.BuildError as exc:
        raise _mismatch("written rig track framing is invalid", cause=str(exc)) from exc
    if not events:
        raise _mismatch("written rig carries no events")


def _invariant_fingerprint(params: Mapping[int, Sequence[int]],
                           banks: Mapping[int, bytes]) -> str:
    copy_params = {int(unit): [int(v) for v in values]
                   for unit, values in params.items()}
    if 1152 not in copy_params or len(copy_params[1152]) <= 5:
        raise _mismatch("missing variable controls 1152:3/1152:5")
    copy_params[1152][3] = 0
    copy_params[1152][5] = 8192
    cab = {}
    for label in ("0x31", "0x41"):
        bank = int(label, 16)
        if bank not in banks:
            raise _mismatch(f"missing cab bank {label}")
        cab[bank] = bytes(banks[bank])
    try:
        return neutral_settings_fingerprint(copy_params, cab)
    except (DenseIntegrityError, TypeError, ValueError) as exc:
        raise _mismatch("could not compute the invariant settings fingerprint",
                        cause=str(exc)) from exc


@dataclass(frozen=True, kw_only=True)
class VerifyExpectation:
    route: str
    effective_gain: int
    written_gain: int
    ds: int
    definition: int
    gate: int
    amp_volume: int
    rig_volume: int
    route_controls: tuple[int, int, int]
    unit_1408_0: int
    expected_params: Mapping[int, Sequence[int]]
    expected_banks: Mapping[int, bytes]
    cabinet_block_sha256: Mapping[str, str]
    expected_decoded_drive: Sequence[float] | None = None
    expected_decoded_record: Sequence[float] | None = None
    expected_metadata: Mapping[int, str] | None = None
    expected_instrument: str | None = None
    expected_invariant_fingerprint: str | None = None


def verify_rig_readback(path: str | Path, expectation: VerifyExpectation) -> dict[str, Any]:
    """Read back and verify every required field of a written rig."""
    rig_path = Path(path)
    try:
        data = rig_path.read_bytes()
    except OSError as exc:
        raise _mismatch("written rig could not be read", cause=str(exc)) from exc
    _check_container_framing(data)
    try:
        raw_params, raw_banks = parse_krig_events(rig_path)
    except (KrigParseError, OSError, ValueError) as exc:
        raise _mismatch("written rig could not be parsed", cause=str(exc)) from exc
    params = {int(k): [int(x) for x in v] for k, v in raw_params.items()}
    banks = {int(k): bytes(v) for k, v in raw_banks.items()}
    if set(banks) != {0x11, 0x21, 0x31, 0x41}:
        raise _mismatch("written rig bank set is not exactly 0x11/0x21/0x31/0x41",
                        actual=sorted(f"0x{k:02x}" for k in banks))

    # Structural bank checks and equality against expected block bytes.
    bank_digests: dict[str, str] = {}
    for bank in (0x11, 0x21, 0x31, 0x41):
        block = banks[bank]
        label = f"0x{bank:02x}"
        if not bpk.looks_like_block(block):
            raise _mismatch(f"bank {label} checksum does not verify")
        try:
            bpk.block_layout(block)
        except bpk.BuildError as exc:
            raise _mismatch(f"bank {label} layout is invalid", cause=str(exc)) from exc
        expected_block = expectation.expected_banks.get(bank)
        if expected_block is None:
            raise _mismatch(f"missing expected bytes for bank {label}")
        if block != bytes(expected_block):
            raise _mismatch(f"bank {label} bytes differ from the expected encoded block",
                            actual_sha256=hashlib.sha256(block).hexdigest(),
                            expected_sha256=hashlib.sha256(bytes(expected_block)).hexdigest())
        bank_digests[label] = hashlib.sha256(block).hexdigest()

    # Cabinet identity (route pins / swappable validated spec).
    for label in ("0x31", "0x41"):
        want = expectation.cabinet_block_sha256.get(label)
        if bank_digests[label] != want:
            raise _mismatch(f"cabinet bank {label} digest mismatch",
                            expected=want, actual=bank_digests[label])

    # Full parameter mapping readback (generated defaults + explicit controls).
    expected_params = {int(k): [int(x) for x in v]
                       for k, v in expectation.expected_params.items()}
    if params != expected_params:
        diffs = []
        for unit in sorted(set(params) | set(expected_params)):
            left = params.get(unit)
            right = expected_params.get(unit)
            if left != right:
                diffs.append({"unit": unit, "actual": left, "expected": right})
        raise _mismatch("parameter read-back differs from the requested values",
                        units=[d["unit"] for d in diffs])
    # Explicit linked/route/volume checks.
    checks = {
        "linked_gain": (_param(params, 1280, 4) == _param(params, 1280, 13)
                        == expectation.written_gain),
        "ds": _param(params, 1152, 5) == expectation.ds,
        "definition": (_param(params, 1280, 6) == expectation.definition
                       and _param(params, 1280, 14) == expectation.definition),
        "gate": _param(params, 1152, 3) == expectation.gate,
        "amp_volume": _param(params, 1280, 3) == expectation.amp_volume,
        "rig_volume": _param(params, 513, 0) == expectation.rig_volume,
        "route_controls": tuple(_param(params, 1536, i) for i in range(3))
        == tuple(expectation.route_controls),
        "unit_1408_0": _param(params, 1408, 0) == expectation.unit_1408_0,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise _mismatch("linked parameter read-back mismatch", failed=failed)

    # Decoded drive and record checks.
    try:
        drive_db = decode_bank_db(banks[0x11], 0x11)
        record_db = decode_bank_db(banks[0x21], 0x21)
    except CompositionRefusal as exc:
        raise _mismatch("written drive/record bank could not be decoded",
                        cause=exc.detail, code=exc.code) from exc
    if expectation.expected_decoded_drive is not None:
        want = [float(v) for v in expectation.expected_decoded_drive]
        if len(want) != 256:
            raise _mismatch("expected decoded drive has the wrong length")
        worst = max(abs(drive_db[k] - want[k]) for k in range(256))
        if worst > 1.0e-9:
            raise _mismatch("decoded 0x11 differs from the expected decoded drive",
                            max_abs_diff=worst)
    if expectation.expected_decoded_record is not None:
        want = [float(v) for v in expectation.expected_decoded_record]
        if len(want) != 256:
            raise _mismatch("expected decoded record has the wrong length")
        worst = max(abs(record_db[k] - want[k]) for k in range(256))
        if worst > 1.0e-9:
            raise _mismatch("decoded 0x21 differs from the expected decoded record",
                            max_abs_diff=worst)
    decoded_protection = protection_info(record_db)
    if not decoded_protection.get("safe"):
        raise _mismatch("decoded 0x21 fails the 26 dB/42 dB protection checks",
                        protection=decoded_protection)

    # Metadata strings and instrument classification.
    if expectation.expected_metadata is not None:
        actual_meta = read_metadata(rig_path)
        want_meta = {int(k): str(v) for k, v in expectation.expected_metadata.items()}
        if actual_meta != want_meta:
            changed = sorted(set(actual_meta) | set(want_meta))
            diffs = {hex(a): [actual_meta.get(a), want_meta.get(a)]
                     for a in changed if actual_meta.get(a) != want_meta.get(a)}
            raise _mismatch("rig metadata strings differ from expected",
                            addresses=list(diffs))
    if expectation.expected_instrument is not None:
        actual_instrument = read_instrument(rig_path)
        if actual_instrument != expectation.expected_instrument:
            raise _mismatch("rig instrument classification mismatch",
                            expected=expectation.expected_instrument,
                            actual=actual_instrument)

    fingerprint = _invariant_fingerprint(params, banks)
    if expectation.expected_invariant_fingerprint is not None \
            and fingerprint != expectation.expected_invariant_fingerprint.lower():
        raise _mismatch("invariant settings fingerprint mismatch",
                        expected=expectation.expected_invariant_fingerprint,
                        actual=fingerprint)

    headers = {}
    seeds = {}
    expected_header = [round(float(v), 6) for v in br.NEUTRAL_HEADER]
    expected_seeds = [int(v) for v in br.NEUTRAL_SEEDS]
    for bank in (0x11, 0x21):
        words = br.decode_bank_words(banks[bank], bank)
        header = [round(v / 2.0 ** 23, 6) for v in words[:4]]
        seed = br.seed_words(banks[bank])
        if len(words) < 260 or header != expected_header:
            raise _mismatch(f"bank 0x{bank:02x} header differs from the computed neutral header",
                            actual=header, expected=expected_header)
        if seed != expected_seeds:
            raise _mismatch(f"bank 0x{bank:02x} seeds differ from the computed neutral seeds",
                            actual=seed, expected=expected_seeds)
        headers[f"0x{bank:02x}"] = header
        seeds[f"0x{bank:02x}"] = seed

    return {
        "params_equal": True,
        "all_banks_equal": True,
        "bank_checksums_valid": True,
        "cabinet_identity_verified": True,
        "route": expectation.route,
        "effective_gain": int(expectation.effective_gain),
        "written_gain": int(expectation.written_gain),
        "gain_linked": int(_param(params, 1280, 4)),
        "ds": int(expectation.ds),
        "definition": int(expectation.definition),
        "definition_linked": int(_param(params, 1280, 14)),
        "gate": int(expectation.gate),
        "amp_volume": int(_param(params, 1280, 3)),
        "rig_volume": int(_param(params, 513, 0)),
        "route_controls": [int(_param(params, 1536, i)) for i in range(3)],
        "unit_1408_0": int(_param(params, 1408, 0)),
        "bank_sha256": bank_digests,
        "drive_header": headers["0x11"],
        "record_header": headers["0x21"],
        "drive_seeds": seeds["0x11"],
        "record_seeds": seeds["0x21"],
        "decoded_drive_sha256": _sha_curve(drive_db),
        "decoded_record_sha256": _sha_curve(record_db),
        "decoded_record_protection": decoded_protection,
        "invariant_fingerprint": fingerprint,
        "metadata_verified": expectation.expected_metadata is not None,
        "instrument": read_instrument(rig_path),
        "checksum_valid": True,
        "runtime_verification_scope": RUNTIME_VERIFICATION_SCOPE,
        "runtime_checks_measure_internal_dsp_clipping": False,
    }


def _sha_curve(values: Sequence[float]) -> str:
    import json

    return hashlib.sha256(
        json.dumps([float(v) for v in values], separators=(",", ":")).encode()
    ).hexdigest()


def rig_delta(source: Path, target: Path) -> dict[str, Any]:
    """Report which banks/parameters/strings changed between two rigs."""
    sp, sb = parse_krig_events(Path(source))
    tp, tb = parse_krig_events(Path(target))
    sp = {int(k): [int(x) for x in v] for k, v in sp.items()}
    tp = {int(k): [int(x) for x in v] for k, v in tp.items()}
    sb = {int(k): bytes(v) for k, v in sb.items()}
    tb = {int(k): bytes(v) for k, v in tb.items()}
    changed_banks = sorted(k for k in set(sb) | set(tb) if sb.get(k) != tb.get(k))
    return {
        "header_equal": (Path(source).read_bytes()[:22] == Path(target).read_bytes()[:22]),
        "params_equal": sp == tp,
        "param_diffs": [
            {"unit": u, "src": sp.get(u), "dst": tp.get(u)}
            for u in sorted(set(sp) | set(tp)) if sp.get(u) != tp.get(u)
        ],
        "changed_banks": changed_banks,
        "strings_equal": read_metadata(Path(source)) == read_metadata(Path(target)),
        "bank_sha256_src": {f"0x{k:02x}": hashlib.sha256(v).hexdigest()
                            for k, v in sorted(sb.items())},
        "bank_sha256_dst": {f"0x{k:02x}": hashlib.sha256(v).hexdigest()
                            for k, v in sorted(tb.items())},
    }


__all__ = [
    "RUNTIME_VERIFICATION_SCOPE",
    "VerifyExpectation",
    "rig_delta",
    "verify_rig_readback",
]
