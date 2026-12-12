"""Read-only inspectors for NAM JSON and Kemper rig containers.

The Kemper reader is deliberately conservative: it validates framing, reports
known metadata, and preserves unknown blocks as facts rather than guessing
their meaning.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


class InspectionError(ValueError):
    """Raised when a file cannot be inspected as a supported format."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _u16(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 2], "big")


def _u32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "big")


def _varlen(data: bytes, offset: int) -> tuple[int, int]:
    """Read a MIDI variable-length integer and return value/new offset."""

    value = 0
    for _ in range(4):
        if offset >= len(data):
            raise InspectionError("truncated variable-length integer")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise InspectionError("variable-length integer exceeds four bytes")


def _decode_14(data: bytes) -> int:
    if len(data) != 2:
        raise InspectionError("expected two 7-bit bytes")
    if data[0] & 0x80 or data[1] & 0x80:
        raise InspectionError("non-7-bit value in MIDI field")
    return data[0] * 128 + data[1]


def _date_summary(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    keys = ("year", "month", "day", "hour", "minute", "second")
    if not any(key in value for key in keys):
        return value
    parts = [value.get(key) for key in keys]
    if all(isinstance(part, int) for part in parts[:3]):
        date = f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
        if all(isinstance(part, int) for part in parts[3:]):
            return f"{date} {parts[3]:02d}:{parts[4]:02d}:{parts[5]:02d}"
        return date
    return value


def _metadata_summary(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    summary: dict[str, Any] = {}
    for key, value in metadata.items():
        if key == "date":
            summary[key] = _date_summary(value)
        elif key == "training" and isinstance(value, dict):
            summary[key] = {"keys": sorted(value)}
        else:
            summary[key] = value
    return summary


def _model_summary(model: Any, path: str) -> tuple[dict[str, Any], int]:
    if not isinstance(model, dict):
        return {"path": path, "valid": False, "error": "model is not an object"}, 0

    weights = model.get("weights")
    weight_count = len(weights) if isinstance(weights, list) else None
    config = model.get("config")
    node: dict[str, Any] = {
        "path": path,
        "version": model.get("version"),
        "architecture": model.get("architecture"),
        "sample_rate": model.get("sample_rate"),
        "weight_count": weight_count,
        "config_keys": sorted(config) if isinstance(config, dict) else [],
        "metadata": _metadata_summary(model.get("metadata")),
    }
    if isinstance(config, dict) and isinstance(config.get("layers"), list):
        node["layer_count"] = len(config["layers"])
    children: list[dict[str, Any]] = []
    total_weights = weight_count or 0

    if isinstance(config, dict):
        submodels = config.get("submodels")
        if isinstance(submodels, list):
            for index, entry in enumerate(submodels):
                if isinstance(entry, dict) and "model" in entry:
                    child, child_weights = _model_summary(
                        entry["model"], f"{path}.config.submodels[{index}].model"
                    )
                    if isinstance(entry.get("max_value"), (int, float)):
                        child["container_max_value"] = entry["max_value"]
                    children.append(child)
                    total_weights += child_weights
        models = config.get("models")
        if isinstance(models, list):
            for index, child_model in enumerate(models):
                child, child_weights = _model_summary(
                    child_model, f"{path}.config.models[{index}]"
                )
                children.append(child)
                total_weights += child_weights

    if children:
        node["children"] = children
    return node, total_weights


def inspect_nam(path: Path, data: bytes) -> dict[str, Any]:
    try:
        document = json.loads(data)
    except json.JSONDecodeError as exc:
        raise InspectionError(f"invalid NAM JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise InspectionError("NAM root must be a JSON object")

    errors: list[str] = []
    warnings: list[str] = []
    for key in ("version", "architecture", "config", "weights"):
        if key not in document:
            errors.append(f"missing required key: {key}")
    if "weights" in document and not isinstance(document["weights"], list):
        errors.append("weights must be an array")
    if "config" in document and not isinstance(document["config"], dict):
        errors.append("config must be an object")
    sample_rate = document.get("sample_rate")
    if sample_rate is not None and not isinstance(sample_rate, (int, float)):
        errors.append("sample_rate must be numeric")
    if document.get("architecture") == "SlimmableContainer":
        config = document.get("config")
        submodels = config.get("submodels", []) if isinstance(config, dict) else []
        if not isinstance(submodels, list) or not submodels:
            warnings.append("SlimmableContainer has no config.submodels")

    model, total_weights = _model_summary(document, "root")
    root_weights = len(document["weights"]) if isinstance(document.get("weights"), list) else None
    if total_weights == 0:
        warnings.append("no model weights were found")

    return {
        "path": str(path),
        "file_format": "nam-json",
        "byte_size": len(data),
        "sha256": _sha256(data),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "nam": {
            "version": document.get("version"),
            "architecture": document.get("architecture"),
            "sample_rate": sample_rate,
            "root_weight_count": root_weights,
            "total_weight_count": total_weights,
            "metadata": _metadata_summary(document.get("metadata")),
            "model_tree": model,
        },
    }


STRING_LABELS = {
    "000001": "Rig Name",
    "000002": "Rig Author",
    "000003": "Rig Date",
    "000004": "Rig Comment",
    "000010": "Amp Name",
    "000011": "Amp Author",
    "000014": "Amp Location",
    "000015": "Source Amp",
    "000016": "Amp Comment",
    "000018": "Amp Model",
    "000019": "Amp Channel",
    "00001a": "Amp Pickup",
    "00001b": "Amp Model Year",
    "000020": "Cabinet Name",
    "000026": "Mic Type",
    "000028": "Mic Position",
    "000029": "Cabinet Configuration",
    "00002c": "Speaker Manufacturer",
    "00002d": "Speaker Model",
    "004e0e": "Profiler Version Marker (observed)",
}


FUNCTION_LABELS = {
    0x02: "multi-parameter",
    0x03: "string",
    0x04: "blob",
    0x06: "extended-parameter",
    0x08: "morphed-multi-parameter",
}


def _string_value(data: bytes) -> str:
    value = data.split(b"\x00", 1)[0]
    return value.decode("ascii", "replace")


def _parse_kemper_track(
    data: bytes,
    track_start: int,
    track_body: bytes,
    warnings: list[str],
    errors: list[str],
) -> dict[str, Any]:
    position = 0
    event_count = 0
    delta_values: Counter[int] = Counter()
    functions: Counter[int] = Counter()
    block_shapes: Counter[str] = Counter()
    strings: list[dict[str, Any]] = []
    blobs: list[dict[str, Any]] = []
    unknown_sysex = 0

    while position < len(track_body):
        event_offset = position
        try:
            delta, position = _varlen(track_body, position)
        except InspectionError as exc:
            errors.append(f"track offset {event_offset}: {exc}")
            break
        delta_values[delta] += 1
        if position >= len(track_body):
            errors.append(f"track offset {event_offset}: missing event status")
            break
        status = track_body[position]
        position += 1
        if status != 0xF0:
            warnings.append(
                f"track offset {event_offset}: unsupported event status 0x{status:02x}"
            )
            continue
        try:
            length, position = _varlen(track_body, position)
        except InspectionError as exc:
            errors.append(f"track offset {event_offset}: {exc}")
            break
        end = position + length
        if end > len(track_body):
            errors.append(
                f"track offset {event_offset}: SysEx length {length} exceeds track"
            )
            break
        payload = track_body[position:end]
        position = end
        event_count += 1
        if not payload.endswith(b"\xF7"):
            warnings.append(f"track offset {event_offset}: SysEx payload lacks F7")
        if payload[:3] != b"\x00\x20\x33" or len(payload) < 6:
            unknown_sysex += 1
            continue

        function = payload[5]
        functions[function] += 1
        rest = payload[6:-1] if payload.endswith(b"\xF7") else payload[6:]
        block_shapes[f"0x{function:02x}:{len(rest)}"] += 1

        if function == 0x03:
            if len(rest) < 3:
                warnings.append(f"track offset {event_offset}: short string parameter")
                continue
            address = rest[:3].hex()
            strings.append(
                {
                    "address": address,
                    "label": STRING_LABELS.get(address, "Unknown string address"),
                    "value": _string_value(rest[3:]),
                }
            )
        elif function == 0x04:
            blob: dict[str, Any] = {
                "raw_payload_length": len(rest),
                "bank": None,
                "start": None,
                "declared_size": None,
                "data_size": max(0, len(rest) - 7),
                "size_matches": None,
            }
            if len(rest) < 7:
                warnings.append(f"track offset {event_offset}: short BLOB parameter")
            else:
                blob["bank"] = f"0x{rest[2]:02x}"
                try:
                    blob["start"] = _decode_14(rest[3:5])
                    blob["declared_size"] = _decode_14(rest[5:7])
                    blob["size_matches"] = blob["declared_size"] == blob["data_size"]
                    if not blob["size_matches"]:
                        warnings.append(
                            f"track offset {event_offset}: BLOB size mismatch"
                        )
                except InspectionError as exc:
                    warnings.append(f"track offset {event_offset}: {exc}")
            blobs.append(blob)

    if unknown_sysex:
        warnings.append(f"{unknown_sysex} non-Kemper SysEx event(s)")
    return {
        "track_offset": track_start,
        "track_length": len(track_body),
        "event_count": event_count,
        "delta_values": dict(sorted(delta_values.items())),
        "function_counts": {
            f"0x{function:02x}": count for function, count in sorted(functions.items())
        },
        "function_labels": {
            f"0x{function:02x}": FUNCTION_LABELS.get(function, "unknown")
            for function in sorted(functions)
        },
        "block_shapes": dict(sorted(block_shapes.items())),
        "strings": strings,
        "blobs": blobs,
    }


def inspect_kemper(path: Path, data: bytes) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if len(data) < 14:
        raise InspectionError("file is shorter than a Kemper header")
    if data[:4] not in (b"KThd", b"MThd"):
        raise InspectionError("missing KThd/MThd header")

    header_tag = data[:4].decode("ascii")
    header_length = _u32(data, 4)
    header_end = 8 + header_length
    if header_end > len(data):
        errors.append("header length exceeds file size")
        header_end = len(data)
    if header_length < 6 or len(data) < 14:
        errors.append(f"unexpected header length: {header_length}")

    file_format = _u16(data, 8) if len(data) >= 10 else None
    track_count = _u16(data, 10) if len(data) >= 12 else None
    division = _u16(data, 12) if len(data) >= 14 else None
    tracks: list[dict[str, Any]] = []
    position = header_end

    if track_count is None:
        errors.append("missing track count")
        track_count = 0
    for index in range(track_count):
        if position + 8 > len(data):
            errors.append(f"track {index}: truncated track header")
            break
        track_tag = data[position : position + 4]
        track_length = _u32(data, position + 4)
        body_start = position + 8
        body_end = body_start + track_length
        if body_end > len(data):
            errors.append(f"track {index}: declared length exceeds file size")
            body_end = len(data)
        if track_tag not in (b"KTrk", b"MTrk"):
            errors.append(f"track {index}: unexpected tag {track_tag!r}")
        track = _parse_kemper_track(data, body_start, data[body_start:body_end], warnings, errors)
        track["index"] = index
        track["tag"] = track_tag.decode("ascii", "replace")
        track["declared_length"] = track_length
        tracks.append(track)
        position = body_start + track_length
        if position > len(data):
            position = len(data)
            break

    if position != len(data):
        errors.append(f"{len(data) - position} trailing byte(s) after tracks")

    aggregate_functions: Counter[str] = Counter()
    aggregate_shapes: Counter[str] = Counter()
    strings: list[dict[str, Any]] = []
    blobs: list[dict[str, Any]] = []
    event_count = 0
    for track in tracks:
        event_count += track["event_count"]
        aggregate_functions.update(track["function_counts"])
        aggregate_shapes.update(track["block_shapes"])
        strings.extend(track["strings"])
        blobs.extend(track["blobs"])

    return {
        "path": str(path),
        "file_format": "kemper-rig",
        "byte_size": len(data),
        "sha256": _sha256(data),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "kemper": {
            "header_tag": header_tag,
            "header_length": header_length,
            "file_format_number": file_format,
            "track_count": track_count,
            "division": division,
            "event_count": event_count,
            "function_counts": dict(sorted(aggregate_functions.items())),
            "block_shapes": dict(sorted(aggregate_shapes.items())),
            "strings": strings,
            "blobs": blobs,
            "tracks": tracks,
        },
    }


def inspect_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise InspectionError(f"file does not exist: {file_path}")
    data = file_path.read_bytes()
    if data[:4] in (b"KThd", b"MThd"):
        return inspect_kemper(file_path, data)
    if file_path.suffix.lower() in (".nam", ".json") or data[:1] in (b"{", b"["):
        return inspect_nam(file_path, data)
    raise InspectionError(f"unsupported file type: {file_path.name}")

