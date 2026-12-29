#!/usr/bin/env python3
"""Hashing, JSON serialisation, staging and atomic rig/report publication.

The publication transaction treats the rig rename as the commit point, keeps a
backup of the prior report and a small transaction record so a failed or
interrupted sibling publication can roll back or recover without discarding a
prior valid rig/report pair.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "to_dict"):
        return jsonable(value.to_dict())
    if hasattr(value, "as_dict"):
        return jsonable(value.as_dict())
    if hasattr(value, "__dataclass_fields__"):
        return jsonable(asdict(value))
    return str(value)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.",
                                     suffix=".tmp")
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- publication transaction
_PUBLICATION_TXN_SCHEMA = "nam2krig.single-cell.publication-txn/1"
_REPORT_BACKUP_NAME = "report.backup"
_STAGED_RIG_NAME = "rig.stage"


class PublicationRecoveryError(OSError):
    """A stale publication transaction is invalid, unrelated or ambiguous."""


class PublicationRollbackError(OSError):
    """Publication failed and restoring the prior report also failed."""


def _absolute_path(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def txn_path(out: Path) -> Path:
    out_abs = _absolute_path(out)
    return out_abs.with_name(f".{out_abs.name}.publish-txn.json")


def _txn_sha(value: Any, field: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not a SHA-256 digest")
    return value


def _txn_absolute_path(record: Mapping[str, Any], field: str) -> Path:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is missing or not a path")
    path = Path(value)
    if not path.is_absolute():
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not an absolute path")
    if str(_absolute_path(path)) != value:
        raise PublicationRecoveryError(
            f"invalid publication transaction: {field} is not a normalised absolute path")
    return path


def _txn_file_sha(path: Path, label: str) -> str | None:
    if path.is_file():
        try:
            return sha256_file(path)
        except OSError as exc:
            raise PublicationRecoveryError(
                f"invalid publication transaction: cannot read {label} {path}: {exc}"
            ) from exc
    if path.exists() or path.is_symlink():
        raise PublicationRecoveryError(
            f"invalid publication transaction: {label} {path} is not a regular file")
    return None


def _validated_transaction(record: Any, out: Path, report: Path) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise PublicationRecoveryError(
            "invalid publication transaction: record is not an object")
    if record.get("schema") != _PUBLICATION_TXN_SCHEMA:
        raise PublicationRecoveryError(
            f"invalid publication transaction: unsupported schema {record.get('schema')!r}")
    out_abs = _absolute_path(out)
    report_abs = _absolute_path(report)
    if _txn_absolute_path(record, "out_path") != out_abs:
        raise PublicationRecoveryError(
            "invalid publication transaction: saved out_path does not match the requested output")
    if _txn_absolute_path(record, "report_path") != report_abs:
        raise PublicationRecoveryError(
            "invalid publication transaction: saved report_path does not match the requested report")
    stage_dir = _txn_absolute_path(record, "stage_dir")
    expected_prefix = f".{out_abs.name}.stage."
    if (stage_dir.parent != out_abs.parent
            or not stage_dir.name.startswith(expected_prefix)
            or stage_dir.name == expected_prefix):
        raise PublicationRecoveryError(
            "invalid publication transaction: staging directory is not owned by this output")
    if stage_dir.is_symlink() or not stage_dir.is_dir():
        raise PublicationRecoveryError(
            "invalid publication transaction: staging directory is missing or not a directory")
    staged_rig = _txn_absolute_path(record, "staged_rig")
    if staged_rig != stage_dir / _STAGED_RIG_NAME:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig path is not owned by the staging directory")
    rig_after = _txn_sha(record.get("rig_sha256_after"), "rig_sha256_after")
    report_after = _txn_sha(record.get("report_sha256_after"), "report_sha256_after")
    report_existed = record.get("report_existed")
    rig_existed = record.get("rig_existed")
    if type(report_existed) is not bool:
        raise PublicationRecoveryError(
            "invalid publication transaction: report_existed is not a boolean")
    if type(rig_existed) is not bool:
        raise PublicationRecoveryError(
            "invalid publication transaction: rig_existed is not a boolean")
    rig_before = None
    if rig_existed:
        rig_before = _txn_sha(record.get("rig_sha256_before"), "rig_sha256_before")
    elif record.get("rig_sha256_before") is not None:
        raise PublicationRecoveryError(
            "invalid publication transaction: rig_sha256_before must be null for a new output")
    backup_path = None
    backup_sha = None
    backup_expected = stage_dir / _REPORT_BACKUP_NAME
    if report_existed:
        backup_path = _txn_absolute_path(record, "report_backup_path")
        if backup_path != backup_expected:
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup path is not owned by the "
                "staging directory")
        if backup_path.is_symlink() or not backup_path.is_file():
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup is missing or not a regular file")
        backup_sha = _txn_sha(record.get("report_backup_sha256"), "report_backup_sha256")
        if _txn_file_sha(backup_path, "report backup") != backup_sha:
            raise PublicationRecoveryError(
                "invalid publication transaction: report backup digest does not match")
    else:
        if (record.get("report_backup_path") is not None
                or record.get("report_backup_sha256") is not None):
            raise PublicationRecoveryError(
                "invalid publication transaction: unexpected report backup for a new report")
        if backup_expected.exists() or backup_expected.is_symlink():
            raise PublicationRecoveryError(
                "invalid publication transaction: unexpected report backup file in staging directory")
    staged_sha = _txn_file_sha(staged_rig, "staged rig")
    if staged_sha is not None and staged_sha != rig_after:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig digest does not match")
    out_sha = _txn_file_sha(out_abs, "output rig")
    if rig_existed:
        if out_sha is None:
            raise PublicationRecoveryError(
                "invalid publication transaction: prior output rig is missing")
        if out_sha not in (rig_before, rig_after):
            raise PublicationRecoveryError(
                "invalid publication transaction: output rig is unrelated to this transaction")
    elif out_sha is not None and out_sha != rig_after:
        raise PublicationRecoveryError(
            "invalid publication transaction: output rig is unrelated to this transaction")
    report_sha = _txn_file_sha(report_abs, "report")
    return {
        "out": out_abs,
        "report": report_abs,
        "stage_dir": stage_dir,
        "staged_rig": staged_rig,
        "rig_after": rig_after,
        "rig_before": rig_before,
        "report_after": report_after,
        "report_existed": report_existed,
        "report_backup_path": backup_path,
        "report_backup_sha256": backup_sha,
        "out_sha": out_sha,
        "staged_sha": staged_sha,
        "report_sha": report_sha,
    }


def recover_pending_publication(out: str | Path, report_path: str | Path | None) -> bool:
    """Recover a stale rig/report publication transaction, if one exists.

    Returns True when a stale transaction was found and resolved.  Invalid,
    unrelated or ambiguous transaction state raises PublicationRecoveryError
    without deleting or modifying any file.
    """
    out_abs = _absolute_path(out)
    txn = txn_path(out_abs)
    if not txn.is_file():
        if txn.exists() or txn.is_symlink():
            raise PublicationRecoveryError(
                f"publication transaction path {txn} is not a regular file")
        return False
    if report_path is None:
        raise PublicationRecoveryError(
            "pending rig/report transaction: retry with the original --json path")
    report_abs = _absolute_path(report_path)
    try:
        record = json.loads(txn.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PublicationRecoveryError(
            f"invalid publication transaction {txn}: {exc}") from exc
    state = _validated_transaction(record, out_abs, report_abs)
    committed = state["out_sha"] == state["rig_after"]
    if committed:
        if state["report_sha"] != state["report_after"]:
            raise PublicationRecoveryError(
                "invalid publication transaction: committed rig has a missing or different report")
        remove_stage_dir(state["stage_dir"])
        txn.unlink(missing_ok=True)
        return True
    if state["staged_sha"] is None:
        raise PublicationRecoveryError(
            "invalid publication transaction: staged rig is missing before the rig commit point")
    if state["report_existed"]:
        backup = state["report_backup_path"]
        backup_sha = state["report_backup_sha256"]
        report_sha = state["report_sha"]
        if report_sha is not None and report_sha not in (backup_sha, state["report_after"]):
            raise PublicationRecoveryError(
                "invalid publication transaction: report at the destination is unrelated")
        if report_sha != backup_sha:
            try:
                state["report"].parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, state["report"])
            except OSError as exc:
                raise PublicationRecoveryError(
                    "failed to restore the previous report; transaction retained for retry: "
                    f"{exc}") from exc
    else:
        report_sha = state["report_sha"]
        if report_sha is not None and report_sha != state["report_after"]:
            raise PublicationRecoveryError(
                "invalid publication transaction: report at the destination is unrelated")
        if report_sha == state["report_after"]:
            try:
                state["report"].unlink()
            except OSError as exc:
                raise PublicationRecoveryError(
                    "failed to remove the uncommitted report; transaction retained for retry: "
                    f"{exc}") from exc
    remove_stage_dir(state["stage_dir"])
    txn.unlink(missing_ok=True)
    return True


def remove_stage_dir(stage_dir: Path) -> None:
    if not stage_dir or str(stage_dir) in ("", "."):
        return
    try:
        if stage_dir.is_dir():
            shutil.rmtree(stage_dir, ignore_errors=True)
    except OSError:
        pass


def publish_pair(out: Path, staged_rig: Path, report_path: Path | None,
                 report_payload: Mapping[str, Any],
                 *, stage_dir: Path, write_json: Any = None) -> None:
    """Publish a verified rig, optionally paired with a report and rollback.

    The rig rename is the commit point.  A small transaction record and report
    backup allow rollback of a failed attempt and recovery of an interrupted
    sibling publication without ever deleting a prior good rig.
    """
    out = _absolute_path(out)
    stage_dir = _absolute_path(stage_dir)
    staged_rig = _absolute_path(staged_rig)
    if out.exists() and not out.is_file():
        raise OSError(f"output path exists and is not a regular file: {out}")
    if report_path is None:
        # The verified rig is staged beside the destination. One rename is atomic.
        os.replace(staged_rig, out)
        remove_stage_dir(stage_dir)
        return
    report_path = _absolute_path(report_path)
    if report_path.exists() and not report_path.is_file():
        raise OSError(f"report path exists and is not a regular file: {report_path}")
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(jsonable(report_payload), indent=2, sort_keys=True,
                             allow_nan=False) + "\n"
    report_bytes_sha = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
    report_existed = report_path.is_file()
    backup_path = None
    backup_sha = None
    if report_existed:
        backup_path = stage_dir / _REPORT_BACKUP_NAME
        shutil.copyfile(report_path, backup_path)
        backup_sha = sha256_file(backup_path)
    rig_existed = out.is_file()
    rig_before = sha256_file(out) if rig_existed else None
    report_temp = stage_dir / "report.tmp"
    report_temp.write_text(report_text, encoding="utf-8")
    with report_temp.open("rb") as handle:
        os.fsync(handle.fileno())
    rig_sha = sha256_file(staged_rig)
    txn_record = {
        "schema": _PUBLICATION_TXN_SCHEMA,
        "out_path": str(out),
        "report_path": str(report_path),
        "stage_dir": str(stage_dir),
        "staged_rig": str(staged_rig),
        "rig_sha256_before": rig_before,
        "rig_sha256_after": rig_sha,
        "rig_existed": bool(rig_existed),
        "report_sha256_after": report_bytes_sha,
        "report_existed": bool(report_existed),
        "report_backup_path": (None if backup_path is None else str(backup_path)),
        "report_backup_sha256": backup_sha,
    }
    txn = txn_path(out)
    (write_json or write_json_atomic)(txn, txn_record)
    report_replaced = False
    try:
        os.replace(report_temp, report_path)
        report_replaced = True
        os.replace(staged_rig, out)
    except Exception as exc:
        # Roll the sidecar back to the prior complete set.  A failed restore
        # must leave the transaction, staging directory and backup in place.
        if report_replaced:
            try:
                if report_existed:
                    if backup_path is None or not backup_path.is_file():
                        raise OSError("prior report backup is missing during rollback")
                    os.replace(backup_path, report_path)
                    if sha256_file(report_path) != backup_sha:
                        raise OSError("restored report digest does not match the prior report")
                elif report_path.is_file() or report_path.is_symlink():
                    report_path.unlink()
            except OSError as rollback_exc:
                raise PublicationRollbackError(
                    "publication failed and the prior report could not be restored; "
                    f"recoverable transaction retained: publication={exc}; "
                    f"rollback={rollback_exc}") from rollback_exc
        txn.unlink(missing_ok=True)
        remove_stage_dir(stage_dir)
        raise
    txn.unlink(missing_ok=True)
    remove_stage_dir(stage_dir)





__all__ = [
    "sha256_file", "jsonable", "write_json_atomic", "txn_path", "remove_stage_dir",
    "publish_pair", "recover_pending_publication",
    "PublicationRecoveryError", "PublicationRollbackError",
]
