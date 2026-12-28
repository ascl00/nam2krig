#!/usr/bin/env python3
"""Generic resumable panel conversion replay harness (Task 93G).

Runs the installed public ``nam2krig`` CLI over a frozen NAM panel, with all
private inputs and outputs supplied as external paths.  The harness contains no
private data or hardcoded research paths.  It verifies NAM bytes by full
SHA-256, skips annotated bass/pedal exclusions from the panel/ledger, serializes
native calls on an advisory lock file, checkpoints each source atomically,
checks a free-space floor before each case, and records rig/report digests,
exit codes, statuses, routes, controls, warnings and refusals.

Example:
    python3 tools/replay_panel.py \
      --panel-csv panel100.csv --ledger-json ledger.json \
      --cli /path/to/venv/bin/nam2krig \
      --di441 /path/to/di441.wav --probe /path/to/probe.wav \
      --nam-core /path/to/render --lock /path/to/slot0.lock \
      --out-dir /path/to/replay --revision 93g
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA = "nam2krig.replay-panel/1"
CHECKPOINT_SCHEMA = "nam2krig.replay-panel-checkpoint/1"
DISK_FLOOR_GIB = 5.0
EXIT_NORMAL_OR_WARNING = 0
EXIT_REFUSED = 2
EXIT_ERROR = 1


def sha_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_json(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(jsonable(obj), sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode("utf-8")
    ).hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return value


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: str | Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(obj), indent=1, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent),
                                    prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as h:
            h.write(text)
            h.flush()
            os.fsync(h.fileno())
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return sha_file(path)


def disk_free_gib(path: str | Path) -> float:
    return shutil.disk_usage(path).free / float(1 << 30)


@contextlib.contextmanager
def advisory_lock(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        t0 = time.perf_counter()
        locked = False
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            locked = True
            yield round(time.perf_counter() - t0, 6)
        finally:
            if locked:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def load_panel(panel_csv: str | Path, ledger_json: str | Path,
               *, verify_hashes: bool = True) -> dict[str, Any]:
    """Join the frozen panel CSV to a ledger JSON by full NAM SHA-256."""
    panel_csv = Path(panel_csv)
    ledger_json = Path(ledger_json)
    with open(panel_csv, newline="", encoding="utf-8") as fh:
        panel_rows = list(csv.DictReader(fh))
    if len({r["nam_sha256"] for r in panel_rows}) != len(panel_rows):
        raise RuntimeError("panel CSV has duplicate full NAM digests")
    ledger_rows = read_json(ledger_json)
    if isinstance(ledger_rows, dict):
        ledger_rows = ledger_rows.get("rows") or []
    by_sha = {r["nam_sha256"]: r for r in ledger_rows}
    rows = []
    for raw in sorted(panel_rows, key=lambda r: int(r.get("panel_index", 0))):
        sha = raw["nam_sha256"]
        lr = by_sha.get(sha)
        if lr is None:
            raise RuntimeError(f"panel hash missing from ledger: {sha}")
        nam_path = Path(lr["nam_path"])
        if verify_hashes:
            if not nam_path.is_file():
                raise RuntimeError(f"NAM source missing: {sha[:12]} {nam_path}")
            got = sha_file(nam_path)
            if got != sha:
                raise RuntimeError(f"NAM bytes hash mismatch for {sha[:12]}: {got}")
        bass = str(raw.get("bass", "")).lower() == "true"
        pedal = bool(lr.get("pedal_excluded"))
        rows.append({
            "panel_index": int(raw.get("panel_index") or 0),
            "nam_sha256": sha,
            "short": raw.get("short") or sha[:8],
            "family": raw.get("family"),
            "bass": bass,
            "pedal_only": pedal,
            "eligible": not bass and not pedal,
            "nam_path": str(nam_path),
        })
    return {"rows": rows, "eligible": [r for r in rows if r["eligible"]],
            "excluded": [r for r in rows if not r["eligible"]]}


def classify_outcome(exit_code: int, report: dict[str, Any] | None,
                     out: Path, report_path: Path) -> tuple[str, str | None]:
    """Return (status_class, invalid_reason) for one public CLI result."""
    if exit_code == EXIT_NORMAL_OR_WARNING:
        if not report or report.get("status") not in ("normal", "warning"):
            return "error", "exit0_invalid_report_status"
        if not out.is_file():
            return "error", "exit0_rig_missing"
        if not report_path.is_file():
            return "error", "exit0_report_missing"
        output = report.get("output") or {}
        result = report.get("result") or {}
        if not output.get("rig_sha256") or output.get("rig_sha256") != result.get("rig_sha256"):
            return "error", "exit0_report_digest_inconsistent"
        if sha_file(out) != output.get("rig_sha256"):
            return "error", "exit0_rig_digest_mismatch"
        if int(output.get("rig_bytes") or -1) != out.stat().st_size:
            return "error", "exit0_rig_bytes_mismatch"
        warnings = report.get("warnings") or []
        if report["status"] == "normal" and warnings:
            return "error", "normal_status_with_warnings"
        if report["status"] == "warning" and not warnings:
            return "error", "warning_status_without_warnings"
        return ("normal" if report["status"] == "normal" else "warned"), None
    if exit_code == EXIT_REFUSED:
        if not report or report.get("status") != "refused":
            return "error", "exit2_missing_or_invalid_refusal_report"
        refusal = report.get("refusal") or {}
        if not refusal.get("code") or not refusal.get("stage"):
            return "error", "exit2_refusal_missing_code_or_stage"
        if out.exists():
            return "error", "exit2_rig_present"
        return "refused", None
    return "error", f"exit{exit_code}"


def request_deps(row: dict[str, Any], args: argparse.Namespace,
                 cli_sha: str) -> dict[str, Any]:
    return {
        "stage": "conversion",
        "revision": args.revision,
        "nam_sha256": row["nam_sha256"],
        "nam_path": row["nam_path"],
        "cli": str(args.cli),
        "cli_sha256": cli_sha,
        "di441_sha256": sha_file(args.di441),
        "probe_sha256": sha_file(args.probe),
        "nam_core_sha256": sha_file(args.nam_core),
        "argv_template": ["--cab", "auto"],
        "rate_hz": 44100,
    }


def read_checkpoint(path: Path, deps: dict[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = read_json(path)
    except Exception:
        return None
    if doc.get("schema") != CHECKPOINT_SCHEMA:
        return None
    if doc.get("deps") != jsonable(deps) or doc.get("deps_sha256") != sha_json(deps):
        return None
    for item in doc.get("outputs") or []:
        p = Path(item["path"])
        if not p.is_file() or sha_file(p) != item["sha256"]:
            return None
    return doc


def make_env(scratch: Path) -> dict[str, str]:
    for name in ("home", "tmp", "mplcache"):
        (scratch / name).mkdir(parents=True, exist_ok=True)
    return {
        "PATH": "/opt/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(scratch / "home"),
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "TMPDIR": str(scratch / "tmp"),
        "MPLCONFIGDIR": str(scratch / "mplcache"),
    }


def run_conversion(row: dict[str, Any], args: argparse.Namespace,
                   out_dir: Path, cli_sha: str, lock_log: Path) -> dict[str, Any]:
    sha = row["nam_sha256"]
    short = row["short"]
    ckpt_dir = out_dir / "checkpoints" / sha
    case_root = out_dir / "cases" / sha
    stage_dir = out_dir / "stages" / sha
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    case_root.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    deps = request_deps(row, args, cli_sha)
    ckpt_path = ckpt_dir / "conversion.json"
    cached = read_checkpoint(ckpt_path, deps)
    if cached is not None and not args.no_resume:
        result = dict(cached["result"])
        result["checkpoint_reused"] = True
        result["origin"] = "checkpoint"
        write_json_atomic(stage_dir / "conversion.json", result)
        return result

    free = disk_free_gib(out_dir)
    if free < args.disk_floor_gib:
        raise RuntimeError(
            f"disk free {free:.3f} GiB below floor {args.disk_floor_gib:.3f} GiB; paused")
    n = 1
    while (case_root / f"a{n:02d}").exists():
        n += 1
    attempt = case_root / f"a{n:02d}"
    attempt.mkdir(parents=True)
    out = attempt / "rig.krig"
    report_path = attempt / "report.json"
    work = attempt / "work"
    stdout_path = attempt / "stdout.txt"
    stderr_path = attempt / "stderr.txt"
    status_path = attempt / "conv_status.json"
    argv = [
        str(args.cli), "--nam", row["nam_path"], "--out", str(out),
        "--json", str(report_path), "--work", str(work), "--cab", "auto",
        "--di", str(args.di441), "--probe", str(args.probe),
        "--nam-core", str(args.nam_core),
    ]
    if args.mode == "verbose":
        argv.append("--verbose")
    scratch = out_dir / "scratch"
    neutral_cwd = args.neutral_cwd or (scratch / "neutral_cwd")
    neutral_cwd.mkdir(parents=True, exist_ok=True)
    env = make_env(scratch)
    log_path = out_dir / "logs" / "replay.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    log(f"[conv] {short} start attempt={attempt.name} argv={' '.join(argv)}")
    with advisory_lock(args.lock) as wait_s:
        t0 = time.perf_counter()
        with open(stdout_path, "w", encoding="utf-8") as so, \
                open(stderr_path, "w", encoding="utf-8") as se:
            proc = subprocess.run(argv, cwd=str(neutral_cwd), env=env,
                                  stdout=so, stderr=se, timeout=args.timeout_s)
        wall_s = time.perf_counter() - t0
    active_s = max(0.0, wall_s - float(wait_s))
    exit_code = int(proc.returncode)
    report = None
    report_error = None
    if report_path.is_file():
        try:
            report = read_json(report_path)
        except Exception as exc:
            report_error = f"invalid_report_json: {exc}"
    status_class, invalid_reason = classify_outcome(exit_code, report, out, report_path)
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "nam_sha256": sha,
        "short": short,
        "attempt_dir": str(attempt),
        "attempt_name": attempt.name,
        "argv": argv,
        "cwd": str(neutral_cwd),
        "env_summary": {"PYTHONPATH": None, "PYTHONNOUSERSITE": "1",
                        "PATH": env["PATH"], "TMPDIR": env["TMPDIR"]},
        "exit_code": exit_code,
        "status_class": status_class,
        "invalid_reason": invalid_reason,
        "report_error": report_error,
        "report_path": str(report_path) if report_path.is_file() else None,
        "report_sha256": sha_file(report_path) if report_path.is_file() else None,
        "rig_path": str(out) if out.is_file() else None,
        "rig_sha256": sha_file(out) if out.is_file() else None,
        "rig_bytes": out.stat().st_size if out.is_file() else None,
        "stdout_path": str(stdout_path),
        "stdout_sha256": sha_file(stdout_path),
        "stderr_path": str(stderr_path),
        "stderr_sha256": sha_file(stderr_path),
        "wall_s": round(wall_s, 4),
        "lock_wait_s": round(float(wait_s), 6),
        "active_s": round(active_s, 4),
        "checkpoint_reused": False,
        "origin": "fresh",
    }
    if report is not None:
        result["report_status"] = report.get("status")
        result["warnings"] = [w.get("code") for w in (report.get("warnings") or [])]
        result["warning_count"] = len(report.get("warnings") or [])
        res = report.get("result") or {}
        result["route"] = res.get("route") or report.get("route_name")
        result["effective_gain"] = res.get("effective_gain")
        result["requested_controls"] = res.get("requested_controls")
        result["applied_controls"] = res.get("applied_controls")
        if report.get("status") == "refused":
            ref = report.get("refusal") or {}
            result["refusal"] = {k: ref.get(k) for k in
                                 ("code", "stage", "category", "reason", "cause")}
        elif report.get("status") == "error":
            err = report.get("error") or {}
            result["error"] = {k: err.get(k) for k in ("code", "stage", "reason", "cause")}
    if status_class in ("normal", "warned") and report is not None and work.exists():
        shutil.rmtree(work, ignore_errors=True)
    write_json_atomic(status_path, result)
    outputs = [{"path": str(p), "sha256": sha_file(p), "bytes": p.stat().st_size}
               for p in (status_path, stdout_path, stderr_path, report_path, out)
               if p.is_file()]
    write_json_atomic(ckpt_path, {
        "schema": CHECKPOINT_SCHEMA, "deps": jsonable(deps),
        "deps_sha256": sha_json(deps), "outputs": outputs,
        "result": result, "saved_unix": time.time(),
    })
    write_json_atomic(stage_dir / "conversion.json", result)
    with open(lock_log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "short": short,
                             "lock_wait_s": round(float(wait_s), 6)}) + "\n")
    log(f"[conv] {short} done exit={exit_code} class={status_class} "
        f"route={result.get('route')} E={result.get('effective_gain')} "
        f"wall={wall_s:.2f}s rig={result.get('rig_sha256')}")
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel-csv", type=Path, required=True)
    ap.add_argument("--ledger-json", type=Path, required=True)
    ap.add_argument("--cli", type=Path, required=True,
                    help="installed public CLI executable (e.g. venv/bin/nam2krig)")
    ap.add_argument("--di441", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--nam-core", type=Path, required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--revision", default="replay")
    ap.add_argument("--mode", choices=["default", "verbose"], default="default")
    ap.add_argument("--shorts", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout-s", type=int, default=3600)
    ap.add_argument("--disk-floor-gib", type=float, default=DISK_FLOOR_GIB)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--neutral-cwd", type=Path, default=None,
                    help="neutral working directory outside the source tree "
                         "(default: <out-dir>/scratch/neutral_cwd)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = load_panel(args.panel_csv, args.ledger_json, verify_hashes=True)
    ordered = panel["eligible"]
    if args.shorts:
        wanted = set(args.shorts)
        ordered = [r for r in ordered if r["short"] in wanted]
    if args.limit is not None:
        ordered = ordered[:args.limit]
    cli_sha = sha_file(args.cli)
    lock_log = args.out_dir / "logs" / "lock_events.jsonl"
    written = []
    failures = []
    try:
        for i, row in enumerate(ordered):
            progress = {
                "schema": SCHEMA, "revision": args.revision,
                "status": "running", "done": i, "total": len(ordered),
                "current": row["short"], "updated_unix": time.time(),
                "free_space_gib": round(disk_free_gib(args.out_dir), 3),
            }
            write_json_atomic(args.out_dir / "progress.json", progress)
            result = run_conversion(row, args, args.out_dir, cli_sha, lock_log)
            written.append(result)
            if result["status_class"] == "error":
                failures.append({"short": row["short"], "error": result.get("invalid_reason")})
    except Exception as exc:
        failures.append({"fatal": repr(exc)})
        write_json_atomic(args.out_dir / "summary.json", {
            "schema": SCHEMA, "revision": args.revision, "status": "error",
            "cli": str(args.cli), "cli_sha256": cli_sha,
            "eligible_total": len(panel["eligible"]), "excluded_total": len(panel["excluded"]),
            "completed": len(written), "failures": failures,
            "results": written, "finished_unix": time.time(),
        })
        raise
    summary = {
        "schema": SCHEMA,
        "revision": args.revision,
        "status": "completed" if not failures else "completed_with_failures",
        "cli": str(args.cli),
        "cli_sha256": cli_sha,
        "eligible_total": len(panel["eligible"]),
        "excluded_total": len(panel["excluded"]),
        "excluded": [{"short": r["short"], "nam_sha256": r["nam_sha256"],
                      "bass": r["bass"], "pedal_only": r["pedal_only"]}
                     for r in panel["excluded"]],
        "completed": len(written),
        "failures": failures,
        "results": written,
        "finished_unix": time.time(),
    }
    write_json_atomic(args.out_dir / "summary.json", summary)
    write_json_atomic(args.out_dir / "progress.json", {
        "schema": SCHEMA, "revision": args.revision,
        "status": summary["status"], "done": len(written), "total": len(ordered),
        "current": None, "updated_unix": time.time(),
        "free_space_gib": round(disk_free_gib(args.out_dir), 3),
    })
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
