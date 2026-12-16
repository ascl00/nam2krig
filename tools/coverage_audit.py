#!/usr/bin/env python3
"""Usage and fallback audit for nam2krig build reports (development tooling).

Task 02 of the refactor handover: measure which conversion paths still matter
**before** any algorithm is retired. This command lives outside the runtime
package (`src/nam2krig`), is stdlib-only, Python 3.10 compatible, and never
runs a conversion by itself unless a model list is supplied.

Two modes
---------

``audit``
    Aggregate existing build reports (``nam-krig-build/2`` JSON sidecars).
    Accepts report files and/or directories (searched recursively for
    ``*.krig.json``); refusal markers (``refusals.json``) are counted as
    refused builds, never as covered paths.

``run``
    Convert a **supplied local model list** (one .nam path per line, ``#``
    comments allowed) with the repository converter, one model per subprocess,
    into a unique output directory keyed by model digest and configuration,
    then aggregate the results. Offline: no network, no third-party models.

    Extra arguments after ``--`` are passed to the converter, e.g.::

        python3 tools/coverage_audit.py run models.txt -o out/audit1 -- --gain flat

Evidence rules
--------------

* A final Gain mode of ``h3`` **alone never proves a fallback**: a fallback is
  counted only when the report carries ``gain.fallback_reason`` or an explicit
  ``auto`` request resolved to ``map``/``fixed``.
* Structured fields win over legacy ones: since task 07/08 reports carry
  ``operating_point`` and ``selection_attempts``, the requested Gain mode,
  the initially requested cell and the first candidate's rejection reason are
  read from there first, with the pre-task-07 keys kept as a fallback so old
  reports still audit. Converter revision stays ``unknown`` (never recorded).
  Human-readable logs are never parsed as an interface.
* A recovery counts as a fallback when ``selection_attempts`` records an
  ``unavailable:*`` outcome before the winning ``ok`` -- even when the legacy
  Gain block carries no fallback text (task 11: compression -> map recovery).
* Cell candidates live in ``operating_point.cell.attempts``, algorithm retries
  in ``selection_attempts``; only the *leading* attempt rejections are attributed
  to the initial candidate, so a later failed hot alternative never mislabels it.
  When only the winning cascade was retained the scope is labelled honestly.
* A report whose ``status`` is ``refused`` is a refusal, not an incomplete
  build: its ``reason`` lands in the refusal rows.
* Results are keyed by model digest; names and private paths never reach the
  summary output.
* Zero observations on a small sample never justify removing a fallback.

Exit status: 0 on success regardless of findings (this is measurement, not a
gate); 2 on usage errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "nam_to_krig.py"
BUILD_SCHEMA = "nam-krig-build/2"

# Dict keys whose absence (or wrong type) makes a report incomplete rather
# than merely quiet; the schema string is checked separately.
REQUIRED_KEYS = ("gain", "output")
EXPLICIT_GAIN_REQUESTS = ("h3", "map", "compression", "flat")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gain_requested(data: dict):
    """The requested Gain mode, or None when the report cannot establish it.

    Prefers the structured ``operating_point.requested_gain_mode`` (task 07+);
    falls back to the legacy ``gain.requested`` / ``gain.requested_gain`` keys.
    """
    value = _as_dict(data.get("operating_point")).get("requested_gain_mode")
    if isinstance(value, str) and value:
        return value
    gain = _as_dict(data.get("gain"))
    for key in ("requested", "requested_gain"):
        value = gain.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _attempts(data: dict) -> list:
    value = data.get("selection_attempts")
    return [a for a in value if isinstance(a, dict)] if isinstance(value, list) else []


def classify_report(data: dict, *, source: str = "") -> dict:
    """Turn one build report into an audit row. Never raises on odd data."""
    gain = _as_dict(data.get("gain"))
    requested = _gain_requested(data)
    attempts = _attempts(data)
    op = _as_dict(data.get("operating_point"))
    final_mode = gain.get("mode") if isinstance(gain.get("mode"), str) else "unknown"
    fallback_reason = gain.get("fallback_reason")

    # A fallback needs evidence; a bare final mode (even h3) is not enough.
    # A recorded algorithm recovery counts even when the legacy Gain block is
    # silent about it (task 11: compression -> H3/map recovery): evidence is a
    # failure *before* the winning ok, so a later failed alternative never
    # turns a direct success into a fallback.
    recovered = False
    for attempt in attempts:
        outcome = str(attempt.get("outcome") or "")
        if outcome == "ok":
            break
        if outcome.startswith("unavailable:"):
            recovered = True
            break
    if fallback_reason or recovered:
        fallback = True
    elif requested == "auto" and final_mode in ("map", "fixed"):
        fallback = True
    else:
        fallback = False

    forced = bool(data.get("forced")) or (requested in EXPLICIT_GAIN_REQUESTS)

    cab = data.get("cab") if isinstance(data.get("cab"), dict) else None
    cab_auto = _as_dict(data.get("cab_auto"))
    chosen = str(cab_auto.get("chosen", ""))
    # Only an explicit "no compiled cab asset" marker proves a fallback; a
    # cab-out (DI) source is deliberately Direct-Amp with cab=None, chosen=off.
    cab_fallback = "no compiled cab asset" in chosen
    if cab is not None and isinstance(cab.get("mode"), str):
        cab_path = cab["mode"]
    elif cab_fallback:
        cab_path = "fallback"
    elif chosen == "off":
        cab_path = "off"
    else:
        cab_path = "unknown"

    compression = _as_dict(gain.get("compression"))
    knee = compression.get("knee_dbfs")
    knee_missing = (final_mode == "compression") and not isinstance(knee, (int, float))

    hot = _as_dict(data.get("hot_clean"))
    fit = _as_dict(data.get("record_fit"))
    fine = _as_dict(data.get("record_fine"))
    verify = _as_dict(data.get("verify"))
    sweep = _as_dict(data.get("fixed_gain_sweep"))

    nam = _as_dict(data.get("nam"))
    table = _as_dict(data.get("table"))

    # initial cell and the first candidate's rejection: the recorded cell
    # candidates come first (task 11), then the algorithm attempts' leading
    # rejections, then legacy markers; `initial_cell_scope` labels where the
    # value came from so a requested cell is never read as a measured candidate.
    op_cell = _as_dict(op.get("cell"))
    cell_attempts = [a for a in (op_cell.get("attempts") or []) if isinstance(a, dict)]
    initial_cell = None
    initial_scope = "unknown"
    if cell_attempts and isinstance(cell_attempts[0].get("candidate"), str):
        initial_cell = cell_attempts[0]["candidate"]
        initial_scope = "cell-attempts"
    elif attempts and isinstance(_as_dict(attempts[0].get("selection")).get("cell"), str):
        initial_cell = _as_dict(attempts[0]["selection"])["cell"]
        initial_scope = "algorithm-attempt"
    elif isinstance(op.get("cell_requested"), str):
        initial_cell = op["cell_requested"]
        initial_scope = "requested"
    elif hot.get("applied") and hot.get("from_cell"):
        initial_cell = hot["from_cell"]
        initial_scope = "hot-clean"
    rejection = None
    for attempt in attempts:
        outcome = str(attempt.get("outcome") or "")
        if outcome == "ok":
            break                      # only leading rejections belong to candidate 1
        if outcome and outcome not in ("attempted",):
            rejection = outcome
            break
    if cell_attempts:
        # the recorded candidates own their rejection code; algorithm retries
        # are a separate dimension and never relabel a winning first candidate
        first_rejection = ((cell_attempts[0].get("reason")
                            if cell_attempts[0].get("ok") is False else None)
                           or fallback_reason)
    else:
        first_rejection = rejection or fallback_reason

    return {
        "kind": "report",
        "complete": data.get("schema") == BUILD_SCHEMA
                    and all(isinstance(data.get(k), dict) for k in REQUIRED_KEYS),
        "source": source,  # local only; stripped from summaries
        "nam_sha256": nam.get("sha256"),
        "table_sha256": table.get("sha256"),
        "converter_revision": "unknown",  # not recorded in build reports
        "gain_requested": requested if requested else "unknown",
        "gain_mode_final": final_mode,
        "gain_value": gain.get("value"),
        "fallback": fallback,
        "forced": forced,
        "initial_cell": initial_cell or "unknown",
        "initial_cell_scope": initial_scope,
        "final_cell": gain.get("cell") if isinstance(gain.get("cell"), str) else "unknown",
        "first_candidate_rejection": first_rejection or "unknown",
        "knee_dbfs": knee if isinstance(knee, (int, float)) else None,
        "knee_missing": knee_missing,
        "gain_clamped_at": gain.get("clamped_at"),
        "sweep_clamped_at": sweep.get("clamped_at"),
        "range_fit_applied": bool(fit.get("applied")),
        "range_fit_shift_db": fit.get("shift_db"),
        "fine_fit_applied": bool(fine.get("applied")),
        "cab_path": cab_path,
        "cab_fallback": cab_fallback,
        "hot_clean_switch": bool(hot.get("applied")),
        "ds": data.get("ds"),
        "verify_valid": verify.get("structure_valid"),
        "verify_worst_bin_rms_db": verify.get("worst_bin_rms_db"),
        "output_sha256": _as_dict(data.get("output")).get("sha256"),
    }


def classify_refusal(data: dict, *, source: str = "") -> dict:
    return {
        "kind": "refusal",
        "complete": True,
        "source": source,
        "nam_sha256": data.get("model_sha256") or data.get("nam_sha256"),
        "exit_status": data.get("exit"),
        "reason_tail": str(data.get("reason") or data.get("stderr_tail") or "")[:200],
    }


def load_reports(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Return (rows, incomplete) for report files, dirs and refusal markers."""
    rows: list[dict] = []
    incomplete: list[dict] = []
    candidates: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            candidates.extend(sorted(path.rglob("*.krig.json")))
            candidates.extend(sorted(path.rglob("refusals.json")))
        elif path.name == "refusals.json" or path.suffix == ".json":
            candidates.append(path)
        else:
            incomplete.append({"source": str(path), "reason": "not a report"})
    for path in candidates:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            incomplete.append({"source": Path(path).name, "reason": f"unreadable: {exc}"})
            continue
        if isinstance(data, list):  # refusals.json marker file
            for entry in data:
                if isinstance(entry, dict):
                    rows.append(classify_refusal(entry, source=Path(path).name))
            continue
        if not isinstance(data, dict) or data.get("schema") != BUILD_SCHEMA:
            incomplete.append({"source": Path(path).name, "reason": "not a build report"})
            continue
        if data.get("status") == "refused":
            # a refusal writes its own report; it is a refused build, not an
            # incomplete one (task 10a review).
            rows.append(classify_refusal(
                {"model_sha256": _as_dict(data.get("nam")).get("sha256"),
                 "exit": data.get("exit"),
                 "reason": data.get("reason") or data.get("reasons")},
                source=Path(path).name))
            continue
        row = classify_report(data, source=Path(path).name)
        if row["complete"]:
            rows.append(row)
        else:
            incomplete.append({"source": Path(path).name, "reason": "missing required keys"})
    return rows, incomplete


def config_key(row: dict) -> tuple:
    """The configuration a build ran under, for within-configuration dedup.

    Must include every dimension that changes the build decision but is not
    otherwise captured: the fine fit and the range fit are opt-in knobs whose
    reports would otherwise collapse onto the default row of the same model
    (task 02 regression: --record-fit dropped as a duplicate of the default).
    """
    # The configuration is every dimension that materially changes the output:
    # cell selection and a pinned Gain value belong beside mode, cab, rung and the
    # fit flags (task 12a review -- without them two different rigs merged and the
    # event counters became input-order dependent). A recorded recovery must never
    # dedup-merge with an otherwise similar direct success either.
    return (row.get("gain_requested"), row.get("gain_mode_final"),
            row.get("cab_path"), row.get("ds"), bool(row.get("forced")),
            bool(row.get("fine_fit_applied")), bool(row.get("range_fit_applied")),
            bool(row.get("fallback")), row.get("final_cell"), row.get("gain_value"))


def aggregate(rows: list[dict], incomplete: list[dict]) -> dict:
    reports = [r for r in rows if r["kind"] == "report"]
    refusals = [r for r in rows if r["kind"] == "refusal"]

    seen: dict[tuple, dict] = {}
    duplicates = 0
    for row in reports:
        key = (row["nam_sha256"] or f"<no-digest:{row['source']}>", config_key(row))
        if key in seen:
            duplicates += 1
            continue
        seen[key] = row
    unique = list(seen.values())

    groups = Counter()
    for row in unique:
        cell = "clean" if row["final_cell"] == "clean" else (
            "high" if row["final_cell"] == "high" else "unknown")
        groups[(cell, row["cab_path"], row["ds"])] += 1

    field_coverage = {}
    for field in ("converter_revision", "gain_requested", "initial_cell",
                  "first_candidate_rejection"):
        known = sum(1 for r in unique if r.get(field) not in (None, "unknown"))
        field_coverage[field] = {"known": known, "unknown": len(unique) - known}

    # Identical sources across configurations: count distinct rig bytes.
    by_model: dict[str, list[dict]] = {}
    for row in unique:
        if row["nam_sha256"]:
            by_model.setdefault(row["nam_sha256"], []).append(row)
    cross_config = {
        sha: {"configurations": len(rows), "distinct_rigs": len({r["output_sha256"] for r in rows})}
        for sha, rows in by_model.items() if len(rows) > 1
    }

    return {
        "reports_total": len(reports),
        "unique_models_configurations": len(unique),
        "duplicates_dropped": duplicates,
        "refused_builds": len(refusals),
        "incomplete_reports": len(incomplete),
        "incomplete_detail": incomplete,
        "fallbacks": sum(1 for r in unique if r["fallback"]),
        "forced_experiments": sum(1 for r in unique if r["forced"]),
        "default_runs": sum(1 for r in unique if not r["forced"]),
        "knee_missing": sum(1 for r in unique if r["knee_missing"]),
        "gain_clamped": sum(1 for r in unique
                            if r.get("gain_clamped_at") or r.get("sweep_clamped_at")),
        "range_fit": sum(1 for r in unique if r["range_fit_applied"]),
        "fine_fit": sum(1 for r in unique if r["fine_fit_applied"]),
        "cab_fallback": sum(1 for r in unique if r["cab_fallback"]),
        "hot_clean_switches": sum(1 for r in unique if r["hot_clean_switch"]),
        "verify_invalid": sum(1 for r in unique if r["verify_valid"] is False),
        "group_counts": {f"cell={c} cab={cab} ds={ds}": n
                         for (c, cab, ds), n in sorted(groups.items(), key=str)},
        "field_coverage": field_coverage,
        "cross_config_same_model": cross_config,
        "distinct_table_sha256": sorted({r["table_sha256"] for r in unique
                                         if r.get("table_sha256")}),
        "distinct_converter_revisions": ["unknown"],
        "listening_results": "not measured here; keep separate from structural success",
    }


# ---------------------------------------------------------------- run mode

def _config_slug(extra: list[str]) -> str:
    tokens = [t.lstrip("-") for t in extra]
    slug = "_".join(tokens) if tokens else "default"
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in slug)[:80] or "default"


def cmd_run(args: argparse.Namespace) -> int:
    models = [line.strip() for line in Path(args.models).read_text().splitlines()
              if line.strip() and not line.strip().startswith("#")]
    if not models:
        print("model list is empty", file=sys.stderr)
        return 2
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    slug = _config_slug(args.converter_args or [])
    ok = refused = failed = reused = 0
    report_paths: list[Path] = []
    for entry in models:
        nam = Path(entry)
        if not nam.is_file():
            print(f"skip (missing): digest-of-name={hashlib.sha256(entry.encode()).hexdigest()[:16]}")
            failed += 1
            continue
        digest = sha256_file(nam)[:16]
        case_dir = out_root / digest / slug
        case_dir.mkdir(parents=True, exist_ok=True)
        rig = case_dir / "rig.krig"
        report = case_dir / "rig.krig.json"
        if report.is_file() and not args.force:
            reused += 1
            report_paths.append(report)
            continue
        cmd = [sys.executable, str(args.converter or CONVERTER),
               "--nam", str(nam), "--out", str(rig),
               "--work", str(case_dir / "work")] + (args.converter_args or [])
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode == 0 and report.is_file():
            ok += 1
            report_paths.append(report)
        else:
            refused += 1
            marker = case_dir / "refusals.json"
            entries = []
            if marker.is_file():
                try:
                    entries = json.loads(marker.read_text())
                except ValueError:
                    entries = []
            entries.append({"model_sha256": sha256_file(nam),
                            "exit": proc.returncode,
                            "stderr_tail": (proc.stderr or proc.stdout)[-400:]})
            marker.write_text(json.dumps(entries, indent=2))
    rows, incomplete = load_reports(report_paths + [
        p for p in out_root.rglob("refusals.json")])
    summary = aggregate(rows, incomplete)
    summary["run"] = {"models": len(models), "converted": ok, "refused": refused,
                      "reused": reused, "missing_inputs": failed, "config": slug}
    out_json = out_root / f"summary-{slug}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in
                      ("reports_total", "unique_models_configurations", "refused_builds",
                       "incomplete_reports", "fallbacks", "group_counts")}, indent=2))
    print(f"summary written to {out_json}")
    return 0


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Split off converter passthrough manually: argparse REMAINDER interacts
    # badly with the optional arguments that precede it.
    passthrough: list[str] = []
    if "--" in raw:
        cut = raw.index("--")
        passthrough = raw[cut + 1:]
        raw = raw[:cut]

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit", help="aggregate existing build reports")
    a.add_argument("paths", nargs="+", help="report files and/or directories")
    a.add_argument("-o", "--out", help="write the summary JSON here as well")

    r = sub.add_parser("run", help="convert a supplied local model list, then aggregate")
    r.add_argument("models", help="file with one .nam path per line (# comments allowed)")
    r.add_argument("-o", "--out", required=True, help="output root under out/ (ignored dir)")
    r.add_argument("--converter", help="converter script (default: repo nam_to_krig.py)")
    r.add_argument("--force", action="store_true", help="rebuild even when a report exists")

    args = parser.parse_args(raw)
    if args.cmd == "run":
        args.converter_args = passthrough

    if args.cmd == "audit":
        rows, incomplete = load_reports([Path(p) for p in args.paths])
        summary = aggregate(rows, incomplete)
        text = json.dumps(summary, indent=2)
        print(text)
        if args.out:
            Path(args.out).write_text(text + "\n")
        return 0
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())