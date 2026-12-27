#!/usr/bin/env python3
"""Private Task 93E CLI adapter for the single-cell integration path.

The default ``nam_to_krig.py`` CLI and ``nam2krig.converter`` pipeline remain
untouched.  This module is the package-installable adapter used by the private
integration tests and offline verification: it parses the same request options,
calls :func:`nam2krig.single_cell_pipeline.convert`, prints ordered warnings to
stderr even without ``--verbose``, prints the verbose view from the same trace,
writes the versioned JSON report and maps normal/warning to 0, refused to 2 and
I/O errors to 1.

Programmer errors are never caught or converted into warnings.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO

from .request import (
    DEFAULT_DI,
    DEFAULT_PROBE,
    SHIPPED_TABLE,
    Request,
)
from .single_cell_pipeline import (
    BuildResult,
    PipelineServices,
    convert,
)
from . import calibration
from . import krig_meta as km

DEFAULT_DS = 8192
DRIVE_FLAT = calibration.DRIVE_FLAT
DEFAULT_CAB_ASSET = calibration.DEFAULT_CAB_ASSET
DS_LADDER = (16383, 14336, 12288, 10240, 8192)
CAB_MODES = ("off", "on", "flat")


def default_table_path() -> Path:
    """Packaged table when installed, else the checkout ``char/table.json``."""
    packaged = Path(__file__).resolve().parent / "drive_data" / "table.json"
    if packaged.is_file():
        return packaged
    return Path(SHIPPED_TABLE)


def build_parser() -> argparse.ArgumentParser:
    """The same option surface as the root CLI, parsed into the frozen Request."""
    ap = argparse.ArgumentParser(
        prog="nam2krig-single-cell",
        description="Private single-cell conversion: raw NAM to verified rig "
                    "(warnings publish; refusals publish no new rig).",
        formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("--nam", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--di", type=Path, default=DEFAULT_DI)
    ap.add_argument("--instrument", choices=tuple(km.INSTRUMENTS))
    ap.add_argument("--cab", choices=("auto",) + CAB_MODES, default="auto")
    ap.add_argument("--cab-preset", type=Path, default=None)
    ap.add_argument("--dense-drive", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--drive-correction", action="store_true")
    ap.add_argument("--single-cell", action="store_true",
                    help="Accepted for compatibility; this private entry is always the "
                         "single-cell path (the default CLI/converter is unchanged).")
    ap.add_argument("--volume-db", type=float, default=0.0)
    ap.add_argument("--gate", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--nam-core", type=Path, default=None)
    ap.add_argument("--asset-root", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--cell", choices=("high", "clean", "auto"), default="auto")
    ap.add_argument("--ds", type=int, default=DEFAULT_DS)
    ap.add_argument("--fixed-gain", type=int, default=None, metavar="N")
    ap.add_argument("--strict-record", action="store_true")
    ap.add_argument("--strict-envelope", action="store_true")
    ap.add_argument("--strict-rail", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-metadata", action="store_true")
    ap.add_argument("--gain", choices=("auto", "h3", "map", "compression", "flat"),
                    default="auto")
    ap.add_argument("--hot-clean", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--hot-clean-cut", type=float, default=0.7)
    ap.add_argument("--h3-offset-db", type=float, default=0.0)
    ap.add_argument("--clean-ds", type=int, default=None)
    ap.add_argument("--drive", default=DRIVE_FLAT)
    ap.add_argument("--record-json", type=Path, default=None)
    ap.add_argument("--record-eq-json", type=Path, default=None)
    ap.add_argument("--record-fit", action="store_true")
    ap.add_argument("--fit-record", action="store_true")
    ap.add_argument("--table", type=Path, default=default_table_path())
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--rate", type=int, default=44100)
    ap.add_argument("--container", type=Path, default=None)
    return ap


def parse_request(argv: list[str] | None = None) -> Request:
    ns = build_parser().parse_args(argv)
    if ns.fit_record:
        print("WARNING: --fit-record is deprecated and does nothing (range fitting is not "
              "part of the single-cell path).", file=sys.stderr)
    return Request(
        nam=ns.nam, di=ns.di, probe=ns.probe, table=ns.table,
        container=ns.container, cab_preset=ns.cab_preset,
        record_json=ns.record_json, record_eq_json=ns.record_eq_json,
        out=ns.out, report_json=ns.json, work=ns.work,
        nam_core=ns.nam_core, asset_root=ns.asset_root,
        rate=ns.rate, ds=ns.ds, cab=ns.cab, drive=ns.drive, cell=ns.cell,
        drive_correction=ns.drive_correction, dense_drive=ns.dense_drive,
        single_cell=False,
        gain=ns.gain, fixed_gain=ns.fixed_gain, h3_offset_db=ns.h3_offset_db,
        volume_db=ns.volume_db, gate=ns.gate, clean_ds=ns.clean_ds,
        hot_clean=ns.hot_clean, hot_clean_cut=ns.hot_clean_cut, record_fit=ns.record_fit,
        fit_record=ns.fit_record, force=ns.force,
        strict_record=ns.strict_record, strict_envelope=ns.strict_envelope,
        strict_rail=ns.strict_rail, verbose=ns.verbose,
        instrument=ns.instrument, no_metadata=ns.no_metadata,
    )


def _exact_text(value: Any) -> str:
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_exact_text(v) for v in value) + "]"
    if isinstance(value, Mapping):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _compact_bins(bins: Any) -> str:
    ordered = sorted({int(k) for k in (bins or [])})
    if not ordered:
        return ""
    runs: list[str] = []
    start = prev = ordered[0]
    for k in ordered[1:]:
        if k == prev + 1:
            prev = k
            continue
        runs.append(str(start) if start == prev else f"{start}..{prev}")
        start = prev = k
    runs.append(str(start) if start == prev else f"{start}..{prev}")
    return ",".join(runs)


def _exact_sequence(values: Any) -> str:
    items = list(values or [])
    if len(items) > 8 and all(item == items[0] for item in items):
        return f"[{_exact_text(items[0])} x {len(items)}]"
    return "[" + ", ".join(_exact_text(v) for v in items) + "]"


def _event_extras(warning: Mapping[str, Any]) -> list[str]:
    extras: list[str] = []
    bins = warning.get("observed_bins") or []
    if bins:
        extras.append("bins=" + _compact_bins(bins))
    inferred = warning.get("inferred_bins") or []
    if inferred:
        extras.append("inferred_bins=" + _compact_bins(inferred))
    measured = warning.get("measured_bins") or []
    if measured:
        extras.append("measured_bins=" + _compact_bins(measured))
    value = warning.get("observed_value")
    if value is not None:
        unit = warning.get("observed_unit") or ""
        extras.append(f"observed={_exact_text(value)}{unit}")
    bin_values = warning.get("observed_bin_values") or []
    if bin_values:
        extras.append("observed_bin_values=" + _exact_sequence(bin_values))
    applicable = warning.get("applicable_range")
    if isinstance(applicable, Mapping):
        low = applicable.get("low")
        high = applicable.get("high")
        unit = applicable.get("unit") or ""
        range_bits = []
        if applicable.get("description"):
            range_bits.append(str(applicable.get("description")))
        if low is not None or high is not None:
            range_bits.append(f"low={low!r} high={high!r}")
        if unit:
            range_bits.append(f"unit={unit}")
        if range_bits:
            extras.append("applicable_range=(" + "; ".join(range_bits) + ")")
    details = warning.get("details") or []
    if isinstance(details, Mapping):
        detail_map = {str(k): details[k] for k in sorted(details)}
    else:
        detail_map = {}
        for pair in details:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                detail_map[str(pair[0])] = pair[1]
    if detail_map:
        extras.append("details=" + json.dumps(
            detail_map, sort_keys=True, separators=(",", ":"), default=str))
    return extras


def format_warning(warning: Mapping[str, Any]) -> str:
    """Preserved raw-event formatter (kept for external callers)."""
    stage = warning.get("stage", "outcome")
    code = warning.get("code", "warning")
    consequence = warning.get("consequence") or code
    extras = _event_extras(warning)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return f"WARNING [{stage}/{code}]: {consequence}{suffix}"


def format_actionable_warning(item: Any) -> str:
    """One concise user-facing warning per distinct issue."""
    return f"WARNING [{item.issue}]: {item.message}"


def format_diagnostic_event(diagnostic: Any, warning: Mapping[str, Any]) -> str:
    consequence = warning.get("consequence") or diagnostic.message
    extras = _event_extras(warning)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return (
        f"DIAGNOSTIC [{diagnostic.category}] "
        f"[{diagnostic.stage}/{diagnostic.code}]: {consequence}{suffix}"
    )


def format_cause_event(event: Mapping[str, Any]) -> str:
    code = event.get("code", "warning")
    stage = event.get("stage", "outcome")
    consequence = event.get("consequence") or code
    extras = _event_extras(event)
    suffix = f" ({'; '.join(extras)})" if extras else ""
    return f"cause [{stage}/{code}]: {consequence}{suffix}"


def _print_verbose(result: BuildResult, classification: Any, *, stream: TextIO) -> None:
    trace = result.trace
    print("decision trace (--verbose):", file=stream)
    print(f"  schema: {trace.get('schema')} v{trace.get('schema_version')}", file=stream)
    print(
        f"  result: legacy_status={result.status} exit={result.exit_code} "
        f"warnings={classification.warning_count} "
        f"diagnostics={classification.diagnostic_count}",
        file=stream,
    )
    identities = trace.get("identities") or {}
    if identities:
        print(f"  model: {identities.get('nam_name')} sha256={identities.get('nam_sha256')}",
              file=stream)
        print(f"  identities: di={identities.get('di_sha256')} "
              f"probe={identities.get('probe_sha256')} "
              f"renderer={identities.get('renderer_sha256')}", file=stream)
    route = trace.get("route")
    if isinstance(route, dict):
        decision = route.get("decision") or {}
        print(f"  route: {decision.get('route')} requested={decision.get('requested')} "
              f"codes={decision.get('codes')}", file=stream)
    elif isinstance(route, str):
        print(f"  route: {route}", file=stream)
    op = trace.get("operating_point") or {}
    decision = op.get("decision") if isinstance(op, dict) else None
    if isinstance(decision, dict):
        print(f"  operating point: E={decision.get('E')} "
              f"written_gain={decision.get('written_gain')} ds={decision.get('ds')} "
              f"definition={decision.get('definition')} tier={decision.get('tier')}",
              file=stream)
        print(f"  selection support: valid={decision.get('valid_bins')} "
              f"refused/partial={decision.get('invalid_bins')}", file=stream)
    measurement = trace.get("measurement") or {}
    if isinstance(measurement, dict) and measurement:
        print(f"  measurement protocol: {measurement.get('protocol_digest')} "
              f"observed_bins={measurement.get('valid_bins')} "
              f"unmeasured_bins={measurement.get('unmeasured_bins')}", file=stream)
        print(f"  measurement retry: attempted={measurement.get('retry_attempted')} "
              f"applied={measurement.get('retry_applied')}", file=stream)
        print(f"  target spectrum sha256: {measurement.get('target_spectrum_sha256')}",
              file=stream)
        print(f"  hf ratio: {measurement.get('hf_ratio_db')} "
              f"reason={measurement.get('hf_reason')}", file=stream)
    drive = trace.get("drive") or {}
    if isinstance(drive, dict) and drive:
        print(f"  drive measured_bins={drive.get('measured_bins')} "
              f"inferred_bins={drive.get('inferred_bins')} methods={drive.get('bin_methods')}",
              file=stream)
        print(f"  drive requested_sha256={drive.get('requested_sha256')} "
              f"decoded_sha256={drive.get('decoded_sha256')} "
              f"block_sha256={drive.get('block_sha256')}", file=stream)
    prediction = trace.get("prediction") or {}
    if isinstance(prediction, dict) and prediction:
        prediction_result = prediction.get("result") or {}
        residual_max = (prediction_result.get("residual_max_abs_db")
                        if isinstance(prediction_result, dict) else None)
        residual_rms = (prediction_result.get("residual_rms_db")
                        if isinstance(prediction_result, dict) else None)
        residual_worst = (prediction_result.get("residual_worst_bin")
                          if isinstance(prediction_result, dict) else None)
        print(f"  prediction evaluation_kind={prediction.get('evaluation_kind')} "
              f"unvalidated_for_f={prediction.get('unvalidated_for_f')} "
              f"regions={prediction.get('unvalidated_regions')}", file=stream)
        # Keep exact residual evidence in verbose even when no residual warning
        # event was emitted.
        print(f"  prediction residual_max_abs_db={_exact_text(residual_max)} "
              f"residual_rms_db={_exact_text(residual_rms)} "
              f"residual_worst_bin={_exact_text(residual_worst)}", file=stream)
    result_section = trace.get("result") or {}
    if isinstance(result_section, dict) and result_section:
        print(f"  result: route={result_section.get('route')} "
              f"E={result_section.get('effective_gain')} "
              f"rig_sha256={result_section.get('rig_sha256')}", file=stream)
        print(f"  requested_controls={json.dumps(result_section.get('requested_controls'), sort_keys=True)}",
              file=stream)
        print(f"  applied_controls={json.dumps(result_section.get('applied_controls'), sort_keys=True)}",
              file=stream)

    # Every original warning event is exposed exactly once: diagnostics as
    # diagnostics, actionable events as causes of the concise warnings printed
    # once on stderr.  Never repeat the concise warning lines in stdout.
    print(f"  actionable warning causes ({classification.warning_count}):", file=stream)
    if not classification.actionable:
        print("    none", file=stream)
    for item in classification.actionable:
        print(
            f"    warning [{item.issue}] codes={list(item.codes)} "
            f"event_indices={list(item.event_indices)}",
            file=stream,
        )
        for index in item.event_indices:
            event = classification.events[index].event
            print("      " + format_cause_event(event), file=stream)
    print(f"  diagnostics ({classification.diagnostic_count}):", file=stream)
    if not classification.diagnostics:
        print("    none", file=stream)
    for diagnostic in classification.diagnostics:
        event = classification.events[diagnostic.event_index].event
        print("    " + format_diagnostic_event(diagnostic, event), file=stream)
    if trace.get("terminal_reason"):
        print(f"  terminal_reason: {json.dumps(trace['terminal_reason'], sort_keys=True)}",
              file=stream)


def main(argv: list[str] | None = None, *, services: PipelineServices | None = None,
         stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    """Run the private CLI adapter; returns the process exit status."""
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    request = parse_request(list(sys.argv[1:] if argv is None else argv))
    result = convert(request, services=services)
    classification = result.warning_classification

    # Default mode: one concise actionable warning per distinct issue on
    # stderr.  Diagnostics never print a warning banner or count as warnings.
    for item in classification.actionable:
        print(format_actionable_warning(item), file=stderr)
    if request.verbose:
        _print_verbose(result, classification, stream=stdout)

    if result.status in ("normal", "warning"):
        print(
            f"built {result.rig_path} sha256={result.rig_sha256} "
            f"warnings={classification.warning_count} "
            f"diagnostics={classification.diagnostic_count}",
            file=stdout,
        )
        return 0
    if result.status == "refused":
        refusal = result.trace.get("refusal") or {}
        print(f"REFUSED [{refusal.get('stage')}/{refusal.get('code')}]: "
              f"{refusal.get('reason')}", file=stderr)
        print(f"REFUSED [{refusal.get('stage')}/{refusal.get('code')}]: "
              f"{refusal.get('reason')}", file=stdout)
        return 2
    error = result.trace.get("error") or {}
    print(f"ERROR [{error.get('stage')}/{error.get('code')}]: {error.get('reason')}",
          file=stderr)
    print(f"ERROR [{error.get('stage')}/{error.get('code')}]: {error.get('reason')}",
          file=stdout)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
