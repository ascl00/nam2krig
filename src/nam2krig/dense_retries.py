#!/usr/bin/env python3
"""Opt-in reason-specific NAM knee measurement retries (Task 89M).

This module implements ONLY the two reason-specific recovery protocols frozen
by the 89J-P1 development experiment:

* ``window_not_settled`` -> ``EXT`` (89H C1 extended settling);
* ``floor_limited``      -> ``M2A`` (higher conditioning, longer measure window).

The shipping 40-point protocol, its immutable digest-keyed cache, and every
already-valid point are never modified.  Retries are new, independent native
measurements of originally invalid eligible bins, confirmed by at least three
independent renders under the frozen acceptance gates.  Only after every
required retry passes is a distinct effective :class:`DenseMeasurement`
produced; an extended observation is never presented as a stock-protocol
measurement.  No interpolation, substitution, estimated knees, input scaling,
cross-bin interpolation, threshold changes, neighbour rechecks or looping
between protocols occur here.

Ineligible reasons (multiple crossings, no crossing, marker drift, etc.) and
any fatal/error/unsupported status retain their existing handling.  Renderer
I/O failures are raised, never converted to a benign fallback.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from . import dense_correction as dc
from . import dense_measurement as dm
from .dense_types import DenseIntegrityError, DenseMeasurement, KneePoint


MODULE_VERSION = "89m-measurement-retries/1.1"  # recomputed observation/group digests
ANALYSIS_GATE_VERSION = "89jp1-frozen-gates/1"
RETRY_CACHE_SCHEMA = "nam2krig-dense-retry-knee-cache/1"
RETRY_CACHE_DIRNAME = "dense_retry_knees"

REPEAT_COUNT = 3
REPEAT_SUFFIX = f"r{REPEAT_COUNT}"

#: Frozen per-bin acceptance gates from frozen_gates89jp1.json.
GATES: dict[str, float | int] = {
    "sweep_levels": 48,
    "convergence_ratio_db_max": 0.25,
    "repeat_spread_db_max": 0.10,
    "alignment_drift_samples_max_abs": 240,
    "fundamental_snr_db_min": 30.0,
    "output_peak_lt": 0.99999,
    "output_rails": 0,
    "repeat_count_min": 3,
}

#: Reason-specific retry selection; never frequency- or model-dependent.
ELIGIBLE_REASONS: dict[str, str] = {
    "window_not_settled": "EXT",
    "floor_limited": "M2A",
}

#: Frozen digests from the 89J-P1 frozen experiment manifest.
FROZEN_PROTOCOL_DIGESTS: dict[str, str] = {
    "EXT": "4b4b4a460c5022b65c099d069c64bebdfc85d81363f4f1cbfcd42f4b054ffbe2",
    "M2A": "3a992b95f6dda7dc0eee8586bb03028931c5391cdb0e496657eee08c16242852",
}


class RetryError(DenseIntegrityError):
    """Fatal acquisition or integrity failure during a retry measurement."""


class RetryRenderError(RetryError):
    """Native renderer or I/O failure (never a benign fallback)."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


#: Outcome fields bound by the recomputed observation digest. Cache provenance
#: (cache_key, cache_hit, checkpoint) and timing (render_s) are excluded.
_OBSERVATION_DIGEST_FIELDS = (
    "k", "hz", "protocol_id", "protocol_digest", "repeat", "knee_dbfs",
    "status", "reason", "crossing_count", "valid", "gates", "passed",
    "convergence_db", "min_snr_db", "marker_drift_samples",
    "alignment_status", "peak", "rails", "stimulus_sha256",
    "input_sha256", "output_sha256", "input_frames", "output_frames",
    "analysis_digest",
)


def observation_digest(obs: Mapping[str, Any]) -> str:
    """Recompute the integrity digest over a stored retry observation.

    Loaded cache entries are accepted only when this recomputation matches the
    stored digest; equality of stored digests alone is never sufficient.
    """
    payload = {name: obs[name] for name in _OBSERVATION_DIGEST_FIELDS if name in obs}
    if len(payload) != len(_OBSERVATION_DIGEST_FIELDS):
        raise RetryError("incomplete retry observation for digest recomputation")
    return _sha256_bytes(_canonical_json(_jsonable(payload)).encode("utf-8"))


def group_digest_from_outcomes(outcomes: Sequence[RepeatOutcome]) -> str:
    """Recompute the repeat-group digest from the outcomes' analysis digests."""
    return _sha256_bytes(_canonical_json(
        [str(o.analysis_digest) for o in outcomes]).encode("utf-8"))


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


# --------------------------------------------------------------------------- frozen protocols
def _ext_protocol() -> dict[str, Any]:
    """Exact 89H C1 extended settling protocol (89J-P1 ``EXT``)."""
    p = copy.deepcopy(dm.PROTOCOL)
    p["name"] = "task89jp1-extended-settled-probe-v1"
    p["timing"] = {
        "settle_cycles": 40, "measure_cycles": 30,
        "min_settle_s": 0.35, "min_measure_s": 0.35, "ramp_s": 0.02,
    }
    p["conditioning"] = {
        "enabled": True, "level_dbfs": -20.0,
        "cycles": 30, "min_s": 0.30, "fade_s": 0.01,
    }
    p["chunking"] = dict(p["chunking"])
    p["chunking"]["max_clip_s"] = 60.0
    p["extension"] = copy.deepcopy(p["extension"])
    p["extension"]["name"] = "89jp1-extended-settled-probe"
    p["extension"]["version"] = "89h-c1/1.0"
    return dm._validate_protocol(p)


def _m2a_protocol() -> dict[str, Any]:
    """Exact 89J-P1 ``M2A`` protocol (conditioning -14 dBFS, 0.70 s measure)."""
    p = _ext_protocol()
    p["name"] = "task89jp1-m2a-cond14-measure070"
    p["timing"]["measure_cycles"] = 60
    p["timing"]["min_measure_s"] = 0.70
    p["conditioning"]["level_dbfs"] = -14.0
    p["chunking"]["max_clip_s"] = 90.0
    p["extension"]["version"] = "89jp1-m2a/1.0"
    return dm._validate_protocol(p)


PROTOCOLS: dict[str, dict[str, Any]] = {
    "EXT": _ext_protocol(),
    "M2A": _m2a_protocol(),
}
PROTOCOL_DIGESTS: dict[str, str] = {
    pid: dm._protocol_digest(proto) for pid, proto in PROTOCOLS.items()
}
for _pid, _digest in FROZEN_PROTOCOL_DIGESTS.items():
    if PROTOCOL_DIGESTS[_pid] != _digest:
        raise RetryError(f"frozen {_pid} protocol digest mismatch: "
                         f"{PROTOCOL_DIGESTS[_pid]} != {_digest}")


def protocol_for(protocol_id: str) -> dict[str, Any]:
    """Return a validated copy of a frozen retry protocol."""
    if protocol_id not in PROTOCOLS:
        raise KeyError(f"unknown retry protocol {protocol_id!r}")
    return copy.deepcopy(PROTOCOLS[protocol_id])


def protocol_digest(protocol_id: str) -> str:
    return PROTOCOL_DIGESTS[protocol_id]


def protocol_identity(protocol_id: str) -> dict[str, Any]:
    proto = protocol_for(protocol_id)
    return {
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "protocol_sha256": _sha256_bytes(_canonical_json(proto).encode("utf-8")),
        "name": proto["name"],
        "timing": copy.deepcopy(proto["timing"]),
        "conditioning": copy.deepcopy(proto["conditioning"]),
        "levels_dbfs": list(proto["levels_dbfs"]),
        "markers": copy.deepcopy(proto["markers"]),
        "analysis": copy.deepcopy(proto["analysis"]),
        "alignment": copy.deepcopy(proto["alignment"]),
        "extension": copy.deepcopy(proto["extension"]),
        "phase_radians": float(proto["extension"]["phase_radians"]),
        "repeats": REPEAT_COUNT,
        "repeat_identity": REPEAT_SUFFIX,
    }


def retry_protocol_for_reason(reason: str | None) -> str | None:
    return ELIGIBLE_REASONS.get(reason)


def effective_protocol_digest(stock_digest: str, protocol_ids: tuple[str, ...]) -> str:
    """Distinct digest for an effective (stock + retries) observation set."""
    payload = {
        "schema": RETRY_CACHE_SCHEMA,
        "effective_observation": True,
        "stock_protocol_digest": str(stock_digest),
        "retry_protocols": [
            {"protocol_id": pid, "protocol_digest": PROTOCOL_DIGESTS[pid]}
            for pid in protocol_ids],
        "repeats": REPEAT_COUNT,
        "repeat_identity": REPEAT_SUFFIX,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "module_version": MODULE_VERSION,
    }
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


# --------------------------------------------------------------------------- analysis / gates
def convergence_metrics(clip: Mapping[str, Any], y: np.ndarray,
                        rows_out: list[Mapping[str, Any]]) -> dict[str, Any]:
    """89H C1 / 89J-P1 convergence: max abs dB rms(last quarter)/rms(preceding
    quarter) over sweep measure rows with status ok and fundamental_snr_db >= 30."""
    ratios = []
    for row, seg in zip(rows_out,
                        [s for s in clip["segments"] if s["kind"] == "sweep"]):
        if row.get("status") != "ok":
            continue
        snr = row.get("fundamental_snr_db")
        if snr is None or float(snr) < GATES["fundamental_snr_db_min"]:
            continue
        a, b = int(seg["measure_start_sample"]), int(seg["measure_end_sample"])
        seg_y = y[a:b]
        n = len(seg_y) // 4
        if n < 8:
            continue
        quarters = [seg_y[i * n:(i + 1) * n] for i in range(4)]
        rms = [float(np.sqrt(np.mean(q * q))) for q in quarters]
        if min(rms[:3]) <= 1e-15 or rms[3] <= 1e-15:
            continue
        ratios.append(abs(float(20.0 * math.log10(rms[3] / rms[2]))))
    return {"max_abs_last_vs_prev_quarter_db": max(ratios) if ratios else None,
            "n_qualified_steps": len(ratios)}


def gate_values(obs: Any, analysis: Mapping[str, Any],
                conv: Mapping[str, Any], peak: float, rails: int,
                crossings: list[Mapping[str, Any]],
                min_snr_db: float | None) -> dict[str, Any]:
    """Frozen 89J-P1 per-bin acceptance gates (no relaxation)."""
    al = analysis.get("alignment") or {}
    drift = al.get("marker_drift_samples")
    snr = min_snr_db
    crossing_ok = (int(getattr(obs, "crossing_count", 0)) == 1
                   and getattr(obs, "knee_dbfs", None) is not None)
    if crossing_ok and len(crossings) == 1:
        c = crossings[0]
        crossing_ok = (c.get("direction") == "down"
                       and c.get("reliable") is True
                       and c.get("ambiguous") is not True)
    elif crossing_ok:
        crossing_ok = False
    return {
        "status_ok": getattr(obs, "status", None) == "ok",
        "valid": bool(getattr(obs, "valid", False)),
        "sweep_rows_48": int(analysis.get("sweep_rows") or 0) == int(GATES["sweep_levels"]),
        "convergence_le_0_25": (
            conv.get("max_abs_last_vs_prev_quarter_db") is not None
            and float(conv["max_abs_last_vs_prev_quarter_db"])
            <= float(GATES["convergence_ratio_db_max"])),
        "alignment_ok": al.get("status") == "ok",
        "drift_le_240": (drift is not None
                         and abs(int(drift)) <= int(GATES["alignment_drift_samples_max_abs"])),
        "snr_ge_30": (snr is not None
                      and float(snr) >= float(GATES["fundamental_snr_db_min"])),
        "single_down_crossing": bool(crossing_ok),
        "peak_ok": float(peak) < float(GATES["output_peak_lt"]),
        "rails_ok": int(rails) == int(GATES["output_rails"]),
    }


@dataclass(frozen=True, kw_only=True)
class RepeatOutcome:
    """One independent retry render plus its frozen gate verdicts."""

    k: int
    hz: float
    protocol_id: str
    protocol_digest: str
    repeat: int
    knee_dbfs: float | None
    status: str
    reason: str | None
    crossing_count: int
    valid: bool
    gates: dict[str, Any]
    passed: bool
    convergence_db: float | None
    min_snr_db: float | None
    marker_drift_samples: int | None
    alignment_status: str | None
    peak: float
    rails: int
    stimulus_sha256: str
    input_sha256: str
    output_sha256: str | None
    input_frames: int
    output_frames: int
    render_s: float
    analysis_digest: str
    observation_digest: str | None = None
    cache_key: str | None = None
    cache_hit: bool = False
    checkpoint: dict[str, Any] | None = None

    def to_report(self) -> dict[str, Any]:
        return _jsonable(self)


def _crossing_details(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in (analysis.get("crossings") or []):
        if c.get("curve_type", "knee_slope") != "knee_slope":
            continue
        out.append({
            "curve_type": c.get("curve_type"),
            "crossing_level_dbfs": c.get("crossing_level_dbfs"),
            "direction": c.get("direction"),
            "reliable": c.get("reliable"),
            "ambiguous": c.get("ambiguous"),
            "slope_before": c.get("slope_before"),
            "slope_after": c.get("slope_after"),
            "index_before": c.get("index_before"),
            "index_after": c.get("index_after"),
        })
    return out


def evaluate_repeat(*, k: int, hz: float, protocol_id: str, protocol: Mapping[str, Any],
                    clip: Mapping[str, Any], y: np.ndarray, repeat: int,
                    stimulus_sha256: str, input_sha256: str, output_sha256: str | None,
                    render_s: float, cache_key: str | None = None,
                    cache_hit: bool = False, checkpoint: dict[str, Any] | None = None
                    ) -> RepeatOutcome:
    """Analyse one native output and apply the frozen per-bin gates."""
    y = np.asarray(y, dtype=np.float64)
    if len(y) != len(clip["samples"]) or not np.isfinite(y).all():
        raise RetryRenderError(f"retry render k={k} r={repeat}: frame/finite check failed")
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rails = int(np.sum(np.abs(y) >= float(GATES["output_peak_lt"])))
    analysis = dm._analyse_clip(dm.NATIVE_RATE_HZ, protocol, clip, y, peak=peak)
    obs = dm._decide_observation(k, analysis, stimulus_sha256, cache_key)
    rows_out = list(analysis.get("rows") or [])
    conv = convergence_metrics(clip, y, rows_out)
    snr_values = [float(r["fundamental_snr_db"]) for r in rows_out
                  if r.get("fundamental_snr_db") is not None]
    crossings = _crossing_details(analysis)
    al = analysis.get("alignment") or {}
    gates = gate_values(obs, analysis, conv, peak, rails, crossings,
                        min(snr_values) if snr_values else None)
    digest_payload = {
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "repeat": int(repeat),
        "k": int(k), "hz": float(hz),
        "stimulus_sha256": stimulus_sha256,
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "sweep_rows": int(analysis.get("sweep_rows") or 0),
        "rows": rows_out,
        "crossings": crossings,
        "alignment": al,
        "anomalies": _jsonable(analysis.get("anomalies") or []),
        "convergence": conv,
        "knee_dbfs": None if obs.knee_dbfs is None else float(obs.knee_dbfs),
        "status": str(obs.status), "reason": obs.reason,
        "crossing_count": int(obs.crossing_count), "valid": bool(obs.valid),
        "gates": gates, "passed": all(gates.values()),
        "peak": peak, "rails": rails,
        "input_frames": len(clip["samples"]), "output_frames": len(y),
    }
    fields: dict[str, Any] = dict(
        k=int(k), hz=float(hz), protocol_id=protocol_id,
        protocol_digest=PROTOCOL_DIGESTS[protocol_id], repeat=int(repeat),
        knee_dbfs=(None if obs.knee_dbfs is None else float(obs.knee_dbfs)),
        status=str(obs.status), reason=obs.reason,
        crossing_count=int(obs.crossing_count), valid=bool(obs.valid),
        gates=gates, passed=all(gates.values()),
        convergence_db=conv["max_abs_last_vs_prev_quarter_db"],
        min_snr_db=min(snr_values) if snr_values else None,
        marker_drift_samples=(None if al.get("marker_drift_samples") is None
                              else int(al["marker_drift_samples"])),
        alignment_status=al.get("status"),
        peak=peak, rails=rails,
        stimulus_sha256=stimulus_sha256, input_sha256=input_sha256,
        output_sha256=output_sha256,
        input_frames=len(clip["samples"]), output_frames=len(y),
        render_s=float(render_s),
        analysis_digest=_sha256_bytes(_canonical_json(_jsonable(digest_payload)).encode("utf-8")),
        cache_key=cache_key, cache_hit=cache_hit, checkpoint=checkpoint,
    )
    fields["observation_digest"] = observation_digest(fields)
    return RepeatOutcome(**fields)


# --------------------------------------------------------------------------- native acquisition
def native_render_repeat(*, model: Path, core: Path, protocol: Mapping[str, Any],
                         clip: Mapping[str, Any], cache_root: Path,
                         render_process: Callable | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """One independent native NAM render (48 kHz float32 WAV, no input scaling)."""
    wav_bytes = dm._wav32_bytes(clip["samples"], dm.NATIVE_RATE_HZ)
    run = dm._run_render_process if render_process is None else render_process
    cache_root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=cache_root, prefix="retry-") as td:
            tmp = Path(td)
            src = tmp / "input.wav"
            out = tmp / "output.wav"
            src.write_bytes(wav_bytes)
            input_sha = dm._sha256_bytes(src.read_bytes())
            try:
                t0 = time.perf_counter()
                proc = run(core, model, src, out)
                render_s = time.perf_counter() - t0
            except OSError as exc:
                raise RetryRenderError(f"retry native renderer launch failed: {exc}") from exc
            if proc.returncode != 0:
                raise RetryRenderError(f"retry native renderer failed: returncode={proc.returncode}")
            if not out.is_file():
                raise RetryRenderError("retry native renderer produced no output")
            output_sha = dm._sha256_bytes(out.read_bytes())
            try:
                y = dm._v1._read_native_wav(out, expected_rate=dm.NATIVE_RATE_HZ,
                                            expected_frames=len(clip["samples"]))
            except dm._v1._WavError as exc:
                raise RetryRenderError(f"retry native output invalid: {exc.reason}") from exc
    except OSError as exc:
        raise RetryRenderError(f"retry work I/O failed: {exc}") from exc
    return y, {"input_sha256": input_sha, "output_sha256": output_sha,
               "render_s": render_s}


# --------------------------------------------------------------------------- isolated retry cache
def _repeat_identity(protocol_id: str, repeat: int) -> str:
    return f"{MODULE_VERSION}:{protocol_id}:{REPEAT_SUFFIX}:repeat={repeat}"


def cache_identity(*, protocol_id: str, protocol: Mapping[str, Any],
                   model_sha256: str, renderer_sha256: str,
                   stimulus_sha256: str, k: int, frequency_hz: float,
                   phase_radians: float, nam_rate: int, repeat: int) -> dict[str, Any]:
    return {
        "schema": RETRY_CACHE_SCHEMA,
        "module_version": MODULE_VERSION,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "protocol_id": protocol_id,
        "protocol_digest": PROTOCOL_DIGESTS[protocol_id],
        "protocol_sha256": _sha256_bytes(_canonical_json(protocol).encode("utf-8")),
        "model_sha256": model_sha256,
        "renderer_sha256": renderer_sha256,
        "stimulus_sha256": stimulus_sha256,
        "k": int(k),
        "frequency_hz": float(frequency_hz),
        "phase_radians": float(phase_radians),
        "nam_rate": int(nam_rate),
        "repeat": int(repeat),
        "repeat_identity": _repeat_identity(protocol_id, repeat),
    }


def _cache_payload(outcome: RepeatOutcome, identity: Mapping[str, Any],
                   group_digest: str) -> dict[str, Any]:
    return {
        "schema": RETRY_CACHE_SCHEMA,
        "cache_key": dm._cache_key(identity),
        "group_digest": group_digest,
        "identity": dict(identity),
        "observation_digest": outcome.observation_digest,
        "observation": outcome.to_report(),
    }


def _validate_cache_entry(entry: Any, key: str, identity: Mapping[str, Any],
                          k: int, stimulus_sha256: str) -> RepeatOutcome | None:
    if not isinstance(entry, dict):
        return None
    if (entry.get("schema") != RETRY_CACHE_SCHEMA
            or entry.get("identity") != dict(identity)):
        return None
    # Recompute the cache key from the stored identity rather than trusting the
    # stored cache_key string.
    if entry.get("cache_key") != key or dm._cache_key(entry["identity"]) != key:
        return None
    group_digest = entry.get("group_digest")
    if not isinstance(group_digest, str) or len(group_digest) != 64:
        return None
    obs = entry.get("observation")
    if not isinstance(obs, dict):
        return None
    expected = ("k", "hz", "protocol_id", "protocol_digest", "repeat", "knee_dbfs",
                "status", "reason", "crossing_count", "valid", "gates", "passed",
                "convergence_db", "min_snr_db", "marker_drift_samples",
                "alignment_status", "peak", "rails", "stimulus_sha256",
                "input_sha256", "output_sha256", "input_frames", "output_frames",
                "render_s", "analysis_digest", "observation_digest",
                "cache_key", "cache_hit")
    if any(name not in obs for name in expected):
        return None
    # Recompute the observation digest from the stored content; equality of
    # stored digests alone cannot detect a corrupted knee or gate verdict.
    try:
        recomputed = observation_digest(obs)
    except (KeyError, TypeError, ValueError):
        return None
    if (recomputed != obs.get("observation_digest")
            or recomputed != entry.get("observation_digest")):
        return None
    if obs.get("k") != int(k) or obs.get("stimulus_sha256") != stimulus_sha256:
        return None
    if identity.get("stimulus_sha256") != stimulus_sha256:
        return None
    if obs.get("protocol_id") != identity.get("protocol_id") \
            or obs.get("protocol_digest") != identity.get("protocol_digest") \
            or obs.get("repeat") != identity.get("repeat"):
        return None
    if obs.get("status") != "ok" or obs.get("valid") is not True \
            or obs.get("passed") is not True or obs.get("reason") is not None:
        return None
    knee = obs.get("knee_dbfs")
    if isinstance(knee, bool) or not isinstance(knee, (int, float)) or not math.isfinite(knee):
        return None
    gates = obs.get("gates")
    if not isinstance(gates, dict) or gates != {g: True for g in GATE_NAMES}:
        return None
    if not isinstance(obs.get("analysis_digest"), str) or len(obs["analysis_digest"]) != 64:
        return None
    if not isinstance(obs.get("input_sha256"), str) or len(obs["input_sha256"]) != 64:
        return None
    if not isinstance(obs.get("output_sha256"), str) or len(obs["output_sha256"]) != 64:
        return None
    try:
        return RepeatOutcome(**obs)
    except TypeError:
        return None


GATE_NAMES = (
    "status_ok", "valid", "sweep_rows_48", "convergence_le_0_25",
    "alignment_ok", "drift_le_240", "snr_ge_30", "single_down_crossing",
    "peak_ok", "rails_ok",
)


def _load_group(cache_root: Path, identities: list[dict[str, Any]],
                stimulus_sha256: str, k: int) -> tuple[list[RepeatOutcome], str | None]:
    """Return all validated repeats and their shared group digest, or ([], None)."""
    entries = []
    for identity in identities:
        key = dm._cache_key(identity)
        path = cache_root / f"{key}.json"
        if not path.is_file():
            return [], None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"),
                               parse_constant=dm._reject_json_constant)
        except (OSError, ValueError, TypeError):
            return [], None
        outcome = _validate_cache_entry(entry, key, identity, k, stimulus_sha256)
        if outcome is None:
            return [], None
        entries.append((entry, outcome))
    # Recompute the group digest from the loaded outcomes; never accept a group
    # merely because every entry carries the same stored string.
    recomputed_group = group_digest_from_outcomes([o for _, o in entries])
    if any(e["group_digest"] != recomputed_group for e, _ in entries):
        return [], None
    return [outcome for _, outcome in entries], recomputed_group


def _publish_group(cache_root: Path, identities: list[dict[str, Any]],
                   outcomes: list[RepeatOutcome], group_digest: str) -> None:
    """Publish only a fully validated repeat group, atomically per entry."""
    if group_digest != group_digest_from_outcomes(outcomes):
        raise RetryError("refusing to publish group with mismatched group digest")
    cache_root.mkdir(parents=True, exist_ok=True)
    payloads = []
    for identity, outcome in zip(identities, outcomes, strict=True):
        key = dm._cache_key(identity)
        if outcome.observation_digest != observation_digest(outcome.to_report()):
            raise RetryError(f"refusing to publish invalid observation digest k={outcome.k}")
        payload = _cache_payload(outcome, identity, group_digest)
        text = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
        check = json.loads(text, parse_constant=dm._reject_json_constant)
        if _validate_cache_entry(check, key, identity, outcome.k,
                                 str(identity["stimulus_sha256"])) is None:
            raise RetryError(f"refusing to publish invalid retry cache entry k={outcome.k}")
        payloads.append((key, text))
    for key, text in payloads:
        tmp_name = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=cache_root,
                                             prefix=f".{key}.", suffix=".tmp",
                                             delete=False) as handle:
                tmp_name = handle.name
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, cache_root / f"{key}.json")
            tmp_name = None
        finally:
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)


# --------------------------------------------------------------------------- orchestration
def _is_invalid_point(point: KneePoint) -> bool:
    return not (point.status in ("ok", "valid") and point.knee_dbfs is not None
                and isinstance(point.knee_dbfs, (int, float))
                and not isinstance(point.knee_dbfs, bool)
                and math.isfinite(float(point.knee_dbfs)))


def _validate_stock_measurement(measurement: Any, expected_source_sha: str | None) -> None:
    if not isinstance(measurement, DenseMeasurement):
        raise RetryError("measurement must be a DenseMeasurement record")
    if measurement.protocol_digest != dm.PROTOCOL_SHA256:
        raise RetryError("stock measurement protocol digest does not match the frozen protocol")
    if len(measurement.points) != 40:
        raise RetryError("stock measurement must contain exactly 40 points")
    if expected_source_sha and measurement.source_digest \
            and measurement.source_digest.lower() != expected_source_sha.lower():
        raise RetryError("stock measurement source digest does not match the NAM model bytes")
    for point in measurement.points:
        if not isinstance(point, KneePoint):
            raise RetryError("measurement points must be KneePoint records")
        if point.status in ("error", "unsupported") or point.reason in dc.FATAL_MEASUREMENT_REASONS:
            raise RetryError(f"fatal stock measurement at k={point.k}: "
                             f"{point.reason or point.status}")


@dataclass(frozen=True, kw_only=True)
class RetryReport:
    """Outcome of the opt-in retry stage for one source."""

    attempted: bool
    applied: bool
    skipped_reason: str | None
    failure_reason: str | None
    original_measurement: DenseMeasurement
    effective_measurement: DenseMeasurement | None
    report: dict[str, Any] = field(default_factory=dict)


def apply_retries(measurement: DenseMeasurement, *, model: str | Path,
                  model_sha256: str, core: str | Path, core_sha256: str,
                  nam_rate: int, work: str | Path,
                  renderer: Callable | None = None,
                  cache_root: str | Path | None = None) -> RetryReport:
    """Run reason-specific retries for originally invalid eligible bins only.

    ``renderer`` is an optional dependency-injection seam with the signature of
    :func:`native_render_repeat` returning ``(samples, hashes)``.  The default
    uses the 48 kHz NAM native renderer only (never a KRIG renderer).
    """
    _validate_stock_measurement(measurement, model_sha256)
    invalid = [p for p in measurement.points if _is_invalid_point(p)]
    base_report: dict[str, Any] = {
        "schema": "nam2krig.single-cell.measurement-retries/1",
        "method": "reason_specific_retry_after_stock_40_point",
        "version": MODULE_VERSION,
        "module_version": MODULE_VERSION,
        "analysis_gate_version": ANALYSIS_GATE_VERSION,
        "cache_dirname": RETRY_CACHE_DIRNAME,
        "gates": dict(GATES),
        "repeat_count": REPEAT_COUNT,
        "eligible_reasons": dict(ELIGIBLE_REASONS),
        "protocol_identities": {pid: protocol_identity(pid) for pid in PROTOCOLS},
        "stock_protocol_digest": measurement.protocol_digest,
        "source_digest": model_sha256,
        "renderer_digest": core_sha256,
        "nam_rate": int(nam_rate),
        "original_invalid_points": [
            {"k": int(p.k), "hz": float(p.hz), "status": p.status,
             "reason": p.reason, "knee_dbfs": None if p.knee_dbfs is None else float(p.knee_dbfs)}
            for p in invalid],
        "attempted": False, "applied": False,
        "skipped_reason": None, "failure_reason": None,
        "bins": {}, "repeats_total": 0, "native_calls": 0,
        "cache_hits": 0, "cache_misses": 0, "elapsed_s": 0.0,
    }
    if not invalid:
        return RetryReport(attempted=False, applied=False, skipped_reason=None,
                           failure_reason=None, original_measurement=measurement,
                           effective_measurement=None, report=base_report)

    ineligible = [{"k": int(p.k), "status": p.status, "reason": p.reason}
                  for p in invalid if retry_protocol_for_reason(p.reason) is None]
    if ineligible:
        base_report["attempted"] = False
        base_report["skipped_reason"] = "ineligible_reason"
        base_report["ineligible_points"] = ineligible
        return RetryReport(attempted=False, applied=False,
                           skipped_reason="ineligible_reason", failure_reason=None,
                           original_measurement=measurement, effective_measurement=None,
                           report=base_report)

    if nam_rate != dm.NATIVE_RATE_HZ:
        raise RetryError(f"retry requires {dm.NATIVE_RATE_HZ} Hz NAM, got {nam_rate}")
    if not model_sha256 or not core_sha256:
        raise RetryError("retry requires model and renderer byte digests")
    root = Path(work) if cache_root is None else Path(cache_root)
    retry_cache = root / RETRY_CACHE_DIRNAME
    render = native_render_repeat if renderer is None else renderer
    base_report["attempted"] = True
    t0 = time.perf_counter()
    recovered: dict[int, RepeatOutcome] = {}
    by_k: dict[int, list[RepeatOutcome]] = {}
    cache_misses = cache_hits = native_calls = 0

    for point in sorted(invalid, key=lambda p: p.k):
        k = int(point.k)
        hz = dm.KNEE_HZ[k]
        pid = retry_protocol_for_reason(point.reason)
        assert pid is not None
        proto = protocol_for(pid)
        clip = dm._generate_clip(dm.NATIVE_RATE_HZ, proto, hz)
        stimulus_sha = dm._sha256_bytes(dm._wav32_bytes(clip["samples"], dm.NATIVE_RATE_HZ))
        phase = float(clip["phase_radians"])
        identities = [
            cache_identity(protocol_id=pid, protocol=proto, model_sha256=model_sha256,
                           renderer_sha256=core_sha256, stimulus_sha256=stimulus_sha,
                           k=k, frequency_hz=hz, phase_radians=phase,
                           nam_rate=nam_rate, repeat=r)
            for r in range(REPEAT_COUNT)]
        warm, group_digest = _load_group(retry_cache, identities, stimulus_sha, k)
        if warm:
            outcomes = [replace_outcome(o, cache_hit=True, cache_key=dm._cache_key(ident))
                        for o, ident in zip(warm, identities, strict=True)]
            cache_hits += REPEAT_COUNT
        else:
            cache_misses += REPEAT_COUNT
            outcomes = []
            for r, ident in enumerate(identities):
                y, hashes = render(model=Path(model), core=Path(core), protocol=proto,
                                   clip=clip, cache_root=retry_cache)
                native_calls += 1
                outcome = evaluate_repeat(
                    k=k, hz=hz, protocol_id=pid, protocol=protocol_for(pid),
                    clip=clip, y=y, repeat=r, stimulus_sha256=stimulus_sha,
                    input_sha256=hashes["input_sha256"],
                    output_sha256=hashes["output_sha256"],
                    render_s=float(hashes.get("render_s", 0.0)),
                    cache_key=dm._cache_key(ident), cache_hit=False)
                outcomes.append(outcome)
            knees = [o.knee_dbfs for o in outcomes]
            spread = None if any(v is None for v in knees) else max(knees) - min(knees)
            spread_ok = (spread is not None
                         and spread <= float(GATES["repeat_spread_db_max"]))
            all_pass = all(o.passed for o in outcomes) and spread_ok
            if all_pass:
                group_digest = group_digest_from_outcomes(outcomes)
                _publish_group(retry_cache, identities, outcomes, group_digest)
        knees = [o.knee_dbfs for o in outcomes]
        spread = None if any(v is None for v in knees) else max(knees) - min(knees)
        spread_ok = (spread is not None
                     and spread <= float(GATES["repeat_spread_db_max"]))
        bin_pass = all(o.passed for o in outcomes) and spread_ok and group_digest is not None
        by_k[k] = outcomes
        base_report["bins"][str(k)] = {
            "original_reason": point.reason,
            "protocol_id": pid,
            "protocol_digest": PROTOCOL_DIGESTS[pid],
            "frequency_hz": float(hz),
            "stimulus_sha256": stimulus_sha,
            "phase_radians": phase,
            "cache_hit": bool(warm),
            "group_digest": group_digest,
            "repeat_spread_db": spread,
            "spread_pass": bool(spread_ok),
            "accepted": bool(bin_pass),
            "selected_knee_dbfs": (float(sum(v for v in knees if v is not None) / len(knees))
                                   if bin_pass else None),
            "repeats": [o.to_report() for o in outcomes],
        }
        if not bin_pass:
            base_report["attempted"] = True
            base_report["applied"] = False
            base_report["failure_reason"] = "retry_gates_failed"
            base_report["failed_bin"] = k
            base_report["native_calls"] = native_calls
            base_report["cache_hits"] = cache_hits
            base_report["cache_misses"] = cache_misses
            base_report["elapsed_s"] = round(time.perf_counter() - t0, 4)
            return RetryReport(attempted=True, applied=False, skipped_reason=None,
                               failure_reason="retry_gates_failed",
                               original_measurement=measurement,
                               effective_measurement=None, report=base_report)
        recovered[k] = outcomes[0]

    stock_prov = dict(measurement.cache_provenance or {})
    protocol_ids = tuple(sorted({base_report["bins"][str(k)]["protocol_id"] for k in recovered}))
    digest = effective_protocol_digest(measurement.protocol_digest, protocol_ids)
    points = []
    unchanged = 0
    for point in measurement.points:
        if int(point.k) in recovered:
            k = int(point.k)
            info = base_report["bins"][str(k)]
            points.append(KneePoint(
                k=k, hz=float(info["frequency_hz"]), status="ok",
                knee_dbfs=float(info["selected_knee_dbfs"]), reason=None,
                quality_flags=(), stimulus_digest=info["stimulus_sha256"]))
        else:
            unchanged += 1
            points.append(point)
    retry_prov = {
        "schema": RETRY_CACHE_SCHEMA,
        "cache_dirname": RETRY_CACHE_DIRNAME,
        "cache_root": str(retry_cache),
        "effective_protocol_digest": digest,
        "repeats": [o.to_report() for outcomes in by_k.values() for o in outcomes],
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "native_calls": native_calls,
    }
    effective = DenseMeasurement(
        points=tuple(points), protocol_digest=digest,
        source_digest=measurement.source_digest,
        core_digest=measurement.core_digest,
        cache_provenance={**stock_prov, "retry": retry_prov})
    base_report.update({
        "applied": True,
        "effective_protocol_digest": digest,
        "distinct_from_stock_protocol": digest != dm.PROTOCOL_SHA256,
        "unchanged_valid_bins": unchanged,
        "recovered_bins": sorted(recovered),
        "received_protocols": list(protocol_ids),
        "native_calls": native_calls,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    })
    return RetryReport(attempted=True, applied=True, skipped_reason=None,
                       failure_reason=None, original_measurement=measurement,
                       effective_measurement=effective, report=base_report)


def replace_outcome(outcome: RepeatOutcome, **changes: Any) -> RepeatOutcome:
    data = outcome.to_report()
    data.update(changes)
    return RepeatOutcome(**data)


__all__ = [
    "MODULE_VERSION", "ANALYSIS_GATE_VERSION", "RETRY_CACHE_SCHEMA",
    "RETRY_CACHE_DIRNAME", "REPEAT_COUNT", "GATES", "ELIGIBLE_REASONS",
    "FROZEN_PROTOCOL_DIGESTS", "PROTOCOLS", "PROTOCOL_DIGESTS",
    "RetryError", "RetryRenderError", "RepeatOutcome", "RetryReport",
    "protocol_for", "protocol_digest", "protocol_identity",
    "retry_protocol_for_reason", "effective_protocol_digest",
    "convergence_metrics", "gate_values", "evaluate_repeat",
    "native_render_repeat", "cache_identity", "apply_retries", "replace_outcome",
]
