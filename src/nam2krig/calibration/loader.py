#!/usr/bin/env python3
"""One calibration loader: characterisation table, predictor asset and typed data.

Validates compatible versions, identities, hashes, units, shapes and support;
supplies typed calibration data to the conversion stages.  Shipped assets live
in the ``nam2krig.calibration.assets`` package resource directory.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from importlib import resources

from tonekemper.formats import InspectionError, inspect_file
from pathlib import Path
from typing import Any

from .. import contracts as a
from .. import audio_validation as av
from ..errors import CompositionRefusal
from ..io_utils import sha256_file as _io_sha256
from ..request import Request
from ..measure.renderer import renderer_identity as _renderer_identity
from ..dense_types import (
    BINARY_RATE_HZ, BIN_COUNT, C80_SHA256, DI_SHA256, DenseCalibrationError, FEATURE_COUNT,
    FEATURE_SCALE_DB, KNEE_BINS, NAM_RATE_HZ, SUPPORT_TOLERANCE_DB,
    TABLE_SHA256, TAPER_BINS, dense_feature_order,
)


ROOT = Path(__file__).resolve().parents[3]


ASSET_DIR = Path(__file__).resolve().parent / "assets"


TABLE_SCHEMA = "nam-krig-char/7"


LEGACY_SCHEMAS = ("nam-krig-char/1", "nam-krig-char/2", "nam-krig-char/3",
                  "nam-krig-char/4", "nam-krig-char/5", "nam-krig-char/6")


DEFAULT_DS = 14336   # 4 dB less DistortionSense than the rail: the owner's hardware noise floor


DRIVE_FLAT = "flat"


DEFAULT_CAB_ASSET = "synthetic-generic-4x12-v1.kpreset"


DEFAULT_GUARDS = {"model_transfer_d_max_db": 6.0,
                  "record_mean_shift_max_db": 4.0,
                  "record_rms_dist_max_db": 8.0}


CAB_ON_PARAMS = {"1536:0": 1, "1536:2": 1}


ASSET_ROOT = ROOT   #: where table-relative cabinet asset paths resolve by default


class CalibrationError(RuntimeError):
    """A table/cab/drive row could not be loaded or validated. The text is the
    user-facing refusal message; the root CLI maps it onto its refusal type."""


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(path, asset_root: Path | None = None) -> Path:
    """Resolve a table-relative path against the explicit asset root (None: the repo).

    The pinned shipped table still names the historical ``fixtures/cabs/`` path;
    when that checkout path is absent the canonical packaged asset in
    ``calibration/assets`` is used instead.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    base = ASSET_ROOT if asset_root is None else Path(asset_root)
    candidate = base / p
    if candidate.is_file() or asset_root is not None:
        return candidate
    packaged = ASSET_DIR / p.name
    return packaged if packaged.is_file() else candidate


def select_law(raw: dict, ds: int) -> dict | None:
    """The legacy H3 Gain law that applies at `ds`: this rung's compiled block, else the
    table's base fallback. Single source of truth — the cell-row validation and
    `Capabilities.has_h3_law` must agree by construction.
    """
    per_rung = (raw.get("gain_law_ds") or {}).get(str(ds))
    return per_rung if per_rung is not None else raw.get("gain_law")


def _validate_cell(raw: dict, rate: int, ds: int) -> dict:
    """Select and validate this run's cell row from a parsed table (exact legacy rules)."""
    schema = raw.get("schema")
    if schema not in (TABLE_SCHEMA, *LEGACY_SCHEMAS):
        raise CalibrationError(f"table schema is {schema!r}, expected {TABLE_SCHEMA!r}")
    if int(raw.get("rate", -1)) != rate:
        raise CalibrationError(f"table rate is {raw.get('rate')}, this run is {rate}; "
                               f"only {raw.get('rate')} is calibrated (pass --rate or --force)")
    cells = raw.get("cells") or []
    if not cells:
        raise CalibrationError("table has no cells")
    by_ds: dict[int, dict] = {}
    for cell in cells:
        cell_ds = int(cell.get("ds", DEFAULT_DS))
        if cell_ds in by_ds:
            raise CalibrationError(f"table has two cells for --ds {cell_ds}")
        by_ds[cell_ds] = cell
    if schema == "nam-krig-char/1" and len(cells) != 1:
        raise CalibrationError(f"a {schema} table carries exactly one cell, this one has {len(cells)}")
    if ds not in by_ds:
        available = ", ".join(str(k) for k in sorted(by_ds, reverse=True))
        raise CalibrationError(f"no compiled cell for --ds {ds}; the table has {available}")
    row = dict(by_ds[ds])
    row["ds"] = ds
    for key in ("p_flat_db", "h_ref_db", "reference_record_db", "param_units", "model",
                "cabinet", "level_offset_db", "hf_excess_db", "shelf_db", "ss_gain_db",
                "flat_probe_rms_dbfs", "crest_flat", "decay_flat_dbs"):
        if key not in row:
            raise CalibrationError(f"table cell is missing {key!r}")
    if row.get("record_kind") != "band_power":
        raise CalibrationError(f"table record_kind is {row.get('record_kind')!r}, expected 'band_power'")
    for key in ("p_flat_db", "h_ref_db", "reference_record_db"):
        if len(row[key]) != 256:
            raise CalibrationError(f"table cell {key} has {len(row[key])} entries, expected 256")
    row["guards"] = dict(DEFAULT_GUARDS)
    row["guards"].update(raw.get("guards") or {})
    row["guards"]["class"] = dict(raw.get("class") or {})
    row["table_schema"] = schema
    # the law is compiled per `--ds` rung; fall back to the base block when this rung has none
    law = select_law(raw, ds)
    flat = raw.get("gain_flat")
    per_flat = (raw.get("gain_flat_ds") or {}).get(str(ds))
    if per_flat is not None:
        flat = per_flat
    row["gain_law"] = law
    row["gain_flat"] = flat
    # `gain_flat` falls back to the table's base block when this rung has none; `gain_flat_for_ds`
    # is the rows measured **at this rung** (None when there are none) — a per-Gain record composed
    # at another rung is a different realisation (the DS-12288 `--fixed-gain` defect, 2026-12-14).
    row["gain_flat_for_ds"] = per_flat
    row["gain_flat_rungs"] = sorted((int(k) for k in (raw.get("gain_flat_ds") or {})),
                                    reverse=True)
    # the rungs the law actually has rows for, so a refusal can name them instead of guessing
    row["gain_law_rungs"] = sorted(
        {int(k) for k in (raw.get("gain_law_ds") or {})}
        | {int((law or {}).get("ds", DEFAULT_DS))}, reverse=True)
    row["clean_cell"] = raw.get("clean_cell")
    row["clean_ds"] = raw.get("clean_ds")
    row["hot_row"] = raw.get("hot_row")
    row["fine"] = raw.get("fine")
    row["cab_response_fine_db"] = raw.get("cab_response_fine_db")
    return row


def load_table(path: Path, rate: int, ds: int = DEFAULT_DS) -> dict:
    """Load and validate the table's cell row for this run (standalone, one parse)."""
    path = Path(path)
    if not path.is_file():
        raise CalibrationError(f"characterisation table not found: {path}")
    raw = json.loads(path.read_text())
    return _validate_cell(raw, rate, ds)


@dataclass(frozen=True, kw_only=True)
class Capabilities:
    """What the loaded table actually offers at this rung — four distinct things.

    * `ds`                the record/high-cell rung this run composes at;
    * `clean_rungs`       rungs with a compiled clean-cell block (`clean_ds` keys);
    * `h3_law_rungs`      rungs where the legacy H3 Gain law has rows (per-rung
                          blocks or the base fallback);
    * `flat_rungs`        rungs with per-Gain `p_flat(Gain)` rows (`gain_flat_ds`);
    * `has_h3_law`        the legacy H3 Gain law actually **applies at the requested
                          DS**: the selected law's own compiled `ds` must equal it —
                          the same condition the CLI enforces for `--gain h3`.
                          (The loader still returns the base law as a fallback for
                          compression's class gate; that behaviour is unchanged —
                          this field answers applicability, not fallback availability.)
    * `flat_for_ds`       the per-Gain block measured at exactly this rung
                          (`None` when there is none — composing a per-Gain record
                          from another rung's rows is a different realisation).

    Compression can compose at a setting without a matching legacy H3 law: the
    flat rows and the law are independent capabilities, derived here from the
    table's own keys.
    """

    ds: int
    clean_rungs: tuple[int, ...]
    h3_law_rungs: tuple[int, ...]
    flat_rungs: tuple[int, ...]
    has_h3_law: bool
    flat_for_ds: dict | None

    @classmethod
    def from_raw(cls, raw: dict, ds: int) -> Capabilities:
        # every rung the table carries law rows for, plus the base block's own rung
        law_rungs = {int(k) for k in (raw.get("gain_law_ds") or {})}
        base_law = raw.get("gain_law")
        if base_law is not None:
            law_rungs.add(int(base_law.get("ds", DEFAULT_DS)))
        # Applicability mirrors the CLI's --gain h3 condition exactly: the selected
        # law (this rung's block, else the base fallback) applies only when its own
        # compiled ds equals the requested one. The loader keeps returning the base
        # law regardless — compression's class gate still uses it.
        law = select_law(raw, ds)
        applies = law is not None and int(law.get("ds", DEFAULT_DS)) == ds
        return cls(ds=ds,
                   clean_rungs=tuple(sorted((int(k) for k in (raw.get("clean_ds") or {})),
                                            reverse=True)),
                   h3_law_rungs=tuple(sorted(law_rungs, reverse=True)),
                   flat_rungs=tuple(sorted((int(k) for k in (raw.get("gain_flat_ds") or {})),
                                           reverse=True)),
                   has_h3_law=applies,
                   flat_for_ds=(raw.get("gain_flat_ds") or {}).get(str(ds)))

    def clean_block(self, row: dict, requested_ds: int | None) -> dict | None:
        """The clean-cell block this run composes from: the requested rung's, or the shipped one."""
        if requested_ds is not None:
            return (row.get("clean_ds") or {}).get(str(requested_ds))
        return row.get("clean_cell")


def _compose_cab_row(table: dict, candidates: list[dict], ds: int) -> dict | None:
    """Rebuild a cab row for `ds` from the asset's reference row + the per-DS path offset.

    `p_flat(cab, ds) = p_flat(cab off, ds) + C(asset) + offset(ds)`, and
    `reference_record(ds) = reference_record(ref) + p_flat(ref) - p_flat(ds)`.
    Returns None when the asset has never been compiled or the DS cell has no offset.
    """
    path = table.get("cab_path") or {}
    ref_ds = int(path.get("reference_ds", DEFAULT_DS))
    offset = (path.get("offset_db") or {}).get(str(ds))
    ref = next((r for r in candidates if int(r.get("ds", DEFAULT_DS)) == ref_ds), None)
    cell = next((c for c in (table.get("cells") or [])
                 if int(c.get("ds", DEFAULT_DS)) == ds), None)
    if offset is None or ref is None or cell is None:
        return None
    resp = ref.get("cab_response_db")
    if not resp or len(resp) != 256:
        return None
    p_flat = [0.0] + [round(cell["p_flat_db"][k] + resp[k] + offset[k], 6)
                      for k in range(1, 256)]
    ref_rec = ref["reference_record_db"]
    record = [0.0] + [round(ref_rec[k] + (ref["p_flat_db"][k] - p_flat[k]), 6)
                      for k in range(1, 256)]
    row = dict(ref)
    row.update({"id": f"{ref['id']}@composed{ds}", "ds": ds, "p_flat_db": p_flat,
                "reference_record_db": record, "composed": True,
                "measured_ds": ref_ds, "delivered": None,
                # the ordinary parameters must be the **target** cell's, not the reference
                # row's: the reference was compiled at `ref_ds`, and its `param_units` would
                # write the wrong `DistortionSense` into the rig.
                "param_units": cell.get("param_units") or ref.get("param_units")})
    return row


def _cab_row_from_raw(raw: dict, rate: int, ds: int, cab: str,
                      preset: Path | None = None,
                      asset_root: Path | None = None) -> dict | None:
    """The compiled cab row for this (`--cab`, asset, `--ds`) triple (exact legacy rules)."""
    from ..kemper import banks as br  # local import: the asset-bank reader is a sibling module

    if cab == "off":
        return None
    schema = raw.get("schema")
    if schema not in (TABLE_SCHEMA, *LEGACY_SCHEMAS):
        raise CalibrationError(f"table schema is {schema!r}, expected {TABLE_SCHEMA!r}")
    if int(raw.get("rate", -1)) != rate:
        raise CalibrationError(f"table rate is {raw.get('rate')}, this run is {rate}")
    cabs = raw.get("cabs") or []
    if not cabs:
        raise CalibrationError(
            "the table has no compiled cab rows; the table must be recompiled offline for "
            f"--cab-preset PATH at --ds {ds} (the compiler is a development activity, not "
            "part of this repository)")

    if cab == "flat":
        candidates = [r for r in cabs if r.get("kind") == "flat"]
        wanted = f"a flat-cab row (--cab flat) at --ds {ds}"
    else:
        if preset is None:
            raise CalibrationError("--cab on needs --cab-preset PATH (the cabinet asset to ship)")
        preset = Path(preset)
        if not preset.is_file():
            raise CalibrationError(f"cab preset not found: {preset}")
        sha = sha256_file(preset)
        candidates = [r for r in cabs if (r.get("asset") or {}).get("sha256") == sha]
        wanted = (f"a cab row for {preset.name} (sha256 {sha[:16]}) at --ds {ds}")

    at_ds = [r for r in candidates if int(r.get("ds", DEFAULT_DS)) == ds]
    composed = False
    if not at_ds:
        # Composition, not a refusal: the cab contribution C = p_flat(cab) - p_flat(cab off) is
        # asset-independent in its `--ds` drift (<= 0.009 dB rms), so a row compiled at the
        # table's reference DS plus the device's per-DS path offset reconstructs any other cell.
        composed_row = _compose_cab_row(raw, candidates, ds)
        if composed_row is None:
            have = ", ".join(f"{(r.get('asset') or {}).get('name', '?')}@ds{r.get('ds')}"
                             for r in candidates) or "none"
            supported = sorted({(r.get("asset") or {}).get("name", "?")
                                for r in cabs if r.get("kind") == "preset"})
            raise CalibrationError(
                f"{wanted}: no row and no composable path offset (the table has {have}, "
                f"cab_path offsets {(raw.get('cab_path') or {}).get('offset_db', {}).keys()}).\n"
                f"  Only a cabinet whose response was *measured* can be written into a rig; "
                f"this table has {', '.join(supported) or 'none'}.\n"
                f"  For any other cabinet, build with `--cab off` (the model's own cabinet, if it "
                f"has one, is baked into the record) and assign the cabinet on the device or in "
                f"Rig Manager -- see fixtures/README.md.")
        at_ds = [composed_row]
        composed = True
    row = dict(at_ds[0])
    for key in ("p_flat_db", "reference_record_db"):
        if key not in row or len(row[key]) != 256:
            raise CalibrationError(f"cab row {row.get('id')} is missing a 256-entry {key}")
    row["composed"] = composed
    row["measured_ds"] = int(row.get("measured_ds", row.get("ds", DEFAULT_DS)))
    row["level_offset_db"] = float(row.get("level_offset_db", 0.0))
    row["shelf_db"] = float(row.get("shelf_db", 0.0))
    row.setdefault("cabinet", dict(CAB_ON_PARAMS))
    asset = dict(row.get("asset") or {})
    if not asset.get("sha256") or not asset.get("path"):
        raise CalibrationError(f"cab row {row.get('id')} does not name its asset")
    row["preset_path"] = str(preset) if cab == "on" else (
        str(_resolve(asset["path"], asset_root)) if cab == "flat" else None)
    # the asset file must be the one the row was compiled from, block for block
    if row["preset_path"] is not None and not Path(row["preset_path"]).is_file():
        raise CalibrationError(f"the cab row's asset is missing: {row['preset_path']}")
    if row["preset_path"] is not None:
        try:
            blocks = br.asset_banks(row["preset_path"])
        except br.BuildError as exc:
            raise CalibrationError(f"the cab row's asset is not usable: {exc}") from exc
        for bank in (0x31, 0x41):
            want = (asset.get("blocks") or {}).get(f"0x{bank:02x}", {}).get("md5")
            got = hashlib.md5(blocks[bank]).hexdigest() if bank in blocks else None
            if want != got:
                raise CalibrationError(
                    f"{Path(row['preset_path']).name} 0x{bank:02x} md5 {got} differs from the "
                    f"compiled row's {want}; the asset changed after the row was compiled -- "
                    f"recompile that row offline (--cab-preset PATH, --ds {ds})")
    return row


def load_cab_row(path: Path, rate: int, ds: int, cab: str,
                 preset: Path | None = None,
                 asset_root: Path | None = None) -> dict | None:
    """Standalone cab-row loader (one parse per call); see `Calibration.cab_row`."""
    path = Path(path)
    raw = json.loads(path.read_text())
    return _cab_row_from_raw(raw, rate, ds, cab, preset, asset_root)


def _drive_row_from_raw(raw: dict, table_name: str, rate: int, ds: int, drive: str,
                        cab_row: dict | None) -> tuple[dict | None, dict | None]:
    """The compiled row for one pre-shaper drive shape (`0x11`), or (None, None) for `flat`."""
    if drive == DRIVE_FLAT:
        return None, None
    entries = [d for d in (raw.get("drives") or []) if d.get("id") == drive]
    if not entries:
        have = ", ".join(sorted(d.get("id", "?") for d in (raw.get("drives") or []))) or "none"
        raise CalibrationError(
            f"drive {drive!r} is not in {table_name} (compiled: {have}); "
            f"`{DRIVE_FLAT}` is the default and needs no row")
    entry = entries[0]
    bins = entry.get("bins_db") or []
    if len(bins) != 256:
        raise CalibrationError(f"drive row {drive!r} does not carry 256 bins_db")
    want_asset = (cab_row or {}).get("asset", {}).get("sha256")
    want_kind = "caboff" if cab_row is None else cab_row.get("kind")
    rows = [r for r in (entry.get("rows") or [])
            if int(r.get("ds", DEFAULT_DS)) == ds
            and r.get("kind") == want_kind
            and (want_asset is None or r.get("asset_sha256") == want_asset)]
    if not rows:
        raise CalibrationError(
            f"drive {drive!r} has no compiled row for --ds {ds} on the "
            f"{'cab-off' if cab_row is None else (cab_row.get('kind') + ' cab')} path; the table "
            f"must be recompiled offline for --drive {drive} --ds {ds}"
            + ("" if cab_row is None else " --cab-preset PATH"))
    row = dict(rows[0])
    for key in ("p_flat_db", "reference_record_db"):
        if key not in row or len(row[key]) != 256:
            raise CalibrationError(f"drive row {row.get('id')} is missing a 256-entry {key}")
    if float(row.get("level_offset_db", 0.0)) != 0.0 or float(row.get("shelf_db", 0.0)) != 0.0:
        raise CalibrationError(f"drive row {row.get('id')} carries an offset/shelf; the drive rows are "
                               f"compiled at the fixed 0 dB rule")
    return entry, row


def load_drive_row(table_path: Path, rate: int, ds: int, drive: str,
                   cab_row: dict | None) -> tuple[dict, dict] | tuple[None, None]:
    """Standalone drive-row loader (one parse per call); see `Calibration.drive_row`."""
    table_path = Path(table_path)
    raw = json.loads(table_path.read_text())
    return _drive_row_from_raw(raw, table_path.name, rate, ds, drive, cab_row)


def _default_cab_preset_from_raw(raw: dict, ds: int,
                                 asset_root: Path | None = None) -> Path | None:
    """The compiled cab asset `--cab auto` ships: `DEFAULT_CAB_ASSET`, else the first preset row.

    Public checkouts carry both generated first-party presets in
    `calibration/assets` (`synthetic-generic-4x12-v1.kpreset` and
    `synthetic-flat-control.kpreset`), so the default normally resolves on disk.
    Returns None when the selected preset row or its asset file is **not on disk**
    (for example a checkout missing a shipped asset or an older table naming a
    user-supplied preset). `auto` then builds a Direct-Amp rig with the model's own cabinet
    baked into the record, which is the valid path for a cabinet-in NAM; an explicit `--cab on
    --cab-preset` still refuses a missing or incompatible asset instead of substituting one.
    """
    rows = [r for r in (raw.get("cabs") or []) if r.get("kind") == "preset"]
    if not rows:
        return None
    rows.sort(key=lambda r: int(r.get("ds", DEFAULT_DS)) != int(ds))
    named = [r for r in rows if (r.get("asset") or {}).get("name") == DEFAULT_CAB_ASSET]
    pick = (named or rows)[0]
    path = (pick.get("asset") or {}).get("path")
    resolved = _resolve(path, asset_root) if path else None
    return resolved if resolved is not None and resolved.is_file() else None


def default_cab_preset(table_path: Path, ds: int,
                       asset_root: Path | None = None) -> Path | None:
    """Standalone default-preset lookup (one parse per call); see `Calibration.default_cab_preset`."""
    return _default_cab_preset_from_raw(json.loads(Path(table_path).read_text()),
                                        ds, asset_root)


@dataclass(frozen=True)
class Calibration:
    """One conversion's calibrated data: a single parsed table and its selections.

    `row` is the validated cell row for this run's `--ds`. Treat source rows as
    immutable; take `copy_row()` for per-attempt overrides so nested parameter
    lists are never shared between candidates.
    """

    source_path: Path
    rate: int
    ds: int
    row: dict
    capabilities: Capabilities
    _raw: dict = field(repr=False)

    @classmethod
    def load(cls, path: Path, rate: int, ds: int = DEFAULT_DS) -> Calibration:
        path = Path(path)
        if not path.is_file():
            raise CalibrationError(f"characterisation table not found: {path}")
        raw = json.loads(path.read_text())
        row = _validate_cell(raw, rate, ds)
        return cls(source_path=path, rate=rate, ds=ds, row=row,
                   capabilities=Capabilities.from_raw(raw, ds), _raw=raw)

    def cab_row(self, cab: str, preset: Path | None = None,
                asset_root: Path | None = None) -> dict | None:
        """The compiled cab row for this run's (`--cab`, asset) — from the shared parse."""
        return _cab_row_from_raw(self._raw, self.rate, self.ds, cab, preset, asset_root)

    def default_cab_preset(self, asset_root: Path | None = None) -> Path | None:
        """The compiled cab asset this run's `--cab auto` ships — from the shared parse,
        so an automatic conversion reads the table exactly once."""
        return _default_cab_preset_from_raw(self._raw, self.ds, asset_root)

    def drive_row(self, drive: str,
                  cab_row: dict | None) -> tuple[dict | None, dict | None]:
        """The compiled drive row for this run's `--drive` — from the shared parse."""
        return _drive_row_from_raw(self._raw, self.source_path.name,
                                   self.rate, self.ds, drive, cab_row)

    def copy_row(self) -> dict:
        """A deep copy of the cell row: per-attempt overrides never touch source rows."""
        return copy.deepcopy(self.row)

    def at_ds(self, ds: int) -> Calibration:
        """A sibling bundle for another `--ds` rung from the same parse.

        The selection sequence may need a different rung (the hot-clean retry); the
        raw table is parsed once per conversion and re-validated per rung, so no
        attempt re-reads the file."""
        return Calibration(source_path=self.source_path, rate=self.rate, ds=int(ds),
                           row=_validate_cell(self._raw, self.rate, int(ds)),
                           capabilities=Capabilities.from_raw(self._raw, int(ds)),
                           _raw=self._raw)


# --------------------------------------------------------------------------- predictor asset loader
PREDICTOR_SCHEMA = "nam2krig.dense.predictor.v1"


SCHEMA_VERSION = 1


ASSET_VERSION = "dense-predictor-v1"


ASSET_FILENAME = "dense_predictor_v1.json"


CALIBRATION_REVISION = "dense-predictor-rev1"


PROTOCOL_VERSION = "flat-di441-open-gate-44k1/v1"


PROTOCOL_SHA256 = "7800ccac9d2702c8f4e19cc2470d5a61a3f93722ca5d71b00bae621cf3e0f5d2"


PROTOCOL_DESCRIPTION = "DI441 open-gate 44.1 kHz flat driven-minus-neutral power response"


FREQUENCY_FORMULA = "k * 44100 / 512"


INPUT_COUNT = len(KNEE_BINS)  # 40


OUTPUT_COUNT = BIN_COUNT  # 256


UNITS: dict[str, str] = {
    "basis_drives": "dB decoded 0x11 drive bins 2..41",
    "basis_responses": "dB power driven-minus-neutral bins 0..255",
    "central_slopes": (
        "dB output power per dB decoded drive input; rows input bins 2..41, "
        "columns output bins 0..255"
    ),
}


BETWEEN_KNOT_RULE = "linear_blend_of_endpoint_predictions_in_effective_gain"


OUT_OF_RANGE_RULE = "nearest_same_route_boundary_estimate_preserve_requested_controls"


DS_REGIME_RULE = "warn_and_estimate_never_rewrite_controls"


UNVALIDATED_FOR_F = (
    "between_knot_effective_gain",
    "out_of_domain_boundary_estimate",
    "ds_regime_boundary_crossing",
)


SOLVER_NAME = "simplex_nonnegative_least_squares"


SOLVER_METHOD = "primal_active_set_qp"


SOLVER_OBJECTIVE = "minimize_sum_squared_residual_over_40_decoded_drive_inputs"


SOLVER_CONSTRAINTS = "weights >= 0 and sum(weights) = 1"


SOLVER_TOLERANCE = 1.0e-12


LARGE_RESIDUAL_METRIC = "max_abs_db_over_40_inputs"


LARGE_RESIDUAL_WARN_DB = 2.0


LARGE_RESIDUAL_ACTION = "warn_and_continue"


LARGE_RESIDUAL_NOTE = (
    "Diagnostic warning only; 2 dB and 5 dB groups are research diagnostics, "
    "never rejection or coverage thresholds."
)


VALIDATION_EXACT_KNOTS = "validated_on_frozen_implementation_records"


VALIDATION_UNVALIDATED = "unvalidated_for_f"


ROUTE_NAMES = ("C80", "Direct")


PACKAGED_RESOURCE_PACKAGE = "nam2krig.calibration"


PACKAGED_RESOURCE_NAME = f"{PACKAGED_RESOURCE_PACKAGE}/assets/{ASSET_FILENAME}"


APPROVED_ASSET_SHA256: str | None = "cc4a9265430e0dc24b68f87f66baa78047323fa0437448cff480f24ff4ca4ec3"


_FORBIDDEN_TEXT = (
    "out" + "/" + "research", "handover" + "/", "/" + "Users" + "/",
    "\\" + "Users" + "\\", "." + "krig", "." + "nam", "." + "wav",
    "." + "kpreset", "zamphenom", "render" + "_krig", "native" + "_render",
    "sealed_" + "holdout", "sealed_" + "validation", "http" + "://", "https" + "://",
)


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:/;()+*=-]+$")


class PredictorCalibrationError(DenseCalibrationError):
    """Missing, malformed, non-canonical, corrupt or unsupported asset."""


class PredictorCalibrationMissingError(PredictorCalibrationError):
    """The requested calibration resource/file does not exist (not out-of-domain)."""

    kind = "missing_calibration_file"

    def __init__(self, location: str, message: str | None = None):
        self.location = str(location)
        self.missing_path = self.location
        super().__init__(message or f"predictor calibration asset not found: {self.location}")


@dataclass(frozen=True, kw_only=True)
class OperatingPointMetadata:
    effective_gain: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int

    @property
    def ds_regime(self) -> str:
        return "base" if self.ds == DS_BASE else "shifted"

    def as_dict(self) -> dict[str, int]:
        return {
            "effective_gain": self.effective_gain,
            "written_gain": self.written_gain,
            "ds": self.ds,
            "definition": self.definition,
            "amp_volume": self.amp_volume,
            "rig_volume": self.rig_volume,
            "gate": self.gate,
            "unit_1408_0": self.unit_1408_0,
        }


@dataclass(frozen=True, kw_only=True)
class DensePredictorKnot:
    operating: OperatingPointMetadata
    basis_count: int
    input_count: int
    output_count: int
    basis_drives: tuple[tuple[float, ...], ...]
    basis_responses: tuple[tuple[float, ...], ...]
    central_slopes: tuple[tuple[float, ...], ...]
    basis_drives_sha256: str
    basis_responses_sha256: str
    central_slopes_sha256: str

    @property
    def effective_gain(self) -> int:
        return self.operating.effective_gain

    @property
    def written_gain(self) -> int:
        return self.operating.written_gain

    @property
    def ds(self) -> int:
        return self.operating.ds

    @property
    def definition(self) -> int:
        return self.operating.definition


@dataclass(frozen=True, kw_only=True)
class DensePredictorRoute:
    route: str
    knot_count: int
    knots: tuple[DensePredictorKnot, ...]

    def knot(self, effective_gain: int) -> DensePredictorKnot | None:
        return next((k for k in self.knots if k.effective_gain == effective_gain), None)

    @property
    def min_effective_gain(self) -> int:
        return self.knots[0].effective_gain

    @property
    def max_effective_gain(self) -> int:
        return self.knots[-1].effective_gain


@dataclass(frozen=True, kw_only=True)
class PredictorUnits:
    basis_drives: str
    basis_responses: str
    central_slopes: str


@dataclass(frozen=True, kw_only=True)
class PredictorProtocol:
    version: str
    sha256: str
    description: str
    stimulus_sha256: str


@dataclass(frozen=True, kw_only=True)
class PredictorInterpolation:
    between_knots: str
    out_of_range: str
    ds_regime_boundary: str
    unvalidated_for_f: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class PredictorSolver:
    name: str
    method: str
    objective: str
    constraints: str
    tolerance: float


@dataclass(frozen=True, kw_only=True)
class PredictorWarningPolicy:
    large_residual_metric: str
    large_residual_warn_db: float
    large_residual_action: str
    note: str


@dataclass(frozen=True, kw_only=True)
class PredictorValidationNotes:
    exact_knots: str
    between_knots: str
    out_of_domain_boundary: str


@dataclass(frozen=True, kw_only=True)
class DensePredictorAsset:
    schema: str
    schema_version: int
    asset_version: str
    calibration_revision: str
    binary_rate_hz: int
    bins: int
    input_bins: tuple[int, ...]
    frequency_formula: str
    units: PredictorUnits
    protocol: PredictorProtocol
    interpolation: PredictorInterpolation
    solver: PredictorSolver
    warning_policy: PredictorWarningPolicy
    validation: PredictorValidationNotes
    routes: Mapping[str, DensePredictorRoute]
    asset_sha256: str


def _canonical_bytes(data: Any) -> bytes:
    try:
        text = json.dumps(data, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PredictorCalibrationError(f"asset is not finite JSON data: {exc}") from exc
    return (text + "\n").encode("utf-8")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise PredictorCalibrationError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _reject_constant(value: str) -> Any:
    raise PredictorCalibrationError(f"nonfinite JSON constant {value!r} is not allowed")


def _parse_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise PredictorCalibrationError(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise PredictorCalibrationError(f"nonfinite JSON number {text!r} is not allowed")
    return value


def _parse_strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PredictorCalibrationError(f"asset is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicates,
                          parse_constant=_reject_constant, parse_float=_parse_finite)
    except PredictorCalibrationError:
        raise
    except (ValueError, TypeError) as exc:
        raise PredictorCalibrationError(f"asset JSON is invalid: {exc}") from exc


def _require_exact_keys(obj: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise PredictorCalibrationError(f"{label} must be an object")
    actual = set(obj.keys())
    if actual != set(keys):
        missing = sorted(set(keys) - actual)
        extra = sorted(str(k) for k in actual - set(keys))
        raise PredictorCalibrationError(f"{label} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _assert_int(value: Any, label: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PredictorCalibrationError(f"{label} must be an integer")
    if nonnegative and value < 0:
        raise PredictorCalibrationError(f"{label} must be >= 0")
    return int(value)


def _assert_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PredictorCalibrationError(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise PredictorCalibrationError(f"{label} is not finite") from exc
    if not math.isfinite(out):
        raise PredictorCalibrationError(f"{label} must be finite")
    return out


def _assert_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise PredictorCalibrationError(f"{label} must be a lowercase 64-char sha256")
    return value


def _assert_text(value: Any, label: str, *, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise PredictorCalibrationError(f"{label} must be a non-empty bounded string")
    if not _SAFE_LABEL.match(value):
        raise PredictorCalibrationError(f"{label} contains unsupported characters")
    lower = value.lower()
    for needle in _FORBIDDEN_TEXT:
        if needle.lower() in lower:
            raise PredictorCalibrationError(f"{label} leaks a private/forbidden reference")
    return value


def _coerce_matrix(value: Any, rows: int, cols: int, label: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise PredictorCalibrationError(f"{label} must be a {rows}x{cols} matrix")
    out: list[tuple[float, ...]] = []
    for i, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise PredictorCalibrationError(f"{label}[{i}] must have exactly {cols} finite numbers")
        out.append(tuple(_assert_float(v, f"{label}[{i}][{j}]") for j, v in enumerate(row)))
    return tuple(out)


def _matrix_sha256_f64le(rows: Sequence[Sequence[float]]) -> str:
    h = hashlib.sha256()
    for row in rows:
        h.update(struct.pack(f"<{len(row)}d", *(float(v) for v in row)))
    return h.hexdigest()


def matrix_sha256_f64le(rows: Sequence[Sequence[float]]) -> str:
    """Public deterministic row-major little-endian float64 digest."""
    return _matrix_sha256_f64le(rows)


_ROOT_KEYS = frozenset({
    "schema", "schema_version", "asset_version", "calibration_revision",
    "binary_rate_hz", "bins", "input_bins", "frequency_formula", "units", "protocol",
    "interpolation", "solver", "warning_policy", "validation", "routes",
})


_UNITS_KEYS = frozenset({"basis_drives", "basis_responses", "central_slopes"})


_PROTOCOL_KEYS = frozenset({"version", "sha256", "description", "stimulus_sha256"})


_INTERPOLATION_KEYS = frozenset({"between_knots", "out_of_range", "ds_regime_boundary",
                                 "unvalidated_for_f"})


_SOLVER_KEYS = frozenset({"name", "method", "objective", "constraints", "tolerance"})


_WARNING_KEYS = frozenset({"large_residual_metric", "large_residual_warn_db",
                           "large_residual_action", "note"})


_VALIDATION_KEYS = frozenset({"exact_knots", "between_knots", "out_of_domain_boundary"})


_ROUTE_KEYS = frozenset({"route", "knot_count", "knots"})


_KNOT_KEYS = frozenset({
    "effective_gain", "written_gain", "ds", "definition", "amp_volume", "rig_volume",
    "gate", "unit_1408_0", "basis_count", "input_count", "output_count",
    "basis_drives", "basis_responses", "central_slopes",
    "basis_drives_sha256", "basis_responses_sha256", "central_slopes_sha256",
})


_PARTS_KNOT_KEYS = frozenset({"effective_gain", "basis_drives", "basis_responses",
                              "central_slopes"})


def _validate_metadata(data: Mapping[str, Any]) -> None:
    if data["schema"] != PREDICTOR_SCHEMA:
        raise PredictorCalibrationError(f"schema must be {PREDICTOR_SCHEMA!r}")
    if _assert_int(data["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise PredictorCalibrationError(f"schema_version must be {SCHEMA_VERSION}")
    if data["asset_version"] != ASSET_VERSION:
        raise PredictorCalibrationError(f"asset_version must be {ASSET_VERSION!r}")
    revision = data["calibration_revision"]
    if not isinstance(revision, str) or not revision or len(revision) > 100:
        raise PredictorCalibrationError("calibration_revision must be a non-empty bounded string")
    if not re.match(r"^[A-Za-z0-9_.-]+$", revision):
        raise PredictorCalibrationError("calibration_revision contains unsupported characters")
    if _assert_int(data["binary_rate_hz"], "binary_rate_hz") != BINARY_RATE_HZ:
        raise PredictorCalibrationError(f"binary_rate_hz must be {BINARY_RATE_HZ}")
    if _assert_int(data["bins"], "bins") != BIN_COUNT:
        raise PredictorCalibrationError(f"bins must be {BIN_COUNT}")
    ib = data["input_bins"]
    if (not isinstance(ib, list) or len(ib) != INPUT_COUNT
            or any(isinstance(v, bool) or not isinstance(v, int) for v in ib)
            or tuple(ib) != KNEE_BINS):
        raise PredictorCalibrationError("input_bins must be exactly [2..41]")
    if data["frequency_formula"] != FREQUENCY_FORMULA:
        raise PredictorCalibrationError("frequency_formula mismatch")

    units = _require_exact_keys(data["units"], _UNITS_KEYS, "units")
    for key, want in UNITS.items():
        if units[key] != want:
            raise PredictorCalibrationError(f"units.{key} mismatch")
    protocol = _require_exact_keys(data["protocol"], _PROTOCOL_KEYS, "protocol")
    if protocol["version"] != PROTOCOL_VERSION:
        raise PredictorCalibrationError("protocol.version mismatch")
    if _assert_sha(protocol["sha256"], "protocol.sha256") != PROTOCOL_SHA256:
        raise PredictorCalibrationError("protocol.sha256 does not match frozen protocol")
    if protocol["description"] != PROTOCOL_DESCRIPTION:
        raise PredictorCalibrationError("protocol.description mismatch")
    if _assert_sha(protocol["stimulus_sha256"], "protocol.stimulus_sha256") != DI_SHA256:
        raise PredictorCalibrationError("protocol.stimulus_sha256 mismatch")

    interp = _require_exact_keys(data["interpolation"], _INTERPOLATION_KEYS, "interpolation")
    if interp["between_knots"] != BETWEEN_KNOT_RULE:
        raise PredictorCalibrationError("interpolation.between_knots mismatch")
    if interp["out_of_range"] != OUT_OF_RANGE_RULE:
        raise PredictorCalibrationError("interpolation.out_of_range mismatch")
    if interp["ds_regime_boundary"] != DS_REGIME_RULE:
        raise PredictorCalibrationError("interpolation.ds_regime_boundary mismatch")
    uf = interp["unvalidated_for_f"]
    if (not isinstance(uf, list) or len(uf) != len(UNVALIDATED_FOR_F)
            or any(not isinstance(v, str) for v in uf)
            or tuple(uf) != UNVALIDATED_FOR_F):
        raise PredictorCalibrationError("interpolation.unvalidated_for_f mismatch")

    solver = _require_exact_keys(data["solver"], _SOLVER_KEYS, "solver")
    if solver["name"] != SOLVER_NAME:
        raise PredictorCalibrationError("solver.name mismatch")
    if solver["method"] != SOLVER_METHOD:
        raise PredictorCalibrationError("solver.method mismatch")
    if solver["objective"] != SOLVER_OBJECTIVE:
        raise PredictorCalibrationError("solver.objective mismatch")
    if solver["constraints"] != SOLVER_CONSTRAINTS:
        raise PredictorCalibrationError("solver.constraints mismatch")
    tol = _assert_float(solver["tolerance"], "solver.tolerance")
    if tol != SOLVER_TOLERANCE:
        raise PredictorCalibrationError("solver.tolerance mismatch")

    wp = _require_exact_keys(data["warning_policy"], _WARNING_KEYS, "warning_policy")
    if wp["large_residual_metric"] != LARGE_RESIDUAL_METRIC:
        raise PredictorCalibrationError("warning_policy.large_residual_metric mismatch")
    thr = _assert_float(wp["large_residual_warn_db"], "warning_policy.large_residual_warn_db")
    if not 0.0 < thr <= 100.0:
        raise PredictorCalibrationError("warning_policy.large_residual_warn_db out of range")
    if wp["large_residual_action"] != LARGE_RESIDUAL_ACTION:
        raise PredictorCalibrationError("warning_policy.large_residual_action mismatch")
    if wp["note"] != LARGE_RESIDUAL_NOTE:
        raise PredictorCalibrationError("warning_policy.note mismatch")

    notes = _require_exact_keys(data["validation"], _VALIDATION_KEYS, "validation")
    if notes["exact_knots"] != VALIDATION_EXACT_KNOTS:
        raise PredictorCalibrationError("validation.exact_knots mismatch")
    if notes["between_knots"] != VALIDATION_UNVALIDATED:
        raise PredictorCalibrationError("validation.between_knots mismatch")
    if notes["out_of_domain_boundary"] != VALIDATION_UNVALIDATED:
        raise PredictorCalibrationError("validation.out_of_domain_boundary mismatch")


def _validate_knot(raw: Any, route: str, index: int) -> DensePredictorKnot:
    label = f"routes.{route}.knots[{index}]"
    k = _require_exact_keys(raw, _KNOT_KEYS, label)
    E = _assert_int(k["effective_gain"], f"{label}.effective_gain")
    if not (LAW_DOMAIN_START <= E <= LAW_DOMAIN_END) or E >= DS_SATURATION_START_E:
        raise PredictorCalibrationError(f"{label}.effective_gain outside non-saturated law domain")
    law = law_at(E)
    written = _assert_int(k["written_gain"], f"{label}.written_gain")
    ds = _assert_int(k["ds"], f"{label}.ds")
    definition = _assert_int(k["definition"], f"{label}.definition")
    amp_volume = _assert_int(k["amp_volume"], f"{label}.amp_volume")
    rig_volume = _assert_int(k["rig_volume"], f"{label}.rig_volume")
    gate = _assert_int(k["gate"], f"{label}.gate")
    unit = _assert_int(k["unit_1408_0"], f"{label}.unit_1408_0")
    if written != law.written_gain:
        raise PredictorCalibrationError(f"{label}.written_gain does not match frozen law")
    if ds != law.ds:
        raise PredictorCalibrationError(f"{label}.ds does not match frozen law")
    if definition != FIXED_DEFINITION:
        raise PredictorCalibrationError(f"{label}.definition must be {FIXED_DEFINITION}")
    if amp_volume != FIXED_AMP_VOLUME:
        raise PredictorCalibrationError(f"{label}.amp_volume must be {FIXED_AMP_VOLUME}")
    if rig_volume != FIXED_RIG_VOLUME:
        raise PredictorCalibrationError(f"{label}.rig_volume must be {FIXED_RIG_VOLUME}")
    if gate != MEASUREMENT_GATE_OPEN:
        raise PredictorCalibrationError(f"{label}.gate must be open measurement gate 0")
    if unit != UNIT_1408_0_EXPECTED:
        raise PredictorCalibrationError(f"{label}.unit_1408_0 must be 1")

    basis_count = _assert_int(k["basis_count"], f"{label}.basis_count")
    input_count = _assert_int(k["input_count"], f"{label}.input_count")
    output_count = _assert_int(k["output_count"], f"{label}.output_count")
    if basis_count < 1:
        raise PredictorCalibrationError(f"{label}.basis_count must be >= 1")
    if input_count != INPUT_COUNT:
        raise PredictorCalibrationError(f"{label}.input_count must be {INPUT_COUNT}")
    if output_count != OUTPUT_COUNT:
        raise PredictorCalibrationError(f"{label}.output_count must be {OUTPUT_COUNT}")
    drives = _coerce_matrix(k["basis_drives"], basis_count, INPUT_COUNT,
                            f"{label}.basis_drives")
    responses = _coerce_matrix(k["basis_responses"], basis_count, OUTPUT_COUNT,
                               f"{label}.basis_responses")
    slopes = _coerce_matrix(k["central_slopes"], INPUT_COUNT, OUTPUT_COUNT,
                            f"{label}.central_slopes")
    dsha = _assert_sha(k["basis_drives_sha256"], f"{label}.basis_drives_sha256")
    rsha = _assert_sha(k["basis_responses_sha256"], f"{label}.basis_responses_sha256")
    ssha = _assert_sha(k["central_slopes_sha256"], f"{label}.central_slopes_sha256")
    if dsha != _matrix_sha256_f64le(drives):
        raise PredictorCalibrationError(f"{label}.basis_drives_sha256 mismatch")
    if rsha != _matrix_sha256_f64le(responses):
        raise PredictorCalibrationError(f"{label}.basis_responses_sha256 mismatch")
    if ssha != _matrix_sha256_f64le(slopes):
        raise PredictorCalibrationError(f"{label}.central_slopes_sha256 mismatch")
    if any(row[0] != 0.0 for row in responses):
        raise PredictorCalibrationError(f"{label}.basis_responses DC bin 0 must be 0.0 dB")
    if any(row[0] != 0.0 for row in slopes):
        raise PredictorCalibrationError(f"{label}.central_slopes DC bin 0 must be 0.0 dB")
    return DensePredictorKnot(
        operating=OperatingPointMetadata(
            effective_gain=E, written_gain=written, ds=ds, definition=definition,
            amp_volume=amp_volume, rig_volume=rig_volume, gate=gate,
            unit_1408_0=unit),
        basis_count=basis_count, input_count=input_count, output_count=output_count,
        basis_drives=drives, basis_responses=responses, central_slopes=slopes,
        basis_drives_sha256=dsha, basis_responses_sha256=rsha,
        central_slopes_sha256=ssha)


def _validate_route(raw: Any, route: str) -> DensePredictorRoute:
    label = f"routes.{route}"
    r = _require_exact_keys(raw, _ROUTE_KEYS, label)
    if r["route"] != route:
        raise PredictorCalibrationError(f"{label}.route must match key {route!r}")
    knot_count = _assert_int(r["knot_count"], f"{label}.knot_count")
    knots_raw = r["knots"]
    if not isinstance(knots_raw, list) or not knots_raw or len(knots_raw) != knot_count:
        raise PredictorCalibrationError(f"{label}.knots count mismatch")
    knots: list[DensePredictorKnot] = []
    prev: int | None = None
    for index, item in enumerate(knots_raw):
        knot = _validate_knot(item, route, index)
        if prev is not None and knot.effective_gain <= prev:
            raise PredictorCalibrationError(
                f"{label}.knots effective_gain must be strictly ascending")
        prev = knot.effective_gain
        knots.append(knot)
    return DensePredictorRoute(route=route, knot_count=knot_count, knots=tuple(knots))


def validate_predictor_asset(data: Any) -> DensePredictorAsset:
    """Validate an asset mapping and return immutable typed records (no disk I/O)."""
    if isinstance(data, DensePredictorAsset):
        return data
    root = _require_exact_keys(data, _ROOT_KEYS, "predictor asset")
    _validate_metadata(root)
    routes_raw = root["routes"]
    if (not isinstance(routes_raw, Mapping)
            or set(routes_raw.keys()) != set(ROUTE_NAMES)):
        raise PredictorCalibrationError("routes must contain exactly C80 and Direct")
    routes = {name: _validate_route(routes_raw[name], name) for name in ROUTE_NAMES}
    digest = hashlib.sha256(_canonical_bytes(root)).hexdigest()
    return DensePredictorAsset(
        schema=PREDICTOR_SCHEMA, schema_version=SCHEMA_VERSION, asset_version=ASSET_VERSION,
        calibration_revision=root["calibration_revision"],
        binary_rate_hz=BINARY_RATE_HZ, bins=BIN_COUNT, input_bins=KNEE_BINS,
        frequency_formula=FREQUENCY_FORMULA,
        units=PredictorUnits(**{k: root["units"][k] for k in UNITS}),
        protocol=PredictorProtocol(
            version=root["protocol"]["version"], sha256=root["protocol"]["sha256"],
            description=root["protocol"]["description"],
            stimulus_sha256=root["protocol"]["stimulus_sha256"]),
        interpolation=PredictorInterpolation(
            between_knots=root["interpolation"]["between_knots"],
            out_of_range=root["interpolation"]["out_of_range"],
            ds_regime_boundary=root["interpolation"]["ds_regime_boundary"],
            unvalidated_for_f=tuple(root["interpolation"]["unvalidated_for_f"])),
        solver=PredictorSolver(
            name=root["solver"]["name"], method=root["solver"]["method"],
            objective=root["solver"]["objective"],
            constraints=root["solver"]["constraints"],
            tolerance=float(root["solver"]["tolerance"])),
        warning_policy=PredictorWarningPolicy(
            large_residual_metric=root["warning_policy"]["large_residual_metric"],
            large_residual_warn_db=float(root["warning_policy"]["large_residual_warn_db"]),
            large_residual_action=root["warning_policy"]["large_residual_action"],
            note=root["warning_policy"]["note"]),
        validation=PredictorValidationNotes(**{k: root["validation"][k] for k in _VALIDATION_KEYS}),
        routes=routes, asset_sha256=digest)


def serialize_predictor_asset(data: Any) -> bytes:
    """Validate and serialize an asset as canonical UTF-8 JSON + one trailing LF."""
    validate_predictor_asset(data)
    return _canonical_bytes(data)


def load_predictor_asset_bytes(raw: bytes, expected_sha256: str | None = None) -> DensePredictorAsset:
    expected = APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _HEX64.match(expected.lower()):
        raise PredictorCalibrationError("predictor asset is not approved (no pinned sha256)")
    expected = expected.lower()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise PredictorCalibrationError(
            f"predictor asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _parse_strict_json(raw)
    if _canonical_bytes(parsed) != raw:
        raise PredictorCalibrationError(
            "predictor asset bytes are not canonical UTF-8 JSON with one trailing LF")
    asset = validate_predictor_asset(parsed)
    if asset.asset_sha256 != actual:
        raise PredictorCalibrationError("internal predictor asset digest mismatch")
    return asset


def load_predictor_asset(path: str | Path, expected_sha256: str | None = None) -> DensePredictorAsset:
    """Load a predictor asset from a file, distinguishing missing from corrupt."""
    p = Path(path)
    try:
        raw = p.read_bytes()
    except FileNotFoundError as exc:
        raise PredictorCalibrationMissingError(str(p)) from exc
    except OSError as exc:
        raise PredictorCalibrationError(f"predictor asset is unreadable: {exc}") from exc
    return load_predictor_asset_bytes(raw, expected_sha256)


def load_packaged_predictor_asset(expected_sha256: str | None = None) -> DensePredictorAsset:
    """Load the pinned asset from installed package resources (no checkout needed)."""
    try:
        resource = resources.files(PACKAGED_RESOURCE_PACKAGE).joinpath("assets", ASSET_FILENAME)
        raw = resource.read_bytes()
    except (ModuleNotFoundError, FileNotFoundError, IsADirectoryError, OSError) as exc:
        raise PredictorCalibrationMissingError(
            PACKAGED_RESOURCE_NAME,
            f"packaged predictor calibration resource missing: {PACKAGED_RESOURCE_NAME}") from exc
    return load_predictor_asset_bytes(raw, expected_sha256)


def _kernel_fields(E: int) -> dict[str, int]:
    law = law_at(E)
    return {
        "effective_gain": E,
        "written_gain": law.written_gain,
        "ds": law.ds,
        "definition": FIXED_DEFINITION,
        "amp_volume": FIXED_AMP_VOLUME,
        "rig_volume": FIXED_RIG_VOLUME,
        "gate": MEASUREMENT_GATE_OPEN,
        "unit_1408_0": UNIT_1408_0_EXPECTED,
    }


def build_predictor_asset(parts: Any) -> dict[str, Any]:
    """Assemble a complete predictor asset mapping from generic numerical parts.

    ``parts`` must be ``{"routes": {"C80": [knot, ...], "Direct": [knot, ...]}}``
    where each knot has exactly ``effective_gain``, ``basis_drives``,
    ``basis_responses`` and ``central_slopes``.  All metadata and hashes are
    filled from the frozen schema constants; caller text is never trusted for
    units, protocol, operating law or solver identity.
    """
    p = _require_exact_keys(parts, frozenset({"routes"}), "parts")
    routes_parts = p["routes"]
    if (not isinstance(routes_parts, Mapping)
            or set(routes_parts.keys()) != set(ROUTE_NAMES)):
        raise PredictorCalibrationError("parts.routes must contain exactly C80 and Direct")
    routes_out: dict[str, Any] = {}
    for route in ROUTE_NAMES:
        knot_items = routes_parts[route]
        if not isinstance(knot_items, (list, tuple)) or not knot_items:
            raise PredictorCalibrationError(f"parts.routes.{route} must be a non-empty list")
        parsed: list[tuple[int, dict[str, Any]]] = []
        for i, item in enumerate(knot_items):
            label = f"parts.routes.{route}[{i}]"
            kp = _require_exact_keys(item, _PARTS_KNOT_KEYS, label)
            E = _assert_int(kp["effective_gain"], f"{label}.effective_gain")
            if not (LAW_DOMAIN_START <= E <= LAW_DOMAIN_END) or E >= DS_SATURATION_START_E:
                raise PredictorCalibrationError(f"{label}.effective_gain outside non-saturated law domain")
            drives_raw = kp["basis_drives"]
            if not isinstance(drives_raw, (list, tuple)) or not drives_raw:
                raise PredictorCalibrationError(f"{label}.basis_drives must be a non-empty matrix")
            basis_count = len(drives_raw)
            drives = _coerce_matrix(drives_raw, basis_count, INPUT_COUNT,
                                    f"{label}.basis_drives")
            responses = _coerce_matrix(kp["basis_responses"], basis_count, OUTPUT_COUNT,
                                       f"{label}.basis_responses")
            slopes = _coerce_matrix(kp["central_slopes"], INPUT_COUNT, OUTPUT_COUNT,
                                    f"{label}.central_slopes")
            knot = {
                **_kernel_fields(E),
                "basis_count": basis_count,
                "input_count": INPUT_COUNT,
                "output_count": OUTPUT_COUNT,
                "basis_drives": [list(row) for row in drives],
                "basis_responses": [list(row) for row in responses],
                "central_slopes": [list(row) for row in slopes],
                "basis_drives_sha256": _matrix_sha256_f64le(drives),
                "basis_responses_sha256": _matrix_sha256_f64le(responses),
                "central_slopes_sha256": _matrix_sha256_f64le(slopes),
            }
            parsed.append((E, knot))
        parsed.sort(key=lambda pair: pair[0])
        if len({E for E, _ in parsed}) != len(parsed):
            raise PredictorCalibrationError(f"parts.routes.{route} has duplicate effective_gain")
        routes_out[route] = {
            "route": route,
            "knot_count": len(parsed),
            "knots": [knot for _, knot in parsed],
        }
    asset = {
        "schema": PREDICTOR_SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "asset_version": ASSET_VERSION,
        "calibration_revision": CALIBRATION_REVISION,
        "binary_rate_hz": BINARY_RATE_HZ,
        "bins": BIN_COUNT,
        "input_bins": list(KNEE_BINS),
        "frequency_formula": FREQUENCY_FORMULA,
        "units": dict(UNITS),
        "protocol": {
            "version": PROTOCOL_VERSION,
            "sha256": PROTOCOL_SHA256,
            "description": PROTOCOL_DESCRIPTION,
            "stimulus_sha256": DI_SHA256,
        },
        "interpolation": {
            "between_knots": BETWEEN_KNOT_RULE,
            "out_of_range": OUT_OF_RANGE_RULE,
            "ds_regime_boundary": DS_REGIME_RULE,
            "unvalidated_for_f": list(UNVALIDATED_FOR_F),
        },
        "solver": {
            "name": SOLVER_NAME,
            "method": SOLVER_METHOD,
            "objective": SOLVER_OBJECTIVE,
            "constraints": SOLVER_CONSTRAINTS,
            "tolerance": SOLVER_TOLERANCE,
        },
        "warning_policy": {
            "large_residual_metric": LARGE_RESIDUAL_METRIC,
            "large_residual_warn_db": LARGE_RESIDUAL_WARN_DB,
            "large_residual_action": LARGE_RESIDUAL_ACTION,
            "note": LARGE_RESIDUAL_NOTE,
        },
        "validation": {
            "exact_knots": VALIDATION_EXACT_KNOTS,
            "between_knots": VALIDATION_UNVALIDATED,
            "out_of_domain_boundary": VALIDATION_UNVALIDATED,
        },
        "routes": routes_out,
    }
    validate_predictor_asset(asset)
    return asset




# --------------------------------------------------------------------------- v2 single-cell calibration asset
V2_SCHEMA = "nam2krig.dense.v5"


V2_ASSET_VERSION = "single-cell-v5"


V2_ASSET_FILENAME = "dense_drive_v2.json"


V2_PROTOCOL_SHA256 = "e91aa74559031f983f7ebc5136a2af947cf856fb67f6a7307c8ad817b6dc4507"


ROUTE_INVARIANT_FINGERPRINTS: Mapping[str, str] = {
    "C80": "62900185744ab91c027911c42bbe4e627487e199dce808a0bb503994793f3e20",
    "Direct": "f2972a665b301af1267f038b2cf70767c44abd6b7124e9187c5f37a0ec067777",
}


ZERO_BANK_SHA256 = "bdc5a08d28daf32b802f5fd5376e2286a5e4e3bb1c3d169857daa7a970daebf4"


ROUTE_CAB_BANK_DIGESTS: Mapping[str, Mapping[str, str]] = {
    "C80": {
        "0x31": "45553bc88c9445e87424caaa1c4c7c84286296c6efcb37faf150865f3a487641",
        "0x41": "276afdc6ce663a40fde1d20e4c48e99f871a83fac3bc7a6e3df912a5cbee52ad",
    },
    "Direct": {"0x31": ZERO_BANK_SHA256, "0x41": ZERO_BANK_SHA256},
}


LAW_VERSION = "task85c-single-cell-law/v1"


LAW_DOMAIN_START = 2000


LAW_DOMAIN_END = 15000


DS_BASE = 8192


SHIFT_GAIN_REFERENCE = 12000


DS_NUMERATOR = 3072


DS_DENOMINATOR = 925


DS_MAX = 16383


DS_SATURATION_START_E = 14467


LAW_ROUNDING = "nearest_half_up_exact_rational_no_double_rounding"


LAW_WRITTEN_GAIN_RULE = "half_up(effective_gain - (ds - 8192) * 925 / 3072)"


FIXED_DEFINITION = 8192


FIXED_AMP_VOLUME = 7160


FIXED_RIG_VOLUME = 8192


MEASUREMENT_GATE_OPEN = 0


UNIT_1408_0_EXPECTED = 1


INTERPOLATION_RULES = {
    "knees": (
        "linear_in_effective_gain_between_adjacent_complete_knots;exact_knot_retained;"
        "refuse_holes_extrapolation_ds_regime_boundary_without_12000_anchor_and_saturation"
    ),
    "base": (
        "linear_in_effective_gain_between_adjacent_complete_knots;exact_knot_retained;"
        "refuse_holes_extrapolation_ds_regime_boundary_without_12000_anchor_and_saturation"
    ),
    "coefficients": (
        "linear_in_effective_gain_between_adjacent_coefficient_knots;exact_knot_retained;"
        "require_explicit_support_at_both_bracketing_knots;refuse_holes_extrapolation_"
        "ds_regime_boundary_without_12000_anchor_and_saturation;zero_drive_exact_zero"
    ),
}


SELECTION_INTERPOLATION_RULE = (
    "exact_complete_40_bin_knots_and_25_gain_steps_only_between_adjacent_complete_knots_"
    "with_no_incomplete_knot_between;tiebreak_round_rms_12_round_maxabs_12_lower_gain"
)


DELIVERY_POLICY = "delivery_stops_at_asset_max_and_before_ds_saturation_at_14467"


_GRID_SPECS: dict[str, dict[str, Any]] = {
    "C80": {
        "grid_version": "task87-base-ds8192-c80/v1",
        "complete_knots": [6000, 8000, 10000, 12000, 13500],
        "incomplete_knots": [
            {"gain": 4000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
            {"gain": 5000, "missing_bins": [2, 37],
             "reasons": {"multiple_knee_slope_crossings": 1, "window_not_settled": 1}},
        ],
    },
    "Direct": {
        "grid_version": "task87-base-ds8192-direct/v1",
        "complete_knots": [6000, 8000, 10000, 12000, 13500, 15000],
        "incomplete_knots": [
            {"gain": 4000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
            {"gain": 5000, "missing_bins": [2], "reasons": {"multiple_knee_slope_crossings": 1}},
        ],
    },
}


KNOWN_GRID_GAINS: dict[str, tuple[int, ...]] = {
    "C80": (4000, 5000, 6000, 8000, 10000, 12000, 13500),
    "Direct": (4000, 5000, 6000, 8000, 10000, 12000, 13500, 15000),
}


V2_APPROVED_ASSET_SHA256: str | None = "e93660120e2989a85ce2934b135ceab9cad92452f89c49ce8a215275e3a18010"


_v2_FORBIDDEN_TEXT = (
    "out" + "/" + "research", "handover" + "/", "/" + "Users" + "/",
    "\\" + "Users" + "\\", "." + "krig", "." + "nam", "." + "wav",
    "." + "kpreset", "zamphenom", "render" + "_krig", "native" + "_render",
    "sealed_" + "holdout", "sealed_" + "validation", "http" + "://", "https" + "://",
)


_v2_HEX64 = re.compile(r"^[0-9a-f]{64}$")


_v2_SAFE_LABEL = re.compile(r"^[A-Za-z0-9_.:/;()+*=-]+$")


class DenseAssetV2Error(ValueError):
    """Malformed, non-canonical, corrupt or unsupported v2 asset."""


@dataclass(frozen=True, kw_only=True)
class LawResult:
    E: int
    ds: int
    written_gain: int
    shift_target: int
    actual_shift_fraction: Fraction
    residual_exact: float
    residual_written_minus_12000: int
    ds_activated: bool
    ds_saturated: bool
    within_domain: bool


@dataclass(frozen=True, kw_only=True)
class V2SelectionKnot:
    gain: int
    complete: bool
    values_dbfs: tuple[float | None, ...]
    valid_mask: tuple[bool, ...]
    missing_bins: tuple[int, ...]
    reasons: Mapping[str, int]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2SelectionGrid:
    grid_version: str
    ds: int
    definition: int
    complete_knots: tuple[int, ...]
    incomplete_knots: tuple[tuple[int, tuple[int, ...], Mapping[str, int]], ...]
    knots: tuple[V2SelectionKnot, ...]
    interpolation_rule: str


@dataclass(frozen=True, kw_only=True)
class V2OperatingLaw:
    law_version: str
    domain_start: int
    domain_end: int
    ds_base: int
    shift_gain_reference: int
    ds_numerator: int
    ds_denominator: int
    ds_max: int
    ds_saturation_start_E: int
    rounding: str
    written_gain_rule: str
    delivery_max_E: int
    delivery_policy: str


@dataclass(frozen=True, kw_only=True)
class V2KneeKnot:
    E: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int
    values_dbfs: tuple[float, ...]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2BaseKnot:
    E: int
    written_gain: int
    ds: int
    definition: int
    amp_volume: int
    rig_volume: int
    gate: int
    unit_1408_0: int
    values_db: tuple[float, ...]
    curve_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2Support:
    kind: str
    version: str
    min_db: tuple[float, ...]
    max_db: tuple[float, ...]
    max_abs_first_difference_db: float
    max_l2_norm_db: float
    max_positive_mass_db: float
    max_negative_mass_db: float
    tolerance_db: float


@dataclass(frozen=True, kw_only=True)
class V2Provenance:
    origin: str
    weights_sha256_f64le: str
    training_digest: str
    response_digest: str


@dataclass(frozen=True, kw_only=True)
class V2CoefficientKnot:
    gain: int
    weights: tuple[tuple[float, ...], ...]
    support: V2Support
    provenance: V2Provenance


@dataclass(frozen=True, kw_only=True)
class V2TrainingProvenance:
    digests: Mapping[str, str]
    rows_by_knot: Mapping[str, int]
    overlap_documented: str


@dataclass(frozen=True, kw_only=True)
class V2DeepCutProvenance:
    dev_shape_ids: tuple[str, ...]
    measured_delta_digests: Mapping[str, str]
    fit_script_sha256: str
    asset_pin_sha256: str


@dataclass(frozen=True, kw_only=True)
class V2GainKnot:
    E: int
    correction_db: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class V2DeepCutTerm:
    name: str
    activation_formula: str
    alpha_constants: Mapping[str, float]
    m_low_first_bin: int
    m_low_last_bin: int
    m_tail_first_bin: int
    m_tail_last_bin: int
    taper_start_bin: int
    taper_end_bin: int
    taper_rule: str
    gain_interpolation_rule: str
    correction_db: tuple[float, ...]
    gain_knots: tuple[V2GainKnot, ...]
    provenance: V2DeepCutProvenance


@dataclass(frozen=True, kw_only=True)
class V2ShiftedSegmentPolicy:
    mode: str
    anchor_gain: int | None
    min_effective_gain: int | None
    max_effective_gain: int | None
    validation_digest: str | None
    decision: str


@dataclass(frozen=True, kw_only=True)
class V2CoefficientPolicy:
    status: str
    reason: str | None
    route_policy: str
    interpolation_rule: str
    knots: tuple[V2CoefficientKnot, ...]
    shifted_segment: V2ShiftedSegmentPolicy
    training_provenance: V2TrainingProvenance


@dataclass(frozen=True, kw_only=True)
class V2Route:
    route: str
    invariant_fingerprint: str
    cab_bank_digests: Mapping[str, str]
    selection_grid: V2SelectionGrid
    operating_law: V2OperatingLaw
    interpolation_rules: Mapping[str, str]
    knee_knots: tuple[V2KneeKnot, ...]
    base_knots: tuple[V2BaseKnot, ...]
    coefficient_policy: V2CoefficientPolicy


@dataclass(frozen=True, kw_only=True)
class DenseCalibrationV2:
    schema: str
    asset_version: str
    binary_rate_hz: int
    nam_rate_hz: int
    bins: int
    knee_bins: tuple[int, ...]
    taper_bins: tuple[int, ...]
    feature_scale_db: float
    feature_order: tuple[str, ...]
    support_tolerance_db: float
    protocol_sha256: str
    table_sha256: str
    c80_sha256: str
    di_sha256: str
    routes: Mapping[str, V2Route]
    deep_cut_corrections: tuple[V2DeepCutTerm, ...]
    asset_sha256: str


@dataclass(frozen=True, kw_only=True)
class SupportCheckV2:
    knot_gain: int
    passed: bool
    reason: str | None
    first_failing_coordinate: int | None
    actual_value: float | None
    limit_value: float | None
    actual_max_abs_first_difference_db: float
    actual_l2_norm_db: float


@dataclass(frozen=True, kw_only=True)
class DeltaPredictionV2:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    route: str
    effective_gain: int
    asset_sha256: str
    bracket: tuple[int, int, float] | None
    exact_gain: bool
    used_knots: tuple[int, ...]
    support_checks: tuple[SupportCheckV2, ...]
    feature_vector: tuple[float, ...] | None
    delta_db: tuple[float, ...] | None
    first_failing_coordinate: int | None
    deep_cut_activations: tuple[float, ...]
    deep_cut_activation: float


@dataclass(frozen=True, kw_only=True)
class ComponentPredictionV2:
    status: str
    reason: str | None
    reasons: tuple[str, ...]
    route: str
    effective_gain: int
    component: str
    asset_sha256: str
    bracket: tuple[int, int, float] | None
    exact_gain: bool
    used_knots: tuple[int, ...]
    values: tuple[float, ...] | None


def _v2_canonical_bytes(data: Any) -> bytes:
    try:
        text = json.dumps(data, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DenseAssetV2Error(f"asset is not finite JSON data: {exc}") from exc
    return (text + "\n").encode("utf-8")


def _v2_reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DenseAssetV2Error(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _v2_reject_constant(value: str) -> Any:
    raise DenseAssetV2Error(f"nonfinite JSON constant {value!r} is not allowed")


def _v2_parse_finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise DenseAssetV2Error(f"invalid JSON number {text!r}") from exc
    if not math.isfinite(value):
        raise DenseAssetV2Error(f"nonfinite JSON number {text!r} is not allowed")
    return value


def _v2_parse_strict_json(raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DenseAssetV2Error(f"asset is not valid UTF-8: {exc}") from exc
    try:
        return json.loads(text, object_pairs_hook=_v2_reject_duplicates,
                          parse_constant=_v2_reject_constant, parse_float=_v2_parse_finite)
    except DenseAssetV2Error:
        raise
    except (ValueError, TypeError) as exc:
        raise DenseAssetV2Error(f"asset JSON is invalid: {exc}") from exc


def _v2_require_exact_keys(obj: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise DenseAssetV2Error(f"{label} must be an object")
    actual = set(obj.keys())
    if actual != set(keys):
        missing = sorted(set(keys) - actual)
        extra = sorted(str(k) for k in actual - set(keys))
        raise DenseAssetV2Error(f"{label} keys mismatch (missing={missing}, extra={extra})")
    return obj


def _v2_assert_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DenseAssetV2Error(f"{label} must be a finite number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise DenseAssetV2Error(f"{label} is not finite") from exc
    if not math.isfinite(out):
        raise DenseAssetV2Error(f"{label} must be finite")
    return out


def _v2_assert_int(value: Any, label: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DenseAssetV2Error(f"{label} must be an integer")
    if nonnegative and value < 0:
        raise DenseAssetV2Error(f"{label} must be >= 0")
    return int(value)


def _v2_assert_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _v2_HEX64.match(value):
        raise DenseAssetV2Error(f"{label} must be a lowercase 64-char sha256")
    return value


def _v2_assert_text(value: Any, label: str, *, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value or len(value) > max_len:
        raise DenseAssetV2Error(f"{label} must be a non-empty bounded string")
    if not _v2_SAFE_LABEL.match(value):
        raise DenseAssetV2Error(f"{label} contains unsupported characters")
    lower = value.lower()
    for needle in _v2_FORBIDDEN_TEXT:
        if needle.lower() in lower:
            raise DenseAssetV2Error(f"{label} leaks a private/forbidden reference")
    return value


def _assert_float_list(value: Any, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise DenseAssetV2Error(f"{label} must have exactly {length} elements")
    return tuple(_v2_assert_float(v, f"{label}[{i}]") for i, v in enumerate(value))


def _assert_int_list(value: Any, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        raise DenseAssetV2Error(f"{label} must be a list of integers")
    return tuple(int(v) for v in value)


def _half_up(value: Fraction) -> int:
    if value < 0:
        raise DenseAssetV2Error("negative half-up value is not supported")
    return int((value + Fraction(1, 2)).__floor__())


def law_at(E: int) -> LawResult:
    """Exact frozen single-cell integer/rational law at effective Gain E."""
    if isinstance(E, bool) or not isinstance(E, int):
        raise DenseAssetV2Error("effective gain must be an integer")
    within = LAW_DOMAIN_START <= E <= LAW_DOMAIN_END
    shift_target = max(0, E - SHIFT_GAIN_REFERENCE)
    ds_raw = 0
    if shift_target:
        numerator = shift_target * DS_NUMERATOR
        ds_raw = _half_up(Fraction(numerator, DS_DENOMINATOR))
        ds = min(DS_MAX, DS_BASE + ds_raw)
        ds_raw_used = (DS_MAX - DS_BASE if ds == DS_MAX and ds_raw > DS_MAX - DS_BASE
                       else ds_raw)
        ds_num = ds_raw_used
        actual_shift = Fraction(ds_num * DS_DENOMINATOR, DS_NUMERATOR)
        written_gain = _half_up(Fraction(E) - actual_shift)
    else:
        ds = DS_BASE
        actual_shift = Fraction(0)
        written_gain = E
    residual = float(Fraction(written_gain) - actual_shift)
    return LawResult(
        E=E, ds=ds, written_gain=written_gain, shift_target=shift_target,
        actual_shift_fraction=actual_shift, residual_exact=residual,
        residual_written_minus_12000=written_gain - SHIFT_GAIN_REFERENCE,
        ds_activated=ds != DS_BASE, ds_saturated=ds == DS_MAX, within_domain=within,
    )


def curve_sha256(values: Sequence[float]) -> str:
    raw = json.dumps([float(v) for v in values], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def nullable_curve_sha256(values: Sequence[float | None]) -> str:
    raw = json.dumps([None if v is None else float(v) for v in values],
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def weights_sha256_f64le(weights: Sequence[Sequence[float]]) -> str:
    """SHA-256 over little-endian float64 (`<d`) weight bytes."""
    h = hashlib.sha256()
    for row in weights:
        for value in row:
            h.update(struct.pack("<d", float(value)))
    return h.hexdigest()


weights_sha256_f64be = weights_sha256_f64le


def default_selection_grid(route: str) -> dict[str, Any]:
    """Synthetic zero-filled grid with the exact route gaps (tests/build default)."""
    if route not in _GRID_SPECS:
        raise DenseAssetV2Error(f"unsupported route {route!r}")
    spec = _GRID_SPECS[route]
    complete = set(spec["complete_knots"])
    inc_by_gain = {x["gain"]: x for x in spec["incomplete_knots"]}
    knots_out = []
    for gain in sorted(KNOWN_GRID_GAINS[route]):
        if gain in complete:
            vals: list[float | None] = [0.0] * len(KNEE_BINS)
            mask = [True] * len(KNEE_BINS)
            missing: list[int] = []
            reasons: dict[str, int] = {}
            is_complete = True
        else:
            x = inc_by_gain[gain]
            vals = [None if k in x["missing_bins"] else 0.0 for k in KNEE_BINS]
            mask = [k not in x["missing_bins"] for k in KNEE_BINS]
            missing = list(x["missing_bins"])
            reasons = dict(x["reasons"])
            is_complete = False
        knots_out.append({
            "gain": gain, "complete": is_complete, "values_dbfs": vals,
            "valid_mask": mask, "missing_bins": missing, "reasons": reasons,
            "curve_sha256": nullable_curve_sha256(vals),
        })
    return {
        "grid_version": spec["grid_version"], "ds": DS_BASE, "definition": FIXED_DEFINITION,
        "complete_knots": list(spec["complete_knots"]),
        "incomplete_knots": [dict(x, missing_bins=list(x["missing_bins"]), reasons=dict(x["reasons"]))
                             for x in spec["incomplete_knots"]],
        "knots": knots_out,
        "interpolation_rule": SELECTION_INTERPOLATION_RULE,
    }


def default_operating_law(delivery_max_E: int) -> dict[str, Any]:
    return {
        "law_version": LAW_VERSION,
        "domain_start": LAW_DOMAIN_START, "domain_end": LAW_DOMAIN_END,
        "ds_base": DS_BASE, "shift_gain_reference": SHIFT_GAIN_REFERENCE,
        "ds_numerator": DS_NUMERATOR, "ds_denominator": DS_DENOMINATOR,
        "ds_max": DS_MAX, "ds_saturation_start_E": DS_SATURATION_START_E,
        "rounding": LAW_ROUNDING, "written_gain_rule": LAW_WRITTEN_GAIN_RULE,
        "delivery_max_E": int(delivery_max_E), "delivery_policy": DELIVERY_POLICY,
    }


def _check_fixed_identity(route: str, obj: Mapping[str, Any], E: int, label: str) -> None:
    law = law_at(E)
    if obj["written_gain"] != law.written_gain:
        raise DenseAssetV2Error(f"{label}.written_gain does not match frozen law")
    if obj["ds"] != law.ds:
        raise DenseAssetV2Error(f"{label}.ds does not match frozen law")
    if obj["definition"] != FIXED_DEFINITION:
        raise DenseAssetV2Error(f"{label}.definition must be {FIXED_DEFINITION}")
    if obj["amp_volume"] != FIXED_AMP_VOLUME:
        raise DenseAssetV2Error(f"{label}.amp_volume must be {FIXED_AMP_VOLUME}")
    if obj["rig_volume"] != FIXED_RIG_VOLUME:
        raise DenseAssetV2Error(f"{label}.rig_volume must be {FIXED_RIG_VOLUME}")
    if obj["gate"] != MEASUREMENT_GATE_OPEN:
        raise DenseAssetV2Error(f"{label}.gate must be open measurement gate 0")
    if obj["unit_1408_0"] != UNIT_1408_0_EXPECTED:
        raise DenseAssetV2Error(f"{label}.unit_1408_0 must be 1")
    if route not in ROUTE_INVARIANT_FINGERPRINTS:
        raise DenseAssetV2Error(f"unsupported route {route!r}")


_v2_ROOT_KEYS = frozenset({
    "schema", "asset_version", "binary_rate_hz", "nam_rate_hz", "bins", "knee_bins",
    "taper_bins", "feature_scale_db", "feature_order", "support_tolerance_db",
    "protocol_sha256", "table_sha256", "c80_sha256", "di_sha256", "routes",
    "deep_cut_corrections",
})


_v2_ROUTE_KEYS = frozenset({
    "route", "invariant_fingerprint", "cab_bank_digests", "selection_grid",
    "operating_law", "interpolation_rules", "knee_knots", "base_knots",
    "coefficient_policy",
})


_GRID_KEYS = frozenset({"grid_version", "ds", "definition", "complete_knots",
                       "incomplete_knots", "knots", "interpolation_rule"})


_GRID_KNOT_KEYS = frozenset({"gain", "complete", "values_dbfs", "valid_mask",
                             "missing_bins", "reasons", "curve_sha256"})


_INCOMPLETE_KEYS = frozenset({"gain", "missing_bins", "reasons"})


_LAW_KEYS = frozenset({
    "law_version", "domain_start", "domain_end", "ds_base", "shift_gain_reference",
    "ds_numerator", "ds_denominator", "ds_max", "ds_saturation_start_E",
    "rounding", "written_gain_rule", "delivery_max_E", "delivery_policy",
})


_INTERP_KEYS = frozenset({"knees", "base", "coefficients"})


_KNEE_KEYS = frozenset({"E", "written_gain", "ds", "definition", "amp_volume",
                        "rig_volume", "gate", "unit_1408_0", "values_dbfs", "curve_sha256"})


_BASE_KEYS = frozenset({"E", "written_gain", "ds", "definition", "amp_volume",
                        "rig_volume", "gate", "unit_1408_0", "values_db", "curve_sha256"})


_POLICY_KEYS = frozenset({"status", "reason", "route_policy", "interpolation_rule",
                          "knots", "shifted_segment", "training_provenance"})


_SHIFTED_KEYS = frozenset({"mode", "anchor_gain", "min_effective_gain", "max_effective_gain",
                          "validation_digest", "decision"})


_v2_KNOT_KEYS = frozenset({"gain", "weights", "support", "provenance"})


_SUPPORT_KEYS = frozenset({"kind", "version", "min_db", "max_db",
                           "max_abs_first_difference_db", "max_l2_norm_db",
                           "max_positive_mass_db", "max_negative_mass_db", "tolerance_db"})


_PROV_KEYS = frozenset({"origin", "weights_sha256_f64le", "training_digest", "response_digest"})


SUPPORT_KIND = "coordinate_box_plus_first_difference_plus_l2_plus_signed_mass"


SUPPORT_VERSION = "bounded-decoded-v2"


_TRAIN_KEYS = frozenset({"digests", "rows_by_knot", "overlap_documented"})


DEEP_CUT_TERM_NAMES = ("deep_scoop_gain_extended", "mixed_and_persistent_tail")


DEEP_CUT_M_LOW_BINS = (2, 25)


DEEP_CUT_M_TAIL_BINS = (26, 41)


DEEP_CUT_TAPER_START_BIN = 85


DEEP_CUT_TAPER_END_BIN = 93


DEEP_CUT_TAPER_RULE = "half_cosine_full_at_start_to_zero_at_end"


DEEP_CUT_GAIN_KNOTS = (6000, 8000)


DEEP_CUT_DEV_SHAPE_IDS_BY_TERM = (
    ("DEV_NEG_00", "DEV_NEG_01", "DEV_NEG_02", "DEV_NEG_03",
     "NEG_BROAD_TAIL_00", "NEG_BROAD_TAIL_01", "NEG_DEEP_NARROW_00", "NEG_TAIL_ASYM_00"),
    ("DEV_MIXED_00", "DEV_MIXED_01", "MIXED_SIGN_00",
     "NEG_BROAD_TAIL_00", "NEG_BROAD_TAIL_01", "NEG_TAIL_ASYM_00"),
)


DEEP_CUT_GAIN_RULE = (
    "smoothstep_in_E_between_gain_knots_6000_and_8000;clamp_outside_knot_range;"
    "reference_correction_db_equals_first_knot"
)


DEEP_CUT_ACTIVATION_FORMULA_T1 = (
    "ss(m_tail;alpha_tail_lo;alpha_tail_hi)*"
    "ss(-m_low;alpha_lowmass_lo;alpha_lowmass_hi)*"
    "(1-ss(E;alpha_E_lo;alpha_E_hi));C80_only;"
    "delta_corrected_minus_pred_plus_alpha_times_C"
)


DEEP_CUT_ACTIVATION_FORMULA_T2 = (
    "a_mixed=ss(-min_core;alpha_mixed_min_lo;alpha_mixed_min_hi)*"
    "ss(max_core;alpha_mixed_max_lo;alpha_mixed_max_hi)*"
    "ss(m_tail;alpha_mixed_tailmean_lo;alpha_mixed_tailmean_hi);"
    "a_tail=ss(m_tail;alpha_tail_lo;alpha_tail_hi)*"
    "(1-ss(m_tail;alpha_tail_upper_lo;alpha_tail_upper_hi))*"
    "ss(-m_low;alpha_lowmass_lo;alpha_lowmass_hi);"
    "alpha_drive=a_mixed+a_tail-a_mixed*a_tail;"
    "alpha=alpha_drive*(1-ss(E;alpha_E_lo;alpha_E_hi));C80_only;"
    "delta_corrected_minus_pred_plus_alpha_times_C"
)


_ALPHA_KEYS_T1 = frozenset({
    "alpha_tail_lo", "alpha_tail_hi", "alpha_lowmass_lo", "alpha_lowmass_hi",
    "alpha_E_lo", "alpha_E_hi",
})


_ALPHA_KEYS_T2 = frozenset({
    "alpha_tail_lo", "alpha_tail_hi", "alpha_tail_upper_lo", "alpha_tail_upper_hi",
    "alpha_lowmass_lo", "alpha_lowmass_hi", "alpha_mixed_min_lo",
    "alpha_mixed_min_hi", "alpha_mixed_max_lo", "alpha_mixed_max_hi",
    "alpha_mixed_tailmean_lo", "alpha_mixed_tailmean_hi", "alpha_E_lo", "alpha_E_hi",
})


_DEEP_CUT_TERM_KEYS = frozenset({
    "name", "activation_formula", "alpha_constants", "band_definitions",
    "gain_interpolation_rule", "correction_db", "gain_knots", "training_provenance",
})


_GAIN_KNOT_KEYS = frozenset({"E", "correction_db"})


_DEEP_CUT_BAND_KEYS = frozenset({"m_low", "m_tail", "correction_taper"})


_DEEP_CUT_RANGE_KEYS = frozenset({"first_bin", "last_bin"})


_DEEP_CUT_TAPER_KEYS = frozenset({"start_bin", "end_bin", "rule"})


_DEEP_CUT_PROV_KEYS = frozenset({
    "dev_shape_ids", "measured_delta_digests", "fit_script_sha256", "asset_pin_sha256",
})


def _validate_grid(raw: Any, route: str) -> V2SelectionGrid:
    label = f"routes.{route}.selection_grid"
    g = _v2_require_exact_keys(raw, _GRID_KEYS, label)
    spec = _GRID_SPECS[route]
    if g["grid_version"] != spec["grid_version"]:
        raise DenseAssetV2Error(f"{label}.grid_version mismatch")
    if _v2_assert_int(g["ds"], f"{label}.ds") != DS_BASE:
        raise DenseAssetV2Error(f"{label}.ds must be {DS_BASE}")
    if _v2_assert_int(g["definition"], f"{label}.definition") != FIXED_DEFINITION:
        raise DenseAssetV2Error(f"{label}.definition must be {FIXED_DEFINITION}")
    complete = _assert_int_list(g["complete_knots"], f"{label}.complete_knots")
    if complete != tuple(spec["complete_knots"]):
        raise DenseAssetV2Error(f"{label}.complete_knots mismatch")
    inc_raw = g["incomplete_knots"]
    if not isinstance(inc_raw, list) or len(inc_raw) != len(spec["incomplete_knots"]):
        raise DenseAssetV2Error(f"{label}.incomplete_knots count mismatch")
    incomplete: list[tuple[int, tuple[int, ...], Mapping[str, int]]] = []
    for i, (item, exp) in enumerate(zip(inc_raw, spec["incomplete_knots"])):
        it = _v2_require_exact_keys(item, _INCOMPLETE_KEYS, f"{label}.incomplete[{i}]")
        gain = _v2_assert_int(it["gain"], f"{label}.incomplete[{i}].gain")
        missing = _assert_int_list(it["missing_bins"], f"{label}.incomplete[{i}].missing_bins")
        reasons_raw = it["reasons"]
        if not isinstance(reasons_raw, Mapping) or not reasons_raw:
            raise DenseAssetV2Error(f"{label}.incomplete[{i}].reasons must be nonempty mapping")
        reasons: dict[str, int] = {}
        for k, v in reasons_raw.items():
            if not isinstance(k, str):
                raise DenseAssetV2Error(f"{label}.incomplete[{i}].reasons key not string")
            reasons[_v2_assert_text(k, f"{label}.incomplete[{i}].reasons key", max_len=80)] = \
                _v2_assert_int(v, f"{label}.incomplete[{i}].reasons[{k}]", nonnegative=True)
        if (gain != exp["gain"] or missing != tuple(exp["missing_bins"])
                or reasons != dict(exp["reasons"])):
            raise DenseAssetV2Error(f"{label}.incomplete[{i}] does not match explicit grid gap")
        incomplete.append((gain, missing, reasons))
    if g["interpolation_rule"] != SELECTION_INTERPOLATION_RULE:
        raise DenseAssetV2Error(f"{label}.interpolation_rule mismatch")
    if any(gain in complete for gain, _, _ in incomplete):
        raise DenseAssetV2Error(f"{label} has complete/incomplete overlap")
    all_gains = set(complete) | {x[0] for x in incomplete}
    if all_gains != set(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label} known gain set mismatch")
    knots_raw = g["knots"]
    if not isinstance(knots_raw, list) or len(knots_raw) != len(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label}.knots count mismatch")
    inc_map = {gain: (missing, reasons) for gain, missing, reasons in incomplete}
    complete_set = set(complete)
    parsed_knots: list[V2SelectionKnot] = []
    seen_gains: list[int] = []
    for i, (item, expected_gain) in enumerate(zip(knots_raw, sorted(KNOWN_GRID_GAINS[route]))):
        kl = f"{label}.knots[{i}]"
        kk = _v2_require_exact_keys(item, _GRID_KNOT_KEYS, kl)
        gain = _v2_assert_int(kk["gain"], f"{kl}.gain")
        if gain != expected_gain:
            raise DenseAssetV2Error(f"{kl}.gain must be {expected_gain}")
        seen_gains.append(gain)
        complete_flag = kk["complete"]
        if not isinstance(complete_flag, bool):
            raise DenseAssetV2Error(f"{kl}.complete must be boolean")
        vals_raw = kk["values_dbfs"]
        if not isinstance(vals_raw, list) or len(vals_raw) != len(KNEE_BINS):
            raise DenseAssetV2Error(f"{kl}.values_dbfs must have 40 values")
        mask_raw = kk["valid_mask"]
        if not isinstance(mask_raw, list) or len(mask_raw) != len(KNEE_BINS) or any(
                not isinstance(v, bool) for v in mask_raw):
            raise DenseAssetV2Error(f"{kl}.valid_mask must have 40 booleans")
        vals_grid: list[float | None] = []
        for j, v in enumerate(vals_raw):
            if not mask_raw[j]:
                if v is not None:
                    raise DenseAssetV2Error(f"{kl}.values_dbfs[{j}] must be null when invalid")
                vals_grid.append(None)
            else:
                vals_grid.append(_v2_assert_float(v, f"{kl}.values_dbfs[{j}]"))
        missing = _assert_int_list(kk["missing_bins"], f"{kl}.missing_bins")
        reasons_raw = kk["reasons"]
        if not isinstance(reasons_raw, Mapping):
            raise DenseAssetV2Error(f"{kl}.reasons must be mapping")
        reasons_k: dict[str, int] = {}
        for rk, rv in reasons_raw.items():
            if not isinstance(rk, str):
                raise DenseAssetV2Error(f"{kl}.reasons key not string")
            reasons_k[_v2_assert_text(rk, f"{kl}.reasons key", max_len=80)] = \
                _v2_assert_int(rv, f"{kl}.reasons[{rk}]", nonnegative=True)
        csha = _v2_assert_sha(kk["curve_sha256"], f"{kl}.curve_sha256")
        if csha != nullable_curve_sha256(vals_grid):
            raise DenseAssetV2Error(f"{kl}.curve_sha256 mismatch")
        if gain in complete_set:
            if not complete_flag or not all(mask_raw) or missing or reasons_k:
                raise DenseAssetV2Error(f"{kl} marked complete must have 40 valid values/no gaps")
        else:
            exp_missing, exp_reasons = inc_map[gain]
            if (complete_flag or missing != exp_missing or reasons_k != dict(exp_reasons)
                    or any(mask_raw[j] for j, k in enumerate(KNEE_BINS) if k in exp_missing)
                    or not all(mask_raw[j] for j, k in enumerate(KNEE_BINS) if k not in exp_missing)):
                raise DenseAssetV2Error(f"{kl} incomplete gap does not match explicit grid gap")
        parsed_knots.append(V2SelectionKnot(
            gain=gain, complete=complete_flag, values_dbfs=tuple(vals_grid),
            valid_mask=tuple(mask_raw), missing_bins=missing, reasons=reasons_k,
            curve_sha256=csha))
    if seen_gains != sorted(KNOWN_GRID_GAINS[route]):
        raise DenseAssetV2Error(f"{label}.knots order mismatch")
    return V2SelectionGrid(
        grid_version=g["grid_version"], ds=DS_BASE, definition=FIXED_DEFINITION,
        complete_knots=complete, incomplete_knots=tuple(incomplete),
        knots=tuple(parsed_knots), interpolation_rule=g["interpolation_rule"])


def _validate_law(raw: Any, route: str) -> V2OperatingLaw:
    label = f"routes.{route}.operating_law"
    lw = _v2_require_exact_keys(raw, _LAW_KEYS, label)
    expect = {
        "law_version": LAW_VERSION, "domain_start": LAW_DOMAIN_START,
        "domain_end": LAW_DOMAIN_END, "ds_base": DS_BASE,
        "shift_gain_reference": SHIFT_GAIN_REFERENCE, "ds_numerator": DS_NUMERATOR,
        "ds_denominator": DS_DENOMINATOR, "ds_max": DS_MAX,
        "ds_saturation_start_E": DS_SATURATION_START_E, "rounding": LAW_ROUNDING,
        "written_gain_rule": LAW_WRITTEN_GAIN_RULE, "delivery_policy": DELIVERY_POLICY,
    }
    for key, val in expect.items():
        if lw[key] != val:
            raise DenseAssetV2Error(f"{label}.{key} mismatch")
    dmax = _v2_assert_int(lw["delivery_max_E"], f"{label}.delivery_max_E")
    if not LAW_DOMAIN_START <= dmax < DS_SATURATION_START_E:
        raise DenseAssetV2Error(f"{label}.delivery_max_E must be inside domain and before DS saturation")
    _v2_assert_text(lw["delivery_policy"], f"{label}.delivery_policy")
    return V2OperatingLaw(
        law_version=LAW_VERSION, domain_start=LAW_DOMAIN_START, domain_end=LAW_DOMAIN_END,
        ds_base=DS_BASE, shift_gain_reference=SHIFT_GAIN_REFERENCE,
        ds_numerator=DS_NUMERATOR, ds_denominator=DS_DENOMINATOR, ds_max=DS_MAX,
        ds_saturation_start_E=DS_SATURATION_START_E, rounding=LAW_ROUNDING,
        written_gain_rule=LAW_WRITTEN_GAIN_RULE, delivery_max_E=dmax,
        delivery_policy=DELIVERY_POLICY)


def _validate_knee_knots(raw: Any, route: str, delivery_max_E: int) -> tuple[V2KneeKnot, ...]:
    if not isinstance(raw, list) or not raw:
        raise DenseAssetV2Error(f"routes.{route}.knee_knots must be nonempty list")
    out: list[V2KneeKnot] = []
    prev: int | None = None
    for i, item in enumerate(raw):
        label = f"routes.{route}.knee_knots[{i}]"
        k = _v2_require_exact_keys(item, _KNEE_KEYS, label)
        E = _v2_assert_int(k["E"], f"{label}.E")
        if prev is not None and prev >= E:
            raise DenseAssetV2Error(f"{label}.E must be strictly ascending")
        prev = E
        if not LAW_DOMAIN_START <= E <= delivery_max_E or E >= DS_SATURATION_START_E:
            raise DenseAssetV2Error(f"{label}.E outside supported delivery range")
        _check_fixed_identity(route, k, E, label)
        vals = _assert_float_list(k["values_dbfs"], len(KNEE_BINS), f"{label}.values_dbfs")
        csha = _v2_assert_sha(k["curve_sha256"], f"{label}.curve_sha256")
        if csha != curve_sha256(vals):
            raise DenseAssetV2Error(f"{label}.curve_sha256 mismatch")
        out.append(V2KneeKnot(
            E=E, written_gain=k["written_gain"], ds=k["ds"], definition=k["definition"],
            amp_volume=k["amp_volume"], rig_volume=k["rig_volume"], gate=k["gate"],
            unit_1408_0=k["unit_1408_0"], values_dbfs=vals, curve_sha256=csha))
    return tuple(out)


def _validate_base_knots(raw: Any, route: str, delivery_max_E: int) -> tuple[V2BaseKnot, ...]:
    if not isinstance(raw, list) or not raw:
        raise DenseAssetV2Error(f"routes.{route}.base_knots must be nonempty list")
    out: list[V2BaseKnot] = []
    prev: int | None = None
    for i, item in enumerate(raw):
        label = f"routes.{route}.base_knots[{i}]"
        k = _v2_require_exact_keys(item, _BASE_KEYS, label)
        E = _v2_assert_int(k["E"], f"{label}.E")
        if prev is not None and prev >= E:
            raise DenseAssetV2Error(f"{label}.E must be strictly ascending")
        prev = E
        if not LAW_DOMAIN_START <= E <= delivery_max_E or E >= DS_SATURATION_START_E:
            raise DenseAssetV2Error(f"{label}.E outside supported delivery range")
        _check_fixed_identity(route, k, E, label)
        vals = _assert_float_list(k["values_db"], BIN_COUNT, f"{label}.values_db")
        if vals[0] != 0.0:
            raise DenseAssetV2Error(f"{label}.values_db[0] must be 0.0")
        csha = _v2_assert_sha(k["curve_sha256"], f"{label}.curve_sha256")
        if csha != curve_sha256(vals):
            raise DenseAssetV2Error(f"{label}.curve_sha256 mismatch")
        out.append(V2BaseKnot(
            E=E, written_gain=k["written_gain"], ds=k["ds"], definition=k["definition"],
            amp_volume=k["amp_volume"], rig_volume=k["rig_volume"], gate=k["gate"],
            unit_1408_0=k["unit_1408_0"], values_db=vals, curve_sha256=csha))
    return tuple(out)


def _validate_support(raw: Any, label: str, tolerance: float) -> V2Support:
    s = _v2_require_exact_keys(raw, _SUPPORT_KEYS, label)
    if s["kind"] != SUPPORT_KIND:
        raise DenseAssetV2Error(f"{label}.kind mismatch")
    if s["version"] != SUPPORT_VERSION:
        raise DenseAssetV2Error(f"{label}.version mismatch")
    mins = _assert_float_list(s["min_db"], len(KNEE_BINS), f"{label}.min_db")
    maxs = _assert_float_list(s["max_db"], len(KNEE_BINS), f"{label}.max_db")
    for i, (lo, hi) in enumerate(zip(mins, maxs)):
        if lo > hi:
            raise DenseAssetV2Error(f"{label} coordinate {i} min > max")
    fd = _v2_assert_float(s["max_abs_first_difference_db"], f"{label}.max_abs_first_difference_db")
    l2 = _v2_assert_float(s["max_l2_norm_db"], f"{label}.max_l2_norm_db")
    pos_mass = _v2_assert_float(s["max_positive_mass_db"], f"{label}.max_positive_mass_db")
    neg_mass = _v2_assert_float(s["max_negative_mass_db"], f"{label}.max_negative_mass_db")
    if fd < 0 or l2 < 0 or pos_mass < 0 or neg_mass < 0:
        raise DenseAssetV2Error(f"{label} combination limits must be >= 0")
    tol = _v2_assert_float(s["tolerance_db"], f"{label}.tolerance_db")
    if tol != tolerance:
        raise DenseAssetV2Error(f"{label}.tolerance_db must equal root support_tolerance_db")
    return V2Support(kind=s["kind"], version=s["version"], min_db=mins, max_db=maxs,
                     max_abs_first_difference_db=fd, max_l2_norm_db=l2,
                     max_positive_mass_db=pos_mass, max_negative_mass_db=neg_mass,
                     tolerance_db=tol)


def _validate_weights(raw: Any, label: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(raw, list) or len(raw) != FEATURE_COUNT:
        raise DenseAssetV2Error(f"{label} must be a {FEATURE_COUNT}x{BIN_COUNT} matrix")
    out = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != BIN_COUNT:
            raise DenseAssetV2Error(f"{label}[{i}] must have {BIN_COUNT} finite numbers")
        out.append(tuple(_v2_assert_float(v, f"{label}[{i}][{j}]") for j, v in enumerate(row)))
    return tuple(out)


def _validate_coefficient_policy(raw: Any, route: str, tolerance: float,
                                 delivery_max_E: int) -> V2CoefficientPolicy:
    label = f"routes.{route}.coefficient_policy"
    p = _v2_require_exact_keys(raw, _POLICY_KEYS, label)
    if p["status"] not in ("supported", "fallback"):
        raise DenseAssetV2Error(f"{label}.status must be 'supported' or 'fallback'")
    if p["interpolation_rule"] != INTERPOLATION_RULES["coefficients"]:
        raise DenseAssetV2Error(f"{label}.interpolation_rule mismatch")
    route_policy = _v2_assert_text(p["route_policy"], f"{label}.route_policy")
    reason = p["reason"]
    if reason is not None:
        reason = _v2_assert_text(reason, f"{label}.reason")
    knots_raw = p["knots"]
    if not isinstance(knots_raw, list):
        raise DenseAssetV2Error(f"{label}.knots must be a list")
    if p["status"] == "fallback":
        if knots_raw or reason is None:
            raise DenseAssetV2Error(f"{label} fallback requires empty knots and a reason")
    else:
        if not knots_raw or reason is not None:
            raise DenseAssetV2Error(f"{label} supported requires knots and no reason")
    knots: list[V2CoefficientKnot] = []
    prev: int | None = None
    for i, item in enumerate(knots_raw):
        kl = f"{label}.knots[{i}]"
        k = _v2_require_exact_keys(item, _v2_KNOT_KEYS, kl)
        gain = _v2_assert_int(k["gain"], f"{kl}.gain", nonnegative=True)
        if prev is not None and gain <= prev:
            raise DenseAssetV2Error(f"{kl}.gain must be strictly ascending")
        prev = gain
        if gain > delivery_max_E or gain >= DS_SATURATION_START_E or not LAW_DOMAIN_START <= gain <= LAW_DOMAIN_END:
            raise DenseAssetV2Error(f"{kl}.gain outside delivery/domain range")
        weights = _validate_weights(k["weights"], f"{kl}.weights")
        support = _validate_support(k["support"], f"{kl}.support", tolerance)
        prov = _v2_require_exact_keys(k["provenance"], _PROV_KEYS, f"{kl}.provenance")
        origin = _v2_assert_text(prov["origin"], f"{kl}.provenance.origin")
        wsha = _v2_assert_sha(prov["weights_sha256_f64le"], f"{kl}.provenance.weights_sha256_f64le")
        if wsha != weights_sha256_f64le(weights):
            raise DenseAssetV2Error(f"{kl}.provenance.weights_sha256_f64le mismatch")
        td = _v2_assert_sha(prov["training_digest"], f"{kl}.provenance.training_digest")
        rd = _v2_assert_sha(prov["response_digest"], f"{kl}.provenance.response_digest")
        knots.append(V2CoefficientKnot(
            gain=gain, weights=weights, support=support,
            provenance=V2Provenance(origin=origin, weights_sha256_f64le=wsha,
                                    training_digest=td, response_digest=rd)))
    if knots and knots[-1].gain > delivery_max_E:
        raise DenseAssetV2Error(f"{label} knot above delivery_max_E")
    tp_raw = _v2_require_exact_keys(p["training_provenance"], _TRAIN_KEYS,
                                 f"{label}.training_provenance")
    dig_raw = tp_raw["digests"]
    if not isinstance(dig_raw, Mapping) or not dig_raw:
        raise DenseAssetV2Error(f"{label}.training_provenance.digests must be nonempty mapping")
    digests: dict[str, str] = {}
    for k, v in dig_raw.items():
        if not isinstance(k, str):
            raise DenseAssetV2Error(f"{label}.training_provenance.digests key not string")
        _v2_assert_text(k, f"{label}.training_provenance.digests key", max_len=100)
        digests[k] = _v2_assert_sha(v, f"{label}.training_provenance.digests[{k}]")
    rows_raw = tp_raw["rows_by_knot"]
    if not isinstance(rows_raw, Mapping):
        raise DenseAssetV2Error(f"{label}.training_provenance.rows_by_knot must be mapping")
    rows: dict[str, int] = {}
    for k, v in rows_raw.items():
        if not isinstance(k, str):
            raise DenseAssetV2Error(f"{label}.rows_by_knot key not string")
        rows[_v2_assert_text(k, f"{label}.rows_by_knot key", max_len=40)] = \
            _v2_assert_int(v, f"{label}.rows_by_knot[{k}]", nonnegative=True)
    overlap = _v2_assert_text(tp_raw["overlap_documented"],
                           f"{label}.training_provenance.overlap_documented", max_len=1000)
    sh_raw = _v2_require_exact_keys(p["shifted_segment"], _SHIFTED_KEYS,
                                 f"{label}.shifted_segment")
    mode = sh_raw["mode"]
    if mode not in ("standard_linear_interpolation", "use_12000_coefficients",
                    "not_applicable_route_fallback"):
        raise DenseAssetV2Error(f"{label}.shifted_segment.mode invalid")
    decision = _v2_assert_text(sh_raw["decision"], f"{label}.shifted_segment.decision", max_len=200)
    if mode == "use_12000_coefficients":
        if p["status"] != "supported":
            raise DenseAssetV2Error(f"{label}.shifted_segment requires supported policy")
        anchor = _v2_assert_int(sh_raw["anchor_gain"], f"{label}.shifted_segment.anchor_gain")
        min_e = _v2_assert_int(sh_raw["min_effective_gain"], f"{label}.shifted_segment.min_effective_gain")
        max_e = _v2_assert_int(sh_raw["max_effective_gain"], f"{label}.shifted_segment.max_effective_gain")
        if anchor != SHIFT_GAIN_REFERENCE or min_e != anchor + 1 or max_e != delivery_max_E:
            raise DenseAssetV2Error(f"{label}.shifted_segment range must be 12001..delivery_max_E")
        if not knots or knots[-1].gain != anchor:
            raise DenseAssetV2Error(f"{label}.shifted_segment anchor knot must be last coefficient knot")
        vdig = _v2_assert_sha(sh_raw["validation_digest"], f"{label}.shifted_segment.validation_digest")
    elif mode == "standard_linear_interpolation":
        if p["status"] != "supported" or not knots or knots[-1].gain <= SHIFT_GAIN_REFERENCE:
            raise DenseAssetV2Error(f"{label}.shifted_segment standard requires fitted shifted knot >12000")
        for key in ("anchor_gain", "min_effective_gain", "max_effective_gain", "validation_digest"):
            if sh_raw[key] is not None:
                raise DenseAssetV2Error(f"{label}.shifted_segment.{key} must be null for standard mode")
        anchor = min_e = max_e = vdig = None
    else:
        if p["status"] != "fallback":
            raise DenseAssetV2Error(f"{label}.shifted_segment fallback mode requires fallback policy")
        for key in ("anchor_gain", "min_effective_gain", "max_effective_gain", "validation_digest"):
            if sh_raw[key] is not None:
                raise DenseAssetV2Error(f"{label}.shifted_segment.{key} must be null for fallback mode")
        anchor = min_e = max_e = vdig = None
    shifted = V2ShiftedSegmentPolicy(
        mode=mode, anchor_gain=anchor, min_effective_gain=min_e,
        max_effective_gain=max_e, validation_digest=vdig, decision=decision)
    return V2CoefficientPolicy(
        status=p["status"], reason=reason, route_policy=route_policy,
        interpolation_rule=p["interpolation_rule"], knots=tuple(knots),
        shifted_segment=shifted,
        training_provenance=V2TrainingProvenance(digests=digests, rows_by_knot=rows,
                                                 overlap_documented=overlap))


def _v2_validate_route(raw: Any, route: str, tolerance: float,
                    delivery_max_E: int) -> V2Route:
    label = f"routes.{route}"
    r = _v2_require_exact_keys(raw, _v2_ROUTE_KEYS, label)
    if r["route"] != route:
        raise DenseAssetV2Error(f"{label}.route must match key {route!r}")
    fp = _v2_assert_sha(r["invariant_fingerprint"], f"{label}.invariant_fingerprint")
    if fp != ROUTE_INVARIANT_FINGERPRINTS[route]:
        raise DenseAssetV2Error(f"{label}.invariant_fingerprint mismatch")
    cabs_raw = r["cab_bank_digests"]
    if not isinstance(cabs_raw, Mapping) or set(cabs_raw.keys()) != {"0x31", "0x41"}:
        raise DenseAssetV2Error(f"{label}.cab_bank_digests must have keys 0x31 and 0x41")
    cabs = {str(k): _v2_assert_sha(v, f"{label}.cab_bank_digests.{k}") for k, v in cabs_raw.items()}
    if cabs != dict(ROUTE_CAB_BANK_DIGESTS[route]):
        raise DenseAssetV2Error(f"{label}.cab_bank_digests mismatch frozen route identity")
    grid = _validate_grid(r["selection_grid"], route)
    law = _validate_law(r["operating_law"], route)
    if law.delivery_max_E != delivery_max_E:
        raise DenseAssetV2Error(f"{label}.operating_law.delivery_max_E inconsistent across routes")
    interp = _v2_require_exact_keys(r["interpolation_rules"], _INTERP_KEYS, f"{label}.interpolation_rules")
    for component in ("knees", "base", "coefficients"):
        if interp[component] != INTERPOLATION_RULES[component]:
            raise DenseAssetV2Error(f"{label}.interpolation_rules.{component} mismatch")
    knees = _validate_knee_knots(r["knee_knots"], route, delivery_max_E)
    bases = _validate_base_knots(r["base_knots"], route, delivery_max_E)
    knee_es = {k.E for k in knees}
    for b in bases:
        if b.E not in knee_es:
            raise DenseAssetV2Error(f"{label} base knot E={b.E} has no matching knee knot")
    policy = _validate_coefficient_policy(r["coefficient_policy"], route, tolerance, delivery_max_E)
    return V2Route(
        route=route, invariant_fingerprint=fp, cab_bank_digests=cabs,
        selection_grid=grid, operating_law=law, interpolation_rules=dict(interp),
        knee_knots=knees, base_knots=bases, coefficient_policy=policy)


def _validate_deep_cut_corrections(raw: Any) -> tuple[V2DeepCutTerm, ...]:
    if not isinstance(raw, list) or len(raw) != len(DEEP_CUT_TERM_NAMES):
        raise DenseAssetV2Error(
            f"deep_cut_corrections must be a list of exactly {len(DEEP_CUT_TERM_NAMES)} terms")
    out: list[V2DeepCutTerm] = []
    for idx, expected_name in enumerate(DEEP_CUT_TERM_NAMES):
        label = f"deep_cut_corrections[{idx}]"
        term = _v2_require_exact_keys(raw[idx], _DEEP_CUT_TERM_KEYS, label)
        if term["name"] != expected_name:
            raise DenseAssetV2Error(f"{label}.name mismatch")
        expected_formula = (DEEP_CUT_ACTIVATION_FORMULA_T1 if idx == 0
                            else DEEP_CUT_ACTIVATION_FORMULA_T2)
        formula = _v2_assert_text(term["activation_formula"], f"{label}.activation_formula",
                               max_len=700)
        if formula != expected_formula:
            raise DenseAssetV2Error(f"{label}.activation_formula mismatch")
        alpha_raw = term["alpha_constants"]
        expected_alpha_keys = _ALPHA_KEYS_T1 if idx == 0 else _ALPHA_KEYS_T2
        alpha_obj = _v2_require_exact_keys(alpha_raw, expected_alpha_keys,
                                       f"{label}.alpha_constants")
        alpha_consts = {
            str(k): _v2_assert_float(v, f"{label}.alpha_constants.{k}")
            for k, v in alpha_obj.items()
        }
        for lo_key in sorted(expected_alpha_keys):
            if lo_key.endswith("_lo"):
                hi_key = lo_key[:-3] + "_hi"
                if hi_key in alpha_consts and not alpha_consts[lo_key] < alpha_consts[hi_key]:
                    raise DenseAssetV2Error(
                        f"{label}.alpha_constants.{lo_key} must be < {hi_key}")
        bands = _v2_require_exact_keys(term["band_definitions"], _DEEP_CUT_BAND_KEYS,
                                    f"{label}.band_definitions")
        ml = _v2_require_exact_keys(bands["m_low"], _DEEP_CUT_RANGE_KEYS,
                                 f"{label}.band_definitions.m_low")
        mt = _v2_require_exact_keys(bands["m_tail"], _DEEP_CUT_RANGE_KEYS,
                                 f"{label}.band_definitions.m_tail")
        tp = _v2_require_exact_keys(bands["correction_taper"], _DEEP_CUT_TAPER_KEYS,
                                 f"{label}.band_definitions.correction_taper")
        ml_first = _v2_assert_int(ml["first_bin"], f"{label}.band_definitions.m_low.first_bin")
        ml_last = _v2_assert_int(ml["last_bin"], f"{label}.band_definitions.m_low.last_bin")
        mt_first = _v2_assert_int(mt["first_bin"], f"{label}.band_definitions.m_tail.first_bin")
        mt_last = _v2_assert_int(mt["last_bin"], f"{label}.band_definitions.m_tail.last_bin")
        tp_start = _v2_assert_int(tp["start_bin"],
                               f"{label}.band_definitions.correction_taper.start_bin")
        tp_end = _v2_assert_int(tp["end_bin"], f"{label}.band_definitions.correction_taper.end_bin")
        if (ml_first, ml_last) != DEEP_CUT_M_LOW_BINS:
            raise DenseAssetV2Error(f"{label}.band_definitions.m_low mismatch")
        if (mt_first, mt_last) != DEEP_CUT_M_TAIL_BINS:
            raise DenseAssetV2Error(f"{label}.band_definitions.m_tail mismatch")
        if (tp_start, tp_end) != (DEEP_CUT_TAPER_START_BIN, DEEP_CUT_TAPER_END_BIN):
            raise DenseAssetV2Error(f"{label}.band_definitions.correction_taper bins mismatch")
        if tp["rule"] != DEEP_CUT_TAPER_RULE:
            raise DenseAssetV2Error(f"{label}.band_definitions.correction_taper.rule mismatch")
        gain_rule = _v2_assert_text(term["gain_interpolation_rule"],
                                 f"{label}.gain_interpolation_rule", max_len=300)
        if gain_rule != DEEP_CUT_GAIN_RULE:
            raise DenseAssetV2Error(f"{label}.gain_interpolation_rule mismatch")
        corr = _assert_float_list(term["correction_db"], BIN_COUNT,
                                  f"{label}.correction_db")
        if corr[0] != 0.0:
            raise DenseAssetV2Error(f"{label}.correction_db[0] must be 0.0")
        if any(v != 0.0 for v in corr[DEEP_CUT_TAPER_END_BIN:]):
            raise DenseAssetV2Error(
                f"{label}.correction_db must be zero at/after bin {DEEP_CUT_TAPER_END_BIN}")
        knots_raw = term["gain_knots"]
        if not isinstance(knots_raw, list) or len(knots_raw) != len(DEEP_CUT_GAIN_KNOTS):
            raise DenseAssetV2Error(f"{label}.gain_knots count mismatch")
        knots: list[V2GainKnot] = []
        for ki, expected_E in enumerate(DEEP_CUT_GAIN_KNOTS):
            kl = f"{label}.gain_knots[{ki}]"
            kk = _v2_require_exact_keys(knots_raw[ki], _GAIN_KNOT_KEYS, kl)
            E = _v2_assert_int(kk["E"], f"{kl}.E")
            if expected_E != E:
                raise DenseAssetV2Error(f"{kl}.E must be {expected_E}")
            kc = _assert_float_list(kk["correction_db"], BIN_COUNT, f"{kl}.correction_db")
            if kc[0] != 0.0:
                raise DenseAssetV2Error(f"{kl}.correction_db[0] must be 0.0")
            if any(v != 0.0 for v in kc[DEEP_CUT_TAPER_END_BIN:]):
                raise DenseAssetV2Error(
                    f"{kl}.correction_db must be zero at/after bin {DEEP_CUT_TAPER_END_BIN}")
            knots.append(V2GainKnot(E=E, correction_db=kc))
        if knots[0].correction_db != corr:
            raise DenseAssetV2Error(
                f"{label}.correction_db must equal the first gain knot correction_db")
        prov_raw = _v2_require_exact_keys(term["training_provenance"], _DEEP_CUT_PROV_KEYS,
                                       f"{label}.training_provenance")
        ids_raw = prov_raw["dev_shape_ids"]
        if not isinstance(ids_raw, list) or not ids_raw or any(
                not isinstance(x, str) for x in ids_raw):
            raise DenseAssetV2Error(f"{label}.training_provenance.dev_shape_ids must be a list")
        ids = tuple(_v2_assert_text(x, f"{label}.training_provenance.dev_shape_ids", max_len=80)
                    for x in ids_raw)
        if ids != DEEP_CUT_DEV_SHAPE_IDS_BY_TERM[idx]:
            raise DenseAssetV2Error(
                f"{label}.training_provenance.dev_shape_ids mismatch")
        dig_raw = prov_raw["measured_delta_digests"]
        if not isinstance(dig_raw, Mapping) or not dig_raw:
            raise DenseAssetV2Error(
                f"{label}.training_provenance.measured_delta_digests must be nonempty")
        digests = {}
        for k, v in dig_raw.items():
            if not isinstance(k, str):
                raise DenseAssetV2Error(
                    f"{label}.training_provenance.measured_delta_digests key not string")
            digests[_v2_assert_text(k, f"{label}.training_provenance.measured_delta_digests key",
                                 max_len=100)] = _v2_assert_sha(
                v, f"{label}.training_provenance.measured_delta_digests[{k}]")
        fit_sha = _v2_assert_sha(prov_raw["fit_script_sha256"],
                              f"{label}.training_provenance.fit_script_sha256")
        asset_pin = _v2_assert_sha(prov_raw["asset_pin_sha256"],
                                f"{label}.training_provenance.asset_pin_sha256")
        out.append(V2DeepCutTerm(
            name=expected_name, activation_formula=formula,
            alpha_constants=alpha_consts,
            m_low_first_bin=ml_first, m_low_last_bin=ml_last,
            m_tail_first_bin=mt_first, m_tail_last_bin=mt_last,
            taper_start_bin=tp_start, taper_end_bin=tp_end, taper_rule=tp["rule"],
            gain_interpolation_rule=gain_rule, correction_db=corr,
            gain_knots=tuple(knots),
            provenance=V2DeepCutProvenance(
                dev_shape_ids=ids, measured_delta_digests=digests,
                fit_script_sha256=fit_sha, asset_pin_sha256=asset_pin)))
    return tuple(out)


def validate_dense_v2(data: Any) -> DenseCalibrationV2:
    """Validate a v2 asset mapping or return an already validated immutable record."""
    if isinstance(data, DenseCalibrationV2):
        return data
    root = _v2_require_exact_keys(data, _v2_ROOT_KEYS, "v2 asset")
    if root["schema"] != V2_SCHEMA:
        raise DenseAssetV2Error(f"schema must be {V2_SCHEMA!r}")
    if root["asset_version"] != V2_ASSET_VERSION:
        raise DenseAssetV2Error(f"asset_version must be {V2_ASSET_VERSION!r}")
    if _v2_assert_int(root["binary_rate_hz"], "binary_rate_hz") != BINARY_RATE_HZ:
        raise DenseAssetV2Error(f"binary_rate_hz must be {BINARY_RATE_HZ}")
    if _v2_assert_int(root["nam_rate_hz"], "nam_rate_hz") != NAM_RATE_HZ:
        raise DenseAssetV2Error(f"nam_rate_hz must be {NAM_RATE_HZ}")
    if _v2_assert_int(root["bins"], "bins") != BIN_COUNT:
        raise DenseAssetV2Error(f"bins must be {BIN_COUNT}")
    if tuple(root["knee_bins"]) != KNEE_BINS if isinstance(root["knee_bins"], list) else True:
        raise DenseAssetV2Error("knee_bins must be exactly [2..41]")
    if tuple(root["taper_bins"]) != TAPER_BINS if isinstance(root["taper_bins"], list) else True:
        raise DenseAssetV2Error("taper_bins must be exactly [42..47]")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in root["knee_bins"]):
        raise DenseAssetV2Error("knee_bins must be integers")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in root["taper_bins"]):
        raise DenseAssetV2Error("taper_bins must be integers")
    if _v2_assert_float(root["feature_scale_db"], "feature_scale_db") != FEATURE_SCALE_DB:
        raise DenseAssetV2Error(f"feature_scale_db must be {FEATURE_SCALE_DB}")
    fo = root["feature_order"]
    if not isinstance(fo, list) or tuple(fo) != dense_feature_order():
        raise DenseAssetV2Error("feature_order does not match frozen 119-feature order")
    tol = _v2_assert_float(root["support_tolerance_db"], "support_tolerance_db")
    if tol != SUPPORT_TOLERANCE_DB:
        raise DenseAssetV2Error("support_tolerance_db mismatch")
    sha_fields = {
        "protocol_sha256": V2_PROTOCOL_SHA256, "table_sha256": TABLE_SHA256,
        "c80_sha256": C80_SHA256, "di_sha256": DI_SHA256,
    }
    for key, want in sha_fields.items():
        got = _v2_assert_sha(root[key], key)
        if got != want:
            raise DenseAssetV2Error(f"{key} does not match frozen identity")
    routes_raw = root["routes"]
    if not isinstance(routes_raw, Mapping) or set(routes_raw.keys()) != {"C80", "Direct"}:
        raise DenseAssetV2Error("routes must contain exactly C80 and Direct")
    # derive common delivery max from C80 then verify Direct matches inside route validator
    c80_raw = routes_raw["C80"] if isinstance(routes_raw["C80"], Mapping) else None
    c80_law_raw = c80_raw["operating_law"] if c80_raw is not None else None
    c80_law = _v2_require_exact_keys(c80_law_raw, _LAW_KEYS, "routes.C80.operating_law")
    delivery_max = _v2_assert_int(c80_law["delivery_max_E"], "routes.C80.operating_law.delivery_max_E")
    routes = {name: _v2_validate_route(routes_raw[name], name, tol, delivery_max)
              for name in ("C80", "Direct")}
    for name in ("C80", "Direct"):
        pol = routes[name].coefficient_policy
        if pol.knots and max(k.gain for k in pol.knots) > delivery_max:
            raise DenseAssetV2Error(f"routes.{name} coefficient knot above delivery_max_E")
    deep_cut = _validate_deep_cut_corrections(root["deep_cut_corrections"])
    asset_sha = hashlib.sha256(_v2_canonical_bytes(root)).hexdigest()
    return DenseCalibrationV2(
        schema=V2_SCHEMA, asset_version=V2_ASSET_VERSION, binary_rate_hz=BINARY_RATE_HZ,
        nam_rate_hz=NAM_RATE_HZ, bins=BIN_COUNT, knee_bins=KNEE_BINS,
        taper_bins=TAPER_BINS, feature_scale_db=FEATURE_SCALE_DB,
        feature_order=dense_feature_order(), support_tolerance_db=tol,
        protocol_sha256=V2_PROTOCOL_SHA256, table_sha256=TABLE_SHA256,
        c80_sha256=C80_SHA256, di_sha256=DI_SHA256, routes=routes,
        deep_cut_corrections=deep_cut, asset_sha256=asset_sha)


def serialize_dense_v2(data: Any) -> bytes:
    validate_dense_v2(data)
    return _v2_canonical_bytes(data)


def load_dense_v2(path: Any, expected_sha256: str | None = None) -> DenseCalibrationV2:
    from pathlib import Path
    expected = V2_APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _v2_HEX64.match(expected.lower()):
        raise DenseAssetV2Error("v2 asset is not approved (no pinned sha256)")
    expected = expected.lower()
    raw = Path(path).read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise DenseAssetV2Error(f"v2 asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _v2_parse_strict_json(raw)
    if _v2_canonical_bytes(parsed) != raw:
        raise DenseAssetV2Error("v2 asset bytes are not canonical UTF-8 JSON with one trailing LF")
    cal = validate_dense_v2(parsed)
    if cal.asset_sha256 != actual:
        raise DenseAssetV2Error("internal v2 asset digest mismatch")
    return cal


def load_dense_v2_bytes(raw: bytes, expected_sha256: str | None = None) -> DenseCalibrationV2:
    """Validate exact canonical bytes of a v2 asset without filesystem I/O."""
    expected = V2_APPROVED_ASSET_SHA256 if expected_sha256 is None else expected_sha256
    if not isinstance(expected, str) or not _v2_HEX64.match(expected.lower()):
        raise DenseAssetV2Error("v2 asset is not approved (no pinned sha256)")
    expected = expected.lower()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise DenseAssetV2Error(f"v2 asset sha256 mismatch: expected {expected}, got {actual}")
    parsed = _v2_parse_strict_json(raw)
    if _v2_canonical_bytes(parsed) != raw:
        raise DenseAssetV2Error("v2 asset bytes are not canonical UTF-8 JSON with one trailing LF")
    cal = validate_dense_v2(parsed)
    if cal.asset_sha256 != actual:
        raise DenseAssetV2Error("internal v2 asset digest mismatch")
    return cal


def build_calibration_v2(parts: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble a v2 asset mapping from frozen parts (used by exporter/tests).

    ``parts`` must contain ``routes`` keyed C80/Direct, each with
    ``delivery_max_E``, ``knee_knots``, ``base_knots`` and ``coefficient_policy``.
    Selection grid, law metadata, route identities, fixed feature order and
    identities are filled from the frozen v2 contract, never from caller text.
    """
    if not isinstance(parts, Mapping) or set(parts.keys()) != {"routes", "deep_cut_corrections"}:
        raise DenseAssetV2Error("parts must contain exactly routes and deep_cut_corrections")
    routes_raw = parts["routes"]
    if not isinstance(routes_raw, Mapping) or set(routes_raw.keys()) != {"C80", "Direct"}:
        raise DenseAssetV2Error("parts.routes must contain exactly C80 and Direct")
    # delivery max must be consistent; take C80 and verify Direct equals it
    if not isinstance(routes_raw["C80"], Mapping) or "delivery_max_E" not in routes_raw["C80"]:
        raise DenseAssetV2Error("C80 parts must include delivery_max_E")
    dmax = routes_raw["C80"]["delivery_max_E"]
    if isinstance(dmax, bool) or not isinstance(dmax, int):
        raise DenseAssetV2Error("delivery_max_E must be an integer")
    routes: dict[str, Any] = {}
    for route in ("C80", "Direct"):
        p = routes_raw[route]
        if not isinstance(p, Mapping) or set(p.keys()) != {
                "delivery_max_E", "knee_knots", "base_knots", "coefficient_policy",
                "selection_grid"}:
            raise DenseAssetV2Error(f"parts.routes.{route} keys mismatch")
        if p["delivery_max_E"] != dmax:
            raise DenseAssetV2Error("delivery_max_E must be identical across routes")
        routes[route] = {
            "route": route,
            "invariant_fingerprint": ROUTE_INVARIANT_FINGERPRINTS[route],
            "cab_bank_digests": dict(ROUTE_CAB_BANK_DIGESTS[route]),
            "selection_grid": p["selection_grid"],
            "operating_law": default_operating_law(dmax),
            "interpolation_rules": dict(INTERPOLATION_RULES),
            "knee_knots": list(p["knee_knots"]),
            "base_knots": list(p["base_knots"]),
            "coefficient_policy": p["coefficient_policy"],
        }
    asset = {
        "schema": V2_SCHEMA, "asset_version": V2_ASSET_VERSION,
        "binary_rate_hz": BINARY_RATE_HZ, "nam_rate_hz": NAM_RATE_HZ,
        "bins": BIN_COUNT, "knee_bins": list(KNEE_BINS), "taper_bins": list(TAPER_BINS),
        "feature_scale_db": FEATURE_SCALE_DB, "feature_order": list(dense_feature_order()),
        "support_tolerance_db": SUPPORT_TOLERANCE_DB,
        "protocol_sha256": V2_PROTOCOL_SHA256, "table_sha256": TABLE_SHA256,
        "c80_sha256": C80_SHA256, "di_sha256": DI_SHA256,
        "routes": routes,
        "deep_cut_corrections": parts["deep_cut_corrections"],
    }
    validate_dense_v2(asset)
    return asset


__all__ = [
    "V2_SCHEMA", "V2_ASSET_VERSION", "V2_ASSET_FILENAME", "V2_APPROVED_ASSET_SHA256",
    "DenseAssetV2Error", "DenseCalibrationV2", "DeltaPredictionV2", "ComponentPredictionV2",
    "SupportCheckV2", "LawResult", "V2Route", "V2KneeKnot", "V2BaseKnot",
    "V2CoefficientKnot", "V2Support", "V2Provenance", "V2TrainingProvenance",
    "V2CoefficientPolicy", "V2ShiftedSegmentPolicy", "V2SelectionGrid", "V2SelectionKnot", "V2OperatingLaw",
    "V2DeepCutTerm", "V2GainKnot", "V2DeepCutProvenance",

    "law_at", "validate_dense_v2", "serialize_dense_v2", "load_dense_v2", "load_dense_v2_bytes",
    "build_calibration_v2", "default_selection_grid", "default_operating_law",
    "curve_sha256", "nullable_curve_sha256", "weights_sha256_f64le",
    "weights_sha256_f64be",

    "SUPPORT_KIND", "SUPPORT_VERSION",
      "INTERPOLATION_RULES",
]

__all__ = [
    "PREDICTOR_SCHEMA", "SCHEMA_VERSION", "ASSET_VERSION", "ASSET_FILENAME", "CALIBRATION_REVISION",
    "PROTOCOL_VERSION", "PROTOCOL_SHA256", "PROTOCOL_DESCRIPTION", "FREQUENCY_FORMULA",
    "INPUT_COUNT", "OUTPUT_COUNT", "UNITS", "BETWEEN_KNOT_RULE", "OUT_OF_RANGE_RULE",
    "DS_REGIME_RULE", "UNVALIDATED_FOR_F", "SOLVER_NAME", "SOLVER_METHOD",
    "SOLVER_OBJECTIVE", "SOLVER_CONSTRAINTS", "SOLVER_TOLERANCE",
    "LARGE_RESIDUAL_METRIC", "LARGE_RESIDUAL_WARN_DB", "LARGE_RESIDUAL_ACTION",
    "LARGE_RESIDUAL_NOTE", "VALIDATION_EXACT_KNOTS", "VALIDATION_UNVALIDATED",
    "ROUTE_NAMES", "PACKAGED_RESOURCE_PACKAGE", "PACKAGED_RESOURCE_NAME",
    "APPROVED_ASSET_SHA256",
    "PredictorCalibrationError", "PredictorCalibrationMissingError",
    "OperatingPointMetadata", "DensePredictorKnot", "DensePredictorRoute",
    "PredictorUnits", "PredictorProtocol", "PredictorInterpolation", "PredictorSolver",
    "PredictorWarningPolicy", "PredictorValidationNotes", "DensePredictorAsset",
    "matrix_sha256_f64le", "validate_predictor_asset", "serialize_predictor_asset",
    "load_predictor_asset_bytes", "load_predictor_asset", "load_packaged_predictor_asset",
    "build_predictor_asset",
    # characterisation table / clean-parent data loader
    "ROOT", "ASSET_DIR", "TABLE_SCHEMA", "LEGACY_SCHEMAS", "DEFAULT_DS",
    "DRIVE_FLAT", "DEFAULT_CAB_ASSET", "DEFAULT_GUARDS", "CAB_ON_PARAMS",
    "ASSET_ROOT", "CalibrationError", "sha256_file", "select_law",
    "load_table", "Capabilities", "load_cab_row", "load_drive_row",
    "default_cab_preset", "Calibration", "validate_model",
    "load_predictor_for_conversion",
    "validate_stimulus_and_renderer", "validate_table_and_v2",
    "V2_SCHEMA", "V2_ASSET_VERSION", "V2_ASSET_FILENAME", "V2_APPROVED_ASSET_SHA256",
    "V2_PROTOCOL_SHA256", "DenseAssetV2Error", "DenseCalibrationV2", "SupportCheckV2",
    "DeltaPredictionV2", "ComponentPredictionV2", "V2Route", "V2KneeKnot", "V2BaseKnot",
    "V2CoefficientKnot", "V2Support", "V2Provenance", "V2TrainingProvenance",
    "V2CoefficientPolicy", "V2ShiftedSegmentPolicy", "V2SelectionGrid", "V2SelectionKnot",
    "V2OperatingLaw", "V2DeepCutTerm", "V2GainKnot", "V2DeepCutProvenance",
    "law_at", "validate_dense_v2", "serialize_dense_v2", "load_dense_v2",
    "load_dense_v2_bytes", "build_calibration_v2", "default_selection_grid",
    "default_operating_law", "curve_sha256", "nullable_curve_sha256",
    "weights_sha256_f64le", "weights_sha256_f64be",
]


# --------------------------------------------------------------------------- conversion input validation
NATIVE_RATE_HZ = 48000
KEMPER_RATE_HZ = 44100


def validate_model(request: Request) -> tuple[str, int, dict[str, Any], dict[str, Any]]:
    nam = Path(request.nam)
    if not nam.is_file():
        raise CompositionRefusal("missing_nam", stage="outcome",
                                 detail=f"NAM not found: {nam}")
    try:
        info = inspect_file(nam)
    except (InspectionError, OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal("invalid_model", stage="outcome",
                                 detail=f"NAM is not inspectable: {exc}") from exc
    if not info.get("valid"):
        raise CompositionRefusal("invalid_model", stage="outcome",
                                 detail=f"NAM is not valid: {info.get('errors')}")
    nam_info = info.get("nam") or {}
    rate = int(nam_info.get("sample_rate") or NATIVE_RATE_HZ)
    if rate != NATIVE_RATE_HZ:
        raise CompositionRefusal(
            "unsupported_rate", stage="outcome",
            detail=(f"NAM native sample rate {rate} Hz is not supported; the single-cell "
                    f"measurement protocol requires {NATIVE_RATE_HZ} Hz"))
    meta = nam_info.get("metadata")
    if not isinstance(meta, dict):
        try:
            raw = json.loads(nam.read_text(encoding="utf-8"))
            meta = raw.get("metadata") if isinstance(raw, dict) else {}
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            meta = {}
    if not isinstance(meta, dict):
        meta = {}
    return _io_sha256(nam), rate, dict(meta), dict(info)


def _validate_di_audio(di: Path) -> None:
    """Validate the DI with the same strict contract as the downloader.

    The known approved DI hash is an exact-match offline exception.  Every
    other candidate requires a source sidecar whose own SHA-256 is verified;
    an arbitrary local DI is never used as a trusted fallback reference.
    """
    source = av.source_path_for_output(di)
    reference = source if source.is_file() else None
    expected_source_sha = av.TRUSTED_SOURCE_SHA256 if reference is not None else None
    try:
        av.validate_converted_wav(
            di, reference, expected_source_sha256=expected_source_sha,
            approved_sha256=a.DI_SHA256)
    except av.MissingReferenceError as exc:
        raise CompositionRefusal(
            "missing_di_reference", stage="observations",
            detail=(f"no trusted reference for {di}; run fetch_reference_di.py "
                    "to restore the verified 48 kHz source sidecar"),
            details={"path": str(di), "source": str(av.source_path_for_output(di))}) from exc
    except av.AudioValidationError as exc:
        raise CompositionRefusal(
            "invalid_di", stage="observations",
            detail=f"DI stimulus failed reference validation: {di} ({exc})",
            details={"path": str(di), "cause": str(exc),
                     "reference": str(reference) if reference is not None else None}) from exc


def validate_stimulus_and_renderer(request: Request, nam_core: Path
                                    ) -> tuple[str, str, str]:
    di = Path(request.di)
    if not di.is_file():
        raise CompositionRefusal(
            "missing_di", stage="observations",
            detail=("DI stimulus not found: " + str(di) +
                    " (fetch the reference DI or pass --di PATH)"))
    _validate_di_audio(di)
    # The digest remains useful for provenance and cache identity. It is not a
    # whole-file compatibility check: FFmpeg may add metadata or resample
    # slightly differently while producing the same reference stimulus.
    di_sha = _io_sha256(di)
    probe = Path(request.probe)
    if not probe.is_file():
        raise CompositionRefusal(
            "missing_probe", stage="observations",
            detail=f"probe stimulus not found: {probe}")
    probe_sha = _io_sha256(probe)
    if probe_sha != a.PROBE_SHA256:
        raise CompositionRefusal(
            "probe_digest_mismatch", stage="observations",
            detail=("the probe stimulus bytes do not match the calibrated protocol probe digest"),
            details={"path": str(probe), "actual_sha256": probe_sha,
                     "expected_sha256": a.PROBE_SHA256})
    if not Path(nam_core).is_file():
        raise CompositionRefusal(
            "missing_nam_core", stage="observations",
            detail=f"NAM core render binary not found: {nam_core}")
    renderer_sha = _renderer_identity(Path(nam_core))
    return di_sha, probe_sha, renderer_sha


def validate_table_and_v2(assets: Any) -> tuple[Path, str, Any]:
    table_path = Path(assets.table_path)
    if not table_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"characterisation table not found: {table_path}")
    table_sha = _io_sha256(table_path)
    if table_sha != a.TABLE_SHA256:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="assets",
            detail="characterisation table digest does not match the pinned table",
            details={"path": str(table_path), "expected": a.TABLE_SHA256,
                     "actual": table_sha})
    v2_path = Path(assets.v2_asset_path)
    if not v2_path.is_file():
        raise CompositionRefusal("corrupt_required_asset", stage="assets",
                                 detail=f"v2 calibration asset not found: {v2_path}")
    try:
        calibration = load_dense_v2(v2_path, assets.v2_expected_sha256)
    except (DenseAssetV2Error, OSError, ValueError, TypeError) as exc:
        raise CompositionRefusal(
            "corrupt_required_asset", stage="assets",
            detail="v2 calibration asset failed validation", cause=str(exc),
            details={"path": str(v2_path), "expected": assets.v2_expected_sha256})
    return table_path, table_sha, calibration

def load_predictor_for_conversion(override: Any, di_sha: str | None = None) -> DensePredictorAsset:
    """Load and validate the calibrated predictor asset.

    Its stimulus digest describes the calibration provenance. ``di_sha`` is
    retained for call compatibility, but is deliberately not compared with the
    digest of a locally converted WAV container.
    """
    try:
        asset = (load_packaged_predictor_asset() if override is None
                 else validate_predictor_asset(override))
    except PredictorCalibrationMissingError as exc:
        raise CompositionRefusal(
            "missing_calibration_file", stage="predicted_response",
            detail=str(exc),
            details={"kind": exc.kind, "location": exc.location},
        ) from exc
    except PredictorCalibrationError as exc:
        raise CompositionRefusal(
            "predictor_calibration_corrupt", stage="predicted_response",
            detail=str(exc)) from exc
    return asset
