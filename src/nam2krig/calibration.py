#!/usr/bin/env python3
"""Calibrated data access: the characterisation table, cab rows and drive rows.

Table access lives here so that *calibrated data* stays separate from *record
composition* (`nam2krig.record`) and from the policy decisions (the CLI root).
Nothing in this module measures or
composes: it loads, validates and selects compiled rows, and refuses instead
of falling back silently.

Design rules
------------

* The table is loaded and validated **once per conversion**: `Calibration.load`
  parses the JSON a single time; the cell row, cab row and drive row all come
  from that one parse. The module-level functions (`load_table`,
  `load_cab_row`, `load_drive_row`) keep the standalone path-based API for
  tests and tools — each parses once per call.
* Source rows are treated as immutable: callers that need per-attempt
  overrides take a deep copy with `Calibration.copy_row`. Nested parameter
  lists (256-entry curves, `param_units`) are never shared between candidate
  rows, and evaluating one candidate cannot mutate a previously selected row.
* Errors are `CalibrationError` carrying the exact legacy refusal text; the
  root CLI maps them onto its own refusal type at the adapter boundary (the
  runtime package must not import the CLI).

Capabilities are **derived from the data**, not assumed: the record/high-cell
DS rung, the clean-cell rungs (`clean_ds` keys), H3-law availability
(`gain_law_ds` per-rung blocks with a base fallback) and per-Gain flat-response
availability (`gain_flat_ds`, with `gain_flat_for_ds` = rows measured at
exactly this rung) are four different things. Compression can compose at a
setting that has no matching legacy H3 law; see `Capabilities`.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = "nam-krig-char/7"
LEGACY_SCHEMAS = ("nam-krig-char/1", "nam-krig-char/2", "nam-krig-char/3",
                  "nam-krig-char/4", "nam-krig-char/5", "nam-krig-char/6")
DEFAULT_DS = 14336   # 4 dB less DistortionSense than the rail: the owner's hardware noise floor
DRIVE_FLAT = "flat"
#: The compiled cab asset `--cab auto` ships when it is on disk (else the first preset row).
DEFAULT_CAB_ASSET = "synthetic-generic-4x12-v1.kpreset"
DEFAULT_GUARDS = {"model_transfer_d_max_db": 6.0,
                  "record_mean_shift_max_db": 4.0,
                  "record_rms_dist_max_db": 8.0}
#: The cabinet stage's two live switches: `1536:0` Type selects the stage state and
#: `1536:2` EnableParam is the record switch; a cab-enabled rig sets both.
CAB_ON_PARAMS = {"1536:0": 1, "1536:2": 1}

ASSET_ROOT = ROOT   #: where table-relative cabinet asset paths resolve by default


class CalibrationError(RuntimeError):
    """A table/cab/drive row could not be loaded or validated. The text is the
    user-facing refusal message; the root CLI maps it onto its refusal type."""


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(path, asset_root: Path | None = None) -> Path:
    """Resolve a table-relative path against the explicit asset root (None: the repo)."""
    p = Path(path)
    return p if p.is_absolute() else (ASSET_ROOT if asset_root is None else Path(asset_root)) / p


# --------------------------------------------------------------------------- cells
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
    if schema not in (SCHEMA, *LEGACY_SCHEMAS):
        raise CalibrationError(f"table schema is {schema!r}, expected {SCHEMA!r}")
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


# ------------------------------------------------------------------------ capabilities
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
    def from_raw(cls, raw: dict, ds: int) -> "Capabilities":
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


# --------------------------------------------------------------------------- cab rows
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
    from . import build_rig as br  # local import: the asset-bank reader is a sibling module

    if cab == "off":
        return None
    schema = raw.get("schema")
    if schema not in (SCHEMA, *LEGACY_SCHEMAS):
        raise CalibrationError(f"table schema is {schema!r}, expected {SCHEMA!r}")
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


# -------------------------------------------------------------------------- drive rows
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

    Public checkouts carry both generated first-party presets
    (`synthetic-generic-4x12-v1.kpreset` and `synthetic-flat-control.kpreset`), so the default
    normally resolves on disk. Returns None when the selected preset row or its asset file is
    **not on disk** (for example a checkout missing the shipped fixture or an older table naming
    a user-supplied preset). `auto` then builds a Direct-Amp rig with the model's own cabinet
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


# ---------------------------------------------------------------------------- bundle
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
    def load(cls, path: Path, rate: int, ds: int = DEFAULT_DS) -> "Calibration":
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

    def at_ds(self, ds: int) -> "Calibration":
        """A sibling bundle for another `--ds` rung from the same parse.

        The selection sequence may need a different rung (the hot-clean retry); the
        raw table is parsed once per conversion and re-validated per rung, so no
        attempt re-reads the file."""
        return Calibration(source_path=self.source_path, rate=self.rate, ds=int(ds),
                           row=_validate_cell(self._raw, self.rate, int(ds)),
                           capabilities=Capabilities.from_raw(self._raw, int(ds)),
                           _raw=self._raw)
