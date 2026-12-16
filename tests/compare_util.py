#!/usr/bin/env python3
"""Test-side rig comparison harness for the nam2krig refactor.

Standalone and stdlib-only (Python 3.10+). Two modes:

* ``file``  — deep-compare two ``.krig`` files (and optionally their build
  reports): whole-rig bytes first, then structural localisation by event,
  parameter index, string slot and bank hash, then report keys with path /
  timing differences flagged separately from semantic ones.
* ``manifest`` — ``snapshot DIR -o manifest.json`` records sha256 + key
  report fields for every ``*.krig`` in a baseline directory; ``check
  manifest.json DIR2`` re-runs the same against a second build directory
  **without rewriting the baseline**.

Examples::

    python3 tests/compare_util.py file out/base/mesa.krig out/new/mesa.krig \
        -j out/base/mesa.krig.json out/new/mesa.krig.json
    python3 tests/compare_util.py manifest snapshot out/base -o out/base/manifest.json
    python3 tests/compare_util.py manifest check out/base/manifest.json out/new

Exit status: 0 when identical (or fully matching the manifest), 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nam2krig import krig_meta  # noqa: E402
from nam2krig.krig_events import parse_events, parse_krig_events  # noqa: E402

# Report keys whose *values* locate files rather than describe the build.
VOLATILE_KEY_NAMES = {"path", "work", "outdir", "cwd"}
# Report fields carried for manifest comparison (semantic, build-decision).
MANIFEST_FIELDS = (
    ("cell", lambda r: r.get("cell")),
    ("gain", lambda r: r.get("gain")),
    ("cab_mode", lambda r: (r.get("cab") or {}).get("mode")),
    ("ds", lambda r: r.get("ds")),
    ("fixed_gain", lambda r: r.get("fixed_gain_sweep")),
    ("record_fit", lambda r: r.get("record_fit")),
    ("warnings", lambda r: r.get("verify", {}).get("structure_warnings")),
)

FN_NAME = {2: "param", 3: "string", 4: "blob", 6: "extended"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _first_diff(a: bytes, b: bytes) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n


def compare_bytes(pa: Path, pb: Path) -> dict:
    a, b = pa.read_bytes(), pb.read_bytes()
    off = _first_diff(a, b)
    result = {
        "identical": off is None and len(a) == len(b),
        "size_a": len(a), "size_b": len(b),
        "sha256_a": hashlib.sha256(a).hexdigest(),
        "sha256_b": hashlib.sha256(b).hexdigest(),
    }
    if off is not None:
        result["first_diff_offset"] = off
        lo = max(0, off - 8)
        result["context_a"] = a[lo:off + 8].hex()
        result["context_b"] = b[lo:off + 8].hex()
    return result


def _param_events(data: bytes) -> dict[int, list[int]]:
    """unit id -> 14-bit values, straight from the raw frame stream."""
    out: dict[int, list[int]] = {}
    for fn, payload in parse_events(data):
        if fn != 2:
            continue
        unit = payload[1] * 128 + payload[2]
        rest = payload[3:]
        vals = [(rest[i] << 7) | rest[i + 1] for i in range(0, len(rest) - 1, 2)]
        out[unit] = vals
    return out


def _string_events(data: bytes) -> dict[int, bytes]:
    """slot -> raw content for func-3 events (three-byte big-endian address)."""
    out: dict[int, bytes] = {}
    for fn, payload in parse_events(data):
        if fn != 3 or len(payload) < 7:
            continue
        rest = payload[6:-1] if payload.endswith(b"\xF7") else payload[6:]
        slot = int.from_bytes(rest[:3], "big")
        content = rest[3:]
        if content.endswith(b"\x00"):
            content = content[:-1]
        out[slot] = content
    return out


def compare_structure(pa: Path, pb: Path) -> dict:
    """Localise a whole-file difference by event kind and key."""
    da, db = pa.read_bytes(), pb.read_bytes()
    diffs: dict[str, list] = {"events": [], "params": [], "strings": [], "banks": []}

    ev_a, ev_b = parse_events(da), parse_events(db)
    for i in range(max(len(ev_a), len(ev_b))):
        ea = ev_a[i] if i < len(ev_a) else None
        eb = ev_b[i] if i < len(ev_b) else None
        if ea != eb:
            fa = FN_NAME.get(ea[0], ea[0]) if ea else "<missing>"
            diffs["events"].append({"index": i, "func": fa})

    for unit in sorted(set(_param_events(da)) | set(_param_events(db))):
        va = _param_events(da).get(unit)
        vb = _param_events(db).get(unit)
        if va != vb:
            idx = [i for i in range(max(len(va or []), len(vb or [])))
                   if (va or [None] * 99)[i] != (vb or [None] * 99)[i]] \
                if va is not None and vb is not None else "whole-block"
            diffs["params"].append({"unit": unit, "value_indices": idx,
                                    "a": va, "b": vb})

    sa, sb = _string_events(da), _string_events(db)
    for slot in sorted(set(sa) | set(sb)):
        if sa.get(slot) != sb.get(slot):
            diffs["strings"].append({"slot": hex(slot),
                                     "a": (sa.get(slot) or b"").decode("utf-8", "replace"),
                                     "b": (sb.get(slot) or b"").decode("utf-8", "replace")})

    # Bank hashes through the real consumer, last-wins per bank.
    _, blobs_a = parse_krig_events(pa)
    _, blobs_b = parse_krig_events(pb)
    for bank in sorted(set(blobs_a) | set(blobs_b)):
        ba, bb = blobs_a.get(bank), blobs_b.get(bank)
        if ba != bb:
            diffs["banks"].append({
                "bank": hex(bank),
                "bytes_a": None if ba is None else len(ba),
                "bytes_b": None if bb is None else len(bb),
                "sha256_a": None if ba is None else hashlib.sha256(ba).hexdigest()[:16],
                "sha256_b": None if bb is None else hashlib.sha256(bb).hexdigest()[:16],
            })

    # Readable string slots through krig_meta (names, author, ...).
    try:
        ma = {hex(k): v for k, v in krig_meta.read_strings(pa).items()}
        mb = {hex(k): v for k, v in krig_meta.read_strings(pb).items()}
    except Exception as exc:  # pragma: no cover - diagnostic only
        ma = mb = {"error": str(exc)}
    diffs["meta_strings"] = [
        {"slot": s, "a": ma.get(s), "b": mb.get(s)}
        for s in sorted(set(ma) | set(mb)) if ma.get(s) != mb.get(s)]

    return {"identical": not any(diffs.values()), "diffs": diffs}


def _walk_json(a, b, path="$"):
    """Yield (json_path, kind, a_val, b_val) with volatile leaves separated."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            yield from _walk_json(a.get(key), b.get(key), f"{path}.{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from _walk_json(x, y, f"{path}[{i}]")
    elif a != b:
        leaf = path.rsplit(".", 1)[-1].split("[")[0]
        kind = "volatile" if leaf in VOLATILE_KEY_NAMES else "semantic"
        # Numeric lists/floats: report the delta instead of exact equality.
        yield path, kind, a, b


def compare_reports(ja: Path | None, jb: Path | None) -> dict:
    if ja is None or jb is None:
        return {"skipped": "no reports given"}
    ra = json.loads(Path(ja).read_text())
    rb = json.loads(Path(jb).read_text())
    semantic, volatile = [], []
    for path, kind, x, y in _walk_json(ra, rb):
        entry = {"path": path, "a": x, "b": y}
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) \
                and not isinstance(x, bool) and not isinstance(y, bool):
            entry["delta"] = x - y
        (semantic if kind == "semantic" else volatile).append(entry)
    return {"identical": not semantic, "semantic_diffs": semantic,
            "volatile_diffs": volatile}


def cmd_file(args: argparse.Namespace) -> int:
    pa, pb = Path(args.a), Path(args.b)
    ok = True
    print(f"== bytes ==\n{json.dumps(compare_bytes(pa, pb), indent=2)}")
    struct = compare_structure(pa, pb)
    ok &= struct["identical"]
    print("== structure ==")
    if struct["identical"]:
        print("  structurally identical")
    else:
        for kind, rows in struct["diffs"].items():
            if rows:
                print(f"  {kind}:")
                for row in rows[:20]:
                    print(f"    {json.dumps(row)}")
    report = compare_reports(Path(args.json_a) if args.json_a else None,
                             Path(args.json_b) if args.json_b else None)
    print("== reports ==")
    if report.get("skipped"):
        print(f"  {report['skipped']}")
    elif report["identical"]:
        print("  semantic keys identical "
              f"({len(report['volatile_diffs'])} volatile diffs)")
        for row in report["volatile_diffs"][:10]:
            print(f"    volatile: {row['path']}")
    else:
        ok = False
        print(f"  SEMANTIC DIFFS ({len(report['semantic_diffs'])}):")
        for row in report["semantic_diffs"][:40]:
            print(f"    {json.dumps(row)}")
        for row in report["volatile_diffs"][:10]:
            print(f"    volatile: {row['path']}")
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


def _snap_one(krig: Path) -> dict:
    entry = {"sha256": sha256_file(krig), "bytes": krig.stat().st_size}
    report = krig.with_suffix(".krig.json")
    if report.is_file():
        data = json.loads(report.read_text())
        for name, fn in MANIFEST_FIELDS:
            try:
                entry[name] = fn(data)
            except Exception:  # pragma: no cover - defensive
                entry[name] = "<unreadable>"
    return entry


def _case_files(target: Path) -> dict[str, Path]:
    """All rig files under a build directory, keyed by relative POSIX name.

    Intermediate renders live in ``*_work/`` directories and are not cases.
    """
    out = {}
    for krig in sorted(target.rglob("*.krig")):
        if any(part.endswith("_work") or part == "work" for part in krig.parts):
            continue
        out[krig.relative_to(target).as_posix()] = krig
    return out


def cmd_manifest(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if args.action == "snapshot":
        manifest = {"root": str(target), "cases": {}}
        for name, krig in _case_files(target).items():
            manifest["cases"][name] = _snap_one(krig)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote {out} ({len(manifest['cases'])} cases)")
        return 0

    # check: compare DIR against a saved manifest; never write the baseline.
    if not args.candidate:
        raise SystemExit("manifest check needs a candidate directory")
    target = Path(args.candidate)
    baseline = json.loads(Path(args.target).read_text())
    failures = []
    seen = set()
    for name, krig in _case_files(target).items():
        want = baseline["cases"].get(name)
        if want is None:
            failures.append(f"{name}: not in baseline manifest")
            continue
        seen.add(name)
        got = _snap_one(krig)
        for key, val in want.items():
            if got.get(key) != val:
                failures.append(f"{name}.{key}: baseline {val!r} vs {got.get(key)!r}")
    for name in sorted(set(baseline["cases"]) - seen):
        failures.append(f"{name}: missing from {target}")
    if failures:
        print("MANIFEST MISMATCH:")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"manifest matches: {len(seen)} cases")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("file", help="deep-compare two .krig files")
    f.add_argument("a")
    f.add_argument("b")
    f.add_argument("-j", "--json", nargs=2, metavar=("A_JSON", "B_JSON"),
                   dest="json_pair")
    f.add_argument("--json-a", dest="json_a")
    f.add_argument("--json-b", dest="json_b")

    m = sub.add_parser("manifest", help="snapshot / check build directories")
    m.add_argument("action", choices=("snapshot", "check"))
    m.add_argument("target", help="directory to snapshot; or the baseline manifest "
                                  "file when checking")
    m.add_argument("candidate", nargs="?", help="build directory to check against "
                                                "the baseline manifest (never written)")
    m.add_argument("-o", "--out", help="manifest path for snapshot")

    args = p.parse_args(argv)
    if args.cmd == "file":
        if args.json_pair:
            args.json_a, args.json_b = args.json_pair
        return cmd_file(args)
    if args.action == "snapshot" and not args.out:
        p.error("snapshot needs -o manifest.json")
    return cmd_manifest(args)


if __name__ == "__main__":
    sys.exit(main())