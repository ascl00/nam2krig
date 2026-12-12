#!/usr/bin/env python3
"""Fetch the reference DI from TONE3000's own repository — this tool does **not** redistribute it.

Why a fetch rather than a bundled asset, and why we think this is the right call:

  * every conversion needs a **stimulus**: the record is `p_nam - p_flat`, a ratio of band powers measured on
    one input signal. No stimulus, no measurement.
  * the reference this converter was characterised on is TONE3000's `Power Thrash - Guitar.wav`, from the
    public input library that the TONE3000 website uses for its in-browser NAM player. That repository
    (`tone-3000/neural-amp-modeler-wasm`) carries an **MIT licence** (*MIT, Copyright (c) 2026 TONE3000*), so
    using and redistributing the file is very likely permitted with attribution.
  * **we are not lawyers, so we do not redistribute it.** Fetching it from the copyright holder's own repository
    avoids the question entirely: the file travels from them to you.

The download is verified against the sha256 `char/table.json` was compiled with, so a changed or truncated file
is refused rather than silently used. It lands at `fixtures/di441.wav`, which is what the table's `di.path` and
the converter's `--di` default expect (and `fixtures/` is gitignored — the file is never committed).

    python3 fetch_reference_di.py                # -> fixtures/di441.wav (44.1 kHz)
    python3 fetch_reference_di.py --verify       # check an existing copy, download nothing
    python3 fetch_reference_di.py --out path --rate 48000
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent

REPO = "https://github.com/tone-3000/neural-amp-modeler-wasm"
RAW = "https://raw.githubusercontent.com/tone-3000/neural-amp-modeler-wasm/main"
FILE = "library/inputs/Power Thrash - Guitar.wav"          # the characterisation stimulus
LICENCE = "MIT, Copyright (c) 2026 TONE3000"
LICENCE_URL = f"{RAW}/LICENSE"
URL = f"{RAW}/library/inputs/Power%20Thrash%20-%20Guitar.wav"

# the exact bytes the shipped characterisation table was compiled against (48 kHz / 24-bit / mono)
SHA256 = "778488c3fd7b969338558994724a398220fd5d4db493752c0059f590bb041171"
SIZE = 2555936
DEFAULT_OUT = ROOT / "fixtures" / "di441.wav"
SOXR = "aresample=resampler=soxr:precision=28"


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: pathlib.Path, expected: str | None = None) -> tuple[bool, str]:
    """True when `path` is the exact file the table was compiled against."""
    expected = expected or SHA256            # late-bound so the constant can be patched in tests
    if not path.is_file():
        return False, f"missing: {path}"
    got = sha256_of(path)
    if got != expected:
        return False, f"sha256 {got} does not match {expected}"
    return True, f"sha256 {got} ok"


def cache_path(out: pathlib.Path, rate: int) -> pathlib.Path:
    """The verified 48 kHz download; at 48 kHz `--out` *is* the download."""
    return out if rate == 48000 else out.with_name(out.stem + "_source.wav")


def fetch(url: str = URL, opener=None) -> bytes:
    """The download itself, with the opener injectable so it can be tested without a network."""
    open_fn = opener or urllib.request.urlopen
    with open_fn(url, timeout=60) as r:
        return r.read()


def resample(src: pathlib.Path, dst: pathlib.Path, rate: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", SOXR,
                        "-ar", str(rate), "-ac", "1", "-c:a", "pcm_f32le", str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {r.stderr.strip()[-500:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                    help=f"where to write the stimulus (default {DEFAULT_OUT.relative_to(ROOT)})")
    ap.add_argument("--rate", type=int, default=44100, choices=(44100, 48000),
                    help="output rate (default 44100, the DSP's rate)")
    ap.add_argument("--verify", action="store_true", help="only verify an existing copy")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args(argv)

    if args.verify:
        src = cache_path(args.out, args.rate)
        if not src.is_file() and args.rate == 48000 and args.out.is_file():
            src = args.out
        if not src.is_file():
            print(f"FAIL  no verified copy at {src} — run without --verify to download the reference",
                  file=sys.stderr)
            print(f"source: {URL}\nlicence: {LICENCE}", file=sys.stderr)
            return 2
        ok, why = verify(src)
        print(("ok   " if ok else "FAIL ") + f"{src}: {why}")
        if args.out.is_file() and args.out != src:
            print(f"       {args.out}: sha256 {sha256_of(args.out)} ({args.rate} Hz derivative)")
        if not ok:
            print(f"source: {URL}\nlicence: {LICENCE}")
        return 0 if ok else 2

    cache = cache_path(args.out, args.rate)
    if cache.is_file() and not args.force:
        ok, why = verify(cache)
        if not ok:
            print(f"FAIL  existing {cache}: {why}\nre-run with --force", file=sys.stderr)
            return 2
        print(f"using existing {cache} ({why})")
    else:
        print(f"fetching {FILE}\n  from {URL}\n  licence: {LICENCE}")
        try:
            data = fetch()
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"error: download failed ({exc})\n"
                  f"download it manually from {URL}\n"
                  f"and pass it with --out or the converter's --di", file=sys.stderr)
            return 2
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
        ok, why = verify(cache)
        if not ok:
            cache.unlink(missing_ok=True)
            print(f"FAIL  downloaded file: {why}\n"
                  f"the upstream file has changed; this converter expects the bytes it was "
                  f"characterised with. See {REPO}", file=sys.stderr)
            return 2
        print(f"verified {why}")

    if args.rate != 48000:
        resample(cache, args.out, args.rate)
        print(f"wrote {args.out} ({args.rate} Hz) — the converter's default `--di`")
    elif cache != args.out:
        shutil.copyfile(cache, args.out)
        print(f"wrote {args.out}")
    print(f"\nlicence: {LICENCE} — the full notice is at {LICENCE_URL}\n"
          f"if you redistribute the file, carry that notice with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
