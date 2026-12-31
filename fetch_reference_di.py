#!/usr/bin/env python3
"""Fetch the reference DI from TONE3000's own repository.

Every conversion needs a **stimulus**: the record is `p_nam - p_flat`, a ratio of band powers measured on one
input signal. This converter was characterised on `Power Thrash - Guitar.wav` from the public input library of
`tone-3000/neural-amp-modeler-wasm` (MIT, Copyright (c) 2026 TONE3000). That recording is not redistributed
here; this script downloads it from the copyright holder and verifies the SHA-256 of the original
48 kHz download. The 44.1 kHz derivative must be mono float32 with exactly
782,742 frames and finite samples, and must be numerically equivalent to the trusted source
within explicit tolerances. Container bytes are not compared. Downloads and
conversions are published only after temporary files pass validation.

It lands at `fixtures/di441.wav`, which is what the table's `di.path` and the converter's `--di` default expect
(`fixtures/` is gitignored — the file is never committed). The NAM models listed
in `fixtures/README.md` are optional test fixtures and are not downloaded by this
script. Keep the upstream licence and copyright notice with any redistributed copy.

    python3 fetch_reference_di.py                # -> fixtures/di441.wav (44.1 kHz)
    python3 fetch_reference_di.py --verify       # check an existing copy, download nothing
    python3 fetch_reference_di.py --out path --rate 48000
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nam2krig import audio_validation as av  # noqa: E402
from nam2krig.contracts import DI_SHA256 as APPROVED_DI_SHA256  # noqa: E402

REPO = "https://github.com/tone-3000/neural-amp-modeler-wasm"
RAW = "https://raw.githubusercontent.com/tone-3000/neural-amp-modeler-wasm/main"
FILE = "library/inputs/Power Thrash - Guitar.wav"          # the characterisation stimulus
LICENCE = "MIT, Copyright (c) 2026 TONE3000"
LICENCE_URL = f"{RAW}/LICENSE"
URL = f"{RAW}/library/inputs/Power%20Thrash%20-%20Guitar.wav"

# The exact upstream 48 kHz / 24-bit / mono download. This is a source-file pin;
# converted WAV containers and samples are not required to be byte-identical.
SHA256 = av.TRUSTED_SOURCE_SHA256
SIZE = 2555936
DEFAULT_OUT = ROOT / "fixtures" / "di441.wav"
SOXR = av.RESAMPLER


def sha256_of(path: pathlib.Path) -> str:
    return av.sha256_of(path)


def verify(path: pathlib.Path, expected: str | None = None) -> tuple[bool, str]:
    """True when `path` is the exact pinned upstream download."""
    return av.verify_source(path, expected or SHA256)


def cache_path(out: pathlib.Path, rate: int) -> pathlib.Path:
    """The verified 48 kHz download; at 48 kHz `--out` *is* the download."""
    return out if rate == 48000 else av.source_path_for_output(out)


def fetch(url: str = URL, opener=None) -> bytes:
    """The download itself, with the opener injectable so it can be tested without a network."""
    open_fn = opener or urllib.request.urlopen
    with open_fn(url, timeout=60) as r:
        return r.read()


def validate_derivative(src: pathlib.Path | None, dst: pathlib.Path, rate: int) -> dict:
    """Validate a derivative, allowing only the approved exact-match exception."""
    if rate != av.REFERENCE_RATE_HZ:
        raise ValueError(f"reference derivatives must be {av.REFERENCE_RATE_HZ} Hz")
    return av.validate_converted_wav(
        dst, src,
        expected_source_sha256=SHA256 if src is not None else None,
        approved_sha256=APPROVED_DI_SHA256)


def _temporary_path(destination: pathlib.Path) -> pathlib.Path:
    """Create a temporary file beside destination for atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep a WAV suffix so ffmpeg can select the muxer from the temporary name.
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".wav",
                                dir=destination.parent)
    os.close(fd)
    return pathlib.Path(name)


def write_verified_download(data: bytes, destination: pathlib.Path) -> str:
    """Write, verify, and atomically publish a downloaded source file."""
    temporary = _temporary_path(destination)
    try:
        temporary.write_bytes(data)
        ok, why = verify(temporary)
        if not ok:
            raise ValueError(why)
        os.replace(temporary, destination)
        return why
    finally:
        temporary.unlink(missing_ok=True)


def resample(src: pathlib.Path, dst: pathlib.Path, rate: int) -> None:
    """Generate and validate a temporary derivative before replacing `dst`."""
    temporary = _temporary_path(dst)
    try:
        try:
            r = subprocess.run([av.FFMPEG, "-v", "error", "-y", "-i", str(src), "-af", SOXR,
                                "-ar", str(rate), "-ac", "1", "-c:a", "pcm_f32le", str(temporary)],
                               capture_output=True, text=True)
        except OSError as exc:
            raise ValueError(f"ffmpeg could not be run: {exc}") from exc
        if r.returncode != 0:
            raise ValueError(f"ffmpeg failed: {r.stderr.strip()[-500:]}")
        validate_derivative(src, temporary, rate)
        os.replace(temporary, dst)
    finally:
        temporary.unlink(missing_ok=True)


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
        if args.rate == 48000:
            if not src.is_file():
                print(f"FAIL  no verified source at {src} — run without --verify to download the reference",
                      file=sys.stderr)
                print(f"source: {URL}\nlicence: {LICENCE}", file=sys.stderr)
                return 2
            ok, why = verify(src)
            print(("ok   " if ok else "FAIL ") + f"{src}: {why}")
            if not ok:
                print(f"source: {URL}\nlicence: {LICENCE}")
                return 2
            return 0
        if not args.out.is_file():
            print(f"FAIL  no converted derivative at {args.out}", file=sys.stderr)
            return 2
        reference = src if src.is_file() else None
        try:
            info = validate_derivative(reference, args.out, args.rate)
        except av.MissingReferenceError:
            print(f"FAIL  no verified source at {src} — run without --verify to download the reference",
                  file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"FAIL  {args.out}: {exc}", file=sys.stderr)
            return 2
        print(f"ok   {args.out}: {args.rate} Hz, mono float32, {info['frames']} frames, "
              f"max_abs_error={info['max_abs_error']:.9g}")
        return 0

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
        try:
            why = write_verified_download(data, cache)
        except (OSError, ValueError) as exc:
            print(f"FAIL  downloaded file: {exc}\n"
                  f"the upstream file has changed; this converter expects the bytes it was "
                  f"characterised with. See {REPO}", file=sys.stderr)
            return 2
        print(f"verified {why}")

    if args.rate != 48000:
        try:
            resample(cache, args.out, args.rate)
        except (OSError, ValueError) as exc:
            print(f"FAIL  could not create a valid derivative: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.out} ({args.rate} Hz, validated audio properties) — "
              "the converter's default `--di`")
    elif cache != args.out:
        try:
            write_verified_download(cache.read_bytes(), args.out)
        except (OSError, ValueError) as exc:
            print(f"FAIL  could not copy the verified source: {exc}", file=sys.stderr)
            return 2
        print(f"wrote {args.out}")
    print(f"\nlicence: {LICENCE} — the full notice is at {LICENCE_URL}\n"
          f"if you redistribute the file, carry that notice with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
