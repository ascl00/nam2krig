"""Frozen application entry point. Keep the source installation's CLI unchanged."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import fetch_reference_di
from nam2krig import cli
from nam2krig.executables import executable


def cache_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "nam2krig"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "nam2krig"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nam2krig"


def pick_model() -> str:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        return filedialog.askopenfilename(parent=root, title="Choose a NAM model",
                                          filetypes=[("NAM models", "*.nam")])
    finally:
        root.destroy()


def shortcut_args(model: Path) -> list[str]:
    if model.suffix.lower() != ".nam" or not model.is_file():
        raise ValueError(f"Choose an existing .nam file: {model}")
    out = model.with_suffix(".krig")
    if os.path.lexists(out):
        raise ValueError(f"Already exists: {out}\nMove or rename it before converting again.")
    return ["--nam", str(model), "--out", str(out)]


def main(args: list[str]) -> int:
    if not args and sys.platform == "win32":
        selected = pick_model()
        if not selected:
            return 0
        args = [selected]
    if len(args) == 1 and not args[0].startswith("-"):
        args = shortcut_args(Path(args[0]))
    parser = cli.build_parser()
    parser.epilog = "Shortcut: nam2krig Model.nam writes Model.krig beside the input."
    parser.set_defaults(di=None, nam_core=Path(executable("render")))
    opts = parser.parse_args(args)
    if not opts.nam.is_file():
        parser.error(f"Model not found: {opts.nam}")
    if opts.di is None:
        opts.di = cache_dir() / "di441.wav"
        if not opts.di.is_file():
            print("First run: downloading and verifying the TONE3000 reference audio...", flush=True)
            if sys.platform != "win32" and getattr(sys, "frozen", False):
                import certifi
                os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            status = fetch_reference_di.main(["--out", str(opts.di)])
            if status:
                return status
    print(f"Converting {opts.nam.name}. This may take a minute...", flush=True)
    return cli.run_request(cli.Request(**vars(opts)))


if __name__ == "__main__":
    argv = sys.argv[1:]
    try:
        sys.exit(main(argv))
    except (OSError, ValueError) as exc:
        print(f"Cannot convert: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if sys.platform == "win32" and (not argv or not argv[0].startswith("-")) and sys.stdin.isatty():
            input("Press Enter to close...")
