"""Compatibility facade: container generation lives in :mod:`nam2krig.kemper.container`."""
from __future__ import annotations

from .kemper.container import (
    DEFAULTS_PATH, GenError, MANUFACTURER, SCHEMA,
    generate, load_defaults_skeleton, main,
)


def load_defaults(path=None):
    return load_defaults_skeleton(path)


__all__ = [
    "DEFAULTS_PATH", "GenError", "MANUFACTURER", "SCHEMA", "generate",
    "load_defaults", "load_defaults_skeleton", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
