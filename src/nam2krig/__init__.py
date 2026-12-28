"""nam2krig — convert a Neural Amp Modeler (``.nam``) model into a Kemper rig.

Public API exports are lazy so importing a leaf stage never pulls in the CLI or
pipeline layers.  The historical ``nam2krig.converter.convert`` adapter remains
available and shares the same pipeline conversion function.
"""
from __future__ import annotations

import importlib

__version__ = "0.1.0"

_EXPORTS = {
    "convert": ("pipeline", "convert"),
    "CompositionRefusal": ("errors", "CompositionRefusal"),
    "BuildResult": ("pipeline", "BuildResult"),
    "PipelineServices": ("pipeline", "PipelineServices"),
    "Request": ("request", "Request"),
    "ResolvedPaths": ("request", "ResolvedPaths"),
    "resolve_paths": ("request", "resolve_paths"),
    "Refusal": ("errors", "Refusal"),
    "RefusedSilently": ("errors", "RefusedSilently"),
    "GainUnavailable": ("errors", "GainUnavailable"),
    "main": ("cli", "main"),
    "parse_request": ("cli", "parse_request"),
    "build_parser": ("cli", "build_parser"),
    "run_request": ("cli", "run_request"),
    "warning_classification": ("report", "classify_warnings"),
}

__all__ = sorted([*_EXPORTS, "__version__"])


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attr = target
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attr)
    globals()[name] = value
    return value
