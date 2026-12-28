"""Structured refusal vocabulary for the Task 93 single-cell composition stages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class CompositionRefusal(RuntimeError):
    """A terminal, user-visible refusal with a stable code and stage.

    ``code`` is the stable machine-readable cause, ``stage`` names the stage
    that stopped, and ``detail`` is the plain-language explanation.  ``cause``
    may carry the underlying exception text for corrupt assets or I/O.  The
    refusal never implies a rig was published: callers only publish after the
    final read-back succeeds.
    """

    def __init__(self, code: str, *,
                 stage: str = "composition",
                 detail: str | None = None,
                 cause: str | None = None,
                 details: Mapping[str, Any] | None = None,
                 warnings: tuple[Any, ...] = ()) -> None:
        self.code = str(code)
        self.stage = str(stage)
        self.cause = None if cause is None else str(cause)
        self.details = dict(details or {})
        self.warnings = tuple(warnings)
        text = detail or self.code
        if cause and cause not in text:
            text = f"{text}: {cause}"
        self.detail = text
        super().__init__(f"{self.code}: {text}")

    def as_dict(self) -> dict[str, Any]:
        from .warnings import warning_to_dict

        return {
            "status": "refused",
            "code": self.code,
            "stage": self.stage,
            "detail": self.detail,
            "cause": self.cause,
            "details": dict(self.details),
            "warnings": [warning_to_dict(w) if not isinstance(w, dict) else w
                         for w in self.warnings],
        }
