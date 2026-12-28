#!/usr/bin/env python3
"""The converter's exception vocabulary.

One refusal type for every terminal outcome, plus the two selection-sequence
subtypes: a recoverable composition failure the bounded sequence may transition
from (`GainUnavailable`), and a refusal whose report is already on disk
(`RefusedSilently`). The CLI imports these; nothing here imports the CLI.
"""

from __future__ import annotations


class Refusal(RuntimeError):
    """A terminal outcome: the reason is printed once and the exit status is 2."""


class GainUnavailable(Refusal):
    """A selection/composition failure the bounded sequence may recover from.

    Classified at the source (the seam that knows whether the failure is a known
    recoverable one); `code` is stable and `detail` is the legacy refusal text. The
    loop's policy table decides per attempt context whether to append a transition
    or let it stand as a refusal -- exception *messages* are never matched. Left
    unhandled at the end of the sequence it behaves exactly like a refusal (exit 2).
    """

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail or code
        super().__init__(self.detail)


class RefusedSilently(Refusal):
    """The refusal report is written and the reason printed; exit 2 without a second line.

    The guard/class envelope path used to `return 2` from inside the pipeline after
    writing its own refusal file; the attempt loop re-raises instead of returning, so
    the CLI wrapper must not print another REFUSED line for it."""


class PipelineIOError(RuntimeError):
    """An I/O failure during acquisition, composition or publication."""

    def __init__(self, message: str, *, cause: str | None = None):
        super().__init__(message)
        self.detail = message
        self.cause = cause


class CompositionRefusal(RuntimeError):
    """A terminal, user-visible refusal with a stable code and stage."""

    def __init__(self, code: str, *,
                 stage: str = "composition",
                 detail: str | None = None,
                 cause: str | None = None,
                 details=None,
                 warnings: tuple = ()) -> None:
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

    def as_dict(self) -> dict:
        from .conversion.warnings import warning_to_dict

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
