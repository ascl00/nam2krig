#!/usr/bin/env python3
"""The converter's exception vocabulary (task 09).

One refusal type for every terminal outcome, plus the two selection-sequence
subtypes: a recoverable composition failure the bounded sequence may transition
from (`GainUnavailable`), and a refusal whose report is already on disk
(`_RefusedSilently`). The CLI imports these; nothing here imports the CLI.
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


class _RefusedSilently(Refusal):
    """The refusal report is written and the reason printed; exit 2 without a second line.

    The guard/class envelope path used to `return 2` from inside the pipeline after
    writing its own refusal file; the attempt loop re-raises instead of returning, so
    the CLI wrapper must not print another REFUSED line for it."""