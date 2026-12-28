#!/usr/bin/env python3
"""Shared typed contract pieces for the Task 93B measurement/selection stages.

The Task 93A fixture/contract freeze was not present when 93B was implemented.
This module therefore carries the minimal immutable stage-warning shape from
``handover/proposed_design.md`` (stable code, stage, observed value or bins,
applicable range, action and plain-language consequence).  If 93A publishes a
frozen warning/record contract, adopt and verify against it at integration time.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WARNING_SCHEMA = "nam2krig.stage-warning/1"


@dataclass(frozen=True, kw_only=True)
class StageWarning:
    """One ordered, machine-stable warning from a conversion stage.

    ``code`` is the stable identifier; ``stage`` names the owning stage.
    ``observed`` carries the observed value or summary text, ``bins`` the
    affected k coordinates (when applicable), ``ranges_hz`` the affected
    frequency ranges, ``applicable_range`` the range a rule applies to,
    ``action`` what the pipeline did and ``consequence`` the plain-language
    user-facing consequence.  Multiple warnings stay in creation order.
    """

    code: str
    stage: str
    observed: str = ""
    bins: tuple[int, ...] = ()
    ranges_hz: tuple[tuple[float, float], ...] = ()
    applicable_range: str = ""
    action: str = ""
    consequence: str = ""
    schema: str = WARNING_SCHEMA

    @property
    def message(self) -> str:
        """Plain-language sentence suitable for CLI/report presentation."""
        if self.consequence:
            return str(self.consequence)
        return str(self.code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "code": str(self.code),
            "stage": str(self.stage),
            "observed": str(self.observed),
            "bins": [int(k) for k in self.bins],
            "ranges_hz": [[float(a), float(b)] for a, b in self.ranges_hz],
            "applicable_range": str(self.applicable_range),
            "action": str(self.action),
            "consequence": str(self.consequence),
        }


def jsonable(value: Any) -> Any:
    """Recursively convert frozen records/tuples/paths to finite JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return jsonable(dataclasses.asdict(value))
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    return str(value)


def json_sha256(value: Any) -> str:
    """SHA-256 of canonical compact JSON for an immutable result."""
    import hashlib

    payload = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


__all__ = ["WARNING_SCHEMA", "StageWarning", "jsonable", "json_sha256"]
