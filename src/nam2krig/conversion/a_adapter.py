"""Compatibility alias: frozen 93A composition adapter lives in contract_adapter."""
from __future__ import annotations

import sys

from . import contract_adapter as _contract_adapter

sys.modules[__name__] = _contract_adapter
