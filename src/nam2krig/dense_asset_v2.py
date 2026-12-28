"""Compatibility facade: v2 calibration loading lives in calibration.loader, evaluation in conversion.predictor."""
from __future__ import annotations

from .calibration import loader as _l
from .dense_types import *  # noqa: F401,F403

for _name in dir(_l):
    if not _name.startswith("__"):
        globals().setdefault(_name, getattr(_l, _name))

APPROVED_ASSET_SHA256 = _l.V2_APPROVED_ASSET_SHA256
ASSET_FILENAME = _l.V2_ASSET_FILENAME
ASSET_VERSION = _l.V2_ASSET_VERSION
PROTOCOL_SHA256 = _l.V2_PROTOCOL_SHA256
SCHEMA = _l.V2_SCHEMA
_parse_strict_json = _l._v2_parse_strict_json
_parse_finite = _l._v2_parse_finite
_canonical_bytes = _l._v2_canonical_bytes
_validate_route = _l._v2_validate_route
_assert_float = _l._v2_assert_float
_assert_int = _l._v2_assert_int
_assert_sha = _l._v2_assert_sha
_assert_text = _l._v2_assert_text

from .conversion.predictor import (  # noqa: E402,F401
    deep_cut_activations_v2, deep_cut_activation_v2, drive_features_v2,
    drive_support_metrics_v2, drive_support_mass_metrics_v2, check_support_v2,
    predict_delta_v2, predict_knees_v2, predict_base_v2,
)
