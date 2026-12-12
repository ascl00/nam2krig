#!/usr/bin/env python3
"""The far-build score: how likely is this conversion to land further from the source
than the default build?

Fitted on **758 conversions** (the development corpus), label = the listening
distance above 8 dB ("not usable"), leave-one-out **AUC 0.929**. This uses only
quantities the converter already computes — the composed record's fit and level, the source's rail slope, the
Gain law's own predicted residual, the source's crest, and the model-transfer distance `d`.

Why one feature is not enough: every single one is weak or inverted (the record fit is **AUC 0.06**, i.e. it
marks the clean-cell boost cohort only), while the six together separate the
far class because they describe the *three* mechanisms: an operating point the cell cannot reach (fit /
r_mean / residual), a source whose output does not follow its input (rail_slope), and a transfer that is not
the calibration's (model_d / crest).

    PYTHONPATH=src python3 -m nam2krig.far_score --fit 30 --r-mean 15 --rail-slope 0.10 --residual 0.3 --crest 4.2 --model-d 9

The score is **advice, not a verdict**: it was fitted on metric-far labels, and the metric over-calls ~24 % of
the sources the ear finds usable, so a high score means "further from the source advised", never "refuse".
It is *not* ear-
validated yet.
"""
from __future__ import annotations

import argparse
import json
import math

# fitted on the development corpus (LOO AUC 0.929, n=700, pos=217)
COEFFICIENTS = {
    "schema": "far-score/1",
    "features": ["fit", "r_mean", "rail_slope", "residual", "crest", "model_d"],
    "mu": [0.16265142857142853, -11.826047142857133, 0.5734061814285707,
           0.7163657142857147, 4.684029999999998, 12.552948571428562],
    "sd": [1.2587910201634152, 10.711279585320998, 0.3183349000723761,
           1.1815224561261588, 1.615140078237884, 6.126400620584133],
    "w": [-0.9698381361356078, 0.9905236740431977, 0.4960549508955842,
          -1.332744467400336, -1.745018677258743, -1.2743941349928771, -0.8463543725747624],
    "auc": 0.9293871826430432,
    "n": 700,
    "pos": 217,
}

#: the operating point of the corpus: a score at or above this flags 84 % of the far builds and 4 % of the
#: near ones (the corpus's numbers at 0.7; 0.6 is 88 %/7 %, 0.8 is 71 %/2 %).
DEFAULT_CUT = 0.7


def score(features: dict) -> float | None:
    """The probability that this build lands far (None when a feature is missing)."""
    c = COEFFICIENTS
    z = c["w"][0]
    for i, name in enumerate(c["features"]):
        v = features.get(name)
        if v is None:
            return None
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v):
            return None
        z += c["w"][i + 1] * ((v - c["mu"][i]) / c["sd"][i])
    return 1.0 / (1.0 + math.exp(-z))


def advice(features: dict, cut: float = DEFAULT_CUT) -> dict:
    p = score(features)
    return {"schema": "far-score/1", "score": None if p is None else round(p, 4),
            "cut": cut, "far_advised": None if p is None else bool(p >= cut),
            "auc": COEFFICIENTS["auc"], "n": COEFFICIENTS["n"], "pos": COEFFICIENTS["pos"],
            "basis": "fitted on 758 conversions (metric-far > 8 dB), leave-one-out; advice, not a verdict"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in COEFFICIENTS["features"]:
        ap.add_argument("--" + name.replace("_", "-"), dest=name, type=float, required=True)
    ap.add_argument("--cut", type=float, default=DEFAULT_CUT)
    args = ap.parse_args(argv)
    feats = {name: getattr(args, name) for name in COEFFICIENTS["features"]}
    print(json.dumps({**advice(feats, args.cut), "features": feats}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
