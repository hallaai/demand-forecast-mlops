"""Can the checks in drift.py tell the causes apart? Break the data in a known way, see what they say.

Six situations x 20 datasets. The model is trained up to week 151 and validated on the 26 weeks after it.
Something then happens and the checks see 4 weeks. The limits in drift.py were set on datasets 1-10, the
results reported are for datasets 101-120. Run: python -m pipeline.evaluate_drift -> docs/drift_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import medallion as m
from pipeline.drift import diagnose, signals
from pipeline.evaluate_training import H, START, prepared, train
from pipeline.retail import make_retail_sales
from pipeline.train import FEATURES

CASES = ("healthy", "data broke", "leakage", "products changed", "inputs changed", "behaviour changed")
WATCH = ["level", "momentum", "promo"]
CHANGE = START + 34


def scored(model, d):
    x = d.assign(forecast=model.predict(d[FEATURES]), actual=d["target"], level=np.log1p(d["roll_mean_13"]),
                 momentum=d["roll_mean_4"] / (d["roll_mean_13"] + 1))
    return x


def world(sales: pd.DataFrame, case: str, rng) -> pd.DataFrame:
    s = sales.copy()
    weeks = np.sort(s["week"].unique())
    late = s["week"] > weeks[CHANGE]
    if case == "behaviour changed":                               # customers leave: same products, same promotions, less demand
        s.loc[late, "units"] = (s.loc[late, "units"] * 0.65).round().astype(int)
    if case == "inputs changed":                                  # promotions run four times as often and work as before
        on = (s["week"] > weeks[CHANGE - 4]) & (s["promo"] == 0) & (rng.random(len(s)) < 0.35)
        s.loc[on, "units"] = (s.loc[on, "units"] * 1.35).round().astype(int)
        s.loc[on, "promo"] = 1
    return s


def case_signals(seed: int, case: str) -> dict:
    rng = np.random.default_rng(seed)
    sales = make_retail_sales(seed=seed)
    model = train(prepared(sales).query(f"t <= {START - H}"))
    d = prepared(world(sales, case, rng))
    ref = scored(model, d[(d["t"] >= START) & (d["t"] < START + 26)])
    now = scored(model, d[(d["t"] >= CHANGE) & (d["t"] < CHANGE + 4)])
    expected = len(now)
    err = lambda x: float((x["forecast"] - x["actual"]).abs().sum() / x["actual"].sum())             # noqa: E731
    backtest = err(ref)
    first = err(scored(model, d[(d["t"] >= START + 26) & (d["t"] < START + 30)])) if case != "leakage" else None
    if case == "leakage":                                         # the backtest used a feature that is unknown when forecasting
        first, backtest = err(now), LEAKY_BACKTEST * err(ref)
    if case == "data broke":
        hit = rng.random(len(now)) < 0.25                         # a feed fails: a quarter of the rows arrive as zeros
        now.loc[hit, "actual"] = 0.0
    if case == "products changed":                                # a fifth of the range is replaced by new products
        swap = rng.choice(now["series_id"].unique(), 8, replace=False)
        now.loc[now["series_id"].isin(swap), "series_id"] += 1000
    return signals(ref, now, WATCH, expected, backtest, first)


runs = json.loads(Path("docs/training_results.json").read_text())
LEAKY_BACKTEST = float(np.mean([r["leaky_promise"] / r["leaky_live"] for r in runs]))   # measured, not assumed

if __name__ == "__main__":
    seeds = range(1, 11) if "--tune" in sys.argv else range(101, 121)
    table = {c: [case_signals(s, c) for s in seeds] for c in CASES}
    if "--tune" in sys.argv:
        for c in CASES:
            print(c, {k: [round(float(np.quantile([r[k] for r in table[c]], q)), 2) for q in (0, .5, 1)] for k in table[c][0]})
    got = {c: {} for c in CASES}
    for c in CASES:
        for r in table[c]:
            v = diagnose(r)
            got[c][v] = got[c].get(v, 0) + 1
        print(f"{c:<18}", got[c])
    if "--tune" not in sys.argv:
        Path("docs/drift_results.json").write_text(json.dumps({"datasets": len(seeds), "said": got}, indent=1))
