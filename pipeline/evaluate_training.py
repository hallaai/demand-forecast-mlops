"""How to split, how much history, how often to retrain. Each answered by an experiment on 5 datasets.

    split     a random split mixes past and future: it promises an error the real future does not deliver
    history   error against the number of weeks trained on
    retrain   never / every 13 / 4 / 1 weeks from scratch, or a weekly fine-tune (15 extra trees on the
              last 13 weeks) with a full retrain every 13 weeks. Demand of two categories jumps half-way.

LightGBM, 4 weeks ahead, WAPE per product. Run: python -m pipeline.evaluate_training -> docs/training_results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from pipeline import medallion as m
from pipeline.retail import make_retail_sales
from pipeline.train import FEATURES, fit, supervised

H, START = 4, 151


def wape(y, f):
    return float(np.abs(y - f).sum() / y.sum())


def prepared(sales):
    d = supervised(m.gold(m.silver(m.bronze(sales))), H)
    weeks = np.sort(sales["week"].unique())
    return d.assign(t=np.searchsorted(weeks, d["week"].to_numpy()))


def train(d):
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, objective="poisson", random_state=0,
                             verbose=-1).fit(d[FEATURES], d["target"])


def split_and_history(seed):
    d = prepared(make_retail_sales(seed=seed))
    known, future = d[d["t"] <= START - H], d[d["t"] >= START]
    pick = np.random.default_rng(seed).random(len(known)) < 0.2
    real = wape(future["target"], train(known).predict(future[FEATURES]))
    # random rows; and random rows plus a feature that looks past the origin (a centred average), a common slip
    centred = lambda x: x.groupby("series_id")["units"].transform(lambda s: s.rolling(9, center=True, min_periods=1).mean())   # noqa: E731
    leak = known.assign(leak=centred(d)[known.index])
    cols = [*FEATURES, "leak"]
    lm = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, objective="poisson", random_state=0, verbose=-1).fit(leak[~pick][cols], leak[~pick]["target"])
    # live, the future half of the average does not exist: only the past half can be filled in
    live = future.assign(leak=future[["units", "lag_1", "lag_2", "lag_4"]].mean(axis=1))
    return {"real": real, "random_split": wape(known[pick]["target"], train(known[~pick]).predict(known[pick][FEATURES])),
            "leaky_promise": wape(leak[pick]["target"], lm.predict(leak[pick][cols])), "leaky_live": wape(live["target"], lm.predict(live[cols])),
            "history": {n: wape(future["target"], train(known[known["t"] > START - H - n]).predict(future[FEATURES])) for n in (13, 26, 52, 78, 96)}}


def retraining(seed, shock):
    sales = make_retail_sales(seed=seed)
    if shock:
        weeks = np.sort(sales["week"].unique())
        late = sales["week"] >= weeks[START + 26]
        for ids, k in ((range(0, 5), 1.6), (range(20, 25), 0.55)):
            hit = late & sales["series_id"].isin(ids)
            sales.loc[hit, "units"] = (sales.loc[hit, "units"] * k).round().astype(int)
    d = prepared(sales)
    last = int(d["t"].max())
    out = {}
    for name, every, tune in (("never", 999, False), ("13 weeks", 13, False), ("4 weeks", 4, False), ("1 week", 1, False), ("fine-tune", 13, True)):
        y, f, sec, model = [], [], 0.0, None
        for o in range(START, last + 1):
            known = d[d["t"] <= o - H]
            begin = time.perf_counter()
            if model is None or (o - START) % every == 0:
                model = train(known).booster_
            elif tune:
                recent = known[known["t"] > o - H - 13]
                model = lgb.train({"objective": "poisson", "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 40, "seed": 0,
                                   "verbose": -1}, lgb.Dataset(recent[FEATURES], recent["target"]), 15, init_model=model)
            sec += time.perf_counter() - begin
            now = d[d["t"] == o]
            y.append(now["target"].to_numpy()); f.append(model.predict(now[FEATURES]))
        cut = 26
        out[name] = {"all": wape(np.concatenate(y), np.concatenate(f)), "after": wape(np.concatenate(y[cut:]), np.concatenate(f[cut:])), "seconds": sec}
    return out


if __name__ == "__main__":
    runs = [{"seed": s, **split_and_history(s), "calm": retraining(s, False), "shock": retraining(s, True)} for s in range(1, 6)]
    Path("docs/training_results.json").write_text(json.dumps(runs, indent=1))
    for k in ("real", "random_split", "leaky_promise", "leaky_live"):
        print(k, f"{np.mean([r[k] for r in runs]):.1%}", [round(100 * r[k], 1) for r in runs])
    print("history", {n: f"{np.mean([r['history'][n] for r in runs]):.1%}" for n in runs[0]["history"]})
    for w in ("calm", "shock"):
        for n in runs[0][w]:
            print(w, n, *(f"{k} {np.mean([r[w][n][k] for r in runs]):.3f}" for k in ("all", "after", "seconds")))
