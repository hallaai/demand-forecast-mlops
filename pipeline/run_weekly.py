"""Replay the weekly production loop over the last 52 weeks and record forecast vs actual.

Each week: (1) add the new actual, (2) check drift on the last 4 weeks, (3) retrain if scheduled
or triggered, (4) forecast 1 and 4 weeks ahead, (5) store the forecasts so they can be
compared with the actuals later. Run with:  python -m pipeline.run_weekly --env dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pipeline import medallion as m
from pipeline.synthetic import make_weekly_sales
from pipeline.train import FEATURES, fit, register

OUT = Path("artifacts")


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.abs(actual - forecast).sum() / max(actual.sum(), 1e-9))


def run(cfg: dict) -> dict:
    raw = make_weekly_sales()
    gold = m.gold(m.silver(m.bronze(raw)))
    weeks = sorted(gold["week"].unique())
    test_weeks = weeks[-cfg["backtest_weeks"]:]
    log = {"retrains": [], "rollbacks": 0, "forecasts": []}
    models, last_retrain, version = None, None, None

    for origin in test_weeks:
        history = gold[gold["week"] <= origin]
        drift = None
        # Only 1-week forecasts whose target week has arrived, and errors per product (totals hide them).
        arrived = [f for f in log["forecasts"] if f["horizon"] == 1 and pd.Timestamp(f["target_week"]) <= origin][-4:]
        if len(arrived) == 4:
            drift = sum(f["abs_error"] for f in arrived) / max(sum(f["actual"] for f in arrived), 1e-9)
        reason = None
        if models is None:
            reason = "initial"
        elif drift is not None and drift > cfg["drift_trigger_wape"]:
            reason = f"drift:{drift:.3f}"
        elif (origin - last_retrain).days >= 7 * cfg["retrain_every_weeks"]:
            reason = "scheduled"
        if reason:
            models = {h: fit(history, h) for h in cfg["horizons"]}
            version = register(history, cfg, origin, models, reason)
            last_retrain = origin
            log["retrains"].append({"week": str(pd.Timestamp(origin).date()), "reason": reason, "version": version})

        feats = history[history["week"] == origin].dropna(subset=FEATURES)
        preds = {h: models[h].predict(feats[FEATURES]) for h in cfg["horizons"]}
        for h in cfg["horizons"]:
            target_week = pd.Timestamp(origin) + pd.Timedelta(weeks=h)
            actual_rows = gold[gold["week"] == target_week].set_index("series_id")["units"]
            if actual_rows.empty:
                continue
            f = pd.Series(preds[h], index=feats["series_id"].values)
            joined = pd.concat([f.rename("forecast"), actual_rows.rename("actual")], axis=1).dropna()
            log["forecasts"].append({"origin": str(pd.Timestamp(origin).date()), "horizon": h,
                                     "target_week": str(target_week.date()),
                                     "forecast_h1" if h == 1 else "forecast_h4": joined["forecast"].sum(),
                                     "actual": joined["actual"].sum(),
                                     "abs_error": float((joined["forecast"] - joined["actual"]).abs().sum())})
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="dev", choices=["dev", "prod"])
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(f"configs/{args.env}.yaml").read_text())
    OUT.mkdir(exist_ok=True)
    log = run(cfg)
    Path(OUT / f"run_{args.env}.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"retrains: {len(log['retrains'])}  forecasts logged: {len(log['forecasts'])}")
    print(json.dumps(log["retrains"][:5], indent=1))


if __name__ == "__main__":
    main()


def run_with_segments(cfg: dict) -> dict:
    """Same replay as run(), but also store per-segment forecast vs actual for the h=1 model.

    Segments are assigned from history only (volume over the last 13 weeks): hits (top 20%),
    sparse (>=30% zero weeks), middle (the rest).
    """
    import numpy as np
    raw = make_weekly_sales()
    gold = m.gold(m.silver(m.bronze(raw)))
    weeks = sorted(gold["week"].unique())
    test_weeks = weeks[-cfg["backtest_weeks"]:]
    seg_rows = []
    models, last_retrain = None, None

    def segment_of(hist_upto):
        last13 = hist_upto[hist_upto["week"] > hist_upto["week"].max() - pd.Timedelta(weeks=13)]
        vol = last13.groupby("series_id")["units"].sum()
        zero = last13.groupby("series_id")["units"].apply(lambda s: (s == 0).mean())
        seg = pd.Series("middle", index=vol.index)
        seg[zero >= 0.30] = "sparse"
        seg[vol >= vol.quantile(0.80)] = "hit"
        return seg

    for origin in test_weeks:
        history = gold[gold["week"] <= origin]
        if models is None or (origin - last_retrain).days >= 7 * cfg["retrain_every_weeks"]:
            models = {h: fit(history, h) for h in cfg["horizons"]}
            last_retrain = origin
        feats = history[history["week"] == origin].dropna(subset=FEATURES)
        if feats.empty:
            continue
        seg = segment_of(history)
        pred = pd.Series(models[1].predict(feats[FEATURES]), index=feats["series_id"].values)
        target_week = pd.Timestamp(origin) + pd.Timedelta(weeks=1)
        actual = gold[gold["week"] == target_week].set_index("series_id")["units"]
        j = pd.concat([pred.rename("forecast"), actual.rename("actual"),
                       seg.rename("segment")], axis=1).dropna()
        for s, part in j.groupby("segment"):
            seg_rows.append({"target_week": str(target_week.date()), "segment": s,
                             "forecast": part["forecast"].sum(), "actual": part["actual"].sum()})
    return {"segments": seg_rows}
