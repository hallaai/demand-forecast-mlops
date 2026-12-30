"""The distributed version: plain pandas functions, each run by Spark on one group at a time.

    branch      one task per category     train, forecast 1..H weeks ahead, reconcile, sample paths
    scenarios   one task per product      stop / slow / keep / more

Why the cut is by category: products alone could run anywhere, but nothing would make them agree with the
category forecast; the whole shop at once agrees, but is a single task. `pipeline.evaluate_cuts` compares
the three: cutting by category cost no measurable accuracy.

In a two-level hierarchy categories share no products, so each is reconciled on its own and no worker
needs the whole matrix. With more levels, group by the coarsest level instead: one task then holds one
whole branch (department -> category -> product). A grand total above everything links all branches; either
sum it from the reconciled branches, or reconcile it with the branch totals in one small extra step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.lifecycle import fill_base
from pipeline.paths import forecast_horizon, sample_paths
from pipeline.scenarios import SCENARIOS, order_up_to, simulate, verdict

PATH_SCHEMA = "category string, series_id long, horizon int, path int, units double"
SCENARIO_SCHEMA = ("series_id long, scenario string, outcome string, p_run_out double, run_out_week double, "
                   "risk_week double, lost_share double, waste_share double, end_cover_weeks double, order_now_p90 double")
CATEGORY_ROW = -1          # series_id used for the category's own series
CALIBRATION = 40


def forecast_task(pdf: pd.DataFrame, horizon_max: int) -> pd.DataFrame:
    """pdf: gold rows of every product plus `category` and one value of `horizon`.

    One thread per task: Spark already runs one task per core, and LightGBM threads would fight over them.
    """
    h = int(pdf["horizon"].iloc[0])
    pdf = pdf.sort_values(["series_id", "week"])
    dim = pdf[["series_id", "category"]].drop_duplicates().sort_values("series_id")
    cats = list(dict.fromkeys(dim["category"]))
    C = np.stack([(dim["category"] == c).to_numpy(dtype=float) for c in cats])
    units = pdf.pivot(index="week", columns="series_id", values="units").fillna(0).to_numpy(dtype=float)
    Y = units @ np.vstack([C, np.eye(len(dim))]).T
    last = len(Y) - 1
    cut = last - horizon_max - CALIBRATION + 1
    node_cat = cats + list(dim["category"])
    node_id = [CATEGORY_ROW] * len(cats) + list(dim["series_id"])
    frames = []
    past = forecast_horizon(pdf, C, cut, h, n_jobs=1)                     # models that never saw the calibration weeks
    for o in range(cut, last - horizon_max + 1):
        frames.append(pd.DataFrame({"category": node_cat, "series_id": node_id, "horizon": h, "origin": o,
                                    "forecast": past[o], "actual": Y[o + h], "is_final": False}))
    final = forecast_horizon(pdf, C, last, h, n_jobs=1)[last]               # models trained on everything
    frames.append(pd.DataFrame({"category": node_cat, "series_id": node_id, "horizon": h, "origin": last,
                                "forecast": final, "actual": np.nan, "is_final": True}))
    return pd.concat(frames, ignore_index=True).astype({"category": object})     # Spark needs plain strings


def reconcile_task(pdf: pd.DataFrame, method: str = "mint_shrink", n_paths: int = 1000) -> pd.DataFrame:
    """pdf: one category's rows from forecast_task, all horizons. Returns coherent paths for it and its products.

    Every category draws the same past origins (same seed), so paths can also be summed across categories.
    """
    ids = sorted(pdf["series_id"].unique())                       # the category (-1) comes first
    S = np.vstack([np.ones(len(ids) - 1), np.eye(len(ids) - 1)])
    point = pdf[pdf["is_final"]].pivot(index="horizon", columns="series_id", values="forecast")[ids].to_numpy()
    past = pdf[~pdf["is_final"]].sort_values(["origin", "horizon", "series_id"])
    err = ((past["actual"] - past["forecast"]) / np.sqrt(past["forecast"].clip(lower=0) + 1)).to_numpy()
    paths = sample_paths(point, err.reshape(-1, len(point), len(ids)), S, method, n_paths)
    n, H, m = paths.shape
    return pd.DataFrame({"category": pdf["category"].iloc[0], "series_id": np.tile(ids, n * H),
                         "horizon": np.tile(np.repeat(np.arange(1, H + 1), m), n).astype("int32"),
                         "path": np.repeat(np.arange(n), H * m).astype("int32"), "units": paths.ravel()}).astype({"category": object})


def branch_task(pdf: pd.DataFrame, horizon: int, method: str = "mint_shrink", n_paths: int = 1000) -> pd.DataFrame:
    """One category, start to finish: train, forecast every horizon, reconcile. pdf: its gold rows."""
    base = pd.concat([forecast_task(pdf.assign(horizon=h), horizon) for h in range(1, horizon + 1)])
    units = pdf.pivot(index="week", columns="series_id", values="units").fillna(0)
    return reconcile_task(fill_base(base, units), method, n_paths)        # new and ended products


def scenario_task(pdf: pd.DataFrame) -> pd.DataFrame:
    """pdf: one product's paths joined to its inventory row (stock, usual, lead_time, shelf_life)."""
    demand = pdf.pivot(index="path", columns="horizon", values="units").to_numpy()
    inv = pdf.iloc[0]
    life = None if pd.isna(inv["shelf_life"]) else int(inv["shelf_life"])
    lead = int(inv["lead_time"])
    rows = []
    for name, pace in SCENARIOS.items():
        v = verdict(simulate(demand, float(inv["stock"]), float(inv["usual"]), pace, lead, life), demand)
        rows.append({"series_id": int(inv["series_id"]), "scenario": name, **v,
                     "order_now_p90": order_up_to(demand[:, :lead + 1], float(inv["stock"]) + lead * float(inv["usual"]))})
    return pd.DataFrame(rows).astype({"run_out_week": float, "risk_week": float, "scenario": object, "outcome": object})


def ship_code() -> None:
    """Send this package to the workers with the functions, so it need not be installed on the cluster."""
    import pipeline
    from pyspark import cloudpickle
    cloudpickle.register_pickle_by_value(pipeline)


def run_branches(gold, horizon: int, method: str = "mint_shrink", n_paths: int = 1000):
    """gold: Spark table of features with `category`. One shuffle, then every category is independent."""
    return gold.groupBy("category").applyInPandas(
        lambda pdf: branch_task(pdf, horizon, method, n_paths), schema=PATH_SCHEMA)


def run_scenarios(paths, inventory):
    products = paths.where(f"series_id <> {CATEGORY_ROW}")
    return products.join(inventory, "series_id").groupBy("series_id").applyInPandas(scenario_task, schema=SCENARIO_SCHEMA)
