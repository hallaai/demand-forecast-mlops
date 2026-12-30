"""A pretrained model (Chronos) instead of LightGBM: no training, same reconciliation.

What it forecasts: every series on its own, products AND categories, straight from their history. It does not
know that the products belong to the category, so its forecasts do not add up either. After it, nothing changes:
its past errors give W, W gives the matrix, and the matrix makes the two levels agree.

On Spark: forecasting needs no shuffle by category, any worker can take any series (`mapInPandas`, weights loaded
once per Python worker). Only the reconciliation after it is grouped by category.

Run: python -m pipeline.foundation accuracy | cold | spark   -> docs/foundation_*.json  (needs chronos-forecasting)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.reconcile import projection

MODELS = {"Chronos-Bolt": "amazon/chronos-bolt-small", "Chronos-2": "amazon/chronos-2"}
FORECAST_SCHEMA = "category string, series_id long, horizon int, origin int, forecast double, actual double, is_final boolean"
_loaded: dict = {}


def load(path: str, threads: int | None = None):
    """One copy of the weights per Python process. `path` is a Hub name or a Unity Catalog volume folder."""
    if path not in _loaded:
        import torch
        from chronos import BaseChronosPipeline
        if threads:
            torch.set_num_threads(threads)
        _loaded[path] = BaseChronosPipeline.from_pretrained(path, device_map="cuda" if torch.cuda.is_available() else "cpu")
    return _loaded[path]


def medians(path: str, histories: list[np.ndarray], horizon: int, batch: int = 256, threads: int | None = None) -> np.ndarray:
    """Median forecast, series x horizon."""
    import torch
    model, out = load(path, threads), []
    for i in range(0, len(histories), batch):
        ctx = [torch.tensor(h, dtype=torch.float32) for h in histories[i:i + batch]]
        q, _ = model.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=[0.5])
        out += [np.asarray(x).reshape(horizon) for x in q]
    return np.clip(np.stack(out), 0, None)


# ---- Spark ------------------------------------------------------------------------------------------------------
def forecast_partition(path: str, horizon: int, calibration: int):
    """For mapInPandas. Input: one row per series with `category`, `series_id`, `units` (array, oldest first)."""
    def run(batches):
        for pdf in batches:
            hist, meta = [], []
            for c, s, u in zip(pdf["category"], pdf["series_id"], pdf["units"]):
                u, last = np.asarray(u, dtype=float), len(u) - 1
                for o in [*range(last - horizon - calibration + 1, last - horizon + 1), last]:       # past origins give the errors
                    hist.append(u[:o + 1]); meta.append((c, s, o, u[o + 1:o + 1 + horizon] if o < last else np.full(horizon, np.nan), o == last))
            f = medians(path, hist, horizon, threads=1)
            yield pd.DataFrame([(c, s, h + 1, o, float(f[i, h]), float(a[h]), fin) for i, (c, s, o, a, fin) in enumerate(meta)
                                for h in range(horizon)], columns=[x.split()[0] for x in FORECAST_SCHEMA.split(", ")])
    return run


def run_foundation(sales, path: str, horizon: int, calibration: int = 40, method: str = "mint_shrink", n_paths: int = 1000):
    """sales: Spark table series_id, week, units, category. Returns the same coherent paths as run_branches."""
    from pyspark.sql import functions as F
    from pipeline.spark_tasks import CATEGORY_ROW, PATH_SCHEMA, reconcile_task
    weekly = sales.select("category", "series_id", "week", "units")
    totals = weekly.groupBy("category", "week").agg(F.sum("units").alias("units")).withColumn("series_id", F.lit(CATEGORY_ROW).cast("long"))
    series = (weekly.unionByName(totals.select(weekly.columns)).groupBy("category", "series_id")
              .agg(F.transform(F.sort_array(F.collect_list(F.struct("week", "units"))), lambda x: x["units"].cast("double")).alias("units")))
    base = series.mapInPandas(forecast_partition(path, horizon, calibration), schema=FORECAST_SCHEMA)       # any series on any worker
    return base.groupBy("category").applyInPandas(lambda g: reconcile_task(g, method, n_paths), schema=PATH_SCHEMA)


# ---- experiments ------------------------------------------------------------------------------------------------
def accuracy(seeds=range(1, 6)):
    from pipeline.evaluate import CALIBRATION, HORIZON, TEST_START, blocks
    from pipeline.paths import node_matrix
    from pipeline.reconcile import summing_matrix
    from pipeline.retail import dim_series, make_retail_sales
    dim = dim_series(); S, _ = summing_matrix(dim, ["category"]); k = 8
    runs = []
    for seed in seeds:
        Y = node_matrix(make_retail_sales(seed=seed), S)
        cal = np.arange(TEST_START - HORIZON - CALIBRATION + 1, TEST_START - HORIZON + 1)
        test = np.arange(TEST_START, len(Y) - HORIZON)
        origins = np.r_[cal, test]
        actual = np.stack([Y[o + 1:o + 1 + HORIZON] for o in origins])
        res = {"seed": seed}
        for name, path in MODELS.items():
            begin = time.time()
            f = medians(path, [Y[:o + 1, j] for o in origins for j in range(Y.shape[1])], HORIZON)
            sec = time.time() - begin
            Path("artifacts").mkdir(exist_ok=True)
            f = f.reshape(len(origins), Y.shape[1], HORIZON).transpose(0, 2, 1)
            np.save(f"artifacts/{name}_{seed}.npy", f.astype(np.float32))                                # reused by evaluate_fusion
            err = ((actual - f) / np.sqrt(f + 1))[:len(cal)]
            F, A = f[len(cal):], actual[len(cal):]
            R = np.empty_like(F)
            for idx, Sb in blocks(dim, S, k):
                for h in range(HORIZON):
                    P = projection(Sb, "mint_shrink", err[:, h][:, idx] * np.sqrt(F[:, h][:, idx].mean(axis=0) + 1))
                    R[:, h][:, idx] = np.clip((F[:, h][:, idx] @ P.T)[:, 1:], 0, None) @ Sb.T
            w = lambda x, p: float(np.abs(A[..., p] - x[..., p]).sum() / A[..., p].sum())              # noqa: E731
            c, p = slice(0, k), slice(k, None)
            res[name] = {"before": {"category": w(F, c), "product": w(F, p)}, "after": {"category": w(R, c), "product": w(R, p)},
                         "gap": float(np.abs(F[..., :k] - F[..., k:] @ S[:k].T).sum() / F[..., :k].sum()),
                         "forecasts_per_second": len(origins) * Y.shape[1] / sec}
            print(seed, name, json.dumps(res[name]), flush=True)
        runs.append(res)
        Path("docs/foundation_accuracy.json").write_text(json.dumps(runs, indent=1))


def cold(seeds=range(1, 6)):
    """The same products, weeks and ages as cold_start.py."""
    from pipeline.cold_start import AGES, AHEAD, TRAIN_END
    from pipeline.retail import make_retail_sales
    runs = []
    for seed in seeds:
        U = make_retail_sales(seed=seed).pivot(index="week", columns="series_id", values="units").to_numpy(float)
        origins = range(TRAIN_END + 1, len(U) - AHEAD, 6)
        res = {}
        for name, path in MODELS.items():
            res[name] = {}
            for a in AGES[1:]:
                f = medians(path, [U[o - a + 1:o + 1, j] for j in range(40) for o in origins], AHEAD).mean(axis=1)
                y = np.array([U[o + 1:o + 1 + AHEAD, j].mean() for j in range(40) for o in origins])
                res[name][a] = {"wape": float(np.abs(y - f).sum() / y.sum()), "bias": float((f - y).sum() / y.sum())}
        runs.append(res)
    Path("docs/foundation_cold.json").write_text(json.dumps(runs, indent=1))
    for n in MODELS:
        print(n, {a: f"{np.mean([r[n][a]['wape'] for r in runs]):.1%}" for a in AGES[1:]})


def on_spark():
    from pipeline.bench_spark import session
    from pipeline.retail import dim_series, make_retail_sales
    sales = make_retail_sales().merge(dim_series()[["series_id", "category"]], on="series_id")
    s = session("local[2]")
    try:
        begin = time.time()
        got = run_foundation(s.createDataFrame(sales), MODELS["Chronos-Bolt"], 12, n_paths=100).toPandas()
        sec = time.time() - begin
    finally:
        s.stop()
    whole = got[got["series_id"] == -1].groupby(["category", "horizon", "path"])["units"].sum()
    parts = got[got["series_id"] != -1].groupby(["category", "horizon", "path"])["units"].sum()
    out = {"seconds": sec, "series": 48, "origins": 41, "largest_gap": float((whole - parts).abs().max())}
    Path("docs/foundation_spark.json").write_text(json.dumps(out, indent=1)); print(out)


if __name__ == "__main__":
    {"accuracy": accuracy, "cold": cold, "spark": on_spark}[sys.argv[1]]()
