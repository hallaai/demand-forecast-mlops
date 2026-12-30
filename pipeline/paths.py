"""Quantile forecasts that add up, from sample paths.

Quantiles are not additive: the sum of product P90s is above the P90 of the category, because products do
not all have a bad week together. So quantiles are not reconciled directly. Instead whole futures are:

1. base forecasts for every node, 1..H weeks ahead;
2. add the errors the models really made from one past origin, all nodes and all weeks together, so
   errors keep their correlation across products and over time;
3. reconcile each path with the same matrix as the point forecast;
4. read any quantile, at any level, from the paths.

Errors are divided by sqrt(forecast) before reuse, so a busy season is noisier than a quiet one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from pipeline.reconcile import projection
from pipeline.train import FEATURES, fit


def node_matrix(sales: pd.DataFrame, S: np.ndarray) -> np.ndarray:
    """Weeks x nodes. Product columns are ordered by series_id."""
    return sales.pivot(index="week", columns="series_id", values="units").to_numpy(dtype=float) @ S.T


def _aggregate_features(y: np.ndarray, week_of_year: np.ndarray, h: int) -> np.ndarray:
    """Recent level plus yearly harmonics of the target week. y is log(1 + units) of one node."""
    n = len(y)
    r4 = np.array([y[max(0, i - 3):i + 1].mean() for i in range(n)])
    r13 = np.array([y[max(0, i - 12):i + 1].mean() for i in range(n)])
    cols = [y, r4, r13]
    for w in (week_of_year, week_of_year + h):
        for j in (1, 2):
            cols += [np.sin(2 * np.pi * j * w / 52.18), np.cos(2 * np.pi * j * w / 52.18)]
    return np.column_stack(cols)


def forecast_horizon(gold: pd.DataFrame, C: np.ndarray, cutoff: int, h: int,
                     n_jobs: int | None = None) -> np.ndarray:
    """h-week-ahead forecasts from every origin week, by models trained on targets up to week `cutoff`.

    C: aggregates x products (the top block of S). Returns weeks x nodes, aggregates first. Origins before
    `cutoff` are in-sample; use the ones from `cutoff` on. Horizons are independent, so each can be a Spark task.
    Products: the repo's LightGBM (`train.fit`). Aggregates: ridge regression on the log scale.
    """
    weeks = np.sort(gold["week"].unique())
    k, m = C.shape
    out = np.full((len(weeks), k + m), np.nan)
    feats = gold.dropna(subset=FEATURES)
    row = np.searchsorted(weeks, feats["week"].to_numpy())
    col = np.searchsorted(np.sort(gold["series_id"].unique()), feats["series_id"].to_numpy())
    out[row, k + col] = fit(gold[gold["week"] <= weeks[cutoff]], h, n_jobs=n_jobs).predict(feats[FEATURES])

    woy = pd.DatetimeIndex(weeks).isocalendar().week.to_numpy(dtype=float)
    units = gold.pivot(index="week", columns="series_id", values="units").fillna(0).to_numpy(dtype=float)
    train = np.arange(13, cutoff - h + 1)
    for a in range(k):
        y = np.log1p(units @ C[a])
        X = _aggregate_features(y, woy, h)
        out[:, a] = np.expm1(Ridge(alpha=0.1).fit(X[train], y[train + h]).predict(X))
    return out


def base_forecasts(gold: pd.DataFrame, C: np.ndarray, cutoff: int, horizon: int) -> np.ndarray:
    """All horizons: weeks x horizon x nodes."""
    return np.stack([forecast_horizon(gold, C, cutoff, h) for h in range(1, horizon + 1)], axis=1)


def scaled_errors(Y: np.ndarray, base: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """(actual - forecast) / sqrt(forecast + 1), origins x horizon x nodes. Targets must be observed."""
    H = base.shape[1]
    actual = np.stack([Y[o + 1:o + 1 + H] for o in origins])
    return (actual - base[origins]) / np.sqrt(np.clip(base[origins], 0, None) + 1)


def sample_paths(point: np.ndarray, errors: np.ndarray, S: np.ndarray, method: str = "mint_shrink",
                 n_paths: int = 1000, seed: int = 0) -> np.ndarray:
    """Coherent demand paths, n_paths x horizon x nodes. point: horizon x nodes, errors: from scaled_errors."""
    rng = np.random.default_rng(seed)
    k = S.shape[0] - S.shape[1]
    scale = np.sqrt(np.clip(point, 0, None) + 1)
    draws = point + errors[rng.integers(0, len(errors), n_paths)] * scale
    out = np.empty_like(draws)
    for h in range(point.shape[0]):
        P = projection(S, method, errors[:, h] * scale[h])
        out[:, h] = np.clip(draws[:, h] @ P.T[:, k:], 0, None) @ S.T
    return out


def pinball(actual: np.ndarray, quantile_forecast: np.ndarray, q: float) -> float:
    d = actual - quantile_forecast
    return float(np.maximum(q * d, (q - 1) * d).mean())
