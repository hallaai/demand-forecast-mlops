"""Synthetic weekly demand: trend, yearly seasonality, promotions, stock-out zeros, noise.

Nothing here comes from a real retailer. The point is a realistic shape for testing the pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_weekly_sales(n_series: int = 200, n_weeks: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks)
    rows = []
    for sid in range(n_series):
        base = rng.uniform(5, 60)
        trend = rng.normal(0.0, 0.004)
        amp = rng.uniform(0.1, 0.5)
        phase = rng.uniform(0, 2 * np.pi)
        promo = rng.random(n_weeks) < 0.08
        mu = base * (1 + trend * t) * (1 + amp * np.sin(2 * np.pi * t / 52 + phase)) * np.where(promo, 1.4, 1.0)
        y = rng.poisson(np.clip(mu, 0.1, None))
        stockout = rng.random(n_weeks) < 0.03
        y = np.where(stockout, 0, y)
        rows.append(pd.DataFrame({"series_id": sid, "week": weeks, "units": y, "promo": promo.astype(int)}))
    return pd.concat(rows, ignore_index=True)
