"""Products come and go. What is each one right now, and how is it forecast?

    established   sold for a year or more           LightGBM with yearly features
    new           first sale less than a year ago   its share of the category x the category forecast
    ended         no sales for 8 weeks              zero, and it stops moving the other forecasts
    off season    no sales now, none a year ago     stays established: the lag of 52 weeks knows it

A product with no sales at all has no share yet: it needs a buyer's plan or a similar product (cold_start.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

YEAR, QUIET = 52, 8


def status(units: np.ndarray) -> str:
    """units: weekly sales up to today, zeros before launch."""
    sold = np.nonzero(units > 0)[0]
    if len(sold) == 0:
        return "no sales yet"
    if sold[-1] < len(units) - QUIET:
        year_ago = units[max(0, len(units) - YEAR - QUIET):max(0, len(units) - YEAR)]
        return "off season" if sold[0] < len(units) - YEAR and len(year_ago) and (year_ago > 0).mean() < 0.25 else "ended"
    return "new" if len(units) - sold[0] <= YEAR else "established"


def fill_base(base: pd.DataFrame, units: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Complete one category's base forecasts for products the yearly model cannot handle.

    base: rows of forecast_task for one category (series_id -1 is the category). units: weeks x products.
    """
    base, rng = base.reset_index(drop=True), np.random.default_rng(seed)
    kinds = {j: status(units[j].to_numpy()) for j in units}
    total = units.sum(axis=1).to_numpy()
    cat = base[base["series_id"] == -1].set_index(["origin", "horizon"])["forecast"]
    healthy = [j for j, k in kinds.items() if k in ("established", "off season")
               and base.loc[base["series_id"] == j, "forecast"].notna().all()]
    for j, kind in kinds.items():
        mine = base["series_id"] == j
        if kind in ("ended", "no sales yet"):
            base.loc[mine, "forecast"] = 0.0
            base.loc[mine & ~base["is_final"], "actual"] = 0.0
            continue
        gap = mine & base["forecast"].isna()
        if not gap.any():
            continue
        own = units[j].to_numpy()
        start = np.nonzero(own > 0)[0][0]
        seen = slice(max(start, len(own) - 13), len(own))
        share = own[seen].sum() / total[seen].sum()
        rows = base[gap]
        base.loc[gap, "forecast"] = share * cat.loc[list(zip(rows["origin"], rows["horizon"]))].to_numpy()
        if healthy:                                          # its own past errors do not exist: borrow a sibling's, scaled to its size
            s = base[base["series_id"] == rng.choice(healthy)].set_index(["origin", "horizon"])
            past = base[gap & ~base["is_final"]]
            s = s.loc[list(zip(past["origin"], past["horizon"]))]
            err = ((s["actual"] - s["forecast"]) / np.sqrt(s["forecast"].clip(lower=0) + 1)).to_numpy()
            base.loc[past.index, "actual"] = past["forecast"] + err * np.sqrt(past["forecast"] + 1)
    return base
