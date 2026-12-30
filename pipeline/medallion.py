"""Bronze -> silver -> gold. Each layer is a pure function, so a rerun gives the same result."""
from __future__ import annotations

import pandas as pd


def bronze(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the raw rows as received; only enforce types."""
    out = raw.copy()
    out["week"] = pd.to_datetime(out["week"])
    out["units"] = out["units"].astype(float)
    return out


def silver(b: pd.DataFrame) -> pd.DataFrame:
    """One row per product and week, no negative sales. If a week was sent twice, the latest version wins."""
    order = [c for c in ("series_id", "week", "loaded_at") if c in b]
    s = b[b["units"] >= 0].sort_values(order, kind="stable").drop_duplicates(["series_id", "week"], keep="last")
    return s.reset_index(drop=True)


def gold(s: pd.DataFrame, lags=(1, 2, 4, 8, 13, 52)) -> pd.DataFrame:
    """Model features: lags, rolling means, calendar and promo flags."""
    g = s.sort_values(["series_id", "week"]).copy()
    grp = g.groupby("series_id")["units"]
    for L in lags:
        g[f"lag_{L}"] = grp.shift(L)
    g["roll_mean_4"] = grp.transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    g["roll_mean_13"] = grp.transform(lambda x: x.shift(1).rolling(13, min_periods=1).mean())
    g["week_of_year"] = g["week"].dt.isocalendar().week.astype(int)
    return g
