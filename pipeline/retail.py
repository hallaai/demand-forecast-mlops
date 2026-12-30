"""Synthetic two-level retail catalogue: 8 categories x 5 products, food and clothes.

`synthetic.py` makes 200 unrelated series; reconciliation needs series that belong together. Here
products of a category share a demand shock, so the category level carries information the products
do not. Nothing comes from a real retailer. `units` is true demand (no stock-out zeros).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# category: (department, seasonal peak week, seasonal amplitude, [(product, base units per week)])
CATALOG = {
    "Fresh fruit": ("Food", 24, 0.20, [("Avocado", 140), ("Banana", 320), ("Lemon", 90), ("Mango", 45), ("Lime", 60)]),
    "Dairy": ("Food", 2, 0.06, [("Oat milk", 180), ("Butter", 150), ("Greek yoghurt", 130), ("Feta", 60), ("Halloumi", 40)]),
    "Bakery": ("Food", 50, 0.10, [("Rye bread", 210), ("Croissant", 170), ("Tortilla", 80), ("Bagel", 70), ("Brioche", 35)]),
    "Dry goods": ("Food", 46, 0.12, [("Pasta", 190), ("Rice", 120), ("Coffee beans", 110), ("Red lentils", 40), ("Tahini", 22)]),
    "Tops": ("Clothes", 26, 0.35, [("White T-shirt", 95), ("Linen shirt", 40), ("Striped top", 30), ("Polo", 26), ("Tank top", 34)]),
    "Knitwear": ("Clothes", 48, 0.60, [("Wool jumper", 42), ("Cardigan", 28), ("Turtleneck", 22), ("Hoodie", 60), ("Knit vest", 10)]),
    "Trousers": ("Clothes", 40, 0.12, [("Blue jeans", 70), ("Chinos", 36), ("Wide-leg jeans", 30), ("Leggings", 48), ("Cargo trousers", 16)]),
    "Outerwear": ("Clothes", 46, 0.75, [("Rain jacket", 26), ("Puffer jacket", 24), ("Trench coat", 9), ("Fleece", 30), ("Denim jacket", 14)]),
}

# Weeks a unit can be sold after it arrives. Products that are not listed do not expire.
SHELF_LIFE = {"Avocado": 1, "Banana": 1, "Lemon": 3, "Mango": 1, "Lime": 3,
              "Oat milk": 6, "Butter": 8, "Greek yoghurt": 3, "Feta": 8, "Halloumi": 10,
              "Rye bread": 1, "Croissant": 1, "Tortilla": 4, "Bagel": 1, "Brioche": 1}


def dim_series() -> pd.DataFrame:
    """One row per product: which category and department it belongs to."""
    rows, sid = [], 0
    for cat, (dep, _, _, items) in CATALOG.items():
        for name, _ in items:
            rows.append({"series_id": sid, "product": name, "category": cat, "department": dep})
            sid += 1
    return pd.DataFrame(rows)


def make_retail_sales(n_weeks: int = 208, seed: int = 7) -> pd.DataFrame:
    """Weekly demand. mu = base x trend x season x category shock (AR1) x product shock (AR1) x promo."""
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    t, woy = np.arange(n_weeks), weeks.isocalendar().week.to_numpy(dtype=float)

    def ar1(rho: float, sd: float) -> np.ndarray:
        e, x = rng.normal(0, sd * np.sqrt(1 - rho**2), n_weeks), np.zeros(n_weeks)
        for i in range(1, n_weeks):
            x[i] = rho * x[i - 1] + e[i]
        return x

    out, sid = [], 0
    for _, peak, amp, items in CATALOG.values():
        cat_shock = ar1(0.8, 0.10)
        for _, base in items:
            season = 1 + (amp + rng.normal(0, 0.03)) * np.cos(2 * np.pi * (woy - peak - rng.normal(0, 1)) / 52.18)
            promo = rng.random(n_weeks) < 0.06
            mu = base * np.exp(rng.normal(0, 0.0012) * t + cat_shock + ar1(0.6, 0.12)) * season * np.where(promo, 1.35, 1.0)
            units = rng.poisson(rng.gamma(20, np.clip(mu, 0.2, None) / 20))
            out.append(pd.DataFrame({"series_id": sid, "week": weeks, "units": units, "promo": promo.astype(int)}))
            sid += 1
    return pd.concat(out, ignore_index=True)


def with_lifecycle(sales: pd.DataFrame, launched: dict[str, int], ended: dict[str, int]) -> pd.DataFrame:
    """Products that start or stop selling. {name: weeks ago}. Rows before a launch and after an end are absent, as in a real feed."""
    dim = dim_series().set_index("product")["series_id"]
    weeks, keep = np.sort(sales["week"].unique()), np.ones(len(sales), dtype=bool)
    for name, ago in launched.items():
        keep &= ~((sales["series_id"] == dim[name]) & (sales["week"] < weeks[-ago])).to_numpy()
    for name, ago in ended.items():
        keep &= ~((sales["series_id"] == dim[name]) & (sales["week"] >= weeks[-ago])).to_numpy()
    return sales[keep].reset_index(drop=True)


def make_inventory(sales: pd.DataFrame) -> pd.DataFrame:
    """Synthetic stock position. `usual` is the mean weekly sale of the last 13 weeks: "we buy what we sold".

    That habit is what the scenarios test. It is always one season late.
    """
    dim = dim_series()
    weeks = np.sort(sales["week"].unique())
    usual = sales[sales["week"] >= weeks[-13]].groupby("series_id")["units"].mean()
    inv = dim[["series_id"]].copy()
    inv["usual"] = usual.round().to_numpy()
    life = dim["product"].map(SHELF_LIFE)
    food = (dim["department"] == "Food").to_numpy()
    cover = np.where(food, np.clip(life.fillna(6) * 0.5, 0.5, 3.0), 6.0)      # weeks of stock on hand
    inv["stock"] = (inv["usual"] * cover).round()
    inv["lead_time"] = np.where(food, 1, 3)
    inv["shelf_life"] = life.astype(float)
    return inv
