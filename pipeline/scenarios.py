"""What happens to the shelf if we keep buying, slow down, stop, or buy more?

Every scenario runs over the same demand paths, so the only difference between them is purchasing.
Demand that finds an empty shelf is lost, not carried over. Food is sold oldest first and thrown
away when its shelf life ends.
"""
from __future__ import annotations

import numpy as np

SCENARIOS = {"stop": 0.0, "slow": 0.5, "keep": 1.0, "more": 1.5}   # share of the usual weekly purchase
RUN_OUT_SHARE = 0.5      # "runs out" if at least half of the paths see an empty shelf
OVERSTOCK_COVER = 8.0    # "overstock" if the stock left would last longer than this many weeks
WASTE_SHARE = 0.10       # ... or if more than this share of all units is thrown away


def simulate(demand: np.ndarray, stock: float, usual: float, pace: float, lead_time: int = 1,
             shelf_life: int | None = None) -> dict:
    """demand: paths x weeks. `usual` = units bought per week today, `pace` = share of it from now on.

    Orders already placed arrive during the first `lead_time` weeks at the usual size: a decision made
    today cannot change them. Receipts arrive before the week's sales. A unit can be sold in the week it
    arrives and in `shelf_life` more weeks. Stock on hand today counts as having arrived last week.
    """
    n, weeks = demand.shape
    ages = 1 if shelf_life is None else shelf_life + 1       # ages[0] = arrived this week
    batches = np.zeros((n, ages))
    batches[:, min(1, ages - 1)] = stock
    level, lost, waste = (np.zeros((n, weeks)) for _ in range(3))
    for t in range(weeks):
        batches[:, 0] += usual if t < lead_time else usual * pace
        need = demand[:, t].copy()
        for a in range(ages - 1, -1, -1):                    # oldest first
            sold = np.minimum(batches[:, a], need)
            batches[:, a] -= sold
            need -= sold
        lost[:, t] = need
        if shelf_life is not None:
            waste[:, t] = batches[:, -1]
            batches[:, 1:] = batches[:, :-1].copy()
            batches[:, 0] = 0
        level[:, t] = batches.sum(axis=1)
    return {"level": level, "lost": lost, "waste": waste}


def verdict(sim: dict, demand: np.ndarray) -> dict:
    """Where the scenario leads, in one word, with the numbers behind it."""
    empty = sim["lost"] > 0
    ever = empty.any(axis=1)
    by_week = np.maximum.accumulate(empty, axis=1).mean(axis=0)
    first = np.nonzero(by_week >= RUN_OUT_SHARE)[0]
    risk = np.nonzero(by_week >= 0.1)[0]
    total = demand.sum()
    sold = total - sim["lost"].sum()
    waste_share = float(sim["waste"].sum() / max(sold + sim["waste"].sum() + sim["level"][:, -1].sum(), 1e-9))
    cover = float(np.median(sim["level"][:, -1]) / max(demand.mean(), 1e-9))
    runs_out = ever.mean() >= RUN_OUT_SHARE
    too_much = cover > OVERSTOCK_COVER or waste_share > WASTE_SHARE
    return {"outcome": "runs out" if runs_out else "overstock" if too_much else "balanced",
            "p_run_out": float(ever.mean()),
            "run_out_week": int(first[0]) + 1 if len(first) else None,
            "risk_week": int(risk[0]) + 1 if len(risk) else None,
            "lost_share": float(sim["lost"].sum() / max(total, 1e-9)),
            "waste_share": waste_share, "end_cover_weeks": cover}


def order_up_to(demand: np.ndarray, stock: float, service: float = 0.9) -> float:
    """Units to buy now so that total demand over the weeks in `demand` is covered with probability `service`."""
    return float(max(0.0, np.quantile(demand.sum(axis=1), service) - stock))
