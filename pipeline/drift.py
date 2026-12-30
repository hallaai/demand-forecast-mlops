"""Why did the error go up? Five different causes need five different reactions.

    data broke          rows missing or a wave of zeros           stop, fix the feed, do not retrain
    leakage             never as good live as in the backtest     fix the features, the model was never that good
    products changed    many units come from unknown products     cold-start model, retrain
    inputs changed      known features look different             watch; retrain if the error follows
    behaviour changed   same inputs, different sales              retrain now, review what happened

Checked in this order, because each one can imitate those below it. Error alone cannot tell them apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMITS = {"missing": 0.05, "zeros": 0.10, "leak_ratio": 1.20, "new_units": 0.10, "psi": 0.60, "wape_ratio": 1.20, "bias": 0.10}
ACTION = {"data broke": "stop and fix the feed", "leakage": "fix the features, then backtest again",
          "products changed": "cold-start model, then retrain", "inputs changed": "watch the error",
          "behaviour changed": "retrain now", "healthy": "nothing"}


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 5) -> float:
    """Population stability index, with bin edges at the quantiles of the reference."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    share = lambda x: np.bincount(np.searchsorted(edges, x), minlength=len(edges) + 1) / len(x) + 1e-3   # noqa: E731
    a, b = share(np.asarray(reference)), share(np.asarray(current))
    return float(((b - a) * np.log(b / a)).sum())


def signals(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], expected_rows: int,
            backtest_wape: float, first_live_wape: float) -> dict:
    """reference: scored rows the model was validated on, same season if possible. current: the last weeks.

    Both need series_id, actual, forecast and the features. first_live_wape: error in the first weeks after release.
    """
    known = current[current["series_id"].isin(reference["series_id"].unique())]
    err = lambda d: float((d["forecast"] - d["actual"]).abs().sum() / max(d["actual"].sum(), 1e-9))        # noqa: E731
    return {"missing": 1 - len(current) / expected_rows,
            "zeros": float((current["actual"] == 0).mean() - (reference["actual"] == 0).mean()),
            "leak_ratio": first_live_wape / backtest_wape,
            "new_units": 1 - float(known["actual"].sum() / max(current["actual"].sum(), 1e-9)),
            "psi": max(psi(reference[f], known[f]) for f in features),
            "wape_ratio": err(known) / max(err(reference), 1e-9),
            "bias": float((known["forecast"] - known["actual"]).sum() / max(known["actual"].sum(), 1e-9))}


def diagnose(s: dict, limits: dict = LIMITS) -> str:
    if s["missing"] > limits["missing"] or s["zeros"] > limits["zeros"]:
        return "data broke"
    # A leak makes the model imprecise in both directions; a real change right after a release is one-sided.
    if s["leak_ratio"] > limits["leak_ratio"] and abs(s["bias"]) <= limits["bias"]:
        return "leakage"
    if s["new_units"] > limits["new_units"]:
        return "products changed"
    if s["wape_ratio"] > limits["wape_ratio"] and abs(s["bias"]) > limits["bias"]:
        return "behaviour changed"
    if s["psi"] > limits["psi"]:
        return "inputs changed"
    return "healthy"


def gate(candidate_wape: float, champion_wape: float | None, tolerance: float = 0.02) -> bool:
    """Promote only if the candidate is not worse than the champion on the same recent weeks (relative tolerance)."""
    return champion_wape is None or candidate_wape <= champion_wape * (1 + tolerance)
