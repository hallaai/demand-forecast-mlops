"""Where should the data be cut? The same pipeline, split by product, by category, or not at all.

    product    every product alone: its own model, no category forecast, totals are plain sums
    category   one task per category: a model shared by its products, reconciled inside the category (MinT)
    whole      one task: a model shared by all products, one matrix for the whole shop (MinT)

Accuracy on the same 5 datasets and 33 start weeks as evaluate.py.
Run: python -m pipeline.evaluate_cuts -> docs/cut_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline import medallion as m
from pipeline.evaluate import CALIBRATION, HORIZON, TEST_START, blocks
from pipeline.paths import base_forecasts, node_matrix, scaled_errors
from pipeline.reconcile import projection, summing_matrix
from pipeline.retail import dim_series, make_retail_sales


def reconciled(gold, Y, S, test, method):
    """Forecast and reconcile one group on its own. Y and S hold only this group's series."""
    k = S.shape[0] - S.shape[1]
    cut = TEST_START - HORIZON - CALIBRATION + 1
    F = base_forecasts(gold, S[:k], TEST_START, HORIZON)[test]
    if method == "bottom_up":
        return np.clip(F[..., k:], 0, None) @ S.T
    errors = scaled_errors(Y, base_forecasts(gold, S[:k], cut, HORIZON), np.arange(cut, TEST_START - HORIZON + 1))
    out = np.empty_like(F)
    for h in range(HORIZON):
        P = projection(S, method, errors[:, h] * np.sqrt(F[:, h].mean(axis=0) + 1))
        out[:, h] = np.clip((F[:, h] @ P.T)[:, k:], 0, None) @ S.T
    return out


def evaluate_seed(seed: int) -> dict:
    dim = dim_series()
    S, _ = summing_matrix(dim, ["category"])
    k = S.shape[0] - S.shape[1]
    sales = make_retail_sales(seed=seed)
    gold = m.gold(m.silver(m.bronze(sales)))
    Y = node_matrix(sales, S)
    test = np.arange(TEST_START, len(Y) - HORIZON)
    actual = np.stack([Y[o + 1:o + 1 + HORIZON] for o in test])
    pred = {"whole": reconciled(gold, Y, S, test, "mint_shrink")}

    pred["category"] = np.empty_like(actual)
    for idx, Sb in blocks(dim, S, k):
        ids = idx[1:] - k
        pred["category"][..., idx] = reconciled(gold[gold["series_id"].isin(ids)], Y[:, idx], Sb, test, "mint_shrink")

    bottom = np.empty((*actual.shape[:2], S.shape[1]))
    for j in range(S.shape[1]):
        one = reconciled(gold[gold["series_id"] == j], Y[:, [k + j]], np.ones((1, 1)), test, "bottom_up")
        bottom[..., j] = one[..., 0]
    pred["product"] = bottom @ S.T

    def wape(f, part):
        return float(np.abs(actual[..., part] - f[..., part]).sum() / actual[..., part].sum())

    total = actual[..., :k].sum(axis=-1)
    return {"seed": seed, **{c: {"category": wape(f, slice(0, k)), "product": wape(f, slice(k, None)),
                                 "shop": float(np.abs(total - f[..., :k].sum(axis=-1)).sum() / total.sum())} for c, f in pred.items()}}


if __name__ == "__main__":
    runs = [evaluate_seed(s) for s in range(1, 6)]
    Path("docs/cut_results.json").write_text(json.dumps(runs, indent=1))
    for c in ("product", "category", "whole"):
        print(f"{c:<9}", {lv: f"{np.mean([r[c][lv] for r in runs]):.1%} {[round(100 * r[c][lv], 1) for r in runs]}" for lv in ("shop", "category", "product")})
