"""Do mixtures beat single methods? Mixing methods, mixing models, or both. Same test as evaluate.py.

An average of forecasts that add up also adds up, so finished forecasts can simply be averaged. Weights are
equal, not tuned. Needs the forecasts saved by `python -m pipeline.foundation accuracy`.
Run: python -m pipeline.evaluate_fusion -> docs/fusion_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline import medallion as m
from pipeline.evaluate import CALIBRATION, HORIZON, TEST_START, blocks
from pipeline.paths import base_forecasts, node_matrix
from pipeline.reconcile import METHODS, projection, summing_matrix
from pipeline.retail import dim_series, make_retail_sales


def run_seed(seed: int) -> dict:
    dim = dim_series(); S, _ = summing_matrix(dim, ["category"]); k = 8
    sales = make_retail_sales(seed=seed)
    gold, Y = m.gold(m.silver(m.bronze(sales))), node_matrix(sales, S)
    cut = TEST_START - HORIZON - CALIBRATION + 1
    cal, test = np.arange(cut, TEST_START - HORIZON + 1), np.arange(TEST_START, len(Y) - HORIZON)
    origins = np.r_[cal, test]
    actual = np.stack([Y[o + 1:o + 1 + HORIZON] for o in origins])
    lgbm = np.empty_like(actual)
    for idx, Sb in blocks(dim, S, k):                       # one model per category, as in the Spark job
        g = gold[gold["series_id"].isin(idx[1:] - k)]
        lgbm[:len(cal), :, idx] = base_forecasts(g, Sb[:1], cut, HORIZON)[cal]
        lgbm[len(cal):, :, idx] = base_forecasts(g, Sb[:1], TEST_START, HORIZON)[test]
    models = {"LightGBM": lgbm, **{n: np.load(f"artifacts/{n}_{seed}.npy").astype(float) for n in ("Chronos-Bolt", "Chronos-2")}}
    models["LightGBM + Chronos-2"] = (models["LightGBM"] + models["Chronos-2"]) / 2
    A, out = actual[len(cal):], {}
    share = Y[TEST_START - 51:TEST_START + 1].sum(axis=0)
    for name, f in models.items():
        F, err = f[len(cal):], ((actual - f) / np.sqrt(np.clip(f, 0, None) + 1))[:len(cal)]
        done = {}
        for method in METHODS if name == "LightGBM" else ("mint_shrink", "top_down"):
            R = np.empty_like(F)
            for idx, Sb in blocks(dim, S, k):
                for h in range(HORIZON):
                    P = projection(Sb, method, err[:, h][:, idx] * np.sqrt(F[:, h][:, idx].mean(axis=0) + 1), share[idx[1:]])
                    R[:, h][:, idx] = np.clip((F[:, h][:, idx] @ P.T)[:, 1:], 0, None) @ Sb.T
            done[method] = R
        done["mint + top_down"] = (done["mint_shrink"] + done["top_down"]) / 2
        w = lambda x, p: float(np.abs(A[..., p] - x[..., p]).sum() / A[..., p].sum())                   # noqa: E731
        out[name] = {n: {"category": w(R, slice(0, k)), "product": w(R, slice(k, None))} for n, R in {"none": F, **done}.items()}
    return out


if __name__ == "__main__":
    runs = [run_seed(s) for s in range(1, 6)]
    Path("docs/fusion_results.json").write_text(json.dumps(runs, indent=1))
    for n in runs[0]:
        for q in runs[0][n]:
            print(f"{n:<22}{q:<17}", *(f"{lv} {np.mean([r[n][q][lv] for r in runs]):.1%} {[round(100 * r[n][q][lv], 1) for r in runs]}" for lv in ("category", "product")))
