"""Does reconciliation help, and are the quantiles honest? Rolling test on 5 synthetic datasets.

For each seed: errors are collected from 40 past origins by models that never saw them, then models are
trained up to the test start and forecast 1-12 weeks ahead from 33 origins. Every category is reconciled
on its own, exactly as the Spark job does. Run: python -m pipeline.evaluate -> docs/reconciliation_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline import medallion as m
from pipeline.paths import base_forecasts, node_matrix, pinball, sample_paths, scaled_errors
from pipeline.reconcile import METHODS, coherency_gap, projection, summing_matrix
from pipeline.retail import dim_series, make_retail_sales

HORIZON, CALIBRATION, TEST_START = 12, 40, 163
QUANTILES = (0.1, 0.5, 0.9)


def blocks(dim, S, k):
    """Row indices of one category and its products, and its own small summing matrix."""
    for a in range(k):
        members = np.nonzero(S[a])[0]
        yield np.r_[a, k + members], np.vstack([np.ones(len(members)), np.eye(len(members))])


def evaluate_seed(seed: int) -> dict:
    dim = dim_series()
    S, _ = summing_matrix(dim, ["category"])
    k = S.shape[0] - S.shape[1]
    sales = make_retail_sales(seed=seed)
    gold = m.gold(m.silver(m.bronze(sales)))
    Y = node_matrix(sales, S)
    error_cutoff = TEST_START - HORIZON - CALIBRATION + 1
    cal = np.arange(error_cutoff, TEST_START - HORIZON + 1)
    errors = scaled_errors(Y, base_forecasts(gold, S[:k], error_cutoff, HORIZON), cal)
    base = base_forecasts(gold, S[:k], TEST_START, HORIZON)
    test = np.arange(TEST_START, len(Y) - HORIZON)
    actual = np.stack([Y[o + 1:o + 1 + HORIZON] for o in test])
    F = base[test]
    pred = {"none": F, **{name: np.empty_like(F) for name in METHODS}}
    for idx, Sb in blocks(dim, S, k):
        shares = Y[TEST_START - 51:TEST_START + 1, idx[1:]].sum(axis=0)
        for name in METHODS:
            for h in range(HORIZON):
                scale = np.sqrt(F[:, h][:, idx].mean(axis=0) + 1)
                P = projection(Sb, name, errors[:, h][:, idx] * scale, shares)
                bottom = np.clip((F[:, h][:, idx] @ P.T)[:, 1:], 0, None)
                pred[name][:, h][:, idx] = bottom @ Sb.T

    def wape(f, part):
        return float(np.abs(actual[..., part] - f[..., part]).sum() / actual[..., part].sum())

    out = {"seed": seed, "wape": {n: {"category": wape(f, slice(0, k)), "product": wape(f, slice(k, None))}
                                  for n, f in pred.items()},
           "gap": {n: max(coherency_gap(f[i, h], S) for i in range(len(test)) for h in range(HORIZON))
                   for n, f in pred.items()}}

    # Quantiles from every fourth origin: coverage, pinball loss, and how far summed P90s overshoot.
    hits = {q: {"category": [], "product": []} for q in QUANTILES}
    loss = {"category": [], "product": []}
    summed, true_q, summed_hit = 0.0, 0.0, []
    for i in range(0, len(test), 4):
        for idx, Sb in blocks(dim, S, k):
            paths = sample_paths(F[i][:, idx], errors[:, :, idx], Sb, "mint_shrink", 400)
            qs = np.quantile(paths, QUANTILES, axis=0)
            a = actual[i][:, idx]
            for q, f in zip(QUANTILES, qs):
                hits[q]["category"].append(a[:, 0] <= f[:, 0]); hits[q]["product"].append((a[:, 1:] <= f[:, 1:]).ravel())
            loss["category"].append(pinball(a[:, 0], qs[2][:, 0], 0.9)); loss["product"].append(pinball(a[:, 1:], qs[2][:, 1:], 0.9))
            summed += qs[2][:, 1:].sum(); true_q += qs[2][:, 0].sum()
            summed_hit.append(a[:, 0] <= qs[2][:, 1:].sum(axis=1))
    out["coverage"] = {str(q): {lv: float(np.concatenate(v).mean()) for lv, v in d.items()} for q, d in hits.items()}
    out["pinball_p90"] = {lv: float(np.mean(v)) for lv, v in loss.items()}
    out["summed_p90_excess"] = summed / true_q - 1
    out["summed_p90_coverage"] = float(np.concatenate(summed_hit).mean())
    return out


def main() -> None:
    runs = [evaluate_seed(s) for s in range(1, 6)]
    Path("docs/reconciliation_results.json").write_text(json.dumps(runs, indent=1))
    print(f"{'method':<12} {'category':>9} {'product':>9} {'max gap':>9}   better than bottom_up (category, product)")
    for n in ("none", *METHODS):
        c, p = (np.array([r["wape"][n][lv] for r in runs]) for lv in ("category", "product"))
        c0, p0 = (np.array([r["wape"]["bottom_up"][lv] for r in runs]) for lv in ("category", "product"))
        print(f"{n:<12} {c.mean():9.2%} {p.mean():9.2%} {max(r['gap'][n] for r in runs):9.2g}   {(c < c0 - 1e-9).sum()}/5 {(p < p0 - 1e-9).sum()}/5")
    for q in QUANTILES:
        print(f"P{q*100:.0f} covers", {lv: f"{np.mean([r['coverage'][str(q)][lv] for r in runs]):.1%}" for lv in ("category", "product")})
    print(f"summed product P90s: {np.mean([r['summed_p90_excess'] for r in runs]):+.1%} units vs category P90, "
          f"cover {np.mean([r['summed_p90_coverage'] for r in runs]):.1%}")


if __name__ == "__main__":
    main()
