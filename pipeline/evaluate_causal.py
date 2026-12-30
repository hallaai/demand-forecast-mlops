"""Did the change work? Three ways to measure one treated store, on 1,000 simulated chains with a known +10% effect.

One store of 21 changes its policy for 12 weeks; it was chosen because it was growing, as pilots usually are.
Run: python -m pipeline.evaluate_causal -> docs/causal_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

PRE, POST, STORES, EFFECT = 78, 12, 20, 0.10


def one(rng) -> dict:
    n = PRE + POST
    walk = lambda sd: np.cumsum(rng.normal(0, sd, n))                                             # noqa: E731
    factors = np.vstack([np.linspace(0, 0.25, n), 0.15 * np.sin(2 * np.pi * np.arange(n) / 52), walk(0.012)])
    load = rng.uniform(0, 1, (STORES + 1, 3))
    load[0, 0] = rng.uniform(0.6, 1.0)                                                           # the pilot store grows faster than most
    y = np.exp(load @ factors + rng.normal(0, 0.04, (STORES + 1, n)))
    y[0, PRE:] *= 1 + EFFECT
    a, D = y[0], y[1:].T
    before = a[PRE:].mean() / a[PRE - POST:PRE].mean() - 1
    did = (a[PRE:].mean() / a[:PRE].mean()) / (D[PRE:].mean() / D[:PRE].mean()) - 1
    big = 50.0                                                                                   # weights are >= 0 and add up to 1
    w, _ = nnls(np.vstack([D[:PRE], big * np.ones(STORES)]), np.r_[a[:PRE], big])
    return {"before and after": before, "difference in differences": did, "synthetic control": a[PRE:].mean() / (D[PRE:] @ w).mean() - 1}


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    runs = [one(rng) for _ in range(1000)]
    out = {k: {"mean": float(np.mean([r[k] for r in runs])), "low": float(np.quantile([r[k] for r in runs], 0.1)),
               "high": float(np.quantile([r[k] for r in runs], 0.9))} for k in runs[0]}
    Path("docs/causal_results.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:<27} mean {v['mean']:+.1%}  80% of runs {v['low']:+.1%} to {v['high']:+.1%}")
