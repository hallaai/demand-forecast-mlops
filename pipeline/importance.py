"""Which features drive the forecast: LightGBM gain and SHAP values, overall and per product.

LightGBM computes SHAP values itself (predict with pred_contrib=True), so the `shap` package is not needed.
For the Poisson objective the contributions are on the log scale. We report mean |SHAP| as a share of the total,
which reads the same on any scale.

    python -m pipeline.importance       # writes docs/feature_importance.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .train import FEATURES, fit, supervised

ROOT = Path(__file__).resolve().parent.parent
SHOWN = ["Avocado", "Wool jumper", "Hoodie", "Knit vest"]
RECENT_WEEKS = 52


def summary(gold: pd.DataFrame, model=None, names: dict[int, str] | None = None) -> dict:
    """Importance for a 1-week model, computed on the last year of supervised rows."""
    model = model or fit(gold, 1)
    d = supervised(gold, 1)
    d = d[d["week"] > d["week"].max() - pd.Timedelta(weeks=RECENT_WEEKS)]
    X = d[FEATURES]
    contrib = model.predict(X, pred_contrib=True)[:, :-1]           # drop the bias column
    gain = model.booster_.feature_importance("gain").astype(float)
    share = lambda v: np.round(100 * v / v.sum(), 2).tolist()       # noqa: E731
    out = {"features": FEATURES, "gain": share(gain), "shap": share(np.abs(contrib).mean(axis=0)), "by_product": {}}
    if names:
        for sid, name in names.items():
            mask = (d["series_id"] == sid).to_numpy()
            if mask.any():
                out["by_product"][name] = share(np.abs(contrib[mask]).mean(axis=0))
    return out


def main() -> None:
    from pipeline import medallion as m
    from pipeline.retail import dim_series, make_retail_sales
    sales, dim = make_retail_sales(), dim_series()
    gold = m.gold(m.silver(m.bronze(sales)))
    names = {int(r.series_id): r.product for r in dim.itertuples() if r.product in SHOWN}
    res = summary(gold, names=names)
    (ROOT / "docs/feature_importance.json").write_text(json.dumps(res, indent=1))
    print(pd.DataFrame({"feature": FEATURES, "gain %": res["gain"], "shap %": res["shap"]}).to_string(index=False))


if __name__ == "__main__":
    main()
