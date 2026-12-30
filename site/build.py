"""Build index.html for GitHub Pages: run the pipeline tasks, put the results and the code in one file.

    python -m pipeline.evaluate      # once, writes docs/reconciliation_results.json
    python site/build.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import medallion as m                                                             # noqa: E402
from pipeline.reconcile import METHODS, projection                                              # noqa: E402
from pipeline.retail import dim_series, make_inventory, make_retail_sales                       # noqa: E402
from pipeline.spark_tasks import forecast_task, reconcile_task                                  # noqa: E402

WEEKS, PATHS, H_SHOWN = 12, 200, 4


def export() -> dict:
    sales, dim = make_retail_sales(), dim_series()
    inv = make_inventory(sales).set_index("series_id")
    gold = m.gold(m.silver(m.bronze(sales))).merge(dim[["series_id", "category"]], on="series_id")
    base = pd.concat([forecast_task(g.assign(horizon=h), WEEKS) for _, g in gold.groupby("category", sort=False)
                      for h in range(1, WEEKS + 1)])                       # one category at a time, as the Spark job does
    units = sales.pivot(index="week", columns="series_id", values="units")
    products, categories = [], []
    for cat, part in base.groupby("category", sort=False):
        ids = sorted(part["series_id"].unique())
        paths = reconcile_task(part, n_paths=PATHS)
        cube = paths["units"].to_numpy().reshape(PATHS, WEEKS, len(ids))
        for j, sid in enumerate(ids[1:], start=1):
            i, d = inv.loc[sid], dim.loc[sid]
            products.append({"id": int(sid), "name": d["product"], "category": cat, "department": d["department"],
                             "stock": int(i["stock"]), "usual": int(i["usual"]), "lead": int(i["lead_time"]),
                             "life": None if pd.isna(i["shelf_life"]) else int(i["shelf_life"]),
                             "history": units[sid].tail(13).astype(int).tolist(),
                             "paths": np.rint(cube[:, :, j]).astype(int).tolist()})
        final = part[part["is_final"] & (part["horizon"] == H_SHOWN)].set_index("series_id").loc[ids, "forecast"].to_numpy()
        past = part[~part["is_final"] & (part["horizon"] == H_SHOWN)].sort_values(["origin", "series_id"])
        err = ((past["actual"] - past["forecast"]) / np.sqrt(past["forecast"].clip(lower=0) + 1)).to_numpy()
        resid = err.reshape(-1, len(ids)) * np.sqrt(np.clip(final, 0, None) + 1)
        S = np.vstack([np.ones(len(ids) - 1), np.eye(len(ids) - 1)])
        shares = units[ids[1:]].tail(52).sum().to_numpy(dtype=float)
        categories.append({"name": cat, "department": dim.loc[ids[1], "department"], "ids": [int(x) for x in ids[1:]],
                           "base": np.round(final, 2).tolist(),
                           "history": units[ids[1:]].sum(axis=1).astype(int).tolist(),
                           "P": {k: np.round(projection(S, k, resid, shares), 4).tolist() for k in METHODS}})
    products.sort(key=lambda p: p["id"])
    load = lambda name: json.loads((ROOT / f"docs/{name}.json").read_text())                    # noqa: E731

    def mean(x):
        """Average a list of equally shaped nested dicts, one per dataset."""
        if isinstance(x[0], dict):
            return {k: mean([r[k] for r in x]) for k in x[0] if k != "seed"}
        return round(float(np.mean(x)), 5)

    recon = mean([{k: r[k] for k in ("coverage", "summed_p90_excess", "summed_p90_coverage")} for r in load("reconciliation_results")])
    results = {"fusion": mean(load("fusion_results")), "cuts": mean(load("cut_results")), "quantiles": recon,
               "cold": {k: v for r in [mean(load("cold_start_results"))] for k, v in r.items()}, "chronos_cold": mean(load("foundation_cold")),
               "training": mean(load("training_results")), "drift": load("drift_results"), "causal": load("causal_results"),
               "chronos_gap": round(float(np.mean([r["Chronos-2"]["gap"] for r in load("foundation_accuracy")])), 4),
               "season": load("seasonality_results"), "importance": load("feature_importance"), "bench": {k: v for k, v in load("spark_bench").items() if k != "task_seconds"}}
    return {"last_week": str(units.index[-1].date()), "products": products, "categories": categories, "results": results}


def main() -> None:
    here = ROOT / "site"
    data = json.dumps(export(), separators=(",", ":"))
    font = base64.b64encode((here / "gabarito.woff2").read_bytes()).decode()
    html = (here / "page.html").read_text()
    for mark, text in (("/*FONT*/", f"data:font/woff2;base64,{font}"), ("/*SIM*/", (here / "sim.js").read_text()), ("/*DATA*/", data)):
        assert html.count(mark) == 1, mark
        html = html.replace(mark, text)
    (ROOT / "index.html").write_text(html)
    print(f"index.html: {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
