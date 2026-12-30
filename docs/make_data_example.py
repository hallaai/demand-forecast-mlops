"""Regenerate docs/data_example: four products with names through every layer. Run: python docs/make_data_example.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline import medallion as m                                                    # noqa: E402
from pipeline.lifecycle import status                                                  # noqa: E402
from pipeline.retail import dim_series, make_retail_sales, with_lifecycle              # noqa: E402
from pipeline.train import FEATURES, fit                                               # noqa: E402

OUT = ROOT / "docs/data_example"
SHOW = ["Avocado", "Wool jumper", "Hoodie", "Knit vest"]
dim = dim_series()
names = dim.set_index("series_id")["product"]
raw = with_lifecycle(make_retail_sales(), launched={"Hoodie": 6}, ended={"Knit vest": 10})
weeks = np.sort(raw["week"].unique())
loaded = raw["week"] + pd.Timedelta(days=7, hours=5)
raw = raw.assign(loaded_at=loaded)

# What real feeds do: one week corrected later, one file sent twice, one broken row.
ids = dim.set_index("product")["series_id"]
row = raw[(raw["series_id"] == ids["Avocado"]) & (raw["week"] == weeks[-4])]
fixed = row.assign(units=row["units"] + 12, loaded_at=row["loaded_at"] + pd.Timedelta(days=8))
twice = raw[(raw["series_id"] == ids["Wool jumper"]) & (raw["week"] == weeks[-3])]
broken = twice.assign(units=-5, week=weeks[-2])
landed = pd.concat([raw, fixed, twice, broken], ignore_index=True)


def save(name, d, cols, last=6):
    d = d[d["series_id"].isin(ids[SHOW]) & (d["week"] >= weeks[-last])].copy()
    d.insert(1, "product", d["series_id"].map(names))
    d["week"] = d["week"].dt.date
    if "loaded_at" in d:
        d["loaded_at"] = d["loaded_at"].dt.strftime("%Y-%m-%d %H:%M")
    d = d.sort_values(["series_id", "week", *(["loaded_at"] if "loaded_at" in d else [])])
    d[["series_id", "product", *cols]].round(1).to_csv(OUT / name, index=False)


OUT.mkdir(exist_ok=True)
pivot = raw.pivot(index="week", columns="series_id", values="units").fillna(0)
dim.assign(status=[status(pivot[s].to_numpy()) for s in dim["series_id"]]).to_csv(OUT / "0_products.csv", index=False)
save("1_bronze.csv", landed, ["week", "units", "promo", "loaded_at"])
silver = m.silver(m.bronze(landed))
save("2_silver.csv", silver, ["week", "units", "promo"])
gold = m.gold(silver)
save("3_gold.csv", gold, ["week", "units", "lag_1", "lag_4", "lag_52", "roll_mean_4", "week_of_year", "promo"])

origin = pd.Timestamp(weeks[-2])
model = fit(gold[gold["week"] <= origin], 1)
now = gold[(gold["week"] == origin)].dropna(subset=FEATURES)
fc = now.assign(forecast=model.predict(now[FEATURES]), origin_week=origin.date(), target_week=pd.Timestamp(weeks[-1]).date())
fc.insert(1, "product", fc["series_id"].map(names))
show = fc[fc["product"].isin(["Avocado", "Banana", "Wool jumper", "Cardigan", "Blue jeans", "Denim jacket"])]
show[["series_id", "product", "origin_week", "target_week", "forecast"]].round(1).to_csv(OUT / "4_forecast.csv", index=False)
act = silver[silver["week"] == weeks[-1]].set_index("series_id")["units"]
show = show.assign(actual=show["series_id"].map(act))
show.assign(abs_error=(show["forecast"] - show["actual"]).abs())[
    ["series_id", "product", "origin_week", "target_week", "forecast", "actual", "abs_error"]].round(1).to_csv(OUT / "5_forecast_vs_actual.csv", index=False)
