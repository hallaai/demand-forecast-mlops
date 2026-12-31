"""Per-product drift: which products got worse, not only whether the total did.

Why this module exists: drift.py judges the whole shop at once. If one category falls by 40%, the shop-wide
error can stay under its limit and nothing fires. Here every product gets its own numbers, computed by Spark
with groupBy, so the work is spread over the workers and only one row per product reaches the driver.

Two parts, same rules:
  * product_table_spark(...)  runs on Spark: sums per product for the reference and the current window.
  * flag_products(table)      runs on the driver (pandas, 1 row per product): the rules and the thresholds.
The rules use the limits in drift.py, so there is one place to change them. The share limit below is a
judgement, not a tuned value; evaluate it before trusting it.
"""
from __future__ import annotations

import pandas as pd

from .drift import LIMITS

# Share of all actual units that must belong to flagged products before the whole run counts as an alert.
# A judgement call: one product in 40 is noise, a fifth of the volume is a problem for the shop.
FLAGGED_SHARE_ALERT = 0.20


def product_table_spark(scored, ref_weeks: list, now_weeks: list):
    """Spark: one row per product with sums over the reference and the current weeks.

    scored: Spark DataFrame with series_id, week, actual, forecast. Weeks are compared as strings or dates.
    The aggregation runs where the data lives; nothing is pulled to the driver except the small result.
    """
    from pyspark.sql import functions as F

    def window(weeks):
        return F.col("week").isin(weeks)

    agg = []
    for tag, weeks in (("ref", ref_weeks), ("now", now_weeks)):
        w = window(weeks)
        agg += [
            F.sum(F.when(w, F.abs(F.col("forecast") - F.col("actual")))).alias(f"abs_err_{tag}"),
            F.sum(F.when(w, F.col("actual"))).alias(f"actual_{tag}"),
            F.sum(F.when(w, F.col("forecast") - F.col("actual"))).alias(f"bias_sum_{tag}"),
            F.sum(F.when(w, (F.col("actual") == 0).cast("int"))).alias(f"zeros_{tag}"),
            F.sum(F.when(w, F.lit(1))).alias(f"n_{tag}"),
        ]
    return scored.groupBy("series_id").agg(*agg).toPandas()


def flag_products(table: pd.DataFrame, limits: dict = LIMITS) -> pd.DataFrame:
    """Driver side, one row per product: the rules.

    wape_ratio: error in the current weeks against the same product's reference error. Limit: LIMITS["wape_ratio"].
    bias:       (forecast - actual) / actual in the current weeks. The sign says which way it is wrong.
    Rule:       ratio above its limit AND |bias| above its limit -> "behaviour changed" (the product sells differently).
                ratio above its limit with bias inside its limit  -> "error only" (noisy, check it, do not act).
    """
    t = table.copy()
    t["wape_ref"] = t["abs_err_ref"] / t["actual_ref"].clip(lower=1e-9)
    t["wape_now"] = t["abs_err_now"] / t["actual_now"].clip(lower=1e-9)
    t["wape_ratio"] = t["wape_now"] / t["wape_ref"].clip(lower=1e-9)
    t["bias"] = t["bias_sum_now"] / t["actual_now"].clip(lower=1e-9)
    t["flag"] = "ok"
    t.loc[t["wape_ratio"] > limits["wape_ratio"], "flag"] = "error only"
    t.loc[(t["wape_ratio"] > limits["wape_ratio"]) & (t["bias"].abs() > limits["bias"]), "flag"] = "behaviour changed"
    return t


def summary(flagged: pd.DataFrame) -> dict:
    """Which share of the units belongs to products that are flagged as behaviour changed."""
    total = flagged["actual_now"].sum()
    behave = flagged.loc[flagged["flag"] == "behaviour changed", "actual_now"].sum()
    share = float(behave / total) if total > 0 else 0.0
    return {"products_flagged": int((flagged["flag"] == "behaviour changed").sum()),
            "flagged_units_share": share,
            "alert": share > FLAGGED_SHARE_ALERT}
