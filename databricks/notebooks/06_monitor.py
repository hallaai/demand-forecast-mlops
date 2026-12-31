# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Why did the error change? Shop-wide and per product
# MAGIC
# MAGIC **What runs.** Two checks on the last 4 scored weeks against the 26 weeks before them.
# MAGIC 1. **Shop-wide** (`pipeline/drift.py`, `signals` and `diagnose`): one verdict for all 40 products.
# MAGIC    The shop-wide part runs on this driver after `toPandas()`, which is fine at this size.
# MAGIC 2. **Per product** (`pipeline/drift_products.py`): the sums per product are computed by Spark with
# MAGIC    `groupBy("series_id")`, so the work is spread over the workers. Only one row per product reaches the driver.
# MAGIC    This catches a category that fell while the shop total stayed under its limit.
# MAGIC
# MAGIC **Where the thresholds live.** `LIMITS` in `pipeline/drift.py` (shop-wide) and `FLAGGED_SHARE_ALERT`
# MAGIC in `pipeline/drift_products.py`. Shop-wide limits were set by hand from the quantiles that
# MAGIC `python -m pipeline.evaluate_drift --tune` prints for datasets 1-10; they were not fitted automatically.
# MAGIC
# MAGIC **What happens after each verdict** (also in `databricks.yml`):
# MAGIC
# MAGIC | Verdict | Written to | What the job does next |
# MAGIC |---|---|---|
# MAGIC | `data broke` | `drift_report` | **This task raises an error.** The job fails, and Databricks e-mails `data-team` (`email_notifications.on_failure`). `retrain` is not set, so nothing retrains. |
# MAGIC | `leakage` | `drift_report` | Nothing automatic. The row stays in the report, and a person must fix the features and backtest again. |
# MAGIC | `products changed` | `drift_report` | `retrain` = true: `retrain_on_drift` runs. The cold-start model should cover the new products. |
# MAGIC | `inputs changed` | `drift_report` | Nothing automatic. Watch the error; retrain only if it follows. |
# MAGIC | `behaviour changed` | `drift_report` | `retrain` = true: `retrain_on_drift` runs. |
# MAGIC | `healthy` | `drift_report` | Nothing. |
# MAGIC
# MAGIC **Per-product alert.** If products flagged as `behaviour changed` make up more than `FLAGGED_SHARE_ALERT`
# MAGIC of the units, `retrain` is also set to true. Flagged products are written to `drift_products`. There is no
# MAGIC e-mail for that case yet: add a Databricks SQL alert on `drift_products` if you want one.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------
import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.drift import ACTION, diagnose, signals
from pipeline.drift_products import FLAGGED_SHARE_ALERT, flag_products, product_table_spark, summary

# Shop-wide inputs: small enough to bring to the driver (40 products x 208 weeks).
gold = spark.table(f"{catalog}.demand.gold_features").select("series_id", "week", "promo", "roll_mean_4", "roll_mean_13").toPandas()
scored_sdf = spark.table(f"{catalog}.demand.forecast_vs_actual")
scored = scored_sdf.toPandas()
for t in (gold, scored):
    t["week"] = pd.to_datetime(t["week"])
d = scored.merge(gold, on=["series_id", "week"])
d = d.assign(level=np.log1p(d["roll_mean_13"]), momentum=d["roll_mean_4"] / (d["roll_mean_13"] + 1))
weeks = np.sort(d["week"].unique())

# COMMAND ----------
# Shop-wide verdict (same as before). Needs at least 12 weeks of scored history.
verdict, s = "not enough history", {}
if len(weeks) >= 12:
    now, ref = d[d["week"].isin(weeks[-4:])], d[d["week"].isin(weeks[-30:-4])]
    wape = lambda x: float(x["abs_err"].sum() / x["actual"].sum())
    from mlflow import MlflowClient
    import mlflow
    mlflow.set_registry_uri("databricks-uc")
    v = MlflowClient().get_model_version_by_alias(f"{catalog}.demand.demand_model", "champion")
    live = d[d["model_version"] == int(v.version)]
    backtest = float(v.tags.get("wape_4w", wape(ref)))
    first = wape(live[live["week"].isin(np.sort(live["week"].unique())[:4])]) if live["week"].nunique() >= 4 else backtest
    s = signals(ref, now, ["level", "momentum", "promo"], 4 * ref["series_id"].nunique(), backtest, first)
    verdict = diagnose(s)

# COMMAND ----------
# Per-product check. Spark does the sums per product; the driver gets one row per product.
per_product, alert = None, {"products_flagged": 0, "flagged_units_share": 0.0, "alert": False}
if len(weeks) >= 12:
    ref_weeks = [pd.Timestamp(w).date() for w in weeks[-30:-4]]
    now_weeks = [pd.Timestamp(w).date() for w in weeks[-4:]]
    sums = product_table_spark(scored_sdf.withColumn("week", scored_sdf["week"].cast("date")), ref_weeks, now_weeks)
    per_product = flag_products(sums)
    alert = summary(per_product)
    spark.createDataFrame(per_product[["series_id", "wape_ref", "wape_now", "wape_ratio", "bias", "flag"]]
                          .assign(week=str(weeks[-1])[:10]).astype({"series_id": "int64"})) \
         .write.mode("append").saveAsTable(f"{catalog}.demand.drift_products")

# COMMAND ----------
# Write the shop-wide verdict, then decide what the next task does.
spark.createDataFrame([(str(weeks[-1])[:10] if len(weeks) else None, verdict, ACTION.get(verdict, "wait"),
                        {k: float(x) for k, x in s.items()})],
                      "week string, verdict string, action string, signals map<string,double>") \
     .write.mode("append").saveAsTable(f"{catalog}.demand.drift_report")

# Retrain only for the two verdicts that mean the products or customers changed, or for a per-product alert.
retrain = verdict in ("behaviour changed", "products changed") or bool(alert["alert"])
dbutils.jobs.taskValues.set(key="retrain", value="true" if retrain else "false")
print(verdict, s)
print("per product:", alert, f"(alert above {FLAGGED_SHARE_ALERT:.0%} of units)")

# A broken feed stops the job here, so the e-mail goes out and nothing retrains on bad data.
if verdict == "data broke":
    raise RuntimeError(f"The sales feed looks broken: {s}. Nothing was retrained.")
