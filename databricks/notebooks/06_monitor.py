# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Why did the error change?
# MAGIC Compares the last 4 scored weeks with the 26 before them and names the cause (`pipeline/drift.py`).
# MAGIC A broken feed fails this task, so the job e-mails the team and nothing retrains on bad data.
# MAGIC Changed behaviour or products set `retrain` to true for the next task.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------
import numpy as np
import pandas as pd
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.drift import ACTION, diagnose, signals

gold = spark.table(f"{catalog}.demand.gold_features").select("series_id", "week", "promo", "roll_mean_4", "roll_mean_13").toPandas()
scored = spark.table(f"{catalog}.demand.forecast_vs_actual").toPandas()
for t in (gold, scored):
    t["week"] = pd.to_datetime(t["week"])
d = scored.merge(gold, on=["series_id", "week"])
d = d.assign(level=np.log1p(d["roll_mean_13"]), momentum=d["roll_mean_4"] / (d["roll_mean_13"] + 1))
weeks = np.sort(d["week"].unique())

# COMMAND ----------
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

spark.createDataFrame([(str(weeks[-1])[:10] if len(weeks) else None, verdict, ACTION.get(verdict, "wait"), {k: float(x) for k, x in s.items()})],
                      "week string, verdict string, action string, signals map<string,double>") \
     .write.mode("append").saveAsTable(f"{catalog}.demand.drift_report")
dbutils.jobs.taskValues.set(key="retrain", value="true" if verdict in ("behaviour changed", "products changed") else "false")
print(verdict, s)
if verdict == "data broke":
    raise RuntimeError(f"The sales feed looks broken: {s}. Nothing was retrained.")
