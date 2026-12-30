# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Forecast, compare with actuals, publish the drift value
# MAGIC Scores the `champion` alias, writes forecasts to a table, compares the ones whose target
# MAGIC week has arrived with actual sales, and publishes `wape_4w` as a task value for the drift check.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
dbutils.widgets.text("horizon_weeks", "4")
catalog, horizon = dbutils.widgets.get("catalog"), int(dbutils.widgets.get("horizon_weeks"))

# COMMAND ----------
import mlflow
import pandas as pd
from pyspark.sql import functions as F
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.train import FEATURES

mlflow.set_registry_uri("databricks-uc")
model_name = f"{catalog}.demand.demand_model"
model = mlflow.lightgbm.load_model(f"models:/{model_name}@champion")
gold = spark.table(f"{catalog}.demand.gold_features")

# COMMAND ----------
latest = gold.orderBy(F.col("week").desc()).select("week").distinct().limit(1).toPandas()["week"][0]
feats = gold.where(F.col("week") == latest).toPandas().dropna(subset=FEATURES)
feats["forecast"] = model.predict(feats[FEATURES])
feats["target_week"] = feats["week"] + pd.Timedelta(weeks=horizon)
spark.createDataFrame(feats[["series_id", "week", "target_week", "forecast"]]) \
     .write.mode("append").saveAsTable(f"{catalog}.demand.forecasts")

# COMMAND ----------
# Compare forecasts whose target week has arrived in gold.
actuals = gold.select(F.col("series_id"), F.col("week").alias("target_week"), F.col("units").alias("actual"))
fc = spark.table(f"{catalog}.demand.forecasts")
scored = fc.join(actuals, ["series_id", "target_week"]).groupBy("target_week") \
           .agg(F.sum("forecast").alias("f"), F.sum("actual").alias("a")) \
           .withColumn("abs_err", F.abs(F.col("f") - F.col("a")))
last4 = scored.orderBy(F.col("target_week").desc()).limit(4).agg(
    (F.sum("abs_err") / F.sum("a")).alias("wape")).collect()[0]["wape"] or 0.0
scored.write.mode("overwrite").saveAsTable(f"{catalog}.demand.forecast_vs_actual")

# COMMAND ----------
dbutils.jobs.taskValues.set(key="wape_4w", value=float(last4))
print(f"wape_4w = {last4:.3f}")
