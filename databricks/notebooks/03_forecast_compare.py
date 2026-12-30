# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Forecast with the champion, compare with what happened
# MAGIC The registered model is the 1-week model, so the target is next week. Errors are measured per product: in a
# MAGIC total over all products, misses cancel out and drift stays invisible.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------
import mlflow
import pandas as pd
from mlflow import MlflowClient
from pyspark.sql import functions as F
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.train import FEATURES

mlflow.set_registry_uri("databricks-uc")
model_name = f"{catalog}.demand.demand_model"
model = mlflow.lightgbm.load_model(f"models:/{model_name}@champion")
version = MlflowClient().get_model_version_by_alias(model_name, "champion").version
gold = spark.table(f"{catalog}.demand.gold_features")

# COMMAND ----------
latest = gold.agg(F.max("week")).collect()[0][0]
feats = gold.where(F.col("week") == F.lit(latest)).toPandas().dropna(subset=FEATURES)
feats["forecast"] = model.predict(feats[FEATURES])
feats["week"] = pd.to_datetime(feats["week"])
feats["target_week"] = feats["week"] + pd.Timedelta(weeks=1)
feats["model_version"] = int(version)
spark.createDataFrame(feats[["series_id", "week", "target_week", "forecast", "model_version"]]) \
     .write.mode("append").option("mergeSchema", "true").saveAsTable(f"{catalog}.demand.forecasts")

# COMMAND ----------
# One row per product and target week that has arrived. A rerun of the same week must not count twice.
actuals = gold.select("series_id", F.to_timestamp("week").alias("target_week"), F.col("units").alias("actual"))
fc = spark.table(f"{catalog}.demand.forecasts").dropDuplicates(["series_id", "target_week", "model_version"])
scored = fc.join(actuals, ["series_id", "target_week"]).withColumn("abs_err", F.abs(F.col("forecast") - F.col("actual")))
scored.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.demand.forecast_vs_actual")
