# Databricks notebook source
# MAGIC %md
# MAGIC # 04b · The same output from a pretrained model (optional, instead of 04)
# MAGIC Chronos forecasts every product and every category without training. Any worker takes any series; then the
# MAGIC forecasts are grouped by category and reconciled exactly as in 04. Not part of the weekly job.
# MAGIC
# MAGIC A CPU cluster is enough for Chronos-Bolt. On GPU workers set `spark.task.resource.gpu.amount` to 1, so that
# MAGIC tasks do not share a card.

# COMMAND ----------
# MAGIC %pip install chronos-forecasting

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
dbutils.widgets.text("model", "amazon/chronos-bolt-small")
catalog, model = dbutils.widgets.get("catalog"), dbutils.widgets.get("model")

# COMMAND ----------
# Download once to a Unity Catalog volume: workers need no internet, and the version cannot change unnoticed.
import sys, os
sys.path.append(os.path.abspath("../.."))
from huggingface_hub import snapshot_download
from pipeline import spark_tasks as t
from pipeline.foundation import run_foundation

weights = f"/Volumes/{catalog}/raw/landing/models/{model.split('/')[-1]}"
if not os.path.exists(f"{weights}/config.json"):
    snapshot_download(model, local_dir=weights)

# COMMAND ----------
t.ship_code()
sales = (spark.table(f"{catalog}.demand.silver_sales")
         .join(spark.table(f"{catalog}.demand.dim_series").select("series_id", "category"), "series_id"))
run_foundation(sales, weights, 12).write.mode("overwrite").saveAsTable(f"{catalog}.demand.demand_paths_chronos")
