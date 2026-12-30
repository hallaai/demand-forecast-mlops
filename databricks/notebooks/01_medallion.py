# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Medallion: silver → gold (Delta, Unity Catalog)
# MAGIC bronze_sales comes from the `sales_ingest` DLT pipeline; this notebook builds silver and gold.
# MAGIC Reads the raw weekly sales, writes three Delta tables under `<catalog>.demand`.
# MAGIC Lineage is captured by Unity Catalog from these reads and writes.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.demand")

# COMMAND ----------
from pyspark.sql import functions as F, Window
import sys, os
sys.path.append(os.path.abspath("../.."))           # the pipeline package from this repo
from pipeline import medallion as m                 # same pure functions as the local run

# bronze_sales is produced by the sales_ingest DLT pipeline (the `ingest` task), so this
# notebook starts at silver. See databricks/pipelines/sales_ingest.py.
bronze = spark.table(f"{catalog}.demand.bronze_sales")

# COMMAND ----------
silver = (spark.table(f"{catalog}.demand.bronze_sales")
          .where("units >= 0").dropDuplicates(["series_id", "week"]))
silver.write.mode("overwrite").saveAsTable(f"{catalog}.demand.silver_sales")

# COMMAND ----------
w = Window.partitionBy("series_id").orderBy("week")
gold = silver
for lag in (1, 2, 4, 8, 13, 52):                    # the same lags as pipeline.medallion.gold
    gold = gold.withColumn(f"lag_{lag}", F.lag("units", lag).over(w))
gold = (gold
        .withColumn("roll_mean_4", F.avg("units").over(w.rowsBetween(-4, -1)))
        .withColumn("roll_mean_13", F.avg("units").over(w.rowsBetween(-13, -1)))
        .withColumn("week_of_year", F.weekofyear("week")))
gold.write.mode("overwrite").saveAsTable(f"{catalog}.demand.gold_features")
