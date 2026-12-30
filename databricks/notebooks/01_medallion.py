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

# COMMAND ----------
# Bronze keeps every version of a row. Silver keeps one per product and week: the latest one loaded, so a late
# correction replaces the first number. Silver is rebuilt from all of bronze, so late weeks need no special case.
bronze = spark.table(f"{catalog}.demand.bronze_sales")
if "loaded_at" not in bronze.columns:
    bronze = bronze.withColumn("loaded_at", F.current_timestamp())
latest = Window.partitionBy("series_id", "week").orderBy(F.col("loaded_at").desc(), F.col("units").desc())
silver = (bronze.where("units >= 0").withColumn("version", F.row_number().over(latest))
          .where("version = 1").drop("version", "loaded_at", "source_file"))
silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.demand.silver_sales")

# COMMAND ----------
w = Window.partitionBy("series_id").orderBy("week")
gold = silver
for lag in (1, 2, 4, 8, 13, 52):                    # the same lags as pipeline.medallion.gold
    gold = gold.withColumn(f"lag_{lag}", F.lag("units", lag).over(w))
gold = (gold
        .withColumn("roll_mean_4", F.avg("units").over(w.rowsBetween(-4, -1)))
        .withColumn("roll_mean_13", F.avg("units").over(w.rowsBetween(-13, -1)))
        .withColumn("week_of_year", F.weekofyear("week")))
gold.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.demand.gold_features")
