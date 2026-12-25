# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Medallion: bronze → silver → gold (Delta, Unity Catalog)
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

raw = spark.table(f"{catalog}.raw.weekly_sales")    # landed by the ingestion job (not in this repo)
bronze = raw.withColumn("week", F.to_date("week")).withColumn("units", F.col("units").cast("double"))
bronze.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.demand.bronze_sales")

# COMMAND ----------
silver = (spark.table(f"{catalog}.demand.bronze_sales")
          .where("units >= 0").dropDuplicates(["series_id", "week"]))
silver.write.mode("overwrite").saveAsTable(f"{catalog}.demand.silver_sales")

# COMMAND ----------
w = Window.partitionBy("series_id").orderBy("week")
gold = (silver
        .withColumn("lag_1", F.lag("units", 1).over(w))
        .withColumn("lag_4", F.lag("units", 4).over(w))
        .withColumn("lag_52", F.lag("units", 52).over(w))
        .withColumn("roll_mean_4", F.avg("units").over(w.rowsBetween(-4, -1)))
        .withColumn("week_of_year", F.weekofyear("week")))
gold.write.mode("overwrite").saveAsTable(f"{catalog}.demand.gold_features")
