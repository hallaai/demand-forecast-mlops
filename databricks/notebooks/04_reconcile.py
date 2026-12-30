# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Quantile forecasts that add up
# MAGIC One Spark task per category: train, forecast 1..H weeks ahead, reconcile, draw sample paths.
# MAGIC Writes `demand_paths` (coherent futures) and `demand_quantiles` (P10/P50/P90 at both levels).

# COMMAND ----------
# MAGIC %pip install lightgbm scikit-learn

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
dbutils.widgets.text("scenario_weeks", "12")
dbutils.widgets.text("method", "mint_shrink")
catalog, weeks = dbutils.widgets.get("catalog"), int(dbutils.widgets.get("scenario_weeks"))
method = dbutils.widgets.get("method")

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../.."))
from pyspark.sql import functions as F
from pipeline import spark_tasks as t

t.ship_code()
gold = spark.table(f"{catalog}.demand.gold_features")
dim = spark.table(f"{catalog}.demand.dim_series").select("series_id", "category")
orphans = gold.join(dim, "series_id", "left_anti").select("series_id").distinct().count()
assert orphans == 0, f"{orphans} products have no category: their sales would be missing from every total"

# COMMAND ----------
paths = t.run_branches(gold.join(dim, "series_id"), weeks, method)
paths.write.mode("overwrite").saveAsTable(f"{catalog}.demand.demand_paths")

# COMMAND ----------
paths = spark.table(f"{catalog}.demand.demand_paths")
(paths.groupBy("category", "series_id", "horizon")
 .agg(*[F.percentile_approx("units", q).alias(f"p{int(q * 100)}") for q in (0.1, 0.5, 0.9)])
 .write.mode("overwrite").saveAsTable(f"{catalog}.demand.demand_quantiles"))

# COMMAND ----------
# Demand of the whole shop. Every category drew its errors from the same past weeks, so path 17 is the same future
# everywhere: add up path by path first, read the quantile last.
(paths.where(F.col("series_id") == t.CATEGORY_ROW)
 .groupBy("horizon", "path").agg(F.sum("units").alias("units"))
 .groupBy("horizon").agg(*[F.percentile_approx("units", q).alias(f"p{int(q * 100)}") for q in (0.1, 0.5, 0.9)])
 .write.mode("overwrite").saveAsTable(f"{catalog}.demand.shop_quantiles"))

# COMMAND ----------
# Every path must add up: category = sum of its products.
is_cat = F.col("series_id") == t.CATEGORY_ROW
gap = (paths.groupBy("category", "horizon", "path")
       .agg(F.abs(F.sum(F.when(is_cat, F.col("units")).otherwise(-F.col("units")))).alias("gap"))
       .agg(F.max("gap")).collect()[0][0])
assert gap < 1e-3, f"forecasts do not add up, largest gap {gap}"
