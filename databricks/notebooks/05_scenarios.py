# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Stop, slow down, keep buying or buy more
# MAGIC One Spark task per product runs its stock through the demand paths from 04 and writes
# MAGIC `purchase_scenarios`: runs out / balanced / overstock, when, and how much is lost or thrown away.

# COMMAND ----------
# MAGIC %pip install lightgbm scikit-learn

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline import spark_tasks as t

t.ship_code()
paths = spark.table(f"{catalog}.demand.demand_paths")
inventory = spark.table(f"{catalog}.demand.inventory")
t.run_scenarios(paths, inventory).write.mode("overwrite").saveAsTable(f"{catalog}.demand.purchase_scenarios")
