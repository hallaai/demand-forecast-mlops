# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Seed a dev catalog with the synthetic shop (run once, by hand)
# MAGIC Lands the raw sales file that `sales_ingest` reads, and writes the two reference tables that
# MAGIC reconciliation and scenarios need: `dim_series` (which category a product belongs to) and `inventory`.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
catalog = dbutils.widgets.get("catalog")
assert catalog.startswith("dev_"), "synthetic data goes to a dev catalog only"

# COMMAND ----------
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.retail import dim_series, make_inventory, make_retail_sales

sales = make_retail_sales()
landing = f"/Volumes/{catalog}/raw/landing/sales"
os.makedirs(landing, exist_ok=True)
sales.to_csv(f"{landing}/synthetic_retail.csv", index=False)
spark.createDataFrame(dim_series()).write.mode("overwrite").saveAsTable(f"{catalog}.demand.dim_series")
spark.createDataFrame(make_inventory(sales)).write.mode("overwrite").saveAsTable(f"{catalog}.demand.inventory")
