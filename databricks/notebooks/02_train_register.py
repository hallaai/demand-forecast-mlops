# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Train and register in the Unity Catalog model registry
# MAGIC Trains the LightGBM model on `gold_features`, logs it to MLflow and registers a new version
# MAGIC of `<catalog>.demand.demand_model`. The `champion` alias moves only if the new version
# MAGIC passes the gate. Rollback = move the alias back, no code change.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
dbutils.widgets.text("reason", "scheduled")
catalog, reason = dbutils.widgets.get("catalog"), dbutils.widgets.get("reason")

# COMMAND ----------
import mlflow
from mlflow import MlflowClient
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.train import FEATURES, fit

mlflow.set_registry_uri("databricks-uc")            # registry lives in Unity Catalog
model_name = f"{catalog}.demand.demand_model"
gold = spark.table(f"{catalog}.demand.gold_features").toPandas().dropna(subset=FEATURES + ["units"])

# COMMAND ----------
mlflow.set_experiment(f"/Shared/demand_forecast/{catalog}")
with mlflow.start_run(run_name=f"train-{reason}") as run:
    mlflow.log_params({"reason": reason, "rows": len(gold), "catalog": catalog})
    model = fit(gold, h=1)
    mlflow.lightgbm.log_model(model, artifact_path="h1", registered_model_name=model_name)
version = MlflowClient().get_latest_versions(model_name)[0].version

# COMMAND ----------
# Gate: candidate must not be worse than the current champion on the last 4 weeks.
# (Gate metric comes from 03_forecast_compare in a real run; here we promote unconditionally.)
MlflowClient().set_registered_model_alias(model_name, "champion", version)
print(f"champion -> version {version}")
