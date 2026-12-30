# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Train, register, and let the gate decide
# MAGIC Every run registers a new version of `<catalog>.demand.demand_model`. The `champion` alias moves only if
# MAGIC the candidate is not worse than the current champion on the last weeks (4, or 1 after drift), which **neither model has seen**:
# MAGIC both are trained up to an earlier week. Rollback = move the alias back, no code change.

# COMMAND ----------
dbutils.widgets.text("catalog", "dev_demand")
dbutils.widgets.text("reason", "scheduled")
catalog, reason = dbutils.widgets.get("catalog"), dbutils.widgets.get("reason")

# COMMAND ----------
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
import sys, os
sys.path.append(os.path.abspath("../.."))
from pipeline.drift import gate
from pipeline.train import FEATURES, fit, supervised

mlflow.set_registry_uri("databricks-uc")            # registry lives in Unity Catalog
model_name = f"{catalog}.demand.demand_model"
gold = spark.table(f"{catalog}.demand.gold_features").toPandas().sort_values(["series_id", "week"])
gold["week"] = pd.to_datetime(gold["week"])
# Targets after the cutoff are the test. After drift the newest weeks are what must be learned, so hold out only one.
held_out = 1 if reason == "drift" else 4
cutoff = gold["week"].max() - pd.Timedelta(weeks=held_out)
test = supervised(gold, 1).query("week >= @cutoff")


def wape(model) -> float:
    return float((model.predict(test[FEATURES]) - test["target"]).abs().sum() / test["target"].sum())


# COMMAND ----------
client = MlflowClient()
try:
    champion = client.get_model_version_by_alias(model_name, "champion")
    champion_wape = wape(mlflow.lightgbm.load_model(f"models:/{model_name}@champion"))
except MlflowException:                                        # first run: nothing to compare with
    champion, champion_wape = None, None

mlflow.set_experiment(f"/Shared/demand_forecast/{catalog}")
with mlflow.start_run(run_name=f"train-{reason}"):
    model = fit(gold[gold["week"] <= cutoff], h=1)
    candidate_wape = wape(model)
    promoted = gate(candidate_wape, champion_wape)
    mlflow.log_params({"reason": reason, "rows": len(gold), "catalog": catalog, "trained_to": str(cutoff.date())})
    mlflow.log_metrics({"wape_4w": candidate_wape, **({"champion_wape_4w": champion_wape} if champion else {})})
    mlflow.set_tag("promoted", promoted)
    info = mlflow.lightgbm.log_model(model, name="h1", registered_model_name=model_name, input_example=test[FEATURES].head(3))

version = str(info.registered_model_version)
client.set_model_version_tag(model_name, version, "wape_4w", f"{candidate_wape:.4f}")

# COMMAND ----------
if promoted:
    client.set_registered_model_alias(model_name, "champion", version)
print(f"version {version}: {candidate_wape:.1%}, champion: {champion_wape}. "
      + ("champion moved" if promoted else f"champion stays at version {champion.version}"))
