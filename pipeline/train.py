"""Train a direct multi-horizon LightGBM and register it in the MLflow model registry."""
from __future__ import annotations

import lightgbm as lgb
import pandas as pd

FEATURES = ["lag_1", "lag_2", "lag_4", "lag_8", "lag_13", "lag_52",
            "roll_mean_4", "roll_mean_13", "week_of_year", "promo"]


def supervised(gold: pd.DataFrame, h: int) -> pd.DataFrame:
    """Features at week t, target = units at week t+h."""
    d = gold.copy()
    d["target"] = d.groupby("series_id")["units"].shift(-h)
    return d.dropna(subset=["target"] + FEATURES)


def fit(gold: pd.DataFrame, h: int, seed: int = 0, n_jobs: int | None = None) -> lgb.LGBMRegressor:
    d = supervised(gold, h)
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              objective="poisson", random_state=seed, verbose=-1, n_jobs=n_jobs)
    model.fit(d[FEATURES], d["target"])
    return model


def register(gold: pd.DataFrame, cfg: dict, cutoff: pd.Timestamp, models: dict, reason: str) -> int:
    """Log one run per horizon-set, register the 1-week model, move the champion alias to it."""
    import mlflow
    import mlflow.lightgbm
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment(f"demand-{cfg['env']}")
    with mlflow.start_run(run_name=f"train-{cutoff.date()}") as run:
        mlflow.log_params({"cutoff": str(cutoff.date()), "reason": reason, "env": cfg["env"],
                           "horizons": ",".join(map(str, cfg["horizons"])), "n_rows": len(gold)})
        for h, m in models.items():
            mlflow.lightgbm.log_model(m, artifact_path=f"h{h}")
        from pipeline.importance import summary
        mlflow.log_dict(summary(gold, models[1]), "importance.json")
        info = mlflow.register_model(f"runs:/{run.info.run_id}/h1", cfg["registry_name"])
    client = MlflowClient()
    client.set_registered_model_alias(cfg["registry_name"], "champion", info.version)
    return int(info.version)


def rollback(cfg: dict) -> int:
    """Point the champion alias at the previous version."""
    import mlflow
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    client = MlflowClient()
    name = cfg["registry_name"]
    current = int(client.get_model_version_by_alias(name, "champion").version)
    previous = current - 1
    if previous < 1:
        raise RuntimeError("no previous version to roll back to")
    client.set_registered_model_alias(name, "champion", previous)
    return previous
