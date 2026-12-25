# Demand forecasting MLOps: pipeline, registry, retraining, dev/prod

A small, runnable example of how I run a forecasting model in production: the pipeline as a
task graph, a model registry with versions and aliases, scheduled and drift-triggered retraining,
rollback, and forecasts compared with what actually happened.

**All data is synthetic** (`pipeline/synthetic.py`): 200 weekly series with trend, yearly
seasonality, promotions and stock-out zeros. Nothing here comes from a real retailer.

![Forecast vs actual, replayed weekly](docs/forecast_vs_actual.png)

*The forecasts are made each week from data up to that week and compared later with the actual
sales. Totals over all 200 series; per-series error is higher.*

![Forecast vs actual by demand segment](docs/forecast_vs_actual_segments.png)

*By segment: the model tracks hits and the middle well; sparse items are the hard case (high WAPE),
which is where you decide on calibrated quantiles rather than a point forecast.*

## Pipeline as a task graph

```
generate / ingest  ->  bronze  ->  silver  ->  gold (features)  ->  train (weekly / drift)  ->  forecast h=1,4  ->  compare with actuals
```

The same stages map to a Databricks job with one task per stage (`medallion`, `train`,
`forecast`, `compare_forecast_vs_actual`). Each layer is a pure function, so a rerun gives the
same result.

| Stage | File | What it does |
|---|---|---|
| bronze | `pipeline/medallion.py` | types only, raw rows kept |
| silver | `pipeline/medallion.py` | drop duplicates and negatives, dense weekly grid |
| gold | `pipeline/medallion.py` | lags, rolling means, calendar, promo features |
| train | `pipeline/train.py` | direct multi-horizon LightGBM (Poisson), logged and registered in MLflow |
| forecast + compare | `pipeline/run_weekly.py` | weekly loop: drift check, retrain if needed, forecast, store for later comparison |
| report | `pipeline/report.py` | forecast vs actual chart |

## Model registry, versions and aliases

* Every retrain is an MLflow run with its parameters: cutoff date, reason (`initial`,
  `scheduled`, `drift:<wape>`), environment and row count.
* The model is registered as `demand_model`. Each registration creates a new version.
* The alias `champion` points to the version in use. Serving reads the alias, not a version
  number, so a release is one alias move and a rollback is one alias move back.
* `rollback()` in `pipeline/train.py` moves `champion` to the previous version.

## Retraining

| Trigger | Dev | Prod |
|---|---|---|
| Scheduled | every 4 weeks | every week |
| Drift | retrain if WAPE over the last 4 weeks > 45% | same rule, configured per environment |
| Backtest window | 26 weeks | 52 weeks |

Parameters live in `configs/dev.yaml` and `configs/prod.yaml`; the code is the same for both.

## Dev and prod

* One code base, two configs, two tracking stores (`artifacts/mlflow.db`, `artifacts/mlflow_prod.db`).
* CI (`.github/workflows/ci.yml`) runs the tests on every push. A prod deploy is a separate
  workflow behind a GitHub environment with required reviewers, not shown here.

## Lineage and ownership (what this example shows)

* Lineage is the chain bronze -> silver -> gold -> model version -> forecast -> comparison.
  Each run stores its cutoff date and row count, so any forecast can be traced to the data and the
  model version that produced it.
* Who runs what: in Databricks this comes from job ownership and Unity Catalog permissions. This
  local example does not implement access control.

## Databricks layout

The same pipeline as a Databricks job, written so it can be deployed with a bundle. These files are
written against the Databricks APIs but **not run in a workspace**: the local replay above is what
was executed.

| File | What it is |
|---|---|
| `databricks.yml` | Asset bundle: one weekly job, `dev` and `prod` targets, catalog per environment |
| `databricks/notebooks/01_medallion.py` | Bronze, silver and gold as Delta tables in `<catalog>.demand` |
| `databricks/notebooks/02_train_register.py` | Trains and registers `<catalog>.demand.demand_model` in the Unity Catalog registry |
| `databricks/notebooks/03_forecast_compare.py` | Scores the `champion` alias, stores forecasts, publishes `wape_4w` as a task value |

Job graph: `medallion -> train -> forecast_and_compare -> drift_check -> retrain_on_drift`.
`drift_check` is a condition task: `retrain_on_drift` runs only if the 4-week WAPE is above the threshold.

Lineage and governance come from Unity Catalog: the notebooks read and write three-level names
(`catalog.schema.table`), so the lineage graph shows raw -> bronze -> silver -> gold -> forecasts ->
forecast_vs_actual, and the model version that produced each forecast. Access to tables and the
model is granted per catalog and schema.

Known gaps in this version: the gate that blocks a candidate worse than the champion is not
implemented (`02_train_register.py` promotes unconditionally), and the raw ingestion job is not included.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 4 tests: no future leakage, target definition, dense grid
python -m pipeline.run_weekly --env dev     # weekly replay over the last 26 weeks -> artifacts/run_dev.json
python -m pipeline.report dev               # -> docs/forecast_vs_actual.png
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db   # browse runs and model versions
```

## Results on the synthetic data (dev replay)

* 7 retrains in 26 weeks (the first run plus scheduled retrains every four weeks).
* 1-week forecast: total WAPE 1.8%, 4-week forecast: 2.6%, over the aggregate of 200 series.
* The drift trigger did not fire in this replay.

## Administration and access (Unity Catalog)

This is set up as a Databricks project; administration and access control sit in Unity Catalog,
not in application code.

* **Three-level namespace.** Every table is `catalog.schema.table` (`dev_demand.demand.gold_features`,
  `prod_demand.demand.forecasts`, ...). The environment is the catalog, so dev and prod are separated
  at the top level and never share data.
* **Access, by role not by person.** Grants go to groups, so joiners and leavers are a group-membership
  change, not a table-by-table edit:

  | Group | Dev | Prod |
  |---|---|---|
  | `demand_engineers` | full on the catalog | read on gold, no write on prod tables |
  | `demand_service` (the job's service principal) | n/a | read raw/gold, write forecasts, use the model |
  | `demand_analysts` | read gold and forecast_vs_actual | read forecast_vs_actual |

  Jobs run as a **service principal**, not as a person, so a departing employee never breaks a
  production run. Example grants are in [`databricks/governance.sql`](databricks/governance.sql).
* **Model registry in Unity Catalog.** `prod_demand.demand.demand_model` is governed like a table:
  only `demand_engineers` can register a version or move the `champion` alias; `demand_service` can
  only load `@champion`. A release and a rollback are both one alias move, and both are audited.
* **Lineage and audit.** Because reads and writes use three-level names, Unity Catalog records the
  lineage raw -> bronze -> silver -> gold -> forecasts -> forecast_vs_actual and the model version
  behind each forecast, and the audit log shows who ran what and when.

## Limits

* Synthetic data only. The numbers show the mechanics, not model quality on real demand.
* WAPE is computed on the total across series. Per-series WAPE is much higher and matters more
  for stock decisions.
* The rollback path is implemented but not exercised by the replay.
* The replay runs locally in one process. The Databricks job is written but not deployed.
