# Demand forecasting on Databricks: pipeline, registry, retraining, governance

How I run a forecasting model in production on Databricks: a scheduled job with a task graph,
a model registry in Unity Catalog with versions and aliases, scheduled and drift-triggered
retraining, rollback, access by role, and forecasts compared with what actually happened.

![Job graph: medallion, train, forecast_and_compare, drift_check, retrain_on_drift](docs/job_graph.png)

**All data is synthetic** (`pipeline/synthetic.py`): 200 weekly series with trend, yearly
seasonality, promotions and stock-out zeros. The pipeline logic runs locally (a weekly replay);
the Databricks job files are written against the platform APIs but are not run in a workspace here.

## Contents

- [The job and how it runs](#the-job-and-how-it-runs)
- [Pipeline stages](#pipeline-stages)
- [Model registry, versions and aliases](#model-registry-versions-and-aliases)
- [Retraining and rollback](#retraining-and-rollback)
- [Forecast vs actual](#forecast-vs-actual)
- [Data example: one series through the pipeline](#data-example-one-series-through-the-pipeline)
- [Administration and access (Unity Catalog)](#administration-and-access-unity-catalog)
- [Run it](#run-it)
- [Limits](#limits)

## The job and how it runs

A single Databricks job, `demand_forecast_weekly`, defined as an
[asset bundle](databricks.yml) so it deploys to `dev` or `prod` with one command:

Infrastructure (catalog, schemas, groups, grants, landing volume, service principal) is
provisioned separately with Terraform in [`infra/`](infra/) — see its README. Terraform owns the
platform; the bundle below owns the application (job, DLT pipeline, notebooks).

```bash
terraform -chdir=infra apply -var-file=dev.tfvars    # platform (once per environment)
databricks bundle validate
databricks bundle deploy -t dev      # dev_demand catalog, retrain every 4 weeks
databricks bundle deploy -t prod     # prod_demand catalog, retrain weekly, reviewers required
databricks bundle run demand_forecast_weekly -t dev   # run once now
```

* **Schedule:** Mondays 06:00 Europe/Helsinki (`quartz_cron_expression` in the bundle), one run at
  a time, e-mail on failure.
* **Runs as a service principal**, not a person, so a departing employee never breaks a prod run.
* **Task graph** (shown above): `ingest → medallion → train → forecast_and_compare → drift_check`, and
  `drift_check` is a *condition task* — `retrain_on_drift` runs only if the 4-week WAPE is above the
  threshold. The threshold is passed between tasks as a task value (`dbutils.jobs.taskValues`).
* **Retries:** `medallion` and `train` retry on transient failure; the graph stops if a task fails.
* **Orchestration:** the job is a Databricks Job (the task graph above). Ingestion is a separate
  **Lakeflow Declarative Pipeline (DLT)**, `sales_ingest`, run as the first task (`pipeline_task`).
  DLT is declarative — each `@dlt.table` is a managed dataset, order and incremental processing are
  worked out by the pipeline, and `@dlt.expect` rules drop or flag bad rows. The downstream steps
  are ordinary notebook tasks, so the job mixes a declarative pipeline with imperative tasks.

## Pipeline stages

| Stage | Local file | Databricks notebook | What it does |
|---|---|---|---|
| ingest (bronze) | — | `databricks/pipelines/sales_ingest.py` (DLT) | Auto Loader lands raw files, expectations drop bad rows, writes `bronze_sales` |
| silver/gold | `pipeline/medallion.py` | `databricks/notebooks/01_medallion.py` | clean to silver, add features (lags, rolling means, calendar, promo) in gold |
| train | `pipeline/train.py` | `databricks/notebooks/02_train_register.py` | LightGBM (Poisson), logged and registered in the UC registry |
| forecast + compare | `pipeline/run_weekly.py` | `databricks/notebooks/03_forecast_compare.py` | score `@champion`, store forecasts, compare with actuals, publish `wape_4w` |
| report | `pipeline/report.py` | — | forecast-vs-actual charts |

Each medallion layer is a pure function, so a rerun gives the same result.

## Model registry, versions and aliases

![Run history: each retrain is a version; champion moves to the newest that passes](docs/run_history.png)

* Every retrain is an MLflow run with its parameters: cutoff date, reason (`initial`, `scheduled`,
  `drift`), environment and row count.
* The model is `<catalog>.demand.demand_model` in the Unity Catalog registry. Each registration is a
  new version.
* The alias `champion` points to the version in use. **Serving reads the alias, not a version
  number**, so a release is one alias move and a rollback is one alias move back — no code change,
  and both are audited.

## Retraining and rollback

| Trigger | Dev | Prod |
|---|---|---|
| Scheduled | every 4 weeks | every week |
| Drift | retrain if 4-week WAPE > 45% | same rule, configured per environment |
| Backtest window | 26 weeks | 52 weeks |

Rollback: `rollback()` in `pipeline/train.py` moves `champion` to the previous version (implemented,
not exercised by the replay).

## Forecast vs actual

![Forecast vs actual, replayed weekly](docs/forecast_vs_actual.png)

*Forecasts are made each week from data up to that week, then compared with the actual sales once
the target week arrives. Totals over all 200 series.*

![Forecast vs actual by demand segment](docs/forecast_vs_actual_segments.png)

*By segment: the model tracks hits and the middle well; sparse items are the hard case (high WAPE),
which is where you decide on calibrated quantiles rather than a point forecast.*

## Data example: one series through the pipeline

The same series (`series_id 0`), an 8-week window, at each stage. Real output of the code, not a mock-up.

**1. bronze** — raw weekly rows, types enforced, nothing dropped:

|   series_id | week       |   units |   promo |
|------------:|:-----------|--------:|--------:|
|           0 | 2024-10-07 |      37 |       0 |
|           0 | 2024-10-14 |      30 |       0 |
|           0 | 2024-10-21 |      34 |       0 |
|           0 | 2024-10-28 |      37 |       0 |
|           0 | 2024-11-04 |      44 |       0 |
|           0 | 2024-11-11 |      48 |       0 |
|           0 | 2024-11-18 |      31 |       0 |
|           0 | 2024-11-25 |      37 |       0 |

**2. silver** — duplicates and negative sales removed, dense weekly grid (here the window was already
clean, so it matches bronze; the rule only changes rows where there is something to clean):

|   series_id | week       |   units |   promo |
|------------:|:-----------|--------:|--------:|
|           0 | 2024-10-07 |      37 |       0 |
|           0 | 2024-10-14 |      30 |       0 |
|           0 | 2024-10-21 |      34 |       0 |
|           0 | 2024-10-28 |      37 |       0 |
|           0 | 2024-11-04 |      44 |       0 |
|           0 | 2024-11-11 |      48 |       0 |
|           0 | 2024-11-18 |      31 |       0 |
|           0 | 2024-11-25 |      37 |       0 |

**3. gold** — model features added from the series' own history (`lag_1` = last week, `lag_4` = four
weeks ago, `roll_mean_4` = mean of the previous four weeks, plus the calendar week):

|   series_id | week       |   units |   lag_1 |   lag_4 |   roll_mean_4 |   week_of_year |   promo |
|------------:|:-----------|--------:|--------:|--------:|--------------:|---------------:|--------:|
|           0 | 2024-10-07 |      37 |      31 |      31 |         37.5  |             41 |       0 |
|           0 | 2024-10-14 |      30 |      37 |      52 |         39    |             42 |       0 |
|           0 | 2024-10-21 |      34 |      30 |      36 |         33.5  |             43 |       0 |
|           0 | 2024-10-28 |      37 |      34 |      31 |         33    |             44 |       0 |
|           0 | 2024-11-04 |      44 |      37 |      37 |         34.5  |             45 |       0 |
|           0 | 2024-11-11 |      48 |      44 |      30 |         36.25 |             46 |       0 |
|           0 | 2024-11-18 |      31 |      48 |      34 |         40.75 |             47 |       0 |
|           0 | 2024-11-25 |      37 |      31 |      37 |         40    |             48 |       0 |

**4. forecast** — the h=1 model scores every series at the origin week, giving next week's demand:

|   series_id | origin_week   | target_week   |   forecast |
|------------:|:--------------|:--------------|-----------:|
|           0 | 2024-11-25    | 2024-12-02    |       39.1 |
|           1 | 2024-11-25    | 2024-12-02    |       55   |
|           2 | 2024-11-25    | 2024-12-02    |       48.1 |
|           3 | 2024-11-25    | 2024-12-02    |        7.4 |
|           4 | 2024-11-25    | 2024-12-02    |       11.9 |
|           5 | 2024-11-25    | 2024-12-02    |       25.4 |

**5. forecast vs actual** — once the target week arrives, the forecast is joined to the actual sales
(`series_id` + `target_week`) and the error is computed. This table feeds the chart and the drift check:

|   series_id | origin_week   | target_week   |   forecast |   actual |   abs_error |
|------------:|:--------------|:--------------|-----------:|---------:|------------:|
|           0 | 2024-11-25    | 2024-12-02    |       39.1 |       37 |         2.1 |
|           1 | 2024-11-25    | 2024-12-02    |       55   |       57 |         2   |
|           2 | 2024-11-25    | 2024-12-02    |       48.1 |       47 |         1.1 |
|           3 | 2024-11-25    | 2024-12-02    |        7.4 |        7 |         0.4 |
|           4 | 2024-11-25    | 2024-12-02    |       11.9 |       11 |         0.9 |
|           5 | 2024-11-25    | 2024-12-02    |       25.4 |       30 |         4.6 |

The CSVs are in [`docs/data_example/`](docs/data_example).

## Administration and access (Unity Catalog)

Administration and access control sit in Unity Catalog, not in application code.

* **Three-level namespace.** Every table is `catalog.schema.table`
  (`dev_demand.demand.gold_features`, `prod_demand.demand.forecasts`, ...). The environment is the
  catalog, so dev and prod are separated at the top level and never share data.
* **Access by role, not by person.** Grants go to groups, so joiners and leavers are a group change,
  not a table-by-table edit:

  | Group | Dev | Prod |
  |---|---|---|
  | `demand_engineers` | full on the catalog | read on gold, no write on prod tables |
  | `demand_service` (the job's service principal) | n/a | read raw/gold, write forecasts, use the model |
  | `demand_analysts` | read gold and forecast_vs_actual | read forecast_vs_actual |

* **Model registry governed like a table.** Only `demand_engineers` can register a version or move
  the `champion` alias; `demand_service` can only load `@champion`.
* **Lineage and audit.** Three-level names let Unity Catalog record the lineage
  raw → bronze → silver → gold → forecasts → forecast_vs_actual and the model version behind each
  forecast; the audit log shows who ran what and when.

Example grants: [`databricks/governance.sql`](databricks/governance.sql).

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 4 tests: no future leakage, target definition, dense grid
python -m pipeline.run_weekly --env dev     # weekly replay -> artifacts/run_dev.json
python -m pipeline.report dev               # -> docs/forecast_vs_actual.png
python databricks/render_job.py             # -> docs/job_graph.png, docs/run_history.png
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db   # browse runs and versions
```

## Limits

* Synthetic data only. The numbers show the mechanics, not model quality on real demand.
* The Databricks job, notebooks and grants are written against the platform APIs but not run in a
  workspace here; the executable part is the local replay.
* WAPE on the first chart is over the total across series; per-segment WAPE (second chart) is higher
  and matters more for stock decisions.
* The gate that blocks a candidate worse than the champion, and the raw ingestion job, are described
  but not implemented.
