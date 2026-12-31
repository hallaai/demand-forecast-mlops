# Demand forecasting on Databricks: forecasts that add up, at any scale

A shop plans the next 12 weeks. Buyers need a number per product, category managers per category, logistics for the
total, and all three must agree. This repository makes those forecasts, [reconciles](#reconciliation-forecasts-that-add-up)
them, spreads the work over a Spark cluster, and runs it every week with a model registry, a quality gate, drift
monitoring and rollback.

**Interactive page:** https://hallaai.github.io/demand-forecast-mlops/

| | |
|---|---|
| Products | 40, each one a *series* (`series_id`) of weekly sales |
| Categories | 8: fruit, dairy, bakery, dry goods, tops, knitwear, trousers, outerwear |
| History | 208 weeks, January 2023 to December 2026, with seasons, promotions and shared ups and downs |
| Forecast | 1 to 12 weeks ahead, P10 / P50 / P90, per product, per category and for the shop |
| Models | LightGBM; compared with Chronos-Bolt, Chronos-2 and a small PyTorch network |

![Job graph: ingest, medallion, train, forecast and compare, monitor, drift check, retrain on drift; in parallel reconcile and scenarios](docs/job_graph.png)

All data is synthetic: the shop above (`pipeline/retail.py`), and 200 unrelated series for the weekly replay
(`pipeline/synthetic.py`). The replay runs locally; notebooks 01 to 06 were run on a local Spark.

## Contents

- [The job and how it runs](#the-job-and-how-it-runs)
- [Pipeline stages](#pipeline-stages)
- [Model registry, versions and aliases](#model-registry-versions-and-aliases)
- [Retraining and rollback](#retraining-and-rollback)
- [Forecast vs actual](#forecast-vs-actual)
- [Reconciliation: forecasts that add up](#reconciliation-forecasts-that-add-up)
- [How the work is split on Spark](#how-the-work-is-split-on-spark)
- [Foundation models](#foundation-models)
- [New, ended and seasonal products](#new-ended-and-seasonal-products)
- [Splits and leakage](#splits-and-leakage)
- [Drift: products or customers?](#drift-products-or-customers)
- [Purchasing scenarios](#purchasing-scenarios)
- [Data example](#data-example)
- [Administration and access (Unity Catalog)](#administration-and-access-unity-catalog)
- [Run it](#run-it)
- [What I take from it](#what-i-take-from-it)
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
* **Task graph** (shown above): `ingest → medallion → train → forecast_and_compare → monitor → drift_check`.
  `monitor` runs in between and names the cause of a new error. `drift_check` is a *condition task*:
  `retrain_on_drift` runs only if the monitor set `retrain` to true (a task value, `dbutils.jobs.taskValues`).
* **Side branch:** `medallion → reconcile → scenarios`. It trains its own models, so it does not wait for `champion`.
* **Retries:** `medallion` and `train` retry on transient failure; the graph stops if a task fails.
* **Orchestration:** the job is a Databricks Job (the task graph above). Ingestion is a separate
  **Lakeflow Declarative Pipeline (DLT)**, `sales_ingest`, run as the first task (`pipeline_task`).
  DLT is declarative — each `@dlt.table` is a managed dataset, order and incremental processing are
  worked out by the pipeline, and `@dlt.expect` rules drop or flag bad rows. The downstream steps
  are ordinary notebook tasks, so the job mixes a declarative pipeline with imperative tasks.

### The graph as code (Lakeflow Jobs)

The graph is not drawn by hand. Each task names the tasks it waits for, and Databricks derives the rest. Shortened from
[`databricks.yml`](databricks.yml):

```yaml
resources:
  jobs:
    demand_forecast_weekly:
      schedule: {quartz_cron_expression: "0 0 6 ? * MON", timezone_id: Europe/Helsinki}
      tasks:
        - task_key: ingest                       # declarative pipeline: files -> bronze
          pipeline_task: {pipeline_id: "${resources.pipelines.sales_ingest.id}"}

        - task_key: medallion                    # bronze -> silver -> gold
          depends_on: [{task_key: ingest}]
          notebook_task: {notebook_path: ./databricks/notebooks/01_medallion.py}

        - task_key: reconcile                    # Spark: one task per category
          depends_on: [{task_key: medallion}]    # same parent as `train`, so both run at once
          notebook_task: {notebook_path: ./databricks/notebooks/04_reconcile.py}

        - task_key: drift_check                  # no cluster: only looks at a value
          depends_on: [{task_key: monitor}]
          condition_task: {op: EQUAL_TO, left: "{{tasks.monitor.values.retrain}}", right: "true"}

        - task_key: retrain_on_drift
          depends_on: [{task_key: drift_check, outcome: "true"}]
          notebook_task: {notebook_path: ./databricks/notebooks/02_train_register.py}
```

Two graphs work at different levels. This one orders notebooks. Inside `reconcile`, Spark makes its own: read, one
shuffle by category, then one independent task per category.

## Pipeline stages

| Stage | Local file | Databricks notebook | What it does |
|---|---|---|---|
| ingest (bronze) | — | `databricks/pipelines/sales_ingest.py` (DLT) | Auto Loader lands raw files, expectations drop bad rows, writes `bronze_sales` |
| silver/gold | `pipeline/medallion.py` | `databricks/notebooks/01_medallion.py` | clean to silver, add features (lags, rolling means, calendar, promo) in gold |
| train | `pipeline/train.py` | `databricks/notebooks/02_train_register.py` | LightGBM (Poisson), logged and registered in the UC registry |
| forecast + compare | `pipeline/run_weekly.py` | `databricks/notebooks/03_forecast_compare.py` | score `@champion`, store forecasts, compare with actuals, publish `wape_4w` |
| reconcile | `pipeline/reconcile.py`, `pipeline/paths.py` | `databricks/notebooks/04_reconcile.py` | quantile forecasts of categories and products that add up |
| scenarios | `pipeline/scenarios.py` | `databricks/notebooks/05_scenarios.py` | runs out, balanced or overstock, per product and purchasing decision |
| monitor | `pipeline/drift.py` | `databricks/notebooks/06_monitor.py` | names the cause of an error change, stops on broken data |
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

**The gate.** A new version becomes `champion` only if it is not more than 2% worse than the current one on the last
4 weeks (one week after drift). Neither model has seen those weeks. Otherwise the version stays in the registry
without the alias.

## Retraining and rollback

| Trigger | Dev | Prod |
|---|---|---|
| Scheduled | every 4 weeks | every week |
| Drift | when `monitor` finds changed behaviour or changed products | same rule |
| Backtest window | 26 weeks | 52 weeks |

How often is enough? `python -m pipeline.evaluate_training`, product error 4 weeks ahead, over 26 weeks after demand
jumped in one category and fell in another:

| Never | Every 13 weeks | Every 4 weeks | Every week | Weekly fine-tune |
|---|---|---|---|---|
| 31.2% | 30.3% | 30.3% | 30.2% | 31.3% |

Lags carry new sales into an old model, so full retraining every quarter did as well as every week. Fine-tuning (15
extra trees on the last 13 weeks) did not help.

Rollback: `rollback()` in `pipeline/train.py` moves `champion` to the previous version (implemented,
not exercised by the replay).

## Forecast vs actual

![Forecast vs actual, replayed weekly](docs/forecast_vs_actual.png)

*Forecasts are made each week from data up to that week, then compared with the actual sales once
the target week arrives. Totals over all 200 series.*

![Forecast vs actual by demand segment](docs/forecast_vs_actual_segments.png)

*By segment: the model tracks hits and the middle well; sparse items are the hard case (high WAPE),
which is where you decide on calibrated quantiles rather than a point forecast.*

## Reconciliation: forecasts that add up

One model forecasts a category, another forecasts its products, and the products do not add up to the
category. Reconciliation multiplies all forecasts by one matrix so that they do: `y_tilde = S G y_hat`,
where `S` says which products make up which category. The methods differ in `G`.

`python -m pipeline.evaluate_fusion`: 1 to 12 weeks ahead, 33 start weeks, mean of 5 datasets, one LightGBM per
category. WAPE, lower is better:

| Method | Uses | Product | Category | Adds up |
|---|---|---|---|---|
| top-down | category only, last year's shares | **25.3%** | 15.3% | yes |
| MinT + top-down | average of the two results | 25.7% | 15.3% | yes |
| MinT (shrink) | all, plus which errors move together | 27.6% | 15.6% | yes |
| WLS by error | all, weighted by past errors | 27.7% | 15.7% | yes |
| WLS by size | all, variance grows with the number of products | 28.2% | 15.7% | yes |
| OLS | all, trusted equally | 28.3% | 15.3% | yes |
| bottom-up | products only | 28.7% | 17.2% | yes |
| none | each model on its own | 28.7% | 15.3% | no |

* Top-down wins on products because the synthetic products keep steady shares of their category. Launches, endings
  and substitutions break that, so the pipeline defaults to MinT.
* **Mixing works as insurance.** An average of forecasts that add up also adds up. MinT + top-down cut the error of MinT
  by 1.9 points and stayed 0.4 behind the best single method.
* **Quantiles are not additive.** Summed product P90s were **17%** above the category P90. So whole futures are reconciled,
  and quantiles are read from them at any level (`pipeline/paths.py`).

**More levels.** Two are enough here. `summing_matrix(dim, ["total", "department", "category", "subgroup"])` builds the
matrix for any nesting, and the rest does not change (tested with four levels).

## How the work is split on Spark

```python
gold.groupBy("category").applyInPandas(branch_task, schema=PATH_SCHEMA)     # pipeline/spark_tasks.py
```

1. **Shuffle.** Spark sends all rows of a category to one worker. This is the only large move of data.
2. **Forecast.** That worker trains one LightGBM for the products of the category and a small model for the category.
3. **Reconcile.** On the same worker, a matrix of (products + 1)² makes them add up. No other worker is needed, because
   categories share no products.
4. **Total demand.** Each category returns 1,000 futures. Number 17 uses the errors of the same past week everywhere, so
   Spark sums number 17 over all categories, and only then reads the quantiles (`shop_quantiles`).

Does splitting the work by category cost accuracy? `python -m pipeline.evaluate_cuts`:

| Split of the work | Tasks | Category error | Product error |
|---|---|---|---|
| by product | 40 | 16.3% | 27.8% |
| **by category** | 8 | 15.6% | 27.6% |
| none, one matrix | 1 | 15.6% | 27.5% |

Speed (`python -m pipeline.bench_spark`, 320 products, 2 cores): 181 s on one core, 91 s on two. **One task with all
products took 36 s**, so Spark does not pay at this size. It pays when one machine runs out of time or memory: the
covariance matrix alone takes 80 GB for 100,000 products. A crashed task was repeated by Spark with an identical result.
Use one LightGBM thread per task: with the default, a run on 2 cores was still going after 9 minutes instead of 33 s.

## Which features the forecast relies on

`python -m pipeline.importance` writes `docs/feature_importance.json`, and the same numbers go to the MLflow run as `importance.json`. Two measures:

* **SHAP** (LightGBM computes it with `predict(pred_contrib=True)`, no extra package): the average size of each feature's effect on a prediction. The rolling means carry most of it: **49.7%** for `roll_mean_4` and **26.0%** for `roll_mean_13`. `lag_52` gets **9.8%**, and `lag_1` gets **5.0%**.
* **Gain** (`booster_.feature_importance("gain")`): how much each feature improved the trees. The same two means lead: **51.5%** and **42.9%**. `lag_52` gets **1.6%**.

The two measures disagree on the small features, so check both. The page shows the global ranking and one ranking per product (Avocado, Wool jumper, Hoodie, Knit vest). On Spark the model is trained once on the driver, so the importance is in the MLflow run, not in the executor logs.

## Foundation models

`python -m pipeline.foundation accuracy` runs Chronos without any training on the same test. After MinT:

| Model | Product | Category |
|---|---|---|
| LightGBM | 27.6% | 15.6% |
| Chronos-Bolt (small) | 25.8% | 15.5% |
| Chronos-2 | **25.5%** | 15.4% |
| LightGBM + Chronos-2, averaged | 25.8% | **15.3%** |

* **What it forecasts:** each product *and* each category, from its own history. It does not know that they belong
  together: the two levels were **3%** apart. Reconciliation after it is the same as for LightGBM.
* **On Databricks:** weights are downloaded once to a Unity Catalog volume. `mapInPandas` lets any worker forecast any
  series, with one copy of the weights per Python worker. Then `groupBy("category")` for the reconciliation. See
  [`04b_foundation.py`](databricks/notebooks/04b_foundation.py); the same code ran on a local Spark.
* **Is a cluster needed?** Not for a small shop: Chronos-Bolt made 359 forecasts a second on 2 cores. The matrix also
  needs forecasts from 40 past weeks, so a million series mean 41 million forecasts, about 32 hours on that machine.

## New, ended and seasonal products

| Status | Rule | Forecast |
|---|---|---|
| established | sold for a year or more | LightGBM with yearly features |
| new | first sale less than a year ago | its share of the category × the category forecast |
| ended | no sales for 8 weeks | zero; it stops moving the others |
| off season | no sales now and hardly any a year ago | stays established |

**Seasonality** comes from `lag_52` and `week_of_year` for products and from yearly waves for categories. Without the two
features the error for outerwear rose from **37%** to **44%**.

**Cold start** (`python -m pipeline.cold_start`), products the models never saw, WAPE for the next 4 weeks:

| Weeks of sales | 0 | 1 | 2 | 4 | 13 | 52 |
|---|---|---|---|---|---|---|
| LightGBM, trained to start cold | 71% | 30% | 25% | 22% | 20% | 20% |
| PyTorch network | 70% | 27% | 23% | 20% | 18% | 18% |
| Chronos-2 | – | 27% | 27% | 26% | 20% | 18% |
| Average of its own last 4 weeks | – | 27% | 22% | 20% | 20% | 20% |

LightGBM learns it by practice: the history of old products is hidden at random, and the target is the product relative
to its category. With no sales at all every model fails, and a buyer's plan or a similar product is needed. Reported
with each run: WAPE, bias, coverage of P10 to P90, and pinball loss. The job uses the simple share rule above.

## Splits and leakage

Train on 112 weeks, calibrate on the next 40, leave 12 weeks out, test on 33 start weeks. The calibration weeks act as the
validation set: they set the quantiles and the matrix. No model settings were tuned; if you tune, add another block.

A feature that looked 4 weeks ahead, tested with a random split, promised **22%** error. The real future gave **29%**.

## Drift: products or customers?

`pipeline/drift.py` checks in this order, because each cause can look like the ones below it. 20 test datasets each
(`python -m pipeline.evaluate_drift`):

| Cause | Sign | Reaction | Named correctly |
|---|---|---|---|
| data broke | rows missing, a wave of zeros | stop, do not retrain | 20 of 20 |
| leakage | never as good live as in the backtest | fix the features | 14 of 20 |
| products changed | many units from unknown products | cold-start model, retrain | 20 of 20 |
| behaviour changed | same inputs, all errors on one side | retrain now | 20 of 20 |
| inputs changed | inputs differ (PSI), the error does not | watch | 19 of 20 |
| nothing | | none | 14 of 20 |

Seasons shift inputs too, hence 6 false alarms for "inputs changed". That is why it never retrains by itself.

The causal methods behind the "did it help" question are explained in [docs/causal_methods.md](docs/causal_methods.md).

### Thresholds, actions and per-product drift

**Where the limits are.** `LIMITS` in `pipeline/drift.py` (shop-wide checks) and `FLAGGED_SHARE_ALERT` in
`pipeline/drift_products.py` (per product). The shop-wide limits were set by hand from the quantiles printed by
`python -m pipeline.evaluate_drift --tune` on datasets 1-10, and the table above reports datasets 101-120. Nothing
is fitted automatically, so a different shop may need different limits.

| Check | Limit | What it measures |
|---|---|---|
| missing | 5% | share of expected rows that did not arrive |
| zeros | 10 points | extra share of zero-sales weeks against the reference |
| leak_ratio | 1.20 | error live against the backtest error |
| new_units | 10% | share of units from products the model has not seen |
| psi | 0.60 | population stability of the inputs (largest over the 3 features) |
| wape_ratio | 1.20 | shop error now against the reference period |
| bias | 10% | forecast above or below the actual, signed |

**What happens after the verdict** (`databricks/notebooks/06_monitor.py`, the job in `databricks.yml`):
* `data broke`: the task raises an error. The job fails and `data-team` gets an e-mail. Nothing retrains.
* `products changed` or `behaviour changed`: `retrain` is set, and `retrain_on_drift` runs.
* `leakage` or `inputs changed`: only a row in `drift_report`. A person decides.
* `healthy`: nothing.

**Per product.** The shop total can hide one category that changed. `pipeline/drift_products.py` computes the error,
bias and zero share for every product, with Spark `groupBy("series_id")`, so the sums run on the workers and only
one row per product reaches the driver. A product is `behaviour changed` when its error is above its limit and its
bias is above the bias limit. If those products are more than 20% of the units (`FLAGGED_SHARE_ALERT`), the job also
sets `retrain`. The 20% is a judgement, not a tuned value. The results go to `drift_products`. There is no e-mail for
this yet; add a Databricks SQL alert on that table if you want one.

**Not verified on a cluster.** The Spark sums match pandas in a test on a local Spark, and the notebook is syntax-checked.
The notebook itself has not run on Databricks. The per-product PSI is not computed: only error and bias per product.

**Did the change help the shop?** With many stores, draw stores at random (A/B test). With one pilot store, use a synthetic
control. On 1,000 simulated chains with a true effect of +10%, before-and-after said **+3.1%**, difference in differences
**+13.8%**, synthetic control **+11.9%** (`python -m pipeline.evaluate_causal`). Uplift models answer who reacts, and need a
randomised test first.

## Purchasing scenarios

The same 1,000 demand paths run through the stock of each product under four decisions: stop (0% of the usual
weekly purchase), slow down (50%), keep buying (100%), buy more (150%). Orders already placed still arrive,
unmet demand is lost, and food past its shelf life is thrown away.

| Outcome | Rule |
|---|---|
| runs out | at least half of the futures hit an empty shelf within 12 weeks |
| overstock | more than 8 weeks of sales left at the end, or more than 10% thrown away |
| balanced | neither |

The [page](https://hallaai.github.io/demand-forecast-mlops/) runs the same simulation in the browser. Rebuild it
with `python site/build.py`; a test checks that the JavaScript and Python versions agree.

## Data example

Four named products through bronze, silver, gold and forecast, with a late correction, a duplicate, a new and an ended
product: [`docs/data_example/`](docs/data_example). `series_id` is one product; the README there explains each column.
Forecast against sales, next week:

| series_id | product | forecast | actual | abs_error |
|---|---|---|---|---|
| 0 | Avocado | 118.2 | 83.0 | 35.2 |
| 1 | Banana | 427.7 | 356.0 | 71.7 |
| 25 | Wool jumper | 40.6 | 57.0 | 16.4 |
| 26 | Cardigan | 57.3 | 52.0 | 5.3 |
| 30 | Blue jeans | 130.1 | 90.0 | 40.1 |
| 39 | Denim jacket | 25.0 | 16.0 | 9.0 |

Storage, formats, late data, SCD, MERGE and versions: [`docs/data_architecture.md`](docs/data_architecture.md).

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
pytest -q                                   # leakage, reconciliation, scenarios; Spark test if pyspark is installed
python -m pipeline.run_weekly --env dev     # weekly replay -> artifacts/run_dev.json
python -m pipeline.report dev               # -> docs/forecast_vs_actual.png
python -m pipeline.evaluate                 # quantile coverage; other experiments: see each section
python site/build.py                        # -> index.html
python databricks/render_job.py             # -> docs/job_graph.png, docs/run_history.png
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db   # browse runs and versions
```

## What I take from it

* Split the work by category: same accuracy as one big matrix, and no worker waits for another.
* Do not use bottom-up. MinT is the safe default; averaging it with top-down helped.
* Try a pretrained model first. It needed no training and was better on products.
* Four weeks of sales are enough for a useful forecast. Before that, ask the buyer.
* Retrain every quarter and when behaviour changes. Weekly retraining bought almost nothing.
* Below tens of thousands of products, one machine is faster than a cluster.

## Next steps

Not implemented. Written down so the next person knows what is open and how it would work.

### 1. Alert on per-product drift

Today a product flag is only a row in `drift_products`. An alert would e-mail the team when the share of flagged
units passes `FLAGGED_SHARE_ALERT`. A synthetic week of four products, run through `flag_products` and `summary` in `pipeline/drift_products.py`
(reference error 1,000 units for every product, actual 1,000 units now):

| Product | Error now | Ratio to reference | Bias | Flag |
|---|---|---|---|---|
| Wool jumper | 1,000 | 1.0 | 0% | ok |
| Hoodie | 1,400 | 1.4 | -40% | **behaviour changed** |
| Knit vest | 1,100 | 1.1 | +2% | ok |
| Cardigan | 1,300 | 1.3 | +5% | error only |

The Hoodie is 25% of the week's units, so `flagged_units_share` is 0.25, above 0.20: the alert would fire. The
Cardigan's error is up, but its bias is inside the limit, so it is only noted. The shop-wide error here is only
about 1.2 times the reference, so the shop-wide check alone could miss the Hoodie.

Pseudocode for a Databricks SQL alert:

```sql
-- pseudocode: runs after 06_monitor, reads the latest week only
SELECT
  COUNT(*)                                             AS products_flagged,
  SUM(actual_units) / SUM(SUM(actual_units)) OVER ()   AS flagged_units_share
FROM drift_products dp
JOIN (SELECT series_id, actual_now AS actual_units FROM drift_products_units) u USING (series_id)
WHERE dp.week = (SELECT MAX(week) FROM drift_products)
  AND dp.flag = 'behaviour changed'
-- alert condition: flagged_units_share > 0.20, notify data-team by e-mail
```

`drift_products_units` does not exist yet: it would hold the actual units per product for the same week, or the
notebook could write `actual_now` into `drift_products` directly, which is simpler.

### 2. Per-product PSI

The shop-wide PSI takes the largest of three features. A per-product version needs bin edges per product, which
Spark can get from `approxQuantile` on the reference weeks:

```python
# pseudocode, Spark
edges = {pid: df_ref.filter(col("series_id") == pid).approxQuantile("level", [0.2, 0.4, 0.6, 0.8], 0.01)
         for pid in product_ids}                       # one call per product, small
def psi_for(pid, ref_counts, now_counts):              # counts per bin, from groupBy on each window
    a = (ref_counts + 1e-3) / ref_counts.sum()
    b = (now_counts + 1e-3) / now_counts.sum()
    return ((b - a) * np.log(b / a)).sum()
```

Expect noisy values for products with few sales: use the same minimum-volume rule as the lifecycle module.

### 3. Tune the limits with a search, not by hand

The shop-wide limits were chosen by reading quantiles. A grid search would make the choice reproducible:

```python
# pseudocode: pick the limits that name the injected cause on datasets 1-10, then report on 101-120
grid = {"wape_ratio": [1.1, 1.2, 1.3], "bias": [0.05, 0.10, 0.15], "psi": [0.4, 0.6, 0.8]}
best = max(product(*grid.values()),
           key=lambda vals: accuracy(cases_1_10, limits=dict(zip(grid, vals))) - 2 * false_alarms(healthy_1_10, dict(zip(grid, vals))))
report(accuracy(cases_101_120, limits=best))            # held out, never used for the choice
```

The penalty on false alarms matters: a limit that catches everything also fires on healthy weeks.

### 4. Retrain only the flagged products

Today a per-product flag triggers a full retrain of the global model. A cheaper option is to fine-tune only the
flagged products' weights, or to train a small model on their recent history only:

```python
# pseudocode
flagged = drift_products.filter(flag == "behaviour changed").select("series_id")
recent = gold.join(flagged, "series_id").filter(week >= cutoff_minus_52)
candidate = fit_lightgbm(recent)                       # same features, shorter history
if gate(candidate_wape(recent_holdout), champion_wape(recent_holdout)):  # same 2% rule
    promote(candidate, scope="flagged products only")
```

The open question is whether the scoped model beats the global one on those products. Test it on the backtest
before using it.

### 5. Run the monitor on Databricks and check the numbers

The notebook has not run on a workspace. Before trusting it: run it on the bundle's dev target, compare the
`drift_report` and `drift_products` rows with a local replay of the same weeks, and check the job e-mail on a
forced `data broke` run.

## Limits

* The synthetic products keep steady shares of their category, which flatters top-down.
* Sales are taken as demand. With real data, weeks with an empty shelf must be corrected first.
* The first chart sums over all series, so its WAPE is lower than the error per product, which matters for stock.
* The P90 covered **88%** of product weeks: ranges are slightly too narrow.
* 04 and 05 need two reference tables, `dim_series` and `inventory`. `00_seed_synthetic.py` creates them in dev.
