# Data architecture

How sales get from the shop to the model, where they are stored, and what happens to late, repeated and wrong rows.
Rows from every layer: [`data_example/`](data_example/).

```mermaid
flowchart LR
  F[Weekly files<br>cloud storage volume] -->|Auto Loader| R[raw_sales]
  R -->|valid| B[bronze_sales<br>every version, with load time]
  R -->|invalid| Q[quarantine_sales<br>with the reason]
  B -->|latest version per product and week| S[silver_sales]
  D[dim_series<br>product, category] --> G
  S --> G[gold_features<br>lags, rolling means, calendar]
  G --> P[demand_paths<br>demand_quantiles<br>shop_quantiles]
  G --> C[forecasts<br>forecast_vs_actual] --> M[drift_report]
  P --> X[purchase_scenarios]
```

## Where the data lives

| | Here | Would also work |
|---|---|---|
| Storage | cloud object storage behind Databricks (S3, ADLS or Google Cloud Storage) | any object store |
| Table format | Delta Lake: Parquet files plus a transaction log | Apache Iceberg |
| Landing files | CSV in a Unity Catalog volume, as the shop sends them | Parquet or JSON files, a database feed (CDC), Kafka |
| Catalog and rights | Unity Catalog, `catalog.schema.table` | the platform's own catalog, e.g. AWS Glue |

## Batch or streaming?

Batch. One file a week arrives and the forecast is made once a week, so a stream would cost more and forecast no
better. `sales_ingest` uses Auto Loader, which keeps track of the files it has read, so the same pipeline can run
continuously if stock has to follow sales within minutes.

## Late, repeated and wrong rows

| What happens | What the pipeline does |
|---|---|
| A week arrives late | Silver is rebuilt from all of bronze in every run, so the week takes its place. Its features and errors are computed again. |
| A week is corrected later | Bronze keeps both rows with `loaded_at`. Silver takes the latest. |
| A file is sent twice | Same rule: one row per product and week survives. |
| No week, not a number, negative units | The row goes to `quarantine_sales` with the reason. |
| No row for a product and week | It counts as zero sales. If more than 5% of the rows are missing, the monitor stops the job. |

Late rows are never dropped, because a missing week would harm the lags for a year. A backtest must be careful in
the other direction: it may only use rows with `loaded_at` before the forecast date.

**Rebuild or MERGE?** Rebuilding silver is simple and gives the same result every time. When bronze grows too large
for that, merge only the new rows:

```sql
MERGE INTO silver_sales s
USING (SELECT * FROM new_rows
       QUALIFY row_number() OVER (PARTITION BY series_id, week ORDER BY loaded_at DESC) = 1) n
ON s.series_id = n.series_id AND s.week = n.week
WHEN MATCHED AND n.loaded_at > s.loaded_at THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *
```

Not implemented here. It needs `loaded_at` in silver, and gold must then be recomputed for 52 weeks after each
changed week.

## When a product changes category (SCD)

`dim_series` holds the current category (SCD type 1). To keep the history, use type 2: a row per version with
`valid_from`, `valid_to` and `is_current`. Reports can then show the category of that time. The forecast should still
use **today's** category for the whole history. Otherwise the category series jumps on the day of the move, and the
model takes it for a change in demand.

## Versions

* **Data:** each write to a Delta table is a version. `SELECT * FROM gold_features VERSION AS OF 42` reads an old one
  until `VACUUM` removes its files (7 days by default, longer if you set the retention).
* **Model:** each training run is an MLflow run and a version in Unity Catalog.
* **Together:** log the gold version with the MLflow run, and a training set can be rebuilt. Not implemented here yet.

## Why no Data Vault

Data Vault splits data into hubs, links and satellites. That pays off with many source systems that describe the same
product and change often. Here is one sales feed, so bronze, silver and gold are enough.
