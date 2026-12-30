# Example data, layer by layer

Rows from the synthetic shop as they pass through the pipeline. Regenerate with `python docs/make_data_example.py`.

**What is `series_id`?** One product. A *series* is that product's weekly sales over time: `series_id 25` is all the
weeks of the wool jumper. Every product is its own series and gets its own forecast. The category is a series too: the
sum of its products (`series_id -1` in `demand_paths`). `product` is added here for reading; the pipeline uses the number.

| File | What it shows |
|---|---|
| [`0_products.csv`](0_products.csv) | the 40 products: category, department, and status today |
| [`1_bronze.csv`](1_bronze.csv) | everything that arrived, mistakes included |
| [`2_silver.csv`](2_silver.csv) | one clean row per product and week |
| [`3_gold.csv`](3_gold.csv) | the same rows with the model's features |
| [`4_forecast.csv`](4_forecast.csv) | forecasts for next week, six different products |
| [`5_forecast_vs_actual.csv`](5_forecast_vs_actual.csv) | the same forecasts once the week is over |

## Four products to follow

| Product | `series_id` | Why it is here |
|---|---|---|
| Avocado | 0 | week 2026-11-30 arrives twice: 127, then corrected to 139 eight days later. Silver keeps 139. |
| Wool jumper | 25 | week 2026-12-07 was sent twice, and one row says −5 units. Silver has one row, without the −5. |
| Hoodie | 28 | **new**: first sold 6 weeks ago. Its `lag_52` is empty, so the yearly model cannot forecast it. It gets its share of the knitwear forecast ([`lifecycle.py`](../../pipeline/lifecycle.py)). |
| Knit vest | 29 | **ended** 10 weeks ago. It no longer has rows in these weeks, and its forecast is zero. |

## Columns

| Column | Meaning |
|---|---|
| `week` | Monday of the week |
| `units` | pieces sold in that week |
| `promo` | 1 if the product was on promotion |
| `loaded_at` | when the row arrived. The latest one wins |
| `lag_1`, `lag_4`, `lag_52` | units 1, 4 and 52 weeks earlier. `lag_52` carries the season |
| `roll_mean_4` | mean of the 4 weeks before, without the current one |
| `week_of_year` | calendar week, also for the season |
| `origin_week` | the last week known when the forecast was made |
| `target_week` | the week that was forecast |
| `abs_error` | distance between forecast and sales, in units |

`3_gold.csv` leaves out a few lags (2, 8, 13) and the 13-week mean to stay readable.
