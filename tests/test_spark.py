"""Runs the distributed tasks on a local Spark and compares them with the same functions called directly."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
from pyspark.sql import SparkSession

from pipeline import medallion as m
from pipeline import spark_tasks as t
from pipeline.retail import dim_series, make_inventory, make_retail_sales


def test_spark_gives_the_same_answer_as_local():
    sales = make_retail_sales()
    gold = m.gold(m.silver(m.bronze(sales))).merge(dim_series()[["series_id", "category"]], on="series_id")
    H = 2
    local_base = pd.concat([t.forecast_task(gold.assign(horizon=h), H) for h in range(1, H + 1)])
    local_paths = pd.concat([t.reconcile_task(g, n_paths=50) for _, g in local_base.groupby("category")])

    spark = (SparkSession.builder.master("local[2]").config("spark.sql.shuffle.partitions", 4)
             .config("spark.ui.enabled", "false").getOrCreate())
    try:
        base = t.run_forecast(spark.createDataFrame(gold), H)
        paths = t.run_reconcile(base, n_paths=50).cache()
        got = paths.toPandas()
        scen = t.run_scenarios(paths, spark.createDataFrame(make_inventory(sales))).toPandas()
    finally:
        spark.stop()
    key = ["category", "series_id", "horizon", "path"]
    a, b = (x.sort_values(key).reset_index(drop=True) for x in (got, local_paths))
    np.testing.assert_allclose(a["units"], b["units"], rtol=1e-6)
    whole = got[got["series_id"] == -1].set_index(["category", "horizon", "path"])["units"].sort_index()
    parts = got[got["series_id"] != -1].groupby(["category", "horizon", "path"])["units"].sum().sort_index()
    np.testing.assert_allclose(whole, parts)
    assert len(scen) == 40 * 4 and set(scen["outcome"]) <= {"runs out", "balanced", "overstock"}
