import numpy as np
import pandas as pd

from pipeline.drift_products import flag_products, summary


def table(bias_b=0.0, ratio_b=1.0):
    rows = [
        # product A: same as before
        {"series_id": 0, "abs_err_ref": 100, "actual_ref": 1000, "abs_err_now": 100, "actual_now": 1000, "bias_sum_now": 0, "zeros_now": 0, "n_now": 4, "zeros_ref": 0, "n_ref": 26},
        # product B: error doubles and the forecast is too low (behaviour changed)
        {"series_id": 1, "abs_err_ref": 100, "actual_ref": 1000, "abs_err_now": 100 * ratio_b, "actual_now": 1000, "bias_sum_now": bias_b, "zeros_now": 0, "n_now": 4, "zeros_ref": 0, "n_ref": 26},
    ]
    return pd.DataFrame(rows)


def test_error_with_bias_is_behaviour_change():
    t = flag_products(table(bias_b=-400, ratio_b=2.0))
    assert t.set_index("series_id").loc[1, "flag"] == "behaviour changed"
    assert t.set_index("series_id").loc[0, "flag"] == "ok"


def test_error_without_bias_is_only_noted():
    t = flag_products(table(bias_b=0, ratio_b=2.0))
    assert t.set_index("series_id").loc[1, "flag"] == "error only"


def test_summary_counts_share_of_units():
    s = summary(flag_products(table(bias_b=-400, ratio_b=2.0)))
    assert s["products_flagged"] == 1
    assert abs(s["flagged_units_share"] - 0.5) < 1e-9
    assert s["alert"] is True


def test_spark_sums_match_pandas_sums():
    import pytest
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    from pipeline.drift_products import product_table_spark

    rng = np.random.default_rng(0)
    rows = [(int(s), int(w), float(a), float(f)) for s in range(3) for w in range(30)
            for a, f in [(rng.integers(0, 50), rng.integers(0, 50))]]
    pdf = pd.DataFrame(rows, columns=["series_id", "week", "actual", "forecast"])
    ref, now = list(range(0, 26)), list(range(26, 30))
    spark = (SparkSession.builder.master("local[2]").config("spark.ui.enabled", "false").getOrCreate())
    try:
        got = product_table_spark(spark.createDataFrame(pdf), ref, now).set_index("series_id").sort_index()
    finally:
        spark.stop()
    for s in range(3):
        part = pdf[pdf.series_id == s]
        n = part[part.week.isin(now)]
        assert abs(got.loc[s, "actual_now"] - n.actual.sum()) < 1e-6
        assert abs(got.loc[s, "bias_sum_now"] - (n.forecast - n.actual).sum()) < 1e-6
        assert got.loc[s, "n_now"] == len(n)
