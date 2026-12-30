import numpy as np

from pipeline import medallion as m
from pipeline.lifecycle import status
from pipeline.retail import dim_series, make_retail_sales, with_lifecycle
from pipeline.spark_tasks import branch_task


def test_status():
    on, off = np.full(200, 5.0), np.zeros(200)
    assert status(on) == "established" and status(off) == "no sales yet"
    assert status(np.r_[np.zeros(190), np.full(10, 5.0)]) == "new"
    assert status(np.r_[np.full(180, 5.0), np.zeros(20)]) == "ended"
    summer = (np.sin(2 * np.pi * np.arange(200) / 52) > 0) * 5.0            # sells half of the year
    assert status(summer[:195]) == "off season"


def test_a_category_with_a_new_and_an_ended_product_still_adds_up():
    sales = make_retail_sales()
    dim = dim_series()
    now = with_lifecycle(sales, launched={"Hoodie": 6}, ended={"Knit vest": 12})
    gold = m.gold(m.silver(m.bronze(now))).merge(dim[["series_id", "category"]], on="series_id")
    out = branch_task(gold[gold["category"] == "Knitwear"], 4, n_paths=200)
    assert out["units"].notna().all()
    p = out.pivot_table(index=["path", "horizon"], columns="series_id", values="units")
    np.testing.assert_allclose(p[-1], p.drop(columns=-1).sum(axis=1))
    ids = dim.set_index("product")["series_id"]
    assert p[ids["Knit vest"]].max() < 0.5
    recent = sales[sales["series_id"] == ids["Hoodie"]]["units"].tail(6).mean()
    assert 0.5 * recent < p[ids["Hoodie"]].median() < 1.6 * recent
