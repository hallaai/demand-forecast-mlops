from pipeline import medallion as m
from pipeline.importance import FEATURES, summary
from pipeline.retail import dim_series, make_retail_sales


def test_shares_add_up_and_products_are_separate():
    gold = m.gold(m.silver(m.bronze(make_retail_sales())))
    dim = dim_series()
    names = {int(r.series_id): r.product for r in dim.itertuples() if r.product == "Wool jumper"}
    res = summary(gold, names=names)
    assert res["features"] == FEATURES
    for key in ("gain", "shap"):
        assert len(res[key]) == len(FEATURES)
        assert abs(sum(res[key]) - 100) < 0.5
    assert list(res["by_product"]) == ["Wool jumper"]
    assert abs(sum(res["by_product"]["Wool jumper"]) - 100) < 0.5
