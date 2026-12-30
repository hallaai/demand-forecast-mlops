import pandas as pd
from pipeline import medallion as m
from pipeline.synthetic import make_weekly_sales
from pipeline.train import FEATURES, supervised, fit


def test_silver_is_dense_and_non_negative():
    raw = make_weekly_sales(n_series=5, n_weeks=60)
    s = m.silver(m.bronze(raw))
    assert (s["units"] >= 0).all()
    assert not s.duplicated(["series_id", "week"]).any()


def test_features_never_use_the_future():
    raw = make_weekly_sales(n_series=5, n_weeks=80)
    g = m.gold(m.silver(m.bronze(raw)))
    one = g[g["series_id"] == 0].reset_index(drop=True)
    # lag_1 at week t must equal units at week t-1
    assert one.loc[10, "lag_1"] == one.loc[9, "units"]


def test_supervised_target_is_h_weeks_ahead():
    raw = make_weekly_sales(n_series=3, n_weeks=80)
    g = m.gold(m.silver(m.bronze(raw)))
    d = supervised(g, 4)
    row = d.iloc[0]
    target_week = row["week"] + pd.Timedelta(weeks=4)
    actual = g[(g["series_id"] == row["series_id"]) & (g["week"] == target_week)]["units"].iloc[0]
    assert row["target"] == actual


def test_model_predicts_non_negative_counts():
    raw = make_weekly_sales(n_series=10, n_weeks=120)
    g = m.gold(m.silver(m.bronze(raw)))
    model = fit(g, 1)
    preds = model.predict(g.dropna(subset=FEATURES)[FEATURES].head(50))
    assert (preds >= 0).all()


def test_a_late_correction_replaces_the_first_number():
    raw = pd.DataFrame({"series_id": [0, 0, 0], "week": ["2026-01-05"] * 2 + ["2026-01-12"], "units": [30, 42, 10], "promo": 0,
                        "loaded_at": pd.to_datetime(["2026-01-20", "2026-01-12", "2026-01-13"])})
    s = m.silver(m.bronze(raw))
    assert s["units"].tolist() == [30, 10]          # the row loaded on 20 January wins, whatever the file order
