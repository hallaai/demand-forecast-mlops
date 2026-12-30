import numpy as np

from pipeline.paths import sample_paths
from pipeline.scenarios import order_up_to, simulate, verdict

FLAT = np.full((50, 12), 10.0)


def test_units_are_conserved():
    rng = np.random.default_rng(1)
    d = rng.poisson(10, (200, 12)).astype(float)
    for life in (None, 1, 3):
        s = simulate(d, 25, 10, 1.3, lead_time=2, shelf_life=life)
        bought = 25 + 2 * 10 + 10 * 13
        sold = d.sum(axis=1) - s["lost"].sum(axis=1)
        np.testing.assert_allclose(sold + s["waste"].sum(axis=1) + s["level"][:, -1], bought)
        assert (s["level"] >= -1e-9).all()


def test_the_four_decisions_lead_where_they_should():
    # Steady demand of 10, 20 in stock, first change arrives after one week.
    out = {p: verdict(simulate(FLAT, 20, 10, p), FLAT) for p in (0.0, 0.5, 1.0, 2.0)}
    assert out[0.0]["outcome"] == "runs out" and out[0.0]["run_out_week"] == 4
    assert out[0.5]["outcome"] == "runs out" and out[0.5]["run_out_week"] == 6
    assert out[1.0]["outcome"] == "balanced"
    assert out[2.0]["outcome"] == "overstock"


def test_overbuying_fresh_food_is_waste_not_stock():
    s = simulate(FLAT, 5, 10, 2.0, shelf_life=1)
    v = verdict(s, FLAT)
    assert v["outcome"] == "overstock" and v["waste_share"] > 0.3 and v["end_cover_weeks"] <= 2


def test_a_decision_cannot_change_orders_already_placed():
    a, b = (simulate(FLAT, 5, 10, p, lead_time=3)["level"] for p in (0.0, 2.0))
    np.testing.assert_array_equal(a[:, :3], b[:, :3])


def test_paths_add_up_and_summed_quantiles_do_not():
    rng = np.random.default_rng(2)
    S = np.vstack([np.ones(3), np.eye(3)])
    e = rng.normal(0, 1, (40, 4, 3))
    errors = np.concatenate([e.sum(axis=2, keepdims=True) / np.sqrt(3), e], axis=2)
    paths = sample_paths(np.tile([300.0, 100, 100, 100], (4, 1)), errors, S, "mint_shrink", 2000)
    np.testing.assert_allclose(paths[..., 0], paths[..., 1:].sum(axis=-1))
    p90 = np.quantile(paths, 0.9, axis=0)
    assert (p90[:, 1:].sum(axis=1) > p90[:, 0] * 1.02).all()


def test_order_up_to_covers_the_chosen_share_of_futures():
    d = np.random.default_rng(3).poisson(10, (5000, 4)).astype(float)
    q = order_up_to(d, 5, 0.9)
    assert 0.89 <= (d.sum(axis=1) <= 5 + q).mean() <= 0.93
