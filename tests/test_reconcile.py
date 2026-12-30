import numpy as np
import pandas as pd
import pytest

from pipeline.reconcile import METHODS, coherency_gap, projection, reconcile, shrink_covariance, summing_matrix
from pipeline.retail import dim_series

RNG = np.random.default_rng(0)


def setup(levels):
    S, labels = summing_matrix(dim_series(), levels)
    y = S @ RNG.uniform(20, 100, S.shape[1])
    return S, labels, y, RNG.normal(0, 5, (60, len(S))) @ np.diag(RNG.uniform(0.5, 2, len(S)))


@pytest.mark.parametrize("levels", [["category"], ["department", "category"], ["total", "department", "category"]])
@pytest.mark.parametrize("method", METHODS)
def test_any_depth_and_method_adds_up(levels, method):
    S, _, y, resid = setup(levels)
    shares = np.ones(S.shape[1])
    noisy = y + RNG.normal(0, 8, len(y))
    assert coherency_gap(noisy, S) > 1
    assert coherency_gap(reconcile(noisy, S, method, resid, shares), S) < 1e-8


@pytest.mark.parametrize("method", ["bottom_up", "ols", "wls_struct", "wls_var", "mint_shrink"])
def test_coherent_forecasts_are_left_alone(method):
    S, _, y, resid = setup(["department", "category"])
    np.testing.assert_allclose(projection(S, method, resid) @ y, y, rtol=1e-9)


def test_short_form_equals_the_textbook_formula():
    S, _, _, resid = setup(["department", "category"])
    Wi = np.linalg.inv(shrink_covariance(resid))
    textbook = S @ np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
    np.testing.assert_allclose(projection(S, "mint_shrink", resid), textbook, atol=1e-9)


def test_more_reliable_series_moves_less():
    S = np.array([[1, 1], [1, 0], [0, 1.0]])
    resid = RNG.normal(size=(200, 3)) * [1, 1, 10]          # the second product is ten times noisier
    out = reconcile(np.array([100, 40, 40.0]), S, "wls_var", resid)
    assert abs(out[2] - 40) > 20 * abs(out[1] - 40)


def test_result_is_non_negative_and_still_adds_up():
    S = np.array([[1, 1], [1, 0], [0, 1.0]])
    out = reconcile(np.array([1.0, 50, 0.5]), S, "ols")
    assert (out >= 0).all() and coherency_gap(out, S) < 1e-9


def test_bad_hierarchies_are_refused():
    dim = dim_series()
    with pytest.raises(ValueError):
        summing_matrix(pd.concat([dim, dim.head(1)]), ["category"])
    dim.loc[0, "category"] = None
    with pytest.raises(ValueError):
        summing_matrix(dim, ["category"])
