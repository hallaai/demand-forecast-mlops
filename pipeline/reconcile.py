"""Matrix reconciliation: make forecasts at every level of a hierarchy add up.

Stack all series as y = S b, where b holds the bottom series (products) and S is the summing matrix.
Independent base forecasts y_hat do not satisfy this. Every linear method maps them to coherent ones:

    y_tilde = S G y_hat

and differs only in G (see Hyndman & Athanasopoulos, FPP3 ch. 11; Wickramasuriya et al. 2019, MinT):

    bottom_up   G picks the product forecasts, ignores the rest
    top_down    G splits the forecasts of the coarsest level by historical shares
    ols         G = (S'S)^-1 S'                         every series equally reliable
    wls_struct  G = (S'W^-1 S)^-1 S'W^-1, W = diag(S1)  error variance grows with the number of products
    wls_var     same, W = diag(residual variances)      noisy series are moved more
    mint_shrink same, W = shrunk residual covariance    also uses which errors move together

Two levels (category -> product) are what the pipeline uses. `summing_matrix` takes any number of
nested levels, and nothing else here depends on how many there are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ("bottom_up", "top_down", "ols", "wls_struct", "wls_var", "mint_shrink")


def summing_matrix(dim: pd.DataFrame, levels: list[str], bottom: str = "series_id") -> tuple[np.ndarray, list[tuple]]:
    """S (all series x bottom series) and the (level, name) of each row, aggregates first.

    `levels` goes from coarse to fine, e.g. ["category"] or ["department", "category", "subgroup"].
    Add "total" for a grand total. Names repeated under different parents are kept apart.
    """
    if dim[bottom].duplicated().any():
        raise ValueError(f"{bottom} must be unique in the dimension table")
    if dim[[c for c in levels if c != "total"]].isna().any().any():
        raise ValueError("every bottom series needs a parent at every level")
    rows, labels, path = [], [], []
    for level in levels:
        if level == "total":
            rows.append(np.ones(len(dim))); labels.append(("total", "total"))
            continue
        path.append(level)
        keys = dim[path].astype(str).agg("/".join, axis=1)
        for key in keys.unique():
            rows.append((keys == key).to_numpy(dtype=float)); labels.append((level, key))
    S = np.vstack([*rows, np.eye(len(dim))])
    return S, labels + [(bottom, b) for b in dim[bottom]]


def shrink_covariance(resid: np.ndarray) -> np.ndarray:
    """Schafer-Strimmer: shrink the residual correlations towards zero, keep the variances.

    resid: observations x series. The shrinkage weight is estimated, not tuned.
    """
    n = len(resid)
    if n < 3:
        raise ValueError("need at least 3 residual rows")
    cov = resid.T @ resid / n
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    z = resid / sd
    corr = z.T @ z / n
    var_corr = ((z**2).T @ (z**2) / n - corr**2) / (n - 1)
    off = ~np.eye(len(sd), dtype=bool)
    lam = np.clip(var_corr[off].sum() / max((corr[off] ** 2).sum(), 1e-12), 0, 1)
    shrunk = (1 - lam) * corr
    np.fill_diagonal(shrunk, 1.0)
    return shrunk * np.outer(sd, sd)


def projection(S: np.ndarray, method: str, resid: np.ndarray | None = None,
               shares: np.ndarray | None = None) -> np.ndarray:
    """The matrix P = S G, so that coherent forecasts are P @ y_hat.

    The weighted methods use the equivalent form P = I - W U (U'W U)^-1 U' with U' = [I | -C]. It inverts
    a matrix with one row per aggregate, not per product, so it stays small when there are many products.
    """
    n, m = S.shape
    k = n - m
    if method == "bottom_up":
        return S @ np.hstack([np.zeros((m, k)), np.eye(m)])
    if method == "top_down":
        if shares is None:
            raise ValueError("top_down needs historical shares of the products")
        last = int(np.argmax(np.cumsum(S.sum(axis=1)) >= m))          # rows 0..last are the coarsest level
        roots = S[:last + 1]
        if not np.allclose(roots.sum(axis=0), 1):
            raise ValueError("the coarsest level must contain every product exactly once")
        G = np.zeros((m, n))
        G[:, :last + 1] = (roots * shares).T / (roots @ shares)
        return S @ G
    if method == "ols":
        W = np.eye(n)
    elif method == "wls_struct":
        W = np.diag(S.sum(axis=1))
    elif method in ("wls_var", "mint_shrink"):
        if resid is None:
            raise ValueError(f"{method} needs out-of-sample residuals")
        W = np.diag(np.clip((resid**2).mean(axis=0), 1e-8, None)) if method == "wls_var" else shrink_covariance(resid)
    else:
        raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
    U = np.hstack([np.eye(k), -S[:k]]).T
    WU = W @ U
    return np.eye(n) - WU @ np.linalg.solve(U.T @ WU, U.T)


def reconcile(y_hat: np.ndarray, S: np.ndarray, method: str = "mint_shrink", resid: np.ndarray | None = None,
              shares: np.ndarray | None = None) -> np.ndarray:
    """Coherent, non-negative forecasts. y_hat: (series,) or (series, anything), rows ordered as in S.

    Negative product forecasts are set to zero and the aggregates summed again, so the result still adds up.
    """
    k = S.shape[0] - S.shape[1]
    bottom = np.clip((projection(S, method, resid, shares) @ y_hat)[k:], 0, None)
    return S @ bottom


def coherency_gap(y: np.ndarray, S: np.ndarray) -> float:
    """Largest difference between an aggregate and the sum of its products."""
    k = S.shape[0] - S.shape[1]
    return float(np.abs(y[:k] - S[:k] @ y[k:]).max())
