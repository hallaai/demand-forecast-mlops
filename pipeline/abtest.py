"""A/B helpers: stratified assignment, post-stratified effect, a pre-specified segment test, and BH correction.

Every function takes a DataFrame with one row per user: a group column with "A" or "B", a value column,
and optional strata or segment columns that were known before the test started.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def stratified_assign(df: pd.DataFrame, strata: list[str], seed: int = 0) -> pd.Series:
    """Randomise inside each stratum so that A and B get the same number of users in it (blocking)."""
    rng = np.random.default_rng(seed)
    out = pd.Series(index=df.index, dtype=object)
    for _, idx in df.groupby(strata).groups.items():
        idx = np.asarray(idx)
        order = rng.permutation(len(idx))
        groups = np.where(np.arange(len(idx)) % 2 == 0, "A", "B")
        out.loc[idx[order]] = groups
    return out


def difference(df: pd.DataFrame, value: str, group: str = "group") -> tuple[float, float]:
    """Mean of B minus mean of A, and its standard error."""
    a = df.loc[df[group] == "A", value]
    b = df.loc[df[group] == "B", value]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float(b.mean() - a.mean()), float(se)


def poststratified(df: pd.DataFrame, value: str, stratum: str, group: str = "group") -> tuple[float, float]:
    """Effect inside each stratum, averaged with the stratum's share of users. Variance falls when strata differ."""
    effect, var = 0.0, 0.0
    for _, part in df.groupby(stratum):
        w = len(part) / len(df)
        if part[group].nunique() < 2:
            continue
        e, se = difference(part, value, group)
        effect += w * e
        var += (w ** 2) * se ** 2
    return effect, float(np.sqrt(var))


def segment_effects(df: pd.DataFrame, value: str, segment: str, group: str = "group") -> pd.DataFrame:
    """One row per segment, fixed before the test. Each row has its own effect and p-value."""
    rows = []
    for name, part in df.groupby(segment):
        e, se = difference(part, value, group)
        p = 2 * stats.norm.sf(abs(e / se)) if se > 0 else 1.0
        rows.append({"segment": name, "effect": e, "se": se, "p": p, "n": len(part)})
    return pd.DataFrame(rows)


def interaction_p(df: pd.DataFrame, value: str, segment: str, first: str, second: str,
                  group: str = "group") -> float:
    """Do the effects in two pre-specified segments differ? Test the difference of the two effects."""
    e1, s1 = difference(df[df[segment] == first], value, group)
    e2, s2 = difference(df[df[segment] == second], value, group)
    return float(2 * stats.norm.sf(abs(e1 - e2) / np.hypot(s1, s2)))


def benjamini_hochberg(p: list[float], q: float = 0.05) -> list[bool]:
    """Which hypotheses survive at false discovery rate q."""
    p = np.asarray(p)
    order = np.argsort(p)
    m = len(p)
    passed = np.zeros(m, dtype=bool)
    below = np.nonzero(p[order] <= q * np.arange(1, m + 1) / m)[0]
    if below.size:
        passed[order[: below.max() + 1]] = True
    return passed.tolist()
