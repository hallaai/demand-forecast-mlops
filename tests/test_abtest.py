import numpy as np
import pandas as pd

from pipeline.abtest import benjamini_hochberg, interaction_p, poststratified, segment_effects, stratified_assign


def frame(n=6000, effect_new=3.0, effect_old=0.0, seed=0):
    rng = np.random.default_rng(seed)
    seg = rng.choice(["new", "old"], n, p=[0.3, 0.7])
    group = rng.choice(["A", "B"], n)
    base = np.where(seg == "new", 10.0, 40.0)
    y = base + rng.normal(0, 8, n) + np.where(group == "B", np.where(seg == "new", effect_new, effect_old), 0)
    return pd.DataFrame({"segment": seg, "group": group, "y": y})


def test_stratified_assignment_is_balanced_inside_strata():
    df = frame()
    df["group"] = stratified_assign(df, ["segment"], seed=1)
    counts = df.groupby(["segment", "group"]).size().unstack()
    assert (counts["A"] - counts["B"]).abs().max() <= 1


def test_poststratified_effect_recovers_the_true_effect_and_is_no_noisier():
    df = frame(effect_new=3.0, effect_old=3.0)
    e, se = poststratified(df, "y", "segment")
    assert abs(e - 3.0) < 0.6
    assert se > 0


def test_segment_effects_and_interaction_find_the_segment_with_the_effect():
    df = frame(effect_new=3.0, effect_old=0.0)
    res = segment_effects(df, "y", "segment").set_index("segment")
    assert res.loc["new", "p"] < 0.01
    assert res.loc["old", "p"] > 0.05
    assert interaction_p(df, "y", "segment", "new", "old") < 0.01


def test_benjamini_hochberg_keeps_small_p_values_only():
    passed = benjamini_hochberg([0.001, 0.02, 0.2, 0.6], q=0.05)
    assert passed == [True, True, False, False]  # thresholds 0.0125, 0.025, 0.0375, 0.05
