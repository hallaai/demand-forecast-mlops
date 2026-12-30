import numpy as np
import pandas as pd

from pipeline.drift import diagnose, gate, psi, signals


def frame(n=400, scale=1.0, bias=1.0, first_id=0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 2, n)
    return pd.DataFrame({"series_id": first_id + np.arange(n) % 40, "x": x * scale, "forecast": 50.0, "actual": rng.normal(50 * bias, 8, n)})


def say(cur, first=0.12):
    return diagnose(signals(frame(), cur, ["x"], 400, 0.12, first))


def test_each_cause_is_named():
    assert say(frame(seed=1)) == "healthy"
    assert say(frame(seed=1).head(300)) == "data broke"
    assert say(frame(seed=1), first=0.2) == "leakage"
    assert say(frame(seed=1, first_id=20)) == "products changed"
    assert say(frame(seed=1, scale=2)) == "inputs changed"
    assert say(frame(seed=1, bias=0.6)) == "behaviour changed"


def test_psi_is_zero_for_the_same_data():
    x = np.random.default_rng(0).normal(size=500)
    assert psi(x, x) == 0 and psi(x, x + 2) > 1


def test_gate():
    assert gate(0.30, None) and gate(0.30, 0.30) and not gate(0.33, 0.30)
