"""New products: what can be forecast with 0, 1, 4, 13 ... weeks of sales?

`train.py` needs lag_52, so a new product gets no forecast for its first year. Both models here predict
instead how a product compares with its category (its "siblings"), so what was learned on old products
applies to new ones:

    LightGBM   missing lags stay missing (LightGBM handles them), plus age and category features
    PyTorch    a small recurrent network over the masked last 13 weeks, with a category embedding

The trick that makes either work: training examples are cut to a random age, so the models practise on
products that look new. Tested on products they never saw. Target: mean weekly units over the next 4 weeks.
Run: python -m pipeline.cold_start -> docs/cold_start_results.json   (needs torch)
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from pipeline.retail import dim_series, make_retail_sales

AGES = (0, 1, 2, 4, 8, 13, 26, 52)
WINDOW, AHEAD, TRAIN_END = 13, 4, 151
QS = (0.1, 0.5, 0.9)


def example(own: np.ndarray, sib: np.ndarray, o: int, age: int, cat: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Features at origin week o when only the last `age` weeks of the product exist. Returns (table, sequence, scale)."""
    scale = sib[o - 3:o + 1].mean() + 1e-6
    seen = own[o - age + 1:o + 1] if age else own[:0]
    rel = seen / (sib[o - age + 1:o + 1] + 1e-6) if age else seen
    mean = lambda x, n: float(x[-n:].mean()) if len(x) else np.nan                                  # noqa: E731
    season = sib[o - 51:o - 47].mean() / (sib[o - 55:o - 51].mean() + 1e-6)                        # what the category did a year ago
    w = 2 * np.pi * (o % 52.18) / 52.18
    table = np.array([age, mean(rel, 1), mean(rel, 4), mean(rel, 13), mean(rel, 52), season,
                      scale / (sib[o - 12:o + 1].mean() + 1e-6), np.sin(w), np.cos(w), cat])
    seq = np.zeros((WINDOW, 3))
    n = min(age, WINDOW)
    if n:
        seq[-n:, 0], seq[-n:, 1] = own[o - n + 1:o + 1] / scale, 1.0
    seq[:, 2] = sib[o - WINDOW + 1:o + 1] / scale
    return table, seq, scale


def build(U, cats, products, siblings_of, origins, ages, rng=None):
    rows = []
    for j in products:
        sib = U[:, siblings_of(j)].mean(axis=1)
        for o in origins:
            for a in (ages if rng is None else rng.choice(53, 2, replace=False) if rng.random() < 0.5 else rng.choice(AGES, 2, replace=False)):
                t, s, scale = example(U[:, j], sib, o, int(a), cats[j])
                own4 = U[max(0, o - min(int(a), 4) + 1):o + 1, j].mean() if a else np.nan
                rows.append((t, s, scale, U[o + 1:o + 1 + AHEAD, j].mean(), int(a), own4))
    t, s, scale, y, age, own4 = map(np.array, zip(*rows))
    return {"t": t, "s": s, "scale": scale, "y": y, "age": age, "own4": own4}


def lightgbm_quantiles(tr, te):
    out = []
    for q in QS:
        model = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=40, objective="quantile",
                                  alpha=q, random_state=0, verbose=-1)
        model.fit(tr["t"], tr["y"] / tr["scale"], sample_weight=tr["scale"], categorical_feature=[tr["t"].shape[1] - 1])
        out.append(model.predict(te["t"]) * te["scale"])
    return np.sort(np.column_stack(out), axis=1)


def torch_quantiles(tr, te, epochs=30, seed=0):
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.cat = nn.Embedding(8, 4)
            self.rnn = nn.GRU(3, 24, batch_first=True)
            self.head = nn.Sequential(nn.Linear(24 + 4 + 5, 48), nn.ReLU(), nn.Dropout(0.1), nn.Linear(48, len(QS)))

        def forward(self, s, x, c):
            return self.head(torch.cat([self.rnn(s)[1][-1], self.cat(c), x], dim=1))

    def tensors(d):
        t = d["t"]
        x = np.column_stack([np.log1p(t[:, 0]) / 4, np.nan_to_num(t[:, 4]), t[:, 5], t[:, 7], t[:, 8]])
        return (torch.tensor(d["s"], dtype=torch.float32), torch.tensor(x, dtype=torch.float32), torch.tensor(t[:, 9], dtype=torch.long))

    X, y = tensors(tr), torch.tensor(tr["y"] / tr["scale"], dtype=torch.float32)[:, None]
    w = torch.tensor(tr["scale"] / tr["scale"].mean(), dtype=torch.float32)[:, None]
    q, net = torch.tensor(QS), Net()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(epochs):
        for b in torch.randperm(len(y)).split(256):
            d = y[b] - net(*(v[b] for v in X))
            loss = (torch.maximum(q * d, (q - 1) * d) * w[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return np.sort(net(*tensors(te)).numpy() * te["scale"][:, None], axis=1)


def run_seed(seed: int) -> dict:
    dim = dim_series()
    cats = dim["category"].astype("category").cat.codes.to_numpy()
    U = make_retail_sales(seed=seed).pivot(index="week", columns="series_id", values="units").to_numpy(float)
    rng, parts = np.random.default_rng(seed), []
    for fold in range(5):                                            # one product of every category is "new"
        new = [j for j in range(40) if j % 5 == fold]
        old = [j for j in range(40) if j % 5 != fold]
        sib = lambda j: [i for i in old if cats[i] == cats[j] and i != j]                         # noqa: E731
        tr = build(U, cats, old, sib, range(60, TRAIN_END - AHEAD + 1), AGES, rng)
        te = build(U, cats, new, sib, range(TRAIN_END + 1, len(U) - AHEAD, 6), AGES)
        parts.append((te, {"category average": np.repeat(te["scale"][:, None], 3, 1), "own average": np.repeat(te["own4"][:, None], 3, 1),
                           "LightGBM": lightgbm_quantiles(tr, te), "PyTorch": torch_quantiles(tr, te, seed=seed)}))
    y, age = (np.concatenate([p[0][k] for p in parts]) for k in ("y", "age"))
    res = {}
    for name in parts[0][1]:
        f = np.concatenate([p[1][name] for p in parts])
        res[name] = {}
        for a in AGES:
            i = age == a
            if np.isnan(f[i]).any():
                continue
            d = y[i, None] - f[i]
            res[name][a] = {"wape": float(np.abs(d[:, 1]).sum() / y[i].sum()), "bias": float(-d[:, 1].sum() / y[i].sum()),
                            "in_range": float(((y[i] >= f[i, 0]) & (y[i] <= f[i, 2])).mean()),
                            "pinball": float(np.maximum(np.array(QS) * d, (np.array(QS) - 1) * d).sum() / y[i].sum())}
    return res


if __name__ == "__main__":
    runs = [run_seed(s) for s in range(1, 6)]
    Path("docs/cold_start_results.json").write_text(json.dumps(runs, indent=1))
    for metric in ("wape", "bias", "in_range", "pinball"):
        print(metric, "by weeks of sales", AGES)
        for n in runs[0]:
            print(f"  {n:<17}", *(f"{np.mean([r[n][a][metric] for r in runs]):7.1%}" if a in runs[0][n] else "      -" for a in AGES))
