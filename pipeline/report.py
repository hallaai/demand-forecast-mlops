"""Forecast vs actual chart from the weekly replay: 1-week and 4-week horizons, weekly and 4-week totals."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load(env: str = "dev") -> pd.DataFrame:
    rows = json.loads(Path(f"artifacts/run_{env}.json").read_text())["forecasts"]
    df = pd.DataFrame(rows)
    df["forecast"] = df["forecast_h1"].fillna(df.get("forecast_h4"))
    return df


def plot(df: pd.DataFrame, path: str = "docs/forecast_vs_actual.png") -> None:
    h1 = df[df["horizon"] == 1].groupby("target_week")[["forecast", "actual"]].sum()
    h4 = df[df["horizon"] == 4].groupby("target_week")[["forecast", "actual"]].sum()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), dpi=130, sharex=False)
    for ax, data, title in [(axes[0], h1, "1 week ahead"), (axes[1], h4, "4 weeks ahead")]:
        x = pd.to_datetime(data.index)
        ax.plot(x, data["actual"], color="#1d2633", lw=1.6, label="actual (what happened)")
        ax.plot(x, data["forecast"], color="#2b6cb0", lw=1.6, ls="--", label="forecast made earlier")
        ax.fill_between(x, data["actual"], data["forecast"], color="#2b6cb0", alpha=0.08)
        wape = (data["forecast"] - data["actual"]).abs().sum() / data["actual"].sum()
        ax.set_title(f"{title} · total units across 200 synthetic series · WAPE {wape:.1%}", loc="left", fontsize=10)
        ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper left", frameon=False)
        for s in ["top", "right"]: ax.spines[s].set_visible(False)
    fig.suptitle("Forecast vs actual, replayed weekly on synthetic data", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(); Path(path).parent.mkdir(exist_ok=True); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    import sys
    plot(load(sys.argv[1] if len(sys.argv) > 1 else "dev"))
    print("saved docs/forecast_vs_actual.png")
