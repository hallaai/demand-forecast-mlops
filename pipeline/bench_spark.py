"""Measure the Spark job on this machine: speed-up, task times, a failed task, and thread fights.

The catalogue is repeated with new random demand until there are enough categories to keep the cores busy.
Run: python -m pipeline.bench_spark -> docs/spark_bench.json   (about 10 minutes on 2 cores)
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import medallion as m
from pipeline import spark_tasks as t
from pipeline.retail import dim_series, make_retail_sales

COPIES, HORIZON, PATHS = 8, 12, 200
TIMED = "category string, products int, start double, seconds double, pid long, checksum double"


def big_gold(copies: int) -> pd.DataFrame:
    parts, dim = [], dim_series()
    for c in range(copies):
        g = m.gold(m.silver(m.bronze(make_retail_sales(seed=100 + c)))).merge(dim[["series_id", "category"]], on="series_id")
        parts.append(g.assign(series_id=g["series_id"] + c * len(dim), category=g["category"] + f" {c + 1}"))
    return pd.concat(parts, ignore_index=True)


def timed(pdf: pd.DataFrame) -> pd.DataFrame:
    start = time.time()
    out = t.branch_task(pdf, HORIZON, n_paths=PATHS)
    return pd.DataFrame([{"category": pdf["category"].iloc[0], "products": pdf["series_id"].nunique(), "start": start,
                          "seconds": time.time() - start, "pid": os.getpid(), "checksum": out["units"].sum()}])


def session(master: str):
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master(master).config("spark.ui.enabled", "false")
         .config("spark.sql.adaptive.enabled", "false").config("spark.sql.shuffle.partitions", 64).getOrCreate())
    s.sparkContext.setLogLevel("OFF")
    return s


def on_spark(gold: pd.DataFrame, master: str, fn=timed) -> tuple[float, pd.DataFrame]:
    s = session(master)
    try:
        df = s.createDataFrame(gold).repartition(4).cache()
        df.count()
        begin = time.time()
        out = df.groupBy("category").applyInPandas(fn, schema=TIMED).toPandas()
        return time.time() - begin, out.sort_values("category").reset_index(drop=True)
    finally:
        s.stop()


def main() -> None:
    cores = os.cpu_count()
    gold = big_gold(COPIES)
    out = {"cores": cores, "products": int(gold["series_id"].nunique()), "categories": int(gold["category"].nunique()),
           "rows": len(gold)}

    begin = time.time()
    plain = pd.concat([timed(g) for _, g in gold.groupby("category")]).sort_values("category")
    out["plain_python"] = time.time() - begin
    print("plain", out["plain_python"], flush=True)

    tasks = None
    for n in sorted({1, cores}):
        sec, tasks = on_spark(gold, f"local[{n}]")
        np.testing.assert_allclose(tasks["checksum"], plain["checksum"])
        out[f"spark_{n}"] = sec
        print("spark", n, sec, flush=True)
    out["task_seconds"] = tasks["seconds"].round(3).tolist()

    begin = time.time()                                             # no cut: every product in one task
    t.branch_task(gold.assign(category="Shop"), HORIZON, n_paths=PATHS)
    out["one_task_one_total"] = time.time() - begin
    print("whole", out["one_task_one_total"], flush=True)

    flag = Path(tempfile.mkdtemp()) / "failed"                       # one worker dies on its first try
    victim = "Bakery 1"

    def fragile(pdf):
        if pdf["category"].iloc[0] == victim and not flag.exists():
            flag.touch()
            raise RuntimeError("worker lost")
        return timed(pdf)

    small = gold[gold["category"].str.endswith(" 1")]
    sec, retried = on_spark(small, f"local[{cores},4]", fragile)
    want = plain[plain["category"].str.endswith(" 1")]["checksum"]
    out["retry"] = {"failed": victim, "same_result": bool(np.allclose(retried["checksum"], want)), "fired": flag.exists()}
    print(out["retry"], flush=True)

    one = gold[gold["category"] == "Bakery 1"]                       # memory: W alone, 8 bytes per pair of series
    out["gold_bytes_per_product"] = int(one.memory_usage(deep=False).sum() / one["series_id"].nunique())
    Path("docs/spark_bench.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "task_seconds"}, indent=1), pd.Series(out["task_seconds"]).describe())


if __name__ == "__main__":
    main()
