"""Lakeflow Declarative Pipeline (DLT): land raw weekly sales into the bronze table.

Declarative: each @dlt.table is a managed dataset, and the pipeline works out the order and the
incremental processing. Expectations drop bad rows and record how many were dropped. This is the
`sales_ingest` pipeline that the `ingest` job task runs before the medallion notebook.
"""
import dlt
from pyspark.sql import functions as F

SOURCE = spark.conf.get("sales_ingest.source_path", "/Volumes/raw/landing/sales")


@dlt.table(comment="Raw weekly sales as landed, one row per series and week.")
def raw_sales():
    # Auto Loader picks up new files incrementally; schema is inferred and tracked.
    return (spark.readStream.format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("cloudFiles.inferColumnTypes", "true")
            .load(SOURCE)
            .select("*", F.col("_metadata.file_path").alias("source_file"),
                    F.col("_metadata.file_modification_time").alias("loaded_at")))     # which version is newest


@dlt.table(comment="Bronze: typed weekly sales, invalid rows dropped.")
@dlt.expect_or_drop("valid_units", "units >= 0")
@dlt.expect_or_drop("has_week", "week IS NOT NULL")
@dlt.expect("known_series", "series_id IS NOT NULL")
def bronze_sales():
    return (dlt.read_stream("raw_sales")
            .withColumn("week", F.to_date("week"))
            .withColumn("units", F.col("units").cast("double"))
            .select("series_id", "week", "units", "promo", "source_file", "loaded_at"))


@dlt.table(comment="Rows bronze refused, with the reason. Nothing disappears silently.")
def quarantine_sales():
    r = dlt.read_stream("raw_sales").withColumn("d", F.to_date("week")).withColumn("u", F.col("units").cast("double"))
    return (r.where("d IS NULL OR u IS NULL OR u < 0")
            .withColumn("reason", F.when(F.col("d").isNull(), "no valid week").when(F.col("u").isNull(), "units not a number")
                        .otherwise("negative units")).drop("d", "u"))
