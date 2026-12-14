"""Gold (Spark): daily complaint counts per area and crime type, the per-crime-type
forecast's input.

    nyc.gold.daily_area_counts
        area_type   precinct | council_district | neighborhood
        area_id     string ("14", "33", "BK0101")
        date        date of the incident (INCIDENT_DATE)
        crime_type  CRIME_TYPE_CLEAN
        crime_category
        law_category
        count       complaints

Sparse: a (day, area, type) with no complaints has no row. gold_ml/studio.py fills the zeros
for the combinations it models. Partitioned by area_type, so each model reads one partition.

    spark-submit nyc_crime_scripts/gold/build_gold.py
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

AREA_COLUMNS = {
    "precinct": "CAST(PRECINCT AS STRING)",
    "council_district": "CAST(COUNCIL_DISTRICT AS STRING)",
    "neighborhood": "NTA_CODE",
}


def daily_area_counts(complaints):
    from functools import reduce

    from pyspark.sql import functions as F

    parts = []
    for area_type, expr in AREA_COLUMNS.items():
        parts.append(
            complaints.where(F.expr(f"{expr} IS NOT NULL"))
            .groupBy(
                F.lit(area_type).alias("area_type"),
                F.expr(expr).alias("area_id"),
                F.to_date("INCIDENT_DATE").alias("date"),
                F.col("CRIME_TYPE_CLEAN").alias("crime_type"),
                F.col("CRIME_CATEGORY").alias("crime_category"),
                F.col("LAW_CATEGORY").alias("law_category"),
            )
            .agg(F.count("*").cast("int").alias("count"))
        )
    return reduce(lambda a, b: a.unionByName(b), parts)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from pyspark.sql import functions as F

    from nyc_crime_scripts.lakehouse import spark_session

    spark = spark_session("nyc_crime_gold")
    spark.sql("CREATE NAMESPACE IF NOT EXISTS gold")
    counts = daily_area_counts(spark.table("silver.complaints"))
    (counts.sortWithinPartitions("area_type", "area_id", "date").writeTo("gold.daily_area_counts")
     .using("iceberg").partitionedBy(F.col("area_type"))
     .tableProperty("write.parquet.compression-codec", "zstd").createOrReplace())
    log.info("gold.daily_area_counts written")
    spark.stop()


if __name__ == "__main__":
    main()
