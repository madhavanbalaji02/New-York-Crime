"""Silver (Spark): bronze NYPD records -> cleaned, typed Iceberg tables.

    nyc.silver.complaints   one row per complaint (CMPLNT_NUM), partitioned by YEAR
    nyc.silver.arrests      one row per arrest (ARREST_KEY), partitioned by YEAR

What "clean" means here:
- De-duplicated: when a record is in both the historic and the year-to-date file (the overlap
  around a yearly republish), the year-to-date copy wins (it is the newer revision).
- INCIDENT_DATE = the complaint's "from" date and time (CMPLNT_FR_DT/TM): when it happened,
  not when it was reported. A missing from-date falls back to the report date, as NYPD's own
  data dictionary advises. Unknown times are recorded by NYPD as midnight.
- Dates before FIRST_DATE (2006-01-01) are dropped (typos such as the year 1015 and very late
  reports of old events), as are dates after the latest report date in the file.
- KY_CD -> CRIME_TYPE_CLEAN / CRIME_CATEGORY via taxonomy.py; law category, borough and
  precinct normalised; Socrata's "(null)" strings become real nulls.
- NTA_CODE and COUNCIL_DISTRICT are assigned from the coordinates (boundaries.AreaIndex, a
  vectorised point-in-polygon join run per partition). Records whose location NYPD withholds
  (e.g. sex crimes) keep their precinct only.

Column names are UPPER CASE like the Chicago project's crime_incidents, which the chat
assistant's SQL prompt is written for.

    spark-submit nyc_crime_scripts/silver/build_silver.py [--only complaints|arrests]
"""

from __future__ import annotations

import argparse
import logging

log = logging.getLogger(__name__)


def _null_strings(df):
    """Socrata writes the literal "(null)" in some text columns."""
    from pyspark.sql import functions as F

    for name, dtype in df.dtypes:
        if dtype == "string":
            df = df.withColumn(name, F.when(F.trim(F.col(name)).isin("", "(null)", "(NULL)"),
                                            None).otherwise(F.trim(F.col(name))))
    return df


def _lookup(mapping: dict[str, str], col):
    from itertools import chain

    from pyspark.sql import functions as F

    return F.create_map(*[F.lit(x) for x in chain(*mapping.items())])[F.upper(col)]


def _taxonomy_df(spark):
    from nyc_crime_scripts.taxonomy import crime_type_rows

    return spark.createDataFrame(crime_type_rows()).withColumnRenamed("ky_cd", "KY_CD")


def _int(col_name: str):
    from pyspark.sql import functions as F

    return F.expr(f"try_cast(try_cast({col_name} AS DOUBLE) AS INT)")


def _date(col_name: str):
    """Socrata dates look like 2019-05-02T00:00:00.000; anything unparsable -> null."""
    from pyspark.sql import functions as F

    return F.try_to_timestamp(F.substring(F.col(col_name), 1, 10),
                              F.lit("yyyy-MM-dd")).cast("date")


def _latest_first(key: str):
    """Window ranking duplicates: the year-to-date copy first, then the newest version."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    return Window.partitionBy(key).orderBy(
        F.when(F.col("_source") == "ytd", 0).otherwise(1),
        F.col("_dataset_version").cast("long").desc(),
    )


def add_areas(df, collections: dict):
    """Adds NTA_CODE (string) and COUNCIL_DISTRICT (int) from LATITUDE/LONGITUDE."""
    from pyspark.sql.types import IntegerType, StringType, StructField, StructType

    sc = df.sparkSession.sparkContext
    bc = sc.broadcast({k: collections[k] for k in ("neighborhood", "council_district")})
    schema = StructType([*df.schema.fields, StructField("NTA_CODE", StringType()),
                         StructField("COUNCIL_DISTRICT", IntegerType())])

    def assign(frames):
        import pandas as pd

        from nyc_crime_scripts.boundaries import AreaIndex

        nta = AreaIndex(bc.value["neighborhood"])
        council = AreaIndex(bc.value["council_district"])
        for pdf in frames:
            pdf["NTA_CODE"] = nta.lookup(pdf["LATITUDE"], pdf["LONGITUDE"])
            pdf["COUNCIL_DISTRICT"] = pd.array(
                [int(x) if x is not None else None
                 for x in council.lookup(pdf["LATITUDE"], pdf["LONGITUDE"])], dtype="Int32")
            yield pdf

    return df.mapInPandas(assign, schema=schema)


def build_complaints(spark, collections: dict, first_date: str):
    from pyspark.sql import functions as F

    from nyc_crime_scripts.taxonomy import BOROUGHS, LAW_CATEGORIES

    raw = _null_strings(spark.table("bronze.complaints_raw")).where(
        F.col("cmplnt_num").isNotNull())
    raw = raw.withColumn("_rank", F.row_number().over(_latest_first("cmplnt_num"))).where(
        "_rank = 1")

    fr_date = _date("cmplnt_fr_dt")
    report_date = _date("rpt_dt")
    time_ok = F.col("cmplnt_fr_tm").rlike(r"^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$")
    incident_ts = F.try_to_timestamp(
        F.concat_ws(" ", F.coalesce(fr_date, report_date).cast("string"),
                    F.when(time_ok, F.substring("cmplnt_fr_tm", 1, 5)).otherwise("00:00")),
        F.lit("yyyy-MM-dd HH:mm"))

    df = raw.select(
        F.col("cmplnt_num").alias("CMPLNT_NUM"),
        incident_ts.alias("INCIDENT_DATE"),
        report_date.alias("REPORT_DATE"),
        fr_date.isNull().alias("DATE_FROM_REPORT"),
        _int("ky_cd").alias("KY_CD"),
        F.col("ofns_desc").alias("CRIME_TYPE"),
        F.col("pd_desc").alias("DESCRIPTION"),
        _lookup(LAW_CATEGORIES, F.col("law_cat_cd")).alias("LAW_CATEGORY"),
        (F.upper("crm_atpt_cptd_cd") == "COMPLETED").alias("COMPLETED"),
        _lookup(BOROUGHS, F.col("boro_nm")).alias("BOROUGH"),
        _int("addr_pct_cd").alias("PRECINCT"),
        F.col("prem_typ_desc").alias("PREMISES"),
        F.col("loc_of_occur_desc").alias("LOCATION_OF_OCCURRENCE"),
        F.col("juris_desc").alias("JURISDICTION"),
        F.col("parks_nm").alias("PARK_NAME"),
        F.col("hadevelopt").alias("HOUSING_DEVELOPMENT"),
        F.expr("try_cast(latitude AS DOUBLE)").alias("LATITUDE"),
        F.expr("try_cast(longitude AS DOUBLE)").alias("LONGITUDE"),
        F.col("_source").alias("SOURCE"),
    )
    latest_report = df.agg(F.max("REPORT_DATE")).first()[0]
    df = df.where(
        (F.col("INCIDENT_DATE") >= F.lit(first_date).cast("timestamp"))
        & (F.col("INCIDENT_DATE") < F.date_add(F.lit(latest_report), 1).cast("timestamp"))
    )
    df = (
        df.join(F.broadcast(_taxonomy_df(spark)), "KY_CD", "left")
        .withColumnRenamed("crime_type_clean", "CRIME_TYPE_CLEAN")
        .withColumnRenamed("crime_category", "CRIME_CATEGORY")
        .fillna({"CRIME_TYPE_CLEAN": "Other Offense", "CRIME_CATEGORY": "Other"})
        .withColumn("YEAR", F.year("INCIDENT_DATE"))
        .withColumn("PROCESS_DATE", F.current_timestamp())
    )
    return add_areas(df, collections)


def build_arrests(spark, collections: dict, first_date: str):
    from pyspark.sql import functions as F

    from nyc_crime_scripts.taxonomy import BOROUGHS, LAW_CATEGORIES

    raw = _null_strings(spark.table("bronze.arrests_raw")).where(F.col("arrest_key").isNotNull())
    raw = raw.withColumn("_rank", F.row_number().over(_latest_first("arrest_key"))).where(
        "_rank = 1")
    df = raw.select(
        F.col("arrest_key").alias("ARREST_KEY"),
        _date("arrest_date").alias("ARREST_DATE"),
        _int("ky_cd").alias("KY_CD"),
        F.col("ofns_desc").alias("CRIME_TYPE"),
        F.col("pd_desc").alias("DESCRIPTION"),
        F.col("law_code").alias("LAW_CODE"),
        _lookup(LAW_CATEGORIES, F.col("law_cat_cd")).alias("LAW_CATEGORY"),
        _lookup(BOROUGHS, F.col("arrest_boro")).alias("BOROUGH"),
        _int("arrest_precinct").alias("PRECINCT"),
        F.col("age_group").alias("AGE_GROUP"),
        F.col("perp_sex").alias("PERP_SEX"),
        F.expr("try_cast(latitude AS DOUBLE)").alias("LATITUDE"),
        F.expr("try_cast(longitude AS DOUBLE)").alias("LONGITUDE"),
        F.col("_source").alias("SOURCE"),
    ).where(F.col("ARREST_DATE") >= F.lit(first_date).cast("date"))
    df = (
        df.join(F.broadcast(_taxonomy_df(spark)), "KY_CD", "left")
        .withColumnRenamed("crime_type_clean", "CRIME_TYPE_CLEAN")
        .withColumnRenamed("crime_category", "CRIME_CATEGORY")
        .fillna({"CRIME_TYPE_CLEAN": "Other Offense", "CRIME_CATEGORY": "Other"})
        .withColumn("YEAR", F.year("ARREST_DATE"))
        .withColumn("PROCESS_DATE", F.current_timestamp())
    )
    return add_areas(df, collections)


def write(df, table: str) -> None:
    from pyspark.sql import functions as F

    df.sparkSession.sql("CREATE NAMESPACE IF NOT EXISTS silver")
    (df.sortWithinPartitions("YEAR").writeTo(table).using("iceberg")
     .partitionedBy(F.col("YEAR")).tableProperty("write.parquet.compression-codec", "zstd")
     .createOrReplace())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["complaints", "arrests"])
    args = p.parse_args()

    from nyc_crime_scripts.boundaries import load_boundaries
    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.lakehouse import spark_session

    spark = spark_session("nyc_crime_silver")
    collections = load_boundaries(full=True)
    first_date = settings().first_date
    if args.only in (None, "complaints"):
        write(build_complaints(spark, collections, first_date), "silver.complaints")
        log.info("silver.complaints written")
    if args.only in (None, "arrests"):
        write(build_arrests(spark, collections, first_date), "silver.arrests")
        log.info("silver.arrests written")
    spark.stop()


if __name__ == "__main__":
    main()
