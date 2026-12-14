"""Bronze -> silver -> quality -> gold on a tiny fixture, with real Spark and real Iceberg.

The catalog is a SQLite file (the same JDBC catalog layout as production's Postgres one) and
the warehouse a temporary folder, so pyiceberg (bronze) and Spark (silver, gold) share tables
exactly as they do in the stack. Needs Java and the Iceberg Spark runtime + SQLite JDBC jars:
set NYC_TEST_SPARK_JARS to their comma-separated paths, otherwise the module is skipped.
"""

from __future__ import annotations

import os
import sys
from datetime import date, datetime

import pandas as pd
import pytest

JARS = os.environ.get("NYC_TEST_SPARK_JARS")
pytestmark = pytest.mark.skipif(not JARS, reason="NYC_TEST_SPARK_JARS not set")

C_COLS = ["cmplnt_num", "cmplnt_fr_dt", "cmplnt_fr_tm", "rpt_dt", "addr_pct_cd", "ky_cd",
          "ofns_desc", "law_cat_cd", "boro_nm", "crm_atpt_cptd_cd", "latitude", "longitude"]


def complaints(rows):
    from nyc_crime_scripts.bronze.ingest_socrata import COMPLAINT_COLUMNS

    return pd.DataFrame(rows, columns=C_COLS).reindex(columns=list(COMPLAINT_COLUMNS))


def ts(day: str) -> str:
    return f"{day}T00:00:00.000"


HISTORIC = complaints([
    ["1", ts("2024-03-05"), "13:45:00", ts("2024-03-06"), "14", "341", "PETIT LARCENY",
     "MISDEMEANOR", "MANHATTAN", "COMPLETED", "40.72", "-73.98"],
    ["2", ts("2024-03-05"), "09:00:00", ts("2024-03-05"), "14", "341", "PETIT LARCENY",
     "MISDEMEANOR", "MANHATTAN", "COMPLETED", "40.72", "-73.92"],
    ["3", None, "24:00:00", ts("2024-03-07"), "14.0", "105", "ROBBERY", "FELONY", "BROOKLYN",
     "ATTEMPTED", "40.77", "-73.92"],
    ["4", ts("1015-03-05"), "10:00:00", ts("2024-03-07"), "14", "341", "PETIT LARCENY",
     "MISDEMEANOR", "MANHATTAN", "COMPLETED", "40.72", "-73.98"],
    ["5", ts("2024-03-06"), "23:10:00", ts("2024-03-07"), "14", "104", "RAPE", "FELONY",
     "MANHATTAN", "COMPLETED", None, None],
    ["6", ts("2024-03-06"), "02:00:00", ts("2024-03-07"), "14", "(null)", "(null)", "VIOLATION",
     "(null)", "COMPLETED", "40.72", "-73.98"],
    ["7", ts("2024-04-30"), "02:00:00", ts("2024-03-07"), "14", "341", "PETIT LARCENY",
     "MISDEMEANOR", "MANHATTAN", "COMPLETED", "40.72", "-73.98"],
])
YTD = complaints([  # complaint 2 revised: it was a robbery
    ["2", ts("2024-03-05"), "09:00:00", ts("2024-03-05"), "14", "105", "ROBBERY", "FELONY",
     "MANHATTAN", "COMPLETED", "40.72", "-73.92"],
])


def arrests(rows):
    from nyc_crime_scripts.bronze.ingest_socrata import ARREST_COLUMNS

    cols = ["arrest_key", "arrest_date", "ky_cd", "ofns_desc", "law_cat_cd", "arrest_boro",
            "arrest_precinct", "latitude", "longitude"]
    return pd.DataFrame(rows, columns=cols).reindex(columns=list(ARREST_COLUMNS))


ARRESTS = arrests([
    ["a1", ts("2024-03-05"), "105", "ROBBERY", "F", "K", "14", "40.72", "-73.92"],
    ["a2", ts("2024-03-06"), "341", "PETIT LARCENY", "M", "M", "14", "40.72", "-73.98"],
])


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lake")
    env = {
        "ICEBERG_CATALOG_URI": f"sqlite:///{tmp}/catalog.db",
        "ICEBERG_JDBC_URI": f"jdbc:sqlite:{tmp}/catalog.db",
        "ICEBERG_WAREHOUSE": f"file://{tmp}/warehouse",
        "SPARK_MASTER": "local[2]",
        "SPARK_EXTRA_JARS": JARS,
        "SPARK_SHUFFLE_PARTITIONS": "2",
        "PYSPARK_PYTHON": sys.executable,  # workers must run the same Python as the driver
    }
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    from nyc_crime_scripts.config import settings

    settings.cache_clear()
    yield tmp
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    settings.cache_clear()


@pytest.fixture(scope="module")
def spark(lake):
    from nyc_crime_scripts.bronze.ingest_socrata import SOURCES, bronze_table, replace_source
    from nyc_crime_scripts.lakehouse import catalog, spark_session

    cat = catalog()
    frames = {("complaints", "historic"): HISTORIC, ("complaints", "ytd"): YTD,
              ("arrests", "historic"): ARRESTS}
    for src in SOURCES:
        df = frames.get((src.subject, src.name))
        if df is not None:
            replace_source(bronze_table(cat, src.subject), src, [df], version=1)
    session = spark_session("test")
    yield session
    session.stop()


def test_bronze_replace_is_per_source(spark):
    from nyc_crime_scripts.bronze.ingest_socrata import SOURCES, bronze_table, replace_source
    from nyc_crime_scripts.lakehouse import catalog

    table = bronze_table(catalog(), "complaints")
    ytd = next(s for s in SOURCES if s.subject == "complaints" and s.name == "ytd")
    replace_source(table, ytd, [YTD], version=2)  # a republish replaces only its partition
    df = table.scan().to_pandas()
    assert sorted(df["_source"].value_counts().items()) == [("historic", 7), ("ytd", 1)]
    assert set(df.loc[df["_source"] == "ytd", "_dataset_version"]) == {"2"}


def test_silver_complaints(spark, collections):
    from nyc_crime_scripts.silver.build_silver import build_complaints, write

    write(build_complaints(spark, collections, "2006-01-01"), "silver.complaints")
    rows = {r["CMPLNT_NUM"]: r.asDict() for r in spark.table("silver.complaints").collect()}

    assert sorted(rows) == ["1", "2", "3", "5", "6"]  # 4: year 1015; 7: after the last report
    one = rows["1"]
    # Wall-clock time kept exactly (no time-zone shift).
    assert one["INCIDENT_DATE"] == datetime(2024, 3, 5, 13, 45)
    assert (one["CRIME_TYPE_CLEAN"], one["CRIME_CATEGORY"]) == ("Petit Larceny", "Property")
    assert (one["NTA_CODE"], one["COUNCIL_DISTRICT"], one["PRECINCT"]) == ("AA0101", 1, 14)
    assert one["LAW_CATEGORY"] == "Misdemeanor" and one["COMPLETED"] is True
    assert rows["2"]["CRIME_TYPE_CLEAN"] == "Robbery" and rows["2"]["SOURCE"] == "ytd"
    three = rows["3"]  # no from-date: report date, invalid time -> midnight
    assert three["INCIDENT_DATE"] == datetime(2024, 3, 7, 0, 0) and three["DATE_FROM_REPORT"]
    assert (three["NTA_CODE"], three["COUNCIL_DISTRICT"]) == ("BB0101", 2)
    assert three["COMPLETED"] is False
    assert rows["5"]["NTA_CODE"] is None and rows["5"]["PRECINCT"] == 14  # location withheld
    assert rows["6"]["CRIME_TYPE_CLEAN"] == "Other Offense" and rows["6"]["BOROUGH"] is None


def test_silver_arrests_quality_and_gold(spark, collections, fake_storage):
    from nyc_crime_scripts.gold.build_gold import daily_area_counts
    from nyc_crime_scripts.silver.build_silver import build_arrests, write
    from nyc_crime_scripts.silver.quality import run_checks

    write(build_arrests(spark, collections, "2006-01-01"), "silver.arrests")
    arrests = {r["ARREST_KEY"]: r.asDict() for r in spark.table("silver.arrests").collect()}
    assert arrests["a1"]["ARREST_DATE"] == date(2024, 3, 5)
    assert (arrests["a1"]["BOROUGH"], arrests["a1"]["LAW_CATEGORY"]) == ("Brooklyn", "Felony")

    results = run_checks(spark, "2006-01-01", min_rows=1)
    checks = {c["check"]: c for c in results["silver.complaints"]}
    assert checks["complaint_number_unique"]["ok"]
    assert checks["first_date_not_before"]["ok"]
    assert checks["neighborhood_assigned"]["value"] == 0.8  # 4 of 5 have a location
    assert not checks["neighborhood_assigned"]["ok"]
    assert fake_storage["quality/silver.complaints/latest.json"]["checks"]

    counts = daily_area_counts(spark.table("silver.complaints")).toPandas()
    by_area = counts.groupby(["area_type", "area_id"])["count"].sum().to_dict()
    assert by_area == {("precinct", "14"): 5, ("neighborhood", "AA0101"): 2,
                       ("neighborhood", "BB0101"): 2, ("council_district", "1"): 3,
                       ("council_district", "2"): 1}


def test_swap_sql_renames_and_rebuilds_views():
    from nyc_crime_scripts.load.load_postgres import create_table_sql, swap_sql

    stmts = swap_sql(["crime_incidents", "arrests"])
    assert stmts[0].startswith("DROP MATERIALIZED VIEW")
    assert "ALTER TABLE crime_incidents_new RENAME TO crime_incidents" in stmts
    assert "ALTER INDEX idx_ci_incident_date_new RENAME TO idx_ci_incident_date" in stmts
    assert sum(s.startswith("CREATE MATERIALIZED VIEW") for s in stmts) == 2
    assert sum("CREATE UNIQUE INDEX" in s for s in stmts) == 2
    assert '"INCIDENT_DATE" timestamp' in create_table_sql("x", [("INCIDENT_DATE", "timestamp")])
