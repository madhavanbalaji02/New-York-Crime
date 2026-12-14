"""Load silver into Postgres (database nyc_crime), the serving store for the API and the chat
assistant's SQL agent.

    crime_incidents          one row per complaint (from silver.complaints)
    arrests                  one row per arrest (from silver.arrests)
    precinct_names, council_district_names, neighborhood_names, crime_types   lookups
                             (areas carry their 2020 Census population)
    temporal_crime_stats     materialized view: year x crime type x weekday x hour -> count
    arrest_stats             materialized view: year x crime type -> arrests

Swap, don't truncate: NYPD republishes whole files, so every load is a full reload. Spark writes
into crime_incidents_new (no indexes, so the bulk insert is fast), the indexes are built there,
and one transaction then drops the old table and views, renames the new table into place and
rebuilds the views. The API and the chat assistant only ever see a complete table; they wait
on the lock for the few seconds the swap takes.

The table is owned by this pipeline, not by the backend's Alembic migrations (which only own
`predictions`); see backend/src/nyc_crime_backend/models/existing.py.

    spark-submit nyc_crime_scripts/load/load_postgres.py
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# (column, Postgres type): the single definition of each table, in order.
CRIME_INCIDENTS = [
    ("CMPLNT_NUM", "text"),
    ("INCIDENT_DATE", "timestamp"),
    ("REPORT_DATE", "date"),
    ("DATE_FROM_REPORT", "boolean"),
    ("YEAR", "integer"),
    ("KY_CD", "integer"),
    ("CRIME_TYPE", "text"),
    ("CRIME_TYPE_CLEAN", "text"),
    ("CRIME_CATEGORY", "text"),
    ("DESCRIPTION", "text"),
    ("LAW_CATEGORY", "text"),
    ("COMPLETED", "boolean"),
    ("BOROUGH", "text"),
    ("PRECINCT", "integer"),
    ("NTA_CODE", "text"),
    ("COUNCIL_DISTRICT", "integer"),
    ("PREMISES", "text"),
    ("LOCATION_OF_OCCURRENCE", "text"),
    ("JURISDICTION", "text"),
    ("PARK_NAME", "text"),
    ("HOUSING_DEVELOPMENT", "text"),
    ("LATITUDE", "double precision"),
    ("LONGITUDE", "double precision"),
    ("SOURCE", "text"),
    ("PROCESS_DATE", "timestamptz"),
]
ARRESTS = [
    ("ARREST_KEY", "text"),
    ("ARREST_DATE", "date"),
    ("YEAR", "integer"),
    ("KY_CD", "integer"),
    ("CRIME_TYPE", "text"),
    ("CRIME_TYPE_CLEAN", "text"),
    ("CRIME_CATEGORY", "text"),
    ("DESCRIPTION", "text"),
    ("LAW_CODE", "text"),
    ("LAW_CATEGORY", "text"),
    ("BOROUGH", "text"),
    ("PRECINCT", "integer"),
    ("NTA_CODE", "text"),
    ("COUNCIL_DISTRICT", "integer"),
    ("AGE_GROUP", "text"),
    ("PERP_SEX", "text"),
    ("LATITUDE", "double precision"),
    ("LONGITUDE", "double precision"),
    ("SOURCE", "text"),
    ("PROCESS_DATE", "timestamptz"),
]
TABLES = {"crime_incidents": ("silver.complaints", CRIME_INCIDENTS),
          "arrests": ("silver.arrests", ARRESTS)}

# Chosen for the filters that actually occur: date ranges and max(date) (trend, stats, chat),
# year + crime type (analytics, the SQL agent's prompt), and area + date (map, trend, training,
# "crime in <area>" questions).
INDEXES = {
    "crime_incidents": {
        "idx_ci_incident_date": '("INCIDENT_DATE")',
        "idx_ci_year_crime_type": '("YEAR", "CRIME_TYPE_CLEAN")',
        "idx_ci_crime_type_clean": '("CRIME_TYPE_CLEAN")',
        "idx_ci_precinct_date": '("PRECINCT", "INCIDENT_DATE")',
        "idx_ci_nta_date": '("NTA_CODE", "INCIDENT_DATE")',
        "idx_ci_council_date": '("COUNCIL_DISTRICT", "INCIDENT_DATE")',
        "idx_ci_borough_date": '("BOROUGH", "INCIDENT_DATE")',
    },
    "arrests": {
        "idx_ar_arrest_date": '("ARREST_DATE")',
        "idx_ar_year_crime_type": '("YEAR", "CRIME_TYPE_CLEAN")',
        "idx_ar_precinct_date": '("PRECINCT", "ARREST_DATE")',
    },
}

VIEWS_SQL = """
-- Aggregate cube behind the Analytics page's heatmap: a few hundred thousand rows instead of
-- ten million, so filter changes answer in milliseconds.
CREATE MATERIALIZED VIEW temporal_crime_stats AS
SELECT "YEAR"                                  AS year,
       "CRIME_TYPE_CLEAN"                      AS crime_type,
       EXTRACT(DOW  FROM "INCIDENT_DATE")::int AS day_of_week,  -- 0=Sunday .. 6=Saturday
       EXTRACT(HOUR FROM "INCIDENT_DATE")::int AS hour,         -- 0-23
       COUNT(*)::int                           AS incident_count
FROM crime_incidents
GROUP BY 1, 2, 3, 4;
CREATE UNIQUE INDEX temporal_crime_stats_grain_uidx
    ON temporal_crime_stats (year, crime_type, day_of_week, hour);

-- Arrests per year and crime type. NYPD complaints carry no arrest flag (unlike Chicago's
-- records), so the Analytics page compares this with complaint counts per type instead.
CREATE MATERIALIZED VIEW arrest_stats AS
SELECT "YEAR" AS year, "CRIME_TYPE_CLEAN" AS crime_type, COUNT(*)::int AS arrests
FROM arrests
GROUP BY 1, 2;
CREATE UNIQUE INDEX arrest_stats_grain_uidx ON arrest_stats (year, crime_type);
"""

LOOKUPS_SQL = """
CREATE TABLE IF NOT EXISTS precinct_names (
    precinct_id integer PRIMARY KEY, precinct_name text NOT NULL, borough text);
CREATE TABLE IF NOT EXISTS council_district_names (
    council_district_id integer PRIMARY KEY, council_district_name text NOT NULL, borough text);
CREATE TABLE IF NOT EXISTS neighborhood_names (
    nta_code text PRIMARY KEY, nta_name text NOT NULL, borough text, nta_type text);
CREATE TABLE IF NOT EXISTS crime_types (
    ky_cd integer PRIMARY KEY, crime_type_clean text NOT NULL, crime_category text NOT NULL);
-- 2020 Census residents (nyc_crime_scripts/population.py). Added after the tables existed.
ALTER TABLE precinct_names ADD COLUMN IF NOT EXISTS population integer;
ALTER TABLE council_district_names ADD COLUMN IF NOT EXISTS population integer;
ALTER TABLE neighborhood_names ADD COLUMN IF NOT EXISTS population integer;
"""


def create_table_sql(name: str, columns: list[tuple[str, str]]) -> str:
    cols = ",\n    ".join(f'"{c}" {t}' for c, t in columns)
    return f"DROP TABLE IF EXISTS {name};\nCREATE TABLE {name} (\n    {cols}\n);"


def swap_sql(tables: list[str]) -> list[str]:
    """Statements run in ONE transaction to put the *_new tables in place."""
    stmts = ["DROP MATERIALIZED VIEW IF EXISTS temporal_crime_stats",
             "DROP MATERIALIZED VIEW IF EXISTS arrest_stats"]
    for t in tables:
        stmts += [f"DROP TABLE IF EXISTS {t}", f"ALTER TABLE {t}_new RENAME TO {t}"]
        stmts += [f"ALTER INDEX {idx}_new RENAME TO {idx}" for idx in INDEXES[t]]
    for chunk in VIEWS_SQL.split(";"):
        sql = "\n".join(line for line in chunk.splitlines()
                        if line.strip() and not line.strip().startswith("--"))
        if sql:
            stmts.append(sql)
    return stmts


def load_lookups(conn, collections: dict) -> None:
    from nyc_crime_scripts.boundaries import area_rows
    from nyc_crime_scripts.taxonomy import crime_type_rows

    rows = area_rows(collections)
    with conn.cursor() as cur:
        cur.execute(LOOKUPS_SQL)
        cur.execute("TRUNCATE precinct_names, council_district_names, neighborhood_names, "
                    "crime_types")
        cur.executemany(
            "INSERT INTO precinct_names (precinct_id, precinct_name, borough, population) "
            "VALUES (%s, %s, %s, %s)",
            [(int(r["area_id"]), r["name"], r["borough"], r.get("population"))
             for r in rows["precinct"]])
        cur.executemany(
            "INSERT INTO council_district_names (council_district_id, council_district_name, "
            "borough, population) VALUES (%s, %s, %s, %s)",
            [(int(r["area_id"]), r["name"], r["borough"], r.get("population"))
             for r in rows["council_district"]])
        cur.executemany(
            "INSERT INTO neighborhood_names (nta_code, nta_name, borough, nta_type, population) "
            "VALUES (%s, %s, %s, %s, %s)",
            [(r["area_id"], r["name"], r["borough"], r.get("nta_type"), r.get("population"))
             for r in rows["neighborhood"]])
        cur.executemany(
            "INSERT INTO crime_types VALUES (%(ky_cd)s, %(crime_type_clean)s, %(crime_category)s)",
            crime_type_rows())


def write_jdbc(df, table: str) -> None:
    from nyc_crime_scripts.config import settings

    s = settings()
    (df.repartition(8).write.format("jdbc")
     .option("url", s.jdbc_url() + "?reWriteBatchedInserts=true")
     .option("dbtable", table).option("user", s.pg_user).option("password", s.pg_password)
     .option("driver", "org.postgresql.Driver").option("batchsize", 10000)
     .mode("append").save())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import psycopg

    from nyc_crime_scripts.boundaries import load_boundaries
    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.lakehouse import spark_session

    s = settings()
    spark = spark_session("nyc_crime_load_postgres")
    with psycopg.connect(s.pg_conninfo(), autocommit=True) as conn:
        load_lookups(conn, load_boundaries(full=False))
        for table, (source, columns) in TABLES.items():
            conn.execute(create_table_sql(f"{table}_new", columns))
            df = spark.table(source).select(*[c for c, _ in columns])
            log.info("loading %s -> %s_new", source, table)
            write_jdbc(df, f"{table}_new")
            for idx, cols in INDEXES[table].items():
                conn.execute(f"DROP INDEX IF EXISTS {idx}_new")
                conn.execute(f"CREATE INDEX {idx}_new ON {table}_new {cols}")
            log.info("%s_new indexed", table)
    with psycopg.connect(s.pg_conninfo()) as conn, conn.transaction():
        for stmt in swap_sql(list(TABLES)):
            conn.execute(stmt)
    with psycopg.connect(s.pg_conninfo(), autocommit=True) as conn:
        for table in (*TABLES, "temporal_crime_stats", "arrest_stats"):
            conn.execute(f"ANALYZE {table}")
    log.info("Postgres load complete")
    spark.stop()


if __name__ == "__main__":
    main()
