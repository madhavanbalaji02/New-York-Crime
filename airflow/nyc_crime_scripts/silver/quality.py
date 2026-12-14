"""Data-quality gate between silver and everything downstream (Spark).

Each expectation is a named check with a threshold, in the spirit of Great Expectations but
without its dependency footprint. All checks run; the report goes to MinIO
(quality/<table>/<timestamp>.json and quality/<table>/latest.json); any failed check fails the
task, so a broken republish never reaches Postgres, the models or the graph.

    spark-submit nyc_crime_scripts/silver/quality.py
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime

log = logging.getLogger(__name__)


def _share(df, condition) -> float:
    from pyspark.sql import functions as F

    total, hits = df.agg(F.count("*"), F.sum(F.when(condition, 1).otherwise(0))).first()
    return (hits or 0) / total if total else 0.0


def complaint_checks(df, first_date: str) -> list[dict]:
    from pyspark.sql import functions as F

    n = df.count()
    distinct = df.select("CMPLNT_NUM").distinct().count()
    lo, hi = df.agg(F.min("INCIDENT_DATE"), F.max("INCIDENT_DATE")).first()
    return [
        {"check": "row_count_at_least", "value": n, "threshold": 1_000_000, "ok": n >= 1_000_000},
        {"check": "complaint_number_unique", "value": n - distinct, "threshold": 0,
         "ok": n == distinct},
        {"check": "first_date_not_before", "value": str(lo), "threshold": first_date,
         "ok": lo is not None and lo.date() >= date.fromisoformat(first_date)},
        {"check": "last_date_not_in_future", "value": str(hi), "threshold": str(date.today()),
         "ok": hi is not None and hi.date() <= date.today()},
        _min_share(df, "precinct_assigned", F.col("PRECINCT").isNotNull(), 0.99),
        _min_share(df, "neighborhood_assigned", F.col("NTA_CODE").isNotNull(), 0.95),
        _min_share(df, "council_district_assigned", F.col("COUNCIL_DISTRICT").isNotNull(), 0.95),
        _min_share(df, "offense_key_known", F.col("CRIME_TYPE_CLEAN") != "Other Offense", 0.98),
        _min_share(df, "law_category_known", F.col("LAW_CATEGORY").isNotNull(), 0.99),
    ]


def arrest_checks(df) -> list[dict]:
    from pyspark.sql import functions as F

    n = df.count()
    distinct = df.select("ARREST_KEY").distinct().count()
    return [
        {"check": "row_count_at_least", "value": n, "threshold": 500_000, "ok": n >= 500_000},
        {"check": "arrest_key_unique", "value": n - distinct, "threshold": 0, "ok": n == distinct},
        _min_share(df, "precinct_assigned", F.col("PRECINCT").isNotNull(), 0.99),
        _min_share(df, "neighborhood_assigned", F.col("NTA_CODE").isNotNull(), 0.95),
    ]


def _min_share(df, name: str, condition, threshold: float) -> dict:
    share = _share(df, condition)
    return {"check": name, "value": round(share, 4), "threshold": threshold,
            "ok": share >= threshold}


def run_checks(spark, first_date: str, min_rows: int | None = None) -> dict:
    from nyc_crime_scripts import storage

    results = {"silver.complaints": complaint_checks(spark.table("silver.complaints"), first_date),
               "silver.arrests": arrest_checks(spark.table("silver.arrests"))}
    if min_rows is not None:  # small test fixtures
        for checks in results.values():
            for c in checks:
                if c["check"] == "row_count_at_least":
                    c["threshold"], c["ok"] = min_rows, c["value"] >= min_rows
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    for table, checks in results.items():
        for c in checks:
            log.info("%-18s %-28s %-8s value=%s threshold=%s", table, c["check"],
                     "ok" if c["ok"] else "FAILED", c["value"], c["threshold"])
        report = {"table": table, "run_at": stamp, "checks": checks}
        try:
            storage.put_json(f"quality/{table}/{stamp}.json", report)
            storage.put_json(f"quality/{table}/latest.json", report)
        except Exception:  # noqa: BLE001 - the report is a record, not the gate
            log.exception("could not store the quality report")
    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.lakehouse import spark_session

    spark = spark_session("nyc_crime_quality")
    results = run_checks(spark, settings().first_date)
    spark.stop()
    failed = [f"{t}:{c['check']}" for t, checks in results.items() for c in checks if not c["ok"]]
    if failed:
        raise SystemExit(f"data quality checks failed: {failed}")


if __name__ == "__main__":
    main()
