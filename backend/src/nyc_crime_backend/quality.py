"""Data-quality checks on what the pipeline loaded, run before each forecast.

Each check returns pass, warn or fail with the number behind it and one sentence a person can
act on. A fail means the load itself looks broken (rows lost, duplicates, dates in the future):
the command exits 1, so the predict DAG stops instead of forecasting from bad data. A warn is
something true about the data that readers should know (the newest week is short because
late reports haven't arrived yet); it is stored and shown on the Architecture page.

Results go to data_quality_checks, one row per check per run, kept as history so the row-count
check can compare with the previous run.

Run: python -m nyc_crime_backend.quality
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import text
from sqlalchemy.engine import Connection

log = logging.getLogger(__name__)

FRESH_WARN_DAYS, FRESH_FAIL_DAYS = 120, 200  # NYPD publishes quarterly
TAIL_WARN_RATIO = 0.9
ROW_DROP_FAIL = 0.02
DUP_FAIL_SHARE = 0.005
COVERAGE_WARN = 0.99
ARRESTS_LAG_WARN_DAYS, SHOOTINGS_LAG_WARN_DAYS = 45, 120
FORECAST_DAYS = 7

# "The latest N days of data" (the data ends months before today).
LAST_DAY = '(SELECT max("INCIDENT_DATE") FROM crime_incidents)'
LATEST_YEAR = f"\"INCIDENT_DATE\" > {LAST_DAY} - interval '365 days'"
LATEST_QUARTER = f"\"INCIDENT_DATE\" > {LAST_DAY} - interval '90 days'"


@dataclass
class Check:
    name: str
    label: str
    status: str  # pass | warn | fail
    value: float | None
    detail: str


def _one(conn: Connection, sql: str, **params):
    return conn.execute(text(sql), params).one()


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def rows_loaded(conn: Connection, today: date) -> Check:
    (n,) = _one(conn, "SELECT count(*) FROM crime_incidents")
    prev = conn.execute(
        text(
            "SELECT value FROM data_quality_checks WHERE name = 'rows_loaded' "
            "ORDER BY run_at DESC LIMIT 1"
        )
    ).scalar()
    label = "Complaint rows loaded"
    if n == 0:
        return Check("rows_loaded", label, "fail", 0, "crime_incidents is empty.")
    if prev and n < prev * (1 - ROW_DROP_FAIL):
        return Check(
            "rows_loaded",
            label,
            "fail",
            n,
            f"{n:,} rows, down from {int(prev):,} at the last check: part of the load is missing.",
        )
    since = f" ({n - int(prev):+,} since the last check)" if prev else ""
    return Check("rows_loaded", label, "pass", n, f"{n:,} rows{since}.")


def freshness(conn: Connection, today: date) -> Check:
    (last,) = _one(conn, 'SELECT max("INCIDENT_DATE")::date FROM crime_incidents')
    age = (today - last).days
    status = "fail" if age > FRESH_FAIL_DAYS else "warn" if age > FRESH_WARN_DAYS else "pass"
    return Check(
        "freshness",
        "Newest data",
        status,
        age,
        f"Complaints through {last:%b %-d, %Y}, {age} days ago. NYPD publishes quarterly, so up "
        f"to {FRESH_WARN_DAYS} days is normal.",
    )


def recent_tail(conn: Connection, today: date) -> Check:
    """The newest week against the four before it: late-filed reports arrive with later
    releases, so the newest days usually come in short."""
    last_week, prior = _one(
        conn,
        """
        WITH bounds AS (SELECT max("INCIDENT_DATE")::date + 1 AS e FROM crime_incidents)
        SELECT
          count(*) FILTER (WHERE "INCIDENT_DATE" >= e - 7),
          count(*) FILTER (WHERE "INCIDENT_DATE" < e - 7) / 4.0
        FROM crime_incidents, bounds
        WHERE "INCIDENT_DATE" >= e - 35
        """,
    )
    ratio = float(last_week) / float(prior) if prior else 0.0
    status = "warn" if ratio < TAIL_WARN_RATIO else "pass"
    detail = (
        f"The newest 7 days have {last_week:,} complaints, {_pct(ratio)} of the weekly average "
        "in the 4 weeks before."
    )
    if status == "warn":
        detail += (
            " Reports filed late arrive in later releases, so the newest days are undercounted;"
            " read the last week of trends with that in mind."
        )
    return Check("recent_tail", "Newest week complete", status, ratio, detail)


def duplicates(conn: Connection, today: date) -> Check:
    n, dups = _one(
        conn,
        'SELECT count(*), count(*) - count(DISTINCT "CMPLNT_NUM") FROM crime_incidents '
        f"WHERE {LATEST_YEAR}",
    )
    share = dups / n if n else 0.0
    status = "fail" if share > DUP_FAIL_SHARE else "warn" if dups else "pass"
    return Check(
        "duplicates",
        "Duplicate complaints",
        status,
        dups,
        f"{dups:,} repeated complaint numbers among {n:,} complaints in the latest year.",
    )


def coverage(conn: Connection, today: date) -> Check:
    row = _one(
        conn,
        f"""
        SELECT count(*), count("PRECINCT"), count("NTA_CODE"), count("COUNCIL_DISTRICT"),
               count("CRIME_TYPE_CLEAN")
        FROM crime_incidents WHERE {LATEST_YEAR}
        """,
    )
    n = row[0] or 1
    shares = dict(
        zip(
            ("precinct", "neighborhood", "council district", "crime type"),
            [c / n for c in row[1:]],
            strict=True,
        )
    )
    worst_name, worst = min(shares.items(), key=lambda kv: kv[1])
    status = "warn" if worst < COVERAGE_WARN else "pass"
    return Check(
        "coverage",
        "Complaints placed and classified",
        status,
        worst,
        "Latest year: "
        + ", ".join(f"{k} {_pct(v)}" for k, v in shares.items())
        + (f". Lowest is {worst_name}." if status == "warn" else "."),
    )


def future_dates(conn: Connection, today: date) -> Check:
    (n,) = _one(
        conn,
        'SELECT count(*) FROM crime_incidents WHERE "INCIDENT_DATE" >= :t',
        t=today + timedelta(days=1),
    )
    return Check(
        "future_dates",
        "No dates in the future",
        "fail" if n else "pass",
        n,
        f"{n:,} complaints dated after today." if n else "None.",
    )


def lookups(conn: Connection, today: date) -> Check:
    missing_p, missing_n = _one(
        conn,
        f"""
        WITH recent AS (
          SELECT DISTINCT "PRECINCT" p, "NTA_CODE" nta FROM crime_incidents WHERE {LATEST_QUARTER})
        SELECT
          (SELECT count(DISTINCT p) FROM recent WHERE p IS NOT NULL
             AND p NOT IN (SELECT precinct_id FROM precinct_names)),
          (SELECT count(DISTINCT nta) FROM recent WHERE nta IS NOT NULL
             AND nta NOT IN (SELECT nta_code FROM neighborhood_names))
        """,
    )
    status = "warn" if missing_p or missing_n else "pass"
    return Check(
        "lookups",
        "Every area has a name",
        status,
        missing_p + missing_n,
        f"{missing_p} precincts and {missing_n} neighborhoods in recent data have no name "
        "or boundary" + ("; they show up as ids." if status == "warn" else "."),
    )


def companion_freshness(conn: Connection, today: date) -> Check:
    complaints, arrests, shootings = _one(
        conn,
        """
        SELECT (SELECT max("INCIDENT_DATE")::date FROM crime_incidents),
               (SELECT max("ARREST_DATE") FROM arrests),
               (SELECT max(occur_date) FROM shooting_incidents)
        """,
    )
    lags = {
        "arrests": (complaints - arrests).days if arrests else None,
        "shootings": (complaints - shootings).days if shootings else None,
    }
    late = [
        f"{k} {v} days behind"
        for k, v, limit in (
            ("arrests", lags["arrests"], ARRESTS_LAG_WARN_DAYS),
            ("shootings", lags["shootings"], SHOOTINGS_LAG_WARN_DAYS),
        )
        if v is None or v > limit
    ]
    return Check(
        "companions",
        "Arrests and shootings up to date",
        "warn" if late else "pass",
        max((v for v in lags.values() if v is not None), default=None),
        (
            ("Behind the complaints: " + ", ".join(late) + ".")
            if late
            else f"Arrests through {arrests:%b %-d}, shootings through {shootings:%b %-d}."
        ),
    )


def forecast_ready(conn: Connection, today: date) -> Check:
    rows = conn.execute(
        text(
            "SELECT geography_type, count(DISTINCT date) FROM predictions "
            "WHERE date > :t AND date <= :e GROUP BY 1"
        ),
        {"t": today, "e": today + timedelta(days=FORECAST_DAYS)},
    ).all()
    days = dict(rows)
    short = [
        g
        for g in ("precinct", "council_district", "neighborhood")
        if days.get(g, 0) < FORECAST_DAYS
    ]
    return Check(
        "forecast",
        "Forecast covers the next week",
        "warn" if short else "pass",
        min(days.values(), default=0),
        (
            f"Missing days for: {', '.join(short)} (the predict step fills them next)."
            if short
            else f"All three area types have the next {FORECAST_DAYS} days."
        ),
    )


COMPSTAT_WARN_DAYS = 14


def compstat_fresh(conn: Connection, today: date) -> Check:
    """NYPD's weekly CompStat numbers (the newest figures on the site) keep arriving."""
    label = "Weekly NYPD numbers arriving"
    if conn.execute(text("SELECT to_regclass('compstat_weekly')")).scalar() is None:
        return Check("compstat", label, "warn", None, "Not loaded yet: run the CompStat DAG.")
    (last,) = _one(conn, "SELECT max(week_end) FROM compstat_weekly WHERE area_type = 'city'")
    if last is None:
        return Check("compstat", label, "warn", None, "Not loaded yet: run the CompStat DAG.")
    age = (today - last).days
    status = "warn" if age > COMPSTAT_WARN_DAYS else "pass"
    return Check(
        "compstat",
        label,
        status,
        age,
        f"CompStat week ending {last:%b %-d, %Y}, {age} days ago"
        + (". NYPD publishes weekly: check the CompStat DAG." if status == "warn" else "."),
    )


CHECKS: list[Callable[[Connection, date], Check]] = [
    rows_loaded,
    freshness,
    recent_tail,
    duplicates,
    coverage,
    future_dates,
    lookups,
    companion_freshness,
    compstat_fresh,
    forecast_ready,
]


def run_checks(conn: Connection, today: date) -> list[Check]:
    results = []
    for check in CHECKS:
        try:
            results.append(check(conn, today))
        except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
            log.exception("check %s errored", check.__name__)
            results.append(
                Check(check.__name__, check.__name__, "fail", None, f"Check errored: {exc}")
            )
    return results


def save(conn: Connection, results: list[Check], run_at: datetime) -> None:
    conn.execute(
        text(
            "INSERT INTO data_quality_checks (run_at, name, label, status, value, detail) "
            "VALUES (:run_at, :name, :label, :status, :value, :detail)"
        ),
        [{"run_at": run_at, **r.__dict__} for r in results],
    )


def main() -> None:
    from nyc_crime_backend.db.session import engine

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_at = datetime.now(UTC)
    with engine.begin() as conn:
        results = run_checks(conn, run_at.date())
        save(conn, results, run_at)
    for r in results:
        log.info("%-5s %-34s %s", r.status.upper(), r.label, r.detail)
    if any(r.status == "fail" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
