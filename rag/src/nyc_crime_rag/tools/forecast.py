"""Fixed, parameterised forecast queries (no LLM-written SQL).

Two sources:
- `nyc_crime.predictions`: total daily complaints per area (LightGBM, backend/ml). geography_type
  is 'precinct' | 'council_district' | 'neighborhood', geography_id the area id as text.
  Rows on or before the latest data date are backtests (predicted vs actual is possible); the
  days between the latest data and today are forecast too (the NYPD publishes quarterly).
- `nyc_crime_analytics.studio_area_snapshot`: per crime type per area with a likely range
  (LightGBM quantiles, airflow gold_ml/studio.py). Batches overlap, so take the freshest row per
  (area, target_date, crime_type): DISTINCT ON ... ORDER BY process_date DESC.

Each forecast query also returns hidden full-precision columns (`predicted_exact`, and for one
area the batch's `issued_cutoff`): the agent strips them from the table shown and uses them for
arithmetic (quant.py) and for matching the forecast ledger. The displayed columns keep their
rounding.

Citywide and borough figures sum the neighborhood rows: every located complaint is in exactly
one neighborhood, and 2020 NTA codes start with the borough's code (BK0101 is in Brooklyn).
"""

from __future__ import annotations

import datetime as dt
import time

from nyc_crime_rag.config import settings
from nyc_crime_rag.forecast_slots import Coverage
from nyc_crime_rag.knowledge.lookup import BOROUGH_NTA_PREFIX
from nyc_crime_rag.tools.postgres import connection, fetch

# graph crime categories -> studio rollup rows
STUDIO_ROLLUPS = {"Violent": "violent_count", "Property": "property_count",
                  "Drug": "drug_count", "Weapons": "weapon_count"}


STUDIO_TOTAL = "total_count"
_STUDIO_NAMES = {v: k for k, v in STUDIO_ROLLUPS.items()}


def display_crime_type(code: str) -> str:
    """Studio rollup row -> the catalog name the user and the evidence use ("violent_count" ->
    "Violent"): an answer claiming "Violent" must match the row it quotes."""
    if code == STUDIO_TOTAL:
        return "All reported complaints"
    return _STUDIO_NAMES.get(code, code)


def studio_crime_type(name: str) -> str:
    """Graph category -> studio rollup row; crime type names are stored as in the graph."""
    return STUDIO_ROLLUPS.get(name, name)


def _scope(area: dict | None, id_col: str) -> tuple[str, str, dict]:
    """(area type to read, extra WHERE clause, params) for one area, a borough or the city."""
    if area and area["area_type"] != "borough":
        return area["area_type"], f"AND {id_col} = %(aid)s", {"aid": str(area["id"])}
    if area:  # borough: its neighborhoods
        return ("neighborhood", f"AND {id_col} LIKE %(prefix)s",
                {"prefix": BOROUGH_NTA_PREFIX[area["id"]] + "%"})
    return "neighborhood", "", {}


async def total_forecast(area: dict | None, start: dt.date, end: dt.date):
    """Daily predicted totals for one area, a borough, or citywide."""
    geo, where, params = _scope(area, "p.geography_id")
    sql = f"""
        SELECT p.date, round(sum(p.predicted_count)::numeric, 1) AS predicted_crimes,
               sum(p.predicted_count)::double precision AS predicted_exact
        FROM predictions p
        WHERE p.geography_type = %(geo)s AND p.date BETWEEN %(start)s AND %(end)s {where}
        GROUP BY p.date ORDER BY p.date"""
    async with connection() as conn:
        return await fetch(conn, sql, {"geo": geo, "start": start, "end": end, **params})


async def crime_type_forecast(area: dict | None, crime_types: list[str],
                              start: dt.date, end: dt.date):
    """Per-crime-type forecasts with a likely range (freshest batch per target date)."""
    types = [studio_crime_type(t) for t in crime_types] or ["total_count"]
    area_type, where, params = _scope(area, "s.area_id")
    single = bool(area) and area["area_type"] != "borough"
    inner = f"""
        SELECT DISTINCT ON (s.area_id, s.target_date, s.crime_type)
               s.area_id, s.area_name, s.target_date, s.crime_type,
               s.predicted_count, s.predicted_count_low, s.predicted_count_high, s.process_date
        FROM studio_area_snapshot s
        WHERE s.area_type = %(atype)s AND s.crime_type = ANY(%(types)s)
          AND s.target_date BETWEEN %(start)s AND %(end)s {where}
        ORDER BY s.area_id, s.target_date, s.crime_type, s.process_date DESC"""
    if single:
        sql = f"""
            SELECT target_date AS date, crime_type, round(predicted_count::numeric, 1) AS predicted,
                   round(predicted_count_low::numeric, 1) AS low,
                   round(predicted_count_high::numeric, 1) AS high,
                   predicted_count::double precision AS predicted_exact,
                   process_date AS issued_cutoff
            FROM ({inner}) f ORDER BY date, crime_type"""
    else:  # borough / citywide: sum over neighborhoods (ranges are not additive -> omitted)
        sql = f"""
            SELECT target_date AS date, crime_type, round(sum(predicted_count)::numeric, 1) AS predicted,
                   sum(predicted_count)::double precision AS predicted_exact
            FROM ({inner}) f GROUP BY target_date, crime_type ORDER BY date, crime_type"""
    async with connection(settings().pg_analytics_db) as conn:
        cols, rows, truncated = await fetch(conn, sql, {"atype": area_type, "types": types,
                                                        "start": start, "end": end, **params})
    for r in rows:
        r["crime_type"] = display_crime_type(r["crime_type"])
    return cols, rows, truncated


# Hidden columns: never shown, never sent to the answer model.
EXACT_COLUMNS = ("predicted_exact", "issued_cutoff")


def split_exact(columns: list[str], rows: list[dict]) -> tuple[list[str], list[dict], list[dict]]:
    """(display columns, display rows, per-row hidden values {"predicted": full precision,
    "cutoff": training cutoff}). The point column the hidden value belongs to is the one shown
    (predicted or predicted_crimes)."""
    point = next((c for c in ("predicted", "predicted_crimes") if c in columns), None)
    cols = [c for c in columns if c not in EXACT_COLUMNS]
    shown, exact = [], []
    for r in rows:
        shown.append({k: v for k, v in r.items() if k not in EXACT_COLUMNS})
        ex: dict = {}
        if point and r.get("predicted_exact") is not None:
            ex["predicted"] = float(r["predicted_exact"])
        if r.get("issued_cutoff") is not None:
            ex["cutoff"] = str(r["issued_cutoff"])[:10]
        exact.append(ex)
    return cols, shown, exact


async def lineage(area: dict, crime_type: str, dates: list[dt.date],
                  cutoffs: list[dt.date]) -> list[dict]:
    """Ledger rows (forecast_issued joined with forecast_model_run) for one area's issued
    forecasts on these target dates from these training cutoffs. Read-only, parameterised."""
    sql = """
        SELECT i.target_date, i.training_data_cutoff, i.forecast_created_at, i.horizon_days,
               i.predicted_mean, i.interval_level, m.model_run_id, m.model_name,
               m.model_version, m.code_commit
        FROM forecast_issued i
        JOIN forecast_model_run m ON m.model_run_id = i.model_run_id
        WHERE i.geography_type = %(atype)s AND i.geography_id = %(aid)s
          AND i.crime_target = %(target)s AND i.time_bucket = 'day'
          AND i.target_date = ANY(%(dates)s) AND i.training_data_cutoff = ANY(%(cutoffs)s)
        ORDER BY i.target_date"""
    async with connection(settings().pg_analytics_db) as conn:
        _, rows, _ = await fetch(conn, sql, {
            "atype": area["area_type"], "aid": str(area["id"]),
            "target": studio_crime_type(crime_type), "dates": list(dates),
            "cutoffs": list(cutoffs)})
    return rows


async def evaluations(area: dict, crime_type: str, horizon_bucket: str) -> list[dict]:
    """Stored finalized evaluations of the model (not the baselines) for the slices that could
    match one area and crime type, newest first. Read-only, parameterised."""
    sql = """
        SELECT e.crime_target, e.geography_id, e.horizon_bucket, e.n, e.mae, e.wape, e.bias,
               e.interval_coverage, e.interval_n, e.interval_level, e.period_start,
               e.period_end, e.evaluated_at, e.model_run_id, r.outcome_data_version,
               r.finalized_through, m.model_version
        FROM forecast_evaluation e
        JOIN forecast_evaluation_run r ON r.evaluation_run_id = e.evaluation_run_id
        JOIN forecast_model_run m ON m.model_run_id = e.model_run_id
        WHERE e.predictor = 'model' AND e.time_bucket = 'day'
          AND e.geography_type = %(atype)s
          AND ((e.crime_target = %(target)s AND e.geography_id IN (%(aid)s, 'all'))
               OR (e.crime_target = 'all_series' AND e.geography_id = %(aid)s))
          AND e.horizon_bucket IN ('all', %(bucket)s)
        ORDER BY e.evaluated_at DESC
        LIMIT 50"""
    async with connection(settings().pg_analytics_db) as conn:
        _, rows, _ = await fetch(conn, sql, {
            "atype": area["area_type"], "aid": str(area["id"]),
            "target": studio_crime_type(crime_type), "bucket": horizon_bucket})
    return rows


def coverage_area_type(area: dict | None) -> str:
    """The area type whose rows answer for an area (boroughs and the city sum neighborhoods)."""
    return area["area_type"] if area and area["area_type"] != "borough" else "neighborhood"


_cov_cache: dict[str, tuple[float, dict[str, Coverage]]] = {}
_COV_TTL = 300.0


def _iso(v) -> dt.date | None:
    if v is None:
        return None
    return v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v)[:10])


async def total_coverage() -> dict[str, Coverage]:
    """Dates the daily-total forecasts cover, per geography type (aggregates only)."""
    hit = _cov_cache.get("total")
    if hit and time.monotonic() - hit[0] < _COV_TTL:
        return hit[1]
    async with connection() as conn:
        _, rows, _ = await fetch(conn, "SELECT geography_type AS area_type, min(date) AS first, "
                                       "max(date) AS last FROM predictions GROUP BY 1")
    out = {r["area_type"]: Coverage(_iso(r["first"]), _iso(r["last"])) for r in rows}
    _cov_cache["total"] = (time.monotonic(), out)
    return out


async def type_coverage() -> dict[str, Coverage]:
    """Dates and targets the per-crime-type forecasts cover, per area type, with the latest
    data date a batch was trained on (aggregates only)."""
    hit = _cov_cache.get("by_type")
    if hit and time.monotonic() - hit[0] < _COV_TTL:
        return hit[1]
    async with connection(settings().pg_analytics_db) as conn:
        _, rows, _ = await fetch(conn, """
            SELECT area_type, min(target_date) AS first, max(target_date) AS last,
                   max(process_date) AS generated, array_agg(DISTINCT crime_type) AS targets
            FROM studio_area_snapshot GROUP BY area_type""")
    out = {r["area_type"]: Coverage(
        _iso(r["first"]), _iso(r["last"]), _iso(r["generated"]),
        frozenset(_STUDIO_NAMES.get(t, "total" if t == STUDIO_TOTAL else t)
                  for t in (r["targets"] or []))) for r in rows}
    _cov_cache["by_type"] = (time.monotonic(), out)
    return out


async def forecast_coverage():
    """Date range the daily-total forecasts cover (first, last); (None, None) when there are
    none."""
    async with connection() as conn:
        _, rows, _ = await fetch(conn, "SELECT min(date) AS first, max(date) AS last "
                                       "FROM predictions WHERE geography_type = 'neighborhood'")
    r = rows[0] if rows else {}
    return _iso(r.get("first")), _iso(r.get("last"))
