"""Fixed, parameterised forecast queries (no LLM-written SQL).

Two sources:
- `nyc_crime.predictions`: total daily complaints per area (LightGBM, backend/ml). geography_type
  is 'precinct' | 'council_district' | 'neighborhood', geography_id the area id as text.
  Rows on or before the latest data date are backtests (predicted vs actual is possible); the
  days between the latest data and today are forecast too (the NYPD publishes quarterly).
- `nyc_crime_analytics.studio_area_snapshot`: per crime type per area with a likely range
  (LightGBM quantiles, airflow gold_ml/studio.py). Batches overlap, so take the freshest row per
  (area, target_date, crime_type): DISTINCT ON ... ORDER BY process_date DESC.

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
        SELECT p.date, round(sum(p.predicted_count)::numeric, 1) AS predicted_crimes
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
               s.predicted_count, s.predicted_count_low, s.predicted_count_high
        FROM studio_area_snapshot s
        WHERE s.area_type = %(atype)s AND s.crime_type = ANY(%(types)s)
          AND s.target_date BETWEEN %(start)s AND %(end)s {where}
        ORDER BY s.area_id, s.target_date, s.crime_type, s.process_date DESC"""
    if single:
        sql = f"""
            SELECT target_date AS date, crime_type, round(predicted_count::numeric, 1) AS predicted,
                   round(predicted_count_low::numeric, 1) AS low,
                   round(predicted_count_high::numeric, 1) AS high
            FROM ({inner}) f ORDER BY date, crime_type"""
    else:  # borough / citywide: sum over neighborhoods (ranges are not additive -> omitted)
        sql = f"""
            SELECT target_date AS date, crime_type, round(sum(predicted_count)::numeric, 1) AS predicted
            FROM ({inner}) f GROUP BY target_date, crime_type ORDER BY date, crime_type"""
    async with connection(settings().pg_analytics_db) as conn:
        cols, rows, truncated = await fetch(conn, sql, {"atype": area_type, "types": types,
                                                        "start": start, "end": end, **params})
    for r in rows:
        r["crime_type"] = display_crime_type(r["crime_type"])
    return cols, rows, truncated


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
