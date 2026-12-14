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

from nyc_crime_rag.config import settings
from nyc_crime_rag.knowledge.lookup import BOROUGH_NTA_PREFIX
from nyc_crime_rag.tools.postgres import connection, fetch

# graph crime categories -> studio rollup rows
STUDIO_ROLLUPS = {"Violent": "violent_count", "Property": "property_count",
                  "Drug": "drug_count", "Weapons": "weapon_count"}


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
        return await fetch(conn, sql, {"atype": area_type, "types": types, "start": start,
                                       "end": end, **params})


async def forecast_coverage():
    """Date range the forecasts currently cover (for clamping and telling the user)."""
    async with connection() as conn:
        _, rows, _ = await fetch(conn, "SELECT min(date) AS first, max(date) AS last "
                                       "FROM predictions WHERE geography_type = 'neighborhood'")
    r = rows[0]
    return dt.date.fromisoformat(r["first"]), dt.date.fromisoformat(r["last"])
