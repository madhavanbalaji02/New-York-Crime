"""Buildings, landmarks and addresses -> a point, its areas, and the crime reported around it.

Area names ("Harlem", "75th precinct") are resolved from the graph (knowledge/lookup.py). A
building or address ("One World Trade Center", "350 5th Ave") is not an area, so it goes to
NYC's GeoSearch geocoder, which knows every address and many named buildings, through the
backend's /api/place endpoints: the backend already proxies GeoSearch and places a point in
its neighborhood, precinct and council district from the boundary files the map uses (the
database holds no boundary shapes).

Crime "around" a point means complaints within RADIUS_M metres over the latest YEARS years
of data, counted by hour. NYPD records an unknown time as exactly midnight, so complaints
timed 00:00:00 are left out of hour-of-day counts.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re

import httpx

from nyc_crime_rag.config import settings
from nyc_crime_rag.knowledge.lookup import _match
from nyc_crime_rag.tools import postgres

log = logging.getLogger(__name__)

RADIUS_M = 300
MAX_EXTRA_WORDS = 2
YEARS = 3
NYC_BOUNDS = (40.47, -74.27, 40.93, -73.68)  # lat/lon box around the five boroughs
_M_PER_DEG_LAT = 111_320

# Hours of the given weekday (Postgres DOW, 0 = Sunday) and of all days, within the radius.
# Bounding box first (cheap), then the exact great-circle distance.
HOURLY_SQL = """
SELECT EXTRACT(HOUR FROM c."INCIDENT_DATE")::int AS hour,
       count(*) FILTER (WHERE EXTRACT(DOW FROM c."INCIDENT_DATE") = %(dow)s) AS crimes_on_{day},
       count(*) AS crimes_all_days
FROM crime_incidents c
WHERE c."INCIDENT_DATE" >= %(start)s AND c."INCIDENT_DATE" < %(end)s
  AND c."INCIDENT_DATE"::time <> '00:00'
  AND c."LATITUDE" BETWEEN %(lat_lo)s AND %(lat_hi)s
  AND c."LONGITUDE" BETWEEN %(lon_lo)s AND %(lon_hi)s
  AND 6371000 * 2 * asin(sqrt(power(sin(radians(c."LATITUDE" - %(lat)s) / 2), 2)
      + cos(radians(%(lat)s)) * cos(radians(c."LATITUDE"))
      * power(sin(radians(c."LONGITUDE" - %(lon)s) / 2), 2))) <= %(radius)s
GROUP BY 1 ORDER BY 1"""

TYPES_SQL = """
SELECT c."CRIME_TYPE_CLEAN" AS crime_type, count(*) AS crimes
FROM crime_incidents c
WHERE c."INCIDENT_DATE" >= %(start)s AND c."INCIDENT_DATE" < %(end)s
  AND c."LATITUDE" BETWEEN %(lat_lo)s AND %(lat_hi)s
  AND c."LONGITUDE" BETWEEN %(lon_lo)s AND %(lon_hi)s
  AND 6371000 * 2 * asin(sqrt(power(sin(radians(c."LATITUDE" - %(lat)s) / 2), 2)
      + cos(radians(%(lat)s)) * cos(radians(c."LATITUDE"))
      * power(sin(radians(c."LONGITUDE" - %(lon)s) / 2), 2))) <= %(radius)s
GROUP BY 1 ORDER BY 2 DESC LIMIT 5"""

# Same counts for a whole area, when only an area name (no point) is known. {col} comes from
# AREA_COLUMN (fixed names), never from the question.
AREA_COLUMN = {"neighborhood": '"NTA_CODE"', "precinct": '"PRECINCT"',
               "council_district": '"COUNCIL_DISTRICT"', "borough": '"BOROUGH"'}
HOURLY_AREA_SQL = """
SELECT EXTRACT(HOUR FROM c."INCIDENT_DATE")::int AS hour,
       count(*) FILTER (WHERE EXTRACT(DOW FROM c."INCIDENT_DATE") = %(dow)s) AS crimes_on_{day},
       count(*) AS crimes_all_days
FROM crime_incidents c
WHERE c.{col} = %(area)s
  AND c."INCIDENT_DATE" >= %(start)s AND c."INCIDENT_DATE" < %(end)s
  AND c."INCIDENT_DATE"::time <> '00:00'
GROUP BY 1 ORDER BY 1"""

TYPES_AREA_SQL = """
SELECT c."CRIME_TYPE_CLEAN" AS crime_type, count(*) AS crimes
FROM crime_incidents c
WHERE c.{col} = %(area)s
  AND c."INCIDENT_DATE" >= %(start)s AND c."INCIDENT_DATE" < %(end)s
GROUP BY 1 ORDER BY 2 DESC LIMIT 5"""


class PlaceServiceUnavailable(Exception):
    pass


def in_nyc(lat: float, lon: float) -> bool:
    s, w, n, e = NYC_BOUNDS
    return s <= lat <= n and w <= lon <= e


async def _get(path: str, params: dict):
    try:
        async with httpx.AsyncClient(base_url=settings().backend_url, timeout=10) as client:
            r = await client.get(path, params=params)
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError as exc:
        # Never the exception text: it holds the URL, whose query is an address or a point.
        status = getattr(getattr(exc, "response", None), "status_code", None)
        log.warning("place lookup %s failed: %s%s", path, type(exc).__name__,
                    f" (HTTP {status})" if status else "")
        raise PlaceServiceUnavailable(str(exc)) from exc


async def geocode(text: str) -> dict | None:
    """The best GeoSearch match inside NYC: {"label", "lat", "lon", "borough"}, or None."""
    if len(text.strip()) < 3:
        return None
    for c in await _get("/api/place/search", {"q": text.strip()[:200]}):
        if in_nyc(c["lat"], c["lon"]) and plausible(text, c["label"]):
            return c
    return None


async def locate(lat: float, lon: float) -> dict:
    """The backend's profile of a point: neighborhood / precinct / council district, the
    neighborhood's forecast for the coming week, data_through, ..."""
    return await _get("/api/place/profile", {"lat": lat, "lon": lon})


_STOP = {"the", "a", "an", "of", "at", "in", "nyc", "new", "york", "ny", "manhattan", "brooklyn",
         "queens", "bronx", "staten", "island", "building", "bldg", "tower", "near"}
_ABBREV = {"st": "street", "ave": "avenue", "av": "avenue", "blvd": "boulevard",
           "pl": "place", "rd": "road", "dr": "drive", "pkwy": "parkway", "sq": "square",
           "ctr": "center", "centre": "center", "one": "1", "two": "2", "three": "3",
           "e": "east", "w": "west", "n": "north", "s": "south"}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    out = set()
    for w in words:
        w = re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", w)  # 5th -> 5
        w = _ABBREV.get(w, w)
        if w not in _STOP:
            out.add(w)
    return out


def plausible(typed: str, label: str) -> bool:
    """GeoSearch returns its best guess for anything ("Harlem" -> Harlem Prep Middle School),
    so a match is used only if every word the user typed is in the matched name (before the
    city) and the name adds at most MAX_EXTRA_WORDS ("One Trade Center" -> "One World Trade
    Center" adds one)."""
    want, got = _tokens(typed), _tokens(label.split(",")[0])
    return bool(want) and want <= got and len(got - want) <= MAX_EXTRA_WORDS


def neighborhood_match(profile: dict) -> dict | None:
    """The point's neighborhood as a resolved-place match (same shape as lookup.resolve)."""
    n = profile.get("neighborhood")
    return _match("Neighborhood", n["id"], n["name"], 1.0) if n else None


def window(data_through: dt.date, years: int = YEARS) -> tuple[dt.date, dt.date]:
    """The latest `years` whole years of data, ending the day after data_through."""
    end = data_through + dt.timedelta(days=1)
    try:
        start = end.replace(year=end.year - years)
    except ValueError:  # Feb 29
        start = end.replace(year=end.year - years, day=28)
    return start, end


def params_for(lat: float, lon: float, day: dt.date, start: dt.date, end: dt.date,
               radius: float = RADIUS_M) -> dict:
    dlat = radius / _M_PER_DEG_LAT
    dlon = radius / (_M_PER_DEG_LAT * max(0.1, math.cos(math.radians(lat))))
    return {"lat": lat, "lon": lon, "radius": radius, "dow": day.isoweekday() % 7,
            "start": start, "end": end, "lat_lo": lat - dlat, "lat_hi": lat + dlat,
            "lon_lo": lon - dlon, "lon_hi": lon + dlon}


def day_column(day: dt.date) -> str:
    return day.strftime("%A").lower() + "s"  # "tuesdays"


def shown_query(sql: str, params: dict) -> str:
    """The query as run, with its values filled in, for the "Data & query" panel."""
    text = sql
    for k, v in sorted(params.items(), key=lambda kv: -len(kv[0])):
        val = f"'{v}'" if isinstance(v, str | dt.date) else (
            f"{v:.6f}" if isinstance(v, float) else str(v))
        text = text.replace(f"%({k})s", val)
    return text.strip()


async def crime_by_hour(day: dt.date, start: dt.date, end: dt.date, *, lat: float | None = None,
                        lon: float | None = None, area: dict | None = None):
    """(columns, rows, top types, query text) around a point, or across one resolved area."""
    col = day_column(day)
    if lat is not None and lon is not None:
        params = params_for(lat, lon, day, start, end)
        hourly, types = HOURLY_SQL.format(day=col), TYPES_SQL
    else:
        area_col = AREA_COLUMN[area["area_type"]]
        value = int(area["id"]) if area["area_type"] in ("precinct", "council_district") \
            else str(area["id"])
        params = {"area": value, "dow": day.isoweekday() % 7, "start": start, "end": end}
        hourly = HOURLY_AREA_SQL.format(day=col, col=area_col)
        types = TYPES_AREA_SQL.format(col=area_col)
    async with postgres.connection() as conn:
        columns, rows, _ = await postgres.fetch(conn, hourly, params, max_rows=24)
        _, top, _ = await postgres.fetch(conn, types, params, max_rows=5)
    # Every hour appears, zero included, so "quietest hour" can be an hour with no reports.
    got = {r["hour"]: r for r in rows}
    rows = [got.get(h, {"hour": h, f"crimes_on_{col}": 0, "crimes_all_days": 0})
            for h in range(24)]
    columns = columns or ["hour", f"crimes_on_{col}", "crimes_all_days"]
    return columns, rows, top, shown_query(hourly, params)
