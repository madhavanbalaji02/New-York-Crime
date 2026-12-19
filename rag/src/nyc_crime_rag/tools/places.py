"""Buildings, landmarks and addresses -> a point, its areas, and the crime reported around it.

Area names ("Harlem", "75th precinct") are resolved from the graph (knowledge/lookup.py). A
building or address ("One World Trade Center", "350 5th Ave") is not an area, so it goes to
NYC's GeoSearch geocoder, which knows every address and many named buildings, through the
backend's /api/place endpoints: the backend already proxies GeoSearch and places a point in
its neighborhood, precinct and council district from the boundary files the map uses (the
database holds no boundary shapes).

A place's hourly pattern (safety.py) is counted for the whole area that contains it (its
neighborhood), never "around the building": the records are not specific to it. It covers the
latest YEARS years of data. The pipeline writes 00:00 when the source time is missing or
invalid, so complaints timed exactly 00:00 are counted separately (hour -1), never in an hour
and never silently dropped (safety.py, "Midnight").
"""

from __future__ import annotations

import datetime as dt
import logging
import re

import httpx

from nyc_crime_rag.config import settings
from nyc_crime_rag.knowledge.lookup import _match
from nyc_crime_rag.tools import postgres

log = logging.getLogger(__name__)

MAX_EXTRA_WORDS = 2
YEARS = 3
NYC_BOUNDS = (40.47, -74.27, 40.93, -73.68)  # lat/lon box around the five boroughs

# Reported complaints by hour of day in one area, over [start, end), on one weekday (Postgres
# DOW, 0 = Sunday) or on every day. Hour -1 = timed exactly 00:00 (see above). {col} comes from AREA_COLUMN (fixed names) and {dow} is one
# of two fixed strings: nothing from the question is spliced in.
AREA_COLUMN = {"neighborhood": '"NTA_CODE"', "precinct": '"PRECINCT"',
               "council_district": '"COUNCIL_DISTRICT"', "borough": '"BOROUGH"'}
PATTERN_SQL = """
SELECT CASE WHEN c."INCIDENT_DATE"::time = '00:00' THEN -1
            ELSE EXTRACT(HOUR FROM c."INCIDENT_DATE")::int END AS hour,
       count(*) AS reported_complaints
FROM crime_incidents c
WHERE c.{col} = %(area)s
  AND c."INCIDENT_DATE" >= %(start)s AND c."INCIDENT_DATE" < %(end)s{dow}
GROUP BY 1 ORDER BY 1"""
_DOW = '\n  AND EXTRACT(DOW FROM c."INCIDENT_DATE") = %(dow)s'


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


def shown_query(sql: str, params: dict) -> str:
    """The query as run, with its values filled in, for the "Data & query" panel."""
    text = sql
    for k, v in sorted(params.items(), key=lambda kv: -len(kv[0])):
        val = f"'{v}'" if isinstance(v, str | dt.date) else (
            f"{v:.6f}" if isinstance(v, float) else str(v))
        text = text.replace(f"%({k})s", val)
    return text.strip()


def pattern_query(area: dict, weekday: int | None, start: dt.date,
                  end: dt.date) -> tuple[str, dict]:
    """The hourly-pattern SQL and its parameters for one resolved area (weekday: 0 = Monday,
    None = every day)."""
    col = AREA_COLUMN[area["area_type"]]
    value = int(area["id"]) if area["area_type"] in ("precinct", "council_district") \
        else str(area["id"])
    params: dict = {"area": value, "start": start, "end": end}
    if weekday is not None:
        params["dow"] = (weekday + 1) % 7
    return PATTERN_SQL.format(col=col, dow=_DOW if weekday is not None else ""), params


async def hourly_counts(area: dict, weekday: int | None, start: dt.date,
                        end: dt.date) -> tuple[dict[int, int], int, str]:
    """({hour: reported complaints} in the area, every hour present, zero included; the
    complaints timed exactly 00:00; the query as run, for the "Data & query" panel)."""
    sql, params = pattern_query(area, weekday, start, end)
    async with postgres.connection() as conn:
        _, rows, _ = await postgres.fetch(conn, sql, params, max_rows=25)
    counts = {h: 0 for h in range(24)}
    midnight = 0
    for r in rows:
        if int(r["hour"]) == -1:
            midnight = int(r["reported_complaints"])
        else:
            counts[int(r["hour"])] = int(r["reported_complaints"])
    return counts, midnight, shown_query(sql, params)
