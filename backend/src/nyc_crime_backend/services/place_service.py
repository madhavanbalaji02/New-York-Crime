""" "My area": an address -> its precinct, neighborhood and council district, and a one-page
profile of the neighborhood.

Addresses are geocoded by NYC's GeoSearch (geosearch.planninglabs.nyc, the city's own free
geocoder, no key), proxied here so the browser talks to one origin. The point is then placed
with geo.find_feature over the boundary files the map already caches.

The profile compares the latest 12 months of data with the 12 before, and the neighborhood's
rate with its borough's and the city's, all per 100,000 residents (2020 Census, the same
rules as the map: map_service.rate_per_100k).
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.parse
import urllib.request
from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.models import Prediction
from nyc_crime_backend.models.existing import crime_incidents as ci
from nyc_crime_backend.models.existing import shooting_incidents as si
from nyc_crime_backend.models.existing import subway_station_stats as ss
from nyc_crime_backend.schemas.place import (
    AreaRef,
    DayForecast,
    MonthCount,
    NearestStation,
    PlaceCandidate,
    PlaceProfile,
    ScopeRate,
    TypeChange,
)
from nyc_crime_backend.services import boundary_service, geo
from nyc_crime_backend.services.map_service import _as_date, rate_per_100k

log = logging.getLogger(__name__)

GEOSEARCH = "https://geosearch.planninglabs.nyc/v2/autocomplete"
TOP_TYPES = 6
FORECAST_DAYS = 7
NYC_BOUNDS = (40.47, -74.27, 40.93, -73.68)  # lat/lon box around the five boroughs


class GeocoderUnavailable(Exception):
    pass


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nyc-crime-dashboard"})
    with urllib.request.urlopen(req, timeout=6) as resp:
        return json.load(resp)


async def search(text: str, limit: int = 6) -> list[PlaceCandidate]:
    url = f"{GEOSEARCH}?{urllib.parse.urlencode({'text': text, 'size': limit})}"
    try:
        body = await asyncio.to_thread(_fetch_json, url)
    except Exception as exc:
        log.warning("GeoSearch failed: %s", exc)
        raise GeocoderUnavailable from exc
    out = []
    for f in body.get("features", [])[:limit]:
        lon, lat = f["geometry"]["coordinates"][:2]
        p = f.get("properties", {})
        out.append(
            PlaceCandidate(label=p.get("label", ""), lat=lat, lon=lon, borough=p.get("borough"))
        )
    return out


def in_nyc(lat: float, lon: float) -> bool:
    s, w, n, e = NYC_BOUNDS
    return s <= lat <= n and w <= lon <= e


def _ref(feature: dict | None) -> AreaRef | None:
    p = geo.props(feature)
    if not p:
        return None
    return AreaRef(id=str(p["area_id"]), name=p.get("name") or "", population=p.get("population"))


async def _count(session: AsyncSession, *filters) -> int:
    return int((await session.execute(select(func.count()).where(*filters))).scalar() or 0)


async def get_profile(session: AsyncSession, lat: float, lon: float) -> PlaceProfile:
    nta_f = geo.find_feature(boundary_service.get_boundary_features("neighborhood"), lon, lat)
    pct_f = geo.find_feature(boundary_service.get_boundary_features("precinct"), lon, lat)
    cd_f = geo.find_feature(boundary_service.get_boundary_features("council_district"), lon, lat)
    nta, nta_p = _ref(nta_f), geo.props(nta_f)
    borough = nta_p.get("borough") or geo.props(pct_f).get("borough")

    last = _as_date((await session.execute(select(func.max(ci.c.INCIDENT_DATE)))).scalar())
    start, prev_start = last - timedelta(days=365), last - timedelta(days=730)
    in_window = (ci.c.INCIDENT_DATE > start, ci.c.INCIDENT_DATE < last + timedelta(days=1))

    # Rates: neighborhood, borough (its neighborhoods' populations) and city.
    neighborhoods = boundary_service.get_boundary_features("neighborhood")
    boro_pop = sum(
        geo.props(f).get("population") or 0
        for f in neighborhoods
        if geo.props(f).get("borough") == borough
    )
    city_pop = sum(geo.props(f).get("population") or 0 for f in neighborhoods)
    rates = []
    if nta:
        n = await _count(session, ci.c.NTA_CODE == nta.id, *in_window)
        rates.append(
            ScopeRate(
                scope=nta.name,
                complaints=n,
                population=nta.population,
                per_100k=rate_per_100k(n, nta.population, nta_p.get("nta_type")),
            )
        )
    if borough:
        n = await _count(session, ci.c.BOROUGH == borough, *in_window)
        rates.append(
            ScopeRate(
                scope=borough,
                complaints=n,
                population=boro_pop or None,
                per_100k=rate_per_100k(n, boro_pop),
            )
        )
    n = await _count(session, *in_window)
    rates.append(
        ScopeRate(
            scope="New York City",
            complaints=n,
            population=city_pop or None,
            per_100k=rate_per_100k(n, city_pop),
        )
    )

    top_types: list[TypeChange] = []
    monthly: list[MonthCount] = []
    forecast: list[DayForecast] = []
    shootings = None
    if nta:
        here = ci.c.NTA_CODE == nta.id
        current = {
            t: c
            for t, c in await session.execute(
                select(ci.c.CRIME_TYPE_CLEAN, func.count())
                .where(here, *in_window)
                .group_by(ci.c.CRIME_TYPE_CLEAN)
                .order_by(func.count().desc())
                .limit(TOP_TYPES)
            )
        }
        previous = {
            t: c
            for t, c in await session.execute(
                select(ci.c.CRIME_TYPE_CLEAN, func.count())
                .where(
                    here,
                    ci.c.CRIME_TYPE_CLEAN.in_(list(current)),
                    ci.c.INCIDENT_DATE > prev_start,
                    ci.c.INCIDENT_DATE < start + timedelta(days=1),
                )
                .group_by(ci.c.CRIME_TYPE_CLEAN)
            )
        }
        for t, c in current.items():
            p = previous.get(t, 0)
            top_types.append(
                TypeChange(
                    crime_type=t,
                    complaints=c,
                    previous=p,
                    change_pct=round(100 * (c - p) / p, 1) if p else None,
                )
            )

        month = (
            func.strftime("%Y-%m", ci.c.INCIDENT_DATE)  # the SQLite test database
            if session.bind.dialect.name == "sqlite"
            else func.to_char(ci.c.INCIDENT_DATE, "YYYY-MM")
        )
        # From the first whole month in the 24, so the chart doesn't open on a stub.
        first_month = (prev_start.replace(day=1) + timedelta(days=32)).replace(day=1)
        monthly = [
            MonthCount(month=m, complaints=c)
            for m, c in await session.execute(
                select(month, func.count())
                .where(here, ci.c.INCIDENT_DATE >= first_month, in_window[1])
                .group_by(month)
                .order_by(month)
            )
        ]

        today = date.today()
        forecast = [
            DayForecast(date=str(d), predicted=round(float(v), 1))
            for d, v in await session.execute(
                select(Prediction.date, Prediction.predicted_count)
                .where(
                    Prediction.geography_type == "neighborhood",
                    Prediction.geography_id == nta.id,
                    Prediction.date > today,
                    Prediction.date <= today + timedelta(days=FORECAST_DAYS),
                )
                .order_by(Prediction.date)
            )
        ]

        shot_last = (await session.execute(select(func.max(si.c.occur_date)))).scalar()
        if shot_last is not None:
            shootings = await _count(
                session,
                si.c.nta_code == nta.id,
                si.c.occur_date > _as_date(shot_last) - timedelta(days=365),
            )

    station = None
    station_year = (await session.execute(select(func.max(ss.c.year)))).scalar()
    if station_year is not None:
        best = None
        for r in await session.execute(select(ss).where(ss.c.year == station_year)):
            d = geo.distance_m(lat, lon, r.latitude, r.longitude)
            if best is None or d < best[0]:
                best = (d, r)
        if best and best[0] <= 1500:
            d, r = best
            station = NearestStation(
                name=r.station_complex,
                distance_m=round(d),
                year=station_year,
                complaints=r.complaints,
                per_million_riders=r.per_million_riders if r.ridership >= 1_000_000 else None,
            )

    return PlaceProfile(
        lat=lat,
        lon=lon,
        borough=borough,
        neighborhood=nta,
        precinct=_ref(pct_f),
        council_district=_ref(cd_f),
        window_start=str(start),
        data_through=str(last),
        rates=rates,
        top_types=top_types,
        monthly=monthly,
        forecast=forecast,
        shootings_12m=shootings,
        nearest_station=station,
    )
