"""Shootings page: NYPD shooting incidents (shooting_incidents), a separate dataset from
complaints with its own incident key.

Rates per resident follow the map's rules (map_service.rate_per_100k): residential
neighborhoods with at least 1,000 residents only. Map points are rounded to 3 decimals
(about 100 m), enough for a hotspot map and no more precise than needed.
"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import neighborhood_names as nn
from nyc_crime_backend.models.existing import shooting_incidents as si
from nyc_crime_backend.schemas.analytics import (
    ShootingArea,
    ShootingPoint,
    ShootingsResponse,
    ShootingYear,
)
from nyc_crime_backend.services.map_service import rate_per_100k

TOP_AREAS = 10
POINT_DECIMALS = 3


async def get_shootings(
    session: AsyncSession,
    start_year: int,
    end_year: int,
    borough: str | None,
    points_year: int | None,
) -> ShootingsResponse:
    filters = [si.c.year.between(start_year, end_year)]
    if borough:
        filters.append(si.c.borough == borough)

    by_year = [
        ShootingYear(year=y, incidents=n, victims=v, murders=m)
        for y, n, v, m in await session.execute(
            # sum() of all-NULL is NULL: years after 2024 report unknown victims, not zero.
            select(si.c.year, func.count(), func.sum(si.c.victims), func.sum(si.c.murders))
            .where(*filters)
            .group_by(si.c.year)
            .order_by(si.c.year)
        )
    ]

    by_hour = [0] * 24
    for hour, n in await session.execute(
        select(si.c.hour, func.count()).where(*filters, si.c.hour.is_not(None)).group_by(si.c.hour)
    ):
        if 0 <= hour < 24:
            by_hour[hour] = n

    # Years the data actually covers in the range (end_year defaults to 2100).
    years = (by_year[-1].year - by_year[0].year + 1) if by_year else 0
    area_rows = await session.execute(
        select(
            si.c.nta_code, nn.c.nta_name, nn.c.borough, nn.c.population, nn.c.nta_type, func.count()
        )
        .join(nn, nn.c.nta_code == si.c.nta_code)
        .where(*filters)
        .group_by(si.c.nta_code, nn.c.nta_name, nn.c.borough, nn.c.population, nn.c.nta_type)
        .order_by(func.count().desc())
        .limit(TOP_AREAS)
    )
    top_areas = []
    for code, name, boro, pop, nta_type, n in area_rows:
        rate = rate_per_100k(n, pop, nta_type)
        top_areas.append(
            ShootingArea(
                nta_code=code,
                name=name,
                borough=boro,
                population=pop,
                incidents=n,
                per_100k=round(rate / years, 1) if rate is not None and years > 0 else None,
            )
        )

    latest = by_year[-1].year if by_year else end_year
    year = points_year if points_year is not None else latest
    point_rows = await session.execute(
        select(si.c.latitude, si.c.longitude, si.c.occur_date, si.c.murders).where(
            si.c.year == year,
            si.c.latitude.is_not(None),
            *([si.c.borough == borough] if borough else []),
        )
    )
    points = [
        ShootingPoint(
            lat=round(lat, POINT_DECIMALS),
            lon=round(lon, POINT_DECIMALS),
            date=str(day),
            murders=m,
        )
        for lat, lon, day, m in point_rows
    ]

    data_through = (await session.execute(select(func.max(si.c.occur_date)))).scalar()
    return ShootingsResponse(
        start_year=start_year,
        end_year=end_year,
        borough=borough,
        data_through=str(data_through) if data_through is not None else None,
        incidents=sum(y.incidents for y in by_year),
        by_year=by_year,
        by_hour=by_hour,
        top_areas=top_areas,
        points_year=year,
        points=points,
    )
