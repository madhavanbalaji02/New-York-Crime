"""Subway page: crime per rider by station complex (subway_station_stats).

Rates for stations with few riders swing wildly (5 complaints at a station used by 200,000
people a year is 25 per million), so stations below `min_ridership` get no rate; their counts
are still returned.
"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import subway_station_stats as ss
from nyc_crime_backend.schemas.analytics import SubwayResponse, SubwayStation, SubwayYear


async def get_subway(
    session: AsyncSession, year: int | None, borough: str | None, min_ridership: int
) -> SubwayResponse:
    scope = [ss.c.borough == borough] if borough else []
    by_year = []
    for y, months, riders, n in await session.execute(
        select(
            ss.c.year, func.max(ss.c.months), func.sum(ss.c.ridership), func.sum(ss.c.complaints)
        )
        .where(*scope)
        .group_by(ss.c.year)
        .order_by(ss.c.year)
    ):
        riders, n = int(riders or 0), int(n or 0)  # Postgres sum() returns Decimal
        by_year.append(
            SubwayYear(
                year=y,
                months=months,
                ridership=riders,
                complaints=n,
                per_million_riders=round(n / riders * 1e6, 2) if riders else None,
            )
        )
    years = [y.year for y in by_year]
    chosen = year if year in years else (years[-1] if years else year or 0)

    stations = [
        SubwayStation(
            station_complex_id=r.station_complex_id,
            name=r.station_complex,
            borough=r.borough,
            lat=r.latitude,
            lon=r.longitude,
            ridership=r.ridership,
            complaints=r.complaints,
            felonies=r.felonies,
            per_million_riders=r.per_million_riders if r.ridership >= min_ridership else None,
        )
        for r in await session.execute(
            select(ss).where(ss.c.year == chosen, *scope).order_by(ss.c.complaints.desc())
        )
    ]
    return SubwayResponse(
        year=chosen, years=years, min_ridership=min_ridership, by_year=by_year, stations=stations
    )
