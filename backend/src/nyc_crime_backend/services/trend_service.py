"""Daily crime counts for a recent window plus the predictions for the same granularity,
for the frontend's trend chart and forecast strip.

The window ends at the last date with real data (NYPD publishes quarterly, so that is one
to four months behind today), and predictions are returned from the window start onward:
that covers both backtested forecasts for days that have real data (to compare against)
and forecasts past the end of the data.

Actual counts only include incidents with a non-null value in the granularity's column, so
they add up the same way the predictions for that granularity do.
"""

from datetime import datetime, time, timedelta

from sqlalchemy import Date, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.db.models import ForecastInterval, Prediction
from nyc_crime_backend.models.existing import crime_incidents
from nyc_crime_backend.schemas.trend import ForecastRange, TrendPoint, TrendResponse
from nyc_crime_backend.services.forecast_range import area_range, city_range
from nyc_crime_backend.services.map_service import GRANULARITY_CONFIG, area_filter


async def get_trend(
    session: AsyncSession, granularity: str, days: int, geography_id: str | None = None
) -> TrendResponse:
    col = crime_incidents.c[GRANULARITY_CONFIG[granularity].column]
    incident_date = crime_incidents.c.INCIDENT_DATE

    latest = (await session.execute(select(func.max(incident_date)))).scalar_one()
    if latest is None:
        return TrendResponse(
            granularity=granularity,
            geography_id=geography_id,
            last_actual_date=None,
            actual=[],
            predicted=[],
        )

    last_actual_date = latest.date()
    start = last_actual_date - timedelta(days=days - 1)

    day = func.date(incident_date, type_=Date)
    actual_stmt = (
        select(day.label("day"), func.count().label("count"))
        .where(col.is_not(None), incident_date >= datetime.combine(start, time.min))
        .group_by(day)
    )
    predicted_stmt = (
        select(Prediction.date, func.sum(Prediction.predicted_count).label("count"))
        .where(Prediction.geography_type == granularity, Prediction.date >= start)
        .group_by(Prediction.date)
        .order_by(Prediction.date)
    )
    if geography_id is not None:
        actual_stmt = actual_stmt.where(area_filter(granularity, geography_id))
        predicted_stmt = predicted_stmt.where(Prediction.geography_id == geography_id)

    counts_by_day = {_as_date(row.day): row.count for row in await session.execute(actual_stmt)}
    window = (start + timedelta(days=offset) for offset in range(days))
    actual = [TrendPoint(date=d, count=counts_by_day.get(d, 0)) for d in window]
    scope = "city" if geography_id is None else "area"
    spread = await session.get(ForecastInterval, (granularity, scope))
    to_range = city_range if scope == "city" else area_range

    predicted = []
    for row in await session.execute(predicted_stmt):
        point = TrendPoint(date=row.date, count=row.count)
        if spread is not None and _as_date(row.date) > last_actual_date:
            point.low, point.high = to_range(row.count, spread.q_low, spread.q_high)
        predicted.append(point)

    return TrendResponse(
        granularity=granularity,
        geography_id=geography_id,
        last_actual_date=last_actual_date,
        actual=actual,
        predicted=predicted,
        forecast_range=(
            ForecastRange(
                coverage=spread.coverage,
                horizon_days=spread.horizon_days,
                origin_date=spread.origin_date,
            )
            if spread is not None
            else None
        ),
    )


def _as_date(value):
    # Postgres returns a date; SQLite (the test database) returns the ISO string.
    return datetime.fromisoformat(value).date() if isinstance(value, str) else value
