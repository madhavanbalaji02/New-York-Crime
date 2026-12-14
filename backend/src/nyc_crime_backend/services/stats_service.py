from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import crime_incidents
from nyc_crime_backend.schemas.stats import OffenseTypeCount, StatsSummary


async def get_summary_stats(session: AsyncSession) -> StatsSummary:
    total = (await session.execute(select(func.count()).select_from(crime_incidents))).scalar_one()

    earliest, latest = (
        await session.execute(
            select(
                func.min(crime_incidents.c.INCIDENT_DATE), func.max(crime_incidents.c.INCIDENT_DATE)
            )
        )
    ).one()

    top_offenses_rows = await session.execute(
        select(crime_incidents.c.CRIME_TYPE_CLEAN, func.count().label("count"))
        .where(crime_incidents.c.CRIME_TYPE_CLEAN.is_not(None))
        .group_by(crime_incidents.c.CRIME_TYPE_CLEAN)
        .order_by(func.count().desc())
        .limit(5)
    )
    top_offense_types = [
        OffenseTypeCount(offense_type=row.CRIME_TYPE_CLEAN, count=row.count)
        for row in top_offenses_rows
    ]

    return StatsSummary(
        total_crimes=total,
        top_offense_types=top_offense_types,
        date_range_start=earliest,
        date_range_end=latest,
    )
