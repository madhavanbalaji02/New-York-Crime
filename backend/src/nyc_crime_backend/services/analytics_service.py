"""Analytics page queries, served from two small materialized views rather than the ~10M-row
crime_incidents / arrests tables:

- temporal_crime_stats (year x crime_type x day_of_week x hour -> complaints): the heatmap,
  the pattern insights, the filter options and the complaint totals per type.
- arrest_stats (year x crime_type -> arrests): from NYPD's separate arrests dataset.

NYC differs from Chicago here: an NYPD complaint record has no arrest flag, so "what share of
these incidents led to an arrest" cannot be computed. What can be is arrests per 100
complaints of the same crime type in the same years. It is a ratio of two separate counts,
not a clearance rate: an arrest is not linked to a complaint, can relate to an earlier
year's complaint, and some offenses (drugs, weapons, trespass) mostly come to light *through*
an arrest, so their ratio can exceed 100.
"""

from sqlalchemy import Integer, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from nyc_crime_backend.models.existing import arrest_stats as ars
from nyc_crime_backend.models.existing import temporal_crime_stats as tcs
from nyc_crime_backend.schemas.analytics import (
    AnalyticsResponse,
    ArrestByCrimeType,
    CrimeTypeArrestRate,
    HeatmapCell,
    KpiSummary,
    PatternInsights,
)

# Crime types with fewer complaints than this are left out of the highest/lowest ranking.
# Without a floor, a type with 2 complaints and 9 arrests reports 450 arrests per 100 and
# takes the headline away from a meaningful one.
MIN_VOLUME_FOR_RATE_RANKING = 100

# How many crime types the chart shows, largest by complaints. Beyond ~15 the bars get too
# thin to read.
TOP_CRIME_TYPES = 15


async def get_analytics(
    session: AsyncSession,
    start_year: int,
    end_year: int,
    crime_type: str | None,
) -> AnalyticsResponse:
    in_range = tcs.c.year.between(start_year, end_year)

    # --- Filter options -----------------------------------------------------
    # Scoped by year but NOT by crime_type: the dropdown must keep offering every type,
    # otherwise selecting one would prune the list to just itself.
    crime_types = list(
        (
            await session.execute(
                select(tcs.c.crime_type).where(in_range).distinct().order_by(tcs.c.crime_type)
            )
        ).scalars()
    )

    # --- Heatmap + pattern insights ----------------------------------------
    # These two DO respect the crime-type filter.
    heatmap_where = [in_range]
    if crime_type:
        heatmap_where.append(tcs.c.crime_type == crime_type)

    heatmap_rows = (
        await session.execute(
            select(
                tcs.c.day_of_week,
                tcs.c.hour,
                func.sum(tcs.c.incident_count).label("count"),
            )
            .where(*heatmap_where)
            .group_by(tcs.c.day_of_week, tcs.c.hour)
        )
    ).all()

    heatmap = [
        HeatmapCell(day_of_week=row.day_of_week, hour=row.hour, count=row.count)
        for row in heatmap_rows
    ]
    pattern_insights = _build_pattern_insights(heatmap)

    # --- KPIs + complaints vs arrests by crime type ------------------------
    # Deliberately NOT filtered by crime_type: both are cross-type comparisons; narrowing
    # them to one type would compare it against itself. The UI says so.
    complaints = {
        row.crime_type: row.complaints
        for row in await session.execute(
            select(
                tcs.c.crime_type, func.sum(tcs.c.incident_count).cast(Integer).label("complaints")
            )
            .where(in_range)
            .group_by(tcs.c.crime_type)
        )
    }
    arrests = {
        row.crime_type: row.arrests
        for row in await session.execute(
            select(ars.c.crime_type, func.sum(ars.c.arrests).cast(Integer).label("arrests"))
            .where(ars.c.year.between(start_year, end_year))
            .group_by(ars.c.crime_type)
        )
    }
    by_type = [
        (name, complaints.get(name, 0), arrests.get(name, 0))
        for name in sorted(set(complaints) | set(arrests))
    ]

    return AnalyticsResponse(
        start_year=start_year,
        end_year=end_year,
        crime_type=crime_type,
        crime_types=crime_types,
        heatmap=heatmap,
        pattern_insights=pattern_insights,
        kpis=_build_kpis(by_type),
        arrest_by_crime_type=_build_arrest_chart(by_type),
    )


def _build_pattern_insights(heatmap: list[HeatmapCell]) -> PatternInsights:
    """Peak hour / day / single slot, from the (at most 168) heatmap cells.

    Done in Python rather than as three more SQL round trips: the rows are already in hand
    and there are never more than 7 x 24 of them.
    """
    if not heatmap:
        return PatternInsights(
            total_incidents=0,
            peak_hour=0,
            peak_hour_count=0,
            peak_day=0,
            peak_day_count=0,
            peak_slot_day=0,
            peak_slot_hour=0,
            peak_slot_count=0,
        )

    by_hour: dict[int, int] = {}
    by_day: dict[int, int] = {}
    for cell in heatmap:
        by_hour[cell.hour] = by_hour.get(cell.hour, 0) + cell.count
        by_day[cell.day_of_week] = by_day.get(cell.day_of_week, 0) + cell.count

    peak_hour, peak_hour_count = max(by_hour.items(), key=lambda kv: kv[1])
    peak_day, peak_day_count = max(by_day.items(), key=lambda kv: kv[1])
    peak_slot = max(heatmap, key=lambda c: c.count)

    return PatternInsights(
        total_incidents=sum(cell.count for cell in heatmap),
        peak_hour=peak_hour,
        peak_hour_count=peak_hour_count,
        peak_day=peak_day,
        peak_day_count=peak_day_count,
        peak_slot_day=peak_slot.day_of_week,
        peak_slot_hour=peak_slot.hour,
        peak_slot_count=peak_slot.count,
    )


def _per_100(arrests: int, complaints: int) -> float:
    return round(100 * arrests / complaints, 2) if complaints else 0.0


def _build_kpis(by_type: list[tuple[str, int, int]]) -> KpiSummary:
    total_complaints = sum(c for _, c, _ in by_type)
    total_arrests = sum(a for _, _, a in by_type)
    ranked = [
        CrimeTypeArrestRate(
            crime_type=name,
            arrests_per_100=_per_100(a, c),
            arrests=a,
            complaints=c,
        )
        for name, c, a in by_type
        if c >= MIN_VOLUME_FOR_RATE_RANKING
    ]
    return KpiSummary(
        arrests_per_100_complaints=_per_100(total_arrests, total_complaints),
        total_arrests=total_arrests,
        total_complaints=total_complaints,
        highest_arrest_type=max(ranked, key=lambda r: r.arrests_per_100) if ranked else None,
        lowest_arrest_type=min(ranked, key=lambda r: r.arrests_per_100) if ranked else None,
    )


def _build_arrest_chart(by_type: list[tuple[str, int, int]]) -> list[ArrestByCrimeType]:
    top = sorted(by_type, key=lambda row: row[1], reverse=True)[:TOP_CRIME_TYPES]
    return [
        ArrestByCrimeType(crime_type=name, complaints=c, arrests=a) for name, c, a in top if c > 0
    ]
