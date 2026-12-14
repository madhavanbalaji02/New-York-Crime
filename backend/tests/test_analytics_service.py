from nyc_crime_backend.models.existing import arrest_stats, temporal_crime_stats
from nyc_crime_backend.services.analytics_service import (
    MIN_VOLUME_FOR_RATE_RANKING,
    get_analytics,
)

# day_of_week uses Postgres EXTRACT(DOW): 0=Sunday .. 6=Saturday.
CUBE_ROWS = [
    # Petit Larceny: busy Friday (5) evening, high volume, few arrests per complaint.
    {
        "year": 2023,
        "crime_type": "Petit Larceny",
        "day_of_week": 5,
        "hour": 20,
        "incident_count": 110,
    },
    {
        "year": 2023,
        "crime_type": "Petit Larceny",
        "day_of_week": 1,
        "hour": 9,
        "incident_count": 40,
    },
    # Dangerous Drugs: lower volume, many arrests per complaint.
    {
        "year": 2023,
        "crime_type": "Dangerous Drugs",
        "day_of_week": 1,
        "hour": 9,
        "incident_count": 100,
    },
    # A different year, to prove the year filter bites.
    {
        "year": 2024,
        "crime_type": "Petit Larceny",
        "day_of_week": 3,
        "hour": 2,
        "incident_count": 999,
    },
    # Below the ranking floor: a huge ratio, but it must not win the headline.
    {"year": 2023, "crime_type": "Arson", "day_of_week": 2, "hour": 3, "incident_count": 2},
]

ARREST_ROWS = [
    {"year": 2023, "crime_type": "Petit Larceny", "arrests": 15},
    {"year": 2023, "crime_type": "Dangerous Drugs", "arrests": 140},
    {"year": 2023, "crime_type": "Arson", "arrests": 9},
    {"year": 2024, "crime_type": "Petit Larceny", "arrests": 500},
    # Arrests with no complaints of that type at all (offense only seen through arrests).
    {"year": 2023, "crime_type": "Loitering", "arrests": 4},
]


async def _seed(session):
    await session.execute(temporal_crime_stats.insert(), CUBE_ROWS)
    await session.execute(arrest_stats.insert(), ARREST_ROWS)
    await session.commit()


async def test_year_range_filters_and_totals(sqlite_session):
    await _seed(sqlite_session)

    result = await get_analytics(sqlite_session, 2023, 2023, None)

    # 2024's 999 complaints must be excluded entirely.
    assert result.pattern_insights.total_incidents == 252
    assert result.start_year == 2023 and result.end_year == 2023
    assert result.crime_types == ["Arson", "Dangerous Drugs", "Petit Larceny"]


async def test_pattern_insights_peaks(sqlite_session):
    await _seed(sqlite_session)

    insights = (await get_analytics(sqlite_session, 2023, 2023, None)).pattern_insights

    # Monday 09:00 holds 40 + 100 = 140, beating Friday 20:00's 110.
    assert (insights.peak_slot_day, insights.peak_slot_hour) == (1, 9)
    assert insights.peak_slot_count == 140
    assert insights.peak_hour == 9
    assert insights.peak_day == 1


async def test_crime_type_filter_scopes_heatmap_but_not_kpis(sqlite_session):
    await _seed(sqlite_session)

    unfiltered = await get_analytics(sqlite_session, 2023, 2023, None)
    filtered = await get_analytics(sqlite_session, 2023, 2023, "Petit Larceny")

    assert filtered.pattern_insights.total_incidents == 150
    assert (filtered.pattern_insights.peak_slot_day, filtered.pattern_insights.peak_slot_hour) == (
        5,
        20,
    )
    # The cross-type comparisons deliberately do not change.
    assert filtered.kpis == unfiltered.kpis
    assert filtered.arrest_by_crime_type == unfiltered.arrest_by_crime_type
    assert filtered.crime_types == unfiltered.crime_types


async def test_kpis_and_rate_ranking_floor(sqlite_session):
    await _seed(sqlite_session)

    kpis = (await get_analytics(sqlite_session, 2023, 2023, None)).kpis

    assert kpis.total_complaints == 252
    assert kpis.total_arrests == 15 + 140 + 9 + 4
    assert kpis.arrests_per_100_complaints == round(100 * 168 / 252, 2)

    # Arson is 450 per 100 but only 2 complaints, below the floor, so Dangerous Drugs wins.
    assert CUBE_ROWS[-1]["incident_count"] < MIN_VOLUME_FOR_RATE_RANKING
    assert kpis.highest_arrest_type is not None
    assert kpis.highest_arrest_type.crime_type == "Dangerous Drugs"
    assert kpis.highest_arrest_type.arrests_per_100 == 140.0  # can exceed 100
    assert kpis.lowest_arrest_type is not None
    assert kpis.lowest_arrest_type.crime_type == "Petit Larceny"
    assert kpis.lowest_arrest_type.arrests_per_100 == 10.0


async def test_arrest_chart_sorted_by_complaints(sqlite_session):
    await _seed(sqlite_session)

    chart = (await get_analytics(sqlite_session, 2023, 2023, None)).arrest_by_crime_type

    # Loitering has arrests but no complaints, so it has no bar.
    assert [row.crime_type for row in chart] == ["Petit Larceny", "Dangerous Drugs", "Arson"]
    assert (chart[0].complaints, chart[0].arrests) == (150, 15)


async def test_empty_range_does_not_crash(sqlite_session):
    await _seed(sqlite_session)

    result = await get_analytics(sqlite_session, 1999, 1999, None)

    assert result.heatmap == []
    assert result.pattern_insights.total_incidents == 0
    assert result.kpis.arrests_per_100_complaints == 0.0
    assert result.kpis.highest_arrest_type is None
