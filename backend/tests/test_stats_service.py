from datetime import datetime

from nyc_crime_backend.services.stats_service import get_summary_stats


async def test_get_summary_stats(sqlite_session):
    stats = await get_summary_stats(sqlite_session)

    assert stats.total_crimes == 4  # includes the row with NULL geography/offense fields
    assert [o.model_dump() for o in stats.top_offense_types] == [
        {"offense_type": "Petit Larceny", "count": 2},
        {"offense_type": "Robbery", "count": 1},
    ]
    assert stats.date_range_start == datetime(2023, 6, 1)
    assert stats.date_range_end == datetime(2025, 2, 14)
