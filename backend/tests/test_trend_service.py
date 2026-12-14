from datetime import date, datetime

from nyc_crime_backend.db.models import Prediction
from nyc_crime_backend.models.existing import crime_incidents
from nyc_crime_backend.services.trend_service import get_trend

# conftest's latest incident is 2025-02-14 (with NULL geography columns).
EXTRA_INCIDENTS = [
    {"INCIDENT_DATE": datetime(2025, 2, 13, 9), "PRECINCT": 14, "NTA_CODE": "MN0502"},
    {"INCIDENT_DATE": datetime(2025, 2, 13, 22), "PRECINCT": 14, "NTA_CODE": "MN0502"},
    {"INCIDENT_DATE": datetime(2025, 2, 13, 23), "PRECINCT": 75, "NTA_CODE": "BK0503"},
]


async def _seed(session):
    await session.execute(crime_incidents.insert(), EXTRA_INCIDENTS)
    session.add_all(
        [
            Prediction(
                date=date(2025, 2, 15),
                geography_id="14",
                geography_type="precinct",
                predicted_count=2.5,
                model_name="m",
            ),
            Prediction(
                date=date(2025, 2, 15),
                geography_id="75",
                geography_type="precinct",
                predicted_count=1.0,
                model_name="m",
            ),
            Prediction(
                date=date(2025, 2, 15),
                geography_id="MN0502",
                geography_type="neighborhood",
                predicted_count=9.0,
                model_name="m",
            ),
        ]
    )
    await session.commit()


async def test_citywide_trend_fills_zero_days_and_sums_predictions(sqlite_session):
    await _seed(sqlite_session)

    trend = await get_trend(sqlite_session, "precinct", days=7)

    assert trend.last_actual_date == date(2025, 2, 14)
    assert [p.date for p in trend.actual][0] == date(2025, 2, 8)
    assert len(trend.actual) == 7
    counts = {p.date: p.count for p in trend.actual}
    assert counts[date(2025, 2, 13)] == 3
    assert counts[date(2025, 2, 14)] == 0  # the only incident that day has no precinct
    assert [(p.date, p.count) for p in trend.predicted] == [(date(2025, 2, 15), 3.5)]


async def test_trend_for_one_precinct(sqlite_session):
    await _seed(sqlite_session)

    trend = await get_trend(sqlite_session, "precinct", days=7, geography_id="14")

    counts = {p.date: p.count for p in trend.actual}
    assert counts[date(2025, 2, 13)] == 2
    assert [(p.date, p.count) for p in trend.predicted] == [(date(2025, 2, 15), 2.5)]


async def test_trend_for_one_neighborhood(sqlite_session):
    await _seed(sqlite_session)

    trend = await get_trend(sqlite_session, "neighborhood", days=7, geography_id="MN0502")

    assert {p.date: p.count for p in trend.actual}[date(2025, 2, 13)] == 2
    assert [(p.date, p.count) for p in trend.predicted] == [(date(2025, 2, 15), 9.0)]


async def test_non_numeric_id_for_a_numeric_area_matches_nothing(sqlite_session):
    await _seed(sqlite_session)

    trend = await get_trend(sqlite_session, "precinct", days=7, geography_id="MN0502")

    assert sum(p.count for p in trend.actual) == 0
