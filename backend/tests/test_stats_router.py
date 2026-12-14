from nyc_crime_backend.routers import stats as stats_router
from nyc_crime_backend.schemas.stats import OffenseTypeCount, StatsSummary

CANNED_STATS = StatsSummary(
    total_crimes=42,
    top_offense_types=[OffenseTypeCount(offense_type="Theft", count=10)],
    date_range_start=None,
    date_range_end=None,
)


async def test_stats_summary_returns_service_output(client, monkeypatch):
    async def fake_get_summary_stats(session):
        return CANNED_STATS

    monkeypatch.setattr(stats_router.stats_service, "get_summary_stats", fake_get_summary_stats)

    response = await client.get("/api/stats/summary")

    assert response.status_code == 200
    assert response.json()["total_crimes"] == 42
    assert response.json()["top_offense_types"] == [{"offense_type": "Theft", "count": 10}]
