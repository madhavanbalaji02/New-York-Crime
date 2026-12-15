from datetime import UTC, date, datetime

import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from nyc_crime_backend.db.analytics_session import get_analytics_db
from nyc_crime_backend.main import app
from nyc_crime_backend.models.evaluation import evaluation_metadata, model_evaluation
from nyc_crime_backend.services.evaluation_service import latest_report


def _row(area_type, process_date, model, horizon="all", scope="all", mae=1.0, coverage=None):
    return {
        "area_type": area_type,
        "process_date": process_date,
        "model": model,
        "series_scope": scope,
        "horizon": horizon,
        "n": 100,
        "mae": mae,
        "wape": 0.4,
        "coverage": coverage,
        "holdout_start": date(2026, 8, 6),
        "holdout_end": process_date,
        "evaluated_at": datetime(2026, 12, 15, tzinfo=UTC),
    }


@pytest_asyncio.fixture
async def eval_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(evaluation_metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


async def test_empty_until_the_pipeline_runs(eval_session: AsyncSession):
    assert (await latest_report(eval_session)).areas == []


async def test_latest_process_date_per_area_in_a_stable_order(eval_session: AsyncSession):
    old, new = date(2026, 6, 30), date(2026, 9, 30)
    await eval_session.execute(
        model_evaluation.insert(),
        [
            _row("neighborhood", new, "lightgbm", coverage=0.9),
            _row("precinct", old, "lightgbm", mae=9.0),  # superseded
            _row("precinct", new, "lightgbm", horizon="1-7", coverage=0.8),
            _row("precinct", new, "lightgbm", coverage=0.86),
            _row("precinct", new, "seasonal_naive"),
            _row("precinct", new, "poisson_glm", coverage=0.91),
            _row("precinct", new, "lightgbm", scope="total", coverage=0.78),
        ],
    )
    await eval_session.commit()

    report = await latest_report(eval_session)

    assert [a.area_type for a in report.areas] == ["precinct", "neighborhood"]
    precinct = report.areas[0]
    assert precinct.process_date == new and precinct.holdout_start == date(2026, 8, 6)
    assert all(r.mae != 9.0 for r in precinct.rows)
    assert [(r.series_scope, r.horizon, r.model) for r in precinct.rows] == [
        ("all", "all", "seasonal_naive"),
        ("all", "all", "poisson_glm"),
        ("all", "all", "lightgbm"),
        ("all", "1-7", "lightgbm"),
        ("total", "all", "lightgbm"),
    ]
    assert precinct.rows[0].coverage is None


async def test_endpoint(client):
    async def fake_db():
        yield None

    async def fake_report(session):
        from nyc_crime_backend.schemas.evaluation import EvaluationReport

        return EvaluationReport(areas=[])

    from nyc_crime_backend.routers import evaluation as router

    app.dependency_overrides[get_analytics_db] = fake_db
    original = router.evaluation_service.latest_report
    router.evaluation_service.latest_report = fake_report
    try:
        response = await client.get("/api/model-evaluation")
    finally:
        router.evaluation_service.latest_report = original
    assert response.status_code == 200
    assert response.json() == {"areas": []}
