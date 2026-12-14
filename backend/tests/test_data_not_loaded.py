"""Before the pipeline's first load, missing tables answer 503 "still loading", not 500."""

from sqlalchemy.exc import ProgrammingError

from nyc_crime_backend.core.errors import DATA_NOT_LOADED
from nyc_crime_backend.routers import map as map_router
from nyc_crime_backend.routers import stats as stats_router


class FakeDriverError(Exception):
    def __init__(self, sqlstate: str, message: str):
        super().__init__(message)
        self.sqlstate = sqlstate


def raising(sqlstate: str, message: str):
    async def fail(*args, **kwargs):
        raise ProgrammingError("SELECT ...", {}, FakeDriverError(sqlstate, message))

    return fail


async def test_missing_table_is_503_still_loading(client, monkeypatch):
    monkeypatch.setattr(
        map_router.map_service,
        "get_map_geojson",
        raising("42P01", 'relation "crime_incidents" does not exist'),
    )

    response = await client.get("/api/map/precinct")

    assert response.status_code == 503
    assert response.headers["retry-after"] == "300"
    body = response.json()
    assert body["code"] == DATA_NOT_LOADED
    assert "still loading" in body["detail"]


async def test_missing_table_on_another_endpoint(client, monkeypatch):
    monkeypatch.setattr(
        stats_router.stats_service,
        "get_summary_stats",
        raising("42P01", 'relation "crime_incidents" does not exist'),
    )

    response = await client.get("/api/stats/summary")

    assert response.status_code == 503
    assert response.json()["code"] == DATA_NOT_LOADED


async def test_other_database_errors_stay_500(client, monkeypatch):
    monkeypatch.setattr(
        map_router.map_service, "get_map_geojson", raising("42703", 'column "nope" does not exist')
    )

    response = await client.get("/api/map/precinct")

    assert response.status_code == 500
    assert "code" not in response.json()
