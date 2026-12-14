from datetime import date

from nyc_crime_backend.routers import map as map_router
from nyc_crime_backend.schemas.geojson import Feature, FeatureCollection

CANNED_FC = FeatureCollection(
    features=[
        Feature(
            geometry={"type": "Polygon", "coordinates": []},
            properties={"geography_id": "14", "geography_type": "precinct", "crime_count": 5},
        )
    ]
)


async def test_get_map_valid_granularity_no_date(client, monkeypatch):
    async def fake_get_map_geojson(session, granularity, target_date):
        assert granularity == "precinct"
        assert target_date is None
        return CANNED_FC

    monkeypatch.setattr(map_router.map_service, "get_map_geojson", fake_get_map_geojson)

    response = await client.get("/api/map/precinct")

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "FeatureCollection"
    assert body["features"][0]["properties"]["crime_count"] == 5


async def test_get_map_forwards_date_query_param(client, monkeypatch):
    async def fake_get_map_geojson(session, granularity, target_date):
        assert target_date == date(2026, 12, 11)
        return CANNED_FC

    monkeypatch.setattr(map_router.map_service, "get_map_geojson", fake_get_map_geojson)

    response = await client.get("/api/map/precinct?date=2026-12-11")

    assert response.status_code == 200


async def test_get_map_invalid_granularity_rejected_before_reaching_service(client, monkeypatch):
    async def unexpected_call(session, granularity, target_date):
        raise AssertionError("service should not be called for an invalid granularity")

    monkeypatch.setattr(map_router.map_service, "get_map_geojson", unexpected_call)

    response = await client.get("/api/map/not-a-real-granularity")

    assert response.status_code == 422
