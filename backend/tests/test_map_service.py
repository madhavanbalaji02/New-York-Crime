from datetime import date

from nyc_crime_backend.db.models import Prediction
from nyc_crime_backend.services import map_service
from nyc_crime_backend.services.map_service import (
    get_crime_counts_geojson,
    get_map_geojson,
    get_predictions_geojson,
)


def _patch_boundaries(monkeypatch, features):
    monkeypatch.setattr(map_service.boundary_service, "get_boundary_features", lambda g: features)


async def test_get_crime_counts_geojson_merges_counts_and_names(
    sqlite_session, sample_boundary_features, monkeypatch
):
    _patch_boundaries(monkeypatch, sample_boundary_features)

    fc = await get_crime_counts_geojson(sqlite_session, "precinct")

    by_id = {f.properties["geography_id"]: f.properties for f in fc.features}
    assert by_id["14"]["crime_count"] == 2  # both precinct 14 larcenies
    assert by_id["14"]["name"] == "Midtown South Precinct"  # from precinct_names
    assert by_id["14"]["borough"] == "Manhattan"
    assert by_id["14"]["source"] == "historical"
    assert by_id["75"]["crime_count"] == 1
    # No precinct_names row for 75 in the fixtures: the boundary file's own name is used.
    assert by_id["75"]["name"] == "75th Precinct"
    assert fc.features[0].geometry["type"] == "Polygon"


async def test_neighborhood_ids_are_nta_codes(sqlite_session, monkeypatch):
    boundary = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": []},
            "properties": {"area_id": "MN0502", "name": "Midtown-Times Square"},
        },
    ]
    _patch_boundaries(monkeypatch, boundary)

    fc = await get_crime_counts_geojson(sqlite_session, "neighborhood")

    assert fc.features[0].properties["geography_id"] == "MN0502"
    assert fc.features[0].properties["crime_count"] == 2


async def test_get_crime_counts_geojson_zero_count_area_still_included(sqlite_session, monkeypatch):
    _patch_boundaries(
        monkeypatch,
        [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": []},
                "properties": {"area_id": "123"},
            }
        ],
    )

    fc = await get_crime_counts_geojson(sqlite_session, "precinct")

    assert len(fc.features) == 1
    assert fc.features[0].properties["crime_count"] == 0


async def test_get_predictions_geojson_returns_none_when_no_predictions_for_date(sqlite_session):
    result = await get_predictions_geojson(sqlite_session, "precinct", date(2099, 1, 1))
    assert result is None


async def test_get_predictions_geojson_returns_predictions_when_present(
    sqlite_session, sample_boundary_features, monkeypatch
):
    _patch_boundaries(monkeypatch, sample_boundary_features)
    target_date = date(2026, 12, 11)
    sqlite_session.add(
        Prediction(
            date=target_date,
            geography_id="14",
            geography_type="precinct",
            predicted_count=12.5,
            model_name="gbm_v1",
        )
    )
    await sqlite_session.commit()

    fc = await get_predictions_geojson(sqlite_session, "precinct", target_date)

    assert fc is not None
    by_id = {f.properties["geography_id"]: f.properties for f in fc.features}
    assert by_id["14"]["crime_count"] == 12.5
    assert by_id["14"]["source"] == "prediction"
    assert by_id["75"]["crime_count"] == 0  # boundary feature with no prediction row


async def test_get_map_geojson_falls_back_to_historical_without_a_date(
    sqlite_session, sample_boundary_features, monkeypatch
):
    _patch_boundaries(monkeypatch, sample_boundary_features)

    fc = await get_map_geojson(sqlite_session, "precinct", None)

    assert fc.features[0].properties["source"] == "historical"


async def test_get_map_geojson_falls_back_to_historical_when_no_prediction_for_date(
    sqlite_session, sample_boundary_features, monkeypatch
):
    _patch_boundaries(monkeypatch, sample_boundary_features)

    fc = await get_map_geojson(sqlite_session, "precinct", date(2099, 1, 1))

    assert fc.features[0].properties["source"] == "historical"


async def test_get_map_geojson_uses_predictions_when_available(sqlite_session, monkeypatch):
    _patch_boundaries(
        monkeypatch,
        [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": []},
                "properties": {"area_id": "14"},
            }
        ],
    )
    target_date = date(2026, 12, 11)
    sqlite_session.add(
        Prediction(
            date=target_date,
            geography_id="14",
            geography_type="precinct",
            predicted_count=9.0,
            model_name="gbm_v1",
        )
    )
    await sqlite_session.commit()

    fc = await get_map_geojson(sqlite_session, "precinct", target_date)

    assert fc.features[0].properties["source"] == "prediction"
    assert fc.features[0].properties["crime_count"] == 9.0
