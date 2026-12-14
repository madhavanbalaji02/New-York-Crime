from datetime import date

from nyc_crime_backend.models.existing import subway_station_stats as ss
from nyc_crime_backend.services import geo, place_service

SQUARE = {
    "type": "Feature",
    "geometry": {
        "type": "Polygon",
        "coordinates": [
            [[-74.0, 40.7], [-73.9, 40.7], [-73.9, 40.8], [-74.0, 40.8], [-74.0, 40.7]],
            # a hole in the middle
            [[-73.96, 40.74], [-73.94, 40.74], [-73.94, 40.76], [-73.96, 40.76], [-73.96, 40.74]],
        ],
    },
    "properties": {
        "area_id": "MN0502",
        "name": "Midtown-Times Square",
        "borough": "Manhattan",
        "population": 20_000,
        "nta_type": "residential",
    },
}


def test_point_in_polygon_respects_holes_and_bboxes():
    assert geo.find_feature([SQUARE], -73.98, 40.72) is SQUARE
    assert geo.find_feature([SQUARE], -73.95, 40.75) is None  # in the hole
    assert geo.find_feature([SQUARE], -73.5, 40.75) is None
    multi = {
        "type": "Feature",
        "geometry": {"type": "MultiPolygon", "coordinates": [SQUARE["geometry"]["coordinates"]]},
        "properties": {},
    }
    assert geo.find_feature([multi], -73.98, 40.72) is multi


def test_in_nyc():
    assert place_service.in_nyc(40.7484, -73.9857)
    assert not place_service.in_nyc(42.36, -71.06)  # Boston


async def test_profile_places_the_point_and_compares_rates(sqlite_session, monkeypatch):
    pct = {
        **SQUARE,
        "properties": {
            "area_id": "14",
            "name": "Midtown South Precinct",
            "borough": "Manhattan",
            "population": 28_000,
        },
    }
    layers = {"neighborhood": [SQUARE], "precinct": [pct], "council_district": []}
    monkeypatch.setattr(place_service.boundary_service, "get_boundary_features", layers.get)
    await sqlite_session.execute(
        ss.insert(),
        [
            {
                "year": 2025,
                "station_complex_id": "611",
                "station_complex": "Times Sq-42 St",
                "borough": "Manhattan",
                "latitude": 40.7559,
                "longitude": -73.9871,
                "months": 12,
                "ridership": 48_000_000,
                "complaints": 1356,
                "felonies": 500,
                "per_million_riders": 28.25,
            }
        ],
    )
    await sqlite_session.commit()

    p = await place_service.get_profile(sqlite_session, 40.7559, -73.9870)

    assert p.neighborhood.id == "MN0502" and p.precinct.name == "Midtown South Precinct"
    assert p.council_district is None
    assert p.data_through == str(date(2025, 2, 14))
    scopes = [r.scope for r in p.rates]
    assert scopes == ["Midtown-Times Square", "Manhattan", "New York City"]
    hood = p.rates[0]
    # In the last 12 months (to 2025-02-14) the fixtures hold one MN0502 complaint.
    assert hood.complaints == 1 and hood.per_100k == 5.0
    assert [m.month for m in p.monthly] == ["2024-01", "2024-03"]
    assert p.nearest_station.name == "Times Sq-42 St" and p.nearest_station.distance_m < 20
