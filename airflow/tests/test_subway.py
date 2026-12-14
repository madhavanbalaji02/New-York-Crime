"""Subway crime per rider (subway.py), offline."""

from nyc_crime_scripts import subway

STATIONS = [
    {"id": "1", "name": "Times Sq", "borough": "Manhattan", "lat": 40.7553, "lon": -73.9870},
    {"id": "2", "name": "Coney Island", "borough": "Brooklyn", "lat": 40.5772, "lon": -73.9814},
]


def test_complaints_go_to_the_nearest_station_within_reach():
    complaints = [
        (2025, 40.7555, -73.9872, True),   # ~30 m from Times Sq
        (2025, 40.5770, -73.9810, False),  # at Coney Island
        (2025, 40.6500, -73.9500, False),  # nowhere near a listed station: unassigned
    ]
    riders = {(2025, "1"): {"riders": 2_000_000, "months": 12},
              (2025, "2"): {"riders": 500_000, "months": 12}}
    rows = {r[1]: dict(zip(subway.COLUMNS, r, strict=True))
            for r in subway.build_rows(STATIONS, riders, complaints)}
    assert (rows["1"]["complaints"], rows["1"]["felonies"]) == (1, 1)
    assert rows["1"]["per_million_riders"] == 0.5
    assert rows["2"]["complaints"] == 1 and rows["2"]["per_million_riders"] == 2.0


def test_station_years_without_crime_are_kept_at_zero():
    rows = subway.build_rows(STATIONS, {(2024, "2"): {"riders": 10, "months": 12}}, [])
    assert rows == [(2024, "2", "Coney Island", "Brooklyn", 40.5772, -73.9814, 12, 10, 0, 0, 0.0)]
