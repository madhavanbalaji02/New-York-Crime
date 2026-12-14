"""Shooting incidents (shootings.py), offline."""

from nyc_crime_scripts import shootings as sh


def test_lat_lon_accepts_the_swapped_order_the_file_publishes():
    assert sh.lat_lon({"latitude": "-73.94211757", "longitude": "40.6961995"}) == (
        40.6961995, -73.94211757)
    assert sh.lat_lon({"latitude": "40.69", "longitude": "-73.94"}) == (40.69, -73.94)
    assert sh.lat_lon({"latitude": "0", "longitude": "0"}) == (None, None)
    assert sh.lat_lon({"latitude": "51.5", "longitude": "-0.12"}) == (None, None)


def test_victims_and_murders_per_incident():
    archive = [{"incident_key": "1", "statistical_murder_flag": "true"},
               {"incident_key": "1", "statistical_murder_flag": "false"},
               {"incident_key": "2", "statistical_murder_flag": "N"}]
    assert sh.victims_by_incident(archive) == {"1": (2, 1), "2": (1, 0)}


class _Index:
    def lookup(self, lat, lon):
        return ["BK0101" if la == la else None for la in lat]  # NaN != NaN


def test_build_rows_dedupes_and_leaves_unknown_victims_null():
    current = [
        {"incident_key": "1", "occur_date": "2024-05-01T00:00:00.000", "occur_time": "23:15:00",
         "boro": "BROOKLYN", "precinct": "75", "latitude": "-73.9", "longitude": "40.7"},
        {"incident_key": "1", "occur_date": "2024-05-01T00:00:00.000"},  # duplicate
        {"incident_key": "9", "occur_date": "2026-02-01T00:00:00.000", "boro": "QUEENS"},
    ]
    rows = sh.build_rows(current, {"1": (2, 1)}, _Index(), _Index())
    assert len(rows) == 2
    first = dict(zip(sh.COLUMNS, rows[0], strict=True))
    assert first["year"] == 2024 and first["hour"] == 23 and first["borough"] == "Brooklyn"
    assert first["nta_code"] == "BK0101" and (first["victims"], first["murders"]) == (2, 1)
    second = dict(zip(sh.COLUMNS, rows[1], strict=True))
    assert second["victims"] is None and second["nta_code"] is None
