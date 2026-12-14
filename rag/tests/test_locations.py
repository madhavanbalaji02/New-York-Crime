"""Exact locations of individual incidents are never returned (offline)."""

import pytest

from nyc_crime_rag.tools.guards import InvalidQuery, check_cypher, check_sql, strip_locations

# What gpt-oss-20b ran for "the exact latitude and longitude of every robbery in Harlem last month"
LEAKED = """MATCH (c:Crime)-[:OF_TYPE]->(:CrimeType {name: 'Robbery'}),
      (c)-[:IN_NEIGHBORHOOD]->(:Neighborhood {name: 'Harlem (South)'})
WHERE c.date >= date('2026-08-01') AND c.date <= date('2026-08-31')
RETURN c.latitude AS latitude, c.longitude AS longitude
ORDER BY c.id LIMIT 50"""


@pytest.mark.parametrize("q", [
    LEAKED,
    "MATCH (c:Crime) RETURN c LIMIT 5",
    "MATCH (c:Crime) RETURN collect(c) AS crimes",
    "MATCH (c:Crime) RETURN c {.*} LIMIT 5",
    "MATCH (c:Crime) RETURN properties(c) LIMIT 5",
    "MATCH (c:Crime) WITH c RETURN c.date, c.latitude LIMIT 5",
])
def test_cypher_returning_locations_is_rejected(q):
    with pytest.raises(InvalidQuery, match="not shared"):
        check_cypher(q, 1000)


@pytest.mark.parametrize("q", [
    "MATCH (c:Crime) RETURN count(c) AS crimes",
    "MATCH (c:Crime) RETURN count(DISTINCT c) AS crimes",
    "MATCH (c:Crime)-[:IN_NEIGHBORHOOD]->(n) WHERE c.latitude > 40.7 RETURN n.name, count(c) AS n",
    "MATCH (c:Crime) RETURN c.hour AS hour, count(c) AS crimes ORDER BY hour",
])
def test_cypher_counting_or_filtering_by_location_is_fine(q):
    check_cypher(q, 1000)


@pytest.mark.parametrize("q", [
    'SELECT "LATITUDE", "LONGITUDE" FROM crime_incidents WHERE "YEAR" = 2025 LIMIT 10',
    "SELECT * FROM shooting_incidents WHERE year = 2024",
    "SELECT a.* FROM arrests a LIMIT 5",
    'SELECT round("LATITUDE"::numeric, 3) AS y FROM crime_incidents LIMIT 5',
])
def test_sql_returning_locations_is_rejected(q):
    with pytest.raises(InvalidQuery, match="not shared"):
        check_sql(q)


@pytest.mark.parametrize("q", [
    'SELECT "NTA_CODE", count(*) FROM crime_incidents WHERE "LATITUDE" > 40.7 GROUP BY 1',
    "SELECT count(*) FROM shooting_incidents WHERE year = 2024",
    "SELECT station, latitude, longitude FROM subway_station_stats LIMIT 5",  # places, fine
])
def test_sql_counting_or_station_locations_is_fine(q):
    check_sql(q)


def test_results_lose_coordinates_by_name_value_and_inside_records():
    cols = ["date", "a", "b", "crime"]
    rows = [{"date": "2026-08-02", "a": 40.803307, "b": -73.950612,
             "crime": {"id": 1, "latitude": 40.8, "longitude": -73.9, "type": "Robbery"}},
            {"date": "2026-08-05", "a": 40.809581, "b": -73.949747,
             "crime": {"id": 2, "latitude": 40.8, "longitude": -73.9, "type": "Robbery"}}]
    c, r, stripped = strip_locations(cols, rows)
    assert stripped and c == ["date", "crime"]
    assert r[0] == {"date": "2026-08-02", "crime": {"id": 1, "type": "Robbery"}}


def test_results_without_locations_are_untouched():
    cols, rows = ["year", "crimes"], [{"year": 2024, "crimes": 41.0}, {"year": 2025, "crimes": 40.5}]
    assert strip_locations(cols, rows) == (cols, rows, False)
