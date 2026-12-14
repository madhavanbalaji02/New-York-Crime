import numpy as np

from nyc_crime_scripts import boundaries, taxonomy

# Every KY_CD seen in NYPD complaints (70) and arrests (5 more), 2006 on, from the Socrata
# API on 2026-12-10. A key missing here would silently fall into "Other Offense".
OBSERVED_KEYS = {
    101, 102, 103, 104, 105, 106, 107, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125, 126, 230, 231, 232, 233, 234, 235, 236, 237, 238, 250, 340,
    341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358,
    359, 360, 361, 362, 363, 364, 365, 366, 455, 460, 571, 572, 577, 578, 672, 675, 676, 677,
    678, 685, 881, 880, 882, 995, 575,
}


def test_every_observed_offense_key_is_mapped():
    assert taxonomy.unmapped_keys(OBSERVED_KEYS) == set()


def test_categories_and_forecast_types_are_consistent():
    assert {c for _, c in taxonomy.OFFENSE_TYPES.values()} <= set(taxonomy.CATEGORIES)
    names = set(taxonomy.clean_type_names())
    assert set(taxonomy.FORECAST_CRIME_TYPES) <= names
    assert set(taxonomy.ROLLUPS.values()) <= set(taxonomy.CATEGORIES)


def test_same_offense_under_two_keys_maps_to_one_type():
    assert taxonomy.crime_type(117) == taxonomy.crime_type(235) == ("Dangerous Drugs", "Drug")
    assert taxonomy.crime_type(None) == ("Other Offense", "Other")
    assert taxonomy.crime_type(999) == ("Other Offense", "Other")


def test_precinct_names_and_boroughs():
    assert taxonomy.precinct_name(1) == "1st Precinct"
    assert taxonomy.precinct_name(13) == "13th Precinct"
    assert taxonomy.precinct_name(102) == "102nd Precinct"
    assert taxonomy.precinct_name(14) == "Midtown South Precinct"
    assert taxonomy.precinct_borough(75) == "Brooklyn"
    assert taxonomy.precinct_borough(116) == "Queens"
    assert taxonomy.precinct_borough(121) == "Staten Island"
    assert taxonomy.precinct_borough(99) is None


def test_normalise_socrata_layers():
    raw_precinct = {"features": [{"properties": {"precinct": "14.0"}, "geometry": None}]}
    out = boundaries.normalise("precinct", raw_precinct)
    assert out["features"][0]["properties"] == {
        "area_id": "14", "name": "Midtown South Precinct", "borough": "Manhattan"}
    raw_nta = {"features": [{"properties": {"nta2020": "BK0101", "ntaname": "Greenpoint",
                                            "boroname": "Brooklyn", "ntatype": "0"},
                             "geometry": None}]}
    props = boundaries.normalise("neighborhood", raw_nta)["features"][0]["properties"]
    assert props == {"area_id": "BK0101", "name": "Greenpoint", "borough": "Brooklyn",
                     "nta_type": "residential"}


def test_area_index_point_in_polygon(collections):
    idx = boundaries.AreaIndex(collections["neighborhood"])
    lat = [40.72, 40.72, np.nan, 0.0, 41.5]
    lon = [-73.98, -73.92, -73.98, 0.0, -73.98]
    assert list(idx.lookup(lat, lon)) == ["AA0101", "BB0101", None, None, None]


def test_adjacency_and_borough_lookup(collections):
    assert boundaries.adjacency(collections["neighborhood"]) == [("AA0101", "BB0101")]
    borough_of = boundaries.borough_lookup(collections["neighborhood"])
    west_strip = collections["neighborhood"]["features"][0]["geometry"]
    assert borough_of(west_strip) == "Manhattan"
