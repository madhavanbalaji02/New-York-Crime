"""Shared fixtures: an in-memory stand-in for MinIO and small synthetic area layers.

Area layers are unit squares on a fake grid near NYC so the real point-in-polygon code runs:

    neighborhoods      AA0101 (west half, Manhattan)   BB0101 (east half, Brooklyn)
    council districts  1 (south half)                  2 (north half)
    precincts          14 (everything)
"""

from __future__ import annotations

import pytest

LON0, LAT0 = -74.0, 40.7


def square(x0: float, y0: float, x1: float, y1: float) -> dict:
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1],
                                                [x0, y0]]]}


def feature(props: dict, geometry: dict) -> dict:
    return {"type": "Feature", "properties": props, "geometry": geometry}


@pytest.fixture
def collections() -> dict:
    w, e = (LON0, LON0 + 0.05), (LON0 + 0.05, LON0 + 0.1)
    s, n = (LAT0, LAT0 + 0.05), (LAT0 + 0.05, LAT0 + 0.1)
    return {
        "neighborhood": {"type": "FeatureCollection", "features": [
            feature({"area_id": "AA0101", "name": "Westside", "borough": "Manhattan",
                     "nta_type": "residential"}, square(w[0], s[0], w[1], n[1])),
            feature({"area_id": "BB0101", "name": "Eastside", "borough": "Brooklyn",
                     "nta_type": "residential"}, square(e[0], s[0], e[1], n[1])),
        ]},
        "council_district": {"type": "FeatureCollection", "features": [
            feature({"area_id": "1", "name": "Council District 1", "borough": "Manhattan"},
                    square(w[0], s[0], e[1], s[1])),
            feature({"area_id": "2", "name": "Council District 2", "borough": "Brooklyn"},
                    square(w[0], n[0], e[1], n[1])),
        ]},
        "precinct": {"type": "FeatureCollection", "features": [
            feature({"area_id": "14", "name": "Midtown South Precinct", "borough": "Manhattan"},
                    square(w[0], s[0], e[1], n[1])),
        ]},
    }


@pytest.fixture
def fake_storage(monkeypatch, collections):
    """MinIO replaced by a dict; boundary files pre-loaded."""
    from nyc_crime_scripts import storage
    from nyc_crime_scripts.boundaries import LAYERS

    blobs: dict[str, object] = {}
    for area_type, coll in collections.items():
        blobs[f"boundaries/full/{LAYERS[area_type].key}"] = coll
        blobs[f"boundaries/{LAYERS[area_type].key}"] = coll

    monkeypatch.setattr(storage, "get_json",
                        lambda key, default=None, bucket=None: blobs.get(key, default))
    monkeypatch.setattr(storage, "put_json",
                        lambda key, value, bucket=None: blobs.__setitem__(key, value))
    return blobs
