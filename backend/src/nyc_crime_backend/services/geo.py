"""Point-in-polygon over the cached boundary GeoJSON, in plain Python.

262 neighborhoods, 78 precincts and 51 council districts at about 5 m simplification: a ray
cast over each candidate's rings answers in well under a millisecond, so the backend needs no
shapely or PostGIS round trip for "which area is this address in". Bounding boxes are computed
once per feature and cached by id().
"""

from __future__ import annotations

import math
from typing import Any

_bbox_cache: dict[int, tuple[float, float, float, float]] = {}


def _rings(geometry: dict) -> list[list[list[list[float]]]]:
    """Polygons as lists of rings (first ring outer, the rest holes)."""
    if geometry.get("type") == "Polygon":
        return [geometry["coordinates"]]
    if geometry.get("type") == "MultiPolygon":
        return geometry["coordinates"]
    return []


def _bbox(feature: dict) -> tuple[float, float, float, float]:
    key = id(feature)
    if key not in _bbox_cache:
        xs, ys = [], []
        for poly in _rings(feature.get("geometry") or {}):
            for x, y, *_ in poly[0] if poly else []:
                xs.append(x)
                ys.append(y)
        _bbox_cache[key] = (min(xs), min(ys), max(xs), max(ys)) if xs else (0, 0, -1, -1)
    return _bbox_cache[key]


def _in_ring(x: float, y: float, ring: list[list[float]]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def contains(geometry: dict, lon: float, lat: float) -> bool:
    for poly in _rings(geometry):
        if (
            poly
            and _in_ring(lon, lat, poly[0])
            and not any(_in_ring(lon, lat, hole) for hole in poly[1:])
        ):
            return True
    return False


def find_feature(features: list[dict], lon: float, lat: float) -> dict | None:
    for f in features:
        x0, y0, x1, y1 = _bbox(f)
        if x0 <= lon <= x1 and y0 <= lat <= y1 and contains(f.get("geometry") or {}, lon, lat):
            return f
    return None


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in metres."""
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def props(feature: dict | None) -> dict[str, Any]:
    return dict(feature.get("properties") or {}) if feature else {}
