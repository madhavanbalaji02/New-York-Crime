"""The three area layers the dashboard maps and the models forecast, from NYC Open Data.

    precinct          NYPD police precincts (78)           y76i-bdw7   property `precinct`
    council_district  City Council districts (51)          872g-cjhh   property `coundist`
    neighborhood      2020 Neighborhood Tabulation Areas   9nt8-h7nd   property `nta2020`
                      (262, incl. parks, airports, cemeteries)

NYPD records carry the precinct (ADDR_PCT_CD) but not the neighborhood or the council
district, so those two are assigned by a point-in-polygon join on the record's coordinates
(`assign_areas`, run inside Spark). Records without coordinates keep a precinct only.

Every feature is normalised to the properties {area_id, name, borough, population} (+ nta_type
for neighborhoods) so the backend, the graph and the pipeline all read one shape. Population is
the 2020 Census count (population.py). Two copies go to
MinIO: full resolution under boundaries/full/ (for the spatial join and adjacency) and a
simplified one under boundaries/ for the web map (about a tenth of the size).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

AREA_TYPES = ("precinct", "council_district", "neighborhood")


@dataclass(frozen=True)
class Layer:
    dataset: str
    id_field: str
    key: str  # file name in MinIO


LAYERS = {
    "precinct": Layer("y76i-bdw7", "precinct", "precincts.geojson"),
    "council_district": Layer("872g-cjhh", "coundist", "council_districts.geojson"),
    "neighborhood": Layer("9nt8-h7nd", "nta2020", "neighborhoods.geojson"),
}
# NTA types in the 2020 file: 0 residential, 5 rikers island, 6 cemetery/park, 7 airport,
# 8 other special areas, 9 park.
NTA_TYPES = {"0": "residential", "5": "Rikers Island", "6": "cemetery", "7": "airport",
             "8": "special area", "9": "park"}

SIMPLIFY_TOLERANCE = 0.00005  # degrees, about 5 m: invisible at city zoom
ADJACENCY_BUFFER = 0.0003  # degrees, about 30 m: bridges slivers between shared borders


def download(domain: str, layer: Layer, app_token: str = "") -> dict:
    import requests

    headers = {"X-App-Token": app_token} if app_token else {}
    resp = requests.get(f"https://{domain}/resource/{layer.dataset}.geojson",
                        params={"$limit": 5000}, headers=headers, timeout=120)
    resp.raise_for_status()
    return resp.json()


def normalise(area_type: str, raw: dict, borough_of=None) -> dict:
    """Raw Socrata GeoJSON -> features with {area_id, name, borough[, nta_type]}."""
    from nyc_crime_scripts.taxonomy import precinct_borough, precinct_name

    features = []
    for f in raw["features"]:
        p = f["properties"]
        if area_type == "precinct":
            pid = int(float(p["precinct"]))
            props = {"area_id": str(pid), "name": precinct_name(pid),
                     "borough": precinct_borough(pid)}
        elif area_type == "council_district":
            cid = int(float(p["coundist"]))
            props = {"area_id": str(cid), "name": f"Council District {cid}", "borough": None}
        else:
            props = {"area_id": p["nta2020"], "name": p["ntaname"], "borough": p["boroname"],
                     "nta_type": NTA_TYPES.get(str(p.get("ntatype")), "other")}
        features.append({"type": "Feature", "geometry": f["geometry"], "properties": props})
    features.sort(key=lambda f: (len(f["properties"]["area_id"]), f["properties"]["area_id"]))
    out = {"type": "FeatureCollection", "features": features}
    if area_type == "council_district" and borough_of is not None:
        for f in features:  # a district's borough = the borough covering most of it
            f["properties"]["borough"] = borough_of(f["geometry"])
    return out


def simplify(collection: dict, tolerance: float = SIMPLIFY_TOLERANCE) -> dict:
    from shapely.geometry import mapping, shape

    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": f["properties"],
             "geometry": mapping(shape(f["geometry"]).simplify(tolerance, preserve_topology=True))}
            for f in collection["features"]
        ],
    }


def borough_lookup(neighborhoods: dict):
    """geometry -> name of the borough whose neighborhoods cover most of it."""
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    geoms = [shape(f["geometry"]) for f in neighborhoods["features"]]
    boroughs = [f["properties"]["borough"] for f in neighborhoods["features"]]
    tree = STRtree(geoms)

    def borough_of(geometry: dict) -> str | None:
        g = shape(geometry)
        areas: dict[str, float] = {}
        for i in tree.query(g, predicate="intersects"):
            areas[boroughs[i]] = areas.get(boroughs[i], 0.0) + g.intersection(geoms[i]).area
        return max(areas, key=areas.get) if areas else None

    return borough_of


def adjacency(collection: dict) -> list[tuple[str, str]]:
    """Pairs (a, b), a < b, of areas sharing a border (within ADJACENCY_BUFFER)."""
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    ids = [f["properties"]["area_id"] for f in collection["features"]]
    geoms = [shape(f["geometry"]) for f in collection["features"]]
    tree = STRtree(geoms)
    pairs = set()
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(ADJACENCY_BUFFER), predicate="intersects"):
            if i != j:
                pairs.add(tuple(sorted((ids[i], ids[int(j)]))))
    return sorted(pairs)


class AreaIndex:
    """Point-in-polygon lookup over one layer, vectorised with shapely 2's STRtree."""

    def __init__(self, collection: dict):
        from shapely.geometry import shape
        from shapely.strtree import STRtree

        self.ids = np.array([f["properties"]["area_id"] for f in collection["features"]],
                            dtype=object)
        self.tree = STRtree([shape(f["geometry"]) for f in collection["features"]])

    def lookup(self, lat: Iterable[float], lon: Iterable[float]) -> np.ndarray:
        import shapely

        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)
        out = np.full(len(lat), None, dtype=object)
        ok = np.isfinite(lat) & np.isfinite(lon) & (lat != 0) & (lon != 0)
        if not ok.any():
            return out
        idx = np.flatnonzero(ok)
        points = shapely.points(lon[idx], lat[idx])
        point_i, area_i = self.tree.query(points, predicate="within")
        # A point exactly on a shared border matches both areas; keep the first match.
        _, first = np.unique(point_i, return_index=True)
        out[idx[point_i[first]]] = self.ids[area_i[first]]
        return out


# ── MinIO ───────────────────────────────────────────────────────────────────────────────


def refresh_boundaries() -> dict[str, int]:
    """Download all three layers, normalise, attach 2020 Census populations, and upload full +
    simplified copies to MinIO."""
    from nyc_crime_scripts import storage
    from nyc_crime_scripts.config import settings
    from nyc_crime_scripts.population import attach_populations, download_blocks

    s = settings()
    raw = {t: download(s.socrata_domain, LAYERS[t], s.socrata_app_token) for t in AREA_TYPES}
    neighborhoods = normalise("neighborhood", raw["neighborhood"])
    collections = {
        "neighborhood": neighborhoods,
        "precinct": normalise("precinct", raw["precinct"]),
        "council_district": normalise("council_district", raw["council_district"],
                                      borough_of=borough_lookup(neighborhoods)),
    }
    covered = attach_populations(collections, download_blocks())
    log.info("residents covered per layer: %s", covered)
    counts = {}
    for area_type, coll in collections.items():
        key = LAYERS[area_type].key
        storage.put_bytes(f"boundaries/full/{key}", json.dumps(coll).encode(),
                          "application/geo+json")
        storage.put_bytes(f"boundaries/{key}", json.dumps(simplify(coll)).encode(),
                          "application/geo+json")
        counts[area_type] = len(coll["features"])
    log.info("boundaries uploaded: %s", counts)
    return counts


def load_boundaries(full: bool = True) -> dict[str, dict]:
    from nyc_crime_scripts import storage

    prefix = "boundaries/full/" if full else "boundaries/"
    out = {}
    for area_type, layer in LAYERS.items():
        coll = storage.get_json(prefix + layer.key)
        if coll is None:
            raise RuntimeError(f"{prefix}{layer.key} missing in MinIO: run refresh_boundaries")
        out[area_type] = coll
    return out


def area_rows(collections: dict[str, dict]) -> dict[str, list[dict]]:
    """Name lookup rows per area type (loaded into Postgres and the graph)."""
    return {
        t: [dict(f["properties"]) for f in coll["features"]] for t, coll in collections.items()
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    refresh_boundaries()
