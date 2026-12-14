"""Resident population of every map area, from the 2020 Census, so crime can be shown per
resident instead of only as counts.

The Census Bureau's TIGERweb service publishes all 37,984 census blocks in the five boroughs
with their 2020 population (POP100) and an interior point. Each block is assigned to the
precinct, council district and neighborhood containing that point (the same AreaIndex
point-in-polygon lookup the pipeline uses for crimes), and the populations are summed. Blocks
are small (a city block), so splitting one between two areas is rare and costs at most a few
hundred residents. No API key is needed and the figures are fixed until the 2030 Census.

Areas with almost nobody living in them (parks, airports, cemeteries) still get a population,
but a rate for them is not meaningful: see MIN_RATE_POPULATION.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

TIGERWEB_BLOCKS = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
                   "Tracts_Blocks/MapServer/12/query")
# State 36 (New York); Bronx, Kings (Brooklyn), New York (Manhattan), Queens, Richmond (Staten
# Island).
NYC_COUNTIES = ("005", "047", "061", "081", "085")
PAGE = 10_000

# Below this many residents a per-resident rate is noise (a park with 12 residents and 300
# complaints would top the city). The API and the map show no rate for such areas.
MIN_RATE_POPULATION = 1_000


def download_blocks(session=None) -> list[dict]:
    """[{geoid, population, lat, lon}] for every 2020 census block in NYC."""
    import requests

    http = session or requests.Session()
    where = "STATE='36' AND COUNTY IN ({})".format(",".join(f"'{c}'" for c in NYC_COUNTIES))
    blocks: list[dict] = []
    offset = 0
    while True:
        resp = http.get(TIGERWEB_BLOCKS, timeout=120, params={
            "where": where, "outFields": "GEOID,POP100,INTPTLAT,INTPTLON",
            "returnGeometry": "false", "orderByFields": "OBJECTID",
            "resultOffset": offset, "resultRecordCount": PAGE, "f": "json"})
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            raise RuntimeError(f"TIGERweb error: {body['error']}")
        for f in body.get("features", []):
            a = f["attributes"]
            blocks.append({"geoid": a["GEOID"], "population": int(a["POP100"] or 0),
                           "lat": float(a["INTPTLAT"]), "lon": float(a["INTPTLON"])})
        if not body.get("exceededTransferLimit") and len(body.get("features", [])) < PAGE:
            break
        offset += PAGE
    log.info("census blocks: %d, population %d", len(blocks),
             sum(b["population"] for b in blocks))
    return blocks


def area_populations(collection: dict, blocks: list[dict]) -> dict[str, int]:
    """area_id -> residents, summing the blocks whose interior point lies in the area.
    Every area in the collection is present, at 0 if no populated block falls in it."""
    from nyc_crime_scripts.boundaries import AreaIndex

    index = AreaIndex(collection)
    ids = index.lookup([b["lat"] for b in blocks], [b["lon"] for b in blocks])
    totals = {f["properties"]["area_id"]: 0 for f in collection["features"]}
    for area_id, block in zip(ids, blocks, strict=True):
        if area_id is not None:
            totals[area_id] += block["population"]
    return totals


def attach_populations(collections: dict[str, dict], blocks: list[dict]) -> dict[str, int]:
    """Sets properties.population on every feature, in place. Returns the residents each
    layer accounts for (a check that no layer lost a borough)."""
    covered = {}
    for area_type, coll in collections.items():
        pops = area_populations(coll, blocks)
        for f in coll["features"]:
            f["properties"]["population"] = pops[f["properties"]["area_id"]]
        covered[area_type] = sum(pops.values())
    return covered
