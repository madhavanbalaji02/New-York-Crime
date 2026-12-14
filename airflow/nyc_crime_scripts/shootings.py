"""Shooting incidents (Postgres table shooting_incidents), a separate NYPD dataset from complaints.

    5ucz-vwe8  Shootings (2006-Present)                    one row per incident, kept current
    833y-fsy8  NYPD Shooting Incident Data (Historic)      one row per VICTIM, archived after 2024,
                                                           with a murder flag

Incidents come from the current file. Victims and murders per incident are added from the
archive by INCIDENT_KEY, so they are known through 2024 and NULL after (the current file has no
victim details). Neighborhood and council district are assigned from the coordinates with the
same point-in-polygon lookup the pipeline uses for complaints (the current file publishes
latitude and longitude swapped: lat_lon() accepts either order); the precinct is NYPD's own.

The files are small (about 25,000 and 30,000 rows), so each run downloads them whole, but only
when the current file's version changed (state kept in MinIO), and swaps the table in.

    python -m nyc_crime_scripts.shootings [--force]
"""

from __future__ import annotations

import argparse
import logging

log = logging.getLogger(__name__)

CURRENT, ARCHIVE = "5ucz-vwe8", "833y-fsy8"
STATE_KEY = "state/shootings.json"
BOROUGHS = {"MANHATTAN": "Manhattan", "BRONX": "Bronx", "BROOKLYN": "Brooklyn",
            "QUEENS": "Queens", "STATEN ISLAND": "Staten Island"}

TABLE_SQL = """
CREATE TABLE shooting_incidents_new (
    incident_key text PRIMARY KEY,
    occur_date date NOT NULL,
    year integer NOT NULL,
    hour integer,
    borough text,
    precinct integer,
    nta_code text,
    council_district integer,
    location_type text,          -- e.g. MULTI DWELL - PUBLIC HOUS, STREET (loc_classfctn_desc)
    inside text,                 -- INSIDE | OUTSIDE (loc_of_occur_desc)
    victims integer,             -- from the archive; NULL after 2024
    murders integer,             -- victims killed (statistical murder flag); NULL after 2024
    latitude double precision,
    longitude double precision
);
"""
INDEXES = {"idx_sh_year": "(year)", "idx_sh_precinct_year": "(precinct, year)",
           "idx_sh_nta_year": "(nta_code, year)"}
COLUMNS = ("incident_key", "occur_date", "year", "hour", "borough", "precinct", "nta_code",
           "council_district", "location_type", "inside", "victims", "murders", "latitude",
           "longitude")


def _all_rows(api, dataset: str, select: str) -> list[dict]:
    rows: list[dict] = []
    while True:
        page = api._get(f"{api.base}/resource/{dataset}.json", {
            "$select": select, "$order": ":id", "$limit": 50_000, "$offset": len(rows)}).json()
        rows += page
        if len(page) < 50_000:
            return rows


def _float(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f != 0 else None


def _int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def lat_lon(r: dict) -> tuple[float | None, float | None]:
    """(latitude, longitude). The current file publishes them swapped (latitude -73.94,
    longitude 40.69); accept either order, telling them apart by NYC's ranges."""
    a, b = _float(r.get("latitude")), _float(r.get("longitude"))
    if a is None or b is None:
        return None, None
    if 40 <= a <= 41.5 and -75 <= b <= -73:
        return a, b
    if 40 <= b <= 41.5 and -75 <= a <= -73:
        return b, a
    return None, None


def victims_by_incident(archive: list[dict]) -> dict[str, tuple[int, int]]:
    """incident_key -> (victims, murders) from the one-row-per-victim archive."""
    out: dict[str, list[int]] = {}
    for r in archive:
        key = r.get("incident_key")
        if not key:
            continue
        v = out.setdefault(key, [0, 0])
        v[0] += 1
        v[1] += str(r.get("statistical_murder_flag", "")).strip().lower() in ("true", "y", "1")
    return {k: (v[0], v[1]) for k, v in out.items()}


def build_rows(current: list[dict], victims: dict[str, tuple[int, int]],
               nta_index, council_index) -> list[tuple]:
    seen: set[str] = set()
    keep = []
    for r in current:
        key, day = r.get("incident_key"), (r.get("occur_date") or "")[:10]
        if not key or not day or key in seen:
            continue
        seen.add(key)
        keep.append(r)
    coords = [lat_lon(r) for r in keep]
    lat = [c[0] for c in coords]
    lon = [c[1] for c in coords]
    lat_arr = [x if x is not None else float("nan") for x in lat]
    lon_arr = [x if x is not None else float("nan") for x in lon]
    ntas = nta_index.lookup(lat_arr, lon_arr)
    councils = council_index.lookup(lat_arr, lon_arr)
    rows = []
    for r, la, lo, nta, council in zip(keep, lat, lon, ntas, councils, strict=True):
        day = r["occur_date"][:10]
        hour = _int((r.get("occur_time") or "")[:2])
        vict, murd = victims.get(r["incident_key"], (None, None))
        rows.append((r["incident_key"], day, int(day[:4]), hour,
                     BOROUGHS.get((r.get("boro") or "").strip().upper()),
                     _int(r.get("precinct")), nta, _int(council),
                     (r.get("loc_classfctn_desc") or None), (r.get("loc_of_occur_desc") or None),
                     vict, murd, la, lo))
    return rows


def load(conn, rows: list[tuple]) -> None:
    conn.execute("DROP TABLE IF EXISTS shooting_incidents_new")
    conn.execute(TABLE_SQL)
    with conn.cursor() as cur, cur.copy(
            f"COPY shooting_incidents_new ({', '.join(COLUMNS)}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
    for idx, cols in INDEXES.items():
        conn.execute(f"DROP INDEX IF EXISTS {idx}_new")
        conn.execute(f"CREATE INDEX {idx}_new ON shooting_incidents_new {cols}")
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS shooting_incidents")
        conn.execute("ALTER TABLE shooting_incidents_new RENAME TO shooting_incidents")
        for idx in INDEXES:
            conn.execute(f"ALTER INDEX {idx}_new RENAME TO {idx}")
    conn.execute("ANALYZE shooting_incidents")


def refresh(force: bool = False) -> dict:
    import json

    import psycopg

    from nyc_crime_scripts import storage
    from nyc_crime_scripts.boundaries import AreaIndex, load_boundaries
    from nyc_crime_scripts.bronze.ingest_socrata import Socrata
    from nyc_crime_scripts.config import settings

    s = settings()
    api = Socrata(s.socrata_domain, s.socrata_app_token)
    version = api.version(CURRENT)
    state = storage.get_json(STATE_KEY) or {}
    if not force and state.get("version") == version:
        log.info("shootings unchanged (version %s)", version)
        return {"refreshed": False, "version": version}

    current = _all_rows(api, CURRENT, "incident_key, occur_date, occur_time, boro, precinct, "
                        "loc_of_occur_desc, loc_classfctn_desc, latitude, longitude")
    archive = _all_rows(api, ARCHIVE, "incident_key, statistical_murder_flag")
    collections = load_boundaries(full=True)
    rows = build_rows(current, victims_by_incident(archive),
                      AreaIndex(collections["neighborhood"]),
                      AreaIndex(collections["council_district"]))
    with psycopg.connect(s.pg_conninfo(), autocommit=True) as conn:
        load(conn, rows)
    storage.put_bytes(STATE_KEY, json.dumps({"version": version}).encode(), "application/json")
    located = sum(1 for r in rows if r[6])
    log.info("shooting_incidents loaded: %d incidents (%d in a neighborhood)", len(rows), located)
    return {"refreshed": True, "version": version, "incidents": len(rows), "located": located}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    refresh(force=p.parse_args().force)
