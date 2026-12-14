"""Crime per subway rider, by station (Postgres table subway_station_stats).

    ridership  MTA Subway Station Monthly Ridership (data.ny.gov ak4z-sape), summed per station
               complex and year on the server: about 430 complexes x 9 years
    crime      complaints in crime_incidents whose premises is 'TRANSIT - NYC SUBWAY', each
               assigned to the nearest station complex within MAX_DISTANCE_M of its coordinates

NYPD's complaint file names a station (STATION_NAME) but without its line, and many names repeat
("125 STREET" is four different stations), so the match is by location instead: the MTA
publishes each complex's coordinates. Crime on trains between stations is recorded where the
complaint was taken, usually the next station, which is the honest reading of "crime at this
station". Complaints farther than MAX_DISTANCE_M from any station stay unassigned.

Years run from FIRST_YEAR (ridership starts February 2017). NYPD data lags the MTA's by a
quarter or more, so both sides stop at the latest complaint month: the current year's rate then
compares the same months of crime and of riders.

    python -m nyc_crime_scripts.subway
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

log = logging.getLogger(__name__)

RIDERSHIP = "ak4z-sape"
NY_DOMAIN = "data.ny.gov"
FIRST_YEAR = 2018
MAX_DISTANCE_M = 400
SUBWAY_PREMISES = "TRANSIT - NYC SUBWAY"
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 84_300.0  # at NYC's latitude (cos 40.7 deg x 111,320 m)

TABLE_SQL = """
CREATE TABLE subway_station_stats_new (
    year integer NOT NULL,
    station_complex_id text NOT NULL,
    station_complex text NOT NULL,
    borough text,
    latitude double precision,
    longitude double precision,
    months integer NOT NULL,       -- months of ridership counted (12, or fewer this year)
    ridership bigint NOT NULL,
    complaints integer NOT NULL,
    felonies integer NOT NULL,
    per_million_riders double precision,
    PRIMARY KEY (year, station_complex_id)
);
"""
COLUMNS = ("year", "station_complex_id", "station_complex", "borough", "latitude", "longitude",
           "months", "ridership", "complaints", "felonies", "per_million_riders")


def nearest(stations: list[dict], lat: np.ndarray, lon: np.ndarray) -> list[str | None]:
    """Station complex id nearest to each point, or None beyond MAX_DISTANCE_M."""
    from scipy.spatial import cKDTree

    xy = np.column_stack([[s["lon"] * M_PER_DEG_LON for s in stations],
                          [s["lat"] * M_PER_DEG_LAT for s in stations]])
    tree = cKDTree(xy)
    dist, idx = tree.query(np.column_stack([lon * M_PER_DEG_LON, lat * M_PER_DEG_LAT]))
    ids = [s["id"] for s in stations]
    return [ids[i] if d <= MAX_DISTANCE_M else None for d, i in zip(dist, idx, strict=True)]


def ridership(api, through_month: str) -> tuple[list[dict], dict[tuple[int, str], dict]]:
    """(stations, {(year, id): {riders, months}}), months up to through_month (YYYY-MM-01)."""
    rows = api._get(f"https://{NY_DOMAIN}/resource/{RIDERSHIP}.json", {
        "$select": "date_extract_y(month) AS year, station_complex_id, station_complex, "
                   "borough, sum(ridership) AS riders, count(distinct month) AS months, "
                   "avg(latitude) AS lat, avg(longitude) AS lon",
        "$where": f"month >= '{FIRST_YEAR}-01-01T00:00:00' AND month <= '{through_month}'",
        "$group": "year, station_complex_id, station_complex, borough",
        "$limit": 100_000,
    }).json()
    stations: dict[str, dict] = {}
    by_year: dict[tuple[int, str], dict] = {}
    for r in rows:
        if not r.get("lat") or not r.get("lon"):
            continue
        sid = r["station_complex_id"]
        stations[sid] = {"id": sid, "name": r["station_complex"], "borough": r.get("borough"),
                         "lat": float(r["lat"]), "lon": float(r["lon"])}
        by_year[(int(r["year"]), sid)] = {"riders": int(float(r["riders"])),
                                          "months": int(r["months"])}
    return list(stations.values()), by_year


def build_rows(stations: list[dict], riders: dict[tuple[int, str], dict],
               complaints: list[tuple[int, float, float, bool]]) -> list[tuple]:
    """complaints: (year, lat, lon, is_felony) -> one row per station and year with riders."""
    counts: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0])
    if complaints:
        arr = np.array([(c[1], c[2]) for c in complaints], dtype=float)
        for c, sid in zip(complaints, nearest(stations, arr[:, 0], arr[:, 1]), strict=True):
            if sid is not None:
                k = counts[(c[0], sid)]
                k[0] += 1
                k[1] += bool(c[3])
    by_id = {s["id"]: s for s in stations}
    rows = []
    for (year, sid), r in sorted(riders.items()):
        s = by_id[sid]
        n, fel = counts.get((year, sid), (0, 0))
        rate = round(n / r["riders"] * 1_000_000, 2) if r["riders"] > 0 else None
        rows.append((year, sid, s["name"], s["borough"], s["lat"], s["lon"], r["months"],
                     r["riders"], n, fel, rate))
    return rows


def load(conn, rows: list[tuple]) -> None:
    conn.execute("DROP TABLE IF EXISTS subway_station_stats_new")
    conn.execute(TABLE_SQL)
    with conn.cursor() as cur, cur.copy(
            f"COPY subway_station_stats_new ({', '.join(COLUMNS)}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS subway_station_stats")
        conn.execute("ALTER TABLE subway_station_stats_new RENAME TO subway_station_stats")
        conn.execute("ALTER INDEX subway_station_stats_new_pkey "
                     "RENAME TO subway_station_stats_pkey")


def refresh() -> dict:
    import psycopg

    from nyc_crime_scripts.bronze.ingest_socrata import Socrata
    from nyc_crime_scripts.config import settings

    s = settings()
    with psycopg.connect(s.pg_conninfo()) as conn:
        latest = conn.execute(
            'SELECT max("INCIDENT_DATE")::date FROM crime_incidents').fetchone()[0]
        complaints = conn.execute(
            'SELECT "YEAR", "LATITUDE", "LONGITUDE", "LAW_CATEGORY" = \'Felony\' '
            'FROM crime_incidents WHERE "PREMISES" = %s AND "YEAR" >= %s '
            'AND "LATITUDE" IS NOT NULL AND "LONGITUDE" IS NOT NULL '
            'AND "INCIDENT_DATE" < date_trunc(\'month\', %s::date) + interval \'1 month\'',
            (SUBWAY_PREMISES, FIRST_YEAR, latest)).fetchall()
    # Both sides end with the latest complaint month (NYPD lags the MTA).
    through = latest.replace(day=1).isoformat() + "T00:00:00"
    api = Socrata(NY_DOMAIN, "")  # the NYC token is for data.cityofnewyork.us only
    stations, riders = ridership(api, through)
    rows = build_rows(stations, riders, complaints)
    with psycopg.connect(s.pg_conninfo(), autocommit=True) as conn:
        load(conn, rows)
    assigned = sum(r[8] for r in rows)
    log.info("subway_station_stats: %d station-years, %d stations, %d of %d subway complaints "
             "assigned to a station", len(rows), len(stations), assigned, len(complaints))
    return {"station_years": len(rows), "stations": len(stations), "assigned": assigned,
            "subway_complaints": len(complaints)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    refresh()
