"""A small made-up New York: every precinct, council districts that cross borough lines, records
with no location, attempted crimes, subway crimes and areas with nothing. Deterministic.

`load(cur)` writes it to a scratch PostgreSQL; `reference.py` counts it in plain Python.
"""

from __future__ import annotations

import csv
import datetime as dt
import random
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
TODAY, THROUGH = dt.date(2026, 12, 31), dt.date(2026, 11, 27)
CTX = {"today": TODAY.isoformat(), "data_through": THROUGH.isoformat(), "data_through_year": 2026,
       "latest_full_year": 2025, "window_start": "2021-01-01", "graph_ok": True,
       "graph_through": THROUGH.isoformat(), "graph_stale": False, "dataset_version": "made-up"}
PRECINCTS = {
    "Manhattan": [1, 5, 6, 7, 9, 10, 13, 14, 17, 18, 19, 20, 22, 23, 24, 25, 26, 28, 30, 32, 33, 34],
    "Bronx": [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52],
    "Brooklyn": [60, 61, 62, 63, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79, 81, 83, 84, 88, 90, 94],
    "Queens": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116],
    "Staten Island": [120, 121, 122, 123]}
BORO_OF = {p: b for b, ps in PRECINCTS.items() for p in ps}
DISTRICTS = {"Manhattan": range(1, 11), "Bronx": range(11, 19), "Queens": range(19, 33),
             "Brooklyn": range(33, 49), "Staten Island": range(49, 52)}
DISTRICT_HOME = {d: b for b, ds in DISTRICTS.items() for d in ds}
PREFIX = {"MN": "Manhattan", "BX": "Bronx", "BK": "Brooklyn", "QN": "Queens", "SI": "Staten Island"}
TYPES = [("Robbery", "Violent", "Felony", 14), ("Burglary", "Property", "Felony", 14),
         ("Felony Assault", "Violent", "Felony", 10), ("Misdemeanor Assault", "Violent", "Misdemeanor", 12),
         ("Murder", "Violent", "Felony", 2), ("Grand Larceny", "Property", "Felony", 14),
         ("Petit Larceny", "Property", "Misdemeanor", 20), ("Harassment", "Public order", "Violation", 14)]
AGES = ["<18", "18-24", "25-44", "45-64", "65+"]
BORDERS = {("precinct", 75): [73, 81, 83, 102, 103, 104, 106], ("precinct", 40): [25, 41, 42, 44],
           ("neighborhood", "QN0103"): ["QN0101", "QN0102", "QN0104"]}


def _hoods() -> dict[str, str]:
    path = HERE.parents[1] / "src/nyc_crime_rag/knowledge/nta_names.csv"
    with path.open() as f:
        return {r[0]: r[1] for r in csv.reader(f) if r and r[0][:2] in PREFIX}


HOODS = _hoods()
RESIDENTIAL = {c for c in HOODS if int(c[4:]) < 60 and int(c[2:4]) < 50}


@dataclass(frozen=True)
class Crime:
    at: dt.datetime
    type: str
    category: str
    law: str
    completed: bool
    borough: str | None
    precinct: int | None
    hood: str | None
    district: int | None
    subway: bool


@dataclass(frozen=True)
class Arrest:
    at: dt.date
    type: str
    category: str
    law: str
    borough: str
    precinct: int
    hood: str
    district: int
    age: str
    sex: str


@dataclass(frozen=True)
class Shooting:
    at: dt.date
    hour: int
    borough: str
    precinct: int
    hood: str
    district: int
    victims: int | None


@dataclass(frozen=True)
class Person:
    year: int
    type: str
    category: str
    precinct: int
    borough: str
    role: str
    age: str
    sex: str
    n: int


def _cells(rnd: random.Random) -> list[tuple]:
    out = []
    for b, ps in PRECINCTS.items():
        hoods = sorted(c for c in HOODS if PREFIX[c[:2]] == b and c in RESIDENTIAL)
        for i, p in enumerate(ps):
            if p == 22:  # Central Park: a real precinct with almost no records
                continue
            for j in range(2):
                out.append((b, p, hoods[(i * 2 + j) % len(hoods)], list(DISTRICTS[b])[(i + j) % len(DISTRICTS[b])]))
    # the districts that cross a borough line, and a neighborhood shared by two districts
    out += [("Bronx", 40, "BX0101", 8), ("Bronx", 44, "BX0402", 8), ("Manhattan", 25, "MN1101", 8),
            ("Manhattan", 23, "MN1101", 8), ("Queens", 104, "QN0502", 34), ("Brooklyn", 83, "BK0401", 34),
            ("Brooklyn", 75, "BK0501", 37), ("Brooklyn", 75, "BK0502", 42), ("Queens", 102, "QN0901", 37),
            ("Bronx", 52, "BX0702", 10), ("Manhattan", 34, "MN1201", 10), ("Queens", 114, "QN0103", 5),
            ("Manhattan", 19, "MN0801", 5), ("Queens", 114, "QN0103", 22), ("Queens", 114, "QN0102", 22),
            ("Brooklyn", 60, "BK1301", 50), ("Staten Island", 122, "SI0201", 50), ("Queens", 100, "QN1401", 32),
            ("Brooklyn", 63, "BK1803", 32), ("Queens", 114, "QN0101", 22), ("Queens", 114, "QN0104", 26)] * 3
    return [c for c in out if c[2] in HOODS]


def build() -> dict:
    rnd = random.Random(20261231)
    cells, weights = _cells(rnd), None
    weights = [rnd.randint(1, 9) for _ in cells]
    start, span = dt.date(2021, 1, 1), (THROUGH - dt.date(2021, 1, 1)).days
    crimes, arrests, shots, people = [], [], [], []
    picks = rnd.choices(cells, weights, k=45000)
    kinds = rnd.choices(TYPES, [t[3] for t in TYPES], k=45000)
    for i, ((b, p, h, d), (t, cat, law, _w)) in enumerate(zip(picks, kinds, strict=True)):
        day = start + dt.timedelta(days=rnd.randrange(span + 1))
        at = dt.datetime(day.year, day.month, day.day, rnd.randrange(24))
        lost = i % 97
        where = (b, p, h, d) if lost > 2 else (None, None, None, None) if lost == 0 else \
            (b, None, None, None) if lost == 1 else (b, p, None, d)
        crimes.append(Crime(at, t, cat, law, rnd.random() > 0.12, *where, rnd.random() < 0.08))
        if rnd.random() < 0.35:
            arrests.append(Arrest(day, t, cat, law, b, p, h, d, rnd.choice(AGES), rnd.choice("MFM")))
        if rnd.random() < 0.05:
            shots.append(Shooting(day, at.hour, b, p, h, d, rnd.randint(1, 3) if day.year <= 2024 else None))
    for y in range(2021, 2027):
        for b, ps in PRECINCTS.items():
            for p in ps[:6]:
                for t, cat, _law, _w in TYPES:
                    people += [Person(y, t, cat, p, b, role, age, sex, rnd.randint(0, 9))
                               for role in ("victim", "suspect") for age in AGES for sex in ("Male", "Female")]
    stations = [(y, f"Station {i}", rnd.choice(["Manhattan", "Bronx", "Brooklyn", "Queens"]) if y == 2021 else None,
                 rnd.randint(2 * 10**6, 10**7), rnd.randint(0, 200)) for y in range(2021, 2027) for i in range(12)]
    home = {s[1]: s[2] for s in stations if s[2]}
    stations = [(y, n, home[n], r, c) for y, n, _b, r, c in stations]
    return {"crimes": crimes, "arrests": arrests, "shootings": shots, "people": people, "stations": stations,
            "population": {**{("precinct", p): 30000 + 700 * p for p in BORO_OF},
                           **{("council_district", d): 160000 + 100 * d for d in DISTRICT_HOME},
                           **{("neighborhood", c): (20000 + 37 * i if c in RESIDENTIAL else 0)
                              for i, c in enumerate(sorted(HOODS))}}}


WORLD = build()


def name(kind: str, v) -> str:
    if kind == "precinct":
        return "Midtown South Precinct" if v == 14 else f"{v}{_th(v)} Precinct"
    return HOODS[v] if kind == "neighborhood" else f"Council District {v}" if kind == "council_district" else v


def _th(n: int) -> str:
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


WEEK = (dt.date(2026, 12, 21), dt.date(2026, 12, 27))
SCHEMA = """
DROP TABLE IF EXISTS crime_incidents, arrests, shooting_incidents, complaint_demographics,
  precinct_names, council_district_names, neighborhood_names, subway_station_stats, compstat_weekly;
CREATE TABLE crime_incidents ("INCIDENT_DATE" timestamp, "YEAR" int, "CRIME_TYPE_CLEAN" text,
  "CRIME_CATEGORY" text, "LAW_CATEGORY" text, "COMPLETED" boolean, "BOROUGH" text,
  "PRECINCT" int, "NTA_CODE" text, "COUNCIL_DISTRICT" int, "PREMISES" text);
CREATE TABLE arrests ("ARREST_DATE" date, "YEAR" int, "CRIME_TYPE_CLEAN" text,
  "CRIME_CATEGORY" text, "LAW_CATEGORY" text, "BOROUGH" text, "PRECINCT" int, "NTA_CODE" text,
  "COUNCIL_DISTRICT" int, "AGE_GROUP" text, "PERP_SEX" text);
CREATE TABLE shooting_incidents (occur_date date, year int, hour int, borough text,
  precinct int, nta_code text, council_district int, victims int);
CREATE TABLE complaint_demographics (year int, crime_type_clean text, crime_category text,
  precinct int, borough text, role text, age_group text, sex text, race text, complaints int);
CREATE TABLE precinct_names (precinct_id int, precinct_name text, borough text, population int);
CREATE TABLE council_district_names (council_district_id int, council_district_name text,
  borough text, population int);
CREATE TABLE neighborhood_names (nta_code text, nta_name text, borough text, nta_type text, population int);
CREATE TABLE subway_station_stats (year int, station_complex text, borough text,
  ridership bigint, complaints int, per_million_riders double precision);
CREATE TABLE compstat_weekly (week_start date, week_end date, year int, area_type text, area_id text,
  area_name text, category text, week int, week_prev int, d28 int, d28_prev int, ytd int, ytd_prev int);
"""
COMPSTAT = [(end, kind, key, label, cat, 7 * k + i + (end.day % 5))
            for end in (dt.date(2026, 12, 20), WEEK[1])
            for k, (kind, key, label) in enumerate([("city", "city", "Citywide"), ("precinct", "75", "75th Precinct"),
                                                    ("precinct", "40", "40th Precinct"),
                                                    ("patrol_borough", "pbbn", "Brooklyn North")], 1)
            for i, cat in enumerate(("Murder", "Robbery", "Burglary", "Total major felonies"))]


def load(cur) -> None:
    w = WORLD
    cur.execute(SCHEMA)

    def copy(table: str, rows) -> None:
        with cur.copy(f"COPY {table} FROM STDIN") as c:
            for r in rows:
                c.write_row(r)
    copy("crime_incidents", ((c.at, c.at.year, c.type, c.category, c.law, c.completed, c.borough, c.precinct, c.hood,
                              c.district, "TRANSIT - NYC SUBWAY" if c.subway else "STREET") for c in w["crimes"]))
    copy("arrests", ((a.at, a.at.year, a.type, a.category, a.law, a.borough, a.precinct, a.hood, a.district, a.age,
                      a.sex) for a in w["arrests"]))
    copy("shooting_incidents", ((s.at, s.at.year, s.hour, s.borough, s.precinct, s.hood, s.district, s.victims)
                                for s in w["shootings"]))
    copy("complaint_demographics", ((p.year, p.type, p.category, p.precinct, p.borough, p.role, p.age, p.sex, "UNKNOWN",
                                     p.n) for p in w["people"]))
    pop = w["population"]
    copy("precinct_names", ((p, name("precinct", p), b, pop["precinct", p]) for p, b in BORO_OF.items()))
    copy("council_district_names", ((d, name("council_district", d), b, pop["council_district", d])
                                    for d, b in DISTRICT_HOME.items()))
    copy("neighborhood_names", ((c, n, PREFIX[c[:2]], "residential" if c in RESIDENTIAL else "park",
                                 pop["neighborhood", c]) for c, n in HOODS.items()))
    copy("subway_station_stats", ((y, n, b, r, c, 1e6 * c / r) for y, n, b, r, c in w["stations"]))
    copy("compstat_weekly", ((end - dt.timedelta(days=6), end, 2026, kind, key, label, cat, n, n + 1, 4 * n, 4 * n + 1,
                              50 * n, 50 * n + 1) for end, kind, key, label, cat, n in COMPSTAT))
