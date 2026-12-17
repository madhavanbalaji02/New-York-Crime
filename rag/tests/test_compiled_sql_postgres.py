"""Compiled SQL executed on a real PostgreSQL, checked against each eval case's truth query.

Opt-in: set RAG_TEST_PG_DSN to an EMPTY scratch database (it creates and fills its own tables
with deterministic synthetic data). Never point it at the real crime database. Example:

    docker run --rm -d --name rag-sql-test -e POSTGRES_PASSWORD=test -p 55432:5432 postgres:16-alpine
    RAG_TEST_PG_DSN=postgresql://postgres:test@localhost:55432/postgres uv run pytest \
        tests/test_compiled_sql_postgres.py
"""

import datetime as dt
import os
import random
from pathlib import Path

import pytest
import yaml
from plans import CASES, CTX, FOLLOW_UPS

from nyc_crime_rag import semantic
from nyc_crime_rag.compiler import Compiled, compile_plan

DSN = os.environ.get("RAG_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
EVAL = {c["id"]: c for c in yaml.safe_load(
    (Path(__file__).parents[1] / "src/nyc_crime_rag/evals/cases.yaml").read_text())}

SCHEMA = """
DROP TABLE IF EXISTS crime_incidents, arrests, shooting_incidents, complaint_demographics,
  precinct_names, council_district_names, neighborhood_names, subway_station_stats;
CREATE TABLE crime_incidents ("INCIDENT_DATE" timestamp, "YEAR" int, "CRIME_TYPE_CLEAN" text,
  "CRIME_CATEGORY" text, "LAW_CATEGORY" text, "COMPLETED" boolean, "BOROUGH" text,
  "PRECINCT" int, "NTA_CODE" text, "COUNCIL_DISTRICT" int, "PREMISES" text,
  "LATITUDE" double precision, "LONGITUDE" double precision);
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
CREATE TABLE neighborhood_names (nta_code text, nta_name text, borough text, nta_type text,
  population int);
CREATE TABLE subway_station_stats (year int, station_complex text, borough text,
  ridership bigint, complaints int, per_million_riders double precision);
"""
NTAS = [("BK0101", "Greenpoint", "Brooklyn", "residential", 40000),
        ("BK0302", "Bedford-Stuyvesant", "Brooklyn", "residential", 90000),
        ("BK5591", "Prospect Park", "Brooklyn", "park", 0),
        ("BX0101", "Mott Haven", "Bronx", "residential", 50000),
        ("BX2802", "Rikers Island", "Bronx", "Rikers Island", 7000),
        ("MN0502", "Midtown-Times Square", "Manhattan", "residential", 30000),
        ("MN1002", "Harlem (North)", "Manhattan", "residential", 80000),
        ("QN1201", "Jamaica", "Queens", "residential", 60000),
        ("QN8081", "John F. Kennedy International Airport", "Queens", "airport", 0),
        ("SI0101", "St. George", "Staten Island", "residential", 30000)]
PRECINCTS = {"Brooklyn": 75, "Bronx": 40, "Manhattan": 14, "Queens": 103, "Staten Island": 120}
COUNCIL = {"Brooklyn": 33, "Bronx": 17, "Manhattan": 3, "Queens": 27, "Staten Island": 49}
TYPES = [("Robbery", "Violent", "Felony"), ("Burglary", "Property", "Felony"),
         ("Felony Assault", "Violent", "Felony"), ("Murder", "Violent", "Felony"),
         ("Grand Larceny", "Property", "Felony"), ("Petit Larceny", "Property", "Misdemeanor"),
         ("Harassment", "Public order", "Violation")]
THROUGH = dt.date.fromisoformat(CTX["data_through"])


def _seed(cur) -> None:
    rnd = random.Random(20261217)
    cur.execute(SCHEMA)
    cur.executemany("INSERT INTO neighborhood_names VALUES (%s,%s,%s,%s,%s)", NTAS)
    cur.executemany("INSERT INTO precinct_names VALUES (%s,%s,%s,%s)",
                    [(p, f"{p}th Precinct", b, 100000 + p) for b, p in PRECINCTS.items()])
    cur.executemany("INSERT INTO council_district_names VALUES (%s,%s,%s,%s)",
                    [(c, f"Council District {c}", b, 150000 + c) for b, c in COUNCIL.items()])
    start = dt.date(2009, 1, 1)
    span = (THROUGH - start).days
    crimes, arrests, shots, demo = [], [], [], []
    for _ in range(12000):
        d = start + dt.timedelta(days=rnd.randrange(span + 1))
        nta, _name, boro, _kind, _pop = rnd.choice(NTAS)
        t, cat, law = rnd.choice(TYPES)
        crimes.append((dt.datetime(d.year, d.month, d.day, rnd.randrange(24)), d.year, t, cat,
                       law, rnd.random() > 0.1, boro, PRECINCTS[boro], nta, COUNCIL[boro],
                       "TRANSIT - NYC SUBWAY" if rnd.random() < 0.05 else "STREET",
                       40.7, -73.9))
        if rnd.random() < 0.4:
            arrests.append((d, d.year, t, cat, law, boro, PRECINCTS[boro], nta, COUNCIL[boro],
                            rnd.choice(["<18", "18-24", "25-44", "45-64", "65+"]),
                            rnd.choice(["M", "F"])))
        if rnd.random() < 0.05:
            shots.append((d, d.year, rnd.randrange(24), boro, PRECINCTS[boro], nta, COUNCIL[boro],
                          rnd.randint(1, 3) if d.year <= 2024 else None))
    cur.executemany("INSERT INTO crime_incidents VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    crimes)
    cur.executemany("INSERT INTO arrests VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", arrests)
    cur.executemany("INSERT INTO shooting_incidents VALUES (%s,%s,%s,%s,%s,%s,%s,%s)", shots)
    for year in range(2018, 2027):
        for t, cat, _law in TYPES:
            for boro, p in PRECINCTS.items():
                for role in ("victim", "suspect"):
                    for age in ("18-24", "25-44", "45-64"):
                        for sex in ("Male", "Female"):
                            demo.append((year, t, cat, p, boro, role, age, sex, "UNKNOWN",
                                         rnd.randint(0, 40)))
    cur.executemany("INSERT INTO complaint_demographics VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    demo)
    cur.executemany("INSERT INTO subway_station_stats VALUES (%s,%s,%s,%s,%s,%s)",
                    [(y, f"Station {i}", rnd.choice(list(PRECINCTS)), rnd.randint(10**6, 10**7),
                      rnd.randint(0, 200), None) for y in range(2018, 2027) for i in range(8)])
    cur.execute("UPDATE subway_station_stats SET per_million_riders = 1e6 * complaints / ridership")


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        _seed(c)
        yield c


def _compile(case_id: str) -> Compiled:
    raw, places, _route, _expect = CASES[case_id]
    plan = semantic.normalize(semantic.SemanticFields().model_dump()
                              | {"places": [], "crime_types": []} | raw,
                              raw["standalone_question"])
    if case_id in FOLLOW_UPS:  # the eval checks the SECOND turn
        message, follow, _ = FOLLOW_UPS[case_id]
        follow = semantic.normalize(semantic.SemanticFields().model_dump()
                                    | {"places": [], "crime_types": []} | follow, message)
        plan, changed = semantic.merge_follow_up(plan, follow, message)
        plan = semantic.normalize(plan, message)
        if "places" in changed:
            from plans import BROOKLYN
            places = [BROOKLYN]
    out = compile_plan(plan, places, CTX)
    assert isinstance(out, Compiled), case_id
    return out


def _rows(cur, sql, params=None) -> tuple[list[str], list[tuple]]:
    cur.execute(sql, params)
    return [d.name for d in cur.description], cur.fetchall()


def _norm(v):
    if isinstance(v, str):
        return v.removesuffix(" Precinct").strip().lower()
    return v


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]


@pytest.mark.parametrize("case_id", sorted(c for c, v in CASES.items() if v[3] == "sql"))
def test_compiled_sql_executes_and_matches_truth(cur, case_id):
    comp = _compile(case_id)
    cols, rows = _rows(cur, comp.sql, comp.params)  # executes: the "executable" metric
    truth = EVAL[case_id].get("truth_sql")
    if not truth:
        return
    # The eval's truth queries assume today's data; pin "this year" to the synthetic data.
    truth = truth.replace("(SELECT max(\"INCIDENT_DATE\")::date AS d FROM crime_incidents)",
                          f"(SELECT DATE '{THROUGH}' AS d)")
    _tcols, trows = _rows(cur, truth)
    expected = [_norm(r[0]) for r in trows]
    if EVAL[case_id]["check"] == "top_set":
        got = [_norm(r[0]) for r in rows]
        if cols[0] == "month":
            got = [MONTHS[int(m) - 1] for m in got]
        # Like the live eval's top_set check: the same members (synthetic data has ties).
        assert set(got[:len(expected)]) == set(expected) or \
            len(set(got[:len(expected)]) & set(expected)) >= EVAL[case_id].get("min_hits", len(expected)), \
            (got, expected)
        return
    value_col = {"robbery_change_2023_2024": "percent_change",
                 "ytd_this_year": "later_complaints",
                 "brooklyn_rate_2024": "per_100k_residents",
                 "robbery_victims_25_44_2024": "share_pct",
                 "subway_riders_2025": "per_million_riders"}.get(case_id)
    if case_id == "murders_by_year_trend":
        got = [r[1] for r in rows if r[0] == 2020]
    else:
        idx = cols.index(value_col) if value_col else len(cols) - 1
        got = [r[idx] for r in rows]
    assert float(got[0]) == pytest.approx(float(expected[0]), abs=0.051), (case_id, got, expected)


def test_rate_rankings_exclude_parks_airports_and_rikers(cur):
    raw = {"intent": "data", "standalone_question": "Which neighborhoods are the safest?",
           "dimensions": ["neighborhood"], "places": [], "crime_types": [],
           "time_start": "2024-01-01", "time_end": "2024-12-31"}
    plan = semantic.normalize(semantic.SemanticFields().model_dump() | raw,
                              raw["standalone_question"])
    comp = compile_plan(plan, [], CTX)
    _cols, rows = _rows(cur, comp.sql, comp.params)
    names = {r[0] for r in rows}
    assert names and not names & {"Prospect Park", "Rikers Island",
                                  "John F. Kennedy International Airport"}


def test_june_to_august_trend_returns_exactly_those_months(cur):
    raw = {"intent": "data", "standalone_question": "Robberies by month, June to August 2024",
           "metric": "trend", "time_grain": "month", "crime_types": ["Robbery"], "places": [],
           "time_start": "2024-06-01", "time_end": "2024-08-31"}
    plan = semantic.normalize(semantic.SemanticFields().model_dump() | raw,
                              raw["standalone_question"])
    comp = compile_plan(plan, [], CTX)
    _cols, rows = _rows(cur, comp.sql, comp.params)
    assert [r[0] for r in rows] == [6, 7, 8]


def _plan(q: str, **kw) -> dict:
    raw = {"intent": "data", "standalone_question": q, "places": [], "crime_types": []} | kw
    return semantic.normalize(semantic.SemanticFields().model_dump() | raw, q)


def _borough(name: str) -> dict:
    return {"primary": {"area_type": "borough", "id": name, "name": name}}


def test_crime_type_share_matches_an_independent_query(cur):
    plan = _plan("What share of complaints in Brooklyn were robberies in 2024?", metric="share",
                 crime_types=["Robbery"], time_start="2024-01-01", time_end="2024-12-31")
    comp = compile_plan(plan, [_borough("Brooklyn")], CTX)
    cols, rows = _rows(cur, comp.sql, comp.params)
    assert cols == ["matching", "all_complaints", "share_pct"]
    _c, truth = _rows(cur, """
        SELECT count(*) FILTER (WHERE "CRIME_TYPE_CLEAN" = 'Robbery'), count(*),
               round(100.0 * count(*) FILTER (WHERE "CRIME_TYPE_CLEAN" = 'Robbery')
                     / NULLIF(count(*), 0), 1)
        FROM crime_incidents WHERE "YEAR" = 2024 AND "BOROUGH" = 'Brooklyn'""")
    assert tuple(rows[0]) == tuple(truth[0]) and truth[0][1] > truth[0][0] > 0


def test_multi_area_blocks_name_their_columns_and_label_each_area(cur):
    from nyc_crime_rag.tools.guards import check_sql

    plan = _plan("Compare Brooklyn and Queens robberies in 2024", crime_types=["Robbery"],
                 time_start="2024-01-01", time_end="2024-12-31")
    comp = compile_plan(plan, [_borough("Brooklyn"), _borough("Queens")], CTX)
    assert "q.*" not in comp.sql
    check_sql(comp.sql)  # passes the same read-only guard as LLM-written SQL
    cols, rows = _rows(cur, comp.sql, comp.params)
    assert cols[0] == "area" and [r[0] for r in rows] == ["Brooklyn", "Queens"]
    for area, count in rows:
        _c, truth = _rows(cur, """SELECT count(*) FROM crime_incidents WHERE "YEAR" = 2024
                                  AND "CRIME_TYPE_CLEAN" = 'Robbery' AND "BOROUGH" = %s""",
                          (area,))
        assert count == truth[0][0]
