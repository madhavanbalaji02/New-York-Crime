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


# ── rate comparison: counts and rates for both periods, per neighborhood ────────────────

RATE_CHANGE_Q = (
    "Which five NYC neighborhoods had the lowest overall crime complaint rate per 100,000 "
    "residents in 2024? Exclude parks, cemeteries, airports, Rikers Island, and areas with fewer "
    "than 1,000 residents. For every neighborhood, show the 2024 complaint count, population, "
    "calculated rate, its 2023 rate, and the percentage change between 2023 and 2024. Rank them "
    "by the 2024 rate from lowest to highest.")
# Extra areas: one with complaints only in 2024 (earlier rate zero), one residential area with
# no complaints at all (a real zero in both covered years), one too small for a rate, one
# cemetery. Removed again after the tests.
EXTRA_NTAS = [("QN9901", "Zero Earlier Heights", "Queens", "residential", 200000),
              ("SI9902", "Quiet Hollow", "Staten Island", "residential", 3000),
              ("BK9903", "Tiny Hamlet", "Brooklyn", "residential", 500),
              ("QN9904", "Test Cemetery", "Queens", "cemetery", 5000)]
EXCLUDED = {"Prospect Park", "Rikers Island", "John F. Kennedy International Airport",
            "Tiny Hamlet", "Test Cemetery"}


@pytest.fixture
def rate_areas(cur):
    cur.executemany("INSERT INTO neighborhood_names VALUES (%s,%s,%s,%s,%s)", EXTRA_NTAS)
    cur.executemany(
        "INSERT INTO crime_incidents VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        [(dt.datetime(2024, 5, d, 12), 2024, "Robbery", "Violent", "Felony", True, "Queens",
          103, "QN9901", 27, "STREET", 40.7, -73.9) for d in (3, 9)])
    yield
    codes = [n[0] for n in EXTRA_NTAS]
    cur.execute('DELETE FROM crime_incidents WHERE "NTA_CODE" = ANY(%s)', (codes,))
    cur.execute("DELETE FROM neighborhood_names WHERE nta_code = ANY(%s)", (codes,))


def _rate_change_plan(q: str = RATE_CHANGE_Q, **kw) -> dict:
    return _plan(q, metric="rate_per_100k", dimensions=["neighborhood"], top_n=5,
                 time_start="2023-01-01", time_end="2024-12-31", **kw)


def _round1(x):
    from decimal import ROUND_HALF_UP, Decimal
    return None if x is None else Decimal(x).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def _truth_rates(cur, years=(2023, 2024), borough=None) -> list[dict]:
    """Independently: per eligible neighborhood, each year's count, rate and the rate change."""
    from decimal import Decimal

    _c, rows = _rows(cur, """
        SELECT nn.nta_name, nn.population,
               count(ci."NTA_CODE") FILTER (WHERE ci."YEAR" = %(y0)s) AS c0,
               count(ci."NTA_CODE") FILTER (WHERE ci."YEAR" = %(y1)s) AS c1
        FROM neighborhood_names nn
        LEFT JOIN crime_incidents ci ON ci."NTA_CODE" = nn.nta_code
                                     AND ci."YEAR" IN (%(y0)s, %(y1)s)
        WHERE nn.population >= 1000 AND nn.nta_type = 'residential'
          AND (%(b)s::text IS NULL OR nn.borough = %(b)s)
        GROUP BY nn.nta_name, nn.population""", {"y0": years[0], "y1": years[1], "b": borough})
    out = []
    for name, pop, c0, c1 in rows:
        r0, r1 = Decimal(100000) * c0 / pop, Decimal(100000) * c1 / pop
        out.append({"neighborhood": name, "population": pop, "earlier_complaints": c0,
                    "later_complaints": c1, "r0": r0, "r1": r1,
                    "earlier_per_100k_residents": _round1(r0),
                    "later_per_100k_residents": _round1(r1),
                    "rate_percent_change": None if c0 == 0 else _round1(100 * (r1 - r0) / r0)})
    return out


def test_rate_comparison_matches_an_independent_truth_query(cur, rate_areas):
    comp = compile_plan(_rate_change_plan(), [], CTX)
    cols, rows = _rows(cur, comp.sql, comp.params)
    got = [dict(zip(cols, r, strict=True)) for r in rows]
    truth = _truth_rates(cur)
    assert len(truth) >= 5 and len(got) == 5  # exactly five when five areas are eligible
    expected = sorted(truth, key=lambda t: (t["r1"], t["neighborhood"]))[:5]
    assert [g["neighborhood"] for g in got] == [e["neighborhood"] for e in expected]
    for g, e in zip(got, expected, strict=True):
        assert g["earlier_period"] == "2023-01-01 to 2023-12-31"
        assert g["later_period"] == "2024-01-01 to 2024-12-31"
        for k in ("population", "earlier_complaints", "later_complaints",
                  "earlier_per_100k_residents", "later_per_100k_residents",
                  "rate_percent_change"):
            assert g[k] == e[k], (g["neighborhood"], k, g[k], e[k])
    rates = [g["later_per_100k_residents"] for g in got]
    assert rates == sorted(rates)  # ascending 2024 rates
    assert not {g["neighborhood"] for g in got} & EXCLUDED
    by_name = {g["neighborhood"]: g for g in got}
    # Complaints only in 2024: an earlier rate of zero gives no percent change (NULL, not 0).
    zero = by_name["Zero Earlier Heights"]
    assert zero["earlier_complaints"] == 0 and zero["later_complaints"] == 2
    assert zero["rate_percent_change"] is None
    # A residential area with no complaints in two covered years: real zeros, ranked first.
    quiet = by_name["Quiet Hollow"]
    assert got[0]["neighborhood"] == "Quiet Hollow"
    assert (quiet["earlier_complaints"], quiet["later_per_100k_residents"]) == (0, 0)
    assert quiet["rate_percent_change"] is None


def test_rate_comparison_within_a_borough_and_for_one_area(cur, rate_areas):
    plan = _rate_change_plan("Which neighborhoods in Queens had the lowest crime rate, with the "
                             "percent change from 2023 to 2024?", places=["Queens"])
    comp = compile_plan(plan, [_borough("Queens")], CTX)
    cols, rows = _rows(cur, comp.sql, comp.params)
    truth = {t["neighborhood"]: t for t in _truth_rates(cur, borough="Queens")}
    assert [r[0] for r in rows] and {r[0] for r in rows} <= set(truth)
    # One area (the borough itself): its rate is its count over its own population.
    plan = _plan("How did Brooklyn's crime rate per 100,000 residents change from 2023 to 2024?",
                 metric="rate_per_100k", time_start="2023-01-01", time_end="2024-12-31")
    comp = compile_plan(plan, [_borough("Brooklyn")], CTX)
    cols, rows = _rows(cur, comp.sql, comp.params)
    got = dict(zip(cols, rows[0], strict=True))
    _c, t = _rows(cur, """SELECT (SELECT sum(population) FROM neighborhood_names
                                  WHERE borough = 'Brooklyn'),
                                 count(*) FILTER (WHERE "YEAR" = 2023),
                                 count(*) FILTER (WHERE "YEAR" = 2024)
                          FROM crime_incidents WHERE "BOROUGH" = 'Brooklyn'""")
    pop, c0, c1 = t[0]
    assert (got["population"], got["earlier_complaints"], got["later_complaints"]) == (pop, c0, c1)
    from decimal import Decimal
    r0, r1 = Decimal(100000) * c0 / pop, Decimal(100000) * c1 / pop
    assert got["earlier_per_100k_residents"] == _round1(r0)
    assert got["later_per_100k_residents"] == _round1(r1)
    assert got["rate_percent_change"] == _round1(100 * (r1 - r0) / r0)


def test_single_year_rate_ranking_still_matches(cur, rate_areas):
    plan = _plan("Which five neighborhoods had the lowest crime rate per resident in 2024?",
                 metric="rate_per_100k", dimensions=["neighborhood"], top_n=5,
                 time_start="2024-01-01", time_end="2024-12-31")
    comp = compile_plan(plan, [], CTX)
    cols, rows = _rows(cur, comp.sql, comp.params)
    assert cols == ["neighborhood", "complaints", "population", "per_100k_residents"]
    # Every residential area is ranked. An area with no complaints in the year has a rate of 0
    # and is the lowest; it used to be left out of the list without a word.
    truth = sorted(_truth_rates(cur),
                   key=lambda t: (t["later_per_100k_residents"], t["neighborhood"]))[:5]
    assert [r[0] for r in rows] == [t["neighborhood"] for t in truth]
    assert not {r[0] for r in rows} & EXCLUDED
