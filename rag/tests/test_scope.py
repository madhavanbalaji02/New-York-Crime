"""Scope preservation: an answer covers exactly the places and locations the question named.

Three groups: the defect cases (a wider figure given for a narrower place, a dropped place, a
false "no data"), the controls (correct answers that must not be blocked), and mutations (take a
correct query, remove or loosen one filter, and the check must notice). No model, no database."""

import datetime as dt

import pytest
import sqlglot
from plans import CASES, CTX, area
from sqlglot import exp

from nyc_crime_rag import answer_cache, claims, evidence, resolve, scope, semantic
from nyc_crime_rag.compiler import Compiled, compile_plan
from nyc_crime_rag.tools.postgres import render

TODAY = dt.date(2026, 12, 8)
JUNE = {"time_start": "2025-06-01", "time_end": "2025-06-30"}
PLACES = {
    "the 14th Precinct": area("precinct", 14, "Midtown South Precinct"),
    "the 75th Precinct": area("precinct", 75, "75th Precinct"),
    "Brooklyn": area("borough", "Brooklyn", "Brooklyn"),
    "Staten Island": area("borough", "Staten Island", "Staten Island"),
    "Council District 17": area("council_district", 17, "Council District 17"),
    "Astoria": area("neighborhood", "QN0103", "Astoria (Central)"),
    "Bay Ridge": area("neighborhood", "BK1001", "Bay Ridge")}
TYPES = {"robberies": "Robbery", "burglaries": "Burglary", "murders": "Murder"}


def base(ask, **kw):
    return semantic.normalize({**semantic.SemanticFields().model_dump(), "intent": "data",
                               "standalone_question": ask, "places": [], "buildings": [],
                               "crime_types": [], **kw}, ask)


def gate(ask, **kw):
    """The plan after the check, or the question it asks."""
    c = resolve.check_plan(base(ask, **kw), ask, CTX, TODAY)
    return c.clarification or c.plan


def compiled(ask, places=(), **kw):
    c = compile_plan(base(ask, **kw), list(places), CTX)
    assert isinstance(c, Compiled)
    return c


def ev_for(ask, places=(), n=1397, **kw):
    """Evidence for a query built directly from a plan, so a dropped limit stays dropped."""
    c = compiled(ask, places, **kw)
    sem = c.semantics.as_dict()
    col = next(k for k, v in sem["columns"].items() if v["kind"] != "dimension")
    return evidence.Evidence(question=ask, intent="data", dataset="complaints", query_language="sql",
                             query=render(c.sql, c.params), params=c.params, columns=[col],
                             rows=[{col: n}], row_count=1, semantics=sem, period=c.description["period"],
                             entities=[p["primary"]["name"] for p in places],
                             crime_types=kw.get("crime_types", []))


def accepted(ev, text, n=1397):
    col = ev.columns[-1]
    return not evidence.validate(text, ev, [{
        "claim_type": "metric_value", "metric": col, "value": n, "unit": "complaints", "dimensions": {},
        "evidence": {"query_id": claims.query_id(ev.query, ev.params), "row_id": "r0", "column": col}}])


# ── defects: a wider or different figure is never accepted for a named area ──


@pytest.mark.parametrize("word", TYPES)
@pytest.mark.parametrize("name", PLACES)
def test_a_citywide_figure_is_not_accepted_for_an_area(name, word):
    ev = ev_for(f"How many {word} were there in {name} in June 2025?", crime_types=[TYPES[word]], **JUNE)
    assert not accepted(ev, f"There were 1,397 {word} in {name} in June 2025.")


@pytest.mark.parametrize("word", TYPES)
@pytest.mark.parametrize("name", PLACES)
def test_the_right_area_is_accepted(name, word):
    ev = ev_for(f"How many {word} were there in {name} in June 2025?", [PLACES[name]],
                crime_types=[TYPES[word]], **JUNE)
    assert accepted(ev, f"There were 1,397 {word} in {name} in June 2025.")


@pytest.mark.parametrize("asked,got", [
    ("the 14th Precinct", area("precinct", 41, "41st Precinct")),
    ("the 14th Precinct", area("borough", "Manhattan", "Manhattan")),
    ("Council District 17", area("borough", "Bronx", "Bronx")),
    ("Astoria", area("borough", "Queens", "Queens")), ("Brooklyn", area("borough", "Queens", "Queens"))])
def test_another_or_wider_area_is_not_accepted(asked, got):
    ev = ev_for(f"How many robberies were there in {asked}?", [got], crime_types=["Robbery"], **JUNE)
    assert not accepted(ev, f"There were 1,397 robberies in {asked} in June 2025.")


def test_a_borough_figure_is_not_accepted_as_subway_only():
    bronx = [area("borough", "Bronx", "Bronx")]
    ask, said = "Robberies in the Bronx subway in 2023?", "There were 4,991 subway robberies in the Bronx."
    y = {"time_start": "2023-01-01", "time_end": "2023-12-31", "crime_types": ["Robbery"]}
    assert not accepted(ev_for(ask, bronx, n=4991, **y), said, n=4991)
    assert accepted(ev_for(ask, bronx, n=4991, subway_premises=True, **y), said, n=4991)


def test_a_subway_only_figure_is_not_accepted_as_the_borough_total():
    ev = ev_for("Subway robberies in the Bronx", [area("borough", "Bronx", "Bronx")], n=86,
                subway_premises=True, crime_types=["Robbery"], **JUNE)
    assert not accepted(ev, "The Bronx had 86 robberies in June 2025.", n=86)


def test_one_areas_figure_is_not_accepted_as_citywide():
    ev = ev_for("Robberies in Brooklyn", [PLACES["Brooklyn"]], crime_types=["Robbery"], **JUNE)
    assert not accepted(ev, "There were 1,397 robberies citywide in June 2025.")


@pytest.mark.parametrize("name", PLACES)
def test_no_data_is_not_accepted_for_an_area_the_query_never_covered(name):
    ev = ev_for(f"How many murders were there in {name} in 2025?", crime_types=["Murder"], **JUNE)
    assert evidence.validate(f"There is no data for murders in {name} in June 2025.", ev, [])


@pytest.mark.parametrize("name", PLACES)
def test_no_data_is_still_possible_for_an_area_the_query_covered(name):
    ev = ev_for(f"How many murders were there in {name}?", [PLACES[name]], crime_types=["Murder"], **JUNE)
    ev.rows, ev.row_count = [], 0
    assert not scope.answer_problems(f"No murders were recorded in {name}.", ev)
    assert "No records matched" in evidence.data_only_answer(ev)


def test_the_fallback_answer_never_shows_a_figure_for_an_uncovered_area():
    ev = ev_for("Robberies in the 14th Precinct in June 2025?", crime_types=["Robbery"], **JUNE)
    text = evidence.data_only_answer(ev)
    assert "1,397" not in text and "14th Precinct" in text and "citywide" in text
    city = ev_for("Robberies in June 2025?", crime_types=["Robbery"], **JUNE)
    assert "Area: citywide" in evidence.data_only_answer(city)


# ── the plan: a named place is put back, or asked about ──


@pytest.mark.parametrize("said,place", [
    ("the 14th Precinct", "14th Precinct"), ("precinct 14", "14th Precinct"), ("Precinct #14", "14th Precinct"),
    ("precinct number 14", "14th Precinct"), ("the 14 pct", "14th Precinct"), ("Pct. 14", "14th Precinct"),
    ("the Fourteenth Precinct", "14th Precinct"), ("the seventy-fifth precinct", "75th Precinct"),
    ("the one hundred and twentieth precinct", "120th Precinct"), ("el precinto 14", "14th Precinct"),
    ("la comisaría 14", "14th Precinct"), ("Council District 17", "Council District 17"),
    ("the 17th Council District", "Council District 17"), ("CD 17", "Council District 17"),
    ("Brooklyn", "Brooklyn"), ("BROOKLYN", "Brooklyn"), ("Kings County", "Brooklyn"), ("BK", "Brooklyn"),
    ("the Bronx", "Bronx"), ("staten island", "Staten Island"), ("Astoria", "Astoria"),
    ("bay ridge", "bay ridge"), ("Bed-Stuy", "Bed-Stuy"), ("Midtown South", "Midtown South"),
    ("Harlem", "Harlem"), ("Chelsea", "Chelsea"), ("QN0103", "QN0103")])
def test_equivalent_wording_is_put_back(said, place):
    assert gate(f"How many robberies were there in {said} in June 2025?", **JUNE)["places"] == [place]


@pytest.mark.parametrize("ask,places", [
    ("Compare robberies in the 14th Precinct and the 75th Precinct", ["14th Precinct", "75th Precinct"]),
    ("Robberies in the 14th, 18th and 75th Precincts", ["14th Precinct", "18th Precinct", "75th Precinct"]),
    ("Robberies in precincts 14 and 75", ["14th Precinct", "75th Precinct"]),
    ("Robberies in Council Districts 17 and 18", ["Council District 17", "Council District 18"]),
    ("Robberies in Queens vs the 75th Precinct", ["Queens", "75th Precinct"]),
    ("Robberies in Astoria and Brooklyn", ["Astoria", "Brooklyn"])])
def test_every_area_of_a_list_is_kept(ask, places):
    assert sorted(gate(ask, **JUNE)["places"]) == sorted(places)
    assert sorted(gate(ask, places=places[:1], **JUNE)["places"]) == sorted(places)


def test_combined_place_and_subway_limits_are_both_kept():
    p = gate("Robberies in the subway in the 14th Precinct and Queens in June 2025", **JUNE)
    assert p["subway_premises"] and sorted(p["places"]) == ["14th Precinct", "Queens"]


@pytest.mark.parametrize("ask", ["Robberies in the 75th Precinct in Brooklyn", "Robberies in the 75th Precinct, Brooklyn",
                                 "Brooklyn's 75th Precinct robberies"])
@pytest.mark.parametrize("planned", [[], ["75th Precinct"], ["Brooklyn"], ["75th Precinct", "Brooklyn"]])
def test_a_borough_that_only_locates_the_precinct_is_not_a_second_area(ask, planned):
    assert gate(ask, places=planned, **JUNE)["places"] == ["75th Precinct"]


def test_a_contradictory_place_is_asked_about():
    assert "not in Queens" in gate("Robberies in the 75th Precinct in Queens", **JUNE)


@pytest.mark.parametrize("ask", [
    "Robberies outside Manhattan", "Robberies in every borough except Manhattan", "Robberies excluding Queens",
    "Robberies citywide, not including Staten Island", "Robberies in Brooklyn except Bay Ridge",
    "Robberies in Brooklyn, not in Bay Ridge", "Robberies everywhere but the Bronx",
    "Robberies citywide with Manhattan excluded", "Robberies excluding Manhattan and Queens",
    "non-Manhattan robberies", "Robberies outside the 14th Precinct", "Robos fuera de Manhattan",
    "Robberies in the Bronx, not in the subway", "Robberies in Queens outside the subway",
    "Robberies excluding the subway", "above-ground robberies in Queens", "Robberies in the rest of the city",
    "Robberies in the other boroughs", "And the others?"])
@pytest.mark.parametrize("planned", [[], ["Manhattan"]])
def test_an_exclusion_is_never_answered_with_the_wrong_total(ask, planned):
    assert isinstance(gate(ask, places=planned, **JUNE), str)


@pytest.mark.parametrize("ask,places", [("Robberies in Brooklyn, not Manhattan", ["Brooklyn"]),
                                        ("I meant Queens instead of Brooklyn", ["Queens"]),
                                        ("not Manhattan, Brooklyn", ["Brooklyn"])])
def test_a_correction_is_not_an_exclusion(ask, places):
    planned = ["Brooklyn"] if "Queens" in ask else ["Brooklyn", "Manhattan"]
    assert gate(ask, places=planned, **JUNE)["places"] == places


@pytest.mark.parametrize("ask", [
    "Robberies in bars in Brooklyn", "Assaults in public schools", "Robberies in NYCHA housing",
    "Burglaries at hotels in Manhattan", "Robberies on buses", "bank robberies in Queens",
    "Residential burglaries in Queens", "Robberies near the subway", "Robberies on public transit",
    "Robberies in northern Manhattan", "Robberies in the outer boroughs", "Robberies in Community District 7",
    "Robberies in zip code 11234", "Robberies on Flatbush Avenue", "Robberies in district 17",
    "Robberies in Brooklyn compared with the whole city", "What share of citywide robberies were in Queens?"])
def test_a_limit_the_data_cannot_apply_is_said_not_dropped(ask):
    assert isinstance(gate(ask, places=["Brooklyn"] if "Brooklyn" in ask else [], **JUNE), str)


@pytest.mark.parametrize("kw", [
    {"dataset": "arrests", "about_arrests": True}, {"dataset": "shootings"}, {"dataset": "demographics"},
    {"dataset": "compstat"}, {"dataset": "arrests", "metric": "arrests_per_100_complaints"},
    {"intent": "forecast"}])
def test_the_subway_is_refused_for_data_that_does_not_record_it(kw):
    assert "subway" in gate("How many in the subway in Queens?", places=["Queens"], **kw, **JUNE)


# ── controls: these must not be blocked ──


@pytest.mark.parametrize("ask,kw", [
    ("How many robberies were there in New York City in June 2025?", {}),
    ("How many robberies were there citywide?", {}), ("Robberies in NYC, all five boroughs", {}),
    ("Which precinct had the most robberies?", {"dimensions": ["precinct"], "top_n": 1}),
    ("Rank council districts by robberies", {"dimensions": ["council_district"]}),
    ("Reports of battery in June", {}), ("Did robberies not fall in June?", {}),
    ("Crimes other than robbery in June", {}), ("What time of day do most robberies happen?", {}),
    ("Robberies by month", {"dimensions": ["month"]}), ("top 10 precincts for robbery", {"dimensions": ["precinct"]})])
def test_citywide_questions_are_not_stopped(ask, kw):
    p = gate(ask, **kw, **JUNE)
    assert not isinstance(p, str) and p["places"] == []
    c = compiled(ask, **{**kw, **JUNE})
    assert scope.sql_problems(scope.executed_sql(c.sql, c.params), set(), False) == []


@pytest.mark.parametrize("name", ["Queens Village", "Manhattan Beach", "Brooklyn Heights", "Downtown Brooklyn",
                                  "East New York", "Sunset Park", "Central Park"])
def test_a_neighborhood_is_not_read_as_a_borough_the_city_or_a_park(name):
    assert gate(f"Robberies in {name}", places=[name], **JUNE)["places"] == [name]
    assert gate(f"Robberies in {name}", **JUNE)["places"] == [name]


def test_rate_rankings_already_leave_out_parks_and_rikers():
    p = gate("Lowest crime rate neighborhoods, exclude parks, cemeteries, airports, Rikers Island",
             metric="rate_per_100k", dimensions=["neighborhood"], **JUNE)
    assert not isinstance(p, str) and p["places"] == []


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_every_known_question_still_compiles_with_its_scope_confirmed(case_id):
    raw, places, _route, want = CASES[case_id]
    if want != "sql":
        pytest.skip("not a compiled question")
    c = compile_plan(base(raw["standalone_question"], **{k: v for k, v in raw.items()
                                                         if k not in ("intent", "standalone_question")}), places, CTX)
    assert isinstance(c, Compiled)
    wanted = {scope.key_of(p) for p in places}
    subway = bool(raw.get("subway_premises"))
    for query, params in ((c.sql, c.params), (render(c.sql, c.params), None)):
        assert scope.sql_problems(scope.executed_sql(query, params), wanted, subway) == []


# ── mutations: remove or loosen one filter of a correct query ──

AREA_COLUMNS = {"precinct", "borough", "nta_code", "council_district", "premises", "precinct_id",
                "precinct_name", "nta_name", "area_id"}


def _filters(tree):
    """Every area or location condition that is ANDed in a WHERE."""
    out = []
    for w in tree.find_all(exp.Where):
        for c in w.find_all(exp.EQ, exp.In, exp.ILike):
            col = c.this.find(exp.Column)
            right = c.args.get("expression")
            if col is not None and col.name.lower() in AREA_COLUMNS and not (
                    right is not None and right.find(exp.Column)):
                out.append(c)
    return out


def _mutants(sql):
    """(how, SQL) with one area or location filter removed, loosened, changed or made optional."""
    count = len(_filters(sqlglot.parse_one(sql, read="postgres")))
    for i in range(count):
        for how in ("removed", "or true", "in a comment", "other value", "negated"):
            tree = sqlglot.parse_one(sql, read="postgres")
            f = _filters(tree)[i]
            col = f.this.sql(dialect="postgres")
            new = {"removed": "TRUE", "or true": f"({f.sql(dialect='postgres')} OR TRUE)",
                   "in a comment": "TRUE /* " + f.sql(dialect="postgres") + " */",
                   "other value": f"{col} = " + ("9" if "'" not in f.sql(dialect="postgres") else "'STREET'"
                                                 if "PREMISES" in col else "'Nowhere'"),
                   "negated": f"NOT ({f.sql(dialect='postgres')})"}[how]
            f.replace(sqlglot.parse_one(new, read="postgres"))
            yield how, tree.sql(dialect="postgres")


SCOPED = [("robberies", [PLACES[n]], kw) for n in PLACES for kw in (
    {}, {"subway_premises": True}, {"metric": "percent_change", "comparison": "previous_year"},
    {"dimensions": ["month"]})] + [
    ("robberies", [PLACES["the 14th Precinct"], PLACES["Brooklyn"]], {}),
    ("robberies", [PLACES["Astoria"], PLACES["Bay Ridge"]], {"subway_premises": True}),
    ("robberies", [], {"subway_premises": True}),
    ("robberies", [PLACES["Brooklyn"]], {"dimensions": ["precinct"], "top_n": 5}),
    ("robberies", [PLACES["Brooklyn"]], {"metric": "rate_per_100k"})]


@pytest.mark.parametrize("i", range(len(SCOPED)))
def test_mutating_any_scope_filter_of_a_compiled_query_is_caught(i):
    ask, places, kw = SCOPED[i]
    c = compiled(ask, places, crime_types=["Robbery"], **JUNE, **kw)
    sql = render(c.sql, c.params)
    wanted, subway = {scope.key_of(p) for p in places}, bool(kw.get("subway_premises"))
    assert scope.sql_problems(scope.executed_sql(sql), wanted, subway) == []
    mutants = [m for m in _mutants(sql) if "neighborhood_names" not in m[1] or "crime_incidents" in m[1]]
    assert mutants
    for how, bad in mutants:
        lookup_only = scope.executed_sql(bad).scans == scope.executed_sql(sql).scans
        if lookup_only:  # the filter was on the population lookup, not on crime records
            assert "neighborhood_names" in sql
            continue
        assert scope.sql_problems(scope.executed_sql(bad), wanted, subway), (how, bad)


GOOD_SQL = [
    ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT" = 14 AND "YEAR" = 2024', {("precinct", 14)}, False),
    ('SELECT count(*) FROM crime_incidents WHERE "PRECINCT" IN (14) AND "PREMISES" = \'TRANSIT - NYC SUBWAY\'',
     {("precinct", 14)}, True),
    (("SELECT count(*) FROM crime_incidents ci JOIN precinct_names pn ON pn.precinct_id = ci.\"PRECINCT\" "
     "WHERE pn.precinct_name = '75th Precinct'"), {("precinct", 75)}, False),
    (("SELECT count(*) FROM crime_incidents ci JOIN neighborhood_names nn ON nn.nta_code = ci.\"NTA_CODE\" "
     "WHERE nn.nta_name = 'Bay Ridge'"), {("neighborhood", "BK1001")}, False),
    (('SELECT count(*) FROM arrests WHERE "PRECINCT" IN (SELECT precinct_id FROM precinct_names WHERE '
     "precinct_name = 'Midtown South Precinct')"), {("precinct", 14)}, False),
    (('WITH t AS (SELECT "PRECINCT" AS precinct, count(*) AS n FROM crime_incidents GROUP BY 1) '
     "SELECT n FROM t WHERE precinct = 14"), {("precinct", 14)}, False),
    (('SELECT "PRECINCT" AS precinct, count(*) FROM crime_incidents WHERE "PRECINCT" = 14 OR "PRECINCT" = 75 '
     "GROUP BY 1"), {("precinct", 14), ("precinct", 75)}, False),
    ("SELECT count(*) FROM crime_incidents WHERE \"PRECINCT\" = 75 AND \"BOROUGH\" = 'Brooklyn'",
     {("precinct", 75)}, False),
    ("SELECT ytd FROM compstat_weekly WHERE area_type = 'precinct' AND area_id = '75'", {("precinct", 75)}, False),
    ("SELECT sum(complaints) FROM subway_station_stats WHERE borough = 'Queens'", {("borough", "Queens")}, True)]


@pytest.mark.parametrize("i", range(len(GOOD_SQL)))
def test_model_written_sql_with_the_right_scope_is_accepted_and_its_mutants_are_not(i):
    sql, wanted, subway = GOOD_SQL[i]
    assert scope.sql_problems(scope.executed_sql(sql), wanted, subway) == []
    checked = 0
    for how, bad in _mutants(sql):
        if "\"BOROUGH\" = 'Brooklyn'" in sql and "= 75" in bad and how in ("removed", "in a comment", "or true"):
            continue  # only the redundant borough was touched
        assert scope.sql_problems(scope.executed_sql(bad), wanted, subway), (how, bad)
        checked += 1
    assert checked


@pytest.mark.parametrize("sql", [
    'SELECT count(*) FROM crime_incidents',
    'SELECT count(*) FILTER (WHERE "PRECINCT" = 14) AS n, count(*) AS total FROM crime_incidents',
    'SELECT sum(CASE WHEN "PRECINCT" = 14 THEN 1 ELSE 0 END) FROM crime_incidents',
    'SELECT count(*) AS "14th Precinct" FROM crime_incidents',
    "SELECT '14th Precinct' AS precinct, count(*) FROM crime_incidents",
    'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" = 14 OR "YEAR" = 2024',
    'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" <> 14',
    'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" IN (14, 75)',
    'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" >= 14',
    "SELECT count(*) FROM crime_incidents WHERE \"PRECINCT\" = 14 AND \"BOROUGH\" = 'Nowhere'",
    "SELECT count(*) FROM crime_incidents WHERE \"PRECINCT\" = 14 AND \"BOROUGH\" = 'Queens'",
    'SELECT count(*) FROM crime_incidents ci LEFT JOIN precinct_names pn ON pn.precinct_id = 14',
    'SELECT (SELECT count(*) FROM crime_incidents WHERE "PRECINCT" = 14) AS a, count(*) AS b FROM crime_incidents',
    'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" = 14 UNION ALL SELECT count(*) FROM crime_incidents',
    "SELECT count(*) FROM some_new_table", "SELECT 28 AS robberies", "not sql at all ("])
def test_model_written_sql_that_does_not_limit_every_read_is_refused(sql):
    assert scope.sql_problems(scope.executed_sql(sql), {("precinct", 14)}, False)


def test_an_area_the_user_did_not_ask_for_is_refused():
    sql = "SELECT count(*) FROM crime_incidents WHERE \"BOROUGH\" = 'Queens'"
    assert scope.sql_problems(scope.executed_sql(sql), set(), False) == ["the whole city"]


def test_a_query_missing_one_of_several_areas_is_refused():
    sql = 'SELECT "PRECINCT", count(*) FROM crime_incidents WHERE "PRECINCT" = 14 GROUP BY 1'
    wanted = {("precinct", 14), ("precinct", 75)}
    assert scope.sql_problems(scope.executed_sql(sql), wanted, False) == ["the 75th Precinct"]


@pytest.mark.parametrize("sql", ["SELECT 28 AS robberies", "not sql at all ("])
def test_a_query_that_reads_no_data_never_confirms_the_subway(sql):
    assert scope.sql_problems(scope.executed_sql(sql), set(), True) == ["the subway"]


@pytest.mark.parametrize("sql,text,ok", [
    ('SELECT count(*) AS n FROM crime_incidents WHERE "PRECINCT" IN (14, 75)',
     "The 14th Precinct had 90 robberies.", False),
    ('SELECT count(*) AS n FROM crime_incidents WHERE "PRECINCT" IN (14, 75)',
     "The 14th and 75th Precincts together had 90 robberies.", True),
    ('SELECT "PRECINCT" AS precinct, count(*) AS n FROM crime_incidents WHERE "PRECINCT" IN (14, 75) GROUP BY 1',
     "The 14th Precinct had 90 robberies.", True)])
def test_a_combined_total_is_not_given_to_one_of_its_areas(sql, text, ok):
    ev = evidence.Evidence(question="Robberies in the 14th and 75th Precincts", intent="data", query=sql,
                           query_language="sql", columns=["n"], rows=[{"n": 90}])
    assert (scope.answer_problems(text, ev) == []) is ok


def test_a_follow_up_records_that_the_subway_limit_changed():
    p, changed = scope.follow_up({"places": ["Bronx"]}, {"places": ["Bronx"]}, [], [], "Only in the subway")
    assert p["subway_premises"] and changed == ["subway"]


@pytest.mark.parametrize("text,number", [("crime in Midtown South Precinct in 2023", 14),
                                         ("the midtown north precinct", 18), ("Central Park Precinct", 22)])
def test_a_named_precinct_is_not_the_neighborhood_of_that_name(text, number):
    (m,) = scope.find(text).areas
    assert m.keys == {("precinct", number)} and scope.name(m).endswith("Precinct")
    sql = """SELECT count(*) FROM crime_incidents WHERE "NTA" = 'MN0501'"""
    assert scope.sql_problems(scope.executed_sql(sql), set(m.keys), False)


def test_the_trains_are_a_location_limit():
    assert scope.find("what about just the trains?").transit
    assert not scope.find("Which precinct trains officers?").transit


def _plan(message, **plan):
    return scope.reconcile({"intent": "data", "places": [], "standalone_question": message} | plan, message)


@pytest.mark.parametrize("message", [
    "Which borough had fewer murders than Queens in 2024?", "Is Queens the borough with the most crime in 2024?"])
@pytest.mark.parametrize("places", [[], ["Queens"]])
def test_an_area_measured_against_all_others_is_not_a_limit(message, places):
    plan, ask = _plan(message, places=places, top_n=1)
    assert ask is None and plan["places"] == [] and plan["dimensions"] == ["borough"] and plan["top_n"] is None


@pytest.mark.parametrize("message,places", [
    ("Which precinct in Queens had the most robberies?", ["Queens"]),
    ("Did Queens have more robberies than Brooklyn in 2024?", ["Queens", "Brooklyn"]),
    ("Is Queens getting worse?", ["Queens"]), ("murders in the 14 and 75 precincts", ["14th Precinct", "75th Precinct"]),
    ("Did Jamaica have more burglaries than Flushing in 2024?", ["Jamaica", "Flushing"])])
def test_a_named_area_stays_a_limit(message, places):
    plan, ask = _plan(message)
    assert ask is None and plan["places"] == places


def test_near_an_area_is_not_the_area():
    _, ask = _plan("Robberies near the 14th Precinct in 2024")
    assert "near" in ask
    assert _plan("Which precincts near the 75th Precinct saw robbery rise?", requires_graph_relationships=True)[1] is None


GRAPH = "MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct {id: 14}) RETURN count(c) AS n"


@pytest.mark.parametrize("query,ok", [
    (GRAPH, True), (GRAPH.replace(" {id: 14}", ""), False), (GRAPH.replace("14", "41"), False),
    (GRAPH.replace("14", "140"), False),
    ("MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct) WHERE p.id = 14 RETURN count(c)", True),
    ("MATCH (p:Precinct)-[:ADJACENT_TO]-(q:Precinct) WHERE p.name = 'Midtown South Precinct' RETURN q.name", True),
    ("MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct) RETURN '14th Precinct' AS name, count(c)", False),
    ("MATCH (c:Crime)-[:IN_PRECINCT]->(p:Precinct) // {id: 14}\nRETURN count(c)", False)])
def test_a_graph_query_must_be_anchored_on_the_area(query, ok):
    assert (scope.cypher_problems(query, {("precinct", 14)}, False) == []) is ok


# ── cached answers ──


def _stored(query, places, **sem):
    return [{"event": "query", "data": {"language": "sql", "text": query}}], {"places": places, "semantic": sem}


def test_a_stored_answer_is_replayed_only_for_its_own_scope():
    q14 = 'SELECT count(*) FROM crime_incidents WHERE "PRECINCT" = 14'
    ask, place = "How many robberies in the 14th Precinct?", PLACES["the 14th Precinct"]
    stored = {k: v for k, v in place.items() if k != "mentioned"}  # as answer_cache.scrub_last keeps it
    assert scope.replayable(ask, *_stored(q14, [stored]))
    assert not scope.replayable(ask, *_stored("SELECT count(*) FROM crime_incidents", []))
    assert not scope.replayable(ask, *_stored("SELECT count(*) FROM crime_incidents", [stored]))
    assert not scope.replayable("Robberies in the subway in the 14th Precinct?", *_stored(q14, [stored]))
    assert not scope.replayable("Robberies outside the 14th Precinct?", *_stored(q14, [stored]))
    assert scope.replayable("How many robberies in 2024?", *_stored("SELECT count(*) FROM crime_incidents", []))


def test_older_answers_are_retired_and_the_switch_has_its_own_cache(monkeypatch):
    assert answer_cache.CACHE_SCHEMA not in ("1", "2", "3", "4", "5")
    on = answer_cache.prompt_version()
    monkeypatch.setenv("SCOPE_CHECK", "off")
    assert answer_cache.prompt_version() != on


def test_the_switch_turns_every_check_off(monkeypatch):
    monkeypatch.setenv("SCOPE_CHECK", "off")
    assert gate("Robberies in the 14th Precinct", **JUNE)["places"] == []
    ev = ev_for("Robberies in the 14th Precinct?", crime_types=["Robbery"], **JUNE)
    assert accepted(ev, "There were 1,397 robberies in the 14th Precinct in June 2025.")
