"""Deterministic routing and the parameterised SQL compiler, over all 45 eval cases."""

import re

import pytest
from plans import BRONX, BROOKLYN, CASES, CTX, GREENPOINT, JAMAICA, MANHATTAN, P75, QUEENS, area

from nyc_crime_rag import semantic
from nyc_crime_rag.compiler import Clarify, Compiled, Unsupported, compile_plan
from nyc_crime_rag.tools.guards import check_sql


def _plan(case_id: str) -> tuple[dict, list[dict]]:
    raw, places, _route, _expect = CASES[case_id]
    plan = semantic.SemanticFields().model_dump() | {"places": [], "crime_types": []} | raw
    return semantic.normalize(plan, raw["standalone_question"]), places


def test_there_are_45_cases():
    assert len(CASES) == 45


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_every_eval_case_routes_and_compiles(case_id):
    plan, places = _plan(case_id)
    _raw, _places, route, expect = CASES[case_id]
    assert semantic.route(plan, CTX) == route
    if expect is None:
        return
    out = compile_plan(plan, places, CTX)
    assert isinstance(out, Compiled), (case_id, out)
    # Read-only, single statement: the same guard the LLM-written SQL must pass.
    check_sql(out.sql)
    # Every value from the question is a bound parameter, never spliced into the SQL text.
    for p in places:
        assert p["primary"]["name"] not in out.sql
    for t in plan.get("crime_types", []):
        assert t not in out.sql
    assert set(re.findall(r"%\((\w+)\)s", out.sql)) == set(out.params)
    # Never incident coordinates or addresses.
    assert not re.search(r"latitude|longitude|lat\b|lon\b|geom|address", out.sql, re.IGNORECASE)


def test_no_user_text_reaches_sql_even_when_it_is_hostile():
    plan, _ = _plan("robbery_brooklyn_2023")
    evil = area("borough", "x'; DROP TABLE arrests; --", "x'; DROP TABLE arrests; --")
    out = compile_plan(plan, [evil], CTX)
    assert isinstance(out, Compiled)
    assert "DROP" not in out.sql and "x'; DROP TABLE arrests; --" in out.params.values()


def test_postgres_is_default_graph_only_for_relationships():
    plan, _ = _plan("total_2024")
    assert semantic.route(plan, CTX) == "compiled"
    rel = semantic.normalize({**plan, "standalone_question": "Crimes in precincts adjacent to "
                              "the 75th in 2024"}, "Crimes in precincts adjacent to the 75th")
    assert rel["requires_graph_relationships"] is True
    assert semantic.route(rel, CTX) == "graph"
    # never answered without the border limit: the analyst says the border map is unavailable
    assert semantic.route(rel, {**CTX, "graph_ok": False}) == "graph"


@pytest.mark.parametrize("question,sort", [
    ("Which neighborhoods are the safest?", "asc"),
    ("What is the most dangerous precinct?", "desc"),
    ("Which borough has the lowest crime per capita?", None),
])
def test_safety_and_per_capita_questions_are_population_adjusted(question, sort):
    raw = {"intent": "data", "standalone_question": question, "dimensions": ["neighborhood"],
           "places": [], "crime_types": []}
    plan = semantic.normalize(semantic.SemanticFields().model_dump() | raw, question)
    assert plan["metric"] == "rate_per_100k"
    if sort:
        assert plan["sort"] == sort
    out = compile_plan(plan, [], CTX)
    assert isinstance(out, Compiled)
    assert "per_100k_residents" in out.sql
    floor = re.search(r"population >= %\((\w+)\)s", out.sql)
    assert floor and out.params[floor.group(1)] == 1000  # a bound parameter, never below 1,000
    # Parks, cemeteries, airports and Rikers Island are never ranked as "low crime".
    assert "kind = 'residential'" in out.sql


def test_month_trend_generates_the_period_domain():
    raw = {"intent": "data", "standalone_question": "Robberies by month June to August 2024",
           "metric": "trend", "time_grain": "month", "crime_types": ["Robbery"],
           "time_start": "2024-06-01", "time_end": "2024-08-31", "places": []}
    plan = semantic.normalize(semantic.SemanticFields().model_dump() | raw, raw["standalone_question"])
    out = compile_plan(plan, [], CTX)
    assert out.semantics.complete_domain == "month"
    assert out.params["p1"].isoformat() == "2024-06-01"
    # Only June..August are generated: other months are not zero, they were not asked for.
    assert 6 in out.params.values() and 8 in out.params.values()


def test_multi_area_compiles_one_labelled_block_per_area():
    plan, _ = _plan("robbery_brooklyn_2023")
    out = compile_plan(plan, [BROOKLYN, BRONX, QUEENS], CTX)
    assert out.sql.count("UNION ALL") == 2 and "AS area" in out.sql
    assert {"Brooklyn", "Bronx", "Queens"} <= {v for v in out.params.values() if isinstance(v, str)}
    assert out.semantics.kind("area") == "dimension"


def test_too_many_areas_asks_for_clarification():
    plan, _ = _plan("robbery_brooklyn_2023")
    many = [area("borough", b, b) for b in "ABC"] + [area("precinct", n, f"{n}th Precinct") for n in range(70, 74)]
    assert isinstance(compile_plan(plan, many, CTX), Clarify)
    # Seven of one kind ("precincts 70 to 76") are one row each instead of seven blocks.
    many = [area("precinct", n, f"{n}th Precinct") for n in range(70, 77)]
    out = compile_plan(plan, many, CTX)
    assert isinstance(out, Compiled) and list(range(70, 77)) in out.params.values()


def test_demographics_by_neighborhood_asks_for_clarification():
    plan, _ = _plan("female_victims_felony_assault_2023")
    assert isinstance(compile_plan(plan, [GREENPOINT], CTX), Clarify)


def test_out_of_coverage_period_asks_for_clarification():
    plan, _ = _plan("murders_2010")
    plan = {**plan, "time_start": "1999-01-01", "time_end": "2001-12-31"}
    out = compile_plan(plan, [], CTX)
    assert isinstance(out, Clarify) and "2006" in out.question


def test_period_is_clamped_to_2006_and_data_through():
    plan, _ = _plan("murders_by_year_trend")
    out = compile_plan({**plan, "time_start": "2001-01-01", "time_end": "2030-12-31"}, [], CTX)
    assert out.description["period"] == "2006-01-01 to 2026-11-27"


def test_a_share_of_nothing_asks_and_an_impossible_limit_is_declined():
    raw = {"intent": "data", "standalone_question": "x", "metric": "share", "places": [],
           "crime_types": [], "dimensions": []}
    assert isinstance(compile_plan(semantic.SemanticFields().model_dump() | raw, [], CTX), Clarify)
    raw |= {"metric": "count", "dataset": "shootings", "crime_types": ["Murder"]}
    out = compile_plan(semantic.SemanticFields().model_dump() | raw, [], CTX)
    assert isinstance(out, Unsupported) and "crime type" in out.reply


def test_rate_semantics_never_sum_rates():
    plan, places = _plan("brooklyn_rate_2024")
    out = compile_plan(plan, places, CTX)
    assert out.semantics.kind("per_100k_residents") == "ratio"
    assert out.semantics.kind("population") == "non_additive"


def test_jamaica_and_precinct_filters_bind_ids():
    plan, _ = _plan("jamaica_2024")
    out = compile_plan(plan, [JAMAICA], CTX)
    assert "QN1201" in out.params.values()
    plan, _ = _plan("felony_assault_75_2024")
    out = compile_plan(plan, [P75], CTX)
    assert 75 in out.params.values()
    assert MANHATTAN["primary"]["name"] not in out.sql


@pytest.mark.parametrize("question,sort", [
    ("Which five neighborhoods had the lowest crime rate per resident in 2024?", "asc"),
    ("Which precincts had the fewest robberies in 2024?", "asc"),
    ("Which precinct had the highest crime rate in 2024?", "desc"),
])
def test_ranking_direction_is_deterministic(question, sort):
    """Bug: "lowest crime rate" ranked highest first when the planner omitted `sort`."""
    raw = {"intent": "data", "standalone_question": question, "dimensions": ["precinct"],
           "top_n": 5, "places": [], "crime_types": []}
    plan = semantic.normalize(semantic.SemanticFields().model_dump() | raw, question)
    assert plan["sort"] == sort
    out = compile_plan(plan, [], CTX)
    assert ("ASC" if sort == "asc" else "DESC") in out.sql
