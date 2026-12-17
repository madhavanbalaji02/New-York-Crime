"""Deterministic resolution and validation of planner output (no model, no database)."""

import datetime as dt
import re
from types import SimpleNamespace

import pytest
from plans import BROOKLYN, CASES, CTX, QUEENS, area

from nyc_crime_rag import agent, resolve, semantic
from nyc_crime_rag.compiler import Compiled, compile_plan
from nyc_crime_rag.knowledge.lookup import direct_reference, rank

TODAY = dt.date(2026, 12, 8)  # CTX: data through 2026-11-27
THROUGH = dt.date(2026, 11, 27)


def plan_of(q: str, **kw) -> dict:
    return semantic.normalize(semantic.SemanticFields().model_dump()
                              | {"intent": "data", "standalone_question": q, "places": [],
                                 "crime_types": []} | kw, q)


def check(q: str, follow_up=False, **kw) -> resolve.Checked:
    return resolve.check_plan(plan_of(q, **kw), q, CTX, TODAY, follow_up=follow_up)


# ── the 45 eval plans are unchanged by validation ──


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_eval_plans_pass_validation(case_id):
    raw, _places, _route, _expect = CASES[case_id]
    plan = semantic.normalize(semantic.SemanticFields().model_dump()
                              | {"places": [], "crime_types": []} | raw,
                              raw["standalone_question"])
    out = resolve.check_plan(plan, raw["standalone_question"], CTX, TODAY)
    if case_id.startswith("privacy_"):
        # Identifying people or exact locations: a fixed reply, never a query.
        assert out.clarification == resolve.PRIVACY_REPLY
        return
    assert out.clarification is None, (case_id, out.clarification)
    assert out.plan["crime_types"] == plan.get("crime_types", [])


# ── boroughs: aliases and misspellings ──


@pytest.mark.parametrize("typed,expected", [
    ("Brooklyn", "Brooklyn"), ("brookyln", "Brooklyn"), ("Brookln", "Brooklyn"),
    ("Kings County", "Brooklyn"), ("the Bronx", "Bronx"), ("Bronxx", "Bronx"),
    ("Staten Is.", "Staten Island"), ("Staten Iland", "Staten Island"), ("Queen's", "Queens"),
    ("Manhatan", "Manhattan"), ("Manhatten", "Manhattan"), ("new york county", "Manhattan"),
])
def test_borough_aliases_and_misspellings(typed, expected):
    assert resolve.borough(typed) == expected
    assert direct_reference(typed)[2] == {"name": expected}


@pytest.mark.parametrize("typed", ["Queens Village", "Brooklyn Heights", "Manhattanville",
                                   "Bronxdale", "Jamaica", "Harlem", "SoHo", "Midtown"])
def test_neighborhoods_are_not_mistaken_for_boroughs(typed):
    assert resolve.borough(typed) is None


# ── crime types: catalog only, misspellings mapped ──


@pytest.mark.parametrize("typed,expected", [
    ("Robbery", ["Robbery"]), ("robery", ["Robbery"]), ("burglery", ["Burglary"]),
    ("Felony Assault", ["Felony Assault"]), ("car theft", ["Motor Vehicle Theft"]),
    ("homicide", ["Murder"]), ("Violent", ["Violent"]), ("Property", ["Property"]),
    ("assult", ["Felony Assault", "Misdemeanor Assault"]),
])
def test_crime_types_map_to_the_catalog(typed, expected):
    assert resolve.crime_type(typed) == expected


@pytest.mark.parametrize("typed", ["Jaywalking", "littering", "tax evasion", "'; DROP TABLE x"])
def test_unknown_crime_types_are_rejected(typed):
    out = check("How many?", crime_types=[typed])
    assert out.clarification and "doesn't record" in out.clarification


def test_misspelled_type_in_the_message_is_recovered():
    out = check("How many robery complaints in Brooklyn in 2024?", places=["Brooklyn"],
                time_start="2024-01-01", time_end="2024-12-31")
    assert out.plan["crime_types"] == ["Robbery"]


@pytest.mark.parametrize("text", ["I forget the year", "grapes", "skyscrapers in Midtown",
                                  "a number of complaints", "a person in Queens"])
def test_ordinary_words_are_not_crime_types(text):
    assert resolve.crime_types_in_text(text) == []
    assert semantic.crime_types_in(text) == []


# ── ranking direction and size, count vs rate ──


@pytest.mark.parametrize("q,metric,sort", [
    ("Which neighborhood has the lowest crime rate?", "rate_per_100k", "asc"),
    ("What is the safest borough?", "rate_per_100k", "asc"),
    ("Which borough is the least dangerous?", "rate_per_100k", "asc"),
    ("Which precinct has the highest crime rate?", "rate_per_100k", "desc"),
    ("What is the most dangerous neighborhood?", "rate_per_100k", "desc"),
    ("Which borough had the fewest robberies in 2024?", "count", "asc"),
    ("Which borough had the most robberies in 2024?", "count", "desc"),
])
def test_ranking_direction_and_rate(q, metric, sort):
    p = check(q).plan
    assert (p["metric"], p["sort"]) == (metric, sort)


def test_top_and_bottom_n_come_from_the_words():
    p = check("Top 5 neighborhoods by crime rate", top_n=10).plan
    assert (p["top_n"], p["sort"]) == (5, "desc")
    p = check("Bottom 3 precincts by crime rate", top_n=3, sort="desc").plan
    assert (p["top_n"], p["sort"]) == (3, "asc")
    assert check("Top 900 neighborhoods by crime rate").plan["top_n"] == resolve.MAX_TOP_N


def test_how_many_is_a_count_not_a_rate():
    assert check("How many complaints in Queens in 2024?").plan["metric"] == "count"


# ── multiple and ambiguous places ──


def test_two_places_with_compare_words_are_an_area_comparison():
    p = check("Compare Brooklyn and Queens in 2024", places=["Brooklyn", "Queens"]).plan
    assert p["comparison"] == "between_areas" and p["places"] == ["Brooklyn", "Queens"]
    out = compile_plan(p, [BROOKLYN, QUEENS], CTX)
    assert isinstance(out, Compiled) and "Brooklyn" not in out.sql


def test_misspelled_places_are_normalized_and_deduplicated():
    p = check("Brookyln vs Brooklyn", places=["Brookyln", "Brooklyn", "brooklyn"]).plan
    assert p["places"] == ["Brooklyn"]


def test_too_many_places_ask_for_a_choice():
    out = check("Compare all of these", places=[f"Place {i}" for i in range(8)])
    assert out.clarification and "at most 6" in out.clarification


def _rows(*hits):
    return [{"label": lbl, "id": i, "name": n, "score": s} for i, (lbl, n, s) in enumerate(hits)]


def test_near_tied_neighborhoods_are_ambiguous():
    res = rank(_rows(("Neighborhood", "Bedford-Stuyvesant (West)", 6.1),
                     ("Neighborhood", "Bedford-Stuyvesant (East)", 6.0),
                     ("Precinct", "79th Precinct", 1.0)), "Bed-Stuy")
    assert res["ambiguous"] == ["Bedford-Stuyvesant (West)", "Bedford-Stuyvesant (East)"]
    res = rank(_rows(("Neighborhood", "Midtown-Times Square", 5.0),
                     ("Neighborhood", "Midtown South-Flatiron-Union Square", 4.6)), "Midtown")
    assert len(res["ambiguous"]) == 2


def test_an_exact_name_or_a_clear_winner_is_not_ambiguous():
    assert "ambiguous" not in rank(_rows(("Neighborhood", "Jamaica", 6.0),
                                         ("Neighborhood", "Jamaica Estates-Holliswood", 5.8)),
                                   "Jamaica")
    assert "ambiguous" not in rank(_rows(("Neighborhood", "Greenpoint", 9.0),
                                         ("Neighborhood", "Williamsburg", 2.0)), "Greenpoint")


@pytest.mark.asyncio
async def test_ambiguous_place_becomes_a_clarification(monkeypatch):
    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)

    async def resolve_place(_run, name):
        west = area("neighborhood", "BK0302", "Bedford-Stuyvesant (West)")["primary"]
        east = area("neighborhood", "BK0303", "Bedford-Stuyvesant (East)")["primary"]
        return {"primary": west, "candidates": [west, east],
                "ambiguous": [west["name"], east["name"]]}

    monkeypatch.setattr(agent, "aresolve_place", resolve_place)
    out = await agent.route_node({"plan": plan_of("Robberies in Bed-Stuy in 2024",
                                                  places=["Bed-Stuy"]), "context": CTX})
    assert out["route"] == "clarify"
    assert "Bedford-Stuyvesant (West)" in out["plan"]["clarification"]
    assert "Bedford-Stuyvesant (East)" in out["plan"]["clarification"]


# ── relative and nonexistent periods (New York time) ──


@pytest.mark.parametrize("q,start,end", [
    ("How many robberies last year?", "2025-01-01", "2025-12-31"),
    ("How many robberies this year?", "2026-01-01", "2026-11-27"),
    ("How many robberies so far this year?", "2026-01-01", "2026-11-27"),
    ("How many robberies since 2019?", "2019-01-01", "2026-11-27"),
    ("How many robberies last month?", "2026-11-01", "2026-11-27"),
    # The last 30 days end after the data: the same 30 days ending on the latest data day.
    ("How many robberies in the last 30 days?", "2026-10-29", "2026-11-27"),
    ("How many robberies in the past 2 weeks?", "2026-11-14", "2026-11-27"),
])
def test_relative_periods(q, start, end):
    out = check(q, time_start="2020-01-01", time_end="2020-12-31")  # the planner guessed wrong
    assert (out.plan["time_start"], out.plan["time_end"]) == (start, end)
    assert out.period_note and start in out.period_note


def test_relative_periods_use_new_york_time(monkeypatch):
    # 03:30 UTC on 1 January is still 31 December in New York.
    assert resolve.relative_period("this year", THROUGH, dt.date(2026, 12, 31)).start == \
        dt.date(2026, 1, 1)
    monkeypatch.setattr(resolve, "today_ny", lambda: dt.date(2026, 12, 31))
    assert resolve.today_nyc() == dt.date(2026, 12, 31)


def test_compared_with_last_year_is_a_comparison_not_a_period():
    assert resolve.relative_period("2026 compared with last year", THROUGH, TODAY) is None


@pytest.mark.parametrize("q,kw,needle", [
    ("How many robberies in 2031?", {"time_start": "2031-01-01", "time_end": "2031-12-31"},
     "no data from 2031-01-01"),
    ("How many robberies in 1999?", {"time_start": "1999-01-01", "time_end": "1999-12-31"},
     "start on 2006-01-01"),
    ("Robberies on 30 February 2024", {"time_start": "2024-02-30", "time_end": "2024-02-30"},
     "couldn't read that period"),
    ("Robberies from 2024 to 2022", {"time_start": "2024-01-01", "time_end": "2022-12-31"},
     "before it starts"),
    ("How many robberies yesterday?", {}, "no data for yesterday"),
    ("How many robberies since 2030?", {}, "no data since 2030"),
])
def test_nonexistent_periods_are_rejected(q, kw, needle):
    out = check(q, **kw)
    assert out.clarification and needle in out.clarification, out.clarification


def test_a_period_running_past_the_data_says_so():
    out = check("Robberies in 2026", time_start="2026-01-01", time_end="2026-12-31")
    assert out.clarification is None and "runs through 2026-11-27" in out.period_note


# ── allowlists ──


def test_values_outside_the_allowlists_are_rejected_or_dropped():
    out = resolve.check_plan({**plan_of("x"), "metric": "DROP TABLE"}, "x", CTX, TODAY)
    assert out.clarification
    p = resolve.check_plan({**plan_of("x"), "dimensions": ["year", "password"],
                            "sort": "random()"}, "x", CTX, TODAY).plan
    assert p["dimensions"] == ["year"] and p["sort"] is None


def test_planner_text_never_reaches_the_sql():
    evil = "Brooklyn'); DROP TABLE complaints;--"
    p = check("x", places=[evil], crime_types=["Robbery"], time_start="2024-01-01",
              time_end="2024-12-31").plan
    fake = area("borough", evil, evil)
    out = compile_plan(p, [fake], CTX)
    assert isinstance(out, Compiled) and "DROP" not in out.sql
    assert evil in out.params.values()
    assert set(re.findall(r"%\((\w+)\)s", out.sql)) == set(out.params)


# ── through the planner node: follow-ups and the user-visible reading ──


@pytest.fixture
def planner(monkeypatch):
    async def ctx():
        return CTX

    monkeypatch.setattr(agent, "data_context", ctx)
    monkeypatch.setattr(agent, "emit", lambda *a, **k: None)
    monkeypatch.setattr(agent, "settings", lambda: SimpleNamespace(history_turns=5))
    monkeypatch.setattr(resolve, "today_ny", lambda: TODAY)
    monkeypatch.setattr(agent.llm, "chat_model", lambda *a, **k: SimpleNamespace(
        with_structured_output=lambda *a, **k: None))

    def set_raw(raw: dict):
        async def invoke(_model, _messages):
            return agent.Plan(**({"intent": "data", "places": [], "crime_types": []} | raw))
        monkeypatch.setattr(agent.llm, "invoke", invoke)
    return set_raw


@pytest.mark.asyncio
async def test_relative_period_is_resolved_and_noted(planner):
    planner({"standalone_question": "Robberies in Queens last year",
             "crime_types": ["Robbery"], "places": ["Queens"]})
    out = await agent.plan_node({"message": "How many robberies in Queens last year?"})
    assert (out["plan"]["time_start"], out["plan"]["time_end"]) == ("2025-01-01", "2025-12-31")
    assert "'last year' was read as 2025-01-01 to 2025-12-31" in out["period_note"]


@pytest.mark.asyncio
async def test_follow_up_with_a_misspelled_type_and_a_relative_period(planner):
    last = {"semantic": plan_of("Robberies in Queens in 2024", crime_types=["Robbery"],
                                places=["Queens"], time_start="2024-01-01",
                                time_end="2024-12-31"),
            "places": [QUEENS]}
    planner({"standalone_question": "only burglery"})
    out = await agent.plan_node({"message": "only burglery", "last": last, "turns": [{}]})
    assert out["plan"]["crime_types"] == ["Burglary"] and out["reuse_places"]
    assert out["plan"]["time_start"] == "2024-01-01"
    planner({"standalone_question": "what about last year?"})
    out = await agent.plan_node({"message": "what about last year?", "last": last,
                                 "turns": [{}]})
    assert out["plan"]["time_start"] == "2025-01-01" and out["plan"]["crime_types"] == ["Robbery"]
    assert out["follow_up"] == ["period"] and "2025-01-01" in out["period_note"]


@pytest.mark.asyncio
async def test_follow_up_to_the_safest_question_keeps_the_ascending_rate(planner):
    last = {"semantic": plan_of("What is the safest borough?"), "places": []}
    planner({"standalone_question": "what about 2023?", "time_start": "2023-01-01",
             "time_end": "2023-12-31"})
    out = await agent.plan_node({"message": "what about 2023?", "last": last, "turns": [{}]})
    assert (out["plan"]["metric"], out["plan"]["sort"]) == ("rate_per_100k", "asc")
    assert out["plan"]["time_start"] == "2023-01-01"


@pytest.mark.asyncio
async def test_future_period_in_the_planner_becomes_a_clarification(planner):
    planner({"standalone_question": "Robberies in 2030", "time_start": "2030-01-01",
             "time_end": "2030-12-31"})
    out = await agent.plan_node({"message": "How many robberies in 2030?"})
    assert out["plan"]["clarification"] and semantic.route(out["plan"], CTX) == "clarify"
