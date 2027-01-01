"""A follow-up's change needs two readings, a source in the message, and nothing else in it that limits the count."""

import os

import pytest
from contract import pipeline, world

from nyc_crime_rag import agree
from nyc_crime_rag.updates import ConstraintUpdate as Op

BASE = {"intent": "data", "dataset": "complaints", "metric": "count", "places": ["Brooklyn"], "crime_types": ["Robbery"], "dimensions": [], "time_grain": "none",
        "comparison": "none", "time_start": "2023-01-01", "time_end": "2023-12-31", "sex": None, "age_group": None, "cut_places": []}
TWO = {**BASE, "comparison": "between_periods", "time_start": "2022-01-01", "time_end": "2023-12-31", "include_percent_change": True}
WOMEN = {**BASE, "dataset": "arrests", "sex": "Female"}


def op(o, slot, value, evidence):
    return Op(op=o, slot=slot, value=value, evidence=evidence)


def decide(previous, message, fields, *ops, words=None):
    return agree.decide(previous, message, {**previous, **fields}, list(ops), words)


def test_two_readings_with_a_source_are_applied_and_the_rest_is_kept():
    d = decide(WOMEN, "men this time", {"sex": "Male"}, op("REPLACE", "sex", "Male", "men this time"))
    assert d.read and d.read.changes == {"sex": "Male"}
    assert {k: v for k, v in d.state.items() if k != "sex"} == {k: v for k, v in agree.state(WOMEN).items() if k != "sex"}


def test_add_keeps_what_was_there_even_when_the_fields_show_only_the_addition():
    d = decide(BASE, "count burglaries too", {"crime_types": ["Burglary"]}, op("ADD", "crime", "Burglary", "count burglaries too"))
    assert d.read.changes["crime_types"] == ["Robbery", "Burglary"]


@pytest.mark.parametrize("ops", [(), (op("REPLACE", "crime", "Burglary", "count burglaries too"),)])
def test_add_or_replace_is_never_guessed(ops):
    assert decide(BASE, "count burglaries too", {"crime_types": ["Burglary"]}, *ops, words={**BASE, "crime_types": ["Burglary"]}).ask


def test_one_of_the_two_years_ends_the_comparison():
    d = decide(TWO, "just give me the 2023 number", {"comparison": "none", "time_start": "2023-01-01"})
    assert d.read.changes["comparison"] == "none" and d.read.changes["time_start"] == "2023-01-01" and not d.read.changes["include_percent_change"]


@pytest.mark.parametrize("previous, message, fields, ops", [
    (WOMEN, "men this time", {"sex": "Female"}, [op("REPLACE", "sex", "Male", "men this time")]),  # the readings differ
    (WOMEN, "men this time", {"sex": "Male", "places": []}, [op("REPLACE", "sex", "Male", "men this time")]),  # a part nobody mentioned went away
    (WOMEN, "men this time", {"sex": "Male"}, [op("REPLACE", "sex", "Male", "switch to men")]),  # words that are not in the message
    (WOMEN, "and the younger ones?", {"age_group": "18-24"}, [op("CLARIFY", "age", None, "younger ones")]),
    (BASE, "what about there?", {"places": ["Queens"]}, [op("REPLACE", "place", "Queens", "what about there")]),  # agreed, and nobody said Queens
    (BASE, "the year after", {"time_start": "2019-01-01", "time_end": "2019-12-31"}, [op("REPLACE", "period", "2019", "the year after")]),
    (WOMEN, "only in Queens", {"sex": None, "places": ["Queens"]}, [op("REPLACE", "place", "Queens", "in Queens"), op("REMOVE", "sex", None, "only")]),
    (WOMEN, "women with children", {"age_group": "<18"}, [op("ADD", "age", "<18", "with children")]),
    (WOMEN, "men who had knives", {"sex": "Male"}, [op("REPLACE", "sex", "Male", "men who had knives")]),
    (WOMEN, "armed men", {"sex": "Male"}, [op("REPLACE", "sex", "Male", "armed men")]),
    (BASE, "Queens when it rained", {"places": ["Queens"]}, [op("REPLACE", "place", "Queens", "Queens")]),
    (BASE, "show me each month it rained", {"dimensions": ["month"]}, [op("ADD", "rows", "month", "show me each month it rained")]),
])
def test_anything_else_is_asked_about(previous, message, fields, ops):
    d = decide(previous, message, fields, *ops)
    assert d.ask and not d.read


def test_the_query_must_be_the_validated_state():
    want = agree.state(WOMEN)
    place = [{"mentioned": "Brooklyn"}]
    right = {"p1": "2023-01-01", "p2": ["Robbery"], "p3": "F"}
    assert agree.query_problems(want, WOMEN, place, "SELECT count(*)", right) == []
    for plan, params, sql in ((WOMEN, {**right, "p3": "M"}, ""), (WOMEN, {"p1": "2023-01-01", "p2": ["Robbery"]}, ""), (WOMEN, {**right, "p2": ["Burglary"]}, ""),
                              (WOMEN, {**right, "p4": "18-24"}, ""), (WOMEN, {**right, "p1": "2022-01-01"}, ""), (WOMEN, right, "GROUP BY month"),
                              ({**WOMEN, "sex": "Male"}, right, "")):
        assert agree.query_problems(want, plan, place, sql, params)


DSN = os.environ.get("RAG_TEST_PG_DSN")


@pytest.fixture(scope="module")
def cur():
    if not DSN:
        pytest.skip("needs PostgreSQL")
    import psycopg
    with psycopg.connect(DSN, autocommit=True) as c, c.cursor() as k:
        world.load(k)
        yield k


ROB = {"places": ["Brooklyn"], "crime_types": ["Robbery"], "time_start": "2023-01-01", "time_end": "2023-12-31"}
CHANGE = {**ROB, "time_start": "2022-01-01", "comparison": "between_periods", "include_percent_change": True}
ARR = {**ROB, "dataset": "arrests", "about_arrests": True, "about_people": True, "sex": "Female"}
Q1, Q2, Q3, Q4 = ("How many robberies were reported in Brooklyn in 2023?", "How did robberies in Brooklyn change from 2022 to 2023?",
                  "How many women were arrested for robbery in Brooklyn in 2023?", "Robberies by month in Brooklyn in 2023")


def crimes(*types, year=2023):
    return sum(r.borough == "Brooklyn" and r.type in types and r.at.year == year for r in world.WORLD["crimes"])


def second(cur, q, form, message, **fields):
    return pipeline.converse(cur, [(q, form), (message, {**form, "refers_to_previous_result": True, **fields})])[1]


def u(o, slot, value, evidence):
    return {"op": o, "slot": slot, "value": value, "evidence": evidence}


def test_the_named_regressions_end_to_end(cur):
    t = second(cur, Q2, CHANGE, "Just give me the 2023 number", **ROB, comparison="none", include_percent_change=False)
    assert t.outcome == "answered" and f"{crimes('Robbery')}" in t.answer and f"{crimes('Robbery', year=2022)}" not in t.answer
    t = second(cur, Q1, ROB, "count burglaries too", crime_types=["Burglary"], updates=[u("ADD", "crime", "Burglary", "count burglaries too")])
    assert t.outcome == "answered" and str(crimes("Robbery", "Burglary")) in t.answer
    t = second(cur, Q4, {**ROB, "dimensions": ["month"]}, "drop the month by month", dimensions=[], updates=[u("REMOVE", "rows", None, "drop the month by month")])
    assert t.outcome == "answered" and len(t.table["rows"]) == 1


@pytest.mark.parametrize("fields", [{}, {"refers_to_previous_result": False}, {"refers_to_previous_result": False, "intent": "off_topic"},
                                    {"dimensions": ["month"], "updates": [u("ADD", "rows", "month", "show me each month it rained")]}])
def test_rain_is_never_ignored(cur, fields):
    t = second(cur, Q1, ROB, "show me each month it rained", **fields)
    assert t.outcome != "answered" and not t.table


@pytest.mark.parametrize("fields", [{}, {"age_group": "<18"}, {"age_group": "<18", "updates": [u("ADD", "age", "<18", "women with children")]}])
def test_women_with_children_are_not_girls(cur, fields):
    t = second(cur, Q3, ARR, "Now women with children", **fields)
    assert t.outcome != "answered" and not t.table


@pytest.mark.parametrize("message", ["burglaries instead, whose victim moved away", "And in Queens, whose cases were dropped", "men whose lawyer was late"])
@pytest.mark.parametrize("form, q", [(ROB, Q1), (ARR, Q3)])
def test_a_clause_about_the_cases_is_never_taken_for_other_records(cur, message, form, q):
    fields = {"crime_types": ["Burglary"]} if "burglar" in message else {"places": ["Queens"]} if "Queens" in message else {"sex": "Male"}
    t = second(cur, q, form, message, **fields)
    assert t.outcome != "answered" and not t.table


def test_a_clause_is_not_handed_to_the_reader_of_other_records():
    d = decide(BASE, "burglaries instead, whose victim moved away", {"crime_types": ["Burglary"]},
               words={**BASE, "dataset": "demographics", "crime_types": ["Burglary"]})
    assert d.ask and d.why == "describes people"


def test_a_value_the_message_names_must_be_in_the_new_state_even_when_both_readings_leave_it_out():
    d = decide(WOMEN, "men in Queens", {"places": ["Queens"]}, op("REPLACE", "place", "Queens", "in Queens"))
    assert d.ask and d.why == "sex not held"
