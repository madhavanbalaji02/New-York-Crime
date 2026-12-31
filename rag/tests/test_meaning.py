"""Limits read against the plan (meaning.py): each rule with the case it must not touch.

This check is an experiment. It misses some limits that ordinary words hide; see the study report.
"""

import os

import pytest
from contract import pipeline, reference, score, world

from nyc_crime_rag import limits, scope

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
Y = {"time_start": "2024-01-01", "time_end": "2024-12-31"}
ROB = {"crime_types": ["Robbery"], "places": ["Brooklyn"], **Y}
RATE = {**ROB, "metric": "rate_per_100k"}
CARS = {"crime_types": ["Motor Vehicle Theft"], "places": ["Queens"], **Y}
THEFT = {**CARS, "crime_types": ["Petit Larceny", "Grand Larceny"]}
WANT = {"types": ["Robbery"], "areas": [("borough", "Brooklyn")], **Y}


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def ask(cur, message, plan):
    return pipeline.converse(cur, [(message, plan)])[-1]


@needs_pg
@pytest.mark.parametrize("message,plan,want", [
    ("Robberies for every 100,000 people living in Brooklyn in 2024", RATE, {**WANT, "measure": "rate"}),
    ("Robberies per 100k in Brooklyn in 2024", RATE, {**WANT, "measure": "rate"}),
    ("How many vehicles got stolen in Queens in 2024?", CARS, {"types": ["Motor Vehicle Theft"], "areas": [("borough", "Queens")], **Y}),
    ("Council District 8 covers two boroughs. How many robberies did the Manhattan side of it have in 2024?", {**ROB, "places": ["Council District 8", "Manhattan"],
     "constraints": [{"text": "covers two boroughs", "kind": "aside"}]},
     {"types": ["Robbery"], "areas": [("council_district", 8), ("borough", "Manhattan")], "mode": "within", **Y}),
    ("My landlord swears crime is up. How many robberies did Brooklyn have in 2024?", ROB, WANT),
    ("How many robberies did Brooklyn rack up in 2024? I only wondered.", ROB, WANT),
    ("What fraction of robberies in 2024 unfolded in the subway?", {**ROB, "places": [], "metric": "share", "subway_premises": True},
     {"types": ["Robbery"], "measure": "share", "part": {"subway": True}, **Y}),
])
def test_a_phrase_the_plan_holds_is_not_a_missing_filter(cur, message, plan, want):
    t = ask(cur, message, plan)
    assert t.outcome == "answered", t.answer
    assert score.matches(t, want, reference.answer(want)) is None, t.answer


@needs_pg
@pytest.mark.parametrize("message,plan", [
    ("Robberies per 100,000 commuters in Brooklyn in 2024", RATE), ("Robberies per 100,000 households in Brooklyn in 2024", RATE),
    ("How many motorcycles were stolen in Queens in 2024?", CARS), ("How many luxury vehicles were stolen in Queens in 2024?", CARS),
    ("How many Citi Bikes were stolen in Queens in 2024?", THEFT), ("How many stolen parcels were there in Queens in 2024?", THEFT),
    ("How many veterans were robbed in Brooklyn in 2024?", ROB), ("How many dollars were lost to robbery in Brooklyn in 2024?", ROB),
    ("Robberies in Brooklyn in 2024, basements only", ROB), ("Robberies in Brooklyn in 2024, limited to electronics", ROB),
    ("Only scooter robberies in Brooklyn in 2024", ROB), ("Robberies in Brooklyn in 2024 (daylight ones)", ROB),
    ("Robberies in Brooklyn in 2024, but just the ones with witnesses", ROB), ("How many robberies in Brooklyn in 2024 made headlines?", ROB),
    ("How many robberies in Brooklyn in 2024 remained open?", ROB),
    ("How many police shootings were there in Brooklyn in 2024?", {**ROB, "crime_types": [], "dataset": "shootings"}),
])
def test_a_limit_no_field_holds_gets_no_figure(cur, message, plan):
    t = ask(cur, message, plan)
    assert t.outcome != "answered" and t.table is None and t.query is None, t.answer


def test_the_planner_saying_nothing_does_not_help_it():
    """The check reads the question and the plan, never what the planner reports about itself."""
    plan = {"intent": "data", "dataset": "complaints", **ROB, "reason": "every limit is applied", "clarification": None}
    assert limits.unsupported(plan, "Robberies in Brooklyn in 2024, scooters only")


@pytest.mark.parametrize("message,kind", [
    ("Which council districts in Manhattan had the most robberies?", "council_district"), ("What are the safest neighborhoods in Queens?", "neighborhood"),
    ("What were the three most common crimes?", "crime_type"), ("Which of precincts 40 and 44 had the most robberies?", None), ("How many precincts are there?", None),
])
def test_rows_asked_for_and_not_planned(message, kind):
    assert limits.ranked_kind(message) == kind


def test_an_opinion_is_not_part_of_the_question_and_a_limit_is():
    assert "swears" not in scope.asked("My landlord swears crime is up. How many robberies were there?")
    assert "gun" in scope.asked("I only care about gun crime. How many robberies were there?")
