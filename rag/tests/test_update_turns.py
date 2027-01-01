"""Follow-ups that edit the question before, through the whole graph on the made-up records."""

import os

import pytest
from contract import pipeline, world

DSN = os.environ.get("RAG_TEST_PG_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="needs PostgreSQL")


@pytest.fixture(scope="module")
def cur():
    import psycopg
    with psycopg.connect(DSN, autocommit=True) as c, c.cursor() as k:
        world.load(k)
        yield k


Q = "How many women were arrested for robbery in Brooklyn in 2023?"
FORM = {"places": ["Brooklyn"], "crime_types": ["Robbery"], "time_start": "2023-01-01", "time_end": "2023-12-31", "sex": "Female",
        "dataset": "arrests", "about_arrests": True, "about_people": True}


def turn(cur, message):
    return pipeline.converse(cur, [(Q, FORM), (message, {**FORM, "refers_to_previous_result": True})])[1]


def count(**want):
    return sum(r.sex[0] == want.get("sex", r.sex[0]) and r.borough == want.get("borough", "Brooklyn") and r.type == "Robbery" and r.at.year == 2023
               for r in world.WORLD["arrests"])


@pytest.mark.parametrize("message, want", [("Switch to men", {"sex": "M"}), ("Swap Brooklyn for Queens", {"sex": "F", "borough": "Queens"}),
                                           ("Remove the sex filter", {})])
def test_an_edit_gives_the_figure_of_the_edited_question(cur, message, want):
    got = turn(cur, message)
    assert got.outcome == "answered" and str(count(**want)) in got.answer


@pytest.mark.parametrize("message", ["Use 2024 but skip holidays", "Remove the women who were released", "Everyone with a record", "Split it by weapon"])
def test_an_edit_understood_in_part_gets_no_figure(cur, message):
    assert turn(cur, message).outcome == "clarify"
