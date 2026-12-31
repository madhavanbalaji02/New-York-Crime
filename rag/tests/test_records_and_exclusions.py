"""Which records a question counts, and what an exclusion leaves.

From the second live check of December 31, 2026 (20 turns, `contract/recheck_forms.json`): arrested men
and women were counted among crime victims, because the planner had also said that the question was
"about people". What the words or the planner name explicitly now decides.
"""

import json
import os
from pathlib import Path

import pytest
from contract import pipeline, reference, score, world

from nyc_crime_rag import compiler, limits, scope, semantic

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
FORMS = {i: t for i, t in json.loads((Path(__file__).parent / "contract" / "recheck_forms.json").read_text())}
Y = {"time_start": "2024-01-01", "time_end": "2024-12-31"}
ROB = {"crime_types": ["Robbery"], "places": ["Brooklyn"], **Y}
ARRESTS = {**ROB, "dataset": "arrests", "about_arrests": True, "about_people": True}  # as the real planner sends it
VICTIMS = {**ROB, "dataset": "demographics", "about_people": True}
WANT = {"types": ["Robbery"], "areas": [("borough", "Brooklyn")], **Y}


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def ask(cur, *turns):
    return pipeline.converse(cur, list(turns))[-1]


def right(t, e):
    assert t.outcome == "answered", t.answer
    assert score.matches(t, e, reference.answer(e)) is None, t.answer


def counts(t, table):
    assert t.query and table in t.query, (t.query, t.answer)


# ── which records ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("message,plan,want", [
    ("How many people were arrested?", {"dataset": "arrests", "about_arrests": True, "about_people": True}, "arrests"),
    ("How many people were arrested?", {"dataset": "demographics", "about_people": True}, "arrests"),
    ("How many people were arrested?", {"dataset": "complaints", "about_people": True}, "arrests"),
    ("Were more men or women taken into custody?", {"dataset": "demographics", "about_people": True}, "arrests"),
    ("How many robbery suspects were arrested?", {"dataset": "arrests", "about_people": True}, "arrests"),
    ("How many victims were women?", {"dataset": "demographics", "about_people": True}, "demographics"),
    ("How many victims were women?", {"dataset": "arrests", "about_people": True}, "demographics"),
    ("How many suspects were under 18?", {"dataset": "complaints", "about_people": True}, "demographics"),
    ("How many people were robbed?", {"dataset": "complaints", "about_people": True}, "complaints"),
    ("How many people reported a burglary?", {"dataset": "complaints", "about_people": True}, "complaints"),
    ("How many robberies led to an arrest?", {"dataset": "complaints"}, "complaints"),
    ("How many robberies resulted in arrests?", {"dataset": "complaints"}, "complaints"),
    ("And the victims?", {"dataset": "arrests", "about_people": True, "refers_to_previous_result": True}, "demographics"),
    ("How many robberies, not arrests?", {"dataset": "complaints"}, "complaints"),
    ("How many people were shot?", {"dataset": "shootings", "about_people": True}, "shootings"),
])
def test_named_records_win_over_about_people(message, plan, want):
    p = semantic.normalize({"intent": "data", **plan}, message)
    assert p["dataset"] == want
    assert p["dataset"] == "shootings" or p["about_people"] == (want == "demographics") and p["about_arrests"] == (want == "arrests")


@needs_pg
@pytest.mark.parametrize("message,plan,want", [
    ("How many people were arrested for robbery in Brooklyn in 2024?", ARRESTS, {**WANT, "data": "arrests"}),
    ("How many women were arrested for robbery in Brooklyn in 2024?", {**ARRESTS, "sex": "Female"}, {**WANT, "data": "arrests", "sex": "Female"}),
    ("How many robbery arrests, not complaints, were there in Brooklyn in 2024?", ARRESTS, {**WANT, "data": "arrests"}),
    ("How many robbery complaints, not arrests, were there in Brooklyn in 2024?", ROB, WANT),
    ("How many people were robbed in Brooklyn in 2024?", {**ROB, "about_people": True}, WANT),
])
def test_the_figure_is_from_those_records(cur, message, plan, want):
    right(ask(cur, (message, plan)), want)


@needs_pg
@pytest.mark.parametrize("message,extra,column", [
    ("Were more men or women arrested for robbery in Brooklyn in 2024?", {}, "sex"),
    ("Robbery arrests in Brooklyn in 2024 by age group", {"dimensions": ["age_group"]}, "age_group"),
])
def test_arrested_people_by_sex_or_age_are_arrests(cur, message, extra, column):
    t = ask(cur, (message, {**ARRESTS, **extra}))
    counts(t, "FROM arrests ")
    assert column in t.table["columns"] and "arrests" in t.table["columns"] and "victim" not in t.answer


@needs_pg
def test_victims_and_suspects_stay_what_they_are(cur):
    for who, role in (("victims", "victim"), ("suspects", "suspect")):
        t = ask(cur, (f"How many robbery {who} in Brooklyn in 2024 were women?", {**VICTIMS, "role": role, "sex": "Female"}))
        assert t.outcome == "answered" and f"recorded {role}" in t.answer and "arrest" not in t.answer


@needs_pg
def test_a_follow_up_about_the_people_keeps_the_records(cur):
    first = ("How many people were arrested for robbery in Brooklyn in 2024?", ARRESTS)
    t = ask(cur, first, ("How many of them were women?", {"dataset": "demographics", "about_people": True, "sex": "Female", "refers_to_previous_result": True}))
    right(t, {**WANT, "data": "arrests", "sex": "Female"})


@needs_pg
@pytest.mark.parametrize("message,plan", [
    ("Compare robbery arrests and robbery complaints in Brooklyn in 2024", ROB),
    ("Did robbery complaints outnumber arrests in Brooklyn in 2024?", ROB),
    ("How many victims of arrested robbers were there in Brooklyn in 2024?", ARRESTS),
    ("How many robbery victims and suspects were there in Brooklyn in 2024?", VICTIMS),
    ("How many shooting arrests were there in Brooklyn in 2024?", {**ARRESTS, "crime_types": []}),
    ("How many people were arrested for robbing women in Brooklyn in 2024?", ARRESTS),
    ("How many robberies in Brooklyn in 2024 that were not arrests?", ROB),
    ("Break down robbery arrests in Brooklyn in 2024 by race", {**ARRESTS, "dimensions": ["race"]}),
])
def test_two_kinds_of_records_never_become_one_figure(cur, message, plan):
    t = ask(cur, (message, plan))
    assert t.outcome != "answered" and t.table is None and t.query is None


def test_arrests_per_100_complaints_still_uses_both():
    assert limits.records_mixed({"metric": "arrests_per_100_complaints"}, "arrests compared with complaints") is None


def test_answers_kept_from_before_these_rules_are_not_reused():
    from nyc_crime_rag.answer_cache import CACHE_SCHEMA

    assert CACHE_SCHEMA not in ("7", "8", "8-2")


# ── what an exclusion leaves ────────────────────────────────────────────────────────────

NAMED = {"types": ["Robbery"], **Y, "areas": [("borough", b) for b in ("Manhattan", "Bronx", "Queens", "Staten Island")], "mode": "together"}
REST = {"types": ["Robbery"], **Y, "cuts": [("borough", "Brooklyn")]}
CITY = {"crime_types": ["Robbery"], **Y}


@needs_pg
def test_the_two_meanings_differ_by_the_records_with_no_borough(cur):
    named, rest = (reference.answer(e)["rows"][()] for e in (NAMED, REST))
    assert rest > named
    cur.execute("""SELECT count(*) FROM crime_incidents WHERE "BOROUGH" IS NULL AND "CRIME_TYPE_CLEAN" = 'Robbery' AND "YEAR" = 2024""")
    assert rest - named == cur.fetchone()[0]


@needs_pg
@pytest.mark.parametrize("message", [
    "Robberies in 2024 in every borough except Brooklyn", "Robberies in 2024 in all boroughs but Brooklyn",
    "Robberies in 2024 in any borough other than Brooklyn", "Total robberies in 2024 across the four boroughs other than Brooklyn",
    "Leaving Brooklyn out, how many robberies did the other boroughs have in 2024, combined?",
    "Forget about Brooklyn. How many robberies did the other four boroughs have in 2024?",
])
def test_remaining_boroughs_are_the_named_ones(cur, message):
    t = ask(cur, (message, CITY))
    right(t, NAMED)
    assert "no published location" not in t.answer


@needs_pg
@pytest.mark.parametrize("message", [
    "Robberies in 2024 in the city except Brooklyn", "Robberies citywide in 2024 excluding Brooklyn", "Robberies outside Brooklyn in 2024",
    "Robberies in 2024 everywhere except Brooklyn", "Don't count Brooklyn: how many robberies were there citywide in 2024?",
    "Without counting Brooklyn, how many robberies took place in New York City in 2024?",
])
def test_the_city_without_a_borough_is_every_other_record_and_says_so(cur, message):
    t = ask(cur, (message, CITY))
    right(t, REST)
    assert "Records with no published location are included" in t.answer


@needs_pg
def test_every_precinct_except_one_needs_a_known_precinct(cur):
    t = ask(cur, ("How many robberies were there in all precincts except the 75th in 2024?", CITY))
    cur.execute("""SELECT count(*) FROM crime_incidents WHERE "PRECINCT" <> 75 AND "CRIME_TYPE_CLEAN" = 'Robbery' AND "YEAR" = 2024""")
    assert t.table["rows"][0]["complaints"] == cur.fetchone()[0] and "no recorded precinct are not counted" in t.answer


def test_only_an_exclusion_from_areas_of_that_kind_is_named():
    assert scope.named_kind("every borough except Queens") == "borough"
    assert scope.named_kind("all precincts except the 75th") == "precinct"
    for text in ("the city except Queens", "robberies except the 73rd and 75th precincts", "robberies excluding the precincts 40 and 41", "Queens", "Queens except the 114th Precinct"):
        assert scope.named_kind(text) is None


def test_the_compiler_must_use_that_rule():
    plan = {"cut_within": "borough"}
    cut = ({"area_type": "borough", "name": "Queens", "area_id": "Queens"},)
    assert "cut_within" in compiler._required(plan, compiler.Scope((), cut), None)
    assert "cut_within" not in compiler._required({}, compiler.Scope((), cut), None)


@needs_pg
@pytest.mark.parametrize("words", ["not counting the 40th", "ignoring the 40th", "except the 40th", "skipping the 40th", "leaving out the 40th"])
def test_a_precinct_left_out_by_number_is_left_out(cur, words):
    t = ask(cur, (f"Which three Bronx precincts had the most robberies in 2024, {words}?",
                  {"crime_types": ["Robbery"], "places": ["Bronx"], "metric": "ranking", "dimensions": ["precinct"], "top_n": 3, "sort": "desc", **Y}))
    names = [r["precinct"].split(" (")[0] for r in t.table["rows"]]
    assert names[:2] == ["44th Precinct", "52nd Precinct"] and "40th Precinct" not in names and len(names) == 3


def test_a_number_that_is_not_a_precinct_is_not_left_out():
    assert not scope.find("Robberies in Brooklyn except the 4th of July").cut
    assert all(m.kind != "area" for m in scope.find("Which precincts were worst, not counting the 40th street ones").cut)


@needs_pg
def test_comparing_with_the_other_four_still_asks(cur):
    t = ask(cur, ("How does Queens compare to the other four boroughs for robberies in 2024?", {**CITY, "places": ["Queens"]}))
    assert t.outcome != "answered" and t.table is None


# ── the 20 recorded turns ───────────────────────────────────────────────────────────────


@needs_pg
def test_arrested_men_and_women_in_the_recorded_form(cur):
    t = pipeline.converse(cur, FORMS["N04"])[-1]
    counts(t, "FROM arrests ")
    assert "victim" not in t.answer


@needs_pg
@pytest.mark.parametrize("id_", ["N05", "N06", "N13"])
def test_recorded_exclusions_are_answered(cur, id_):
    t = pipeline.converse(cur, FORMS[id_][:1])[-1]
    assert t.outcome == "answered" and t.table["rows"], t.answer
