"""Source-grounded accounting of a question's limits (constraints.py). Every case runs the whole
pipeline on the made-up city with a scripted planner; no model is called. For each limit the planner is
wrong in every way it can be: silent, calling it harmless, quoting words nobody wrote, hiding it in a
wider phrase. None may lead to a figure."""

import os

import pytest
from contract import pipeline, reference, world

from nyc_crime_rag import accounting, constraints

DSN = os.environ.get("RAG_TEST_PG_DSN")
needs_pg = pytest.mark.skipif(not DSN, reason="RAG_TEST_PG_DSN not set (needs PostgreSQL)")
Y = {"time_start": "2024-01-01", "time_end": "2024-12-31"}


@pytest.fixture(scope="module")
def cur():
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(DSN, autocommit=True) as conn, conn.cursor() as c:
        world.load(c)
        yield c


def form(area="Brooklyn", kind="Robbery", **more):
    return {"crime_types": [kind] if kind else [], "places": [area] if area else [], **Y, **more}


def ask(cur, question, plan):
    [r] = pipeline.converse(cur, [(question, plan)])
    return r


def no_figure(r):
    # and no query ran: a question that is not answered never reaches the database
    assert r.outcome != "answered" and r.table is None and r.query is None, r.answer


LIMITS = [
    # flood zones
    ("How many robberies were there in Brooklyn's flood zone in 2024?", form(), "flood zone"),
    ("Robberies in the parts of Queens that flood, 2024", form("Queens"), "that flood"),
    ("Storm surge area robberies in Manhattan in 2024", form("Manhattan"), "Storm surge area"),
    # how long an investigation took
    ("How long did robbery investigations in Brooklyn take in 2024?", form(), "How long"),
    ("Median response time for burglaries in the Bronx in 2024", form("Bronx", "Burglary"), "Median response time"),
    ("How soon after the report were Brooklyn robberies closed in 2024?", form(), "How soon"),
    # ratios to things that are not counted here
    ("What was the ratio of robberies to police stations in Brooklyn in 2024?", form(), "police stations"),
    ("Robberies per police station in Brooklyn in 2024", form(), "per police station"),
    ("How many burglaries were there for every firehouse in Queens in 2024?", form("Queens", "Burglary"), "firehouse"),
    # breakdowns the plan lost
    ("Subway robberies by station in 2024", form("", subway_premises=True), "by station"),
    ("Show Manhattan robberies in 2024 for each train line", form("Manhattan"), "each train line"),
    # arrests and victims
    ("How many people arrested for robbery in Brooklyn in 2024 knew their victims?", form(dataset="arrests", about_arrests=True), "knew their victims"),
    # negation and exclusion
    ("How many robberies in Manhattan in 2024 had no witnesses?", form("Manhattan"), "no witnesses"),
    ("Robberies in Brooklyn in 2024, but leave out phone snatchings", form(), "leave out phone snatchings"),
    ("Burglaries in Queens in 2024 that weren't at private homes", form("Queens", "Burglary"), "private homes"),
    ("How many robberies in Queens in 2024 did not involve a weapon?", form("Queens"), "not involve a weapon"),
    ("How many robbery victims in Queens in 2024 saw an arrest made?", form("Queens"), "saw an arrest made"),
    # ordinary words that hide a limit
    ("How many small-time robberies did Manhattan have in 2024?", form("Manhattan"), "small-time"),
    ("How many notorious robberies did Manhattan have in 2024?", form("Manhattan"), "notorious"),
    ("How many violent burglaries were there in Queens in 2024?", form("Queens", "Burglary"), "violent"),
    ("I only care about bodegas. How many robberies were there in Brooklyn in 2024?", form(), "I only care about bodegas"),
    ("How many robberies were there in Brooklyn in 2024? They wore masks.", form(), "They wore masks"),
    ("Robberies of food couriers in Queens in 2024", form("Queens"), "food couriers"),
]


def wrong_planners(question, words):
    return {"silent": [], "silent about it": [{"text": question.split()[0], "kind": "measure"}],
            "harmless": [{"text": words, "kind": "aside"}], "wide": [{"text": question, "kind": "crime_type"}],
            "all harmless": [{"text": question, "kind": "aside"}],
            "words nobody wrote": [{"text": "near the harbour lights", "kind": "place"}, {"text": words, "kind": "aside"}],
            "right": [{"text": words, "kind": "unsupported"}]}


@needs_pg
@pytest.mark.parametrize("planner", list(wrong_planners("x", "x")))
@pytest.mark.parametrize(("question", "plan", "words"), LIMITS, ids=[w for *_, w in LIMITS])
def test_a_limit_never_gets_a_figure(cur, question, plan, words, planner):
    r = ask(cur, question, {**plan, "constraints": wrong_planners(question, words)[planner]})
    no_figure(r)


HARMLESS = [
    ("How many robberies were there in Brooklyn in 2024?", None),
    ("How many robberies were on file in Brooklyn for 2024? Thanks in advance!", None),
    ("How many robberies did the police record in Brooklyn in 2024?", None),
    ("Need Brooklyn robbery numbers, 2024", None),
    ("How many robberies showed up in the 2024 data for Brooklyn?", None),
    ("Can you pull the 2024 robbery total for Brooklyn, please?", None),
    ("How many times was a robbery reported in Brooklyn in 2024?", None),
    ("¿Cuántos robos se denunciaron en Brooklyn en 2024?", None),
    ("How many robberies were there in Brooklyn in 2024? It's for a school project.", "a school project"),
    ("My landlord wants to know: how many robberies did Brooklyn have in 2024?", "My landlord wants to know"),
    ("I'm writing a zoology paper. How many robberies were there in Brooklyn in 2024?", "zoology paper"),
]


@needs_pg
@pytest.mark.parametrize(("question", "aside"), HARMLESS)
def test_an_ordinary_way_to_ask_gets_the_figure(cur, question, aside):
    said = [{"text": aside, "kind": "aside"}] if aside else []
    r = ask(cur, question, {**form(), "constraints": said})
    n = reference.answer({"types": ["Robbery"], "areas": [("borough", "Brooklyn")], **Y})["rows"][()]
    assert str(n) in r.answer, r.answer


INVENTED = [{"sex": "Female", "dataset": "demographics", "role": "victim"}, {"age_group": "18-24", "dataset": "demographics", "role": "victim"},
            {"law_category": "Felony"}, {"completed": True}, {"subway_premises": True}, {"dataset": "arrests"}, {"metric": "rate_per_100k"}]


@needs_pg
@pytest.mark.parametrize("extra", INVENTED, ids=[next(iter(x)) + "-" + str(next(iter(x.values()))) for x in INVENTED])
def test_a_filter_nobody_asked_for_is_asked_about(cur, extra):
    claims = [{"text": "women under 25 in the subway", "kind": "person"}]  # its quotation is made up too
    r = ask(cur, "How many crimes were there in Brooklyn in 2024?", {**form(kind=""), **extra, "constraints": claims})
    no_figure(r)


@needs_pg
def test_a_place_only_the_planner_names_is_not_repeated_or_used(cur):
    r = ask(cur, "How many robberies were there in 2024?", {**form("Zanzibar Heights"), "constraints": [{"text": "Zanzibar Heights", "kind": "place"}]})
    assert "Zanzibar" not in r.answer
    no_figure(r)


@needs_pg
@pytest.mark.parametrize("claims", [[], [{"text": "Which precincts", "kind": "aside"}]])
def test_a_breakdown_the_planner_lost_is_given(cur, claims):
    r = ask(cur, "Which precincts in Brooklyn had the most robberies in 2024?", {**form(), "constraints": claims})
    assert r.outcome == "answered" and len([x for x in r.table["rows"] if x["precinct"] != "Not recorded"]) == 23, r.answer


@needs_pg
def test_which_stations_gets_a_row_for_each_station(cur):
    r = ask(cur, "Which subway stations had the most crime per million riders in 2024?",
            form("", "", dataset="subway", metric="per_million_riders", sort="desc", constraints=[]))
    assert r.outcome == "answered" and len(r.table["rows"]) > 1, r.answer


@needs_pg
def test_people_arrested_are_arrests_not_victims(cur):
    r = ask(cur, "How many people were arrested for robbery in Brooklyn in 2024?",
            {**form(), "about_people": True, "dataset": "demographics", "role": "victim", "constraints": []})
    n = reference.answer({"data": "arrests", "types": ["Robbery"], "areas": [("borough", "Brooklyn")], **Y})["rows"][()]
    assert str(n) in r.answer and "arrest" in r.answer, r.answer


@needs_pg
def test_a_left_out_borough_is_left_out(cur):
    r = ask(cur, "How many robberies were there in every borough except Queens in 2024?", {**form(""), "constraints": []})
    n = sum(reference.answer({"types": ["Robbery"], "areas": [("borough", b)], **Y})["rows"][()] for b in ("Brooklyn", "Manhattan", "Bronx", "Staten Island"))
    assert f"{n:,}" in r.answer, r.answer


@needs_pg
def test_a_filter_asked_for_earlier_still_counts_in_a_follow_up(cur):
    first = form(kind="", law_category="Felony")
    a, b = pipeline.converse(cur, [("How many felonies were there in Brooklyn in 2024?", first),
                                   ("And in 2023?", {**first, "time_start": "2023-01-01", "time_end": "2023-12-31", "refers_to_previous_result": True})])
    assert [a.outcome, b.outcome] == ["answered"] * 2, b.answer


def test_quoted_words_must_stand_in_the_question():
    q = "How many robberies happened in Brooklyn’s flood zone, in 2024?"
    assert constraints.locate("flood zone", q) and constraints.locate("Brooklyn's flood zone", q)
    for made_up in ("flood zones", "lood zone", "zone flood", "", "  ", "robberies in Brooklyn", "2024 flood"):
        assert constraints.locate(made_up, q) is None, made_up


def test_calling_a_word_harmless_is_not_enough():
    def left(q, claims):
        got = accounting.account(q, names=["Brooklyn"], has_types=True)
        return [o.phrase for o in constraints.check(q, claims, got.toks, got.strict.__contains__)]

    aside = "How many robberies were there in Brooklyn? My zoology class asked."
    assert left(aside, [{"text": "zoology class", "kind": "aside"}]) == []
    assert left(aside, [])  # the sentence alone is one vote
    inside = "How many zoology robberies were there in Brooklyn?"
    assert left(inside, [{"text": "zoology", "kind": "aside"}])  # the planner alone is one vote


def _read(q):
    return accounting.account(q, names=["Brooklyn"], has_types=True)


@pytest.mark.parametrize(("question", "word"), [
    ("How many robberies were there in Brooklyn? Many of them wore masks outside.", "masks"),
    ("I only care about bodegas. How many robberies were there in Brooklyn?", "bodegas"),
])
def test_a_sentence_that_goes_on_about_the_crimes_is_not_an_aside(question, word):
    toks = _read(question).toks
    assert word not in {toks[i].text for i in constraints.asides(toks)}


def test_a_measure_other_than_a_count_is_not_answered_with_one():
    got = _read("How long were robberies in Brooklyn?")
    assert "How long" in [o.phrase for o in constraints.check("How long were robberies in Brooklyn?", [], got.toks, got.strict.__contains__)]


def test_a_thing_left_out_must_be_left_out_by_the_plan():
    q = "How many robberies in Brooklyn did not involve a weapon?"
    got = _read(q)
    plan = {"crime_types": ["Robbery"], "dataset": "complaints"}
    assert constraints.unapplied(plan, q, got.toks, got.strict.__contains__, False)
