"""Limits made of everyday words, references to a list on the page, and claims in words beside figures.

One section per root cause of the second review of December 31, 2026. As in test_constraint_accounting,
planner replies are often wrong on purpose.
"""

import pytest
from contract import pipeline
from contract.ordinary import D, Y
from test_constraint_accounting import (  # noqa: F401
    QN,
    ROB,
    Y25,
    T,
    _all_claims,
    cur,
    declined,
    needs_pg,
    right,
)

from nyc_crime_rag import (
    accounting,
    agent,
    answer_cache,
    compiler,
    limits,
    resolve,
    scope,
    semantic,
    wording,
)

P24 = {**ROB, **Y(2024)}

# ── dates in more shapes ─────────────────────────────────────────────────────────────────


@needs_pg
@pytest.mark.parametrize(("dates", "want"), [
    ("from March 5-12, 2025", D("2025-03-05", "2025-03-12")), ("in H1 2025", D("2025-01-01", "2025-06-30")),
    ("in 03/2025", D("2025-03-01", "2025-03-31")), ("in the last 10 days of March 2025", D("2025-03-22", "2025-03-31")),
    ("in the three months before March 2025", D("2024-12-01", "2025-02-28")), ("in 2025 before June", D("2025-01-01", "2025-05-31")),
])
def test_the_dates_written_are_the_dates_counted(cur, dates, want):  # noqa: F811
    right(cur, [(f"How many robberies were there {dates}?", ROB)], **T, **want)


@needs_pg
@pytest.mark.parametrize("dates", ["in even-numbered months of 2025", "every other month in 2025", "two years before 2025", "during the lockdown"])
def test_dates_no_single_period_holds_are_asked_about(cur, dates):  # noqa: F811
    declined(cur, [(f"How many robberies were there {dates}?", ROB)])


# ── everyday words that limit ────────────────────────────────────────────────────────────

LIMITING = ["at work", "at school", "of students", "by a landlord", "against their own mother", "while it was raining", "for drug money", "that were reported late",
            "with nothing taken", "involving three suspects", "in the open", "by the same person", "in low-income neighborhoods", "on working days",
            "in a typical week", "that went to trial", "that happened to couriers", "that made the news", "involving e-bikes", "at subway station entrances"]


@needs_pg
@pytest.mark.parametrize("limit", LIMITING)
def test_an_everyday_word_that_limits_is_never_dropped(cur, limit):  # noqa: F811
    declined(cur, [(f"How many robberies {limit} were there in 2025?", ROB)])


@needs_pg
@pytest.mark.parametrize("asked", ["How many student robberies were there in 2025?", "How many robberies happened to delivery drivers in 2025?", "How many car break-ins were there in 2025?", "How many purse snatchings were there in 2025?",
                                   "How many people were arrested more than once in 2025?", "Show cumulative robberies by month in 2025", "How many robberies a day were there in 2025?"])
def test_a_measure_or_type_the_data_lacks_is_declined(cur, asked):  # noqa: F811
    declined(cur, [(asked, ROB)])


@pytest.mark.parametrize("asked", [
    "My boss wants to know how many robberies there were in 2025", "How many robberies were there in 2025? It's for my students", "I work in Queens, how many robberies were there in 2025?",
    "For a school project, how many robberies were there in Queens?", "I'm late for a meeting, robberies in 2025 please", "My landlord asked me about robberies in Queens",
    "How many robbery reports did the police take in 2025?", "How many times was someone robbed in 2025?"])
def test_the_same_words_around_a_question_limit_nothing(asked):
    assert accounting.unknown(asked, has_types=True) == [] if hasattr(accounting, "unknown") else limits.unsupported({**ROB, "places": [], "dimensions": []}, asked) == []


# ── crime words ──────────────────────────────────────────────────────────────────────────


def test_a_category_keeps_its_law_category():
    p = limits.restore({"dataset": "complaints", "crime_types": ["Violent"], "dimensions": [], "places": []}, "How many violent felonies were there in 2025?")
    assert (p["crime_types"], p["law_category"]) == (["Violent"], "Felony")


def test_the_seven_major_felonies_are_seven_types():
    p = limits.restore({"dataset": "complaints", "crime_types": [], "law_category": "Felony", "dimensions": [], "places": []}, "How many of the seven major felonies in 2025?")
    assert p["crime_types"] == list(semantic.MAJOR_SEVEN) and p["law_category"] is None


def test_a_type_nobody_named_is_not_counted_alone():
    assert resolve._named_types(["Robbery"], "How many crimes were there in 2025?") == ([], [])
    assert set(resolve._named_types(["Felony Assault"], "How many assaults were there in 2025?")[0]) == {"Felony Assault", "Misdemeanor Assault"}
    assert resolve._named_types(["Felony Assault"], "How many felony assaults were there in 2025?")[0] == ["Felony Assault"]


# ── "the second one", "those five" ───────────────────────────────────────────────────────

SHOWN = {"kind": "precinct", "names": ["40th Precinct", "75th Precinct", "44th Precinct"], "more": False}


@pytest.mark.parametrize(("said", "rows"), [
    ("What about the second one in 2024?", ["75th Precinct"]), ("And the last one?", ["44th Precinct"]), ("How many burglaries in the third-highest?", ["44th Precinct"]),
    ("How did those precincts do in 2024?", SHOWN["names"]), ("Which was the lowest of those in 2024?", SHOWN["names"]), ("How many burglaries did those three have?", SHOWN["names"])])
def test_a_reference_to_the_list_means_its_rows(said, rows):
    assert scope.shown_rows(SHOWN, said) == (rows, None)


@pytest.mark.parametrize("said", ["What about the sixth one?", "How many burglaries did those five have?"])
def test_a_reference_the_list_cannot_answer_is_asked_about(said):
    rows, ask = scope.shown_rows(SHOWN, said)
    assert rows is None and ask


@pytest.mark.parametrize("said", ["How many of those robberies were completed?", "What about the last two years?", "And in the second quarter?", "What about Queens?"])
def test_other_follow_ups_do_not_point_at_the_list(said):
    assert scope.shown_rows(SHOWN, said) == (None, None)


@needs_pg
def test_the_second_row_is_the_one_counted_not_a_new_ranking(cur):  # noqa: F811
    top = ("Top 3 precincts for robbery in 2025", {**ROB, "dimensions": ["precinct"], "metric": "ranking", "sort": "desc", "top_n": 3})
    first = pipeline.converse(cur, [top])[-1]
    second = first.table["rows"][1]["precinct"]
    got = pipeline.converse(cur, [top, ("How many were there in the second one in 2024?", {**ROB, "dimensions": ["precinct"], "metric": "ranking", "sort": "desc", **Y(2024)})])[-1]
    alone = pipeline.converse(cur, [(f"How many robberies in the {second} in 2024?", {**P24, "places": [second]})])[-1]
    assert got.table and len(got.table["rows"]) == 1
    assert got.table["rows"][0]["complaints"] == alone.table["rows"][0]["complaints"]


# ── taking one limit back ────────────────────────────────────────────────────────────────


def test_only_the_limit_named_is_taken_back():
    plan = {**ROB, "places": [], "dimensions": []}
    both = limits.unsupported(plan, "How many robberies with a knife at night in 2025?")
    assert len(both) == 2
    left = limits.still_open([d.__dict__ if isinstance(d, limits.Declined) else d for d in both], "Forget the knife")
    assert len(left) == 1 and "time of day" in left[0].what
    assert limits.still_open([d.__dict__ for d in both], "Without that") == []


@needs_pg
def test_including_the_completed_ones_too_drops_the_filter(cur):  # noqa: F811
    tried = ("How many attempted robberies were there in Queens in 2025?", {**ROB, "places": ["Queens"], "completed": False})
    right(cur, [tried, ("Now include the completed ones too", {**ROB, "completed": True})], areas=[QN], **T, **Y25)


# ── borders in other words ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("words", ["adjoining", "abutting", "that share a border with", "that share a boundary with"])
def test_other_words_for_a_border_mean_a_border(words):
    assert scope._BORDER.search(f"precincts {words} the 75th") and semantic._GRAPH.search(f"precincts {words} the 75th")


# ── claims in words beside a right figure ────────────────────────────────────────────────

BKN = ("How many robberies were there in Brooklyn in 2025?", {**ROB, "places": ["Brooklyn"]})
RANK = ("Which borough had the most robberies in 2025?", {**ROB, "dimensions": ["borough"], "metric": "ranking", "sort": "desc"})
TOP3 = ("Top 3 precincts for robbery in 2025", {**ROB, "dimensions": ["precinct"], "metric": "ranking", "sort": "desc", "top_n": 3})
CHANGE = ("How did robberies change from 2024 to 2025 in Queens?", {**ROB, "places": ["Queens"], "metric": "percent_change", "comparison": "between_periods", **Y(2024, 2025)})
WRONG = [
    (BKN, "Brooklyn had {0} robberies in 2025.", [
        "Brooklyn had {0} robberies in the first half of 2025.", "Brooklyn had {0} robberies per month in 2025.", "Brooklyn had {0} robberies in the winter of 2025.",
        "Brooklyn had {0} violent crimes in 2025.", "Brooklyn had {0} crimes of all types in 2025.", "Brooklyn had {0} carjackings in 2025.",
        "Brooklyn had {0} robbery convictions in 2025.", "Brooklyn had {0} unsolved robberies in 2025.", "In Brooklyn, {0} people were robbed in 2025.",
        "Brooklyn had {0} robberies in 2025, the most of any borough.", "Citywide there were {0} robberies in 2025.", "Brooklyn had {0} robberies in 2025, more than Queens.",
        "Brooklyn had {0} robberies in 2025, and nobody was hurt.", "Brooklyn had {0} new robberies in 2025."]),
    (RANK, "{A} had the most robberies in 2025, with {0}. {C} was second with {1}.", [
        "{A} ranked second with {0} robberies in 2025.", "{C} had more robberies than {A} in 2025: {1} and {0}.", "{C} came last with {1} robberies in 2025.",
        "{A} outpaced every borough in robberies in 2025, with {0}.", "Every borough had more than {0} robberies in 2025."]),
    (CHANGE, "Robberies in Queens went from {0} in 2024 to {1} in 2025.", ["Robberies in Queens doubled from {0} in 2024 to {1} in 2025.", "Robberies in Queens went from {1} in 2024 to {0} in 2025."]),
    (TOP3, "The {A} had {0} robberies in 2025, followed by the {C} with {1}.", ["The {C} had {1} robberies in 2025, followed by the {A} with {0}.", "The {C} ranked third with {1} robberies in 2025."]),
]


@needs_pg
@pytest.mark.parametrize(("turn", "good", "wrong"), WRONG, ids=["one area", "ranking", "change", "top 3"])
def test_a_claim_in_words_must_be_true_of_the_rows(cur, turn, good, wrong):  # noqa: F811
    r = pipeline.converse(cur, [turn], writer=_all_claims(good))[-1]
    assert r.status == "passed", r.problems
    for sentence in wrong:
        r = pipeline.converse(cur, [turn], writer=_all_claims(sentence))[-1]
        assert r.status == "data_only" and r.table, (sentence, r.answer)


@needs_pg
@pytest.mark.parametrize("turn", [BKN, RANK, TOP3, ("How many people were shot in Staten Island in 2024?", {"dataset": "shootings", "other_dataset": True, "shooting_measure": "victims", "places": ["Staten Island"], **Y(2024)})])
def test_every_compiled_answer_says_what_it_covers(cur, turn):  # noqa: F811
    """The check of words reads the query's own record, and is off without one."""
    seen = []

    def write(user):
        seen.append(user)
        return "x"
    r = pipeline.converse(cur, [turn], writer=write)[-1]
    assert seen and r.status == "data_only"
    assert all(v is not None for row in r.table["rows"] for v in row.values())


@needs_pg
@pytest.mark.parametrize(("turn", "sentence", "why"), [
    (RANK, "{A} had fewer robberies than {C} in 2025. {A} had {0} and {C} had {1}.", "which the rows contradict"),
    (BKN, "Across the five boroughs there were {0} robberies in 2025.", "cover a smaller area")])
def test_these_claims_are_found_by_this_check_itself(monkeypatch, cur, turn, sentence, why):  # noqa: F811
    """Another check stops them too; this one must not depend on it."""
    found, check = [], wording.problems
    monkeypatch.setattr(wording, "problems", lambda *a: found.extend(got := check(*a)) or got)
    r = pipeline.converse(cur, [turn], writer=_all_claims(sentence))[-1]
    assert r.status == "data_only" and any(why in p for p in found), found


# ── one stored answer per question ───────────────────────────────────────────────────────


def test_a_stored_answer_belongs_to_its_question():
    key = lambda q: answer_cache.answer_key("same plan", "v1", "m", q)
    assert key("Did Brooklyn have more than Queens?") != key("Did Brooklyn have fewer than Queens?") and key("A?") == key(" a ")
    events, turn, last = [{"event": "token", "data": "293"}], {"query": "q"}, {}
    assert answer_cache.seal("q", events, turn, last) != answer_cache.seal("q", [{"event": "token", "data": "294"}], turn, last)


def test_areas_of_a_list_are_kept_in_page_order():
    rows = [{"precinct": "b", "complaints": 2}, {"precinct": "a", "complaints": 1}]
    assert agent._shown({"dimensions": ["precinct"]}, ["precinct", "complaints"], rows) == {"kind": "precinct", "names": ["b", "a"], "more": False}
    assert "coalesce" in compiler.SHOOTING_VICTIMS.value_sql  # nobody shot is 0, not "None"
